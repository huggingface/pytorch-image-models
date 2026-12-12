""" Dataset reader for HF IterableDataset
"""
import copy
import inspect
import io
import logging
import math
import os
from typing import Optional, Sequence, Union

import torch
import torch.distributed as dist
from PIL import Image, ImageOps

try:
    import datasets
    from datasets.distributed import split_dataset_by_node
    from datasets.splits import SplitInfo
except ImportError as e:
    print("Please install Hugging Face datasets package `pip install datasets`.")
    raise e


from .class_map import load_class_map, remap_target
from .reader import Reader, warn_streaming_filenames
from .shared_count import SharedCount
from ._hfds import (
    get_class_labels,
    hf_has_image_path,
    is_string_target_feature,
    project_hf_dataset,
    remote_code_kwargs,
)
from .targets import (
    check_target_format,
    get_field,
    has_field,
    multi_field_class_to_idx,
    multi_field_target,
    parse_target_keys,
)

_logger = logging.getLogger(__name__)


SHUFFLE_SIZE = int(os.environ.get('HFIDS_SHUFFLE_SIZE', 4096))


class ReaderHfids(Reader):
    def __init__(
            self,
            name: str,
            root: Optional[str] = None,
            split: str = 'train',
            is_training: bool = False,
            batch_size: int = 1,
            download: bool = False,
            repeats: int = 0,
            seed: int = 42,
            class_map: Optional[dict] = None,
            input_key: str = 'image',
            input_img_mode: str = 'RGB',
            target_key: str = 'label',
            target_format: Optional[str] = None,
            target_img_mode: str = '',
            shuffle_size: Optional[int] = None,
            num_samples: Optional[int] = None,
            trust_remote_code: bool = False,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
    ):
        super().__init__(
            columns=columns,
            filename_key=filename_key,
            filename_basename=filename_basename,
        )
        self.name = name
        self.root = root
        self.split = split
        self.is_training = is_training
        self.batch_size = batch_size
        self.download = download
        self.repeats = repeats
        self.common_seed = seed  # a seed that's fixed across all worker / distributed instances
        self.shuffle_size = shuffle_size or SHUFFLE_SIZE

        self.input_key = input_key
        self.input_img_mode = input_img_mode
        self.has_targets = self.want_target
        self.target_key = target_key if self.has_targets else None
        self.target_img_mode = target_img_mode

        self.builder = datasets.load_dataset_builder(
            name,
            cache_dir=root,
            **remote_code_kwargs(trust_remote_code),
        )
        if download:
            self.builder.download_and_prepare()

        features = self.builder.info.features
        self._available_fields = sorted(features.keys()) if features else None
        self._has_img_path = hf_has_image_path(features, input_key)
        self._auto_filename = self.want_filename and self.filename_key is None
        self._validate_schema(features, input_key=input_key, has_source_path=self._has_img_path)

        split_info = (self.builder.info.splits or {}).get(split)
        if num_samples is not None and num_samples < 0:
            raise ValueError(f"'num_samples' must be non-negative, got {num_samples}.")
        if num_samples:
            self.num_samples = num_samples
        elif isinstance(split_info, SplitInfo) and split_info.num_examples:
            self.num_samples = split_info.num_examples
        elif self.is_training:
            raise ValueError(
                'Dataset length is unknown. Pass `num_samples` to set the training epoch length.'
            )
        else:
            self.num_samples = None

        self.remap_class = False
        self._has_string_targets = False
        if self.has_targets:
            self.target_keys = parse_target_keys(self.target_key)  # comma separated keys select binary fields
            self.dense_target = check_target_format(target_format, self.target_keys) == 'multihot'
            if self.target_keys:
                source_classes = multi_field_class_to_idx(self.target_keys, self.builder.info.features)
            else:
                source_classes = get_class_labels(self.builder.info, self.target_key)
                if not self.dense_target:
                    self._has_string_targets = is_string_target_feature(self.builder.info, self.target_key)
            self._source_names = {index: name for name, index in source_classes.items()}
            if class_map:
                self.class_to_idx = load_class_map(class_map)
                self.remap_class = True
            else:
                self.class_to_idx = source_classes
        else:
            self.target_keys = None
            self.dense_target = False
            self._source_names = {}
            self.class_to_idx = {}

        # Distributed world state
        self.dist_rank = 0
        self.dist_num_replicas = 1
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.dist_rank = dist.get_rank()
            self.dist_num_replicas = dist.get_world_size()

        # Attributes that are updated in _lazy_init
        self.worker_info = None
        self.worker_id = 0
        self.num_workers = 1
        self.global_worker_id = 0
        self.global_num_workers = 1

        # Initialized lazily on each dataloader worker process
        self.ds: Optional[datasets.IterableDataset] = None
        self._image_decoder = None
        self._token_per_repo_id = None
        self.epoch = SharedCount()

    def set_epoch(self, count):
        # to update the shuffling effective_seed = seed + epoch
        self.epoch.value = count

    def set_loader_cfg(
            self,
            num_workers: Optional[int] = None,
    ):
        if self.ds is not None:
            return
        if num_workers is not None:
            self.num_workers = max(1, num_workers)  # zero loader workers still has the main process
            self.global_num_workers = self.dist_num_replicas * self.num_workers

    def _prepare_ds(self, ds, *, for_filenames: bool = False):
        """Project needed columns and disable decoding on unrequested nested media features."""
        want_input = False if for_filenames else self.want_input
        want_filename = True if for_filenames else self.want_filename

        # Streaming media decoders read HF's private token mapping to open authenticated image paths.
        token_per_repo_id = getattr(ds, '_token_per_repo_id', None)
        ds_features = getattr(ds, 'features', None) or self.builder.info.features
        avail_cols = (
            list(ds.column_names) if getattr(ds, 'column_names', None)
            else (list(ds_features.keys()) if ds_features else None)
        )
        if avail_cols is not None and self._available_fields is None:
            self._available_fields = sorted(avail_cols)

        has_img_path = hf_has_image_path(ds_features, self.input_key)
        need_raw_input = want_filename and self.filename_key is None and has_img_path
        orig_input_feat = (
            get_field(ds_features, self.input_key)
            if (ds_features and has_field(ds_features, self.input_key)) else None
        )

        image_decoder = None
        raw_paths = ()
        if want_input:
            if isinstance(orig_input_feat, datasets.Image):
                image_decoder = copy.copy(orig_input_feat)
                image_decoder.decode = True
            else:
                image_decoder = datasets.Image(decode=True)

            if need_raw_input:
                if (
                        ds_features is not None
                        and avail_cols
                        and self.input_key in avail_cols
                        and not isinstance(orig_input_feat, datasets.Image)
                        and hasattr(ds, 'cast_column')
                ):
                    ds = ds.cast_column(self.input_key, datasets.Image(decode=False))
                raw_paths = (self.input_key,)
            elif (
                    ds_features is not None
                    and avail_cols
                    and self.input_key in avail_cols
                    and orig_input_feat is not None
                    and not (isinstance(orig_input_feat, datasets.Image) and getattr(orig_input_feat, 'decode', True))
                    and hasattr(ds, 'cast_column')
            ):
                ds = ds.cast_column(self.input_key, image_decoder)
        elif need_raw_input:
            if (
                    ds_features is not None
                    and avail_cols
                    and self.input_key in avail_cols
                    and not isinstance(orig_input_feat, datasets.Image)
                    and hasattr(ds, 'cast_column')
            ):
                ds = ds.cast_column(self.input_key, datasets.Image(decode=False))
            raw_paths = (self.input_key,)

        needed_paths = self._needed_field_paths(
            features=ds_features,
            input_key=self.input_key,
            target_key=self.target_key,
            target_keys=self.target_keys,
            source_path_key=self.input_key if has_img_path else None,
            for_filenames=for_filenames,
        )
        ds = project_hf_dataset(ds, needed_paths, raw_paths=raw_paths)
        return ds, image_decoder, token_per_repo_id

    def _lazy_init(self):
        """ Lazily initialize worker (in worker processes)
        """
        if self.worker_info is None:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                self.worker_info = worker_info
                self.worker_id = worker_info.id
                self.num_workers = worker_info.num_workers
            self.global_num_workers = self.dist_num_replicas * self.num_workers
            self.global_worker_id = self.dist_rank * self.num_workers + self.worker_id

        if self.download:
            dataset = self.builder.as_dataset(split=self.split)
            # to distribute evenly to workers
            ds = dataset.to_iterable_dataset(num_shards=self.global_num_workers)
        else:
            # in this case the number of shard is determined by the number of remote files
            ds = self.builder.as_streaming_dataset(split=self.split)

        if self.is_training:
            # will shuffle the list of shards and use a shuffle buffer
            shuffle_kwargs = {}
            if 'max_buffer_input_shards' in inspect.signature(ds.shuffle).parameters:
                # datasets>=5 fills the shuffle buffer from up to 10 interleaved shards, but reports the result as
                # min(shards per source) shards, which leaves loader workers / nodes without data. Interleave only
                # as many shards as keeps at least one shard per worker across all nodes.
                num_shards = getattr(ds, 'num_shards', 1) or 1
                shuffle_kwargs['max_buffer_input_shards'] = max(1, min(10, num_shards // self.global_num_workers))
            ds = ds.shuffle(seed=self.common_seed, buffer_size=self.shuffle_size, **shuffle_kwargs)

        # Distributed:
        # The dataset has a number of shards that is a factor of `dist_num_replicas` (i.e. if `ds.n_shards % dist_num_replicas == 0`),
        # so the shards are evenly assigned across the nodes.
        # If it's not the case for dataset streaming, each node keeps 1 example out of `dist_num_replicas`, skipping the other examples.

        # Workers:
        # In a node, datasets.IterableDataset assigns the shards assigned to the node as evenly as possible to workers.
        ds = split_dataset_by_node(ds, rank=self.dist_rank, world_size=self.dist_num_replicas)
        if self.columns is not None:
            self.ds, self._image_decoder, self._token_per_repo_id = self._prepare_ds(ds)
        else:
            self.ds = ds
            self._image_decoder = None
            self._token_per_repo_id = getattr(ds, '_token_per_repo_id', None) or None

        # datasets assigns whole shards to loader workers, a worker without a shard yields nothing. In training
        # mode that would loop forever below, so fail with an explanation instead (eval workers just sit idle).
        num_shards = getattr(self.ds, 'num_shards', None)
        if num_shards is not None and self.num_workers > 1 and num_shards < self.num_workers:
            msg = (
                f'Streaming dataset {self.name} reports {num_shards} shard(s) for this process but the loader has '
                f'{self.num_workers} workers, so {self.num_workers - num_shards} worker(s) would receive no data '
                f'(datasets {datasets.__version__}).'
            )
            if self.is_training:
                raise RuntimeError(
                    msg + ' Reduce the number of loader workers to at most the shard count, or load the '
                    'dataset with the map-style hfds reader.')
            _logger.warning(msg + ' Those workers will be idle.')

    def _num_samples_per_worker(self):
        if self.num_samples is None:
            raise TypeError('This HF stream has no known length.')
        num_worker_samples = \
            max(1, self.repeats) * self.num_samples / max(self.global_num_workers, self.dist_num_replicas)
        if self.is_training or self.dist_num_replicas > 1:
            num_worker_samples = math.ceil(num_worker_samples)
        if self.is_training and self.batch_size is not None:
            num_worker_samples = math.ceil(num_worker_samples / self.batch_size) * self.batch_size
        return int(num_worker_samples)

    def _decode_input(self, raw_img):
        if isinstance(raw_img, dict):
            decoder = self._image_decoder or datasets.Image(decode=True)
            input_data = decoder.decode_example(raw_img, token_per_repo_id=self._token_per_repo_id)
        elif isinstance(raw_img, (str, bytes, bytearray, memoryview)):
            source = raw_img if isinstance(raw_img, str) else io.BytesIO(raw_img)
            with Image.open(source) as im:
                input_data = ImageOps.exif_transpose(im)
        else:
            input_data = raw_img
        if self.input_img_mode and input_data.mode != self.input_img_mode:
            input_data = input_data.convert(self.input_img_mode)
        return input_data

    def _get_target(self, sample):
        if not self.has_targets:
            return -1
        target_data = multi_field_target(sample, self.target_keys) if self.target_keys \
            else get_field(sample, self.target_key)
        if self.target_img_mode:
            if isinstance(target_data, dict):
                target_data = datasets.Image(decode=True).decode_example(
                    target_data, token_per_repo_id=self._token_per_repo_id
                )
            assert isinstance(target_data, Image.Image), 'target_img_mode is specified but target is not an image'
            if target_data.mode != self.target_img_mode:
                target_data = target_data.convert(self.target_img_mode)
        elif self.remap_class:
            try:
                target_data = remap_target(target_data, self.class_to_idx, self._source_names, dense=self.dense_target)
            except KeyError as e:
                raise ValueError(
                    f"Label {e.args[0]!r} for key '{self.target_key}' in HF dataset '{self.name}' "
                    f"(split='{self.split}') not found in class_map."
                ) from e
        return target_data

    def _extract_tuple_sample(self, sample):
        return self._decode_input(get_field(sample, self.input_key)), self._get_target(sample)

    def _extract_column_sample(self, sample):
        raw_img = None
        if self.want_input:
            raw_img = get_field(sample, self.input_key)
        elif self._auto_filename and has_field(sample, self.input_key):
            raw_img = get_field(sample, self.input_key)
        source_path = None
        if self._auto_filename and raw_img is not None:
            source_path = (
                raw_img.get('path') if isinstance(raw_img, dict)
                else (raw_img if isinstance(raw_img, str) else getattr(raw_img, 'filename', None))
            )
        input_data = self._decode_input(raw_img) if self.want_input else None
        target_data = self._get_target(sample)
        return self._build_structured_sample(
            sample,
            input_val=input_data,
            target_val=target_data,
            source_path=source_path,
            source_field=self.input_key,
            available_fields=self._available_fields,
        )

    def __iter__(self):
        if self.ds is None:
            self._lazy_init()
        self.ds.set_epoch(self.epoch.value)

        target_sample_count = self._num_samples_per_worker() if self.is_training else 0
        extract_sample = self._extract_column_sample if self.columns is not None else self._extract_tuple_sample
        sample_count = 0
        eval_repeats = max(1, self.repeats)
        passes_done = 0

        # Training repeats passes over the (sharded) dataset until this worker's sample count is reached.
        while True:
            pass_count = 0
            for sample in self.ds:
                yield extract_sample(sample)
                sample_count += 1
                pass_count += 1
                if self.is_training and sample_count >= target_sample_count:
                    return
            passes_done += 1
            if not self.is_training:
                if not pass_count or passes_done >= eval_repeats:
                    return
                continue
            if not pass_count:
                # an empty pass would repeat forever, e.g. a worker that was assigned no shards
                raise RuntimeError(
                    f'Streaming dataset {self.name} yielded no samples to loader worker {self.global_worker_id} of '
                    f'{self.global_num_workers} (dataset reports {getattr(self.ds, "num_shards", "?")} shard(s), '
                    f'datasets {datasets.__version__}). Reduce the number of loader workers or use a dataset with '
                    f'more shards.'
                )

    def __len__(self):
        num_samples = self._num_samples_per_worker() * self.num_workers
        return num_samples

    def _filename(self, index, basename=False, absolute=False):
        raise NotImplementedError('Filename lookup by index is not supported for streaming datasets.')

    def filenames(self, basename=False, absolute=False):
        """Return all filenames in dataset, overrides base."""
        warn_streaming_filenames()
        if self.download:
            ds = self.builder.as_dataset(split=self.split).to_iterable_dataset(num_shards=1)
        else:
            ds = self.builder.as_streaming_dataset(split=self.split)
        ds, _, _ = self._prepare_ds(ds, for_filenames=True)
        names = []
        for sample in ds:
            if self.num_samples and len(names) >= self.num_samples:
                break
            img = get_field(sample, self.input_key) if has_field(sample, self.input_key) else None
            source_path = (
                img.get('path') if isinstance(img, dict)
                else (img if isinstance(img, str) else getattr(img, 'filename', None))
            )
            names.append(
                self._resolve_record_filename(
                    sample,
                    source_path=source_path,
                    source_field=self.input_key,
                    basename=basename,
                    available_fields=self._available_fields,
                )
            )
        return names
