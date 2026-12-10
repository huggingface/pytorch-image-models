""" Dataset reader that wraps TFDS datasets

Wraps many (most?) TFDS image-classification datasets
from https://github.com/tensorflow/datasets
https://www.tensorflow.org/datasets/catalog/overview#image_classification

Hacked together by / Copyright 2020 Ross Wightman
"""
import math
import os
import sys
from typing import Any, Collection, Mapping, Optional, Sequence, Union

import torch
import torch.distributed as dist
from PIL import Image

try:
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # Hands off my GPU! (or pip install tensorflow-cpu)
    import tensorflow_datasets as tfds
    try:
        tfds.even_splits('', 1, drop_remainder=False)  # non-buggy even_splits has drop_remainder arg
        has_buggy_even_splits = False
    except TypeError:
        print("Warning: This version of tfds doesn't have the latest even_splits impl. "
              "Please update or use tfds-nightly for better fine-grained split behaviour.")
        has_buggy_even_splits = True
    # NOTE uncomment below if having file limit issues on dataset build (or alter your OS defaults)
    # import resource
    # low, high = resource.getrlimit(resource.RLIMIT_NOFILE)
    # resource.setrlimit(resource.RLIMIT_NOFILE, (high, high))
except ImportError as e:
    print(e)
    print("Please install tensorflow_datasets package `pip install tensorflow-datasets`.")
    raise e

from .class_map import load_class_map, remap_target
from ._hfds import get_class_labels, is_string_target_feature
from .targets import (
    check_target_format,
    child_field_paths,
    get_field,
    has_field,
    multi_field_class_to_idx,
    multi_field_target,
    parse_target_keys,
)
from .reader import Reader, warn_streaming_filenames
from .shared_count import SharedCount


MAX_TP_SIZE = int(os.environ.get('TFDS_TP_SIZE', 8))  # maximum TF threadpool size, for jpeg decodes and queuing activities
SHUFFLE_SIZE = int(os.environ.get('TFDS_SHUFFLE_SIZE', 8192))  # samples to shuffle in DS queue
PREFETCH_SIZE = int(os.environ.get('TFDS_PREFETCH_SIZE', 2048))  # samples to prefetch


@tfds.decode.make_decoder()
def decode_example(serialized_image, feature, dct_method='INTEGER_ACCURATE', channels=3):
    return tf.image.decode_jpeg(
        serialized_image,
        channels=channels,
        dct_method=dct_method,
    )


def even_split_indices(split, n, num_samples):
    partitions = [round(i * num_samples / n) for i in range(n + 1)]
    return [f"{split}[{partitions[i]}:{partitions[i + 1]}]" for i in range(n)]


def _build_tfds_decoders(
        features: Any,
        needed_paths: Collection[str],
        input_key: Optional[str] = None,
        input_decoder: Any = None,
) -> Optional[dict]:
    """Build a schema-matching TFDS decoder tree with ``SkipDecoding()`` at unrequested leaves."""
    custom_paths = (input_key,) if (input_key and input_decoder is not None) else ()
    if not features:
        if not custom_paths:
            return None
        nested: Any = input_decoder
        for part in reversed(input_key.split('/')):  # type: ignore[union-attr]
            nested = {part: nested}
        return nested

    dict_types = (Mapping, tfds.features.FeaturesDict)

    def _walk(
            node: Any,
            needed: Collection[str],
            custom: Collection[str],
            selected_all: bool,
            has_custom_leaf: bool,
    ) -> Any:
        while not isinstance(node, dict_types) and hasattr(node, 'feature'):
            node = node.feature
        if isinstance(node, dict_types):
            out = {}
            for key, sub_node in node.items():
                c_whole, c_needed = child_field_paths(node, key, needed)
                u_whole, c_custom = child_field_paths(node, key, custom)
                sub_dec = _walk(
                    sub_node,
                    c_needed,
                    c_custom,
                    selected_all=selected_all or c_whole,
                    has_custom_leaf=has_custom_leaf or u_whole,
                )
                if sub_dec is not None:
                    out[key] = sub_dec
            return out or None
        if has_custom_leaf:
            return input_decoder
        if selected_all:
            return None
        return tfds.decode.SkipDecoding()

    result = _walk(features, needed_paths, custom_paths, selected_all=False, has_custom_leaf=False)
    return result if isinstance(result, dict) and result else None


class ReaderTfds(Reader):
    """ Wrap Tensorflow Datasets for use in PyTorch

    There several things to be aware of:
      * To prevent excessive samples being dropped per epoch w/ distributed training or multiplicity of
         dataloader workers, the train iterator wraps to avoid returning partial batches that trigger drop_last
         https://github.com/pytorch/pytorch/issues/33413
      * With PyTorch IterableDatasets, each worker in each replica operates in isolation, the final batch
        from each worker could be a different size. For training this is worked around by option above, for
        validation extra samples are inserted iff distributed mode is enabled so that the batches being reduced
        across replicas are of same size. This will slightly alter the results, distributed validation will not be
        100% correct. This is similar to common handling in DistributedSampler for normal Datasets but a bit worse
        since there are up to N * J extra samples with IterableDatasets.
      * The sharding (splitting of dataset into TFRecord) files imposes limitations on the number of
        replicas and dataloader workers you can use. For really small datasets that only contain a few shards
        you may have to train non-distributed w/ 1-2 dataloader workers. This is likely not a huge concern as the
        benefit of distributed training or fast dataloading should be much less for small datasets.
      * This wrapper is currently configured to return individual, decompressed image samples from the TFDS
        dataset. The augmentation (transforms) and batching is still done in PyTorch. It would be possible
        to specify TF augmentation fn and return augmented batches w/ some modifications to other downstream
        components.

    """

    def __init__(
            self,
            name,
            root=None,
            split='train',
            class_map=None,
            is_training=False,
            batch_size=1,
            download=False,
            repeats=0,
            seed=42,
            input_key='image',
            input_img_mode='RGB',
            target_key='label',
            target_format=None,
            target_img_mode='',
            prefetch_size=None,
            shuffle_size=None,
            max_threadpool_size=None,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
            num_samples: Optional[int] = None,
    ):
        """ Tensorflow-datasets Wrapper

        Args:
            root: root data dir (ie your TFDS_DATA_DIR. not dataset specific sub-dir)
            name: tfds dataset name (eg `imagenet2012`)
            split: tfds dataset split (can use all TFDS split strings eg `train[:10%]`)
            is_training: training mode, shuffle enabled, dataset len rounded by batch_size
            batch_size: batch_size to use to unsure total samples % batch_size == 0 in training across all dis nodes
            download: download and build TFDS dataset if set, otherwise must use tfds CLI
            repeats: iterate through (repeat) the dataset this many times per iteration (once if 0 or 1)
            seed: common seed for shard shuffle across all distributed/worker instances
            input_key: name of Feature to return as data (input)
            input_img_mode: image mode if input is an image (currently PIL mode string)
            target_key: name of Feature to return as target (label)
            target_img_mode: image mode if target is an image (currently PIL mode string)
            prefetch_size: override default tf.data prefetch buffer size
            shuffle_size: override default tf.data shuffle buffer size
            max_threadpool_size: override default threadpool size for tf.data
        """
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
        self.repeats = repeats
        self.common_seed = seed  # a seed that's fixed across all worker / distributed instances

        # performance settings
        self.prefetch_size = prefetch_size or PREFETCH_SIZE
        self.shuffle_size = shuffle_size or SHUFFLE_SIZE
        self.max_threadpool_size = max_threadpool_size or MAX_TP_SIZE

        # TFDS builder and split information
        self.input_key = input_key  # FIXME support tuples / lists of inputs and targets and full range of Feature
        self.input_img_mode = input_img_mode
        self.has_targets = self.want_target
        self.target_key = target_key if self.has_targets else None
        self.target_img_mode = target_img_mode  # for dense pixel targets
        self.builder = tfds.builder(name, data_dir=root)
        # NOTE: the tfds command line app can be used download & prepare datasets if you don't enable download flag
        if download:
            self.builder.download_and_prepare()
        features = self.builder.info.features
        self._available_fields = sorted(features.keys()) if features else None
        self._validate_schema(features, input_key=self.input_key, has_source_path=False)
        self.remap_class = False
        self._has_string_targets = False
        if self.has_targets:
            self.target_keys = parse_target_keys(self.target_key)  # comma separated keys select binary fields
            self.dense_target = check_target_format(target_format, self.target_keys) == 'multihot'
            if self.target_keys:
                source_classes = multi_field_class_to_idx(self.target_keys, self.builder.info.features)
            else:
                source_classes = get_class_labels(self.builder.info, self.target_key)
                if not self.dense_target and not self.target_img_mode:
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
        self.split_info = self.builder.info.splits[split]
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError(f"'num_samples' must be positive when specified, got {num_samples}.")
            self.num_samples = int(num_samples)
        else:
            self.num_samples = self.split_info.num_examples or None
        if self.is_training and self.num_samples is None:
            raise ValueError(
                f"TFDS split '{split}' has no known sample count; pass num_samples=... in training mode."
            )

        # Distributed world state
        self.dist_rank = 0
        self.dist_num_replicas = 1
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.dist_rank = dist.get_rank()
            self.dist_num_replicas = dist.get_world_size()

        # Attributes that are updated in _lazy_init, including the tf.data pipeline itself
        self.global_num_workers = 1
        self.num_workers = 1
        self.worker_info = None
        self.worker_seed = 0  # seed unique to each work instance
        self.subsplit = None  # set when data is distributed across workers using sub-splits
        self.ds = None  # initialized lazily on each dataloader worker process
        self.init_count = 0  # number of ds TF data pipeline initializations
        self.epoch_count = SharedCount()
        # FIXME need to determine if reinit_each_iter is necessary. I'm don't completely trust behaviour
        #  of `shuffle_reshuffle_each_iteration` when there are multiple workers / nodes across epochs
        self.reinit_each_iter = self.is_training

    def set_epoch(self, count):
        self.epoch_count.value = count

    def set_loader_cfg(
            self,
            num_workers: Optional[int] = None,
    ):
        if self.ds is not None:
            return
        if num_workers is not None:
            self.num_workers = max(1, num_workers)  # zero loader workers still has the main process
            self.global_num_workers = self.dist_num_replicas * self.num_workers

    def _input_decoders(self, for_filenames: bool = False):
        """Build TFDS decoder overrides: input-only in tuple mode, schema tree in column/filename mode."""
        features = self.builder.info.features
        if self.columns is None and not for_filenames:
            decoder = decode_example(channels=1 if self.input_img_mode == 'L' else 3)
            if not features or self.input_key in features or '/' not in self.input_key:
                return {self.input_key: decoder}
            decoders = decoder
            for part in reversed(self.input_key.split('/')):
                decoders = {part: decoders}
            return decoders

        want_input = False if for_filenames else self.want_input
        needed_paths = self._needed_field_paths(
            features=features,
            input_key=self.input_key,
            target_key=self.target_key,
            target_keys=self.target_keys,
            for_filenames=for_filenames,
        )
        img_decoder = None
        if want_input and (not features or has_field(features, self.input_key)):
            img_decoder = decode_example(channels=1 if self.input_img_mode == 'L' else 3)
        return _build_tfds_decoders(
            features,
            needed_paths,
            input_key=self.input_key,
            input_decoder=img_decoder,
        )

    def _lazy_init(self):
        """ Lazily initialize the dataset.

        This is necessary to init the Tensorflow dataset pipeline in the (dataloader) process that
        will be using the dataset instance. The __init__ method is called on the main process,
        this will be called in a dataloader worker process.

        NOTE: There will be problems if you try to re-use this dataset across different loader/worker
        instances once it has been initialized. Do not call any dataset methods that can call _lazy_init
        before it is passed to dataloader.
        """
        worker_info = torch.utils.data.get_worker_info()

        # setup input context to split dataset across distributed processes
        num_workers = 1
        global_worker_id = 0
        if worker_info is not None:
            self.worker_info = worker_info
            self.worker_seed = worker_info.seed
            self.num_workers = worker_info.num_workers
            self.global_num_workers = self.dist_num_replicas * self.num_workers
            global_worker_id = self.dist_rank * self.num_workers + worker_info.id

            """ Data sharding
            InputContext will assign subset of underlying TFRecord files to each 'pipeline' if used.
            My understanding is that using split, the underling TFRecord files will shuffle (shuffle_files=True)
            between the splits each iteration, but that understanding could be wrong.

            I am currently using a mix of InputContext shard assignment and fine-grained sub-splits for distributing
            the data across workers. For training InputContext is used to assign shards to nodes unless num_shards
            in dataset < total number of workers. Otherwise sub-split API is used for datasets without enough shards or
            for validation where we can't drop samples and need to avoid minimize uneven splits to avoid padding.
            """
            should_subsplit = self.global_num_workers > 1 and (
                    self.split_info.num_shards < self.global_num_workers or not self.is_training)
            if should_subsplit:
                # split the dataset w/o using sharding for more even samples / worker, can result in less optimal
                # read patterns for distributed training (overlap across shards) so better to use InputContext there
                if has_buggy_even_splits:
                    # my even_split workaround doesn't work on subsplits, upgrade tfds!
                    if not isinstance(self.split_info, tfds.core.splits.SubSplitInfo) and self.num_samples is not None:
                        subsplits = even_split_indices(self.split, self.global_num_workers, self.num_samples)
                        self.subsplit = subsplits[global_worker_id]
                else:
                    subsplits = tfds.even_splits(self.split, self.global_num_workers)
                    self.subsplit = subsplits[global_worker_id]

        input_context = None
        if self.global_num_workers > 1 and self.subsplit is None:
            # set input context to divide shards among distributed replicas
            input_context = tf.distribute.InputContext(
                num_input_pipelines=self.global_num_workers,
                input_pipeline_id=global_worker_id,
                num_replicas_in_sync=self.dist_num_replicas  # FIXME does this arg have any impact?
            )
        read_config = tfds.ReadConfig(
            shuffle_seed=self.common_seed + self.epoch_count.value,
            shuffle_reshuffle_each_iteration=True,
            input_context=input_context,
        )
        ds = self.builder.as_dataset(
            split=self.subsplit or self.split,
            shuffle_files=self.is_training,
            decoders=self._input_decoders(),
            read_config=read_config,
        )
        # avoid overloading threading w/ combo of TF ds threads + PyTorch workers
        options = tf.data.Options()
        thread_member = 'threading' if hasattr(options, 'threading') else 'experimental_threading'
        getattr(options, thread_member).private_threadpool_size = max(1, self.max_threadpool_size // self.num_workers)
        getattr(options, thread_member).max_intra_op_parallelism = 1
        ds = ds.with_options(options)
        if self.is_training:
            # to prevent excessive drop_last batch behaviour w/ IterableDatasets
            # see warnings at https://pytorch.org/docs/stable/data.html#multi-process-data-loading
            ds = ds.repeat()  # allow wrap around and break iteration manually
            shuffle_buf = max(1, min(self.num_samples, self.shuffle_size) // self.global_num_workers)
            ds = ds.shuffle(shuffle_buf, seed=self.worker_seed)
        elif self.repeats > 1:
            ds = ds.repeat(self.repeats)
        prefetch_buf = (
            self.prefetch_size if self.num_samples is None
            else max(1, min(self.num_samples // self.global_num_workers, self.prefetch_size))
        )
        ds = ds.prefetch(prefetch_buf)
        self.ds = tfds.as_numpy(ds)
        self.init_count += 1

    def _num_samples_per_worker(self):
        if self.num_samples is None:
            raise TypeError('This TFDS stream has no known length.')
        num_worker_samples = \
            max(1, self.repeats) * self.num_samples / max(self.global_num_workers, self.dist_num_replicas)
        if self.is_training or self.dist_num_replicas > 1:
            num_worker_samples = math.ceil(num_worker_samples)
        if self.is_training:
            num_worker_samples = math.ceil(num_worker_samples / self.batch_size) * self.batch_size
        return int(num_worker_samples)

    def _decode_input(self, sample):
        input_data = get_field(sample, self.input_key)
        if self.input_img_mode:
            if self.input_img_mode == 'L' and input_data.ndim == 3:
                input_data = input_data[:, :, 0]
            input_data = Image.fromarray(input_data, mode=self.input_img_mode)
        return input_data

    def _get_target(self, sample):
        if not self.has_targets:
            return -1
        target_data = multi_field_target(sample, self.target_keys) if self.target_keys \
            else get_field(sample, self.target_key)
        if self.target_img_mode:
            # dense pixel target
            target_data = Image.fromarray(target_data, mode=self.target_img_mode)
        elif self.remap_class:
            if not self.dense_target:
                if isinstance(target_data, bytes):
                    target_data = target_data.decode('utf-8')
                elif (
                        (isinstance(target_data, (list, tuple)) or getattr(target_data, 'ndim', 0) == 1)
                        and len(target_data) > 0
                        and isinstance(target_data[0], bytes)
                ):
                    target_data = [v.decode('utf-8') if isinstance(v, bytes) else v for v in target_data]
            try:
                target_data = remap_target(
                    target_data, self.class_to_idx, self._source_names, dense=self.dense_target,
                )
            except KeyError as e:
                raise ValueError(
                    f"Label {e.args[0]!r} for key '{self.target_key}' in TFDS dataset '{self.name}' "
                    f"(split='{self.split}') not found in class_map."
                ) from e
        return target_data

    def _extract_tuple_sample(self, sample):
        return self._decode_input(sample), self._get_target(sample)

    def _extract_column_sample(self, sample):
        input_data = self._decode_input(sample) if self.want_input else None
        target_data = self._get_target(sample)
        return self._build_structured_sample(
            sample,
            input_val=input_data,
            target_val=target_data,
            source_field=self.input_key,
            available_fields=self._available_fields,
        )

    def __iter__(self):
        if self.ds is None or self.reinit_each_iter:
            self._lazy_init()

        # Compute a rounded up sample count that is used to:
        #   1. make batches even cross workers & replicas in distributed validation.
        #     This adds extra samples and will slightly alter validation results.
        #   2. determine loop ending condition in training w/ repeat enabled so that only full batch_size
        #     batches are produced (underlying tfds iter wraps around)
        need_sample_target = (
            self.is_training
            or (self.dist_num_replicas > 1 and self.num_samples is not None)
        )
        target_sample_count = self._num_samples_per_worker() if need_sample_target else None
        extract_sample = self._extract_column_sample if self.columns is not None else self._extract_tuple_sample

        # Iterate until exhausted or sample count hits target when training (ds.repeat enabled)
        sample_count = 0
        sample_out = None
        for sample in self.ds:
            sample_out = extract_sample(sample)
            yield sample_out
            sample_count += 1
            if self.is_training and sample_count >= target_sample_count:
                # Need to break out of loop when repeat() is enabled for training w/ oversampling
                # this results in extra samples per epoch but seems more desirable than dropping
                # up to N*J batches per epoch (where N = num distributed processes, and J = num worker processes)
                break

        # Pad across distributed nodes (make counts equal by adding samples)
        if (
                not self.is_training
                and self.dist_num_replicas > 1
                and self.subsplit is not None
                and target_sample_count is not None
                and 0 < sample_count < target_sample_count
        ):
            # Validation batch padding only done for distributed training where results are reduced across nodes.
            # For single process case, it won't matter if workers return different batch sizes.
            # If using input_context or % based splits, sample count can vary significantly across workers and this
            # approach should not be used (hence disabled if self.subsplit isn't set).
            while sample_count < target_sample_count:
                yield dict(sample_out) if isinstance(sample_out, dict) else sample_out  # yield prev sample again
                sample_count += 1

    def __len__(self):
        num_samples = self._num_samples_per_worker() * self.num_workers
        return num_samples

    def _filename(self, index, basename=False, absolute=False):
        raise NotImplementedError('Filename lookup by index is not supported for streaming datasets.')

    def filenames(self, basename=False, absolute=False):
        """Return all filenames in dataset, overrides base."""
        warn_streaming_filenames()
        ds = tfds.as_numpy(
            self.builder.as_dataset(
                split=self.split,
                shuffle_files=False,
                decoders=self._input_decoders(for_filenames=True),
            )
        )
        names = []
        for sample in ds:
            if self.num_samples and len(names) >= self.num_samples:
                break  # safety for ds.repeat() case
            names.append(
                self._resolve_record_filename(
                    sample,
                    source_field=self.input_key,
                    basename=basename,
                    available_fields=self._available_fields,
                )
            )
        return names
