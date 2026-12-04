""" Dataset reader for webdataset

Hacked together by / Copyright 2022 Ross Wightman
"""
import io
import json
import logging
import math
import ntpath
import os
import random
import re
import sys
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import torch
import torch.distributed as dist
import yaml
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info

try:
    import webdataset as wds
    from webdataset.filters import _shuffle, getfirst
    from webdataset.shardlists import expand_urls
    from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample
except ImportError:
    wds = None
    expand_urls = None

from .class_map import load_class_map, remap_target
from .targets import (
    check_target_format, get_field, has_field, multi_field_class_to_idx, multi_field_target, parse_target_keys,
)
from .reader import Reader, normalize_filename_value, warn_streaming_filenames
from .shared_count import SharedCount

_logger = logging.getLogger(__name__)

SAMPLE_SHUFFLE_SIZE = int(os.environ.get('WDS_SHUFFLE_SIZE', 8192))
SAMPLE_INITIAL_SIZE = int(os.environ.get('WDS_INITIAL_SIZE', 2048))

# Characters allowed in _info.json shard filenames when they are appended to a remote / pipe root (shell command).
_REMOTE_SHARD_FILENAME_PATTERN = re.compile(r'[A-Za-z0-9._+@/-]+')


def _load_info(root, names=('_info.json', 'info.json')):
    if isinstance(names, str):
        names = (names,)
    tried = []
    err_str = ''
    for n in names:
        full_path = os.path.join(root, n)
        try:
            tried.append(full_path)
            with wds.gopen(full_path) as f:
                if n.endswith('.json'):
                    info_dict = json.load(f)
                else:
                    info_dict = yaml.safe_load(f)
            return info_dict
        except Exception as e:
            err_str = str(e)

    _logger.warning(
        f'Dataset info file not found at {tried}. Error: {err_str}. '
        'Falling back to provided split and size arg.')
    return {}


@dataclass
class SplitInfo:
    num_samples: Optional[int]
    filenames: Tuple[str]
    shard_lengths: Tuple[int] = ()
    alt_label: str = ''
    name: str = ''


def _is_local_root(root: Union[str, os.PathLike]) -> bool:
    """Whether webdataset opens shards under this root directly as files, instead of via a shell command."""
    root = os.fspath(root)
    scheme = urlparse(root).scheme
    # a single letter 'scheme' is a Windows drive
    return scheme in ('', 'file') or (len(scheme) == 1 and bool(ntpath.splitdrive(root)[0]))


def _validate_info_shard_filename(filename: Any, root: Union[str, os.PathLike]) -> str:
    """Validate that a shard filename from dataset metadata (_info.json) is a safe relative path.

    Filenames are joined to the dataset root. For a remote or ``pipe:`` root, webdataset passes the
    result to a shell, so only a conservative character set is allowed there.
    """
    if not isinstance(filename, str) or not filename or '\0' in filename:
        raise ValueError(f'Invalid shard filename in dataset info: {filename!r}.')
    if (
            filename.startswith(('/', '\\'))
            or ntpath.splitdrive(filename)[0]
            or urlparse(filename).scheme
            or '..' in filename.replace('\\', '/').split('/')
    ):
        raise ValueError(
            f'Dataset info shard filename must be a relative path without URL schemes or traversal, got {filename!r}.'
        )
    if not _is_local_root(root) and not _REMOTE_SHARD_FILENAME_PATTERN.fullmatch(filename):
        raise ValueError(
            f'Dataset info shard filename {filename!r} contains characters that are not allowed when the dataset'
            f' root is a remote or pipe URL. Allowed characters are letters, digits and . _ - + @ /'
            f' Rename the shard or use a local root.'
        )
    return filename


def _parse_split_info(split: str, info: Dict, root: Union[str, os.PathLike]):
    def _info_convert(dict_info):
        filenames = tuple(_validate_info_shard_filename(f, root) for f in dict_info['filenames'])
        return SplitInfo(
            num_samples=dict_info['num_samples'],
            filenames=filenames,
            shard_lengths=tuple(dict_info['shard_lengths']),
            alt_label=dict_info.get('alt_label', ''),
            name=dict_info['name'],
        )

    if 'tar' in split or '..' in split:
        # split in WDS string braceexpand format, sample count can be included with a | separator
        # ex: `dataset-split-{0000..9999}.tar|100000` for 9999 shards, covering 100,000 samples
        split = split.split('|')
        num_samples = None
        split_name = ''
        if len(split) > 1:
            num_samples = int(split[1])
        split = split[0]
        if '::' not in split:
            split_parts = split.split('-', 3)
            split_idx = len(split_parts) - 1
            if split_idx and 'splits' in info and split_parts[split_idx] in info['splits']:
                split_name = split_parts[split_idx]

        split_filenames = expand_urls(split)
        if split_name:
            split_info = info['splits'][split_name]
            if not num_samples:
                _fc = {f: c for f, c in zip(split_info['filenames'], split_info['shard_lengths'])}
                num_samples = sum(_fc[f] for f in split_filenames)
                split_info['filenames'] = tuple(_fc.keys())
                split_info['shard_lengths'] = tuple(_fc.values())
                split_info['num_samples'] = num_samples
            split_info = _info_convert(split_info)
        else:
            split_info = SplitInfo(
                name=split_name,
                num_samples=num_samples,
                filenames=split_filenames,
            )
    else:
        if 'splits' not in info or split not in info['splits']:
            raise RuntimeError(f"split {split} not found in info ({info.get('splits', {}).keys()})")
        split = split
        split_info = info['splits'][split]
        split_info = _info_convert(split_info)

    return split_info


class WdsTargetKeyError(ValueError):
    """The configured target key cannot be resolved for a sample, a dataset / config error rather than transient."""


def log_and_continue(exn):
    """Call in an exception handler to ignore exceptions, issue a warning, and continue."""
    _logger.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    # NOTE: try force an exit on errors that are clearly code / config and not transient
    if isinstance(exn, (TypeError, WdsTargetKeyError)):
        raise exn
    return True


def _decode(
        sample,
        image_key='jpg',
        image_mode='RGB',
        target_key=None,
        alt_label='',
        want_input: bool = True,
        want_target: bool = True,
        want_filename: bool = False,
        filename_key: Optional[str] = None,
        extra_columns: Sequence[str] = (),
        for_filenames: bool = False,
        class_to_idx: Optional[Dict[Any, Any]] = None,
):
    """ Custom sample decode
    * decode and convert PIL Image (when want_input is True)
    * resolve the target: the .cls byte string as an int when no key is set, otherwise from the json sidecar,
      either the target_key (or the split's alt_label) field holding an int, or a list (class indices, or a
      multi-hot vector under the 'multihot' target format) passed through for the target transform,
      or a tuple of binary field names whose on (> 0) fields form the multi-label index list
    * resolve sample filename and extra columns (json sidecar takes precedence over direct tar members)
    """
    meta = None
    meta_loaded = False

    def _get_meta():
        nonlocal meta, meta_loaded
        if not meta_loaded:
            meta_loaded = True
            if 'json' in sample and sample['json'] is not None:
                try:
                    parsed = json.loads(sample['json'])
                except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
                    raise WdsTargetKeyError(
                        f"ReaderWds: invalid json sidecar in sample '{sample.get('__key__')}': {e}"
                    ) from e
                if not isinstance(parsed, dict):
                    raise WdsTargetKeyError(
                        f"ReaderWds: expected JSON object in sidecar of sample '{sample.get('__key__')}', "
                        f'got {type(parsed).__name__}.'
                    )
                meta = parsed
        return meta

    if not want_target:
        target = -1
    elif (json_key := target_key or alt_label):
        # targets are encoded in json metadata, missing sidecar / key is a hard error (see log_and_continue)
        multi_field = isinstance(json_key, (tuple, list))
        keys = tuple(json_key) if multi_field else (json_key,)
        meta_dict = _get_meta()
        if meta_dict is None:
            raise WdsTargetKeyError(
                f"Target key(s) {list(keys)} require a json sidecar, sample '{sample.get('__key__')}' has none.")
        missing = [key for key in keys if not has_field(meta_dict, key)]
        if missing:
            raise WdsTargetKeyError(
                f"Target key(s) {missing} not found in the json sidecar of sample '{sample.get('__key__')}', "
                f"available keys: {sorted(meta_dict)}.")
        if multi_field:
            target = multi_field_target(meta_dict, keys)
        else:
            target = get_field(meta_dict, json_key)
            if isinstance(target, (list, tuple)):
                target = list(target)  # index list or multi-hot vector, values left for the target transform
            elif isinstance(target, str) and class_to_idx is not None and target in class_to_idx:
                pass  # literal string class name mapped via class_to_idx in __iter__
            else:
                try:
                    target = int(target)
                except (ValueError, TypeError) as e:
                    if not (isinstance(target, str) and class_to_idx is not None):
                        raise WdsTargetKeyError(
                            f"ReaderWds: invalid target {target!r} for key '{json_key}' in sample "
                            f"'{sample.get('__key__')}'."
                        ) from e
                else:
                    if target < 0:
                        # skipped labels currently encoded as -1, may change to a null/None value
                        return None
    else:
        target = int(sample['cls'])

    img = None
    if want_input:
        raw_img = getfirst(sample, image_key)
        with io.BytesIO(raw_img) as b:
            img = Image.open(b)
            img.load()
        if image_mode:
            img = img.convert(image_mode)

    if not want_filename and not extra_columns and not for_filenames:
        return dict(image=img, target=target)

    sample_ctx = f"in sample '{sample.get('__key__')}'"

    def _lookup_field(key: str, kind: str) -> Tuple[Any, bool]:
        meta_dict = _get_meta()
        if meta_dict is not None and has_field(meta_dict, key):
            return get_field(meta_dict, key), True
        if '/' not in key and key in sample:
            return sample[key], False
        avail = sorted(set(sample.keys()) | (set(meta_dict.keys()) if meta_dict else set()))
        raise WdsTargetKeyError(f"ReaderWds: {kind} '{key}' not found {sample_ctx}, available fields: {avail}.")

    resolved_filename: Optional[str] = None
    if want_filename:
        if filename_key is not None:
            raw_name, _ = _lookup_field(filename_key, 'filename_key')
            try:
                resolved_filename = normalize_filename_value(raw_name, filename_key, 'ReaderWds', context=sample_ctx)
            except ValueError as e:
                raise WdsTargetKeyError(str(e)) from e
            if resolved_filename is None:
                raise WdsTargetKeyError(
                    f"ReaderWds: filename_key '{filename_key}' ({sample_ctx}) is missing or empty."
                )
        else:
            try:
                resolved_filename = normalize_filename_value(
                    sample.get('__key__'), '__key__', 'ReaderWds', context=sample_ctx
                )
            except ValueError as e:
                raise WdsTargetKeyError(str(e)) from e
            if resolved_filename is None:
                raise WdsTargetKeyError(
                    f'ReaderWds: could not resolve sample filename; available fields: {sorted(sample.keys())}. '
                    f"Specify filename_key=... or omit 'filename' from columns."
                )

    extras: Optional[Dict[str, Any]] = None
    if extra_columns:
        extras = {}
        for col in extra_columns:
            val, from_json = _lookup_field(col, 'column')
            if not from_json and isinstance(val, bytes):
                try:
                    val = val.decode('utf-8')
                except UnicodeDecodeError:
                    pass
            extras[col] = val

    legacy_filename = None
    if for_filenames and 'filename' in sample and sample['filename'] is not None:
        raw_fn = sample['filename']
        legacy_filename = raw_fn.decode('utf-8', errors='replace') if isinstance(raw_fn, bytes) else str(raw_fn)

    return dict(
        image=img,
        target=target,
        json=sample.get('json', None),
        __key__=sample.get('__key__'),
        resolved_filename=resolved_filename,
        legacy_filename=legacy_filename,
        extras=extras,
    )


def pytorch_worker_seed():
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour the seed already created for pytorch dataloader workers if it exists
        return worker_info.seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


if wds is not None:
    # conditional to avoid mandatory wds import (via inheritance of wds.PipelineStage)

    class detshuffle2(wds.PipelineStage):
        def __init__(
                self,
                bufsize=1000,
                initial=100,
                seed=0,
                epoch=-1,
        ):
            self.bufsize = bufsize
            self.initial = initial
            self.seed = seed
            self.epoch = epoch

        def run(self, src):
            if isinstance(self.epoch, SharedCount):
                epoch = self.epoch.value
            else:
                # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
                # situation as different workers may wrap at different times (or not at all).
                self.epoch += 1
                epoch = self.epoch

            if self.seed < 0:
                seed = pytorch_worker_seed() + epoch
            else:
                seed = self.seed + epoch
            # _logger.info(f'shuffle seed: {self.seed}, {seed}, epoch: {epoch}')  # FIXME temporary
            rng = random.Random(seed)
            return _shuffle(src, self.bufsize, self.initial, rng)

else:
    detshuffle2 = None


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=True,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls = wds.shardlists.expand_urls(urls)
        self.urls = urls
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = pytorch_worker_seed if worker_seed is None else worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedCount):
            epoch = self.epoch.value
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch

        if self.deterministic:
            # reset seed w/ epoch if deterministic, worker seed should be deterministic due to arg.seed
            self.rng = random.Random(self.worker_seed() + epoch)

        for _ in range(self.nshards):
            index = self.rng.randint(0, len(self.urls) - 1)
            yield dict(url=self.urls[index])


class ReaderWds(Reader):
    def __init__(
            self,
            root: str,
            name: Optional[str] = None,
            split: str = 'train',
            is_training: bool = False,
            num_samples: Optional[int] = None,
            batch_size: int = 1,
            repeats: int = 0,
            seed: int = 42,
            class_map: Optional[dict] = None,
            input_key: str = 'jpg;png;webp',
            input_img_mode: str = 'RGB',
            target_key: Optional[str] = None,
            target_format: Optional[str] = None,
            target_img_mode: str = '',
            filename_key: Optional[str] = None,
            sample_shuffle_size: Optional[int] = None,
            sample_initial_size: Optional[int] = None,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_basename: bool = False,
    ):
        super().__init__(
            columns=columns,
            filename_key=filename_key,
            filename_basename=filename_basename,
        )
        if wds is None:
            raise RuntimeError(
                'Please install webdataset 0.2.x package `pip install git+https://github.com/webdataset/webdataset`.')
        self.root = root
        self.is_training = is_training
        self.batch_size = batch_size
        self.repeats = repeats
        self.common_seed = seed  # a seed that's fixed across all worker / distributed instances
        self.shard_shuffle_size = 500
        self.sample_shuffle_size = sample_shuffle_size or SAMPLE_SHUFFLE_SIZE
        self.sample_initial_size = sample_initial_size or SAMPLE_INITIAL_SIZE

        if target_key is not None and (not isinstance(target_key, str) or not target_key):
            raise ValueError("'target_key' must be a non-empty string when specified.")
        self.input_key = input_key
        self.input_img_mode = input_img_mode
        self.has_targets = self.want_target
        self.target_key = target_key if self.has_targets else None
        self.target_keys = parse_target_keys(target_key) if self.has_targets else None
        self.dense_target = (
            check_target_format(target_format, self.target_keys) == 'multihot' if self.has_targets else False
        )
        self.key_ext = '.JPEG'  # extension to add to key for original filenames (DS specific, default ImageNet)

        self.info = _load_info(self.root)
        self.split_info = _parse_split_info(split, self.info, self.root)
        raw_num_samples = num_samples if num_samples is not None else self.split_info.num_samples
        if raw_num_samples is not None and raw_num_samples < 0:
            raise ValueError(f"'num_samples' must be non-negative, got {raw_num_samples}.")
        self.num_samples = raw_num_samples or None
        if is_training and self.num_samples is None:
            raise RuntimeError('Invalid split definition, num_samples not specified in train mode.')
        self.remap_class = False
        if self.has_targets:
            source_classes = multi_field_class_to_idx(self.target_keys) if self.target_keys else {}
            self._source_names = {index: name for name, index in source_classes.items()}
            if class_map:
                self.class_to_idx = load_class_map(class_map)
                self.remap_class = True
            else:
                self.class_to_idx = source_classes
        else:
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
        self.worker_seed = seed  # seed unique to each worker instance
        self.num_workers = 1
        self.global_worker_id = 0
        self.global_num_workers = 1
        self.init_count = 0
        self.epoch_count = SharedCount()

        # DataPipeline is lazy init, the majority of WDS DataPipeline could be init here, BUT, shuffle seed
        # is not handled in manner where it can be deterministic for each worker AND initialized up front
        self.ds = None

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

    def _lazy_init(self):
        """ Lazily initialize worker (in worker processes)
        """
        if self.worker_info is None:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                self.worker_info = worker_info
                self.worker_id = worker_info.id
                self.worker_seed = worker_info.seed
                self.num_workers = worker_info.num_workers
            self.global_num_workers = self.dist_num_replicas * self.num_workers
            self.global_worker_id = self.dist_rank * self.num_workers + self.worker_id

        # init data pipeline
        abs_shard_filenames = [os.path.join(self.root, f) for f in self.split_info.filenames]
        num_shards = len(abs_shard_filenames)
        use_with_epoch = self.is_training or (self.dist_num_replicas > 1 and self.num_samples is not None)
        if self.global_num_workers > 1 and num_shards < self.global_num_workers:
            msg = (
                f'WebDataset split {self.split_info.name or "<stream>"} has {num_shards} shard(s) across '
                f'{self.global_num_workers} global worker(s), so {self.global_num_workers - num_shards} worker(s) '
                f'receive no shards.'
            )
            if use_with_epoch:
                raise RuntimeError(
                    msg + ' Reduce the number of loader workers to at most the shard count or reshard the dataset.'
                )
            _logger.warning(msg + ' Those workers will be idle.')
        pipeline = [wds.SimpleShardList(abs_shard_filenames)]
        # at this point we have an iterator over all the shards
        if self.is_training:
            pipeline.extend([
                detshuffle2(
                    self.shard_shuffle_size,
                    seed=self.common_seed,
                    epoch=self.epoch_count,
                ),
                self._split_by_node_and_worker,
                # at this point, we have an iterator over the shards assigned to each worker
                wds.tarfile_to_samples(handler=log_and_continue),
                wds.shuffle(
                    bufsize=self.sample_shuffle_size,
                    initial=self.sample_initial_size,
                    rng=random.Random(self.worker_seed) # this is why we lazy-init whole DataPipeline
                ),
            ])
        else:
            pipeline.extend([
                self._split_by_node_and_worker,
                # at this point, we have an iterator over the shards assigned to each worker
                wds.tarfile_to_samples(handler=log_and_continue),
            ])
        pipeline.extend([
            wds.map(
                partial(
                    _decode,
                    image_key=self.input_key,
                    image_mode=self.input_img_mode,
                    target_key=self.target_keys or self.target_key,
                    alt_label=self.split_info.alt_label,
                    want_input=self.want_input,
                    want_target=self.has_targets,
                    want_filename=self.want_filename,
                    filename_key=self.filename_key,
                    extra_columns=self.extra_columns,
                    class_to_idx=self.class_to_idx if self.remap_class else None,
                ),
                handler=log_and_continue,
            ),
        ])
        self.ds = wds.DataPipeline(*pipeline)

    def _split_by_node_and_worker(self, src):
        if self.global_num_workers > 1:
            for s in islice(src, self.global_worker_id, None, self.global_num_workers):
                yield s
        else:
            for s in src:
                yield s

    def _num_samples_per_worker(self):
        if self.num_samples is None:
            raise TypeError('This WebDataset stream has no known length.')
        num_worker_samples = (
            max(1, self.repeats) * self.num_samples / max(self.global_num_workers, self.dist_num_replicas)
        )
        if self.is_training or self.dist_num_replicas > 1:
            num_worker_samples = math.ceil(num_worker_samples)
        if self.is_training:
            num_worker_samples = math.ceil(num_worker_samples / self.batch_size) * self.batch_size
        return int(num_worker_samples)

    def __iter__(self):
        if self.ds is None:
            self._lazy_init()

        use_with_epoch = self.is_training or (self.dist_num_replicas > 1 and self.num_samples is not None)
        if use_with_epoch:
            # NOTE: doing distributed validation w/ WDS is messy, hard to meet constraints that
            # same # of batches needed across all replicas w/ seeing each sample once.
            # with_epoch() is simple but could miss a shard's worth of samples in some workers,
            # and duplicate in others. Best to keep num DL workers low and a divisor of #val shards.
            ds = self.ds.with_epoch(self._num_samples_per_worker())
            num_repeats = 1
        else:
            ds = self.ds
            num_repeats = max(1, self.repeats)

        for _ in range(num_repeats):
            for sample in ds:
                target = sample['target']
                if self.has_targets and self.remap_class:
                    try:
                        target = remap_target(target, self.class_to_idx, self._source_names, dense=self.dense_target)
                    except KeyError as e:
                        key_desc = self.target_key or self.split_info.alt_label or 'cls'
                        split_ctx = f" (split='{self.split_info.name}')" if self.split_info.name else ''
                        raise ValueError(
                            f"Label {e.args[0]!r} for key '{key_desc}' in WebDataset '{self.root}'{split_ctx} "
                            f'not found in class_map.'
                        ) from e
                if self.columns is not None:
                    yield self._build_sample_dict(
                        input_val=sample['image'],
                        target_val=target,
                        filename_val=sample.get('resolved_filename'),
                        extras=sample.get('extras'),
                    )
                else:
                    yield sample['image'], target

    def __len__(self):
        num_samples = self._num_samples_per_worker() * self.num_workers
        return num_samples

    def _filename(self, index, basename=False, absolute=False):
        raise NotImplementedError('Filename lookup by index is not supported for streaming datasets.')

    def filenames(self, basename=False, absolute=False):
        """Return all filenames in dataset, overrides base."""
        warn_streaming_filenames()
        abs_shard_filenames = [os.path.join(self.root, f) for f in self.split_info.filenames]
        ds = wds.DataPipeline(
            wds.SimpleShardList(abs_shard_filenames),
            wds.tarfile_to_samples(handler=log_and_continue),
            wds.map(
                partial(
                    _decode,
                    image_key=self.input_key,
                    image_mode=self.input_img_mode,
                    want_input=False,
                    want_target=False,
                    want_filename=self.filename_key is not None,
                    filename_key=self.filename_key,
                    for_filenames=True,
                ),
                handler=log_and_continue,
            ),
        )

        names = []
        for sample in ds:
            if self.filename_key is not None and sample.get('resolved_filename') is not None:
                name = sample['resolved_filename']
            elif sample.get('legacy_filename') is not None:
                name = sample['legacy_filename']
                if basename:
                    name = os.path.basename(name)
            elif sample.get('__key__'):
                name = sample['__key__'] + self.key_ext
                if basename:
                    name = os.path.basename(name)
            else:
                raise ValueError('ReaderWds: no supported name field present in sample.')
            names.append(name)
            if self.num_samples and len(names) >= self.num_samples:
                break  # safety for ds.repeat() case
        return names
