""" Quick n Simple Image Folder, Tarfile based DataSet

Hacked together by / Copyright 2019, Ross Wightman
"""
import copy
import io
import logging
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.utils.data as data
from PIL import Image
from torchvision.datasets import CIFAR10, DatasetFolder, MNIST

from .readers import create_reader
from .readers.reader import RESERVED_COLUMNS, normalize_columns, warn_streaming_filenames

_logger = logging.getLogger(__name__)


# max consecutive samples that fail to load (skipped w/ a warning) before raising
_ERROR_RETRY = int(os.environ.get('TIMM_DATASET_MAX_RETRIES') or 10)


class ImageDataset(data.Dataset):

    def __init__(
            self,
            root,
            reader=None,
            split='train',
            class_map=None,
            load_bytes=False,
            input_img_mode='RGB',
            transform=None,
            target_transform=None,
            additional_features=None,
            **kwargs,
    ):
        if reader is None or isinstance(reader, str):
            reader = create_reader(
                reader or '',
                root=root,
                split=split,
                class_map=class_map,
                additional_features=additional_features,
                **kwargs,
            )
        self.reader = reader
        self.load_bytes = load_bytes
        self.input_img_mode = input_img_mode
        self.transform = transform
        self.target_transform = target_transform
        self.additional_features = additional_features
        self._max_retries = _ERROR_RETRY

    def _decode_image(self, raw_input):
        if isinstance(raw_input, Image.Image):
            if self.input_img_mode:
                return raw_input.convert(self.input_img_mode)
            raw_input.load()
            return raw_input
        try:
            if self.load_bytes:
                return raw_input.read()
            img = Image.open(raw_input)
            if self.input_img_mode:
                img = img.convert(self.input_img_mode)  # decodes pixels, so decode errors are skipped
            else:
                img.load()
            return img
        finally:
            if hasattr(raw_input, 'close'):
                raw_input.close()

    def _transform_target(self, target):
        if target is None:
            return -1
        if self.target_transform is not None:
            return self.target_transform(target)
        return target

    def __getitem__(self, index):
        if not getattr(self.reader, 'want_input', True):
            sample = dict(self.reader[index])
            if 'target' in sample:
                sample['target'] = self._transform_target(sample['target'])
            return sample

        for _ in range(self._max_retries):
            try:
                raw_sample = self.reader[index]
                if isinstance(raw_sample, dict):
                    sample = dict(raw_sample)
                    if 'input' in sample:
                        sample['input'] = self._decode_image(sample['input'])
                else:
                    raw_input, target, *features = raw_sample
                    img = self._decode_image(raw_input)
                break
            except (IOError, OSError) as e:  # be specific
                _logger.warning(f'Skipped sample (index {index}). {e}')
                index = (index + 1) % len(self.reader)
        else:
            raise RuntimeError(f"Failed to load {self._max_retries} consecutive samples")

        if isinstance(raw_sample, dict):
            if 'input' in sample and self.transform is not None:
                sample['input'] = self.transform(sample['input'])
            if 'target' in sample:
                sample['target'] = self._transform_target(sample['target'])
            return sample

        if self.transform is not None:
            img = self.transform(img)
        target = self._transform_target(target)
        if self.additional_features is None:
            return img, target
        return img, target, *features

    def __len__(self):
        return len(self.reader)

    def filename(self, index, basename=False, absolute=False):
        return self.reader.filename(index, basename, absolute)

    def filenames(self, basename=False, absolute=False):
        """Return filenames in static dataset index order (use ``columns=('input', 'filename')`` with DataLoader)."""
        return self.reader.filenames(basename, absolute)


class IterableImageDataset(data.IterableDataset):

    def __init__(
            self,
            root,
            reader=None,
            split='train',
            class_map=None,
            is_training=False,
            batch_size=1,
            num_samples=None,
            seed=42,
            repeats=0,
            download=False,
            input_img_mode='RGB',
            input_key=None,
            target_key=None,
            transform=None,
            target_transform=None,
            max_steps=None,
            **kwargs,
    ):
        assert reader is not None
        if isinstance(reader, str):
            self.reader = create_reader(
                reader,
                root=root,
                split=split,
                class_map=class_map,
                is_training=is_training,
                batch_size=batch_size,
                num_samples=num_samples,
                seed=seed,
                repeats=repeats,
                download=download,
                input_img_mode=input_img_mode,
                input_key=input_key,
                target_key=target_key,
                **kwargs,
            )
        else:
            self.reader = reader
        self.transform = transform
        self.target_transform = target_transform
        del max_steps

    def _transform_target(self, target):
        if target is None:
            return -1
        if self.target_transform is not None:
            return self.target_transform(target)
        return target

    def __iter__(self):
        for item in self.reader:
            if isinstance(item, dict):
                sample = dict(item)
                if 'input' in sample and self.transform is not None:
                    sample['input'] = self.transform(sample['input'])
                if 'target' in sample:
                    sample['target'] = self._transform_target(sample['target'])
                yield sample
            else:
                img, target = item
                if self.transform is not None:
                    img = self.transform(img)
                target = self._transform_target(target)
                yield img, target

    def __len__(self):
        return len(self.reader)

    def set_epoch(self, count):
        # TFDS and WDS need external epoch count for deterministic cross process shuffle
        if hasattr(self.reader, 'set_epoch'):
            self.reader.set_epoch(count)

    def set_loader_cfg(
            self,
            num_workers: Optional[int] = None,
    ):
        # TFDS and WDS readers need # workers for correct # samples estimate before loader processes created
        if hasattr(self.reader, 'set_loader_cfg'):
            self.reader.set_loader_cfg(num_workers=num_workers)

    def filename(self, index, basename=False, absolute=False):
        raise NotImplementedError('Filename lookup by index is not supported for streaming datasets.')

    def filenames(self, basename=False, absolute=False):
        warn_streaming_filenames()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            return self.reader.filenames(basename, absolute)


class AugMixDataset(torch.utils.data.Dataset):
    """Dataset wrapper to perform AugMix or other clean/augmentation mixes"""

    def __init__(self, dataset, num_splits=2):
        self.augmentation = None
        self.normalize = None
        self.dataset = dataset
        if self.dataset.transform is not None:
            self._set_transforms(self.dataset.transform)
        self.num_splits = num_splits

    def _set_transforms(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, 'Expecting a tuple/list of 3 transforms'
        self.dataset.transform = x[0]
        self.augmentation = x[1]
        self.normalize = x[2]

    @property
    def transform(self):
        return self.dataset.transform

    @transform.setter
    def transform(self, x):
        self._set_transforms(x)

    def _normalize(self, x):
        return x if self.normalize is None else self.normalize(x)

    def __getitem__(self, i):
        item = self.dataset[i]  # all splits share the same dataset base transform
        if isinstance(item, dict):
            if 'input' not in item:
                raise ValueError("AugMixDataset requires 'input' in sample columns.")
            x = item['input']
            x_list = [self._normalize(x)]
            for _ in range(self.num_splits - 1):
                x_list.append(self._normalize(self.augmentation(x)))
            out = dict(item)
            out['input'] = tuple(x_list)
            return out
        x, y = item
        x_list = [self._normalize(x)]  # first split only normalizes (this is the 'clean' split)
        # run the full augmentation on the remaining splits
        for _ in range(self.num_splits - 1):
            x_list.append(self._normalize(self.augmentation(x)))
        return tuple(x_list), y

    def __len__(self):
        return len(self.dataset)


def _validate_torchvision_columns(
        columns: Optional[Union[str, Sequence[str]]] = None,
        filename_key: Optional[str] = None,
        additional_features: Any = None,
) -> Optional[Tuple[str, ...]]:
    if additional_features is not None:
        raise ValueError("torch/* datasets do not support 'additional_features'.")
    if filename_key is not None:
        raise ValueError("torch/* datasets do not support 'filename_key'.")
    cols = normalize_columns(columns)
    if cols is not None:
        if 'filename' in cols:
            raise ValueError(
                "torch/* datasets do not provide sample filenames; omit 'filename' from columns "
                '(or pass --no-filename).'
            )
        extra = [col for col in cols if col not in RESERVED_COLUMNS]
        if extra:
            raise ValueError(f'torch/* datasets do not support extra columns {extra}.')
    return cols


_SUBSET_FORWARD_ATTRS = ('classes', 'class_to_idx')


def _strip_dataset_transforms(dataset):
    """Return ``(clean_dataset, transform, target_transform)`` without mutating ``dataset`` in place."""
    if isinstance(dataset, data.Subset):
        inner, tf, ttf = _strip_dataset_transforms(dataset.dataset)
        if inner is dataset.dataset:
            return dataset, tf, ttf
        cloned_sub = copy.copy(dataset)
        cloned_sub.dataset = inner
        return cloned_sub, tf, ttf

    tf = getattr(dataset, 'transform', None)
    ttf = getattr(dataset, 'target_transform', None)
    # A joint transforms(image, target) belongs to the dataset and must run there.
    if tf is None and ttf is None:
        return dataset, None, None

    cloned = copy.copy(dataset)
    if hasattr(cloned, 'transform'):
        cloned.transform = None
    if hasattr(cloned, 'target_transform'):
        cloned.target_transform = None
    if hasattr(cloned, 'transforms'):
        cloned.transforms = None
    return cloned, tf, ttf


def _indexed_class_target(dataset: data.Dataset, index: int) -> Optional[int]:
    """Read a native scalar label without loading the image, including through standard subsets."""
    while type(dataset) is data.Subset:
        index = dataset.indices[index]
        dataset = dataset.dataset
    get_item = type(dataset).__getitem__
    if get_item is DatasetFolder.__getitem__:
        return dataset.samples[index][1]
    if get_item in (CIFAR10.__getitem__, MNIST.__getitem__):
        return int(dataset.targets[index])
    return None


class TorchvisionDataset(data.Dataset):
    """Wrap a torchvision dataset to apply ``input_img_mode``, transforms, and optional ``columns``."""

    def __init__(
            self,
            dataset: data.Dataset,
            input_img_mode: Optional[str] = 'RGB',
            transform=None,
            target_transform=None,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
            additional_features: Any = None,
    ):
        del filename_basename
        self.columns = _validate_torchvision_columns(
            columns=columns,
            filename_key=filename_key,
            additional_features=additional_features,
        )
        self.want_input = True if self.columns is None else ('input' in self.columns)
        self.want_target = True if self.columns is None else ('target' in self.columns)
        clean_dataset, inner_tf, inner_ttf = _strip_dataset_transforms(dataset)
        self.dataset = clean_dataset
        self.input_img_mode = input_img_mode
        self.transform = inner_tf if transform is None else transform
        self.target_transform = inner_ttf if target_transform is None else target_transform

    def __getattr__(self, name: str):
        if name == 'dataset' or (name.startswith('__') and name.endswith('__')) or 'dataset' not in self.__dict__:
            raise AttributeError(name)
        if isinstance(self.dataset, data.Subset):
            if name in _SUBSET_FORWARD_ATTRS:
                cur = self.dataset
                while isinstance(cur, data.Subset) and not hasattr(cur, name):
                    cur = cur.dataset
                return getattr(cur, name)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        if name in ('targets', 'samples', 'imgs') and (
                self.target_transform is not None or getattr(self.dataset, 'transforms', None) is not None
        ):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return getattr(self.dataset, name)

    def _process_item(self, item):
        img, target = item if isinstance(item, tuple) else (item, None)
        if self.want_input:
            if self.input_img_mode and isinstance(img, Image.Image) and img.mode != self.input_img_mode:
                img = img.convert(self.input_img_mode)
            if self.transform is not None:
                img = self.transform(img)
        if self.want_target:
            if target is None:
                target = -1
            elif self.target_transform is not None:
                target = self.target_transform(target)
        if self.columns is not None:
            sample: Dict[str, Any] = {}
            for col in self.columns:
                sample[col] = img if col == 'input' else target
            return sample
        return img, target

    def __getitem__(self, index):
        if isinstance(index, list):
            return self.__getitems__(index)
        if not self.want_input:
            target = _indexed_class_target(self.dataset, index)
            if target is not None:
                return self._process_item((None, target))
        return self._process_item(self.dataset[index])

    def __getitems__(self, indices: Sequence[int]):
        fetch_batch = getattr(self.dataset, '__getitems__', None)
        if self.want_input and callable(fetch_batch):
            return [self._process_item(item) for item in fetch_batch(list(indices))]
        return [self[i] for i in indices]

    def __len__(self) -> int:
        return len(self.dataset)

    def filename(self, index: int, basename: bool = False, absolute: bool = False) -> str:
        raise NotImplementedError('Filename lookup is not supported for torchvision datasets.')

    def filenames(self, basename: bool = False, absolute: bool = False):
        raise NotImplementedError('Filename lookup is not supported for torchvision datasets.')
