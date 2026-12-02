""" Dataset Factory

Hacked together by / Copyright 2021, Ross Wightman
"""
import os
import re
from typing import Optional

from torchvision.datasets import CIFAR100, CIFAR10, MNIST, KMNIST, FashionMNIST, ImageFolder
try:
    from torchvision.datasets import Places365
    has_places365 = True
except ImportError:
    has_places365 = False
try:
    from torchvision.datasets import INaturalist
    has_inaturalist = True
except ImportError:
    has_inaturalist = False
try:
    from torchvision.datasets import QMNIST
    has_qmnist = True
except ImportError:
    has_qmnist = False
try:
    from torchvision.datasets import ImageNet
    has_imagenet = True
except ImportError:
    has_imagenet = False

from .dataset import IterableImageDataset, ImageDataset, TorchvisionDataset, _validate_torchvision_columns
from .readers.reader_factory import _check_dataset_info_supported, _parse_reader_name

_TORCH_BASIC_DS = dict(
    cifar10=CIFAR10,
    cifar100=CIFAR100,
    mnist=MNIST,
    kmnist=KMNIST,
    fashion_mnist=FashionMNIST,
)
_TRAIN_SYNONYM = dict(train=None, training=None)
_EVAL_SYNONYM = dict(val=None, valid=None, validation=None, eval=None, evaluation=None)
_SPLIT_EXPR_RE = re.compile(r'\[[^\]]*\]|\S\s*\+\s*\S')


def _is_train_split(split: str, name: str) -> bool:
    if split in _TRAIN_SYNONYM:
        return True
    if split == 'test' or split in _EVAL_SYNONYM:
        return False
    raise ValueError(
        f"Unsupported split '{split}' for torch/{name}. "
        f"Expected one of: {', '.join((*_TRAIN_SYNONYM, 'test', *_EVAL_SYNONYM))}."
    )


def _search_split(root: str, split: str) -> str:
    # look for sub-folder with name of split in root and use that if it exists
    if not split:
        return root
    try_root = os.path.join(root, split)
    if os.path.exists(try_root):
        return try_root
    if _SPLIT_EXPR_RE.search(split):
        raise ValueError(
            f"Unsupported split '{split}' for folder dataset. "
            f"Split slice/join notation is only supported by TFDS and Hugging Face datasets."
        )

    def _try(syn):
        for s in syn:
            try_root = os.path.join(root, s)
            if os.path.exists(try_root):
                return try_root
        return root
    if split in _TRAIN_SYNONYM:
        root = _try(_TRAIN_SYNONYM)
    elif split in _EVAL_SYNONYM:
        root = _try(_EVAL_SYNONYM)
    return root


def create_dataset(
        name: str,
        root: Optional[str] = None,
        split: str = 'validation',
        search_split: bool = True,
        class_map: dict = None,
        load_bytes: bool = False,
        is_training: bool = False,
        download: bool = False,
        batch_size: int = 1,
        num_samples: Optional[int] = None,
        seed: int = 42,
        repeats: int = 0,
        input_img_mode: str = 'RGB',
        trust_remote_code: bool = False,
        **kwargs,
):
    """ Dataset factory method

    In parentheses after each arg are the type of dataset supported for each arg, one of:
      * Folder - default, timm folder (or tar) based ImageDataset
      * JSONL - local folder with ``metadata.jsonl`` (or ``<split>.jsonl``) sidecar annotations
      * Torch - torchvision based datasets
      * HFDS - Hugging Face Datasets
      * HFIDS - Hugging Face Datasets Iterable (streaming mode, with IterableDataset)
      * TFDS - Tensorflow-datasets wrapper in IterabeDataset interface via IterableImageDataset
      * WDS - Webdataset
      * All - any of the above

    Args:
        name: Dataset name, empty is okay for folder based datasets. The prefix (e.g. `hfds/`, `jsonl/`) is
            case-insensitive, the remainder is passed through as-is (case-sensitive) except for `torch/` names.
        root: Root folder of dataset (All)
        split: Dataset split (All)
        search_split: Search for split specific child fold from root so one can specify
            `imagenet/` instead of `/imagenet/val`, etc on cmd line / config. (Folder, JSONL, Torch)
        class_map: Specify class -> index mapping via text/json/pkl file or dict (Folder, JSONL, HFDS, HFIDS, TFDS, WDS)
        load_bytes: Load data, return images as undecoded bytes (Folder, JSONL, HFDS)
        download: Download dataset if not present and supported (HFIDS, TFDS, Torch)
        is_training: Create dataset in train mode, this is different from the split.
            For Iterable / TDFS it enables shuffle, ignored for other datasets. (TFDS, WDS, HFIDS)
        batch_size: Batch size hint for iterable datasets (TFDS, WDS, HFIDS)
        seed: Seed for iterable datasets (TFDS, WDS, HFIDS)
        repeats: Dataset repeats per iteration i.e. epoch (TFDS, WDS, HFIDS)
        input_img_mode: Input image color conversion mode e.g. 'RGB', 'L' (All)
        trust_remote_code: Trust remote code in Hugging Face Datasets if True (HFDS, HFIDS)
        **kwargs: Other args to pass through to underlying Dataset and/or Reader classes

    Returns:
        Dataset object
    """
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    # only the prefix is case-insensitive, the rest of the name is passed through as-is except for torch
    prefix, _ = _parse_reader_name(name)
    raw_dataset_info = kwargs.get('dataset_info')
    _check_dataset_info_supported(prefix, raw_dataset_info)
    if prefix != 'jsonl' and (raw_dataset_info is False or raw_dataset_info == ''):
        kwargs.pop('dataset_info', None)
    raw_target_key = kwargs.get('target_key')
    target_disabled = raw_target_key is False or raw_target_key == ''
    if prefix == 'torch' and target_disabled:
        kwargs.pop('target_key', None)
    if prefix == 'torch':
        columns = kwargs.pop('columns', None)
        filename_key = kwargs.pop('filename_key', None)
        filename_basename = kwargs.pop('filename_basename', False)
        additional_features = kwargs.pop('additional_features', None)
        _validate_torchvision_columns(
            columns=columns,
            filename_key=filename_key,
            additional_features=additional_features,
            target_disabled=target_disabled,
        )
        transform = kwargs.pop('transform', None)
        target_transform = kwargs.pop('target_transform', None)
        name = name.split('/', 2)[-1].lower()
        torch_kwargs = dict(root=root, download=download, **kwargs)
        if name in _TORCH_BASIC_DS:
            ds_class = _TORCH_BASIC_DS[name]
            use_train = _is_train_split(split, name)
            ds = ds_class(train=use_train, **torch_kwargs)
        elif name == 'inaturalist' or name == 'inat':
            assert has_inaturalist, 'Please update to PyTorch 1.10, torchvision 0.11+ for Inaturalist'
            target_type = 'full'
            split_split = split.split('/')
            if len(split_split) > 1:
                target_type = split_split[0].split('_')
                if len(target_type) == 1:
                    target_type = target_type[0]
                split = split_split[-1]
            if split in _TRAIN_SYNONYM:
                split = '2021_train'
            elif split in _EVAL_SYNONYM:
                split = '2021_valid'
            ds = INaturalist(version=split, target_type=target_type, **torch_kwargs)
        elif name == 'places365':
            assert has_places365, 'Please update to a newer PyTorch and torchvision for Places365 dataset.'
            if split in _TRAIN_SYNONYM:
                split = 'train-standard'
            elif split in _EVAL_SYNONYM:
                split = 'val'
            ds = Places365(split=split, **torch_kwargs)
        elif name == 'qmnist':
            assert has_qmnist, 'Please update to a newer PyTorch and torchvision for QMNIST dataset.'
            use_train = _is_train_split(split, name)
            ds = QMNIST(train=use_train, **torch_kwargs)
        elif name == 'imagenet':
            torch_kwargs.pop('download')
            assert has_imagenet, 'Please update to a newer PyTorch and torchvision for ImageNet dataset.'
            if split in _EVAL_SYNONYM:
                split = 'val'
            ds = ImageNet(split=split, **torch_kwargs)
        elif name == 'image_folder' or name == 'folder':
            # in case torchvision ImageFolder is preferred over timm ImageDataset for some reason
            if search_split and os.path.isdir(root):
                # look for split specific sub-folder in root
                root = _search_split(root, split)
            ds = ImageFolder(root, **kwargs)
        else:
            assert False, f"Unknown torchvision dataset {name}"
        ds = TorchvisionDataset(
            ds,
            input_img_mode=input_img_mode,
            transform=transform,
            target_transform=target_transform,
            columns=columns,
            filename_key=filename_key,
            filename_basename=filename_basename,
            additional_features=additional_features,
        )
    elif prefix == 'hfds':
        ds = ImageDataset(
            root,
            reader=name,
            split=split,
            class_map=class_map,
            load_bytes=load_bytes,
            input_img_mode=input_img_mode,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    elif prefix == 'hfids':
        ds = IterableImageDataset(
            root,
            reader=name,
            split=split,
            class_map=class_map,
            is_training=is_training,
            download=download,
            batch_size=batch_size,
            num_samples=num_samples,
            repeats=repeats,
            seed=seed,
            input_img_mode=input_img_mode,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    elif prefix == 'tfds':
        ds = IterableImageDataset(
            root,
            reader=name,
            split=split,
            class_map=class_map,
            is_training=is_training,
            download=download,
            batch_size=batch_size,
            num_samples=num_samples,
            repeats=repeats,
            seed=seed,
            input_img_mode=input_img_mode,
            **kwargs
        )
    elif prefix == 'wds':
        ds = IterableImageDataset(
            root,
            reader=name,
            split=split,
            class_map=class_map,
            is_training=is_training,
            batch_size=batch_size,
            num_samples=num_samples,
            repeats=repeats,
            seed=seed,
            input_img_mode=input_img_mode,
            **kwargs
        )
    elif prefix == 'jsonl':
        ds = ImageDataset(
            root,
            reader=name,
            split=split,
            class_map=class_map,
            load_bytes=load_bytes,
            input_img_mode=input_img_mode,
            search_split=search_split,
            **kwargs,
        )
    else:
        # FIXME support more advance split cfg for ImageFolder/Tar datasets in the future
        if search_split and os.path.isdir(root):
            # look for split specific sub-folder in root
            root = _search_split(root, split)
        ds = ImageDataset(
            root,
            reader=name,
            class_map=class_map,
            load_bytes=load_bytes,
            input_img_mode=input_img_mode,
            **kwargs,
        )
    return ds
