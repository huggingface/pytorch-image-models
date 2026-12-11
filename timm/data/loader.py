""" Loader Factory, Fast Collate, CUDA Prefetcher

Prefetcher and Fast Collate inspired by NVIDIA APEX example at
https://github.com/NVIDIA/apex/commit/d5e2bb4bdeedd27b1dfaf5bb2b24d6c000dee9be#diff-cf86c282ff7fba81fad27a559379d5bf

Hacked together by / Copyright 2019, Ross Wightman
"""
import logging
import random
from contextlib import suppress
from functools import partial
from itertools import repeat
from typing import Callable, Optional, Sequence, Tuple, Union

import torch
import torch.utils.data
from torch.utils.data import default_collate
import numpy as np

from .constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from .dataset import IterableImageDataset, ImageDataset
from .distributed_sampler import OrderedDistributedSampler, RepeatAugSampler
from .random_erasing import RandomErasing
from .mixup import FastCollateMixup
from .scheduled_sampler import ScheduledBatchSampler, ScheduledTransformDataset
from .transform_backends import TransformBackend, TransformBackendKind, get_backend
from .transforms_factory import create_transform

_logger = logging.getLogger(__name__)


def fast_collate(batch):
    """Collate uint8 images with scalar class indices or dense target tensors."""
    assert isinstance(batch[0], tuple)
    batch_size = len(batch)
    targets = default_collate([b[1] for b in batch])
    if targets.ndim == 1:
        targets = targets.long()  # scalar class indices, whatever the source dtype (int, bool, float)
    if isinstance(batch[0][0], tuple):
        # This branch 'deinterleaves' and flattens tuples of input tensors into one tensor ordered by position
        # such that all tuple of position n will end up in a torch.split(tensor, batch_size) in nth position
        is_np = isinstance(batch[0][0][0], np.ndarray)
        inner_tuple_size = len(batch[0][0])
        flattened_batch_size = batch_size * inner_tuple_size
        targets = targets.repeat((inner_tuple_size,) + (1,) * (targets.ndim - 1))
        tensor = torch.zeros((flattened_batch_size, *batch[0][0][0].shape), dtype=torch.uint8)
        for i in range(batch_size):
            assert len(batch[i][0]) == inner_tuple_size  # all input tensor tuples must be same length
            for j in range(inner_tuple_size):
                if is_np:
                    tensor[i + j * batch_size] += torch.from_numpy(batch[i][0][j])
                else:
                    tensor[i + j * batch_size] += batch[i][0][j]
        return tensor, targets
    elif isinstance(batch[0][0], np.ndarray):
        assert len(targets) == batch_size
        tensor = torch.zeros((batch_size, *batch[0][0].shape), dtype=torch.uint8)
        for i in range(batch_size):
            tensor[i] += torch.from_numpy(batch[i][0])
        return tensor, targets
    elif isinstance(batch[0][0], torch.Tensor):
        assert len(targets) == batch_size
        tensor = torch.zeros((batch_size, *batch[0][0].shape), dtype=torch.uint8)
        for i in range(batch_size):
            tensor[i].copy_(batch[i][0])
        return tensor, targets
    else:
        assert False


def adapt_to_chs(x, n):
    if not isinstance(x, (tuple, list)):
        x = tuple(repeat(x, n))
    elif len(x) != n:
        x_mean = np.mean(x).item()
        x = (x_mean,) * n
        _logger.warning(f'Pretrained mean/std different shape than model, using avg value {x}.')
    else:
        assert len(x) == n, 'normalization stats must match image channels'
    return x


class PrefetchLoader:
    """Prefetch batches to the device on a side stream and normalize them there.

    The transfer of the next batch overlaps the consumer's work on the current one. Batches must
    be consumed on the stream that is current when the iterator is advanced.
    """

    def __init__(
            self,
            loader: torch.utils.data.DataLoader,
            mean: Tuple[float, ...] = IMAGENET_DEFAULT_MEAN,
            std: Tuple[float, ...] = IMAGENET_DEFAULT_STD,
            channels: int = 3,
            device: torch.device = torch.device('cuda'),
            img_dtype: Optional[torch.dtype] = None,
            fp16: bool = False,
            re_prob: float = 0.,
            re_mode: str = 'const',
            re_count: int = 1,
            re_num_splits: int = 0,
    ):
        mean = adapt_to_chs(mean, channels)
        std = adapt_to_chs(std, channels)
        normalization_shape = (1, channels, 1, 1)

        self.loader = loader
        self.device = device
        if fp16:
            # fp16 arg is deprecated, but will override dtype arg if set for bwd compat
            img_dtype = torch.float16
        self.img_dtype = img_dtype or torch.float32
        self.mean = torch.tensor(
            [x * 255 for x in mean], device=device, dtype=img_dtype).view(normalization_shape)
        self.std = torch.tensor(
            [x * 255 for x in std], device=device, dtype=img_dtype).view(normalization_shape)
        if re_prob > 0.:
            self.random_erasing = RandomErasing(
                probability=re_prob,
                mode=re_mode,
                max_count=re_count,
                num_splits=re_num_splits,
                device=device,
            )
        else:
            self.random_erasing = None
        self.is_cuda = device.type == 'cuda' and torch.cuda.is_available()
        self.is_npu = device.type == 'npu' and torch.npu.is_available()
        self.stream = None

    def __iter__(self):
        first = True

        device_mod = None
        if self.is_cuda:
            device_mod = torch.cuda
        elif self.is_npu:
            device_mod = torch.npu

        if device_mod is not None:
            if self.stream is None:
                # One stream for the lifetime of the loader. The caching allocator pools blocks per stream,
                # so a new stream per epoch leaves every previous epoch's blocks cached but unusable.
                self.stream = device_mod.Stream(device=self.device)
            stream_context = partial(device_mod.stream, stream=self.stream)
            consumer_stream = device_mod.current_stream(device=self.device)
        else:
            stream_context = suppress
            consumer_stream = None

        for next_input, next_target in self.loader:
            if consumer_stream is not None:
                # Blocks released by the consumer may be handed to the allocations below. Do not let the
                # prefetch stream write into them until the consumer's queued work has finished.
                self.stream.wait_stream(consumer_stream)

            with stream_context():
                next_input = next_input.to(device=self.device, non_blocking=True)
                next_target = next_target.to(device=self.device, non_blocking=True)
                next_input = next_input.to(self.img_dtype).sub_(self.mean).div_(self.std)
                if self.random_erasing is not None:
                    next_input = self.random_erasing(next_input)

            if not first:
                yield input, target
            else:
                first = False

            if consumer_stream is not None:
                consumer_stream = device_mod.current_stream(device=self.device)
                consumer_stream.wait_stream(self.stream)

            input = next_input
            target = next_target

        if not first:
            yield input, target

    def __len__(self):
        return len(self.loader)

    @property
    def sampler(self):
        return self.loader.sampler

    @property
    def batch_sampler(self):
        return self.loader.batch_sampler

    @property
    def dataset(self):
        return self.loader.dataset

    @property
    def mixup_enabled(self):
        if isinstance(self.loader.collate_fn, FastCollateMixup):
            return self.loader.collate_fn.mixup_enabled
        else:
            return False

    @mixup_enabled.setter
    def mixup_enabled(self, x):
        if isinstance(self.loader.collate_fn, FastCollateMixup):
            self.loader.collate_fn.mixup_enabled = x


def _worker_init(worker_id, worker_seeding='all'):
    worker_info = torch.utils.data.get_worker_info()
    assert worker_info.id == worker_id
    if isinstance(worker_seeding, Callable):
        seed = worker_seeding(worker_info)
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed % (2 ** 32 - 1))
    else:
        assert worker_seeding in ('all', 'part')
        # random / torch seed already called in dataloader iter class w/ worker_info.seed
        # to reproduce some old results (same seed + hparam combo), partial seeding is required (skip numpy re-seed)
        if worker_seeding == 'all':
            np.random.seed(worker_info.seed % (2 ** 32 - 1))


def create_loader(
        dataset: Union[ImageDataset, IterableImageDataset],
        input_size: Union[int, Tuple[int, int], Tuple[int, int, int]],
        batch_size: int,
        is_training: bool = False,
        no_aug: bool = False,
        re_prob: float = 0.,
        re_mode: str = 'const',
        re_count: int = 1,
        re_split: bool = False,
        train_crop_mode: Optional[str] = None,
        scale: Optional[Tuple[float, float]] = None,
        ratio: Optional[Tuple[float, float]] = None,
        hflip: float = 0.5,
        vflip: float = 0.,
        color_jitter: float = 0.4,
        color_jitter_prob: Optional[float] = None,
        grayscale_prob: float = 0.,
        gaussian_blur_prob: float = 0.,
        auto_augment: Optional[str] = None,
        num_aug_repeats: int = 0,
        num_aug_splits: int = 0,
        interpolation: str = 'bilinear',
        mean: Tuple[float, ...] = IMAGENET_DEFAULT_MEAN,
        std: Tuple[float, ...] = IMAGENET_DEFAULT_STD,
        num_workers: int = 1,
        distributed: bool = False,
        crop_pct: Optional[float] = None,
        crop_mode: Optional[str] = None,
        crop_border_pixels: Optional[int] = None,
        collate_fn: Optional[Callable] = None,
        pin_memory: bool = False,
        fp16: bool = False,  # deprecated, use img_dtype
        img_dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device('cuda'),
        use_prefetcher: bool = True,
        use_multi_epochs_loader: bool = False,
        persistent_workers: bool = True,
        worker_seeding: str = 'all',
        tf_preprocessing: bool = False,
        input_size_choices: Optional[Sequence[Union[int, Tuple[int, int], Tuple[int, int, int]]]] = None,
        batch_size_choices: Optional[Sequence[int]] = None,
        batch_choice_weights: Optional[Sequence[float]] = None,
        batch_choice_seed: int = 0,
        batch_choice_schedule: str = 'constant',
        batch_schedule_epochs: Optional[int] = None,
        batch_schedule_spread: float = 0.65,
        batch_schedule_random_mix: float = 0.1,
        num_batches: Optional[int] = None,
        backend: TransformBackend = TransformBackendKind.TORCHVISION,
        backend_kwargs: Optional[dict] = None,
):
    """

    Args:
        dataset: The image dataset to load.
        input_size: Target input size (channels, height, width) tuple or size scalar.
        batch_size: Number of samples in a batch.
        is_training: Return training (random) transforms.
        no_aug: Disable augmentation for training (useful for debug).
        re_prob: Random erasing probability.
        re_mode: Random erasing fill mode.
        re_count: Number of random erasing regions.
        re_split: Control split of random erasing across batch size.
        scale: Random resize scale range (crop area, < 1.0 => zoom in).
        ratio: Random aspect ratio range (crop ratio for RRC, ratio adjustment factor for RKR).
        hflip: Horizontal flip probability.
        vflip: Vertical flip probability.
        color_jitter: Random color jitter component factors (brightness, contrast, saturation, hue).
            Scalar is applied as (scalar,) * 3 (no hue).
        color_jitter_prob: Apply color jitter with this probability if not None (for SimlCLR-like aug
        grayscale_prob: Probability of converting image to grayscale (for SimCLR-like aug).
        gaussian_blur_prob: Probability of applying gaussian blur (for SimCLR-like aug).
        auto_augment: Auto augment configuration string (see auto_augment.py).
        num_aug_repeats: Enable special sampler to repeat same augmentation across distributed GPUs.
        num_aug_splits: Enable mode where augmentations can be split across the batch.
        interpolation: Image interpolation mode.
        mean: Image normalization mean.
        std: Image normalization standard deviation.
        num_workers: Num worker processes per DataLoader.
        distributed: Enable dataloading for distributed training.
        crop_pct: Inference crop percentage (output size / resize size).
        crop_mode: Inference crop mode. One of ['squash', 'border', 'center']. Defaults to 'center' when None.
        crop_border_pixels: Inference crop border of specified # pixels around edge of original image.
        collate_fn: Override default collate_fn.
        pin_memory: Pin memory for device transfer.
        fp16: Deprecated argument for half-precision input dtype. Use img_dtype.
        img_dtype: Data type for input image.
        device: Device to transfer inputs and targets to.
        use_prefetcher: Use efficient pre-fetcher to load samples onto device.
        use_multi_epochs_loader:
        persistent_workers: Enable persistent worker processes when ``num_workers`` is greater than zero.
        worker_seeding: Control worker random seeding at init.
        tf_preprocessing: Use TF 1.0 inference preprocessing for testing model ports.
        input_size_choices: Per-batch input size choices for scheduled resolution training.
        batch_size_choices: Batch size corresponding to each input size choice. Uses ``batch_size`` for all
            choices when not specified.
        batch_choice_weights: Sampling weights for input size choices. Uniform when not specified.
        batch_choice_seed: Random seed used to create and shuffle the batch schedule.
        batch_choice_schedule: Choice schedule mode, either ``constant`` or ``progressive``.
        batch_schedule_epochs: Number of epochs over which a progressive schedule moves through its choices.
        batch_schedule_spread: Standard deviation of the progressive choice window, in choice-index units.
        batch_schedule_random_mix: Fraction of uniform random exploration over nonzero-weight choices in a
            progressive schedule.
        num_batches: Fixed number of loader batches per epoch. Inferred from the schedule-average batch size
            for progressive schedules when not specified.
        backend: Transform backend, a name from ``list_backends()`` or a backend from ``get_backend()``.
        backend_kwargs: Optional backend-specific config, see the backend class (not for a backend instance).

    Returns:
        DataLoader
    """
    backend = get_backend(backend, backend_kwargs)
    if backend.loads_bytes and not getattr(dataset, 'load_bytes', False):
        raise ValueError(
            f'Transform backend {backend.name().value!r} decodes images itself, '
            'create the dataset with load_bytes=True.'
        )

    re_num_splits = 0
    if re_split:
        # apply RE to second half of batch if no aug split otherwise line up with aug split
        re_num_splits = num_aug_splits or 2
    transform_kwargs = dict(
        is_training=is_training,
        no_aug=no_aug,
        train_crop_mode=train_crop_mode,
        scale=scale,
        ratio=ratio,
        hflip=hflip,
        vflip=vflip,
        color_jitter=color_jitter,
        color_jitter_prob=color_jitter_prob,
        grayscale_prob=grayscale_prob,
        gaussian_blur_prob=gaussian_blur_prob,
        auto_augment=auto_augment,
        interpolation=interpolation,
        mean=mean,
        std=std,
        crop_pct=crop_pct,
        crop_mode=crop_mode,
        crop_border_pixels=crop_border_pixels,
        re_prob=re_prob,
        re_mode=re_mode,
        re_count=re_count,
        re_num_splits=re_num_splits,
        tf_preprocessing=tf_preprocessing,
        use_prefetcher=use_prefetcher,
        separate=num_aug_splits > 0,
        backend=backend,
    )
    channels = (
        input_size[0]
        if isinstance(input_size, (tuple, list)) and len(input_size) == 3
        else len(mean)
    )

    scheduled_batching = input_size_choices is not None
    backend.check_supported(
        aug_splits=num_aug_splits > 0,
        scheduled_batching=scheduled_batching,
        collate_fn=collate_fn is not None,
        non_rgb_input=channels != 3,
    )
    if scheduled_batching:
        if not is_training:
            raise ValueError('Scheduled input sizes are only supported for training loaders.')
        if use_multi_epochs_loader:
            raise ValueError('MultiEpochsDataLoader is not supported with scheduled input sizes.')
        if isinstance(dataset, torch.utils.data.IterableDataset):
            raise TypeError('Scheduled input sizes require a map-style dataset.')
        if num_aug_splits > 0:
            raise ValueError('Augmentation splits are not supported with scheduled input sizes.')
        if not input_size_choices:
            raise ValueError('input_size_choices must contain at least one size.')

        resolved_input_sizes = []
        for size in input_size_choices:
            if isinstance(size, int):
                size = (channels, size, size)
            elif len(size) == 2:
                size = (channels, *size)
            elif len(size) == 3:
                size = tuple(size)
                if size[0] != channels:
                    raise ValueError('All scheduled input sizes must use the same number of channels.')
            else:
                raise ValueError('Scheduled input sizes must be scalars, HW tuples, or CHW tuples.')
            if any(dimension <= 0 for dimension in size):
                raise ValueError('All scheduled input size dimensions must be positive.')
            resolved_input_sizes.append(size)

        if batch_size_choices is None:
            batch_size_choices = [batch_size] * len(resolved_input_sizes)
        elif len(batch_size_choices) != len(resolved_input_sizes):
            raise ValueError('batch_size_choices and input_size_choices must have the same length.')
        if batch_choice_weights is not None and len(batch_choice_weights) != len(resolved_input_sizes):
            raise ValueError('batch_choice_weights and input_size_choices must have the same length.')

        transforms = [create_transform(size, **transform_kwargs) for size in resolved_input_sizes]
        dataset.transform = None
        dataset = ScheduledTransformDataset(dataset, transforms)
    else:
        dataset.transform = create_transform(input_size, **transform_kwargs)

    # the backend can run the transforms in the loader instead of the dataset, e.g. batched
    loader_adapter = backend.create_loader_adapter(
        transforms if scheduled_batching else dataset.transform,
        batch_size,
        collate_fn,
        device,
    )
    if loader_adapter is not None:
        dataset.transform = loader_adapter.transform
        collate_fn = loader_adapter.collate_fn

    if isinstance(dataset, IterableImageDataset):
        # give Iterable datasets early knowledge of num_workers so that sample estimates
        # are correct before worker processes are launched
        dataset.set_loader_cfg(num_workers=num_workers)

    sampler = None
    if distributed and not isinstance(dataset, torch.utils.data.IterableDataset):
        if is_training:
            if num_aug_repeats:
                sampler = RepeatAugSampler(dataset, num_repeats=num_aug_repeats)
            else:
                sampler = torch.utils.data.distributed.DistributedSampler(dataset)
        else:
            # This will add extra duplicate entries to result in equal num
            # of samples per-process, will slightly alter validation results
            sampler = OrderedDistributedSampler(dataset)
    else:
        assert num_aug_repeats == 0, "RepeatAugment not currently supported in non-distributed or IterableDataset use"

    if scheduled_batching and sampler is None:
        sampler = torch.utils.data.RandomSampler(dataset)

    if collate_fn is None:
        collate_fn = fast_collate if use_prefetcher else torch.utils.data.dataloader.default_collate

    loader_class = torch.utils.data.DataLoader
    if use_multi_epochs_loader:
        loader_class = MultiEpochsDataLoader

    loader_args = dict(
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        worker_init_fn=partial(_worker_init, worker_seeding=worker_seeding),
        persistent_workers=persistent_workers and num_workers > 0,
    )
    if scheduled_batching:
        loader_args['batch_sampler'] = ScheduledBatchSampler(
            sampler,
            batch_sizes=batch_size_choices,
            choice_weights=batch_choice_weights,
            seed=batch_choice_seed,
            drop_last=is_training,
            num_batches=num_batches,
            choice_schedule=batch_choice_schedule,
            schedule_epochs=batch_schedule_epochs,
            schedule_spread=batch_schedule_spread,
            schedule_random_mix=batch_schedule_random_mix,
        )
    else:
        loader_args.update(
            batch_size=batch_size,
            shuffle=not isinstance(dataset, torch.utils.data.IterableDataset) and sampler is None and is_training,
            sampler=sampler,
            drop_last=is_training,
        )
    try:
        loader = loader_class(dataset, **loader_args)
    except TypeError as e:
        loader_args.pop('persistent_workers')  # only in Pytorch 1.7+
        loader = loader_class(dataset, **loader_args)
    if loader_adapter is not None:
        loader = loader_adapter.wrap_loader(loader)
    if use_prefetcher:
        prefetch_re_prob = re_prob if is_training and not no_aug else 0.
        loader = PrefetchLoader(
            loader,
            mean=mean,
            std=std,
            channels=channels,
            device=device,
            fp16=fp16,  # deprecated, use img_dtype
            img_dtype=img_dtype,
            re_prob=prefetch_re_prob,
            re_mode=re_mode,
            re_count=re_count,
            re_num_splits=re_num_splits,
        )

    return loader


class MultiEpochsDataLoader(torch.utils.data.DataLoader):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        if self.batch_sampler is None:
            self.sampler = _RepeatSampler(self.sampler)
        else:
            self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = None  # created on first iter so a sampler set_epoch() before then is used

    def __len__(self):
        return len(self.sampler) if self.batch_sampler is None else len(self.batch_sampler.sampler)

    def __iter__(self):
        if self.iterator is None:
            self.iterator = super().__iter__()
        for i in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler(object):
    """ Sampler that repeats forever.

    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        # the next pass is started (prefetched) before the train loop calls set_epoch(), so advance the epoch here
        sampler = getattr(self.sampler, 'sampler', self.sampler)  # unwrap batch sampler
        epoch = getattr(sampler, 'epoch', None) if hasattr(sampler, 'set_epoch') else None
        while True:
            if epoch is not None:
                sampler.set_epoch(epoch)
                epoch += 1
            yield from iter(self.sampler)
