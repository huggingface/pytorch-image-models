"""NaFlex data loader for dynamic sequence length training.

This module provides a specialized data loader for Vision Transformer models that supports:
- Dynamic sequence length sampling during training for improved efficiency
- Variable patch size training with probabilistic selection
- Patch-level random erasing augmentation
- Efficient GPU prefetching with normalization

Hacked together by / Copyright 2025, Ross Wightman, Hugging Face
"""

import math
from contextlib import suppress
from functools import partial
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Union


import torch

from .constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from .loader import _worker_init, adapt_to_chs
from .naflex_dataset import NaFlexMapDatasetWrapper, NaFlexCollator
from .naflex_random_erasing import PatchRandomErasing
from .transforms_factory import create_transform


class NaFlexPrefetchLoader:
    """Data prefetcher for NaFlex format which normalizes patches."""

    def __init__(
            self,
            loader: torch.utils.data.DataLoader,
            mean: Tuple[float, ...] = IMAGENET_DEFAULT_MEAN,
            std: Tuple[float, ...] = IMAGENET_DEFAULT_STD,
            channels: int = 3,
            device: Union[str, torch.device] = torch.device('cuda'),
            img_dtype: Optional[torch.dtype] = None,
            re_prob: float = 0.,
            re_mode: str = 'const',
            re_count: int = 1,
            re_num_splits: int = 0,
            patchify_channels_last: bool = True,
        ) -> None:
        """Initialize NaFlexPrefetchLoader.

        Args:
            loader: DataLoader to prefetch from.
            mean: Mean values for normalization.
            std: Standard deviation values for normalization.
            channels: Number of image channels.
            device: Device to move tensors to.
            img_dtype: Data type for image tensors.
            re_prob: Random erasing probability.
            re_mode: Random erasing mode.
            re_count: Maximum number of erasing rectangles.
            re_num_splits: Number of augmentation splits.
            patchify_channels_last: Per-patch flat layout produced by the
                upstream Patchify. ``True`` (default): channel index is the
                innermost (P-P-C). ``False``: channel index is the outermost
                (C-P-P). Controls how ``patches`` tensors are viewed for
                normalization and erasing.
        """
        device = torch.device(device)
        self.loader = loader
        self.device = device
        self.img_dtype = img_dtype or torch.float32

        # Create mean/std tensors for normalization (will be applied to patches).
        # Broadcast shape depends on where the channel axis sits after viewing:
        #   channels_last  → view (..., pixel, C) → normalize over last axis
        #   channels_first → view (..., C, pixel) → normalize over axis -2
        mean = adapt_to_chs(mean, channels)
        std = adapt_to_chs(std, channels)
        self.channels = channels
        self.patchify_channels_last = patchify_channels_last
        normalization_shape = (1, 1, channels) if patchify_channels_last else (1, channels, 1)
        self.mean = torch.tensor(
            [x * 255 for x in mean], device=device, dtype=self.img_dtype).view(normalization_shape)
        self.std = torch.tensor(
            [x * 255 for x in std], device=device, dtype=self.img_dtype).view(normalization_shape)

        if re_prob > 0.:
            self.random_erasing = PatchRandomErasing(
                erase_prob=re_prob,
                mode=re_mode,
                max_count=re_count,
                num_splits=re_num_splits,
                device=device,
            )
        else:
            self.random_erasing = None

        # Check for CUDA/NPU availability
        self.is_cuda = device.type == 'cuda' and torch.cuda.is_available()
        self.is_npu = device.type == 'npu' and torch.npu.is_available()
        self.stream = None

    def __iter__(self) -> Iterator[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
        """Iterate through the loader with prefetching and normalization.

        Yields:
            Tuple of (input_dict, targets) with normalized patches.
        """
        first = True
        input_dict = target = None  # previous batch, yielded once the next one is prefetched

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

        for next_input_dict, next_target in self.loader:
            if consumer_stream is not None:
                # Blocks released by the consumer may be handed to the allocations below. Do not let the
                # prefetch stream write into them until the consumer's queued work has finished.
                self.stream.wait_stream(consumer_stream)

            with stream_context():
                # Move all tensors in input_dict to device
                for k, v in next_input_dict.items():
                    if isinstance(v, torch.Tensor):
                        dtype = self.img_dtype if k == 'patches' else None
                        next_input_dict[k] = next_input_dict[k].to(
                            device=self.device,
                            non_blocking=True,
                            dtype=dtype,
                        )

                next_target = next_target.to(device=self.device, non_blocking=True)

                # Normalize patch values. Layout depends on ``self.patchify_channels_last``:
                #   True  → flat [B, N, P*P*C] or unflat [B, N, Ph, Pw, C] — C varies fastest.
                #   False → flat [B, N, C*P*P] or unflat [B, N, C, Ph, Pw] — C varies slowest.
                patches_tensor = next_input_dict['patches']
                original_shape = patches_tensor.shape

                if patches_tensor.ndim == 3:
                    # Flat patches.
                    batch_size, num_patches, _ = original_shape
                    if self.patchify_channels_last:
                        # [B, N, P*P*C] → [B, N, P*P, C]
                        patches = patches_tensor.view(batch_size, num_patches, -1, self.channels)
                    else:
                        # [B, N, C*P*P] → [B, N, C, P*P]
                        patches = patches_tensor.view(batch_size, num_patches, self.channels, -1)
                elif patches_tensor.ndim == 5:
                    # Unflattened patches (variable patch size mode).
                    batch_size, num_patches = original_shape[:2]
                    if self.patchify_channels_last:
                        # [B, N, Ph, Pw, C] → [B, N, Ph*Pw, C]
                        assert original_shape[-1] == self.channels, \
                            f"Expected {self.channels} channels, got {original_shape[-1]}"
                        patches = patches_tensor.view(batch_size, num_patches, -1, self.channels)
                    else:
                        # [B, N, C, Ph, Pw] → [B, N, C, Ph*Pw]
                        assert original_shape[2] == self.channels, \
                            f"Expected {self.channels} channels, got {original_shape[2]}"
                        patches = patches_tensor.view(batch_size, num_patches, self.channels, -1)
                else:
                    raise ValueError(f"Unexpected patches tensor dimensions: {patches_tensor.ndim}. Expected 3 or 5.")

                # Apply normalization (broadcast shape was chosen at __init__ based on layout).
                patches = patches.sub(self.mean).div(self.std)

                if self.random_erasing is not None:
                    # PatchRandomErasing expects channels-last [B, N, P*P, C];
                    # permute in/out if we're in channels-first mode.
                    if not self.patchify_channels_last:
                        patches = patches.transpose(-2, -1).contiguous()
                    patches = self.random_erasing(
                        patches,
                        patch_coord=next_input_dict['patch_coord'],
                        patch_valid=next_input_dict.get('patch_valid', None),
                    )
                    if not self.patchify_channels_last:
                        patches = patches.transpose(-2, -1).contiguous()

                # Reshape back to original format
                next_input_dict['patches'] = patches.view(original_shape)

            if not first:
                yield input_dict, target
            else:
                first = False

            if consumer_stream is not None:
                consumer_stream = device_mod.current_stream(device=self.device)
                consumer_stream.wait_stream(self.stream)

            input_dict = next_input_dict
            target = next_target

        if not first:
            yield input_dict, target

    def __len__(self) -> int:
        """Get length of underlying loader.

        Returns:
            Number of batches in the loader.
        """
        return len(self.loader)

    @property
    def sampler(self):
        """Get sampler from underlying loader.

        Returns:
            Sampler from the underlying DataLoader.
        """
        return self.loader.sampler

    @property
    def batch_sampler(self):
        """Get batch sampler from underlying loader."""
        return self.loader.batch_sampler

    @property
    def dataset(self):
        """Get dataset from underlying loader.

        Returns:
            Dataset from the underlying DataLoader.
        """
        return self.loader.dataset


def create_naflex_loader(
        dataset,
        patch_size: Optional[Union[Tuple[int, int], int]] = None,
        patch_size_choices: Optional[List[int]] = None,
        patch_size_choice_probs: Optional[List[float]] = None,
        train_seq_lens: Tuple[int, ...] = (128, 256, 576, 784, 1024),
        max_seq_len: int = 576,
        batch_size: int = 32,
        is_training: bool = False,
        mixup_fn: Optional[Callable] = None,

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
        channels: int = 3,
        crop_pct: Optional[float] = None,
        crop_mode: Optional[str] = None,
        crop_border_pixels: Optional[int] = None,

        num_workers: int = 4,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        epoch: int = 0,
        use_prefetcher: bool = True,
        pin_memory: bool = True,
        img_dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = torch.device('cuda'),
        persistent_workers: bool = True,
        worker_seeding: str = 'all',
        patchify_channels_last: bool = True,
    ) -> Union[torch.utils.data.DataLoader, NaFlexPrefetchLoader]:
    """Create a data loader with dynamic sequence length sampling for training.

    Like the standard loader with ``drop_last=True``, NaFlex schedules only full
    batches for training. It samples from sequence lengths whose full batch fits
    the remaining samples on each rank and drops the remainder when none fit.
    Validation retains the final partial batch.

    Args:
        dataset: Dataset to load from.
        patch_size: Single patch size to use.
        patch_size_choices: List of patch sizes for variable patch size training.
        patch_size_choice_probs: Probabilities for each patch size choice.
        train_seq_lens: Training sequence lengths for dynamic batching.
        max_seq_len: Fixed sequence length for validation.
        batch_size: Batch size for validation and max training sequence length.
        is_training: Whether this is for training (enables dynamic batching).
        mixup_fn: Optional mixup function.
        no_aug: Disable augmentation.
        re_prob: Random erasing probability.
        re_mode: Random erasing mode.
        re_count: Maximum number of erasing rectangles.
        re_split: Must be False. NaFlex does not support split random erasing.
        train_crop_mode: Training crop mode.
        scale: Scale range for random resize crop.
        ratio: Aspect ratio range for random resize crop.
        hflip: Horizontal flip probability.
        vflip: Vertical flip probability.
        color_jitter: Color jitter factor.
        color_jitter_prob: Color jitter probability.
        grayscale_prob: Grayscale conversion probability.
        gaussian_blur_prob: Gaussian blur probability.
        auto_augment: AutoAugment policy.
        num_aug_repeats: Number of augmentation repeats.
        num_aug_splits: Must not be > 1. NaFlex does not support augmentation splits.
        interpolation: Interpolation method.
        mean: Normalization mean values.
        std: Normalization standard deviation values.
        channels: Number of image channels, used for per-channel normalization in the prefetcher.
        crop_pct: Crop percentage for validation.
        crop_mode: Crop mode.
        crop_border_pixels: Crop border pixels.
        num_workers: Number of data loading workers.
        distributed: Whether using distributed training.
        rank: Process rank for distributed training.
        world_size: Total number of processes.
        seed: Random seed.
        epoch: Starting epoch.
        use_prefetcher: Whether to use prefetching.
        pin_memory: Whether to pin memory.
        img_dtype: Image data type.
        device: Device to move tensors to.
        persistent_workers: Whether to use persistent workers when ``num_workers`` is greater than zero.
        worker_seeding: Worker seeding mode.
        patchify_channels_last: Per-patch flat layout. ``True`` (default):
            channel index varies fastest (NaFlex default). ``False``: C-P-P
            (channels first — Gemma4 / HF native layout). Forwarded to the
            upstream ``Patchify`` and to the prefetcher's normalization layout.

    Returns:
        DataLoader or NaFlexPrefetchLoader instance.
    """

    if re_split:
        raise ValueError('The NaFlex loader does not support split random erasing (re_split=True, --resplit).')
    if num_aug_splits > 1:
        raise ValueError('num_aug_splits (--aug-splits) must not be > 1 with the NaFlex loader.')

    if is_training:
        # For training, use the dynamic sequence length mechanism
        assert num_aug_repeats == 0, 'Augmentation repeats not currently supported in NaFlex loader'

        transform_factory = partial(
            create_transform,
            is_training=True,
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
            use_prefetcher=use_prefetcher,
            naflex=True,
            patchify_channels_last=patchify_channels_last,
        )

        max_train_seq_len = max(train_seq_lens)
        max_tokens_per_batch = batch_size * max_train_seq_len

        if isinstance(dataset, torch.utils.data.IterableDataset):
            assert False, "IterableDataset Wrapper is a WIP"

        naflex_dataset = NaFlexMapDatasetWrapper(
            dataset,
            transform_factory=transform_factory,
            patch_size=patch_size,
            patch_size_choices=patch_size_choices,
            patch_size_choice_probs=patch_size_choice_probs,
            seq_lens=train_seq_lens,
            max_tokens_per_batch=max_tokens_per_batch,
            mixup_fn=mixup_fn,
            seed=seed,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            shuffle=True,
            epoch=epoch,
            patchify_channels_last=patchify_channels_last,
        )

        # NOTE: Collation is handled by the dataset wrapper for training
        loader = torch.utils.data.DataLoader(
            naflex_dataset,
            batch_size=None,
            shuffle=False,
            num_workers=num_workers,
            sampler=None,
            pin_memory=pin_memory,
            worker_init_fn=partial(_worker_init, worker_seeding=worker_seeding),
            persistent_workers=persistent_workers and num_workers > 0,
        )

        if use_prefetcher:
            loader = NaFlexPrefetchLoader(
                loader,
                mean=mean,
                std=std,
                channels=channels,
                img_dtype=img_dtype,
                device=device,
                re_prob=re_prob if not no_aug else 0.,
                re_mode=re_mode,
                re_count=re_count,
                patchify_channels_last=patchify_channels_last,
            )

    else:
        # For validation, use fixed sequence length (unchanged)
        if patch_size is None:
            # same default as the training dataset wrapper
            patch_size = 16
        dataset.transform = create_transform(
            is_training=False,
            interpolation=interpolation,
            mean=mean,
            std=std,
            # FIXME add crop args when sequence transforms support crop modes
            use_prefetcher=use_prefetcher,
            naflex=True,
            patch_size=patch_size,
            max_seq_len=max_seq_len,
            patchify=True,
            patchify_channels_last=patchify_channels_last,
        )

        # Create the collator
        collate_fn = NaFlexCollator(max_seq_len=max_seq_len)

        # Handle distributed training
        sampler = None
        if distributed and not isinstance(dataset, torch.utils.data.IterableDataset):
            # For validation, use OrderedDistributedSampler
            from timm.data.distributed_sampler import OrderedDistributedSampler
            sampler = OrderedDistributedSampler(dataset)

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            sampler=sampler,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent_workers and num_workers > 0,
        )

        if use_prefetcher:
            loader = NaFlexPrefetchLoader(
                loader,
                mean=mean,
                std=std,
                channels=channels,
                img_dtype=img_dtype,
                device=device,
                patchify_channels_last=patchify_channels_last,
            )

    return loader
