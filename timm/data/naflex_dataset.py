""" Dynamic Sequence Length Datasets for Variable Resolution Image Processing

Implements two dataset wrappers:
1. NaFlexMapDatasetWrapper - Map-style dataset that returns batches with variable sequence lengths
TODO: 2. NaFlexIterableDatasetWrapper - Iterable dataset that yields batches with variable sequence lengths

Both support:
- Pre-initialized transforms for efficiency
- Distributed training
- Multiple workers
- Variable batch sizes based on sequence length

Hacked together by / Copyright 2025, Ross Wightman, Hugging Face
"""

import math
import random
import warnings
from functools import partial
from typing import Any, Iterator, List, Tuple, Dict, Optional, Union, Callable

import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
from PIL import Image

from .naflex_transforms import Patchify
from .readers.shared_count import SharedCount
from timm.layers import to_2tuple


def calculate_naflex_batch_size(
        tokens_per_batch: int,
        seq_len: int,
        max_size: Optional[int] = None,
        divisor: int = 1,
        rounding: str = 'floor',
) -> int:
    """Calculate batch size based on sequence length with divisibility constraints.

    Args:
        tokens_per_batch: Target number of tokens per batch.
        seq_len: Sequence length for this batch.
        max_size: Optional maximum batch size.
        divisor: Ensure batch size is divisible by this value.
        rounding: Rounding method ('floor', 'ceil', 'round').

    Returns:
        Calculated batch size.
    """
    # Calculate raw batch size based on sequence length
    raw_batch_size = tokens_per_batch / seq_len

    # Apply divisibility with specified rounding method
    if divisor > 1:
        if rounding == 'floor':
            batch_size = math.floor(raw_batch_size / divisor) * divisor
        elif rounding == 'ceil':
            batch_size = math.ceil(raw_batch_size / divisor) * divisor
        else:  # 'round' is the default
            batch_size = round(raw_batch_size / divisor) * divisor
    else:
        # If no divisor specified, just use integer division
        batch_size = int(raw_batch_size)

    # Ensure batch size is valid
    batch_size = max(1, batch_size)  # At least 1

    if max_size is not None:
        batch_size = min(batch_size, max_size)

    return batch_size


class NaFlexCollator:
    """Custom collator for batching NaFlex-style variable-resolution images."""

    def __init__(
            self,
            max_seq_len: Optional[int] = None,
    ) -> None:
        """Initialize NaFlexCollator.

        Args:
            max_seq_len: Maximum sequence length for batching.
        """
        self.max_seq_len = max_seq_len or 576  # Default ViT-B/16 sequence length (577 = 24*24)

    def __call__(self, batch: List[Tuple[Dict[str, torch.Tensor], Union[int, torch.Tensor]]]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Collate batch of NaFlex samples.

        Args:
            batch: List of tuples (patch_dict, target).

        Returns:
            A tuple of (input_dict, targets) where input_dict contains:
                - patches: Padded tensor of patches
                - patch_coord: Coordinates for each patch (y, x)
                - patch_valid: Valid indicators
        """
        assert isinstance(batch[0], tuple)
        batch_size = len(batch)

        # Extract targets
        targets = [item[1] for item in batch]
        if isinstance(targets[0], torch.Tensor):
            targets = torch.stack(targets)
        else:
            targets = torch.tensor(targets, dtype=torch.int64)

        # Get patch dictionaries
        patch_dicts = [item[0] for item in batch]

        # If we have a maximum sequence length constraint, ensure we don't exceed it
        if self.max_seq_len is not None:
            max_patches = self.max_seq_len
        else:
            # Find the maximum number of patches in this batch
            max_patches = max(item['patches'].shape[0] for item in patch_dicts)

        # Check if patches are flattened or unflattened
        patches_tensor = patch_dicts[0]['patches']
        is_unflattened = patches_tensor.ndim == 4  # [N, Ph, Pw, C] or [N, C, Ph, Pw]

        if is_unflattened:
            # Variable patch size mode. Per-patch dims kept as-is (channels_last [N, Ph, Pw, C] or
            # channels_first [N, C, Ph, Pw]); the pad buffer is shaped from the source dims -> layout-agnostic.
            patch_dims = patches_tensor.shape[1:]
            patches = torch.zeros((batch_size, max_patches, *patch_dims), dtype=torch.float32)
        else:
            # Patches are [N, P*P*C] - normal mode
            patch_dim = patches_tensor.shape[1]
            patches = torch.zeros((batch_size, max_patches, patch_dim), dtype=torch.float32)

        # Prepare other tensors
        patch_coord = torch.zeros((batch_size, max_patches, 2), dtype=torch.int64)  # [B, N, 2] for (y, x)
        patch_valid = torch.zeros((batch_size, max_patches), dtype=torch.bool)

        # Fill in the tensors
        for i, patch_dict in enumerate(patch_dicts):
            num_patches = min(patch_dict['patches'].shape[0], max_patches)

            patches[i, :num_patches] = patch_dict['patches'][:num_patches]
            patch_coord[i, :num_patches] = patch_dict['patch_coord'][:num_patches]
            patch_valid[i, :num_patches] = patch_dict['patch_valid'][:num_patches]

        result = {
            'patches': patches,
            'patch_coord': patch_coord,
            'patch_valid': patch_valid,
            'seq_len': max_patches,
        }

        return result, targets


def _resolve_patch_cfg(
        patch_size: Optional[Union[int, Tuple[int, int]]],
        patch_size_choices: Optional[List[int]],
        patch_size_choice_probs: Optional[List[float]],
) -> Tuple[List[Tuple[int, int]], List[float], bool]:
    """Resolve patch size configuration.

    Args:
        patch_size: Single patch size to use.
        patch_size_choices: List of patch sizes to choose from.
        patch_size_choice_probs: Probabilities for each patch size choice.

    Returns:
        Tuple of (sizes, probs, variable) where sizes is list of patch size tuples,
        probs is list of probabilities, and variable indicates if patch size varies.
    """
    # If both are None, default to patch_size=16
    if patch_size is None and patch_size_choices is None:
        patch_size = 16

    if (patch_size is None) == (patch_size_choices is None):
        raise ValueError(
            "Specify exactly one of `patch_size` or `patch_size_choices`."
        )

    if patch_size is not None:
        sizes = [to_2tuple(patch_size)]
        probs = [1.0]
        variable = False
    else:
        sizes = [to_2tuple(p) for p in patch_size_choices]
        if patch_size_choice_probs is None:
            probs = [1.0 / len(sizes)] * len(sizes)
        else:
            if len(patch_size_choice_probs) != len(sizes):
                raise ValueError("`patch_size_choice_probs` length mismatch.")
            s = float(sum(patch_size_choice_probs))
            if s <= 0:
                raise ValueError("`patch_size_choice_probs` sum to zero.")
            probs = [p / s for p in patch_size_choice_probs]
        variable = True
    return sizes, probs, variable


class NaFlexMapDatasetWrapper(IterableDataset):
    """
    IterableDataset wrapper for a map-style base dataset.

    Yields batches with variable sequence lengths. It calculates a canonical
    batch schedule (sequence length, batch size pairs) once based on the
    total dataset size (padded for distribution). Only full batches are
    scheduled. Each epoch shuffles the schedule and the dataset indices
    before dropping the unused tail, keeping batch counts equal across ranks.
    """

    def __init__(
            self,
            base_dataset: Dataset,
            patch_size: Optional[Union[int, Tuple[int, int]]] = None,
            patch_size_choices: Optional[List[int]] = None,
            patch_size_choice_probs: Optional[List[float]] = None,
            seq_lens: Tuple[int, ...] = (128, 256, 576, 784, 1024),
            max_tokens_per_batch: int = 4096 * 4,
            transform_factory: Optional[Callable] = None,
            mixup_fn: Optional[Callable] = None,
            seed: int = 42,
            shuffle: bool = True,
            distributed: bool = False,
            rank: int = 0,
            world_size: int = 1,
            epoch: int = 0,
            batch_divisor: int = 8,
            patchify_channels_last: bool = True,
    ) -> None:
        """Initialize NaFlexMapDatasetWrapper.

        Args:
            base_dataset: Map-style dataset to wrap.
            patch_size: Single patch size to use.
            patch_size_choices: List of patch sizes to randomly select from.
            patch_size_choice_probs: Probabilities for each patch size.
            seq_lens: Sequence lengths to use for batching.
            max_tokens_per_batch: Target tokens per batch.
            transform_factory: Factory function for creating transforms.
            mixup_fn: Optional mixup function.
            seed: Random seed.
            shuffle: Whether to shuffle data.
            distributed: Whether using distributed training.
            rank: Process rank for distributed training.
            world_size: Total number of processes.
            epoch: Starting epoch.
            batch_divisor: Ensure batch size is divisible by this.
            patchify_channels_last: If True, per-patch flat layout is P-P-C
                (channel index varies fastest). If False, C-P-P (channels first,
                Gemma4 / HF native).
        """
        super().__init__()
        if not hasattr(base_dataset, '__len__') or not hasattr(base_dataset, '__getitem__'):
            raise TypeError("base_dataset must be a map-style dataset (implement __len__ and __getitem__)")

        self.base_dataset = base_dataset
        self.seq_lens = sorted(list(set(seq_lens))) # Ensure unique and sorted
        self.max_tokens_per_batch = max_tokens_per_batch
        self.seed = seed
        self.shuffle = shuffle
        self.distributed = distributed
        self.rank = rank if distributed else 0
        self.world_size = world_size if distributed else 1
        self.shared_epoch = SharedCount(epoch)
        self.batch_divisor = batch_divisor

        # Resolve patch size configuration
        self.patch_sizes, self.patch_size_probs, self.variable_patch_size = _resolve_patch_cfg(
            patch_size,
            patch_size_choices,
            patch_size_choice_probs
        )

        # Pre-initialize transforms and collate fns for each (seq_len, patch_idx) combination
        self.transforms: Dict[Tuple[int, int], Optional[Callable]] = {}
        self.collate_fns: Dict[int, Callable] = {}
        self.patchifiers: List[Callable] = []

        for seq_len in self.seq_lens:
            self.collate_fns[seq_len] = NaFlexCollator(seq_len)

        for patch_idx, patch_size_tuple in enumerate(self.patch_sizes):
            # Pre-initialize patchifiers for each patch size (indexed by patch_idx)
            self.patchifiers.append(Patchify(
                patch_size=patch_size_tuple,
                flatten_patches=not self.variable_patch_size,
                channels_last=patchify_channels_last,
            ))

            # Create transforms for each (seq_len, patch_idx) combination
            for seq_len in self.seq_lens:
                key = (seq_len, patch_idx)
                if transform_factory:
                    self.transforms[key] = transform_factory(max_seq_len=seq_len, patch_size=patch_size_tuple)
                else:
                    self.transforms[key] = None # No transform

        self.mixup_fn = mixup_fn

        self._padded_samples_per_rank = (len(base_dataset) + self.world_size - 1) // self.world_size
        self._canonical_batch_schedule = self._create_canonical_schedule()

    def _create_canonical_schedule(self) -> List[Tuple[int, int]]:
        """Sample a fixed schedule of full (sequence length, batch size) pairs shared by all ranks."""
        batch_sizes = [
            calculate_naflex_batch_size(self.max_tokens_per_batch, seq_len, divisor=self.batch_divisor)
            for seq_len in self.seq_lens
        ]
        remaining = self._padded_samples_per_rank
        min_batch_size = min(batch_sizes)
        if remaining < min_batch_size:
            raise ValueError(
                f"No full NaFlex batch fits with {remaining} samples per rank. "
                f"The smallest batch requires {min_batch_size} samples. Reduce the batch size or world size."
            )

        g = torch.Generator().manual_seed(self.seed)
        schedule = []
        # Sequence lengths are sorted, so batch sizes are non-increasing. Only the tail needs filtering.
        first = 0
        while remaining >= min_batch_size:
            while batch_sizes[first] > remaining:
                first += 1
            seq_idx = torch.randint(first, len(self.seq_lens), (1,), generator=g).item()
            batch_size = batch_sizes[seq_idx]
            schedule.append((self.seq_lens[seq_idx], batch_size))
            remaining -= batch_size
        return schedule

    def _prepare_epoch_batches(self, epoch: int) -> List[Tuple[int, int, List[int]]]:
        """
        Prepares the batches for the current epoch by:
        1. Shuffling the full dataset indices (using epoch seed).
        2. Applying padding if in distributed mode.
        3. Selecting indices for the current rank.
        4. Shuffling the *order* of the canonical batch schedule (using epoch seed).
        5. Assigning the rank's indices and patch-size choices to the shuffled batches.

        Returns:
            A process-local batch schedule as ``(seq_len, patch_idx, indices)`` tuples.
        """
        g = torch.Generator()
        g.manual_seed(self.seed + epoch) # Epoch-specific seed for shuffling

        # 1. Get shuffled global indices
        total_len = len(self.base_dataset)
        if self.shuffle:
            all_indices_shuffled = torch.randperm(total_len, generator=g).tolist()
        else:
            all_indices_shuffled = list(range(total_len))

        # 2. & 3. Select indices for the current rank, wrapping around the *shuffled* list to pad in distributed mode
        if self.distributed and self.world_size > 1:
            padded_total_len = self._padded_samples_per_rank * self.world_size
            indices_this_rank = [
                all_indices_shuffled[i % total_len]
                for i in range(self.rank, padded_total_len, self.world_size)
            ]
        else: # Non-distributed or world_size=1
            indices_this_rank = all_indices_shuffled

        # 4. Shuffle the order of the canonical batch schedule for this epoch
        if self.shuffle:
            schedule_perm = torch.randperm(len(self), generator=g).tolist()
            shuffled_schedule = [self._canonical_batch_schedule[i] for i in schedule_perm]
        else:
            shuffled_schedule = list(self._canonical_batch_schedule) # Keep original order

        # 5. Assign indices and patch-size choices to the shuffled batches
        epoch_batches = []
        patch_size_probs = torch.tensor(self.patch_size_probs)
        idx_pos = 0
        for seq_len, batch_size in shuffled_schedule:
            batch_indices = indices_this_rank[idx_pos:idx_pos + batch_size]
            if len(batch_indices) != batch_size:
                raise RuntimeError(f"Rank {self.rank} has too few samples for the scheduled NaFlex batch.")
            patch_idx = 0
            if self.variable_patch_size:
                patch_idx = torch.multinomial(patch_size_probs, 1, generator=g).item()
            epoch_batches.append((seq_len, patch_idx, batch_indices))
            idx_pos += batch_size
        return epoch_batches

    def set_epoch(self, epoch: int) -> None:
        """Set the multiprocessing-safe epoch read by DataLoader workers.

        Args:
            epoch: New epoch number.
        """
        self.shared_epoch.value = epoch

    def __len__(self) -> int:
        """Return the number of batches for this rank.

        Returns:
            Number of batches collectively processed by this rank's workers.
        """
        return len(self._canonical_batch_schedule)

    def __iter__(self) -> Iterator[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
        """Prepare and iterate this worker's batches for the shared epoch.

        Yields:
            Tuple of (input_dict, targets) for each batch.
        """
        worker_info = torch.utils.data.get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0

        # Snapshot the shared epoch once, then build process-local derived state.
        epoch = self.shared_epoch.value
        if self.mixup_fn is not None and hasattr(self.mixup_fn, 'set_epoch'):
            self.mixup_fn.set_epoch(epoch)
        epoch_batches = self._prepare_epoch_batches(epoch)
        batches_for_worker = epoch_batches[worker_id::num_workers]
        for seq_len, patch_idx, indices in batches_for_worker:
            # Get the pre-initialized transform and patchifier using patch_idx
            transform_key = (seq_len, patch_idx)
            transform = self.transforms.get(transform_key)
            batch_patchifier = self.patchifiers[patch_idx]

            batch_imgs = []
            batch_targets = []
            last_error = None
            for idx in indices:
                try:
                    img, label = self.base_dataset[idx]
                    processed_img = transform(img) if transform else img
                except Exception as e:
                    last_error = e
                    warnings.warn(f"Error processing sample index {idx}. Error: {e}. Skipping sample.")
                    continue
                if processed_img is None:
                    warnings.warn(f"Transform returned None for index {idx}. Skipping sample.")
                    continue

                batch_imgs.append(processed_img)
                batch_targets.append(label)

            # Skipping a scheduled batch can leave distributed ranks with different numbers of steps.
            if not batch_imgs:
                raise RuntimeError(
                    f"All {len(indices)} samples failed to load or transform in a scheduled NaFlex batch "
                    f"(rank={self.rank}, epoch={epoch}, seq_len={seq_len}, patch_size={self.patch_sizes[patch_idx]})."
                ) from last_error

            if self.mixup_fn is not None:
                batch_imgs, batch_targets = self.mixup_fn(batch_imgs, batch_targets)

            batch_imgs = [batch_patchifier(img) for img in batch_imgs]
            yield self.collate_fns[seq_len](list(zip(batch_imgs, batch_targets)))
