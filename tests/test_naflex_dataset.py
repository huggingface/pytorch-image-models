import warnings
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from timm.data import NaFlexMapDatasetWrapper, NaFlexMixup, create_naflex_loader
from timm.data.random_erasing import RandomErasing


class _TensorImageDataset(Dataset):
    def __init__(self, length=32):
        self.length = length

    def __getitem__(self, index):
        return torch.full((3, 2, 2), index, dtype=torch.float32), index

    def __len__(self):
        return self.length


def _create_naflex_dataset(epoch=0, mixup_fn=None):
    return NaFlexMapDatasetWrapper(
        _TensorImageDataset(),
        patch_size=1,
        seq_lens=(1,),
        max_tokens_per_batch=4,
        seed=17,
        epoch=epoch,
        batch_divisor=1,
        mixup_fn=mixup_fn,
    )


def _loader_indices(loader):
    return [index for _, targets in loader for index in targets.tolist()]


def _loader_targets(loader):
    return torch.cat([targets for _, targets in loader])


def test_naflex_epoch_batches_are_prepared_when_iteration_starts():
    dataset = _create_naflex_dataset()
    prepare_epoch_batches = dataset._prepare_epoch_batches
    prepared_epochs = []

    def prepare(epoch):
        prepared_epochs.append(epoch)
        return prepare_epoch_batches(epoch)

    dataset._prepare_epoch_batches = prepare

    assert prepared_epochs == []
    dataset.set_epoch(3)
    assert prepared_epochs == []
    assert dataset.shared_epoch.value == 3

    iterator = iter(dataset)
    assert prepared_epochs == []
    next(iterator)
    assert prepared_epochs == [3]


def test_naflex_persistent_workers_read_shared_epoch():
    dataset = _create_naflex_dataset()
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=2,
        persistent_workers=True,
    )

    try:
        epoch_0_indices = _loader_indices(loader)
        dataset.set_epoch(1)
        epoch_1_indices = _loader_indices(loader)

        expected_epoch_0 = [index for _, _, indices in dataset._prepare_epoch_batches(0) for index in indices]
        expected_epoch_1 = [index for _, _, indices in dataset._prepare_epoch_batches(1) for index in indices]
        assert epoch_0_indices == expected_epoch_0
        assert epoch_1_indices == expected_epoch_1
        assert epoch_1_indices != epoch_0_indices
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


def test_naflex_persistent_workers_disable_mixup_at_configured_epoch():
    mixup = NaFlexMixup(
        num_classes=32,
        mixup_alpha=1.0,
        cutmix_alpha=0.0,
        label_smoothing=0.0,
        mixup_off_epoch=1,
    )
    dataset = _create_naflex_dataset(mixup_fn=mixup)
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=2,
        persistent_workers=True,
    )

    try:
        mixed_targets = _loader_targets(loader)
        dataset.set_epoch(1)
        unmixed_targets = _loader_targets(loader)

        assert torch.any((mixed_targets > 0) & (mixed_targets < 1))
        assert torch.all((unmixed_targets == 0) | (unmixed_targets == 1))
        torch.testing.assert_close(unmixed_targets.sum(dim=1), torch.ones(len(unmixed_targets)))
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


def test_naflex_epoch_prep_warnings_only_emitted_by_worker_zero(monkeypatch):
    dataset = _create_naflex_dataset()

    def prepare(_epoch):
        warnings.warn('epoch prep mismatch')
        return []

    dataset._prepare_epoch_batches = prepare

    for worker_id, expected_warnings in ((0, 1), (1, 0)):
        worker_info = SimpleNamespace(id=worker_id, num_workers=2)
        monkeypatch.setattr(torch.utils.data, 'get_worker_info', lambda: worker_info)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            list(dataset)
        assert len(caught) == expected_warnings


class _PilImageDataset(Dataset):
    def __init__(self, length=8):
        self.length = length

    def __getitem__(self, index):
        return Image.new('RGB', (32, 32), color=(200, 150, 100)), index

    def __len__(self):
        return self.length


@pytest.mark.parametrize('re_split, expected_splits', [(False, 0), (True, 2)])
def test_create_naflex_loader_forwards_re_split(re_split, expected_splits):
    loader_prefetched = create_naflex_loader(
        _PilImageDataset(length=8),
        patch_size=16,
        train_seq_lens=(4,),
        max_seq_len=4,
        batch_size=8,
        is_training=True,
        color_jitter=0.0,
        re_prob=1.0,
        re_split=re_split,
        use_prefetcher=True,
        pin_memory=False,
        num_workers=0,
        device=torch.device('cpu'),
        mean=(0.0, 0.0, 0.0),
        std=(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0),
    )
    assert loader_prefetched.random_erasing is not None
    assert loader_prefetched.random_erasing.num_splits == expected_splits

    if re_split:
        batch, _ = next(iter(loader_prefetched))
        valid = batch['patch_valid']
        assert batch['patches'].shape[0] == 8
        # With re_split=True and num_splits=2, the first half of the batch must not be erased.
        assert torch.all(batch['patches'][:4][valid[:4]] > 0)

    loader_cpu = create_naflex_loader(
        _PilImageDataset(length=8),
        patch_size=16,
        train_seq_lens=(4,),
        max_seq_len=4,
        batch_size=8,
        is_training=True,
        re_prob=0.5,
        re_split=re_split,
        use_prefetcher=False,
        pin_memory=False,
        num_workers=0,
        device=torch.device('cpu'),
    )
    sample_transform = loader_cpu.dataset.transforms[(4, 0)]
    erasing_ops = [t for t in sample_transform.transforms if isinstance(t, RandomErasing)]
    assert len(erasing_ops) == 1
    assert erasing_ops[0].num_splits == expected_splits
