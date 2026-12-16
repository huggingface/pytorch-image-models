import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from timm.data import NaFlexMapDatasetWrapper, NaFlexMixup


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


def test_naflex_schedules_only_full_batches():
    # With 9 samples, only the 8-image batch fits. Drop the remaining sample.
    kwargs = dict(patch_size=1, seq_lens=(4, 8), max_tokens_per_batch=64, shuffle=False)
    dataset = NaFlexMapDatasetWrapper(_TensorImageDataset(9), **kwargs)
    assert len(dataset) == 1
    assert _loader_indices(dataset) == list(range(8))

    with pytest.raises(ValueError, match='No full NaFlex batch'):
        NaFlexMapDatasetWrapper(_TensorImageDataset(7), **kwargs)


@pytest.mark.parametrize('mixup', [False, True])
def test_naflex_raises_on_entirely_failed_batch(mixup):
    class _CorruptDataset(_TensorImageDataset):
        def __getitem__(self, index):
            raise OSError('corrupt image')

    dataset = NaFlexMapDatasetWrapper(
        _CorruptDataset(8), seq_lens=(4,), max_tokens_per_batch=32,
        mixup_fn=NaFlexMixup(num_classes=8) if mixup else None,
    )
    with pytest.warns(UserWarning, match='corrupt image'), pytest.raises(RuntimeError, match='All 8 samples failed'):
        next(iter(dataset))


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
