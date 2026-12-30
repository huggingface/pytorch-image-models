import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

import timm.data.dataset_factory as dataset_factory
from timm.data import create_dataset, create_loader, create_naflex_loader, create_reader, create_transform
from timm.data.loader import MultiEpochsDataLoader, PrefetchLoader
from timm.data.naflex_dataset import NaFlexCollator
from timm.data.naflex_loader import NaFlexPrefetchLoader
from timm.data.naflex_transforms import (
    Patchify,
    RandomResizedCropToSequence,
    ResizeKeepRatioToSequence,
    ResizeToSequence,
)
from timm.data.auto_augment import (
    _HPARAMS_DEFAULT,
    AugMixAugment,
    AugmentOp,
    AutoAugment,
    RandAugment,
    augment_and_mix_transform,
    auto_augment_transform,
    rand_augment_transform,
)
from timm.data.mixup import FastCollateMixup, rand_bbox_minmax
from timm.data.naflex_random_erasing import PatchRandomErasing
from timm.data.random_erasing import RandomErasing


def test_hfds_sliced_imagefolder_split(tmp_path, monkeypatch):
    datasets = pytest.importorskip('datasets')
    for class_name, count in (('green', 1), ('red', 2)):
        class_dir = tmp_path / 'train' / class_name
        class_dir.mkdir(parents=True)
        for index in range(count):
            Image.new('RGB', (2, 2)).save(class_dir / f'{index}.png')

    load_dataset = datasets.load_dataset
    monkeypatch.setattr(datasets, 'load_dataset', lambda name, split, **kwargs: load_dataset(
        'imagefolder', data_dir=str(tmp_path), split=split))
    full = create_dataset('hfds/fixture', split='train')
    sliced = create_dataset('hfds/fixture', split='train[:1]')

    assert full.reader.num_samples == len(full) == 3
    assert sliced.reader.num_samples == len(sliced) == 1
    assert sliced[0][1] == 0



@pytest.mark.parametrize('prefix', ['hfds', 'hfids', 'HFDS', 'HFIDS'])
def test_hf_dataset_preserves_local_path_case(tmp_path, prefix):
    pytest.importorskip('datasets')
    root = tmp_path / 'Photos'
    for class_name in ('cat', 'dog'):
        class_dir = root / 'train' / class_name
        class_dir.mkdir(parents=True)
        Image.new('RGB', (2, 2)).save(class_dir / '0.png')

    dataset = create_dataset(f'{prefix}/{root}', root=str(tmp_path / 'cache'), split='train', download=True)
    assert sorted(target for _, target in dataset) == [0, 1]


@pytest.mark.parametrize('prefix', ['tfds', 'TFDS'])
def test_create_reader_preserves_tfds_name_case(monkeypatch, prefix):
    fake = types.ModuleType('timm.data.readers.reader_tfds')
    fake.ReaderTfds = lambda name, **kwargs: name
    monkeypatch.setitem(sys.modules, 'timm.data.readers.reader_tfds', fake)
    name = 'diabetic_retinopathy_detection/1M'
    assert create_reader(f'{prefix}/{name}') == name
    assert create_dataset(f'{prefix}/{name}').reader == name


def test_torch_dataset_name_case_insensitive(tmp_path):
    (tmp_path / 'cat').mkdir()
    Image.new('RGB', (2, 2)).save(tmp_path / 'cat' / '0.png')
    dataset = create_dataset('Torch/Image_Folder', root=str(tmp_path), search_split=False)
    assert len(dataset) == 1


def test_torch_boolean_split_validation(monkeypatch):
    monkeypatch.setitem(dataset_factory._TORCH_BASIC_DS, 'cifar10', lambda train, **kwargs: train)
    monkeypatch.setattr(dataset_factory, 'has_qmnist', True)
    monkeypatch.setattr(dataset_factory, 'QMNIST', lambda train, **kwargs: train)

    for name in ('torch/cifar10', 'torch/qmnist'):
        for split in ('train', 'training'):
            assert create_dataset(name, split=split) is True
        for split in ('test', 'val', 'validation', 'eval'):
            assert create_dataset(name, split=split) is False
        for split in ('train[:100]', 'train+test', 'trn'):
            with pytest.raises(ValueError, match='Unsupported split'):
                create_dataset(name, split=split)


def test_folder_search_split_validation(tmp_path):
    for folder, count in (('train', 1), ('val', 2), ('train+extra', 3), ('data[v2]', 4)):
        class_dir = tmp_path / folder / 'cat'
        class_dir.mkdir(parents=True)
        for idx in range(count):
            Image.new('RGB', (2, 2)).save(class_dir / f'{idx}.png')

    assert len(create_dataset('', root=str(tmp_path), split='training')) == 1
    assert len(create_dataset('', root=str(tmp_path), split='validation')) == 2
    assert len(create_dataset('', root=str(tmp_path), split='train+extra')) == 3
    assert len(create_dataset('', root=str(tmp_path), split='data[v2]')) == 4
    assert len(create_dataset('', root=str(tmp_path / 'val'), split='validation')) == 2

    for name in ('', 'torch/image_folder'):
        for split in (
            'train[:1]', 'train[:80%]', 'train[4shard]', 'train+val', 'train + validation', 'train[:1]+val[:1]',
        ):
            with pytest.raises(ValueError, match='TFDS and Hugging Face'):
                create_dataset(name, root=str(tmp_path), split=split)


@pytest.mark.parametrize('count', [None, 4])
def test_rand_bbox_minmax_can_reach_bottom_right_border(monkeypatch, count):
    def sample_last(low, high, size=None):
        result = np.asarray(high) - 1
        return result if size is None else np.broadcast_to(result, size)

    monkeypatch.setattr(np.random, 'randint', sample_last)

    yl, yu, xl, xu = rand_bbox_minmax((3, 5, 7), (0.5, 0.75), count=count)

    assert np.all(yl == 3)
    assert np.all(yu == 5)
    assert np.all(xl == 3)
    assert np.all(xu == 7)


def test_random_erasing_uses_cpu_rng_for_cpu_input():
    # Slice assignment can silently copy noise generated on another device.
    erase = RandomErasing(probability=1., mode='pixel', min_aspect=1.)
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        erase(torch.ones(3, 32, 32))
        assert not torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize('spatial_mode', ['patch', 'region'])
def test_naflex_random_erasing_on_cpu(spatial_mode):
    erase = PatchRandomErasing(erase_prob=1., spatial_mode=spatial_mode, min_aspect=1.)
    coords = torch.cartesian_prod(torch.arange(4), torch.arange(4)).unsqueeze(0)
    patches = erase(torch.ones(1, 16, 4, 3), coords)
    assert (patches == 0).any()


def test_naflex_eval_patchify_can_preserve_spatial_patch_dimensions():
    common_kwargs = dict(
        input_size=(3, 16, 16),
        is_training=False,
        naflex=True,
        patch_size=(2, 2),
        max_seq_len=16,
        patchify=True,
    )
    image = torch.rand(3, 8, 8)

    spatial = create_transform(**common_kwargs, patchify_flatten=False)(image)
    flattened = create_transform(**common_kwargs)(image)

    assert spatial['patches'].ndim == 4
    assert spatial['patches'].shape[1:] == (2, 2, 3)
    assert flattened['patches'].ndim == 2
    assert flattened['patches'].shape[-1] == 2 * 2 * 3


def test_naflex_no_aug_train_fits_seq_len_without_erasing():
    transform = create_transform(
        is_training=True, no_aug=True, naflex=True, patch_size=16, max_seq_len=64, patchify=True)
    out = transform(Image.new('RGB', (500, 300)))
    num_patches_h, num_patches_w = (out['patch_coord'].amax(0) + 1).tolist()
    assert num_patches_h * num_patches_w <= 64
    assert num_patches_w > num_patches_h  # aspect preserved, not a square center crop

    dataset = torch.utils.data.TensorDataset(torch.zeros((4, 3, 8, 8)), torch.arange(4))
    loader = create_naflex_loader(
        dataset,
        patch_size=1,
        train_seq_lens=(1,),
        batch_size=2,
        is_training=True,
        no_aug=True,
        re_prob=1.,
        device=torch.device('cpu'),
    )
    assert loader.random_erasing is None


def test_naflex_random_resized_crop_to_sequence_max_ratio():
    # max_ratio=1.0 must prevent upsampling the crop, a 64x64 full crop stays 64x64 instead of filling 1024 patches
    transform = RandomResizedCropToSequence(
        patch_size=16, max_seq_len=1024, scale=(1., 1.), ratio=(1., 1.), max_ratio=1.0)
    assert transform(torch.rand(3, 64, 64)).shape[-2:] == (64, 64)


@pytest.mark.parametrize('is_training', [False, True])
@pytest.mark.parametrize('patchify_channels_last', [False, True])
@pytest.mark.parametrize('device', ['cpu', torch.device('cpu')], ids=['string', 'torch-device'])
def test_create_naflex_loader_grayscale(tmp_path, is_training, patchify_channels_last, device):
    class_dir = tmp_path / 'class'
    class_dir.mkdir()
    Image.new('L', (32, 32), 128).save(class_dir / 'image.png')
    dataset = create_dataset('', root=str(tmp_path), input_img_mode='L')
    loader = create_naflex_loader(
        dataset,
        patch_size=16,
        train_seq_lens=(4,),
        max_seq_len=4,
        batch_size=1,
        is_training=is_training,
        no_aug=True,
        mean=(0.5,),
        std=(0.5,),
        num_workers=0,
        pin_memory=False,
        device=device,
        patchify_channels_last=patchify_channels_last,
        channels=1,
    )
    batch, targets = next(iter(loader))
    assert batch['patches'].shape == (1, 4, 16 * 16)
    torch.testing.assert_close(batch['patches'], torch.full_like(batch['patches'], (128 / 255 - 0.5) / 0.5))
    assert targets.tolist() == [0]


@pytest.mark.parametrize('is_training', [False, True])
@pytest.mark.parametrize('device', ['cpu', torch.device('cpu')], ids=['string', 'torch-device'])
def test_create_loader_prefetcher_device(tmp_path, is_training, device):
    class_dir = tmp_path / 'class'
    class_dir.mkdir()
    Image.new('RGB', (32, 32), (128, 128, 128)).save(class_dir / 'image.png')
    dataset = create_dataset('', root=str(tmp_path))
    loader = create_loader(
        dataset,
        input_size=(3, 32, 32),
        batch_size=1,
        is_training=is_training,
        no_aug=True,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        num_workers=0,
        device=device,
        use_prefetcher=True,
    )
    images, targets = next(iter(loader))
    assert images.device == torch.device('cpu')
    assert images.shape == (1, 3, 32, 32)
    torch.testing.assert_close(images, torch.full_like(images, (128 / 255 - 0.5) / 0.5))
    assert targets.tolist() == [0]


def test_create_loader_disables_persistent_workers_without_workers():
    dataset = torch.utils.data.TensorDataset(torch.zeros((4, 3, 8, 8)), torch.arange(4))

    loader = create_loader(
        dataset,
        input_size=(3, 8, 8),
        batch_size=2,
        num_workers=0,
        persistent_workers=True,
        use_prefetcher=False,
    )

    assert loader.num_workers == 0
    assert not loader.persistent_workers


def test_multi_epochs_loader_follows_sampler_epoch():
    dataset = torch.utils.data.TensorDataset(torch.arange(32))
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True)
    loader = MultiEpochsDataLoader(dataset, batch_size=4, sampler=sampler, num_workers=2)
    for epoch in (2, 3, 4):  # start past 0 as when resuming
        sampler.set_epoch(epoch)
        expected = list(sampler)
        assert torch.cat([x for x, in loader]).tolist() == expected


def test_fast_collate_mixup_toggle_persistent_workers():
    labels = torch.arange(8)
    images = (labels * 32).to(torch.uint8).view(8, 1, 1, 1).expand(8, 3, 4, 4)
    dataset = torch.utils.data.TensorDataset(images, labels)
    loader = PrefetchLoader(
        torch.utils.data.DataLoader(
            dataset,
            batch_size=4,
            num_workers=2,
            persistent_workers=True,
            collate_fn=FastCollateMixup(mixup_alpha=1., num_classes=8, label_smoothing=0.),
            generator=torch.Generator().manual_seed(7),
        ),
        device=torch.device('cpu'),
        mean=(0., 0., 0.),
        std=(1., 1., 1.),
    )

    _, mixed_targets = zip(*loader)
    mixed_targets = torch.cat(mixed_targets)
    assert torch.all((mixed_targets > 0).sum(dim=-1) == 2)

    loader.mixup_enabled = False
    assert not loader.mixup_enabled
    unmixed_images, unmixed_targets = zip(*loader)
    torch.testing.assert_close(
        torch.cat(unmixed_targets),
        torch.nn.functional.one_hot(labels, num_classes=8).float(),
    )
    torch.testing.assert_close(torch.cat(unmixed_images), images.float() / 255.)

    loader.mixup_enabled = True
    assert loader.mixup_enabled
    _, remixed_targets = zip(*loader)
    assert torch.all((torch.cat(remixed_targets) > 0).sum(dim=-1) == 2)


class _PatchDictDataset(torch.utils.data.Dataset):
    """NaFlex style patch dicts where every patch value equals the sample index."""

    def __init__(self, num_samples: int, num_patches: int = 4):
        self.num_samples = num_samples
        self.num_patches = num_patches

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        return {
            'patches': torch.full((self.num_patches, 3), index, dtype=torch.uint8),
            'patch_coord': torch.zeros((self.num_patches, 2), dtype=torch.int64),
            'patch_valid': torch.ones(self.num_patches, dtype=torch.bool),
        }, index


def _create_prefetch_loader(kind: str, num_samples: int, batch_size: int):
    """Create a CUDA prefetch loader over samples whose image or patch values equal the sample index.

    Returns:
        The loader and a function reading the first value of a device batch.
    """
    device = torch.device('cuda')
    if kind == 'naflex':
        loader = torch.utils.data.DataLoader(_PatchDictDataset(num_samples), batch_size=batch_size, pin_memory=True)
        loader = NaFlexPrefetchLoader(loader, device=device, mean=(0., 0., 0.), std=(1., 1., 1.))
        return loader, lambda x: x['patches'][0, 0, 0]

    dataset = torch.utils.data.TensorDataset(
        torch.arange(num_samples, dtype=torch.uint8).view(-1, 1, 1, 1).expand(-1, 3, 32, 32),
        torch.arange(num_samples),
    )
    loader = create_loader(
        dataset,
        input_size=(3, 32, 32),
        batch_size=batch_size,
        num_workers=0,
        pin_memory=True,
        device=device,
        mean=(0., 0., 0.),
        std=(1., 1., 1.),
    )
    return loader, lambda x: x[0, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('kind', ['standard', 'naflex'])
def test_prefetch_loader_consumer_lifetime(kind):
    # Storage of a consumed batch must not be reused by a later prefetch while the consumer's queued reads
    # of it are still pending on its stream.
    num_batches = 64
    loader, first_value = _create_prefetch_loader(kind, num_batches, batch_size=1)
    images_out = torch.empty(num_batches, device='cuda')
    targets_out = torch.empty(num_batches, device='cuda', dtype=torch.int64)
    torch.cuda.synchronize()

    for _ in range(2):
        for i, (images, targets) in enumerate(loader):
            # Let prefetching run ahead while reads of earlier batches remain queued.
            torch.cuda._sleep(2_000_000)
            images_out[i].copy_(first_value(images))
            targets_out[i].copy_(targets[0])

        torch.testing.assert_close(images_out.cpu(), torch.arange(num_batches) / 255)
        torch.testing.assert_close(targets_out.cpu(), torch.arange(num_batches))


@pytest.mark.parametrize('is_training', [False, True])
def test_create_naflex_loader_disables_persistent_workers_without_workers(is_training):
    dataset = torch.utils.data.TensorDataset(torch.zeros((4, 3, 8, 8)), torch.arange(4))

    loader = create_naflex_loader(
        dataset,
        patch_size=1,
        train_seq_lens=(1,),
        max_seq_len=1,
        batch_size=2,
        is_training=is_training,
        no_aug=True,
        num_workers=0,
        persistent_workers=True,
        use_prefetcher=False,
    )

    assert loader.num_workers == 0
    assert not loader.persistent_workers


@pytest.mark.parametrize('factory, config_str, expected_type', [
    # each config string is taken verbatim from the corresponding factory's own docstring
    (auto_augment_transform, 'original-mstd0.5', AutoAugment),
    (auto_augment_transform, 'original', AutoAugment),
    (rand_augment_transform, 'rand-m9-n3-mstd0.5', RandAugment),
    (rand_augment_transform, 'rand-m9-n3-mmax8', RandAugment),
    (rand_augment_transform, 'rand-mstd1-tweights', RandAugment),
    (augment_and_mix_transform, 'augmix-m5-w4-d2', AugMixAugment),
    (augment_and_mix_transform, 'augmix', AugMixAugment),
])
def test_auto_augment_factory_accepts_default_none_hparams(factory, config_str, expected_type):
    # hparams defaults to None on all three public factories, but the mstd/mmax config sections
    # (and augmix's unconditional magnitude_std default) call hparams.setdefault(...) before it is
    # normalized, so the documented default used to raise AttributeError on a None hparams.
    before = dict(_HPARAMS_DEFAULT)
    transform = factory(config_str)
    assert isinstance(transform, expected_type)
    # the setdefault() calls must not leak magnitude_std into the shared module-level default,
    # which would otherwise pin the value for every later call that relies on the defaults.
    assert _HPARAMS_DEFAULT == before


@pytest.mark.parametrize('op_name, magnitude', [
    ('Posterize', 2),            # 'keep 0 of 4 MSB' below level 2.5, e.g. ('Posterize', 0.8, 2) in AutoAugment 'v0'
    ('PosterizeIncreasing', 10),  # 'keep 0 MSB' at the highest level, e.g. 'rand-m9-mstd0.5-inc1' after noise
])
def test_posterize_zero_bits(op_name, magnitude):
    # The posterize level mappings reach 0 bits to keep. Pillow 13's ImageOps.posterize() rejects that with a
    # ValueError, which crashed dataloader workers for common recipes. 0 bits is an all-black image as before.
    img = Image.fromarray(np.random.RandomState(0).randint(0, 256, (8, 8, 3), dtype=np.uint8))
    out = AugmentOp(op_name, prob=1.0, magnitude=magnitude)(img)
    assert out.mode == 'RGB' and out.size == img.size
    assert not np.asarray(out).any()


@pytest.mark.parametrize('config_str, expected_increasing', [
    ('rand-m9-n3', False),       # flag omitted -> default off
    ('rand-m9-n3-inc0', False),  # documented off value
    ('rand-m9-n3-inc1', True),   # documented on value
])
def test_rand_augment_inc_flag_respects_zero(config_str, expected_increasing):
    # 'inc' is documented as integer(bool) with default 0 and must toggle the increasing-severity
    # transform set. val is the raw config string, and bool('0') is True, so 'inc0' used to enable it.
    transform = rand_augment_transform(config_str, hparams={})
    uses_increasing = any('Increasing' in op.name for op in transform.ops)
    assert uses_increasing == expected_increasing


@pytest.mark.parametrize('config_str, expected_blended', [
    ('augmix-m5-w4', False),     # flag omitted -> default off
    ('augmix-m5-w4-b0', False),  # documented off value
    ('augmix-m5-w4-b1', True),   # documented on value
])
def test_augmix_blended_flag_respects_zero(config_str, expected_blended):
    # 'b' (blended) is documented as integer(bool) with default 0; bool('0') is True, so 'b0' used
    # to select the blended code path instead of disabling it.
    transform = augment_and_mix_transform(config_str, hparams={})
    assert transform.blended == expected_blended


@pytest.mark.parametrize('size, mode', [
    ((53, 37), 'RGB'),  # non-square, width != height
    ((40, 40), 'L'),    # single band, np.asarray() has no channel axis
    ((53, 37), 'L'),
])
def test_augmix_basic_mixes_non_square_and_single_band_images(size, mode):
    # _apply_basic accumulated into a (width, height, bands) buffer, but np.asarray(img) is
    # (height, width[, bands]); the two only line up for square multi-band images.
    from PIL import Image

    img = Image.fromarray(np.random.randint(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)).convert(mode)
    # fill colour must match the band count, as create_transform() derives it from `mean`
    hparams = dict(img_mean=(128,) * len(img.getbands()))
    transform = augment_and_mix_transform('augmix-m5-w4-d2', hparams=hparams)
    assert not transform.blended

    out = transform(img)

    assert out.size == img.size
    assert out.mode == img.mode


@pytest.mark.parametrize('img_size', [(224, 224), (224, 320), (320, 224)])
@pytest.mark.parametrize('interpolation', ['bilinear', 'bicubic', 'nearest'])
def test_eval_transform_center_crop_uses_requested_interpolation(img_size, interpolation):
    # non-square sizes resize with ResizeKeepRatio, which was built without the interpolation argument
    # and fell back to its bilinear default
    from timm.data.transforms import str_to_interp_mode

    transform = create_transform(input_size=(3, *img_size), interpolation=interpolation, crop_pct=0.875)
    resize = transform.transforms[0]
    assert resize.interpolation == str_to_interp_mode(interpolation)


@pytest.mark.parametrize('graph_shape, img_size, expected_size', [
    ((3, 64, 96), None, (3, 64, 96)),
    ((3, 64, 96), 64, (3, 64, 96)),
    ((1, 64, 64), 64, (1, 64, 64)),
    ((3, 64, 'width'), 80, (3, 64, 80)),
    ((3, 'height', 'width'), 80, (3, 80, 80)),
])
def test_onnx_validate_uses_graph_input_shape(tmp_path, monkeypatch, capsys, graph_shape, img_size, expected_size):
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    import onnx_validate

    helper = onnx.helper
    input_info = helper.make_tensor_value_info('image', onnx.TensorProto.FLOAT, [1, *graph_shape])
    output_info = helper.make_tensor_value_info('scores', onnx.TensorProto.FLOAT, [1, graph_shape[0]])
    scores = helper.make_node('ReduceMean', ['image'], ['scores'], axes=[2, 3], keepdims=0)
    graph = helper.make_graph([scores], 'classifier', [input_info], [output_info])
    model_path = tmp_path / 'model.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8), model_path)

    dataset = tmp_path / 'images'
    class_dir = dataset / 'class0'
    class_dir.mkdir(parents=True)
    Image.new('RGB', (144, 128)).save(class_dir / 'sample.png')

    loader_sizes = []

    def record_loader(*args, **kwargs):
        loader_sizes.append(kwargs['input_size'])
        return create_loader(*args, **kwargs)

    monkeypatch.setattr(onnx_validate, 'create_loader', record_loader)
    argv = ['onnx_validate.py', str(dataset), '--onnx-input', str(model_path), '-b', '1', '-j', '0']
    if img_size is not None:
        argv += ['--img-size', str(img_size)]
    monkeypatch.setattr(sys, 'argv', argv)

    onnx_validate.main()
    assert ' * Prec@1' in capsys.readouterr().out
    assert loader_sizes == [expected_size]


@pytest.mark.parametrize('img_hw, scale, divisible, expected_hw', [
    ((480, 640), 1.05, True, (224, 288)),
    ((256, 1024), 1.05, True, (128, 512)),  # preserve the aspect ratio before rounding to patches
    ((224, 224), 1.05, False, (256, 256)),  # partial edge patches alone exceed the budget
    ((224, 224), 1.30, False, (256, 256)),
])
def test_resize_keep_ratio_to_sequence_respects_max_seq_len(img_hw, scale, divisible, expected_hw):
    transform = ResizeKeepRatioToSequence(
        patch_size=16, max_sequence_len=256, divisible_by_patch=divisible,
        random_scale_prob=1., random_scale_range=(scale, scale),
    )
    resized = transform(torch.ones(3, *img_hw))
    sample = Patchify(16)(resized)
    batch, _ = NaFlexCollator(max_seq_len=256)([(sample, 0)])
    assert batch['patch_valid'].sum().item() == sample['patches'].shape[0]
    assert resized.shape[-2:] == expected_hw


@pytest.mark.parametrize('divisible, expected_hw', [(True, (224, 288)), (False, (216, 288))])
def test_naflex_resize_and_crop_patch_grid(divisible, expected_hw):
    # A full-image crop at unit scale should fit the same grid as evaluation, including padded edges.
    kwargs = dict(patch_size=16, max_seq_len=256, divisible_by_patch=divisible)
    resize = ResizeToSequence(**kwargs)
    crop = RandomResizedCropToSequence(**kwargs, scale=(1., 1.), ratio=(1., 1.), final_scale_range=(1., 1.))
    img = torch.ones(3, 480, 640)
    assert resize(img).shape[-2:] == expected_hw
    assert crop(img).shape[-2:] == expected_hw
