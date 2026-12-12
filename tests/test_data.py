import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

import timm.data.dataset_factory as dataset_factory
from timm.data import create_dataset, create_loader, create_naflex_loader, create_reader, create_transform
from timm.data.loader import MultiEpochsDataLoader, PrefetchLoader
from timm.data.naflex_loader import NaFlexPrefetchLoader
from timm.data.naflex_transforms import RandomResizedCropToSequence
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
def test_create_naflex_loader_grayscale(tmp_path, is_training, patchify_channels_last):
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
        device=torch.device('cpu'),
        patchify_channels_last=patchify_channels_last,
        channels=1,
    )
    batch, targets = next(iter(loader))
    assert batch['patches'].shape == (1, 4, 16 * 16)
    torch.testing.assert_close(batch['patches'], torch.full_like(batch['patches'], (128 / 255 - 0.5) / 0.5))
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


def test_transform_backend_registry_and_kwargs():
    from timm.data.transform_backends import TorchvisionBackend, TransformBackendKind, get_backend, list_backends

    # the kinds are a closed set, a kind or its name selects the backend
    assert list_backends() == tuple(kind.value for kind in TransformBackendKind)
    assert 'torchvision' in list_backends()
    assert TransformBackendKind('torchvision') == 'torchvision'
    assert TorchvisionBackend.name() is TransformBackendKind.TORCHVISION
    assert isinstance(get_backend(TransformBackendKind.TORCHVISION), TorchvisionBackend)
    backend = get_backend('torchvision')
    assert isinstance(backend, TorchvisionBackend)
    assert get_backend(backend) is backend
    assert not backend.loads_bytes
    with pytest.raises(ValueError, match='backend must be one of'):
        get_backend('unknown')
    with pytest.raises(ValueError, match='backend must be one of'):
        create_transform(input_size=(3, 16, 16), backend='unknown')
    with pytest.raises(ValueError, match='backend_kwargs'):
        get_backend('torchvision', {'device': 'cpu'})
    with pytest.raises(ValueError, match='backend instance'):
        get_backend(backend, {'device': 'cpu'})


def test_transform_backend_resolves_timm_ops_before_library_ops():
    import torchvision.transforms
    from timm.data import transforms
    from timm.data.transform_backends import get_backend

    backend = get_backend('torchvision')
    assert backend.ResizeKeepRatio is transforms.ResizeKeepRatio
    assert backend.str_to_interp_mode is transforms.str_to_interp_mode
    assert backend.Resize is torchvision.transforms.Resize
    assert backend.Compose is torchvision.transforms.Compose
    assert backend.ToTensor is transforms.ToTensor  # timm's op shadows the library's
    with pytest.raises(AttributeError, match='no op'):
        backend.NoSuchOp


def test_create_loader_applies_the_backend_loader_adapter():
    from timm.data.transform_backends import LoaderAdapter, TorchvisionBackend

    class Backend(TorchvisionBackend):
        def create_loader_adapter(self, transform, batch_size, collate_fn, device):
            calls.append(('create_loader_adapter', batch_size, device))
            return LoaderAdapter(
                transform=lambda x: (transform(x), 'adapted'),
                collate_fn=lambda batch: [sample[0] for sample in batch],
                wrap_loader=lambda loader: ('wrapped', loader),
            )

    calls = []
    backend = Backend()
    dataset = torch.utils.data.TensorDataset(torch.zeros(3, 3, 8, 8))
    dataset.transform = None

    tag, loader = create_loader(
        dataset,
        input_size=(3, 8, 8),
        batch_size=2,
        use_prefetcher=False,
        num_workers=0,
        device=torch.device('cpu'),
        backend=backend,
    )

    assert tag == 'wrapped'
    assert calls == [('create_loader_adapter', 2, torch.device('cpu'))]
    assert dataset.transform(Image.new('RGB', (8, 8)))[1] == 'adapted'
    assert loader.collate_fn is not None and loader.batch_size == 2


def test_create_transform_with_a_backend_instance_matches_the_name():
    from timm.data.transform_backends import get_backend

    image = Image.new('RGB', (40, 30), color=(10, 20, 30))
    by_name = create_transform(input_size=(3, 16, 16), backend='torchvision')(image)
    by_instance = create_transform(input_size=(3, 16, 16), backend=get_backend('torchvision'))(image)
    assert torch.equal(by_name, by_instance)


def _backend_names():
    """Names of the registered backends, the ones that can't run here (library or CUDA missing) are skipped."""
    from timm.data.transform_backends import TransformBackendKind, get_backend, list_backends

    names = []
    for name in list_backends():
        skip_reason = None
        try:
            get_backend(name)
        except ImportError as e:
            skip_reason = f'backend {name!r} needs {e.name}'
        if name == TransformBackendKind.DALI_TORCHVISION.value and not torch.cuda.is_available():
            skip_reason = f'backend {name!r} runs on the GPU by default'
        names.append(name if skip_reason is None else pytest.param(name, marks=pytest.mark.skip(reason=skip_reason)))
    return names


@pytest.mark.usefixtures('collect_dali_pipelines')
@pytest.mark.parametrize('backend', _backend_names())
@pytest.mark.parametrize('is_training', [False, True])
@pytest.mark.parametrize('use_prefetcher', [False, True])
def test_create_transform_builds_pipelines_for_each_backend(backend, is_training, use_prefetcher):
    image = Image.new('RGB', (48, 32), color=(10, 20, 30))
    transform = create_transform(
        input_size=(3, 16, 16),
        is_training=is_training,
        use_prefetcher=use_prefetcher,
        backend=backend,
    )
    out = transform(image)
    assert out.shape == (3, 16, 16)
    assert out.dtype == (torch.uint8 if use_prefetcher else torch.float32)


@pytest.mark.usefixtures('collect_dali_pipelines')
@pytest.mark.parametrize('backend', _backend_names())
@pytest.mark.parametrize(
    'kwargs',
    [
        dict(is_training=True, no_aug=True),
        dict(is_training=True, auto_augment='rand-m9-mstd0.5', re_prob=0.25),
        dict(is_training=True, color_jitter=0.4, grayscale_prob=0.5, gaussian_blur_prob=0.5, vflip=0.5),
        dict(is_training=True, train_crop_mode='rkrc'),
        dict(is_training=True, normalize=False),
        dict(is_training=False, crop_mode='squash'),
        dict(is_training=False, crop_mode='border'),
        dict(is_training=False, input_size=(3, 16, 24)),
        dict(is_training=False, normalize=False),
    ],
    ids=lambda kwargs: '-'.join(f'{k}={v}' for k, v in kwargs.items()),
)
def test_create_transform_pipeline_variants_for_each_backend(backend, kwargs):
    kwargs = dict(dict(input_size=(3, 16, 16)), **kwargs)
    try:
        transform = create_transform(backend=backend, **kwargs)
    except NotImplementedError:
        # a backend may refuse options it can't do, here auto_augment
        assert kwargs.get('auto_augment')
        return
    out = transform(Image.new('RGB', (48, 32), color=(10, 20, 30)))
    assert out.shape == kwargs['input_size']


@pytest.mark.usefixtures('collect_dali_pipelines')
@pytest.mark.parametrize('backend', _backend_names())
def test_create_transform_separate_returns_three_stages_for_each_backend(backend):
    try:
        primary, secondary, final = create_transform(
            input_size=(3, 16, 16),
            is_training=True,
            auto_augment='rand-m9-mstd0.5',
            separate=True,
            backend=backend,
        )
    except NotImplementedError:
        return  # the backend refuses auto_augment
    img = primary(Image.new('RGB', (48, 32)))
    assert img.size == (16, 16)
    assert final(secondary(img)).shape == (3, 16, 16)


@pytest.mark.usefixtures('collect_dali_pipelines')
@pytest.mark.parametrize('backend', _backend_names())
@pytest.mark.parametrize('is_training', [False, True])
def test_create_transform_naflex_for_each_backend(backend, is_training):
    # not every backend supports NaFlex, they must either build it or refuse with NotImplementedError
    try:
        transform = create_transform(
            input_size=(3, 16, 16),
            is_training=is_training,
            naflex=True,
            patch_size=8,
            max_seq_len=16,
            backend=backend,
        )
    except NotImplementedError:
        return
    assert callable(transform)


def _recording_backend(unsupported=()):
    """Create a torchvision based backend that records the ops the factory builds from it."""
    from timm.data.transform_backends import TorchvisionBackend

    built = []
    checked = []

    class RecordingBackend(TorchvisionBackend):
        def __getattr__(self, name):
            attr = super().__getattr__(name)
            built.append(name)
            return attr

        def check_supported(self, **options):
            checked.append({k: v for k, v in options.items() if v})
            for option in unsupported:
                if options.get(option):
                    raise NotImplementedError(f"recording backend doesn't support {option}")

    return RecordingBackend(), built, checked


@pytest.mark.parametrize('is_training', [False, True])
def test_create_transform_builds_ops_from_the_selected_backend(is_training):
    backend, built, checked = _recording_backend()

    transform = create_transform(input_size=(3, 16, 16), is_training=is_training, backend=backend)

    assert transform(Image.new('RGB', (48, 32))).shape == (3, 16, 16)
    assert 'Compose' in built and 'Normalize' in built
    assert 'RandomResizedCropAndInterpolation' in built if is_training else 'CenterCrop' in built
    assert checked  # the factory asked the backend what it supports


def test_create_transform_rejects_options_the_backend_does_not_support():
    backend, _, _ = _recording_backend(unsupported=('auto_augment', 'naflex'))

    create_transform(input_size=(3, 16, 16), is_training=True, backend=backend)  # nothing unsupported enabled
    with pytest.raises(NotImplementedError, match='auto_augment'):
        create_transform(
            input_size=(3, 16, 16), is_training=True, auto_augment='rand-m9-mstd0.5', backend=backend,
        )
    with pytest.raises(NotImplementedError, match='naflex'):
        create_transform(input_size=(3, 16, 16), is_training=False, naflex=True, backend=backend)
