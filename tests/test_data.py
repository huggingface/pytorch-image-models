import io
import json
import math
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


def test_create_loader_preserves_custom_dict_collation():
    class ModelInputs(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {'pixel_values': torch.full((3, 4, 4), index), 'labels': index}

    loader = create_loader(
        ModelInputs(), input_size=(3, 4, 4), batch_size=2, num_workers=0, use_prefetcher=False,
    )
    assert loader.collate_fn is torch.utils.data.default_collate
    batch = next(iter(loader))
    assert batch['pixel_values'].shape == (2, 3, 4, 4)
    assert batch['labels'].tolist() == [0, 1]


def test_hfds_nested_tuple_image(monkeypatch):
    datasets = pytest.importorskip('datasets')
    buf = io.BytesIO()
    color = (30, 60, 90)
    Image.new('RGB', (2, 2), color).save(buf, format='PNG', compress_level=0)
    png = buf.getvalue()
    source = datasets.Dataset.from_dict(
        {'meta': [{'photo': png, 'mask': png}], 'label': [1]},
        features=datasets.Features({
            'meta': {'photo': datasets.Image(), 'mask': datasets.Image()},
            'label': datasets.Value('int64'),
        }),
    )
    monkeypatch.setattr(datasets, 'load_dataset', lambda *args, **kwargs: source)
    kwargs = dict(input_key='meta/photo', additional_features=['meta/mask'])

    image, label, mask = create_dataset('hfds/fixture', **kwargs)[0]
    assert image.getpixel((0, 0)) == color
    assert label == 1
    assert mask.getpixel((0, 0)) == color
    raw, _, _ = create_dataset('hfds/fixture', load_bytes=True, **kwargs)[0]
    assert raw == png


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


def test_torchvision_tensor_loader_and_indexed_targets(tmp_path):
    from torchvision.datasets import ImageFolder
    from torchvision.io import decode_image, read_file
    from class_weights import iter_targets
    from timm.data import TorchvisionDataset

    for name in ('a', 'b'):
        (tmp_path / name).mkdir()
        Image.new('RGB', (4, 4)).save(tmp_path / name / '0.png')
    dataset = create_dataset(
        'torch/folder',
        root=str(tmp_path),
        columns=('input',),
        loader=lambda path: decode_image(read_file(path)),
    )
    assert dataset[0]['input'].shape == (3, 4, 4)

    subset = torch.utils.data.Subset(ImageFolder(tmp_path), [1, 0, 1])
    dataset = TorchvisionDataset(subset, columns=('target',), target_transform=lambda label: label + 5)
    (tmp_path / 'b' / '0.png').write_bytes(b'bad image')
    assert list(iter_targets(dataset)) == [6, 5, 6]
    assert next(iter(torch.utils.data.DataLoader(dataset, batch_size=3)))['target'].tolist() == [6, 5, 6]


def test_torchvision_joint_transform(tmp_path):
    from torchvision.datasets import OxfordIIITPet
    from timm.data import TorchvisionDataset

    root = tmp_path / 'oxford-iiit-pet'
    (root / 'images').mkdir(parents=True)
    (root / 'annotations').mkdir()
    (root / 'annotations' / 'test.txt').write_text('terrier_1 1 2 1\n')
    Image.new('RGB', (6, 6)).save(root / 'images' / 'terrier_1.jpg')
    pets = OxfordIIITPet(tmp_path, split='test', transforms=lambda img, label: (img.resize((4, 4)), label + 1))
    sample = TorchvisionDataset(pets, columns=('input', 'target'))[0]
    assert sample['input'].size == (4, 4) and sample['target'] == 1


def test_torch_boolean_split_validation(monkeypatch):
    monkeypatch.setitem(
        dataset_factory._TORCH_BASIC_DS, 'cifar10', lambda train, **kwargs: types.SimpleNamespace(train=train),
    )
    monkeypatch.setattr(dataset_factory, 'has_qmnist', True)
    monkeypatch.setattr(dataset_factory, 'QMNIST', lambda train, **kwargs: types.SimpleNamespace(train=train))

    for name in ('torch/cifar10', 'torch/qmnist'):
        for split in ('train', 'training'):
            assert create_dataset(name, split=split).train is True
        for split in ('test', 'val', 'validation', 'eval'):
            assert create_dataset(name, split=split).train is False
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


def test_load_class_map_json_and_empty_dict_validation(tmp_path):
    from timm.data.readers.class_map import load_class_map, remap_dense_target, remap_labels

    with pytest.raises(ValueError, match='non-empty'):
        load_class_map({})

    dict_path = tmp_path / 'map_dict.json'
    dict_path.write_text(json.dumps({'café': 2, 'mango': 0}), encoding='utf-8')
    assert load_class_map(dict_path) == {'café': 2, 'mango': 0}
    assert load_class_map('map_dict.json', root=tmp_path) == {'café': 2, 'mango': 0}

    list_path = tmp_path / 'map_list.json'
    list_path.write_text(json.dumps(['cat', 'dog', 'bird']), encoding='utf-8')
    assert load_class_map(list_path) == {'cat': 0, 'dog': 1, 'bird': 2}

    # JSON index maps have stringified integer keys; remap_labels and remap_dense_target accept them
    idx_path = tmp_path / 'idx_map.json'
    idx_path.write_text(json.dumps({'0': 2, '1': 1, '2': 0}), encoding='utf-8')
    idx_map = load_class_map(idx_path)
    assert remap_labels([0, 2], idx_map) == [2, 0]
    assert remap_labels(1, idx_map, source_names={0: 'a', 1: 'b', 2: 'c'}) == 1
    assert remap_dense_target([0.2, 0.5, 0.8], idx_map) == [0.8, 0.5, 0.2]

    # Many-to-one dense merges use order-independent max (logical OR for binary targets) and preserve NaN
    assert remap_dense_target([1, 0], {'0': 0, '1': 0}) == [1.0]
    assert remap_dense_target([1, 0], {'1': 0, '0': 0}) == [1.0]
    assert remap_dense_target([0, 0], {'0': 0, '1': 0}) == [0.0]
    assert remap_dense_target([0.2, 0.8], {'0': 0, '1': 0}) == [0.8]
    assert remap_dense_target([0.2, 0.8], {'1': 0, '0': 0}) == [0.8]
    assert remap_dense_target([1, 0], {'0': 2}) == [0.0, 0.0, 1.0]
    assert math.isnan(remap_dense_target([float('nan'), 0.5], {'0': 0, '1': 0})[0])
    assert math.isnan(remap_dense_target([0.5, float('nan')], {'0': 0, '1': 0})[0])

    for bad_payload in ({}, [], ['a', 'a'], [{'a': 1}], 'not-a-map', 42):
        bad_path = tmp_path / 'bad.json'
        bad_path.write_text(json.dumps(bad_payload), encoding='utf-8')
        with pytest.raises(ValueError, match='Invalid class map'):
            load_class_map(bad_path)

    with pytest.raises(ValueError, match='non-empty'):
        remap_dense_target([1., 0.], {})
    with pytest.raises(ValueError, match='Duplicate source index'):
        remap_dense_target([1., 0.], {'0': 0, '00': 1})
    with pytest.raises(ValueError, match='non-negative'):
        remap_dense_target([1., 0.], {'-1': 0})
    with pytest.raises(ValueError, match='keyed by source class index'):
        remap_dense_target([1., 0.], {True: 0})
    with pytest.raises(ValueError, match='target index must be a non-negative integer'):
        remap_dense_target([1., 0.], {'0': -1})
    with pytest.raises(ValueError, match='target index must be a non-negative integer'):
        remap_dense_target([1., 0.], {'0': True})


def test_dataset_info_rejected_for_unsupported_datasets(tmp_path):
    (tmp_path / 'cat').mkdir()
    Image.new('RGB', (4, 4)).save(tmp_path / 'cat' / '0.png')
    info_path = tmp_path / 'info.json'
    info_path.write_text(json.dumps({'label_names': ['cat']}), encoding='utf-8')

    for ds_name in ('', 'torch/image_folder', 'hfds/foo', 'hfids/foo', 'tfds/foo', 'wds/'):
        with pytest.raises(ValueError, match="only supported for 'jsonl' datasets"):
            create_dataset(ds_name, root=str(tmp_path), dataset_info=str(info_path))
    for reader_name in ('', 'hfds/foo', 'hfids/foo', 'tfds/foo', 'wds/'):
        with pytest.raises(ValueError, match="only supported for 'jsonl' datasets"):
            create_reader(reader_name, root=str(tmp_path), dataset_info=str(info_path))
    # Empty / False dataset_info is ignored cleanly for non-JSONL datasets including torch/image_folder
    assert len(create_dataset('torch/image_folder', root=str(tmp_path), dataset_info='')) == 1
    assert len(create_dataset('torch/image_folder', root=str(tmp_path), dataset_info=False)) == 1
    assert len(create_dataset('', root=str(tmp_path), dataset_info=False)) == 1


def test_validate_split_class_maps(tmp_path):
    from timm.data import validate_split_class_maps

    # Identical or missing / empty / unnamed integer-keyed maps pass quietly
    assert validate_split_class_maps({'a': 0, 'b': 1}, {'a': 0, 'b': 1}) is None
    assert validate_split_class_maps({}, {'a': 0}) is None
    assert validate_split_class_maps({'a': 0}, None) is None
    assert validate_split_class_maps({0: 0}, {0: 1}) is None
    # Identical many-to-one merged class maps pass quietly
    assert validate_split_class_maps({'a': 0, 'b': 0, 'c': 1}, {'a': 0, 'b': 0, 'c': 1}) is None

    # Name conflict (different index for same name) raises
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps({'cat': 0, 'dog': 1, 'zebra': 2}, {'dog': 0, 'zebra': 1})

    # Index collision (disjoint names occupying the same index) raises
    with pytest.raises(ValueError, match='index collisions'):
        validate_split_class_maps({'a': 0, 'b': 1}, {'a': 0, 'c': 1})
    with pytest.raises(ValueError, match='index collisions'):
        validate_split_class_maps({'a': 0, 'b': 1}, {'a': 0, 'd': 0, 'b': 1})

    # Strict subset or extra eval class at an unused index warns without raising
    warn_sub = validate_split_class_maps({'a': 0, 'b': 1, 'c': 2}, {'a': 0, 'b': 1})
    assert warn_sub and 'absent from eval' in warn_sub
    warn_extra = validate_split_class_maps({'a': 0, 'b': 1}, {'a': 0, 'b': 1, 'c': 2})
    assert warn_extra and 'absent from train' in warn_extra
    # Subset of a many-to-one merged class map warns rather than false-erroring
    warn_merge = validate_split_class_maps({'a': 0, 'b': 0, 'c': 1}, {'a': 0, 'c': 1})
    assert warn_merge and 'absent from eval' in warn_merge

    # Works directly on folder datasets (ImageDataset via reader.class_to_idx and torchvision ImageFolder)
    for split, classes in (('train', ('a', 'b')), ('val', ('a', 'c'))):
        for cls in classes:
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            Image.new('RGB', (4, 4)).save(d / '0.png')
    for ds_name in ('', 'torch/image_folder'):
        ds_train = create_dataset(ds_name, root=str(tmp_path), split='train')
        ds_val = create_dataset(ds_name, root=str(tmp_path), split='val')
        with pytest.raises(ValueError, match='index collisions'):
            validate_split_class_maps(ds_train, ds_val)

    # Flat unlabeled val folder produces a clear unlabeled-root error rather than confusing eval=''
    flat_val = tmp_path / 'flat_val'
    flat_val.mkdir()
    Image.new('RGB', (4, 4)).save(flat_val / '0.png')
    ds_flat_val = create_dataset('', root=str(flat_val), split='')
    ds_lbl_train = create_dataset('', root=str(tmp_path), split='train')
    with pytest.raises(ValueError, match=r"unlabeled flat root.*--val-split ''"):
        validate_split_class_maps(ds_lbl_train, ds_flat_val)
    with pytest.raises(ValueError, match='Training split has no class subdirectories'):
        validate_split_class_maps(ds_flat_val, ds_lbl_train)
    assert validate_split_class_maps(ds_flat_val, ds_flat_val) is None
    with pytest.raises(ValueError, match='<unlabeled root>'):
        validate_split_class_maps({'a': 0, 'b': 1}, {'': 0, 'a': 1, 'b': 2})

    # Index-remapped splits with differing source vocabularies must compare final name->idx maps
    def _remapped_ds(c2i, source_names, *, remapped=True, dense=False):
        return types.SimpleNamespace(
            reader=types.SimpleNamespace(
                class_to_idx=c2i,
                _source_names=source_names,
                remap_class=remapped,
                dense_target=dense,
            )
        )

    # Swapped source vocabularies + shared index remap {"0": 1, "1": 0} conflict
    train_swapped = _remapped_ds({'0': 1, '1': 0}, {0: 'cat', 1: 'dog'})
    eval_swapped = _remapped_ds({'0': 1, '1': 0}, {0: 'dog', 1: 'cat'})
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps(train_swapped, eval_swapped)

    # End-to-end on real ReaderImageJsonl splits with swapped per-split _info.json and shared index remap
    jsonl_root = tmp_path / 'jsonl_swapped'
    for split_name, vocab in (('train', ['cat', 'dog']), ('val', ['dog', 'cat'])):
        sdir = jsonl_root / split_name
        sdir.mkdir(parents=True)
        Image.new('RGB', (4, 4)).save(sdir / '0.png')
        (sdir / 'metadata.jsonl').write_text(json.dumps({'file_name': '0.png', 'label': 0}) + '\n', encoding='utf-8')
        (sdir / '_info.json').write_text(json.dumps({'label_names': vocab}), encoding='utf-8')
    remap_path = jsonl_root / 'remap.json'
    remap_path.write_text(json.dumps({'0': 1, '1': 0}), encoding='utf-8')
    ds_j_train = create_dataset('jsonl', root=str(jsonl_root), split='train', class_map=str(remap_path))
    ds_j_val = create_dataset('jsonl', root=str(jsonl_root), split='val', class_map=str(remap_path))
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps(ds_j_train, ds_j_val)

    # Same vocab + shared index remap (including many-to-one merge) passes
    assert validate_split_class_maps(
        _remapped_ds({'0': 0, '1': 0, '2': 1}, {0: 'cat', 1: 'kitten', 2: 'dog'}),
        _remapped_ds({'0': 0, '1': 0, '2': 1}, {0: 'cat', 1: 'kitten', 2: 'dog'}),
    ) is None

    # Eval-only index remap that aligns a swapped eval vocabulary passes
    assert validate_split_class_maps(
        _remapped_ds({'cat': 0, 'dog': 1}, {0: 'cat', 1: 'dog'}, remapped=False),
        _remapped_ds({'0': 1, '1': 0}, {0: 'dog', 1: 'cat'}, remapped=True),
    ) is None

    # Dense targets always interpret keys as source indices even when class names are numeric strings
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps(
            _remapped_ds({'0': 0, '1': 1}, {0: '1', 1: '0'}, dense=True),
            _remapped_ds({'0': 0, '1': 1}, {0: '0', 1: '1'}, dense=True),
        )
    # Non-dense targets match numeric string names directly in remap_labels, so the same remap aligns them
    assert validate_split_class_maps(
        _remapped_ds({'0': 0, '1': 1}, {0: '1', 1: '0'}, dense=False),
        _remapped_ds({'0': 0, '1': 1}, {0: '0', 1: '1'}, dense=False),
    ) is None

    # Identity-map collision: different known names at index 0 under a shared numeric map raise
    with pytest.raises(ValueError, match='index collisions'):
        validate_split_class_maps(
            _remapped_ds({'0': 0}, {0: 'cat'}),
            _remapped_ds({'0': 0}, {0: 'kitten'}),
        )

    # Declared merge (in a split's name-keyed class_map or resolved vocabulary) warns instead of raising
    merge_map = {'cat': 0, 'kitten': 0, 'dog': 1}
    for t_ds, e_ds in (
            (_remapped_ds(merge_map, {0: 'cat', 1: 'dog'}), _remapped_ds(merge_map, {0: 'kitten', 1: 'dog'})),
            (_remapped_ds({'cat': 0, 'dog': 1}, {0: 'cat', 1: 'dog'}, remapped=False),
             _remapped_ds(merge_map, {0: 'kitten', 1: 'dog'})),
            (_remapped_ds(merge_map, {0: 'cat', 1: 'dog'}),
             _remapped_ds({'kitten': 0, 'dog': 1}, {0: 'kitten', 1: 'dog'}, remapped=False)),
    ):
        warn_declared = validate_split_class_maps(t_ds, e_ds)
        assert warn_declared and 'absent from eval' in warn_declared and 'absent from train' in warn_declared
    warn_dense_merge = validate_split_class_maps(
        _remapped_ds({'0': 0, '1': 0, '2': 1}, {0: 'cat', 2: 'dog'}, dense=True),
        _remapped_ds({'0': 0, '1': 0, '2': 1}, {0: 'cat', 1: 'kitten', 2: 'dog'}, dense=True),
    )
    assert warn_dense_merge and 'absent from train' in warn_dense_merge

    # Nameless remapped split (no declared source vocab or string targets) returns None without guessing
    assert validate_split_class_maps(
        _remapped_ds({'0': 1, '1': 0}, {0: 'cat', 1: 'dog'}),
        _remapped_ds({'0': 1, '1': 0}, {}),
    ) is None
    assert validate_split_class_maps(
        _remapped_ds({'0': 1, '1': 0}, {}),
        _remapped_ds({'0': 0, '1': 1}, {}),
    ) is None

    # Aligned sparse subset under a shared index remap warns on missing train class without raising
    warn_sparse = validate_split_class_maps(
        _remapped_ds({'0': 1, '1': 0}, {0: 'cat', 1: 'dog'}),
        _remapped_ds({'0': 1, '1': 0}, {1: 'dog'}),
    )
    assert warn_sparse and 'absent from eval' in warn_sparse
    # Both splits sparse with identical shared remap pass quietly
    assert validate_split_class_maps(
        _remapped_ds({'0': 1, '1': 0}, {1: 'dog'}),
        _remapped_ds({'0': 1, '1': 0}, {1: 'dog'}),
    ) is None
    # Symmetric sparse train subset warns on extra eval class without raising
    warn_sparse_train = validate_split_class_maps(
        _remapped_ds({'0': 1, '1': 0}, {1: 'dog'}),
        _remapped_ds({'0': 1, '1': 0}, {0: 'cat', 1: 'dog'}),
    )
    assert warn_sparse_train and 'absent from train' in warn_sparse_train
    # Sparse subset with a real label conflict still raises
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps(
            _remapped_ds({'0': 1, '1': 0}, {0: 'cat', 1: 'dog'}),
            _remapped_ds({'0': 1, '1': 0}, {0: 'dog'}),
        )

    # End-to-end on ReaderImageJsonl sparse val subset + shared index remap
    sparse_root = tmp_path / 'jsonl_sparse_val'
    for split_name, info_names, label_val in (
        ('train', {'0': 'cat', '1': 'dog'}, 0),
        ('val', {'1': 'dog'}, 1),
    ):
        sdir = sparse_root / split_name
        sdir.mkdir(parents=True)
        Image.new('RGB', (4, 4)).save(sdir / '0.png')
        (sdir / 'metadata.jsonl').write_text(
            json.dumps({'file_name': '0.png', 'label': label_val}) + '\n', encoding='utf-8',
        )
        (sdir / '_info.json').write_text(json.dumps({'label_names': info_names}), encoding='utf-8')
    sparse_remap = sparse_root / 'remap.json'
    sparse_remap.write_text(json.dumps({'0': 1, '1': 0}), encoding='utf-8')
    ds_sp_train = create_dataset('jsonl', root=str(sparse_root), split='train', class_map=str(sparse_remap))
    ds_sp_val = create_dataset('jsonl', root=str(sparse_root), split='val', class_map=str(sparse_remap))
    warn_sp_e2e = validate_split_class_maps(ds_sp_train, ds_sp_val)
    assert warn_sp_e2e and 'absent from eval' in warn_sp_e2e

    # Tar archives expose class_to_idx so split validation and label export catch conflicting tar splits
    import io
    import tarfile
    from timm.data import dataset_info_from_dataset

    def _make_tar(tar_path, class_names):
        with tarfile.open(tar_path, 'w') as tf:
            for cls in class_names:
                buf = io.BytesIO()
                Image.new('RGB', (4, 4)).save(buf, format='PNG')
                data = buf.getvalue()
                ti = tarfile.TarInfo(name=f'{cls}/0.png')
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))

    train_tar = tmp_path / 'train.tar'
    val_tar = tmp_path / 'val.tar'
    _make_tar(train_tar, ['cat', 'dog'])
    _make_tar(val_tar, ['dog'])
    ds_tar_train = create_dataset('', root=str(train_tar), split='')
    ds_tar_val = create_dataset('', root=str(val_tar), split='')
    assert ds_tar_train.reader.class_to_idx == {'cat': 0, 'dog': 1}
    assert dataset_info_from_dataset(ds_tar_train, num_classes=2).label_names() == ['cat', 'dog']
    with pytest.raises(ValueError, match='label index mismatches'):
        validate_split_class_maps(ds_tar_train, ds_tar_val)


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_columns_corrupt_retry_metadata_only_and_class_map_subset(tmp_path, monkeypatch):
    import tarfile
    from PIL import Image
    from timm.data import create_dataset, create_loader

    # 1. Corrupt image retry carries replacement sample's filename and metadata
    jsonl_dir = tmp_path / 'retry_jsonl'
    jsonl_dir.mkdir()
    (jsonl_dir / 'bad.png').write_bytes(b'not-a-valid-png')
    Image.new('RGB', (8, 8), color=(120, 120, 120)).save(jsonl_dir / 'good.png')
    records = [
        {'file_name': 'bad.png', 'label': 'cat', 'meta': {'caption': 'wrong-caption'}},
        {'file_name': 'good.png', 'label': 'dog', 'meta': {'caption': 'right-caption'}},
    ]
    (jsonl_dir / 'metadata.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in records) + '\n', encoding='utf-8',
    )
    ds_retry = create_dataset(
        'jsonl', root=str(jsonl_dir), split='', columns=('input', 'filename', 'meta/caption'),
    )
    sample0 = ds_retry[0]
    assert sample0['filename'] == 'good.png'
    assert sample0['meta/caption'] == 'right-caption'
    assert 'target' not in sample0

    for use_pref in (False, True):
        loader = create_loader(
            create_dataset('jsonl', root=str(jsonl_dir), split='', columns=('input', 'filename', 'meta/caption')),
            input_size=(3, 8, 8), batch_size=2, num_workers=0,
            use_prefetcher=use_pref, device=torch.device('cpu'),
        )
        batch = next(iter(loader))
        assert batch['input'].shape == (2, 3, 8, 8)
        assert batch['filename'] == ['good.png', 'good.png']
        assert batch['meta/caption'] == ['right-caption', 'right-caption']

    # 2. Metadata-only columns=('filename',) skips opening corrupt or missing images across readers & loaders
    (jsonl_dir / 'missing.png').unlink(missing_ok=True)
    (jsonl_dir / 'metadata.jsonl').write_text(
        json.dumps({'file_name': 'bad.png', 'meta': {'tags': [1, 2]}}) + '\n'
        + json.dumps({'file_name': 'missing.png', 'meta': {'tags': []}}) + '\n',
        encoding='utf-8',
    )
    ds_meta = create_dataset('jsonl', root=str(jsonl_dir), split='', columns=('filename', 'meta/tags'))
    assert [ds_meta[i] for i in range(2)] == [
        {'filename': 'bad.png', 'meta/tags': [1, 2]},
        {'filename': 'missing.png', 'meta/tags': []},
    ]
    for use_pref in (False, True):
        meta_loader = create_loader(
            ds_meta, input_size=(3, 8, 8), batch_size=2, num_workers=0,
            use_prefetcher=use_pref, device=torch.device('cpu'),
        )
        assert list(meta_loader) == [{'filename': ['bad.png', 'missing.png'], 'meta/tags': [[1, 2], []]}]

    # Folder and tar metadata-only columns=('filename',) also avoid opening corrupt image bytes
    corrupt_folder = tmp_path / 'corrupt_folder' / 'cls0'
    corrupt_folder.mkdir(parents=True)
    (corrupt_folder / 'broken.jpg').write_bytes(b'corrupt')
    ds_folder_meta = create_dataset(
        '', root=str(corrupt_folder.parent), split='', columns=('filename',), filename_basename=True,
    )
    assert ds_folder_meta[0] == {'filename': 'broken.jpg'}

    corrupt_tar = tmp_path / 'corrupt.tar'
    with tarfile.open(corrupt_tar, 'w') as tf:
        ti = tarfile.TarInfo(name='cls0/broken.jpg')
        ti.size = 7
        tf.addfile(ti, io.BytesIO(b'corrupt'))
    ds_tar_meta = create_dataset('', root=str(corrupt_tar), split='', columns=('filename',))
    assert ds_tar_meta[0] == {'filename': 'cls0/broken.jpg'}

    # 3. --class-map preserves sample-selection filtering on folder & tar even when 'target' is omitted
    subset_root = tmp_path / 'four_class'
    tar_subset = tmp_path / 'four_class.tar'
    with tarfile.open(tar_subset, 'w') as tf:
        for idx, cls in enumerate(('bird', 'cat', 'dog', 'fish')):
            cdir = subset_root / cls
            cdir.mkdir(parents=True)
            img_path = cdir / f'{cls}.png'
            Image.new('RGB', (8, 8), color=(idx * 40, idx * 40, idx * 40)).save(img_path)
            raw = img_path.read_bytes()
            ti = tarfile.TarInfo(name=f'{cls}/{cls}.png')
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    cmap_file = tmp_path / 'subset_map.txt'
    cmap_file.write_text('dog\nfish\n', encoding='utf-8')
    for root_arg in (str(subset_root), str(tar_subset)):
        ds_sub = create_dataset(
            '', root=root_arg, split='', class_map=str(cmap_file),
            columns=('input', 'filename'), filename_basename=True,
        )
        assert [ds_sub[i]['filename'] for i in range(len(ds_sub))] == ['dog.png', 'fish.png']
        assert all('target' not in ds_sub[i] for i in range(len(ds_sub)))

    pytest.importorskip('pandas')
    import timm
    import inference
    monkeypatch.setattr(
        inference, 'create_model', lambda *a, **kw: timm.create_model('resnet10t', pretrained=False, num_classes=2),
    )
    out_dir = tmp_path / 'subset_inf'
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--data-dir', str(subset_root), '--split', '',
        '--class-map', str(cmap_file), '--model', 'resnet10t', '--num-classes', '2',
        '--workers', '0', '--batch-size', '2', '--device', 'cpu',
        '--results-dir', str(out_dir), '--results-file', 'sub', '--results-format', 'json',
        '--label-type', 'none', '--include-index', '--no-console-results',
    ])
    inference.main()
    sub_preds = json.loads((out_dir / 'sub.json').read_text(encoding='utf-8'))
    assert set(sub_preds.keys()) == {'dog.png', 'fish.png'}


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_columns_augmix_scheduled_and_boundaries(tmp_path, monkeypatch):
    from timm.data import AugMixDataset, FastCollateMixup, create_dataset, create_loader
    from timm.data.naflex_dataset import NaFlexCollator

    ds_dir = tmp_path / 'aug_ds'
    ds_dir.mkdir()
    Image.new('RGB', (8, 8), color=(10, 10, 10)).save(ds_dir / 'a.png')
    Image.new('RGB', (8, 8), color=(200, 200, 200)).save(ds_dir / 'b.png')
    (ds_dir / 'metadata.jsonl').write_text(
        json.dumps({'file_name': 'a.png', 'label': 0, 'tag': 'ta'}) + '\n'
        + json.dumps({'file_name': 'b.png', 'label': 1, 'tag': 'tb'}) + '\n',
        encoding='utf-8',
    )

    # AugMixDataset with prefetcher repeats metadata in view-major [A, B, A, B] order; non-prefetcher keeps [A, B]
    for use_pref in (True, False):
        base_ds = create_dataset(
            'jsonl', root=str(ds_dir), split='',
            columns=('filename', 'input', 'target', 'tag'),
        )
        aug_ds = AugMixDataset(base_ds, num_splits=2)
        loader = create_loader(
            aug_ds, input_size=(3, 8, 8), batch_size=2, is_training=True,
            auto_augment='original', num_aug_splits=2, num_workers=0,
            use_prefetcher=use_pref, device=torch.device('cpu'),
        )
        batch = next(iter(loader))
        assert list(batch.keys()) == ['filename', 'input', 'target', 'tag']
        if use_pref:
            assert batch['input'].shape == (4, 3, 8, 8)
            assert len(batch['filename']) == 4
            assert batch['filename'][:2] == batch['filename'][2:]
            assert batch['tag'][:2] == batch['tag'][2:]
            assert batch['target'].tolist()[:2] == batch['target'].tolist()[2:]
        else:
            assert isinstance(batch['input'], list) and len(batch['input']) == 2
            assert batch['input'][0].shape == (2, 3, 8, 8)
            assert len(batch['filename']) == 2
            assert len(batch['tag']) == 2
            assert batch['target'].shape == (2,)

    # ScheduledTransformDataset supports dict columns
    sched_ds = create_dataset('jsonl', root=str(ds_dir), split='', columns=('input', 'filename', 'target'))
    sched_loader = create_loader(
        sched_ds, input_size=(3, 8, 8), input_size_choices=(8, 12), batch_size=2,
        is_training=True, num_workers=0, use_prefetcher=True, device=torch.device('cpu'),
    )
    sched_batch = next(iter(sched_loader))
    assert sched_batch['input'].shape[0] == 2 and sched_batch['input'].shape[2] in (8, 12)
    assert set(sched_batch['filename']) == {'a.png', 'b.png'}

    # Boundary errors: torch/* rejects 'filename'/filename_key/extras while supporting input_img_mode and ('input',)
    with pytest.raises(ValueError, match='torch/\\* datasets do not provide sample filenames'):
        create_dataset('torch/cifar10', root=str(tmp_path), columns=('input', 'filename'))
    with pytest.raises(ValueError, match="torch/\\* datasets do not support 'filename_key'"):
        create_dataset('torch/cifar10', root=str(tmp_path), filename_key='id')
    with pytest.raises(ValueError, match='torch/\\* datasets do not support extra columns'):
        create_dataset('torch/cifar10', root=str(tmp_path), columns=('input', 'meta'))

    pytest.importorskip('pandas')
    import pickle
    import timm
    import inference
    import timm.data.dataset_factory as ds_factory

    class _FakeMnist(torch.utils.data.Dataset):
        def __init__(self, transform=None, **kwargs):
            self.transform = transform

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            img = Image.new('L', (8, 8), color=idx * 80)
            return (self.transform(img) if self.transform is not None else img), idx

    class _FakeINat(torch.utils.data.Dataset):
        def __init__(self, transform=None, target_type='full', **kwargs):
            self.transform = transform
            self.target_type = target_type

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            img = Image.new('RGB', (8, 8), color=(idx * 50, idx * 50, idx * 50))
            target = (idx, idx + 10) if isinstance(self.target_type, list) else idx
            return (self.transform(img) if self.transform is not None else img), target

    monkeypatch.setitem(ds_factory._TORCH_BASIC_DS, 'mnist', _FakeMnist)
    monkeypatch.setattr(ds_factory, 'has_inaturalist', True)
    monkeypatch.setattr(ds_factory, 'INaturalist', _FakeINat, raising=False)

    # TorchvisionDataset applies input_img_mode in both tuple and columns modes
    ds_mnist_rgb = create_dataset('torch/mnist', root=str(tmp_path), split='validation', input_img_mode='RGB')
    assert ds_mnist_rgb[0][0].mode == 'RGB' and ds_mnist_rgb[0][1] == 0
    ds_inat_gray = create_dataset(
        'torch/inat', root=str(tmp_path), split='validation', input_img_mode='L', columns=('input',),
    )
    assert ds_inat_gray[0]['input'].mode == 'L'

    tv_folder = tmp_path / 'tv_folder' / 'c0'
    tv_folder.mkdir(parents=True)
    Image.new('RGB', (6, 6)).save(tv_folder / '0.png')
    ds_tv = create_dataset('torch/image_folder', root=str(tv_folder.parent), search_split=False, input_img_mode='L')
    ds_tv_rt = pickle.loads(pickle.dumps(ds_tv))
    assert ds_tv_rt.class_to_idx == {'c0': 0} and ds_tv_rt[0][0].mode == 'L'

    # Subset works both inside TorchvisionDataset (via create_loader) and wrapping TorchvisionDataset (__getitems__)
    from timm.data import TorchvisionDataset
    tv_over_subset = TorchvisionDataset(
        torch.utils.data.Subset(_FakeMnist(), [1]), input_img_mode='RGB', columns=('input',),
    )
    tv_sub_loader = create_loader(
        tv_over_subset, input_size=(3, 8, 8), batch_size=1, num_workers=0, use_prefetcher=True,
        device=torch.device('cpu'),
    )
    assert next(iter(tv_sub_loader))['input'].shape == (1, 3, 8, 8)

    subset_over_tv = torch.utils.data.Subset(ds_mnist_rgb, [1, 0])
    assert [(im.mode, t) for im, t in subset_over_tv[[0, 1]]] == [('RGB', 1), ('RGB', 0)]
    assert [(im.mode, t) for im, t in subset_over_tv.__getitems__([0, 1])] == [('RGB', 1), ('RGB', 0)]

    # Wrapping a Subset keeps class_to_idx, does not leak full .targets to class_weights.iter_targets,
    # and does not clear transforms on sibling Subsets sharing the same base dataset
    import class_weights

    class _ThreeClassDs(torch.utils.data.Dataset):
        def __init__(self, transform=None):
            self.transform = transform
            self.targets = [0, 1, 2]
            self.class_to_idx = {'a': 0, 'b': 1, 'c': 2}

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            img = Image.new('L', (6, 6), color=idx * 40)
            return (self.transform(img) if self.transform is not None else img), self.targets[idx]

    shared_base = _ThreeClassDs(transform=lambda im: ('ORIG_TF', im.mode))
    sub_train = torch.utils.data.Subset(shared_base, [2, 0, 2])
    sub_val = torch.utils.data.Subset(shared_base, [1])
    wrapped_train = TorchvisionDataset(sub_train, input_img_mode='RGB')
    assert wrapped_train.class_to_idx == {'a': 0, 'b': 1, 'c': 2}
    assert not hasattr(wrapped_train, 'targets')
    assert list(class_weights.iter_targets(wrapped_train)) == [2, 0, 2]
    assert wrapped_train[0] == (('ORIG_TF', 'RGB'), 2)
    # Sibling split still sees its original transform on shared_base
    assert sub_val[0] == (('ORIG_TF', 'L'), 1)

    monkeypatch.setattr(
        inference, 'create_model', lambda *a, **kw: timm.create_model('resnet10t', pretrained=False, num_classes=2),
    )
    torch_out = tmp_path / 'torch_out'
    for ds_arg, split_arg, out_stem in (
            ('torch/mnist', 'validation', 'mnist'),
            ('torch/inat', 'family_genus/val', 'inat'),
    ):
        monkeypatch.setattr('sys.argv', [
            'inference.py', '--dataset', ds_arg, '--data-dir', str(tmp_path),
            '--split', split_arg, '--no-filename', '--model', 'resnet10t', '--num-classes', '2',
            '--workers', '0', '--batch-size', '2', '--device', 'cpu',
            '--results-dir', str(torch_out), '--results-file', out_stem, '--results-format', 'json',
            '--label-type', 'none', '--include-index', '--no-console-results',
        ])
        inference.main()
        assert len(json.loads((torch_out / f'{out_stem}.json').read_text(encoding='utf-8'))) == 2
    with pytest.raises(ValueError, match='additional_features'):
        create_dataset('jsonl', root=str(ds_dir), split='', columns=('input',), additional_features='tag')
    with pytest.raises(ValueError, match="does not support 'filename_key'"):
        create_dataset('', root=str(ds_dir), split='', filename_key='id')
    with pytest.raises(TypeError, match='FastCollateMixup'):
        FastCollateMixup(num_classes=2)([{'input': torch.zeros((3, 4, 4), dtype=torch.uint8), 'target': 0}] * 2)
    with pytest.raises(TypeError, match='NaFlexCollator'):
        NaFlexCollator()([{'input': {}, 'target': 0}])

    # ReaderTfds mocked test (covers TFDS columns, SkipDecoding, bytes/int64 IDs, and schema validation)
    fake_tf = types.ModuleType('tensorflow')
    fake_tf.config = types.SimpleNamespace(set_visible_devices=lambda *a, **kw: None)
    fake_tf.distribute = types.SimpleNamespace(InputContext=lambda **kw: kw)
    fake_tf.image = types.SimpleNamespace(decode_jpeg=lambda img, **kw: img)
    fake_tf.data = types.SimpleNamespace(
        Options=lambda: types.SimpleNamespace(
            threading=types.SimpleNamespace(private_threadpool_size=1, max_intra_op_parallelism=1),
        ),
    )
    fake_tfds = types.ModuleType('tensorflow_datasets')
    fake_tfds.even_splits = lambda split, n, drop_remainder=False: [split] * n
    fake_tfds.decode = types.SimpleNamespace(
        make_decoder=lambda: (lambda fn: (lambda **kw: ('DECODE', kw))),
        SkipDecoding=lambda: 'SKIP_DECODE',
    )
    fake_tfds.ReadConfig = lambda **kw: kw
    fake_tfds.as_numpy = lambda ds: ds._samples

    class _FakeTfdsPipeline:
        def __init__(self, samples):
            self._samples = samples
            self.last_shuffle_buf = None
            self.last_prefetch_buf = None

        def with_options(self, _):
            return self

        def repeat(self, count=None):
            if count is None:
                return _FakeTfdsPipeline(self._samples * 8)
            return _FakeTfdsPipeline(self._samples * count)

        def shuffle(self, buf_size, seed=None):
            assert buf_size >= 1
            self.last_shuffle_buf = buf_size
            return self

        def prefetch(self, buf_size):
            assert buf_size >= 1
            self.last_prefetch_buf = buf_size
            return self

    class _FakeFeaturesDict:
        """Duck-typed container matching TFDS FeaturesDict (exposes .items() without inheriting Mapping)."""

        def __init__(self, d):
            self._d = {k: (_FakeFeaturesDict(v) if isinstance(v, dict) else v) for k, v in d.items()}

        def __getitem__(self, k):
            return self._d[k]

        def __contains__(self, k):
            return k in self._d

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

        def keys(self):
            return self._d.keys()

        def items(self):
            return self._d.items()

        def get(self, k, default=None):
            return self._d.get(k, default)

    class _FakeSequence:
        def __init__(self, feature):
            self.feature = _FakeFeaturesDict(feature) if isinstance(feature, dict) else feature

    fake_tfds.features = types.SimpleNamespace(FeaturesDict=_FakeFeaturesDict, Sequence=_FakeSequence)

    def _validate_tfds_decoders(schema, dec):
        while not isinstance(schema, _FakeFeaturesDict) and hasattr(schema, 'feature'):
            schema = schema.feature
        if isinstance(schema, _FakeFeaturesDict):
            if dec is not None and not isinstance(dec, dict):
                raise ValueError(f'FeaturesDict received a non dict item: {dec}')
            if isinstance(dec, dict):
                unknown = set(dec.keys()) - set(schema.keys())
                if unknown:
                    raise ValueError(f'Unrecognized keys: {sorted(unknown)}')
                for k, sub_schema in schema.items():
                    _validate_tfds_decoders(sub_schema, dec.get(k))

    def _lookup_decoder(dec, path):
        cur = dec
        for part in path.split('/'):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    class _FakeTfdsBuilder:
        def __init__(self, features, samples, corrupt_keys=()):
            from collections.abc import Mapping
            wrapped = _FakeFeaturesDict(features)
            assert not isinstance(wrapped, Mapping)
            self.info = types.SimpleNamespace(
                features=wrapped,
                splits={'validation': types.SimpleNamespace(num_examples=len(samples), num_shards=1)},
            )
            self._samples = samples
            self._corrupt_keys = set(corrupt_keys)
            self.last_decoders = None

        def as_dataset(self, decoders=None, **kwargs):
            _validate_tfds_decoders(self.info.features, decoders)
            for key in self._corrupt_keys:
                if _lookup_decoder(decoders, key) != 'SKIP_DECODE':
                    raise OSError(f'Decoded unrequested corrupt feature {key}')
            self.last_decoders = decoders
            return _FakeTfdsPipeline(self._samples)

    import numpy as np
    tfds_samples = [
        {
            'image': np.zeros((4, 4, 3), dtype=np.uint8),
            'mask': b'corrupt',
            'id': np.bytes_(b'camera-7/0000'),
            'meta': {'n': np.int64(0), 'mask': b'corrupt'},
        },
        {
            'image': np.ones((4, 4, 3), dtype=np.uint8),
            'mask': b'corrupt',
            'id': np.bytes_(b'camera-7/0001'),
            'meta': {'n': np.int64(1), 'mask': b'corrupt'},
        },
    ]
    builder = _FakeTfdsBuilder(
        {'image': object(), 'mask': object(), 'id': object(), 'meta': {'n': object(), 'mask': object()}},
        tfds_samples,
        corrupt_keys=('mask', 'meta/mask'),
    )
    fake_tfds.builder = lambda name, data_dir=None: builder
    monkeypatch.setitem(sys.modules, 'tensorflow', fake_tf)
    monkeypatch.setitem(sys.modules, 'tensorflow_datasets', fake_tfds)
    sys.modules.pop('timm.data.readers.reader_tfds', None)

    ds_tfds = create_dataset(
        'tfds/mock', split='validation', columns=('input', 'filename', 'meta/n'), filename_basename=True,
    )
    tfds_out = list(ds_tfds)
    assert [r['filename'] for r in tfds_out] == ['camera-7/0000', 'camera-7/0001']
    assert [int(r['meta/n']) for r in tfds_out] == [0, 1]
    assert builder.last_decoders['meta'] == {'mask': 'SKIP_DECODE'}

    # TFDS schema with custom input_key and unused nested FeaturesDict + Sequence(FeaturesDict)
    photo_samples = [
        {
            'photo': np.zeros((4, 4, 3), dtype=np.uint8),
            'sample_id': np.bytes_(b's0'),
            'annotations': {'class_id': 0, 'mask': b'corrupt'},
            'objects': {'box': [], 'mask': b'corrupt'},
        },
        {
            'photo': np.ones((4, 4, 3), dtype=np.uint8),
            'sample_id': np.bytes_(b's1'),
            'annotations': {'class_id': 1, 'mask': b'corrupt'},
            'objects': {'box': [], 'mask': b'corrupt'},
        },
    ]
    photo_builder = _FakeTfdsBuilder(
        {
            'photo': object(),
            'sample_id': object(),
            'annotations': {'class_id': object(), 'mask': object()},
            'objects': _FakeSequence({'box': object(), 'mask': object()}),
        },
        photo_samples,
        corrupt_keys=('annotations/mask', 'objects/mask'),
    )
    fake_tfds.builder = lambda name, data_dir=None: photo_builder
    ds_tfds_meta = create_dataset(
        'tfds/photo', split='validation', columns=('filename',), filename_key='sample_id',
    )
    assert [r['filename'] for r in ds_tfds_meta] == ['s0', 's1']
    assert photo_builder.last_decoders == {
        'photo': 'SKIP_DECODE',
        'annotations': {'class_id': 'SKIP_DECODE', 'mask': 'SKIP_DECODE'},
        'objects': {'box': 'SKIP_DECODE', 'mask': 'SKIP_DECODE'},
    }

    ds_tfds_photo = create_dataset(
        'tfds/photo',
        split='validation',
        input_key='photo',
        columns=('input', 'filename'),
        filename_key='sample_id',
    )
    photo_rows = list(ds_tfds_photo)
    assert [r['filename'] for r in photo_rows] == ['s0', 's1']
    assert all(r['input'].size == (4, 4) for r in photo_rows)
    assert photo_builder.last_decoders['annotations'] == {'class_id': 'SKIP_DECODE', 'mask': 'SKIP_DECODE'}
    assert photo_builder.last_decoders['objects'] == {'box': 'SKIP_DECODE', 'mask': 'SKIP_DECODE'}

    # Default tuple mode (columns=None) keeps the legacy input-only decoder dict without SkipDecoding
    clean_photo_builder = _FakeTfdsBuilder(
        {
            'photo': object(),
            'label': object(),
            'annotations': {'class_id': object(), 'mask': object()},
        },
        [
            {'photo': np.zeros((4, 4, 3), dtype=np.uint8), 'label': 0, 'annotations': {'class_id': 0, 'mask': b''}},
            {'photo': np.ones((4, 4, 3), dtype=np.uint8), 'label': 1, 'annotations': {'class_id': 1, 'mask': b''}},
        ],
    )
    fake_tfds.builder = lambda name, data_dir=None: clean_photo_builder
    ds_tfds_tuple = create_dataset('tfds/photo_tuple', split='validation', input_key='photo')
    assert [t for _, t in ds_tfds_tuple] == [0, 1]
    assert clean_photo_builder.last_decoders == {'photo': ('DECODE', {'channels': 3})}

    fake_tfds.builder = lambda name, data_dir=None: builder
    with pytest.warns(FutureWarning, match='deprecated'):
        assert ds_tfds.filenames() == ['camera-7/0000', 'camera-7/0001']

    # Positional constructor check across Folder and JSONL readers
    from timm.data.readers.reader_image_folder import ReaderImageFolder
    from timm.data.readers.reader_image_jsonl import ReaderImageJsonl
    folder_pos_dir = tmp_path / 'pos_folder' / 'c0'
    folder_pos_dir.mkdir(parents=True)
    Image.new('RGB', (4, 4)).save(folder_pos_dir / '0.png')
    r_folder = ReaderImageFolder(str(folder_pos_dir.parent), '', '.png')
    assert r_folder.columns is None
    r_jsonl = ReaderImageJsonl(
        str(ds_dir), '', '', None, None, 'file_name', 'label', None, None, 'tag', True, True,
    )
    assert r_jsonl.columns is None and r_jsonl.additional_features == ['tag']

    # Anonymous TFDS schema fails fast at __init__ when 'filename' is requested
    anon_builder = _FakeTfdsBuilder({'image': object()}, [{'image': np.zeros((4, 4, 3), dtype=np.uint8)}])
    fake_tfds.builder = lambda name, data_dir=None: anon_builder
    with pytest.raises(ValueError, match='ReaderTfds: could not resolve sample filename'):
        create_dataset('tfds/anon', split='validation', columns=('input', 'filename'))

    # Unsized TFDS split (num_examples=0), num_samples override, repeats, and num_samples < num_workers buffer clamp
    unsized_builder = _FakeTfdsBuilder(
        {'image': object(), 'label': object()},
        [{'image': np.zeros((4, 4, 3), dtype=np.uint8), 'label': 0}],
    )
    unsized_builder.info.splits['validation'].num_examples = 0
    fake_tfds.builder = lambda name, data_dir=None: unsized_builder
    ds_tfds_unsized = create_dataset('tfds/unsized', split='validation')
    with pytest.raises(TypeError):
        len(ds_tfds_unsized)
    assert [t for _, t in ds_tfds_unsized] == [0]
    with pytest.raises(ValueError, match='no known sample count'):
        create_dataset('tfds/unsized', split='validation', is_training=True)
    ds_tfds_override = create_dataset(
        'tfds/unsized', split='validation', is_training=True, num_samples=1, batch_size=2,
    )
    ds_tfds_override.set_loader_cfg(num_workers=4)
    assert len(ds_tfds_override) == 8
    assert len(list(ds_tfds_override)) == 2  # single process yields 1 rounded up to batch_size=2
    ds_tfds_rep = create_dataset('tfds/unsized', split='validation', repeats=2)
    assert [t for _, t in ds_tfds_rep] == [0, 0]

    # TFDS Text (tf.string -> bytes) targets decode through class_map and preserve digit-shaped string class names
    from timm.data import dataset_info_from_dataset as _ds_info_from_ds
    text_feat = types.SimpleNamespace(tf_dtype=types.SimpleNamespace(name='string'))
    text_builder = _FakeTfdsBuilder(
        {'image': object(), 'label': text_feat, 'tags': _FakeSequence(text_feat)},
        [
            {'image': np.zeros((4, 4, 3), dtype=np.uint8), 'label': b'0', 'tags': np.array([b'cat', b'dog'], object)},
            {'image': np.ones((4, 4, 3), dtype=np.uint8), 'label': b'1', 'tags': np.array([b'dog'], object)},
        ],
    )
    fake_tfds.builder = lambda name, data_dir=None: text_builder
    ds_tfds_text = create_dataset('tfds/text', split='validation', class_map={'0': 1, '1': 0})
    assert [t for _, t in ds_tfds_text] == [1, 0]
    assert _ds_info_from_ds(ds_tfds_text, num_classes=2).label_names() == ['1', '0']
    ds_tfds_text_seq = create_dataset(
        'tfds/text', split='validation', target_key='tags', class_map={'cat': 1, 'dog': 0},
    )
    assert [t for _, t in ds_tfds_text_seq] == [[1, 0], [0]]

    # Non-UTF-8 binary byte targets reach custom target_transform intact when remap_class is False,
    # and dense (multihot) remapping still runs when remap_class is True
    raw_blob = b'\xff\xd8\x00\xfe'
    bin_builder = _FakeTfdsBuilder(
        {'image': object(), 'label': object(), 'mh': object()},
        [{'image': np.zeros((4, 4, 3), dtype=np.uint8), 'label': raw_blob, 'mh': np.array([1.0, 0.0], np.float32)}],
    )
    fake_tfds.builder = lambda name, data_dir=None: bin_builder
    ds_tfds_bin = create_dataset(
        'tfds/bin', split='validation', target_transform=lambda raw: (len(raw), raw[0]),
    )
    assert [t for _, t in ds_tfds_bin] == [(4, 0xff)]
    ds_tfds_dense = create_dataset(
        'tfds/bin', split='validation', target_key='mh', target_format='multihot', class_map={0: 1, 1: 0},
    )
    assert [t for _, t in ds_tfds_dense] == [[0.0, 1.0]]
    sys.modules.pop('timm.data.readers.reader_tfds', None)

    # P1/P2/P7b/P8/P9 regression checks: string/bytes has_field, NaFlex dict rejection, Iterable None->-1,
    # truncated decode retry with input_img_mode='', closed reader handles, and wrapper dataset_info extraction
    from timm.data import IterableImageDataset, ScheduledTransformDataset, dataset_info_from_dataset
    from timm.data.naflex_dataset import NaFlexMapDatasetWrapper
    from timm.data.readers.targets import has_field

    assert not has_field({'caption': 'cat/dog', 'raw': b'abc'}, 'caption/cat')
    assert not has_field({'caption': 'cat/dog', 'raw': b'abc'}, 'raw/97')

    with pytest.raises(TypeError, match='dict sample columns'):
        NaFlexMapDatasetWrapper(sched_ds, patch_size=4, seq_lens=[4], max_tokens_per_batch=8)

    class _DictMapDs(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {'input': Image.new('RGB', (8, 8)), 'target': idx}

    naflex_custom = NaFlexMapDatasetWrapper(_DictMapDs(), patch_size=4, seq_lens=[4], max_tokens_per_batch=8)
    with pytest.raises(TypeError, match='dict sample columns'):
        next(iter(naflex_custom))

    class _NoneTargetStream:
        def __iter__(self):
            yield Image.new('RGB', (4, 4)), None

    iter_tuple_ds = IterableImageDataset(
        '', reader=_NoneTargetStream(), target_transform=lambda x: (_ for _ in ()).throw(AssertionError(x)),
    )
    assert next(iter(iter_tuple_ds))[1] == -1

    class _NoneTargetDictStream:
        def __iter__(self):
            yield {'input': Image.new('RGB', (4, 4)), 'target': None}

    iter_dict_ds = IterableImageDataset(
        '', reader=_NoneTargetDictStream(), target_transform=lambda x: (_ for _ in ()).throw(AssertionError(x)),
    )
    assert next(iter(iter_dict_ds))['target'] == -1

    # ImageDataset with input_img_mode='' retries truncated images and closes reader streams (including load_bytes=True)
    raw_mode_dir = tmp_path / 'raw_mode'
    (raw_mode_dir / 'cat').mkdir(parents=True)
    (raw_mode_dir / 'dog').mkdir()
    (raw_mode_dir / 'cat' / '0_bad.jpg').write_bytes(b'\xff\xd8\xff\xe0\x00\x10JFIF')  # truncated JPEG header
    Image.new('L', (6, 6), color=99).save(raw_mode_dir / 'dog' / '1_ok.png')
    ds_raw_mode = create_dataset('', root=str(raw_mode_dir), input_img_mode='')
    img_ok, tgt_ok = ds_raw_mode[0]
    assert img_ok.mode == 'L' and tgt_ok == 1
    ds_bytes = create_dataset('', root=str(raw_mode_dir), load_bytes=True)
    assert isinstance(ds_bytes[1][0], bytes) and len(ds_bytes[1][0]) > 0

    closed_flags = []

    class _TrackingStreamReader:
        want_input = True

        def __len__(self):
            return 1

        def __getitem__(self, idx):
            buf = io.BytesIO()
            Image.new('RGB', (4, 4)).save(buf, format='PNG')
            raw = io.BytesIO(buf.getvalue())
            orig_close = raw.close

            def _tracked_close():
                closed_flags.append(True)
                orig_close()

            raw.close = _tracked_close
            return raw, 0

    from timm.data import ImageDataset
    _ = ImageDataset('', reader=_TrackingStreamReader(), input_img_mode='RGB')[0]
    _ = ImageDataset('', reader=_TrackingStreamReader(), load_bytes=True)[0]
    assert closed_flags == [True, True]

    # dataset_info_from_dataset unwraps AugMixDataset and ScheduledTransformDataset
    wrapped_info = dataset_info_from_dataset(
        ScheduledTransformDataset(AugMixDataset(ds_raw_mode, num_splits=2), transforms=[lambda x: x]),
    )
    assert wrapped_info is not None and wrapped_info.label_names() == ['cat', 'dog']


def test_tfds_real_features_dict_and_decoders(tmp_path, monkeypatch):
    tf = pytest.importorskip('tensorflow')
    tf.config.set_visible_devices([], 'GPU')
    tfds = pytest.importorskip('tensorflow_datasets')
    sys.modules.pop('timm.data.readers.reader_tfds', None)

    gray_buf = io.BytesIO()
    Image.new('L', (8, 8), 180).save(gray_buf, format='JPEG')
    gray_jpeg = gray_buf.getvalue()

    class RealNestedTfds(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version('1.0.0')

        def _info(self):
            return tfds.core.DatasetInfo(
                builder=self,
                features=tfds.features.FeaturesDict({
                    'photo': tfds.features.Image(encoding_format='jpeg'),
                    'sample_id': tfds.features.Text(),
                    'label': tfds.features.ClassLabel(num_classes=2),
                    'mask': tfds.features.Image(encoding_format='png'),
                    'annotations': tfds.features.FeaturesDict({
                        'id': tfds.features.Text(),
                        'class_id': tfds.features.ClassLabel(num_classes=2),
                        'mask': tfds.features.Image(encoding_format='png'),
                    }),
                    'objects': tfds.features.Sequence({
                        'bbox': tfds.features.BBoxFeature(),
                        'label': tfds.features.ClassLabel(num_classes=2),
                    }),
                }),
            )

        def _split_generators(self, dl_manager):
            return {'validation': self._generate_examples()}

        def _generate_examples(self):
            for i, sid in enumerate(('s0', 's1')):
                yield i, {
                    'photo': gray_jpeg,
                    'sample_id': sid,
                    'label': i,
                    'mask': b'corrupt-top-mask' if i == 0 else gray_jpeg,
                    'annotations': {
                        'id': f'ann_{i}',
                        'class_id': i,
                        'mask': b'corrupt-nested-mask' if i == 0 else gray_jpeg,
                    },
                    'objects': [{'bbox': tfds.features.BBox(0.1, 0.1, 0.5, 0.5), 'label': i}],
                }

    builder = RealNestedTfds(data_dir=str(tmp_path))
    builder.download_and_prepare()
    monkeypatch.setattr(tfds, 'builder', lambda name, data_dir=None: RealNestedTfds(data_dir=str(tmp_path)))

    # Grayscale input with columns=('input', 'target') decodes to RGB via timm's custom decoder while skipping masks
    col_rows = list(create_dataset(
        'tfds/real', root=str(tmp_path), split='validation', input_key='photo', columns=('input', 'target'),
    ))
    assert [(r['input'].mode, r['input'].size, int(r['target'])) for r in col_rows] == [
        ('RGB', (8, 8), 0), ('RGB', (8, 8), 1),
    ]

    # Metadata-only read skips photo and all nested/top-level corrupt masks
    meta_rows = list(create_dataset(
        'tfds/real', root=str(tmp_path), split='validation', columns=('filename',), filename_key='sample_id',
    ))
    assert [r['filename'] for r in meta_rows] == ['s0', 's1']

    # Input + nested filename_key skips sibling 'annotations/mask' and converts grayscale photo to RGB
    nested_rows = list(create_dataset(
        'tfds/real',
        root=str(tmp_path),
        split='validation',
        input_key='photo',
        columns=('input', 'filename'),
        filename_key='annotations/id',
    ))
    assert [(r['input'].mode, r['filename']) for r in nested_rows] == [('RGB', 'ann_0'), ('RGB', 'ann_1')]

    # Real TFDS Text target field ('sample_id') decodes bytes through class_map and exports string label_names
    from timm.data import dataset_info_from_dataset
    ds_real_text = create_dataset(
        'tfds/real', root=str(tmp_path), split='validation',
        input_key='photo', target_key='sample_id', class_map={'s0': 1, 's1': 0}, columns=('target',),
    )
    assert [r['target'] for r in ds_real_text] == [1, 0]
    assert dataset_info_from_dataset(ds_real_text, num_classes=2).label_names() == ['s1', 's0']
