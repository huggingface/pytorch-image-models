# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from timm.data.transforms_factory import (
    create_transform,
    transforms_imagenet_eval,
    transforms_imagenet_train,
    transforms_noaug_train,
)

_ROOT = Path(__file__).resolve().parents[1]

dali = pytest.importorskip("nvidia.dali")
dali_fn = pytest.importorskip("nvidia.dali.fn")
dali_types = pytest.importorskip("nvidia.dali.types")
dali_transforms = pytest.importorskip("nvidia.dali.experimental.torchvision")
dali_functional = pytest.importorskip("nvidia.dali.experimental.torchvision.v2.functional")
torchvision_transforms = pytest.importorskip("torchvision.transforms")
torchvision_functional = pytest.importorskip("torchvision.transforms.functional")
pipeline_def = dali.pipeline_def

pytestmark = pytest.mark.usefixtures("collect_dali_pipelines")

_SKIP_DALI_COMPOSE_ON_CPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="DALI's per-image Compose needs CUDA (it creates a torch CUDA stream), also for CPU ops and tensors.",
)


def _sample_image(width=8, height=6):
    array = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    return Image.fromarray(array, mode="RGB")


def _iter_dali_operator_tree(operator):
    yield operator
    for child in getattr(operator, "op_list", ()):
        yield from _iter_dali_operator_tree(child)
    for child in getattr(operator, "_op_list", ()):
        yield from _iter_dali_operator_tree(child)
    child = getattr(operator, "grayscale", None)
    if child is not None:
        yield from _iter_dali_operator_tree(child)


def _assert_dali_transform_device(transform, device):
    device_ops = [
        operator
        for operator in _iter_dali_operator_tree(transform)
        if hasattr(operator, "device")
    ]

    assert device_ops
    assert [
        (type(operator).__name__, operator.device)
        for operator in device_ops
        if operator.device != device
    ] == []


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_timm_dali_transform_device_applies_to_factory_ops(device):
    backend_args = dict(backend="dali_torchvision", backend_kwargs={"transform_device": device})

    transform_cases = [
        transforms_noaug_train(
            **backend_args,
            img_size=8,
            interpolation="bilinear",
            normalize=True,
        ),
        transforms_imagenet_eval(
            **backend_args,
            img_size=8,
            crop_pct=1.0,
            crop_mode="border",
            crop_border_pixels=1,
            interpolation="bilinear",
            normalize=False,
        ),
        transforms_imagenet_train(
            **backend_args,
            img_size=8,
            train_crop_mode="rrc",
            scale=(0.95, 1.0),
            ratio=(0.95, 1.05),
            hflip=0.0,
            vflip=0.0,
            color_jitter=None,
            grayscale_prob=0.0,
            gaussian_blur_prob=0.0,
            auto_augment=None,
            interpolation="bilinear",
            normalize=False,
        ),
        transforms_imagenet_train(
            **backend_args,
            img_size=8,
            train_crop_mode="rkrc",
            scale=(0.95, 1.0),
            ratio=(0.95, 1.05),
            hflip=1.0,
            vflip=1.0,
            color_jitter=(0.1, 0.1, 0.1),
            color_jitter_prob=1.0,
            grayscale_prob=1.0,
            gaussian_blur_prob=1.0,
            auto_augment=None,
            interpolation="bilinear",
            normalize=True,
        ),
    ]

    for transform in transform_cases:
        _assert_dali_transform_device(transform, device)


def test_timm_dali_backend_ops_bind_device_to_every_op_class():
    from timm.data.transform_backends import get_backend

    ops = get_backend("dali_torchvision", {"transform_device": "gpu"})
    assert ops.library is dali_transforms

    assert ops.Resize(8).device == "gpu"
    assert ops.ResizeKeepRatio(8).device == "gpu"
    assert ops.MaybeToTensor().device == "gpu"
    assert ops.str_to_interp_mode("bilinear") is dali_transforms.InterpolationMode.BILINEAR
    # Compose is not a device op
    assert ops.Compose([]).__class__ is dali_transforms.Compose

    torchvision_ops = get_backend("torchvision")
    assert torchvision_ops.library is torchvision_transforms
    assert torchvision_ops.Resize(8).size == 8
    # library ops without a timm variant are reachable through the same view
    assert torchvision_ops.ColorJitter is torchvision_transforms.ColorJitter
    # timm's DALI variant takes precedence over the library op of the same name
    from timm.data import transforms_dali

    assert ops.ColorJitter.func is transforms_dali.ColorJitter

    with pytest.raises(AttributeError):
        ops.NoSuchOp
    with pytest.raises(ValueError, match="backend must be one of"):
        get_backend("nope")
    with pytest.raises(ValueError, match="backend_kwargs"):
        get_backend("torchvision", {"transform_device": "cpu"})


@pytest.mark.parametrize("backend_kwargs", [
    {"transform_device": "tpu"},
    {"num_threads": 0},
    {"num_threads": 1.5},
    {"seed": -1},
    {"seed": "1"},
    {"unknown": 1},
])
def test_dali_backend_kwargs_rejects_invalid_values(backend_kwargs):
    from timm.data.transform_backends import get_backend

    with pytest.raises(ValueError):
        get_backend("dali_torchvision", backend_kwargs)


def test_dali_backend_passes_threads_and_seed_to_compose():
    from timm.data.transform_backends import get_backend

    assert get_backend("dali_torchvision").Compose.keywords == {"num_threads": 1}
    backend = get_backend("dali_torchvision", {"num_threads": 2, "seed": 3})
    assert backend.Compose.keywords == {"num_threads": 2, "seed": 3}


@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
def test_dali_backend_seed_makes_random_augmentation_reproducible():
    from timm.data.transform_backends import get_backend

    image = _sample_image(width=40, height=30)

    def run(seed):
        backend = get_backend("dali_torchvision", None if seed is None else {"seed": seed})
        transform = backend.Compose([
            backend.RandomResizedCropAndInterpolation(16, scale=(0.1, 1.0)),
            backend.RandomHorizontalFlip(p=0.5),
        ])
        return [np.array(transform(image)) for _ in range(4)]

    same, other = run(7), run(8)
    assert all(np.array_equal(a, b) for a, b in zip(run(7), same))
    assert not all(np.array_equal(a, b) for a, b in zip(same, other))


def test_get_backend_returns_instances_unchanged_and_rejects_kwargs():
    from timm.data.transform_backends import get_backend

    backend = get_backend("dali_torchvision", {"num_threads": 2})

    assert get_backend(backend) is backend
    with pytest.raises(ValueError, match="backend instance"):
        get_backend(backend, {"num_threads": 3})


@pytest.mark.parametrize("kwargs", [
    dict(is_training=False),
    dict(is_training=True),
    dict(is_training=True, separate=True),
    dict(is_training=True, no_aug=True),
])
def test_create_transform_builds_the_backend_once(monkeypatch, kwargs):
    from timm.data import transforms_factory

    calls = []
    real_get_backend = transforms_factory.get_backend

    def counting_get_backend(name, *args, **kw):
        if isinstance(name, str):
            calls.append(name)  # only builds, an existing backend is returned as is
        return real_get_backend(name, *args, **kw)

    monkeypatch.setattr(transforms_factory, "get_backend", counting_get_backend)
    transforms_factory.create_transform(input_size=(3, 8, 8), backend="dali_torchvision", **kwargs)

    assert len(calls) == 1


@pytest.mark.parametrize(
    ("kwargs", "option"),
    [
        ({"auto_augment": "rand-m9-mstd0.5-inc1"}, "auto_augment"),
        ({"re_prob": 0.1}, "re_prob"),
        ({"naflex": True}, "naflex"),
        ({"patchify": True}, "patchify"),
    ],
)
def test_timm_dali_train_rejects_unsupported_options_at_construction(kwargs, option):
    with pytest.raises(NotImplementedError, match=option):
        transforms_imagenet_train(backend="dali_torchvision", **kwargs)


@pytest.mark.parametrize("option", ["naflex", "patchify"])
def test_timm_dali_eval_rejects_unsupported_options_at_construction(option):
    with pytest.raises(NotImplementedError, match=option):
        transforms_imagenet_eval(backend="dali_torchvision", **{option: True})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"re_prob": 0.1, "normalize": False},
        {"re_prob": 0.1, "use_prefetcher": True},
    ],
)
def test_timm_dali_train_allows_random_erasing_when_it_is_ignored(kwargs):
    transform = transforms_imagenet_train(backend="dali_torchvision", **kwargs)

    assert isinstance(transform, dali_transforms.Compose)


def test_timm_dali_no_aug_allows_augmented_transform_options_when_ignored():
    transform = create_transform(
        is_training=True,
        no_aug=True,
        auto_augment="rand-m9-mstd0.5-inc1",
        re_prob=0.1,
        patchify=True,
        backend="dali_torchvision",
    )

    assert isinstance(transform, dali_transforms.Compose)


def test_timm_dali_no_aug_rejects_naflex():
    # NaFlex no_aug uses the eval transforms, where naflex is applied rather than ignored
    with pytest.raises(NotImplementedError, match="naflex"):
        create_transform(is_training=True, no_aug=True, naflex=True, backend="dali_torchvision")


@pytest.mark.parametrize(
    "name",
    [
        "Compose",
        "Resize",
        "CenterCrop",
        "Normalize",
        "RandomResizedCrop",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "RandomApply",
        "ColorJitter",
        "RandomGrayscale",
        "GaussianBlur",
    ],
)
def test_dali_torchvision_transform_api_surface_matches_timm_usage(name):
    assert hasattr(dali_transforms, name), f"Missing nvidia.dali.experimental.torchvision.{name}"
    assert hasattr(torchvision_transforms, name), f"Missing torchvision.transforms.{name}"


def test_timm_dali_interpolation_mapping_uses_dali_enum():
    from timm.data import transforms_dali as dali_timm_transforms

    mode = dali_timm_transforms.str_to_interp_mode("bilinear")

    assert mode is dali_transforms.InterpolationMode.BILINEAR
    assert not isinstance(mode, torchvision_functional.InterpolationMode)
    assert dali_timm_transforms.interp_mode_to_str(mode) == "bilinear"


@pytest.mark.parametrize(
    "name",
    [
        "to_tensor",
        "pil_to_tensor",
        "get_image_size",
        "get_dimensions",
        "resized_crop",
        "pad",
        "crop",
        "resize",
        "center_crop",
    ],
)
def test_dali_torchvision_functional_api_surface_matches_timm_usage(name):
    assert hasattr(dali_functional, name), (
        f"Missing nvidia.dali.experimental.torchvision.v2.functional.{name}"
    )
    assert hasattr(torchvision_functional, name), f"Missing torchvision.transforms.functional.{name}"


@pytest.mark.parametrize("name", ["to_tensor", "pil_to_tensor"])
def test_dali_torchvision_tensor_conversion_matches_torchvision(name):
    image = Image.new("RGB", (8, 6), color=(17, 29, 43))
    dali_output = getattr(dali_functional, name)(image)
    torchvision_output = getattr(torchvision_functional, name)(image)

    assert isinstance(dali_output, torch.Tensor)
    assert dali_output.dtype == torchvision_output.dtype
    assert dali_output.shape == torchvision_output.shape
    torch.testing.assert_close(dali_output, torchvision_output)


@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
@pytest.mark.parametrize("transform_name", ["MaybeToTensor", "MaybePILToTensor"])
def test_timm_transforms_tensor_conversions_match_torchvision_backend(transform_name):
    image = _sample_image()
    from timm.data import transforms as torchvision_timm_transforms
    from timm.data import transforms_dali as dali_timm_transforms

    torchvision_output = getattr(torchvision_timm_transforms, transform_name)()(image)
    dali_output = dali_transforms.Compose([getattr(dali_timm_transforms, transform_name)()])(image)

    assert isinstance(dali_output, torch.Tensor)
    assert dali_output.dtype == torchvision_output.dtype
    assert dali_output.shape == torchvision_output.shape
    torch.testing.assert_close(dali_output, torchvision_output)


def _run_dali_object_operator(operator, image):
    image_array = np.array(image, copy=True)

    @pipeline_def(batch_size=1, num_threads=1, device_id=None, exec_dynamic=True, prefetch_queue_depth=1)
    def pipeline():
        data = dali_fn.external_source(name="data", layout="HWC", device="cpu")
        shape = data.shape(dtype=dali_types.INT32)
        return operator._kernel((shape[0], shape[1], shape[2], data))

    pipe = pipeline()
    pipe.build()
    return pipe.run(data=[image_array])[0].as_array()[0]


@pytest.mark.parametrize("interpolation", ["bilinear", "random"])
def test_timm_random_resized_crop_dali_pipeline_runs(interpolation):
    image = _sample_image(width=10, height=10)
    from timm.data import transforms_dali as dali_timm_transforms
    kwargs = dict(size=(6, 6), scale=(1.0, 1.0), ratio=(1.0, 1.0), interpolation=interpolation)

    output = _run_dali_object_operator(
        dali_timm_transforms.RandomResizedCropAndInterpolation(**kwargs),
        image,
    )

    assert output.shape == (6, 6, 3)
    assert output.dtype == np.uint8


@pytest.mark.parametrize(
    "input_size,output_size",
    [
        ((8, 10), (4, 6)),
        ((3, 4), (5, 6)),
        ((5, 6), (5, 6)),
    ],
    ids=["crop", "pad", "equal"],
)
def test_timm_random_crop_or_pad_dali_pipeline_runs(input_size, output_size):
    image = _sample_image(width=input_size[1], height=input_size[0])
    from timm.data import transforms_dali as dali_timm_transforms

    output = _run_dali_object_operator(
        dali_timm_transforms.RandomCropOrPad(size=output_size),
        image,
    )

    assert output.shape == (*output_size, 3)
    assert output.dtype == np.uint8


def _factory_case_noaug_train_uint8(**backend_args):
    return transforms_noaug_train(
        **backend_args,
        img_size=8,
        interpolation="bilinear",
        normalize=False,
    )


def _factory_case_noaug_train_normalized(**backend_args):
    return transforms_noaug_train(
        **backend_args,
        img_size=8,
        interpolation="bilinear",
        normalize=True,
    )


def _factory_case_imagenet_eval_uint8(**backend_args):
    return transforms_imagenet_eval(
        **backend_args,
        img_size=8,
        crop_pct=1.0,
        interpolation="bilinear",
        normalize=False,
    )


def _factory_case_imagenet_eval_normalized(**backend_args):
    return transforms_imagenet_eval(
        **backend_args,
        img_size=8,
        crop_pct=1.0,
        interpolation="bilinear",
        normalize=True,
    )


def _factory_case_create_transform_eval_normalized(**backend_args):
    return create_transform(
        **backend_args,
        input_size=(3, 8, 8),
        is_training=False,
        crop_pct=1.0,
        interpolation="bilinear",
        normalize=True,
    )


def _factory_case_create_transform_train_augmented(**backend_args):
    return create_transform(
        **backend_args,
        input_size=(3, 8, 8),
        is_training=True,
        train_crop_mode="rkrc",
        scale=(0.95, 1.0),
        ratio=(0.95, 1.05),
        hflip=1.0,
        vflip=0.0,
        color_jitter=None,
        grayscale_prob=0.0,
        gaussian_blur_prob=0.0,
        auto_augment=None,
        interpolation="bilinear",
        normalize=True,
    )


def _to_chw_tensor(output):
    if isinstance(output, Image.Image):
        array = np.array(output)
        if array.ndim == 2:
            array = np.expand_dims(array, axis=-1)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()
    if isinstance(output, torch.Tensor):
        return output.detach().cpu()
    raise TypeError(f"Unexpected transform output type: {type(output)!r}")


def _run_factory_transform(transform_builder, backend):
    image = _sample_image(width=8, height=8)
    transform = transform_builder(backend=backend)
    return _to_chw_tensor(transform(image))


def _assert_factory_outputs_close(dali_output, torchvision_output):
    assert dali_output.dtype == torchvision_output.dtype
    assert dali_output.shape == torchvision_output.shape
    torch.testing.assert_close(
        dali_output.to(torch.float32),
        torchvision_output.to(torch.float32),
        rtol=1e-4,
        atol=0.04 if dali_output.is_floating_point() else 2,
    )


@pytest.mark.parametrize(
    "transform_builder",
    [
        _factory_case_noaug_train_uint8,
        _factory_case_noaug_train_normalized,
        _factory_case_imagenet_eval_uint8,
        _factory_case_imagenet_eval_normalized,
        _factory_case_create_transform_eval_normalized,
    ],
    ids=[
        "noaug_train_uint8",
        "noaug_train_normalized",
        "imagenet_eval_uint8",
        "imagenet_eval_normalized",
        "create_transform_eval_normalized",
    ],
)
@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
def test_timm_transforms_factory_outputs_match_torchvision_backend(transform_builder):
    torchvision_output = _run_factory_transform(transform_builder, "torchvision")
    dali_output = _run_factory_transform(transform_builder, "dali_torchvision")

    _assert_factory_outputs_close(dali_output, torchvision_output)


class _FactoryAugmentationDataset(Dataset):

    def __init__(self, transform, length=4):
        self.transform = transform
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        image = _sample_image(width=12, height=10)
        return self.transform(image), index % 2


@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
def test_timm_dali_factory_augmentation_pipeline_supports_network_training():
    transform = _factory_case_create_transform_train_augmented(
        backend="dali_torchvision", backend_kwargs={"transform_device": "cpu"},
    )
    loader = DataLoader(
        _FactoryAugmentationDataset(transform),
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    before = [parameter.detach().clone() for parameter in model.parameters()]

    images, targets = next(iter(loader))
    assert images.dtype == torch.float32
    assert images.shape == (2, 3, 8, 8)

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    assert logits.shape == (2, 2)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()

    assert any(
        not torch.equal(parameter.detach(), previous)
        for parameter, previous in zip(model.parameters(), before)
    )


def _to_uint8_chw(output):
    if isinstance(output, torch.Tensor):
        return output.detach().cpu()
    return torch.from_numpy(np.array(output)).permute(2, 0, 1).contiguous()


def _compare_op_with_torchvision_backend(op_name, op_kwargs, image, atol=0, max_mean_diff=None):
    import types
    from timm.data import transforms as torchvision_timm_transforms
    from timm.data import transforms_dali

    reference = _to_uint8_chw(getattr(torchvision_timm_transforms, op_name)(**op_kwargs)(image))
    # the DALI op runs in the proxy pipeline, which works without CUDA unlike the per-image Compose
    ops = [getattr(transforms_dali, op_name)(**op_kwargs), transforms_dali.MaybePILToTensor()]
    compose = types.SimpleNamespace(op_list=ops)
    pipeline = transforms_dali.build_proxy_pipeline(
        compose, 1, device=torch.device("cpu"), transform_device="cpu", decode_device="cpu", num_threads=1, seed=None,
    )
    pipeline.build()
    candidate = _run_proxy_pipeline(pipeline, _encode_png(image))[0]

    assert candidate.shape == reference.shape
    assert candidate.dtype == reference.dtype
    if max_mean_diff is not None:
        assert (candidate.float() - reference.float()).abs().mean() <= max_mean_diff
    else:
        torch.testing.assert_close(candidate.float(), reference.float(), rtol=0, atol=atol)


@pytest.mark.parametrize("padding_mode", ["constant", "edge", "reflect", "symmetric"])
@pytest.mark.parametrize("size", [(16, 20), (6, 20), (6, 9)], ids=["pad", "crop_h_pad_w", "crop"])
def test_timm_dali_center_crop_or_pad_matches_torchvision_backend(size, padding_mode):
    image = _sample_image(width=14, height=10)

    _compare_op_with_torchvision_backend(
        "CenterCropOrPad",
        dict(size=size, fill=(10, 20, 30), padding_mode=padding_mode),
        image,
    )


def test_timm_dali_trim_border_matches_torchvision_backend():
    _compare_op_with_torchvision_backend("TrimBorder", dict(border_size=2), _sample_image(width=14, height=10))


@pytest.mark.parametrize("longest", [0., 1.])
def test_timm_dali_resize_keep_ratio_matches_torchvision_backend(longest):
    # resampling differs slightly between the libraries at the edges, the output size must match exactly
    _compare_op_with_torchvision_backend(
        "ResizeKeepRatio",
        dict(size=(8, 12), longest=longest),
        _sample_image(width=40, height=30),
        max_mean_diff=3,
    )


@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
def test_timm_dali_channel_first_color_ops_match_torchvision():
    from timm.data import transforms_dali

    tensor = torch.from_numpy(np.array(_sample_image(width=14, height=10))).permute(2, 0, 1).contiguous()

    identity = dali_transforms.Compose([transforms_dali.ColorJitter(0, 0, 0, 0)])(tensor)
    torch.testing.assert_close(identity, tensor)

    gray = dali_transforms.Compose([transforms_dali.RandomGrayscale(p=1.0)])(tensor)
    reference = torchvision_transforms.RandomGrayscale(p=1.0)(tensor)
    assert gray.shape == reference.shape
    torch.testing.assert_close(gray.float(), reference.float(), rtol=0, atol=2)


@_SKIP_DALI_COMPOSE_ON_CPU_ONLY
def test_timm_dali_separate_transforms_chain_produces_normalized_tensor():
    image = _sample_image(width=12, height=10)
    kwargs = dict(
        input_size=(3, 8, 8),
        is_training=True,
        separate=True,
        auto_augment=None,
        color_jitter=0.4,
        grayscale_prob=0.5,
    )
    for backend in ("torchvision", "dali_torchvision"):
        primary, secondary, final = create_transform(backend=backend, **kwargs)
        output = final(secondary(primary(image)))
        assert output.shape == (3, 8, 8)
        assert output.dtype == torch.float32


def _write_image_folder(root, sizes=((40, 60), (44, 60), (48, 64))):
    rng = np.random.default_rng(0)
    for class_name in ("a", "b"):
        (root / class_name).mkdir()
        for i, (height, width) in enumerate(sizes):
            array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            Image.fromarray(array).save(root / class_name / f"{i}.png")


def _create_folder_dataset(root, load_bytes):
    from timm.data import create_dataset

    return create_dataset("", root=str(root), split="train", load_bytes=load_bytes)


def test_dali_backend_kwargs_defaults():
    from timm.data import transforms_dali

    gpu = transforms_dali.resolve_backend_kwargs(None)
    assert (gpu["transform_device"], gpu["decode_device"]) == ("gpu", "mixed")
    assert gpu["num_threads"] is None and gpu["seed"] is None

    cpu = transforms_dali.resolve_backend_kwargs({"transform_device": "cpu"})
    assert (cpu["transform_device"], cpu["decode_device"]) == ("cpu", "cpu")

    mixed_decode_cpu_ops = {"transform_device": "cpu", "decode_device": "mixed"}
    with pytest.raises(ValueError, match="mixed"):
        transforms_dali.resolve_backend_kwargs(mixed_decode_cpu_ops)
    with pytest.raises(ValueError, match="decode_device"):
        transforms_dali.resolve_backend_kwargs({"decode_device": "gpu"})


def test_dali_backend_loads_bytes():
    from timm.data.transform_backends import get_backend

    assert not get_backend("torchvision").loads_bytes
    assert get_backend("dali_torchvision").loads_bytes
    assert get_backend("dali_torchvision", {"transform_device": "cpu", "decode_device": "cpu"}).loads_bytes


def test_create_loader_requires_a_raw_bytes_dataset_for_dali(tmp_path):
    from timm.data import create_loader

    _write_image_folder(tmp_path)
    create_loader(
        _create_folder_dataset(tmp_path, True),
        input_size=(3, 32, 32),
        batch_size=4,
        use_prefetcher=False,  # the CPU pipeline runs without CUDA, the prefetcher would need it
        backend="dali_torchvision",
        backend_kwargs={"transform_device": "cpu"},
    ).close()
    with pytest.raises(ValueError, match="load_bytes"):
        create_loader(
            _create_folder_dataset(tmp_path, False),
            input_size=(3, 32, 32),
            batch_size=4,
            use_prefetcher=False,
            backend="dali_torchvision",
            backend_kwargs={"transform_device": "cpu"},
        )


@pytest.mark.parametrize("start_method", ["fork", "spawn", "forkserver"])
def test_dali_loader_forks_its_workers_whatever_the_default_start_method(tmp_path, start_method):
    import multiprocessing
    from timm.data import create_loader, transforms_dali

    _write_image_folder(tmp_path)
    default = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(start_method, force=True)  # e.g. 'forkserver', the Linux default of Python 3.14
    try:
        loader = create_loader(
            _create_folder_dataset(tmp_path, True),
            input_size=(3, 32, 32),
            batch_size=4,
            num_workers=2,
            use_prefetcher=False,  # the CPU pipeline runs without CUDA, the prefetcher would need it
            backend="dali_torchvision",
            backend_kwargs={"transform_device": "cpu"},
        )
        assert loader.loader.multiprocessing_context.get_start_method() == "fork"
        assert [images.shape[0] for images, _ in loader] == [4, 2]
        loader.close()
    finally:
        multiprocessing.set_start_method(default, force=True)

    # a DataLoader that was given another start method can't be used
    data_loader = DataLoader(Dataset(), num_workers=2, multiprocessing_context="spawn")
    with pytest.raises(ValueError, match="fork"):
        transforms_dali.DALIProxyLoader(data_loader, lambda: None, transforms_dali.DALIProxyTransform())


def test_dali_loader_num_threads_default(tmp_path, monkeypatch):
    import os
    from timm.data import create_loader, transforms_dali

    def default(cpus, local_world_size=None):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)))
        if local_world_size is None:
            monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
        else:
            monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world_size))
        return transforms_dali.default_loader_num_threads()

    assert default(24) == 8
    assert default(3) == 3
    assert default(24, local_world_size=8) == 3  # the CPUs are shared by the ranks of the node
    assert default(4, local_world_size=8) == 1

    _write_image_folder(tmp_path)

    def loader_num_threads(**backend_kwargs):
        loader = create_loader(
            _create_folder_dataset(tmp_path, True),
            input_size=(3, 32, 32),
            batch_size=4,
            use_prefetcher=False,
            backend="dali_torchvision",
            backend_kwargs=dict(transform_device="cpu", **backend_kwargs),
        )
        return loader._create_server.keywords["num_threads"]

    assert loader_num_threads() == 1  # 4 CPUs for 8 local ranks, from the last default above
    assert loader_num_threads(num_threads=5) == 5


def test_dali_gpu_loader_needs_a_cuda_device(tmp_path):
    from timm.data import create_loader

    _write_image_folder(tmp_path)

    def create(backend_kwargs):
        return create_loader(
            _create_folder_dataset(tmp_path, True),
            input_size=(3, 32, 32),
            batch_size=4,
            use_prefetcher=False,
            device=torch.device("cpu"),
            backend="dali_torchvision",
            backend_kwargs=backend_kwargs,
        )

    with pytest.raises(ValueError, match="transform_device"):
        create(None)  # the default runs on the GPU
    create({"transform_device": "cpu"}).close()


# DALI GPU pipelines need CUDA, the CPU ones (CPU decode and ops) run without it
_SKIP_DALI_GPU_WITHOUT_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="DALI GPU pipelines need CUDA")
_PROXY_DEVICES = [
    pytest.param(None, marks=_SKIP_DALI_GPU_WITHOUT_CUDA, id="gpu"),
    pytest.param({"transform_device": "cpu"}, id="cpu"),
]


def _server_running(server):
    return server._is_thread_running()


def _proxy_batches(loader):
    return [(images.cpu(), targets.cpu()) for images, targets in loader]


def _create_test_loader(root, backend, backend_kwargs=None, workers=0, is_training=False, **kwargs):
    from timm.data import create_loader
    from timm.data.transform_backends import get_backend

    dataset = _create_folder_dataset(root, get_backend(backend, backend_kwargs).loads_bytes)
    return create_loader(
        dataset,
        input_size=(3, 32, 32),
        batch_size=4,
        is_training=is_training,
        use_prefetcher=True,
        num_workers=workers,
        persistent_workers=kwargs.pop("persistent_workers", False),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        backend=backend,
        backend_kwargs=backend_kwargs,
        **kwargs,
    )


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("backend_kwargs", _PROXY_DEVICES)
def test_timm_dali_proxy_eval_loader_matches_torchvision_backend(tmp_path, workers, backend_kwargs):
    _write_image_folder(tmp_path)

    reference = _proxy_batches(_create_test_loader(tmp_path, "torchvision", workers=workers))
    batches = _proxy_batches(_create_test_loader(tmp_path, "dali_torchvision", backend_kwargs, workers=workers))

    # 6 images in batches of 4: the partial last batch is kept in eval
    assert [images.shape[0] for images, _ in batches] == [images.shape[0] for images, _ in reference] == [4, 2]
    for (images, targets), (ref_images, ref_targets) in zip(batches, reference):
        assert images.dtype == ref_images.dtype
        assert torch.equal(targets, ref_targets)
        # PNG decode is lossless, the rest comes from the resize implementations (images are normalized)
        torch.testing.assert_close(images, ref_images, rtol=0, atol=0.1)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("backend_kwargs", _PROXY_DEVICES)
def test_timm_dali_proxy_train_loader_drops_last_and_augments(tmp_path, workers, backend_kwargs):
    _write_image_folder(tmp_path)

    loader = _create_test_loader(
        tmp_path, "dali_torchvision", backend_kwargs, workers=workers, is_training=True, hflip=0.5,
    )
    first, second = _proxy_batches(loader), _proxy_batches(loader)

    assert [images.shape for images, _ in first] == [(4, 3, 32, 32)]
    assert all(torch.isfinite(images).all() for images, _ in first + second)
    # random augmentations differ between epochs
    assert not torch.equal(first[0][0], second[0][0])
    loader.loader.close()


@_SKIP_DALI_GPU_WITHOUT_CUDA
def test_timm_dali_proxy_loader_runs_on_the_gpu_of_the_loader_device(tmp_path, monkeypatch):
    from timm.data import create_loader

    _write_image_folder(tmp_path)
    current_device = torch.cuda.current_device
    current_device_calls = []

    def recording_current_device():
        current_device_calls.append(True)
        return current_device()

    def batch_devices(device):
        loader = create_loader(
            _create_folder_dataset(tmp_path, True),
            input_size=(3, 32, 32),
            batch_size=4,
            use_prefetcher=False,
            device=device,
            backend="dali_torchvision",
        )
        devices = [images.device for images, _ in loader]
        loader.close()
        return devices

    monkeypatch.setattr(torch.cuda, "current_device", recording_current_device)
    assert batch_devices(torch.device("cuda", 0)) == [torch.device("cuda", 0)] * 2
    assert not current_device_calls  # the GPU of the loader device, not the current one
    assert batch_devices(torch.device("cuda")) == [torch.device("cuda", current_device())] * 2
    assert current_device_calls  # no index, the current GPU


def test_timm_dali_proxy_loader_builds_the_pipeline_with_the_first_iteration(tmp_path):
    from timm.data import transforms_dali

    _write_image_folder(tmp_path)
    loader = _create_test_loader(tmp_path, "dali_torchvision", {"transform_device": "cpu"})
    proxy_loader = loader.loader

    # creating the loader doesn't build the pipeline, neither does the transform work before that
    assert proxy_loader.server is None
    with pytest.raises(RuntimeError, match="isn't running"):
        proxy_loader.dataset.transform(b"image bytes")

    assert len(_proxy_batches(loader)) == 2
    server = proxy_loader.server
    assert server is not None
    assert len(_proxy_batches(loader)) == 2
    assert proxy_loader.server is server  # built once for all epochs

    iterator = iter(loader)
    next(iterator)
    iterator.close()  # an early stop drops the server, the next iteration builds a new one
    assert proxy_loader.server is None
    assert len(_proxy_batches(loader)) == 2
    assert proxy_loader.server is not None and proxy_loader.server is not server

    proxy_loader.close()
    assert proxy_loader.server is None
    assert isinstance(proxy_loader.dataset.transform, transforms_dali.DALIProxyTransform)


def test_timm_dali_proxy_loader_manages_the_server_thread(tmp_path):
    _write_image_folder(tmp_path)
    loader = _create_test_loader(tmp_path, "dali_torchvision", {"transform_device": "cpu"})
    proxy_loader = loader.loader

    assert len(_proxy_batches(loader)) == 2
    server = proxy_loader.server
    # a complete iteration keeps the (daemon) thread for the next epoch
    assert _server_running(server) and server._thread.daemon
    assert len(_proxy_batches(loader)) == 2

    iterator = iter(loader)
    next(iterator)
    iterator.close()  # the consumer stops early, batches in flight would be left in the server
    assert not _server_running(server)

    assert len(_proxy_batches(loader)) == 2  # restarted with a new server
    new_server = proxy_loader.server
    assert new_server is not server and _server_running(new_server)
    proxy_loader.close()
    assert not _server_running(new_server)
    assert len(loader) == 2


@pytest.mark.parametrize("workers", [0, 2])
def test_timm_dali_proxy_loader_with_persistent_workers_restarts_after_an_early_stop(tmp_path, workers):
    _write_image_folder(tmp_path)
    loader = _create_test_loader(
        tmp_path, "dali_torchvision", {"transform_device": "cpu"}, workers=workers, persistent_workers=True,
    )
    reference = _proxy_batches(_create_test_loader(tmp_path, "torchvision"))

    for _ in range(2):  # complete epochs, the workers are kept in between
        batches = _proxy_batches(loader)
        assert [images.shape[0] for images, _ in batches] == [4, 2]
        assert torch.equal(torch.cat([targets for _, targets in batches]), torch.cat([t for _, t in reference]))

    iterator = iter(loader)
    next(iterator)
    iterator.close()  # early stop, the server is dropped and the persistent workers are discarded
    assert loader.loader.server is None

    for _ in range(2):  # restarted with a new server and workers, nothing of the stopped epoch is left
        batches = _proxy_batches(loader)
        assert [images.shape[0] for images, _ in batches] == [4, 2]
        assert torch.equal(torch.cat([targets for _, targets in batches]), torch.cat([t for _, t in reference]))
        for (images, _), (ref_images, _) in zip(batches, reference):
            torch.testing.assert_close(images, ref_images, rtol=0, atol=0.1)
    loader.loader.close()


def test_timm_dali_proxy_loader_works_with_the_multi_epochs_loader(tmp_path):
    _write_image_folder(tmp_path)
    loader = _create_test_loader(
        tmp_path, "dali_torchvision", {"transform_device": "cpu"}, workers=2, use_multi_epochs_loader=True,
    )
    reference = _proxy_batches(_create_test_loader(tmp_path, "torchvision"))

    for _ in range(3):
        batches = _proxy_batches(loader)
        assert [images.shape[0] for images, _ in batches] == [4, 2]
        assert torch.equal(torch.cat([targets for _, targets in batches]), torch.cat([t for _, t in reference]))
    loader.loader.close()


def test_timm_dali_proxy_loader_recovers_from_errors_in_the_iteration(tmp_path, monkeypatch):
    import gc
    from timm.data import transforms_dali

    _write_image_folder(tmp_path)
    loader = _create_test_loader(tmp_path, "dali_torchvision", {"transform_device": "cpu"})
    proxy_loader = loader.loader
    assert len(_proxy_batches(loader)) == 2
    server = proxy_loader.server

    # the consumer fails in the middle of an epoch
    with pytest.raises(KeyError):
        for _ in loader:
            raise KeyError("consumer failure")
    gc.collect()
    assert not _server_running(server) and proxy_loader.server is None
    assert len(_proxy_batches(loader)) == 2
    server = proxy_loader.server

    # the dataset fails in the middle of an epoch
    original_call = transforms_dali.DALIProxyTransform.__call__
    calls = []

    def failing_call(self, image_bytes):
        calls.append(1)
        if len(calls) == 3:
            raise ValueError("dataset failure")
        return original_call(self, image_bytes)

    monkeypatch.setattr(transforms_dali.DALIProxyTransform, "__call__", failing_call)
    with pytest.raises(ValueError, match="dataset failure"):
        _proxy_batches(loader)
    assert not _server_running(server) and proxy_loader.server is None
    monkeypatch.undo()

    batches = _proxy_batches(loader)  # a whole epoch works again
    assert [images.shape[0] for images, _ in batches] == [4, 2]
    proxy_loader.close()


@pytest.mark.parametrize("kwargs, match", [
    (dict(collate_fn=torch.utils.data.dataloader.default_collate), "collate_fn.*use_prefetcher=False"),
    (dict(input_size_choices=[32, 48], is_training=True), "scheduled_batching"),
    (dict(num_aug_splits=2, is_training=True), "aug_splits"),
    (dict(input_size=(1, 32, 32)), "non_rgb_input"),
])
def test_timm_dali_proxy_loader_rejects_unsupported_options(tmp_path, kwargs, match):
    from timm.data import create_loader

    _write_image_folder(tmp_path)
    dataset = _create_folder_dataset(tmp_path, True)

    with pytest.raises(NotImplementedError, match=match):
        create_loader(
            dataset,
            **dict(dict(input_size=(3, 32, 32), batch_size=4), **kwargs),
            backend="dali_torchvision",
            backend_kwargs={"transform_device": "cpu"},
        )
    assert dataset.transform is None  # refused before the dataset is changed


def _encode_png(image):
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def _run_proxy_pipeline(pipeline, encoded):
    """Run a built proxy pipeline on one batch of the encoded image, return the output batch."""
    pipeline.feed_input("encoded", [encoded] * pipeline.max_batch_size)
    return torch.from_numpy(np.array(pipeline.run()[0].as_cpu().as_tensor()))


@pytest.mark.parametrize("transform_device", [
    "cpu",
    pytest.param("gpu", marks=_SKIP_DALI_GPU_WITHOUT_CUDA),
])
def test_timm_dali_proxy_pipeline_matches_the_other_backends(transform_device):
    from timm.data import create_transform, transforms_dali

    image = _sample_image(width=40, height=30)
    kwargs = dict(input_size=(3, 16, 16), crop_pct=1.0, use_prefetcher=True)
    transform = create_transform(
        backend="dali_torchvision", backend_kwargs={"transform_device": transform_device}, **kwargs,
    )
    pipeline = transforms_dali.build_proxy_pipeline(
        transform,
        2,
        device=torch.device("cuda" if transform_device == "gpu" else "cpu"),
        transform_device=transform_device,
        decode_device="mixed" if transform_device == "gpu" else "cpu",
        num_threads=2,
        seed=None,
    )
    pipeline.build()

    batch = _run_proxy_pipeline(pipeline, _encode_png(image))

    # the torchvision backend runs everywhere, the resampling differs slightly
    expected = create_transform(backend="torchvision", **kwargs)(image)
    assert batch.shape == (2, *expected.shape) and batch.dtype == expected.dtype
    assert (batch[1].float() - expected.float()).abs().mean() <= 3
    if torch.cuda.is_available():
        # the per-image Compose of the same ops needs CUDA
        torch.testing.assert_close(batch[1].float(), transform(image).cpu().float(), rtol=0, atol=2)

    with pytest.raises(TypeError, match="Compose"):
        transforms_dali.build_proxy_pipeline(
            object(), 2, device=torch.device("cpu"), transform_device="cpu", decode_device="cpu", num_threads=1, seed=None,
        )


def test_timm_dali_proxy_pipeline_seed_makes_random_augmentation_reproducible():
    from timm.data import create_transform, transforms_dali

    encoded = _encode_png(_sample_image(width=40, height=30))
    transform = create_transform(
        input_size=(3, 16, 16),
        is_training=True,
        hflip=0.5,
        use_prefetcher=True,
        backend="dali_torchvision",
        backend_kwargs={"transform_device": "cpu"},
    )

    def run(seed):
        pipeline = transforms_dali.build_proxy_pipeline(
            transform, 4, device=torch.device("cpu"), transform_device="cpu", decode_device="cpu", num_threads=1, seed=seed,
        )
        pipeline.build()
        return _run_proxy_pipeline(pipeline, encoded)

    same, other = run(7), run(8)
    assert torch.equal(run(7), same)
    assert not torch.equal(same, other)
    # the random crop differs between the samples of a batch
    assert not torch.equal(same[0], same[1])


def test_dali_proxy_internals_are_checked_for_the_installed_dali():
    import types
    from timm.data import transforms_dali

    class Server:
        _thread = None
        _thread_stop_event = None
        proxy = None

        def stop_thread(self):
            pass

    # DALIServer without the thread function the loader runs, found when the server is created
    loader = transforms_dali.DALIProxyLoader(
        DataLoader(Dataset()), lambda: Server(), transforms_dali.DALIProxyTransform(),
    )
    with pytest.raises(RuntimeError, match=r"does not provide DALIServer\._thread_fn"):
        next(iter(loader))

    # ops that can't be chained into a pipeline, found when the loader is created
    compose = types.SimpleNamespace(op_list=[object()])
    with pytest.raises(RuntimeError, match=r"Operator\._invoke"):
        transforms_dali.check_proxy_transform(compose)
    with pytest.raises(RuntimeError, match=r"Operator\._invoke"):
        transforms_dali.build_proxy_pipeline(
            compose, 2, device=torch.device("cpu"), transform_device="cpu", decode_device="cpu", num_threads=1, seed=None,
        )
