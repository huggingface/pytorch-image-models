# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
""" DALI transforms backend

Drop-in replacements for the ops in ``timm.data.transforms``, built on top of
``nvidia.dali.experimental.torchvision``. Ops provided by DALI are used (or extended) directly,
only the timm specific behaviour (random interpolation, crop/pad fill and padding modes, random
padding, keep-ratio resize, border trim) is expressed with DALI operators here.

All ops are DALI pipeline operators, they run inside a ``nvidia.dali.experimental.torchvision.Compose`` (one image
at a time), or batched through DALI Proxy in the loader (``build_proxy_pipeline``, ``DALIProxyLoader``).
"""
import math
import numbers
import os
import sys
import threading
import warnings
import weakref
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import nvidia.dali as dali
import nvidia.dali.fn as fn
import nvidia.dali.experimental.torchvision as transforms
from nvidia.dali.experimental.torchvision.v2.operator import Operator, get_HWC_from_layout_pipeline
from nvidia.dali.experimental.torchvision.v2.pad import PADDING_CLASS
from nvidia.dali.pipeline import pipeline_def
from nvidia.dali.plugin.pytorch.experimental import proxy as dali_proxy

__all__ = [
    "DALIProxyTransform", "DALIProxyLoader", "build_proxy_pipeline", "check_proxy_transform", "create_proxy_server",
    "str_to_interp_mode", "interp_mode_to_str",
    "RandomResizedCropAndInterpolation", "CenterCropOrPad",
    "RandomCropOrPad", "ResizeKeepRatio", "TrimBorder", "MaybeToTensor", "MaybePILToTensor",
    "ColorJitter", "RandomGrayscale",
]


def resolve_backend_kwargs(backend_kwargs: Optional[dict]) -> dict:
    """Validate DALI backend_kwargs and fill in the defaults.

    Args:
        backend_kwargs: Optional dict with keys:
            transform_device: 'cpu' or 'gpu' (default), forwarded as ``device=`` to DALI ops.
            decode_device: 'cpu' or 'mixed' (GPU), where the loader decodes the image bytes. Defaults to
                'mixed' for GPU transforms and 'cpu' otherwise. Only used by ``create_loader``.
            num_threads: CPU threads of the DALI pipelines, the main throughput setting of the loader. Defaults to 1
                for the standalone transforms, which run one image at a time, and to ``default_loader_num_threads()``
                for the batched loader pipeline.
            seed: Seed of the DALI random generators, None (default) for a random seed. DALI draws its
                random values independently of torch / numpy seeding.

    Returns:
        Dict with the validated and complete 'transform_device', 'decode_device', 'num_threads' (None for the
        defaults above) and 'seed'.
    """
    backend_kwargs = backend_kwargs or {}
    unknown = set(backend_kwargs) - {'transform_device', 'decode_device', 'num_threads', 'seed'}
    if unknown:
        raise ValueError(
            f"Unknown backend_kwargs for backend='dali_torchvision': {sorted(unknown)}"
        )

    transform_device = backend_kwargs.get('transform_device', 'gpu').lower()
    if transform_device not in {'cpu', 'gpu'}:
        raise ValueError(
            f"backend_kwargs['transform_device'] must be one of {{'cpu', 'gpu'}}, got {transform_device!r}"
        )

    decode_device = backend_kwargs.get('decode_device')
    if decode_device is not None:
        decode_device = decode_device.lower()
        if decode_device not in {'cpu', 'mixed'}:
            raise ValueError(
                f"backend_kwargs['decode_device'] must be one of {{'cpu', 'mixed'}}, got {decode_device!r}"
            )
    else:
        decode_device = 'mixed' if transform_device == 'gpu' else 'cpu'
    if decode_device == 'mixed' and transform_device != 'gpu':
        raise ValueError("backend_kwargs['decode_device']='mixed' decodes on the GPU, it needs transform_device='gpu'")

    num_threads = backend_kwargs.get('num_threads')
    if num_threads is not None and (not isinstance(num_threads, int) or num_threads < 1):
        raise ValueError(f"backend_kwargs['num_threads'] must be an int >= 1, got {num_threads!r}")

    seed = backend_kwargs.get('seed')
    if seed is not None and (not isinstance(seed, int) or seed < 0):
        raise ValueError(f"backend_kwargs['seed'] must be None or an int >= 0, got {seed!r}")

    return {
        'transform_device': transform_device,
        'decode_device': decode_device,
        'num_threads': num_threads,
        'seed': seed,
    }


def default_loader_num_threads() -> int:
    """Default CPU threads of the batched loader pipeline.

    The CPUs the process may use, shared by the distributed ranks of the node (``LOCAL_WORLD_SIZE``), at most 8.
    """
    local_ranks = max(1, int(os.environ.get('LOCAL_WORLD_SIZE', 1)))
    return max(1, min(8, len(os.sched_getaffinity(0)) // local_ranks))


class MaybeToTensor(transforms.PILToTensor):
    """Convert uint8 image input to float CHW tensor scaled to [0, 1].

    Unlike the torchvision backend, tensor input is not passed through unchanged. DALI pipelines
    only see image data, tensor input is expected to be a uint8 image and is scaled the same way
    as a PIL image.
    """

    def __init__(self, device: str = 'cpu') -> None:
        super().__init__(device=device)

    def _kernel(self, data_input):
        return fn.cast(data_input, dtype=dali.types.FLOAT) / 255.0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class MaybePILToTensor(transforms.PILToTensor):
    """Convert PIL input to uint8 CHW tensor, leave tensor input unchanged."""

    def __init__(self, device: str = 'cpu') -> None:
        super().__init__(device=device)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def _is_channel_first(data_input):
    layout = data_input.property('layout')[0]
    if layout == ord('F'):
        layout = data_input.property('layout')[1]
    return layout == ord('C')


class ColorJitter(transforms.ColorJitter):
    """DALI ColorJitter that also accepts channel-first (tensor) input.

    ``fn.color_twist`` supports channel-last layouts only, channel-first input is transposed
    to HWC around it.
    """

    def _kernel(self, data_input):
        channel_first = _is_channel_first(data_input)
        if channel_first:
            data_input = fn.transpose(data_input, perm=[1, 2, 0], output_layout='HWC')
        data_input = super()._kernel(data_input)
        if channel_first:
            data_input = fn.transpose(data_input, perm=[2, 0, 1], output_layout='CHW')
        return data_input


class RandomGrayscale(transforms.RandomGrayscale):
    """DALI RandomGrayscale that also accepts channel-first (tensor) input.

    The grayscale conversion supports channel-last layouts only, channel-first input is
    transposed to HWC around it.
    """

    def _kernel(self, data_input):
        in_h, in_w, in_c, tensor = data_input
        channel_first = _is_channel_first(tensor)
        if channel_first:
            tensor = fn.transpose(tensor, perm=[1, 2, 0], output_layout='HWC')
        tensor = super()._kernel((in_h, in_w, in_c, tensor))
        if channel_first:
            tensor = fn.transpose(tensor, perm=[2, 0, 1], output_layout='CHW')
        return tensor


def str_to_interp_mode(mode_str: str) -> transforms.InterpolationMode:
    return transforms.InterpolationMode(mode_str)


def interp_mode_to_str(mode: transforms.InterpolationMode) -> str:
    return mode.value


_RANDOM_INTERPOLATION = (str_to_interp_mode('bilinear'), str_to_interp_mode('bicubic'))


def _to_dali_interp_type(interpolation: Union[transforms.InterpolationMode, Sequence[transforms.InterpolationMode]]):
    """Map an interpolation mode, or a sequence of modes to sample from per image, to a DALI interp type."""
    if isinstance(interpolation, (tuple, list)):
        interp_types = [int(transforms.Resize.interpolation_modes[mode]) for mode in interpolation]
        return fn.cast(
            fn.random.uniform(values=interp_types, dtype=dali.types.INT32),
            dtype=dali.types.INTERP_TYPE,
        )
    return transforms.Resize.interpolation_modes[interpolation]


def _check_padding_mode(padding_mode: str) -> None:
    if padding_mode not in PADDING_CLASS:
        raise ValueError(f"Unsupported padding mode {padding_mode!r}, expected one of {list(PADDING_CLASS)}")


def _is_zero_fill(fill: Union[int, Sequence[int]]) -> bool:
    if isinstance(fill, numbers.Number):
        return fill == 0
    if isinstance(fill, (list, tuple)):
        return all(value == 0 for value in fill)
    return False


def _stack_int64(x, y):
    return fn.stack(
        fn.cast(x, dtype=dali.types.INT64),
        fn.cast(y, dtype=dali.types.INT64),
    )


def _slice_wh(tensor, left, top, width, height, fill=0, padding_mode: str = 'constant', device: str = 'cpu'):
    """Crop (left, top, width, height) window, out of bounds area is padded according to ``padding_mode``."""
    return fn.slice(
        tensor,
        _stack_int64(left, top),
        _stack_int64(width, height),
        axis_names='WH',
        out_of_bounds_policy=PADDING_CLASS[padding_mode].border_type,
        fill_values=fill,
        device=device,
    )


def _random_offset(distance):
    """Sample an int offset uniformly from [0, distance]."""
    offset = dali.math.floor(fn.random.uniform(range=(0.0, 1.0)) * (distance + 1))
    return fn.cast(dali.math.min(offset, distance), dtype=dali.types.INT32)


class RandomResizedCropAndInterpolation(transforms.RandomResizedCrop):
    """DALI RandomResizedCrop with support for timm's ``interpolation='random'``.

    A crop of random size (default: of 0.08 to 1.0) of the original size and a random
    aspect ratio (default: of 3/4 to 4/3) of the original aspect ratio is made. This crop
    is finally resized to given size.

    Args:
        size: Expected output size of each edge.
        scale: Range of size of the origin size cropped.
        ratio: Range of aspect ratio of the origin aspect ratio cropped.
        interpolation: Interpolation mode name, 'random' samples bilinear or bicubic per image.
        device: DALI device the op runs on, 'cpu' or 'gpu'.
    """

    def __init__(
            self,
            size: Union[int, Sequence[int]],
            scale: Tuple[float, float] = (0.08, 1.0),
            ratio: Tuple[float, float] = (3. / 4., 4. / 3.),
            interpolation: str = 'bilinear',
            device: str = 'cpu',
    ):
        if (scale[0] > scale[1]) or (ratio[0] > ratio[1]):
            warnings.warn("range should be of kind (min, max)")
        if interpolation == 'random':
            self.interpolation_mode = _RANDOM_INTERPOLATION
        else:
            self.interpolation_mode = str_to_interp_mode(interpolation)
        super().__init__(
            size,
            scale=tuple(scale),
            ratio=tuple(ratio),
            interpolation=_RANDOM_INTERPOLATION[0] if interpolation == 'random' else self.interpolation_mode,
            antialias=True,
            device=device,
        )

    def _kernel(self, data_input):
        if isinstance(self.interpolation_mode, tuple):
            # DALI's RandomResizedCrop reads the interp type when the pipeline graph is built,
            # swap in a per sample random choice before delegating to it
            self.interpolation = _to_dali_interp_type(self.interpolation_mode)
        return super()._kernel(data_input)

    def __repr__(self):
        if isinstance(self.interpolation_mode, (tuple, list)):
            interpolate_str = ' '.join([interp_mode_to_str(x) for x in self.interpolation_mode])
        else:
            interpolate_str = interp_mode_to_str(self.interpolation_mode)
        format_string = self.__class__.__name__ + '(size={0}'.format(self.size)
        format_string += ', scale={0}'.format(tuple(round(s, 4) for s in self.scale))
        format_string += ', ratio={0}'.format(tuple(round(r, 4) for r in self.ratio))
        format_string += ', interpolation={0})'.format(interpolate_str)
        return format_string


class CenterCropOrPad(transforms.CenterCrop):
    """DALI CenterCrop with timm's ``fill`` and ``padding_mode`` for images smaller than ``size``.

    Args:
        size: Desired output size of the crop. If size is an int instead of sequence like (h, w),
            a square crop (size, size) is made. If provided a sequence of length 1, it will be
            interpreted as (size[0], size[0]).
        fill: Padding color.
        padding_mode: Padding mode, one of 'constant', 'edge', 'reflect' or 'symmetric'.
        device: DALI device the op runs on, 'cpu' or 'gpu'.
    """

    def __init__(
            self,
            size: Union[int, List[int]],
            fill: Union[int, Tuple[int, int, int]] = 0,
            padding_mode: str = 'constant',
            device: str = 'cpu',
    ):
        _check_padding_mode(padding_mode)
        super().__init__(size, device=device)
        self.fill = fill
        self.padding_mode = padding_mode

    def _kernel(self, data_input):
        if self.padding_mode != 'constant' or not _is_zero_fill(self.fill):
            # DALI's CenterCrop pads with zeros, pad to the crop size with the requested
            # fill / mode first, split the same way as the torchvision backend
            in_h, in_w, _, tensor = data_input
            crop_h, crop_w = self.size
            pad_h = dali.math.max(crop_h - in_h, 0)
            pad_w = dali.math.max(crop_w - in_w, 0)
            tensor = _slice_wh(
                tensor,
                -(pad_w // 2),
                -(pad_h // 2),
                in_w + pad_w,
                in_h + pad_h,
                fill=self.fill,
                padding_mode=self.padding_mode,
                device=self.device,
            )
            data_input = get_HWC_from_layout_pipeline(tensor)
        return super()._kernel(data_input)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size})"


class RandomCropOrPad(Operator):
    """ Crop and/or pad image with random placement within the crop or pad margin.
    """
    preprocess_data = get_HWC_from_layout_pipeline

    def __init__(
            self,
            size: Union[int, List[int]],
            fill: Union[int, Tuple[int, int, int]] = 0,
            padding_mode: str = 'constant',
            device: str = 'cpu',
    ):
        _check_padding_mode(padding_mode)
        super().__init__(device=device)
        self.size = transforms.CenterCrop.adjust_size(size)
        self.fill = fill
        self.padding_mode = padding_mode

    @staticmethod
    def _random_signed_offset(delta):
        offset = _random_offset(dali.math.abs(delta))
        sign = fn.cast(delta >= 0, dtype=dali.types.INT32) * 2 - 1
        return offset * sign

    def _kernel(self, data_input):
        in_h, in_w, _, tensor = data_input
        crop_h, crop_w = self.size
        top = self._random_signed_offset(in_h - crop_h)
        left = self._random_signed_offset(in_w - crop_w)
        return _slice_wh(
            tensor,
            left,
            top,
            crop_w,
            crop_h,
            fill=self.fill,
            padding_mode=self.padding_mode,
            device=self.device,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size})"


class ResizeKeepRatio(Operator):
    """ Resize and Keep Aspect Ratio
    """
    preprocess_data = get_HWC_from_layout_pipeline

    def __init__(
            self,
            size,
            longest=0.,
            interpolation='bilinear',
            random_scale_prob=0.,
            random_scale_range=(0.85, 1.05),
            random_scale_area=False,
            random_aspect_prob=0.,
            random_aspect_range=(0.9, 1.11),
            device: str = 'cpu',
    ):
        super().__init__(device=device)
        if isinstance(size, (list, tuple)):
            self.size = tuple(size)
        else:
            self.size = (size, size)
        if interpolation == 'random':
            self.interpolation = _RANDOM_INTERPOLATION
        else:
            self.interpolation = str_to_interp_mode(interpolation)
            transforms.Resize.validate_interpolation(self.interpolation)
        self.longest = float(longest)
        self.random_scale_prob = random_scale_prob
        self.random_scale_range = random_scale_range
        self.random_scale_area = random_scale_area
        self.random_aspect_prob = random_aspect_prob
        self.random_aspect_range = random_aspect_range

    def _kernel(self, data_input):
        in_h, in_w, _, tensor = data_input
        target_h, target_w = self.size
        ratio_h = in_h / target_h
        ratio_w = in_w / target_w
        ratio = dali.math.max(ratio_h, ratio_w) * self.longest + dali.math.min(ratio_h, ratio_w) * (1. - self.longest)

        ratio_factor_h = 1.0
        ratio_factor_w = 1.0
        if self.random_scale_prob > 0:
            apply_scale = fn.random.coin_flip(probability=self.random_scale_prob)
            ratio_factor = fn.random.uniform(range=self.random_scale_range)
            if self.random_scale_area:
                # make ratio factor equivalent to RRC area crop where < 1.0 = area zoom,
                # otherwise like affine scale where < 1.0 = linear zoom out
                ratio_factor = 1.0 / dali.math.sqrt(ratio_factor)
            ratio_factor_h = apply_scale * ratio_factor + (1.0 - apply_scale)
            ratio_factor_w = ratio_factor_h

        if self.random_aspect_prob > 0:
            apply_aspect = fn.random.coin_flip(probability=self.random_aspect_prob)
            log_aspect = (math.log(self.random_aspect_range[0]), math.log(self.random_aspect_range[1]))
            aspect_factor = dali.math.sqrt(dali.math.exp(fn.random.uniform(range=log_aspect)))
            aspect_factor = apply_aspect * aspect_factor + (1.0 - apply_aspect)
            ratio_factor_h = ratio_factor_h / aspect_factor
            ratio_factor_w = ratio_factor_w * aspect_factor

        # round half up
        out_h = dali.math.floor(in_h * ratio_factor_h / ratio + 0.5)
        out_w = dali.math.floor(in_w * ratio_factor_w / ratio + 0.5)
        return fn.resize(
            tensor,
            device=self.device,
            size=fn.stack(
                fn.cast(out_h, dtype=dali.types.FLOAT),
                fn.cast(out_w, dtype=dali.types.FLOAT),
            ),
            interp_type=_to_dali_interp_type(self.interpolation),
            antialias=True,
        )

    def __repr__(self):
        if isinstance(self.interpolation, (tuple, list)):
            interpolate_str = ' '.join([interp_mode_to_str(x) for x in self.interpolation])
        else:
            interpolate_str = interp_mode_to_str(self.interpolation)
        format_string = self.__class__.__name__ + '(size={0}'.format(self.size)
        format_string += f', interpolation={interpolate_str}'
        format_string += f', longest={self.longest:.3f}'
        format_string += f', random_scale_prob={self.random_scale_prob:.3f}'
        format_string += f', random_scale_range=(' \
                         f'{self.random_scale_range[0]:.3f}, {self.random_scale_range[1]:.3f})'
        format_string += f', random_aspect_prob={self.random_aspect_prob:.3f}'
        format_string += f', random_aspect_range=(' \
                         f'{self.random_aspect_range[0]:.3f}, {self.random_aspect_range[1]:.3f}))'
        return format_string


class TrimBorder(Operator):
    preprocess_data = get_HWC_from_layout_pipeline

    def __init__(
            self,
            border_size: int,
            device: str = 'cpu',
    ):
        super().__init__(device=device)
        self.border_size = border_size

    def _kernel(self, data_input):
        in_h, in_w, _, tensor = data_input
        top = dali.math.min(self.border_size, in_h)
        left = dali.math.min(self.border_size, in_w)
        height = dali.math.max(0, in_h - 2 * self.border_size)
        width = dali.math.max(0, in_w - 2 * self.border_size)
        return _slice_wh(tensor, left, top, width, height, device=self.device)


def _unsupported_dali(missing: str) -> RuntimeError:
    """Error for a DALI that doesn't have the internals the proxy loader relies on."""
    return RuntimeError(
        f"The installed DALI ({dali.__version__}) does not provide {missing}, which the proxy loader of the "
        "'dali_torchvision' backend relies on. Use a DALI version that has it (developed with DALI 2.4) "
        "or backend='torchvision'."
    )


def check_proxy_transform(transform: Any) -> list:
    """Return the ops of a DALI ``Compose``, raise if the proxy pipeline can't be built from them."""
    op_list = getattr(transform, 'op_list', None)
    if not op_list:
        raise TypeError(
            f"Expected a DALI Compose with an op_list to build the proxy pipeline from, got {transform!r} "
            f"(DALI {dali.__version__})"
        )
    if not all(hasattr(op, '_invoke') for op in op_list):
        raise _unsupported_dali("Operator._invoke")
    return op_list


def build_proxy_pipeline(
        transform: Any,
        batch_size: int,
        device: torch.device,
        transform_device: str,
        decode_device: str,
        num_threads: int,
        seed: Optional[int],
):
    """Build the batched DALI pipeline of the ops of a DALI ``Compose`` for DALI Proxy.

    The pipeline takes the encoded image bytes of a batch (external source named 'encoded'), decodes them and
    applies the ops of ``transform`` like the ``Compose`` does for a single image. The output is a CHW batch
    when the ops convert to a tensor, on the GPU if the decoding or the ops run there.

    Args:
        transform: DALI ``Compose`` with the ops to run.
        batch_size: Size of the batches, the pipeline can't run bigger ones.
        device: Device of the loader, a GPU pipeline runs on its GPU (the current GPU if it has no index).
        transform_device: Device of the ops, 'cpu' or 'gpu', as the ops of ``transform`` were created with.
        decode_device: 'cpu' or 'mixed' (GPU) image decoding.
        num_threads: CPU threads of the pipeline.
        seed: Seed of the random generators, random if None.
    """
    op_list = check_proxy_transform(transform)
    to_chw = any(isinstance(op, (transforms.PILToTensor, transforms.ToPureTensor)) for op in op_list)
    on_gpu = decode_device == 'mixed' or transform_device == 'gpu'
    device_id = None
    if on_gpu:
        device_id = device.index if device.index is not None else torch.cuda.current_device()

    @pipeline_def(
        batch_size=batch_size,
        num_threads=num_threads,
        device_id=device_id,
        seed=-1 if seed is None else seed,
        enable_conditionals=True,
        exec_dynamic=True,
        prefetch_queue_depth=2,
    )
    def _proxy_pipeline():
        image = fn.external_source(name='encoded', dtype=dali.types.UINT8, ndim=1, no_copy=True)
        image = fn.decoders.image(image, device=decode_device, output_type=dali.types.RGB)
        for op in op_list:
            image = op._invoke(image)
        if to_chw:
            # the pipeline works on HWC data, the Compose permutes the tensor conversion output on the torch side
            image = fn.transpose(image, perm=[2, 0, 1], output_layout='CHW')
        return image

    return _proxy_pipeline()


# DALIServer attributes the server below uses to run the server thread
_SERVER_INTERNALS = ('_thread', '_thread_stop_event', '_thread_fn', '_get_input_batches')

# DALIServer waits 5 s for input while idle, it polls this often here to stop within a short time
_IDLE_POLL_SECONDS = 0.1


class _DaemonDALIServer(dali_proxy.DALIServer):
    """DALI Proxy server that stops promptly and runs its thread as a daemon.

    The idle thread of ``DALIServer`` can't be woken and takes up to 5 s to see the stop event, it is polled more
    often here. The thread of ``DALIServer`` would also keep the process from exiting, and ``DALIServer.__del__``
    joins it, which fails when the last reference is dropped by the server thread itself and at the interpreter
    shutdown.
    """

    def _get_input_batches(self, max_num_batches: int, timeout: Optional[float] = None) -> Any:
        if timeout is not None:
            timeout = min(timeout, _IDLE_POLL_SECONDS)
        return super()._get_input_batches(max_num_batches, timeout=timeout)

    def start_thread(self) -> None:
        if self._thread is not None:
            return
        self._thread_stop_event = threading.Event()
        self._thread = threading.Thread(target=dali_proxy.DALIServer._thread_fn, args=(self,), daemon=True)
        self._thread.start()

    def __del__(self) -> None:
        thread = getattr(self, '_thread', None)
        if thread is None or thread is threading.current_thread() or sys.is_finalizing():
            # nothing to wait for, or the thread can't be joined, it ends once it sees the stop event
            stop_event = getattr(self, '_thread_stop_event', None)
            if stop_event is not None:
                stop_event.set()
            return
        self.stop_thread()


def create_proxy_server(*args: Any, **kwargs: Any) -> Any:
    """Create the DALI Proxy server of the pipeline ``build_proxy_pipeline(*args, **kwargs)`` builds."""
    return _DaemonDALIServer(build_proxy_pipeline(*args, **kwargs))


class DALIProxyTransform:
    """Dataset transform handing the encoded image bytes to the DALI server.

    Returns a future of the transformed image, DataLoader collates the futures of a batch and
    ``DALIProxyLoader`` swaps them for the batch tensor the DALI pipeline produced. The loader binds the
    server's proxy when it creates the server, before the DataLoader workers are started.
    """

    def __init__(self) -> None:
        self._proxy = None

    def bind(self, proxy: Any) -> None:
        """Set the ``DALIServer.proxy`` callable the image bytes are sent to."""
        self._proxy = proxy

    def __call__(self, image_bytes: bytes) -> Any:
        if self._proxy is None:
            raise RuntimeError("The DALI server isn't running, iterate the loader that was created with this transform")
        return self._proxy(np.frombuffer(image_bytes, dtype=np.uint8))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def _stop_servers(servers: list) -> None:
    """Stop the threads of the servers, also at exit (the daemon threads would raise at the interpreter shutdown)."""
    for server in servers:
        server.stop_thread()


class DALIProxyLoader:
    """Resolve the batches of a DataLoader of DALI Proxy futures with the DALI server.

    The DALI pipeline and its server are created lazily by the first iteration (so that no GPU memory is taken
    before the data is used), before the DataLoader workers are started. The server thread keeps running between
    epochs, it is stopped when the loader is closed or deleted, and at exit. When an iteration doesn't run to the end
    (the consumer stops, or an error is raised), batches in flight and a partly built batch would be left in the
    server and in the process that built it. The server is stopped and dropped then, and persistent workers are
    discarded, the next iteration starts with a new server (and the pipeline is built again). ``close()`` does the
    same. Attributes of the wrapped DataLoader (``sampler``, ``batch_sampler``, ``dataset``, ...) are forwarded.

    Args:
        loader: DataLoader of a dataset with the ``DALIProxyTransform`` and default collate.
        create_server: Creates the DALI Proxy server of the pipeline to run.
        transform: The ``DALIProxyTransform`` of the dataset, bound to the proxy of the server.
    """

    def __init__(
            self,
            loader: torch.utils.data.DataLoader,
            create_server: Callable[[], Any],
            transform: DALIProxyTransform,
    ) -> None:
        if loader.num_workers > 0:
            # DALI Proxy hands the workers an unpicklable callable, they can only be forked, whatever the default
            # start method is ('forkserver' on Linux since Python 3.14)
            if loader.multiprocessing_context is None:
                loader.multiprocessing_context = 'fork'
            elif loader.multiprocessing_context.get_start_method() != 'fork':
                raise ValueError(
                    "backend='dali_torchvision' needs DataLoader workers started with 'fork', the DataLoader uses "
                    f"{loader.multiprocessing_context.get_start_method()!r}."
                )
        self.loader = loader
        self.server = None  # created by the first iteration
        self._create_server = create_server
        self._transform = transform
        self._servers = []
        self._finalizer = weakref.finalize(self, _stop_servers, self._servers)

    def _start_server(self) -> None:
        if self.server is None:
            server = self._create_server()
            # the thread handling below uses the internals of DALIServer, fail early if they changed
            missing = [name for name in _SERVER_INTERNALS if not hasattr(server, name)]
            if missing:
                raise _unsupported_dali(f"DALIServer.{', DALIServer.'.join(missing)}")
            self._transform.bind(server.proxy)
            self._servers.append(server)
            self.server = server
        self.server.start_thread()

    def __iter__(self) -> Iterator:
        self._start_server()
        completed = False
        try:
            for batch in self.loader:
                yield self.server.produce_data(batch)
            completed = True
        finally:
            if not completed:
                self._discard_server()

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        if name in ('loader', '_servers'):
            raise AttributeError(name)
        return getattr(self.loader, name)

    def _discard_server(self) -> None:
        """Stop the server thread, drop the server and the workers that hold its proxy and state."""
        _stop_servers(self._servers)
        self.server = None
        self._servers.clear()
        # persistent workers keep the old proxy and a partly built batch, new ones are started by the next iteration
        for name in ('_iterator', 'iterator'):  # DataLoader, MultiEpochsDataLoader
            if getattr(self.loader, name, None) is not None:
                setattr(self.loader, name, None)

    def close(self) -> None:
        """Stop and drop the DALI server, the next iteration would build a new one."""
        self._finalizer.detach()
        self._discard_server()
