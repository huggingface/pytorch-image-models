""" Position Embedding Utilities

Hacked together by / Copyright 2022 Ross Wightman
"""
import logging
import math
from typing import List, Tuple, Optional, Union

import torch
import torch.nn.functional as F

from ._fx import register_notrace_function
from .helpers import is_exporting

_logger = logging.getLogger(__name__)


@torch.fx.wrap
@register_notrace_function
def resample_abs_pos_embed(
        posemb: torch.Tensor,
        new_size: List[int],
        old_size: Optional[List[int]] = None,
        num_prefix_tokens: int = 1,
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
        align_corners: Optional[bool] = None,
):
    # sort out sizes, assume square if old size not provided
    num_pos_tokens = posemb.shape[1]
    num_new_tokens = new_size[0] * new_size[1] + num_prefix_tokens
    # skip size-match early-outs when exporting, they'd specialize the graph to the example input size
    if not is_exporting() and num_new_tokens == num_pos_tokens:
        if old_size is not None and old_size[0] == new_size[0] and old_size[1] == new_size[1]:
            return posemb
        if old_size is None and new_size[0] == new_size[1]:
            return posemb

    if old_size is None:
        hw = int(math.sqrt(num_pos_tokens - num_prefix_tokens))
        old_size = hw, hw

    if num_prefix_tokens:
        posemb_prefix, posemb = posemb[:, :num_prefix_tokens], posemb[:, num_prefix_tokens:]
    else:
        posemb_prefix, posemb = None, posemb

    # do the interpolation
    embed_dim = posemb.shape[-1]
    orig_dtype = posemb.dtype
    posemb = posemb.float()  # interpolate needs float32
    posemb = posemb.reshape(1, old_size[0], old_size[1], -1).permute(0, 3, 1, 2)
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, align_corners=align_corners, antialias=antialias)
    posemb = posemb.permute(0, 2, 3, 1).reshape(1, -1, embed_dim)
    posemb = posemb.to(orig_dtype)

    # add back extra (class, etc) prefix tokens
    if posemb_prefix is not None:
        posemb = torch.cat([posemb_prefix, posemb], dim=1)

    if not torch.jit.is_scripting() and verbose:
        _logger.info(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb


@torch.fx.wrap
@register_notrace_function
def resample_abs_pos_embed_nhwc(
        posemb: torch.Tensor,
        new_size: List[int],
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
):
    old_size = posemb.shape[-3:-1]
    if not is_exporting() and new_size[0] == old_size[0] and new_size[1] == old_size[1]:
        return posemb

    orig_dtype = posemb.dtype
    posemb = posemb.float()
    posemb = posemb.reshape(1, old_size[0], old_size[1], posemb.shape[-1]).permute(0, 3, 1, 2)
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, antialias=antialias)
    posemb = posemb.permute(0, 2, 3, 1).to(orig_dtype)

    if not torch.jit.is_scripting() and verbose:
        _logger.info(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb


@torch.fx.wrap
@register_notrace_function
def resample_abs_pos_embed_nchw(
        posemb: torch.Tensor,
        new_size: List[int],
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
        align_corners: Optional[bool] = None,
) -> torch.Tensor:
    old_size = posemb.shape[-2:]
    if not is_exporting() and new_size[0] == old_size[0] and new_size[1] == old_size[1]:
        return posemb

    orig_dtype = posemb.dtype
    posemb = posemb.float()
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, align_corners=align_corners, antialias=antialias)
    posemb = posemb.to(orig_dtype)

    if not torch.jit.is_scripting() and verbose:
        _logger.info(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb


def _interpolate_polyphase_nchw(
        posemb: torch.Tensor,
        new_size: Tuple[int, int],
        stride: Union[int, Tuple[int, int]] = 2,
        interpolation: str = 'bicubic',
        align_corners: Optional[bool] = None,
        antialias: bool = True,
) -> torch.Tensor:
    """Interpolate a float32 NCHW position embedding per polyphase sub-grid."""
    if isinstance(stride, int):
        sh, sw = stride, stride
    else:
        sh, sw = int(stride[0]), int(stride[1])
    if sh < 1 or sw < 1:
        raise ValueError(f'stride must be >= 1, got {stride!r}.')

    old_h, old_w = posemb.shape[-2:]
    new_h, new_w = new_size
    if (sh == 1 and sw == 1) or old_h < sh or old_w < sw:
        return F.interpolate(
            posemb, size=new_size, mode=interpolation, align_corners=align_corners, antialias=antialias,
        )

    # Vectorized path when both old and new spatial dims are exact multiples of stride (e.g. Hiera 56->72, stride=8).
    if old_h % sh == 0 and old_w % sw == 0 and new_h % sh == 0 and new_w % sw == 0:
        b, c = posemb.shape[:2]
        sub = posemb.reshape(b, c, old_h // sh, sh, old_w // sw, sw)
        sub = sub.permute(0, 1, 3, 5, 2, 4).reshape(b, c * sh * sw, old_h // sh, old_w // sw)
        sub = F.interpolate(
            sub,
            size=(new_h // sh, new_w // sw),
            mode=interpolation,
            align_corners=align_corners,
            antialias=antialias,
        )
        return (
            sub.reshape(b, c, sh, sw, new_h // sh, new_w // sw)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(b, c, new_h, new_w)
        )

    # General path for grids not divisible by stride (e.g. PiT 27->35, stride=2).
    out = posemb.new_empty((*posemb.shape[:2], new_h, new_w))
    for r in range(sh):
        nh = (new_h - r + sh - 1) // sh
        if nh <= 0:
            continue
        for col in range(sw):
            nw = (new_w - col + sw - 1) // sw
            if nw <= 0:
                continue
            out[:, :, r::sh, col::sw] = F.interpolate(
                posemb[:, :, r::sh, col::sw],
                size=(nh, nw),
                mode=interpolation,
                align_corners=align_corners,
                antialias=antialias,
            )
    return out


def resample_abs_pos_embed_polyphase_nchw(
        posemb: torch.Tensor,
        new_size: Union[List[int], Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 2,
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
        align_corners: Optional[bool] = None,
) -> torch.Tensor:
    """Resample an NCHW absolute position embedding grid using polyphase sub-grid interpolation.

    Interpolates each ``(r::sh, c::sw)`` phase sub-grid independently and interleaves back, preserving
    periodic phase patterns induced by strided pooling or windowed attention.

    Args:
        posemb: Input position embedding of shape ``(B, C, H, W)``.
        new_size: Target spatial ``(H, W)``.
        stride: Polyphase stride (int or ``(sh, sw)``).
        interpolation: Interpolation mode passed to ``F.interpolate``.
        antialias: Enable antialiasing during interpolation.
        verbose: Log old and new spatial sizes when resized.
        align_corners: Passed to ``F.interpolate``.

    Returns:
        Resampled position embedding of shape ``(B, C, new_H, new_W)``.
    """
    old_size = tuple(posemb.shape[-2:])
    new_size = (int(new_size[0]), int(new_size[1]))
    if not is_exporting() and new_size == old_size:
        return posemb

    orig_dtype = posemb.dtype
    posemb = _interpolate_polyphase_nchw(
        posemb.float(),
        new_size=new_size,
        stride=stride,
        interpolation=interpolation,
        align_corners=align_corners,
        antialias=antialias,
    ).to(orig_dtype)

    if not torch.jit.is_scripting() and verbose:
        _logger.info(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb


def resample_abs_pos_embed_polyphase(
        posemb: torch.Tensor,
        new_size: Union[List[int], Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 2,
        old_size: Optional[Union[List[int], Tuple[int, int]]] = None,
        num_prefix_tokens: int = 0,
        interpolation: str = 'bicubic',
        antialias: bool = True,
        verbose: bool = False,
        align_corners: Optional[bool] = None,
) -> torch.Tensor:
    """Resample an NLC token position embedding using polyphase sub-grid interpolation.

    Interpolates each ``stride`` phase sub-grid independently before interleaving back so periodic phase
    structure (e.g. from fixed mask-unit windows or strided pooling) is preserved across resolution changes.

    Args:
        posemb: Input position embedding of shape ``(B, N, C)``.
        new_size: Target spatial ``(H, W)``.
        stride: Polyphase stride (int or ``(sh, sw)``).
        old_size: Optional source spatial ``(H, W)``; inferred as square if omitted.
        num_prefix_tokens: Number of non-spatial prefix tokens (e.g. class token) to keep unchanged.
        interpolation: Interpolation mode passed to ``F.interpolate``.
        antialias: Enable antialiasing during interpolation.
        verbose: Log old and new spatial sizes when resized.
        align_corners: Passed to ``F.interpolate``.

    Returns:
        Resampled position embedding of shape ``(B, num_prefix_tokens + new_H * new_W, C)``.
    """
    num_pos_tokens = posemb.shape[1]
    new_size = (int(new_size[0]), int(new_size[1]))
    num_new_tokens = new_size[0] * new_size[1] + num_prefix_tokens
    if not is_exporting() and num_new_tokens == num_pos_tokens:
        if old_size is not None and old_size[0] == new_size[0] and old_size[1] == new_size[1]:
            return posemb
        if old_size is None and new_size[0] == new_size[1]:
            return posemb

    if old_size is None:
        hw = int(math.sqrt(num_pos_tokens - num_prefix_tokens))
        old_size = (hw, hw)
    else:
        old_size = (int(old_size[0]), int(old_size[1]))

    if num_prefix_tokens:
        posemb_prefix, posemb = posemb[:, :num_prefix_tokens], posemb[:, num_prefix_tokens:]
    else:
        posemb_prefix, posemb = None, posemb

    b, _, embed_dim = posemb.shape
    orig_dtype = posemb.dtype
    posemb = posemb.float().reshape(b, old_size[0], old_size[1], embed_dim).permute(0, 3, 1, 2)
    posemb = _interpolate_polyphase_nchw(
        posemb,
        new_size=new_size,
        stride=stride,
        interpolation=interpolation,
        align_corners=align_corners,
        antialias=antialias,
    )
    posemb = posemb.permute(0, 2, 3, 1).reshape(b, -1, embed_dim).to(orig_dtype)

    if posemb_prefix is not None:
        posemb = torch.cat([posemb_prefix, posemb], dim=1)

    if not torch.jit.is_scripting() and verbose:
        _logger.info(f'Resized position embedding: {old_size} to {new_size}.')

    return posemb
