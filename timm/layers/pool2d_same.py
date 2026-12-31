""" AvgPool2d w/ Same Padding

Hacked together by / Copyright 2020 Ross Wightman
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union

from ._fx import register_notrace_module
from .helpers import to_2tuple
from .padding import pad_same, get_padding_value


def avg_pool2d_same(
        x: torch.Tensor,
        kernel_size: List[int],
        stride: List[int],
        padding: List[int] = (0, 0),
        ceil_mode: bool = False,
        count_include_pad: bool = True,
):
    input_size = x.shape[-2:]
    x = pad_same(x, kernel_size, stride)
    x = F.avg_pool2d(x, kernel_size, stride, (0, 0), ceil_mode, count_include_pad)
    if not count_include_pad:
        # Native pooling cannot distinguish external padding from input pixels, so correct the divisor with a
        # pooled mask of valid pixels. The mask is pooled as 4D (NCHW) as ONNX AveragePool does not accept
        # unbatched input, then applied as 2D (HW) so that batched and unbatched inputs keep their shape.
        valid = x.new_ones((1, 1, input_size[0], input_size[1]))
        valid = pad_same(valid, kernel_size, stride)
        valid = F.avg_pool2d(valid, kernel_size, stride, (0, 0), ceil_mode, False)
        x = x / valid[0, 0]
    return x


@register_notrace_module
class AvgPool2dSame(nn.AvgPool2d):
    """ Tensorflow like 'SAME' wrapper for 2D average pooling
    """
    def __init__(
            self,
            kernel_size: Union[int, Tuple[int, int]],
            stride: Optional[Union[int, Tuple[int, int]]] = None,
            padding: Union[int, Tuple[int, int], str] = 0,
            ceil_mode: bool = False,
            count_include_pad: bool = True,
    ):
        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride) if stride is not None else kernel_size
        super().__init__(kernel_size, stride, (0, 0), ceil_mode, count_include_pad)

    def forward(self, x):
        return avg_pool2d_same(
            x, self.kernel_size, self.stride, self.padding, self.ceil_mode, self.count_include_pad)


def max_pool2d_same(
        x: torch.Tensor,
        kernel_size: List[int],
        stride: List[int],
        padding: List[int] = (0, 0),
        dilation: List[int] = (1, 1),
        ceil_mode: bool = False,
):
    x = pad_same(x, kernel_size, stride, dilation, value=-float('inf'))
    return F.max_pool2d(x, kernel_size, stride, (0, 0), dilation, ceil_mode)


@register_notrace_module
class MaxPool2dSame(nn.MaxPool2d):
    """ Tensorflow like 'SAME' wrapper for 2D max pooling
    """
    def __init__(
            self,
            kernel_size: Union[int, Tuple[int, int]],
            stride: Optional[Union[int, Tuple[int, int]]] = None,
            padding: Union[int, Tuple[int, int], str] = 0,
            dilation: Union[int, Tuple[int, int]] = 1,
            ceil_mode: bool = False,
    ):
        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride) if stride is not None else kernel_size
        dilation = to_2tuple(dilation)
        super().__init__(kernel_size, stride, (0, 0), dilation, ceil_mode)

    def forward(self, x):
        x = pad_same(x, self.kernel_size, self.stride, self.dilation, value=-float('inf'))
        return F.max_pool2d(x, self.kernel_size, self.stride, (0, 0), self.dilation, self.ceil_mode)


def create_pool2d(pool_type, kernel_size, stride=None, **kwargs):
    stride = stride or kernel_size
    padding = kwargs.pop('padding', '')
    padding, is_dynamic = get_padding_value(padding, kernel_size, stride=stride, **kwargs)
    if is_dynamic:
        if pool_type == 'avg':
            return AvgPool2dSame(kernel_size, stride=stride, **kwargs)
        elif pool_type == 'max':
            return MaxPool2dSame(kernel_size, stride=stride, **kwargs)
        else:
            assert False, f'Unsupported pool type {pool_type}'
    else:
        if pool_type == 'avg':
            return nn.AvgPool2d(kernel_size, stride=stride, padding=padding, **kwargs)
        elif pool_type == 'max':
            return nn.MaxPool2d(kernel_size, stride=stride, padding=padding, **kwargs)
        else:
            assert False, f'Unsupported pool type {pool_type}'
