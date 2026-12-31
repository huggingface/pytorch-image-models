import collections.abc
import math
import re
from collections import defaultdict
from copy import deepcopy
from itertools import chain
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Type, Union

import torch
import torch.utils.checkpoint
from torch import nn as nn
from torch import Tensor

from timm.layers import resize_rel_pos_bias_table, use_reentrant_ckpt


__all__ = ['model_parameters', 'named_apply', 'named_modules', 'named_modules_with_params', 'adapt_input_conv',
           'group_with_matcher', 'group_modules', 'group_parameters', 'flatten_modules', 'checkpoint_seq', 'checkpoint',
           'reinit_non_persistent_buffers']


def model_parameters(model: nn.Module, exclude_head: bool = False):
    if exclude_head:
        # FIXME this a bit of a quick and dirty hack to skip classifier head params based on ordering
        return [p for p in model.parameters()][:-2]
    else:
        return model.parameters()


def named_apply(
        fn: Callable,
        module: nn.Module, name='',
        depth_first: bool = True,
        include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = '.'.join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def named_modules(
        module: nn.Module,
        name: str = '',
        depth_first: bool = True,
        include_root: bool = False,
):
    if not depth_first and include_root:
        yield name, module
    for child_name, child_module in module.named_children():
        child_name = '.'.join((name, child_name)) if name else child_name
        yield from named_modules(
            module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        yield name, module


def named_modules_with_params(
        module: nn.Module,
        name: str = '',
        depth_first: bool = True,
        include_root: bool = False,
):
    if module._parameters and not depth_first and include_root:
        yield name, module
    for child_name, child_module in module.named_children():
        child_name = '.'.join((name, child_name)) if name else child_name
        yield from named_modules_with_params(
            module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if module._parameters and depth_first and include_root:
        yield name, module


MATCH_PREV_GROUP = (99999,)


def group_with_matcher(
        named_objects: Iterator[Tuple[str, Any]],
        group_matcher: Union[Dict, Callable],
        return_values: bool = False,
        reverse: bool = False
):
    if isinstance(group_matcher, dict):
        # dictionary matcher contains a dict of raw-string regex expr that must be compiled
        compiled = []
        for group_ordinal, (group_name, mspec) in enumerate(group_matcher.items()):
            if mspec is None:
                continue
            # map all matching specifications into 3-tuple (compiled re, prefix, suffix)
            if isinstance(mspec, (tuple, list)):
                # multi-entry match specifications require each sub-spec to be a 2-tuple (re, suffix)
                for sspec in mspec:
                    compiled += [(re.compile(sspec[0]), (group_ordinal,), sspec[1])]
            else:
                compiled += [(re.compile(mspec), (group_ordinal,), None)]
        group_matcher = compiled

    def _get_grouping(name):
        if isinstance(group_matcher, (list, tuple)):
            for match_fn, prefix, suffix in group_matcher:
                r = match_fn.match(name)
                if r:
                    parts = (prefix, r.groups(), suffix)
                    # map all tuple elem to int for numeric sort, filter out None entries
                    return tuple(map(float, chain.from_iterable(filter(None, parts))))
            return float('inf'),  # un-matched layers (neck, head) mapped to largest ordinal
        else:
            ord = group_matcher(name)
            if not isinstance(ord, collections.abc.Iterable):
                return ord,
            return tuple(ord)

    # map layers into groups via ordinals (ints or tuples of ints) from matcher
    grouping = defaultdict(list)
    for k, v in named_objects:
        grouping[_get_grouping(k)].append(v if return_values else k)

    # remap to integers
    layer_id_to_param = defaultdict(list)
    lid = -1
    for k in sorted(filter(lambda x: x is not None, grouping.keys())):
        if lid < 0 or k[-1] != MATCH_PREV_GROUP[0]:
            lid += 1
        layer_id_to_param[lid].extend(grouping[k])

    if reverse:
        assert not return_values, "reverse mapping only sensible for name output"
        # output reverse mapping
        param_to_layer_id = {}
        for lid, lm in layer_id_to_param.items():
            for n in lm:
                param_to_layer_id[n] = lid
        return param_to_layer_id

    return layer_id_to_param


def group_parameters(
        module: nn.Module,
        group_matcher,
        return_values: bool = False,
        reverse: bool = False,
):
    return group_with_matcher(
        module.named_parameters(), group_matcher, return_values=return_values, reverse=reverse)


def group_modules(
        module: nn.Module,
        group_matcher,
        return_values: bool = False,
        reverse: bool = False,
):
    return group_with_matcher(
        named_modules_with_params(module), group_matcher, return_values=return_values, reverse=reverse)


def flatten_modules(
        named_modules: Iterator[Tuple[str, nn.Module]],
        depth: int = 1,
        prefix: Union[str, Tuple[str, ...]] = '',
        module_types: Union[str, Tuple[Type[nn.Module]]] = 'sequential',
):
    prefix_is_tuple = isinstance(prefix, tuple)
    if isinstance(module_types, str):
        if module_types == 'container':
            module_types = (nn.Sequential, nn.ModuleList, nn.ModuleDict)
        else:
            module_types = (nn.Sequential,)
    for name, module in named_modules:
        if depth and isinstance(module, module_types):
            yield from flatten_modules(
                module.named_children(),
                depth - 1,
                prefix=(name,) if prefix_is_tuple else name,
                module_types=module_types,
            )
        else:
            if prefix_is_tuple:
                name = prefix + (name,)
                yield name, module
            else:
                if prefix:
                    name = '.'.join([prefix, name])
                yield name, module


def checkpoint(
    function,
    *args,
    use_reentrant: Optional[bool] = None,
    **kwargs,
):
    """ checkpoint wrapper fn

    A thin wrapper around torch.utils.checkpoint.checkpoint to default
    use_reentrant to False
    """
    if use_reentrant is None:
        use_reentrant = use_reentrant_ckpt()

    return torch.utils.checkpoint.checkpoint(
        function,
        *args,
        use_reentrant=use_reentrant,
        **kwargs,
    )


def checkpoint_seq(
        functions,
        x,
        every: int = 1,
        flatten: bool = False,
        skip_last: bool = False,
        use_reentrant: Optional[bool] = None,
):
    r"""A helper function for checkpointing sequential models.

    Sequential models execute a list of modules/functions in order
    (sequentially). Therefore, we can divide such a sequence into segments
    and checkpoint each segment. All segments except run in :func:`torch.no_grad`
    manner, i.e., not storing the intermediate activations. The inputs of each
    checkpointed segment will be saved for re-running the segment in the backward pass.

    See :func:`~torch.utils.checkpoint.checkpoint` on how checkpointing works.

    .. warning::
        Checkpointing currently only supports :func:`torch.autograd.backward`
        and only if its `inputs` argument is not passed. :func:`torch.autograd.grad`
        is not supported.

    .. warning:
        At least one of the inputs needs to have :code:`requires_grad=True` if
        grads are needed for model inputs, otherwise the checkpointed part of the
        model won't have gradients.

    Args:
        functions: A :class:`torch.nn.Sequential` or the list of modules or functions to run sequentially.
        x: A Tensor that is input to :attr:`functions`
        every: checkpoint every-n functions (default: 1)
        flatten: flatten nn.Sequential of nn.Sequentials
        skip_last: skip checkpointing the last function in the sequence if True
        use_reentrant: Use re-entrant checkpointing

    Returns:
        Output of running :attr:`functions` sequentially on :attr:`*inputs`

    Examples:

        ```python
        model = nn.Sequential(...)
        input_var = checkpoint_seq(model, input_var, every=2)
        ```
    """
    if use_reentrant is None:
        use_reentrant = use_reentrant_ckpt()

    def run_function(start, end, functions):
        def forward(_x):
            for j in range(start, end + 1):
                _x = functions[j](_x)
            return _x
        return forward

    if isinstance(functions, torch.nn.Sequential):
        functions = functions.children()
    if flatten:
        functions = chain.from_iterable(functions)
    if not isinstance(functions, (tuple, list)):
        functions = tuple(functions)

    num_checkpointed = len(functions)
    if skip_last:
        num_checkpointed -= 1
    end = -1
    for start in range(0, num_checkpointed, every):
        end = min(start + every - 1, num_checkpointed - 1)
        x = torch.utils.checkpoint.checkpoint(
            run_function(start, end, functions),
            x,
            use_reentrant=use_reentrant,
        )
    if skip_last:
        return run_function(end + 1, len(functions) - 1, functions)(x)
    return x


def adapt_input_linear_patch(
        in_chans: int,
        weight: Tensor,
        patch_size: Tuple[int, int],
        base_chans: int = 3,
        channels_last: bool = True,
) -> Tensor:
    """Adapt pretrained linear patch embedding weights (flattened patches) to a different channel count.

    Args:
        in_chans: Number of input channels for the target model.
        weight: Pretrained Linear weights of shape (O, ph * pw * base_chans).
        patch_size: Patch size (ph, pw) used to flatten the patches.
        base_chans: Number of input channels used for pretraining.
        channels_last: Patch flattening layout, True for (ph, pw, C), False for (C, ph, pw).

    Returns:
        Linear weights of shape (O, ph * pw * in_chans), adapted as per ``adapt_input_conv``.
    """
    ph, pw = patch_size
    O, I = weight.shape
    if I != ph * pw * base_chans:
        raise NotImplementedError(
            f'Linear patch weight input dim {I} does not match patch size {patch_size} x {base_chans} channels.')
    if channels_last:
        conv_weight = weight.reshape(O, ph, pw, base_chans).permute(0, 3, 1, 2)
    else:
        conv_weight = weight.reshape(O, base_chans, ph, pw)
    conv_weight = adapt_input_conv(in_chans, conv_weight, base_chans=base_chans)
    if channels_last:
        conv_weight = conv_weight.permute(0, 2, 3, 1)
    return conv_weight.reshape(O, -1)


def resize_rel_pos_bias_from_checkpoint(
        bias: Tensor,
        module: nn.Module,
        old_window_size: Optional[Tuple[int, int]],
) -> Tensor:
    """Use the checkpoint window only when it accounts for the flat table, including any extra tokens."""
    window = module.window_size
    shape = module.relative_position_bias_table.shape
    if bias.ndim == 2 and old_window_size is not None:
        extra = shape[0] - (2 * window[0] - 1) * (2 * window[1] - 1)
        h, w = old_window_size
        if (2 * h - 1) * (2 * w - 1) + extra != bias.shape[0]:
            # Fall back to the table itself for checkpoints with missing or stale metadata.
            old_window_size = None
    return resize_rel_pos_bias_table(bias, window, shape, old_window_size=old_window_size)


def adapt_input_conv(in_chans: int, conv_weight: Tensor, base_chans: int = 3) -> Tensor:
    """Adapt pretrained input convolution weights to a different channel count.

    Args:
        in_chans: Number of input channels for the target model.
        conv_weight: Pretrained Conv2d weights in OIHW layout.
        base_chans: Number of physical input channels used for pretraining. This
            can differ from the weight's input dimension for space-to-depth stems.

    Returns:
        Weights with repeated/truncated channels scaled by ``base_chans / in_chans``.
        Single-channel inputs instead sum the source channels, preserving separate
        spatial groups for space-to-depth stems. Matching channel counts are unchanged.

    Raises:
        ValueError: If either channel count is not positive.
        NotImplementedError: If the weight format cannot be adapted.
    """
    if in_chans < 1 or base_chans < 1:
        raise ValueError('Input and base channel counts must be positive.')
    if conv_weight.ndim != 4:
        # Non-Conv2d first-conv weight (e.g., Linear patch embed in NaFlexVit /
        # Gemma4Vit). Can't infer the (C, P, P) factorization from shape alone,
        # so delegate to the caller's fallback (weight dropped, strict=False).
        raise NotImplementedError(
            f'adapt_input_conv only supports 4D Conv2d weights; got ndim={conv_weight.ndim}.'
        )
    O, I, J, K = conv_weight.shape
    if in_chans == base_chans:
        return conv_weight
    conv_type = conv_weight.dtype
    conv_weight = conv_weight.float()  # Some weights are in torch.half, ensure it's float for sum on CPU
    if in_chans == 1:
        if I > base_chans:
            assert I % base_chans == 0
            # For models with space2depth stems
            conv_weight = conv_weight.reshape(O, I // base_chans, base_chans, J, K)
            conv_weight = conv_weight.sum(dim=2, keepdim=False)
        else:
            conv_weight = conv_weight.sum(dim=1, keepdim=True)
    else:
        if I != base_chans:
            raise NotImplementedError('Weight format not supported by conversion.')
        else:
            # NOTE this strategy should be better than random init, but there could be other combinations of
            # the original input layer weights that'd work better for specific cases.
            repeat = int(math.ceil(in_chans / base_chans))
            conv_weight = conv_weight.repeat(1, repeat, 1, 1)[:, :in_chans, :, :]
            conv_weight *= base_chans / float(in_chans)
    conv_weight = conv_weight.to(conv_type)
    return conv_weight


def reinit_non_persistent_buffers(model: nn.Module) -> List[str]:
    """Walk model and call init_non_persistent_buffers() on modules that have it.

    This reinitializes computed buffers (like RoPE frequencies, attention bias indices)
    that are marked as non-persistent and thus not saved in checkpoints. These buffers
    are typically computed from module configuration and need to be reinitialized after
    loading a checkpoint.

    Args:
        model: Model to reinitialize buffers for

    Returns:
        List of module names that were reinitialized

    Examples:

        ```python
        model = create_model('vit_base', pretrained=True)
        # after loading a checkpoint or moving to a new device
        reinitialized = reinit_non_persistent_buffers(model)
        print(f"Reinitialized {len(reinitialized)} modules")
        ```
    """
    reinitialized = []
    for name, module in model.named_modules():
        if hasattr(module, 'init_non_persistent_buffers'):
            module.init_non_persistent_buffers()
            reinitialized.append(name if name else '(root)')
    return reinitialized


def reparameterize_model(
        model: nn.Module,
        inplace: bool = False,
        *,
        materialize_attention_bias: bool = False,
) -> nn.Module:
    """Fuse / re-parameterize a model for inference.

    Walks the module tree and, for each child that supports it, replaces it with ``child.fuse()`` or calls
    ``child.reparameterize()`` / ``child.switch_to_deploy()`` in place (e.g. conv + bn fusion, RepVGG style branches).

    Args:
        model: Model to re-parameterize.
        inplace: Modify the model directly, otherwise a deep copy is converted and returned.
        materialize_attention_bias: Expand LeViT-style bias tables into fixed buffers for eager inference.
            Apply after loading weights and setting the final resolution. This changes the state dict
            and can substantially increase memory use at larger resolutions.

    Returns:
        The re-parameterized model.
    """
    if not inplace:
        model = deepcopy(model)

    def _fuse(m: nn.Module) -> None:
        if materialize_attention_bias and hasattr(m, 'materialize_attention_bias'):
            m.materialize_attention_bias()
        for child_name, child in m.named_children():
            if hasattr(child, 'fuse'):
                setattr(m, child_name, child.fuse())
            elif hasattr(child, "reparameterize"):
                child.reparameterize()
            elif hasattr(child, "switch_to_deploy"):
                child.switch_to_deploy()
            _fuse(child)

    _fuse(model)
    return model
