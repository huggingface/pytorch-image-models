"""Unified self-attention (`AttentionFlex`) with native string-based backend dispatch.

Covers standard MHA, RoPE, EVA (zero k_bias), GQA, and MQA with explicit backend dispatch:
 * 'eager'  - softmax(q @ k^T * scale) @ v, works on PyTorch 1.13+ and for attention map extraction (hooks / FX)
 * 'sdpa'   - F.scaled_dot_product_attention w/ optional dense mask (and native enable_gqa on PyTorch >= 2.5)
 * 'varlen' - packed (unpadded) tokens w/ torch.nn.attention.varlen.varlen_attn (attn_mask is VarlenMeta)
 * 'flex'   - torch.nn.attention.flex_attention (attn_mask is BlockMask, PyTorch >= 2.6)

For 'varlen' and 'flex', unmasked (None) or dense Tensor masks fall through to SDPA (e.g. standard 2D image inputs
or CPU / fp32 eval fallback). Passing a mismatched structured mask raises TypeError.

Not TorchScript compatible; FX traceable with 'eager' and 'sdpa' backends.
"""
from functools import cache, partial
import inspect
from typing import Any, Callable, Dict, Iterable, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._fx import register_notrace_function
from .attention import Attention, AttentionRope, maybe_add_mask, resolve_self_attn_mask
from .config import is_scriptable, use_fused_attn
from .diff_attention import DiffAttention
from .pos_embed_sincos import apply_rot_embed_cat
from .typing import disable_compiler

__all__ = [
    'ATTN_BACKENDS',
    'AttnMask',
    'has_sdpa',
    'has_sdpa_gqa',
    'has_varlen',
    'has_varlen_gqa',
    'has_flex',
    'resolve_attn_backend',
    'dispatch_attention',
    'apply_attn_backend',
    'set_attn_backend',
    'AttentionFlex',
    'get_self_attn',
    'create_self_attn',
    'VarlenMeta',
    'build_varlen_meta',
    'pack_tokens',
    'unpack_tokens',
    'build_flex_padding_mask',
]

# torch.fx.wrap patches by global name in the calling module; re-wrap imported helpers for raw symbolic_trace
torch.fx.wrap('maybe_add_mask')
torch.fx.wrap('resolve_self_attn_mask')


has_sdpa = hasattr(F, 'scaled_dot_product_attention')
has_sdpa_gqa = False
if has_sdpa:
    try:
        has_sdpa_gqa = any(
            a.name == 'enable_gqa'
            for a in torch.ops.aten.scaled_dot_product_attention.default._schema.arguments
        )
    except AttributeError:
        pass

try:
    from torch.nn.attention.varlen import varlen_attn
    _varlen_params = inspect.signature(varlen_attn).parameters
    has_varlen = 'scale' in _varlen_params and 'window_size' in _varlen_params
    has_varlen_gqa = has_varlen and 'enable_gqa' in _varlen_params
except ImportError:
    varlen_attn = None
    has_varlen = False
    has_varlen_gqa = False

# Intentionally check only import availability here. Opt-in NaFlex 'flex' requires PyTorch >= 2.6.
# PyTorch 2.5.1 exposes FlexAttention but rounds lengths up to BLOCK_SIZE before calling mask_mod,
# which can index past the NaFlex validity mask.
try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
    has_flex = True
except ImportError:
    BlockMask = None
    create_block_mask = None
    flex_attention = None
    has_flex = False


@torch.fx.wrap
@register_notrace_function
def _rope_num_prefix_tokens(rope: torch.Tensor, num_tokens: int, num_prefix_tokens: int) -> int:
    """Number of leading tokens to exclude from RoPE.

    A RoPE tensor covering all tokens (e.g. packed varlen sequences with identity rows at
    prefix token positions) applies to every token.
    """
    return 0 if rope.shape[-2] == num_tokens else num_prefix_tokens


class VarlenMeta:
    """Packing metadata for varlen attention over a padded batch.

    Plain class (not a dataclass) so FSDP2 input casting and pytree traversals do not
    reconstruct copies per block call.
    """
    __slots__ = ('cu_seqlens', 'max_seqlen', 'indices', 'batch_size', 'seq_len')

    def __init__(
            self,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
            indices: torch.Tensor,
            batch_size: int,
            seq_len: int,
    ) -> None:
        self.cu_seqlens = cu_seqlens  # int32 [B + 1]
        self.max_seqlen = max_seqlen
        self.indices = indices  # flat indices of valid tokens in the [B * N] padded layout
        self.batch_size = batch_size
        self.seq_len = seq_len


def build_varlen_meta(valid: torch.Tensor) -> VarlenMeta:
    """Build packing metadata from a [B, N] mask. Nonzero entries mark valid tokens, which need not be contiguous.

    Note on ``torch.compile``: ordinary ``torch.compile`` works across varying sequence lengths with
    graph breaks during packing (``nonzero`` and ``lengths.max().item()``). ``fullgraph=True`` is
    currently unsupported due to the data-dependent ``max_seqlen`` and upstream ``varlen_attn``
    compiled backward limitations.
    """
    B, N = valid.shape
    valid = valid.bool()
    lengths = valid.sum(1, dtype=torch.int32)
    cu_seqlens = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    indices = torch.nonzero(valid.flatten(), as_tuple=False).flatten()
    return VarlenMeta(
        cu_seqlens=cu_seqlens,
        max_seqlen=int(lengths.max().item()),
        indices=indices,
        batch_size=B,
        seq_len=N,
    )


def pack_tokens(x: torch.Tensor, meta: VarlenMeta) -> torch.Tensor:
    """[B, N, ...] -> [1, T, ...] (valid tokens only)."""
    return x.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)


def unpack_tokens(x: torch.Tensor, meta: VarlenMeta) -> torch.Tensor:
    """[1, T, ...] -> [B, N, ...] with zeros at padded positions."""
    x = x.squeeze(0)
    out = x.new_zeros((meta.batch_size * meta.seq_len, *x.shape[1:]))
    out.index_copy_(0, meta.indices, x)
    return out.reshape(meta.batch_size, meta.seq_len, *x.shape[1:])


def _build_flex_padding_mask_impl(
        valid: torch.Tensor,
        num_prefix_tokens: int = 0,
        symmetric: bool = False,
) -> 'BlockMask':
    B, P = valid.shape
    N = P + num_prefix_tokens

    def is_valid(b, idx):
        if num_prefix_tokens:
            return (idx < num_prefix_tokens) | valid[b, (idx - num_prefix_tokens).clamp(min=0)]
        return valid[b, idx]

    def mask_mod(b, h, q_idx, kv_idx):
        kv_ok = is_valid(b, kv_idx)
        if symmetric:
            return (kv_ok & is_valid(b, q_idx)) | (q_idx == kv_idx)
        return kv_ok

    return create_block_mask(mask_mod, B, None, N, N, device=valid.device)


@disable_compiler
def build_flex_padding_mask(
        valid: torch.Tensor,
        num_prefix_tokens: int = 0,
        symmetric: bool = False,
) -> 'BlockMask':
    """FlexAttention block mask from a [B, P] bool patch validity mask (+ leading valid prefix tokens).

    Keys must be valid. If symmetric, queries must be valid too (padded query rows attend to themselves only).
    Leading prefix tokens are handled via index offset inside `mask_mod` rather than `torch.cat` / `F.pad`,
    which avoids an Inductor lowering failure (`BLOCK_N != XBLOCK`) when `torch.compile` inlines a computed
    `cat` buffer into the `flex_attention` template.

    Built via a separately compiled dynamic-shape helper outside any outer ``torch.compile`` graph:
    - Fuses mask construction for eager callers (avoids multi-GiB dense temporaries at long sequence lengths
      without per-shape recompilation for a given ``(num_prefix_tokens, symmetric)`` configuration).
    - NOTE (revisit when upstream PyTorch Inductor bug is fixed): ``@torch.compiler.disable`` works around an
      Inductor symbolic-shape ``CantSplit`` error on PyTorch 2.15 when ``create_block_mask`` is traced inside
      an outer compiled model graph across changing sequence lengths (e.g. 128 -> 256 patches in training).
      For fixed-shape ``torch.compile(..., fullgraph=True)`` inference, pre-build the ``BlockMask`` via
      ``build_flex_padding_mask(...)`` outside the compiled model and pass it as ``attn_mask``.
    NOTE: Requires PyTorch >= 2.6 (2.5.x rounds sequence lengths up to BLOCK_SIZE before invoking `mask_mod`).
    """
    assert has_flex
    valid = valid.bool().contiguous()
    if valid.device.type == 'cpu':
        return _build_flex_padding_mask_impl(valid, num_prefix_tokens=num_prefix_tokens, symmetric=symmetric)
    with torch.no_grad():
        return _get_compiled_flex_mask()(valid, num_prefix_tokens=num_prefix_tokens, symmetric=symmetric)


ATTN_BACKENDS = ('eager', 'sdpa', 'varlen', 'flex')
AttnMask = Union[torch.Tensor, VarlenMeta, 'BlockMask', None]


def _is_compiling() -> bool:
    return hasattr(torch, 'compiler') and torch.compiler.is_compiling()


def _is_block_mask(attn_mask: Any) -> bool:
    return BlockMask is not None and isinstance(attn_mask, BlockMask)


def _check_dense_mask(attn_mask: AttnMask, backend: str) -> None:
    if isinstance(attn_mask, VarlenMeta) or _is_block_mask(attn_mask):
        raise TypeError(f'{type(attn_mask).__name__} attn_mask is not supported by attn_backend={backend!r}.')


@cache
def _get_compiled_flex():
    # Use automatic dynamic shapes for varying NaFlex sequence lengths.
    return torch.compile(flex_attention)


@cache
def _get_compiled_flex_mask():
    # Force dynamic shapes to avoid per-shape recompiles and fallback to dense mask allocation.
    return torch.compile(_build_flex_padding_mask_impl, dynamic=True)


def _expand_kv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    groups = q.shape[1] // k.shape[1]
    return k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)


def resolve_attn_backend(backend: Optional[str] = None, *, allow_varlen: bool = True) -> str:
    """Resolve None / '' / 'auto' via global config and validate backend availability."""
    if not backend or backend == 'auto':
        return 'sdpa' if use_fused_attn() else 'eager'
    if backend not in ATTN_BACKENDS:
        raise ValueError(f"Unknown attn_backend {backend!r}, expected one of {ATTN_BACKENDS} or 'auto'.")
    if backend == 'sdpa' and not has_sdpa:
        raise RuntimeError("attn_backend='sdpa' requires PyTorch >= 2.0 (F.scaled_dot_product_attention).")
    if backend == 'varlen' and not allow_varlen:
        raise ValueError("attn_backend='varlen' requires a model that packs variable-length sequences.")
    if backend == 'varlen' and not has_varlen:
        raise RuntimeError(
            "attn_backend='varlen' requires torch.nn.attention.varlen.varlen_attn with "
            "'scale' and 'window_size' support (PyTorch >= 2.11)."
        )
    if backend == 'flex' and not has_flex:
        raise RuntimeError("attn_backend='flex' requires torch.nn.attention.flex_attention (PyTorch >= 2.6).")
    return backend


def dispatch_attention(
        backend: str,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: AttnMask = None,
        dropout_p: float = 0.,
        is_causal: bool = False,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
) -> torch.Tensor:
    """Dispatch 'sdpa', 'varlen' or 'flex' attention over [B, H, N, D] q / k / v.

    For 'varlen' and 'flex', falls back to F.scaled_dot_product_attention when given
    unmasked (None) or dense Tensor masks (e.g. 2D image inputs, CPU / fp32 eval fallback,
    or caller-supplied dense masks). Mismatched structured masks raise TypeError.
    """
    if backend not in ('sdpa', 'varlen', 'flex'):
        raise ValueError(f"Expected a fused attention backend ('sdpa', 'varlen', 'flex'), got {backend!r}.")

    if backend == 'varlen' and isinstance(attn_mask, VarlenMeta):
        # packed: B == 1, [1, H, T, D] -> [T, H, D]
        assert q.shape[0] == 1, 'varlen attention expects packed [1, H, T, D] inputs'
        assert dropout_p == 0., 'attention dropout not supported w/ varlen backend'
        varlen_kwargs = {}
        if enable_gqa:
            if has_varlen_gqa:
                varlen_kwargs['enable_gqa'] = True
            else:
                k, v = _expand_kv(q, k, v)
        # FlashAttention requires a multiple of 8. Keep the scale based on the original head dimension.
        head_dim = q.shape[-1]
        pad = -head_dim % 8
        if pad:
            q = F.pad(q, (0, pad))
            k = F.pad(k, (0, pad))
            v = F.pad(v, (0, pad))
            if scale is None:
                scale = head_dim ** -0.5
        out = varlen_attn(
            q[0].transpose(0, 1),
            k[0].transpose(0, 1),
            v[0].transpose(0, 1),
            attn_mask.cu_seqlens,
            attn_mask.cu_seqlens,
            attn_mask.max_seqlen,
            attn_mask.max_seqlen,
            scale=scale,
            window_size=(-1, 0) if is_causal else (-1, -1),
            **varlen_kwargs,
        )
        if pad:
            out = out[..., :head_dim]
        return out.transpose(0, 1).unsqueeze(0)

    if backend == 'flex' and _is_block_mask(attn_mask):
        assert dropout_p == 0., 'attention dropout not supported w/ flex backend'
        assert not is_causal, 'is_causal not supported w/ flex backend, encode causality in the BlockMask'
        flex_fn = flex_attention if _is_compiling() else _get_compiled_flex()
        return flex_fn(q, k, v, block_mask=attn_mask, scale=scale, enable_gqa=enable_gqa)

    _check_dense_mask(attn_mask, backend)

    # PyTorch 2.0 SDPA does not accept the scale keyword.
    sdpa_kwargs = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)
    if scale is not None:
        sdpa_kwargs['scale'] = scale
    if enable_gqa:
        if has_sdpa_gqa:
            sdpa_kwargs['enable_gqa'] = True
        else:
            k, v = _expand_kv(q, k, v)
    # FIXME remove when min PyTorch >= 2.9, earlier SDPA bindings reject FX Proxy for is_causal.
    if isinstance(is_causal, torch.fx.Proxy):
        return torch.overrides.handle_torch_function(
            F.scaled_dot_product_attention, (is_causal,), q, k, v, **sdpa_kwargs)
    return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)


def apply_attn_backend(
        modules: Iterable[nn.Module],
        backend: str,
        attn_pool: Optional[nn.Module] = None,
        *,
        strict: bool = True,
) -> None:
    """Apply a resolved backend to the supplied modules and optional dense attention pool.

    In strict mode, 'flex' and 'varlen' require every attention layer to support the shared structured mask.
    Use `set_attn_backend` to switch a whole model with its backend-specific checks.
    """
    attn_modules = [m for m in modules if hasattr(m, 'set_attn_backend') or hasattr(m, 'fused_attn')]
    if strict and backend in ('varlen', 'flex'):
        if not attn_modules or not all(hasattr(m, 'set_attn_backend') for m in attn_modules):
            raise ValueError(f"attn_backend={backend!r} requires AttentionFlex in all attention layers.")
    for module in attn_modules:
        if hasattr(module, 'set_attn_backend'):
            module.set_attn_backend(backend)
        else:
            module.fused_attn = backend != 'eager'
    if attn_pool is not None and hasattr(attn_pool, 'fused_attn'):
        attn_pool.fused_attn = backend != 'eager'


def set_attn_backend(model: nn.Module, backend: Optional[str]) -> None:
    """Set attention backend on a model and its attention submodules."""
    modules = (model,) if hasattr(model, 'set_attn_backend') else model.modules()
    apply_attn_backend(modules, resolve_attn_backend(backend), strict=False)


class AttentionFlex(nn.Module):
    """Unified multi-head / grouped-query / multi-query self-attention with backend dispatch.

    Covers standard ViT (`Attention`), RoPE (`AttentionRope`), and EVA zero-k-bias (`EvaAttention`)
    parameter layouts with matching state_dict keys. Dispatches natively on `attn_backend` without
    TorchScript constraints, while remaining compatible with PyTorch 1.13 (eager), FX tracing
    (preserving `*attn.softmax` / `*attn_drop`), `torch.compile`, and `torch.export`.
    """

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            attn_head_dim: Optional[int] = None,
            dim_out: Optional[int] = None,
            num_kv_heads: Optional[int] = None,
            qkv_bias: bool = True,
            k_bias: Optional[bool] = None,
            qkv_fused: bool = True,
            qkv_bias_separate: bool = False,
            num_prefix_tokens: int = 1,
            rotate_half: bool = False,
            qk_norm: bool = False,
            scale_norm: bool = False,
            proj_bias: bool = True,
            gated: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Optional[Type[nn.Module]] = None,
            attn_backend: Optional[str] = None,
            device=None,
            dtype=None,
    ) -> None:
        """Initialize AttentionFlex.

        Args:
            dim: Input token embedding dimension.
            num_heads: Number of query attention heads.
            attn_head_dim: Per-head dimension; defaults to dim // num_heads.
            dim_out: Output projection dimension; defaults to dim.
            num_kv_heads: Number of key/value heads (1 for MQA, < num_heads for GQA, None/num_heads for MHA).
            qkv_bias: Enable bias on QKV projections.
            k_bias: Override bias on K projection. None follows qkv_bias; False gives EVA-style zero K bias
                (separate q_bias / non-persistent zero k_bias / v_bias when qkv_fused=True, or bias=False on
                k_proj when qkv_fused=False).
            qkv_fused: Use a single fused QKV linear projection instead of separate q/k/v linears.
            qkv_bias_separate: When using EVA-style fused bias, add qkv_bias after qkv(x) instead of F.linear.
            num_prefix_tokens: Number of leading prefix tokens excluded from RoPE.
            rotate_half: Use half-rotation RoPE layout instead of interleaved.
            qk_norm: Apply norm_layer to Q and K per head.
            scale_norm: Apply norm_layer to attention output before output projection.
            proj_bias: Enable bias on output projection.
            gated: Apply an elementwise sigmoid gate on attention output before projection.
            attn_drop: Attention weight dropout rate.
            proj_drop: Output projection dropout rate.
            norm_layer: Normalization layer constructor for QK and scale norms.
            attn_backend: Attention backend ('auto'/None, 'eager', 'sdpa', 'varlen', 'flex').
        """
        super().__init__()
        dd = {'device': device, 'dtype': dtype}
        dim_out = dim_out or dim
        head_dim = attn_head_dim
        if head_dim is None:
            assert dim % num_heads == 0, 'dim should be divisible by num_heads'
            head_dim = dim // num_heads
        if qk_norm or scale_norm:
            assert norm_layer is not None, 'norm_layer must be provided if qk_norm or scale_norm is True'

        num_kv_heads = num_kv_heads or num_heads
        assert num_heads % num_kv_heads == 0, 'num_heads must be divisible by num_kv_heads'

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.attn_dim = num_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.num_prefix_tokens = num_prefix_tokens
        self.rotate_half = rotate_half
        self.qkv_bias_separate = qkv_bias_separate

        use_k_bias = qkv_bias if k_bias is None else (qkv_bias and k_bias)
        eva_bias = qkv_fused and qkv_bias and not use_k_bias

        if qkv_fused:
            self.qkv = nn.Linear(dim, self.attn_dim + 2 * self.kv_dim, bias=use_k_bias, **dd)
            self.q_proj = self.k_proj = self.v_proj = None
            if eva_bias:
                self.q_bias = nn.Parameter(torch.empty(self.attn_dim, **dd))
                self.register_buffer('k_bias', torch.empty(self.kv_dim, **dd), persistent=False)
                self.v_bias = nn.Parameter(torch.empty(self.kv_dim, **dd))
            else:
                self.q_bias = self.k_bias = self.v_bias = None
        else:
            self.qkv = None
            self.q_proj = nn.Linear(dim, self.attn_dim, bias=qkv_bias, **dd)
            self.k_proj = nn.Linear(dim, self.kv_dim, bias=use_k_bias, **dd)
            self.v_proj = nn.Linear(dim, self.kv_dim, bias=qkv_bias, **dd)
            self.q_bias = self.k_bias = self.v_bias = None

        self.q_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.norm = norm_layer(self.attn_dim, **dd) if scale_norm else nn.Identity()
        self.gate = nn.Linear(dim, self.attn_dim, bias=qkv_bias, **dd) if gated else None
        self.proj = nn.Linear(self.attn_dim, dim_out, bias=proj_bias, **dd)
        self.proj_drop = nn.Dropout(proj_drop)

        self.attn_backend = attn_backend
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters and buffers."""
        if self.q_bias is not None:
            nn.init.zeros_(self.q_bias)
            nn.init.zeros_(self.v_bias)
        self._init_buffers()

    def _init_buffers(self) -> None:
        """Initialize non-persistent buffers."""
        if self.k_bias is not None:
            self.k_bias.zero_()

    def init_non_persistent_buffers(self) -> None:
        """Initialize non-persistent buffers (e.g. after meta-device materialization)."""
        self._init_buffers()

    @property
    def attn_backend(self) -> str:
        return self._attn_backend

    @attn_backend.setter
    def attn_backend(self, backend: Optional[str]) -> None:
        resolved = resolve_attn_backend(backend)
        if resolved in ('varlen', 'flex') and self.attn_drop.p > 0:
            raise ValueError(f"attn_backend={resolved!r} does not support attn_drop > 0.")
        self._attn_backend = resolved

    @property
    def fused_attn(self) -> bool:
        """Compat with the fused_attn flag of other timm attention modules (False == 'eager')."""
        return self._attn_backend != 'eager'

    @fused_attn.setter
    def fused_attn(self, value: bool) -> None:
        if not value:
            self.attn_backend = 'eager'
        elif self._attn_backend == 'eager':
            self.attn_backend = 'sdpa'

    def set_attn_backend(self, backend: Optional[str] = None) -> None:
        """Switch attention backend at runtime."""
        self.attn_backend = backend

    def _project_qkv(self, x: torch.Tensor, B: int, N: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qkv is not None:
            if self.q_bias is None:
                qkv = self.qkv(x)
            else:
                qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
                if self.qkv_bias_separate:
                    qkv = self.qkv(x)
                    qkv += qkv_bias
                else:
                    qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
            if self.num_kv_groups == 1:
                qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                return qkv.unbind(0)
            q, k, v = qkv.split((self.attn_dim, self.kv_dim, self.kv_dim), dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward(
            self,
            x: torch.Tensor,
            rope: Optional[torch.Tensor] = None,
            attn_mask: AttnMask = None,
            is_causal: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, N, C), or (1, T, C) when packed for 'varlen'.
            rope: Optional rotary position embeddings.
            attn_mask: Optional attention mask (dense Tensor, VarlenMeta, or BlockMask).
            is_causal: Apply causal masking.

        Returns:
            Output tensor of shape (B, N, dim_out).
        """
        B, N, _ = x.shape
        gate = self.gate(x).sigmoid() if self.gate is not None else None

        q, k, v = self._project_qkv(x, B, N)
        q, k = self.q_norm(q), self.k_norm(k)

        if rope is not None:
            npt = _rope_num_prefix_tokens(rope, N, self.num_prefix_tokens)
            half = self.rotate_half
            q = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)], dim=2)
            k = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)], dim=2)
        q, k = q.type_as(v), k.type_as(v)

        backend = self._attn_backend
        enable_gqa = self.num_kv_groups > 1
        if backend == 'eager':
            _check_dense_mask(attn_mask, backend)
            if enable_gqa:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn_bias = resolve_self_attn_mask(N, attn, attn_mask, is_causal=is_causal)
            attn = maybe_add_mask(attn, attn_bias)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
        else:
            dropout_p = self.attn_drop.p if self.training else 0.
            x = dispatch_attention(
                backend,
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                enable_gqa=enable_gqa,
            )

        x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        x = self.norm(x)
        if gate is not None:
            x = x * gate
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def get_self_attn(
        attn_type: Optional[Union[str, Callable]] = None,
        attn_layer: Optional[Union[str, Callable]] = None,
        attn_backend: Optional[str] = None,
        use_flex: Optional[bool] = None,
) -> Callable:
    """Resolve a self-attention layer constructor.

    Selects either `AttentionFlex` (native string-based `attn_backend` dispatch, MHA/GQA/MQA,
    RoPE, and EVA zero-k-bias support) or the legacy TorchScriptable attention modules
    (`Attention`, `AttentionRope`, `EvaAttention`), plus `DiffAttention` for `'diff'`.

    Args:
        attn_type: Architectural attention variant ('standard'/'attn'/'', 'rope', 'eva', 'flex',
            'legacy', 'diff') or an explicit module class / callable.
        attn_layer: Optional implementation override ('flex', 'legacy'/'attn', 'diff', or a custom
            module class / callable). Takes precedence over `use_flex` when explicitly specified.
        attn_backend: Optional attention backend ('auto'/None, 'eager', 'sdpa', 'varlen', 'flex').
        use_flex: Default preference for `AttentionFlex` (True) vs legacy classes (False). When None,
            selects `AttentionFlex` if `attn_backend` is specified and `not is_scriptable()`.

    Returns:
        Attention class or partially-applied constructor.
    """
    resolved_backend = resolve_attn_backend(attn_backend) if attn_backend is not None else None
    type_name = attn_type.lower() if isinstance(attn_type, str) else ''
    if type_name not in ('', 'attn', 'standard', 'rope', 'eva', 'flex', 'legacy', 'diff'):
        raise ValueError(f"Unknown self-attention type {attn_type!r}.")

    # Explicit non-string class / callable passed via attn_layer or attn_type
    explicit = attn_layer if (attn_layer is not None and not isinstance(attn_layer, str)) else None
    if explicit is None and attn_type is not None and not isinstance(attn_type, str):
        explicit = attn_type
    if explicit is not None:
        base = explicit.func if isinstance(explicit, partial) else explicit
        if base is not AttentionFlex:
            if resolved_backend in ('varlen', 'flex'):
                raise ValueError(f"attn_backend={resolved_backend!r} requires AttentionFlex, not {explicit!r}.")
            return explicit
        use_flex = True
    else:
        layer_name = (attn_layer or '').lower()
        if layer_name == 'diff' or type_name == 'diff':
            if resolved_backend in ('varlen', 'flex'):
                raise ValueError(f"attn_backend={resolved_backend!r} requires AttentionFlex, not DiffAttention.")
            return DiffAttention
        if layer_name in ('legacy', 'attn') or type_name == 'legacy':
            use_flex = False
        elif layer_name == 'flex' or type_name == 'flex':
            use_flex = True
        elif layer_name not in ('', 'standard'):
            raise ValueError(f"Unknown attn_layer {attn_layer!r}.")
        if use_flex is None:
            use_flex = resolved_backend is not None and not is_scriptable()

    if use_flex:
        if is_scriptable():
            raise RuntimeError(
                'AttentionFlex is not TorchScript-compatible; use set_scriptable(False) or legacy attention.'
            )
        constructor = explicit or AttentionFlex
        existing_kw = constructor.keywords if isinstance(constructor, partial) else {}
        flex_kwargs: Dict[str, Any] = {}
        if type_name == 'eva' and 'k_bias' not in existing_kw:
            flex_kwargs['k_bias'] = False
        if resolved_backend is not None and existing_kw.get('attn_backend') != resolved_backend:
            flex_kwargs['attn_backend'] = resolved_backend
        return partial(constructor, **flex_kwargs) if flex_kwargs else constructor

    if resolved_backend in ('varlen', 'flex'):
        if is_scriptable():
            raise RuntimeError(f"attn_backend={resolved_backend!r} is not supported with TorchScript.")
        raise ValueError(f"attn_backend={resolved_backend!r} requires AttentionFlex, not legacy attention.")

    if type_name == 'rope':
        return AttentionRope
    if type_name == 'eva':
        from timm.models.eva import EvaAttention
        return EvaAttention
    return Attention


def create_self_attn(
        attn_type: Optional[Union[str, Callable]] = None,
        dim: int = 768,
        num_heads: int = 8,
        *,
        attn_layer: Optional[Union[str, Callable]] = None,
        attn_backend: Optional[str] = None,
        use_flex: Optional[bool] = None,
        depth: int = 0,
        **kwargs,
) -> nn.Module:
    """Create a self-attention module via `get_self_attn`."""
    attn_cls = get_self_attn(attn_type, attn_layer=attn_layer, attn_backend=attn_backend, use_flex=use_flex)
    if isinstance(attn_cls, type) and issubclass(attn_cls, DiffAttention):
        if attn_type in ('eva', 'rope'):
            raise ValueError(f"DiffAttention is not supported with attn_type={attn_type!r}.")
        kwargs['depth'] = depth
    attn = attn_cls(dim, num_heads=num_heads, **kwargs)
    if attn_backend is not None and not hasattr(attn, 'attn_backend') and hasattr(attn, 'fused_attn'):
        attn.fused_attn = resolve_attn_backend(attn_backend) != 'eager'
    return attn
