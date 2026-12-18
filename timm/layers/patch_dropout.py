""" Patch Dropout and masked image modelling token helpers

Shared conventions for patch selection, used by patch dropout and caller provided masks:
* `patch_mask` (B, N) or (B, H, W) bool, True replaces the patch embedding with a mask token.
* `keep_indices` (B, K) indices of kept patch tokens, excluding prefix tokens.
* With a `patch_valid` (B, N) padding mask (NaFlex), keep sets may be ragged per sample. A kept slot is valid when
  its index is >= 0 and the patch it points at is valid, see `keep_indices_valid`. Empty slots may hold -1 or point
  at padding patches (what `sample_keep_indices` does). Without `patch_valid` every index must be a real patch.

FX leaves resolve optional tensors at runtime. Modules using plain symbolic_trace also wrap imported
leaves by name because torch.fx.wrap only covers calls in the defining module.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ._fx import register_notrace_function


def sample_keep_indices(
        batch_size: int,
        num_patches: int,
        prob: float,
        ordered: bool = False,
        device: Optional[torch.device] = None,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ Sample random patch indices to keep, per sample (patch dropout, MAE style random masking).

    Args:
        batch_size: Batch size
        num_patches: Number of patch tokens, excluding prefix tokens
        prob: Fraction of patches to drop
        ordered: Sort kept indices to maintain patch order
        device: Device for sampling, inferred from patch_valid when supplied.
        patch_valid: Optional bool validity mask (batch_size, num_patches), False for padding patches. Each sample then
            keeps max(1, num_valid * num_keep // num_patches) random valid patches (the same keep fraction as the
            padded length, integer math so a full sample keeps exactly num_keep), the remaining slots point at
            padding patches so `keep_indices_valid` marks them invalid. Indices are unique per sample.

    Returns:
        Indices of patches to keep of shape (batch_size, max(1, int(num_patches * (1 - prob))))
    """
    num_keep = max(1, int(num_patches * (1. - prob)))
    if patch_valid is None:
        keep_indices = torch.argsort(torch.randn(batch_size, num_patches, device=device), dim=-1)[:, :num_keep]
    else:
        valid = patch_valid.to(torch.bool)
        noise = torch.rand(batch_size, num_patches, device=valid.device)
        # random rank of each patch with valid patches first
        order = torch.argsort(torch.where(valid, noise, noise + 2.), dim=-1)
        # Take the first K valid entries followed by padding, skipping the dropped valid patches.
        # Padding always suffices: num_keep - K <= num_patches - count.
        count = valid.sum(dim=1, keepdim=True)
        keep = (count * num_keep // num_patches).clamp(min=1).minimum(count)
        slots = torch.arange(num_keep, device=valid.device)
        positions = torch.where(slots < keep, slots, slots + count - keep)
        keep_indices = order.gather(1, positions)
    return keep_indices.sort(dim=1).values if ordered else keep_indices


def keep_indices_valid(
        keep_indices: torch.Tensor,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ Validity of each kept slot, the shared rule for ragged keep_indices.

    Args:
        keep_indices: Kept patch indices (B, K), excluding prefix tokens, -1 for empty slots
        patch_valid: Optional bool validity mask (B, N) of the full patch sequence, False for padding

    Returns:
        Bool mask (B, K), True where the slot holds a valid patch
    """
    valid = keep_indices >= 0
    if patch_valid is not None:
        valid = valid & patch_valid.to(torch.bool).gather(1, keep_indices.clamp(min=0))
    return valid


@register_notrace_function
@torch.fx.wrap
def _check_patch_selection(
        keep_indices: Optional[torch.Tensor],
        patch_mask: Optional[torch.Tensor],
        drop_active: bool,
        output_dict: bool = False,
        reshape: bool = False,
) -> Optional[torch.Tensor]:
    """Check the model output contract before selection, including optional FX inputs."""
    if drop_active and keep_indices is None and patch_mask is not None and not output_dict:
        raise ValueError(
            "With patch_mask and active patch dropout, pass explicit keep_indices or use "
            "forward_intermediates(..., output_fmt='NLC', output_dict=True) to recover sampled indices."
        )
    if reshape and (keep_indices is not None or drop_active):
        raise ValueError("Selected tokens require NLC output. Use output_fmt='NLC' for an incomplete patch grid.")
    return keep_indices


@register_notrace_function
@torch.fx.wrap
def apply_patch_mask(
        x: torch.Tensor,
        patch_mask: Optional[torch.Tensor],
        mask_token: Optional[torch.Tensor],
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ Replace masked patch tokens with a mask token (BEiT, SimMIM, iBOT, DINOv2 style masked image modelling).

    Should be applied to patch embeddings before prefix tokens are added and before the position embedding
    is added, so that mask tokens still carry position information. A no-op when patch_mask is None.

    Args:
        x: Patch embeddings of shape (B, N, C) or (B, H, W, C)
        patch_mask: Bool mask of shape (B, N) or (B, H, W), True for patches to replace
        mask_token: Mask token of shape (1, 1, C)
        patch_valid: Optional bool validity mask (B, N), padding patches are never replaced

    Returns:
        Patch embeddings with masked positions replaced, same shape as x
    """
    if patch_mask is None:
        return x
    if mask_token is None:
        raise ValueError('A mask_token is required to apply a patch_mask, create model with mask_token=True.')
    patch_mask = patch_mask.to(torch.bool).reshape(x.shape[:-1])
    if patch_valid is not None:
        patch_mask = patch_mask & patch_valid.to(torch.bool).reshape(x.shape[:-1])
    return torch.where(patch_mask.unsqueeze(-1), mask_token.to(x.dtype), x)


def select_patch_tokens(
        x: torch.Tensor,
        keep_indices: torch.Tensor,
        num_prefix_tokens: int = 0,
) -> torch.Tensor:
    """ Keep only the patch tokens at keep_indices (MAE style masked image modelling), prefix tokens are retained.

    Indices must be real patches (no -1), clamp first and track validity with `keep_indices_valid` for ragged sets.

    Args:
        x: Token sequence of shape (B, num_prefix_tokens + N, C)
        keep_indices: Indices of patch tokens to keep of shape (B, K), excluding prefix tokens
        num_prefix_tokens: Number of leading prefix (class, register, etc.) tokens

    Returns:
        Token sequence of shape (B, num_prefix_tokens + K, C)
    """
    index = keep_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    kept = x[:, num_prefix_tokens:].gather(1, index)
    return torch.cat((x[:, :num_prefix_tokens], kept), dim=1) if num_prefix_tokens else kept


def scatter_patch_tokens(
        x: torch.Tensor,
        keep_indices: torch.Tensor,
        num_patches: int,
        fill: Optional[torch.Tensor] = None,
        patch_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ Place kept patch tokens back at their patch positions, the inverse of `select_patch_tokens` (MAE decoder).

    Args:
        x: Kept patch tokens of shape (B, K, C), without prefix tokens
        keep_indices: Indices of the kept patch tokens (B, K), -1 for empty slots
        num_patches: Number of patch positions N in the output
        fill: Optional value for positions without a kept token, broadcastable to (B, N, C) (e.g. a mask token),
            zeros if None
        patch_valid: Optional bool validity mask (B, N) of the full patch sequence, invalid slots are skipped

    Returns:
        Patch tokens of shape (B, N, C)
    """
    batch, _, dim = x.shape
    valid = keep_indices_valid(keep_indices, patch_valid)
    index = keep_indices.masked_fill(~valid, num_patches).unsqueeze(-1).expand_as(x)
    # Send empty slots to one disposable position outside the grid.
    shape = (batch, num_patches + 1, dim)
    if fill is None:
        out = x.new_zeros(shape)
    else:
        values = fill.to(x.dtype).expand(batch, num_patches, dim)
        out = torch.cat((values, x.new_zeros(batch, 1, dim)), dim=1)
    return out.scatter(1, index, x)[:, :num_patches]


@register_notrace_function
@torch.fx.wrap
def _resolve_keep_indices(
        x: torch.Tensor,
        prob: float,
        num_prefix_tokens: int,
        ordered: bool,
        training: bool,
        keep_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if keep_indices is None and training and prob > 0.:
        return sample_keep_indices(
            x.shape[0], x.shape[1] - num_prefix_tokens, prob, ordered, device=x.device,
        )
    return keep_indices


@register_notrace_function
@torch.fx.wrap
def patch_dropout_forward(
        x: torch.Tensor,
        prob: float,
        num_prefix_tokens: int,
        ordered: bool,
        training: bool,
        keep_indices: Optional[torch.Tensor] = None,
        patch_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply explicit patch selection or ordinary patch dropout.

    Explicit indices override dropout in both train and eval. With patch_valid,
    negative slots are allowed. Gather validity separately with keep_indices_valid.
    Automatic dropout retains its original uniform sampling over the whole sequence.
    For per-image masked sampling pass sample_keep_indices(..., patch_valid=patch_valid).
    """
    keep_indices = _resolve_keep_indices(x, prob, num_prefix_tokens, ordered, training, keep_indices)
    if keep_indices is None:
        return x, None
    index = keep_indices.clamp_min(0) if patch_valid is not None else keep_indices
    return select_patch_tokens(x, index, num_prefix_tokens), keep_indices


class _PatchDropoutBase(nn.Module):
    def __init__(
            self,
            prob: float = 0.5,
            num_prefix_tokens: int = 1,
            ordered: bool = False,
    ):
        super().__init__()
        assert 0 <= prob < 1.
        self.prob = prob
        self.num_prefix_tokens = num_prefix_tokens  # exclude CLS token (or other prefix tokens)
        self.ordered = ordered


class PatchDropout(_PatchDropoutBase):
    """Patch dropout returning only tokens.

    See https://arxiv.org/abs/2212.00794 and https://arxiv.org/abs/2208.07220.
    """

    def resolve_keep_indices(
            self,
            x: torch.Tensor,
            keep_indices: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Resolve indices before calling the tensor-only module when a caller also needs the selection."""
        return _resolve_keep_indices(x, self.prob, self.num_prefix_tokens, self.ordered, self.training, keep_indices)

    def forward(self, x: torch.Tensor, keep_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        x, _ = patch_dropout_forward(
            x, self.prob, self.num_prefix_tokens, self.ordered, self.training, keep_indices,
        )
        return x


class PatchDropoutWithIndices(_PatchDropoutBase):
    """Return tokens and their patch indices, or None for the unchanged sequence."""

    def forward(
            self,
            x: torch.Tensor,
            keep_indices: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return patch_dropout_forward(
            x, self.prob, self.num_prefix_tokens, self.ordered, self.training, keep_indices, patch_valid,
        )
