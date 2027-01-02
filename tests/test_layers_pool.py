"""Tests for timm pooling layers."""
import pytest
import torch
import torch.nn as nn

import importlib
import os

torch_backend = os.environ.get('TORCH_BACKEND')
if torch_backend is not None:
    importlib.import_module(torch_backend)
torch_device = os.environ.get('TORCH_DEVICE', 'cpu')


@pytest.mark.parametrize('kernel_size,stride', [(2, 1), (3, 1), (3, 2)])
def test_avg_pool2d_same_excludes_padding(kernel_size, stride):
    """SAME average pooling with count_include_pad=False averages over input pixels only."""
    from timm.layers.padding import pad_same
    from timm.layers.pool2d_same import AvgPool2dSame

    pool = AvgPool2dSame(kernel_size, stride, count_include_pad=False)
    x = torch.rand(2, 3, 6, 7, device=torch_device)

    # Reference is the window sum divided by the number of input (non-padding) pixels in each window.
    def _window_sum(t):
        return torch.nn.functional.avg_pool2d(
            pad_same(t, pool.kernel_size, pool.stride), pool.kernel_size, pool.stride, divisor_override=1)

    expected = _window_sum(x) / _window_sum(torch.ones_like(x))
    torch.testing.assert_close(pool(x), expected)


@pytest.mark.parametrize('api', ['functional', 'module', 'factory'])
@pytest.mark.parametrize('input_size,kernel_size,stride,dilation,padding', [
    ((5, 7), (3, 3), (2, 2), (1, 1), (1, 1, 1, 1)),
    ((5, 7), (3, 3), (2, 2), (2, 2), (2, 2, 2, 2)),
    ((6, 7), (2, 3), (2, 3), (3, 2), (2, 2, 1, 1)),
    ((2, 3), (3, 2), (2, 2), (2, 3), (1, 2, 1, 2)),
])
def test_max_pool2d_same_dilation(api, input_size, kernel_size, stride, dilation, padding):
    """Dilated SAME pooling preserves output size and matches explicitly padded pooling."""
    from timm.layers.pool2d_same import MaxPool2dSame, create_pool2d, max_pool2d_same

    # Negative inputs also verify that padded values cannot become maxima at the borders.
    height, width = input_size
    x = -torch.arange(1, height * width + 1, device=torch_device, dtype=torch.float32).reshape(1, 1, height, width)
    expected = torch.nn.functional.max_pool2d(
        torch.nn.functional.pad(x, padding, value=-float('inf')),
        kernel_size,
        stride,
        dilation=dilation,
    )

    if api == 'functional':
        actual = max_pool2d_same(x, kernel_size, stride, dilation=dilation)
    elif api == 'module':
        actual = MaxPool2dSame(kernel_size, stride, dilation=dilation)(x)
    else:
        actual = create_pool2d('max', kernel_size, stride, padding='same', dilation=dilation)(x)

    expected_shape = ((height + stride[0] - 1) // stride[0], (width + stride[1] - 1) // stride[1])
    assert actual.shape[-2:] == expected_shape
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('pool_cls', ['AvgPool2dSame', 'MaxPool2dSame'])
@pytest.mark.parametrize('kernel_size', [3, (2, 3)])
def test_pool2d_same_default_stride(pool_cls, kernel_size):
    """SAME pooling layers default stride=None to kernel_size, matching torch.nn."""
    from timm.layers import pool2d_same

    cls = getattr(pool2d_same, pool_cls)
    x = torch.randn(2, 3, 7, 8, device=torch_device)
    pool_default = cls(kernel_size)
    pool_explicit = cls(kernel_size, stride=kernel_size)
    assert pool_default.stride == pool_explicit.stride
    torch.testing.assert_close(pool_default(x), pool_explicit(x))


# Adaptive Avg/Max Pooling Tests

class TestAdaptiveAvgMaxPool:
    """Test adaptive_avgmax_pool module."""

    def test_adaptive_avgmax_pool2d(self):
        from timm.layers import adaptive_avgmax_pool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        out = adaptive_avgmax_pool2d(x, 1)
        assert out.shape == (2, 64, 1, 1)
        # Should be average of avg and max
        expected = 0.5 * (x.mean(dim=(2, 3), keepdim=True) + x.amax(dim=(2, 3), keepdim=True))
        assert torch.allclose(out, expected)

    def test_select_adaptive_pool2d(self):
        from timm.layers import select_adaptive_pool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)

        out_avg = select_adaptive_pool2d(x, pool_type='avg', output_size=1)
        assert out_avg.shape == (2, 64, 1, 1)
        assert torch.allclose(out_avg, x.mean(dim=(2, 3), keepdim=True))

        out_max = select_adaptive_pool2d(x, pool_type='max', output_size=1)
        assert out_max.shape == (2, 64, 1, 1)
        assert torch.allclose(out_max, x.amax(dim=(2, 3), keepdim=True))

    def test_adaptive_avgmax_pool2d_module(self):
        from timm.layers import AdaptiveAvgMaxPool2d
        x = torch.randn(2, 64, 14, 14, device=torch_device)
        pool = AdaptiveAvgMaxPool2d(output_size=1).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64, 1, 1)

    def test_select_adaptive_pool2d_module(self):
        from timm.layers import SelectAdaptivePool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)

        for pool_type in ['avg', 'max', 'avgmax', 'catavgmax']:
            pool = SelectAdaptivePool2d(pool_type=pool_type, flatten=True).to(torch_device)
            out = pool(x)
            if pool_type == 'catavgmax':
                assert out.shape == (2, 128)  # concatenated
            else:
                assert out.shape == (2, 64)

    def test_select_adaptive_pool2d_fast(self):
        from timm.layers import SelectAdaptivePool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)

        for pool_type in ['fast', 'fastavg', 'fastmax', 'fastavgmax', 'fastcatavgmax']:
            pool = SelectAdaptivePool2d(pool_type=pool_type, flatten=True).to(torch_device)
            out = pool(x)
            if 'cat' in pool_type:
                assert out.shape == (2, 128)
            else:
                assert out.shape == (2, 64)


# Attention Pool Tests

class TestAttentionPool:
    """Test attention-based pooling layers."""

    def test_attention_pool_latent_basic(self):
        from timm.layers import AttentionPoolLatent
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = AttentionPoolLatent(in_features=64, num_heads=4).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_latent_multi_latent(self):
        from timm.layers import AttentionPoolLatent
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = AttentionPoolLatent(
            in_features=64,
            num_heads=4,
            latent_len=4,
            pool_type='avg',
        ).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_latent_q_proj_default_unchanged(self):
        # Default keeps the query projection (back-compat: latent is embed_dim wide, q.weight/q.bias present).
        from timm.layers import AttentionPoolLatent
        pool = AttentionPoolLatent(in_features=64, num_heads=4).to(torch_device)
        assert isinstance(pool.q, nn.Linear)
        assert pool.latent.shape[-1] == 64
        sd = pool.state_dict()
        assert 'q.weight' in sd and 'q.bias' in sd

    def test_attention_pool_latent_no_q_proj(self):
        # q_proj=False uses the latent directly as the query (AIM-style): q is Identity, no q.* params.
        from timm.layers import AttentionPoolLatent
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = AttentionPoolLatent(in_features=64, num_heads=4, q_proj=False).to(torch_device)
        assert isinstance(pool.q, nn.Identity)
        assert not any(k.startswith('q.') for k in pool.state_dict())  # no q.weight / q.bias
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_latent_latent_dim(self):
        # latent_dim != embed_dim: the latent is latent_dim wide and q projects latent_dim -> embed_dim.
        from timm.layers import AttentionPoolLatent
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = AttentionPoolLatent(in_features=64, embed_dim=64, num_heads=4, latent_dim=32).to(torch_device)
        assert pool.latent.shape[-1] == 32
        assert pool.q.weight.shape == (64, 32)  # Linear(in=latent_dim=32, out=embed_dim=64)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_latent_no_q_proj_requires_matching_dim(self):
        # q_proj=False with latent_dim != embed_dim is invalid: the latent can't be used directly as the query.
        from timm.layers import AttentionPoolLatent
        with pytest.raises(AssertionError):
            AttentionPoolLatent(in_features=64, embed_dim=64, num_heads=4, latent_dim=32, q_proj=False)

    def test_attention_pool2d_basic(self):
        from timm.layers import AttentionPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = AttentionPool2d(in_features=64, feat_size=7).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool2d_different_feat_size(self):
        from timm.layers import AttentionPool2d
        # Test with different spatial sizes (requires pos_embed interpolation)
        pool = AttentionPool2d(in_features=64, feat_size=7).to(torch_device)
        for size in [7, 14]:
            x = torch.randn(2, 64, size, size, device=torch_device)
            out = pool(x)
            assert out.shape == (2, 64)

    @pytest.mark.parametrize('feat_size,input_size', [
        ((3, 5), (3, 5)),
        ((3, 5), (5, 7)),
        ((2, 8), (4, 4)),
    ])
    @pytest.mark.parametrize('qkv_separate', [False, True])
    def test_attention_pool2d_rectangular_source(self, feat_size, input_size, qkv_separate):
        from timm.layers import AttentionPool2d
        pool = AttentionPool2d(
            in_features=64, feat_size=feat_size, num_heads=4, qkv_separate=qkv_separate,
        ).to(torch_device)
        x = torch.randn(2, 64, *input_size, device=torch_device)

        # Interpolate the spatial grid explicitly, leaving the prefix position unchanged.
        spatial_pos = pool.pos_embed[1:].T.reshape(1, 64, *feat_size)
        spatial_pos = torch.nn.functional.interpolate(
            spatial_pos, size=input_size, mode='bicubic', antialias=True,
        ).flatten(2).transpose(1, 2)
        pos_embed = torch.cat([pool.pos_embed[:1].unsqueeze(0), spatial_pos], dim=1)
        tokens = x.flatten(2).transpose(1, 2)
        tokens = torch.cat([tokens.mean(1, keepdim=True), tokens], dim=1) + pos_embed
        if qkv_separate:
            qkv = pool.q(tokens), pool.k(tokens), pool.v(tokens)
        else:
            qkv = pool.qkv(tokens).chunk(3, dim=-1)
        q, k, v = [t.reshape(2, -1, 4, 16).transpose(1, 2) for t in qkv]
        attn = ((q * pool.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        expected = pool.proj((attn @ v).transpose(1, 2).reshape(2, -1, 64))[:, 0]

        torch.testing.assert_close(pool(x), expected)

    def test_attention_pool2d_token_matches_full_attention(self):
        from copy import deepcopy
        from timm.layers import AttentionPool2d, RotAttentionPool2d

        fused_modes = (False, True) if hasattr(torch.nn.functional, 'scaled_dot_product_attention') else (False,)
        for pool_cls in (AttentionPool2d, RotAttentionPool2d):
            for qkv_separate in (False, True):
                for fused_attn in fused_modes:
                    pool = pool_cls(
                        in_features=64, out_features=16, num_heads=4, qkv_separate=qkv_separate,
                    ).to(torch_device).eval()
                    pool.fused_attn = fused_attn
                    reference = deepcopy(pool)
                    reference.pool_type = ''
                    tokens = []
                    handle = reference.proj.register_forward_hook(
                        lambda module, args, output: tokens.append(output[:, 0])
                    )
                    x = torch.randn(2, 64, 3, 5, device=torch_device, requires_grad=True)
                    reference_x = x.detach().clone().requires_grad_()
                    try:
                        reference(reference_x)
                    finally:
                        handle.remove()
                    expected = tokens[0]
                    actual = pool(x)

                    torch.testing.assert_close(actual, expected)
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    torch.testing.assert_close(x.grad, reference_x.grad)
                    for parameter, reference_parameter in zip(pool.parameters(), reference.parameters()):
                        torch.testing.assert_close(parameter.grad, reference_parameter.grad)

    def test_rot_attention_pool2d_basic(self):
        from timm.layers import RotAttentionPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = RotAttentionPool2d(in_features=64, ref_feat_size=7).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_rot_attention_pool2d_different_sizes(self):
        from timm.layers import RotAttentionPool2d
        pool = RotAttentionPool2d(in_features=64, ref_feat_size=7).to(torch_device)
        for size in [7, 14, 10]:
            x = torch.randn(2, 64, size, size, device=torch_device)
            out = pool(x)
            assert out.shape == (2, 64)

    def test_rot_attention_pool2d_rope_types(self):
        from timm.layers import RotAttentionPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        for rope_type in ['base', 'cat', 'dinov3']:
            pool = RotAttentionPool2d(
                in_features=64,
                ref_feat_size=7,
                rope_type=rope_type,
            ).to(torch_device)
            out = pool(x)
            assert out.shape == (2, 64)

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
    ])
    @pytest.mark.parametrize('out_features,embed_dim,expected_out', [
        (None, None, 64),      # default: out_features = in_features
        (None, 128, 64),       # default with different embed_dim
        (32, None, 32),        # explicit out_features
        (32, 128, 32),         # explicit out_features with different embed_dim
        (0, None, 64),         # disabled projection, out = embed_dim = in_features
        (0, 128, 128),         # disabled projection, out = embed_dim
    ])
    def test_attention_pool2d_out_features(
            self, pool_cls, base_kwargs, input_shape, out_features, embed_dim, expected_out,
    ):
        import timm.layers as layers
        kwargs = {**base_kwargs, 'out_features': out_features}
        if embed_dim is not None:
            kwargs['embed_dim'] = embed_dim
        pool = getattr(layers, pool_cls)(**kwargs).to(torch_device)
        assert pool.out_features == expected_out
        if out_features == 0:
            assert isinstance(pool.proj, nn.Identity)
        else:
            assert isinstance(pool.proj, nn.Linear)
        x = torch.randn(*input_shape, device=torch_device)
        out = pool(x)
        assert out.shape == (2, expected_out)

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7, 'embed_dim': 128}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7, 'embed_dim': 128}, (2, 64, 7, 7)),
    ])
    @pytest.mark.parametrize('num_classes,expected_out', [
        (10, 10),
        (0, 128),    # reset to 0 => Identity, out_features = embed_dim
        (100, 100),
    ])
    def test_attention_pool2d_reset(
            self, pool_cls, base_kwargs, input_shape, num_classes, expected_out,
    ):
        import timm.layers as layers
        pool = getattr(layers, pool_cls)(**base_kwargs).to(torch_device)
        pool.reset(num_classes=num_classes)
        assert pool.out_features == expected_out
        if num_classes > 0:
            assert isinstance(pool.proj, nn.Linear)
            assert pool.proj.in_features == 128  # embed_dim, not in_features
            assert pool.proj.out_features == num_classes
        else:
            assert isinstance(pool.proj, nn.Identity)
        x = torch.randn(*input_shape, device=torch_device)
        out = pool(x)
        assert out.shape == (2, expected_out)

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
    ])
    @pytest.mark.parametrize('qkv_separate', [False, True])
    @pytest.mark.parametrize('out_features,expected_out', [(None, 64), (0, 128)])
    def test_attention_pool2d_class_token_embed_dim(
            self, pool_cls, base_kwargs, input_shape, qkv_separate, out_features, expected_out,
    ):
        import timm.layers as layers
        pool = getattr(layers, pool_cls)(
            **base_kwargs,
            embed_dim=128,
            out_features=out_features,
            class_token=True,
            qkv_separate=qkv_separate,
        ).to(torch_device)
        assert pool.cls_token.shape == (1, 64)
        x = torch.randn(*input_shape, device=torch_device, requires_grad=True)
        out = pool(x)
        assert out.shape == (2, expected_out)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert pool.cls_token.grad is not None and torch.isfinite(pool.cls_token.grad).all()

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_attention_pool2d_pre_logits(self, pool_cls, base_kwargs, input_shape):
        import timm.layers as layers
        pool = getattr(layers, pool_cls)(**base_kwargs, out_features=32).to(torch_device)
        x = torch.randn(*input_shape, device=torch_device)
        out = pool(x, pre_logits=True)
        # pre_logits skips proj, so output dim = embed_dim (= in_features by default)
        assert out.shape == (2, 64)

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_attention_pool2d_qkv_separate(self, pool_cls, base_kwargs, input_shape):
        import timm.layers as layers
        pool = getattr(layers, pool_cls)(**base_kwargs, qkv_separate=True).to(torch_device)
        assert pool.qkv is None
        x = torch.randn(*input_shape, device=torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    @pytest.mark.parametrize('pool_cls,base_kwargs,input_shape', [
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_attention_pool2d_class_token(self, pool_cls, base_kwargs, input_shape):
        import timm.layers as layers
        pool = getattr(layers, pool_cls)(**base_kwargs, class_token=True).to(torch_device)
        assert pool.cls_token is not None
        x = torch.randn(*input_shape, device=torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_prr_basic(self):
        from timm.layers import AttentionPoolPrr
        x = torch.randn(2, 50, 64, device=torch_device)  # 1 CLS + 49 patches
        pool = AttentionPoolPrr(dim=64, num_heads=4).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_prr_avg_pool(self):
        from timm.layers import AttentionPoolPrr
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = AttentionPoolPrr(dim=64, num_heads=4, pool_type='avg').to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_attention_pool_prr_parameter_free(self):
        from timm.layers import AttentionPoolPrr
        pool = AttentionPoolPrr(dim=64, num_heads=4)
        num_params = sum(p.numel() for p in pool.parameters())
        assert num_params == 0, f"Expected 0 parameters, got {num_params}"

    def test_attention_pool_prr_with_norms(self):
        from timm.layers import AttentionPoolPrr
        pool = AttentionPoolPrr(
            dim=64,
            num_heads=4,
            pre_norm=True,
            post_norm=True,
        ).to(torch_device)
        # Should have parameters from the two LayerNorms
        num_params = sum(p.numel() for p in pool.parameters())
        assert num_params > 0
        x = torch.randn(2, 49, 64, device=torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    @pytest.mark.parametrize('out_features,embed_dim,expected_out', [
        (None, None, 64),      # default: out_features = in_features
        (None, 128, 64),       # default with different embed_dim
        (32, None, 32),        # explicit out_features
        (32, 128, 32),         # explicit out_features with different embed_dim
        (0, None, 64),         # disabled projection, out = embed_dim = in_features
        (0, 128, 128),         # disabled projection, out = embed_dim
    ])
    def test_attention_pool_latent_out_features(self, out_features, embed_dim, expected_out):
        from timm.layers import AttentionPoolLatent
        kwargs = {'in_features': 64, 'num_heads': 4}
        if out_features is not None:
            kwargs['out_features'] = out_features
        if embed_dim is not None:
            kwargs['embed_dim'] = embed_dim
        pool = AttentionPoolLatent(**kwargs).to(torch_device)
        assert pool.out_features == expected_out
        if out_features == 0:
            assert isinstance(pool.proj, nn.Identity)
            assert pool.mlp is None
        else:
            assert isinstance(pool.proj, nn.Linear)
            assert pool.mlp is not None
        in_dim = embed_dim or 64
        x = torch.randn(2, 49, in_dim, device=torch_device)
        out = pool(x)
        assert out.shape == (2, expected_out)


# LSE Pool Tests

class TestLsePool:
    """Test LogSumExp pooling layers."""

    def test_lse_plus_2d_basic(self):
        from timm.layers import LsePlus2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = LsePlus2d().to(torch_device)
        out = pool(x)
        # Default is flatten=True
        assert out.shape == (2, 64)

    def test_lse_plus_2d_no_flatten(self):
        from timm.layers import LsePlus2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = LsePlus2d(flatten=False).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64, 1, 1)

    def test_lse_plus_1d_basic(self):
        from timm.layers import LsePlus1d
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = LsePlus1d().to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_lse_high_r_approximates_max(self):
        from timm.layers import LsePlus2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = LsePlus2d(r=100.0, r_learnable=False).to(torch_device)
        out = pool(x)
        out_max = x.amax(dim=(2, 3))
        assert torch.allclose(out, out_max, atol=0.1)

    def test_lse_low_r_approximates_avg(self):
        from timm.layers import LsePlus2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = LsePlus2d(r=0.01, r_learnable=False).to(torch_device)
        out = pool(x)
        out_avg = x.mean(dim=(2, 3))
        assert torch.allclose(out, out_avg, atol=0.1)

    def test_lse_learnable_r_gradient(self):
        from timm.layers import LsePlus2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = LsePlus2d(r=10.0, r_learnable=True).to(torch_device)
        out = pool(x).sum()
        out.backward()
        assert pool.r.grad is not None
        assert pool.r.grad.abs() > 0


# SimPool Tests

class TestSimPool:
    """Test SimPool attention-based pooling layers."""

    def test_simpool_2d_basic(self):
        from timm.layers import SimPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = SimPool2d(dim=64).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_simpool_1d_basic(self):
        from timm.layers import SimPool1d
        x = torch.randn(2, 49, 64, device=torch_device)
        pool = SimPool1d(dim=64).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_simpool_multi_head(self):
        from timm.layers import SimPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        for num_heads in [1, 2, 4, 8]:
            pool = SimPool2d(dim=64, num_heads=num_heads).to(torch_device)
            out = pool(x)
            assert out.shape == (2, 64)

    def test_simpool_with_gamma(self):
        from timm.layers import SimPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = SimPool2d(dim=64, gamma=2.0).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)
        assert not torch.isnan(out).any()

    def test_simpool_qk_norm(self):
        from timm.layers import SimPool2d
        x = torch.randn(2, 64, 7, 7, device=torch_device)
        pool = SimPool2d(dim=64, qk_norm=True).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64)


# Common Tests (Gradient, JIT, dtype)

class TestPoolingCommon:
    """Common tests across all pooling layers."""

    @pytest.mark.parametrize('pool_cls,kwargs,input_shape', [
        ('LsePlus2d', {}, (2, 64, 7, 7)),
        ('LsePlus1d', {}, (2, 49, 64)),
        ('SimPool2d', {'dim': 64}, (2, 64, 7, 7)),
        ('SimPool1d', {'dim': 64}, (2, 49, 64)),
        ('SelectAdaptivePool2d', {'pool_type': 'avg', 'flatten': True}, (2, 64, 7, 7)),
        ('AttentionPoolLatent', {'in_features': 64, 'num_heads': 4}, (2, 49, 64)),
        ('AttentionPoolPrr', {'dim': 64, 'num_heads': 4}, (2, 49, 64)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_gradient_flow(self, pool_cls, kwargs, input_shape):
        import timm.layers as layers
        x = torch.randn(*input_shape, device=torch_device, requires_grad=True)
        pool = getattr(layers, pool_cls)(**kwargs).to(torch_device)
        out = pool(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    @pytest.mark.parametrize('pool_cls,kwargs,input_shape', [
        ('LsePlus2d', {}, (2, 64, 7, 7)),
        ('LsePlus1d', {}, (2, 49, 64)),
        ('SimPool2d', {'dim': 64}, (2, 64, 7, 7)),
        ('SimPool1d', {'dim': 64}, (2, 49, 64)),
        ('AttentionPoolPrr', {'dim': 64, 'num_heads': 4}, (2, 49, 64)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
    ])
    @pytest.mark.skipif(not hasattr(torch.jit, 'script'), reason='TorchScript is unavailable')
    def test_torchscript(self, pool_cls, kwargs, input_shape):
        import timm.layers as layers
        x = torch.randn(*input_shape, device=torch_device)
        pool = getattr(layers, pool_cls)(**kwargs).to(torch_device)
        pool.eval()
        scripted = torch.jit.script(pool)
        out_orig = pool(x)
        out_script = scripted(x)
        assert torch.allclose(out_orig, out_script, atol=1e-5)

    @pytest.mark.parametrize('pool_cls,kwargs,input_shape', [
        ('LsePlus2d', {}, (2, 64, 7, 7)),
        ('LsePlus1d', {}, (2, 49, 64)),
        ('SimPool2d', {'dim': 64}, (2, 64, 7, 7)),
        ('SimPool1d', {'dim': 64}, (2, 49, 64)),
        ('AttentionPoolPrr', {'dim': 64, 'num_heads': 4}, (2, 49, 64)),
        ('AttentionPool2d', {'in_features': 64, 'feat_size': 7}, (2, 64, 7, 7)),
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_eval_deterministic(self, pool_cls, kwargs, input_shape):
        import timm.layers as layers
        x = torch.randn(*input_shape, device=torch_device)
        pool = getattr(layers, pool_cls)(**kwargs).to(torch_device)
        pool.eval()
        with torch.no_grad():
            out1 = pool(x)
            out2 = pool(x)
        assert torch.allclose(out1, out2)

    @pytest.mark.parametrize('pool_cls,kwargs,input_shape', [
        ('LsePlus2d', {}, (2, 64, 7, 7)),
        ('SimPool2d', {'dim': 64}, (2, 64, 7, 7)),
        ('RotAttentionPool2d', {'in_features': 64, 'ref_feat_size': 7}, (2, 64, 7, 7)),
    ])
    def test_different_spatial_sizes(self, pool_cls, kwargs, input_shape):
        import timm.layers as layers
        B, C, _, _ = input_shape
        pool = getattr(layers, pool_cls)(**kwargs).to(torch_device)
        for H, W in [(7, 7), (14, 14), (1, 1), (3, 5)]:
            x = torch.randn(B, C, H, W, device=torch_device)
            out = pool(x)
            assert out.shape[0] == B
            assert out.shape[-1] == C


# BlurPool Tests

class TestBlurPool:
    """Test BlurPool anti-aliasing layer."""

    def test_blur_pool_2d_basic(self):
        from timm.layers import BlurPool2d
        x = torch.randn(2, 64, 14, 14, device=torch_device)
        pool = BlurPool2d(channels=64).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64, 7, 7)

    def test_blur_pool_2d_stride(self):
        from timm.layers import BlurPool2d
        x = torch.randn(2, 64, 28, 28, device=torch_device)
        pool = BlurPool2d(channels=64, stride=4).to(torch_device)
        out = pool(x)
        assert out.shape == (2, 64, 8, 8)


# Pool1d Tests

class TestPool1d:
    """Test 1D pooling utilities."""

    def test_global_pool_nlc(self):
        from timm.layers import global_pool_nlc
        x = torch.randn(2, 49, 64, device=torch_device)

        # By default, avg/max excludes first token (num_prefix_tokens=1)
        out_avg = global_pool_nlc(x, pool_type='avg')
        assert out_avg.shape == (2, 64)
        assert torch.allclose(out_avg, x[:, 1:].mean(dim=1))

        out_max = global_pool_nlc(x, pool_type='max')
        assert out_max.shape == (2, 64)
        assert torch.allclose(out_max, x[:, 1:].amax(dim=1))

        out_first = global_pool_nlc(x, pool_type='token')
        assert out_first.shape == (2, 64)
        assert torch.allclose(out_first, x[:, 0])

        # Test with reduce_include_prefix=True
        out_avg_all = global_pool_nlc(x, pool_type='avg', reduce_include_prefix=True)
        assert torch.allclose(out_avg_all, x.mean(dim=1))
