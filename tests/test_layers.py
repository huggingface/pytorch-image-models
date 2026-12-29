import pytest
import torch
import torch.nn as nn

import timm.layers.fast_norm as fast_norm
from timm.layers import (
    Attention2d,
    AttentionPool2d,
    BatchNormAct2d,
    ClassifierHead,
    ClNormMlpClassifierHead,
    HybridEmbed,
    MultiQueryAttentionV2,
    NormMlpClassifierHead,
    PatchEmbed,
    PatchEmbedInterpolator,
    RotAttentionPool2d,
    convert_splitbn_model,
    create_act_layer,
    get_act_fn,
    get_act_layer,
    get_device_dtype,
    resample_abs_pos_embed,
    resample_patch_embed,
    set_layer_config,
)

import importlib
import os

torch_backend = os.environ.get('TORCH_BACKEND')
if torch_backend is not None:
    importlib.import_module(torch_backend)
torch_device = os.environ.get('TORCH_DEVICE', 'cpu')


def test_get_device_dtype_prefers_explicit_values():
    module = nn.Linear(2, 2).to(dtype=torch.float64)

    dd = get_device_dtype(module, dtype=torch.float16)

    assert dd == {'device': module.weight.device, 'dtype': torch.float16}


@pytest.mark.parametrize('hybrid', [False, True])
def test_patch_embed_resize_preserves_parameter_flags(hybrid):
    if hybrid:
        module = HybridEmbed(nn.Conv2d(3, 8, 3, stride=2, padding=1), img_size=32, patch_size=4, embed_dim=16)
    else:
        module = PatchEmbed(img_size=32, patch_size=4, embed_dim=16)
    module.eval()
    module.proj.weight.requires_grad_(False)
    module.set_input_size(patch_size=2)
    assert not module.proj.training
    assert not module.proj.weight.requires_grad
    assert module.proj.bias.requires_grad
    module(torch.randn(1, 3, 32, 32)).square().sum().backward()
    assert module.proj.weight.grad is None
    assert module.proj.bias.grad is not None


def test_hybrid_embed_resize_preserves_backbone_modes():
    backbone = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8))
    module = HybridEmbed(backbone, img_size=32, patch_size=2, embed_dim=16).train()
    backbone[1].eval()
    calls = []
    handle = backbone.register_forward_hook(lambda *_: calls.append(1))
    try:
        # Scalar sizes matching the current tuples should also be no-ops.
        module.set_input_size(img_size=32, patch_size=2)
        module.set_input_size(img_size=(32, 32), patch_size=(2, 2))
        assert not calls
        module.set_input_size(img_size=(64, 64))
        assert len(calls) == 1
        assert backbone.training and backbone[0].training
        assert not backbone[1].training
        assert backbone[1].num_batches_tracked.item() == 0
        assert module.img_size == (64, 64)
        assert module.feature_size == (32, 32)
        assert module.grid_size == (16, 16)
    finally:
        handle.remove()


def test_fast_rms_norm2d_returns_apex_result(monkeypatch):
    x = torch.tensor([[[[1.0]], [[2.0]], [[4.0]]]])
    weight = torch.tensor([0.5, 1.5, 3.0])
    normalized_shape = [3]
    eps = 1e-5
    expected = torch.tensor([[[[10.0]], [[20.0]], [[30.0]]]])

    monkeypatch.setattr(fast_norm, 'has_apex_rmsnorm', True)
    monkeypatch.setattr(
        fast_norm,
        'fused_rms_norm_affine',
        lambda x, weight, normalized_shape, eps: expected.permute(0, 2, 3, 1),
        raising=False,
    )

    actual = fast_norm.fast_rms_norm2d(x, normalized_shape, weight, eps)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    'head_cls,head_kwargs,input_shape,pool_type',
    [
        (ClassifierHead, {}, (2, 4, 3, 3), 'avgmax'),
        (NormMlpClassifierHead, {'hidden_size': 3}, (2, 4, 3, 3), ''),
        (ClNormMlpClassifierHead, {'hidden_size': 3}, (2, 3, 3, 4), 'avgmax'),
    ],
)
def test_classifier_head_reset_preserves_dtype(head_cls, head_kwargs, input_shape, pool_type):
    head = head_cls(4, 3, **head_kwargs).to(dtype=torch.float64)
    head.reset(2, pool_type)

    parent = nn.Module()
    parent.register_parameter('anchor', nn.Parameter(torch.ones(1, dtype=torch.float64)))
    parent.add_module('head', head)
    parent.eval()

    parent.head.reset(0, pool_type, **get_device_dtype(parent))
    parent.head.reset(2, pool_type, **get_device_dtype(parent))

    assert all(parameter.dtype == torch.float64 for parameter in parent.head.parameters())
    assert all(not module.training for module in parent.head.modules())
    assert parent.head(torch.randn(input_shape, dtype=torch.float64)).dtype == torch.float64


@pytest.mark.parametrize(
    'head_cls,head_kwargs',
    [
        (AttentionPool2d, {'feat_size': 3}),
        (RotAttentionPool2d, {'ref_feat_size': 3}),
    ],
)
def test_attention_pool_head_reset_uses_parent_dtype(head_cls, head_kwargs):
    parent = nn.Module()
    parent.register_parameter('anchor', nn.Parameter(torch.ones(1, dtype=torch.float64)))
    parent.add_module('head', head_cls(4, out_features=3, head_dim=2, **head_kwargs))
    parent.eval()

    parent.head.reset(0, **get_device_dtype(parent))
    parent.head.reset(2, **get_device_dtype(parent))

    assert parent.head.proj.weight.dtype == torch.float64
    assert all(not module.training for module in parent.head.modules())


def test_resample_abs_pos_embed_same_token_count_different_grid():
    old_size = (2, 8)
    new_size = (4, 4)
    prefix = torch.tensor([[[-1.0]]])
    spatial = torch.arange(16.0).reshape(1, -1, 1)
    pos_embed = torch.cat((prefix, spatial), dim=1)

    actual = resample_abs_pos_embed(
        pos_embed,
        new_size=new_size,
        old_size=old_size,
        num_prefix_tokens=1,
    )
    expected_spatial = torch.nn.functional.interpolate(
        spatial.reshape(1, *old_size, 1).permute(0, 3, 1, 2),
        size=new_size,
        mode='bicubic',
        antialias=True,
    ).permute(0, 2, 3, 1).reshape(1, -1, 1)
    expected = torch.cat((prefix, expected_spatial), dim=1)

    torch.testing.assert_close(actual, expected)


def test_patch_embed_interpolator_reuses_nonpersistent_cache(monkeypatch):
    interpolator = PatchEmbedInterpolator((4, 4), in_chans=3, embed_dim=8)
    linear_weight = torch.randn(8, 4 * 4 * 3, requires_grad=True)
    conv_weight = torch.randn(8, 3, 4, 4)
    expected_conv_weight = resample_patch_embed(conv_weight, [2, 2])

    original_pinv = torch.linalg.pinv
    pinv_calls = 0

    def counted_pinv(*args, **kwargs):
        nonlocal pinv_calls
        pinv_calls += 1
        return original_pinv(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, 'pinv', counted_pinv)
    first = interpolator.resample_linear_weight(linear_weight, (2, 2))
    second = interpolator.resample_linear_weight(linear_weight, (2, 2))
    actual_conv_weight = interpolator.resample_conv_weight(conv_weight, (2, 2))

    assert pinv_calls == 1
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(actual_conv_weight, expected_conv_weight)
    first.sum().backward()
    assert linear_weight.grad is not None
    assert any(key[0] == (2, 2) for key in interpolator.resampler._pinv_cache_map)
    assert not any(name.endswith('pinv_2x2') for name, _ in interpolator.named_buffers())
    assert not any('pinv_' in name for name in interpolator.state_dict())
    interpolator.to(dtype=torch.float16)
    assert not interpolator.resampler._pinv_cache_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA autocast')
def test_patch_embed_interpolator_cache_survives_autocast(monkeypatch):
    device = torch.device('cuda')
    interpolator = PatchEmbedInterpolator(
        (4, 4),
        in_chans=3,
        embed_dim=8,
        device=device,
    ).to(device)
    weight = torch.randn(8, 4 * 4 * 3, device=device)

    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        first = interpolator.resample_linear_weight(weight, (2, 2))

    cache_key = ((2, 2), weight.device, torch.float32)
    cached_matrix = interpolator.resampler._pinv_cache_map[cache_key]
    assert cached_matrix.dtype == torch.float32

    def unexpected_pinv(*args, **kwargs):
        raise AssertionError('cache hit recomputed the pseudoinverse')

    monkeypatch.setattr(torch.linalg, 'pinv', unexpected_pinv)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        second = interpolator.resample_linear_weight(weight, (2, 2))

    torch.testing.assert_close(first, second)


@pytest.mark.skipif(not hasattr(torch, 'compile'), reason='requires torch.compile')
def test_patch_embed_interpolator_prewarm_supports_fullgraph_compile():
    class InterpolatingProjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.interpolator = PatchEmbedInterpolator((4, 4), in_chans=3, embed_dim=8)
            self.weight = nn.Parameter(torch.randn(8, 4 * 4 * 3))
            self.interpolator.prewarm([(2, 2)])

        def forward(self, x):
            return self.interpolator(
                x,
                self.weight,
                patch_size=(2, 2),
                is_linear=True,
            )

    module = InterpolatingProjection().eval()
    patches = torch.randn(1, 3, 2, 2, 3)

    with torch.inference_mode():
        expected = module(patches)
        actual = torch.compile(module, backend='eager', fullgraph=True)(patches)

    torch.testing.assert_close(actual, expected)


def test_patch_embed_interpolator_cache_keeps_per_device_entries_for_replicas(monkeypatch):
    interpolator = PatchEmbedInterpolator((4, 4), in_chans=3, embed_dim=8)
    resampler = interpolator.resampler
    replica = resampler._replicate_for_data_parallel()
    assert replica._pinv_cache_map is resampler._pinv_cache_map

    class FakeMatrix:
        def __init__(self, device, dtype):
            self.device = device
            self.dtype = dtype

    def fake_compute_resize_matrix(old_size, new_size, interpolation, antialias, device, dtype):
        return FakeMatrix(device, dtype)

    pinv_calls = 0

    def fake_pinv(matrix):
        nonlocal pinv_calls
        pinv_calls += 1
        return matrix

    monkeypatch.setattr('timm.layers.patch_embed._compute_resize_matrix', fake_compute_resize_matrix)
    monkeypatch.setattr(torch.linalg, 'pinv', fake_pinv)

    new_size = (2, 2)
    device_0 = torch.device('cuda:0')
    device_1 = torch.device('cuda:1')
    matrix_0 = resampler._get_or_create_pinv_matrix(new_size, device_0)
    matrix_1 = replica._get_or_create_pinv_matrix(new_size, device_1)

    assert pinv_calls == 2
    assert len(resampler._pinv_cache_map) == 2
    assert resampler._get_or_create_pinv_matrix(new_size, device_0) is matrix_0
    assert replica._get_or_create_pinv_matrix(new_size, device_1) is matrix_1
    assert pinv_calls == 2


def test_patch_embed_interpolator_prewarm_normalizes_device_alias(monkeypatch):
    interpolator = PatchEmbedInterpolator((4, 4), in_chans=3, embed_dim=8)
    interpolator.prewarm([(2, 2)], device='cpu:0')

    def unexpected_pinv(*args, **kwargs):
        raise AssertionError('normalized prewarm cache entry was not reused')

    monkeypatch.setattr(torch.linalg, 'pinv', unexpected_pinv)
    weight = torch.randn(8, 4 * 4 * 3)
    interpolator.resample_linear_weight(weight, (2, 2))


def test_patch_embed_interpolator_apply_accepts_recurse():
    # `_apply` is overridden to drop the cache, it must keep nn.Module's (fn, recurse) signature
    # so `to_empty()` and other direct `_apply` callers work on the resampler submodule.
    interpolator = PatchEmbedInterpolator((4, 4), in_chans=3, embed_dim=8)
    interpolator.prewarm([(2, 2)])
    assert any(key[0] == (2, 2) for key in interpolator.resampler._pinv_cache_map)

    interpolator.resampler.to_empty(device='cpu')
    assert not interpolator.resampler._pinv_cache_map


class MLP(nn.Module):
    def __init__(self, act_layer="relu", inplace=True):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1000, 100)
        self.act = create_act_layer(act_layer, inplace=inplace)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def _run_act_layer_grad(act_type, inplace=True):
    x = torch.rand(10, 1000) * 10
    m = MLP(act_layer=act_type, inplace=inplace)

    def _run(x, act_layer=''):
        if act_layer:
            # replace act layer if set
            m.act = create_act_layer(act_layer, inplace=inplace)
        out = m(x)
        l = (out - 0).pow(2).sum()
        return l

    x = x.to(device=torch_device)
    m.to(device=torch_device)

    out_me = _run(x)

    with set_layer_config(scriptable=True):
        out_jit = _run(x, act_type)

    assert torch.isclose(out_jit, out_me)

    with set_layer_config(no_jit=True):
        out_basic = _run(x, act_type)

    assert torch.isclose(out_basic, out_jit)


def test_swish_grad():
    for _ in range(100):
        _run_act_layer_grad('swish')


def test_mish_grad():
    for _ in range(100):
        _run_act_layer_grad('mish')


def test_hard_sigmoid_grad():
    for _ in range(100):
        _run_act_layer_grad('hard_sigmoid', inplace=None)


def test_hard_swish_grad():
    for _ in range(100):
        _run_act_layer_grad('hard_swish')


def test_hard_mish_grad():
    for _ in range(100):
        _run_act_layer_grad('hard_mish')

def test_get_act_layer_empty_string():
    # Empty string should return None
    assert get_act_layer('') is None


def test_create_act_layer_inplace_error():
    class NoInplaceAct(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x):
            return x
    
    # Should recover when inplace arg causes TypeError
    layer = create_act_layer(NoInplaceAct, inplace=True)
    assert isinstance(layer, NoInplaceAct)


def test_create_act_layer_edge_cases():
    # Test None input
    assert create_act_layer(None) is None
    
    # Test TypeError handling for inplace
    class CustomAct(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
        def forward(self, x):
            return x
            
    result = create_act_layer(CustomAct, inplace=True)
    assert isinstance(result, CustomAct)


def test_get_act_fn_callable():
    def custom_act(x): 
        return x
    assert get_act_fn(custom_act) is custom_act


def test_get_act_fn_none():
    assert get_act_fn(None) is None
    assert get_act_fn('') is None


@pytest.mark.parametrize("dim", [128])
@pytest.mark.parametrize("dim_out", [128, 256])
@pytest.mark.parametrize("use_m", [True, False])
def test_mqa_v2(dim, dim_out, use_m):
    mqa = MultiQueryAttentionV2(dim, dim_out)
    
    x = torch.randn(1, dim, 32, 48)
    if use_m:
        m = torch.randn(1, dim, 16, 24)
    else:
        m = None
        
    y = mqa(x, m=m)
    
    assert (y.shape) == (1, dim_out, 32, 48)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("expand_first", [True, False])
@pytest.mark.parametrize("head_first", [True, False])
@pytest.mark.parametrize("attn_mask", [True, False])
def test_attn2d(bias, expand_first, head_first, attn_mask):
    x = torch.randn(1, 128, 32, 48)
    attn = Attention2d(
        128, 128, num_heads=4, bias=bias, expand_first=expand_first, head_first=head_first
    )
    
    if attn_mask:
        mask = torch.randint(0, 1, size=(32 * 48, 32 * 48), dtype=torch.float32)
    else:
        mask = None
    
    o1 = attn(x, mask)
    attn.fused_attn = False
    o2 = attn(x, mask)
    
    assert torch.allclose(o1, o2, atol=1e-5), f"{torch.abs(o1 - o2).max()}"


@pytest.mark.parametrize('pool_type', ['', 'avg'])
@pytest.mark.parametrize('weight_grad,bias_grad', [(False, False), (False, True), (True, False), (True, True)])
def test_norm_mlp_pool_reset_preserves_projection_gradients(pool_type, weight_grad, bias_grad):
    old_pool = 'avg' if not pool_type else ''
    head = NormMlpClassifierHead(4, 2, hidden_size=3, pool_type=old_pool).eval()
    old_fc = head.pre_logits.fc
    old_fc.weight.requires_grad_(weight_grad)
    old_fc.bias.requires_grad_(bias_grad)

    head.reset(0, pool_type)

    assert head.pre_logits.fc.weight.requires_grad == weight_grad
    assert head.pre_logits.fc.bias.requires_grad == bias_grad
    assert not head.pre_logits.fc.training
    torch.testing.assert_close(head.pre_logits.fc.weight.reshape(old_fc.weight.shape), old_fc.weight)
    torch.testing.assert_close(head.pre_logits.fc.bias, old_fc.bias)
    x = torch.randn(2, 4, 3, 3, requires_grad=True)
    head(x).square().sum().backward()
    assert x.grad is not None
    assert (head.pre_logits.fc.weight.grad is not None) == weight_grad
    assert (head.pre_logits.fc.bias.grad is not None) == bias_grad


def test_convnext_frozen_teacher_stays_frozen_without_pool():
    from timm.models.convnext import ConvNeXt

    # Small ConvNeXt with the same MLP head path as convnext_large_mlp.
    teacher = ConvNeXt(depths=(1, 1, 1, 1), dims=(8, 16, 24, 32), head_hidden_size=32).eval()
    teacher.requires_grad_(False)
    teacher.reset_classifier(0, '')

    assert not any(p.requires_grad for p in teacher.parameters())
    output = teacher(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 32, 1, 1)
    assert not output.requires_grad
    assert torch.isfinite(output).all()


class _HalfDrop(nn.Module):
    # deterministic non-identity stand-in for a drop layer
    def forward(self, x):
        return x * 0.5


def test_convert_splitbn_norm_act():
    # BatchNormAct2d act and drop must still be applied after conversion to SplitBatchNorm2d
    model = nn.Sequential(nn.Conv2d(3, 8, 3), BatchNormAct2d(8, act_layer=nn.ReLU, drop_layer=_HalfDrop)).eval()
    x = torch.randn(4, 3, 8, 8)
    with torch.no_grad():
        ref = model(x)
    keys = set(model.state_dict().keys())
    model = convert_splitbn_model(model, num_splits=2).eval()
    with torch.no_grad():
        out = model(x)
    torch.testing.assert_close(out, ref)
    assert keys <= set(model.state_dict().keys())
    assert model.train()(x).min() >= 0


def test_attention_flex_parity():
    from timm.layers import Attention, AttentionFlex, AttentionRope, set_attn_backend
    from timm.models.eva import EvaAttention

    torch.manual_seed(0)
    x = torch.randn(2, 8, 64)

    # State dict & output parity with Attention, AttentionRope (GQA/MQA), and EvaAttention (fused/unfused)
    cases = [
        (Attention(64, num_heads=4, qkv_bias=True).eval(),
         AttentionFlex(64, num_heads=4, qkv_bias=True).eval()),
        (AttentionRope(64, num_heads=4, num_kv_heads=2, qkv_fused=False, qk_norm=True, norm_layer=nn.LayerNorm).eval(),
         AttentionFlex(64, num_heads=4, num_kv_heads=2, qkv_fused=False, qk_norm=True, norm_layer=nn.LayerNorm).eval()),
        (AttentionRope(64, num_heads=4, num_kv_heads=1, qkv_fused=False).eval(),
         AttentionFlex(64, num_heads=4, num_kv_heads=1, qkv_fused=False).eval()),
        (EvaAttention(64, num_heads=4, qkv_bias=True, qkv_fused=True, scale_norm=False).eval(),
         AttentionFlex(64, num_heads=4, qkv_bias=True, k_bias=False, qkv_fused=True).eval()),
        (EvaAttention(64, num_heads=4, qkv_bias=True, qkv_fused=False, scale_norm=False).eval(),
         AttentionFlex(64, num_heads=4, qkv_bias=True, k_bias=False, qkv_fused=False).eval()),
    ]
    for ref, flex in cases:
        flex.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            y_ref = ref(x)
            y_sdpa = flex(x)
            set_attn_backend(flex, 'eager')
            y_eager = flex(x)
        torch.testing.assert_close(y_sdpa, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_eager, y_ref, atol=1e-5, rtol=1e-5)

    # Fused GQA / MQA + EVA k_bias=False parity (and eager vs sdpa when PyTorch >= 2.0)
    for num_kv in (2, 1):
        m = AttentionFlex(64, num_heads=4, num_kv_heads=num_kv, qkv_fused=True, k_bias=False).eval()
        with torch.no_grad():
            y_default = m(x)
            m.attn_backend = 'eager'
            y_eager = m(x)
        torch.testing.assert_close(y_default, y_eager, atol=1e-5, rtol=1e-5)


def test_attention_flex_fx():
    from timm.layers import AttentionFlex
    from timm.layers.attention_flex import has_sdpa
    from timm.models._features_fx import get_graph_node_names

    x = torch.randn(2, 8, 64)
    rope = torch.randn(2, 1, 7, 32)
    mask = torch.zeros(2, 1, 8, 8)
    fx_backends = ('eager', 'sdpa') if has_sdpa else ('eager',)
    for backend in fx_backends:
        m = AttentionFlex(64, num_heads=4, num_kv_heads=2, qkv_fused=False, attn_backend=backend).eval()
        gm_no_rope = torch.fx.symbolic_trace(m, concrete_args={'rope': None})
        gm_rope = torch.fx.symbolic_trace(m)
        if backend == 'sdpa':
            assert any(n.target is nn.functional.scaled_dot_product_attention for n in gm_no_rope.graph.nodes)
        with torch.no_grad():
            torch.testing.assert_close(gm_no_rope(x, attn_mask=mask), m(x, attn_mask=mask))
            torch.testing.assert_close(gm_rope(x, rope=rope, attn_mask=mask), m(x, rope=rope, attn_mask=mask))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = AttentionFlex(64, num_heads=4, attn_backend='eager')

        def forward(self, t):
            return self.attn(t)

    _, ev_nodes = get_graph_node_names(_Wrap())
    assert 'attn.softmax' in ev_nodes and 'attn.attn_drop' in ev_nodes


def test_attention_flex_factory_and_validation():
    from functools import partial
    from timm.layers import AttentionFlex, create_self_attn, dispatch_attention, get_self_attn
    from timm.layers.attention_flex import has_flex, has_varlen

    legacy = create_self_attn(dim=64, num_heads=4, attn_layer='legacy', attn_backend='eager')
    assert not legacy.fused_attn
    q = torch.randn(1, 4, 8, 16)
    with pytest.raises(ValueError, match='fused attention backend'):
        dispatch_attention('eager', q, q, q)
    with pytest.raises(ValueError, match='eva2'):
        get_self_attn('eva2', use_flex=True)
    m_drop = AttentionFlex(64, num_heads=4, attn_drop=0.1)
    with pytest.raises(ValueError):
        m_drop.attn_backend = 'unknown'
    for backend, available in [('varlen', has_varlen), ('flex', has_flex)]:
        if not available:
            continue
        with pytest.raises(ValueError, match='attn_drop'):
            m_drop.attn_backend = backend
        with pytest.raises(ValueError, match='AttentionFlex'):
            get_self_attn('standard', attn_backend=backend, use_flex=False)

    # Explicit AttentionFlex class and partial(AttentionFlex, ...) preserve EVA k_bias=False and attn_backend
    eva_cls_attn = get_self_attn('eva', attn_layer=AttentionFlex)(64, num_heads=4, qkv_bias=True)
    assert eva_cls_attn.q_bias is not None and eva_cls_attn.k_bias is not None
    eva_partial = get_self_attn(
        'eva', attn_layer=partial(AttentionFlex, qkv_bias_separate=True), attn_backend='eager')
    eva_partial_attn = eva_partial(64, num_heads=4, qkv_bias=True)
    assert eva_partial_attn.q_bias is not None and eva_partial_attn.qkv_bias_separate
    assert eva_partial_attn.attn_backend == 'eager'


def test_attention_flex_mixed_backends():
    from timm.layers import Attention, AttentionFlex, apply_attn_backend, set_attn_backend
    from timm.layers.attention_flex import has_flex

    if not has_flex:
        pytest.skip('torch flex attention not available')
    model = nn.Sequential(AttentionFlex(64, attn_backend='eager'), Attention(64))
    # Blocks sharing a structured mask must all support it. Generic models can mix attention types.
    with pytest.raises(ValueError, match='AttentionFlex'):
        apply_attn_backend(model.modules(), 'flex')
    assert model[0].attn_backend == 'eager'
    set_attn_backend(model, 'flex')
    assert model[0].attn_backend == 'flex' and model[1].fused_attn


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_attention_flex_structured_mask_validation():
    from timm.layers import AttentionFlex, build_flex_padding_mask, build_varlen_meta
    from timm.layers.attention_flex import has_flex, has_varlen
    if not (has_flex and has_varlen):
        pytest.skip('requires flex and varlen attention')

    xc = torch.randn(2, 8, 64, device='cuda', dtype=torch.bfloat16)
    valid = torch.ones(2, 8, dtype=torch.bool, device='cuda')
    valid[1, 5:] = False
    meta = build_varlen_meta(valid)
    bmask = build_flex_padding_mask(valid, symmetric=True)
    mf = AttentionFlex(64, num_heads=4, attn_backend='flex').cuda().to(torch.bfloat16).eval()
    mv = AttentionFlex(64, num_heads=4, attn_backend='varlen').cuda().to(torch.bfloat16).eval()
    with torch.no_grad():
        with pytest.raises(TypeError, match='VarlenMeta'):
            mf(xc, attn_mask=meta)
        with pytest.raises(TypeError, match='BlockMask'):
            mv(xc, attn_mask=bmask)
        with pytest.raises(AssertionError, match='is_causal'):
            mf(xc, attn_mask=bmask, is_causal=True)
        mf.set_attn_backend('eager')
        with pytest.raises(TypeError, match='VarlenMeta'):
            mf(xc, attn_mask=meta)
        with pytest.raises(TypeError, match='BlockMask'):
            mf(xc, attn_mask=bmask, is_causal=True)


@pytest.mark.parametrize('symmetric', [False, True])
@pytest.mark.parametrize('num_prefix_tokens', [0, 1, 4])
def test_flex_padding_mask_semantics(symmetric, num_prefix_tokens):
    from timm.layers import build_flex_padding_mask
    from timm.layers.attention_flex import has_flex
    if not has_flex:
        pytest.skip('torch flex attention not available')

    # Non-block-aligned sequence length (196 patches) and multi-prefix negative-offset handling
    B, P = 2, 196
    N = P + num_prefix_tokens
    valid = torch.ones(B, P, dtype=torch.bool)
    valid[1, 150:] = False
    bm = build_flex_padding_mask(valid, num_prefix_tokens=num_prefix_tokens, symmetric=symmetric)

    idx = torch.arange(N)
    b = torch.arange(B)[:, None, None]
    h = torch.zeros(1, dtype=torch.long)
    out = bm.mask_mod(b, h, idx[None, :, None], idx[None, None, :]).expand(B, N, N)
    full_valid = (
        torch.cat([valid.new_ones(B, num_prefix_tokens), valid], dim=1) if num_prefix_tokens else valid
    )
    if symmetric:
        eye = torch.eye(N, dtype=torch.bool).unsqueeze(0)
        expected = (full_valid[:, :, None] & full_valid[:, None, :]) | eye
    else:
        expected = full_valid[:, None, :].expand(B, N, N)
    assert torch.equal(out, expected)


def test_varlen_meta_pack_unpack():
    from timm.layers import build_varlen_meta, pack_tokens, unpack_tokens

    valid = torch.tensor([[True, False, True], [True, False, False]])
    x = torch.arange(12).reshape(2, 3, 2)
    meta = build_varlen_meta(valid.int() * 2)
    assert meta.cu_seqlens.tolist() == [0, 2, 3]
    packed = pack_tokens(x, meta)
    torch.testing.assert_close(packed, x[valid].unsqueeze(0))
    torch.testing.assert_close(unpack_tokens(packed, meta), x.masked_fill(~valid.unsqueeze(-1), 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('backend,head_dim', [('varlen', 16), ('varlen', 76), ('flex', 16)])
def test_attention_flex_qk_norm_amp_bf16(backend, head_dim):
    from timm.layers import AttentionFlex, build_flex_padding_mask, build_varlen_meta, pack_tokens, unpack_tokens
    from timm.layers.attention_flex import has_flex, has_varlen

    if not (has_varlen if backend == 'varlen' else has_flex):
        pytest.skip(f'torch {backend} attention not available')

    torch.manual_seed(0)
    dim = 4 * head_dim
    x = torch.randn(2, 16, dim, device='cuda')
    valid = torch.ones(2, 16, dtype=torch.bool, device='cuda')
    valid[1, 11:] = False
    dense_mask = valid[:, None, None, :]

    # qk_norm=True with rope=None promotes q/k to fp32 under amp_bf16 while v stays bf16
    m = AttentionFlex(dim, num_heads=4, qk_norm=True, norm_layer=nn.LayerNorm, attn_backend='sdpa').cuda()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        y_ref = m(x, attn_mask=dense_mask)

    m.set_attn_backend(backend)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        if backend == 'varlen':
            meta = build_varlen_meta(valid)
            y = unpack_tokens(m(pack_tokens(x, meta), attn_mask=meta), meta)
        else:
            y = m(x, attn_mask=build_flex_padding_mask(valid, symmetric=False))
    y[valid].sum().backward()
    torch.testing.assert_close(y[valid].float(), y_ref[valid].float(), atol=5e-2, rtol=0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory check for compiled flex mask')
def test_flex_padding_mask_memory_and_many_shapes():
    from timm.layers import build_flex_padding_mask
    from timm.layers.attention_flex import has_flex
    if not has_flex:
        pytest.skip('torch flex attention not available')

    # Run >8 distinct (B, P) shapes alternating grad-enabled (train) and no_grad (eval) across
    # two prefix configs (0 and 4) including B=1 and P=4096 to verify the compiled builder does
    # not recompile per grad mode or fall back to eager (~2.6 GiB)
    shapes = [
        (1, 128), (16, 64), (16, 128), (16, 192), (16, 256),
        (16, 384), (16, 512), (16, 576), (16, 784), (16, 1024), (16, 4096),
    ]
    peaks = {}
    for npt in (0, 4):
        for i, (B, P) in enumerate(shapes):
            valid = torch.ones(B, P, dtype=torch.bool, device='cuda')
            valid[:, -3:] = False
            grad_ctx = torch.enable_grad() if (i % 2 == 0) else torch.no_grad()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            with grad_ctx:
                bm = build_flex_padding_mask(valid, num_prefix_tokens=npt, symmetric=True)
            torch.cuda.synchronize()
            peaks[(npt, B, P)] = (torch.cuda.max_memory_allocated() - before) / (1024 ** 2)
            del bm

    for npt in (0, 4):
        assert peaks[(npt, 16, 1024)] < 16.0, f"Unexpected peak memory at npt={npt}, (16, 1024): {peaks[(npt, 16, 1024)]:.2f} MiB"
        assert peaks[(npt, 16, 4096)] < 32.0, f"Unexpected peak memory at npt={npt}, (16, 4096): {peaks[(npt, 16, 4096)]:.2f} MiB"


def _padded_valid(num_valid, num_patches):
    return torch.arange(num_patches)[None] < torch.tensor(num_valid)[:, None]


@pytest.mark.parametrize('prob', [0.25, 0.5, 0.75, 0.9])
def test_sample_keep_indices_valid_first(prob):
    from timm.layers import sample_keep_indices, keep_indices_valid
    torch.manual_seed(0)
    N = 37
    num_valid = [37, 20, 9, 1, 0]
    valid = _padded_valid(num_valid, N)
    keep = sample_keep_indices(len(num_valid), N, prob, patch_valid=valid)
    assert keep.shape == (len(num_valid), max(1, int(N * (1 - prob))))
    kept_valid = keep_indices_valid(keep, valid)
    for b, v in enumerate(num_valid):
        assert len(set(keep[b].tolist())) == keep.shape[1]  # unique, safe to scatter back
        assert kept_valid[b].sum() == min(v, max(1, v * keep.shape[1] // N))
        # empty slots point at padding, not at dropped valid patches
        assert not valid[b].gather(0, keep[b][~kept_valid[b]]).any()

    # without validity, the original patch dropout sampling (and RNG use)
    torch.manual_seed(1)
    keep = sample_keep_indices(2, N, prob)
    torch.manual_seed(1)
    torch.testing.assert_close(keep, torch.argsort(torch.randn(2, N), dim=-1)[:, :max(1, int(N * (1 - prob)))])


def test_keep_indices_valid_and_scatter():
    from timm.layers import keep_indices_valid, scatter_patch_tokens, select_patch_tokens
    valid = _padded_valid([6, 4], 6)
    keep = torch.tensor([[5, 0, 2], [3, -1, 5]])  # -1 empty slot, index 5 of sample 1 is padding
    torch.testing.assert_close(
        keep_indices_valid(keep, valid), torch.tensor([[True, True, True], [True, False, False]]))
    torch.testing.assert_close(keep_indices_valid(keep), keep >= 0)

    x = torch.randn(2, 6, 4)
    fill = torch.full((1, 1, 4), -1.)
    kept = select_patch_tokens(x, keep.clamp(min=0))
    out = scatter_patch_tokens(kept, keep, 6, fill=fill, patch_valid=valid)
    for b, idx in enumerate(keep.tolist()):
        for i in range(6):
            expected = x[b, i] if i in idx and keep_indices_valid(keep, valid)[b, idx.index(i)] else fill[0, 0]
            torch.testing.assert_close(out[b, i], expected)

    # inverse of select for a full rectangular keep set
    perm = torch.rand(2, 6).argsort(dim=-1)
    torch.testing.assert_close(scatter_patch_tokens(select_patch_tokens(x, perm), perm, 6), x)


def test_apply_patch_mask_skips_padding():
    from timm.layers import apply_patch_mask
    x = torch.randn(2, 5, 3)
    mask_token = torch.ones(1, 1, 3)
    patch_mask = torch.ones(2, 5, dtype=torch.bool)
    valid = _padded_valid([5, 2], 5)
    assert apply_patch_mask(x, None, None) is x
    out = apply_patch_mask(x, patch_mask, mask_token, valid)
    torch.testing.assert_close(out[valid], mask_token[0].expand(int(valid.sum()), -1))
    torch.testing.assert_close(out[~valid], x[~valid])
    with pytest.raises(ValueError, match='mask_token'):
        apply_patch_mask(x, patch_mask, None)


def test_patch_dropout_with_indices_module():
    from timm.layers import PatchDropoutWithIndices
    m = PatchDropoutWithIndices(0.5, num_prefix_tokens=1).train()
    x = torch.randn(2, 1 + 10, 4)
    out, keep = m(x)
    assert out.shape == (2, 1 + 5, 4)
    torch.testing.assert_close(out[:, 0], x[:, 0])
    # Passing a padding mask must not change ordinary dropout sampling.
    valid = _padded_valid([10, 5], 10)
    torch.manual_seed(23)
    expected = m(x)
    torch.manual_seed(23)
    torch.testing.assert_close(m(x, patch_valid=valid), expected)
    # caller keep_indices override dropout, in train and eval, and w/o dropout
    for module in (m, m.eval(), PatchDropoutWithIndices(0.)):
        out, keep_out = module(x, keep_indices=keep)
        assert keep_out is keep
        torch.testing.assert_close(out[:, 1:], x[:, 1:].gather(1, keep[..., None].expand(-1, -1, 4)))
    # -1 empty slots need a validity mask (ragged keep sets), they fail loudly without one
    ragged = torch.tensor([[0, -1], [3, 4]])
    with pytest.raises(RuntimeError):
        m(x, keep_indices=ragged)
    out, _ = m(x, keep_indices=ragged, patch_valid=torch.ones(2, 10, dtype=torch.bool))
    assert out.shape == (2, 1 + 2, 4)
