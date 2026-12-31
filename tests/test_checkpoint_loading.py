import argparse
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from timm.models._helpers import clean_state_dict, load_state_dict, resume_checkpoint


_HAS_WEIGHTS_ONLY = 'weights_only' in inspect.signature(torch.load).parameters
_HAS_SAFE_GLOBALS = hasattr(torch.serialization, 'safe_globals')


class _CustomPayload:
    def __init__(self, value: int = 1):
        self.value = value


@pytest.mark.parametrize('prefix', ['', 'module.', '_orig_mod.', 'module._orig_mod.', '_orig_mod.module.'])
def test_clean_state_dict_wrapper_prefixes(prefix):
    state_dict = {'conv.weight': 0, 'fc.bias': 1}
    assert clean_state_dict({prefix + k: v for k, v in state_dict.items()}) == state_dict


def _create_tiny_naflexvit(pretrained: bool = False, **kwargs):
    import timm

    return timm.create_model(
        'naflexvit_base_patch16_siglip',
        pretrained=pretrained,
        patch_size=2,
        embed_dim=4,
        depth=1,
        num_heads=1,
        mlp_ratio=2.0,
        pos_embed_grid_size=(2, 2),
        num_classes=0,
        fix_init=False,
        **kwargs,
    )


def _write_tiny_naflex_big_vision_npz(checkpoint_path, conv_patch_embed: bool = False):
    rng = np.random.default_rng(123)
    width = 4
    depth = 1
    num_heads = 1
    head_dim = width // num_heads
    mlp_width = 8
    patch_dim = 2 * 2 * 3

    def rand(shape):
        return rng.standard_normal(shape).astype(np.float32)

    block_prefix = 'params/img/Transformer/encoderblock/'
    block_attn_prefix = block_prefix + 'MultiHeadDotProductAttention_0/'
    pool_prefix = 'params/img/MAPHead_0/'
    pool_attn_prefix = pool_prefix + 'MultiHeadDotProductAttention_0/'
    weights = {
        'params/img/embedding/kernel': rand((patch_dim, width)),
        'params/img/embedding/bias': rand((width,)),
        'params/img/pos_embedding': rand((2, 2, width)),
        'params/img/Transformer/encoder_norm/scale': rand((width,)),
        'params/img/Transformer/encoder_norm/bias': rand((width,)),
        block_prefix + 'LayerNorm_0/scale': rand((depth, width)),
        block_prefix + 'LayerNorm_0/bias': rand((depth, width)),
        block_prefix + 'LayerNorm_1/scale': rand((depth, width)),
        block_prefix + 'LayerNorm_1/bias': rand((depth, width)),
        block_prefix + 'MlpBlock_0/Dense_0/kernel': rand((depth, width, mlp_width)),
        block_prefix + 'MlpBlock_0/Dense_0/bias': rand((depth, mlp_width)),
        block_prefix + 'MlpBlock_0/Dense_1/kernel': rand((depth, mlp_width, width)),
        block_prefix + 'MlpBlock_0/Dense_1/bias': rand((depth, width)),
        pool_prefix + 'probe': rand((1, 1, width)),
        pool_prefix + 'LayerNorm_0/scale': rand((width,)),
        pool_prefix + 'LayerNorm_0/bias': rand((width,)),
        pool_prefix + 'MlpBlock_0/Dense_0/kernel': rand((width, mlp_width)),
        pool_prefix + 'MlpBlock_0/Dense_0/bias': rand((mlp_width,)),
        pool_prefix + 'MlpBlock_0/Dense_1/kernel': rand((mlp_width, width)),
        pool_prefix + 'MlpBlock_0/Dense_1/bias': rand((width,)),
    }
    for prefix, kernel_shape, bias_shape in (
        (block_attn_prefix, (depth, width, num_heads, head_dim), (depth, num_heads, head_dim)),
        (pool_attn_prefix, (width, num_heads, head_dim), (num_heads, head_dim)),
    ):
        for name in ('query', 'key', 'value'):
            weights[prefix + name + '/kernel'] = rand(kernel_shape)
            weights[prefix + name + '/bias'] = rand(bias_shape)
    weights[block_attn_prefix + 'out/kernel'] = rand((depth, num_heads, head_dim, width))
    weights[block_attn_prefix + 'out/bias'] = rand((depth, width))
    weights[pool_attn_prefix + 'out/kernel'] = rand((num_heads, head_dim, width))
    weights[pool_attn_prefix + 'out/bias'] = rand((width,))

    if conv_patch_embed:
        # Classic ViT Big Vision layout: HWIO convolution and flattened NLC positions.
        weights['params/img/embedding/kernel'] = weights['params/img/embedding/kernel'].reshape(2, 2, 3, width)
        weights['params/img/pos_embedding'] = weights['params/img/pos_embedding'].reshape(1, 4, width)

    np.savez(checkpoint_path, **weights)
    return weights


@pytest.mark.skipif(
    not (_HAS_WEIGHTS_ONLY and _HAS_SAFE_GLOBALS),
    reason='requires torch.load(weights_only=...) with safe_globals support',
)
def test_weights_only_allows_argparse_namespace(tmp_path):
    checkpoint_path = tmp_path / 'namespace_ckpt.pth'
    checkpoint = {
        'state_dict': {'layer.weight': torch.randn(2, 2)},
        'args': argparse.Namespace(model='test-model'),
    }
    torch.save(checkpoint, checkpoint_path)

    state_dict = load_state_dict(checkpoint_path)
    assert 'layer.weight' in state_dict


@pytest.mark.skipif(not _HAS_WEIGHTS_ONLY, reason='requires torch.load(weights_only=...) support')
def test_weights_only_blocks_non_allowlisted_globals(tmp_path):
    checkpoint_path = tmp_path / 'custom_ckpt.pth'
    checkpoint = {
        'state_dict': {'layer.weight': torch.randn(2, 2)},
        'args': _CustomPayload(3),
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(RuntimeError, match='No automatic unsafe pickle fallback is performed'):
        load_state_dict(checkpoint_path)


@pytest.mark.skipif(
    not (_HAS_WEIGHTS_ONLY and _HAS_SAFE_GLOBALS),
    reason='requires torch.load(weights_only=...) with safe_globals support',
)
def test_resume_checkpoint_default_weights_only_namespace(tmp_path):
    src_model = torch.nn.Linear(4, 2)
    src_optimizer = torch.optim.SGD(src_model.parameters(), lr=0.123, momentum=0.9)
    x = torch.randn(3, 4)
    src_optimizer.zero_grad()
    src_model(x).sum().backward()
    src_optimizer.step()

    checkpoint_path = tmp_path / 'resume_namespace_ckpt.pth'
    checkpoint = {
        'state_dict': src_model.state_dict(),
        'optimizer': src_optimizer.state_dict(),
        'epoch': 7,
        'version': 2,
        'args': argparse.Namespace(model='test-model'),
    }
    torch.save(checkpoint, checkpoint_path)

    dst_model = torch.nn.Linear(4, 2)
    dst_optimizer = torch.optim.SGD(dst_model.parameters(), lr=0.5, momentum=0.9)
    resume_epoch = resume_checkpoint(dst_model, checkpoint_path, optimizer=dst_optimizer, log_info=False)

    assert resume_epoch == 8
    assert torch.equal(dst_model.weight, src_model.weight)
    assert torch.equal(dst_model.bias, src_model.bias)
    assert dst_optimizer.param_groups[0]['lr'] == pytest.approx(0.123)
    assert len(dst_optimizer.state_dict()['state']) > 0


@pytest.mark.skipif(not _HAS_WEIGHTS_ONLY, reason='requires torch.load(weights_only=...) support')
def test_resume_checkpoint_blocks_non_allowlisted_globals(tmp_path):
    model = torch.nn.Linear(4, 2)
    checkpoint_path = tmp_path / 'resume_custom_ckpt.pth'
    checkpoint = {
        'state_dict': model.state_dict(),
        'args': _CustomPayload(11),
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(RuntimeError, match='No automatic unsafe pickle fallback is performed'):
        resume_checkpoint(model, checkpoint_path, log_info=False)


def test_resume_checkpoint_weights_only_false_allows_custom_globals(tmp_path):
    src_model = torch.nn.Linear(4, 2)
    checkpoint_path = tmp_path / 'resume_custom_ckpt_unsafe.pth'
    checkpoint = {
        'state_dict': src_model.state_dict(),
        'epoch': 3,
        'version': 2,
        'args': _CustomPayload(11),
    }
    torch.save(checkpoint, checkpoint_path)

    dst_model = torch.nn.Linear(4, 2)
    resume_epoch = resume_checkpoint(dst_model, checkpoint_path, log_info=False, weights_only=False)

    assert resume_epoch == 4
    assert torch.equal(dst_model.weight, src_model.weight)
    assert torch.equal(dst_model.bias, src_model.bias)


@pytest.mark.parametrize('conv_patch_embed', [False, True])
def test_naflexvit_load_pretrained_big_vision_npz(tmp_path, conv_patch_embed):
    checkpoint_path = tmp_path / 'naflex_siglip2.npz'
    weights = _write_tiny_naflex_big_vision_npz(checkpoint_path, conv_patch_embed=conv_patch_embed)
    model = _create_tiny_naflexvit()

    model.load_pretrained(str(checkpoint_path))

    block_prefix = 'params/img/Transformer/encoderblock/'
    block_attn_prefix = block_prefix + 'MultiHeadDotProductAttention_0/'
    pool_prefix = 'params/img/MAPHead_0/'
    pool_attn_prefix = pool_prefix + 'MultiHeadDotProductAttention_0/'
    expected_qkv_weight = torch.cat([
        torch.from_numpy(weights[block_attn_prefix + name + '/kernel'][0]).flatten(1).T
        for name in ('query', 'key', 'value')
    ])
    expected_pool_kv_weight = torch.cat([
        torch.from_numpy(weights[pool_attn_prefix + name + '/kernel']).flatten(1).T for name in ('key', 'value')
    ])

    patch_embed_weight = weights['params/img/embedding/kernel']
    if patch_embed_weight.ndim == 2:
        expected_patch_embed_weight = torch.from_numpy(patch_embed_weight.T)
    else:
        expected_patch_embed_weight = torch.from_numpy(patch_embed_weight).permute(3, 0, 1, 2).flatten(1)
    pos_embed = weights['params/img/pos_embedding']
    if pos_embed.shape[0] == 1:
        pos_embed = pos_embed.reshape(1, 2, 2, pos_embed.shape[-1])
    else:
        pos_embed = pos_embed[None]

    assert torch.equal(model.embeds.proj.weight, expected_patch_embed_weight)
    assert torch.equal(model.embeds.proj.bias, torch.from_numpy(weights['params/img/embedding/bias']))
    assert torch.equal(model.embeds.pos_embed, torch.from_numpy(pos_embed))
    assert torch.equal(model.blocks[0].attn.qkv.weight, expected_qkv_weight)
    assert torch.equal(
        model.blocks[0].mlp.fc2.weight,
        torch.from_numpy(weights[block_prefix + 'MlpBlock_0/Dense_1/kernel'][0].T),
    )
    assert torch.equal(model.norm.weight, torch.from_numpy(weights['params/img/Transformer/encoder_norm/scale']))
    assert torch.equal(model.attn_pool.latent, torch.from_numpy(weights[pool_prefix + 'probe']))
    assert torch.equal(model.attn_pool.kv.weight, expected_pool_kv_weight)
    assert torch.equal(
        model.attn_pool.mlp.fc2.weight,
        torch.from_numpy(weights[pool_prefix + 'MlpBlock_0/Dense_1/kernel'].T),
    )

    model.eval()
    with torch.inference_mode():
        output = model(torch.randn(2, 3, 4, 4))
    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize('checkpoint_type', ['pth', 'safetensors', 'unrelated_npz'])
def test_naflexvit_load_pretrained_rejects_unsupported_checkpoint(tmp_path, checkpoint_type):
    model = _create_tiny_naflexvit()
    if checkpoint_type == 'pth':
        checkpoint_path = tmp_path / 'native.pth'
        torch.save(model.state_dict(), checkpoint_path)
    elif checkpoint_type == 'safetensors':
        checkpoint_path = tmp_path / 'native.safetensors'
        checkpoint_path.write_bytes((2).to_bytes(8, byteorder='little') + b'{}')
    else:
        checkpoint_path = tmp_path / 'unrelated.npz'
        np.savez(checkpoint_path, unrelated=np.ones(1, dtype=np.float32))

    with pytest.raises(ValueError, match=r'JAX/Flax.*factory/checkpoint loader'):
        model.load_pretrained(str(checkpoint_path))


def test_naflexvit_load_pretrained_disallows_pickled_arrays(tmp_path):
    checkpoint_path = tmp_path / 'object_array.npz'
    np.savez(
        checkpoint_path,
        **{'params/img/embedding/kernel': np.array([{'unsafe': True}], dtype=object)},
    )
    model = _create_tiny_naflexvit()

    with pytest.raises(ValueError, match='allow_pickle=False'):
        model.load_pretrained(str(checkpoint_path))


def test_naflexvit_native_checkpoint_uses_factory_loader(tmp_path):
    src_model = _create_tiny_naflexvit()
    checkpoint_path = tmp_path / 'naflex_native.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = _create_tiny_naflexvit(
        pretrained=True,
        pretrained_cfg_overlay={'file': str(checkpoint_path)},
    )

    for key, value in src_model.state_dict().items():
        assert torch.equal(dst_model.state_dict()[key], value), key


@pytest.mark.parametrize('patchify_channels_last', [True, False])
def test_naflexvit_linear_patch_embed_adapts_in_chans(tmp_path, patchify_channels_last):
    src_model = _create_tiny_naflexvit(patchify_channels_last=patchify_channels_last)
    checkpoint_path = tmp_path / 'naflex_rgb.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = _create_tiny_naflexvit(
        pretrained=True,
        pretrained_cfg_overlay={'file': str(checkpoint_path)},
        in_chans=1,
        patchify_channels_last=patchify_channels_last,
    )
    w = src_model.embeds.proj.weight
    if patchify_channels_last:
        expected = w.reshape(w.shape[0], 2, 2, 3).sum(-1).reshape(w.shape[0], -1)
    else:
        expected = w.reshape(w.shape[0], 3, 2, 2).sum(1).reshape(w.shape[0], -1)
    torch.testing.assert_close(dst_model.embeds.proj.weight, expected)

    # grayscale input == RGB input w/ replicated channels
    gray = torch.randn(1, 1, 4, 4)
    torch.testing.assert_close(
        dst_model.eval()(gray),
        src_model.eval()(gray.expand(-1, 3, -1, -1)),
        rtol=1e-4,
        atol=1e-5,
    )


def test_naflexvit_disabled_attn_pool_loads_strict(tmp_path):
    src_model = _create_tiny_naflexvit()  # siglip config, 'map' attention pooling
    assert src_model.attn_pool is not None
    checkpoint_path = tmp_path / 'naflex_map.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = _create_tiny_naflexvit(
        pretrained=True,
        pretrained_cfg_overlay={'file': str(checkpoint_path)},
        global_pool='',
    )
    assert dst_model.attn_pool is None
    dst_state = dst_model.state_dict()
    for key, value in src_model.state_dict().items():
        if key.startswith('attn_pool.'):
            assert key not in dst_state
        else:
            assert torch.equal(dst_state[key], value), key


def test_naflexvit_factory_remaps_classic_vit_checkpoint(tmp_path):
    import timm
    from timm.models.naflexvit import NaFlexVit

    model_kwargs = dict(
        img_size=4,
        patch_size=2,
        embed_dim=4,
        depth=1,
        num_heads=1,
        mlp_ratio=2.0,
        num_classes=3,
    )
    src_model = timm.create_model('vit_tiny_patch16_224', pretrained=False, **model_kwargs)
    checkpoint_path = tmp_path / 'classic_vit_native.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True,
        use_naflex=True,
        pretrained_cfg_overlay={
            'file': str(checkpoint_path),
            'num_classes': model_kwargs['num_classes'],
        },
        **model_kwargs,
    )

    assert isinstance(dst_model, NaFlexVit)
    assert torch.equal(
        dst_model.embeds.proj.weight,
        src_model.patch_embed.proj.weight.permute(0, 2, 3, 1).flatten(1),
    )
    assert torch.equal(dst_model.embeds.proj.bias, src_model.patch_embed.proj.bias)
    assert torch.equal(
        dst_model.embeds.pos_embed,
        src_model.pos_embed[:, 1:].reshape_as(dst_model.embeds.pos_embed),
    )
    assert torch.equal(
        dst_model.embeds.cls_token,
        src_model.cls_token + src_model.pos_embed[:, :1],
    )

    remapped_keys = {
        'cls_token',
        'pos_embed',
        'patch_embed.proj.weight',
        'patch_embed.proj.bias',
    }
    dst_state_dict = dst_model.state_dict()
    for key, value in src_model.state_dict().items():
        if key not in remapped_keys:
            assert torch.equal(dst_state_dict[key], value), key

    src_model.eval()
    dst_model.eval()
    inputs = torch.randn(2, 3, 4, 4)
    with torch.inference_mode():
        expected = src_model(inputs)
        actual = dst_model(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('patchify_channels_last', [True, False])
def test_naflexvit_classic_vit_checkpoint_grayscale_both_layouts(tmp_path, patchify_channels_last):
    import timm
    from timm.models.naflexvit import NaFlexVit

    model_kwargs = dict(
        img_size=4,
        patch_size=2,
        embed_dim=4,
        depth=1,
        num_heads=1,
        mlp_ratio=2.0,
        num_classes=3,
    )
    src_model = timm.create_model('vit_tiny_patch16_224', pretrained=False, **model_kwargs)
    checkpoint_path = tmp_path / 'classic_vit_rgb.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True,
        use_naflex=True,
        in_chans=1,
        patchify_channels_last=patchify_channels_last,
        pretrained_cfg_overlay={
            'file': str(checkpoint_path),
            'num_classes': model_kwargs['num_classes'],
        },
        **model_kwargs,
    )

    assert isinstance(dst_model, NaFlexVit)
    expected_weight = src_model.patch_embed.proj.weight.sum(1).flatten(1)
    torch.testing.assert_close(dst_model.embeds.proj.weight, expected_weight)


_CUSTOM_LOAD_MODEL_KWARGS = {
    # default pretrained tags of these models are original JAX .npz weights (custom_load=True)
    'vit_tiny_patch16_224': dict(img_size=8, patch_size=4, embed_dim=8, depth=1, num_heads=2),
    'resnetv2_50x1_bit': dict(channels=(128, 128, 256, 256), stem_chs=32),
}


@pytest.mark.parametrize('model_name', list(_CUSTOM_LOAD_MODEL_KWARGS))
@pytest.mark.parametrize('checkpoint_type', ['pth', 'safetensors'])
def test_native_checkpoint_file_overrides_custom_load_source(tmp_path, model_name, checkpoint_type):
    import timm

    model_kwargs = _CUSTOM_LOAD_MODEL_KWARGS[model_name]
    src_model = timm.create_model(model_name, pretrained=False, **model_kwargs)
    assert src_model.pretrained_cfg['custom_load'] is True
    checkpoint_path = tmp_path / f'native.{checkpoint_type}'
    if checkpoint_type == 'safetensors':
        import safetensors.torch
        safetensors.torch.save_file(
            {k: v.contiguous() for k, v in src_model.state_dict().items()},
            str(checkpoint_path),
        )
    else:
        torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        model_name,
        pretrained=True,
        pretrained_cfg_overlay=dict(file=str(checkpoint_path)),
        **model_kwargs,
    )

    dst_state_dict = dst_model.state_dict()
    for key, value in src_model.state_dict().items():
        assert torch.equal(dst_state_dict[key], value), key


def test_native_checkpoint_file_adapts_head_for_custom_load_source(tmp_path):
    # mirrors train.py --pretrained-path, which overlays `file` and forces head adaptation
    import timm

    model_kwargs = _CUSTOM_LOAD_MODEL_KWARGS['vit_tiny_patch16_224']
    src_model = timm.create_model('vit_tiny_patch16_224', pretrained=False, **model_kwargs)
    checkpoint_path = tmp_path / 'native.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True,
        num_classes=5,
        pretrained_cfg_overlay=dict(file=str(checkpoint_path), num_classes=-1),
        **model_kwargs,
    )

    assert dst_model.head.weight.shape == (5, model_kwargs['embed_dim'])
    dst_state_dict = dst_model.state_dict()
    for key, value in src_model.state_dict().items():
        if not key.startswith('head.'):
            assert torch.equal(dst_state_dict[key], value), key


# Checkpoint resizing at load time. For resizing an existing model with set_input_size(), see test_model_input.py.
_SAM_SMALL = dict(embed_dim=64, depth=2, num_heads=4, global_attn_indexes=(1,))


def _is_position_key(key: str) -> bool:
    return 'pos_embed' in key or key.endswith((
        'patch_pos', 'pos_emb', 'attention_biases', 'relative_position_bias_table', 'rel_pos_h', 'rel_pos_w',
    ))


@pytest.mark.parametrize('model_name, new_size, kwargs', [
    ('vit_tiny_patch16_224', 288, {}),
    ('eva02_tiny_patch14_336', 224, {}),
    ('convit_tiny', 288, {}),
    ('crossvit_9_240', 288, {}),
    ('crossvit_9_dagger_240', 288, {}),
    ('visformer_tiny', 288, {}),
    ('volo_d1_224', 288, {}),
    ('cait_xxs24_224', 288, {}),
    ('hiera_tiny_224', 288, {}),
    ('nest_tiny', 288, {}),
    ('pit_ti_224', 288, {}),
    ('tnt_s_patch16_224', 288, {}),
    ('botnet26t_256', 320, {}),
    ('lambda_resnet26rpt_256', 320, {}),
    ('resnet50_clip', 256, {}),
    ('beit_base_patch16_224', 288, dict(embed_dim=64, depth=2, num_heads=4)),
    ('test_vit_relpos', 224, dict(rel_pos_type='bias')),
    ('test_maxvit', 224, {}),
    ('test_coatnet', 224, {}),
    ('efficientvit_m0', 288, {}),
    ('levit_128s', 288, {}),
    ('levit_conv_128s', 288, {}),
    ('gcvit_xxtiny', 288, {}),
    ('mvitv2_tiny', 288, {}),
    ('samvit_base_patch16_224', 288, _SAM_SMALL),
])
@torch.no_grad()
def test_checkpoint_resize_new_resolution(model_name: str, new_size: int, kwargs: dict) -> None:
    """Add a (model name, target size, constructor overrides) case for each new checkpoint resize path."""
    import timm

    src = timm.create_model(model_name, **kwargs)
    dst = timm.create_model(
        model_name, pretrained=True, img_size=new_size,
        pretrained_cfg_overlay=dict(state_dict=src.state_dict()), **kwargs,
    ).eval()

    original, loaded = src.state_dict(), dst.state_dict()
    resized = {k for k in original if original[k].shape != loaded[k].shape}
    assert resized
    for key, value in original.items():
        if key in resized:
            assert _is_position_key(key), key
        else:
            assert torch.equal(loaded[key], value), key
    if model_name == 'nest_tiny':
        for old, new in zip(src.levels, dst.levels):
            assert (old.pos_embed.shape[2], new.pos_embed.shape[2]) == (14 ** 2, 18 ** 2)
    elif model_name == 'pit_ti_224':
        assert src.pos_embed.shape[-2:] == (27, 27)
        assert dst.pos_embed.shape[-2:] == (35, 35)
    assert dst(torch.randn(1, 3, new_size, new_size)).shape == (1, dst.num_classes)


@pytest.mark.parametrize('model_name, src_size, dst_size', [
    ('vit_tiny_patch16_224', 224, (448, 112)),
    ('eva02_tiny_patch14_336', 336, (448, 252)),
    ('cait_xxs24_224', 224, (448, 112)),
    ('convit_tiny', 224, (448, 112)),
    ('crossvit_9_240', 240, (480, 120)),
    ('hiera_tiny_224', 256, (512, 128)),
    ('tnt_s_patch16_224', 224, (448, 112)),
])
@torch.no_grad()
def test_checkpoint_resize_equal_token_count(
        tmp_path: Path,
        model_name: str,
        src_size: int,
        dst_size: tuple[int, int],
) -> None:
    """Add flattened position tables here when a new aspect ratio keeps the same tensor shape."""
    import timm
    from timm.models._hub import save_for_hf

    src = timm.create_model(model_name, img_size=src_size)
    save_for_hf(src, tmp_path)
    dst = timm.create_model(f'local-dir:{tmp_path}', pretrained=True, img_size=dst_size).eval()

    original, loaded = src.state_dict(), dst.state_dict()
    pos_keys = [k for k in original if _is_position_key(k)]
    assert pos_keys
    for k in pos_keys:
        assert original[k].shape == loaded[k].shape
        assert not torch.equal(original[k], loaded[k]), k
    assert dst(torch.randn(1, 3, *dst_size)).shape == (1, 1000)


@pytest.mark.parametrize('model_name, rect_size', [
    ('vit_tiny_patch16_224', (224, 320)),
    ('eva02_tiny_patch14_336', (224, 336)),
    ('cait_xxs24_224', (224, 320)),
    ('cait_xxs24_224', (448, 112)),
    ('convit_tiny', (224, 320)),
    ('convit_tiny', (448, 112)),
    ('crossvit_9_240', (240, 480)),
    ('crossvit_9_240', (320, 240)),
    ('crossvit_9_dagger_240', (240, 480)),
    ('hiera_tiny_224', (224, 320)),
    ('hiera_tiny_224', (512, 128)),
    ('beit_base_patch16_224', (224, 320)),
    ('test_vit_relpos', (224, 320)),
    ('test_maxvit', (224, 320)),
    ('test_coatnet', (224, 320)),
    ('swin_base_patch4_window12_384', (224, 320)),
    ('tnt_s_patch16_224', (224, 320)),
    ('resnet50_clip', (224, 320)),
    ('samvit_base_patch16', (128, 192)),
    ('mvitv2_tiny', (241, 319)),  # odd patch and pooling grids
    ('visformer_tiny', (224, 320)),
    ('volo_d1_224', (224, 320)),
    ('pit_ti_224', (224, 320)),
    ('levit_128s', (224, 320)),
    ('gcvit_xxtiny', (224, 320)),
])
@torch.no_grad()
def test_checkpoint_resize_rectangular_hf_roundtrip(
        tmp_path: Path,
        model_name: str,
        rect_size: tuple[int, int],
) -> None:
    """Add rectangular checkpoints here to check exact reload and resizing with height and width swapped."""
    import timm
    from timm.models._hub import save_for_hf

    kwargs = {
        'samvit_base_patch16': _SAM_SMALL,
        'beit_base_patch16_224': dict(embed_dim=64, depth=2, num_heads=4),
        'test_vit_relpos': dict(rel_pos_type='bias'),
        'swin_base_patch4_window12_384': dict(embed_dim=16, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1)),
    }.get(model_name, {})
    src = timm.create_model(model_name, img_size=rect_size, **kwargs).eval()
    # Zero-initialized tables (e.g. SAM and LeViT) would hide a skipped resize.
    for key, param in src.named_parameters():
        if _is_position_key(key):
            param.normal_(std=0.02)
    save_for_hf(src, tmp_path)
    reloaded = timm.create_model(f'local-dir:{tmp_path}', pretrained=True)
    original = src.state_dict()
    torch.testing.assert_close(reloaded.state_dict(), original, rtol=0, atol=0)

    new_size = rect_size[::-1]
    dst = timm.create_model(f'local-dir:{tmp_path}', pretrained=True, img_size=new_size).eval()
    loaded = dst.state_dict()
    assert any(not torch.equal(loaded[k], v) for k, v in original.items() if _is_position_key(k))
    x = torch.randn(1, 3, *new_size)
    if model_name == 'samvit_base_patch16':
        # The original SAM encoder can resize the same tables dynamically at inference.
        torch.testing.assert_close(dst.forward_features(x), src.forward_features(x))
    elif model_name == 'resnet50_clip':
        torch.testing.assert_close(dst(x), src(x))  # AttentionPool2d resizes dynamically.
    else:
        assert dst(x).shape == (1, 1000)


def test_save_for_hf_safetensors_with_shared_modules(tmp_path):
    import timm
    from timm.models._hub import save_for_hf

    # CoaT registers its shared conv position encodings under several names, so state_dict entries share storage
    src_model = timm.create_model('coat_lite_tiny', pretrained=False).to(memory_format=torch.channels_last)
    save_dir = tmp_path / 'hf_ckpt'
    save_for_hf(src_model, str(save_dir), safe_serialization=True)

    reloaded = timm.create_model(f'local-dir:{save_dir}', pretrained=True)
    assert reloaded.serial_blocks1[0].cpe is reloaded.cpe1
    torch.testing.assert_close(reloaded.state_dict(), src_model.state_dict(), rtol=0, atol=0)


def test_crossvit_preserves_non_divisible_branch_geometry_and_dagger_intermediates(tmp_path):
    import timm

    # Preserves existing crossvit_9_240 (320, 240) token counts (521 and 253) for checkpoint_path compat
    m = timm.create_model('crossvit_9_240', pretrained=False, img_size=(320, 240))
    assert m.pos_embed_0.shape[1] == 521
    assert m.pos_embed_1.shape[1] == 253
    ckpt_path = tmp_path / 'crossvit_320x240.pth'
    torch.save(m.state_dict(), ckpt_path)
    reloaded = timm.create_model(
        'crossvit_9_240',
        pretrained=False,
        img_size=(320, 240),
        checkpoint_path=str(ckpt_path),
    )
    assert torch.equal(reloaded.pos_embed_0, m.pos_embed_0)
    assert torch.equal(reloaded.pos_embed_1, m.pos_embed_1)
    assert reloaded(torch.randn(1, 3, 320, 240)).shape == (1, 1000)

    # Multi-conv dagger models work at 288 and (320, 240) for both forward and forward_intermediates
    for sz in ((288, 288), (320, 240)):
        dagger = timm.create_model('crossvit_9_dagger_240', pretrained=False, img_size=sz)
        x = torch.randn(1, 3, *sz)
        assert dagger(x).shape == (1, 1000)
        feats = dagger.forward_intermediates(x, intermediates_only=True)
        assert len(feats) == dagger.num_branches * dagger.num_feature_blocks
        assert feats[0].shape[-2:] == dagger.patch_embed[0].grid_size
        assert feats[-1].shape[-2:] == dagger.patch_embed[1].grid_size


@pytest.mark.parametrize('name', ['efficientformer_l1', 'efficientformerv2_s0'])
def test_checkpoint_resize_backbone(name: str) -> None:
    """Exercise features_only loading when odd intermediate grids require rounding during downsampling."""
    import timm

    source = timm.create_model(name)
    # EfficientFormerV2 must restore the odd 15 x 20 grid after its 8 x 10 bottleneck.
    backbone = timm.create_model(
        name,
        pretrained=True,
        img_size=(240, 320),
        features_only=True,
        pretrained_cfg_overlay=dict(state_dict=source.state_dict()),
    ).eval()
    with torch.no_grad():
        features = backbone(torch.randn(1, 3, 240, 320))
    assert [f.shape[-2:] for f in features] == [(60, 80), (30, 40), (15, 20), (8, 10)]


@pytest.mark.parametrize('name', ['levit_128s', 'efficientformerv2_s0'])
def test_checkpoint_partial_grid_match_preserves_weights(name: str) -> None:
    """Do not resize a subset of bias tables when a bare checkpoint matches the target model."""
    import timm

    # At 112 x 448 the 7 x 28 tables are as long as the default 14 x 14, but the 4 x 14 tables are not 7 x 7.
    source = timm.create_model(name, img_size=(112, 448))
    with torch.no_grad():
        for key, param in source.named_parameters():
            if key.endswith('.attention_biases'):
                param.normal_()
    state = source.state_dict()
    loaded = timm.create_model(
        name, pretrained=True, img_size=(112, 448), pretrained_cfg_overlay=dict(state_dict=state),
    )
    torch.testing.assert_close(loaded.state_dict(), state, rtol=0, atol=0)


def test_efficientformerv2_bare_rectangular_checkpoint():
    import timm
    from timm.models.efficientformer_v2 import EfficientFormerV2, checkpoint_filter_fn

    # A flattened 4 x 9 table has the same length as a 6 x 6 table.
    name = 'efficientformerv2_s0'
    source = timm.create_model(name, img_size=(128, 288))
    with torch.no_grad():
        source.stages[-1].blocks[-1].token_mixer.attention_biases.normal_()
    cfg = dict(state_dict=source.state_dict())
    loaded = timm.create_model(name, pretrained=True, img_size=(128, 288), pretrained_cfg_overlay=cfg)
    torch.testing.assert_close(loaded.state_dict(), cfg['state_dict'], rtol=0, atol=0)

    with pytest.raises(ValueError, match='checkpoint input size'):
        timm.create_model(name, pretrained=True, img_size=320, pretrained_cfg_overlay=cfg)
    cfg['input_size'] = (3, 128, 288)
    loaded = timm.create_model(name, pretrained=True, img_size=320, pretrained_cfg_overlay=cfg)
    source.set_input_size(320)
    torch.testing.assert_close(loaded.state_dict(), source.state_dict(), rtol=0, atol=0)

    # The filter also serves a directly constructed model, which has no pretrained metadata.
    bare = EfficientFormerV2(depths=(1, 1, 2, 2), embed_dims=(16, 32, 48, 64), num_vit=2, img_size=(112, 448))
    state = bare.state_dict()
    torch.testing.assert_close(checkpoint_filter_fn(state, bare), state, rtol=0, atol=0)


def test_efficientformer_checkpoint_resolution_transfer(tmp_path):
    import timm

    name = 'efficientformer_l1'
    source = timm.create_model(name)
    with torch.no_grad():
        source.stages[-1].blocks[-1].token_mixer.attention_biases.normal_()
    path = tmp_path / 'efficientformer.pth'
    torch.save(source.state_dict(), path)
    loaded = timm.create_model(name, pretrained=True, img_size=288, pretrained_cfg_overlay=dict(file=str(path)))
    source.set_input_size(288)
    torch.testing.assert_close(loaded.state_dict(), source.state_dict(), rtol=0, atol=0)
    assert loaded(torch.randn(1, 3, 288, 288)).shape == (1, 1000)

    torch.save(source.state_dict(), path)
    with pytest.raises(ValueError, match='checkpoint input size'):
        timm.create_model(name, pretrained=True, img_size=320, pretrained_cfg_overlay=dict(file=str(path)))
    cfg = dict(file=str(path), input_size=(3, 288, 288))
    loaded = timm.create_model(name, pretrained=True, img_size=320, pretrained_cfg_overlay=cfg)
    source.set_input_size(320)
    torch.testing.assert_close(loaded.state_dict(), source.state_dict(), rtol=0, atol=0)

    # A bare checkpoint can match the target table shape but use a different grid.
    source.set_input_size((256, 384))
    cfg = dict(state_dict=source.state_dict())
    loaded = timm.create_model(name, pretrained=True, img_size=(256, 384), pretrained_cfg_overlay=cfg)
    torch.testing.assert_close(loaded.state_dict(), source.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match='checkpoint input size'):
        timm.create_model(name, pretrained=True, img_size=(384, 256), pretrained_cfg_overlay=cfg)
    cfg['input_size'] = (3, 256, 384)
    loaded = timm.create_model(name, pretrained=True, img_size=(384, 256), pretrained_cfg_overlay=cfg)
    source.set_input_size((384, 256))
    torch.testing.assert_close(loaded.state_dict(), source.state_dict(), rtol=0, atol=0)


def test_explicit_custom_load_file_uses_model_loader(tmp_path, monkeypatch):
    import timm
    from timm.models.vision_transformer import VisionTransformer

    loaded = []
    monkeypatch.setattr(VisionTransformer, 'load_pretrained', lambda self, path: loaded.append(path))
    checkpoint_path = str(tmp_path / 'ViT-Ti_16.npz')

    timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True,
        pretrained_cfg_overlay=dict(file=checkpoint_path, custom_load=True),
        **_CUSTOM_LOAD_MODEL_KWARGS['vit_tiny_patch16_224'],
    )

    assert loaded == [checkpoint_path]


@pytest.mark.parametrize('overlay,expected', [
    (dict(), True),
    (dict(num_classes=-1), True),
    (dict(file='model.pth'), False),
    (dict(url='https://example.com/model.pth'), False),
    (dict(hf_hub_id='timm/some_model'), False),
    (dict(hf_hub_filename='model.safetensors'), False),
    (dict(hf_hub_id='', url='https://example.com/model.pth'), False),
    (dict(hf_hub_id='', custom_load=False), False),
    (dict(file='ViT-Ti_16.npz', custom_load=True), True),
    (dict(hf_hub_id='google/some-jax', hf_hub_filename='ckpt.npz', custom_load='hf'), 'hf'),
])
def test_source_overlay_resets_custom_load(overlay, expected):
    from timm.models import resolve_pretrained_cfg

    input_overlay = dict(overlay)
    pretrained_cfg = resolve_pretrained_cfg('vit_tiny_patch16_224', pretrained_cfg_overlay=input_overlay)

    assert pretrained_cfg.custom_load == expected
    assert input_overlay == overlay  # caller's overlay is not modified


@pytest.mark.parametrize('source_key', ['file', 'url', 'hf_hub_id', 'hf_hub_filename'])
@pytest.mark.parametrize('empty_value', [None, ''])
def test_clearing_pretrained_source_preserves_custom_load(source_key, empty_value):
    from timm.models import resolve_pretrained_cfg

    pretrained_cfg = resolve_pretrained_cfg(
        'vit_tiny_patch16_224', pretrained_cfg_overlay={source_key: empty_value})

    assert getattr(pretrained_cfg, source_key) == empty_value
    assert pretrained_cfg.custom_load is True


@pytest.mark.parametrize('empty_value', [None, ''])
def test_clearing_hf_hub_id_uses_registry_custom_loader(tmp_path, monkeypatch, empty_value):
    import timm
    from timm.models import _builder
    from timm.models.vision_transformer import VisionTransformer

    downloaded = []
    loaded = []
    checkpoint_path = str(tmp_path / 'ViT-Ti_16.npz')

    def _download(url, **kwargs):
        downloaded.append(url)
        return checkpoint_path

    monkeypatch.setattr(_builder, 'download_cached_file', _download)
    monkeypatch.setattr(_builder, '_torch_load',
                        lambda *a, **kw: pytest.fail('Registry .npz weights must use the custom loader'))
    monkeypatch.setattr(VisionTransformer, 'load_pretrained', lambda self, path: loaded.append(path))

    model = timm.create_model(
        'vit_tiny_patch16_224',
        pretrained=True,
        pretrained_cfg_overlay=dict(hf_hub_id=empty_value),
        **_CUSTOM_LOAD_MODEL_KWARGS['vit_tiny_patch16_224'],
    )

    assert model.pretrained_cfg['url'].endswith('.npz')
    assert downloaded == [model.pretrained_cfg['url']]
    assert loaded == [checkpoint_path]


@pytest.mark.usefixtures('isolate_cli_backend_flags')
@pytest.mark.parametrize('extra_args,expected', [
    ([], dict(file='weights.npz', num_classes=-1)),
    (['--pretrained-cfg-overlay', 'custom_load=True'], dict(file='weights.npz', num_classes=-1, custom_load=True)),
    (['--pretrained-cfg-overlay', 'num_classes=10'], dict(file='weights.npz', num_classes=10)),
])
def test_train_pretrained_cfg_overlay(monkeypatch, extra_args, expected):
    import train

    class _Created(Exception):
        pass

    def _create_model(*args, **kwargs):
        raise _Created(kwargs)

    monkeypatch.setattr(train, 'create_model', _create_model)
    monkeypatch.setattr('sys.argv', [
        'train.py', '--model', 'vit_tiny_patch16_224', '--pretrained', '--pretrained-path', 'weights.npz',
        '--device', 'cpu', *extra_args,
    ])
    with pytest.raises(_Created) as e:
        train.main()
    # the overlay is resolved into the pretrained cfg passed to create_model (resolve_model_input_args)
    pretrained_cfg = e.value.args[0]['pretrained_cfg']
    assert {k: pretrained_cfg[k] for k in expected} == expected


def test_teacher_pretrained_cfg_overlay_custom_load(tmp_path, monkeypatch):
    from timm.task import DistillationTeacher
    from timm.models.vision_transformer import VisionTransformer

    loaded = []
    monkeypatch.setattr(VisionTransformer, 'load_pretrained', lambda self, path: loaded.append(path))
    checkpoint_path = str(tmp_path / 'ViT-Ti_16.npz')

    DistillationTeacher(
        'test_vit',
        num_classes=1000,
        pretrained_path=checkpoint_path,
        pretrained_cfg_overlay=dict(custom_load=True),
    )

    assert loaded == [checkpoint_path]


def test_load_pretrained_url_no_unsafe_weights_only_fallback(tmp_path, monkeypatch):
    from timm.models import _builder, _helpers

    cached = tmp_path / 'weights.pth'
    cached.write_bytes(b'not-used')
    calls = []

    def _legacy_torch_load(path, map_location=None):
        calls.append(path)
        return {}

    monkeypatch.setattr(_builder, 'download_cached_file', lambda url, **kw: str(cached))
    monkeypatch.setattr(_helpers.torch, 'load', _legacy_torch_load)
    model = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match='No automatic unsafe pickle fallback.*Upgrade PyTorch'):
        _builder.load_pretrained(
            model,
            pretrained_cfg=dict(url='https://example.com/weights.pth', num_classes=2),
        )
    assert calls == []


def test_load_pretrained_url_loads_cached_weights_safely(tmp_path, monkeypatch):
    from timm.models import _builder

    model = torch.nn.Linear(2, 2)
    expected = {k: torch.full_like(v, 3.5) for k, v in model.state_dict().items()}
    cached = tmp_path / 'weights.pth'
    torch.save(expected, cached)

    monkeypatch.setattr(_builder, 'download_cached_file', lambda url, **kw: str(cached))
    _builder.load_pretrained(
        model,
        pretrained_cfg=dict(url='https://example.com/weights.pth', num_classes=2),
    )
    assert torch.allclose(model.weight, expected['weight'])
    assert torch.allclose(model.bias, expected['bias'])


@pytest.mark.parametrize('device', [torch.device('cpu'), torch.device('cpu', 0)])
def test_load_state_dict_safetensors_device(tmp_path: Path, device: torch.device) -> None:
    import safetensors.torch

    path = tmp_path / 'model.safetensors'
    weights = {'weight': torch.randn(2, 4)}
    safetensors.torch.save_file(weights, str(path))

    loaded = load_state_dict(str(path), device=device)
    torch.testing.assert_close(loaded, weights)
