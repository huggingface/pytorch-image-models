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


def test_nest_checkpoint_resizes_pos_embed_for_new_img_size(tmp_path):
    # fine-tuning at a higher resolution resamples the per-level position embeddings
    import timm

    src_model = timm.create_model('nest_tiny', pretrained=False)
    checkpoint_path = tmp_path / 'nest.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        'nest_tiny',
        pretrained=True,
        img_size=288,
        pretrained_cfg_overlay=dict(file=str(checkpoint_path)),
    )

    src_state_dict = src_model.state_dict()
    for i in range(len(dst_model.levels)):
        assert dst_model.levels[i].pos_embed.shape[2] == 18 * 18
        assert src_state_dict[f'levels.{i}.pos_embed'].shape[2] == 14 * 14
    assert torch.equal(dst_model.patch_embed.proj.weight, src_model.patch_embed.proj.weight)
    assert dst_model(torch.randn(1, 3, 288, 288)).shape == (1, 1000)


def test_pit_checkpoint_resizes_pos_embed_for_new_img_size(tmp_path):
    # fine-tuning at a higher resolution resamples the NCHW position embedding grid
    import timm

    src_model = timm.create_model('pit_ti_224', pretrained=False)
    checkpoint_path = tmp_path / 'pit.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        'pit_ti_224',
        pretrained=True,
        img_size=288,
        pretrained_cfg_overlay=dict(file=str(checkpoint_path)),
    )

    assert src_model.pos_embed.shape[-2:] == (27, 27)
    assert dst_model.pos_embed.shape[-2:] == (35, 35)
    assert torch.equal(dst_model.patch_embed.conv.weight, src_model.patch_embed.conv.weight)
    assert dst_model(torch.randn(1, 3, 288, 288)).shape == (1, 1000)


@pytest.mark.parametrize('model_name', [
    'convit_tiny',
    'crossvit_9_240',
    'crossvit_9_dagger_240',
    'visformer_tiny',
    'volo_d1_224',
    'cait_xxs24_224',
    'hiera_tiny_224',
    'levit_128s',
    'levit_conv_128s',
    'gcvit_xxtiny',
])
def test_checkpoint_resizes_pos_embed_for_new_img_size(tmp_path, model_name):
    # Only position embeddings and attention bias tables should change shape at higher resolution.
    import timm

    src_model = timm.create_model(model_name, pretrained=False)
    checkpoint_path = tmp_path / 'model.pth'
    torch.save(src_model.state_dict(), checkpoint_path)

    dst_model = timm.create_model(
        model_name,
        pretrained=True,
        img_size=288,
        pretrained_cfg_overlay=dict(file=str(checkpoint_path)),
    ).eval()

    src_state_dict = src_model.state_dict()
    dst_state_dict = dst_model.state_dict()
    resized = [k for k in src_state_dict if src_state_dict[k].shape != dst_state_dict[k].shape]
    assert resized
    for key, value in src_state_dict.items():
        if key in resized:
            assert 'pos_embed' in key or key.endswith(('attention_biases', 'relative_position_bias_table')), key
        else:
            assert torch.equal(dst_state_dict[key], value), key
    assert dst_model(torch.randn(1, 3, 288, 288)).shape == (1, 1000)


def test_levit_bare_rectangular_checkpoint():
    import timm

    # Only the first stage has the default number of offsets (7 x 28 vs 14 x 14).
    src = timm.create_model('levit_128s', img_size=(112, 448))
    with torch.no_grad():
        src.stages[0].blocks[0].attn.attention_biases.normal_()
    dst = timm.create_model(
        'levit_128s', pretrained=True, img_size=(112, 448), pretrained_cfg_overlay=dict(state_dict=src.state_dict()),
    )
    torch.testing.assert_close(dst.state_dict(), src.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize('model_name, src_size, dst_size', [
    ('cait_xxs24_224', 224, (448, 112)),
    ('convit_tiny', 224, (448, 112)),
    ('crossvit_9_240', 240, (480, 120)),
    ('hiera_tiny_224', 256, (512, 128)),
])
def test_checkpoint_resizes_pos_embed_equal_token_rectangular(tmp_path, model_name, src_size, dst_size):
    import timm
    from timm.models._hub import save_for_hf

    src_model = timm.create_model(model_name, pretrained=False, img_size=src_size)
    save_dir = tmp_path / 'hf_ckpt'
    save_for_hf(src_model, str(save_dir))

    dst_model = timm.create_model(f'local-dir:{save_dir}', pretrained=True, img_size=dst_size)

    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    pos_keys = [k for k in src_sd if 'pos_embed' in k]
    assert pos_keys
    for k in pos_keys:
        assert src_sd[k].shape == dst_sd[k].shape
        assert not torch.equal(src_sd[k], dst_sd[k]), k
    assert dst_model(torch.randn(1, 3, *dst_size)).shape == (1, 1000)


@pytest.mark.parametrize('model_name, rect_size', [
    ('cait_xxs24_224', (224, 320)),
    ('cait_xxs24_224', (448, 112)),
    ('convit_tiny', (224, 320)),
    ('convit_tiny', (448, 112)),
    ('crossvit_9_240', (240, 480)),
    ('crossvit_9_240', (320, 240)),
    ('crossvit_9_dagger_240', (240, 480)),
    ('hiera_tiny_224', (224, 320)),
    ('hiera_tiny_224', (512, 128)),
    ('mvitv2_tiny', (241, 319)),  # odd patch and pooling grids
    ('visformer_tiny', (224, 320)),
    ('volo_d1_224', (224, 320)),
    ('pit_ti_224', (224, 320)),
    ('gcvit_xxtiny', (224, 320)),
])
def test_checkpoint_rectangular_hf_roundtrip_preserves_weights(tmp_path, model_name, rect_size):
    import timm
    from timm.models._hub import save_for_hf

    src_model = timm.create_model(model_name, pretrained=False, img_size=rect_size)
    save_dir = tmp_path / 'hf_ckpt'
    save_for_hf(src_model, str(save_dir))

    reloaded = timm.create_model(f'local-dir:{save_dir}', pretrained=True)
    for key, value in src_model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key

    # Transposing the rectangular size has the same token count but different grid layout and must resample
    transposed_size = (rect_size[1], rect_size[0])
    transposed = timm.create_model(f'local-dir:{save_dir}', pretrained=True, img_size=transposed_size)
    pos_keys = [
        k for k in src_model.state_dict()
        if 'pos_embed' in k or k.endswith(('relative_position_bias_table', 'rel_pos_h', 'rel_pos_w'))
    ]
    assert any(not torch.equal(transposed.state_dict()[k], src_model.state_dict()[k]) for k in pos_keys)
    assert transposed(torch.randn(1, 3, *transposed_size)).shape == (1, 1000)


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


def test_efficientformerv2_checkpoint_resolution_transfer(tmp_path):
    import timm

    name = 'efficientformerv2_s0'
    path = tmp_path / 'efficientformerv2.pth'
    torch.save(timm.create_model(name).state_dict(), path)
    # 240 x 320 has an odd 15 x 20 grid that the strided attention must restore after its 8 x 10 bottleneck.
    backbone = timm.create_model(
        name,
        pretrained=True,
        img_size=(240, 320),
        features_only=True,
        pretrained_cfg_overlay=dict(file=str(path)),
    ).eval()
    with torch.no_grad():
        features = backbone(torch.randn(1, 3, 240, 320))
    assert [f.shape[-2:] for f in features] == [(60, 80), (30, 40), (15, 20), (8, 10)]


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

    # At 112 x 448 the 7 x 28 tables are as long as the default 14 x 14, but the 4 x 14 tables are not 7 x 7.
    # A partial match must not resample some tables of a checkpoint that already fits the model.
    source = timm.create_model(name, img_size=(112, 448))
    with torch.no_grad():
        for key, param in source.named_parameters():
            if key.endswith('.attention_biases'):
                param.normal_()
    state = source.state_dict()
    loaded = timm.create_model(
        name, pretrained=True, img_size=(112, 448), pretrained_cfg_overlay=dict(state_dict=state))
    torch.testing.assert_close(loaded.state_dict(), state, rtol=0, atol=0)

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
    backbone = timm.create_model(
        name,
        pretrained=True,
        img_size=(240, 320),
        features_only=True,
        pretrained_cfg_overlay=dict(file=str(path)),
    ).eval()
    with torch.no_grad():
        features = backbone(torch.randn(1, 3, 240, 320))
    assert [f.shape[-2:] for f in features] == [(60, 80), (30, 40), (15, 20), (8, 10)]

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


def test_samvit_checkpoint_resizes_pos_and_rel_pos_for_new_img_size(tmp_path):
    import torch.nn.functional as F
    import timm
    from timm.layers import resample_abs_pos_embed_nhwc
    from timm.models._hub import save_for_hf

    def _seed_pos_tables(model):
        gen = torch.Generator().manual_seed(42)
        with torch.no_grad():
            if model.pos_embed is not None:
                model.pos_embed.copy_(torch.randn(model.pos_embed.shape, generator=gen))
            for blk in model.blocks:
                if blk.attn.use_rel_pos:
                    blk.attn.rel_pos_h.copy_(torch.randn(blk.attn.rel_pos_h.shape, generator=gen))
                    blk.attn.rel_pos_w.copy_(torch.randn(blk.attn.rel_pos_w.shape, generator=gen))

    def _interp_rel_pos(rel_pos, new_len):
        orig_dtype = rel_pos.dtype
        return F.interpolate(
            rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=new_len,
            mode='linear',
        ).reshape(-1, new_len).permute(1, 0).contiguous().to(orig_dtype)

    kw = dict(embed_dim=64, depth=2, num_heads=4, global_attn_indexes=[1], window_size=4, neck_chans=32)
    src_model = timm.create_model('samvit_base_patch16', pretrained=False, img_size=256, **kw)
    _seed_pos_tables(src_model)
    src_sd = {k: v.clone() for k, v in src_model.state_dict().items()}
    ckpt_path = tmp_path / 'samvit_timm.pth'
    torch.save(src_sd, ckpt_path)

    # Square downsample: pos_embed + global attn rel_pos_h/w resize; windowed block rel_pos stays intact
    dst_sq = timm.create_model(
        'samvit_base_patch16',
        pretrained=True,
        img_size=128,
        pretrained_cfg_overlay=dict(file=str(ckpt_path)),
        **kw,
    ).eval()
    dst_sq_sd = dst_sq.state_dict()
    resized = {'pos_embed', 'blocks.1.attn.rel_pos_h', 'blocks.1.attn.rel_pos_w'}
    assert dst_sq.pos_embed.shape == (1, 8, 8, 64)
    assert dst_sq.blocks[1].attn.rel_pos_h.shape == (15, 16)
    assert dst_sq.blocks[1].attn.rel_pos_w.shape == (15, 16)
    torch.testing.assert_close(
        dst_sq.pos_embed,
        resample_abs_pos_embed_nhwc(src_sd['pos_embed'], (8, 8)),
    )
    torch.testing.assert_close(
        dst_sq.blocks[1].attn.rel_pos_h,
        _interp_rel_pos(src_sd['blocks.1.attn.rel_pos_h'], 15),
    )
    torch.testing.assert_close(
        dst_sq.blocks[1].attn.rel_pos_w,
        _interp_rel_pos(src_sd['blocks.1.attn.rel_pos_w'], 15),
    )
    for k, v in src_sd.items():
        if k not in resized:
            assert torch.equal(dst_sq_sd[k], v), k
    with torch.inference_mode():
        assert dst_sq(torch.randn(1, 3, 128, 128)).shape == (1, 32)

    # Rectangular resize + CPU float16 checkpoint
    fp16_sd = {k: v.half() for k, v in src_sd.items()}
    ckpt_fp16 = tmp_path / 'samvit_fp16.pth'
    torch.save(fp16_sd, ckpt_fp16)
    dst_rect = timm.create_model(
        'samvit_base_patch16',
        pretrained=True,
        img_size=(128, 192),
        pretrained_cfg_overlay=dict(file=str(ckpt_fp16)),
        **kw,
    ).eval()
    assert dst_rect.pos_embed.shape == (1, 8, 12, 64)
    assert dst_rect.blocks[1].attn.rel_pos_h.shape == (15, 16)
    assert dst_rect.blocks[1].attn.rel_pos_w.shape == (23, 16)
    torch.testing.assert_close(
        dst_rect.pos_embed,
        resample_abs_pos_embed_nhwc(fp16_sd['pos_embed'], (8, 12)).float(),
    )
    torch.testing.assert_close(
        dst_rect.blocks[1].attn.rel_pos_h,
        _interp_rel_pos(fp16_sd['blocks.1.attn.rel_pos_h'], 15).float(),
    )
    torch.testing.assert_close(
        dst_rect.blocks[1].attn.rel_pos_w,
        _interp_rel_pos(fp16_sd['blocks.1.attn.rel_pos_w'], 23).float(),
    )
    with torch.inference_mode():
        assert dst_rect(torch.randn(1, 3, 128, 192)).shape == (1, 32)

    # Native Meta SAM image_encoder.* + mlp.lin* checkpoint with rectangular resize
    meta_sd = {'image_encoder.' + k.replace('mlp.fc', 'mlp.lin'): v for k, v in src_sd.items()}
    meta_sd['mask_decoder.dummy'] = torch.zeros(1)
    ckpt_meta = tmp_path / 'samvit_meta.pth'
    torch.save(meta_sd, ckpt_meta)
    dst_meta = timm.create_model(
        'samvit_base_patch16',
        pretrained=True,
        img_size=(128, 192),
        pretrained_cfg_overlay=dict(file=str(ckpt_meta)),
        **kw,
    ).eval()
    dst_meta_sd = dst_meta.state_dict()
    torch.testing.assert_close(
        dst_meta.pos_embed,
        resample_abs_pos_embed_nhwc(src_sd['pos_embed'], (8, 12)),
    )
    for k in ('blocks.0.mlp.fc1.weight', 'blocks.0.mlp.fc1.bias', 'blocks.1.mlp.fc2.weight', 'blocks.1.mlp.fc2.bias'):
        assert torch.equal(dst_meta_sd[k], src_sd[k]), k
    with torch.inference_mode():
        assert dst_meta(torch.randn(1, 3, 128, 192)).shape == (1, 32)

    # use_abs_pos=False variant (samvit_base_patch16_224) still resizes global rel_pos_h/w
    kw224 = dict(embed_dim=64, depth=2, num_heads=4, global_attn_indexes=[1], window_size=4)
    src_224 = timm.create_model('samvit_base_patch16_224', pretrained=False, img_size=128, **kw224)
    _seed_pos_tables(src_224)
    src_224_sd = {k: v.clone() for k, v in src_224.state_dict().items()}
    ckpt_224 = tmp_path / 'samvit_224.pth'
    torch.save(src_224_sd, ckpt_224)
    dst_224 = timm.create_model(
        'samvit_base_patch16_224',
        pretrained=True,
        img_size=(160, 192),
        pretrained_cfg_overlay=dict(file=str(ckpt_224)),
        **kw224,
    ).eval()
    assert dst_224.pos_embed is None
    torch.testing.assert_close(
        dst_224.blocks[1].attn.rel_pos_h,
        _interp_rel_pos(src_224_sd['blocks.1.attn.rel_pos_h'], 19),
    )
    torch.testing.assert_close(
        dst_224.blocks[1].attn.rel_pos_w,
        _interp_rel_pos(src_224_sd['blocks.1.attn.rel_pos_w'], 23),
    )
    with torch.inference_mode():
        assert dst_224(torch.randn(1, 3, 160, 192)).shape == (1, 1000)

    # Rectangular HF save/load roundtrip preserves exact non-zero weights and transposed img_size resamples
    save_dir = tmp_path / 'hf_samvit'
    src_rect = timm.create_model('samvit_base_patch16', pretrained=False, img_size=(128, 192), **kw)
    _seed_pos_tables(src_rect)
    src_rect_sd = {k: v.clone() for k, v in src_rect.state_dict().items()}
    save_for_hf(src_rect, str(save_dir))
    reloaded = timm.create_model(f'local-dir:{save_dir}', pretrained=True, **kw)
    reloaded_sd = reloaded.state_dict()
    for k, v in src_rect_sd.items():
        assert torch.equal(reloaded_sd[k], v), k
    transposed = timm.create_model(f'local-dir:{save_dir}', pretrained=True, img_size=(192, 128), **kw).eval()
    torch.testing.assert_close(
        transposed.pos_embed,
        resample_abs_pos_embed_nhwc(src_rect_sd['pos_embed'], (12, 8)),
    )
    torch.testing.assert_close(
        transposed.blocks[1].attn.rel_pos_h,
        _interp_rel_pos(src_rect_sd['blocks.1.attn.rel_pos_h'], 23),
    )
    torch.testing.assert_close(
        transposed.blocks[1].attn.rel_pos_w,
        _interp_rel_pos(src_rect_sd['blocks.1.attn.rel_pos_w'], 15),
    )
    with torch.inference_mode():
        assert transposed(torch.randn(1, 3, 192, 128)).shape == (1, 32)
