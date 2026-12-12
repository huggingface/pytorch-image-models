import json

import pytest
import torch

import timm
from timm.data import CustomDatasetInfo
from timm.models._hub import load_model_config_from_path, load_state_dict_from_path, save_config_for_hf, save_for_hf

try:
    import safetensors.torch
    _has_safetensors = True
except ImportError:
    _has_safetensors = False


def _write_ckpt(path, value):
    state_dict = {'weight': torch.full((2,), float(value))}
    if path.suffix == '.safetensors':
        if not _has_safetensors:
            pytest.skip('safetensors not installed')
        safetensors.torch.save_file(state_dict, path)
    else:
        torch.save(state_dict, path)


def _value(state_dict):
    return int(state_dict['weight'][0].item())


def test_load_state_dict_from_path_prefers_preferred_file(tmp_path):
    # a file from _PREFERRED_FILES wins over any other checkpoint in the folder
    _write_ckpt(tmp_path / 'model.safetensors.notused.bin', 1)
    _write_ckpt(tmp_path / 'model.safetensors', 2)
    _write_ckpt(tmp_path / 'pytorch_model.bin', 3)
    assert _value(load_state_dict_from_path(tmp_path, weights_only=True)) == 2


def test_load_state_dict_from_path_ext_priority(tmp_path):
    # no preferred file name, so extension priority decides, .safetensors over .pth over .bin
    _write_ckpt(tmp_path / 'weights.bin', 1)
    _write_ckpt(tmp_path / 'weights.pth', 2)
    assert _value(load_state_dict_from_path(tmp_path, weights_only=True)) == 2

    _write_ckpt(tmp_path / 'weights.safetensors', 3)
    assert _value(load_state_dict_from_path(tmp_path, weights_only=True)) == 3


def test_load_state_dict_from_path_multiple_same_ext_warns(tmp_path, caplog):
    # multiple checkpoints of one extension must warn (not raise NameError) and use the first sorted
    _write_ckpt(tmp_path / 'a_weights.pth', 1)
    _write_ckpt(tmp_path / 'b_weights.pth', 2)
    with caplog.at_level('WARNING'):
        state_dict = load_state_dict_from_path(tmp_path, weights_only=True)
    assert _value(state_dict) == 1
    assert 'a_weights.pth' in caplog.text and 'b_weights.pth' in caplog.text


def test_load_state_dict_from_path_accepts_str(tmp_path):
    _write_ckpt(tmp_path / 'model.safetensors', 1)
    assert _value(load_state_dict_from_path(str(tmp_path), weights_only=True)) == 1


def test_load_state_dict_from_path_no_checkpoint(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    with pytest.raises(RuntimeError, match='No suitable checkpoints'):
        load_state_dict_from_path(tmp_path)


def test_save_config_for_hf_with_dataset_info(tmp_path):
    model = timm.create_model('resnet10t', pretrained=False, num_classes=3)

    # 1. Path to label_info.json attaches label_names + label_descriptions and round-trips via load_model_config
    label_info_path = tmp_path / 'label_info.json'
    label_info_path.write_text(json.dumps({
        'label_names': ['cat', 'dog', 'bird'],
        'label_descriptions': {'cat': 'Felis', 'dog': 'Canis', 'bird': 'Aves'},
    }), encoding='utf-8')
    cfg_dir = tmp_path / 'export_path'
    cfg_dir.mkdir()
    cfg_path = cfg_dir / 'config.json'
    save_config_for_hf(model, str(cfg_path), dataset_info=str(label_info_path))
    written = json.loads(cfg_path.read_text(encoding='utf-8'))
    assert written['label_names'] == ['cat', 'dog', 'bird']
    assert written['label_descriptions'] == {'cat': 'Felis', 'dog': 'Canis', 'bird': 'Aves'}
    assert 'label_names' not in written['pretrained_cfg']
    loaded_cfg, _, _ = load_model_config_from_path(cfg_dir)
    assert loaded_cfg['label_names'] == ['cat', 'dog', 'bird']
    assert loaded_cfg['label_descriptions'] == {'cat': 'Felis', 'dog': 'Canis', 'bird': 'Aves'}

    # 2. HF dataset_info.json path extracts only label fields (no HF metadata leaks into config.json)
    hf_info_path = tmp_path / 'dataset_info.json'
    hf_info_path.write_text(json.dumps({
        'builder_name': 'imagefolder',
        'splits': {'train': {'num_examples': 5}},
        'features': {'label': {'_type': 'ClassLabel', 'names': ['cat', 'dog', 'bird']}},
    }), encoding='utf-8')
    cfg_hf = tmp_path / 'config_hf.json'
    save_config_for_hf(model, str(cfg_hf), dataset_info=str(hf_info_path))
    written_hf = json.loads(cfg_hf.read_text(encoding='utf-8'))
    assert written_hf['label_names'] == ['cat', 'dog', 'bird']
    assert 'builder_name' not in written_hf and 'splits' not in written_hf and 'features' not in written_hf

    # 3. DatasetInfo instance (including sparse indices within num_classes)
    sparse_info = CustomDatasetInfo({'0': 'cat', '2': 'bird'})
    cfg_sparse = tmp_path / 'config_sparse.json'
    save_config_for_hf(model, str(cfg_sparse), dataset_info=sparse_info)
    written_sparse = json.loads(cfg_sparse.read_text(encoding='utf-8'))
    assert written_sparse['label_names'] == {'0': 'cat', '2': 'bird'}

    # 4. Precedence: explicit model_config label_names / label_descriptions win over dataset_info
    cfg_override_names = tmp_path / 'config_override_names.json'
    save_config_for_hf(
        model,
        str(cfg_override_names),
        model_config={'label_names': ['x', 'y', 'z']},
        dataset_info=str(label_info_path),
    )
    written_ov = json.loads(cfg_override_names.read_text(encoding='utf-8'))
    assert written_ov['label_names'] == ['x', 'y', 'z']
    assert 'label_descriptions' not in written_ov

    cfg_override_desc = tmp_path / 'config_override_desc.json'
    save_config_for_hf(
        model,
        str(cfg_override_desc),
        model_config={'label_descriptions': {'cat': 'Kitty', 'dog': 'Puppy', 'bird': 'Tweety'}},
        dataset_info=str(label_info_path),
    )
    written_desc = json.loads(cfg_override_desc.read_text(encoding='utf-8'))
    assert written_desc['label_names'] == ['cat', 'dog', 'bird']
    assert written_desc['label_descriptions'] == {'cat': 'Kitty', 'dog': 'Puppy', 'bird': 'Tweety'}

    # 5. Size / index mismatch with model.num_classes raises ValueError
    with pytest.raises(ValueError, match='do not fit model num_classes'):
        save_config_for_hf(
            model,
            str(tmp_path / 'bad_dense.json'),
            dataset_info=CustomDatasetInfo(['a', 'b', 'c', 'd']),
        )
    with pytest.raises(ValueError, match='do not fit model num_classes'):
        save_config_for_hf(
            model,
            str(tmp_path / 'bad_sparse.json'),
            dataset_info=CustomDatasetInfo({'0': 'a', '3': 'd'}),
        )
    headless = timm.create_model('resnet10t', pretrained=False, num_classes=0)
    with pytest.raises(ValueError, match='do not fit model num_classes'):
        save_config_for_hf(headless, str(tmp_path / 'bad_headless.json'), dataset_info=str(label_info_path))

    # 6. A failed save_for_hf validation must not overwrite existing weights or config on disk
    atomic_dir = tmp_path / 'atomic_export'
    save_for_hf(model, str(atomic_dir), safe_serialization=_has_safetensors, dataset_info=str(label_info_path))
    orig_fc_weight = model.fc.weight.detach().clone()
    with torch.no_grad():
        model.fc.weight.fill_(42.0)
    with pytest.raises(ValueError, match='do not fit model num_classes'):
        save_for_hf(
            model,
            str(atomic_dir),
            safe_serialization=_has_safetensors,
            dataset_info=CustomDatasetInfo(['a', 'b', 'c', 'd']),
        )
    reloaded = timm.create_model(f'local-dir:{atomic_dir}', pretrained=True)
    torch.testing.assert_close(reloaded.fc.weight, orig_fc_weight)
    assert reloaded.pretrained_cfg['label_names'] == ['cat', 'dog', 'bird']
    assert timm.models.save_config_for_hf is save_config_for_hf
