import json
import logging

import pytest

from timm.data import (
    CustomDatasetInfo,
    DatasetInfoLabelMapper,
    LabelMappingCoverage,
    dataset_info_from_dataset,
    dataset_info_to_label_config,
    load_dataset_info,
)
from timm.data.dataset_info import dataset_info_to_class_to_idx


@pytest.mark.parametrize('label_names', [
    ['cat', 'dog'],
    ('cat', 'dog'),
])
def test_custom_dataset_info_sequence_labels(label_names):
    info = CustomDatasetInfo(
        label_names,
        label_descriptions={'cat': 'A cat', 'dog': 'A dog'},
    )

    assert info.num_classes() == 2
    assert info.index_to_label_name(0) == 'cat'
    assert info.index_to_description(1) == 'A dog'


def test_custom_dataset_info_sparse_json_mapping():
    info = CustomDatasetInfo(
        {'0': 'cat', '2': 'dog'},
        label_descriptions={'cat': 'A cat', 'dog': 'A dog'},
    )

    assert info.num_classes() == 2
    assert info.label_names() == {'0': 'cat', '2': 'dog'}
    assert info.label_indices() == (0, 2)
    assert info.has_label(0)
    assert info.has_label(2)
    assert not info.has_label(1)
    assert info.index_to_label_name(0) == 'cat'
    assert info.index_to_label_name(2) == 'dog'
    assert info.index_to_description(2) == 'A dog'
    with pytest.raises(KeyError):
        info.index_to_label_name(1)


def test_custom_dataset_info_mapping_validation():
    with pytest.raises(ValueError, match='integer-like'):
        CustomDatasetInfo({'cat': 'cat'})
    with pytest.raises(ValueError, match='Duplicate label index'):
        CustomDatasetInfo({'01': 'cat', 1: 'dog'})
    with pytest.raises(ValueError, match='Missing descriptions'):
        CustomDatasetInfo({0: 'cat'}, label_descriptions={'dog': 'A dog'})


def test_dataset_info_label_mapper_sparse_fallback_and_coverage():
    info = CustomDatasetInfo(
        {'0': 'cat', '2': 'dog', '4': 'horse'},
        label_descriptions={'cat': 'A cat', 'dog': 'A dog', 'horse': 'A horse'},
    )
    mapper = DatasetInfoLabelMapper(info, label_type='description')

    assert mapper(0) == 'A cat'
    assert mapper(1) == '<unmapped:1>'
    assert mapper(2) == 'A dog'
    assert mapper.coverage(4) == LabelMappingCoverage(mapped=2, missing=2, extra=1)


def test_dataset_info_label_mapper_options():
    info = CustomDatasetInfo(
        {0: 'cat'},
        label_descriptions={'cat': 'A detailed cat'},
    )

    assert DatasetInfoLabelMapper(info, label_type='name')(0) == 'cat'
    assert DatasetInfoLabelMapper(info, label_type='detailed')(0) == 'A detailed cat'
    with pytest.raises(KeyError):
        DatasetInfoLabelMapper(info, fallback_format=None)(1)
    with pytest.raises(ValueError, match='Invalid label type'):
        DatasetInfoLabelMapper(info, label_type='invalid')


def test_load_dataset_info_json_yaml_and_hf_readme(tmp_path, caplog, monkeypatch):
    # DatasetInfo passthrough
    direct = CustomDatasetInfo(['cat', 'dog'])
    assert load_dataset_info(direct) is direct

    # timm JSON format (sparse dict + descriptions)
    timm_json = tmp_path / '_info.json'
    timm_json.write_text(json.dumps({
        'label_names': {'0': 'tench', '5': 'electric_ray'},
        'label_descriptions': {'tench': 'Tinca tinca', 'electric_ray': 'Torpedo'},
    }), encoding='utf-8')
    info = load_dataset_info(timm_json)
    assert info.label_indices() == (0, 5)
    assert info.index_to_description(5) == 'Torpedo'
    assert dataset_info_to_class_to_idx(info) == ({'tench': 0, 'electric_ray': 5}, {0: 'tench', 5: 'electric_ray'})

    # HF dataset_info.json with single, Sequence multi-label, and nested features
    hf_json = tmp_path / 'dataset_info.json'
    hf_json.write_text(json.dumps({
        'features': {
            'label': {'_type': 'ClassLabel', 'names': ['cat', 'dog']},
            'labels': {'_type': 'Sequence', 'feature': {'_type': 'ClassLabel', 'names': ['complex', 'rust', 'scab']}},
            'objects': {
                '_type': 'Sequence',
                'feature': {'category': {'_type': 'ClassLabel', 'names': ['car', 'person']}},
            },
        },
    }), encoding='utf-8')
    assert list(load_dataset_info(hf_json, target_key='label').label_names()) == ['cat', 'dog']
    assert list(load_dataset_info(hf_json, target_key='labels').label_names()) == ['complex', 'rust', 'scab']
    assert list(load_dataset_info(hf_json, target_key='objects/category').label_names()) == ['car', 'person']

    # HF README.md YAML frontmatter (single-label dict names, sequence/list multi-label, nested objects)
    readme = tmp_path / 'README.md'
    readme.write_text(
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        '    - name: image\n'
        '      dtype: image\n'
        '    - name: label\n'
        '      dtype:\n'
        '        class_label:\n'
        '          names:\n'
        "            '0': bird\n"
        "            '4': fox\n"
        '    - name: labels\n'
        '      sequence:\n'
        '        class_label:\n'
        '          names:\n'
        '            - complex\n'
        '            - healthy\n'
        '            - scab\n'
        '    - name: tags\n'
        '      list:\n'
        '        class_label:\n'
        '          names:\n'
        '            - indoor\n'
        '            - night\n'
        '    - name: objects\n'
        '      sequence:\n'
        '        - name: category\n'
        '          dtype:\n'
        '            class_label:\n'
        '              names:\n'
        '                - mask\n'
        '                - gloves\n'
        '---\n'
        '# Dataset Card\n',
        encoding='utf-8',
    )
    info_label = load_dataset_info(readme, target_key='label')
    assert info_label.label_indices() == (0, 4)
    assert info_label.index_to_label_name(4) == 'fox'
    assert list(load_dataset_info(readme, target_key='labels').label_names()) == ['complex', 'healthy', 'scab']
    assert list(load_dataset_info(readme, target_key='tags').label_names()) == ['indoor', 'night']
    assert list(load_dataset_info(readme, target_key='objects/category').label_names()) == ['mask', 'gloves']
    # target_key=None selects 'label' when present, or the unique ClassLabel feature when only one exists
    assert load_dataset_info(readme).label_indices() == (0, 4)
    single_ml_readme = tmp_path / 'single_ml_readme.md'
    single_ml_readme.write_text(
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        '    - name: image\n'
        '      dtype: image\n'
        '    - name: labels\n'
        '      list:\n'
        '        class_label:\n'
        '          names: [cooling, pollen, varroa, wasps]\n'
        '---\n',
        encoding='utf-8',
    )
    assert list(load_dataset_info(single_ml_readme).label_names()) == ['cooling', 'pollen', 'varroa', 'wasps']
    multi_no_default = {
        'features': {
            'coarse': {'names': ['animal', 'vehicle']},
            'fine': {'names': ['cat', 'car']},
        },
    }
    with pytest.raises(ValueError, match='Multiple label features'):
        load_dataset_info(multi_no_default)

    # HF README.md YAML feature list with literal '/' in feature name takes precedence over path splitting
    slash_readme = tmp_path / 'slash_readme.md'
    slash_readme.write_text(
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        '    - name: image/class/label\n'
        '      dtype:\n'
        '        class_label:\n'
        '          names: [dog, cat]\n'
        '---\n',
        encoding='utf-8',
    )
    assert list(load_dataset_info(slash_readme, target_key='image/class/label').label_names()) == ['dog', 'cat']

    # Standalone YAML with multi-config dataset_info list prefers default config
    yaml_path = tmp_path / 'info.yaml'
    yaml_path.write_text(
        'dataset_info:\n'
        '  - config_name: alt\n'
        '    features:\n'
        '      - name: label\n'
        '        dtype:\n'
        '          class_label:\n'
        '            names: [x, y]\n'
        '  - config_name: default\n'
        '    features:\n'
        '      - name: label\n'
        '        dtype:\n'
        '          class_label:\n'
        '            names: [a, b]\n',
        encoding='utf-8',
    )
    assert list(load_dataset_info(yaml_path, target_key='label').label_names()) == ['a', 'b']

    # Non-HF README.md returns None quietly on auto-discovery (required=False), errors when required=True
    plain_readme = tmp_path / 'plain.md'
    plain_readme.write_text('# Just a README\nNo frontmatter here.\n', encoding='utf-8')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.dataset_info'):
        assert load_dataset_info(plain_readme, required=False) is None
    assert not caplog.records
    with pytest.raises(ValueError, match='Invalid dataset info'):
        load_dataset_info(plain_readme, required=True)

    # Validation errors
    with pytest.raises(FileNotFoundError, match='Cannot locate'):
        load_dataset_info(tmp_path / 'missing.json', required=True)
    with pytest.raises(ValueError, match='Unsupported dataset info'):
        bad_ext = tmp_path / 'info.txt'
        bad_ext.write_text('cat\ndog\n', encoding='utf-8')
        load_dataset_info(bad_ext, required=True)
    with pytest.raises(ValueError, match='Duplicate label name'):
        dataset_info_to_class_to_idx(CustomDatasetInfo(['cat', 'cat']))

    # Cyclic YAML anchors must not hang feature unwrapping
    cyclic_md = tmp_path / 'cyclic.md'
    cyclic_md.write_text(
        '---\n'
        'dataset_info:\n'
        '  features: &cycle\n'
        '    feature: *cycle\n'
        '---\n',
        encoding='utf-8',
    )
    assert load_dataset_info(cyclic_md, target_key='label', required=False) is None
    with pytest.raises(ValueError, match='No label names found'):
        load_dataset_info(cyclic_md, target_key='label', required=True)

    # Malformed label_names, bad UTF-8, or extreme nesting return None on auto-discovery and ValueError when required
    bad_meta_md = tmp_path / 'bad_meta.md'
    bad_meta_md.write_text(
        '---\n'
        'label_names:\n'
        '  true: not_an_index\n'
        '---\n',
        encoding='utf-8',
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.dataset_info'):
        assert load_dataset_info(bad_meta_md, required=False) is None
    assert any('Skipping invalid auto-discovered dataset info' in rec.message for rec in caplog.records)
    with pytest.raises(TypeError, match='int or string'):
        load_dataset_info(bad_meta_md, required=True)

    bad_utf8_json = tmp_path / 'bad_utf8.json'
    bad_utf8_json.write_bytes(b'\xff\xfe')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.dataset_info'):
        assert load_dataset_info(bad_utf8_json, required=False) is None
    assert any('Skipping auto-discovered JSON' in rec.message for rec in caplog.records)
    # Non-primary distributed ranks suppress auto-discovery warnings
    import timm.data.dataset_info as di_mod
    monkeypatch.setattr(di_mod, '_is_primary_rank', lambda: False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.dataset_info'):
        assert load_dataset_info(bad_utf8_json, required=False) is None
    assert not caplog.records
    monkeypatch.undo()
    with pytest.raises(ValueError, match='Invalid JSON'):
        load_dataset_info(bad_utf8_json, required=True)

    deep_md = tmp_path / 'deep.md'
    deep_md.write_text('---\nx: ' + ('[' * 1500) + (']' * 1500) + '\n---\n', encoding='utf-8')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.dataset_info'):
        assert load_dataset_info(deep_md, required=False) is None
    assert any('Skipping auto-discovered dataset card' in rec.message for rec in caplog.records)
    with pytest.raises(ValueError, match='Invalid YAML frontmatter'):
        load_dataset_info(deep_md, required=True)


def test_dataset_info_from_dataset_and_label_config(tmp_path, caplog):
    from types import SimpleNamespace

    # 1. Dense 0..N-1 from dataset.reader.class_to_idx (takes priority over dataset.class_to_idx)
    ds_dense = SimpleNamespace(
        reader=SimpleNamespace(class_to_idx={'dog': 1, 'cat': 0, 'bird': 2}),
        class_to_idx={'ignored': 0},
    )
    info_dense = dataset_info_from_dataset(ds_dense, num_classes=3)
    assert info_dense is not None
    assert info_dense.label_names() == ['cat', 'dog', 'bird']
    assert dataset_info_to_label_config(info_dense) == {'label_names': ['cat', 'dog', 'bird']}

    # 2. Direct dataset.class_to_idx (e.g. torchvision ImageFolder / CIFAR) with sparse gaps
    ds_sparse = SimpleNamespace(class_to_idx={'tench': 0, 'electric_ray': 5})
    info_sparse = dataset_info_from_dataset(ds_sparse, num_classes=10)
    assert info_sparse is not None
    assert info_sparse.label_names() == {'0': 'tench', '5': 'electric_ray'}
    assert dataset_info_to_label_config(info_sparse) == {'label_names': {'0': 'tench', '5': 'electric_ray'}}

    # 3. Descriptions carried after a 1-to-1 --class-map remap (both name-keyed and int-keyed)
    src_info = CustomDatasetInfo(
        label_names={'0': 'tench', '5': 'electric_ray', '12': 'house_finch'},
        label_descriptions={
            'tench': 'Tinca tinca',
            'electric_ray': 'Torpedo',
            'house_finch': 'Carpodacus',
        },
    )
    ds_name_remap = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'house_finch': 0, 'tench': 1},
            dataset_info=src_info,
            remap_class=True,
            _source_names={0: 'tench', 5: 'electric_ray', 12: 'house_finch'},
        )
    )
    info_remapped = dataset_info_from_dataset(ds_name_remap, num_classes=2)
    assert dataset_info_to_label_config(info_remapped) == {
        'label_names': ['house_finch', 'tench'],
        'label_descriptions': {'house_finch': 'Carpodacus', 'tench': 'Tinca tinca'},
    }

    ds_int_remap = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'12': 0, '5': 2},
            dataset_info=src_info,
            remap_class=True,
            _source_names={0: 'tench', 5: 'electric_ray', 12: 'house_finch'},
        )
    )
    info_int_remapped = dataset_info_from_dataset(ds_int_remap, num_classes=3)
    assert dataset_info_to_label_config(info_int_remapped) == {
        'label_names': {'0': 'house_finch', '2': 'electric_ray'},
        'label_descriptions': {'house_finch': 'Carpodacus', 'electric_ray': 'Torpedo'},
    }

    # Partial description match after remap omits descriptions rather than creating invalid CustomDatasetInfo
    ds_partial_desc = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'tench': 0, 'new_class': 1},
            dataset_info=src_info,
            remap_class=True,
        )
    )
    info_partial = dataset_info_from_dataset(ds_partial_desc, num_classes=2)
    assert dataset_info_to_label_config(info_partial) == {'label_names': ['tench', 'new_class']}

    # Shadowed str-index key in mixed remap follows remap_labels precedence (name > str(idx))
    ds_shadowed = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'0': 1, 'cat': 0, '1': 1},
            remap_class=True,
            _source_names={0: 'cat', 1: 'dog'},
        )
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_shadowed, num_classes=2)) == {
        'label_names': ['cat', 'dog'],
    }

    # Dense remap resolves numeric class names by source index rather than name; unremapped keeps names as-is
    ds_dense_numeric = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'0': 0, '1': 1},
            remap_class=True,
            dense_target=True,
            _source_names={0: '1', 1: '0'},
        )
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_dense_numeric, num_classes=2)) == {
        'label_names': ['1', '0'],
    }
    ds_dense_unremapped = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'1': 0, '0': 1},
            remap_class=False,
            dense_target=True,
            _source_names={0: '1', 1: '0'},
        )
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_dense_unremapped, num_classes=2)) == {
        'label_names': ['1', '0'],
    }

    # Unresolved source index merging onto a named logit skips export rather than exporting the single name
    ds_unresolved_merge = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'0': 0, '1': 0},
            remap_class=True,
            _source_names={1: 'dog'},
        )
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='timm.data.dataset_info'):
        assert dataset_info_from_dataset(ds_unresolved_merge, num_classes=2) is None
    assert len(caplog.records) == 1 and 'merges' in caplog.records[0].message

    # Unresolved source index on a separate logit is omitted instead of fabricating a class named '0'
    ds_sparse_swap = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'0': 1, '1': 0},
            remap_class=True,
            _source_names={1: 'dog'},
        )
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_sparse_swap, num_classes=2)) == {
        'label_names': ['dog'],
    }

    # Numeric string targets without a sidecar remain genuine class names
    ds_str_digits = SimpleNamespace(
        reader=SimpleNamespace(class_to_idx={'0': 0, '1': 1}, remap_class=False, _source_names={})
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_str_digits, num_classes=2)) == {
        'label_names': ['0', '1'],
    }

    # JSON index remap {"0": 1, "1": 0} without source names is skipped like int keys
    ds_json_idx_remap = SimpleNamespace(
        reader=SimpleNamespace(class_to_idx={'0': 1, '1': 0}, remap_class=True, _source_names={})
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='timm.data.dataset_info'):
        assert dataset_info_from_dataset(ds_json_idx_remap, num_classes=2) is None
    assert len(caplog.records) == 1 and 'integer keys' in caplog.records[0].message

    # 4. Skip cases return None and log one reason line each
    skip_cases = [
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={})), 5, 'no class_to_idx'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={'': 0})), 5, 'empty class name'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={0: 1, 1: 0})), 5, 'integer keys'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={'a': 0, 'b': 0})), 5, 'merges'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={'a': 0, 'b': 5})), 5, 'outside'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={'a': -1})), 5, 'outside'),
        (SimpleNamespace(reader=SimpleNamespace(class_to_idx={'a': 0})), 0, 'num_classes=0'),
    ]
    for ds_case, nc, msg_substr in skip_cases:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='timm.data.dataset_info'):
            assert dataset_info_from_dataset(ds_case, num_classes=nc) is None
        assert len(caplog.records) == 1 and msg_substr in caplog.records[0].message

    # 5. Label-only conversion strips all non-label fields from an HF dataset_info.json schema
    hf_info_path = tmp_path / 'hf_dataset_info.json'
    hf_info_path.write_text(json.dumps({
        'builder_name': 'imagefolder',
        'download_size': 12345,
        'splits': {'train': {'num_examples': 10}},
        'features': {
            'image': {'_type': 'Image'},
            'label': {'_type': 'ClassLabel', 'names': ['cat', 'dog']},
        },
    }), encoding='utf-8')
    hf_info = load_dataset_info(hf_info_path, required=True)
    label_cfg = dataset_info_to_label_config(hf_info)
    assert label_cfg == {'label_names': ['cat', 'dog']}
    assert set(label_cfg.keys()) <= {'label_names', 'label_descriptions'}

    # Round-trip label_info.json through load_dataset_info
    sidecar = tmp_path / 'label_info.json'
    sidecar.write_text(json.dumps(dataset_info_to_label_config(info_remapped)), encoding='utf-8')
    reloaded = load_dataset_info(sidecar, required=True)
    assert reloaded.label_names() == ['house_finch', 'tench']
    assert reloaded.index_to_description(0) == 'Carpodacus'

    # 6. 1-element list ClassLabel / nested struct schemas in HF dataset_info.json
    list_schema = {
        'features': {
            'image': {'_type': 'Image'},
            'labels': [{'_type': 'ClassLabel', 'names': ['a', 'b']}],
        },
    }
    assert load_dataset_info(list_schema).label_names() == ['a', 'b']
    assert load_dataset_info(list_schema, target_key='labels').label_names() == ['a', 'b']
    nested_list_schema = {
        'features': {
            'objects': [{'category': {'_type': 'ClassLabel', 'names': ['c', 'd']}}],
        },
    }
    assert load_dataset_info(nested_list_schema, target_key='objects/category').label_names() == ['c', 'd']

    # 7. Digit-shaped string targets with class_map keep names, while unnamed integer remaps do not fabricate '0'
    ds_str_remap = SimpleNamespace(
        reader=SimpleNamespace(
            class_to_idx={'0': 1, '1': 0},
            remap_class=True,
            _source_names={},
            _has_string_targets=True,
        ),
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_str_remap, num_classes=2)) == {
        'label_names': ['1', '0'],
    }
    ds_mixed_no_src = SimpleNamespace(
        reader=SimpleNamespace(class_to_idx={'0': 1, 'cat': 0}, remap_class=True, _source_names={}),
    )
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_mixed_no_src, num_classes=2)) == {
        'label_names': ['cat'],
    }
    ds_mixed_merge = SimpleNamespace(
        reader=SimpleNamespace(class_to_idx={'0': 0, 'cat': 0}, remap_class=True, _source_names={}),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='timm.data.dataset_info'):
        assert dataset_info_from_dataset(ds_mixed_merge, num_classes=2) is None
    assert len(caplog.records) == 1 and 'merges' in caplog.records[0].message
    # Nameless remapped eval split has no established class names, so split validation returns None
    from timm.data import validate_split_class_maps
    assert validate_split_class_maps(
        SimpleNamespace(reader=SimpleNamespace(
            class_to_idx={'cat': 1, 'dog': 0}, remap_class=True, _source_names={0: 'cat', 1: 'dog'},
        )),
        SimpleNamespace(reader=SimpleNamespace(
            class_to_idx={'0': 1, '1': 0}, remap_class=True, _source_names={},
        )),
    ) is None
