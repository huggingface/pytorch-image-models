import gzip
import json
import logging
import os
import pickle
import subprocess
import sys

import pytest
import torch
from PIL import Image

from timm.data import CustomDatasetInfo, MultiLabelTarget, create_dataset, create_loader


def _save_img(path, color=(80, 120, 160)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (12, 12), color=color).save(path)


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = (lambda p: gzip.open(p, 'wt', encoding='utf-8')) if str(path).endswith('.gz') else (
        lambda p: open(p, 'w', encoding='utf-8')
    )
    with opener(path) as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')


def test_jsonl_split_subdirs_and_synonyms(tmp_path):
    _save_img(tmp_path / 'train' / 'a.png')
    _save_img(tmp_path / 'train' / 'sub' / 'b.png')
    _write_jsonl(tmp_path / 'train' / 'metadata.jsonl', [
        {'file_name': 'a.png', 'label': 0},
        {'file_name': 'sub/b.png', 'label': 5},
    ])
    _save_img(tmp_path / 'val' / 'c.png')
    _write_jsonl(tmp_path / 'val' / 'metadata.jsonl', [
        {'file_name': 'c.png', 'label': 12},
    ])

    ds_train = create_dataset('jsonl', root=str(tmp_path), split='training')
    assert len(ds_train) == 2
    # Sparse integer class IDs are preserved as-is, never re-indexed
    assert [target for _, target in ds_train] == [0, 5]
    assert ds_train.reader.class_to_idx == {}
    assert ds_train.filenames(basename=True) == ['a.png', 'b.png']
    assert ds_train.filenames() == [os.path.normpath(p) for p in ('a.png', 'sub/b.png')]

    ds_val = create_dataset('jsonl/', root=tmp_path, split='validation')
    assert [target for _, target in ds_val] == [12]
    assert ds_val[0][0].size == (12, 12)


def test_jsonl_flat_folder_per_split_manifests_and_explicit_names(tmp_path):
    for name in ('img_0.png', 'img_1.png', 'img_2.png'):
        _save_img(tmp_path / 'images' / name)

    _write_jsonl(tmp_path / 'train.jsonl', [
        {'file_name': 'images/img_0.png', 'label': 3, 'pseudo_v2': 9},
        {'file_name': 'images/img_1.png', 'label': 1, 'pseudo_v2': 4},
    ])
    _write_jsonl(tmp_path / 'val.jsonl', [
        {'file_name': 'images/img_2.png', 'label': 2},
    ])
    _write_jsonl(tmp_path / 'Pseudo.jsonl', [
        {'file_name': 'images/img_1.png', 'label': 7},
    ])

    ds_train = create_dataset('jsonl', root=str(tmp_path), split='train')
    assert [t for _, t in ds_train] == [3, 1]
    assert ds_train.filenames() == [os.path.normpath(p) for p in ('images/img_0.png', 'images/img_1.png')]

    ds_pseudo_col = create_dataset('jsonl', root=str(tmp_path), split='train', target_key='pseudo_v2')
    assert [t for _, t in ds_pseudo_col] == [9, 4]

    ds_val = create_dataset('jsonl', root=str(tmp_path), split='validation')
    assert [t for _, t in ds_val] == [2]

    # Case-insensitive prefix preserves filename case
    ds_named = create_dataset('JSONL/Pseudo.jsonl', root=str(tmp_path), split='train')
    assert [t for _, t in ds_named] == [7]


def test_jsonl_direct_root_file_and_external_metadata_file(tmp_path):
    img_dir = tmp_path / 'readonly_images'
    _save_img(img_dir / '0.png')
    _save_img(img_dir / '1.png')
    _write_jsonl(img_dir / 'metadata.jsonl', [
        {'file_name': '0.png', 'label': 4},
        {'file_name': '1.png', 'label': 8},
    ])

    # Single folder containing metadata.jsonl directly (e.g. validate.py --split validation)
    ds_direct_dir = create_dataset('jsonl', root=str(img_dir), split='validation')
    assert [t for _, t in ds_direct_dir] == [4, 8]

    # Direct file path as root
    ds_file_root = create_dataset('jsonl', root=str(img_dir / 'metadata.jsonl'))
    assert [t for _, t in ds_file_root] == [4, 8]

    # Absolute metadata path passed as name against a separate image root (e.g. read-only image pool)
    ext_meta = tmp_path / 'scratch' / 'pseudo.jsonl'
    _write_jsonl(ext_meta, [{'file_name': '1.png', 'label': 99}])
    ds_ext = create_dataset(f'jsonl/{ext_meta}', root=str(img_dir), split='train')
    assert [t for _, t in ds_ext] == [99]

    # Absolute metadata path with root=None resolves images relative to the metadata file
    ds_no_root = create_dataset(f'jsonl/{img_dir / "metadata.jsonl"}', root=None)
    assert [t for _, t in ds_no_root] == [4, 8]

    # search_split=False skips split subdirectory
    _save_img(img_dir / 'train' / 't.png')
    _write_jsonl(img_dir / 'train' / 'metadata.jsonl', [{'file_name': 't.png', 'label': 1}])
    ds_no_search = create_dataset('jsonl', root=str(img_dir), split='train', search_split=False)
    assert [t for _, t in ds_no_search] == [4, 8]


def test_jsonl_string_labels_and_class_maps(tmp_path):
    for name in ('a.png', 'b.png', 'c.png'):
        _save_img(tmp_path / 'train' / name)
    _write_jsonl(tmp_path / 'train' / 'metadata.jsonl', [
        {'file_name': 'a.png', 'label': 'class10'},
        {'file_name': 'b.png', 'label': 'class2'},
        {'file_name': 'c.png', 'label': 'class1'},
    ])

    # Auto-built class_to_idx uses natural_key sorting
    ds = create_dataset('jsonl', root=str(tmp_path), split='train')
    assert ds.reader.class_to_idx == {'class1': 0, 'class2': 1, 'class10': 2}
    assert [t for _, t in ds] == [2, 1, 0]

    # class_map in dataset root is resolved even when split lives in train/
    (tmp_path / 'classes.json').write_text(
        json.dumps({'class10': 0, 'class2': 1, 'class1': 2}), encoding='utf-8')
    ds_mapped = create_dataset('jsonl', root=str(tmp_path), split='train', class_map='classes.json')
    assert [t for _, t in ds_mapped] == [0, 1, 2]

    # JSON list class map
    (tmp_path / 'classes_list.json').write_text(
        json.dumps(['class2', 'class10', 'class1']), encoding='utf-8')
    ds_list = create_dataset('jsonl', root=str(tmp_path), split='train', class_map='classes_list.json')
    assert [t for _, t in ds_list] == [1, 0, 2]


def test_jsonl_integer_labels_with_json_class_map(tmp_path):
    _save_img(tmp_path / 'a.png')
    _save_img(tmp_path / 'b.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': 'a.png', 'label': 10},
        {'file_name': 'b.png', 'label': 20},
    ])
    (tmp_path / 'remap.json').write_text(json.dumps({'10': 1, '20': 0}), encoding='utf-8')

    ds = create_dataset('jsonl', root=str(tmp_path), class_map='remap.json')
    assert [t for _, t in ds] == [1, 0]


@pytest.mark.parametrize('prefetch', [False, True])
def test_jsonl_multilabel_indices_strings_dense_multifield_and_nested(tmp_path, prefetch):
    labels = [[5, 1, 0], [2], [], [4]]
    str_labels = [['scab', 'complex'], ['healthy'], [], ['rust']]
    records = []
    for i in range(4):
        _save_img(tmp_path / f'{i}.png')
        records.append({
            'file_name': f'{i}.png',
            'image': {'path': f'{i}.png'},
            'labels': labels[i],
            'str_labels': str_labels[i],
            'soft': [0.1 * ((i + c) % 6) for c in range(6)],
            'person': i % 2,
            'dark': i >= 2,
            'output': {'pollen': float(i % 2 == 0)},
            'boxes': [{'category': c} for c in labels[i]],
        })
    _write_jsonl(tmp_path / 'metadata.jsonl', records)

    # Multi-label integer indices + loader
    ds = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='labels',
        target_transform=MultiLabelTarget(6),
    )
    loader = create_loader(
        ds, input_size=(3, 8, 8), batch_size=2, num_workers=0,
        device=torch.device('cpu'), use_prefetcher=prefetch,
    )
    all_targets = torch.cat([t for _, t in loader], dim=0)
    expected = torch.stack([MultiLabelTarget(6)(lbl) for lbl in labels])
    torch.testing.assert_close(all_targets, expected)

    # Multi-label string lists auto-indexed (including empty list)
    ds_str = create_dataset('jsonl', root=str(tmp_path), target_key='str_labels')
    assert ds_str.reader.class_to_idx == {'complex': 0, 'healthy': 1, 'rust': 2, 'scab': 3}
    assert [t for _, t in ds_str] == [[3, 0], [1], [], [2]]

    # Dense soft pseudo-label targets + JSON class map remapping
    ds_soft = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='soft',
        target_format='multihot',
        target_transform=MultiLabelTarget(6, dense=True),
    )
    torch.testing.assert_close(ds_soft[0][1], torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]))

    (tmp_path / 'reverse.json').write_text(json.dumps({str(i): 5 - i for i in range(6)}), encoding='utf-8')
    ds_soft_remap = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='soft',
        target_format='multihot',
        class_map='reverse.json',
        target_transform=MultiLabelTarget(6, dense=True),
    )
    torch.testing.assert_close(ds_soft_remap[0][1], torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1, 0.0]))

    # Multi-field binary keys (including nested '/' paths) + class_map remapping
    ds_mf = create_dataset('jsonl', root=str(tmp_path), target_key='output/pollen,person,dark')
    assert ds_mf.reader.class_to_idx == {'output/pollen': 0, 'person': 1, 'dark': 2}
    assert [t for _, t in ds_mf] == [[0], [1], [0, 2], [1, 2]]

    ds_mf_remap = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='person,dark',
        class_map={'person': 1, 'dark': 0},
    )
    assert [t for _, t in ds_mf_remap] == [[], [1], [0], [1, 0]]

    # Nested array-of-objects target path + nested input_key
    ds_nested = create_dataset('jsonl', root=str(tmp_path), input_key='image/path', target_key='boxes/category')
    assert [t for _, t in ds_nested] == labels


def test_jsonl_unlabeled_null_bool_sort_bytes_and_iter_targets(tmp_path):
    _save_img(tmp_path / '10.png')
    _save_img(tmp_path / '2.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': '10.png', 'label': None, 'flag': True},
        {'file_name': '2.png', 'label': None, 'flag': False},
    ])

    ds_null = create_dataset('jsonl', root=str(tmp_path), load_bytes=True)
    raw_bytes, target = ds_null[0]
    assert isinstance(raw_bytes, bytes) and len(raw_bytes) > 0
    assert target == -1
    assert list(ds_null.reader.iter_targets()) == [None, None]

    ds_bool = create_dataset('jsonl', root=str(tmp_path), target_key='flag', sort=True)
    assert ds_bool.filenames() == ['2.png', '10.png']
    assert [t for _, t in ds_bool] == [0, 1]
    assert all(type(t) is int for t in ds_bool.reader.iter_targets())


def test_jsonl_split_expr_validation(tmp_path):
    for split_name in ('train', 'train+extra'):
        _save_img(tmp_path / split_name / '0.png')
        _write_jsonl(tmp_path / split_name / 'metadata.jsonl', [{'file_name': '0.png', 'label': 0}])
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'train/0.png', 'label': 0}])

    assert len(create_dataset('jsonl', root=str(tmp_path), split='train+extra')) == 1
    for bad_split in ('train[:1]', 'train[:80%]', 'train+val', 'train + validation'):
        with pytest.raises(ValueError, match='TFDS and Hugging Face'):
            create_dataset('jsonl', root=str(tmp_path), split=bad_split)


def test_jsonl_rejects_unsafe_image_paths(tmp_path):
    _save_img(tmp_path / 'sub' / 'ok.png')
    # Backslash relative path from Windows metadata normalizes cleanly
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'sub\\ok.png', 'label': 0}])
    ds = create_dataset('jsonl', root=str(tmp_path))
    assert ds[0][1] == 0

    bad_paths = (
        '/etc/passwd',
        '\\images\\ok.png',
        '../escape.png',
        'sub/../../escape.png',
        'sub\\..\\..\\escape.png',
        'C:\\ok.png',
        'C:ok.png',
        '\\\\server\\share\\ok.png',
        '.',
        './',
        '',
        'ok.png\x00.jpg',
        123,
    )
    for bad in bad_paths:
        _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': bad, 'label': 0}])
        with pytest.raises(ValueError, match='image path|Image path'):
            create_dataset('jsonl', root=str(tmp_path))


def test_jsonl_error_handling(tmp_path):
    # Empty file -> RuntimeError
    (tmp_path / 'metadata.jsonl').write_text('\n  \n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Found 0 samples'):
        create_dataset('jsonl', root=str(tmp_path))

    # Malformed JSON
    (tmp_path / 'metadata.jsonl').write_text('{not json\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid JSON'):
        create_dataset('jsonl', root=str(tmp_path))

    # Non-object JSON record
    (tmp_path / 'metadata.jsonl').write_text('[1, 2, 3]\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Expected a JSON object'):
        create_dataset('jsonl', root=str(tmp_path))

    # Missing input_key / target_key
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'cls': 0}])
    with pytest.raises(ValueError, match="Target key 'label' not found"):
        create_dataset('jsonl', root=str(tmp_path))
    with pytest.raises(ValueError, match="Input key 'missing' not found"):
        create_dataset('jsonl', root=str(tmp_path), input_key='missing', target_key='cls')

    # Dict / list-of-dicts target hints '/' path notation
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'label': {'id': 0}}])
    with pytest.raises(ValueError, match="path notation"):
        create_dataset('jsonl', root=str(tmp_path))

    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'objects': [{'cat': 0}]}])
    with pytest.raises(ValueError, match="path notation"):
        create_dataset('jsonl', root=str(tmp_path), target_key='objects')

    # Mixed string and numeric labels
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': 'a.png', 'label': 'cat'},
        {'file_name': 'b.png', 'label': 1},
    ])
    with pytest.raises(ValueError, match='Mixed string and numeric'):
        create_dataset('jsonl', root=str(tmp_path))

    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'labels': ['cat', 1]}])
    with pytest.raises(ValueError, match='Mixed string and non-string'):
        create_dataset('jsonl', root=str(tmp_path), target_key='labels')

    # Null target with class_map
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'label': None}])
    with pytest.raises(ValueError, match='Null target'):
        create_dataset('jsonl', root=str(tmp_path), class_map={'cat': 0})

    # Dense multihot expects a list and cannot combine with multi-field target_key
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': 'a.png', 'label': 1}])
    with pytest.raises(ValueError, match='must be a list'):
        create_dataset('jsonl', root=str(tmp_path), target_format='multihot')
    with pytest.raises(ValueError, match='own target format'):
        create_dataset('jsonl', root=str(tmp_path), target_key='a,b', target_format='multihot')


def test_jsonl_picklable_and_class_weights_integration(monkeypatch, tmp_path):
    import class_weights

    # Note: images are intentionally NOT created on disk to verify class_weights skips reading images
    _write_jsonl(tmp_path / 'train.jsonl', [
        {'file_name': '0.png', 'labels': ['cat', 'dog']},
        {'file_name': '1.png', 'labels': ['cat']},
        {'file_name': '2.png', 'labels': []},
    ])

    ds = create_dataset('jsonl', root=str(tmp_path), split='train', target_key='labels')
    ds_unpickled = pickle.loads(pickle.dumps(ds))
    assert len(ds_unpickled) == 3
    assert list(ds_unpickled.reader.iter_targets()) == [[0, 1], [0], []]

    output = tmp_path / 'stats.json'
    monkeypatch.setattr('sys.argv', [
        'class_weights.py', '--dataset', 'jsonl', '--data-dir', str(tmp_path), '--split', 'train',
        '--task', 'multilabel', '--target-key', 'labels', '--num-classes', '2', '--output', str(output),
    ])
    class_weights.main()
    stats = json.loads(output.read_text(encoding='utf-8'))
    assert stats['num_samples'] == 3
    assert stats['pos_counts'] == [2, 1]
    assert stats['class_names'] == ['cat', 'dog']

    # Sparse label_names in classification mode infers width from max(index) + 1 (not len(class_to_idx))
    sparse_root = tmp_path / 'sparse'
    sparse_root.mkdir()
    _write_jsonl(sparse_root / 'train.jsonl', [
        {'file_name': '0.png', 'label': 0},
        {'file_name': '1.png', 'label': 5},
        {'file_name': '2.png', 'label': 5},
    ])
    (sparse_root / '_info.json').write_text(
        json.dumps({'label_names': {'0': 'cat', '5': 'dog'}}), encoding='utf-8',
    )
    sparse_out = tmp_path / 'sparse_stats.json'
    monkeypatch.setattr('sys.argv', [
        'class_weights.py', '--dataset', 'jsonl', '--data-dir', str(sparse_root), '--split', 'train',
        '--output', str(sparse_out),
    ])
    class_weights.main()
    sparse_stats = json.loads(sparse_out.read_text(encoding='utf-8'))
    assert sparse_stats['num_classes'] == 6
    assert sparse_stats['pos_counts'] == [1, 0, 0, 0, 0, 2]
    assert sparse_stats['class_names'] == ['cat', None, None, None, None, 'dog']

    # Many-to-one class map infers width 2 (max index + 1) rather than 3 (len(class_to_idx))
    merge_root = tmp_path / 'merged'
    merge_root.mkdir()
    _write_jsonl(merge_root / 'train.jsonl', [
        {'file_name': '0.png', 'label': 'cat'},
        {'file_name': '1.png', 'label': 'kitten'},
        {'file_name': '2.png', 'label': 'dog'},
    ])
    merge_map = merge_root / 'merge.json'
    merge_map.write_text(json.dumps({'cat': 0, 'kitten': 0, 'dog': 1}), encoding='utf-8')
    merge_out = tmp_path / 'merge_stats.json'
    monkeypatch.setattr('sys.argv', [
        'class_weights.py', '--dataset', 'jsonl', '--data-dir', str(merge_root), '--split', 'train',
        '--class-map', str(merge_map), '--output', str(merge_out),
    ])
    class_weights.main()
    merge_stats = json.loads(merge_out.read_text(encoding='utf-8'))
    assert merge_stats['num_classes'] == 2
    assert merge_stats['pos_counts'] == [2, 1]

    # Index-remapped JSONL with sidecar exports resolved class names rather than raw source IDs
    swap_root = tmp_path / 'swapped_cw'
    swap_root.mkdir()
    _write_jsonl(swap_root / 'train.jsonl', [
        {'file_name': '0.png', 'label': 0},
        {'file_name': '1.png', 'label': 1},
        {'file_name': '2.png', 'label': 1},
    ])
    (swap_root / '_info.json').write_text(json.dumps({'label_names': ['cat', 'dog']}), encoding='utf-8')
    swap_map = swap_root / 'swap.json'
    swap_map.write_text(json.dumps({'0': 1, '1': 0}), encoding='utf-8')
    swap_out = tmp_path / 'swap_stats.json'
    monkeypatch.setattr('sys.argv', [
        'class_weights.py', '--dataset', 'jsonl', '--data-dir', str(swap_root), '--split', 'train',
        '--class-map', str(swap_map), '--output', str(swap_out),
    ])
    class_weights.main()
    swap_stats = json.loads(swap_out.read_text(encoding='utf-8'))
    assert swap_stats['pos_counts'] == [2, 1]
    assert swap_stats['class_names'] == ['dog', 'cat']


def test_jsonl_in_record_split_filtering_layouts_and_vocab_alignment(tmp_path):
    # Mix of flat files, split-named subfolders, and arbitrary subfolders in a single root
    _save_img(tmp_path / 'flat_train.png')
    _save_img(tmp_path / 'train' / 'sub_train.png')
    _save_img(tmp_path / 'batch_a' / 'other_train.png')
    _save_img(tmp_path / 'val' / 'sub_val.png')
    _save_img(tmp_path / 'batch_b' / 'other_val.png')
    _save_img(tmp_path / 'flat_test.png')

    records = [
        {'file_name': 'flat_train.png', 'label': 'bird', 'split': 'train'},
        {'file_name': 'train/sub_train.png', 'label': 'cat', 'split': 'train'},
        {'file_name': 'batch_a/other_train.png', 'label': 'dog', 'split': 'train'},
        {'file_name': 'val/sub_val.png', 'label': 'dog', 'split': 'val'},
        {'file_name': 'batch_b/other_val.png', 'label': 'cat', 'split': 'val'},
        # Unlabeled test row (no 'label' key) should not break train / val splits
        {'file_name': 'flat_test.png', 'split': 'test'},
    ]
    _write_jsonl(tmp_path / 'metadata.jsonl', records)

    ds_train = create_dataset('jsonl', root=str(tmp_path), split='train')
    ds_val = create_dataset('jsonl', root=str(tmp_path), split='validation')
    assert ds_train.reader.class_to_idx == {'bird': 0, 'cat': 1, 'dog': 2}
    # Val keeps the full manifest vocabulary even though 'bird' is absent from val
    assert ds_val.reader.class_to_idx == {'bird': 0, 'cat': 1, 'dog': 2}
    assert [t for _, t in ds_train] == [0, 1, 2]
    assert [t for _, t in ds_val] == [2, 1]
    expected_train = [os.path.normpath(p) for p in ('flat_train.png', 'train/sub_train.png', 'batch_a/other_train.png')]
    expected_val = [os.path.normpath(p) for p in ('val/sub_val.png', 'batch_b/other_val.png')]
    assert ds_train.filenames() == expected_train
    assert ds_val.filenames() == expected_val

    # Same single-manifest filtering works for explicit <root>/<name>, file root, and external absolute manifest
    _write_jsonl(tmp_path / 'all_splits.jsonl', records[:5])
    ds_named_val = create_dataset('jsonl/all_splits.jsonl', root=str(tmp_path), split='validation')
    assert [t for _, t in ds_named_val] == [2, 1]
    ds_file_val = create_dataset('jsonl', root=str(tmp_path / 'all_splits.jsonl'), split='validation')
    assert [t for _, t in ds_file_val] == [2, 1]
    ext_meta = tmp_path / 'external' / 'combined.jsonl'
    _write_jsonl(ext_meta, records[:5])
    ds_ext_train = create_dataset(f'jsonl/{ext_meta}', root=str(tmp_path), split='train')
    assert ds_ext_train.filenames() == expected_train
    assert [t for _, t in ds_ext_train] == [0, 1, 2]

    # Empty split loads all records without filtering
    ds_all = create_dataset('jsonl/all_splits.jsonl', root=str(tmp_path), split='')
    assert len(ds_all) == 5


def test_jsonl_in_record_split_exact_match_custom_key_and_errors(tmp_path):
    for i in range(4):
        _save_img(tmp_path / f'{i}.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': '0.png', 'label': 0, 'split': 'train', 'fold': 0},
        {'file_name': '1.png', 'label': 1, 'split': 'val', 'fold': 1},
        {'file_name': '2.png', 'label': 2, 'split': 'eval', 'fold': 1},
        {'file_name': '3.png', 'label': 3, 'split': 'train', 'fold': 2},
    ])

    # Exact split takes priority over synonyms when both 'val' and 'eval' exist
    assert [t for _, t in create_dataset('jsonl', root=str(tmp_path), split='val')] == [1]
    assert [t for _, t in create_dataset('jsonl', root=str(tmp_path), split='eval')] == [2]
    assert [t for _, t in create_dataset('jsonl', root=str(tmp_path), split='validation')] == [1]

    # Custom split_key with integer values
    ds_fold = create_dataset('jsonl', root=str(tmp_path), split='1', split_key='fold')
    assert [t for _, t in ds_fold] == [1, 2]

    # Unknown split reports available split values
    with pytest.raises(ValueError, match="Split 'test' not found"):
        create_dataset('jsonl', root=str(tmp_path), split='test')

    # Per-split file does not redundantly filter on an arbitrary internal 'split' value
    _write_jsonl(tmp_path / 'train.jsonl', [
        {'file_name': '0.png', 'label': 10, 'split': 'train_v2'},
    ])
    assert [t for _, t in create_dataset('jsonl', root=str(tmp_path), split='train')] == [10]

    # Inconsistent presence of 'split' field fails fast
    _write_jsonl(tmp_path / 'inconsistent.jsonl', [
        {'file_name': '0.png', 'label': 0, 'split': 'train'},
        {'file_name': '1.png', 'label': 1},
    ])
    with pytest.raises(ValueError, match="Split key 'split' not found"):
        create_dataset('jsonl/inconsistent.jsonl', root=str(tmp_path), split='train')

    _write_jsonl(tmp_path / 'inconsistent2.jsonl', [
        {'file_name': '0.png', 'label': 0},
        {'file_name': '1.png', 'label': 1, 'split': 'train'},
    ])
    with pytest.raises(ValueError, match="missing from earlier records"):
        create_dataset('jsonl/inconsistent2.jsonl', root=str(tmp_path), split='train')

    # Invalid split value type or split_key with empty split
    _write_jsonl(tmp_path / 'bad_split_val.jsonl', [
        {'file_name': '0.png', 'label': 0, 'split': ''},
    ])
    with pytest.raises(ValueError, match='Invalid split value'):
        create_dataset('jsonl/bad_split_val.jsonl', root=str(tmp_path), split='train')

    with pytest.raises(ValueError, match='non-empty split'):
        create_dataset('jsonl', root=str(tmp_path), split='', split_key='fold')


def test_jsonl_gzip_manifests(tmp_path):
    # Split subdir metadata.jsonl.gz
    sub_root = tmp_path / 'sub_layout'
    _save_img(sub_root / 'train' / 'a.png')
    _write_jsonl(sub_root / 'train' / 'metadata.jsonl.gz', [
        {'file_name': 'a.png', 'label': 'café'},
    ])
    ds_sub = create_dataset('jsonl', root=str(sub_root), split='train')
    assert ds_sub.reader.class_to_idx == {'café': 0}
    assert [t for _, t in ds_sub] == [0]

    # Per-split <split>.jsonl.gz
    split_root = tmp_path / 'split_layout'
    _save_img(split_root / 'b.png')
    _write_jsonl(split_root / 'val.jsonl.gz', [{'file_name': 'b.png', 'label': 7}])
    ds_split = create_dataset('jsonl', root=str(split_root), split='validation')
    assert [t for _, t in ds_split] == [7]

    # Single root metadata.jsonl.gz with in-record split, explicit name, and direct file root
    single_root = tmp_path / 'single_layout'
    _save_img(single_root / '0.png')
    _save_img(single_root / '1.png')
    _write_jsonl(single_root / 'metadata.jsonl.gz', [
        {'file_name': '0.png', 'label': 2, 'split': 'train'},
        {'file_name': '1.png', 'label': 9, 'split': 'val'},
    ])
    assert [t for _, t in create_dataset('jsonl', root=str(single_root), split='train')] == [2]
    assert [t for _, t in create_dataset('jsonl', root=str(single_root), split='validation')] == [9]
    assert [t for _, t in create_dataset('jsonl/metadata.jsonl.gz', root=str(single_root), split='val')] == [9]
    assert [t for _, t in create_dataset('jsonl', root=str(single_root / 'metadata.jsonl.gz'), split='val')] == [9]


def test_jsonl_additional_features(tmp_path):
    _save_img(tmp_path / '10.png')
    _save_img(tmp_path / '2.png')
    _save_img(tmp_path / '3.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': '10.png', 'label': 'dog', 'split': 'train', 'weight': 0.8, 'meta': {'caption': 'a dog'}},
        {'file_name': '2.png', 'label': 'cat', 'split': 'train', 'weight': 0.5, 'meta': {'caption': 'a cat'}},
        # Non-selected split without extra features should not break train
        {'file_name': '3.png', 'label': 'cat', 'split': 'val'},
    ])

    # Single feature as string
    ds_single = create_dataset('jsonl', root=str(tmp_path), split='train', additional_features='weight')
    img, target, weight = ds_single[0]
    assert img.size == (12, 12) and target == 1 and weight == 0.8

    # Multiple features (including nested '/' path) + sort=True keeps features aligned with samples
    ds_multi = create_dataset(
        'jsonl',
        root=str(tmp_path),
        split='train',
        additional_features=['weight', 'meta/caption'],
        sort=True,
    )
    assert ds_multi.filenames() == ['2.png', '10.png']
    assert list(ds_multi.reader.iter_targets()) == [0, 1]
    _, t0, w0, c0 = ds_multi[0]
    _, t1, w1, c1 = ds_multi[1]
    assert (t0, w0, c0) == (0, 0.5, 'a cat')
    assert (t1, w1, c1) == (1, 0.8, 'a dog')

    # Picklable with additional_features
    ds_unpickled = pickle.loads(pickle.dumps(ds_multi))
    assert ds_unpickled[0][1:] == (0, 0.5, 'a cat')

    # Missing additional feature raises clear error
    with pytest.raises(ValueError, match="Additional feature\\(s\\) \\['missing'\\] not found"):
        create_dataset('jsonl', root=str(tmp_path), split='train', additional_features=['weight', 'missing'])


def test_jsonl_sideload_dataset_info_sparse_and_override(tmp_path):
    # Separate per-split manifests with string labels + sparse root _info.json (holes in indices)
    for name in ('t0.png', 't1.png', 'v0.png'):
        _save_img(tmp_path / name)
    _write_jsonl(tmp_path / 'train.jsonl', [
        {'file_name': 't0.png', 'label': 'electric_ray'},
        {'file_name': 't1.png', 'label': 'tench'},
    ])
    _write_jsonl(tmp_path / 'val.jsonl', [
        {'file_name': 'v0.png', 'label': 'house_finch'},
    ])
    (tmp_path / '_info.json').write_text(json.dumps({
        'label_names': {'0': 'tench', '5': 'electric_ray', '12': 'house_finch'},
        'label_descriptions': {'tench': 'Tinca tinca', 'electric_ray': 'Torpedo', 'house_finch': 'Carpodacus'},
    }), encoding='utf-8')

    ds_train = create_dataset('jsonl', root=str(tmp_path), split='train')
    ds_val = create_dataset('jsonl', root=str(tmp_path), split='validation')
    assert [t for _, t in ds_train] == [5, 0]
    assert [t for _, t in ds_val] == [12]
    assert ds_train.reader.class_to_idx == {'tench': 0, 'electric_ray': 5, 'house_finch': 12}
    assert ds_val.reader.dataset_info.index_to_description(12) == 'Carpodacus'

    # Explicit dataset_info overrides root _info.json
    override_path = tmp_path / 'override_info.json'
    override_path.write_text(json.dumps({
        'label_names': ['house_finch', 'electric_ray', 'tench'],
    }), encoding='utf-8')
    ds_override = create_dataset('jsonl', root=str(tmp_path), split='train', dataset_info=str(override_path))
    assert [t for _, t in ds_override] == [1, 2]
    assert ds_override.reader.class_to_idx == {'house_finch': 0, 'electric_ray': 1, 'tench': 2}

    # CustomDatasetInfo instance override and dataset_info=False opt-out
    ds_obj = create_dataset(
        'jsonl',
        root=str(tmp_path),
        split='train',
        dataset_info=CustomDatasetInfo({'2': 'tench', '9': 'electric_ray'}),
    )
    assert [t for _, t in ds_obj] == [9, 2]

    ds_disabled = create_dataset('jsonl', root=str(tmp_path), split='train', dataset_info=False)
    assert ds_disabled.reader.dataset_info is None
    # Disabling dataset_info skips _info.json sparse indices and auto-enumerates densely across sibling splits
    assert ds_disabled.reader.class_to_idx == {'electric_ray': 0, 'house_finch': 1, 'tench': 2}
    assert [t for _, t in ds_disabled] == [0, 2]

    # Unknown label fails fast when dataset_info is active
    _write_jsonl(tmp_path / 'bad.jsonl', [{'file_name': 't0.png', 'label': 'unknown_class'}])
    with pytest.raises(ValueError, match='not found in dataset info label names'):
        create_dataset('jsonl/bad.jsonl', root=str(tmp_path), split='train')


def test_jsonl_sideload_hf_readme_multilabel_and_class_map_remapping(tmp_path):
    for i in range(3):
        _save_img(tmp_path / f'{i}.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {
            'file_name': '0.png',
            'labels_str': ['scab', 'complex'],
            'labels_int': [5, 0],
            'multihot': [1., 0., 0., 0., 0., 1.],
        },
        {
            'file_name': '1.png',
            'labels_str': ['healthy'],
            'labels_int': [2],
            'multihot': [0., 0., 1., 0., 0., 0.],
        },
        {
            'file_name': '2.png',
            'labels_str': [],
            'labels_int': [],
            'multihot': [0., 0., 0., 0., 0., 0.],
        },
    ])
    # Unrelated _info.json without label_names is ignored so HF README.md fallback still triggers
    (tmp_path / '_info.json').write_text(json.dumps({'splits': {}}), encoding='utf-8')
    (tmp_path / 'README.md').write_text(
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        '    - name: labels_str\n'
        '      sequence:\n'
        '        class_label:\n'
        '          names:\n'
        "            '0': complex\n"
        "            '2': healthy\n"
        "            '5': scab\n"
        '    - name: labels_int\n'
        '      sequence:\n'
        '        class_label:\n'
        '          names: [complex, leaf_spot, healthy, mildew, rust, scab]\n'
        '    - name: multihot\n'
        '      sequence:\n'
        '        class_label:\n'
        '          names: [complex, leaf_spot, healthy, mildew, rust, scab]\n'
        '---\n'
        '# Plant Pathology\n',
        encoding='utf-8',
    )

    # Multi-label string lists map directly to sparse indices from HF README.md
    ds_str = create_dataset(
        'jsonl', root=str(tmp_path), target_key='labels_str', target_transform=MultiLabelTarget(6))
    assert ds_str.reader.class_to_idx == {'complex': 0, 'healthy': 2, 'scab': 5}
    torch.testing.assert_close(ds_str[0][1], torch.tensor([1., 0., 0., 0., 0., 1.]))
    torch.testing.assert_close(ds_str[1][1], torch.tensor([0., 0., 1., 0., 0., 0.]))
    torch.testing.assert_close(ds_str[2][1], torch.zeros(6))

    # Multi-label integer lists gain source names from README.md, enabling name-keyed class_map remapping
    ds_int_remap = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='labels_int',
        class_map={'scab': 0, 'complex': 1, 'healthy': 2},
    )
    assert [t for _, t in ds_int_remap] == [[0, 1], [2], []]

    # String labels also compose with index-keyed class_map via source indices
    ds_str_idx_remap = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='labels_str',
        class_map={'5': 0, '0': 1, '2': 2},
    )
    assert [t for _, t in ds_str_idx_remap] == [[0, 1], [2], []]

    # Dense multihot keeps targets and exposes class_to_idx / dataset_info
    ds_dense = create_dataset(
        'jsonl',
        root=str(tmp_path),
        target_key='multihot',
        target_format='multihot',
        target_transform=MultiLabelTarget(6, dense=True),
    )
    assert ds_dense.reader.class_to_idx['scab'] == 5
    torch.testing.assert_close(ds_dense[0][1], torch.tensor([1., 0., 0., 0., 0., 1.]))


def test_jsonl_dataset_info_cli_flag(monkeypatch, tmp_path):
    import class_weights
    import train
    import validate

    _write_jsonl(tmp_path / 'train.jsonl', [
        {'file_name': '0.png', 'labels': ['scab', 'complex']},
        {'file_name': '1.png', 'labels': ['healthy']},
    ])
    # Root sidecar has different ordering; --dataset-info overrides it
    (tmp_path / '_info.json').write_text(json.dumps({
        'label_names': ['complex', 'healthy', 'scab'],
    }), encoding='utf-8')
    custom_info = tmp_path / 'custom_info.yaml'
    custom_info.write_text('label_names:\n  - scab\n  - healthy\n  - complex\n', encoding='utf-8')

    output = tmp_path / 'stats.json'
    monkeypatch.setattr('sys.argv', [
        'class_weights.py', '--dataset', 'jsonl', '--data-dir', str(tmp_path), '--split', 'train',
        '--task', 'multilabel', '--target-key', 'labels', '--num-classes', '3',
        '--dataset-info', str(custom_info), '--output', str(output),
    ])
    class_weights.main()
    stats = json.loads(output.read_text(encoding='utf-8'))
    assert stats['class_names'] == ['scab', 'healthy', 'complex']
    assert stats['pos_counts'] == [1, 1, 1]

    # train.py and validate.py parsers accept --dataset-info
    val_args = validate.parser.parse_args(['--dataset', 'jsonl', '--dataset-info', str(custom_info)])
    assert val_args.dataset_info == str(custom_info)
    monkeypatch.setattr('sys.argv', ['train.py', '--dataset', 'jsonl', '--dataset-info', str(custom_info)])
    train_args, _ = train._parse_args()
    assert train_args.dataset_info == str(custom_info)


def test_jsonl_path_prefix_split_fallback_and_class_folder_guard(tmp_path):
    # HF root metadata.jsonl without 'split' field, organized under <split>/...
    hf_root = tmp_path / 'hf_root'
    for rel in ('train/bird/0.png', 'train/cat/1.png', 'val/cat/2.png', 'eval/bird/3.png', 'test/4.png'):
        _save_img(hf_root / rel)
    _write_jsonl(hf_root / 'metadata.jsonl', [
        {'file_name': 'train/bird/0.png', 'label': 'bird', 'weight': 1.0},
        {'file_name': 'train/cat/1.png', 'label': 'cat', 'weight': 0.5},
        {'file_name': 'val/cat/2.png', 'label': 'cat', 'weight': 0.8},
        {'file_name': 'eval/bird/3.png', 'label': 'bird', 'weight': 0.9},
        {'file_name': 'test/4.png', 'label': None, 'weight': 0.0},
    ])

    ds_train = create_dataset('jsonl', root=str(hf_root), split='train', additional_features='weight')
    assert ds_train.filenames() == [os.path.normpath(p) for p in ('train/bird/0.png', 'train/cat/1.png')]
    assert ds_train.reader.class_to_idx == {'bird': 0, 'cat': 1}
    assert [(t, w) for _, t, w in ds_train] == [(0, 1.0), (1, 0.5)]

    # Exact match beats synonyms when both 'val' and 'eval' exist; 'validation' maps to 'val'
    ds_val = create_dataset('jsonl', root=str(hf_root), split='validation', additional_features='weight')
    assert ds_val.filenames() == [os.path.normpath('val/cat/2.png')]
    assert ds_val.reader.class_to_idx == {'bird': 0, 'cat': 1}
    assert [(t, w) for _, t, w in ds_val] == [(1, 0.8)]

    ds_eval = create_dataset('jsonl', root=str(hf_root), split='eval')
    assert ds_eval.filenames() == [os.path.normpath('eval/bird/3.png')]
    assert [t for _, t in ds_eval] == [0]

    ds_test = create_dataset('jsonl', root=str(hf_root), split='testing')
    assert ds_test.filenames() == [os.path.normpath('test/4.png')]
    assert [t for _, t in ds_test] == [-1]

    # Empty split loads all records
    assert len(create_dataset('jsonl', root=str(hf_root), split='')) == 5

    # Missing split fails clearly when all top-level dirs are known split names
    two_split = tmp_path / 'two_split'
    _save_img(two_split / 'train' / '0.png')
    _save_img(two_split / 'val' / '1.png')
    _write_jsonl(two_split / 'metadata.jsonl', [
        {'file_name': 'train/0.png', 'label': 0},
        {'file_name': 'val/1.png', 'label': 1},
    ])
    with pytest.raises(ValueError, match="Split 'test' not found in image path split prefixes"):
        create_dataset('jsonl', root=str(two_split), split='test')

    # Guard: class folder literally named 'train/' alongside 'bus/' and 'car/' must NOT filter
    vehicles = tmp_path / 'vehicles'
    for rel in ('train/0.png', 'bus/1.png', 'car/2.png'):
        _save_img(vehicles / rel)
    _write_jsonl(vehicles / 'metadata.jsonl', [
        {'file_name': 'train/0.png', 'label': 'train'},
        {'file_name': 'bus/1.png', 'label': 'bus'},
        {'file_name': 'car/2.png', 'label': 'car'},
    ])
    assert len(create_dataset('jsonl', root=str(vehicles), split='train')) == 3
    assert len(create_dataset('jsonl', root=str(vehicles), split='validation')) == 3

    # Guard: mix of flat files and 'train/' subdir must NOT filter
    mixed = tmp_path / 'mixed'
    _save_img(mixed / 'train' / '0.png')
    _save_img(mixed / 'flat.png')
    _write_jsonl(mixed / 'metadata.jsonl', [
        {'file_name': 'train/0.png', 'label': 0},
        {'file_name': 'flat.png', 'label': 1},
    ])
    assert len(create_dataset('jsonl', root=str(mixed), split='train')) == 2


def test_jsonl_deterministic_class_indices_across_hash_seeds(tmp_path):
    for name in ('A.png', 'a.png', 'B.png', 'b.png', '01.png', '1.png'):
        _save_img(tmp_path / name)
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': 'b.png', 'label': 'b'},
        {'file_name': 'A.png', 'label': 'A'},
        {'file_name': '1.png', 'label': '1'},
        {'file_name': 'a.png', 'label': 'a'},
        {'file_name': 'B.png', 'label': 'B'},
        {'file_name': '01.png', 'label': '01'},
    ])

    expected = {'01': 0, '1': 1, 'A': 2, 'a': 3, 'B': 4, 'b': 5}
    code = (
        'import json; from timm.data import create_dataset; '
        f"ds = create_dataset('jsonl', root={str(tmp_path)!r}, sort=True); "
        'print(json.dumps({"c2i": ds.reader.class_to_idx, "files": ds.filenames()}))'
    )
    results = []
    for seed in ('1', '2', '42'):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.check_output([sys.executable, '-c', code], env=env, text=True)
        results.append(json.loads(out))
    for res in results:
        assert res['c2i'] == expected
        assert res['files'] == ['01.png', '1.png', 'A.png', 'a.png', 'B.png', 'b.png']


def test_jsonl_hf_readme_literal_slash_feature_aligns_splits(tmp_path):
    _save_img(tmp_path / 't.png')
    _save_img(tmp_path / 'v.png')
    _write_jsonl(tmp_path / 'train.jsonl', [{'file_name': 't.png', 'image/class/label': 'dog'}])
    _write_jsonl(tmp_path / 'val.jsonl', [{'file_name': 'v.png', 'image/class/label': 'cat'}])
    (tmp_path / 'README.md').write_text(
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

    ds_train = create_dataset('jsonl', root=str(tmp_path), split='train', target_key='image/class/label')
    ds_val = create_dataset('jsonl', root=str(tmp_path), split='validation', target_key='image/class/label')
    assert [t for _, t in ds_train] == [0]
    assert [t for _, t in ds_val] == [1]


def test_jsonl_excluded_splits_do_not_break_selected_split(tmp_path):
    # Path-prefix fallback: unlabeled test/ row missing 'label' & 'weight' must not break train
    path_root = tmp_path / 'path_split'
    _save_img(path_root / 'train' / '0.png')
    _save_img(path_root / 'test' / '1.png')
    _write_jsonl(path_root / 'metadata.jsonl', [
        {'file_name': 'train/0.png', 'label': 'cat', 'weight': 1.0},
        {'file_name': 'test/1.png'},
    ])
    ds_train = create_dataset(
        'jsonl',
        root=str(path_root),
        split='train',
        class_map={'cat': 0},
        additional_features='weight',
    )
    assert [(t, w) for _, t, w in ds_train] == [(0, 1.0)]

    # Synonym candidates: unrelated 'val' rows missing 'label' & 'weight' must not break exact 'eval'
    syn_root = tmp_path / 'syn_split'
    _save_img(syn_root / '0.png')
    _save_img(syn_root / '1.png')
    _write_jsonl(syn_root / 'metadata.jsonl', [
        {'file_name': '0.png', 'split': 'val'},
        {'file_name': '1.png', 'split': 'eval', 'label': 3, 'weight': 0.9},
    ])
    ds_eval = create_dataset('jsonl', root=str(syn_root), split='eval', additional_features='weight')
    assert [(t, w) for _, t, w in ds_eval] == [(3, 0.9)]


def test_jsonl_warns_when_single_manifest_ignores_split(tmp_path, caplog):
    _save_img(tmp_path / '0.png')
    _write_jsonl(tmp_path / 'metadata.jsonl', [{'file_name': '0.png', 'label': 0}])

    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        create_dataset('jsonl', root=str(tmp_path), split='train')
    assert any("Split 'train' was not matched" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        create_dataset('jsonl', root=str(tmp_path), split='')
    assert not caplog.records

    # No warning when split is matched via in-record field
    _write_jsonl(tmp_path / 'with_split.jsonl', [{'file_name': '0.png', 'label': 0, 'split': 'train'}])
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        create_dataset('jsonl/with_split.jsonl', root=str(tmp_path), split='train')
    assert not caplog.records


def test_jsonl_sibling_split_string_vocab_alignment_and_warning(tmp_path, caplog):
    # 1. Per-split subdirs: val missing 'cat', still aligns with train without warning
    sub_root = tmp_path / 'subdirs'
    for rel in ('train/0.png', 'train/1.png', 'train/2.png', 'validation/0.png', 'validation/1.png'):
        _save_img(sub_root / rel)
    _write_jsonl(sub_root / 'train' / 'metadata.jsonl', [
        {'file_name': '0.png', 'label': 'cat', 'tags': ['cat', 'zebra']},
        {'file_name': '1.png', 'label': 'dog', 'tags': ['dog']},
        {'file_name': '2.png', 'label': 'zebra', 'tags': []},
    ])
    _write_jsonl(sub_root / 'validation' / 'metadata.jsonl', [
        {'file_name': '0.png', 'label': 'dog', 'tags': ['dog']},
        {'file_name': '1.png', 'label': 'zebra', 'tags': ['zebra']},
    ])
    # Unrelated non-split directory must NOT be scanned
    _write_jsonl(sub_root / 'scratch' / 'metadata.jsonl', [{'file_name': 'x.png', 'label': 'aardvark'}])

    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        ds_train = create_dataset('jsonl', root=str(sub_root), split='train')
        ds_val = create_dataset('jsonl', root=str(sub_root), split='validation')
    assert not caplog.records
    assert ds_train.reader.class_to_idx == {'cat': 0, 'dog': 1, 'zebra': 2}
    assert ds_val.reader.class_to_idx == {'cat': 0, 'dog': 1, 'zebra': 2}
    assert [t for _, t in ds_train] == [0, 1, 2]
    assert [t for _, t in ds_val] == [1, 2]

    # Multi-label string lists align across sibling splits too
    ds_val_ml = create_dataset('jsonl', root=str(sub_root), split='validation', target_key='tags')
    assert ds_val_ml.reader.class_to_idx == {'cat': 0, 'dog': 1, 'zebra': 2}
    assert [t for _, t in ds_val_ml] == [[1], [2]]

    # 2. Per-split root files (train missing 'cat', val gzipped, unlabeled test.jsonl ignored)
    file_root = tmp_path / 'files'
    for i in range(4):
        _save_img(file_root / f'{i}.png')
    _write_jsonl(file_root / 'train.jsonl', [
        {'file_name': '0.png', 'label': 'dog'},
        {'file_name': '1.png', 'label': 'zebra'},
    ])
    _write_jsonl(file_root / 'val.jsonl.gz', [
        {'file_name': '2.png', 'label': 'cat'},
        {'file_name': '3.png', 'label': 'zebra'},
    ])
    _write_jsonl(file_root / 'test.jsonl', [{'file_name': '0.png'}])
    _write_jsonl(file_root / 'backup.jsonl', [{'file_name': '0.png', 'label': 'aardvark'}])

    ds_f_train = create_dataset('jsonl', root=str(file_root), split='train')
    ds_f_val = create_dataset('jsonl', root=str(file_root), split='validation')
    assert ds_f_train.reader.class_to_idx == {'cat': 0, 'dog': 1, 'zebra': 2}
    assert ds_f_val.reader.class_to_idx == {'cat': 0, 'dog': 1, 'zebra': 2}
    assert [t for _, t in ds_f_train] == [1, 2]
    assert [t for _, t in ds_f_val] == [0, 2]

    # 3. Standalone per-split manifest (no siblings) warns once
    solo_root = tmp_path / 'solo'
    _save_img(solo_root / 'val' / '0.png')
    _write_jsonl(solo_root / 'val' / 'metadata.jsonl', [{'file_name': '0.png', 'label': 'dog'}])
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        create_dataset('jsonl', root=str(solo_root), split='validation')
    assert any('no sibling split manifests' in rec.message for rec in caplog.records)

    # 4. Explicit jsonl/<file> does NOT scan siblings and warns on per-split string enumeration
    named_root = tmp_path / 'named'
    _save_img(named_root / 'train' / '0.png')
    _save_img(named_root / 'val' / '0.png')
    _write_jsonl(named_root / 'train' / 'custom.jsonl', [{'file_name': '0.png', 'label': 'cat'}])
    _write_jsonl(named_root / 'val' / 'custom.jsonl', [{'file_name': '0.png', 'label': 'dog'}])
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='timm.data.readers.reader_image_jsonl'):
        ds_named = create_dataset('jsonl/custom.jsonl', root=str(named_root), split='val')
    assert ds_named.reader.class_to_idx == {'dog': 0}
    assert any('no sibling split manifests' in rec.message for rec in caplog.records)

    # 5. Integer per-split manifests never open sibling files
    int_root = tmp_path / 'ints'
    _save_img(int_root / 'train' / '0.png')
    _write_jsonl(int_root / 'train' / 'metadata.jsonl', [{'file_name': '0.png', 'label': 5}])
    (int_root / 'val').mkdir()
    (int_root / 'val' / 'metadata.jsonl').write_text('{corrupt json\n', encoding='utf-8')
    ds_int = create_dataset('jsonl', root=str(int_root), split='train')
    assert [t for _, t in ds_int] == [5] and ds_int.reader.class_to_idx == {}


def test_jsonl_utf8_bom_and_exact_bad_utf8_line_number(tmp_path):
    _save_img(tmp_path / '0.png')
    # UTF-8 BOM at start of manifest (including before a blank first line) is accepted cleanly
    (tmp_path / 'bom.jsonl').write_bytes(b'\xef\xbb\xbf{"file_name": "0.png", "label": 3}\n')
    ds = create_dataset('jsonl/bom.jsonl', root=str(tmp_path), split='')
    assert [t for _, t in ds] == [3]

    (tmp_path / 'bom_blank.jsonl').write_bytes(b'\xef\xbb\xbf\r\n{"file_name": "0.png", "label": 4}\n')
    ds_blank = create_dataset('jsonl/bom_blank.jsonl', root=str(tmp_path), split='')
    assert [t for _, t in ds_blank] == [4]

    # Invalid UTF-8 byte beyond the 8 KB buffer boundary reports the exact line number
    valid_line = b'{"file_name": "0.png", "label": 0}\n'
    (tmp_path / 'bad_utf8.jsonl').write_bytes(valid_line * 500 + b'{"file_name": "0.png", "label": "\x80"}\n')
    with pytest.raises(ValueError, match='line 501'):
        create_dataset('jsonl/bad_utf8.jsonl', root=str(tmp_path), split='')


def test_jsonl_unlabeled_mode_floats_class_map_errors_and_multifield_info(tmp_path):
    from timm.data import dataset_info_from_dataset, dataset_info_to_label_config

    _save_img(tmp_path / '0.png')
    _save_img(tmp_path / '1.png')

    # 1. Omitting 'target' from columns skips target reading, root _info.json, class_map, and sibling scans
    _write_jsonl(tmp_path / 'unlabeled.jsonl', [
        {'file_name': '0.png'},
        {'file_name': '1.png', 'label': {'nested_unused': 1}},
    ])
    (tmp_path / '_info.json').write_text(json.dumps({'label_names': ['only_a']}), encoding='utf-8')
    with pytest.raises(ValueError, match="Target key 'label' not found at line 1"):
        create_dataset('jsonl/unlabeled.jsonl', root=str(tmp_path), split='')
    ds_unlab = create_dataset(
        'jsonl/unlabeled.jsonl', root=str(tmp_path), split='',
        columns=('input', 'filename'), class_map={'only_a': 0},
    )
    assert [r['filename'] for r in ds_unlab] == ['0.png', '1.png']
    assert ds_unlab.reader.class_to_idx == {} and ds_unlab.reader.dataset_info is None
    with pytest.raises(ValueError, match="'target' is omitted from columns"):
        create_dataset(
            'jsonl/unlabeled.jsonl', root=str(tmp_path), split='',
            columns=('input',), dataset_info={'label_names': ['a']},
        )
    (tmp_path / '_info.json').unlink()

    # Sibling corrupt/large train manifest is never opened when 'target' is omitted from columns
    sib_root = tmp_path / 'sib_unlabeled'
    _save_img(sib_root / 'val' / '0.png')
    _write_jsonl(sib_root / 'val' / 'metadata.jsonl', [{'file_name': '0.png', 'label': 'unseen_cls'}])
    (sib_root / 'train').mkdir(parents=True)
    (sib_root / 'train' / 'metadata.jsonl').write_text('{corrupt sibling\n', encoding='utf-8')
    ds_sib_unlab = create_dataset('jsonl', root=str(sib_root), split='validation', columns=('input', 'filename'))
    assert [r['filename'] for r in ds_sib_unlab] == ['0.png']

    # 2. Scalar and list integral floats cast to int; non-integral / invalid list elements raise with line no
    _write_jsonl(tmp_path / 'int_float.jsonl', [
        {'file_name': '0.png', 'label': 3.0, 'labels': [0.0, 3.0]},
        {'file_name': '1.png', 'label': 0.0, 'labels': []},
    ])
    ds_f = create_dataset('jsonl/int_float.jsonl', root=str(tmp_path), split='', class_map={'3': 1, '0': 0})
    assert [t for _, t in ds_f] == [1, 0] and all(type(t) is int for t in ds_f.reader.iter_targets())

    ds_fl = create_dataset(
        'jsonl/int_float.jsonl', root=str(tmp_path), split='',
        target_key='labels', class_map={'3': 1, '0': 2}, target_transform=MultiLabelTarget(4),
    )
    torch.testing.assert_close(ds_fl[0][1], torch.tensor([0., 1., 1., 0.]))
    torch.testing.assert_close(ds_fl[1][1], torch.zeros(4))

    for name, raw_line, pattern in (
        ('frac.jsonl', '{"file_name": "0.png", "label": 1.5}\n', r'Non-integer float target .* line 1'),
        ('nan.jsonl', '{"file_name": "0.png", "label": NaN}\n', r'Non-integer float target .* line 1'),
        ('inf.jsonl', '{"file_name": "0.png", "label": Infinity}\n', r'Non-integer float target .* line 1'),
        ('list_frac.jsonl', '{"file_name": "0.png", "label": [1.5]}\n', r'Non-integer float target .* line 1'),
        ('list_bool.jsonl', '{"file_name": "0.png", "label": [true]}\n', r'Boolean target in index list .* line 1'),
        ('list_null.jsonl', '{"file_name": "0.png", "label": [null]}\n', r'Unsupported target element .* line 1'),
        ('list_nested.jsonl', '{"file_name": "0.png", "label": [[0, 1]]}\n', r'Unsupported target element .* line 1'),
    ):
        (tmp_path / name).write_text(raw_line, encoding='utf-8')
        with pytest.raises(ValueError, match=pattern):
            create_dataset(f'jsonl/{name}', root=str(tmp_path), split='')

    # 3. Missing label in class_map raises ValueError with line number and manifest path (scalar & multi-field)
    _write_jsonl(tmp_path / 'missing_cm.jsonl', [
        {'file_name': '0.png', 'label': 'cat'},
        {'file_name': '1.png', 'label': 'zebra'},
    ])
    with pytest.raises(ValueError, match=r"'zebra'.*line 2.*missing_cm\.jsonl.*class_map"):
        create_dataset('jsonl/missing_cm.jsonl', root=str(tmp_path), split='', class_map={'cat': 0})

    _write_jsonl(tmp_path / 'missing_mf.jsonl', [{'file_name': '0.png', 'person': 0, 'dark': 1}])
    with pytest.raises(ValueError, match=r"'dark'.*line 1.*missing_mf\.jsonl.*class_map"):
        create_dataset(
            'jsonl/missing_mf.jsonl', root=str(tmp_path), split='',
            target_key='person,dark', class_map={'person': 0},
        )

    # 4. --dataset-info is validated and carries descriptions for multi-field target_key
    with pytest.raises(FileNotFoundError):
        create_dataset(
            'jsonl/missing_mf.jsonl', root=str(tmp_path), split='',
            target_key='person,dark', dataset_info='does_not_exist.json',
        )
    mf_info = tmp_path / 'mf_info.json'
    mf_info.write_text(json.dumps({
        'label_names': ['person', 'dark'],
        'label_descriptions': {'person': 'Contains a person', 'dark': 'Dark scene'},
    }), encoding='utf-8')
    ds_mf_info = create_dataset(
        'jsonl/missing_mf.jsonl', root=str(tmp_path), split='',
        target_key='person,dark', dataset_info=str(mf_info),
    )
    exported = dataset_info_to_label_config(dataset_info_from_dataset(ds_mf_info, num_classes=2))
    assert exported == {
        'label_names': ['person', 'dark'],
        'label_descriptions': {'person': 'Contains a person', 'dark': 'Dark scene'},
    }

    # Unrelated auto-discovered _info.json is not attached to multi-field readers
    unrel_dir = tmp_path / 'unrel_mf'
    unrel_dir.mkdir()
    _save_img(unrel_dir / '0.png')
    _write_jsonl(unrel_dir / 'metadata.jsonl', [{'file_name': '0.png', 'person': 1, 'dark': 0}])
    (unrel_dir / '_info.json').write_text(json.dumps({'label_names': ['cat', 'dog', 'bird']}), encoding='utf-8')
    ds_unrel = create_dataset('jsonl', root=str(unrel_dir), split='', target_key='person,dark')
    assert ds_unrel.reader.dataset_info is None

    # Digit-string JSONL targets keep their names after a swap remap, whereas numeric targets skip export
    _write_jsonl(tmp_path / 'digit_str.jsonl', [
        {'file_name': '0.png', 'label': '0'},
        {'file_name': '1.png', 'label': '1'},
    ])
    ds_digit_str = create_dataset('jsonl/digit_str.jsonl', root=str(tmp_path), split='', class_map={'0': 1, '1': 0})
    assert [t for _, t in ds_digit_str] == [1, 0]
    assert dataset_info_to_label_config(dataset_info_from_dataset(ds_digit_str, num_classes=2)) == {
        'label_names': ['1', '0'],
    }
    _write_jsonl(tmp_path / 'digit_int.jsonl', [
        {'file_name': '0.png', 'label': 0},
        {'file_name': '1.png', 'label': 1},
    ])
    ds_digit_int = create_dataset('jsonl/digit_int.jsonl', root=str(tmp_path), split='', class_map={'0': 1, '1': 0})
    assert [t for _, t in ds_digit_int] == [1, 0]
    assert dataset_info_from_dataset(ds_digit_int, num_classes=2) is None


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_inference_jsonl_dataset_info_multilabel_and_local_export(monkeypatch, tmp_path):
    pytest.importorskip('pandas')
    import timm
    from timm.models._hub import save_for_hf
    import inference

    # JSONL val manifest with mixed/unlabeled/OOD records and a root _info.json that should NOT block inference
    ds_dir = tmp_path / 'ds'
    _save_img(ds_dir / 'val' / 'a.png')
    _save_img(ds_dir / 'val' / 'b.png')
    _write_jsonl(ds_dir / 'val' / 'metadata.jsonl', [
        {'file_name': 'a.png'},
        {'file_name': 'b.png', 'label': 'ood_unseen_label'},
    ])
    (ds_dir / '_info.json').write_text(json.dumps({'label_names': ['stale_only']}), encoding='utf-8')

    model = timm.create_model('resnet10t', pretrained=False, num_classes=4)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor([-4.0, 2.0, -4.0, 1.0]))
    ckpt = tmp_path / 'model_best.pth'
    torch.save(model.state_dict(), ckpt)

    # HF README.md whose single ClassLabel feature is named 'labels' (bee-dataset style) works without --target-key
    readme = tmp_path / 'README.md'
    readme.write_text(
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        '    - name: image\n'
        '      dtype: image\n'
        '    - name: labels\n'
        '      list:\n'
        '        class_label:\n'
        '          names:\n'
        "            '0': cooling\n"
        "            '1': pollen\n"
        "            '2': varroa\n"
        "            '3': wasps\n"
        '---\n',
        encoding='utf-8',
    )
    out_dir = tmp_path / 'out'
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', 'resnet10t', '--num-classes', '4', '--checkpoint', str(ckpt),
        '--dataset-info', str(readme), '--task', 'multilabel', '--multilabel-threshold', '0.5',
        '--device', 'cpu', '--workers', '0', '--results-dir', str(out_dir),
        '--results-file', 'pred', '--results-format', 'json', '--no-console-results',
    ])
    inference.main()
    preds = json.loads((out_dir / 'pred.json').read_text(encoding='utf-8'))
    assert preds['a.png']['label'] == ['pollen', 'wasps']
    assert len(preds['a.png']['prob']) == 2 and preds['a.png']['prob'][0] > preds['a.png']['prob'][1] > 0.5

    # Single matching multilabel class (--topk 1) still formats as a 1-element list, while --topk 0 emits full vectors
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', 'resnet10t', '--num-classes', '4', '--checkpoint', str(ckpt),
        '--dataset-info', str(readme), '--task', 'multilabel', '--topk', '1', '--include-index',
        '--device', 'cpu', '--workers', '0', '--results-dir', str(out_dir),
        '--results-file', 'ml_one', '--results-format', 'json', '--no-console-results',
    ])
    inference.main()
    ml_one = json.loads((out_dir / 'ml_one.json').read_text(encoding='utf-8'))
    assert ml_one['a.png']['index'] == [1] and ml_one['a.png']['label'] == ['pollen']

    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', 'resnet10t', '--num-classes', '4', '--checkpoint', str(ckpt),
        '--task', 'multilabel', '--topk', '0', '--output-type', 'logit', '--results-separate-col',
        '--device', 'cpu', '--workers', '0', '--results-dir', str(out_dir),
        '--results-file', 'ml_dense', '--results-format', 'json', '--no-console-results',
    ])
    inference.main()
    ml_dense = json.loads((out_dir / 'ml_dense.json').read_text(encoding='utf-8'))
    assert [ml_dense['a.png'][f'logit_{i}'] for i in range(4)] == [-4.0, 2.0, -4.0, 1.0]

    # 1-logit model with --topk 0 preserves a 1-element vector [0.5] instead of squeezing to a scalar
    model_bin = timm.create_model('resnet10t', pretrained=False, num_classes=1)
    with torch.no_grad():
        model_bin.fc.weight.zero_()
        model_bin.fc.bias.zero_()
    ckpt_bin = tmp_path / 'model_bin.pth'
    torch.save(model_bin.state_dict(), ckpt_bin)
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', 'resnet10t', '--num-classes', '1', '--checkpoint', str(ckpt_bin),
        '--task', 'multilabel', '--topk', '0', '--device', 'cpu', '--workers', '0',
        '--results-dir', str(out_dir), '--results-file', 'bin_vec', '--results-format', 'json',
        '--no-console-results',
    ])
    inference.main()
    bin_vec = json.loads((out_dir / 'bin_vec.json').read_text(encoding='utf-8'))
    assert bin_vec['a.png'] == {'prob': [0.5]}

    # Exported local-dir model carries label_names in config.json with no --dataset-info flag needed (top-1 scalar)
    export_dir = tmp_path / 'exported'
    save_for_hf(model, str(export_dir), safe_serialization=False, dataset_info=str(readme))
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', f'local-dir:{export_dir}', '--device', 'cpu', '--workers', '0',
        '--results-dir', str(out_dir), '--results-file', 'cls_pred', '--results-format', 'json',
        '--exclude-output', '--no-console-results',
    ])
    inference.main()
    cls_preds = json.loads((out_dir / 'cls_pred.json').read_text(encoding='utf-8'))
    assert cls_preds['a.png'] == {'label': 'pollen'}

    # Overriding --num-classes 2 on a 4-class exported model ignores stale pretrained_cfg['label_names']
    # and automatically falls back to reporting numeric class index under --exclude-output
    model_two = timm.create_model(f'local-dir:{export_dir}', pretrained=True, num_classes=2)
    with torch.no_grad():
        model_two.fc.weight.zero_()
        model_two.fc.bias.copy_(torch.tensor([-2.0, 3.0]))
    monkeypatch.setattr(inference, 'create_model', lambda *a, **kw: model_two)
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(ds_dir), '--split', 'validation',
        '--model', f'local-dir:{export_dir}', '--num-classes', '2', '--device', 'cpu', '--workers', '0',
        '--results-dir', str(out_dir), '--results-file', 'override_nc', '--results-format', 'json',
        '--exclude-output', '--no-console-results',
    ])
    inference.main()
    override_preds = json.loads((out_dir / 'override_nc.json').read_text(encoding='utf-8'))
    assert override_preds['a.png'] == {'index': 1}

    # Unrequested 'file_name' values (null / absolute path) do not fail target-only or explicit filename_key reads
    unused_fn_dir = tmp_path / 'unused_fn'
    _write_jsonl(unused_fn_dir / 'metadata.jsonl', [
        {'file_name': None, 'id': 'row_a', 'label': 'cat'},
        {'file_name': '/abs/outside.jpg', 'id': 'row_b', 'label': 'dog'},
    ])
    assert [r['target'] for r in create_dataset('jsonl', root=str(unused_fn_dir), split='', columns=('target',))] == [
        0, 1,
    ]
    assert [
        r['filename'] for r in create_dataset(
            'jsonl', root=str(unused_fn_dir), split='', columns=('filename',), filename_key='id',
        )
    ] == ['row_a', 'row_b']


@pytest.mark.parametrize('workers', [0, 2])
@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_inference_jsonl_prediction_id_alignment(monkeypatch, tmp_path, workers):
    pytest.importorskip('pandas')
    import inference
    from timm.data import ImageDataset

    class ColorModel(torch.nn.Module):
        num_classes = 3
        pretrained_cfg = {}

        def forward(self, images):
            return images.mean(dim=(2, 3))

    _save_img(tmp_path / 'red.png', color=(255, 0, 0))
    _save_img(tmp_path / 'green.png', color=(0, 255, 0))
    (tmp_path / 'bad.png').write_bytes(b'broken image')
    _write_jsonl(tmp_path / 'metadata.jsonl', [
        {'file_name': 'red.png', 'id': 'sample-z'},
        {'file_name': 'bad.png', 'id': 'sample-x'},
        {'file_name': 'green.png', 'id': 'sample-a'},
    ])

    def no_second_pass(*args, **kwargs):
        pytest.fail('Inference must obtain IDs from the same pass as images')

    monkeypatch.setattr(ImageDataset, 'filenames', no_second_pass)
    monkeypatch.setattr(inference, 'create_model', lambda *args, **kwargs: ColorModel())
    monkeypatch.setattr(sys, 'argv', [
        'inference.py', '--dataset', 'jsonl', '--data-dir', str(tmp_path), '--split', '',
        '--filename-key', 'id', '--model', 'resnet10t', '--num-classes', '3',
        '--img-size', '8', '--mean', '0', '0', '0', '--std', '1', '1', '1',
        '--workers', str(workers), '--batch-size', '2', '--device', 'cpu',
        '--topk', '0', '--output-type', 'logit', '--label-type', 'none',
        '--results-dir', str(tmp_path), '--results-file', 'pred', '--results-format', 'json-records',
        '--no-console-results',
    ])
    inference.main()
    rows = [json.loads(line) for line in (tmp_path / 'pred.json').read_text(encoding='utf-8').splitlines()]
    assert [row['filename'] for row in rows] == ['sample-z', 'sample-a', 'sample-a']
    torch.testing.assert_close(
        torch.tensor([row['logit'] for row in rows]),
        torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.]]),
    )
