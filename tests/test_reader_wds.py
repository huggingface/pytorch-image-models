import io
import json
import tarfile

import pytest
import torch
from PIL import Image

from timm.data import MultiLabelTarget, create_dataset

pytest.importorskip('webdataset')

LABELS = [[5, 1, 0], [2], [], [4], [1, 5], [3], [0, 3], [2]]


def _add_member(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def wds_root(tmp_path):
    """Two shards of four samples for a 'validation' split with .cls and .json, and a 'nojson' split without."""
    image = io.BytesIO()
    Image.new('RGB', (12, 12), color=(80, 120, 160)).save(image, format='JPEG')
    splits = {}
    for split, with_json in (('validation', True), ('nojson', False)):
        filenames = []
        for shard in range(2):
            filenames.append(f'{split}-{shard:06d}.tar')
            with tarfile.open(tmp_path / filenames[-1], 'w') as tar:
                for i in range(4):
                    idx = shard * 4 + i
                    _add_member(tar, f'{idx:06d}.jpg', image.getvalue())
                    _add_member(tar, f'{idx:06d}.cls', str(idx % 6).encode())
                    if with_json:
                        meta = {'labels': LABELS[idx], 'alt': -1 if idx == 3 else idx % 2, 'cls': (idx + 1) % 6,
                                'person': idx % 2, 'dark': idx >= 4, 'output': {'pollen': float(idx % 3 == 0)},
                                'multihot': [int(c in LABELS[idx]) for c in range(6)],
                                'boxes': [{'category': c, 'area': 1} for c in LABELS[idx]]}
                        _add_member(tar, f'{idx:06d}.json', json.dumps(meta).encode())
        splits[split] = dict(name=split, num_samples=8, filenames=filenames, shard_lengths=[4, 4])
    splits['alt'] = dict(splits['validation'], name='alt', alt_label='alt')
    (tmp_path / '_info.json').write_text(json.dumps({'splits': splits}))
    return str(tmp_path)


def test_wds_cls_file_is_the_default_target(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation')
    assert [target for _, target in dataset] == [i % 6 for i in range(8)]
    # any explicit target key, including 'cls', comes from the json sidecar rather than the .cls file
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='cls')
    assert [target for _, target in dataset] == [(i + 1) % 6 for i in range(8)]
    # omitting 'target' from columns skips both .cls and .json targets for unlabeled shards
    dataset = create_dataset('wds/', root=wds_root, split='nojson', columns=('input', 'filename'))
    assert len(list(dataset)) == 8


def test_wds_alt_label_from_info_skips_negative(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='alt')
    assert [target for _, target in dataset] == [i % 2 for i in range(8) if i != 3]


def test_wds_target_key_reads_multilabel_lists_from_json(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='labels')
    assert [target for _, target in dataset] == LABELS

    dataset = create_dataset(
        'wds/', root=wds_root, split='validation', target_key='labels', target_transform=MultiLabelTarget(6))
    targets = torch.stack([target for _, target in dataset])
    torch.testing.assert_close(targets, torch.stack([MultiLabelTarget(6)(labels) for labels in LABELS]))

    dataset = create_dataset(
        'wds/', root=wds_root, split='validation', target_key='labels', class_map={i: 5 - i for i in range(6)})
    assert next(iter(dataset))[1] == [0, 4, 5]


def test_wds_target_key_overrides_alt_label(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='alt', target_key='labels')
    assert [target for _, target in dataset] == LABELS


def test_wds_multi_field_binary_targets(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='person,dark')
    assert dataset.reader.class_to_idx == {'person': 0, 'dark': 1}
    assert [target for _, target in dataset] == [[], [0], [], [0], [1], [0, 1], [1], [0, 1]]
    dataset = create_dataset(
        'wds/', root=wds_root, split='validation', target_key='person,dark', class_map={'person': 1, 'dark': 0})
    assert [target for _, target in dataset][5] == [1, 0]
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='person,nope')
    with pytest.raises(ValueError, match='not found'):
        list(dataset)
    # '/' paths into the sidecar, for multi-field and single targets
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='output/pollen,person')
    assert [target for _, target in dataset] == [[0], [1], [], [0, 1], [], [1], [0], [1]]
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='output/pollen')
    assert [target for _, target in dataset] == [1, 0, 0, 1, 0, 0, 1, 0]
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='output/nope')
    with pytest.raises(ValueError, match='not found'):
        list(dataset)


def test_wds_multihot_target_format(wds_root):
    expected = torch.stack([MultiLabelTarget(6)(labels) for labels in LABELS])
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='multihot',
                             target_format='multihot', target_transform=MultiLabelTarget(6, dense=True))
    torch.testing.assert_close(torch.stack([target for _, target in dataset]), expected)
    # lists pass through untouched in the default indices mode, so an int multi-hot reads as indices
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='multihot')
    assert next(iter(dataset))[1] == [1, 1, 0, 0, 0, 1]
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='multihot',
                             target_format='multihot', class_map={i: 5 - i for i in range(6)})
    assert next(iter(dataset))[1] == [1., 0., 0., 0., 1., 1.]


def test_wds_path_into_json_array_of_objects(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='boxes/category')
    assert [target for _, target in dataset] == LABELS
    dataset = create_dataset('wds/', root=wds_root, split='validation', target_key='boxes/nope')
    with pytest.raises(ValueError, match='not found'):
        list(dataset)


@pytest.mark.parametrize('split,target_key,match', [
    ('validation', 'missing', 'not found'),
    ('nojson', 'labels', 'json sidecar'),
])
def test_wds_target_key_errors_are_not_swallowed(wds_root, split, target_key, match):
    dataset = create_dataset('wds/', root=wds_root, split=split, target_key=target_key)
    with pytest.raises(ValueError, match=match):
        list(dataset)


def test_wds_zero_loader_workers_keeps_length(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation')
    dataset.set_loader_cfg(num_workers=0)
    assert len(dataset) == 8


def test_wds_unsized_shard_stream(wds_root):
    dataset = create_dataset('wds/', root=wds_root, split='validation-{000000..000001}.tar', columns=('filename',))
    with pytest.raises(TypeError):
        len(dataset)
    assert [sample['filename'] for sample in dataset] == [f'{i:06d}' for i in range(8)]


def _write_info(root, filename):
    info = {'splits': {'train': {'name': 'train', 'num_samples': 1, 'filenames': [filename], 'shard_lengths': [1]}}}
    (root / '_info.json').write_text(json.dumps(info))


def test_wds_info_rejects_unsafe_shard_filenames(tmp_path):
    bad_names = (
        'pipe:echo pwned', 'https://example.com/a.tar', '/etc/passwd', '../escape.tar', 'sub/../../a.tar',
        '..\\escape.tar', '\\images\\train.tar', 'C:\\a.tar', 'C:a.tar', '\\\\server\\share\\a.tar',
    )
    for bad in bad_names:
        _write_info(tmp_path, bad)
        with pytest.raises(ValueError, match='relative path'):
            create_dataset('wds/', root=str(tmp_path), split='train')


def test_wds_info_shard_filename_chars_depend_on_root(tmp_path):
    # a local root is opened as a file, any relative name is fine
    _write_info(tmp_path, "my shard (1); it's.tar")
    dataset = create_dataset('wds/', root=tmp_path, split='train')
    assert dataset.reader.split_info.filenames == ("my shard (1); it's.tar",)

    # a remote / pipe root passes the joined name to a shell
    marker = tmp_path / 'marker'
    pipe_root = f'pipe:cat {tmp_path}'
    bad_names = (
        f'a.tar; touch {marker}', f'a.tar$(touch {marker})', "a.tar'; id; '", 'a b.tar', 'a.tar|sh', '%PATH%.tar',
    )
    for bad in bad_names:
        _write_info(tmp_path, bad)
        with pytest.raises(ValueError, match='not allowed when the dataset root is a remote or pipe URL') as exc:
            create_dataset('wds/', root=pipe_root, split='train')
        assert pipe_root not in str(exc.value)  # the root may carry credentials
    assert not marker.exists()

    _write_info(tmp_path, 'sub/train-0000_a+b@1.tar')
    dataset = create_dataset('wds/', root=pipe_root, split='train')
    assert dataset.reader.split_info.filenames == ('sub/train-0000_a+b@1.tar',)


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_wds_columns_precedence_and_multishard_inference(tmp_path, monkeypatch):
    shard_dir = tmp_path / 'wds_cols'
    shard_dir.mkdir()
    filenames = []
    for shard in range(2):
        shard_name = f'val-{shard:06d}.tar'
        filenames.append(shard_name)
        with tarfile.open(shard_dir / shard_name, 'w') as tar:
            for j in range(4):
                idx = shard * 4 + j
                key = f'cam-{shard}/{idx:04d}'
                buf = io.BytesIO()
                Image.new('RGB', (8, 8), color=(idx * 25, idx * 25, idx * 25)).save(buf, format='PNG')
                _add_member(tar, f'{key}.png', buf.getvalue())
                # Both .txt member and .json 'txt' key exist; .json wins, while 'note' only exists as .note tar member
                _add_member(tar, f'{key}.txt', f'tar-txt-{idx}'.encode('utf-8'))
                _add_member(tar, f'{key}.note', f'tar-note-{idx}'.encode('utf-8'))
                meta = {'txt': f'json-txt-{idx}', 'meta': {'id': idx}}
                _add_member(tar, f'{key}.json', json.dumps(meta).encode('utf-8'))
    (shard_dir / '_info.json').write_text(json.dumps({
        'splits': {
            'validation': {'name': 'validation', 'num_samples': 8, 'filenames': filenames, 'shard_lengths': [4, 4]},
        },
    }))

    # Native 'filename' uses __key__ verbatim (preserving '/'); .json beats tar member on collision; tar member works
    ds_cols = create_dataset(
        'wds/', root=str(shard_dir), split='validation', input_key='png',
        columns=('input', 'filename', 'txt', 'note'), filename_basename=True,
    )
    rows = list(ds_cols)
    assert [r['filename'] for r in rows] == [f'cam-{i // 4}/{i:04d}' for i in range(8)]
    assert [r['txt'] for r in rows] == [f'json-txt-{i}' for i in range(8)]
    assert [r['note'] for r in rows] == [f'tar-note-{i}' for i in range(8)]

    # Explicit filename_key reads nested json (including integer 0 -> '0')
    ds_fk = create_dataset(
        'wds/', root=str(shard_dir), split='validation', input_key='png',
        columns=('filename',), filename_key='meta/id',
    )
    assert [r['filename'] for r in ds_fk] == [str(i) for i in range(8)]

    # columns=('input', 'target') skips filename/extra-column resolution in _decode
    ds_pair = create_dataset(
        'wds/', root=str(shard_dir), split='validation', input_key='png',
        target_key='meta/id', columns=('input', 'target'),
    )
    assert [r['target'] for r in ds_pair] == list(range(8))

    # Legacy filenames() emits FutureWarning and retains its historical .JPEG suffix
    ds_leg = create_dataset('wds/', root=str(shard_dir), split='validation', input_key='png', columns=('input',))
    with pytest.warns(FutureWarning, match='deprecated'):
        assert ds_leg.filenames() == [f'cam-{i // 4}/{i:04d}.JPEG' for i in range(8)]

    # Metadata-only columns=('filename',) skips image decode even when .jpg bytes are corrupt
    bad_dir = tmp_path / 'wds_bad_img'
    bad_dir.mkdir()
    with tarfile.open(bad_dir / 's-000000.tar', 'w') as tar:
        _add_member(tar, 'sample_a.jpg', b'corrupt-bytes')
    (bad_dir / '_info.json').write_text(json.dumps({
        'splits': {
            'validation': {'name': 'validation', 'num_samples': 1, 'filenames': ['s-000000.tar'], 'shard_lengths': [1]},
        },
    }))
    assert list(create_dataset('wds/', root=str(bad_dir), split='validation', columns=('filename',))) == [
        {'filename': 'sample_a'},
    ]

    # End-to-end 2-shard --workers 2 inference.py single-pass check
    pytest.importorskip('pandas')
    import inference
    from timm.data.readers.reader_wds import ReaderWds

    class _PixelModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = 1
            self.fc = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.fc.weight.fill_(1.0)
            self.pretrained_cfg = dict(
                input_size=(3, 8, 8), mean=(0., 0., 0.), std=(1., 1., 1.),
                interpolation='nearest', crop_pct=1.0,
            )

        def forward(self, x):
            return self.fc(x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1) * 255.0)

    monkeypatch.setattr(inference, 'create_model', lambda *a, **kw: _PixelModel())
    monkeypatch.setattr(
        ReaderWds, 'filenames',
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError('filenames() must not be called')),
    )
    out_dir = tmp_path / 'wds_out'
    monkeypatch.setattr('sys.argv', [
        'inference.py', '--dataset', 'wds/', '--data-dir', str(shard_dir), '--split', 'validation',
        '--input-key', 'png', '--workers', '2', '--batch-size', '2', '--device', 'cpu',
        '--output-type', 'logit', '--topk', '0', '--label-type', 'none',
        '--results-dir', str(out_dir), '--results-file', 'preds', '--results-format', 'json',
        '--no-console-results',
    ])
    inference.main()
    exported = json.loads((out_dir / 'preds.json').read_text(encoding='utf-8'))
    assert len(exported) == 8
    assert set(exported.keys()) == {f'cam-{i // 4}/{i:04d}' for i in range(8)}
    for i in range(8):
        assert exported[f'cam-{i // 4}/{i:04d}']['logit'] == pytest.approx([i * 25.0], abs=1e-3)


def test_wds_malformed_json_sidecar_and_positional_signature(tmp_path, wds_root):
    from timm.data.readers.reader_wds import ReaderWds

    # 1. Malformed JSON sidecar raises a non-ignored error (with __key__) when JSON is needed, instead of dropping row
    bad_json_dir = tmp_path / 'wds_bad_json'
    bad_json_dir.mkdir()
    img_buf = io.BytesIO()
    Image.new('RGB', (6, 6)).save(img_buf, format='JPEG')
    with tarfile.open(bad_json_dir / 's-000000.tar', 'w') as tar:
        for i in range(3):
            _add_member(tar, f'row_{i}.jpg', img_buf.getvalue())
            payload = b'{malformed' if i == 1 else json.dumps({'sample_id': str(i), 'label': i}).encode('utf-8')
            _add_member(tar, f'row_{i}.json', payload)
    (bad_json_dir / '_info.json').write_text(json.dumps({
        'splits': {
            'validation': {'name': 'validation', 'num_samples': 3, 'filenames': ['s-000000.tar'], 'shard_lengths': [3]},
        },
    }))

    for kwargs in (
            dict(columns=('filename',), filename_key='sample_id'),
            dict(columns=('input', 'sample_id')),
            dict(target_key='label'),
    ):
        ds_bad = create_dataset('wds/', root=str(bad_json_dir), split='validation', **kwargs)
        with pytest.raises(ValueError, match="invalid json sidecar in sample 'row_1'"):
            list(ds_bad)

    # Native __key__ filename mode does not need the JSON sidecar, so all 3 rows succeed
    ds_native = create_dataset('wds/', root=str(bad_json_dir), split='validation', columns=('input', 'filename'))
    assert [r['filename'] for r in ds_native] == ['row_0', 'row_1', 'row_2']

    # 2. Positional ReaderWds(..., filename_key) preserves tuple mode instead of binding filename_key to columns
    r_pos = ReaderWds(
        wds_root, None, 'validation', False, None, 1, 0, 42, None, 'jpg;png;webp', 'RGB', None, None, '', 'filename',
    )
    assert r_pos.columns is None
    assert r_pos.filename_key == 'filename'
    first_item = next(iter(r_pos))
    assert isinstance(first_item, tuple) and len(first_item) == 2


def test_wds_string_targets_and_zero_num_samples(tmp_path):
    img_buf = io.BytesIO()
    Image.new('RGB', (6, 6)).save(img_buf, format='JPEG')
    str_dir = tmp_path / 'wds_str_target'
    str_dir.mkdir()
    with tarfile.open(str_dir / 's-000000.tar', 'w') as tar:
        for i, species in enumerate(('dog', 'cat')):
            _add_member(tar, f's_{i}.jpg', img_buf.getvalue())
            _add_member(tar, f's_{i}.json', json.dumps({'species': species}).encode('utf-8'))
    (str_dir / '_info.json').write_text(json.dumps({
        'splits': {
            'validation': {'name': 'validation', 'num_samples': 0, 'filenames': ['s-000000.tar'], 'shard_lengths': [0]},
        },
    }))

    # num_samples=0 in _info.json normalizes to None (unsized in eval, rejected in train)
    ds_str = create_dataset(
        'wds/', root=str(str_dir), split='validation', target_key='species', class_map={'cat': 1, 'dog': 0},
    )
    with pytest.raises(TypeError):
        len(ds_str)
    assert [t for _, t in ds_str] == [0, 1]
    with pytest.raises(RuntimeError, match='num_samples'):
        create_dataset('wds/', root=str(str_dir), split='validation', is_training=True)

    # Without class_map, string target raises WdsTargetKeyError (ValueError) instead of being swallowed
    ds_no_map = create_dataset('wds/', root=str(str_dir), split='validation', target_key='species')
    with pytest.raises(ValueError, match="invalid target 'dog'"):
        list(ds_no_map)

    # Unmapped string target raises ValueError with key and class_map context
    ds_partial_map = create_dataset(
        'wds/', root=str(str_dir), split='validation', target_key='species', class_map={'cat': 0},
    )
    with pytest.raises(ValueError, match=r"Label 'dog' for key 'species'.*not found in class_map"):
        list(ds_partial_map)


def test_wds_repeats_and_worker_shard_guard(wds_root):
    ds_rep = create_dataset('wds/', root=wds_root, split='validation', repeats=2)
    assert len(ds_rep) == 16
    assert len(list(ds_rep)) == 16
    ds_few_shards = create_dataset('wds/', root=wds_root, split='validation', is_training=True, batch_size=2)
    ds_few_shards.set_loader_cfg(num_workers=4)  # 2 shards < 4 workers
    with pytest.raises(RuntimeError, match='receive no shards'):
        next(iter(ds_few_shards))


def test_wds_negative_json_target_preserves_epoch_length(tmp_path):
    img_buf = io.BytesIO()
    Image.new('RGB', (6, 6)).save(img_buf, format='JPEG')
    skip_dir = tmp_path / 'wds_quoted_skip'
    skip_dir.mkdir()
    with tarfile.open(skip_dir / 's-000000.tar', 'w') as tar:
        for i, lbl in enumerate(('0', '-1', '1')):
            _add_member(tar, f'q_{i}.jpg', img_buf.getvalue())
            _add_member(tar, f'q_{i}.json', json.dumps({'label': lbl}).encode('utf-8'))
    (skip_dir / '_info.json').write_text(json.dumps({
        'splits': {'train': {'name': 'train', 'num_samples': 3, 'filenames': ['s-000000.tar'], 'shard_lengths': [3]}},
    }))
    ds_quoted_train = create_dataset(
        'wds/', root=str(skip_dir), split='train', is_training=True, batch_size=3,
        target_key='label', class_map={0: 10, 1: 20},
    )
    quoted_targets = [t for _, t in ds_quoted_train]
    assert len(quoted_targets) == 3 and set(quoted_targets) <= {10, 20}
    ds_literal_neg = create_dataset(
        'wds/', root=str(skip_dir), split='train', target_key='label', class_map={'-1': 99, '0': 10, '1': 20},
    )
    assert [t for _, t in ds_literal_neg] == [10, 99, 20]


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_validate_real_labels_requires_map_style(tmp_path, monkeypatch, wds_root):
    import validate

    expected_classes = [0, 1, 2, 3]
    real_json = tmp_path / 'real.json'
    real_json.write_text(json.dumps([[c] for c in expected_classes]), encoding='utf-8')

    class _ColorClassModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = 5
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.pretrained_cfg = dict(
                input_size=(3, 8, 8), mean=(0., 0., 0.), std=(1., 1., 1.),
                interpolation='nearest', crop_pct=1.0,
            )

        def forward(self, x):
            vals = (x.mean(dim=(1, 2, 3)) * 255.0 / 60.0).round().long().clamp(0, 4)
            logits = torch.full((x.shape[0], 5), -10.0, device=x.device, dtype=x.dtype)
            logits[torch.arange(x.shape[0], device=x.device), vals] = 10.0
            return logits + self.dummy * 0.0

    monkeypatch.setattr(validate, 'create_model', lambda *a, **kw: _ColorClassModel())
    common_args = [
        '--num-classes', '5', '--batch-size', '2',
        '--device', 'cpu', '--no-prefetcher', '--real-labels', str(real_json),
    ]
    for workers in ('0', '1', '4'):
        args = validate.parser.parse_args([
            *common_args, '--dataset', 'wds/', '--data-dir', wds_root, '--workers', workers,
        ])
        with pytest.raises(ValueError, match='--real-labels requires a map-style dataset'):
            validate.validate(args)

    folder_dir = tmp_path / 'folder_real' / 'c0'
    folder_dir.mkdir(parents=True)
    for idx, cls_id in enumerate(expected_classes):
        Image.new('RGB', (8, 8), color=(cls_id * 60, cls_id * 60, cls_id * 60)).save(
            folder_dir / f'ILSVRC2012_val_{idx + 1:08d}.JPEG', quality=100, subsampling=0,
        )
    args = validate.parser.parse_args([
        *common_args, '--data-dir', str(folder_dir.parent), '--split', '', '--workers', '0',
    ])
    map_results = validate.validate(args)
    assert map_results['top1'] == pytest.approx(100.0)
