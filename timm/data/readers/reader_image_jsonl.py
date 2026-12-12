"""A dataset reader that reads image paths and targets from a JSONL metadata file.

Compatible with Hugging Face ImageFolder ``metadata.jsonl`` manifests, with optional gzip
compression (``.jsonl.gz``), single-manifest split filtering, dataset info side-loading,
and full single-label / multi-label target support.

Manifest Layouts & Resolution
-----------------------------
Invoked via ``create_dataset('jsonl', root=..., split=...)`` or ``jsonl/<manifest_name>``:

1. Per-split directory (HF ImageFolder style):
   ``<root>/<split>/metadata.jsonl(.gz)`` (or ``<root>/<split>/<name>``).
   Paths in ``file_name`` are relative to the split directory (the manifest's directory).

2. Per-split manifest in root:
   ``<root>/<split>.jsonl(.gz)`` (train/eval/test synonyms checked automatically).
   Paths in ``file_name`` are relative to ``<root>`` (flat or arbitrary subdirectories).

3. Single manifest in root (or file path as ``root``, or absolute ``jsonl/<path>``):
   ``<root>/metadata.jsonl(.gz)`` or ``<root>/<name>``.
   Paths in ``file_name`` are relative to ``<root>`` (or the manifest's directory when
   ``root`` is a file path / None). Splits are resolved in order:
     a. Explicit ``split_key`` field (e.g. ``split_key='fold'``), if provided.
     b. In-record ``"split"`` field, if present in the records (exact match first, then
        train/eval/test synonyms; pass ``split=''`` to load all records).
     c. Leading ``file_name`` directory segment (e.g. ``train/001.jpg``, ``val/002.jpg``)
        when no ``"split"`` field is present, every record has a subdirectory, and all
        observed top-level directories are known split names (so class folders such as
        ``train/``, ``bus/``, ``car/`` never false-trigger).
     d. Otherwise all records are loaded (standalone single-split folder).

Record Schema
-------------
Each non-empty line must be a UTF-8 JSON object. Blank lines are skipped.

* Image path (``input_key='file_name'``, supports nested ``'/'`` paths):
  Safe relative path under the resolved image root (no absolute paths, drive prefixes, or
  ``'..'`` traversal; Windows ``'\\'`` separators are normalized).
* Target (``target_key='label'``, supports nested ``'/'`` paths and comma-separated binary
  keys such as ``'person,dark'`` or ``'output/pollen,person'``):
  - ``int`` (e.g. ``42``): used directly as class index (sparse/holed indices preserved).
  - ``str`` (e.g. ``"cat"``): mapped via ``dataset_info`` if present, else ``class_map``,
    else auto-enumerated deterministically with ``(natural_key(s), s)`` across the full
    manifest (and known sibling split manifests for ``<split>/metadata.jsonl(.gz)`` and
    ``<split>.jsonl(.gz)`` layouts; provide ``_info.json`` / ``--dataset-info`` to freeze
    class numbering independently of which split files exist).
  - ``list[int]`` / ``list[str]`` (default ``target_format='indices'``): multi-label positive
    class indices or names (empty ``[]`` allowed).
  - ``list[float|int|bool]`` with ``target_format='multihot'``: dense or soft multi-hot vector.
  - ``null``: yielded as ``None`` (becomes ``-1`` in ``ImageDataset``) for unlabeled rows.
  - Omit ``'target'`` from ``columns`` (e.g. ``columns=('input', 'filename')``) to skip target reading,
    ``dataset_info``, and ``class_map`` completely.
* Optional ``split`` (or ``split_key``): non-empty string or integer split identifier.
* Optional ``additional_features``: extra field name(s) (including nested ``'/'`` paths)
  returned after ``(img, target, *features)`` by ``ImageDataset``.

Dataset Info & Class Map
------------------------
* Source vocabulary (``dataset_info``): auto-discovered from ``_info.json``, ``info.json``,
  ``dataset_info.json`` (``label_names`` list or sparse ``{"0": ...}`` dict, optional
  ``label_descriptions``, or per-feature ``features``), or HF ``README.md`` YAML frontmatter.
  Pass ``dataset_info=<path|dict|DatasetInfo>`` (CLI ``--dataset-info``) to override, or
  ``dataset_info=False`` to disable sidecar discovery.
* Target remapping (``class_map``): optional ``source -> target_idx`` remap (``.txt``,
  ``.json``, ``.pkl``, or dict) applied on top of source names/indices.

Hacked together by / Copyright 2026 Ross Wightman
"""
import gzip
import json
import logging
import math
import ntpath
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

from timm.data.dataset_info import DatasetInfo, _is_primary_rank, dataset_info_to_class_to_idx, load_dataset_info
from timm.utils.misc import natural_key

from .class_map import load_class_map, remap_target
from .reader import Reader
from .targets import (
    check_target_format,
    get_field,
    has_field,
    multi_field_class_to_idx,
    multi_field_target,
    parse_target_keys,
)

_logger = logging.getLogger(__name__)

DEFAULT_METADATA_FILENAME = 'metadata.jsonl'
DEFAULT_METADATA_FILENAMES = ('metadata.jsonl', 'metadata.jsonl.gz')
DEFAULT_INFO_FILENAMES = ('_info.json', 'info.json', 'dataset_info.json', 'README.md')
DEFAULT_SPLIT_KEY = 'split'
_TRAIN_SYNONYM = ('train', 'training')
_EVAL_SYNONYM = ('val', 'valid', 'validation', 'eval', 'evaluation')
_TEST_SYNONYM = ('test', 'testing')
_KNOWN_SPLIT_DIRS = frozenset((*_TRAIN_SYNONYM, *_EVAL_SYNONYM, *_TEST_SYNONYM))
_SPLIT_EXPR_RE = re.compile(r'\[[^\]]*\]|\S\s*\+\s*\S')


def _open_jsonl(path: str):
    if path.lower().endswith('.gz'):
        return gzip.open(path, 'rb')
    return open(path, 'rb')


def _split_candidates(split: str) -> Tuple[str, ...]:
    if not split:
        return ()
    candidates = [split]
    synonyms = ()
    if split in _TRAIN_SYNONYM:
        synonyms = _TRAIN_SYNONYM
    elif split in _EVAL_SYNONYM:
        synonyms = _EVAL_SYNONYM
    elif split in _TEST_SYNONYM:
        synonyms = _TEST_SYNONYM
    for syn in synonyms:
        if syn != split:
            candidates.append(syn)
    return tuple(candidates)


def _check_split_expr(split: str) -> None:
    if split and _SPLIT_EXPR_RE.search(split):
        raise ValueError(
            f"Unsupported split '{split}' for jsonl dataset. "
            f'Split slice/join notation is only supported by TFDS and Hugging Face datasets.'
        )


def _resolve_jsonl_paths(
        root: Optional[Union[str, os.PathLike]],
        name: str = '',
        split: str = 'train',
        search_split: bool = True,
) -> Tuple[str, str, str, Optional[str]]:
    """Resolve ``(metadata_path, image_root, base_root, split_layout)`` for a JSONL dataset.

    ``split_layout`` is ``'subdir'`` (``<root>/<split>/metadata.jsonl(.gz)``), ``'file'``
    (``<root>/<split>.jsonl(.gz)``), ``'named_subdir'`` (``<root>/<split>/<name>``), or ``None``
    when the manifest was not resolved by split layout.
    """
    if root is None:
        if name and os.path.isfile(name):
            metadata_path = os.fspath(name)
            image_root = os.path.dirname(metadata_path) or '.'
            if search_split:
                _check_split_expr(split)
            return metadata_path, image_root, image_root, None
        raise ValueError('ReaderImageJsonl requires a root directory or metadata file path.')

    root_str = os.fspath(root)
    if os.path.isfile(root_str):
        if name:
            raise ValueError(f"Cannot combine file root '{root_str}' with metadata name '{name}'.")
        image_root = os.path.dirname(root_str) or '.'
        if search_split:
            _check_split_expr(split)
        return root_str, image_root, image_root, None

    if not os.path.isdir(root_str):
        raise FileNotFoundError(f"Dataset root does not exist: '{root_str}'.")

    candidates = _split_candidates(split) if (search_split and split) else ()

    if name:
        if os.path.isabs(name):
            if not os.path.isfile(name):
                raise FileNotFoundError(f"Cannot locate metadata file '{name}'.")
            if search_split:
                _check_split_expr(split)
            return name, root_str, root_str, None

        for s in candidates:
            try_dir = os.path.join(root_str, s)
            try_meta = os.path.join(try_dir, name)
            if os.path.isfile(try_meta):
                return try_meta, try_dir, root_str, 'named_subdir'
        if search_split:
            _check_split_expr(split)
        try_meta = os.path.join(root_str, name)
        if os.path.isfile(try_meta):
            return try_meta, root_str, root_str, None
        raise FileNotFoundError(f"Cannot locate metadata file '{name}' under '{root_str}' (split='{split}').")

    for s in candidates:
        try_dir = os.path.join(root_str, s)
        for meta_name in DEFAULT_METADATA_FILENAMES:
            try_meta = os.path.join(try_dir, meta_name)
            if os.path.isfile(try_meta):
                return try_meta, try_dir, root_str, 'subdir'
    for s in candidates:
        for ext in ('.jsonl', '.jsonl.gz'):
            try_meta = os.path.join(root_str, f'{s}{ext}')
            if os.path.isfile(try_meta):
                return try_meta, root_str, root_str, 'file'
    if search_split:
        _check_split_expr(split)
    for meta_name in DEFAULT_METADATA_FILENAMES:
        try_meta = os.path.join(root_str, meta_name)
        if os.path.isfile(try_meta):
            return try_meta, root_str, root_str, None
    raise FileNotFoundError(
        f"Cannot locate '{DEFAULT_METADATA_FILENAME}(.gz)' or '{split}.jsonl(.gz)' under '{root_str}'."
    )


def _find_sibling_manifests(
        base_root: str,
        metadata_path: str,
        split_layout: Optional[str],
) -> List[str]:
    """Find other known split manifests in the same per-split layout (``subdir`` or ``file``)."""
    if split_layout not in ('subdir', 'file'):
        return []
    seen_paths: Set[str] = {os.path.realpath(metadata_path)}
    siblings: List[str] = []
    for split_name in sorted(_KNOWN_SPLIT_DIRS):
        if split_layout == 'subdir':
            try_dir = os.path.join(base_root, split_name)
            if not os.path.isdir(try_dir):
                continue
            candidates = (os.path.join(try_dir, m) for m in DEFAULT_METADATA_FILENAMES)
        else:
            candidates = (os.path.join(base_root, f'{split_name}{ext}') for ext in ('.jsonl', '.jsonl.gz'))
        for try_meta in candidates:
            if os.path.isfile(try_meta):
                real = os.path.realpath(try_meta)
                if real not in seen_paths:
                    seen_paths.add(real)
                    siblings.append(try_meta)
                break
    return siblings


def _validate_rel_path(rel_path: Any, line_no: int, metadata_path: str) -> Tuple[str, ...]:
    """Validate that an image path from JSONL metadata is a safe relative path under the image root."""
    if not isinstance(rel_path, str) or not rel_path or '\0' in rel_path:
        raise ValueError(f'Invalid image path {rel_path!r} at line {line_no} of {metadata_path}.')
    if (
            rel_path.startswith(('/', '\\'))
            or os.path.isabs(rel_path)
            or ntpath.splitdrive(rel_path)[0]
    ):
        raise ValueError(
            f'Image path must be relative to the dataset root, got {rel_path!r} '
            f'at line {line_no} of {metadata_path}.'
        )
    parts = [p for p in rel_path.replace('\\', '/').split('/') if p and p != '.']
    if not parts or any(p == '..' for p in parts):
        raise ValueError(
            f'Image path must not escape the dataset root, got {rel_path!r} '
            f'at line {line_no} of {metadata_path}.'
        )
    return tuple(parts)


def _normalize_split_value(value: Any, split_field: str, line_no: int, metadata_path: str) -> str:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    raise ValueError(
        f"Invalid split value {value!r} for key '{split_field}' at line {line_no} of {metadata_path}; "
        f'expected a non-empty string or integer.'
    )


def _resolve_sidecar_path(path_or_name: Union[str, os.PathLike], *search_roots: str) -> str:
    path_str = os.fspath(path_or_name)
    if os.path.exists(path_str):
        return path_str
    for candidate_root in search_roots:
        if candidate_root:
            candidate = os.path.join(candidate_root, path_str)
            if os.path.exists(candidate):
                return candidate
    return path_str


def _resolve_class_map(class_map: Union[Dict, str, os.PathLike], *search_roots: str) -> Dict:
    if isinstance(class_map, dict):
        return load_class_map(class_map)
    return load_class_map(_resolve_sidecar_path(class_map, *search_roots))


def _resolve_dataset_info(
        dataset_info: Optional[Union[DatasetInfo, Dict[str, Any], str, os.PathLike, bool]],
        target_key: str,
        *search_roots: str,
) -> Optional[DatasetInfo]:
    if dataset_info is False:
        return None
    if dataset_info is not None and dataset_info != '':
        if isinstance(dataset_info, (DatasetInfo, dict)):
            return load_dataset_info(dataset_info, target_key=target_key, required=True)
        resolved = _resolve_sidecar_path(dataset_info, *search_roots)
        return load_dataset_info(resolved, target_key=target_key, required=True)

    seen_roots: Set[str] = set()
    for candidate_root in search_roots:
        if not candidate_root or candidate_root in seen_roots:
            continue
        seen_roots.add(candidate_root)
        for filename in DEFAULT_INFO_FILENAMES:
            candidate = os.path.join(candidate_root, filename)
            if os.path.isfile(candidate):
                info = load_dataset_info(candidate, target_key=target_key, required=False)
                if info is not None:
                    return info
    return None


class ReaderImageJsonl(Reader):
    """Dataset reader loading image paths and targets from a JSONL metadata file."""

    def __init__(
            self,
            root: Optional[Union[str, os.PathLike]],
            name: str = '',
            split: Optional[str] = 'train',
            class_map: Optional[Union[Dict, str, os.PathLike]] = None,
            dataset_info: Optional[Union[DatasetInfo, Dict[str, Any], str, os.PathLike, bool]] = None,
            input_key: Optional[str] = None,
            target_key: Optional[str] = None,
            target_format: Optional[str] = None,
            split_key: Optional[str] = None,
            additional_features: Optional[Union[str, Sequence[str]]] = None,
            search_split: bool = True,
            sort: bool = False,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
    ):
        super().__init__(
            columns=columns,
            filename_key=filename_key,
            filename_basename=filename_basename,
            additional_features=additional_features,
        )

        self.split = '' if split is None else str(split)
        self.split_key = split_key
        if self.split_key is not None and not self.split:
            raise ValueError('split_key requires a non-empty split.')
        self.split_matched: bool = False
        self._has_string_targets: bool = False

        if additional_features is not None:
            if isinstance(additional_features, str):
                self.additional_features: Optional[List[str]] = [additional_features]
            else:
                self.additional_features = list(additional_features)
        else:
            self.additional_features = None

        self.metadata_path, self.root, self._base_root, self._split_layout = _resolve_jsonl_paths(
            root=root,
            name=name,
            split=self.split,
            search_split=search_split,
        )
        if target_key is not None and (not isinstance(target_key, str) or not target_key):
            raise ValueError("'target_key' must be a non-empty string when specified.")
        self._split_resolved = self._split_layout is not None
        self.input_key = input_key or 'file_name'
        self.has_targets = self.want_target

        self.dataset_info: Optional[DatasetInfo] = None
        self.remap_class = False
        self._source_names: Dict[int, str] = {}
        self._source_class_to_idx: Dict[str, int] = {}
        if self.has_targets:
            self.target_key = target_key or 'label'
            self.target_keys = parse_target_keys(self.target_key)
            self.dense_target = check_target_format(target_format, self.target_keys) == 'multihot'

            search_roots = (self.root, os.path.dirname(self.metadata_path), self._base_root)
            resolved_info = _resolve_dataset_info(dataset_info, self.target_key, *search_roots)
            if self.target_keys:
                source_classes = multi_field_class_to_idx(self.target_keys)
                self._source_names = {index: key for key, index in source_classes.items()}
                if resolved_info is not None:
                    if dataset_info not in (None, '', False):
                        self.dataset_info = resolved_info
                    else:
                        raw_names = resolved_info.label_names()
                        info_names = set(raw_names.values() if isinstance(raw_names, dict) else raw_names)
                        if set(self.target_keys) <= info_names:
                            self.dataset_info = resolved_info
            else:
                self.dataset_info = resolved_info
                if self.dataset_info is not None:
                    self._source_class_to_idx, self._source_names = dataset_info_to_class_to_idx(self.dataset_info)
                    source_classes = dict(self._source_class_to_idx)
                else:
                    source_classes = {}

            if class_map:
                self.class_to_idx = _resolve_class_map(class_map, *search_roots)
                self.remap_class = True
            else:
                self.class_to_idx = source_classes
        else:
            if dataset_info not in (None, '', False):
                raise ValueError("Cannot specify 'dataset_info' when 'target' is omitted from columns.")
            self.target_key = ''
            self.target_keys = None
            self.dense_target = False
            self.class_to_idx = {}

        self.samples: List[Tuple[str, Any]]
        self.sample_features: Optional[List[Tuple[Any, ...]]]
        self.sample_filenames: Optional[List[str]]
        self.sample_extras: Optional[List[Dict[str, Any]]]
        self.samples, self.sample_features, self.sample_filenames, self.sample_extras = self._load_samples()
        if len(self.samples) == 0:
            raise RuntimeError(f'Found 0 samples in {self.metadata_path}.')
        if sort:
            def _sort_key(i: int):
                s = self.samples[i][0] or (self.sample_filenames[i] if self.sample_filenames is not None else '')
                return natural_key(s), s

            order = sorted(range(len(self.samples)), key=_sort_key)
            self.samples = [self.samples[i] for i in order]
            if self.sample_features is not None:
                self.sample_features = [self.sample_features[i] for i in order]
            if self.sample_filenames is not None:
                self.sample_filenames = [self.sample_filenames[i] for i in order]
            if self.sample_extras is not None:
                self.sample_extras = [self.sample_extras[i] for i in order]

    def _parse_sample(
            self,
            record: Dict[str, Any],
            line_no: int,
            rel_parts: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[str, Any, Optional[Tuple[Any, ...]], Optional[str], Optional[Dict[str, Any]], bool, bool]:
        """Parse ``(img_path, target, features, filename, extras, is_str, is_num)`` from one JSONL record."""
        need_path = self.want_input or (self.want_filename and self.filename_key is None)
        if rel_parts is None:
            if need_path:
                if not has_field(record, self.input_key):
                    raise ValueError(
                        f"Input key '{self.input_key}' not found at line {line_no} of {self.metadata_path}, "
                        f'available keys: {sorted(record)}.'
                    )
                rel_parts = _validate_rel_path(get_field(record, self.input_key), line_no, self.metadata_path)
            elif has_field(record, self.input_key):
                try:
                    rel_parts = _validate_rel_path(get_field(record, self.input_key), line_no, self.metadata_path)
                except ValueError:
                    rel_parts = None
        img_path = os.path.join(self.root, *rel_parts) if rel_parts is not None else ''

        is_str = False
        is_num = False
        if not self.has_targets:
            target = None
        elif self.target_keys:
            missing = [key for key in self.target_keys if not has_field(record, key)]
            if missing:
                raise ValueError(
                    f'Target key(s) {missing} not found at line {line_no} of {self.metadata_path}, '
                    f'available keys: {sorted(record)}.'
                )
            target = multi_field_target(record, self.target_keys)
        elif not has_field(record, self.target_key):
            raise ValueError(
                f"Target key '{self.target_key}' not found at line {line_no} of {self.metadata_path}, "
                f'available keys: {sorted(record)}.'
            )
        else:
            target = get_field(record, self.target_key)
            if isinstance(target, dict):
                raise ValueError(
                    f"Target for key '{self.target_key}' at line {line_no} of {self.metadata_path} is a dict; "
                    f"use '/' path notation to select a nested field."
                )
            if self.dense_target:
                if not isinstance(target, list):
                    raise ValueError(
                        f"Dense (multihot) target for key '{self.target_key}' at line {line_no} of "
                        f'{self.metadata_path} must be a list, got {type(target).__name__}.'
                    )
            else:
                if target is None:
                    if self.remap_class:
                        raise ValueError(
                            f"Null target for key '{self.target_key}' at line {line_no} of {self.metadata_path} "
                            f'cannot be remapped through class_map.'
                        )
                elif isinstance(target, str):
                    is_str = True
                    if self._source_class_to_idx:
                        if target not in self._source_class_to_idx:
                            raise ValueError(
                                f'Label {target!r} at line {line_no} of {self.metadata_path} '
                                f'not found in dataset info label names.'
                            )
                        target = self._source_class_to_idx[target]
                elif isinstance(target, bool):
                    target = int(target)
                    is_num = True
                elif isinstance(target, int):
                    is_num = True
                elif isinstance(target, float):
                    if not (math.isfinite(target) and target.is_integer()):
                        raise ValueError(
                            f"Non-integer float target {target!r} for key '{self.target_key}' "
                            f'at line {line_no} of {self.metadata_path}.'
                        )
                    target = int(target)
                    is_num = True
                elif isinstance(target, list):
                    if any(isinstance(v, dict) for v in target):
                        raise ValueError(
                            f"Target for key '{self.target_key}' at line {line_no} of {self.metadata_path} "
                            f"is a list of dicts; use '/' path notation to select a nested field."
                        )
                    has_str = any(isinstance(v, str) for v in target)
                    has_non_str = any(not isinstance(v, str) for v in target)
                    if has_str and has_non_str:
                        raise ValueError(
                            f"Mixed string and non-string labels for key '{self.target_key}' "
                            f'at line {line_no} of {self.metadata_path}.'
                        )
                    if has_str:
                        is_str = True
                        if self._source_class_to_idx:
                            missing_labels = [v for v in target if v not in self._source_class_to_idx]
                            if missing_labels:
                                raise ValueError(
                                    f'Label(s) {missing_labels} at line {line_no} of {self.metadata_path} '
                                    f'not found in dataset info label names.'
                                )
                            target = [self._source_class_to_idx[v] for v in target]
                    elif has_non_str:
                        normalized: List[int] = []
                        for v in target:
                            if isinstance(v, bool):
                                raise ValueError(
                                    f"Boolean target in index list for key '{self.target_key}' at line {line_no} of "
                                    f"{self.metadata_path}; use target_format='multihot' for multi-hot vectors."
                                )
                            if isinstance(v, int):
                                normalized.append(v)
                            elif isinstance(v, float):
                                if not (math.isfinite(v) and v.is_integer()):
                                    raise ValueError(
                                        f"Non-integer float target {v!r} in list for key '{self.target_key}' "
                                        f'at line {line_no} of {self.metadata_path}.'
                                    )
                                normalized.append(int(v))
                            else:
                                raise ValueError(
                                    f"Unsupported target element {v!r} ({type(v).__name__}) for key "
                                    f"'{self.target_key}' at line {line_no} of {self.metadata_path}."
                                )
                        target = normalized
                        is_num = True
                else:
                    raise ValueError(
                        f"Unsupported target type {type(target).__name__} for key '{self.target_key}' "
                        f'at line {line_no} of {self.metadata_path}.'
                    )

        if self.has_targets and self.remap_class and target is not None:
            try:
                target = remap_target(target, self.class_to_idx, self._source_names, dense=self.dense_target)
            except KeyError as e:
                raise ValueError(
                    f"Label {e.args[0]!r} for key '{self.target_key}' at line {line_no} of "
                    f'{self.metadata_path} not found in class_map.'
                ) from e

        features: Optional[Tuple[Any, ...]] = None
        if self.additional_features is not None:
            missing_feats = [feat for feat in self.additional_features if not has_field(record, feat)]
            if missing_feats:
                raise ValueError(
                    f'Additional feature(s) {missing_feats} not found at line {line_no} of {self.metadata_path}, '
                    f'available keys: {sorted(record)}.'
                )
            features = tuple(get_field(record, feat) for feat in self.additional_features)

        loc = f'at line {line_no} of {self.metadata_path}'
        sample_filename: Optional[str] = None
        if self.filename_key is not None:
            sample_filename = self._resolve_explicit_filename(record, context=loc)
        elif self.want_filename:
            assert rel_parts is not None
            sample_filename = rel_parts[-1] if self.filename_basename else os.path.join(*rel_parts)

        extras: Optional[Dict[str, Any]] = None
        if self.extra_columns:
            extras = self._extract_extra_columns(record, context=loc)

        return img_path, target, features, sample_filename, extras, is_str, is_num

    def _iter_records(self, path: Optional[str] = None) -> Iterator[Tuple[int, Dict[str, Any]]]:
        target_path = self.metadata_path if path is None else path
        with _open_jsonl(target_path) as f:
            for line_no, raw_line in enumerate(f, start=1):
                if line_no == 1 and raw_line.startswith(b'\xef\xbb\xbf'):
                    raw_line = raw_line[3:]
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
                    raise ValueError(f'Invalid JSON at line {line_no} of {target_path}: {e}') from e
                if not isinstance(record, dict):
                    raise ValueError(
                        f'Expected a JSON object at line {line_no} of {target_path}, '
                        f'got {type(record).__name__}.'
                    )
                yield line_no, record

    def _collect_string_labels(self, record: Dict[str, Any], vocab: Set[str]) -> None:
        """Record string labels across splits so auto-built class_to_idx stays aligned."""
        if not has_field(record, self.target_key):
            return
        raw = get_field(record, self.target_key)
        if isinstance(raw, str):
            vocab.add(raw)
        elif isinstance(raw, list) and raw and all(isinstance(v, str) for v in raw):
            vocab.update(raw)

    def _resolve_record_split(
            self,
            collect_vocab: bool,
    ) -> Tuple[Optional[str], Optional[str], Set[str]]:
        """Pass 1 for single manifests: resolve split mode & exact split before validating targets."""
        explicit_split_key = self.split_key is not None
        split_field = self.split_key if explicit_split_key else DEFAULT_SPLIT_KEY
        split_candidates = _split_candidates(self.split)

        filter_by_split: Optional[bool] = True if explicit_split_key else None
        available_splits: Set[str] = set()
        top_dirs: Set[str] = set()
        all_have_subdir = True
        all_string_labels: Set[str] = set()
        has_any_record = False

        for line_no, record in self._iter_records():
            has_any_record = True
            has_split = has_field(record, split_field) if explicit_split_key else (split_field in record)
            if filter_by_split is None:
                filter_by_split = has_split
            elif filter_by_split and not has_split:
                raise ValueError(
                    f"Split key '{split_field}' not found at line {line_no} of {self.metadata_path}, "
                    f'available keys: {sorted(record)}.'
                )
            elif not filter_by_split and has_split:
                raise ValueError(
                    f"Split key '{split_field}' present at line {line_no} of {self.metadata_path} "
                    f'but missing from earlier records.'
                )

            if filter_by_split:
                raw_split = get_field(record, split_field) if explicit_split_key else record[split_field]
                row_split = _normalize_split_value(raw_split, split_field, line_no, self.metadata_path)
                available_splits.add(row_split)
            else:
                need_path = self.want_input or (self.want_filename and self.filename_key is None)
                if not has_field(record, self.input_key):
                    if need_path:
                        raise ValueError(
                            f"Input key '{self.input_key}' not found at line {line_no} of {self.metadata_path}, "
                            f'available keys: {sorted(record)}.'
                        )
                    all_have_subdir = False
                else:
                    if need_path:
                        rel_parts = _validate_rel_path(get_field(record, self.input_key), line_no, self.metadata_path)
                    else:
                        try:
                            rel_parts = _validate_rel_path(
                                get_field(record, self.input_key), line_no, self.metadata_path,
                            )
                        except ValueError:
                            rel_parts = ()
                    if len(rel_parts) >= 2:
                        top_dirs.add(rel_parts[0])
                    else:
                        all_have_subdir = False

            if collect_vocab:
                self._collect_string_labels(record, all_string_labels)

        if not has_any_record:
            return None, None, all_string_labels

        if filter_by_split:
            matched_split = next((c for c in split_candidates if c in available_splits), None)
            if matched_split is None:
                raise ValueError(
                    f"Split '{self.split}' not found in '{split_field}' values {sorted(available_splits)} "
                    f'of {self.metadata_path}.'
                )
            return 'field', matched_split, all_string_labels

        if all_have_subdir and top_dirs and top_dirs <= _KNOWN_SPLIT_DIRS:
            matched_split = next((c for c in split_candidates if c in top_dirs), None)
            if matched_split is None:
                raise ValueError(
                    f"Split '{self.split}' not found in image path split prefixes {sorted(top_dirs)} "
                    f'of {self.metadata_path}.'
                )
            return 'path', matched_split, all_string_labels

        return None, None, all_string_labels

    def _load_samples(
            self,
    ) -> Tuple[
            List[Tuple[str, Any]],
            Optional[List[Tuple[Any, ...]]],
            Optional[List[str]],
            Optional[List[Dict[str, Any]]],
    ]:
        explicit_split_key = self.split_key is not None
        check_record_split = explicit_split_key or (not self._split_resolved and bool(self.split))
        split_field = self.split_key if explicit_split_key else DEFAULT_SPLIT_KEY
        collect_vocab = (
            self.has_targets
            and not self.remap_class
            and not self.target_keys
            and not self.dense_target
            and not self._source_class_to_idx
        )

        if check_record_split:
            split_mode, matched_split, all_string_labels = self._resolve_record_split(collect_vocab)
        else:
            split_mode, matched_split, all_string_labels = None, None, set()
        self.split_matched = self._split_resolved or split_mode is not None

        samples: List[Tuple[str, Any]] = []
        sample_features: Optional[List[Tuple[Any, ...]]] = [] if self.additional_features is not None else None
        sample_filenames: Optional[List[str]] = (
            [] if (self.want_filename or self.filename_key is not None) else None
        )
        sample_extras: Optional[List[Dict[str, Any]]] = [] if self.extra_columns else None
        seen_str = False
        seen_num = False

        for line_no, record in self._iter_records():
            rel_parts: Optional[Tuple[str, ...]] = None
            if split_mode == 'field':
                raw_split = get_field(record, split_field) if explicit_split_key else record[split_field]
                if _normalize_split_value(raw_split, split_field, line_no, self.metadata_path) != matched_split:
                    continue
            elif split_mode == 'path':
                rel_parts = _validate_rel_path(get_field(record, self.input_key), line_no, self.metadata_path)
                if rel_parts[0] != matched_split:
                    continue

            img_path, target, features, sample_name, extras, is_str, is_num = self._parse_sample(
                record, line_no, rel_parts=rel_parts
            )
            seen_str = seen_str or is_str
            seen_num = seen_num or is_num
            if seen_str and seen_num:
                raise ValueError(
                    f"Mixed string and numeric labels for key '{self.target_key}' "
                    f'in {self.metadata_path} (line {line_no}).'
                )
            samples.append((img_path, target))
            if sample_features is not None and features is not None:
                sample_features.append(features)
            if sample_filenames is not None and sample_name is not None:
                sample_filenames.append(sample_name)
            if sample_extras is not None and extras is not None:
                sample_extras.append(extras)
            if collect_vocab and not check_record_split and is_str:
                if isinstance(target, list):
                    all_string_labels.update(target)
                else:
                    all_string_labels.add(target)

        self._has_string_targets = seen_str

        if check_record_split and split_mode is None and samples and _is_primary_rank():
            _logger.warning(
                f"Split '{self.split}' was not matched by filename, 'split' field, or image path prefix in "
                f"'{self.metadata_path}'; loading all {len(samples)} records. Pass split='' to load all records "
                f'without this warning.'
            )

        sibling_manifests: List[str] = []
        if collect_vocab and not seen_num and self._split_layout in ('subdir', 'file'):
            sibling_manifests = _find_sibling_manifests(self._base_root, self.metadata_path, self._split_layout)
            for sib_path in sibling_manifests:
                for _, record in self._iter_records(sib_path):
                    self._collect_string_labels(record, all_string_labels)

        if collect_vocab and (seen_str or (all_string_labels and not seen_num)):
            sorted_labels = sorted(all_string_labels, key=lambda s: (natural_key(s), s))
            self.class_to_idx = {c: idx for idx, c in enumerate(sorted_labels)}
            if self._split_resolved and not sibling_manifests and _is_primary_rank():
                _logger.warning(
                    f"Inferred {len(sorted_labels)} string class indices from '{self.metadata_path}' alone "
                    f'(no sibling split manifests, dataset info, or class map found). Provide _info.json, '
                    f'README.md, --dataset-info, or --class-map to guarantee consistent class indices across splits.'
                )
            remapped: List[Tuple[str, Any]] = []
            for img_path, target in samples:
                if target is None:
                    remapped.append((img_path, None))
                elif isinstance(target, list):
                    remapped.append((img_path, [self.class_to_idx[v] for v in target]))
                else:
                    remapped.append((img_path, self.class_to_idx[target]))
            samples = remapped

        return samples, sample_features, sample_filenames, sample_extras

    def iter_targets(self) -> Iterator[Any]:
        """Iterate over targets in dataset order without opening image files."""
        for _, target in self.samples:
            yield target

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        if self.columns is not None:
            return self._build_sample_dict(
                input_val=open(path, 'rb') if self.want_input else None,
                target_val=target,
                filename_val=self.sample_filenames[index] if self.want_filename else None,  # type: ignore[index]
                extras=self.sample_extras[index] if self.sample_extras is not None else None,
            )
        if self.sample_features is not None:
            return open(path, 'rb'), target, *self.sample_features[index]
        return open(path, 'rb'), target

    def __len__(self) -> int:
        return len(self.samples)

    def _filename(self, index: int, basename: bool = False, absolute: bool = False) -> str:
        if self.filename_key is not None and self.sample_filenames is not None:
            return self.sample_filenames[index]
        filename = self.samples[index][0]
        if not filename:
            raise ValueError(
                f"ReaderImageJsonl: sample {index} has no image path; specify filename_key=... to resolve filenames."
            )
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename
