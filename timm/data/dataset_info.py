from abc import ABC, abstractmethod
import json
import logging
from numbers import Integral
import os
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union

_logger = logging.getLogger(__name__)


def _is_primary_rank() -> bool:
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0)
    except ImportError:
        return True


LabelNames = Union[List[str], Tuple[str, ...], Dict[Union[int, str], str]]


class DatasetInfo(ABC):

    def __init__(self):
        pass

    @abstractmethod
    def num_classes(self):
        pass

    @abstractmethod
    def label_names(self):
        pass

    def label_indices(self) -> Tuple[int, ...]:
        """Return classifier indices that have label names."""
        return tuple(range(self.num_classes()))

    def has_label(self, index) -> bool:
        """Return whether a classifier index has a label name."""
        return 0 <= int(index) < self.num_classes()

    @abstractmethod
    def label_descriptions(self, detailed: bool = False, as_dict: bool = False) -> Union[List[str], Dict[str, str]]:
        pass

    @abstractmethod
    def index_to_label_name(self, index) -> str:
        pass

    @abstractmethod
    def index_to_description(self, index: int, detailed: bool = False) -> str:
        pass

    @abstractmethod
    def label_name_to_description(self, label: str, detailed: bool = False) -> str:
        pass


class CustomDatasetInfo(DatasetInfo):
    """ DatasetInfo that wraps passed values for custom datasets."""

    def __init__(
            self,
            label_names: LabelNames,
            label_descriptions: Optional[Dict[str, str]] = None
    ):
        super().__init__()
        if not isinstance(label_names, (list, tuple, dict)) or not label_names:
            raise ValueError('label_names must be a non-empty list, tuple, or index-to-name dictionary.')

        # Preserve the caller-facing container for backwards compatibility.
        self._label_names = label_names
        self._label_names_by_index = None
        if isinstance(label_names, dict):
            # JSON object keys are always strings, so normalize index keys when
            # loading model configs from the Hub. Dicts may be sparse.
            normalized_label_names = {}
            for raw_index, label_name in label_names.items():
                if isinstance(raw_index, bool) or not isinstance(raw_index, (Integral, str)):
                    raise TypeError(f'Label index must be an int or string, got {type(raw_index).__name__}.')
                try:
                    index = int(raw_index)
                except ValueError as e:
                    raise ValueError(f'Label index must be integer-like, got {raw_index!r}.') from e
                if index < 0:
                    raise ValueError(f'Label index must be non-negative, got {index}.')
                if index in normalized_label_names:
                    raise ValueError(f'Duplicate label index after normalization: {index}.')
                normalized_label_names[index] = label_name
            self._label_names_by_index = normalized_label_names
            label_name_values = normalized_label_names.values()
        else:
            label_name_values = label_names

        if not all(isinstance(name, str) for name in label_name_values):
            raise TypeError('All label names must be strings.')

        self._label_descriptions = label_descriptions  # label name => label description mapping
        if self._label_descriptions is not None:
            # validate descriptions (label names required)
            if not isinstance(self._label_descriptions, dict):
                raise TypeError('label_descriptions must be a label-name-to-description dictionary.')
            missing_descriptions = [name for name in label_name_values if name not in self._label_descriptions]
            if missing_descriptions:
                raise ValueError(f'Missing descriptions for label names: {missing_descriptions}.')

    def num_classes(self):
        return len(self._label_names)

    def label_names(self):
        return self._label_names

    def label_indices(self) -> Tuple[int, ...]:
        """Return classifier indices that have label names."""
        if self._label_names_by_index is not None:
            return tuple(self._label_names_by_index)
        return tuple(range(len(self._label_names)))

    def has_label(self, index) -> bool:
        """Return whether a classifier index has a label name."""
        index = int(index)
        if self._label_names_by_index is not None:
            return index in self._label_names_by_index
        return 0 <= index < len(self._label_names)

    def label_descriptions(self, detailed: bool = False, as_dict: bool = False) -> Union[List[str], Dict[str, str]]:
        return self._label_descriptions

    def label_name_to_description(self, label: str, detailed: bool = False) -> str:
        if self._label_descriptions:
            return self._label_descriptions[label]
        return label  # return label name itself if a descriptions is not present

    def index_to_label_name(self, index) -> str:
        if self._label_names_by_index is not None:
            return self._label_names_by_index[int(index)]
        assert 0 <= index < len(self._label_names)
        return self._label_names[index]

    def index_to_description(self, index: int, detailed: bool = False) -> str:
        label = self.index_to_label_name(index)
        return self.label_name_to_description(label, detailed=detailed)


class LabelMappingCoverage(NamedTuple):
    mapped: int
    missing: int
    extra: int


class DatasetInfoLabelMapper:
    """Map classifier indices to labels with reusable sparse-mapping fallback behavior."""

    def __init__(
            self,
            dataset_info: DatasetInfo,
            label_type: str = 'description',
            fallback_format: Optional[str] = '<unmapped:{index}>',
    ):
        if label_type not in ('name', 'description', 'detail', 'detailed'):
            raise ValueError(f'Invalid label type: {label_type}.')
        self.dataset_info = dataset_info
        self.label_type = label_type
        self.fallback_format = fallback_format

    def __call__(self, index) -> str:
        index = int(index)
        if not self.dataset_info.has_label(index) and self.fallback_format is not None:
            return self.fallback_format.format(index=index)
        if self.label_type == 'name':
            return self.dataset_info.index_to_label_name(index)
        return self.dataset_info.index_to_description(
            index,
            detailed=self.label_type in ('detail', 'detailed'),
        )

    def coverage(self, num_classes: int) -> LabelMappingCoverage:
        """Return mapped, missing, and out-of-range label counts for a classifier."""
        if num_classes < 0:
            raise ValueError(f'num_classes must be non-negative, got {num_classes}.')
        mapped_indices = self.dataset_info.label_indices()
        mapped = sum(0 <= index < num_classes for index in mapped_indices)
        return LabelMappingCoverage(
            mapped=mapped,
            missing=num_classes - mapped,
            extra=len(mapped_indices) - mapped,
        )


_FEATURE_CONTAINERS = ('feature', 'sequence', 'list', 'struct', 'dtype')
_LABEL_WRAPPERS = ('sequence', 'list', 'feature', 'dtype', 'class_label')


def _unwrap_feature_container(container: Any, target_part: str) -> Any:
    seen_ids = set()
    while isinstance(container, dict) and target_part not in container and id(container) not in seen_ids:
        seen_ids.add(id(container))
        for key in _FEATURE_CONTAINERS:
            val = container.get(key)
            if isinstance(val, (dict, list)):
                container = val
                break
        else:
            break
    return container


def _find_named(items: List[Any], name: str) -> Optional[Dict[str, Any]]:
    for item in items:
        if isinstance(item, dict) and item.get('name') == name:
            return item
    return None


def _find_feature_spec(features: Any, target_key: str) -> Optional[Dict[str, Any]]:
    if isinstance(features, dict) and target_key in features:
        spec = features[target_key]
        return spec if isinstance(spec, dict) else None
    if isinstance(features, list):
        match = _find_named(features, target_key)
        if match is not None:
            return match

    current = features
    for part in target_key.split('/'):
        current = _unwrap_feature_container(current, part)
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            match = _find_named(current, part)
            if match is None:
                return None
            current = match
        else:
            return None
    return current if isinstance(current, dict) else None


def _extract_names_from_spec(spec: Dict[str, Any]) -> Tuple[Optional[LabelNames], Optional[Dict[str, str]]]:
    descriptions = spec.get('label_descriptions') or spec.get('descriptions')
    current: Any = spec
    seen_ids = set()
    while isinstance(current, dict) and id(current) not in seen_ids:
        seen_ids.add(id(current))
        if descriptions is None:
            descriptions = current.get('label_descriptions') or current.get('descriptions')
        names = current.get('names')
        if names is None:
            names = current.get('label_names')
        if names is not None:
            return names, descriptions
        next_val = None
        for key in _LABEL_WRAPPERS:
            val = current.get(key)
            if isinstance(val, dict):
                next_val = val
                break
        if next_val is None:
            break
        current = next_val
    return None, descriptions


def _attach_top_descriptions(
        names: LabelNames,
        descriptions: Optional[Dict[str, str]],
        top_descriptions: Any,
) -> Optional[Dict[str, str]]:
    if descriptions is None and isinstance(top_descriptions, dict) and isinstance(names, (list, tuple, dict)):
        name_vals = names.values() if isinstance(names, dict) else names
        if all(isinstance(n, str) and n in top_descriptions for n in name_vals):
            return top_descriptions
    return descriptions


def _iter_top_feature_specs(features: Any) -> List[Tuple[str, Dict[str, Any]]]:
    if isinstance(features, dict):
        return [(k, v) for k, v in features.items() if isinstance(k, str) and isinstance(v, dict)]
    if isinstance(features, list):
        return [
            (item['name'], item) for item in features
            if isinstance(item, dict) and isinstance(item.get('name'), str)
        ]
    return []


def _extract_dataset_info_from_dict(
        data: Dict[str, Any],
        target_key: Optional[str] = None,
) -> Optional[CustomDatasetInfo]:
    top_descriptions = data.get('label_descriptions')

    feature_sources: List[Any] = []
    ds_info = data.get('dataset_info')
    if isinstance(ds_info, dict):
        if 'features' in ds_info:
            feature_sources.append(ds_info['features'])
    elif isinstance(ds_info, list):
        default_cfgs = [c for c in ds_info if isinstance(c, dict) and c.get('config_name') == 'default']
        other_cfgs = [c for c in ds_info if isinstance(c, dict) and c.get('config_name') != 'default']
        for cfg in (*default_cfgs, *other_cfgs):
            if 'features' in cfg:
                feature_sources.append(cfg['features'])
    if 'features' in data:
        feature_sources.append(data['features'])

    lookup_key = target_key or 'label'
    for features in feature_sources:
        spec = _find_feature_spec(features, lookup_key)
        if spec is not None:
            names, descriptions = _extract_names_from_spec(spec)
            if names is not None:
                descriptions = _attach_top_descriptions(names, descriptions, top_descriptions)
                return CustomDatasetInfo(label_names=names, label_descriptions=descriptions)

    label_names = data.get('label_names')
    if label_names is None and isinstance(ds_info, dict):
        label_names = ds_info.get('label_names')
        if top_descriptions is None:
            top_descriptions = ds_info.get('label_descriptions')
    if label_names is not None:
        return CustomDatasetInfo(label_names=label_names, label_descriptions=top_descriptions)

    if target_key is None:
        for features in feature_sources:
            candidates = []
            for feat_name, feat_spec in _iter_top_feature_specs(features):
                names, descriptions = _extract_names_from_spec(feat_spec)
                if names is not None:
                    candidates.append((feat_name, names, descriptions))
            if len(candidates) == 1:
                _, names, descriptions = candidates[0]
                descriptions = _attach_top_descriptions(names, descriptions, top_descriptions)
                return CustomDatasetInfo(label_names=names, label_descriptions=descriptions)
            if len(candidates) > 1:
                raise ValueError(
                    f'Multiple label features {[c[0] for c in candidates]} found in dataset info; '
                    f'specify target_key or provide a single-mapping label_info.json.'
                )

    return None


def _read_markdown_frontmatter(path: str) -> Optional[Dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        first_line = f.readline()
        if first_line.startswith('\ufeff'):
            first_line = first_line[1:]
        if first_line.strip() != '---':
            return None
        fm_lines: List[str] = []
        for line in f:
            if line.strip() in ('---', '...'):
                break
            fm_lines.append(line)
        else:
            return None
    import yaml
    parsed = yaml.safe_load(''.join(fm_lines))
    return parsed if isinstance(parsed, dict) else None


def dataset_info_to_class_to_idx(dataset_info: DatasetInfo) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build ``(name_to_index, index_to_name)`` lookup dicts from a ``DatasetInfo``."""
    index_to_name: Dict[int, str] = {}
    name_to_index: Dict[str, int] = {}
    for idx in dataset_info.label_indices():
        name = dataset_info.index_to_label_name(idx)
        if name in name_to_index:
            raise ValueError(f"Duplicate label name '{name}' in dataset info.")
        index_to_name[int(idx)] = name
        name_to_index[name] = int(idx)
    return name_to_index, index_to_name


def dataset_info_to_label_config(dataset_info: DatasetInfo) -> Dict[str, Any]:
    """Convert a ``DatasetInfo`` into a plain label-only dict (``label_names`` / ``label_descriptions``)."""
    indices = sorted(int(i) for i in dataset_info.label_indices())
    if not indices:
        return {}
    names = [dataset_info.index_to_label_name(i) for i in indices]
    if indices == list(range(len(indices))):
        label_names: LabelNames = names
    else:
        label_names = {str(i): name for i, name in zip(indices, names)}

    cfg: Dict[str, Any] = {'label_names': label_names}
    descs = dataset_info.label_descriptions(as_dict=True)
    if isinstance(descs, dict) and descs and all(name in descs for name in names):
        cfg['label_descriptions'] = {name: descs[name] for name in names}
    return cfg


def _extract_class_map_info(
        dataset_or_map: Any,
) -> Tuple[Dict[Any, Any], Optional[Any], Dict[int, str], bool, bool]:
    """Return ``(class_to_idx, owner, source_names, remapped, dense)`` for a dataset, reader, or dict."""
    if dataset_or_map is None:
        return {}, None, {}, False, False
    if isinstance(dataset_or_map, dict):
        return dataset_or_map, None, {}, False, False
    owner = None
    c2i = None
    reader = getattr(dataset_or_map, 'reader', None)
    if reader is not None:
        cand = getattr(reader, 'class_to_idx', None)
        if isinstance(cand, dict) and cand:
            owner = reader
            c2i = cand
    if c2i is None:
        cand = getattr(dataset_or_map, 'class_to_idx', None)
        if isinstance(cand, dict) and cand:
            owner = dataset_or_map
            c2i = cand
    if not c2i:
        return {}, None, {}, False, False
    # Shared by ReaderHfds, ReaderHfids, ReaderTfds, ReaderWds, and ReaderImageJsonl.
    raw_source_names = getattr(owner, '_source_names', None)
    source_names: Dict[int, str] = raw_source_names if isinstance(raw_source_names, dict) else {}
    remapped = bool(getattr(owner, 'remap_class', False))
    dense = bool(getattr(owner, 'dense_target', False))
    return c2i, owner, source_names, remapped, dense


def _parse_class_map_source_idx(
        key: Any,
        *,
        dense: bool,
        source_name_values: Set[str],
) -> Optional[int]:
    """Return the source class index referenced by ``key``, or ``None`` if it is a label name."""
    if isinstance(key, Integral) and not isinstance(key, bool):
        return int(key)
    if isinstance(key, str) and (dense or key not in source_name_values):
        try:
            src_idx = int(key)
        except ValueError:
            return None
        if dense:
            return src_idx if src_idx >= 0 else None
        # remap_labels only falls back to canonical str(int(label)) for non-negative integer labels
        if src_idx >= 0 and str(src_idx) == key:
            return src_idx
    return None


def _has_index_remap(
        class_to_idx: Dict[Any, Any],
        source_names: Dict[int, str],
        remapped: bool,
        dense: bool,
) -> bool:
    if not remapped:
        return False
    if dense:
        return True
    source_name_values = set(source_names.values())
    return any(
        _parse_class_map_source_idx(k, dense=False, source_name_values=source_name_values) is not None
        for k in class_to_idx
    )


def _resolve_class_map(
        class_to_idx: Dict[Any, Any],
        source_names: Dict[int, str],
        remapped: bool,
        dense: bool = False,
) -> Tuple[Dict[Any, Any], Dict[int, Any], Dict[int, Any]]:
    """Resolve source-index keys in ``class_to_idx`` to source label names following remap precedence.

    Returns:
        ``(resolved_names, source_idx_to_logit, unresolved_indices)`` where ``resolved_names`` holds
        named/non-index entries, ``source_idx_to_logit`` maps every referenced source index to its
        target logit, and ``unresolved_indices`` holds source-index entries absent from ``source_names``.
    """
    if not class_to_idx or not source_names:
        return dict(class_to_idx), {}, {}

    resolved: Dict[Any, Any] = {}
    source_idx_to_logit: Dict[int, Any] = {}
    unresolved_indices: Dict[int, Any] = {}
    consumed_keys: Set[Any] = set()
    shadowed_keys: Set[Any] = set()
    if dense and remapped:
        dense_entries: Dict[int, Tuple[Any, Any]] = {}
        for raw_name, idx in class_to_idx.items():
            src_idx = _parse_class_map_source_idx(raw_name, dense=True, source_name_values=set())
            if src_idx is not None and src_idx not in dense_entries:
                dense_entries[src_idx] = (raw_name, idx)
        for src_idx, (raw_key, idx) in dense_entries.items():
            source_idx_to_logit[src_idx] = idx
            consumed_keys.add(raw_key)
            if src_idx in source_names:
                resolved[source_names[src_idx]] = idx
            else:
                unresolved_indices[src_idx] = idx
    else:
        int_entries: Dict[int, Tuple[Any, Any]] = {
            int(k): (k, v) for k, v in class_to_idx.items()
            if isinstance(k, Integral) and not isinstance(k, bool)
        }
        str_entries: Dict[str, Any] = {
            k: v for k, v in class_to_idx.items()
            if isinstance(k, str)
        }
        for src_idx, src_name in source_names.items():
            if src_idx in int_entries:
                raw_key, idx = int_entries[src_idx]
                resolved[src_name] = idx
                source_idx_to_logit[src_idx] = idx
                consumed_keys.add(raw_key)
                shadowed_keys.add(src_name)
                shadowed_keys.add(str(src_idx))
            elif remapped and src_name in str_entries:
                idx = str_entries[src_name]
                resolved[src_name] = idx
                source_idx_to_logit[src_idx] = idx
                consumed_keys.add(src_name)
                shadowed_keys.add(str(src_idx))
            elif remapped and str(src_idx) in str_entries:
                idx = str_entries[str(src_idx)]
                resolved[src_name] = idx
                source_idx_to_logit[src_idx] = idx
                consumed_keys.add(str(src_idx))

    source_name_values = set(source_names.values())
    for raw_name, idx in class_to_idx.items():
        if raw_name in consumed_keys or raw_name in shadowed_keys:
            continue
        if isinstance(raw_name, Integral) and not isinstance(raw_name, bool):
            src_idx = int(raw_name)
            unresolved_indices[src_idx] = idx
            source_idx_to_logit[src_idx] = idx
            continue
        if remapped:
            src_idx = _parse_class_map_source_idx(raw_name, dense=False, source_name_values=source_name_values)
            if src_idx is not None:
                unresolved_indices[src_idx] = idx
                source_idx_to_logit[src_idx] = idx
                continue
        if raw_name not in resolved:
            resolved[raw_name] = idx
    return resolved, source_idx_to_logit, unresolved_indices


def dataset_info_from_dataset(
        dataset: Any,
        num_classes: Optional[int] = None,
) -> Optional[CustomDatasetInfo]:
    """Build a ``CustomDatasetInfo`` reflecting the final trained class indices of ``dataset``.

    Reads ``dataset.reader.class_to_idx`` first, then ``dataset.class_to_idx`` (the indices the
    classifier head actually trains on, after any ``--class-map`` remapping), and attaches
    ``label_descriptions`` from ``reader.dataset_info`` when every resulting class name matches.

    Returns ``None`` (logging a single reason) when ``num_classes <= 0``, no class names are
    available, multiple classes merge onto the same index, or any index falls outside
    ``[0, num_classes)``.
    """
    def _log_skip(level: int, msg: str) -> None:
        if _is_primary_rank():
            _logger.log(level, msg)

    if num_classes is not None and num_classes <= 0:
        _log_skip(
            logging.INFO,
            f'Skipping label info extraction: num_classes={num_classes} has no classification head.',
        )
        return None

    raw_class_to_idx, owner, source_names, remapped, dense = _extract_class_map_info(dataset)
    if not raw_class_to_idx:
        _log_skip(logging.INFO, 'Skipping label info extraction: dataset has no class_to_idx label names.')
        return None

    if remapped and not source_names and not getattr(owner, '_has_string_targets', False) and all(
            _parse_class_map_source_idx(k, dense=dense, source_name_values=set()) is not None
            for k in raw_class_to_idx
    ):
        _log_skip(
            logging.INFO,
            'Skipping label info extraction: class_to_idx has integer keys without label names.',
        )
        return None

    class_to_idx, _, unresolved_indices = _resolve_class_map(raw_class_to_idx, source_names, remapped, dense)

    idx_to_name: Dict[int, str] = {}
    for raw_name, raw_idx in class_to_idx.items():
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, Integral):
            _log_skip(logging.WARNING, f'Skipping label info extraction: non-integer class index {raw_idx!r}.')
            return None
        idx = int(raw_idx)
        if idx < 0 or (num_classes is not None and idx >= num_classes):
            _log_skip(
                logging.WARNING,
                f'Skipping label info extraction: class index {idx} is outside [0, {num_classes}).',
            )
            return None

        if isinstance(raw_name, Integral) and not isinstance(raw_name, bool):
            _log_skip(
                logging.INFO,
                'Skipping label info extraction: class_to_idx has integer keys without label names.',
            )
            return None
        elif isinstance(raw_name, str):
            if not raw_name:
                _log_skip(
                    logging.INFO,
                    'Skipping label info extraction: dataset has empty class name (unlabeled root).',
                )
                return None
            name = raw_name
        else:
            _log_skip(
                logging.WARNING,
                f'Skipping label info extraction: unsupported class key type {type(raw_name).__name__}.',
            )
            return None

        if idx in idx_to_name:
            _log_skip(
                logging.WARNING,
                f"Skipping label info extraction: class map merges '{idx_to_name[idx]}' and '{name}' onto index {idx}.",
            )
            return None
        idx_to_name[idx] = name

    # Check unresolved source indices through range and merge detection so a remap merging an
    # unnamed source index onto a named logit never exports that single name as the sole label.
    for src_idx, raw_idx in unresolved_indices.items():
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, Integral):
            _log_skip(logging.WARNING, f'Skipping label info extraction: non-integer class index {raw_idx!r}.')
            return None
        idx = int(raw_idx)
        if idx < 0 or (num_classes is not None and idx >= num_classes):
            _log_skip(
                logging.WARNING,
                f'Skipping label info extraction: class index {idx} is outside [0, {num_classes}).',
            )
            return None
        if idx in idx_to_name:
            _log_skip(
                logging.WARNING,
                f"Skipping label info extraction: class map merges '{idx_to_name[idx]}' and "
                f'source index {src_idx} onto index {idx}.',
            )
            return None

    if not idx_to_name:
        _log_skip(
            logging.INFO,
            'Skipping label info extraction: class_to_idx has integer keys without label names.',
        )
        return None

    sorted_indices = sorted(idx_to_name)
    names = [idx_to_name[i] for i in sorted_indices]
    if sorted_indices == list(range(len(sorted_indices))):
        label_names: LabelNames = names
    else:
        label_names = {str(i): idx_to_name[i] for i in sorted_indices}

    label_descriptions: Optional[Dict[str, str]] = None
    src_info = getattr(owner, 'dataset_info', None)
    if isinstance(src_info, DatasetInfo):
        src_descs = src_info.label_descriptions(as_dict=True)
        if isinstance(src_descs, dict) and src_descs and all(n in src_descs for n in names):
            label_descriptions = {n: src_descs[n] for n in names}

    return CustomDatasetInfo(label_names=label_names, label_descriptions=label_descriptions)


def validate_split_class_maps(
        train_dataset_or_map: Any,
        eval_dataset_or_map: Any,
) -> Optional[str]:
    """Validate that train and eval ``class_to_idx`` mappings agree in both directions.

    Checks both ``name -> index`` and ``index -> name`` so eval samples are never scored against
    the wrong training class logit (supports many-to-one ``class_map`` merges without false errors).
    When source label names are available on index-remapped readers, compares the resolved final
    ``name -> index`` mappings rather than the raw remap dictionaries, keeping unresolved source
    indices distinct from class names.

    Returns:
        None when both mappings are identical or either split has no ``class_to_idx``.
        A warning message string when there is no demonstrated conflict but the mappings differ
        (e.g. strict subset, extra eval classes at unused indices, or ambiguous unnamed remap keys).

    Raises:
        ValueError: If a class name maps to different indices across splits, or a named eval class
            absent from train occupies a class index already used by train.
    """
    train_raw, _, train_source_names, train_remapped, train_dense = _extract_class_map_info(train_dataset_or_map)
    eval_raw, _, eval_source_names, eval_remapped, eval_dense = _extract_class_map_info(eval_dataset_or_map)
    if not train_raw or not eval_raw:
        return None

    train_uses_idx = _has_index_remap(train_raw, train_source_names, train_remapped, train_dense)
    eval_uses_idx = _has_index_remap(eval_raw, eval_source_names, eval_remapped, eval_dense)
    if train_uses_idx and eval_uses_idx and (bool(train_source_names) != bool(eval_source_names)):
        # Only one split has source label names for a shared index-keyed remap; compare raw index maps.
        train_map = train_raw
        eval_map = eval_raw
        train_idx_to_logit: Dict[int, Any] = {}
        eval_idx_to_logit: Dict[int, Any] = {}
        train_unresolved: Dict[int, Any] = {}
        eval_unresolved: Dict[int, Any] = {}
    else:
        train_map, train_idx_to_logit, train_unresolved = _resolve_class_map(
            train_raw, train_source_names, train_remapped, train_dense,
        )
        eval_map, eval_idx_to_logit, eval_unresolved = _resolve_class_map(
            eval_raw, eval_source_names, eval_remapped, eval_dense,
        )

    shared_index_remap = (
        train_remapped
        and eval_remapped
        and bool(train_idx_to_logit)
        and train_idx_to_logit == eval_idx_to_logit
    )

    if train_map == eval_map and (not train_unresolved and not eval_unresolved or shared_index_remap):
        return None

    train_idx_to_names: Dict[Any, List[Any]] = {}
    for name, idx in train_map.items():
        train_idx_to_names.setdefault(idx, []).append(name)
    eval_idx_to_names: Dict[Any, List[Any]] = {}
    for name, idx in eval_map.items():
        eval_idx_to_names.setdefault(idx, []).append(name)

    name_conflicts: List[str] = []
    index_conflicts: List[str] = []
    for name, eval_idx in eval_map.items():
        if name in train_map:
            if train_map[name] != eval_idx:
                name_conflicts.append(f'{name!r} (train={train_map[name]}, eval={eval_idx})')
        elif eval_idx in train_idx_to_names:
            train_names = ', '.join(repr(n) for n in train_idx_to_names[eval_idx])
            index_conflicts.append(f'index {eval_idx} (train={train_names}, eval={name!r})')

    if name_conflicts or index_conflicts:
        details = []
        if name_conflicts:
            details.append('label index mismatches: ' + ', '.join(name_conflicts[:5]))
        if index_conflicts:
            details.append('index collisions: ' + ', '.join(index_conflicts[:5]))
        raise ValueError(
            'Train and validation class mappings conflict (' + '; '.join(details) + '). '
            'Provide a shared --dataset-info, _info.json, or --class-map so both splits share class indices.'
        )

    missing_in_eval = sorted(str(k) for k in (train_map.keys() - eval_map.keys()))
    extra_in_eval = sorted(str(k) for k in (eval_map.keys() - train_map.keys()))
    ambiguous_eval = []
    ambiguous_train = []
    unresolved_mismatches = []
    if not shared_index_remap:
        for src_idx in sorted(train_unresolved.keys() & eval_unresolved.keys()):
            if train_unresolved[src_idx] != eval_unresolved[src_idx]:
                unresolved_mismatches.append(
                    f'{src_idx} (train={train_unresolved[src_idx]}, eval={eval_unresolved[src_idx]})'
                )
        for src_idx, eval_idx in eval_unresolved.items():
            if eval_idx in train_idx_to_names:
                ambiguous_eval.append(f'{src_idx}->{eval_idx}')
        for src_idx, train_idx in train_unresolved.items():
            if train_idx in eval_idx_to_names:
                ambiguous_train.append(f'{src_idx}->{train_idx}')

    parts = []
    if missing_in_eval:
        parts.append(f'{len(missing_in_eval)} train class(es) absent from eval ({missing_in_eval[:5]})')
    if extra_in_eval:
        parts.append(f'{len(extra_in_eval)} eval class(es) absent from train ({extra_in_eval[:5]})')
    if unresolved_mismatches:
        parts.append(
            f'{len(unresolved_mismatches)} unresolved source index(es) map to different indices '
            f'({unresolved_mismatches[:5]})'
        )
    if ambiguous_eval:
        parts.append(
            f'{len(ambiguous_eval)} unresolved eval source index(es) map to occupied train indices '
            f'({ambiguous_eval[:5]})'
        )
    if ambiguous_train:
        parts.append(
            f'{len(ambiguous_train)} unresolved train source index(es) map to occupied eval indices '
            f'({ambiguous_train[:5]})'
        )
    if not parts:
        return None
    return (
        'Train and validation class mappings differ without index conflicts: '
        + '; '.join(parts)
        + '.'
    )


def load_dataset_info(
        info_or_filename: Union[DatasetInfo, Dict[str, Any], str, os.PathLike],
        target_key: Optional[str] = None,
        root: Union[str, os.PathLike] = '',
        required: bool = True,
) -> Optional[DatasetInfo]:
    """Load a ``DatasetInfo`` from an object, dict, JSON/YAML file, or HF ``README.md`` frontmatter.

    Supported formats:
      * ``DatasetInfo`` instance (returned as-is).
      * ``timm`` format: ``{"label_names": [...] or {"0": ...}, "label_descriptions": {...}}``.
      * Per-feature JSON/YAML (including HF ``dataset_info.json``):
        ``{"features": {"label": {"names": [...]}, "labels": {"feature": {"names": [...]}}}}``.
      * HF Dataset Card ``README.md`` YAML frontmatter (or standalone YAML) with
        ``dataset_info.features`` ``class_label.names`` (including ``sequence`` / ``list`` wrappers
        for multi-label and nested ``'/'`` paths).

    Args:
        info_or_filename: ``DatasetInfo``, metadata dict, or path to ``.json`` / ``.yaml`` / ``.yml`` / ``.md``.
        target_key: Target column / field path to look up when per-feature metadata is present.
            When ``None`` (default), checks ``'label'`` first and falls back to the sole ``ClassLabel``
            feature if ``features`` defines uniquely one.
        root: Optional fallback root directory for relative paths.
        required: If True, raise on missing file, parse errors, or missing label names;
            if False (auto-discovery), return None when no label info is present.

    Returns:
        ``DatasetInfo`` instance, or None when ``required=False`` and no label info is found.
    """
    key_msg = f" for target key '{target_key}'" if target_key else ''
    if isinstance(info_or_filename, DatasetInfo):
        return info_or_filename

    if isinstance(info_or_filename, dict):
        info = _extract_dataset_info_from_dict(info_or_filename, target_key=target_key)
        if info is None and required:
            raise ValueError(f'No label names found{key_msg} in dataset info dict.')
        return info

    info_path = os.fspath(info_or_filename)
    if not os.path.exists(info_path):
        if root:
            info_path = os.path.join(os.fspath(root), info_path)
        if not os.path.exists(info_path):
            if required:
                raise FileNotFoundError(f"Cannot locate specified dataset info file '{info_or_filename}'.")
            return None

    ext = os.path.splitext(info_path)[-1].lower()
    if ext == '.json':
        with open(info_path, encoding='utf-8') as f:
            try:
                data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
                if required:
                    raise ValueError(f"Invalid JSON in dataset info file '{info_path}': {e}") from e
                if _is_primary_rank():
                    _logger.warning(f"Skipping auto-discovered JSON dataset info '{info_path}': {e}")
                return None
    elif ext in ('.yaml', '.yml'):
        import yaml
        with open(info_path, encoding='utf-8') as f:
            try:
                data = yaml.safe_load(f)
            except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as e:
                if required:
                    raise ValueError(f"Invalid YAML in dataset info file '{info_path}': {e}") from e
                if _is_primary_rank():
                    _logger.warning(f"Skipping auto-discovered YAML dataset info '{info_path}': {e}")
                return None
    elif ext == '.md':
        import yaml
        try:
            data = _read_markdown_frontmatter(info_path)
        except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as e:
            if required:
                raise ValueError(f"Invalid YAML frontmatter in '{info_path}': {e}") from e
            if _is_primary_rank():
                _logger.warning(f"Skipping auto-discovered dataset card '{info_path}': {e}")
            return None
    else:
        if required:
            raise ValueError(
                f"Unsupported dataset info file extension '{ext}' for '{info_path}' "
                f'(expected .json, .yaml, .yml, or .md).'
            )
        return None

    if not isinstance(data, dict):
        if required:
            raise ValueError(f"Invalid dataset info file '{info_path}', expected a mapping.")
        return None

    try:
        info = _extract_dataset_info_from_dict(data, target_key=target_key)
    except (ValueError, TypeError) as e:
        if required:
            raise
        if _is_primary_rank():
            _logger.warning(f"Skipping invalid auto-discovered dataset info '{info_path}': {e}")
        return None
    if info is None and required:
        raise ValueError(f"No label names found{key_msg} in '{info_path}'.")
    return info
