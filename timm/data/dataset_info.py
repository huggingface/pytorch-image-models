from abc import ABC, abstractmethod
import json
import logging
from numbers import Integral
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

from .readers.class_map import parse_dense_index_map, resolve_label_key

_logger = logging.getLogger(__name__)


def _is_primary_rank() -> bool:
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0)
    except ImportError:
        return True


LabelNames = Union[List[str], Tuple[str, ...], Dict[Union[int, str], str]]


class DatasetInfo(ABC):
    """Abstract interface for dataset class names, indices, and optional descriptions."""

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


def _unwrap_unnamed_list(val: Any) -> Any:
    seen_ids = set()
    while (
            isinstance(val, list)
            and len(val) == 1
            and isinstance(val[0], dict)
            and 'name' not in val[0]
            and id(val) not in seen_ids
    ):
        seen_ids.add(id(val))
        val = val[0]
    return val


def _unwrap_feature_container(container: Any, target_part: str) -> Any:
    container = _unwrap_unnamed_list(container)
    seen_ids = set()
    while isinstance(container, dict) and target_part not in container and id(container) not in seen_ids:
        seen_ids.add(id(container))
        for key in _FEATURE_CONTAINERS:
            val = _unwrap_unnamed_list(container.get(key))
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
        spec = _unwrap_unnamed_list(features[target_key])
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
    current = _unwrap_unnamed_list(current)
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
            val = _unwrap_unnamed_list(current.get(key))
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
        out = []
        for k, v in features.items():
            unwrapped = _unwrap_unnamed_list(v)
            if isinstance(k, str) and isinstance(unwrapped, dict):
                out.append((k, unwrapped))
        return out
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


class _ClassMapInfo(NamedTuple):
    class_to_idx: Dict[Any, Any]
    owner: Optional[Any]
    source_names: Dict[int, str]
    remapped: bool
    dense: bool
    has_string_targets: bool


def _extract_class_map_info(dataset_or_map: Any) -> _ClassMapInfo:
    if dataset_or_map is None:
        return _ClassMapInfo({}, None, {}, False, False, False)
    if isinstance(dataset_or_map, dict):
        return _ClassMapInfo(dataset_or_map, None, {}, False, False, False)
    seen: Set[int] = set()
    while (
            getattr(dataset_or_map, 'reader', None) is None
            and not isinstance(getattr(dataset_or_map, 'class_to_idx', None), dict)
    ):
        seen.add(id(dataset_or_map))
        inner = getattr(dataset_or_map, 'dataset', None)
        if inner is None:
            inner = getattr(dataset_or_map, 'base_dataset', None)
        if inner is None or id(inner) in seen:
            break
        dataset_or_map = inner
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
        return _ClassMapInfo({}, None, {}, False, False, False)
    raw_source_names = getattr(owner, '_source_names', None)
    source_names: Dict[int, str] = raw_source_names if isinstance(raw_source_names, dict) else {}
    return _ClassMapInfo(
        class_to_idx=c2i,
        owner=owner,
        source_names=source_names,
        remapped=bool(getattr(owner, 'remap_class', False)),
        dense=bool(getattr(owner, 'dense_target', False)),
        has_string_targets=bool(getattr(owner, '_has_string_targets', False)),
    )


def _is_source_index_key(key: Any) -> bool:
    """Whether ``key`` is an integer or canonical non-negative decimal string (as in JSON class maps)."""
    if isinstance(key, Integral) and not isinstance(key, bool):
        return True
    if isinstance(key, str):
        try:
            src_idx = int(key)
        except ValueError:
            return False
        return src_idx >= 0 and str(src_idx) == key
    return False


def _resolve_export_entries(info: _ClassMapInfo) -> Tuple[Dict[Any, Any], List[Tuple[Any, Any]]]:
    """Resolve ``(named_entries, unnamed_entries)`` for label export, keeping unnamed contributors for merge checks."""
    if not info.remapped:
        return dict(info.class_to_idx), []
    if info.dense:
        index_map = parse_dense_index_map(info.class_to_idx)
        named: Dict[Any, Any] = {}
        unnamed: List[Tuple[Any, Any]] = []
        for src_idx, target_idx in index_map.items():
            if src_idx in info.source_names:
                named[info.source_names[src_idx]] = target_idx
            else:
                unnamed.append((src_idx, target_idx))
        return named, unnamed
    if info.source_names:
        named = {}
        consumed: Set[Any] = set()
        shadowed: Set[Any] = set()
        for src_idx, src_name in info.source_names.items():
            key = resolve_label_key(src_idx, info.class_to_idx, info.source_names)
            if key in info.class_to_idx:
                named[src_name] = info.class_to_idx[key]
                consumed.add(key)
                if key == src_idx and not isinstance(key, bool):
                    shadowed.add(src_name)
                    shadowed.add(str(src_idx))
                elif key == src_name:
                    shadowed.add(str(src_idx))
        unnamed = []
        source_name_values = set(info.source_names.values())
        for raw_key, raw_idx in info.class_to_idx.items():
            if raw_key in consumed or raw_key in shadowed:
                continue
            if _is_source_index_key(raw_key) and raw_key not in source_name_values:
                unnamed.append((raw_key, raw_idx))
            elif raw_key not in named:
                named[raw_key] = raw_idx
        return named, unnamed
    if info.has_string_targets:
        return dict(info.class_to_idx), []
    named = {}
    unnamed = []
    for raw_key, raw_idx in info.class_to_idx.items():
        if _is_source_index_key(raw_key):
            unnamed.append((raw_key, raw_idx))
        else:
            named[raw_key] = raw_idx
    return named, unnamed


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

    info = _extract_class_map_info(dataset)
    if not info.class_to_idx:
        _log_skip(logging.INFO, 'Skipping label info extraction: dataset has no class_to_idx label names.')
        return None

    try:
        named_entries, unnamed_entries = _resolve_export_entries(info)
    except ValueError as e:
        _log_skip(logging.WARNING, f'Skipping label info extraction: {e}')
        return None

    idx_to_name: Dict[int, str] = {}
    for raw_name, raw_idx in named_entries.items():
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

    # Prevent a merged output logit from being exported under a single contributor's name.
    for src_key, raw_idx in unnamed_entries:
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
                f'source index {src_key} onto index {idx}.',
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
    src_info = getattr(info.owner, 'dataset_info', None)
    if isinstance(src_info, DatasetInfo):
        src_descs = src_info.label_descriptions(as_dict=True)
        if isinstance(src_descs, dict) and src_descs and all(n in src_descs for n in names):
            label_descriptions = {n: src_descs[n] for n in names}

    return CustomDatasetInfo(label_names=label_names, label_descriptions=label_descriptions)


def _resolved_split_names(info: _ClassMapInfo) -> Dict[Any, Any]:
    """Return established ``name -> output_index`` mappings for a split, or ``{}`` if unnamed."""
    if not info.class_to_idx:
        return {}
    if not info.remapped:
        return {k: v for k, v in info.class_to_idx.items() if isinstance(k, str)}
    if info.source_names:
        if info.dense:
            try:
                index_map = parse_dense_index_map(info.class_to_idx)
            except ValueError:
                return {}
            return {
                src_name: index_map[src_idx]
                for src_idx, src_name in info.source_names.items()
                if src_idx in index_map
            }
        resolved: Dict[Any, Any] = {}
        for src_idx, src_name in info.source_names.items():
            key = resolve_label_key(src_idx, info.class_to_idx, info.source_names)
            if key in info.class_to_idx:
                resolved[src_name] = info.class_to_idx[key]
        return resolved
    if info.has_string_targets:
        return {k: v for k, v in info.class_to_idx.items() if isinstance(k, str)}
    return {}


def _is_declared_merge(
        output_idx: Any,
        eval_name: Any,
        train_group: Sequence[Any],
        train_info: _ClassMapInfo,
        eval_info: _ClassMapInfo,
        eval_names: Dict[Any, Any],
) -> bool:
    """Whether a split's name-keyed ``class_map`` or resolved vocabulary merges these names onto ``output_idx``."""
    candidates: List[Dict[Any, Any]] = []
    if eval_info.remapped:
        candidates.append(eval_names)
    for info in (train_info, eval_info):
        if info.remapped and not info.dense:
            candidates.append(info.class_to_idx)
    return any(
        eval_name in mapping
        and mapping[eval_name] == output_idx
        and all(tn in mapping and mapping[tn] == output_idx for tn in train_group)
        for mapping in candidates
    )


def validate_split_class_maps(
        train_dataset_or_map: Any,
        eval_dataset_or_map: Any,
) -> Optional[str]:
    """Validate that train and eval known class name mappings agree in both directions.

    Compares resolved ``name -> output_index`` mappings from each split's declared vocabulary or
    known string targets. Returns ``None`` when either split has no established class names or when
    the mappings match.

    Returns:
        None when both mappings match or either split has no established class names.
        A warning message string when there are no conflicts but the name sets differ.

    Raises:
        ValueError: If a class name maps to different indices across splits, or an eval-only name
            occupies a training index without a declared merge (a split's name-keyed ``class_map``
            or resolved vocabulary mapping those names to the same output).
    """
    train_info = _extract_class_map_info(train_dataset_or_map)
    eval_info = _extract_class_map_info(eval_dataset_or_map)
    train_names = _resolved_split_names(train_info)
    eval_names = _resolved_split_names(eval_info)
    if not train_names or not eval_names or train_names == eval_names:
        return None

    if set(eval_names) == {''}:
        raise ValueError(
            f'Validation split has no class subdirectories (unlabeled flat root), while train has '
            f'{len(train_names)} class(es). Organize validation images into class subdirectories, '
            f"provide a labeled dataset/manifest, or disable validation (e.g. --val-split '')."
        )
    if set(train_names) == {''}:
        raise ValueError(
            f'Training split has no class subdirectories (unlabeled flat root), while validation has '
            f'{len(eval_names)} class(es). Organize training images into class subdirectories or '
            f'provide a labeled dataset/manifest.'
        )

    def _fmt_name(name: Any) -> str:
        return '<unlabeled root>' if name == '' else repr(name)

    train_idx_to_names: Dict[Any, List[Any]] = {}
    for name, idx in train_names.items():
        train_idx_to_names.setdefault(idx, []).append(name)

    name_conflicts: List[str] = []
    index_conflicts: List[str] = []
    for name, eval_idx in eval_names.items():
        if name in train_names:
            if train_names[name] != eval_idx:
                name_conflicts.append(f'{_fmt_name(name)} (train={train_names[name]}, eval={eval_idx})')
        elif eval_idx in train_idx_to_names:
            train_group = train_idx_to_names[eval_idx]
            if not _is_declared_merge(eval_idx, name, train_group, train_info, eval_info, eval_names):
                names_str = ', '.join(_fmt_name(n) for n in train_group)
                index_conflicts.append(f'index {eval_idx} (train={names_str}, eval={_fmt_name(name)})')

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

    missing_in_eval = sorted(
        '<unlabeled root>' if k == '' else str(k) for k in (train_names.keys() - eval_names.keys())
    )
    extra_in_eval = sorted(
        '<unlabeled root>' if k == '' else str(k) for k in (eval_names.keys() - train_names.keys())
    )
    parts = []
    if missing_in_eval:
        parts.append(f'{len(missing_in_eval)} train class(es) absent from eval ({missing_in_eval[:5]})')
    if extra_in_eval:
        parts.append(f'{len(extra_in_eval)} eval class(es) absent from train ({extra_in_eval[:5]})')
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
