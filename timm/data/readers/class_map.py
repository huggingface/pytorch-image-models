import json
import math
import numbers
import os
import pickle


class _ClassMapUnpickler(pickle.Unpickler):
    """Restricted unpickler for `.pkl` class map files.

    A class map is a plain ``{class_name: index}`` dict of built-in types, which never
    triggers ``find_class``. Disallowing all globals therefore blocks arbitrary code
    execution from a crafted class map file (CWE-502) without affecting valid files.
    """

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f'Global {module}.{name} is not permitted in a class map file.')


def _is_sequence(value) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    return isinstance(value, (list, tuple)) or getattr(value, 'ndim', 0) > 0  # lists, tuples, numpy / torch arrays


def resolve_label_key(label, class_to_idx, source_names=None):
    """Return the key in ``class_to_idx`` matching ``label`` under remap precedence (int > source_name > str(int))."""
    if isinstance(label, numbers.Integral) and not isinstance(label, bool) and label not in class_to_idx:
        if source_names and label in source_names and source_names[label] in class_to_idx:
            return source_names[label]
        if str(int(label)) in class_to_idx:
            return str(int(label))
        if source_names:
            return source_names[label]
    return label


def remap_labels(label, class_to_idx, source_names=None):
    """Map a label, or a sequence of labels, through class_to_idx.

    An integer label missing from class_to_idx is first converted to its source name when
    source_names (index -> name) is given, so name-keyed class maps work with datasets that
    store class indices. If still missing, its decimal string form is checked so JSON class
    maps (whose object keys are strings) work with integer class indices.
    """
    if _is_sequence(label):
        return [remap_labels(value, class_to_idx, source_names) for value in label]
    return class_to_idx[resolve_label_key(label, class_to_idx, source_names)]


def _parse_source_index(key) -> int:
    msg = 'Dense (multihot) targets need a class map keyed by source class index, names are not available.'
    if isinstance(key, bool) or not isinstance(key, (numbers.Integral, str)):
        raise ValueError(msg)
    try:
        index = int(key)
    except ValueError as e:
        raise ValueError(msg) from e
    if index < 0:
        raise ValueError(f'Dense (multihot) class map source index must be non-negative, got {index}.')
    return index


def parse_dense_index_map(class_to_idx):
    """Parse a dense (multihot) class map into ``{source_index: target_index}``."""
    if not class_to_idx:
        raise ValueError('class_map dict must be non-empty.')
    index_map = {}
    for key, target_idx in class_to_idx.items():
        source = _parse_source_index(key)
        if source in index_map:
            raise ValueError(f'Duplicate source index {source} in class map.')
        if isinstance(target_idx, bool) or not isinstance(target_idx, numbers.Integral) or int(target_idx) < 0:
            raise ValueError(
                f'Dense (multihot) class map target index must be a non-negative integer, got {target_idx!r}.')
        index_map[source] = int(target_idx)
    return index_map


def remap_dense_target(values, class_to_idx):
    """Reorder a dense (multi-hot) target by position through a source index -> class index map.

    Positions absent from the map are dropped. When multiple source indices map to the same
    destination index, their values are merged with ``max`` (logical OR for binary targets,
    order-independent). Vector positions carry no names, so the map must be keyed by integer
    (or integer-string, as from JSON) source index.
    """
    index_map = parse_dense_index_map(class_to_idx)
    values = list(values)
    max_source = max(index_map)
    if max_source >= len(values):
        raise ValueError(
            f'Class map refers to source index {max_source} but the target has {len(values)} entries.')
    result = [None] * (max(index_map.values()) + 1)
    for source, index in index_map.items():
        val = float(values[source])
        cur = result[index]
        if cur is None or math.isnan(val) or (not math.isnan(cur) and val > cur):
            result[index] = val
    return [0. if v is None else v for v in result]


def remap_target(target, class_to_idx, source_names=None, dense=False):
    """Remap a target through a class map: scalars and index lists by value, dense targets by position."""
    if dense:
        return remap_dense_target(target, class_to_idx)
    return remap_labels(target, class_to_idx, source_names)


def load_class_map(map_or_filename, root=''):
    if isinstance(map_or_filename, dict):
        if not map_or_filename:
            raise ValueError('class_map dict must be non-empty.')
        return map_or_filename
    class_map_path = os.fspath(map_or_filename)
    if not os.path.exists(class_map_path):
        class_map_path = os.path.join(os.fspath(root), class_map_path)
        assert os.path.exists(class_map_path), 'Cannot locate specified class map file (%s)' % map_or_filename
    class_map_ext = os.path.splitext(class_map_path)[-1].lower()
    if class_map_ext == '.txt':
        with open(class_map_path, encoding='utf-8') as f:
            class_to_idx = {v.strip(): k for k, v in enumerate(f)}
    elif class_map_ext == '.json':
        with open(class_map_path, encoding='utf-8') as f:
            raw = json.load(f)
        if isinstance(raw, list):
            if not raw:
                raise ValueError(f'Invalid class map file, list must be non-empty ({class_map_path}).')
            try:
                class_to_idx = {v: k for k, v in enumerate(raw)}
            except TypeError as e:
                raise ValueError(f'Invalid class map file, list entries must be hashable ({class_map_path}).') from e
            if len(class_to_idx) != len(raw):
                raise ValueError(f'Invalid class map file, duplicate class names in list ({class_map_path}).')
        elif isinstance(raw, dict):
            if not raw:
                raise ValueError(f'Invalid class map file, dict must be non-empty ({class_map_path}).')
            class_to_idx = raw
        else:
            raise ValueError(f'Invalid class map file, expected a dict or list ({class_map_path}).')
    elif class_map_ext == '.pkl':
        with open(class_map_path, 'rb') as f:
            class_to_idx = _ClassMapUnpickler(f).load()
        if not isinstance(class_to_idx, dict):
            raise ValueError(f'Invalid class map file, expected a dict ({class_map_path}).')
    else:
        assert False, f'Unsupported class map file extension ({class_map_ext}).'
    return class_to_idx

