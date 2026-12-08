"""Shared helpers for the Hugging Face datasets / TFDS readers."""
import copy
import inspect
from typing import Any, Collection, Dict, Mapping, Sequence, Tuple

from .targets import child_field_paths, get_field, has_field


def remote_code_kwargs(trust_remote_code: bool) -> dict:
    """Kwargs for datasets.load_dataset* that request loading-script execution, only when asked for.

    datasets 4.0 removed loading scripts and the trust_remote_code parameter; passing it there falls
    through to the builder config and fails with a confusing error, so raise a clear one instead.
    """
    if not trust_remote_code:
        return {}
    import datasets
    if 'trust_remote_code' not in inspect.signature(datasets.load_dataset).parameters:
        raise ValueError(
            'trust_remote_code is not supported by the installed datasets version, loading scripts were removed in '
            'datasets 4.0. Use a parquet / data-file dataset or install datasets<4.')
    return dict(trust_remote_code=True)


def _unwrap_leaf_feature(info, label_key: str = 'label'):
    features = getattr(info, 'features', None)
    feature = get_field(features, label_key) if features is not None and has_field(features, label_key) else None
    while True:
        if hasattr(feature, 'feature'):
            feature = feature.feature
        elif isinstance(feature, (list, tuple)) and len(feature) == 1:
            feature = feature[0]
        else:
            break
    return feature


def get_class_labels(info, label_key: str = 'label'):
    """Class name -> index mapping of a ClassLabel feature (or Sequence of them) in HF datasets / TFDS info."""
    feature = _unwrap_leaf_feature(info, label_key)
    names = getattr(feature, 'names', None)
    return {name: index for index, name in enumerate(names)} if names is not None else {}


def is_string_target_feature(info, label_key: str = 'label') -> bool:
    """Return whether ``label_key`` in HF datasets / TFDS info is a raw string/text target feature."""
    feature = _unwrap_leaf_feature(info, label_key)
    if feature is None or getattr(feature, 'names', None) is not None:
        return False
    tf_dtype = getattr(feature, 'tf_dtype', None)
    if tf_dtype is not None:
        return getattr(tf_dtype, 'name', None) == 'string'
    dtype = getattr(feature, 'dtype', None)
    return isinstance(dtype, str) and dtype in ('string', 'large_string')


def hf_has_image_path(features: Any, input_key: str) -> bool:
    """Return whether ``input_key`` in an HF ``Features`` schema can carry a source file path."""
    if not features:
        return True
    if not has_field(features, input_key):
        return False
    import datasets
    feat = get_field(features, input_key)
    if isinstance(feat, datasets.Image):
        return True
    if isinstance(feat, Mapping) and 'path' in feat:
        return True
    if isinstance(feat, datasets.Value) and getattr(feat, 'dtype', None) in ('string', 'large_string'):
        return True
    return False


def _disable_hf_decoders(
        node: Any,
        needed_paths: Collection[str],
        raw_paths: Collection[str] = (),
        selected_all: bool = False,
        force_raw: bool = False,
) -> Tuple[Any, bool]:
    """Return ``(updated_node, changed)`` with ``decode=False`` on unrequested or raw-requested HF leaves."""
    if selected_all and not raw_paths and not force_raw:
        return node, False
    import datasets
    if isinstance(node, Mapping):
        updated = {}
        any_changed = False
        for key, value in node.items():
            c_whole, c_needed = child_field_paths(node, key, needed_paths)
            r_whole, c_raw = child_field_paths(node, key, raw_paths)
            new_val, changed = _disable_hf_decoders(
                value,
                c_needed,
                c_raw,
                selected_all=selected_all or c_whole,
                force_raw=force_raw or r_whole,
            )
            updated[key] = new_val
            any_changed = any_changed or changed
        if not any_changed:
            return node, False
        return (datasets.Features(updated) if isinstance(node, datasets.Features) else updated), True

    if hasattr(node, 'feature'):
        new_inner, changed = _disable_hf_decoders(
            node.feature,
            needed_paths,
            raw_paths,
            selected_all=selected_all,
            force_raw=force_raw,
        )
        if not changed:
            return node, False
        cloned = copy.copy(node)
        cloned.feature = new_inner
        return cloned, True

    if isinstance(node, (list, tuple)) and len(node) == 1:
        new_inner, changed = _disable_hf_decoders(
            node[0],
            needed_paths,
            raw_paths,
            selected_all=selected_all,
            force_raw=force_raw,
        )
        if not changed:
            return node, False
        return ([new_inner] if isinstance(node, list) else (new_inner,)), True

    if (force_raw or not selected_all) and hasattr(node, 'decode_example') and getattr(node, 'decode', True):
        cloned = copy.copy(node)
        cloned.decode = False
        return cloned, True

    return node, False


class _ProjectedHfDataset:
    """Decode map-style rows with a local Features schema using the public Arrow view."""

    def __init__(self, ds: Any, features: Any):
        self._ds = ds.with_format('arrow')
        self._features = features
        self._token_per_repo_id = getattr(ds, '_token_per_repo_id', None) or None

    def _decode_row(self, table: Any) -> Dict[str, Any]:
        return self._features.decode_example(table.to_pylist()[0], token_per_repo_id=self._token_per_repo_id)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._decode_row(self._ds[index])

    def __iter__(self):
        for table in self._ds:
            yield self._decode_row(table)

    def __len__(self) -> int:
        return len(self._ds)


def hf_tuple_dataset(ds: Any, input_key: str) -> Any:
    """Keep a nested input image encoded while preserving native decoding for tuple targets and extras."""
    features = ds.info.features
    if '/' not in input_key or not features or input_key in features:
        return ds
    import datasets
    feature = get_field(features, input_key)
    if isinstance(feature, datasets.Image) and feature.decode:
        features, _ = _disable_hf_decoders(features, (), raw_paths=(input_key,), selected_all=True)
        return _ProjectedHfDataset(ds, features)
    return ds


def _apply_hf_features(ds: Any, new_features: Any, changed_cols: Sequence[str]) -> Any:
    """Apply ``decode=False`` feature updates without triggering a full dataset rewrite."""
    import datasets

    if not isinstance(ds, datasets.Dataset):
        return ds.cast(new_features) if hasattr(ds, 'cast') else ds

    leaf_cols = [
        col for col in changed_cols
        if hasattr(new_features[col], 'decode_example') and hasattr(ds, 'cast_column')
    ]
    nested_cols = [col for col in changed_cols if col not in leaf_cols]
    if nested_cols:
        if hasattr(ds, 'with_format'):
            return _ProjectedHfDataset(ds, new_features)
        if hasattr(ds, 'cast'):
            return ds.cast(new_features)

    for col in leaf_cols:
        ds = ds.cast_column(col, new_features[col])
    return ds


def project_hf_dataset(
        ds: Any,
        needed_paths: Collection[str],
        raw_paths: Collection[str] = (),
) -> Any:
    """Project top-level HF columns and disable decoding on unrequested nested media features."""
    ds_features = getattr(ds, 'features', None)
    avail_cols = (
        list(ds.column_names) if getattr(ds, 'column_names', None)
        else (list(ds_features.keys()) if ds_features else None)
    )
    if avail_cols and hasattr(ds, 'select_columns'):
        col_map = {col: None for col in avail_cols}
        selected = []
        for col in avail_cols:
            whole, sub = child_field_paths(col_map, col, needed_paths)
            if whole or sub:
                selected.append(col)
        if not selected:
            selected = avail_cols[:1]
        if selected != avail_cols:
            ds = ds.select_columns(selected)

    ds_features = getattr(ds, 'features', None)
    if ds_features:
        new_features, changed = _disable_hf_decoders(ds_features, needed_paths, raw_paths)
        if changed:
            changed_cols = [col for col in new_features if new_features[col] is not ds_features[col]]
            if changed_cols:
                ds = _apply_hf_features(ds, new_features, changed_cols)
    return ds
