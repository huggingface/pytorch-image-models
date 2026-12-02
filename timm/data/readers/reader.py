from abc import abstractmethod
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

from .targets import get_field, has_field

RESERVED_COLUMNS = ('input', 'target', 'filename')
PATH_FILENAME_KEYS = ('file_name', 'filename')
ID_FILENAME_KEYS = ('sample_id', 'sample_name', 'image_id', 'id')


def normalize_columns(columns: Optional[Union[str, Sequence[str]]]) -> Optional[Tuple[str, ...]]:
    """Validate and normalize a ``columns`` specification to a non-empty tuple of unique field names."""
    if columns is None:
        return None
    if isinstance(columns, str):
        cols = (columns,)
    elif isinstance(columns, Sequence) and not isinstance(columns, (bytes, bytearray)):
        cols = tuple(columns)
    else:
        raise TypeError(f"Expected 'columns' to be a sequence of column names, got {type(columns).__name__}.")
    if not cols:
        raise ValueError("'columns' must contain at least one column name.")
    for col in cols:
        if not isinstance(col, str) or not col:
            raise ValueError(f"Invalid column name {col!r} in 'columns'; expected non-empty strings.")
    if len(set(cols)) != len(cols):
        raise ValueError(f"Duplicate column names in 'columns': {cols}.")
    return cols


def normalize_filename_value(
        value: Any,
        field: str,
        reader_name: str,
        context: str = '',
) -> Optional[str]:
    """Normalize a raw sample name/ID scalar to ``str``, returning ``None`` when missing or empty."""
    if hasattr(value, 'item') and getattr(value, 'ndim', None) == 0:
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='replace')
    if value is None or value == '':
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        loc = f' ({context})' if context else ''
        raise ValueError(
            f"{reader_name}: field '{field}'{loc} must be a string or integer sample identifier, "
            f'got {type(value).__name__}.'
        )
    return str(value)


def warn_streaming_filenames(stacklevel: int = 2) -> None:
    """Emit a deprecation warning when ``filenames()`` is called on a streaming dataset or reader."""
    warnings.warn(
        "filenames() on streaming datasets runs a separate single-process pass, will not match multi-worker "
        "loader order, and is deprecated; iterate with columns=('filename',) or columns=('input', 'filename') "
        'instead.',
        FutureWarning,
        stacklevel=stacklevel,
    )


class Reader:
    def __init__(
            self,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
            additional_features: Optional[Union[str, Sequence[str]]] = None,
            supports_record_fields: bool = True,
    ):
        if columns is not None and additional_features is not None:
            raise ValueError(
                "Pass extra field names in 'columns' rather than combining 'columns' with 'additional_features'."
            )
        if filename_key is not None and (not isinstance(filename_key, str) or not filename_key):
            raise ValueError("'filename_key' must be a non-empty string when specified.")
        self.columns = normalize_columns(columns)
        self.want_input = True if self.columns is None else ('input' in self.columns)
        self.want_target = True if self.columns is None else ('target' in self.columns)
        self.want_filename = False if self.columns is None else ('filename' in self.columns)
        self.extra_columns: Tuple[str, ...] = (
            () if self.columns is None else tuple(c for c in self.columns if c not in RESERVED_COLUMNS)
        )
        self.filename_key = filename_key
        self.filename_basename = bool(filename_basename)
        if not supports_record_fields:
            if self.filename_key is not None:
                raise ValueError(f"{type(self).__name__} does not support 'filename_key'.")
            if self.extra_columns:
                raise ValueError(
                    f'{type(self).__name__} does not support extra record columns {list(self.extra_columns)}.'
                )

    def _resolve_has_targets(self, target_key: Any) -> bool:
        target_disabled = target_key is False or target_key == ''
        if self.columns is not None:
            if self.want_target and target_disabled:
                raise ValueError("Cannot request 'target' in columns when target_key is disabled.")
            return self.want_target
        return not target_disabled

    def _validate_schema(
            self,
            features: Any,
            *,
            input_key: Optional[str] = None,
            has_source_path: bool = False,
    ) -> None:
        if not features:
            return
        reader_name = type(self).__name__
        avail = sorted(features.keys())
        if self.want_input and input_key is not None and not has_field(features, input_key):
            raise ValueError(f"{reader_name}: input_key '{input_key}' not found in dataset features {avail}.")
        if self.filename_key is not None and not has_field(features, self.filename_key):
            raise ValueError(
                f"{reader_name}: filename_key '{self.filename_key}' not found in dataset features {avail}."
            )
        missing_extras = [col for col in self.extra_columns if not has_field(features, col)]
        if missing_extras:
            raise ValueError(f'{reader_name}: column(s) {missing_extras} not found in dataset features {avail}.')
        if self.want_filename and self.filename_key is None and not has_source_path:
            if not any(key in features for key in (*PATH_FILENAME_KEYS, *ID_FILENAME_KEYS)):
                raise ValueError(
                    f'{reader_name}: could not resolve sample filename from dataset features {avail}. '
                    f"Specify filename_key=... or omit 'filename' from columns."
                )

    def _filename_field_paths(self, features: Any, source_path_key: Optional[str] = None) -> List[str]:
        if self.filename_key is not None:
            return [self.filename_key]
        candidates = (*PATH_FILENAME_KEYS, source_path_key, *ID_FILENAME_KEYS)
        return [key for key in candidates if key and (not features or has_field(features, key))]

    def _needed_field_paths(
            self,
            features: Any,
            input_key: str,
            target_key: Optional[str],
            target_keys: Optional[Sequence[str]],
            *,
            source_path_key: Optional[str] = None,
            additional_features: Optional[Sequence[str]] = None,
            for_filenames: bool = False,
    ) -> List[str]:
        if for_filenames:
            return self._filename_field_paths(features, source_path_key)
        paths = [input_key] if self.want_input else []
        if target_key:
            paths.extend(target_keys or (target_key,))
        if self.want_filename:
            paths.extend(self._filename_field_paths(features, source_path_key))
        paths.extend(self.extra_columns)
        paths.extend(additional_features or ())
        return list(dict.fromkeys(paths))

    def _resolve_explicit_filename(
            self,
            record: Mapping[str, Any],
            *,
            context: str = '',
            available_fields: Optional[Sequence[str]] = None,
    ) -> str:
        assert self.filename_key is not None
        reader_name = type(self).__name__
        loc = f' ({context})' if context else ''
        if not has_field(record, self.filename_key):
            fields = sorted(available_fields) if available_fields is not None else sorted(record.keys())
            raise ValueError(
                f"{reader_name}: filename_key '{self.filename_key}'{loc} not found, available fields: {fields}."
            )
        norm = normalize_filename_value(
            get_field(record, self.filename_key), self.filename_key, reader_name, context=context
        )
        if norm is None:
            raise ValueError(f"{reader_name}: filename_key '{self.filename_key}'{loc} is missing or empty.")
        return norm

    def _resolve_record_filename(
            self,
            record: Mapping[str, Any],
            *,
            source_path: Any = None,
            source_field: str = 'image',
            basename: Optional[bool] = None,
            context: str = '',
            available_fields: Optional[Sequence[str]] = None,
    ) -> str:
        if self.filename_key is not None:
            return self._resolve_explicit_filename(record, context=context, available_fields=available_fields)

        use_basename = self.filename_basename if basename is None else basename
        reader_name = type(self).__name__
        for key in PATH_FILENAME_KEYS:
            if key in record:
                norm = normalize_filename_value(record[key], key, reader_name, context=context)
                if norm is not None:
                    return os.path.basename(norm) if use_basename else norm

        if source_path is not None:
            norm = normalize_filename_value(source_path, source_field, reader_name, context=context)
            if norm is not None:
                return os.path.basename(norm) if use_basename else norm

        for key in ID_FILENAME_KEYS:
            if key in record:
                norm = normalize_filename_value(record[key], key, reader_name, context=context)
                if norm is not None:
                    return norm

        loc = f' ({context})' if context else ''
        fields = sorted(available_fields) if available_fields is not None else sorted(record.keys())
        raise ValueError(
            f'{reader_name}: could not resolve sample filename{loc}; available fields: {fields}. '
            f"Specify filename_key=... or omit 'filename' from columns."
        )

    def _extract_extra_columns(
            self,
            record: Mapping[str, Any],
            *,
            context: str = '',
            available_fields: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if not self.extra_columns:
            return {}
        missing = [col for col in self.extra_columns if not has_field(record, col)]
        if missing:
            loc = f' ({context})' if context else ''
            fields = sorted(available_fields) if available_fields is not None else sorted(record.keys())
            raise ValueError(
                f'{type(self).__name__}: column(s) {missing}{loc} not found, available fields: {fields}.'
            )
        return {col: get_field(record, col) for col in self.extra_columns}

    def _build_sample_dict(
            self,
            input_val: Any = None,
            target_val: Any = None,
            filename_val: Optional[str] = None,
            extras: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        assert self.columns is not None
        sample: Dict[str, Any] = {}
        for col in self.columns:
            if col == 'input':
                sample['input'] = input_val
            elif col == 'target':
                sample['target'] = target_val
            elif col == 'filename':
                sample['filename'] = filename_val
            else:
                sample[col] = extras[col]  # type: ignore[index]
        return sample

    def _build_structured_sample(
            self,
            record: Mapping[str, Any],
            *,
            input_val: Any = None,
            target_val: Any = None,
            source_path: Any = None,
            source_field: str = 'image',
            context: str = '',
            available_fields: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        filename_val = (
            self._resolve_record_filename(
                record,
                source_path=source_path,
                source_field=source_field,
                context=context,
                available_fields=available_fields,
            )
            if self.want_filename else None
        )
        extras = (
            self._extract_extra_columns(record, context=context, available_fields=available_fields)
            if self.extra_columns else None
        )
        return self._build_sample_dict(
            input_val=input_val,
            target_val=target_val,
            filename_val=filename_val,
            extras=extras,
        )

    @abstractmethod
    def _filename(self, index: int, basename: bool = False, absolute: bool = False) -> str:
        pass

    def filename(self, index: int, basename: bool = False, absolute: bool = False) -> str:
        return self._filename(index, basename=basename, absolute=absolute)

    def filenames(self, basename: bool = False, absolute: bool = False) -> List[str]:
        """Return filenames in static reader index order.

        For DataLoader consumers that need sample names aligned with retries, shuffling, or multi-worker
        streaming, pass ``columns=('input', 'filename')`` instead.
        """
        return [self._filename(index, basename=basename, absolute=absolute) for index in range(len(self))]
