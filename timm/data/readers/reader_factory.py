import os
from typing import Any, Optional, Tuple

from .reader import normalize_columns
from .reader_image_folder import ReaderImageFolder
from .reader_image_in_tar import ReaderImageInTar


def _parse_reader_name(name: str) -> Tuple[str, str]:
    """Split a reader/dataset name into ``(lowercase_prefix, remainder)``.

    Only the prefix is lowercased so HF / TFDS dataset names and local paths preserve case.
    Bare ``'jsonl'`` without ``'/'`` is also recognized as the ``jsonl`` prefix.
    """
    prefix, sep, rest = name.partition('/')
    if sep:
        return prefix.lower(), rest
    if prefix.lower() == 'jsonl':
        return 'jsonl', ''
    return '', name


def _check_dataset_info_supported(prefix: str, dataset_info: Any) -> None:
    if dataset_info is not None and dataset_info is not False and dataset_info != '' and prefix != 'jsonl':
        raise ValueError("Argument 'dataset_info' is only supported for 'jsonl' datasets.")


def create_reader(
        name: str,
        root: Optional[str] = None,
        split: str = 'train',
        **kwargs,
):
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    prefix, name = _parse_reader_name(name)

    # FIXME additional_features is only supported by ReaderHfds and ReaderImageJsonl for now.
    additional_features = kwargs.pop('additional_features', None)
    if additional_features is not None and kwargs.get('columns') is not None:
        raise ValueError(
            "Pass extra field names in 'columns' rather than combining 'columns' with 'additional_features'."
        )
    dataset_info = kwargs.pop('dataset_info', None)
    _check_dataset_info_supported(prefix, dataset_info)

    # FIXME improve the selection right now just tfds prefix or fallback path, will need options to
    # explicitly select other options shortly
    if prefix == 'hfds':
        from .reader_hfds import ReaderHfds  # defer Hf datasets import
        reader = ReaderHfds(name=name, root=root, split=split, additional_features=additional_features, **kwargs)
    elif prefix == 'hfids':
        from .reader_hfids import ReaderHfids  # defer HF datasets import
        reader = ReaderHfids(name=name, root=root, split=split, **kwargs)
    elif prefix == 'tfds':
        from .reader_tfds import ReaderTfds  # defer tensorflow import
        reader = ReaderTfds(name=name, root=root, split=split, **kwargs)
    elif prefix == 'wds':
        from .reader_wds import ReaderWds
        kwargs.pop('download', False)
        reader = ReaderWds(root=root, name=name, split=split, **kwargs)
    elif prefix == 'jsonl':
        from .reader_image_jsonl import ReaderImageJsonl
        reader = ReaderImageJsonl(
            root=root,
            name=name,
            split=split,
            dataset_info=dataset_info,
            additional_features=additional_features,
            **kwargs,
        )
    else:
        raw_target_key = kwargs.get('target_key')
        if raw_target_key is False or raw_target_key == '':
            cols = normalize_columns(kwargs.get('columns'))
            if cols is not None and 'target' in cols:
                raise ValueError("Cannot request 'target' in columns when target_key is disabled.")
            kwargs.pop('target_key', None)
        assert os.path.exists(root)
        # default fallback path (backwards compat), use image tar if root is a .tar file, otherwise image folder
        # FIXME support split here or in reader?
        if os.path.isfile(root) and os.path.splitext(root)[1] == '.tar':
            reader = ReaderImageInTar(root, **kwargs)
        else:
            reader = ReaderImageFolder(root, **kwargs)
    return reader
