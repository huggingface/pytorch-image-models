""" Dataset reader that wraps Hugging Face datasets

Hacked together by / Copyright 2022 Ross Wightman
"""
import io
from typing import List, Optional, Sequence, Union

try:
    import datasets
except ImportError as e:
    print("Please install Hugging Face datasets package `pip install datasets`.")
    raise e
from .class_map import load_class_map, remap_target
from .reader import Reader
from ._hfds import (
    get_class_labels,
    hf_has_image_path,
    hf_tuple_dataset,
    is_string_target_feature,
    project_hf_dataset,
    remote_code_kwargs,
)
from .targets import (
    check_target_format,
    get_field,
    has_field,
    multi_field_class_to_idx,
    multi_field_target,
    parse_target_keys,
)


class ReaderHfds(Reader):

    def __init__(
            self,
            name: str,
            root: Optional[str] = None,
            split: str = 'train',
            class_map: dict = None,
            input_key: str = 'image',
            target_key: str = 'label',
            target_format: Optional[str] = None,
            additional_features: Optional[List[str]] = None,
            download: bool = False,
            trust_remote_code: bool = False,
            *,
            columns: Optional[Union[str, Sequence[str]]] = None,
            filename_key: Optional[str] = None,
            filename_basename: bool = False,
    ):
        """
        """
        super().__init__(
            columns=columns,
            filename_key=filename_key,
            filename_basename=filename_basename,
            additional_features=additional_features,
        )
        self.name = name
        self.root = root
        self.split = split
        self.dataset = datasets.load_dataset(
            name,  # 'name' maps to path arg in hf datasets
            split=split,
            cache_dir=self.root,  # timm doesn't expect hidden cache dir for datasets, specify a path if root set
            **remote_code_kwargs(trust_remote_code),
        )
        orig_features = self.dataset.info.features
        self._available_fields = sorted(self.dataset.column_names)
        self._has_img_path = hf_has_image_path(orig_features, input_key)
        self._auto_filename = self.want_filename and self.filename_key is None
        self._validate_schema(orig_features, input_key=input_key, has_source_path=self._has_img_path)
        if self.want_input and not orig_features:
            root_col = input_key.split('/', 1)[0]
            if input_key not in self.dataset.column_names and root_col not in self.dataset.column_names:
                raise ValueError(
                    f"ReaderHfds: input_key '{input_key}' not found in dataset columns {self._available_fields}."
                )

        need_input_col = self.want_input or (self._auto_filename and self._has_img_path)
        if need_input_col and input_key in self.dataset.column_names and hasattr(self.dataset, 'cast_column'):
            # leave decode for caller (handles Image, binary, and path columns), plus keep original path names
            self.dataset = self.dataset.cast_column(input_key, datasets.Image(decode=False))

        self.image_key = input_key
        self.has_targets = self.want_target
        self.remap_class = False
        self._has_string_targets = False
        if self.has_targets:
            self.label_key = target_key
            self.target_keys = parse_target_keys(self.label_key)  # comma separated keys select binary fields
            self.dense_target = check_target_format(target_format, self.target_keys) == 'multihot'
            if self.target_keys:
                source_classes = multi_field_class_to_idx(self.target_keys, self.dataset.info.features)
            else:
                source_classes = get_class_labels(self.dataset.info, self.label_key)
                if not self.dense_target:
                    self._has_string_targets = is_string_target_feature(self.dataset.info, self.label_key)
            self._source_names = {index: name for name, index in source_classes.items()}
            if class_map:
                self.class_to_idx = load_class_map(class_map)
                self.remap_class = True
            else:
                self.class_to_idx = source_classes
        else:
            self.label_key = None
            self.target_keys = None
            self.dense_target = False
            self._source_names = {}
            self.class_to_idx = {}
        self.split_info = self.dataset.info.splits.get(split) if self.dataset.info.splits else None
        self.num_samples = len(self.dataset)

        if additional_features is not None:
            if isinstance(additional_features, list):
                self.additional_features = additional_features
            else:
                self.additional_features = [additional_features]
        else:
            self.additional_features = None

        if self.columns is not None:
            needed_paths = self._needed_field_paths(
                features=self.dataset.info.features,
                input_key=self.image_key,
                target_key=self.label_key,
                target_keys=self.target_keys,
                source_path_key=self.image_key if self._has_img_path else None,
            )
            self._iter_dataset = project_hf_dataset(
                self.dataset,
                needed_paths,
                raw_paths=(self.image_key,) if need_input_col else (),
            )
        else:
            self._iter_dataset = hf_tuple_dataset(self.dataset, self.image_key)
        self._filename_dataset = None

    def _open_image(self, raw_img, index):
        if isinstance(raw_img, dict):
            if raw_img.get('bytes'):
                return io.BytesIO(raw_img['bytes'])
            if raw_img.get('path'):
                return open(raw_img['path'], 'rb')
            raise OSError(f"Empty image bytes and path for '{self.image_key}' at index {index}.")
        if isinstance(raw_img, (bytes, bytearray, memoryview)):
            return io.BytesIO(raw_img)
        if isinstance(raw_img, str):
            return open(raw_img, 'rb')
        return raw_img

    def _getitem_columns(self, index):
        item = self._iter_dataset[index]
        raw_img = None
        if self.want_input:
            raw_img = get_field(item, self.image_key)
        elif self._auto_filename and has_field(item, self.image_key):
            raw_img = get_field(item, self.image_key)
        source_path = None
        if self._auto_filename and raw_img is not None:
            source_path = (
                raw_img.get('path') if isinstance(raw_img, dict)
                else (raw_img if isinstance(raw_img, str) else None)
            )
        label = self._get_target(item, index=index)
        sample = self._build_structured_sample(
            item,
            input_val=None,
            target_val=label,
            source_path=source_path,
            source_field=self.image_key,
            available_fields=self._available_fields,
        )
        if self.want_input:
            sample['input'] = self._open_image(raw_img, index)
        return sample

    def __getitem__(self, index):
        if self.columns is not None:
            return self._getitem_columns(index)
        item = self._iter_dataset[index]
        label = self._get_target(item, index=index)
        features = (
            [get_field(item, feat) for feat in self.additional_features]
            if self.additional_features is not None else None
        )
        image = self._open_image(get_field(item, self.image_key), index)
        if features is not None:
            return image, label, *features
        return image, label

    def _get_target(self, item, index=None):
        if not self.has_targets:
            return None
        label = multi_field_target(item, self.target_keys) if self.target_keys else get_field(item, self.label_key)
        if self.remap_class:
            try:
                label = remap_target(label, self.class_to_idx, self._source_names, dense=self.dense_target)
            except KeyError as e:
                loc = f' at index {index}' if index is not None else ''
                raise ValueError(
                    f"Label {e.args[0]!r} for key '{self.label_key}'{loc} in HF dataset '{self.name}' "
                    f"(split='{self.split}') not found in class_map."
                ) from e
        return label

    def iter_targets(self):
        """Iterate over the targets in dataset order, without reading image data."""
        if not self.has_targets:
            for _ in range(len(self.dataset)):
                yield None
            return
        target_paths = self.target_keys or (self.label_key,)
        for index, item in enumerate(project_hf_dataset(self.dataset, target_paths)):
            yield self._get_target(item, index=index)

    def __len__(self):
        return len(self.dataset)

    def _filename(self, index, basename=False, absolute=False):
        if self._filename_dataset is None:
            fn_ds = self.dataset
            need_img_path = self.filename_key is None and self._has_img_path
            if need_img_path and self.image_key in fn_ds.column_names and hasattr(fn_ds, 'cast_column'):
                feat = fn_ds.features.get(self.image_key) if getattr(fn_ds, 'features', None) else None
                if not (isinstance(feat, datasets.Image) and not getattr(feat, 'decode', True)):
                    fn_ds = fn_ds.cast_column(self.image_key, datasets.Image(decode=False))
            fn_paths = self._filename_field_paths(fn_ds.info.features, self.image_key if need_img_path else None)
            self._filename_dataset = project_hf_dataset(
                fn_ds,
                fn_paths,
                raw_paths=(self.image_key,) if need_img_path else (),
            )
        item = self._filename_dataset[index]
        if self.filename_key is not None:
            return self._resolve_explicit_filename(item, available_fields=self._available_fields)
        raw_img = get_field(item, self.image_key) if has_field(item, self.image_key) else None
        source_path = (
            raw_img.get('path') if isinstance(raw_img, dict)
            else (raw_img if isinstance(raw_img, str) else None)
        )
        try:
            return self._resolve_record_filename(
                item,
                source_path=source_path,
                source_field=self.image_key,
                basename=basename,
                available_fields=self._available_fields,
            )
        except ValueError:
            return str(index)
