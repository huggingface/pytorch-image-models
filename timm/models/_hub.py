import hashlib
import json
import logging
import os
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch.hub import HASH_REGEX, download_url_to_file, urlparse

try:
    from torch.hub import get_dir
except ImportError:
    from torch.hub import _get_torch_home as get_dir

try:
    import safetensors.torch
    _has_safetensors = True
except ImportError:
    _has_safetensors = False

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from timm import __version__
from ._helpers import _torch_load, load_state_dict
from ._input import _get_global_pool, _validate_input_size, get_model_args, get_model_input_config
from ._pretrained import filter_pretrained_cfg

try:
    from huggingface_hub import HfApi, hf_hub_download, model_info
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
    hf_hub_download = partial(hf_hub_download, library_name="timm", library_version=__version__)
    _has_hf_hub = True
except ImportError:
    hf_hub_download = None
    _has_hf_hub = False

_logger = logging.getLogger(__name__)

__all__ = ['get_cache_dir', 'download_cached_file', 'has_hf_hub', 'hf_split', 'load_model_config_from_hf',
           'load_state_dict_from_hf', 'save_config_for_hf', 'save_for_hf', 'push_to_hf_hub']

# Default name for a weights file hosted on the Huggingface Hub.
HF_WEIGHTS_NAME = "pytorch_model.bin"  # default pytorch pkl
HF_SAFE_WEIGHTS_NAME = "model.safetensors"  # safetensors version
HF_OPEN_CLIP_WEIGHTS_NAME = "open_clip_pytorch_model.bin"  # default pytorch pkl
HF_OPEN_CLIP_SAFE_WEIGHTS_NAME = "open_clip_model.safetensors"  # safetensors version


def get_cache_dir(child_dir: str = ''):
    """
    Returns the location of the directory where models are cached (and creates it if necessary).
    """
    # Issue warning to move data if old env is set
    if os.getenv('TORCH_MODEL_ZOO'):
        _logger.warning('TORCH_MODEL_ZOO is deprecated, please use env TORCH_HOME instead')

    hub_dir = get_dir()
    child_dir = () if not child_dir else (child_dir,)
    model_dir = os.path.join(hub_dir, 'checkpoints', *child_dir)
    os.makedirs(model_dir, exist_ok=True)
    return model_dir


def download_cached_file(
        url: Union[str, List[str], Tuple[str, str]],
        check_hash: bool = True,
        progress: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
):
    if isinstance(url, (list, tuple)):
        url, filename = url
    else:
        parts = urlparse(url)
        filename = os.path.basename(parts.path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    else:
        cache_dir = get_cache_dir()
    cached_file = os.path.join(cache_dir, filename)
    if not os.path.exists(cached_file):
        _logger.info('Downloading: "{}" to {}\n'.format(url, cached_file))
        hash_prefix = None
        if check_hash:
            r = HASH_REGEX.search(filename)  # r is Optional[Match[str]]
            hash_prefix = r.group(1) if r else None
        download_url_to_file(url, cached_file, hash_prefix, progress=progress)
    return cached_file


def check_cached_file(
        url: Union[str, List[str], Tuple[str, str]],
        check_hash: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
):
    if isinstance(url, (list, tuple)):
        url, filename = url
    else:
        parts = urlparse(url)
        filename = os.path.basename(parts.path)
    if not cache_dir:
        cache_dir = get_cache_dir()
    cached_file = os.path.join(cache_dir, filename)
    if os.path.exists(cached_file):
        if check_hash:
            r = HASH_REGEX.search(filename)  # r is Optional[Match[str]]
            hash_prefix = r.group(1) if r else None
            if hash_prefix:
                with open(cached_file, 'rb') as f:
                    hd = hashlib.sha256(f.read()).hexdigest()
                    if hd[:len(hash_prefix)] != hash_prefix:
                        return False
        return True
    return False


def has_hf_hub(necessary: bool = False):
    if not _has_hf_hub and necessary:
        # if no HF Hub module installed, and it is necessary to continue, raise error
        raise RuntimeError(
            'Hugging Face hub model specified but package not installed. Run `pip install huggingface_hub`.')
    return _has_hf_hub


def hf_split(hf_id: str):
    # FIXME I may change @ -> # and be parsed as fragment in a URI model name scheme
    rev_split = hf_id.split('@')
    assert 0 < len(rev_split) <= 2, 'hf_hub id should only contain one @ character to identify revision.'
    hf_model_id = rev_split[0]
    hf_revision = rev_split[-1] if len(rev_split) > 1 else None
    return hf_model_id, hf_revision


def load_cfg_from_json(json_file: Union[str, Path]):
    with open(json_file, "r", encoding="utf-8") as reader:
        text = reader.read()
    return json.loads(text)


def download_from_hf(
        model_id: str,
        filename: str,
        cache_dir: Optional[Union[str, Path]] = None,
):
    hf_model_id, hf_revision = hf_split(model_id)
    return hf_hub_download(
        hf_model_id,
        filename,
        revision=hf_revision,
        cache_dir=cache_dir,
    )


def _parse_model_cfg(
        cfg: Dict[str, Any],
        extra_fields: Dict[str, Any],
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """"""
    # legacy "single‑dict" → split
    if "pretrained_cfg" not in cfg:
        pretrained_cfg = cfg
        cfg = {
            "architecture": pretrained_cfg.pop("architecture"),
            "num_features": pretrained_cfg.pop("num_features", None),
            "pretrained_cfg": pretrained_cfg,
        }
        if "labels" in pretrained_cfg:                  # rename ‑‑> label_names
            pretrained_cfg["label_names"] = pretrained_cfg.pop("labels")

    pretrained_cfg = cfg["pretrained_cfg"]
    # Strip foreign weight-source fields from the artifact before binding the actual source.
    for key in ('url', 'file', 'state_dict', 'hf_hub_id'):
        pretrained_cfg.pop(key, None)
    if extra_fields.get('source') != 'hf-hub':
        pretrained_cfg.pop('hf_hub_filename', None)
    pretrained_cfg.update(extra_fields)

    # top‑level overrides
    if "num_classes" in cfg:
        pretrained_cfg["num_classes"] = cfg["num_classes"]
    if "label_names" in cfg:
        pretrained_cfg["label_names"] = cfg.pop("label_names")
    if "label_descriptions" in cfg:
        pretrained_cfg["label_descriptions"] = cfg.pop("label_descriptions")

    model_args = cfg.get("model_args")
    if model_args is None:
        model_args = {}
    elif not isinstance(model_args, dict):
        raise ValueError(f"Model config 'model_args' must be a dict, got {type(model_args).__name__}.")
    # Stored reconstruction arguments describe the saved weights, before the factory
    # applies any new target overrides. Repair older exports that retained source metadata.
    if model_args.get('dynamic_img_size') or model_args.get('strict_img_size') is False or model_args.get('use_naflex'):
        pretrained_cfg['fixed_input_size'] = False
    for key in ('input_size', 'test_input_size', 'min_input_size'):
        if pretrained_cfg.get(key) is not None:
            pretrained_cfg[key] = _validate_input_size(pretrained_cfg[key], name=key)
    if model_args.get('in_chans') is not None:
        in_chans = model_args['in_chans']
        input_size = pretrained_cfg.get('input_size') or (3, 224, 224)
        pretrained_cfg['input_size'] = _validate_input_size((in_chans, *input_size[1:]), name='input_size')
        for key in ('test_input_size', 'min_input_size'):
            if pretrained_cfg.get(key):
                pretrained_cfg[key] = _validate_input_size((in_chans, *pretrained_cfg[key][1:]), name=key)
    if model_args.get('img_size') is not None and pretrained_cfg.get('fixed_input_size', False):
        size = model_args['img_size']
        size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        input_size = pretrained_cfg.get('input_size') or (3, 224, 224)
        pretrained_cfg['input_size'] = _validate_input_size((input_size[0], *size), name='input_size')
    model_name = cfg["architecture"]
    return pretrained_cfg, model_name, model_args


def load_model_config_from_hf(
        model_id: str,
        cache_dir: Optional[Union[str, Path]] = None,
):
    """Original HF‑Hub loader (unchanged download, shared parsing)."""
    assert has_hf_hub(True)
    cfg_path = download_from_hf(model_id, "config.json", cache_dir=cache_dir)
    cfg = load_cfg_from_json(cfg_path)
    return _parse_model_cfg(cfg, {"hf_hub_id": model_id, "source": "hf-hub"})


def load_model_config_from_path(
        model_path: Union[str, Path],
):
    """Load from ``<model_path>/config.json`` on the local filesystem."""
    model_path = Path(model_path)
    cfg_file = model_path / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_file}")
    cfg = load_cfg_from_json(cfg_file)
    extra_fields = {"file": str(model_path), "source": "local-dir"}
    return _parse_model_cfg(cfg, extra_fields=extra_fields)


def load_state_dict_from_hf(
        model_id: str,
        filename: str = HF_WEIGHTS_NAME,
        weights_only: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
):
    assert has_hf_hub(True)
    hf_model_id, hf_revision = hf_split(model_id)

    # Load directly via safetensors if that's what the filename specifies
    if filename.endswith(".safetensors"):
        assert _has_safetensors, "`pip install safetensors` to use .safetensors"
        cached_safe_file = hf_hub_download(
            repo_id=hf_model_id,
            filename=filename,
            revision=hf_revision,
            cache_dir=cache_dir,
        )
        return safetensors.torch.load_file(cached_safe_file, device="cpu")

    # Look for .safetensors alternatives and load from it if it exists
    if _has_safetensors:
        for safe_filename in _get_safe_alternatives(filename):
            try:
                cached_safe_file = hf_hub_download(
                    repo_id=hf_model_id,
                    filename=safe_filename,
                    revision=hf_revision,
                    cache_dir=cache_dir,
                )
                _logger.info(
                    f"[{model_id}] Safe alternative available for '{filename}' "
                    f"(as '{safe_filename}'). Loading weights using safetensors.")
                return safetensors.torch.load_file(cached_safe_file, device="cpu")
            except EntryNotFoundError:
                pass

    # Otherwise, load using pytorch.load
    cached_file = hf_hub_download(
        hf_model_id,
        filename=filename,
        revision=hf_revision,
        cache_dir=cache_dir,
    )
    _logger.debug(f"[{model_id}] Safe alternative not found for '{filename}'. Loading weights using default pytorch.")
    state_dict = _torch_load(cached_file, map_location='cpu', weights_only=weights_only)

    return state_dict


_PREFERRED_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "pytorch_model.pth",
    "model.pth",
    "open_clip_model.safetensors",
    "open_clip_pytorch_model.safetensors",
    "open_clip_pytorch_model.bin",
    "open_clip_pytorch_model.pth",
)
_EXT_PRIORITY = ('.safetensors', '.pth', '.pth.tar', '.bin')


def load_state_dict_from_path(
        path: Union[str, Path],
        weights_only: bool = True,
):
    path = Path(path)
    found_file = None
    for fname in _PREFERRED_FILES:
        p = path / fname
        if p.exists():
            _logger.info(f"Found preferred checkpoint: {p.name}")
            found_file = p
            break

    if found_file is None:
        # fallback: first match per‑extension class, in extension priority order
        for ext in _EXT_PRIORITY:
            files = sorted(path.glob(f"*{ext}"))
            if files:
                if len(files) > 1:
                    names = [f.name for f in files]
                    _logger.warning(
                        f"Multiple {ext} checkpoints in {path}: {names}. "
                        f"Using '{files[0].name}'."
                    )
                found_file = files[0]
                break

    if not found_file:
        raise RuntimeError(f"No suitable checkpoints found in {path}.")

    state_dict = load_state_dict(found_file, weights_only=weights_only)

    return state_dict


def load_custom_from_hf(
        model_id: str,
        filename: str,
        model: torch.nn.Module,
        cache_dir: Optional[Union[str, Path]] = None,
):
    assert has_hf_hub(True)
    hf_model_id, hf_revision = hf_split(model_id)
    cached_file = hf_hub_download(
        hf_model_id,
        filename=filename,
        revision=hf_revision,
        cache_dir=cache_dir,
    )
    return model.load_pretrained(cached_file)


def _build_hf_config(
        model: torch.nn.Module,
        model_config: Optional[dict] = None,
        model_args: Optional[dict] = None,
        data_config: Optional[dict] = None,
        dataset_info: Optional[Any] = None,
) -> str:
    """Validate export settings and serialize ``config.json`` content in memory."""
    from timm.data.model_config import resolve_input_data_config

    model_config = deepcopy(model_config or {})
    hf_config = {}
    pretrained_cfg = deepcopy(
        filter_pretrained_cfg(
            {k: v for k, v in model.pretrained_cfg.items() if k != 'state_dict'},
            remove_source=True,
            remove_null=True,
        )
    )
    pretrained_cfg.update(model_config.pop('pretrained_cfg', {}))
    current_input = get_model_input_config(model)
    export_args = model_config.pop('model_args', {})
    export_args.update(model_args or {})
    current_args = get_model_args(model, export_args)
    for key, value in current_args.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError) as e:
            raise ValueError(f'Model argument {key!r} is not serializable; provide a model_args replacement.') from e
    pretrained_cfg.update(resolve_input_data_config(model, args=data_config, pretrained_cfg=pretrained_cfg))
    # explicit export preprocessing replaces the source checkpoint's test time recommendations, unless given too
    data_config = data_config or {}
    if data_config.get('test_input_size') is not None:
        pretrained_cfg['test_input_size'] = tuple(data_config['test_input_size'])
        pretrained_cfg.pop('test_pool_size', None)
    elif data_config.get('input_size') is not None or data_config.get('img_size') is not None:
        pretrained_cfg.pop('test_input_size', None)
        pretrained_cfg.pop('test_pool_size', None)
    if data_config.get('test_crop_pct') is not None:
        pretrained_cfg['test_crop_pct'] = data_config['test_crop_pct']
    elif data_config.get('crop_pct') is not None:
        pretrained_cfg.pop('test_crop_pct', None)
    pretrained_cfg['fixed_input_size'] = current_input['fixed_input_size']
    pretrained_cfg['first_conv'] = current_input['first_conv']
    pretrained_cfg['custom_load'] = False  # exports always contain native timm state dicts
    pretrained_cfg.pop('label_offset', None)  # any source label offset has already been applied
    if tuple(pretrained_cfg['input_size'][1:]) != tuple(model.pretrained_cfg['input_size'][1:]):
        pretrained_cfg['pool_size'] = None
    for key in ('test_input_size', 'min_input_size'):
        if pretrained_cfg.get(key):
            pretrained_cfg[key] = (current_input['input_size'][0], *pretrained_cfg[key][1:])
    if current_input['fixed_input_size']:
        pretrained_cfg.pop('test_input_size', None)
    if model.num_classes != pretrained_cfg.get('num_classes'):
        for key in ('label_names', 'label_descriptions', 'label_offset'):
            pretrained_cfg.pop(key, None)
    pretrained_cfg['num_classes'] = model.num_classes
    # set some values at root config level
    hf_config['architecture'] = pretrained_cfg.pop('architecture')
    hf_config['num_classes'] = model_config.pop('num_classes', model.num_classes)
    if hf_config['num_classes'] != model.num_classes:
        raise ValueError('Export num_classes must match the current model.')

    # NOTE these attr saved for informational purposes, do not impact model build
    hf_config['num_features'] = model_config.pop('num_features', model.num_features)
    global_pool_type = model_config.pop('global_pool', _get_global_pool(model))
    if isinstance(global_pool_type, str) and global_pool_type:
        hf_config['global_pool'] = global_pool_type

    # Save class label info
    if 'labels' in model_config:
        _logger.warning(
            "'labels' as a config field for is deprecated. Please use 'label_names' and 'label_descriptions'."
            " Renaming provided 'labels' field to 'label_names'.")
        model_config.setdefault('label_names', model_config.pop('labels'))

    info_label_cfg: Dict[str, Any] = {}
    if dataset_info is not None:
        from timm.data.dataset_info import dataset_info_to_label_config, load_dataset_info

        resolved_info = load_dataset_info(dataset_info, required=True)
        label_indices = resolved_info.label_indices()
        if model.num_classes <= 0 or any(idx < 0 or idx >= model.num_classes for idx in label_indices):
            raise ValueError(
                f'Dataset info label indices (max={max(label_indices) if label_indices else None}, '
                f'count={len(label_indices)}) do not fit model num_classes ({model.num_classes}).'
            )
        info_label_cfg = dataset_info_to_label_config(resolved_info)
        if isinstance(info_label_cfg.get('label_names'), list) and len(label_indices) < model.num_classes:
            _logger.warning(
                f'Dataset info provides {len(label_indices)} label names for a model with '
                f'{model.num_classes} classes.'
            )

    explicit_label_names = model_config.pop('label_names', None)
    explicit_label_descriptions = model_config.pop('label_descriptions', None)

    label_names = explicit_label_names if explicit_label_names is not None else info_label_cfg.get('label_names')
    if explicit_label_descriptions is not None:
        label_descriptions = explicit_label_descriptions
    elif explicit_label_names is None:
        label_descriptions = info_label_cfg.get('label_descriptions')
    else:
        label_descriptions = None

    if label_names:
        assert isinstance(label_names, (dict, list, tuple))
        # map label id (classifier index) -> unique label name (ie synset for ImageNet, MID for OpenImages)
        # can be a dict id: name if there are id gaps, or tuple/list if no gaps.
        hf_config['label_names'] = label_names
        pretrained_cfg.pop('label_names', None)
        pretrained_cfg.pop('label_descriptions', None)

    if label_descriptions:
        assert isinstance(label_descriptions, dict)
        # maps label names -> descriptions
        hf_config['label_descriptions'] = label_descriptions
        pretrained_cfg.pop('label_descriptions', None)

    if current_args:
        hf_config['model_args'] = current_args

    hf_config['pretrained_cfg'] = pretrained_cfg
    hf_config.update(model_config)
    return json.dumps(hf_config, indent=2)


def save_config_for_hf(
        model: torch.nn.Module,
        config_path: str,
        model_config: Optional[dict] = None,
        model_args: Optional[dict] = None,
        data_config: Optional[dict] = None,
        dataset_info: Optional[Any] = None,
):
    """Export configuration describing the current weights without modifying their source config.

    Reconstruction arguments are recorded by the model factory and supported resize
    methods. Pass ``model_args`` for explicit serializable replacements,
    ``data_config`` for the preprocessing used with the exported checkpoint, and
    ``dataset_info`` (a ``DatasetInfo``, metadata dict, or path accepted by
    ``load_dataset_info``, e.g. ``label_info.json``) to attach class labels.
    Note that sparse/dict ``label_names`` (e.g. ``{"1": "cat"}``) round-trip in native
    ``timm``, whereas downstream loaders such as ``transformers`` expect a dense
    ``label_names`` list covering ``0..num_classes-1``.
    """
    config_json = _build_hf_config(
        model,
        model_config=model_config,
        model_args=model_args,
        data_config=data_config,
        dataset_info=dataset_info,
    )
    with Path(config_path).open('w') as f:
        f.write(config_json)


def save_for_hf(
        model: torch.nn.Module,
        save_directory: str,
        model_config: Optional[dict] = None,
        model_args: Optional[dict] = None,
        safe_serialization: Union[bool, Literal["both"]] = False,
        data_config: Optional[dict] = None,
        dataset_info: Optional[Any] = None,
):
    """Save native weights and their current model and preprocessing configuration."""
    assert has_hf_hub(True)
    if safe_serialization is True or safe_serialization == "both":
        assert _has_safetensors, "`pip install safetensors` to use .safetensors"

    # Validate and serialize config.json before modifying any files on disk.
    config_json = _build_hf_config(
        model,
        model_config=model_config,
        model_args=model_args,
        data_config=data_config,
        dataset_info=dataset_info,
    )

    save_directory = Path(save_directory)
    save_directory.mkdir(exist_ok=True, parents=True)

    # Save model weights, either safely (using safetensors), or using legacy pytorch approach or both.
    tensors = model.state_dict()
    if safe_serialization is True or safe_serialization == "both":
        safetensors.torch.save_file(tensors, save_directory / HF_SAFE_WEIGHTS_NAME)
    if safe_serialization is False or safe_serialization == "both":
        torch.save(tensors, save_directory / HF_WEIGHTS_NAME)

    with (save_directory / 'config.json').open('w') as f:
        f.write(config_json)


def push_to_hf_hub(
        model: torch.nn.Module,
        repo_id: str,
        commit_message: str = 'Add model',
        token: Optional[str] = None,
        revision: Optional[str] = None,
        private: bool = False,
        create_pr: bool = False,
        model_config: Optional[dict] = None,
        model_card: Optional[dict] = None,
        model_args: Optional[dict] = None,
        task_name: str = 'image-classification',
        safe_serialization: Union[bool, Literal["both"]] = 'both',
        data_config: Optional[dict] = None,
        dataset_info: Optional[Any] = None,
):
    """
    Arguments:
        (...)
        model_args: Explicit reconstruction arguments supplementing those recorded by the factory.
        data_config: Preprocessing used with the exported checkpoint, including input size and normalization.
        dataset_info: Optional ``DatasetInfo``, metadata dict, or file path (e.g. ``label_info.json``)
            supplying ``label_names`` / ``label_descriptions`` for ``config.json``.
        safe_serialization (`bool` or `"both"`, *optional*, defaults to `False`):
            Whether to save the model using `safetensors` or the traditional PyTorch way (that uses `pickle`).
            Can be set to `"both"` in order to push both safe and unsafe weights.
    """
    api = HfApi(token=token, library_name="timm", library_version=__version__)

    # Create repo if it doesn't exist yet
    repo_url = api.create_repo(repo_id, private=private, exist_ok=True)

    # Can be different from the input `repo_id` if repo_owner was implicit
    repo_id = repo_url.repo_id

    # Check if README file already exist in repo
    has_readme = api.file_exists(repo_id=repo_id, filename="README.md", revision=revision)

    # Dump model and push to Hub
    with TemporaryDirectory() as tmpdir:
        # Save model weights and config.
        save_for_hf(
            model,
            tmpdir,
            model_config=model_config,
            model_args=model_args,
            data_config=data_config,
            dataset_info=dataset_info,
            safe_serialization=safe_serialization,
        )

        # Add readme if it does not exist
        if not has_readme:
            model_card = model_card or {}
            model_name = repo_id.split('/')[-1]
            readme_path = Path(tmpdir) / "README.md"
            readme_text = generate_readme(model_card, model_name, task_name=task_name)
            readme_path.write_text(readme_text, encoding='utf-8')

        # Upload model and return
        return api.upload_folder(
            repo_id=repo_id,
            folder_path=tmpdir,
            revision=revision,
            create_pr=create_pr,
            commit_message=commit_message,
        )


def generate_readme(
        model_card: dict,
        model_name: str,
        task_name: str = 'image-classification',
):
    tags = model_card.get('tags', None) or [task_name, 'timm', 'transformers']
    readme_text = "---\n"
    if tags:
        readme_text += "tags:\n"
        for t in tags:
            readme_text += f"- {t}\n"
    readme_text += f"pipeline_tag: {task_name}\n"
    readme_text += f"library_name: {model_card.get('library_name', 'timm')}\n"
    readme_text += f"license: {model_card.get('license', 'apache-2.0')}\n"
    if 'license_name' in model_card:
        readme_text += f"license_name: {model_card.get('license_name')}\n"
    if 'license_link' in model_card:
        readme_text += f"license_link: {model_card.get('license_link')}\n"
    if 'details' in model_card and 'Dataset' in model_card['details']:
        readme_text += 'datasets:\n'
        if isinstance(model_card['details']['Dataset'], (tuple, list)):
            for d in model_card['details']['Dataset']:
                readme_text += f"- {d.lower()}\n"
        else:
            readme_text += f"- {model_card['details']['Dataset'].lower()}\n"
        if 'Pretrain Dataset' in model_card['details']:
            if isinstance(model_card['details']['Pretrain Dataset'], (tuple, list)):
                for d in model_card['details']['Pretrain Dataset']:
                    readme_text += f"- {d.lower()}\n"
            else:
                readme_text += f"- {model_card['details']['Pretrain Dataset'].lower()}\n"
    readme_text += "---\n"
    readme_text += f"# Model card for {model_name}\n"
    if 'description' in model_card:
        readme_text += f"\n{model_card['description']}\n"
    if 'details' in model_card:
        readme_text += f"\n## Model Details\n"
        for k, v in model_card['details'].items():
            if isinstance(v, (list, tuple)):
                readme_text += f"- **{k}:**\n"
                for vi in v:
                    readme_text += f"  - {vi}\n"
            elif isinstance(v, dict):
                readme_text += f"- **{k}:**\n"
                for ki, vi in v.items():
                    readme_text += f"  - {ki}: {vi}\n"
            else:
                readme_text += f"- **{k}:** {v}\n"
    if 'usage' in model_card:
        readme_text += f"\n## Model Usage\n"
        readme_text += model_card['usage']
        readme_text += '\n'

    if 'comparison' in model_card:
        readme_text += f"\n## Model Comparison\n"
        readme_text += model_card['comparison']
        readme_text += '\n'

    if 'citation' in model_card:
        readme_text += f"\n## Citation\n"
        if not isinstance(model_card['citation'], (list, tuple)):
            citations = [model_card['citation']]
        else:
            citations = model_card['citation']
        for c in citations:
            readme_text += f"```bibtex\n{c}\n```\n"
    return readme_text


def _get_safe_alternatives(filename: str) -> Iterable[str]:
    """Returns potential safetensors alternatives for a given filename.

    Use case:
        When downloading a model from the Huggingface Hub, we first look if a .safetensors file exists and if yes, we use it.
        Main use case is filename "pytorch_model.bin" => check for "model.safetensors" or "pytorch_model.safetensors".
    """
    if filename == HF_WEIGHTS_NAME:
        yield HF_SAFE_WEIGHTS_NAME
    if filename == HF_OPEN_CLIP_WEIGHTS_NAME:
        yield HF_OPEN_CLIP_SAFE_WEIGHTS_NAME
    if filename not in (HF_WEIGHTS_NAME, HF_OPEN_CLIP_WEIGHTS_NAME) and filename.endswith(".bin"):
        yield filename[:-4] + ".safetensors"


def _get_license_from_hf_hub(model_id: Optional[str], hf_hub_id: Optional[str]) -> Optional[str]:
    """Retrieve license information for a model from Hugging Face Hub.

    Fetches the license field from the model card metadata on Hugging Face Hub
    for the specified model. Returns None if the model is not found, if
    huggingface_hub is not installed, or if the model is marked as "untrained".

    Args:
        model_id: The model identifier/name. In the case of None we assume an untrained model.
        hf_hub_id: The Hugging Face Hub organization/user ID. If it is None,
            we will return None as we cannot infer the license terms.

    Returns:
        The license string in lowercase if found, None otherwise.

    Note:
        Requires huggingface_hub package to be installed. Will log a warning
        and return None if the package is not available.
    """
    if not has_hf_hub(True):
        msg = "For updated license information run `pip install huggingface_hub`."
        _logger.warning(msg=msg)
        return None

    if not (model_id and hf_hub_id):
        return None

    repo_id: str = hf_hub_id + model_id

    try:
        info = model_info(repo_id=repo_id)

    except RepositoryNotFoundError:
        msg = f"Repository {repo_id} was not found. Manual inspection of license needed."
        _logger.warning(msg=msg)
        return None

    except Exception as _:
        msg = f"Error for {repo_id}. Manual inspection of license needed."
        _logger.warning(msg=msg)
        return None

    license = info.card_data.get("license").lower() if info.card_data else None

    if license == 'other':
        name = info.card_data.get("license_name", None)

        if name is not None:
            return name

    return license
