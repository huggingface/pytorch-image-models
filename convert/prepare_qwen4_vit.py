"""Prepare the three native timm Qwen4 image towers and their Hugging Face model cards.

Run from the repository root. Install fvcore to include GMACs and activation counts.

    python -m convert.prepare_qwen4_vit
    python -m convert.prepare_qwen4_vit --source-dir output/qwen4-source
    python -m convert.prepare_qwen4_vit --upload

By default, download the index, license and only the shards containing vision weights.
For offline conversion, supply a directory with LICENSE, model.safetensors.index.json
and either the original shards or a visual.safetensors containing the original model.visual.* keys.
Review output/qwen4 before using --upload, which publishes those files without regenerating them.
"""

import argparse
import hashlib
import json
from pathlib import Path
from textwrap import dedent

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

import timm
from benchmark import has_fvcore_profiling, profile_fvcore
from timm.models._hub import generate_readme, save_for_hf
from timm.models.qwen3_vit import (
    _SOURCE_CFGS,
    Qwen3VitEncoder,
    checkpoint_filter_fn_classifier,
    checkpoint_filter_fn_encoder,
)

MODELS = tuple(f'qwen3_vit_416m{suffix}.qwen4_35b_a3b' for suffix in ('', '_merge', '_enc'))
SOURCE = _SOURCE_CFGS[MODELS[0]]
REVISION = 'c93e56b88723044caa5fb44d752795e41f7a0cc8'
VISION_SHA256 = '47f867f2a556848a53dac895e3cb0ca065992c02367a0f52393f63b064d652de'
LICENSE_SHA256 = 'bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a'
FILES = ['model.safetensors', 'config.json', 'README.md', 'LICENSE', 'conversion.json']


def load_source(source_dir: Path | None) -> tuple[dict[str, torch.Tensor], bytes, dict]:
    """Read the original vision tensors and record their provenance."""
    def get_file(name: str) -> Path:
        if source_dir is not None:
            return source_dir / name
        return Path(hf_hub_download(SOURCE['hf_hub_id'], name, revision=REVISION))

    license_bytes = get_file('LICENSE').read_bytes()
    index = json.loads(get_file(SOURCE['hf_hub_filename']).read_text())
    weights = {k: v for k, v in index['weight_map'].items() if k.startswith('model.visual.')}
    shards = sorted(set(weights.values()))
    if source_dir is not None and (source_dir / 'visual.safetensors').exists():
        paths = [source_dir / 'visual.safetensors']
    else:
        paths = [get_file(name) for name in shards]
    state = {}
    for path in paths:
        with safe_open(path, framework='pt') as f:
            state.update({k: f.get_tensor(k) for k in weights.keys() & f.keys()})

    # Check the raw BF16 bytes in key order, independent of the shard layout or safetensors metadata.
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(state[key].view(torch.uint8).numpy())
    if digest.hexdigest() != VISION_SHA256:
        raise ValueError('Vision weights do not match the pinned Qwen4-35B-A3B checkpoint.')
    license_hash = hashlib.sha256(license_bytes).hexdigest()
    if license_hash != LICENSE_SHA256:
        raise ValueError('LICENSE does not match the pinned Qwen4-35B-A3B revision.')
    provenance = {
        'source_repo': SOURCE['hf_hub_id'],
        'source_revision': REVISION,
        'source_filename': SOURCE['hf_hub_filename'],
        'source_shards': shards,
        'vision_sha256': digest.hexdigest(),
        'license_source': f"{SOURCE['origin_url']}/blob/{REVISION}/LICENSE",
        'license_sha256': license_hash,
        'timm_version': timm.__version__,
        'torch_version': torch.__version__,
    }
    return state, license_bytes, provenance


def model_card(model: torch.nn.Module, name: str, provenance: dict) -> str:
    """Build a card with the output shapes and usage for this variant."""
    is_encoder = isinstance(model, Qwen3VitEncoder)
    encoder = model if is_encoder else model.encoder
    merged = encoder.merger is not None
    size = model.pretrained_cfg['input_size']
    height, width = size[-2:]
    ph, pw = encoder.patch_embed.patch_size
    gh, gw = height // ph, width // pw
    raw = (1, gh, gw, encoder.num_features)
    features = raw
    output = (1, model.num_features)
    variant = 'It averages the patch features and applies affine-free LayerNorm.'
    if merged:
        tokens = (1, gh * gw // encoder.merge_size**2, encoder.out_features)
        variant = 'It retains the native 2×2 spatial merger and the projection to the language model width.'
        if is_encoder:
            output = tokens
        else:
            features = tokens
            variant += ' It averages the projected tokens and applies affine-free LayerNorm.'

    stats = {'Params (M)': round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    if has_fvcore_profiling:
        macs, acts = profile_fvcore(model, input_size=size)
        stats.update({'GMACs': round(macs / 1e9, 1), 'Activations (M)': round(acts / 1e6, 1)})
    stats['Image size'] = f'{height} x {width}'
    url = SOURCE['origin_url']
    details = {
        'Model Type': 'Image Feature Encoder',
        'Model Stats': stats,
        'Source revision': f'[{REVISION}]({url}/tree/{REVISION})',
        'License source': provenance['license_source'],
        'Original': url,
        'License': '[Apache 2.0](LICENSE)',
        'Backbone width': encoder.num_features,
    }
    if merged:
        details['Projection width'] = encoder.out_features
    description = dedent(f"""\
        This image encoder uses the vision weights from [Qwen4-35B-A3B]({url}). {variant}

        We converted the weights to timm format without further training. The checkpoint excludes the
        language model and has no trained classification head.

        ## Model Notes

        * For still images, summing the temporal Conv3d kernel into a Conv2d reproduces the original
          operation on two identical frames.
        * The backbone uses GELU-tanh MLPs, interpolated absolute positions and axial 2D RoPE.
        * The timm transform normalizes RGB inputs with a mean and standard deviation of 0.5 per channel.
          Rectangular inputs work when both dimensions are multiples of {32 if merged else 16}.
        * `forward_features()` returns {'projected spatial tokens (NLC)' if features != raw else 'raw patches (NHWC)'}.
          `forward()` returns {'projected spatial tokens' if is_encoder else 'pooled image embeddings'}.
    """)
    if features != raw:
        description += '* Use `model.encoder.forward_features(x)` for raw NHWC patch features.\n'
    usage = dedent(f"""\
        ### Image Features

        ```python
        import torch
        import timm
        from PIL import Image

        model = timm.create_model('hf-hub:timm/{name}', pretrained=True).eval()
        data_config = timm.data.resolve_model_data_config(model)
        transform = timm.data.create_transform(**data_config, is_training=False)
        image = Image.open('image.jpg').convert('RGB')
        x = transform(image).unsqueeze(0)

        with torch.inference_mode():
            output = model(x)  # {output}
            features = model.forward_features(x)  # {features}
        ```

        ### Intermediate Feature Maps

        ```python
        with torch.inference_mode():
            maps = model.forward_intermediates(x, indices=3, output_fmt='NCHW', intermediates_only=True)
        for feature_map in maps:
            print(feature_map.shape)  # (1, {encoder.num_features}, {gh}, {gw})
        ```
    """)
    if not is_encoder:
        usage += dedent(f"""
            ### Classification Fine-tuning

            ```python
            model = timm.create_model('hf-hub:timm/{name}', pretrained=True, num_classes=45)
            logits = model(x)  # (1, 45)
            ```

            Train the newly initialized linear head on your target dataset.
        """)
    citations = [
        dedent("""\
            @misc{qwen4-35ba3b,
              title = {{Qwen4-35B-A3B}},
              author = {{Qwen Team}},
              year = {2026},
              month = {December},
              url = {https://huggingface.co/Qwen/Qwen4-35B-A3B}
            }"""),
        dedent("""\
            @misc{rw2019timm,
              title = {PyTorch Image Models},
              author = {Ross Wightman},
              year = {2019},
              doi = {10.5281/zenodo.4414861},
              url = {https://github.com/huggingface/pytorch-image-models}
            }"""),
    ]
    card = {
        'license': SOURCE['license'],
        'description': description,
        'details': details,
        'usage': usage,
        'citation': citations,
    }
    text = generate_readme(card, name, task_name='image-feature-extraction')
    return text.replace('library_name: timm\n', f"library_name: timm\nbase_model: {SOURCE['hf_hub_id']}\n", 1)


@torch.no_grad()
def prepare(
        name: str,
        directory: Path,
        state: dict[str, torch.Tensor],
        license_bytes: bytes,
        provenance: dict,
) -> None:
    """Strictly load the source and export native FP32 weights with reconstruction arguments."""
    model = timm.create_model(name).eval()
    args = {'global_pool': model.global_pool}
    if isinstance(model, Qwen3VitEncoder):
        encoder = model
        remap = checkpoint_filter_fn_encoder
    else:
        args['encoder_pool'] = model.encoder_pool
        encoder = model.encoder
        remap = checkpoint_filter_fn_classifier
    if encoder.merger is not None:
        args['out_features'] = encoder.out_features
    model.load_state_dict(remap(state, model), strict=True)
    card = model_card(model, name, provenance)
    save_for_hf(model, directory, model_args=args, safe_serialization=True)
    (directory / 'README.md').write_text(card, encoding='utf-8')
    (directory / 'LICENSE').write_bytes(license_bytes)
    (directory / 'conversion.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Prepared {directory}')


def upload(root: Path) -> None:
    """Publish only the reviewed files for each registered model."""
    for name in MODELS:
        for filename in FILES:
            path = root / name / filename
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f'Missing or empty {path}. Prepare the models first.')
    api = HfApi()
    for name in MODELS:
        repo_id = f'timm/{name}'
        api.create_repo(repo_id, exist_ok=True)
        print(api.upload_folder(
            repo_id=repo_id,
            folder_path=root / name,
            allow_patterns=FILES,
            commit_message='Add native timm Qwen4 vision weights, model card and attribution',
        ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=Path('output/qwen4'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--source-dir', type=Path, help='Read local source files instead of downloading from the Hub.')
    mode.add_argument('--upload', action='store_true', help='Publish previously prepared directories to timm on HF.')
    args = parser.parse_args()
    if args.upload:
        upload(args.output_dir)
    else:
        timm.layers.set_fused_attn(False)  # Include attention matmuls in fvcore statistics.
        source = load_source(args.source_dir)
        for name in MODELS:
            prepare(name, args.output_dir / name, *source)


if __name__ == '__main__':
    main()
