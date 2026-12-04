#!/usr/bin/env python3
"""PyTorch Inference Script

An example inference script that outputs top-k class ids for images in a folder into a csv.

Hacked together by / Copyright 2020 Ross Wightman (https://github.com/rwightman)
"""
import argparse
import logging
import os
import time
from contextlib import suppress
from functools import partial
from operator import length_hint
from sys import maxsize
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from timm.data import (
    create_dataset,
    create_loader,
    resolve_input_data_config,
    ImageNetInfo,
    infer_imagenet_subset,
    CustomDatasetInfo,
    DatasetInfoLabelMapper,
    dataset_info_to_label_config,
    load_dataset_info,
)
from timm.layers import apply_test_time_pool
from timm.models import create_model, parse_model_name, resolve_model_input_args
from timm.utils import AverageMeter, setup_default_logging, set_jit_fuser, ParseKwargs

try:
    from functorch.compile import memory_efficient_fusion
    has_functorch = True
except ImportError as e:
    has_functorch = False

has_compile = hasattr(torch, 'compile')


_FMT_EXT = {
    'json': '.json',
    'json-records': '.json',
    'json-record': '.json',  # alias of json-records, kept for backwards compat
    'json-split': '.json',
    'parquet': '.parquet',
    'csv': '.csv',
}

_logger = logging.getLogger('inference')


parser = argparse.ArgumentParser(description='PyTorch ImageNet Inference')
parser.add_argument('data', nargs='?', metavar='DIR', const=None,
                    help='path to dataset (*deprecated*, use --data-dir)')
parser.add_argument('--data-dir', metavar='DIR',
                    help='path to dataset (root dir)')
parser.add_argument('--dataset', metavar='NAME', default='',
                    help='dataset type + name ("<type>/<name>") (default: ImageFolder or ImageTar if empty)')
parser.add_argument('--split', metavar='NAME', default='validation',
                    help='dataset split (default: validation)')
parser.add_argument('--model', '-m', metavar='MODEL', default='resnet50',
                    help='model architecture (default: resnet50)')
parser.add_argument('-j', '--workers', default=2, type=int, metavar='N',
                    help='number of data loading workers (default: 2)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N', help='mini-batch size (default: 256)')
parser.add_argument('--img-size', default=None, type=int,
                    metavar='N', help='Input image dimension, uses model default if empty')
parser.add_argument('--in-chans', type=int, default=None, metavar='N',
                    help='Image input channels (default: None => 3)')
parser.add_argument('--input-size', default=None, nargs=3, type=int, metavar='N',
                    help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
parser.add_argument('--use-train-size', action='store_true', default=False,
                    help='force use of train input size, even when test size is specified in pretrained cfg')
parser.add_argument('--crop-pct', default=None, type=float,
                    metavar='N', help='Input image center crop pct')
parser.add_argument('--crop-mode', default=None, type=str,
                    metavar='N', help='Input image crop mode (squash, border, center). Model default if None.')
parser.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
parser.add_argument('--std', type=float,  nargs='+', default=None, metavar='STD',
                    help='Override std deviation of of dataset')
parser.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
parser.add_argument('--num-classes', type=int, default=None,
                    help='Number classes in dataset')
parser.add_argument('--class-map', default='', type=str, metavar='FILENAME',
                    help='path to class to idx mapping file (default: "")')
parser.add_argument('--dataset-info', default=None, type=str, metavar='FILENAME',
                    help='path to dataset/label info file (.json, .yaml, or HF README.md) for mapping output '
                         'class labels (overrides pretrained_cfg and ImageNet fallback)')
parser.add_argument('--input-img-mode', default=None, type=str,
                    help='Dataset image conversion mode for input images.')
parser.add_argument('--input-key', default=None, type=str,
                    help='Dataset key for input images.')
parser.add_argument('--filename-key', default=None, type=str, metavar='NAME',
                    help='Dataset field or "/" path for sample filenames/IDs.')
parser.add_argument('--no-filename', action='store_true', default=False,
                    help='Omit sample filenames from output (for anonymous streams or torch/* datasets).')
parser.add_argument('--log-freq', default=10, type=int,
                    metavar='N', help='batch logging frequency (default: 10)')
parser.add_argument('--checkpoint', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--pretrained', dest='pretrained', action='store_true',
                    help='use pre-trained model')
parser.add_argument('--num-gpu', type=int, default=1,
                    help='Number of GPUS to use')
parser.add_argument('--test-pool', dest='test_pool', action='store_true',
                    help='enable test time pool')
parser.add_argument('--channels-last', action='store_true', default=False,
                    help='Use channels_last memory layout')
parser.add_argument('--device', default='cuda', type=str,
                    help="Device (accelerator) to use.")
parser.add_argument('--amp', action='store_true', default=False,
                    help='use Native AMP for mixed precision training')
parser.add_argument('--amp-dtype', default='float16', type=str,
                    help='lower precision AMP dtype (default: float16)')
parser.add_argument('--model-dtype', default=None, type=str,
                   help='Model dtype override (non-AMP) (default: float32)')
parser.add_argument('--fuser', default='', type=str,
                    help="Select jit fuser. One of ('', 'te', 'old', 'nvfuser')")
parser.add_argument('--model-kwargs', nargs='*', default={}, action=ParseKwargs)
parser.add_argument('--torchcompile-mode', type=str, default=None,
                    help="torch.compile mode (default: None).")

scripting_group = parser.add_mutually_exclusive_group()
scripting_group.add_argument('--torchscript', default=False, action='store_true',
                             help='torch.jit.script the full model')
scripting_group.add_argument('--torchcompile', nargs='?', type=str, default=None, const='inductor',
                             help="Enable compilation w/ specified backend (default: inductor).")
scripting_group.add_argument('--aot-autograd', default=False, action='store_true',
                             help="Enable AOT Autograd support.")

parser.add_argument('--results-dir', type=str, default=None,
                    help='folder for output results')
parser.add_argument('--results-file', type=str, default=None,
                    help='results filename (relative to results-dir)')
parser.add_argument('--results-format', type=str, nargs='+', default=['csv'],
                    help='results format (one of "csv", "json", "json-records", "json-split", "parquet")')
parser.add_argument('--results-separate-col', action='store_true', default=False,
                    help='separate output columns per result index.')
parser.add_argument('--task', default='classification', choices=('classification', 'multilabel'),
                    help='Inference task: "classification" (softmax, top-k) or "multilabel" (sigmoid, threshold).')
parser.add_argument('--multilabel-threshold', default=0.5, type=float,
                    help='Probability threshold on sigmoid(logits) for --task multilabel; '
                         'use 0 for top-k only (default: 0.5).')
parser.add_argument('--topk', default=None, type=int, metavar='N',
                    help='Top-k predictions to output (default: 1 for classification, unlimited for multilabel; '
                         '0 outputs full vector)')
parser.add_argument('--fullname', action='store_true', default=False,
                    help='use full sample name in output (not just basename).')
parser.add_argument('--filename-col', type=str, default='filename',
                    help='name for filename / sample name column')
parser.add_argument('--index-col', type=str, default='index',
                    help='name for output indices column(s)')
parser.add_argument('--label-col', type=str, default='label',
                    help='name for output indices column(s)')
parser.add_argument('--output-col', type=str, default=None,
                    help='name for logit/probs output column(s)')
parser.add_argument('--output-type', type=str, default='prob', choices=('prob', 'logit'),
                    help='output type column ("prob" for softmax/sigmoid probabilities, "logit" for raw logits)')
parser.add_argument('--label-type', type=str, default='description',
                    help='type of label to output, one of  "none", "name", "description", "detailed"')
parser.add_argument('--include-index', action='store_true', default=False,
                    help='include the class index in results')
parser.add_argument('--exclude-output', action='store_true', default=False,
                    help='exclude logits/probs from results, just indices. topk must be set !=0.')
parser.add_argument('--no-console-results', action='store_true', default=False,
                    help='disable printing the inference results to the console')


def _select_multilabel(
        row_logits: np.ndarray,
        row_probs: np.ndarray,
        threshold: float,
        top_k: Optional[int] = None,
) -> List[int]:
    """Select class indices with sigmoid prob >= threshold, ranked descending by raw logit."""
    active = np.flatnonzero(row_probs >= threshold)
    if active.size:
        active = active[np.argsort(-row_logits[active], kind='stable')]
        if top_k is not None:
            active = active[:top_k]
    return [int(i) for i in active]


def _add_result_column(
        data_dict: Dict[str, Any],
        col_name: str,
        values: List[Any],
        *,
        varlen: bool,
        separate_col: bool,
        squeeze_single: bool = True,
        dtype: Optional[Any] = None,
) -> None:
    """Populate ``data_dict`` with a result column: per-sample lists when ``varlen``, else ``(N, K)`` batches."""
    if varlen:
        data_dict[col_name] = values
        return
    if not values:
        return
    arr = np.concatenate(values, axis=0)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    if separate_col and arr.shape[-1] > 1:
        for i in range(arr.shape[-1]):
            data_dict[f'{col_name}_{i}'] = arr[:, i]
    else:
        if squeeze_single and arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
        data_dict[col_name] = list(arr)


def main():
    setup_default_logging()
    args = parser.parse_args()
    if args.no_filename and args.filename_key:
        parser.error('--filename-key cannot be combined with --no-filename.')
    multi_label = args.task == 'multilabel'
    if args.topk is not None and args.topk < 0:
        parser.error('--topk must be >= 0.')
    if multi_label:
        if not 0. <= args.multilabel_threshold < 1.:
            parser.error('--multilabel-threshold must be in [0, 1).')
        if args.results_separate_col and args.topk != 0:
            parser.error(
                '--results-separate-col is not supported with variable-length --task multilabel output '
                '(use --topk 0 for fixed per-class columns).'
            )
    # might as well try to do something useful...
    args.pretrained = args.pretrained or not args.checkpoint

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)

    model_dtype = None
    if args.model_dtype:
        assert args.model_dtype in ('float32', 'float16', 'bfloat16')
        model_dtype = getattr(torch, args.model_dtype)

    # resolve AMP arguments based on PyTorch availability
    amp_autocast = suppress
    if args.amp:
        assert model_dtype is None or model_dtype == torch.float32, 'float32 model dtype must be used with AMP'
        assert args.amp_dtype in ('float16', 'bfloat16')
        amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
        amp_autocast = partial(torch.autocast, device_type=device.type, dtype=amp_dtype)
        _logger.info('Running inference in mixed precision with native PyTorch AMP.')
    else:
        _logger.info('Running inference in float32. AMP not enabled.')

    if args.fuser:
        set_jit_fuser(args.fuser)

    # create model
    model = create_model(
        **resolve_model_input_args(
            args.model,
            vars(args),
            num_classes=args.num_classes,
            pretrained=args.pretrained,
            checkpoint_path=args.checkpoint,
            **args.model_kwargs,
        )
    )
    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes
    if multi_label and args.num_classes <= 0:
        parser.error('--task multilabel requires a positive --num-classes.')
    # Preserve metadata before TorchScript/compile/DataParallel wrappers, which do
    # not consistently forward custom model attributes such as pretrained_cfg.
    pretrained_cfg = dict(getattr(model, 'pretrained_cfg', {}) or {})

    _logger.info(
        f'Model {args.model} created, param count: {sum([m.numel() for m in model.parameters()])}')

    data_config = resolve_input_data_config(model, vars(args), use_test_size=not args.use_train_size)
    test_time_pool = False
    if args.test_pool:
        model, test_time_pool = apply_test_time_pool(model, data_config)

    model = model.to(device=device, dtype=model_dtype)
    model.eval()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.torchscript:
        model = torch.jit.script(model)
    elif args.torchcompile:
        assert has_compile, 'A version of torch w/ torch.compile() is required for --compile, possibly a nightly.'
        torch._dynamo.reset()
        model = torch.compile(model, backend=args.torchcompile, mode=args.torchcompile_mode)
    elif args.aot_autograd:
        assert has_functorch, "functorch is needed for --aot-autograd"
        model = memory_efficient_fusion(model)

    if args.num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu)))

    root_dir = args.data or args.data_dir
    if args.input_img_mode is None:
        input_img_mode = 'L' if data_config['input_size'][0] == 1 else 'RGB'
    else:
        input_img_mode = args.input_img_mode
    columns = ('input',) if args.no_filename else ('input', 'filename')
    dataset = create_dataset(
        root=root_dir,
        name=args.dataset,
        split=args.split,
        class_map=args.class_map,
        input_img_mode=input_img_mode,
        input_key=args.input_key,
        columns=columns,
        filename_key=args.filename_key,
        filename_basename=not args.fullname,
    )

    if test_time_pool:
        data_config['crop_pct'] = 1.0

    workers = args.workers
    if args.no_filename and isinstance(dataset, torch.utils.data.IterableDataset) and workers > 1:
        _logger.info('Using one loader worker to preserve source order for anonymous stream results.')
        workers = 1
    loader = create_loader(
        dataset,
        batch_size=args.batch_size,
        use_prefetcher=True,
        num_workers=workers,
        device=device,
        img_dtype=model_dtype or torch.float32,
        **data_config,
    )

    if multi_label:
        top_k = None if args.topk is None else min(args.topk, args.num_classes)
    else:
        top_k = min(1 if args.topk is None else args.topk, args.num_classes)
    if args.exclude_output and top_k == 0:
        parser.error('--exclude-output requires --topk != 0.')

    label_mapper = None
    to_label = None
    if top_k != 0 and args.label_type in ('name', 'description', 'detail', 'detailed'):
        dataset_info = None
        if args.dataset_info:
            dataset_info = load_dataset_info(args.dataset_info, required=True)
        elif (
                pretrained_cfg.get('num_classes') in (None, args.num_classes)
                and (label_names := pretrained_cfg.get('label_names', None)) is not None
        ):
            # custom labels pushed with the model (e.g. fine-tuned on a non-ImageNet dataset)
            dataset_info = CustomDatasetInfo(
                label_names=label_names,
                label_descriptions=pretrained_cfg.get('label_descriptions', None),
            )
        elif (imagenet_subset := infer_imagenet_subset({'num_classes': args.num_classes})) is not None:
            dataset_info = ImageNetInfo(imagenet_subset)
        else:
            _logger.error("Cannot deduce ImageNet subset from model, no labelling will be performed.")

        if (
                isinstance(dataset_info, CustomDatasetInfo)
                and not dataset_info.label_descriptions()
                and (imagenet_subset := infer_imagenet_subset({'num_classes': args.num_classes})) is not None
        ):
            imagenet_info = ImageNetInfo(imagenet_subset)
            if dataset_info_to_label_config(dataset_info).get('label_names') == imagenet_info.label_names():
                dataset_info = imagenet_info

        if dataset_info is not None:
            label_mapper = DatasetInfoLabelMapper(dataset_info, label_type=args.label_type)
            if args.num_classes:
                coverage = label_mapper.coverage(args.num_classes)
                if coverage.missing:
                    _logger.warning(
                        f'Label mapping covers {coverage.mapped} of {args.num_classes} classifier outputs; '
                        'unmapped predictions will use <unmapped:INDEX>.')
                if coverage.extra:
                    _logger.warning(
                        f'Label mapping contains {coverage.extra} indices outside the classifier output range; '
                        'those labels will be ignored.')
            to_label = np.vectorize(label_mapper, otypes=[object])

    multilabel_varlen = multi_label and top_k != 0
    include_index = args.include_index or ((multilabel_varlen or args.exclude_output) and label_mapper is None)

    num_batches = length_hint(loader)
    batch_time = AverageMeter()
    end = time.perf_counter()
    all_filenames: List[str] = []
    all_indices = []
    all_labels = []
    all_outputs = []
    use_probs = args.output_type == 'prob'
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            input = batch['input']
            if not args.no_filename:
                all_filenames.extend(batch['filename'])

            with amp_autocast():
                output = model(input)

            if multi_label:
                logits = output.float()
                if multilabel_varlen:
                    probs = logits.sigmoid()
                    logits_np = logits.cpu().numpy()
                    probs_np = probs.cpu().numpy()
                    scores_np = probs_np if use_probs else logits_np
                    for row_logits, row_probs, row_scores in zip(logits_np, probs_np, scores_np):
                        row_idx = _select_multilabel(row_logits, row_probs, args.multilabel_threshold, top_k)
                        if include_index:
                            all_indices.append(row_idx)
                        if label_mapper is not None:
                            all_labels.append([label_mapper(i) for i in row_idx])
                        if not args.exclude_output:
                            all_outputs.append([float(row_scores[i]) for i in row_idx])
                elif not args.exclude_output:
                    scores = logits.sigmoid() if use_probs else logits
                    all_outputs.append(scores.cpu().numpy())
            else:
                if use_probs:
                    output = output.softmax(-1)

                if top_k:
                    output, indices = output.topk(top_k)
                    np_indices = indices.cpu().numpy()
                    if include_index:
                        all_indices.append(np_indices)
                    if to_label is not None:
                        all_labels.append(to_label(np_indices))

                if not args.exclude_output:
                    all_outputs.append(output.float().cpu().numpy())

            # measure elapsed time
            time_now = time.perf_counter()
            batch_time.update(time_now - end)
            end = time_now

            if num_batches and batch_idx % args.log_freq == 0:
                _logger.info('Predict: [{0}/{1}] Time {batch_time.val:.3f} ({batch_time.avg:.3f})'.format(
                    batch_idx, num_batches, batch_time=batch_time))

    output_col = args.output_col or ('prob' if use_probs else 'logit')
    data_dict: Dict[str, Any] = {} if args.no_filename else {args.filename_col: all_filenames}
    col_opts = dict(
        varlen=multilabel_varlen,
        separate_col=args.results_separate_col,
        squeeze_single=top_k != 0,
    )
    if include_index:
        _add_result_column(data_dict, args.index_col, all_indices, **col_opts)
    if label_mapper is not None and top_k != 0:
        _add_result_column(data_dict, args.label_col, all_labels, **col_opts)
    if not args.exclude_output:
        _add_result_column(data_dict, output_col, all_outputs, dtype=np.float32, **col_opts)

    df = pd.DataFrame(data=data_dict)

    results_filename = args.results_file
    if results_filename:
        filename_no_ext, ext = os.path.splitext(results_filename)
        if ext and ext in _FMT_EXT.values():
            # if filename provided with one of expected ext,
            # remove it as it will be added back
            results_filename = filename_no_ext
    else:
        # base default filename on model name + img-size, w/o any source prefix or path separators
        img_size = data_config["input_size"][1]
        source, model_id = parse_model_name(args.model)
        if source == 'local-dir':
            # dir basename alone is often meaningless (checkpoint, final, ...), prefix w/ the architecture
            dir_name = os.path.basename(os.path.normpath(model_id))
            model_name = f"{pretrained_cfg.get('architecture', 'model')}-{dir_name}"
        else:
            # registry name incl. any pretrained tag, or hf-hub repo name w/o the owner
            model_name = model_id.rsplit('/', 1)[-1]
        results_filename = f'{model_name}-{img_size}'

    if args.results_dir:
        os.makedirs(args.results_dir, exist_ok=True)
        results_filename = os.path.join(args.results_dir, results_filename)

    filename_col = None if args.no_filename else args.filename_col
    unique_names = filename_col is not None and df[filename_col].is_unique
    if filename_col is not None and not unique_names:
        # e.g. the same basename in different class folders, use --fullname to disambiguate
        _logger.warning(
            f'Sample names in "{filename_col}" are not unique (use --fullname), '
            'json results will be written as a list of records instead of keyed by name.'
        )

    for fmt in args.results_format:
        save_results(df, results_filename, fmt, filename_col=filename_col)

    if not args.no_console_results:
        print(f'--result')
        if unique_names:
            print(df.set_index(filename_col).to_json(orient='index', indent=4))
        else:
            print(df.to_json(orient='records', indent=4))


def save_results(df, results_filename, results_format='csv', filename_col: Optional[str] = 'filename'):
    np.set_printoptions(threshold=maxsize)
    results_filename += _FMT_EXT[results_format]
    if results_format == 'parquet':
        if filename_col is not None:
            df.set_index(filename_col).to_parquet(results_filename)
        else:
            df.to_parquet(results_filename, index=False)
    elif results_format == 'json':
        if filename_col is not None and df[filename_col].is_unique:
            df.set_index(filename_col).to_json(results_filename, indent=4, orient='index')
        else:
            # orient='index' requires unique names, fall back to records
            df.to_json(results_filename, indent=4, orient='records')
    elif results_format in ('json-records', 'json-record'):
        df.to_json(results_filename, lines=True, orient='records')
    elif results_format == 'json-split':
        df.to_json(results_filename, indent=4, orient='split', index=False)
    else:
        df.to_csv(results_filename, index=False)


if __name__ == '__main__':
    main()
