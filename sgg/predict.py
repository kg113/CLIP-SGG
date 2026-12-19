"""Fast batched KV-cached prediction script for the SGG-enhanced captioning model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import pickle
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from predict import get_target_captions, load_captions_map, resolve_amp_dtype
from sgg.config import BASE_DIR, SGGConfig
from sgg.dataset import build_graph_batch, empty_graph_dict, empty_patch_dict
from sgg.extract_patches import extract_single_image_patches
from sgg.extract_sgg import extract_single_image_graph
from sgg.model import SGGNet
from sgg.reltr import load_reltr
from sgg.rerank import rerank_beams


def _load_rgb_image(path: str):
    with Image.open(path) as im:
        return im.convert('RGB')


def _iter_batches(items, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def build_parser():
    cfg = SGGConfig()
    parser = argparse.ArgumentParser(description='Fast batched inference for SGG captioning model.')
    parser.add_argument('-I', '--img', type=str, default='', help='Single image filename or path')
    parser.add_argument('-N', '--num', type=str, default='', help='Number of images to run')
    parser.add_argument('-T', '--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('-C', '--checkpoint-name', type=str, default='8_best.pt', help='SGG checkpoint in weights/sgg/')
    parser.add_argument('-D', '--dataset', type=str, default='8', choices=['30', '8'], help='Dataset: 8 or 30')
    parser.add_argument('-B', '--batch-size', type=int, default=16, help='Batch size (default: 16)')
    parser.add_argument('--beam-size', type=int, default=5, help='Beam width (default: 5)')
    parser.add_argument('--num-workers', type=int, default=4, help='CPU threads for image loading')
    parser.add_argument(
        '--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto',
        help='Inference precision (auto uses bf16 on RTX 3090/5070 Ti)'
    )
    parser.add_argument(
        '--use-pkl', action='store_true',
        help='Use precomputed CLIP embeddings from evaluate/<D>/processed/dataset.pkl'
    )
    parser.add_argument('--no-edges', action='store_true', help='Ablation override: disable relational edges')
    parser.add_argument('--rerank', action='store_true', help='Enable Change D: Scene-Graph Guided Beam Reranking')
    parser.add_argument('--rerank-w-obj', type=float, default=0.25, help='Rerank weight for object precision/recall')
    parser.add_argument('--rerank-w-rel', type=float, default=0.20, help='Rerank weight for relation recall')
    parser.add_argument('--rerank-w-hal', type=float, default=0.30, help='Rerank penalty for hallucinated objects')
    parser.add_argument('-O', '--output', type=str, default=cfg.default_output_csv, help='Output CSV path')
    parser.add_argument('-V', '--verbose', action='store_true', help='Print every generated caption')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    cfg = SGGConfig()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True

    is_cuda = torch.cuda.is_available()
    device = 'cuda' if is_cuda else 'cpu'
    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)

    data_dir = os.path.join(BASE_DIR, 'evaluate', args.dataset)
    img_dir = os.path.join(data_dir, 'img')
    targetcaptioncsv = os.path.join(data_dir, 'captions.csv')
    sgg_pkl_path = os.path.join(data_dir, 'processed', 'sgg_graphs.pkl')
    patch_pkl_path = os.path.join(data_dir, 'processed', 'clip_patches.pkl')
    target_csv = args.output

    ckp_path = args.checkpoint_name
    if not os.path.isfile(ckp_path):
        ckp_path = os.path.join(cfg.weights_dir, args.checkpoint_name)
    assert os.path.isfile(ckp_path), f'SGG checkpoint not found: {ckp_path}'

    checkpoint = torch.load(ckp_path, map_location=device, weights_only=False)
    state = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    arch_cfg = checkpoint.get('arch_config', {}) if isinstance(checkpoint, dict) else {}

    inferred_use_patch = any('patch_proj' in k or 'node_clip_proj' in k for k in state.keys())
    use_patch = bool(arch_cfg.get('use_patch', inferred_use_patch))
    use_edges = False if args.no_edges else bool(arch_cfg.get('use_edges', cfg.use_edges))
    prefix_order = str(arch_cfg.get('prefix_order', 'img_first'))
    g_len = int(arch_cfg.get('g_len', cfg.g_len))
    p_len = int(arch_cfg.get('p_len', cfg.p_len))

    print(
        f'Loaded checkpoint arch: use_patch={use_patch}, use_edges={use_edges}, '
        f'prefix_order={prefix_order}, rerank={args.rerank} ({ckp_path})'
    )

    graphs = {}
    if os.path.isfile(sgg_pkl_path):
        with open(sgg_pkl_path, 'rb') as f:
            graphs = pickle.load(f)

    patches = {}
    if use_patch and os.path.isfile(patch_pkl_path):
        with open(patch_pkl_path, 'rb') as f:
            patches = pickle.load(f)
    elif use_patch and args.use_pkl:
        raise FileNotFoundError(
            f'--use-pkl with use_patch=True requires {patch_pkl_path}. '
            'Please run sgg/extract_patches.py first.'
        )

    os.makedirs(os.path.dirname(os.path.abspath(target_csv)), exist_ok=True)
    limit = int(args.num) if args.num else None

    if args.use_pkl:
        pkl_path = os.path.join(data_dir, 'processed', 'dataset.pkl')
        assert os.path.isfile(pkl_path), f'Processed dataset not found: {pkl_path}'
        with open(pkl_path, 'rb') as f:
            raw_data = pickle.load(f)
        seen = {}
        for img_name, emb, _ in raw_data:
            if img_name not in seen:
                seen[img_name] = emb
        if args.img:
            img_key = os.path.basename(args.img)
            assert img_key in seen, f'Image {img_key} not found in {pkl_path}'
            items = [(img_key, seen[img_key])]
        else:
            items = sorted(seen.items(), key=lambda x: x[0])
        if limit is not None:
            items = items[:limit]
        assert items, 'No entries found in dataset.pkl'
    else:
        if args.img:
            candidate = args.img if os.path.isfile(args.img) else os.path.join(img_dir, args.img)
            assert os.path.isfile(candidate), f'Image does not exist: {args.img}'
            img_list = [candidate]
        else:
            assert os.path.isdir(img_dir), f'Input folder does not exist: {img_dir}'
            img_list = [
                os.path.join(img_dir, f)
                for f in sorted(os.listdir(img_dir))
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            assert img_list, 'No images found in input folder'
        if limit is not None:
            img_list = img_list[:limit]
        items = img_list

    # For custom single image not in sgg_graphs.pkl, extract graph on the fly via RelTR
    fallback_graph = empty_graph_dict()
    if not args.use_pkl:
        missing_names = [os.path.basename(p) for p in items if os.path.basename(p) not in graphs]
        if missing_names and len(missing_names) <= 16:
            reltr = load_reltr(cfg.reltr_ckpt, device=device, gdrive_id=cfg.reltr_gdrive_id)
            for p in items:
                bn = os.path.basename(p)
                if bn not in graphs:
                    graphs[bn] = extract_single_image_graph(
                        reltr, _load_rgb_image(p), device=device,
                        max_edges=cfg.max_edges, max_nodes=cfg.max_nodes,
                    )
            del reltr
            if is_cuda:
                torch.cuda.empty_cache()

    model = SGGNet(
        clip_model=cfg.clip_model,
        text_model=cfg.text_model,
        ep_len=cfg.ep_len,
        num_layers=cfg.num_layers,
        n_heads=cfg.n_heads,
        forward_expansion=cfg.forward_expansion,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
        g_len=g_len,
        graph_dim=int(arch_cfg.get('graph_dim', cfg.graph_dim)),
        graph_layers=int(arch_cfg.get('graph_layers', cfg.graph_layers)),
        graph_heads=int(arch_cfg.get('graph_heads', cfg.graph_heads)),
        graph_dropout=cfg.graph_dropout,
        reltr_feat_dim=int(arch_cfg.get('reltr_feat_dim', cfg.reltr_feat_dim)),
        use_patch=use_patch,
        p_len=p_len,
        clip_dim=int(arch_cfg.get('clip_dim', cfg.clip_dim)),
        use_edges=use_edges,
        prefix_order=prefix_order,
        device=device,
    )

    model.load_state_dict(state, strict=False)
    model.eval()

    captions_map = load_captions_map(targetcaptioncsv) if os.path.isfile(targetcaptioncsv) else {}
    batch_size = max(1, args.batch_size)
    total_items = len(items)
    print_lines = args.verbose or bool(args.img) or total_items <= 20
    fallback_patch = empty_patch_dict(cfg.patch_grid_tokens, cfg.clip_dim)

    t_start = time.perf_counter()
    counter = 0

    with open(target_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow([
            'img_save_path', 'caption',
            'targetcaption1', 'targetcaption2', 'targetcaption3',
            'targetcaption4', 'targetcaption5'
        ])

        pbar = tqdm(total=total_items, unit='img', desc='SGG Predicting')

        if args.use_pkl:
            for batch in _iter_batches(items, batch_size):
                names = [name for name, _ in batch]
                embs = torch.from_numpy(np.stack([emb for _, emb in batch])).to(device)
                batch_graphs = [graphs.get(name, fallback_graph) for name in names]
                batch_patches = (
                    [patches.get(name, fallback_patch) for name in names]
                    if use_patch else None
                )
                graph_batch = build_graph_batch(
                    batch_graphs,
                    max_nodes=cfg.max_nodes,
                    max_edges=cfg.max_edges,
                    patch_dicts=batch_patches,
                    use_edges=use_edges,
                )
                with torch.inference_mode(), torch.amp.autocast(
                    'cuda', dtype=amp_dtype, enabled=(amp_dtype is not None)
                ):
                    results = model.generate_from_embeddings_and_graph(
                        embs,
                        graph_batch,
                        temperature=args.temperature,
                        beam_size=args.beam_size,
                        return_all_beams=args.rerank,
                    )
                for imgname, out_item, g_dict in zip(names, results, batch_graphs):
                    if args.rerank:
                        caption, _ = rerank_beams(
                            out_item, g_dict,
                            w_obj=args.rerank_w_obj, w_rel=args.rerank_w_rel, w_hal=args.rerank_w_hal,
                        )
                    else:
                        caption, _ = out_item
                    counter += 1
                    img_save_path = f'{os.path.splitext(os.path.basename(imgname))[0]}.jpg'
                    writer.writerow([img_save_path, caption] + get_target_captions(captions_map, imgname))
                    if print_lines:
                        prefix = f'{counter}/{args.num}' if args.num else f'{counter}'
                        tqdm.write(f'{prefix}: {img_save_path}, {caption}')
                f.flush()
                pbar.update(len(batch))
        else:
            batches = list(_iter_batches(items, batch_size))
            with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as pool:
                future = pool.submit(lambda b: [_load_rgb_image(p) for p in b], batches[0]) if batches else None
                for b_idx, batch_paths in enumerate(batches):
                    imgs = future.result()
                    if b_idx + 1 < len(batches):
                        next_paths = batches[b_idx + 1]
                        future = pool.submit(lambda b: [_load_rgb_image(p) for p in b], next_paths)

                    names = [os.path.basename(p) for p in batch_paths]
                    batch_graphs = [graphs.get(name, fallback_graph) for name in names]
                    batch_patches = None
                    if use_patch:
                        batch_patches = []
                        for name, im, g_dict in zip(names, imgs, batch_graphs):
                            if name in patches:
                                batch_patches.append(patches[name])
                            else:
                                batch_patches.append(
                                    extract_single_image_patches(model.ie, im, g_dict, device=device)
                                )
                    graph_batch = build_graph_batch(
                        batch_graphs,
                        max_nodes=cfg.max_nodes,
                        max_edges=cfg.max_edges,
                        patch_dicts=batch_patches,
                        use_edges=use_edges,
                    )
                    with torch.inference_mode(), torch.amp.autocast(
                        'cuda', dtype=amp_dtype, enabled=(amp_dtype is not None)
                    ):
                        results = model.generate_batch(
                            imgs,
                            graph_batch,
                            temperature=args.temperature,
                            beam_size=args.beam_size,
                            return_all_beams=args.rerank,
                        )
                    for imgname, out_item, g_dict in zip(names, results, batch_graphs):
                        if args.rerank:
                            caption, _ = rerank_beams(
                                out_item, g_dict,
                                w_obj=args.rerank_w_obj, w_rel=args.rerank_w_rel, w_hal=args.rerank_w_hal,
                            )
                        else:
                            caption, _ = out_item
                        counter += 1
                        img_save_path = f'{os.path.splitext(imgname)[0]}.jpg'
                        writer.writerow([img_save_path, caption] + get_target_captions(captions_map, imgname))
                        if print_lines:
                            prefix = f'{counter}/{args.num}' if args.num else f'{counter}'
                            tqdm.write(f'{prefix}: {img_save_path}, {caption}')
                    f.flush()
                    pbar.update(len(batch_paths))

        pbar.close()

    elapsed = time.perf_counter() - t_start
    rate = total_items / elapsed if elapsed > 0 else 0.0
    print(f'Done: {total_items} images in {elapsed:.2f}s ({rate:.2f} img/s)')
