"""Offline CLIP Spatial Patch & RoI-Aligned Node Feature Extractor (Change A).

Extracts for every image in evaluate/<D>/img/:
1. `patch_grid`: pooled 4x4 CLIP-ViT-L/14 spatial patch tokens [16, 1024] (float16)
2. `node_clip_feats`: RoI-aligned CLIP features inside each RelTR node bbox [N, 1024] (float16)

Saved to evaluate/<D>/processed/clip_patches.pkl for fast zero-overhead training/inference.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from sgg.config import BASE_DIR, SGGConfig


def _map_boxes_to_clip_grid(
    node_boxes_cxcywh: np.ndarray,
    orig_w: int,
    orig_h: int,
    grid_size: int = 16,
) -> np.ndarray:
    """Map normalized [cx, cy, w, h] boxes from original image to CLIP square-cropped grid [0, grid_size]."""
    if node_boxes_cxcywh is None or len(node_boxes_cxcywh) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    orig_w = max(1, int(orig_w))
    orig_h = max(1, int(orig_h))

    # CLIPProcessor resizes shorter edge -> target_size, then center-crops target_size x target_size.
    # Dividing by min(orig_w, orig_h) maps original pixels into normalized [0, 1] square crop coords.
    short = float(min(orig_w, orig_h))
    scale_x = float(orig_w) / short
    scale_y = float(orig_h) / short
    crop_ox = 0.5 * (scale_x - 1.0)
    crop_oy = 0.5 * (scale_y - 1.0)

    boxes = np.asarray(node_boxes_cxcywh, dtype=np.float32)
    x1 = (boxes[:, 0] - 0.5 * boxes[:, 2]) * scale_x - crop_ox
    y1 = (boxes[:, 1] - 0.5 * boxes[:, 3]) * scale_y - crop_oy
    x2 = (boxes[:, 0] + 0.5 * boxes[:, 2]) * scale_x - crop_ox
    y2 = (boxes[:, 1] + 0.5 * boxes[:, 3]) * scale_y - crop_oy

    g = float(grid_size)
    x1 = np.clip(x1 * g, 0.0, g - 0.5)
    y1 = np.clip(y1 * g, 0.0, g - 0.5)
    x2 = np.clip(x2 * g, 0.5, g)
    y2 = np.clip(y2 * g, 0.5, g)

    # Guarantee minimum 0.5 cell width/height for numerically clean roi_align
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = np.maximum(0.5, x2 - x1)
    bh = np.maximum(0.5, y2 - y1)
    x1 = np.clip(cx - 0.5 * bw, 0.0, g - 0.5)
    y1 = np.clip(cy - 0.5 * bh, 0.0, g - 0.5)
    x2 = np.clip(x1 + bw, 0.5, g)
    y2 = np.clip(y1 + bh, 0.5, g)

    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def extract_patches_and_node_rois(
    vision_model,
    processor,
    pil_imgs: List[Image.Image],
    graph_dicts: List[Optional[dict]],
    device: str = 'cpu',
    grid_out: int = 4,
    amp_dtype=None,
) -> List[Dict[str, np.ndarray]]:
    """Extract spatial patch grid + RoI-aligned CLIP node features for a batch of PIL images."""
    if not pil_imgs:
        return []

    inputs = processor(images=pil_imgs, return_tensors='pt').to(device)
    with torch.inference_mode(), torch.amp.autocast(
        'cuda', dtype=amp_dtype, enabled=(amp_dtype is not None and torch.device(device).type == 'cuda')
    ):
        outputs = vision_model(**inputs)
        # Drop CLS token -> [B, N_patches, D] (for ViT-L/14@224: [B, 256, 1024])
        tokens = outputs.last_hidden_state[:, 1:, :]

    bs, n_tok, dim = tokens.shape
    grid_in = int(round(n_tok ** 0.5))
    assert grid_in * grid_in == n_tok, f'Unexpected non-square CLIP patch count: {n_tok}'

    feat_map = tokens.transpose(1, 2).reshape(bs, dim, grid_in, grid_in)  # [B, D, 16, 16]
    pooled = F.adaptive_avg_pool2d(feat_map.float(), (grid_out, grid_out))
    pooled_tokens = pooled.flatten(2).transpose(1, 2).cpu().numpy().astype(np.float16)  # [B, P, D]

    roi_rows = []
    node_counts = []
    for b_idx, (im, gdict) in enumerate(zip(pil_imgs, graph_dicts)):
        if gdict is None or len(gdict.get('node_boxes', [])) == 0:
            node_counts.append(0)
            continue
        boxes = gdict['node_boxes']
        mapped = _map_boxes_to_clip_grid(boxes, im.width, im.height, grid_size=grid_in)
        node_counts.append(len(mapped))
        batch_col = np.full((len(mapped), 1), float(b_idx), dtype=np.float32)
        roi_rows.append(np.concatenate([batch_col, mapped], axis=1))

    if roi_rows:
        rois_tensor = torch.from_numpy(np.concatenate(roi_rows, axis=0)).to(device)
        roi_feats = roi_align(
            feat_map.float(),
            rois_tensor,
            output_size=(1, 1),
            spatial_scale=1.0,
            aligned=True,
        ).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float16)
    else:
        roi_feats = np.zeros((0, dim), dtype=np.float16)

    results: List[Dict[str, np.ndarray]] = []
    offset = 0
    for b_idx, n_nodes in enumerate(node_counts):
        if n_nodes > 0:
            n_feats = roi_feats[offset:offset + n_nodes]
            offset += n_nodes
        else:
            n_feats = np.zeros((0, dim), dtype=np.float16)
        results.append({
            'patch_grid': pooled_tokens[b_idx],
            'node_clip_feats': n_feats,
        })
    return results


def extract_single_image_patches(
    ie,
    pil_img: Image.Image,
    graph_dict: Optional[dict],
    device: str = 'cpu',
    grid_out: int = 4,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper reusing an existing ImageEncoder (`ie.model`, `ie.preprocessor`)."""
    ie_dev = next(ie.model.parameters()).device
    return extract_patches_and_node_rois(
        vision_model=ie.model,
        processor=ie.preprocessor,
        pil_imgs=[pil_img],
        graph_dicts=[graph_dict],
        device=str(ie_dev),
        grid_out=grid_out,
        amp_dtype=None,
    )[0]


def _load_rgb_with_name(path: str) -> Tuple[str, Image.Image]:
    with Image.open(path) as im:
        return os.path.basename(path), im.convert('RGB')


def resolve_amp_dtype(precision: str, is_cuda: bool):
    if not is_cuda or precision == 'fp32':
        return None
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_parser():
    parser = argparse.ArgumentParser(description='Extract CLIP spatial patches & RoI node features.')
    parser.add_argument('-D', '--dataset', type=str, default='8', choices=['30', '8'], help='Dataset: 8 or 30')
    parser.add_argument('-B', '--batch-size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--grid-size', type=int, default=4, help='Output spatial grid side length (4 -> 16 tokens)')
    parser.add_argument('--num-workers', type=int, default=4, help='CPU threads for image prefetching')
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto')
    parser.add_argument('--limit', type=int, default=0, help='Optional limit for testing (0 = all)')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    cfg = SGGConfig()

    is_cuda = torch.cuda.is_available()
    device = 'cuda' if is_cuda else 'cpu'
    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)

    data_dir = os.path.join(BASE_DIR, 'evaluate', args.dataset)
    img_dir = os.path.join(data_dir, 'img')
    proc_dir = os.path.join(data_dir, 'processed')
    sgg_pkl_path = os.path.join(proc_dir, 'sgg_graphs.pkl')
    out_pkl_path = os.path.join(proc_dir, 'clip_patches.pkl')

    assert os.path.isdir(img_dir), f'Image folder not found: {img_dir}'
    os.makedirs(proc_dir, exist_ok=True)

    graphs = {}
    if os.path.isfile(sgg_pkl_path):
        with open(sgg_pkl_path, 'rb') as f:
            graphs = pickle.load(f)
        print(f'Loaded {len(graphs)} scene graphs from {sgg_pkl_path}')
    else:
        print(f'Warning: {sgg_pkl_path} not found; extracting patches without node RoIs.')

    img_paths = [
        os.path.join(img_dir, fn)
        for fn in sorted(os.listdir(img_dir))
        if fn.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    if args.limit > 0:
        img_paths = img_paths[:args.limit]
    assert img_paths, f'No images found in {img_dir}'

    processor = CLIPProcessor.from_pretrained(cfg.clip_model)
    vision_model = CLIPModel.from_pretrained(cfg.clip_model).vision_model.to(device).eval()

    bs = max(1, args.batch_size)
    batches = [img_paths[i:i + bs] for i in range(0, len(img_paths), bs)]
    patch_map: Dict[str, Dict[str, np.ndarray]] = {}

    t0 = time.perf_counter()
    pbar = tqdm(total=len(img_paths), unit='img', desc=f'Extracting CLIP Patches (D={args.dataset})')

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as pool:
        future = pool.submit(lambda b: [_load_rgb_with_name(p) for p in b], batches[0])
        for b_idx in range(len(batches)):
            loaded = future.result()
            if b_idx + 1 < len(batches):
                next_batch = batches[b_idx + 1]
                future = pool.submit(lambda b: [_load_rgb_with_name(p) for p in b], next_batch)

            names = [n for n, _ in loaded]
            pil_imgs = [im for _, im in loaded]
            batch_graphs = [graphs.get(n) for n in names]

            batch_out = extract_patches_and_node_rois(
                vision_model=vision_model,
                processor=processor,
                pil_imgs=pil_imgs,
                graph_dicts=batch_graphs,
                device=device,
                grid_out=args.grid_size,
                amp_dtype=amp_dtype,
            )
            for name, item in zip(names, batch_out):
                patch_map[name] = item

            pbar.update(len(names))

    pbar.close()

    tmp_path = out_pkl_path + '.tmp'
    with open(tmp_path, 'wb') as f:
        pickle.dump(patch_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_pkl_path)

    elapsed = time.perf_counter() - t0
    rate = len(patch_map) / elapsed if elapsed > 0 else 0.0
    non_empty_roi = sum(1 for v in patch_map.values() if len(v['node_clip_feats']) > 0)
    print(
        f'Saved {len(patch_map)} patch records to {out_pkl_path} in {elapsed:.1f}s ({rate:.2f} img/s) | '
        f'non_empty_node_rois={non_empty_roi}/{len(patch_map)}'
    )
