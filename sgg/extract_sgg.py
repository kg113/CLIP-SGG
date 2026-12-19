"""Offline batched Scene Graph extraction using RelTR (Visual Genome).

Extracts connected scene graphs (nodes with VG class, bbox, 256-dim visual feature;
directed edges with VG predicate, score, and merged node indices) for every image in
evaluate/<D>/img/ and writes evaluate/<D>/processed/sgg_graphs.pkl.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from tqdm import tqdm

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from sgg.config import BASE_DIR, SGG_DIR, SGGConfig
from sgg.reltr import CLASSES, REL_CLASSES, load_reltr
from sgg.reltr.misc import nested_tensor_from_tensor_list


def get_reltr_transform():
    return T.Compose([
        T.Resize(800, max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1)


def _box_iou_single(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two normalized [cx, cy, w, h] boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    a_x1, a_y1, a_x2, a_y2 = ax1 - 0.5 * aw, ay1 - 0.5 * ah, ax1 + 0.5 * aw, ay1 + 0.5 * ah
    b_x1, b_y1, b_x2, b_y2 = bx1 - 0.5 * bw, by1 - 0.5 * bh, bx1 + 0.5 * bw, by1 + 0.5 * bh

    ix1, iy1 = max(a_x1, b_x1), max(a_y1, b_y1)
    ix2, iy2 = min(a_x2, b_x2), min(a_y2, b_y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-8 else 0.0


PART_NOUNS = {
    'arm', 'ear', 'eye', 'face', 'finger', 'hair', 'hand', 'head', 'leg',
    'mouth', 'neck', 'nose', 'paw', 'tail', 'handle', 'wheel', 'tire',
    'windshield', 'wing', 'drawer',
}
MERONYMY_RELS = {'has', 'of', 'part of', 'belonging to'}


def _is_trivial_meronymy(sub_name: str, rel_name: str, obj_name: str) -> bool:
    if sub_name in PART_NOUNS and obj_name in PART_NOUNS:
        return True
    if rel_name in MERONYMY_RELS and (sub_name in PART_NOUNS or obj_name in PART_NOUNS):
        return True
    return False


def empty_graph_dict():
    return {
        'node_cls': np.zeros((0,), dtype=np.int16),
        'node_boxes': np.zeros((0, 4), dtype=np.float32),
        'node_feats': np.zeros((0, 256), dtype=np.float16),
        'node_scores': np.zeros((0,), dtype=np.float32),
        'edge_src': np.zeros((0,), dtype=np.int16),
        'edge_dst': np.zeros((0,), dtype=np.int16),
        'edge_rel': np.zeros((0,), dtype=np.int16),
        'edge_scores': np.zeros((0,), dtype=np.float32),
        'triplets_text': [],
    }


def extract_graph_from_outputs(
    sub_logits: torch.Tensor,
    sub_boxes: torch.Tensor,
    obj_logits: torch.Tensor,
    obj_boxes: torch.Tensor,
    rel_logits: torch.Tensor,
    sub_feats: torch.Tensor,
    obj_feats: torch.Tensor,
    conf_thresh: float = 0.25,
    max_edges: int = 12,
    max_nodes: int = 16,
    merge_iou: float = 0.6,
):
    """Convert single-image RelTR outputs [200, ...] into a deduplicated, merged scene graph dict."""
    p_rel = rel_logits.float().softmax(-1)[:, :-1]
    p_sub = sub_logits.float().softmax(-1)[:, :-1]
    p_obj = obj_logits.float().softmax(-1)[:, :-1]

    # Disallow background / N/A (index 0)
    p_rel[:, 0] = 0.0
    p_sub[:, 0] = 0.0
    p_obj[:, 0] = 0.0

    rel_vals, rel_idx = p_rel.max(-1)
    sub_vals, sub_idx = p_sub.max(-1)
    obj_vals, obj_idx = p_obj.max(-1)
    scores = rel_vals * sub_vals * obj_vals

    # Filter out trivial body/part meronymy ("dog has ear", "ear of dog", "bench has leg")
    # BEFORE selecting top max_edges so salient action/spatial relations are preserved.
    sub_idx_cpu = sub_idx.cpu().tolist()
    rel_idx_cpu = rel_idx.cpu().tolist()
    obj_idx_cpu = obj_idx.cpu().tolist()
    meaningful_list = [
        not _is_trivial_meronymy(CLASSES[s], REL_CLASSES[r], CLASSES[o])
        for s, r, o in zip(sub_idx_cpu, rel_idx_cpu, obj_idx_cpu)
    ]
    meaningful_mask = torch.tensor(meaningful_list, dtype=torch.bool, device=scores.device)

    keep_mask = (
        (rel_vals > conf_thresh)
        & (sub_vals > conf_thresh)
        & (obj_vals > conf_thresh)
        & meaningful_mask
    )
    keep_q = torch.nonzero(keep_mask, as_tuple=True)[0]

    # Only trigger conservative fallback when zero high-confidence meaningful edges exist
    if keep_q.numel() == 0:
        fallback_mask = (scores > 0.12) & meaningful_mask
        fb_q = torch.nonzero(fallback_mask, as_tuple=True)[0]
        if fb_q.numel() > 0:
            order = torch.argsort(scores[fb_q], descending=True)[:3]
            keep_q = fb_q[order]

    if keep_q.numel() == 0:
        return empty_graph_dict()

    order = torch.argsort(scores[keep_q], descending=True)
    keep_q = keep_q[order]

    q_list = keep_q.cpu().tolist()
    sub_cls_np = sub_idx[keep_q].cpu().numpy()
    obj_cls_np = obj_idx[keep_q].cpu().numpy()
    rel_cls_np = rel_idx[keep_q].cpu().numpy()
    scores_np = scores[keep_q].cpu().numpy()
    sub_boxes_np = sub_boxes[keep_q].float().cpu().numpy()
    obj_boxes_np = obj_boxes[keep_q].float().cpu().numpy()
    sub_feats_np = sub_feats[keep_q].float().cpu().numpy()
    obj_feats_np = obj_feats[keep_q].float().cpu().numpy()

    # Deduplicate overlapping identical triplets and keep top max_edges
    selected_triplets = []
    for k in range(len(q_list)):
        sc, rc, oc = int(sub_cls_np[k]), int(rel_cls_np[k]), int(obj_cls_np[k])
        sb, ob = sub_boxes_np[k], obj_boxes_np[k]
        is_dup = False
        for prev in selected_triplets:
            if prev['sc'] == sc and prev['rc'] == rc and prev['oc'] == oc:
                if _box_iou_single(prev['sb'], sb) >= merge_iou and _box_iou_single(prev['ob'], ob) >= merge_iou:
                    is_dup = True
                    break
        if is_dup:
            continue

        selected_triplets.append({
            'sc': sc,
            'rc': rc,
            'oc': oc,
            'score': float(scores_np[k]),
            'sb': sb,
            'ob': ob,
            'sf': sub_feats_np[k],
            'of': obj_feats_np[k],
        })
        if len(selected_triplets) >= max_edges:
            break

    if not selected_triplets:
        return empty_graph_dict()

    # Merge nodes sharing class and overlapping bbox (IoU >= merge_iou) into a connected graph
    nodes = []  # each: {'cls', 'box_sum', 'feat_sum', 'w_sum', 'box_avg'}

    def _find_or_add_node(cls_id: int, box: np.ndarray, feat: np.ndarray, weight: float) -> int:
        best_idx = -1
        best_iou = 0.0
        for idx, n in enumerate(nodes):
            if n['cls'] == cls_id:
                iou = _box_iou_single(n['box_avg'], box)
                if iou >= merge_iou and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
        w = max(weight, 1e-4)
        if best_idx >= 0:
            n = nodes[best_idx]
            n['box_sum'] = n['box_sum'] + box * w
            n['feat_sum'] = n['feat_sum'] + feat * w
            n['w_sum'] += w
            n['max_score'] = max(n['max_score'], float(weight))
            n['box_avg'] = n['box_sum'] / n['w_sum']
            return best_idx

        if len(nodes) >= max_nodes:
            return -1
        nodes.append({
            'cls': cls_id,
            'box_sum': box * w,
            'feat_sum': feat * w,
            'w_sum': w,
            'max_score': float(weight),
            'box_avg': box.copy(),
        })
        return len(nodes) - 1

    edge_src, edge_dst, edge_rel, edge_scores, triplets_text = [], [], [], [], []
    seen_edges = set()

    for t in selected_triplets:
        u = _find_or_add_node(t['sc'], t['sb'], t['sf'], t['score'])
        if u < 0:
            continue
        v = _find_or_add_node(t['oc'], t['ob'], t['of'], t['score'])
        if v < 0 or u == v:
            continue
        edge_key = (u, t['rc'], v)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        edge_src.append(u)
        edge_dst.append(v)
        edge_rel.append(t['rc'])
        edge_scores.append(t['score'])
        triplets_text.append((CLASSES[t['sc']], REL_CLASSES[t['rc']], CLASSES[t['oc']], t['score']))

    if not nodes or not edge_src:
        return empty_graph_dict()

    node_cls = np.array([n['cls'] for n in nodes], dtype=np.int16)
    node_boxes = np.stack([n['box_avg'] for n in nodes], axis=0).astype(np.float32)
    node_feats = np.stack([n['feat_sum'] / n['w_sum'] for n in nodes], axis=0).astype(np.float16)
    node_scores = np.array([n['max_score'] for n in nodes], dtype=np.float32)

    return {
        'node_cls': node_cls,
        'node_boxes': node_boxes,
        'node_feats': node_feats,
        'node_scores': node_scores,
        'edge_src': np.array(edge_src, dtype=np.int16),
        'edge_dst': np.array(edge_dst, dtype=np.int16),
        'edge_rel': np.array(edge_rel, dtype=np.int16),
        'edge_scores': np.array(edge_scores, dtype=np.float32),
        'triplets_text': triplets_text,
    }


def extract_single_image_graph(
    reltr_model,
    pil_image: Image.Image,
    device,
    transform=None,
    conf_thresh: float = 0.25,
    max_edges: int = 12,
    max_nodes: int = 16,
    merge_iou: float = 0.6,
):
    if transform is None:
        transform = get_reltr_transform()
    tensor = transform(pil_image).to(device)
    with torch.inference_mode():
        out = reltr_model([tensor])
    return extract_graph_from_outputs(
        out['sub_logits'][0], out['sub_boxes'][0],
        out['obj_logits'][0], out['obj_boxes'][0],
        out['rel_logits'][0], out['sub_feats'][0], out['obj_feats'][0],
        conf_thresh=conf_thresh, max_edges=max_edges, max_nodes=max_nodes, merge_iou=merge_iou,
    )


def save_graph_visualization(img_path: str, graph: dict, save_path: str):
    """Save side-by-side bounding boxes + extracted scene-graph triplets for FYP report."""
    im = Image.open(img_path).convert('RGB')
    w, h = im.size
    fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.3, 1.0]})

    ax_img.imshow(im)
    cmap = plt.get_cmap('tab20')
    boxes = graph['node_boxes']
    if len(boxes) > 0:
        xyxy = _cxcywh_to_xyxy(boxes) * np.array([w, h, w, h], dtype=np.float32)
        for idx, (cls_id, box) in enumerate(zip(graph['node_cls'], xyxy)):
            color = cmap(idx % 20)
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor='none')
            ax_img.add_patch(rect)
            ax_img.text(
                max(0, x1), max(12, y1 - 4),
                f'[{idx}] {CLASSES[int(cls_id)]}',
                fontsize=8, color='white',
                bbox=dict(facecolor=color, alpha=0.85, pad=1.5, edgecolor='none')
            )
    ax_img.set_title(f'Detected Nodes ({len(graph["node_cls"])})', fontsize=11)
    ax_img.axis('off')

    ax_txt.axis('off')
    lines = [f'Image: {os.path.basename(img_path)}', f'Nodes: {len(graph["node_cls"])} | Edges: {len(graph["edge_rel"])}', '']
    for u, r, v, (s_str, r_str, o_str, sc) in zip(
        graph['edge_src'], graph['edge_rel'], graph['edge_dst'], graph['triplets_text']
    ):
        lines.append(f'[{u}] {s_str}  --({r_str})-->  [{v}] {o_str}   ({sc:.2f})')
    if not graph['triplets_text']:
        lines.append('(No triplets above threshold)')
    ax_txt.text(0.02, 0.96, '\n'.join(lines), va='top', ha='left', fontsize=9.5, family='monospace')
    ax_txt.set_title('Extracted Scene Graph Triplets', fontsize=11)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _load_and_transform(path: str, transform):
    with Image.open(path) as im:
        return transform(im.convert('RGB'))


def build_parser():
    parser = argparse.ArgumentParser(description='Extract RelTR scene graphs for Flickr8k / Flickr30k.')
    parser.add_argument('-D', '--dataset', choices=['8', '30'], default='8')
    parser.add_argument('-B', '--batch-size', type=int, default=8, help='RelTR batch size (default: 8)')
    parser.add_argument('--num-workers', type=int, default=4, help='CPU image loading threads')
    parser.add_argument('--conf-thresh', type=float, default=0.25, help='Primary triplet confidence threshold')
    parser.add_argument('--max-edges', type=int, default=12)
    parser.add_argument('--max-nodes', type=int, default=16)
    parser.add_argument('--merge-iou', type=float, default=0.6)
    parser.add_argument('--vis-samples', type=int, default=0, help='Save N sample visualizations in sgg/vis/')
    parser.add_argument('--limit', type=int, default=0, help='Process only first N images (0 = all)')
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    cfg = SGGConfig()

    is_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if is_cuda else 'cpu')
    use_bf16 = is_cuda and (args.precision == 'bf16' or (args.precision == 'auto' and torch.cuda.is_bf16_supported()))

    data_dir = os.path.join(BASE_DIR, 'evaluate', args.dataset)
    img_dir = os.path.join(data_dir, 'img')
    out_pkl = os.path.join(data_dir, 'processed', 'sgg_graphs.pkl')
    assert os.path.isdir(img_dir), f'Image directory not found: {img_dir}'

    img_files = sorted(
        f for f in os.listdir(img_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )
    if args.limit > 0:
        img_files = img_files[:args.limit]
    assert img_files, f'No images found in {img_dir}'

    reltr = load_reltr(cfg.reltr_ckpt, device=device, gdrive_id=cfg.reltr_gdrive_id)
    transform = get_reltr_transform()

    batches = [img_files[i:i + max(1, args.batch_size)] for i in range(0, len(img_files), max(1, args.batch_size))]
    graphs = {}
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as pool:
        def _prep_batch(names):
            return [_load_and_transform(os.path.join(img_dir, fn), transform) for fn in names]

        future = pool.submit(_prep_batch, batches[0])
        pbar = tqdm(total=len(img_files), unit='img', desc=f'Extracting SGG (D={args.dataset})')

        for b_idx, batch_names in enumerate(batches):
            tensors = future.result()
            if b_idx + 1 < len(batches):
                future = pool.submit(_prep_batch, batches[b_idx + 1])

            gpu_tensors = [t.to(device, non_blocking=True) for t in tensors]
            nested_inputs = nested_tensor_from_tensor_list(gpu_tensors, size_divisibility=128)
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                out = reltr(nested_inputs)

            for i, fn in enumerate(batch_names):
                graphs[fn] = extract_graph_from_outputs(
                    out['sub_logits'][i], out['sub_boxes'][i],
                    out['obj_logits'][i], out['obj_boxes'][i],
                    out['rel_logits'][i], out['sub_feats'][i], out['obj_feats'][i],
                    conf_thresh=args.conf_thresh,
                    max_edges=args.max_edges,
                    max_nodes=args.max_nodes,
                    merge_iou=args.merge_iou,
                )
            pbar.update(len(batch_names))
        pbar.close()

    os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
    tmp_pkl = f'{out_pkl}.tmp'
    try:
        with open(tmp_pkl, 'wb') as f:
            pickle.dump(graphs, f)
        os.replace(tmp_pkl, out_pkl)
    except Exception:
        if os.path.exists(tmp_pkl):
            os.remove(tmp_pkl)
        raise

    elapsed = time.perf_counter() - t_start
    n_imgs = len(graphs)
    node_counts = [len(g['node_cls']) for g in graphs.values()]
    edge_counts = [len(g['edge_rel']) for g in graphs.values()]
    non_empty = sum(1 for e in edge_counts if e > 0)

    print(f'Saved {n_imgs} scene graphs to {out_pkl} in {elapsed:.1f}s ({n_imgs / elapsed:.2f} img/s)')
    print(
        f'Graph stats: non_empty={non_empty}/{n_imgs} ({100.0 * non_empty / n_imgs:.1f}%), '
        f'avg_nodes={np.mean(node_counts):.2f}, avg_edges={np.mean(edge_counts):.2f}'
    )

    if args.vis_samples > 0:
        vis_dir = os.path.join(SGG_DIR, 'vis')
        for fn in img_files[:args.vis_samples]:
            save_path = os.path.join(vis_dir, f'{os.path.splitext(fn)[0]}_sgg.png')
            save_graph_visualization(os.path.join(img_dir, fn), graphs[fn], save_path)
        print(f'Saved {min(args.vis_samples, len(img_files))} sample visualizations to {vis_dir}')
