"""SGG Dataset & DataLoader combining CLIP embeddings, pre-tokenized captions, and RelTR graphs."""

import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from dataset import _load_gpt2_tokenizer, split_dataset_by_image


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


def empty_patch_dict(patch_grid_tokens: int = 16, clip_dim: int = 1024):
    return {
        'patch_grid': np.zeros((patch_grid_tokens, clip_dim), dtype=np.float16),
        'node_clip_feats': np.zeros((0, clip_dim), dtype=np.float16),
    }


def _box_iou_single(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax1, ay1, ax2, ay2 = ax - 0.5 * aw, ay - 0.5 * ah, ax + 0.5 * aw, ay + 0.5 * ah
    bx1, by1, bx2, by2 = bx - 0.5 * bw, by - 0.5 * bh, bx + 0.5 * bw, by + 0.5 * bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / union) if union > 1e-8 else 0.0


def build_graph_batch(
    graph_dicts,
    max_nodes: int = 16,
    max_edges: int = 12,
    patch_dicts=None,
    use_edges: bool = True,
    min_edge_score: float = 0.10,
):
    """Collate scene-graph dicts (and optional CLIP patch dicts) into padded PyTorch tensors."""
    bs = len(graph_dicts)
    feat_dim = 256

    max_n = 1
    max_e = 1
    for g in graph_dicts:
        if g is None:
            continue
        max_n = max(max_n, min(max_nodes, len(g['node_cls'])))
        if use_edges:
            max_e = max(max_e, min(max_edges, len(g['edge_rel'])))

    node_cls = np.zeros((bs, max_n), dtype=np.int64)
    node_boxes = np.zeros((bs, max_n, 4), dtype=np.float32)
    node_feats = np.zeros((bs, max_n, feat_dim), dtype=np.float32)
    node_scores = np.zeros((bs, max_n), dtype=np.float32)
    node_mask = np.zeros((bs, max_n), dtype=bool)

    edge_src = np.zeros((bs, max_e), dtype=np.int64)
    edge_dst = np.zeros((bs, max_e), dtype=np.int64)
    edge_rel = np.zeros((bs, max_e), dtype=np.int64)
    edge_geom = np.zeros((bs, max_e, 6), dtype=np.float32)
    edge_scores = np.zeros((bs, max_e), dtype=np.float32)
    edge_mask = np.zeros((bs, max_e), dtype=bool)

    for b, g in enumerate(graph_dicts):
        if g is None:
            continue
        n = min(max_nodes, len(g['node_cls']))
        if n == 0:
            continue

        node_cls[b, :n] = g['node_cls'][:n]
        boxes = np.asarray(g['node_boxes'][:n], dtype=np.float32)
        node_boxes[b, :n] = boxes
        node_feats[b, :n] = np.asarray(g['node_feats'][:n], dtype=np.float32)
        node_mask[b, :n] = True

        raw_node_scores = g.get('node_scores')
        if raw_node_scores is not None and len(raw_node_scores) >= n:
            node_scores[b, :n] = np.clip(np.asarray(raw_node_scores[:n], dtype=np.float32), 1e-3, 1.0)
        else:
            # Backward-compatible inference of node confidence from incident edge scores
            inferred = np.zeros((n,), dtype=np.float32)
            for idx_e in range(len(g.get('edge_rel', []))):
                u_e = int(g['edge_src'][idx_e])
                v_e = int(g['edge_dst'][idx_e])
                sc_e = float(g['edge_scores'][idx_e]) if idx_e < len(g.get('edge_scores', [])) else 0.5
                if 0 <= u_e < n:
                    inferred[u_e] = max(inferred[u_e], sc_e)
                if 0 <= v_e < n:
                    inferred[v_e] = max(inferred[v_e], sc_e)
            inferred[inferred <= 0.0] = 0.5
            node_scores[b, :n] = np.clip(inferred, 1e-3, 1.0)

        if not use_edges:
            continue

        e_out = 0
        raw_src = g['edge_src']
        raw_dst = g['edge_dst']
        raw_rel = g['edge_rel']
        raw_scores = g['edge_scores']

        for idx in range(len(raw_rel)):
            if e_out >= max_e:
                break
            sc = float(raw_scores[idx])
            if sc < min_edge_score:
                continue
            u = int(raw_src[idx])
            v = int(raw_dst[idx])
            if u < 0 or v < 0 or u >= n or v >= n or u == v:
                continue

            sb = boxes[u]
            ob = boxes[v]
            dx = float(ob[0] - sb[0])
            dy = float(ob[1] - sb[1])
            lw = float(np.log((max(float(ob[2]), 0.0) + 1e-4) / (max(float(sb[2]), 0.0) + 1e-4)))
            lh = float(np.log((max(float(ob[3]), 0.0) + 1e-4) / (max(float(sb[3]), 0.0) + 1e-4)))
            iou = _box_iou_single(sb, ob)

            edge_src[b, e_out] = u
            edge_dst[b, e_out] = v
            edge_rel[b, e_out] = int(raw_rel[idx])
            edge_geom[b, e_out] = (dx, dy, lw, lh, iou, sc)
            edge_scores[b, e_out] = max(sc, 1e-3)
            edge_mask[b, e_out] = True
            e_out += 1

    out = {
        'node_cls': torch.from_numpy(node_cls),
        'node_boxes': torch.from_numpy(node_boxes),
        'node_feats': torch.from_numpy(node_feats),
        'node_scores': torch.from_numpy(node_scores),
        'node_mask': torch.from_numpy(node_mask),
        'edge_src': torch.from_numpy(edge_src),
        'edge_dst': torch.from_numpy(edge_dst),
        'edge_rel': torch.from_numpy(edge_rel),
        'edge_geom': torch.from_numpy(edge_geom),
        'edge_scores': torch.from_numpy(edge_scores),
        'edge_mask': torch.from_numpy(edge_mask),
    }

    if patch_dicts is not None:
        max_p = 16
        clip_dim = 1024
        for p in patch_dicts:
            if p is not None and len(p.get('patch_grid', [])) > 0:
                max_p = max(max_p, len(p['patch_grid']))
                clip_dim = p['patch_grid'].shape[-1]
                break

        patch_grid = np.zeros((bs, max_p, clip_dim), dtype=np.float32)
        patch_mask = np.zeros((bs, max_p), dtype=bool)
        node_clip_feats = np.zeros((bs, max_n, clip_dim), dtype=np.float32)
        node_clip_mask = np.zeros((bs, max_n), dtype=bool)

        for b, (g, p) in enumerate(zip(graph_dicts, patch_dicts)):
            if p is None:
                continue
            pg = p.get('patch_grid')
            if pg is not None and len(pg) > 0:
                pg_arr = np.asarray(pg, dtype=np.float32)
                k_p = min(max_p, len(pg_arr))
                if np.any(pg_arr[:k_p] != 0):
                    patch_grid[b, :k_p] = pg_arr[:k_p]
                    patch_mask[b, :k_p] = True

            ncf = p.get('node_clip_feats')
            n_g = min(max_n, len(g['node_cls'])) if g is not None else 0
            if ncf is not None and len(ncf) > 0 and n_g > 0:
                k_n = min(n_g, len(ncf))
                node_clip_feats[b, :k_n] = np.asarray(ncf[:k_n], dtype=np.float32)
                node_clip_mask[b, :k_n] = True

        out['patch_grid'] = torch.from_numpy(patch_grid)
        out['patch_mask'] = torch.from_numpy(patch_mask)
        out['node_clip_feats'] = torch.from_numpy(node_clip_feats)
        out['node_clip_mask'] = torch.from_numpy(node_clip_mask)

    return out


def move_graph_batch(graph_batch: dict, device, non_blocking: bool = False) -> dict:
    return {k: v.to(device, non_blocking=non_blocking) for k, v in graph_batch.items()}


class SGGFlickrDataset(Dataset):
    """Dataset pairing precomputed CLIP embeddings, captions, RelTR graphs, and optional CLIP patches."""

    def __init__(
        self,
        dataset_pkl_path: str,
        sgg_pkl_path: str,
        patch_pkl_path: str = None,
        pretokenize: bool = True,
        tokenizer_name: str = 'gpt2-medium',
    ):
        if not os.path.isfile(dataset_pkl_path):
            raise OSError(f'Dataset file not found: {dataset_pkl_path}')
        if not os.path.isfile(sgg_pkl_path):
            raise OSError(
                f'Scene graph file not found: {sgg_pkl_path}. '
                'Please run sgg/extract_sgg.py first.'
            )

        with open(dataset_pkl_path, 'rb') as f:
            self.data = pickle.load(f)
        with open(sgg_pkl_path, 'rb') as f:
            self.graphs = pickle.load(f)

        self.patches = None
        if patch_pkl_path:
            if not os.path.isfile(patch_pkl_path):
                raise OSError(
                    f'CLIP patch file not found: {patch_pkl_path}. '
                    'Please run sgg/extract_patches.py first.'
                )
            with open(patch_pkl_path, 'rb') as f:
                self.patches = pickle.load(f)

        self._fallback_graph = empty_graph_dict()
        self._fallback_patch = empty_patch_dict()
        self.pretokenized = bool(pretokenize)
        self.pad_token_id = None

        if self.pretokenized:
            tokenizer = _load_gpt2_tokenizer(tokenizer_name)
            self.pad_token_id = tokenizer.pad_token_id

            self.img_embs = torch.from_numpy(
                np.asarray([item[1] for item in self.data], dtype=np.float32)
            )
            bos = tokenizer.bos_token
            eos = tokenizer.eos_token
            captions = [bos + str(item[2]) + eos for item in self.data]

            token_ids = []
            chunk_size = 4096
            for start in range(0, len(captions), chunk_size):
                enc = tokenizer(captions[start:start + chunk_size], padding=False)
                for ids in enc['input_ids']:
                    token_ids.append(torch.tensor(ids, dtype=torch.long))
            self.token_ids = token_ids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data[idx][0]
        graph = self.graphs.get(img_name, self._fallback_graph)
        patch = self.patches.get(img_name, self._fallback_patch) if self.patches is not None else None
        if self.pretokenized:
            if self.patches is not None:
                return self.img_embs[idx], self.token_ids[idx], graph, patch
            return self.img_embs[idx], self.token_ids[idx], graph
        if self.patches is not None:
            return img_name, self.data[idx][1], self.data[idx][2], graph, patch
        return img_name, self.data[idx][1], self.data[idx][2], graph


class SGGCollate:
    """Picklable collate callable producing (img_emb, input_ids, attention_mask, graph_batch)."""

    def __init__(
        self,
        pad_token_id: int,
        max_nodes: int = 16,
        max_edges: int = 12,
        use_edges: bool = True,
    ):
        self.pad_token_id = pad_token_id
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.use_edges = use_edges

    def __call__(self, batch):
        if len(batch[0]) == 4:
            img_embs, token_lists, graph_dicts, patch_dicts = zip(*batch)
        else:
            img_embs, token_lists, graph_dicts = zip(*batch)
            patch_dicts = None

        img_batch = torch.stack(img_embs, dim=0)

        max_len = max(t.numel() for t in token_lists)
        bs = len(token_lists)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

        for i, t in enumerate(token_lists):
            length = t.numel()
            input_ids[i, :length] = t
            attention_mask[i, :length] = 1

        graph_batch = build_graph_batch(
            graph_dicts,
            max_nodes=self.max_nodes,
            max_edges=self.max_edges,
            patch_dicts=patch_dicts,
            use_edges=self.use_edges,
        )
        return img_batch, input_ids, attention_mask, graph_batch


def get_sgg_loader(
    dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    max_nodes: int = 16,
    max_edges: int = 12,
    use_edges: bool = True,
):
    base_ds = dataset.dataset if isinstance(dataset, Subset) else dataset
    if not getattr(base_ds, 'pretokenized', False):
        raise ValueError('SGGFlickrDataset must be initialized with pretokenize=True for training.')

    collate_fn = SGGCollate(
        pad_token_id=base_ds.pad_token_id,
        max_nodes=max_nodes,
        max_edges=max_edges,
        use_edges=use_edges,
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        collate_fn=collate_fn,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


__all__ = [
    'empty_graph_dict',
    'empty_patch_dict',
    'SGGFlickrDataset',
    'SGGCollate',
    'build_graph_batch',
    'move_graph_batch',
    'get_sgg_loader',
    'split_dataset_by_image',
]
