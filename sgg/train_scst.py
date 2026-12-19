"""Stage-2 Graph-Rewarded Self-Critical Sequence Training (Change C: SCST).

Optimizes SGGNet directly for CIDEr-D + Scene-Graph Consistency Reward:
    R(y) = w_cider * CIDEr-D(y, refs) + w_graph * GraphConsistency(y, G)

Uses greedy decoding as the self-critical baseline:
    L_RL = - E[(R(y_sample) - R(y_greedy)) * mean_token_log_prob(y_sample)]
with an optional small Cross-Entropy anchor (ce_weight) to preserve fluency.
"""

import argparse
from collections import defaultdict
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from pycocoevalcap.cider.cider import Cider
from sgg.config import BASE_DIR, SGGConfig
from sgg.dataset import (
    SGGFlickrDataset,
    build_graph_batch,
    empty_graph_dict,
    empty_patch_dict,
    move_graph_batch,
    split_dataset_by_image,
)
from sgg.model import SGGNet
from sgg.rerank import compute_chair_metrics, compute_graph_consistency


def _precook(s: str, n: int = 4) -> Dict[tuple, int]:
    words = s.split()
    counts: Dict[tuple, int] = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            counts[tuple(words[i:i + k])] += 1
    return counts


class FastCiderD:
    """Exact precomputed CIDEr-D scorer matching pycocoevalcap for millisecond SCST rewards."""

    def __init__(self, refs_per_image: List[List[str]], n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma
        num_docs = max(1, len(refs_per_image))
        self.ref_len = math.log(float(num_docs))

        cooked_all = [[_precook(r, n=n) for r in refs] for refs in refs_per_image]
        self.document_frequency: Dict[tuple, float] = defaultdict(float)
        for cooked_refs in cooked_all:
            unique_ngrams = set(ng for ref_cnts in cooked_refs for ng in ref_cnts.keys())
            for ng in unique_ngrams:
                self.document_frequency[ng] += 1.0

        self.idf_cache: Dict[tuple, float] = {
            ng: self.ref_len - math.log(max(1.0, df))
            for ng, df in self.document_frequency.items()
        }

        self.ref_vecs = []
        for cooked_refs in cooked_all:
            self.ref_vecs.append([self._counts2vec(c) for c in cooked_refs])

    def _counts2vec(self, cnts: Dict[tuple, int]):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0 for _ in range(self.n)]
        length = 0
        for ng, tf in cnts.items():
            idf = self.idf_cache.get(ng, self.ref_len)
            k = len(ng) - 1
            w = float(tf) * idf
            vec[k][ng] = w
            norm[k] += w * w
            if k == 1:
                length += tf
        norm = [math.sqrt(v) for v in norm]
        return vec, norm, length

    def _sim(self, vec_hyp, norm_hyp, len_hyp, vec_ref, norm_ref, len_ref) -> np.ndarray:
        delta = float(len_hyp - len_ref)
        len_pen = math.exp(-(delta * delta) / (2.0 * self.sigma * self.sigma))
        val = np.zeros(self.n, dtype=np.float64)
        for k in range(self.n):
            vh = vec_hyp[k]
            vr = vec_ref[k]
            if norm_hyp[k] > 0.0 and norm_ref[k] > 0.0 and vh and vr:
                dot = 0.0
                for ng, wh in vh.items():
                    if ng in vr:
                        wr = vr[ng]
                        dot += (wh if wh < wr else wr) * wr
                val[k] = (dot / (norm_hyp[k] * norm_ref[k])) * len_pen
        return val

    def score_batch(self, hyp_captions: List[str], image_indices: List[int]) -> np.ndarray:
        scores = np.zeros(len(hyp_captions), dtype=np.float32)
        for b, (hyp, img_idx) in enumerate(zip(hyp_captions, image_indices)):
            vec_h, norm_h, len_h = self._counts2vec(_precook(hyp, n=self.n))
            refs = self.ref_vecs[img_idx]
            if not refs:
                continue
            acc = np.zeros(self.n, dtype=np.float64)
            for vec_r, norm_r, len_r in refs:
                acc += self._sim(vec_h, norm_h, len_h, vec_r, norm_r, len_r)
            scores[b] = float((np.mean(acc) / len(refs)) * 10.0)
        return scores


class SCSTImageDataset(Dataset):
    """Groups SGGFlickrDataset subset by unique image with all 5 references and graphs/patches."""

    def __init__(self, base_ds: SGGFlickrDataset, subset_indices: List[int]):
        grouped: Dict[str, dict] = {}
        fallback_graph = empty_graph_dict()
        fallback_patch = empty_patch_dict() if base_ds.patches is not None else None

        for idx in subset_indices:
            img_name, _, caption = base_ds.data[idx]
            tok = base_ds.token_ids[idx]
            if img_name not in grouped:
                grouped[img_name] = {
                    'img_name': img_name,
                    'img_emb': base_ds.img_embs[idx],
                    'refs': [],
                    'tok_list': [],
                    'graph': base_ds.graphs.get(img_name, fallback_graph),
                    'patch': base_ds.patches.get(img_name, fallback_patch) if base_ds.patches is not None else None,
                }
            grouped[img_name]['refs'].append(str(caption))
            grouped[img_name]['tok_list'].append(tok)

        self.items = list(grouped.values())
        self.pad_token_id = base_ds.pad_token_id
        self.has_patch = base_ds.patches is not None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        tok = random.choice(item['tok_list'])
        return idx, item['img_emb'], tok, item['graph'], item['patch']


class SCSTCollate:
    def __init__(self, pad_token_id: int, max_nodes: int, max_edges: int, use_edges: bool, use_patch: bool):
        self.pad_token_id = pad_token_id
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.use_edges = use_edges
        self.use_patch = use_patch

    def __call__(self, batch):
        img_indices, img_embs, tok_lists, graph_dicts, patch_dicts = zip(*batch)
        img_batch = torch.stack(img_embs, dim=0)

        max_len = max(t.numel() for t in tok_lists)
        bs = len(tok_lists)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, t in enumerate(tok_lists):
            length = t.numel()
            input_ids[i, :length] = t
            attention_mask[i, :length] = 1

        graph_batch = build_graph_batch(
            graph_dicts,
            max_nodes=self.max_nodes,
            max_edges=self.max_edges,
            patch_dicts=(patch_dicts if self.use_patch else None),
            use_edges=self.use_edges,
        )
        return list(img_indices), img_batch, input_ids, attention_mask, graph_batch, list(graph_dicts)


def resolve_amp_dtype(precision: str, is_cuda: bool):
    if not is_cuda or precision == 'fp32':
        return None
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def evaluate_val_cider(
    model: SGGNet,
    val_ds: SCSTImageDataset,
    batch_size: int,
    max_nodes: int,
    max_edges: int,
    use_edges: bool,
    use_patch: bool,
    device: torch.device,
    amp_dtype,
    max_len: int = 28,
    min_length: int = 6,
    val_limit: int = 0,
):
    """Run greedy rollout on validation images and compute exact CIDEr, GraphScore, and CHAIR_s."""
    was_training = model.training
    model.eval()
    n_eval = min(len(val_ds), val_limit) if val_limit > 0 else len(val_ds)

    gts: Dict[str, List[str]] = {}
    res: Dict[str, List[str]] = {}
    graph_scores: List[float] = []

    use_amp = (amp_dtype is not None and device.type == 'cuda')
    try:
        with torch.inference_mode():
            for start in range(0, n_eval, batch_size):
                end = min(n_eval, start + batch_size)
                batch_items = [val_ds.items[i] for i in range(start, end)]
                embs = torch.stack([it['img_emb'] for it in batch_items], dim=0).to(device)
                g_dicts = [it['graph'] for it in batch_items]
                p_dicts = [it['patch'] for it in batch_items] if use_patch else None
                g_batch = build_graph_batch(
                    g_dicts,
                    max_nodes=max_nodes,
                    max_edges=max_edges,
                    patch_dicts=p_dicts,
                    use_edges=use_edges,
                )
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    _, _, caps = model.rollout_scst(
                        embs, g_batch, mode='greedy', max_len=max_len, min_length=min_length
                    )
                for offset, (it, cap) in enumerate(zip(batch_items, caps)):
                    key = str(start + offset)
                    gts[key] = it['refs']
                    res[key] = [cap]
                    graph_scores.append(compute_graph_consistency(cap, it['graph'])['graph_score'])
    finally:
        if was_training:
            model.train()

    cider_val, _ = Cider().compute_score(gts, res)
    chair = compute_chair_metrics(gts, res)
    mean_graph = float(np.mean(graph_scores)) if graph_scores else 0.0
    return float(cider_val), mean_graph, chair['CHAIR_s'], chair['CHAIR_i']


def build_parser():
    parser = argparse.ArgumentParser(description='Stage-2 Group-Relative Multi-Beam SCST for SGGNet.')
    parser.add_argument('-D', '--dataset', type=str, default='8', choices=['30', '8'])
    parser.add_argument('-C', '--checkpoint-name', type=str, default='8_best.pt', help='Starting SGG checkpoint in weights/sgg/')
    parser.add_argument('-B', '--batch-size', type=int, default=16, help='Unique images per batch (default: 16)')
    parser.add_argument('--beam-size', type=int, default=4, help='Candidate beams per image for Group-Relative SCST (default: 4)')
    parser.add_argument('-E', '--epochs', type=int, default=5, help='SCST epochs (default: 5)')
    parser.add_argument('--lr', type=float, default=3e-6, help='SCST learning rate (default: 3e-6)')
    parser.add_argument('--w-cider', type=float, default=1.0, help='Weight for CIDEr-D reward')
    parser.add_argument('--w-graph', type=float, default=0.15, help='Weight for Scene-Graph Consistency reward')
    parser.add_argument('--ce-weight', type=float, default=0.20, help='Cross-Entropy anchor weight (default: 0.20)')
    parser.add_argument('--max-len', type=int, default=28, help='Max rollout length')
    parser.add_argument('--min-length', type=int, default=6, help='Min rollout tokens before EOS')
    parser.add_argument('--repetition-penalty', type=float, default=1.5, help='Beam repetition penalty (default: 1.5)')
    parser.add_argument('--adv-clip', type=float, default=1.0, help='Symmetric clip bound for group-relative advantages (default: 1.0)')
    parser.add_argument('--grad-clip', type=float, default=0.5, help='Max gradient norm (default: 0.5)')
    parser.add_argument('--no-edges', action='store_true', help='Ablation override: disable relational edges')
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto')
    parser.add_argument('--save-prefix', type=str, default='', help='Output prefix in weights/sgg/ (default: <ckpt>_scst)')
    parser.add_argument('--max-steps', type=int, default=0, help='Debug cap on batches per epoch (0 = full epoch)')
    parser.add_argument('--val-limit', type=int, default=0, help='Debug cap on val images (0 = all)')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    cfg = SGGConfig()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    is_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if is_cuda else 'cpu')
    if is_cuda:
        torch.cuda.manual_seed(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)
    use_amp = (amp_dtype is not None and is_cuda)
    use_scaler = (is_cuda and amp_dtype == torch.float16)

    ckp_path = args.checkpoint_name
    if not os.path.isfile(ckp_path):
        ckp_path = os.path.join(cfg.weights_dir, args.checkpoint_name)
    assert os.path.isfile(ckp_path), f'Starting SGG checkpoint not found: {ckp_path}'

    checkpoint = torch.load(ckp_path, map_location=device, weights_only=False)
    state = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    arch_cfg = checkpoint.get('arch_config', {}) if isinstance(checkpoint, dict) else {}

    inferred_use_patch = any('patch_proj' in k or 'node_clip_proj' in k for k in state.keys())
    use_patch = bool(arch_cfg.get('use_patch', inferred_use_patch))
    use_edges = False if args.no_edges else bool(arch_cfg.get('use_edges', cfg.use_edges))
    prefix_order = str(arch_cfg.get('prefix_order', 'img_first'))
    g_len = int(arch_cfg.get('g_len', cfg.g_len))
    p_len = int(arch_cfg.get('p_len', cfg.p_len))

    proc_dir = os.path.join(BASE_DIR, 'evaluate', args.dataset, 'processed')
    dataset_pkl = os.path.join(proc_dir, 'dataset.pkl')
    sgg_pkl = os.path.join(proc_dir, 'sgg_graphs.pkl')
    patch_pkl = os.path.join(proc_dir, 'clip_patches.pkl') if use_patch else None

    base_ds = SGGFlickrDataset(
        dataset_pkl_path=dataset_pkl,
        sgg_pkl_path=sgg_pkl,
        patch_pkl_path=patch_pkl,
        pretokenize=True,
        tokenizer_name=cfg.text_model,
    )
    train_subset, val_subset, _ = split_dataset_by_image(
        base_ds, train_ratio=cfg.train_size, val_ratio=cfg.val_size, seed=cfg.seed
    )

    train_scst_ds = SCSTImageDataset(base_ds, train_subset.indices)
    val_scst_ds = SCSTImageDataset(base_ds, val_subset.indices)

    fast_cider = FastCiderD([it['refs'] for it in train_scst_ds.items])
    batch_size = max(1, args.batch_size) if is_cuda else 4

    collate = SCSTCollate(
        pad_token_id=base_ds.pad_token_id,
        max_nodes=cfg.max_nodes,
        max_edges=cfg.max_edges,
        use_edges=use_edges,
        use_patch=use_patch,
    )
    train_loader = DataLoader(
        train_scst_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=is_cuda,
    )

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
    if is_cuda:
        model.ie.to('cpu')
        torch.cuda.empty_cache()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    if args.save_prefix.strip():
        save_prefix = args.save_prefix.strip()
    else:
        stem = os.path.splitext(os.path.basename(ckp_path))[0]
        stem = stem[:-5] if stem.endswith('_best') else stem
        save_prefix = f'{stem}_scst'

    os.makedirs(cfg.weights_dir, exist_ok=True)
    best_path = os.path.join(cfg.weights_dir, f'{save_prefix}_best.pt')
    final_path = os.path.join(cfg.weights_dir, f'{save_prefix}_final.pt')

    print(
        f'Group-Relative SCST: start={ckp_path} | train_imgs={len(train_scst_ds)} | val_imgs={len(val_scst_ds)} | '
        f'batch={batch_size} | beam_size={args.beam_size} | use_patch={use_patch} | use_edges={use_edges} | '
        f'prefix_order={prefix_order} | w_cider={args.w_cider} | w_graph={args.w_graph} | ce_weight={args.ce_weight} | '
        f'lr={args.lr:.1e} | adv_clip={args.adv_clip} | grad_clip={args.grad_clip}'
    )

    init_cider, init_graph, init_cs, init_ci = evaluate_val_cider(
        model, val_scst_ds, max(batch_size, 32), cfg.max_nodes, cfg.max_edges,
        use_edges, use_patch, device, amp_dtype,
        max_len=args.max_len, min_length=args.min_length, val_limit=args.val_limit,
    )
    print(
        f'[Init Val] CIDEr={init_cider:.4f} | GraphScore={init_graph:.4f} | '
        f'CHAIR_s={init_cs:.4f} | CHAIR_i={init_ci:.4f}'
    )
    best_val_cider = init_cider

    def _save_scst_ckpt(path: str, epoch_idx: int, val_cider_hist: List[float]):
        torch.save(
            {
                'epoch': epoch_idx,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'arch_config': model.arch_config,
                'val_cider_history': val_cider_hist,
                'best_val_cider': best_val_cider,
            },
            path,
        )

    # Save initial best baseline if epoch 1 doesn't exceed immediately, will overwrite on improvement
    val_history = [init_cider]

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_rl = 0.0
        total_r_avg = 0.0
        total_r_best = 0.0
        total_adv_abs = 0.0
        steps = 0

        num_steps = args.max_steps if args.max_steps > 0 else len(train_loader)
        pbar = tqdm(train_loader, total=num_steps, desc=f'SCST Epoch {epoch}/{args.epochs}')

        for step_idx, (img_indices, img_emb, cap_ids, att_mask, graph_batch, g_dicts) in enumerate(pbar):
            if args.max_steps > 0 and step_idx >= args.max_steps:
                break

            img_emb = img_emb.to(device, non_blocking=True)
            cap_ids = cap_ids.to(device, non_blocking=True)
            att_mask = att_mask.to(device, non_blocking=True)
            graph_batch = move_graph_batch(graph_batch, device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                beam_ids, beam_mask, beam_caps = model.rollout_beams_for_scst(
                    img_emb,
                    graph_batch,
                    beam_size=args.beam_size,
                    max_len=args.max_len,
                    repetition_penalty=args.repetition_penalty,
                    min_length=args.min_length,
                )

            B_cur, K_cur = beam_ids.shape[0], beam_ids.shape[1]
            flat_caps = [cap for caps_b in beam_caps for cap in caps_b]
            flat_img_indices = [idx for idx in img_indices for _ in range(K_cur)]
            c_flat = fast_cider.score_batch(flat_caps, flat_img_indices)

            if args.w_graph > 0.0:
                flat_g_dicts = [g for g in g_dicts for _ in range(K_cur)]
                g_flat = np.asarray(
                    [compute_graph_consistency(c, g)['graph_score'] for c, g in zip(flat_caps, flat_g_dicts)],
                    dtype=np.float32,
                )
            else:
                g_flat = np.zeros_like(c_flat)

            rewards = (args.w_cider * c_flat + args.w_graph * g_flat).reshape(B_cur, K_cur)
            adv = np.clip(rewards - rewards.mean(axis=1, keepdims=True), -args.adv_clip, args.adv_clip)
            adv_tensor = torch.from_numpy(adv).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                beam_lp = model.scst_beam_log_probs(img_emb, graph_batch, beam_ids, beam_mask)
                rl_loss = -(adv_tensor * beam_lp).mean()

                if args.ce_weight > 0.0:
                    ce_loss = model.train_forward(img_emb, cap_ids, att_mask, graph_batch)
                    loss = rl_loss + args.ce_weight * ce_loss
                else:
                    loss = rl_loss

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
                optimizer.step()

            steps += 1
            total_rl += float(rl_loss.detach().item())
            total_r_avg += float(rewards.mean())
            total_r_best += float(rewards.max(axis=1).mean())
            total_adv_abs += float(np.abs(adv).mean())
            pbar.set_postfix(
                r_avg=f'{total_r_avg / steps:.3f}',
                r_best=f'{total_r_best / steps:.3f}',
                adv=f'{total_adv_abs / steps:.3f}',
                rl=f'{total_rl / steps:.4f}',
            )

        val_cider, val_graph, val_cs, val_ci = evaluate_val_cider(
            model, val_scst_ds, max(batch_size, 32), cfg.max_nodes, cfg.max_edges,
            use_edges, use_patch, device, amp_dtype,
            max_len=args.max_len, min_length=args.min_length, val_limit=args.val_limit,
        )
        val_history.append(val_cider)
        improved = ''
        if val_cider > best_val_cider:
            best_val_cider = val_cider
            _save_scst_ckpt(best_path, epoch, val_history)
            improved = ' [BEST]'

        dt = time.perf_counter() - t0
        print(
            f'SCST Epoch {epoch}/{args.epochs} | r_avg={total_r_avg / max(1, steps):.4f} | '
            f'r_best={total_r_best / max(1, steps):.4f} | adv_abs={total_adv_abs / max(1, steps):.4f} | '
            f'val_CIDEr={val_cider:.4f} | val_Graph={val_graph:.4f} | '
            f'CHAIR_s={val_cs:.4f} | CHAIR_i={val_ci:.4f} | {dt:.1f}s{improved}'
        )

    _save_scst_ckpt(final_path, args.epochs, val_history)
    if not os.path.isfile(best_path):
        _save_scst_ckpt(best_path, args.epochs, val_history)
    print(f'Saved best SCST checkpoint (val_CIDEr={best_val_cider:.4f}): {best_path}')
    print(f'Saved final SCST checkpoint: {final_path}')
