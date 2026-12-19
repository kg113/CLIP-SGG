"""SGG-enhanced Image Captioning Model (Scheme B: Edge-Aware GAT + Gated Prefix Fusion)."""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from model import ImageEncoder, Mapping, TextDecoder, _reorder_cache, sanitize_caption
from sgg.dataset import build_graph_batch, move_graph_batch
from sgg.reltr.classes import CLASSES, REL_CLASSES


class EdgeAwareGATLayer(nn.Module):
    """Bidirectional Edge-Aware Graph Attention Layer in pure PyTorch."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, 'graph_dim must be divisible by graph_heads'
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.ke_proj = nn.Linear(d_model, d_model)
        self.ve_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dir_emb = nn.Embedding(2, d_model)  # 0: src->dst, 1: dst->src
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        self.edge_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.edge_norm = nn.LayerNorm(d_model)
        self.conf_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, h_node, node_mask, h_edge, edge_src, edge_dst, edge_mask, edge_scores=None):
        B, N, D = h_node.shape
        E = h_edge.shape[1]
        H, hd = self.n_heads, self.head_dim
        device = h_node.device

        # Construct bidirectional directed edges: [B, 2E]
        u_all = torch.cat([edge_src, edge_dst], dim=1)
        v_all = torch.cat([edge_dst, edge_src], dim=1)
        mask_all = torch.cat([edge_mask, edge_mask], dim=1)

        dir_fwd = torch.zeros((B, E), dtype=torch.long, device=device)
        dir_rev = torch.ones((B, E), dtype=torch.long, device=device)
        dir_ids = torch.cat([dir_fwd, dir_rev], dim=1)
        e_all = torch.cat([h_edge, h_edge], dim=1) + self.dir_emb(dir_ids).to(h_edge.dtype)

        h_u = h_node.gather(1, u_all.unsqueeze(-1).expand(-1, -1, D))  # [B, 2E, D]

        q = self.q_proj(h_node).view(B, N, H, hd).permute(0, 2, 1, 3)  # [B, H, N, hd]
        k_msg = (self.k_proj(h_u) + self.ke_proj(e_all)).view(B, 2 * E, H, hd).permute(0, 2, 1, 3)
        v_msg = (self.v_proj(h_u) + self.ve_proj(e_all)).view(B, 2 * E, H, hd).permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k_msg.transpose(-2, -1)) * (hd ** -0.5)  # [B, H, N, 2E]

        if edge_scores is not None:
            scores_all = torch.cat([edge_scores, edge_scores], dim=1).float().clamp(min=1e-3, max=1.0)
            conf_bias = F.softplus(self.conf_alpha).float() * torch.log(scores_all)
            attn_scores = attn_scores.float() + conf_bias.view(B, 1, 1, 2 * E)

        node_idx = torch.arange(N, device=device).view(1, N, 1)
        inc = (v_all.unsqueeze(1) == node_idx) & mask_all.unsqueeze(1)  # [B, N, 2E]
        has_in = inc.any(dim=-1, keepdim=True)  # [B, N, 1]

        attn_scores = attn_scores.float().masked_fill(~inc.unsqueeze(1), -1e9)
        attn_probs = torch.softmax(attn_scores, dim=-1) * has_in.unsqueeze(1).float()
        attn_probs = self.attn_drop(attn_probs).to(v_msg.dtype)

        agg = torch.matmul(attn_probs, v_msg)  # [B, H, N, hd]
        agg = agg.permute(0, 2, 1, 3).contiguous().view(B, N, D)
        agg = self.out_proj(agg)

        h_node = self.norm1(h_node + self.drop(agg))
        h_node = self.norm2(h_node + self.drop(self.ffn(h_node)))
        h_node = h_node * node_mask.unsqueeze(-1).to(h_node.dtype)

        # Edge representation update conditioned on updated endpoint nodes
        h_src = h_node.gather(1, edge_src.unsqueeze(-1).expand(-1, -1, D))
        h_dst = h_node.gather(1, edge_dst.unsqueeze(-1).expand(-1, -1, D))
        edge_upd = self.edge_mlp(torch.cat([h_edge, h_src, h_dst], dim=-1))
        h_edge = self.edge_norm(h_edge + self.drop(edge_upd))
        h_edge = h_edge * edge_mask.unsqueeze(-1).to(h_edge.dtype)

        return h_node, h_edge


class GraphPrefixEncoder(nn.Module):
    """Encodes a RelTR scene graph into Gated Prefix Tokens for GPT-2."""

    def __init__(
        self,
        embed_size: int = 1024,
        g_len: int = 4,
        graph_dim: int = 512,
        graph_layers: int = 2,
        graph_heads: int = 8,
        reltr_feat_dim: int = 256,
        dropout: float = 0.1,
        use_patch: bool = False,
        p_len: int = 4,
        clip_dim: int = 1024,
        use_edges: bool = True,
        gate_init: float = 0.25,
        tokenizer=None,
        wte=None,
        device='cpu',
    ):
        super().__init__()
        self.embed_size = embed_size
        self.g_len = g_len
        self.p_len = p_len
        self.graph_dim = graph_dim
        self.graph_heads = graph_heads
        self.use_patch = bool(use_patch)
        self.use_edges = bool(use_edges)

        # Semantic lookup tables initialized from GPT-2 word embeddings
        node_sem = torch.zeros((len(CLASSES), embed_size), dtype=torch.float32)
        rel_sem = torch.zeros((len(REL_CLASSES), embed_size), dtype=torch.float32)
        if tokenizer is not None and wte is not None:
            with torch.no_grad():
                for idx, name in enumerate(CLASSES):
                    if idx == 0:
                        continue
                    ids = tokenizer.encode(' ' + name)
                    if ids:
                        node_sem[idx] = wte.weight[ids].mean(dim=0).detach().cpu()
                for idx, name in enumerate(REL_CLASSES):
                    if idx == 0:
                        continue
                    ids = tokenizer.encode(' ' + name)
                    if ids:
                        rel_sem[idx] = wte.weight[ids].mean(dim=0).detach().cpu()

        self.register_buffer('node_sem_emb', node_sem)
        self.register_buffer('rel_sem_emb', rel_sem)

        # Node & Edge input projections (semantic + visual + spatial geometry)
        self.node_sem_proj = nn.Linear(embed_size, graph_dim)
        self.node_feat_proj = nn.Linear(reltr_feat_dim, graph_dim)
        self.node_box_mlp = nn.Sequential(
            nn.Linear(4, graph_dim // 2),
            nn.GELU(),
            nn.Linear(graph_dim // 2, graph_dim),
        )
        self.node_in_norm = nn.LayerNorm(graph_dim)

        self.edge_sem_proj = nn.Linear(embed_size, graph_dim)
        self.edge_geom_mlp = nn.Sequential(
            nn.Linear(6, graph_dim // 2),
            nn.GELU(),
            nn.Linear(graph_dim // 2, graph_dim),
        )
        self.edge_in_norm = nn.LayerNorm(graph_dim)

        self.gat_layers = nn.ModuleList([
            EdgeAwareGATLayer(d_model=graph_dim, n_heads=graph_heads, dropout=dropout)
            for _ in range(graph_layers)
        ])

        # Learnable Graph Queries cross-attending over [nodes, edges]
        self.graph_queries = nn.Parameter(torch.randn(1, g_len, graph_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(graph_dim, graph_heads, dropout=dropout, batch_first=True)
        self.pool_norm = nn.LayerNorm(graph_dim)

        self.out_proj = nn.Linear(graph_dim, embed_size)
        self.out_norm = nn.LayerNorm(embed_size)

        # Non-zero LayerScale gate avoids Step-0 gradient starvation (tanh(0.25) ~ 0.245)
        self.graph_gate = nn.Parameter(torch.full((1, g_len, 1), float(gate_init)))
        self.pool_conf_alpha = nn.Parameter(torch.tensor(0.5))
        self.edge_pool_scale = nn.Parameter(torch.tensor(0.5))

        if self.use_patch:
            # Change A: Open-Vocabulary RoI-Aligned Node Features + CLIP Spatial Patch Cross-Attention
            self.node_clip_proj = nn.Linear(clip_dim, graph_dim)
            self.patch_proj = nn.Linear(clip_dim, graph_dim)
            self.patch_pos_emb = nn.Parameter(torch.randn(1, 16, graph_dim) * 0.02)
            self.patch_in_norm = nn.LayerNorm(graph_dim)

            self.node_to_patch_attn = nn.MultiheadAttention(graph_dim, graph_heads, dropout=dropout, batch_first=True)
            self.node_patch_norm = nn.LayerNorm(graph_dim)
            self.node_patch_drop = nn.Dropout(dropout)

            self.patch_queries = nn.Parameter(torch.randn(1, p_len, graph_dim) * 0.02)
            self.patch_pool_attn = nn.MultiheadAttention(graph_dim, graph_heads, dropout=dropout, batch_first=True)
            self.patch_pool_norm = nn.LayerNorm(graph_dim)
            self.patch_out_proj = nn.Linear(graph_dim, embed_size)
            self.patch_out_norm = nn.LayerNorm(embed_size)
            self.patch_gate = nn.Parameter(torch.full((1, p_len, 1), float(gate_init)))

        self.to(device)

    def _get_patch_pos(self, num_patches: int, dtype, device):
        pos = self.patch_pos_emb.to(device=device, dtype=dtype)
        if num_patches == pos.shape[1]:
            return pos
        if num_patches < pos.shape[1]:
            return pos[:, :num_patches, :]
        return pos.repeat(1, (num_patches + pos.shape[1] - 1) // pos.shape[1], 1)[:, :num_patches, :]

    def forward(self, graph_batch: dict):
        node_cls = graph_batch['node_cls']
        node_boxes = graph_batch['node_boxes']
        node_feats = graph_batch['node_feats']
        node_mask = graph_batch['node_mask']
        edge_src = graph_batch['edge_src']
        edge_dst = graph_batch['edge_dst']
        edge_rel = graph_batch['edge_rel']
        edge_geom = graph_batch['edge_geom']
        edge_mask = graph_batch['edge_mask']

        if not self.use_edges:
            edge_mask = torch.zeros_like(edge_mask)

        B = node_cls.shape[0]
        device = node_cls.device

        node_sem = self.node_sem_emb[node_cls].to(node_boxes.dtype)
        node_in = (
            self.node_sem_proj(node_sem)
            + self.node_feat_proj(node_feats.to(node_boxes.dtype))
            + self.node_box_mlp(node_boxes)
        )
        if self.use_patch and 'node_clip_feats' in graph_batch:
            ncf = graph_batch['node_clip_feats'].to(node_boxes.dtype)
            ncm = graph_batch['node_clip_mask'].unsqueeze(-1).to(node_in.dtype)
            node_in = node_in + self.node_clip_proj(ncf) * ncm

        h_node = self.node_in_norm(node_in)
        h_node = h_node * node_mask.unsqueeze(-1).to(h_node.dtype)

        h_patch = None
        patch_mask = None
        has_patch = None
        if self.use_patch and 'patch_grid' in graph_batch:
            patch_grid = graph_batch['patch_grid'].to(h_node.dtype)
            patch_mask = graph_batch['patch_mask']
            has_patch = patch_mask.any(dim=1)
            pos = self._get_patch_pos(patch_grid.shape[1], h_node.dtype, device)
            h_patch = self.patch_in_norm(self.patch_proj(patch_grid) + pos)
            h_patch = h_patch * patch_mask.unsqueeze(-1).to(h_patch.dtype)

            # Nodes cross-attend to open-vocabulary CLIP spatial patches
            dummy_p = torch.zeros((B, 1, self.graph_dim), dtype=h_patch.dtype, device=device)
            p_kv = torch.cat([h_patch, dummy_p], dim=1)
            p_kpm = torch.cat([~patch_mask, has_patch.unsqueeze(1)], dim=1)
            np_out, _ = self.node_to_patch_attn(
                h_node, p_kv.to(h_node.dtype), p_kv.to(h_node.dtype),
                key_padding_mask=p_kpm,
                need_weights=False,
            )
            np_gate = (has_patch.view(B, 1, 1) & node_mask.unsqueeze(-1)).to(np_out.dtype)
            h_node = self.node_patch_norm(h_node + self.node_patch_drop(np_out * np_gate))
            h_node = h_node * node_mask.unsqueeze(-1).to(h_node.dtype)

        edge_sem = self.rel_sem_emb[edge_rel].to(edge_geom.dtype)
        h_edge = self.edge_in_norm(
            self.edge_sem_proj(edge_sem)
            + self.edge_geom_mlp(edge_geom)
        )
        h_edge = h_edge * edge_mask.unsqueeze(-1).to(h_edge.dtype)

        edge_scores = graph_batch.get('edge_scores')
        if edge_scores is None:
            edge_scores = edge_geom[:, :, 5].clamp(min=1e-3, max=1.0)
        node_scores = graph_batch.get('node_scores')
        if node_scores is None:
            node_scores = torch.full((B, node_cls.shape[1]), 0.5, dtype=edge_geom.dtype, device=device)

        for layer in self.gat_layers:
            h_node, h_edge = layer(
                h_node, node_mask, h_edge, edge_src, edge_dst, edge_mask,
                edge_scores=edge_scores,
            )

        edge_scale = torch.sigmoid(self.edge_pool_scale).to(h_edge.dtype)
        kv = torch.cat([h_node, h_edge * edge_scale], dim=1)  # [B, N+E, graph_dim]
        kv_mask = torch.cat([node_mask, edge_mask], dim=1)  # [B, N+E], True=valid
        has_graph = kv_mask.any(dim=1)  # [B]

        # Append a dummy zero slot unmasked ONLY for completely empty graphs to avoid MHA NaNs
        dummy_kv = torch.zeros((B, 1, self.graph_dim), dtype=kv.dtype, device=device)
        kv_safe = torch.cat([kv, dummy_kv], dim=1)
        key_padding_mask = torch.cat([~kv_mask, has_graph.unsqueeze(1)], dim=1)  # True=ignore

        # Confidence log-prior bias in pool_attn so high-confidence nodes/relations dominate pooling
        dummy_score = torch.ones((B, 1), dtype=torch.float32, device=device)
        kv_scores = torch.cat([node_scores.float(), edge_scores.float(), dummy_score], dim=1).clamp(min=1e-3, max=1.0)
        pool_bias = F.softplus(self.pool_conf_alpha).float() * torch.log(kv_scores)  # [B, N+E+1]
        pool_bias = pool_bias.masked_fill(key_padding_mask, float('-inf'))
        pool_attn_mask = (
            pool_bias.unsqueeze(1)
            .expand(B, self.g_len, -1)
            .repeat_interleave(self.graph_heads, dim=0)
            .to(kv_safe.dtype)
        )

        queries = self.graph_queries.expand(B, -1, -1).to(kv_safe.dtype)
        pooled, _ = self.pool_attn(
            queries, kv_safe, kv_safe,
            attn_mask=pool_attn_mask,
            need_weights=False,
        )
        pooled = self.pool_norm(queries + pooled)

        graph_prefix = self.out_norm(self.out_proj(pooled))
        graph_prefix = graph_prefix * torch.tanh(self.graph_gate).to(graph_prefix.dtype)
        graph_prefix = graph_prefix * has_graph.view(B, 1, 1).to(graph_prefix.dtype)

        if not self.use_patch:
            return graph_prefix

        if h_patch is not None:
            pv_kv = torch.cat([h_patch, h_node], dim=1)
            pv_mask = torch.cat([patch_mask, node_mask], dim=1)
        else:
            pv_kv = h_node
            pv_mask = node_mask

        has_pv = pv_mask.any(dim=1)
        dummy_pv = torch.zeros((B, 1, self.graph_dim), dtype=pv_kv.dtype, device=device)
        pv_safe = torch.cat([pv_kv, dummy_pv], dim=1)
        pv_kpm = torch.cat([~pv_mask, has_pv.unsqueeze(1)], dim=1)

        p_queries = self.patch_queries.expand(B, -1, -1).to(pv_safe.dtype)
        p_pooled, _ = self.patch_pool_attn(
            p_queries, pv_safe, pv_safe,
            key_padding_mask=pv_kpm,
            need_weights=False,
        )
        p_pooled = self.patch_pool_norm(p_queries + p_pooled)
        patch_prefix = self.patch_out_norm(self.patch_out_proj(p_pooled))
        patch_prefix = patch_prefix * torch.tanh(self.patch_gate).to(patch_prefix.dtype)
        patch_prefix = patch_prefix * has_pv.view(B, 1, 1).to(patch_prefix.dtype)

        return torch.cat([graph_prefix, patch_prefix], dim=1)


class SGGNet(nn.Module):
    """Scene-Graph-Enhanced Captioning Model: CLIP Mapping + Edge-Aware GAT + Open-Vocab Patch Fusion + GPT-2."""

    def __init__(
        self,
        clip_model: str,
        text_model: str,
        ep_len: int,
        num_layers: int,
        n_heads: int,
        forward_expansion: int,
        dropout: float,
        max_len: int,
        g_len: int = 4,
        graph_dim: int = 512,
        graph_layers: int = 2,
        graph_heads: int = 8,
        graph_dropout: float = 0.1,
        reltr_feat_dim: int = 256,
        use_patch: bool = False,
        p_len: int = 4,
        clip_dim: int = 1024,
        use_edges: bool = True,
        prefix_order: str = 'graph_first',
        gate_init: float = 0.25,
        device='cpu',
    ):
        super().__init__()
        self.device = device
        self.ep_len = ep_len
        self.g_len = g_len
        self.p_len = p_len
        self.use_patch = bool(use_patch)
        self.use_edges = bool(use_edges)
        self.prefix_order = str(prefix_order)
        self.total_graph_len = g_len + (p_len if self.use_patch else 0)
        self.max_len = max_len
        self.arch_config = {
            'use_patch': self.use_patch,
            'use_edges': self.use_edges,
            'prefix_order': self.prefix_order,
            'gate_init': float(gate_init),
            'g_len': g_len,
            'p_len': p_len,
            'graph_dim': graph_dim,
            'graph_layers': graph_layers,
            'graph_heads': graph_heads,
            'reltr_feat_dim': reltr_feat_dim,
            'clip_dim': clip_dim,
        }

        self.ie = ImageEncoder(model=clip_model, device=device)
        embed_size = self.ie.model.config.hidden_size
        self.mp = Mapping(
            ep_len=ep_len,
            num_layers=num_layers,
            embed_size=embed_size,
            n_heads=n_heads,
            forward_expansion=forward_expansion,
            dropout=dropout,
            device=device,
        )
        self.td = TextDecoder(model=text_model, device=device)

        assert embed_size == self.td.model.config.n_embd, 'Embedding size of models mismatch'

        self.graph_encoder = GraphPrefixEncoder(
            embed_size=embed_size,
            g_len=g_len,
            graph_dim=graph_dim,
            graph_layers=graph_layers,
            graph_heads=graph_heads,
            reltr_feat_dim=reltr_feat_dim,
            dropout=graph_dropout,
            use_patch=self.use_patch,
            p_len=p_len,
            clip_dim=clip_dim,
            use_edges=self.use_edges,
            gate_init=gate_init,
            tokenizer=self.td.tokenizer,
            wte=self.td.model.transformer.wte,
            device=device,
        )

        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self.freeze_layers()

    def freeze_layers(self):
        for p in [*list(self.ie.parameters()), *list(self.td.parameters())[14:-14]]:
            p.requires_grad = False

    def load_from_base_checkpoint(self, base_ckpt_path: str, device='cpu'):
        """Warm-start from a Baseline 2 or existing SGG checkpoint (shape-safe, keeps new patch layers fresh)."""
        ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        own_state = self.state_dict()
        filtered = {
            k: v for k, v in state.items()
            if k.startswith(('ie.', 'mp.', 'td.', 'graph_encoder.'))
            and k in own_state
            and v.shape == own_state[k].shape
        }
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        loaded_graph = sum(1 for k in filtered if k.startswith('graph_encoder.'))
        print(
            f'Warm-started from checkpoint {base_ckpt_path}: '
            f'loaded={len(filtered)} (graph_layers={loaded_graph}), '
            f'new_or_missing={len(missing)}, ignored={len(unexpected)}'
        )

    def _decode_tokens(self, token_ids, eos_id):
        if token_ids and token_ids[-1] == eos_id:
            token_ids = token_ids[:-1]
        decoded = self.td.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        decoded = decoded[0].upper() + decoded[1:] if decoded else 'No caption generated'
        return sanitize_caption(decoded, escape_latex=False), token_ids

    def _build_prefix_embeddings(self, img_emb, graph_batch):
        img_emb = img_emb.to(self.device)
        graph_batch = move_graph_batch(graph_batch, self.device)
        img_mapped = self.mp(img_emb, train_mode=True)  # [B, ep_len, D]
        graph_prefix = self.graph_encoder(graph_batch)  # [B, g_len (+p_len), D]
        return img_mapped, graph_prefix

    def _concat_prefix(
        self,
        sos_emb: torch.Tensor,
        img_mapped: torch.Tensor,
        graph_prefix: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble prefix tokens; 'graph_first' keeps rich img_mapped[-1] at the first-word anchor."""
        if self.prefix_order == 'graph_first':
            return torch.cat([sos_emb, graph_prefix, img_mapped], dim=1)
        return torch.cat([sos_emb, img_mapped, graph_prefix], dim=1)

    def train_forward(self, img_emb, trg_cap, att_mask, graph_batch):
        sos_ids = trg_cap[:, :1]
        text_ids = trg_cap[:, 1:-1]
        text_mask = att_mask[:, 1:-1]

        y = trg_cap[:, 1:].clone()
        y[att_mask[:, 1:] == 0] = -100

        img_mapped, graph_prefix = self._build_prefix_embeddings(img_emb, graph_batch)
        sos_emb = self.td.model.transformer.wte(sos_ids)
        text_emb = self.td.model.transformer.wte(text_ids)

        prefix_emb = self._concat_prefix(sos_emb, img_mapped, graph_prefix)
        x = torch.cat([prefix_emb, text_emb], dim=1)
        prefix_len = prefix_emb.shape[1]
        prefix_mask = torch.ones((text_mask.shape[0], prefix_len), device=self.device, dtype=text_mask.dtype)
        x_mask = torch.cat([prefix_mask, text_mask], dim=1)

        pos_emb = self.td.model.transformer.wpe(torch.arange(x.shape[1], device=self.td.device))
        x = x + pos_emb.expand_as(x)

        res = self.td(x, attention_mask=x_mask)

        # Logits at position (prefix_len - 1) predict y[:, 0]
        pred_logits = res[:, prefix_len - 1:, :]
        return self.criterion(pred_logits.reshape(-1, res.shape[-1]), y.reshape(-1))

    def rollout_scst(
        self,
        img_embedded,
        graph_batch,
        mode: str = 'greedy',
        max_len: int = 28,
        temperature: float = 1.0,
        min_length: int = 6,
    ):
        """Generate greedy or multinomial-sampled captions with KV-cache for SCST."""
        was_training = self.training
        self.eval()
        eos_id = self.td.tokenizer.eos_token_id
        pad_id = self.td.tokenizer.pad_token_id
        sos_id = self.td.tokenizer.bos_token_id

        try:
            with torch.no_grad():
                if img_embedded.ndim == 1:
                    img_embedded = img_embedded.unsqueeze(0)
                img_embedded = img_embedded.to(self.device)
                graph_batch = move_graph_batch(graph_batch, self.device)
                B = img_embedded.shape[0]

                img_mapped, graph_prefix = self._build_prefix_embeddings(img_embedded, graph_batch)
                sos_emb = self.td.model.transformer.wte(
                    torch.tensor([sos_id], device=self.device)
                ).unsqueeze(0).expand(B, 1, -1)
                start_emb = self._concat_prefix(sos_emb, img_mapped, graph_prefix)
                prefix_len = start_emb.shape[1]

                start_pos = self.td.model.transformer.wpe(
                    torch.arange(prefix_len, device=self.device)
                ).unsqueeze(0)
                logits, cache = self.td.forward_with_cache(start_emb + start_pos, cache=None)

                finished = torch.zeros(B, dtype=torch.bool, device=self.device)
                seq_tokens = []
                seq_masks = []

                for step in range(max_len):
                    if finished.all():
                        break
                    step_logits = logits[:, -1, :].float()
                    if step < min_length:
                        step_logits[:, eos_id] = float('-inf')
                    if pad_id is not None and pad_id != eos_id:
                        step_logits[:, pad_id] = float('-inf')

                    if mode == 'greedy':
                        next_tok = step_logits.argmax(dim=-1)
                    else:
                        probs = torch.softmax(step_logits / max(float(temperature), 1e-5), dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

                    active = ~finished
                    chosen = torch.where(active, next_tok, torch.full_like(next_tok, eos_id))
                    seq_tokens.append(chosen)
                    seq_masks.append(active.float())
                    finished = finished | (next_tok == eos_id)

                    if step + 1 < max_len and not finished.all():
                        tok_emb = self.td.model.transformer.wte(chosen).unsqueeze(1)
                        pos_emb = self.td.model.transformer.wpe(
                            torch.tensor([prefix_len + step], device=self.device)
                        ).unsqueeze(0)
                        logits, cache = self.td.forward_with_cache(tok_emb + pos_emb, cache=cache)

                if seq_tokens:
                    seq_ids = torch.stack(seq_tokens, dim=1)    # [B, T]
                    seq_mask = torch.stack(seq_masks, dim=1)    # [B, T]
                else:
                    seq_ids = torch.full((B, 1), eos_id, dtype=torch.long, device=self.device)
                    seq_mask = torch.ones((B, 1), dtype=torch.float32, device=self.device)

                captions = []
                seq_list = seq_ids.cpu().tolist()
                mask_list = seq_mask.cpu().tolist()
                for b in range(B):
                    valid_len = int(sum(mask_list[b]))
                    toks = seq_list[b][:valid_len]
                    cap, _ = self._decode_tokens(toks, eos_id)
                    captions.append(cap)

                return seq_ids, seq_mask, captions
        finally:
            if was_training:
                self.train()

    def _sequence_token_log_probs(
        self,
        img_mapped: torch.Tensor,
        graph_prefix: torch.Tensor,
        seq_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token log-probabilities for [N, T] target ids given prefix tensors."""
        N, T = seq_ids.shape
        sos_id = self.td.tokenizer.bos_token_id
        sos_ids = torch.full((N, 1), sos_id, dtype=torch.long, device=self.device)
        sos_emb = self.td.model.transformer.wte(sos_ids)

        prefix_emb = self._concat_prefix(sos_emb, img_mapped, graph_prefix)
        if T > 1:
            text_emb = self.td.model.transformer.wte(seq_ids[:, :-1])
            x = torch.cat([prefix_emb, text_emb], dim=1)
        else:
            x = prefix_emb

        prefix_len = prefix_emb.shape[1]
        x_mask = torch.ones((N, x.shape[1]), device=self.device, dtype=torch.long)
        pos_emb = self.td.model.transformer.wpe(torch.arange(x.shape[1], device=self.device))
        x = x + pos_emb.expand_as(x)

        res = self.td(x, attention_mask=x_mask)
        pred_logits = res[:, prefix_len - 1:, :].float()
        log_probs = torch.log_softmax(pred_logits, dim=-1)
        return log_probs.gather(-1, seq_ids.unsqueeze(-1)).squeeze(-1)

    def scst_sequence_log_probs(self, img_embedded, graph_batch, seq_ids: torch.Tensor) -> torch.Tensor:
        """Compute differentiable token log-probabilities for sampled SCST sequences [B, T]."""
        img_mapped, graph_prefix = self._build_prefix_embeddings(img_embedded, graph_batch)
        return self._sequence_token_log_probs(img_mapped, graph_prefix, seq_ids)

    def rollout_beams_for_scst(
        self,
        img_embedded,
        graph_batch,
        beam_size: int = 4,
        max_len: int = 28,
        repetition_penalty: float = 1.5,
        min_length: int = 6,
        length_penalty: float = 0.7,
    ):
        """Generate K coherent candidate beams per image under eval+no_grad for Group-Relative SCST."""
        was_training = self.training
        self.eval()
        K = max(1, int(beam_size))
        eos_id = self.td.tokenizer.eos_token_id
        try:
            with torch.no_grad():
                if img_embedded.ndim == 1:
                    img_embedded = img_embedded.unsqueeze(0)
                img_embedded = img_embedded.to(self.device)
                graph_batch = move_graph_batch(graph_batch, self.device)
                B = img_embedded.shape[0]

                beam_tokens, beam_lengths, _, sorted_order = self._run_beam_search(
                    img_embedded,
                    graph_batch,
                    temperature=1.0,
                    beam_size=K,
                    repetition_penalty=repetition_penalty,
                    min_length=min_length,
                    length_penalty=length_penalty,
                    max_len=max_len,
                )
                T = beam_tokens.shape[-1]
                order_t = torch.tensor(sorted_order, device=beam_tokens.device, dtype=torch.long)
                beam_seq_ids = beam_tokens.gather(1, order_t.unsqueeze(-1).expand(-1, -1, T))
                ordered_lengths = beam_lengths.gather(1, order_t)
                t_range = torch.arange(T, device=beam_tokens.device).view(1, 1, T)
                beam_seq_mask = (t_range < ordered_lengths.unsqueeze(-1)).float()

                all_tokens = beam_seq_ids.cpu().tolist()
                all_lengths = ordered_lengths.cpu().tolist()
                beam_captions = []
                for b in range(B):
                    caps_b = []
                    for k in range(K):
                        toks = all_tokens[b][k][:all_lengths[b][k]]
                        cap, _ = self._decode_tokens(toks, eos_id)
                        caps_b.append(cap)
                    beam_captions.append(caps_b)

                return beam_seq_ids, beam_seq_mask, beam_captions
        finally:
            if was_training:
                self.train()

    def scst_beam_log_probs(
        self,
        img_embedded,
        graph_batch,
        beam_seq_ids: torch.Tensor,
        beam_seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute differentiable sequence-mean log-probs [B, K] sharing prefix encoding across K beams."""
        B, K, T = beam_seq_ids.shape
        img_mapped, graph_prefix = self._build_prefix_embeddings(img_embedded, graph_batch)
        if K > 1:
            img_mapped = img_mapped.repeat_interleave(K, dim=0)
            graph_prefix = graph_prefix.repeat_interleave(K, dim=0)

        flat_ids = beam_seq_ids.reshape(B * K, T)
        flat_mask = beam_seq_mask.reshape(B * K, T)
        tok_lp = self._sequence_token_log_probs(img_mapped, graph_prefix, flat_ids)
        seq_lp = (tok_lp * flat_mask).sum(dim=1) / flat_mask.sum(dim=1).clamp(min=1.0)
        return seq_lp.view(B, K)

    def _run_beam_search(
        self,
        img_embedded,
        graph_batch,
        temperature: float = 1.0,
        beam_size: int = 5,
        repetition_penalty: float = 2.5,
        min_length: int = 8,
        length_penalty: float = 0.7,
        max_len: int = None,
    ):
        """Core batched KV-cached beam search returning raw token tensors and sorted beam indices."""
        if temperature <= 0.0:
            temperature = 1.0
        K = max(1, int(beam_size))
        gen_max_len = self.max_len if max_len is None else int(max_len)
        B = img_embedded.shape[0]
        if gen_max_len <= 0:
            return None

        img_mapped, graph_prefix = self._build_prefix_embeddings(img_embedded, graph_batch)

        sos_id = self.td.tokenizer.bos_token_id
        eos_id = self.td.tokenizer.eos_token_id
        V = self.td.vocab_size

        sos_emb = self.td.model.transformer.wte(
            torch.tensor([sos_id], device=self.device)
        ).unsqueeze(0).expand(B, 1, -1)
        start_emb = self._concat_prefix(sos_emb, img_mapped, graph_prefix)
        prefix_len = start_emb.shape[1]

        start_pos = self.td.model.transformer.wpe(
            torch.arange(prefix_len, device=self.device)
        ).unsqueeze(0)
        start_emb = start_emb + start_pos

        logits, cache = self.td.forward_with_cache(start_emb, cache=None)
        logits = logits[:, -1, :].float() / temperature
        if 0 < min_length:
            logits[:, eos_id] = float('-inf')

        log_probs = torch.log_softmax(logits, dim=-1)
        top_lp, top_tok = torch.topk(log_probs, K, dim=-1)

        beam_scores = top_lp
        beam_tokens = top_tok.unsqueeze(-1)
        beam_finished = (top_tok == eos_id)
        beam_lengths = torch.ones((B, K), device=self.device, dtype=torch.long)

        token_counts = torch.zeros((B * K, V), device=self.device, dtype=torch.int16)
        token_counts.scatter_add_(
            1,
            top_tok.reshape(B * K, 1),
            torch.ones((B * K, 1), device=self.device, dtype=torch.int16),
        )

        if K > 1:
            expand_idx = torch.arange(B, device=self.device).repeat_interleave(K)
            cache = _reorder_cache(cache, expand_idx)

        last_tokens = top_tok.reshape(B * K)
        batch_offsets = (torch.arange(B, device=self.device) * K).unsqueeze(1)

        for step in range(1, gen_max_len):
            if beam_finished.all():
                break

            tok_emb = self.td.model.transformer.wte(last_tokens).unsqueeze(1)
            pos_emb = self.td.model.transformer.wpe(
                torch.tensor([prefix_len + step - 1], device=self.device)
            ).unsqueeze(0)
            logits, cache = self.td.forward_with_cache(tok_emb + pos_emb, cache=cache)
            logits = logits[:, -1, :].float() / temperature

            if repetition_penalty != 1.0:
                bt_flat = beam_tokens.reshape(B * K, -1)
                orig_vals = logits.gather(1, bt_flat)
                cnts = token_counts.gather(1, bt_flat).float()
                factors = repetition_penalty ** cnts
                pen_vals = torch.where(orig_vals > 0, orig_vals / factors, orig_vals * factors)
                logits.scatter_(1, bt_flat, pen_vals)

            if step < min_length:
                logits[:, eos_id] = float('-inf')

            log_probs = torch.log_softmax(logits, dim=-1)

            finished_flat = beam_finished.reshape(B * K)
            if finished_flat.any():
                log_probs[finished_flat] = float('-inf')
                log_probs[finished_flat, eos_id] = 0.0

            log_probs = log_probs.view(B, K, V)
            cand_raw = beam_scores.unsqueeze(-1) + log_probs
            cand_len = beam_lengths.unsqueeze(-1) + (~beam_finished).long().unsqueeze(-1)
            cand_norm = cand_raw / (cand_len.float() ** length_penalty)

            _, top_idx = torch.topk(cand_norm.view(B, K * V), K, dim=-1)
            parent_beam = top_idx // V
            next_tok = top_idx % V
            flat_parent = (batch_offsets + parent_beam).reshape(B * K)

            beam_scores = cand_raw.view(B, K * V).gather(1, top_idx)
            was_finished = beam_finished.gather(1, parent_beam)
            beam_lengths = beam_lengths.gather(1, parent_beam) + (~was_finished).long()
            beam_finished = was_finished | (next_tok == eos_id)

            reordered_tokens = beam_tokens.reshape(B * K, -1)[flat_parent].reshape(B, K, -1)
            beam_tokens = torch.cat([reordered_tokens, next_tok.unsqueeze(-1)], dim=-1)

            token_counts = token_counts[flat_parent]
            active_rows = ~was_finished.reshape(B * K)
            if active_rows.any():
                active_toks = next_tok.reshape(B * K)[active_rows]
                row_idx = torch.nonzero(active_rows, as_tuple=False).squeeze(1)
                token_counts[row_idx, active_toks] += 1

            if K > 1:
                cache = _reorder_cache(cache, flat_parent)

            last_tokens = next_tok.reshape(B * K)

        final_norm = beam_scores / (beam_lengths.float() ** length_penalty)
        sorted_order = torch.argsort(final_norm, dim=-1, descending=True).cpu().tolist()
        return beam_tokens, beam_lengths, final_norm, sorted_order

    def generate_from_embeddings_and_graph(
        self,
        img_embedded,
        graph_batch,
        temperature: float = 1.0,
        beam_size: int = 5,
        repetition_penalty: float = 2.5,
        min_length: int = 8,
        length_penalty: float = 0.7,
        return_all_beams: bool = False,
        max_len: int = None,
    ):
        """Batched KV-cached beam search conditioned on CLIP embeddings + scene graphs (+ optional patches)."""
        with torch.inference_mode():
            if img_embedded.ndim == 1:
                img_embedded = img_embedded.unsqueeze(0)
            img_embedded = img_embedded.to(self.device)
            graph_batch = move_graph_batch(graph_batch, self.device)

            B = img_embedded.shape[0]
            out = self._run_beam_search(
                img_embedded,
                graph_batch,
                temperature=temperature,
                beam_size=beam_size,
                repetition_penalty=repetition_penalty,
                min_length=min_length,
                length_penalty=length_penalty,
                max_len=max_len,
            )
            if out is None:
                if return_all_beams:
                    return [[('No caption generated', [], 0.0)]] * B
                return [('No caption generated', [])] * B

            beam_tokens, beam_lengths, final_norm, sorted_order = out
            eos_id = self.td.tokenizer.eos_token_id
            all_tokens = beam_tokens.cpu().tolist()
            all_lengths = beam_lengths.cpu().tolist()
            all_scores = final_norm.cpu().tolist()

            if return_all_beams:
                batch_beams = []
                for b in range(B):
                    beams_b = []
                    for k_idx in sorted_order[b]:
                        toks = all_tokens[b][k_idx][:all_lengths[b][k_idx]]
                        cap, clean_toks = self._decode_tokens(toks, eos_id)
                        beams_b.append((cap, clean_toks, float(all_scores[b][k_idx])))
                    batch_beams.append(beams_b)
                return batch_beams

            results = []
            for b in range(B):
                best_k = sorted_order[b][0]
                toks = all_tokens[b][best_k][:all_lengths[b][best_k]]
                results.append(self._decode_tokens(toks, eos_id))
            return results

    def generate_batch(
        self,
        imgs,
        graph_batch,
        temperature: float = 1.0,
        beam_size: int = 5,
        repetition_penalty: float = 2.5,
        min_length: int = 8,
        length_penalty: float = 0.7,
        return_all_beams: bool = False,
    ):
        with torch.inference_mode():
            img_embedded = self.ie(imgs)
            return self.generate_from_embeddings_and_graph(
                img_embedded,
                graph_batch,
                temperature=temperature,
                beam_size=beam_size,
                repetition_penalty=repetition_penalty,
                min_length=min_length,
                length_penalty=length_penalty,
                return_all_beams=return_all_beams,
            )

    def forward(
        self,
        img,
        graph_dict,
        patch_dict=None,
        temperature: float = 1.0,
        beam_size: int = 5,
        repetition_penalty: float = 2.5,
        min_length: int = 8,
        length_penalty: float = 0.7,
        return_all_beams: bool = False,
    ):
        graph_batch = build_graph_batch(
            [graph_dict],
            patch_dicts=([patch_dict] if patch_dict is not None else None),
            use_edges=self.use_edges,
        )
        return self.generate_batch(
            [img],
            graph_batch,
            temperature=temperature,
            beam_size=beam_size,
            repetition_penalty=repetition_penalty,
            min_length=min_length,
            length_penalty=length_penalty,
            return_all_beams=return_all_beams,
        )[0]
