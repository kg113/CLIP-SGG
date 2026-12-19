"""Configuration for the isolated SGG (Scheme B: RelTR + Edge-Aware GAT) pipeline."""

from dataclasses import dataclass
import os

SGG_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SGG_DIR)


@dataclass
class SGGConfig:
    # Shared backbone & training hyperparameters (matched to Baseline 2)
    clip_model: str = 'openai/clip-vit-large-patch14'
    text_model: str = 'gpt2-medium'
    seed: int = 100
    num_workers: int = 0
    train_size: float = 0.84
    val_size: float = 0.13
    epochs: int = 60
    lr: float = 2e-4
    k: float = 0.3
    batch_size: int = 64
    ep_len: int = 4
    num_layers: int = 5
    n_heads: int = 16
    forward_expansion: int = 4
    max_len: int = 50
    dropout: float = 0.08

    # Inference hyperparameters
    repetition_penalty: float = 2.5
    min_caption_length: int = 8

    # SGG Graph Encoder (Scheme B + Change A Patch-Graph) hyperparameters
    g_len: int = 4
    p_len: int = 4
    use_patch: bool = False
    use_edges: bool = True
    patch_grid_tokens: int = 16
    clip_dim: int = 1024
    graph_dim: int = 512
    graph_layers: int = 2
    graph_heads: int = 8
    graph_dropout: float = 0.1
    reltr_feat_dim: int = 256
    max_nodes: int = 16
    max_edges: int = 12

    # Paths anchored to basemodel/ and basemodel/sgg/
    weights_dir: str = os.path.join(BASE_DIR, 'weights', 'sgg')
    reltr_ckpt: str = os.path.join(SGG_DIR, 'ckpt', 'checkpoint0149.pth')
    reltr_gdrive_id: str = '1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD'
    default_output_csv: str = os.path.join(BASE_DIR, 'predic', 'out', 'csv', 'sgg_outputs.csv')
