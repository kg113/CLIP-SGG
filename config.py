import os
from dataclasses import dataclass

@dataclass
class Base:
    clip_model: str = 'openai/clip-vit-large-patch14'
    text_model: str = 'gpt2-medium'
    seed: int = 100
    num_workers: int = 2
    train_size: float = 0.84
    val_size: float = 0.13
    epochs: int = 60
    lr: float = 2e-4  # Stable fine-tuning rate
    k: float = 0.3    # Warmup schedule parameter
    batch_size_exp: int = 5
    ep_len: int = 4
    num_layers: int = 5
    n_heads: int = 16
    forward_expansion: int = 4
    max_len: int = 50
    dropout: float = 0.08
    weights_dir: str = os.path.join('weights', 'large')
    
    # Inference hyperparameters (new)
    repetition_penalty: float = 2.5    # ← Increased from 1.5 (stronger repetition control)
    min_caption_length: int = 8        # ← Minimum tokens before allowing EOS (prevent truncation)