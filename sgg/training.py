"""Independent SGG training script (Scheme B: RelTR + Edge-Aware GAT + Gated Prefix)."""

import argparse
import inspect
import os
import random
import sys
import time

import numpy as np
import torch
import torch.optim as optim

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from lr_warmup import LRWarmup
from sgg.config import BASE_DIR, SGGConfig
from sgg.dataset import SGGFlickrDataset, get_sgg_loader, split_dataset_by_image
from sgg.model import SGGNet
from sgg.trainer import SGGTrainer


def build_parser():
    parser = argparse.ArgumentParser(description='Train SGG-enhanced image captioning model.')
    parser.add_argument('-D', '--dataset', type=str, default='8', choices=['30', '8'], help='Dataset: 8 or 30')
    parser.add_argument('-C', '--checkpoint-name', type=str, default='', help='Resume SGG checkpoint in weights/sgg/')
    parser.add_argument(
        '--init-from-base', type=str, default='',
        help='Optional Baseline 2 checkpoint path (or filename in weights/large/) to warm-start ie/mp/td'
    )
    parser.add_argument('-B', '--batch-size', type=int, default=64, help='Training batch size (default: 64)')
    parser.add_argument('-E', '--epochs', type=int, default=None, help='Override total epochs from SGGConfig')
    parser.add_argument('--lr', type=float, default=None, help='Override learning rate from SGGConfig')
    parser.add_argument(
        '--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto',
        help='Training precision (auto uses bf16 on RTX 3090/5070 Ti)'
    )
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers (0 fastest on Windows)')
    parser.add_argument('--save-every', type=int, default=10, help='Save checkpoint every N epochs (0=best/final only)')
    parser.add_argument('--deterministic', action='store_true', help='Enable cuDNN deterministic mode')
    parser.add_argument('--keep-clip-on-gpu', action='store_true', help='Keep frozen CLIP on GPU during training')
    parser.add_argument('--use-patch', action='store_true', help='Enable Change A: CLIP Spatial Patch + RoI Graph Fusion')
    parser.add_argument('--no-edges', action='store_true', help='Ablation: disable relational edges (Nodes-Only)')
    parser.add_argument('--save-prefix', type=str, default='', help='Custom checkpoint prefix (default: dataset id)')
    parser.add_argument('--patience', type=int, default=0, help='Early stopping patience in epochs (0 disables early stopping)')
    parser.add_argument(
        '--graph-lr-scale', type=float, default=1.0,
        help='Optional LR multiplier for graph_encoder params (default: 1.0 = identical LR to backbone)'
    )
    return parser


def resolve_amp_dtype(precision: str, is_cuda: bool):
    if not is_cuda or precision == 'fp32':
        return None
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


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
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)
    total_epochs = args.epochs if args.epochs is not None else cfg.epochs
    lr = args.lr if args.lr is not None else cfg.lr
    batch_size = max(1, args.batch_size) if is_cuda else 4

    proc_dir = os.path.join(BASE_DIR, 'evaluate', args.dataset, 'processed')
    dataset_pkl = os.path.join(proc_dir, 'dataset.pkl')
    sgg_pkl = os.path.join(proc_dir, 'sgg_graphs.pkl')
    use_patch = bool(args.use_patch or cfg.use_patch)
    use_edges = (not args.no_edges) and cfg.use_edges
    patch_pkl = os.path.join(proc_dir, 'clip_patches.pkl') if use_patch else None

    t_tok = time.perf_counter()
    dataset = SGGFlickrDataset(
        dataset_pkl_path=dataset_pkl,
        sgg_pkl_path=sgg_pkl,
        patch_pkl_path=patch_pkl,
        pretokenize=True,
        tokenizer_name=cfg.text_model,
    )
    print(
        f'Loaded & pre-tokenized {len(dataset)} SGG samples in {time.perf_counter() - t_tok:.2f}s '
        f'(use_patch={use_patch}, use_edges={use_edges})'
    )

    train_dataset, val_dataset, _ = split_dataset_by_image(
        dataset, train_ratio=cfg.train_size, val_ratio=cfg.val_size, seed=cfg.seed
    )

    train_loader = get_sgg_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers if is_cuda else 0,
        pin_memory=is_cuda,
        max_nodes=cfg.max_nodes,
        max_edges=cfg.max_edges,
        use_edges=use_edges,
    )
    valid_loader = get_sgg_loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers if is_cuda else 0,
        pin_memory=is_cuda,
        max_nodes=cfg.max_nodes,
        max_edges=cfg.max_edges,
        use_edges=use_edges,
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
        g_len=cfg.g_len,
        graph_dim=cfg.graph_dim,
        graph_layers=cfg.graph_layers,
        graph_heads=cfg.graph_heads,
        graph_dropout=cfg.graph_dropout,
        reltr_feat_dim=cfg.reltr_feat_dim,
        use_patch=use_patch,
        p_len=cfg.p_len,
        clip_dim=cfg.clip_dim,
        use_edges=use_edges,
        device=device,
    )

    if args.init_from_base and not args.checkpoint_name:
        base_path = args.init_from_base
        if not os.path.isfile(base_path):
            for root_dir in (os.path.join(BASE_DIR, 'weights', 'large'), cfg.weights_dir):
                candidate = os.path.join(root_dir, base_path)
                if os.path.isfile(candidate):
                    base_path = candidate
                    break
        assert os.path.isfile(base_path), f'Base/SGG checkpoint not found: {args.init_from_base}'
        model.load_from_base_checkpoint(base_path, device=device)

    if is_cuda and not args.keep_clip_on_gpu:
        model.ie.to('cpu')
        torch.cuda.empty_cache()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    adam_kwargs = {'lr': lr}
    if is_cuda and 'fused' in inspect.signature(optim.Adam).parameters:
        adam_kwargs['fused'] = True

    graph_lr_scale = max(0.01, float(args.graph_lr_scale))
    if abs(graph_lr_scale - 1.0) > 1e-6:
        graph_param_ids = {id(p) for p in model.graph_encoder.parameters() if p.requires_grad}
        backbone_params = [p for p in trainable_params if id(p) not in graph_param_ids]
        graph_only_params = [p for p in trainable_params if id(p) in graph_param_ids]
        param_groups = [
            {'params': backbone_params, 'lr': lr},
            {'params': graph_only_params, 'lr': lr * graph_lr_scale},
        ]
        optimizer = optim.Adam(param_groups, **adam_kwargs)
    else:
        optimizer = optim.Adam(trainable_params, **adam_kwargs)

    warmup = LRWarmup(epochs=total_epochs, max_lr=lr, k=cfg.k)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, warmup.lr_warmup)
    scaler = torch.amp.GradScaler('cuda', enabled=(is_cuda and amp_dtype == torch.float16))

    ckp_path = os.path.join(cfg.weights_dir, args.checkpoint_name) if args.checkpoint_name else ''
    trainer = SGGTrainer(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        scheduler=scheduler,
        train_loader=train_loader,
        valid_loader=valid_loader,
        ckp_path=ckp_path,
        device=device,
        amp_dtype=(amp_dtype if amp_dtype is not None else 'fp32'),
    )

    os.makedirs(cfg.weights_dir, exist_ok=True)
    prec_label = str(amp_dtype).replace('torch.', '') if amp_dtype is not None else 'fp32'
    graph_params = sum(p.numel() for p in model.graph_encoder.parameters() if p.requires_grad)
    print(
        f'SGG Training: device={device}, precision={prec_label}, batch_size={batch_size}, '
        f'epochs={total_epochs}, lr={lr:.2e}, graph_lr_scale={graph_lr_scale:.2f}, '
        f'prefix_order={model.prefix_order}, fused_adam={adam_kwargs.get("fused", False)}, '
        f'use_patch={use_patch}, use_edges={use_edges}, '
        f'trainable_params={sum(p.numel() for p in trainable_params):,} (graph_encoder={graph_params:,})'
    )

    prefix = args.save_prefix.strip() if args.save_prefix.strip() else args.dataset
    best_path = os.path.join(cfg.weights_dir, f'{prefix}_best.pt')
    final_path = os.path.join(cfg.weights_dir, f'{prefix}_final.pt')

    t_train_start = time.perf_counter()
    no_improve = 0
    for epoch in range(trainer.epoch, total_epochs):
        t0 = time.perf_counter()
        train_loss = trainer.train_epoch()
        valid_loss = trainer.valid_epoch()
        gate_val = trainer.get_gate_norm()
        patch_gate_str = f' | patch_gate={trainer.get_patch_gate_norm():.4f}' if use_patch else ''
        dt = time.perf_counter() - t0

        improved = ''
        if valid_loss < trainer.best_valid_loss:
            trainer.best_valid_loss = valid_loss
            trainer.save_ckp(best_path)
            improved = ' [BEST]'
            no_improve = 0
        else:
            no_improve += 1

        print(
            f'Epoch {epoch + 1}/{total_epochs} | train_loss={train_loss:.4f} | '
            f'valid_loss={valid_loss:.4f} | gate={gate_val:.4f}{patch_gate_str} | lr={trainer.cur_lr:.2e} | {dt:.1f}s{improved}'
        )

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            trainer.save_ckp(os.path.join(cfg.weights_dir, f'{prefix}_epoch_{epoch + 1}.pt'))

        if args.patience > 0 and no_improve >= args.patience:
            print(f'Early stopping triggered at epoch {epoch + 1} (no improvement for {args.patience} epochs).')
            break

    trainer.save_ckp(final_path)
    print(f'Saved best checkpoint ({trainer.best_valid_loss:.4f}): {best_path}')
    print(f'Saved final checkpoint: {final_path}')
    print(f'Total SGG training time: {time.perf_counter() - t_train_start:.1f}s')
