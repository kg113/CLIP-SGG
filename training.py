'''
    Script that contains whole training process.
'''

import argparse
import inspect
import os
import random
import time

import numpy as np
import torch
import torch.optim as optim

from dataset import MiniFlickrDataset, get_loader, split_dataset_by_image
from model import Net
from trainer import Trainer
from lr_warmup import LRWarmup
from config import Base


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-C',
        '--checkpoint-name',
        type=str,
        default='',
        help='Checkpoint name'
    )
    parser.add_argument(
        '-D',
        '--dataset',
        type=str,
        default='30',
        choices=['30', '8'],
        help='Dataset to use: 30 (30k) or 8 (8k)'
    )
    parser.add_argument(
        '-B',
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for CUDA training (default: 64; try 128 on RTX 3090)'
    )
    parser.add_argument(
        '-E',
        '--epochs',
        type=int,
        default=None,
        help='Override total epochs from config.py'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Override learning rate from config.py'
    )
    parser.add_argument(
        '--save-prefix',
        type=str,
        default='',
        help='Custom checkpoint prefix in weights/large/ (default: dataset id)'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=0,
        help='Early stopping patience in epochs (0 disables early stopping)'
    )
    parser.add_argument(
        '--precision',
        choices=['auto', 'bf16', 'fp16', 'fp32'],
        default='auto',
        help='Training precision (auto uses bf16 on RTX 3090/5070 Ti, fp16 on older GPUs, fp32 on CPU)'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=0,
        help='DataLoader workers (0 is fastest on Windows with pre-tokenization)'
    )
    parser.add_argument(
        '--test-every',
        type=int,
        default=0,
        help='Run test_step every N epochs (0 disables it for maximum speed)'
    )
    parser.add_argument(
        '--save-every',
        type=int,
        default=10,
        help='Save checkpoint every N epochs (0 saves final only)'
    )
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='Enable cuDNN deterministic mode (slower)'
    )
    parser.add_argument(
        '--keep-clip-on-gpu',
        action='store_true',
        help='Keep frozen CLIP encoder on GPU during training'
    )
    parser.add_argument(
        '--compile',
        action='store_true',
        help='Enable torch.compile on mapping and text decoder (best on Linux)'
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
    config = Base()

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    is_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if is_cuda else 'cpu')

    if is_cuda:
        torch.cuda.manual_seed(config.seed)
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)
    total_epochs = args.epochs if args.epochs is not None else config.epochs
    lr = args.lr if args.lr is not None else config.lr
    batch_size = max(1, args.batch_size) if is_cuda else 4

    t_tok = time.perf_counter()
    dataset = MiniFlickrDataset(
        os.path.join('evaluate', args.dataset, 'processed', 'dataset.pkl'),
        pretokenize=True,
        tokenizer_name=config.text_model,
    )
    print(f'Loaded & pre-tokenized {len(dataset)} samples in {time.perf_counter() - t_tok:.2f}s')

    train_dataset, val_dataset, test_dataset = split_dataset_by_image(
        dataset,
        train_ratio=config.train_size,
        val_ratio=config.val_size,
        seed=config.seed,
    )

    train_loader = get_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers if is_cuda else 0,
        pin_memory=is_cuda
    )

    valid_loader = get_loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers if is_cuda else 0,
        pin_memory=is_cuda
    )

    model = Net(
        clip_model=config.clip_model,
        text_model=config.text_model,
        ep_len=config.ep_len,
        num_layers=config.num_layers,
        n_heads=config.n_heads,
        forward_expansion=config.forward_expansion,
        dropout=config.dropout,
        max_len=config.max_len,
        device=device
    )

    if is_cuda and args.test_every == 0 and not args.keep_clip_on_gpu:
        model.ie.to('cpu')
        torch.cuda.empty_cache()

    if args.compile:
        try:
            model.mp = torch.compile(model.mp)
            model.td = torch.compile(model.td)
            print('torch.compile enabled for Mapping and TextDecoder')
        except Exception as e:
            print(f'Warning: torch.compile failed ({e}); continuing without compile.')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    adam_kwargs = {'lr': lr}
    if is_cuda and 'fused' in inspect.signature(optim.Adam).parameters:
        adam_kwargs['fused'] = True
    optimizer = optim.Adam(trainable_params, **adam_kwargs)

    warmup = LRWarmup(epochs=total_epochs, max_lr=lr, k=config.k)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, warmup.lr_warmup)
    scaler = torch.amp.GradScaler('cuda', enabled=(is_cuda and amp_dtype == torch.float16))

    ckp_path = os.path.join(config.weights_dir, args.checkpoint_name) if args.checkpoint_name else ''

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        scheduler=scheduler,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_path=os.path.join('evaluate', args.dataset, 'img'),
        ckp_path=ckp_path,
        device=device,
        amp_dtype=(amp_dtype if amp_dtype is not None else 'fp32'),
    )

    os.makedirs(config.weights_dir, exist_ok=True)
    prec_label = str(amp_dtype).replace('torch.', '') if amp_dtype is not None else 'fp32'
    print(
        f'Training config: device={device}, precision={prec_label}, batch_size={batch_size}, '
        f'epochs={total_epochs}, lr={lr:.2e}, fused_adam={adam_kwargs.get("fused", False)}, '
        f'trainable_params={sum(p.numel() for p in trainable_params):,}'
    )

    prefix = args.save_prefix.strip() if args.save_prefix.strip() else args.dataset
    best_path = os.path.join(config.weights_dir, f'{prefix}_best.pt')
    final_path = os.path.join(config.weights_dir, f'{prefix}_final.pt')

    t_train_start = time.perf_counter()
    no_improve = 0
    for epoch in range(trainer.epoch, total_epochs):
        t0 = time.perf_counter()
        train_loss = trainer.train_epoch()
        valid_loss = trainer.valid_epoch()
        if args.test_every > 0 and ((epoch + 1) % args.test_every == 0):
            trainer.test_step()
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
            f'valid_loss={valid_loss:.4f} | lr={trainer.cur_lr:.2e} | {dt:.1f}s{improved}'
        )

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            trainer.save_ckp(os.path.join(config.weights_dir, f'{prefix}_epoch_{epoch + 1}.pt'))

        if args.patience > 0 and no_improve >= args.patience:
            print(f'Early stopping triggered at epoch {epoch + 1} (no improvement for {args.patience} epochs).')
            break

    trainer.save_ckp(final_path)
    print(f'Saved best checkpoint ({trainer.best_valid_loss:.4f}): {best_path}')
    print(f'Saved final checkpoint: {final_path}')
    print(f'Total training time: {time.perf_counter() - t_train_start:.1f}s')
