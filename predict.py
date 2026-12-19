import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import pickle
import random
import time

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from config import Base
from downloads import download_weights
from model import Net


DEFAULT_TARGET_CSV = os.path.join(os.getcwd(), "predic/out/csv/large_outputs.csv")


def resolve_amp_dtype(precision: str, is_cuda: bool):
    if not is_cuda or precision == 'fp32':
        return None
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_captions_map(targetcaptioncsv: str):
    captions_map = {}
    with open(targetcaptioncsv, 'r', encoding='utf-8', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        if reader.fieldnames:
            reader.fieldnames = [c.strip() for c in reader.fieldnames]
        for row in reader:
            img_key = (row.get('image') or '').strip()
            cap_val = row.get('caption') or ''
            if row.get(None):
                cap_val = cap_val + ',' + ','.join(row[None])
            if img_key:
                captions_map.setdefault(img_key, []).append(cap_val)
    return captions_map


def get_target_captions(captions_map, imgname: str):
    target_captions = list(captions_map.get(imgname, [])[:5])
    while len(target_captions) < 5:
        target_captions.append("")
    return target_captions


def _load_rgb_image(path: str):
    with Image.open(path) as im:
        return im.convert('RGB')


def _iter_batches(items, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-I', '--img', type=str, default='', help='Image name')
    parser.add_argument('-N', '--num', type=str, default='', help='Number of images to run')
    parser.add_argument('-T', '--temperature', type=float, default=1.0, help='Temperature for sampling')
    parser.add_argument('-C', '--checkpoint-name', type=str, default='', help='Checkpoint name')
    parser.add_argument(
        '-D', '--dataset', type=str, default='30', choices=['30', '8'],
        help='Dataset to use: 30 (30k) or 8 (8k)'
    )
    parser.add_argument(
        '-B', '--batch-size', type=int, default=16,
        help='Number of images per inference batch (default: 16)'
    )
    parser.add_argument(
        '--beam-size', type=int, default=5,
        help='Beam width for decoding (default: 5; lower is faster)'
    )
    parser.add_argument(
        '--num-workers', type=int, default=4,
        help='CPU threads for parallel image loading (default: 4)'
    )
    parser.add_argument(
        '--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto',
        help='Inference precision (auto uses bf16 on RTX 3090/5070 Ti, fp16 on older GPUs, fp32 on CPU)'
    )
    parser.add_argument(
        '--use-pkl', action='store_true',
        help='Use precomputed CLIP embeddings from evaluate/<D>/processed/dataset.pkl (skips image loading and CLIP)'
    )
    parser.add_argument(
        '-O', '--output', type=str, default=DEFAULT_TARGET_CSV,
        help='Output CSV path'
    )
    parser.add_argument(
        '-V', '--verbose', action='store_true',
        help='Print every generated caption line by line'
    )
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()

    dataset_path = f"./evaluate/{args.dataset}"
    imgpath = f"{dataset_path}/img/" + args.img
    outpath = "./predic/out"
    modelsize = "L"
    checkpoint_name = args.checkpoint_name if args.checkpoint_name else "model.pt"
    targetcaptioncsv = f'{dataset_path}/captions.csv'
    target_csv = args.output

    config = Base()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = True

    is_cuda = torch.cuda.is_available()
    device = 'cuda' if is_cuda else 'cpu'
    amp_dtype = resolve_amp_dtype(args.precision, is_cuda)

    ckp_path = os.path.join(config.weights_dir, checkpoint_name)
    os.makedirs(outpath, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(target_csv)), exist_ok=True)

    limit = int(args.num) if args.num else None

    if args.use_pkl:
        pkl_path = os.path.join(dataset_path, 'processed', 'dataset.pkl')
        assert os.path.isfile(pkl_path), f'Processed dataset not found: {pkl_path}'
        with open(pkl_path, 'rb') as f:
            raw_data = pickle.load(f)
        seen = {}
        for img_name, emb, _ in raw_data:
            if img_name not in seen:
                seen[img_name] = emb
        if args.img:
            assert args.img in seen, f'Image {args.img} not found in {pkl_path}'
            items = [(args.img, seen[args.img])]
        else:
            items = sorted(seen.items(), key=lambda x: x[0])
        if limit is not None:
            items = items[:limit]
        assert items, 'No entries found in dataset.pkl'
    else:
        if args.img:
            assert os.path.isfile(imgpath), 'Image does not exist'
            img_list = [imgpath]
        else:
            assert os.path.isdir(imgpath), 'Input folder does not exist'
            img_list = [
                os.path.join(imgpath, f)
                for f in sorted(os.listdir(imgpath))
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            assert img_list, 'No images found in input folder'
        if limit is not None:
            img_list = img_list[:limit]
        items = img_list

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

    os.makedirs(config.weights_dir, exist_ok=True)
    if not os.path.isfile(ckp_path):
        download_weights(ckp_path, modelsize)

    checkpoint = torch.load(ckp_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state = checkpoint['model_state_dict']
    else:
        state = checkpoint
    model.load_state_dict(state, strict=False)
    model.eval()

    captions_map = load_captions_map(targetcaptioncsv)
    batch_size = max(1, args.batch_size)
    total_items = len(items)
    print_lines = args.verbose or bool(args.img) or total_items <= 20

    file_exists = os.path.isfile(target_csv) and os.path.getsize(target_csv) > 0
    t_start = time.perf_counter()
    counter = 0

    with open(target_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not file_exists:
            writer.writerow([
                "img_save_path", "caption",
                "targetcaption1", "targetcaption2", "targetcaption3",
                "targetcaption4", "targetcaption5"
            ])

        pbar = tqdm(total=total_items, unit="img", desc="Predicting")

        if args.use_pkl:
            for batch in _iter_batches(items, batch_size):
                names = [name for name, _ in batch]
                embs = torch.from_numpy(np.stack([emb for _, emb in batch])).to(device)
                with torch.inference_mode(), torch.amp.autocast(
                    'cuda', dtype=amp_dtype, enabled=(amp_dtype is not None)
                ):
                    results = model.generate_from_embeddings(
                        embs,
                        temperature=args.temperature,
                        beam_size=args.beam_size,
                    )
                for imgname, (caption, _) in zip(names, results):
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
                    with torch.inference_mode(), torch.amp.autocast(
                        'cuda', dtype=amp_dtype, enabled=(amp_dtype is not None)
                    ):
                        results = model.generate_batch(
                            imgs,
                            temperature=args.temperature,
                            beam_size=args.beam_size,
                        )
                    for path, (caption, _) in zip(batch_paths, results):
                        counter += 1
                        imgname = os.path.basename(path)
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
