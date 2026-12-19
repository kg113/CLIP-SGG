"""One-step Flickr8k / Flickr30k downloader, unzipper, and filename cleaner.

Place under evaluate/ and run:
    python download_flickr.py -D 8
    python download_flickr.py -D 30
    python download_flickr.py -D 8 --zip path/to/flickr8k.zip
"""

import argparse
from collections import Counter
import csv
import os
import re
import shutil
import tempfile
import zipfile

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}
DATASETS = {
    '8': 'adityajn105/flickr8k',
    '30': 'adityajn105/flickr30k',
}


def clean_filename(name: str) -> str:
    """Strip #idx suffixes and _<hash> suffixes from numeric image filenames."""
    base = os.path.basename(name.strip()).split('#', 1)[0].strip()
    stem, ext = os.path.splitext(base)
    cleaned_stem = re.sub(r'^(\d+)_.*$', r'\1', stem)
    return f'{cleaned_stem}{ext}'


def _find_source_files(src_dir: str):
    """Locate all image files and the caption file inside an extracted dataset folder."""
    image_paths = []
    caption_candidates = []

    for root, _, files in os.walk(src_dir):
        for fn in files:
            full = os.path.join(root, fn)
            low = fn.lower()
            ext = os.path.splitext(low)[1]
            if ext in IMAGE_EXTS:
                image_paths.append(full)
            elif ext in {'.txt', '.csv'}:
                caption_candidates.append(full)

    preferred_names = ('captions.txt', 'captions.csv', 'results.csv')
    caption_path = None
    for pref in preferred_names:
        for cand in caption_candidates:
            if os.path.basename(cand).lower() == pref:
                caption_path = cand
                break
        if caption_path is not None:
            break

    if caption_path is None:
        for cand in caption_candidates:
            low_name = os.path.basename(cand).lower()
            if any(k in low_name for k in ('caption', 'token', 'result')):
                caption_path = cand
                break

    if not image_paths:
        raise FileNotFoundError(f'No images found inside {src_dir}')
    if caption_path is None:
        raise FileNotFoundError(f'No captions file found inside {src_dir}')

    return sorted(image_paths), caption_path


def _parse_captions(caption_path: str):
    """Parse captions.txt / captions.csv / results.csv into cleaned (image, caption) pairs."""
    with open(caption_path, 'r', encoding='utf-8', errors='replace') as f:
        sample_lines = [line for line in (f.readline() for _ in range(5)) if line.strip()]

    use_pipe = bool(sample_lines) and all('|' in line for line in sample_lines[:2])
    use_tab = (not use_pipe) and bool(sample_lines) and all('\t' in line for line in sample_lines[:2])

    records = []
    if use_pipe:
        with open(caption_path, 'r', encoding='utf-8', errors='replace') as f:
            for idx, line in enumerate(f):
                line = line.rstrip('\r\n')
                if not line.strip():
                    continue
                parts = line.split('|')
                if idx == 0 and parts[0].strip().lower() in {'image', 'image_name', 'img'}:
                    continue
                img_raw = parts[0].strip()
                cap_raw = '|'.join(parts[2:]).strip() if len(parts) >= 3 else (parts[1].strip() if len(parts) == 2 else '')
                if img_raw and cap_raw:
                    records.append((clean_filename(img_raw), cap_raw))
    elif use_tab:
        with open(caption_path, 'r', encoding='utf-8', errors='replace') as f:
            for idx, line in enumerate(f):
                line = line.rstrip('\r\n')
                if not line.strip() or '\t' not in line:
                    continue
                img_raw, cap_raw = line.split('\t', 1)
                if idx == 0 and img_raw.strip().lower() in {'image', 'image_name', 'img'}:
                    continue
                cap_raw = cap_raw.strip()
                if img_raw.strip() and cap_raw:
                    records.append((clean_filename(img_raw), cap_raw))
    else:
        with open(caption_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
            reader = csv.reader(f)
            for idx, row in enumerate(reader):
                if not row:
                    continue
                first = row[0].strip().lower()
                if idx == 0 and first in {'image', 'image_name', 'img'}:
                    continue
                img_raw = row[0].strip()
                cap_raw = ','.join(row[1:]).strip() if len(row) > 2 else (row[1].strip() if len(row) == 2 else '')
                if img_raw and cap_raw:
                    records.append((clean_filename(img_raw), cap_raw))

    if not records:
        raise ValueError(f'No caption records parsed from {caption_path}')
    return records


def _copy_and_rename_images(image_paths, img_dst: str, keep_existing: bool):
    """Validate for filename collisions, optionally clean old images, and copy renamed images."""
    plan = [(src, clean_filename(src)) for src in image_paths]
    counts = Counter(new_name.lower() for _, new_name in plan)
    collisions = [name for name, cnt in counts.items() if cnt > 1]
    if collisions:
        raise RuntimeError(f'Filename collision(s) detected: {collisions[:10]}')

    os.makedirs(img_dst, exist_ok=True)
    if not keep_existing:
        for fn in os.listdir(img_dst):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                os.remove(os.path.join(img_dst, fn))

    renamed_count = 0
    total = len(plan)
    for idx, (src, new_name) in enumerate(plan, 1):
        if os.path.basename(src) != new_name:
            renamed_count += 1
        shutil.copy2(src, os.path.join(img_dst, new_name))
        if idx % 1000 == 0 or idx == total:
            print(f'  Copied images: {idx}/{total}')
    return total, renamed_count


def setup_dataset(dataset_id: str, zip_path: str = '', out_root: str = EVAL_DIR, keep_existing: bool = False):
    """Download/unzip Flickr8k or Flickr30k, clean image names, and store under out_root/<dataset_id>/."""
    if dataset_id not in DATASETS:
        raise ValueError(f'Unsupported dataset_id: {dataset_id}')

    dst_dir = os.path.join(out_root, dataset_id)
    img_dst = os.path.join(dst_dir, 'img')
    cap_dst = os.path.join(dst_dir, 'captions.csv')
    os.makedirs(dst_dir, exist_ok=True)

    tmp_ctx = None
    try:
        if zip_path:
            if not os.path.isfile(zip_path):
                raise FileNotFoundError(f'Zip file not found: {zip_path}')
            tmp_ctx = tempfile.TemporaryDirectory()
            src_dir = tmp_ctx.name
            print(f'Unzipping {zip_path}...')
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(src_dir)
        else:
            import kagglehub
            print(f'Downloading {DATASETS[dataset_id]} via kagglehub...')
            src_dir = kagglehub.dataset_download(DATASETS[dataset_id])
            print(f'Downloaded/extracted at: {src_dir}')

        image_paths, caption_path = _find_source_files(src_dir)
        print(f'Found {len(image_paths)} images and caption file: {os.path.basename(caption_path)}')

        records = _parse_captions(caption_path)
        total_imgs, renamed_imgs = _copy_and_rename_images(image_paths, img_dst, keep_existing=keep_existing)

        tmp_csv = f'{cap_dst}.tmp'
        try:
            with open(tmp_csv, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL, quotechar='"')
                writer.writerow(['image', 'caption'])
                writer.writerows(records)
            os.replace(tmp_csv, cap_dst)
        except Exception:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)
            raise

        print(f'Done! Dataset {dataset_id} ready at: {dst_dir}')
        print(f'  Images: {total_imgs} copied ({renamed_imgs} renamed) -> {img_dst}')
        print(f'  Captions: {len(records)} rows -> {cap_dst}')
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description='Download, unzip, and clean Flickr8k / Flickr30k into evaluate/<D>/'
    )
    parser.add_argument(
        '-D', '--dataset', choices=['8', '30'], default='8',
        help='Target dataset folder: 8 (Flickr8k) or 30 (Flickr30k)'
    )
    parser.add_argument(
        '--zip', type=str, default='',
        help='Optional local .zip file path instead of downloading via kagglehub'
    )
    parser.add_argument(
        '--keep-existing', action='store_true',
        help='Do not delete existing images in evaluate/<D>/img before copying'
    )
    args = parser.parse_args()
    setup_dataset(args.dataset, zip_path=args.zip, keep_existing=args.keep_existing)


if __name__ == '__main__':
    main()
