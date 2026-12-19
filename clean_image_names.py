"""Clean Flickr8k and Flickr30k image filenames by removing _<hash> suffixes.

Renames image files in evaluate/<dataset>/img/ (e.g., 1000268201_693b08cb0e.jpg -> 1000268201.jpg)
and updates image references in captions.csv and processed/*.pkl to stay in sync.
"""

import argparse
from collections import Counter
import csv
import os
import pickle
import re

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def clean_filename(filename: str) -> str:
    """Strip _<suffix> from numeric-prefixed image filenames while preserving directory and extension."""
    dirname, basename = os.path.split(filename.strip())
    stem, ext = os.path.splitext(basename)
    cleaned_stem = re.sub(r'^(\d+)_.*$', r'\1', stem)
    cleaned_name = f'{cleaned_stem}{ext}'
    return os.path.join(dirname, cleaned_name) if dirname else cleaned_name


def _clean_images(img_dir: str, dry_run: bool) -> bool:
    """Validate and rename image files inside img_dir. Returns False on filename collisions."""
    if not os.path.isdir(img_dir):
        print(f'  [img] Directory not found, skipping: {img_dir}')
        return True

    image_files = sorted(
        f for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f))
        and os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )

    rename_plan = []
    target_names_lower = []
    for old_name in image_files:
        new_name = clean_filename(old_name)
        target_names_lower.append(new_name.lower())
        if new_name != old_name:
            rename_plan.append((old_name, new_name))

    counts = Counter(target_names_lower)
    collisions = sorted(name for name, cnt in counts.items() if cnt > 1)
    if collisions:
        print(f'  [img] ERROR: {len(collisions)} filename collision(s) detected; aborting dataset.')
        for c in collisions[:10]:
            sources = [f for f in image_files if clean_filename(f).lower() == c]
            print(f'    - {c} <- {sources}')
        return False

    already_clean = len(image_files) - len(rename_plan)
    if not dry_run:
        for old_name, new_name in rename_plan:
            os.rename(os.path.join(img_dir, old_name), os.path.join(img_dir, new_name))

    action = 'to rename' if dry_run else 'renamed'
    print(f'  [img] Total: {len(image_files)}, {action}: {len(rename_plan)}, already clean: {already_clean}')
    return True


def _clean_captions_csv(captions_csv: str, dry_run: bool) -> None:
    """Update the image column in captions.csv to match cleaned filenames."""
    if not os.path.isfile(captions_csv):
        print(f'  [csv] File not found, skipping: {captions_csv}')
        return

    with open(captions_csv, 'r', encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))

    if not rows:
        print(f'  [csv] Warning: empty file, skipping: {captions_csv}')
        return

    header = [col.strip() for col in rows[0]]
    rows[0] = header
    img_col = next((i for i, col in enumerate(header) if col.lower() == 'image'), None)
    if img_col is None:
        print(f'  [csv] Warning: "image" column not found in header {header}, skipping: {captions_csv}')
        return

    updated_rows = 0
    repaired_rows = 0
    for idx in range(1, len(rows)):
        row = rows[idx]
        if len(header) == 2 and img_col == 0 and len(row) > 2:
            row = [row[0], ','.join(row[1:])]
            rows[idx] = row
            repaired_rows += 1
        if len(row) > img_col:
            cleaned = clean_filename(row[img_col])
            if cleaned != row[img_col]:
                row[img_col] = cleaned
                updated_rows += 1

    if (updated_rows > 0 or repaired_rows > 0) and not dry_run:
        tmp_path = f'{captions_csv}.tmp'
        try:
            with open(tmp_path, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL, quotechar='"')
                writer.writerows(rows)
            os.replace(tmp_path, captions_csv)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    action = 'to update' if dry_run else 'updated'
    msg = f'  [csv] Data rows: {len(rows) - 1}, rows {action}: {updated_rows}'
    if repaired_rows > 0:
        repair_action = 'to repair' if dry_run else 'repaired'
        msg += f', unquoted-comma rows {repair_action}: {repaired_rows}'
    print(msg)


def _clean_pickles(processed_dir: str, dry_run: bool) -> None:
    """Update image filename entries in processed/*.pkl files."""
    if not os.path.isdir(processed_dir):
        print(f'  [pkl] Directory not found, skipping: {processed_dir}')
        return

    pkl_files = sorted(f for f in os.listdir(processed_dir) if f.lower().endswith('.pkl'))
    if not pkl_files:
        print(f'  [pkl] No .pkl files found in {processed_dir}')
        return

    for pkl_name in pkl_files:
        pkl_path = os.path.join(processed_dir, pkl_name)
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
        except Exception as e:
            print(f'  [pkl] Warning: Skipping unreadable pickle {pkl_path}: {type(e).__name__}: {e}')
            continue

        if not isinstance(data, list):
            print(f'  [pkl] Warning: Expected list in {pkl_path}, got {type(data).__name__}; skipping.')
            continue

        updated_entries = 0
        new_data = []
        for item in data:
            if isinstance(item, (tuple, list)) and len(item) > 0 and isinstance(item[0], str):
                cleaned = clean_filename(item[0])
                if cleaned != item[0]:
                    updated_entries += 1
                    item = type(item)([cleaned, *item[1:]])
            new_data.append(item)

        if updated_entries > 0 and not dry_run:
            tmp_path = f'{pkl_path}.tmp'
            try:
                with open(tmp_path, 'wb') as f:
                    pickle.dump(new_data, f)
                os.replace(tmp_path, pkl_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise

        action = 'to update' if dry_run else 'updated'
        print(f'  [pkl] {pkl_name}: entries={len(data)}, {action}={updated_entries}')


def clean_dataset(dataset_id: str, base_dir: str, dry_run: bool = False, update_pkl: bool = True) -> bool:
    """Clean image filenames and sync captions.csv and processed/*.pkl for one dataset ('8' or '30')."""
    dataset_dir = os.path.join(base_dir, 'evaluate', dataset_id)
    if not os.path.isdir(dataset_dir):
        print(f'[Dataset {dataset_id}] Directory not found, skipping: {dataset_dir}')
        return True

    mode = 'DRY RUN' if dry_run else 'APPLY'
    print(f'[Dataset {dataset_id}] ({mode}) {dataset_dir}')

    img_dir = os.path.join(dataset_dir, 'img')
    captions_csv = os.path.join(dataset_dir, 'captions.csv')
    processed_dir = os.path.join(dataset_dir, 'processed')

    if not _clean_images(img_dir, dry_run=dry_run):
        return False

    _clean_captions_csv(captions_csv, dry_run=dry_run)

    if update_pkl:
        _clean_pickles(processed_dir, dry_run=dry_run)

    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Clean _<hash> suffixes from Flickr8k / Flickr30k image filenames and sync captions/pickles.'
    )
    parser.add_argument(
        '-D',
        '--dataset',
        choices=['8', '30', 'all'],
        default='8',
        help='Dataset to clean: 8 (Flickr8k), 30 (Flickr30k), or all',
    )
    parser.add_argument(
        '--base-dir',
        default=os.path.dirname(os.path.abspath(__file__)),
        help='Base project directory containing evaluate/<dataset>',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview changes without modifying files',
    )
    parser.add_argument(
        '--skip-pkl',
        action='store_true',
        help='Skip updating processed/*.pkl files',
    )
    args = parser.parse_args()

    targets = ['8', '30'] if args.dataset == 'all' else [args.dataset]
    ok = True
    for ds in targets:
        if not clean_dataset(ds, base_dir=args.base_dir, dry_run=args.dry_run, update_pkl=not args.skip_pkl):
            ok = False

    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
