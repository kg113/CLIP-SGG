import argparse
import os
import random

import csv

large_csv = os.path.join(os.getcwd(), "predic/out/csv/large_outputs.csv")
small_csv = os.path.join(os.getcwd(), "predic/out/csv/small_outputs.csv")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch

from dataset import MiniFlickrDataset, split_dataset_by_image
from model import Net
from config import Base
from downloads import download_weights



parser = argparse.ArgumentParser()

parser.add_argument(
    '-T',
    '--temperature',
    type=float,
    default=1.0,
    help='Temperature for sampling'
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
    '-C',
    '--checkpoint-name',
    type=str,
    default='model.pt',
    help='Checkpoint filename inside weights_dir'
)

args = parser.parse_args()

dataset_path = f"./evaluate/{args.dataset}"
imgpath = f"{dataset_path}/img/"
targetcaptioncsv = f'{dataset_path}/captions.csv' 
outpath = f"{dataset_path}/out"
checkpoint = args.checkpoint_name
modelsize = 'L'
config = Base()

random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
torch.cuda.manual_seed(config.seed)
torch.backends.cudnn.deterministic = True

is_cuda = torch.cuda.is_available()
device = 'cuda' if is_cuda else 'cpu'

if __name__ == '__main__':
    ckp_path = os.path.join(config.weights_dir, checkpoint)

    assert os.path.isdir(imgpath), 'Test image folder does not exist'

    if not os.path.exists(outpath):
        os.makedirs(outpath)

    if not os.path.exists(os.path.dirname(large_csv)):
        os.makedirs(os.path.dirname(large_csv))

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

    dataset = MiniFlickrDataset(os.path.join('evaluate', args.dataset, 'processed', 'dataset.pkl'))

    _, _, test_dataset = split_dataset_by_image(
        dataset,
        train_ratio=config.train_size,
        val_ratio=config.val_size,
        seed=config.seed,
    )

    if not os.path.exists(config.weights_dir):
        os.makedirs(config.weights_dir)

    if not os.path.isfile(ckp_path):
        download_weights(ckp_path, modelsize)

    checkpoint_data = torch.load(ckp_path, map_location=device, weights_only=False)
    state = checkpoint_data['model_state_dict'] if isinstance(checkpoint_data, dict) and 'model_state_dict' in checkpoint_data else checkpoint_data
    missing, unexpected = model.load_state_dict(state, strict=False)

    model.eval()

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

    target_csv = large_csv if modelsize == "L" else small_csv
    file_exists = os.path.isfile(target_csv)
    seen_images = set()

    for img_name, _, _ in test_dataset:
        if img_name in seen_images:
            continue
        seen_images.add(img_name)

        img = Image.open(os.path.join(imgpath, img_name)).convert('RGB')

        with torch.no_grad():
            caption, _ = model(img, args.temperature)

        plt.imshow(img)
        plt.title(caption)
        plt.axis('off')

        img_save_path = f'{os.path.splitext(os.path.basename(img_name))[0]}.jpg'
        plt.savefig(os.path.join(outpath, img_save_path), bbox_inches='tight')

        plt.clf()
        plt.close()

        target_captions = captions_map.get(img_name, [])[:5]
        while len(target_captions) < 5:
            target_captions.append("")

        with open(target_csv, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)

            if not file_exists:
                writer.writerow(["img_save_path", "caption", "targetcaption1", "targetcaption2", "targetcaption3", "targetcaption4", "targetcaption5"])
                file_exists = True

            writer.writerow([img_save_path, caption] + target_captions)
        print(f'{img_save_path}, {caption}')