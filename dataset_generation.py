import os
import pickle
import random
import csv

import numpy as np
import pandas as pd
from PIL import Image

import torch
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

def load_captions_df(captions_path: str) -> pd.DataFrame:
    """Load captions CSV safely, preserving captions with quoted or unquoted commas."""
    with open(captions_path, 'r', encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f, quotechar='"'))

    if not rows:
        return pd.DataFrame(columns=['image', 'caption'])

    header = [col.strip() for col in rows[0]]
    img_col = next((i for i, col in enumerate(header) if col.lower() == 'image'), 0)
    cap_col = next((i for i, col in enumerate(header) if col.lower() == 'caption'), 1)

    records = []
    for row in rows[1:]:
        if not row:
            continue
        if len(header) == 2 and img_col == 0 and len(row) > 2:
            img_val = row[0].strip()
            cap_val = ','.join(row[1:])
        else:
            img_val = row[img_col].strip() if len(row) > img_col else ''
            cap_val = row[cap_col] if len(row) > cap_col else None
        records.append((img_val, cap_val))

    return pd.DataFrame(records, columns=['image', 'caption'])


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='生成數據集')
    parser.add_argument(
        '-D',
        '--dataset',
        type=str,
        default='30',
        choices=['30', '8'],
        help='Dataset to use: 30 (30k) or 8 (8k)'
    )
    args = parser.parse_args()
    
    SEED = 100
    DATA_PATH = os.path.join(os.getcwd(), 'evaluate', args.dataset)
    BATCH_SIZE = 32  # Adjust based on GPU memory

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("CUDA Available:", torch.cuda.is_available())

    preprocessor = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14', use_fast=True)
    model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').vision_model.to(device)
    model.eval()

    captions_path = os.path.join(DATA_PATH, 'captions.csv')
    df = load_captions_df(captions_path)

    # Keep the source CSV in a consistent format on every machine/run:
    # quote every field atomically so commas inside captions remain part of the caption.
    tmp_captions_path = f'{captions_path}.tmp'
    try:
        df.to_csv(tmp_captions_path, index=False, quoting=csv.QUOTE_ALL, quotechar='"')
        os.replace(tmp_captions_path, captions_path)
    except Exception:
        if os.path.exists(tmp_captions_path):
            os.remove(tmp_captions_path)
        raise

    # Clean up NaN captions directly in pandas before grouping
    df = df.dropna(subset=['caption'])

    # Group captions by image name
    grouped = df.groupby('image')['caption'].apply(list).reset_index()

    results = []
    
    # Process in batches
    for i in tqdm(range(0, len(grouped), BATCH_SIZE)):
        batch_df = grouped.iloc[i : i + BATCH_SIZE]
        
        valid_images = []
        valid_img_names = []
        valid_captions = []

        # Load images for current batch
        for img_name, caps in zip(batch_df['image'], batch_df['caption']):
            img_path = os.path.join(DATA_PATH,'img', img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                valid_images.append(img)
                valid_img_names.append(img_name)
                valid_captions.append(caps)
            except Exception as e:
                print(f'Lack of image {img_name}: {e}')

        if not valid_images:
            continue

        # Batch GPU inference
        with torch.no_grad():
            img_prep = preprocessor(images=valid_images, return_tensors='pt').to(device)
            img_features = model(**img_prep).pooler_output
            img_features = img_features.cpu().numpy()

        # Append results
        for img_name, embedding, caps in zip(valid_img_names, img_features, valid_captions):
            for c in caps:
                if pd.isna(c):
                    continue
                caption_text = str(c).strip()
                results.append((img_name, embedding, caption_text))

    # Save to pickle
    os.makedirs(os.path.join(DATA_PATH, 'processed'), exist_ok=True)
    with open(os.path.join(DATA_PATH, 'processed', 'dataset.pkl'), 'wb') as f:
        pickle.dump(results, f)
