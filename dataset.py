'''
    Module contains Dataset class, collate function for DataLoader and loader getter function.

    * MiniFlickrDataset loads data from pickle file and returns image embedding and caption
      (or pre-tokenized tensors when pretokenize=True).
    * cl_fn / PretokenizedCollate / RawCollate process batches and return tensors.
    * get_loader returns DataLoader object.
'''

import os
import pickle

import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import GPT2Tokenizer

try:
    from transformers import GPT2TokenizerFast
except ImportError:  # pragma: no cover
    GPT2TokenizerFast = None


def _load_gpt2_tokenizer(model_name='gpt2-medium'):
    """Load fast GPT-2 tokenizer (falling back to Python tokenizer) with BOS/PAD configured."""
    tokenizer = None
    if GPT2TokenizerFast is not None:
        try:
            tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        except Exception:
            tokenizer = None
    if tokenizer is None:
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token
        tokenizer.bos_token_id = tokenizer.eos_token_id
    return tokenizer


class MiniFlickrDataset(Dataset):
    def __init__(self, path, pretokenize=False, tokenizer_name='gpt2-medium'):
        if not os.path.isfile(path):
            raise OSError(f'Dataset file not found: {path}')

        with open(path, 'rb') as f:
            self.data = pickle.load(f)

        self.pretokenized = bool(pretokenize)
        self.pad_token_id = None

        if self.pretokenized:
            tokenizer = _load_gpt2_tokenizer(tokenizer_name)
            self.pad_token_id = tokenizer.pad_token_id

            self.img_embs = torch.from_numpy(
                np.asarray([item[1] for item in self.data], dtype=np.float32)
            )

            bos = tokenizer.bos_token
            eos = tokenizer.eos_token
            captions = [bos + str(item[2]) + eos for item in self.data]

            token_ids = []
            chunk_size = 4096
            for start in range(0, len(captions), chunk_size):
                enc = tokenizer(captions[start:start + chunk_size], padding=False)
                for ids in enc['input_ids']:
                    token_ids.append(torch.tensor(ids, dtype=torch.long))
            self.token_ids = token_ids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.pretokenized:
            return self.img_embs[idx], self.token_ids[idx]
        return self.data[idx]


def split_dataset_by_image(dataset, train_ratio=0.84, val_ratio=0.13, seed=100):
    """Split dataset into train/val/test Subsets grouped by image name to prevent leakage."""
    img_to_indices = {}
    for idx, item in enumerate(dataset.data):
        img_name = item[0]
        img_to_indices.setdefault(img_name, []).append(idx)

    unique_imgs = list(img_to_indices.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_imgs)

    n_total = len(unique_imgs)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_imgs = unique_imgs[:n_train]
    val_imgs = unique_imgs[n_train:n_train + n_val]
    test_imgs = unique_imgs[n_train + n_val:]

    train_idx = [i for img in train_imgs for i in img_to_indices[img]]
    val_idx = [i for img in val_imgs for i in img_to_indices[img]]
    test_idx = [i for img in test_imgs for i in img_to_indices[img]]

    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


# collate_fn for raw DataLoader
def cl_fn(batch, tokenizer):
    batch = list(zip(*batch))

    _, img_emb, cap = batch
    del batch

    img_emb = torch.tensor(np.array(img_emb))  # better to convert list to numpy array first, then to tensor

    # Add BOS and EOS tokens to each caption during training
    cap_with_tokens = [tokenizer.bos_token + c + tokenizer.eos_token for c in cap]
    cap = tokenizer(cap_with_tokens, padding=True, return_tensors='pt')

    input_ids, attention_mask = cap['input_ids'], cap['attention_mask']

    return img_emb, input_ids, attention_mask


class PretokenizedCollate:
    """Picklable collate callable that pads pre-tokenized (img_emb, token_ids) batches."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        img_embs, token_lists = zip(*batch)
        img_batch = torch.stack(img_embs, dim=0)

        max_len = max(t.numel() for t in token_lists)
        bs = len(token_lists)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

        for i, t in enumerate(token_lists):
            length = t.numel()
            input_ids[i, :length] = t
            attention_mask[i, :length] = 1

        return img_batch, input_ids, attention_mask


class RawCollate:
    """Picklable collate callable for raw (img_name, img_emb, caption) datasets."""

    def __init__(self, tokenizer_name: str = 'gpt2-medium'):
        self.tokenizer_name = tokenizer_name
        self._tokenizer = None

    def __call__(self, batch):
        if self._tokenizer is None:
            self._tokenizer = _load_gpt2_tokenizer(self.tokenizer_name)
        return cl_fn(batch, self._tokenizer)


def get_loader(dataset, bs_exp=5, batch_size=None, shuffle=True, num_workers=0, pin_memory=False):
    actual_bs = int(batch_size) if batch_size is not None else (2 ** bs_exp)
    base_ds = dataset.dataset if isinstance(dataset, Subset) else dataset

    if getattr(base_ds, 'pretokenized', False):
        collate_fn = PretokenizedCollate(base_ds.pad_token_id)
    else:
        collate_fn = RawCollate('gpt2-medium')

    return DataLoader(
        dataset,
        batch_size=actual_bs,
        collate_fn=collate_fn,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
