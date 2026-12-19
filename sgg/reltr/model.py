"""RelTR inference model & Visual Genome checkpoint loader."""

import os
import gdown
import torch
import torch.nn.functional as F
from torch import nn

from .backbone import build_backbone
from .misc import NestedTensor, nested_tensor_from_tensor_list
from .transformer import build_transformer


class MLP(nn.Module):
    """Simple multi-layer perceptron (FFN)."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class RelTR(nn.Module):
    """RelTR: Relation Transformer for Scene Graph Generation (inference)."""

    def __init__(self, backbone, transformer, num_classes=151, num_rel_classes=51,
                 num_entities=100, num_triplets=200):
        super().__init__()
        self.num_entities = num_entities
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone

        self.entity_embed = nn.Embedding(num_entities, hidden_dim * 2)
        self.triplet_embed = nn.Embedding(num_triplets, hidden_dim * 3)
        self.so_embed = nn.Embedding(2, hidden_dim)

        # entity prediction
        self.entity_class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.entity_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

        # spatial mask head
        self.so_mask_conv = nn.Sequential(
            torch.nn.Upsample(size=(28, 28)),
            nn.Conv2d(2, 64, kernel_size=3, stride=2, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
        )
        self.so_mask_fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
        )

        # predicate classification
        self.rel_class_embed = MLP(hidden_dim * 2 + 128, hidden_dim, num_rel_classes + 1, 2)

        # subject / object label classification & box regression
        self.sub_class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.obj_class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, samples):
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        src, mask = features[-1].decompose()
        assert mask is not None
        hs, hs_t, so_masks, _ = self.transformer(
            self.input_proj(src), mask, self.entity_embed.weight,
            self.triplet_embed.weight, pos[-1], self.so_embed.weight
        )

        so_masks = so_masks[-1:].detach()  # Only last decoder layer needed for inference
        so_masks = self.so_mask_conv(
            so_masks.view(-1, 2, src.shape[-2], src.shape[-1])
        ).view(1, hs_t.shape[1], hs_t.shape[2], -1)
        so_masks = self.so_mask_fc(so_masks)

        hs_sub, hs_obj = torch.split(hs_t[-1:], self.hidden_dim, dim=-1)

        outputs_class_sub = self.sub_class_embed(hs_sub)
        outputs_coord_sub = self.sub_bbox_embed(hs_sub).sigmoid()

        outputs_class_obj = self.obj_class_embed(hs_obj)
        outputs_coord_obj = self.obj_bbox_embed(hs_obj).sigmoid()

        outputs_class_rel = self.rel_class_embed(torch.cat((hs_sub, hs_obj, so_masks), dim=-1))

        return {
            'sub_logits': outputs_class_sub[-1],
            'sub_boxes': outputs_coord_sub[-1],
            'obj_logits': outputs_class_obj[-1],
            'obj_boxes': outputs_coord_obj[-1],
            'rel_logits': outputs_class_rel[-1],
            'sub_feats': hs_sub[-1],
            'obj_feats': hs_obj[-1],
        }


def build_reltr():
    backbone = build_backbone(backbone_name='resnet50', dilation=False, hidden_dim=256)
    transformer = build_transformer(
        hidden_dim=256, dropout=0.1, nheads=8, dim_feedforward=2048,
        enc_layers=6, dec_layers=6, pre_norm=False
    )
    return RelTR(
        backbone=backbone,
        transformer=transformer,
        num_classes=151,
        num_rel_classes=51,
        num_entities=100,
        num_triplets=200,
    )


def download_reltr_weights(ckpt_path: str, gdrive_id: str = '1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD'):
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    print(f'Downloading RelTR Visual Genome checkpoint to {ckpt_path}...')
    url = f'https://drive.google.com/uc?id={gdrive_id}'
    res = gdown.download(url, ckpt_path, quiet=False)
    if res is None or not os.path.isfile(ckpt_path) or os.path.getsize(ckpt_path) < 1_000_000:
        raise RuntimeError(f'Failed to download valid RelTR checkpoint from {url}')
    return ckpt_path


def load_reltr(ckpt_path: str, device='cuda', gdrive_id: str = '1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD'):
    if not os.path.isfile(ckpt_path):
        download_reltr_weights(ckpt_path, gdrive_id=gdrive_id)

    model = build_reltr()
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model
