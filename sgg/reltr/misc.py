"""Minimal NestedTensor helpers for RelTR inference."""

from typing import List, Optional
import torch
from torch import Tensor


class NestedTensor:
    def __init__(self, tensors: Tensor, mask: Optional[Tensor]):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        cast_tensor = self.tensors.to(device)
        cast_mask = self.mask.to(device) if self.mask is not None else None
        return NestedTensor(cast_tensor, cast_mask)

    def decompose(self):
        return self.tensors, self.mask

    def __repr__(self):
        return str(self.tensors)


def _max_by_axis(the_list: List[List[int]]) -> List[int]:
    maxes = list(the_list[0])
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def nested_tensor_from_tensor_list(tensor_list: List[Tensor], size_divisibility: int = 1) -> NestedTensor:
    if tensor_list[0].ndim != 3:
        raise ValueError('Only 3D [C, H, W] image tensors are supported')

    max_size = _max_by_axis([list(img.shape) for img in tensor_list])
    if size_divisibility > 1:
        max_size[1] = ((max_size[1] + size_divisibility - 1) // size_divisibility) * size_divisibility
        max_size[2] = ((max_size[2] + size_divisibility - 1) // size_divisibility) * size_divisibility
    batch_shape = [len(tensor_list)] + max_size
    b, c, h, w = batch_shape
    dtype = tensor_list[0].dtype
    device = tensor_list[0].device
    tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
    mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
    for img, pad_img, m in zip(tensor_list, tensor, mask):
        pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
        m[: img.shape[1], : img.shape[2]] = False
    return NestedTensor(tensor, mask)
