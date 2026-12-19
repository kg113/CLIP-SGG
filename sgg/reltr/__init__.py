"""Pure-PyTorch RelTR inference package."""

from .classes import CLASSES, REL_CLASSES
from .model import RelTR, build_reltr, download_reltr_weights, load_reltr

__all__ = [
    'CLASSES',
    'REL_CLASSES',
    'RelTR',
    'build_reltr',
    'download_reltr_weights',
    'load_reltr',
]
