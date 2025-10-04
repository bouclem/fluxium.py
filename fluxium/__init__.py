"""
FluxiumPy - A PyTorch-like ML framework with TensorFlow-style tooling
"""

__version__ = "0.1.0"

from fluxium.tensor import Tensor
from fluxium import nn
from fluxium import optim
from fluxium import data

__all__ = ['Tensor', 'nn', 'optim', 'data']
