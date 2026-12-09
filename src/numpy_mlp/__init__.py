"""API pública de numpy_mlp."""

from numpy_mlp.evaluate import evaluate
from numpy_mlp.layers.activations import ReLU, Sigmoid, Softmax
from numpy_mlp.layers.dense import Dense
from numpy_mlp.losses import CrossEntropy
from numpy_mlp.models import MLP
from numpy_mlp.optimizers import MBGD
from numpy_mlp.trainer import Trainer

__version__ = "0.1.0"

__all__ = [
    "Dense",
    "ReLU",
    "Sigmoid",
    "Softmax",
    "CrossEntropy",
    "MLP",
    "MBGD",
    "Trainer",
    "evaluate",
]
