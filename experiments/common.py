"""Utilidades compartidas por los experimentos."""
from pathlib import Path

import numpy as np

from numpy_mlp.data.mnist import MNISTLoader
from numpy_mlp.layers.activations import ReLU, Softmax
from numpy_mlp.layers.dense import Dense
from numpy_mlp.losses import CrossEntropy
from numpy_mlp.models import MLP
from numpy_mlp.optimizers import MBGD
from numpy_mlp.trainer import Trainer

SEED = 42
REPORTS_DIR = Path("reports")


def load_mnist():
    np.random.seed(SEED)
    return MNISTLoader().load()


def subset(x, y, n, seed=SEED):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x), size=min(n, len(x)), replace=False)

    return x[indices], y[indices]


def make_model(hidden=(128, 64), activation=ReLU):
    sizes = [784, *hidden, 10]
    layers = []

    for n_in, n_out in zip(sizes, sizes[1:]):
        layers.append(Dense(n_in, n_out))
        layers.append(Softmax() if n_out == sizes[-1] else activation())

    return MLP(layers)


def train(model, x, y, epochs=5, batch_size=32, learning_rate=0.01):
    trainer = Trainer(model, CrossEntropy(), MBGD(learning_rate))

    return trainer.train(list(zip(x, y)), epochs=epochs, batch_size=batch_size)


def report_path(name):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    return REPORTS_DIR / name
