import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from numpy_mlp.layers.activations import ReLU, Sigmoid, Softmax
from numpy_mlp.layers.dense import Dense

LAYER_TYPES = {
    "dense": Dense,
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "softmax": Softmax,
}


def build_layer(spec):
    spec = dict(spec)
    kind = spec.pop("kind", None)

    try:
        layer_type = LAYER_TYPES[kind]
    except KeyError:
        raise ValueError(f"Tipo de capa desconocido: {kind!r}") from None

    return layer_type(**spec)


class Model(ABC):
    def __init__(self):
        self.layers = []

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def backward(self, dz):
        pass


class MLP(Model):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dz):
        for layer in reversed(self.layers):
            dz = layer.backward(dz)
        return dz

    def save(self, path):
        """Guarda arquitectura y parámetros en un único .npz."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {"arch": np.array(json.dumps([layer.spec() for layer in self.layers]))}

        for index, layer in enumerate(self.layers):
            if isinstance(layer, Dense):
                arrays[f"w{index}"] = layer.w
                arrays[f"b{index}"] = layer.b

        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        path = Path(path)

        if not path.exists():
            path = path.with_name(path.name + ".npz")

        with np.load(path) as data:
            specs = json.loads(str(data["arch"]))
            model = cls([build_layer(spec) for spec in specs])

            for index, layer in enumerate(model.layers):
                if isinstance(layer, Dense):
                    layer.w = data[f"w{index}"]
                    layer.b = data[f"b{index}"]

        return model
