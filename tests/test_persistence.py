import numpy as np
import pytest

from numpy_mlp import Dense, MLP, ReLU, Softmax


def make_model():
    np.random.seed(0)

    return MLP([Dense(4, 8), ReLU(), Dense(8, 3), Softmax()])


def test_save_and_load_roundtrip_keeps_predictions(tmp_path):
    model = make_model()
    model.save(tmp_path / "model.npz")

    loaded = MLP.load(tmp_path / "model.npz")

    x = np.random.default_rng(1).normal(size=4)

    assert np.allclose(model.forward(x), loaded.forward(x))


def test_load_rebuilds_architecture(tmp_path):
    model = make_model()
    model.save(tmp_path / "model")

    loaded = MLP.load(tmp_path / "model")

    assert [type(layer).__name__ for layer in loaded.layers] == [
        "Dense", "ReLU", "Dense", "Softmax"
    ]
    assert isinstance(loaded.layers[-1], Softmax)
    assert loaded.layers[0].w.shape == (8, 4)


def test_load_rejects_unknown_layer(tmp_path):
    path = tmp_path / "broken.npz"
    np.savez(path, arch=np.array('[{"kind": "conv"}]'))

    with pytest.raises(ValueError):
        MLP.load(path)
