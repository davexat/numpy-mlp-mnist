"""Muestra por qué Softmax resta el máximo antes de exponenciar."""
import numpy as np

from numpy_mlp.layers.activations import Softmax

Z = np.array([1000.0, 1001.0, 1002.0])


def naive_softmax(z):
    exponentials = np.exp(z)

    return exponentials / np.sum(exponentials)


def main():
    with np.errstate(over="ignore", invalid="ignore"):
        naive = naive_softmax(Z)

    stable = Softmax().forward(Z)
    expected = np.array([0.09003057, 0.24472847, 0.66524096])

    print(f"z       = {Z}")
    print(f"naive   = {naive}")
    print(f"estable = {stable}")

    assert not np.all(np.isfinite(naive)), "el naive deberia desbordar"
    assert np.allclose(stable, expected), "la version estable deberia ser correcta"

    print("OK: la version estable evita el overflow")


if __name__ == "__main__":
    main()
