import numpy as np

from numpy_mlp import Softmax


def test_softmax_survives_large_logits():
    z = np.array([1000.0, 1001.0, 1002.0])

    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(z) / np.sum(np.exp(z))

    assert not np.all(np.isfinite(naive))

    probabilities = Softmax().forward(z)

    assert np.all(np.isfinite(probabilities))
    assert np.isclose(np.sum(probabilities), 1.0)
    assert np.allclose(probabilities, [0.09003057, 0.24472847, 0.66524096])


def test_softmax_is_shift_invariant():
    z = np.array([0.5, -1.0, 2.0])

    assert np.allclose(Softmax().forward(z), Softmax().forward(z + 10.0))
