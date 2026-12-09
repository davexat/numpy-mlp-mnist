import numpy as np

from numpy_mlp import (
    CrossEntropy,
    Dense,
    MBGD,
    MLP,
    ReLU,
    Softmax,
    Trainer,
    evaluate,
)


def make_blobs(n_per_class=100, seed=0):
    rng = np.random.default_rng(seed)

    first = rng.normal(loc=(0.0, 0.0), scale=0.5, size=(n_per_class, 2))
    second = rng.normal(loc=(2.0, 2.0), scale=0.5, size=(n_per_class, 2))

    x = np.vstack([first, second])
    labels = np.array([0] * n_per_class + [1] * n_per_class)

    return x, np.eye(2)[labels]


def test_mlp_learns_two_separable_blobs():
    np.random.seed(42)

    x, y = make_blobs()

    model = MLP([Dense(2, 8), ReLU(), Dense(8, 2), Softmax()])
    trainer = Trainer(model, CrossEntropy(), MBGD(learning_rate=0.1))
    trainer.train(list(zip(x, y)), epochs=50, batch_size=8)

    results = evaluate(model, x, y)

    assert results["accuracy"] > 0.95
