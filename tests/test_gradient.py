import numpy as np

from numpy_mlp import CrossEntropy, Dense, MLP, ReLU, Softmax


def numerical_gradient(loss_fn, model, x, y_true, parameter, index, epsilon=1e-5):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = loss_fn.forward(y_true, model.forward(x))

    parameter[index] = original - epsilon
    loss_minus = loss_fn.forward(y_true, model.forward(x))

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)


def relative_error(analytical, numerical):
    return np.linalg.norm(analytical - numerical) / max(
        np.linalg.norm(analytical) + np.linalg.norm(numerical),
        1e-12
    )


def test_backpropagation_matches_numerical_gradients():
    np.random.seed(42)

    model = MLP([Dense(4, 5), ReLU(), Dense(5, 3), Softmax()])
    loss_fn = CrossEntropy()

    x = np.random.randn(4)
    y_true = np.array([0.0, 1.0, 0.0])

    loss_fn.forward(y_true, model.forward(x))
    model.backward(loss_fn.backward())

    for layer in model.layers:
        if not isinstance(layer, Dense):
            continue

        for parameter, analytical in ((layer.w, layer.dw), (layer.b, layer.db)):
            numerical = np.zeros_like(parameter)

            for index in np.ndindex(parameter.shape):
                numerical[index] = numerical_gradient(
                    loss_fn, model, x, y_true, parameter, index
                )

            assert relative_error(analytical, numerical) < 1e-7
