"""Más datos generalizan mejor: accuracy de entrenamiento vs prueba."""
import matplotlib.pyplot as plt

from numpy_mlp.evaluate import evaluate

from common import load_mnist, make_model, report_path, subset, train
from plots import finish

SIZES = (100, 1000, 60000)
EPOCHS = (100, 30, 3)


def accuracy(model, x, y, limit=5000):
    return evaluate(model, x[:limit], y[:limit])["accuracy"]


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()

    train_accuracy = []
    test_accuracy = []

    for size, epochs in zip(SIZES, EPOCHS):
        x, y = subset(x_train, y_train, size)
        model = make_model()

        train(model, x, y, epochs=epochs, batch_size=10 if size < 1000 else 32)

        train_accuracy.append(accuracy(model, x, y))
        test_accuracy.append(accuracy(model, x_test, y_test, limit=10000))

        print(
            f"n={size:>6} epochs={epochs:>3} "
            f"train={train_accuracy[-1]:.4f} test={test_accuracy[-1]:.4f}"
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(SIZES, train_accuracy, marker="o", label="Entrenamiento")
    ax.plot(SIZES, test_accuracy, marker="o", label="Prueba")

    ax.set(
        title="Accuracy vs tamaño del conjunto de entrenamiento",
        xlabel="Muestras de entrenamiento",
        ylabel="Accuracy"
    )
    ax.set_xscale("log")
    ax.legend()
    finish(fig, report_path("overfit.png"))


if __name__ == "__main__":
    main()
