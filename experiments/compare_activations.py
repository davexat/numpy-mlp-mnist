"""ReLU vs Sigmoid: la saturación de Sigmoid frena el aprendizaje."""
import matplotlib.pyplot as plt

from numpy_mlp.layers.activations import ReLU, Sigmoid

from common import load_mnist, make_model, report_path, subset, train
from plots import finish


def main():
    (x_train, y_train), _ = load_mnist()
    x, y = subset(x_train, y_train, 10000)

    histories = {}

    for name, activation in (("ReLU", ReLU), ("Sigmoid", Sigmoid)):
        model = make_model(activation=activation)
        histories[name] = train(model, x, y, epochs=6)
        print(f"{name:<8} loss final: {histories[name][-1]['loss']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, history in histories.items():
        ax.plot(
            [entry["epoch"] for entry in history],
            [entry["loss"] for entry in history],
            marker="o",
            label=name
        )

    ax.set(
        title="ReLU vs Sigmoid (10 000 muestras, 6 epochs)",
        xlabel="Epoch",
        ylabel="Loss de entrenamiento"
    )
    ax.legend()
    finish(fig, report_path("activations.png"))


if __name__ == "__main__":
    main()
