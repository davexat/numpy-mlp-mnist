"""Sensibilidad al learning rate con el mismo modelo y los mismos datos."""
import matplotlib.pyplot as plt

from common import load_mnist, make_model, report_path, subset, train
from plots import finish

LEARNING_RATES = (0.001, 0.01, 0.1)


def main():
    (x_train, y_train), _ = load_mnist()
    x, y = subset(x_train, y_train, 10000)

    histories = {}

    for learning_rate in LEARNING_RATES:
        model = make_model()
        histories[learning_rate] = train(model, x, y, epochs=5, learning_rate=learning_rate)
        print(f"lr={learning_rate:<6} loss final: {histories[learning_rate][-1]['loss']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))

    for learning_rate, history in histories.items():
        ax.plot(
            [entry["epoch"] for entry in history],
            [entry["loss"] for entry in history],
            marker="o",
            label=f"lr={learning_rate}"
        )

    ax.set(
        title="MBGD: sensibilidad al learning rate (10 000 muestras, 5 epochs)",
        xlabel="Epoch",
        ylabel="Loss de entrenamiento"
    )
    ax.legend()
    finish(fig, report_path("learning_rate.png"))


if __name__ == "__main__":
    main()
