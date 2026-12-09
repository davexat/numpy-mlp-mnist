"""Verifica que el dataset y el loader entregan lo que prometen."""
import matplotlib.pyplot as plt
import numpy as np

from common import load_mnist, report_path


def main():
    (x_train, y_train), _ = load_mnist()

    labels = np.argmax(y_train, axis=1)
    counts = np.bincount(labels, minlength=10)

    print(f"Muestras: {len(x_train)}")
    print(f"Forma:    {x_train.shape}")
    print(f"Rango:    [{x_train.min():.2f}, {x_train.max():.2f}]")
    print(f"Clases:   {counts.tolist()}")

    fig = plt.figure(figsize=(12, 6))
    grid = fig.add_gridspec(2, 10, height_ratios=(1, 1.2))

    for digit in range(10):
        index = int(np.flatnonzero(labels == digit)[0])
        ax = fig.add_subplot(grid[0, digit])
        ax.imshow(x_train[index].reshape(28, 28), cmap="gray")
        ax.set_title(str(digit))
        ax.axis("off")

    ax = fig.add_subplot(grid[1, :])
    ax.bar(range(10), counts)
    ax.set(title="Muestras por clase", xlabel="Dígito", ylabel="Cantidad")

    fig.suptitle("MNIST tras pasar por el loader")
    fig.tight_layout()
    fig.savefig(report_path("dataset.png"), dpi=150)
    plt.close(fig)

    print("Figura guardada en reports/dataset.png")


if __name__ == "__main__":
    main()
