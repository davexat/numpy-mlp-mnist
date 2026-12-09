import numpy as np
import matplotlib.pyplot as plt


def finish(fig, save_path):
    fig.tight_layout()

    if save_path is None:
        plt.show()
    else:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)


def plot_confusion_matrix(matrix, class_names=None, save_path=None):
    """Visualiza una matriz de confusión."""
    matrix = np.asarray(matrix)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("La matriz debe ser cuadrada.")

    num_classes = matrix.shape[0]

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    if len(class_names) != num_classes:
        raise ValueError("class_names debe tener un nombre por clase.")

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax, label="Cantidad")

    ax.set(
        title="Matriz de confusión",
        xlabel="Clase predicha",
        ylabel="Clase real",
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2

    for i in range(num_classes):
        for j in range(num_classes):
            value = matrix[i, j]
            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black"
            )

    finish(fig, save_path)


def plot_misclassified(x, y_true, y_pred, max_samples=25, save_path=None):
    """Muestra imágenes clasificadas incorrectamente."""
    x = np.asarray(x)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(x) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Los conjuntos deben tener la misma cantidad de muestras.")

    if max_samples <= 0:
        raise ValueError("max_samples debe ser positivo.")

    if x.ndim != 2 or x.shape[1] != 784:
        raise ValueError("x debe tener forma (n_samples, 784).")

    incorrect_indices = np.flatnonzero(y_true != y_pred)
    selected_indices = incorrect_indices[:max_samples]

    if len(selected_indices) == 0:
        print("No se encontraron predicciones incorrectas.")
        return

    cols = min(5, len(selected_indices))
    rows = int(np.ceil(len(selected_indices) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.8))
    axes = np.asarray(axes).reshape(-1)

    for ax, index in zip(axes, selected_indices):
        image = x[index].reshape(28, 28)

        ax.imshow(image, cmap="gray")
        ax.set_title(
            f"Real: {y_true[index]} | Pred: {y_pred[index]}",
            color="red"
        )
        ax.axis("off")

    for ax in axes[len(selected_indices):]:
        ax.axis("off")

    fig.suptitle("Imágenes clasificadas incorrectamente")
    finish(fig, save_path)


def plot_prediction_confidence(probabilities, y_true, y_pred, save_path=None):
    """Compara la confianza de predicciones correctas e incorrectas."""
    probabilities = np.asarray(probabilities)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if probabilities.ndim != 2:
        raise ValueError("probabilities debe tener forma (n_samples, n_classes).")

    if len(probabilities) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Los conjuntos deben tener la misma cantidad de muestras.")

    if len(y_true) == 0:
        raise ValueError("Los conjuntos no pueden estar vacíos.")

    if np.any(y_pred < 0) or np.any(y_pred >= probabilities.shape[1]):
        raise ValueError("Hay etiquetas predichas fuera del rango de clases.")

    confidence = probabilities[np.arange(len(y_pred)), y_pred]

    correct = y_true == y_pred
    incorrect = ~correct

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        confidence[correct],
        bins=20,
        alpha=0.7,
        label="Correctas"
    )

    ax.hist(
        confidence[incorrect],
        bins=20,
        alpha=0.7,
        label="Incorrectas"
    )

    ax.set(
        title="Confianza de las predicciones",
        xlabel="Probabilidad asignada a la clase predicha",
        ylabel="Cantidad de muestras"
    )

    ax.legend()
    finish(fig, save_path)
