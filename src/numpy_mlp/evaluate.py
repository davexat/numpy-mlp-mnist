import numpy as np

from numpy_mlp.metrics.classification import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def predict(model, x):
    return np.array([model.forward(sample) for sample in x])


def evaluate(model, x, y_true, num_classes=None):
    """Evalúa el modelo y devuelve métricas listas para imprimir o graficar."""
    probabilities = predict(model, x)

    labels_true = np.argmax(y_true, axis=1) if np.ndim(y_true) > 1 else np.asarray(y_true)
    labels_pred = np.argmax(probabilities, axis=1)

    if num_classes is None:
        num_classes = probabilities.shape[1]

    return {
        "accuracy": accuracy_score(labels_true, labels_pred),
        "report": classification_report(labels_true, labels_pred, num_classes),
        "matrix": confusion_matrix(labels_true, labels_pred, num_classes),
        "y_true": labels_true,
        "y_pred": labels_pred,
        "probabilities": probabilities
    }
