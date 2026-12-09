import numpy as np


def _validate_inputs(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Las etiquetas deben ser vectores 1D.")

    if len(y_true) == 0:
        raise ValueError("Los vectores no pueden estar vacíos.")

    if len(y_true) != len(y_pred):
        raise ValueError("Los vectores deben tener la misma longitud.")

    if (
        not np.issubdtype(y_true.dtype, np.integer)
        or not np.issubdtype(y_pred.dtype, np.integer)
    ):
        raise ValueError("Las etiquetas deben ser enteros.")

    return y_true, y_pred


def confusion_matrix(y_true, y_pred, num_classes):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    if not isinstance(num_classes, (int, np.integer)) or isinstance(num_classes, (bool, np.bool_)):
        raise ValueError("num_classes debe ser un entero.")

    if num_classes <= 0:
        raise ValueError("num_classes debe ser positivo.")

    if (
        np.any(y_true < 0) or np.any(y_true >= num_classes)
        or np.any(y_pred < 0) or np.any(y_pred >= num_classes)
    ):
        raise ValueError("Las etiquetas deben estar entre 0 y num_classes - 1.")

    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)

    return matrix


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean(y_true == y_pred)


def classification_report(y_true, y_pred, num_classes):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    matrix = confusion_matrix(y_true, y_pred, num_classes)

    support = np.sum(matrix, axis=1)
    true_positive = np.diag(matrix)

    predicted_positive = np.sum(matrix, axis=0)
    actual_positive = support

    precision = np.divide(
        true_positive,
        predicted_positive,
        out=np.zeros(num_classes, dtype=float),
        where=predicted_positive != 0
    )

    recall = np.divide(
        true_positive,
        actual_positive,
        out=np.zeros(num_classes, dtype=float),
        where=actual_positive != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=float),
        where=(precision + recall) != 0
    )

    total = np.sum(support)
    accuracy = np.sum(true_positive) / total

    weighted = lambda scores: np.sum(scores * support) / total

    report = {
        "classes": {},
        "accuracy": accuracy,
        "macro_avg": {
            "precision": np.mean(precision),
            "recall": np.mean(recall),
            "f1-score": np.mean(f1)
        },
        "weighted_avg": {
            "precision": weighted(precision),
            "recall": weighted(recall),
            "f1-score": weighted(f1)
        }
    }

    for cls in range(num_classes):
        report["classes"][cls] = {
            "precision": precision[cls],
            "recall": recall[cls],
            "f1-score": f1[cls],
            "support": int(support[cls])
        }

    return report


def print_classification_report(report):
    print(
        f"{'Class':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}"
    )

    print("-" * 60)

    for cls, metrics in report["classes"].items():
        print(
            f"{cls:<12}"
            f"{metrics['precision']:>12.4f}"
            f"{metrics['recall']:>12.4f}"
            f"{metrics['f1-score']:>12.4f}"
            f"{metrics['support']:>12}"
        )

    print("-" * 60)

    for name in ("macro_avg", "weighted_avg"):
        metrics = report[name]

        print(
            f"{name:<12}"
            f"{metrics['precision']:>12.4f}"
            f"{metrics['recall']:>12.4f}"
            f"{metrics['f1-score']:>12.4f}"
            f"{'':>12}"
        )

    print(f"\nAccuracy: {report['accuracy']:.4f}")


if __name__ == "__main__":
    y_true = np.array([0, 1, 2, 2, 0])
    y_pred = np.array([0, 0, 2, 2, 1])

    num_classes = 3

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, num_classes))

    print("\nAccuracy:", accuracy_score(y_true, y_pred))

    report = classification_report(y_true, y_pred, num_classes)

    print("\nClassification Report:")
    print_classification_report(report)
