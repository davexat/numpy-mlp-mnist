import json
from pathlib import Path

from numpy_mlp.evaluate import evaluate
from numpy_mlp.metrics.classification import print_classification_report
from numpy_mlp.models import MLP

from common import load_mnist, report_path
from plots import (
    plot_confusion_matrix,
    plot_misclassified,
    plot_prediction_confidence
)

MODEL_PATH = Path("models/mlp_mnist.npz")


def main():
    (_, _), (x_test, y_test) = load_mnist()

    model = MLP.load(MODEL_PATH)
    results = evaluate(model, x_test, y_test)

    print(f"Accuracy: {results['accuracy']:.4f}")
    print("\nClassification Report:")
    print_classification_report(results["report"])

    report_path("metrics.json").write_text(
        json.dumps(
            {"accuracy": results["accuracy"], "report": results["report"]},
            indent=2,
            default=float
        )
    )

    plot_confusion_matrix(
        results["matrix"],
        save_path=report_path("confusion_matrix.png")
    )

    plot_misclassified(
        x_test,
        results["y_true"],
        results["y_pred"],
        max_samples=25,
        save_path=report_path("misclassified.png")
    )

    plot_prediction_confidence(
        results["probabilities"],
        results["y_true"],
        results["y_pred"],
        save_path=report_path("confidence.png")
    )

    print("\nFiguras guardadas en reports/")


if __name__ == "__main__":
    main()
