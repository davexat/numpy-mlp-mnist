import numpy as np
import pytest

from numpy_mlp.metrics.classification import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

Y_TRUE = np.array([0, 1, 2, 2, 0])
Y_PRED = np.array([0, 0, 2, 2, 1])


def test_confusion_matrix_counts_pairs():
    matrix = confusion_matrix(Y_TRUE, Y_PRED, num_classes=3)

    assert matrix.tolist() == [[1, 1, 0], [1, 0, 0], [0, 0, 2]]


def test_accuracy_is_fraction_of_hits():
    assert accuracy_score(Y_TRUE, Y_PRED) == pytest.approx(0.6)


def test_report_matches_hand_computed_values():
    report = classification_report(Y_TRUE, Y_PRED, num_classes=3)

    assert report["accuracy"] == pytest.approx(0.6)

    assert report["classes"][0]["precision"] == pytest.approx(0.5)
    assert report["classes"][0]["recall"] == pytest.approx(0.5)
    assert report["classes"][0]["support"] == 2

    assert report["classes"][2]["precision"] == pytest.approx(1.0)
    assert report["classes"][2]["f1-score"] == pytest.approx(1.0)

    assert report["macro_avg"]["f1-score"] == pytest.approx(0.5)
    assert report["weighted_avg"]["f1-score"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    "y_true, y_pred, num_classes",
    [
        ([0, 1], [0], 2),
        ([-1, 0], [0, 0], 2),
        ([0, 2], [0, 0], 2),
        ([0.5, 1.0], [0, 1], 2),
        ([0, 1], [0, 1], 0),
    ],
)
def test_confusion_matrix_rejects_invalid_input(y_true, y_pred, num_classes):
    with pytest.raises(ValueError):
        confusion_matrix(y_true, y_pred, num_classes)
