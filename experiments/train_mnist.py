import json
from pathlib import Path

from common import load_mnist, make_model, report_path, train

MODEL_PATH = Path("models/mlp_mnist.npz")


def main():
    (x_train, y_train), _ = load_mnist()

    print("Entrenamiento:", x_train.shape, y_train.shape)

    model = make_model()
    history = train(model, x_train, y_train, epochs=8)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    report_path("history.json").write_text(json.dumps(history, indent=2))

    print(f"Modelo guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()
