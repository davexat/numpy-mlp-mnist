import gzip
import struct
import numpy as np
from pathlib import Path

from numpy_mlp.data.downloader import Downloader

class MNISTLoader:
    BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

    FILES = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz"
    }

    def __init__(self, data_dir="data/mnist"):
        self.data_dir = Path(data_dir)
        self.downloader = Downloader(self.data_dir)

    def download(self):
        for filename in self.FILES.values():
            url = self.BASE_URL + filename
            self.downloader.download(url)

    def load_images(self, filename):
        path = self.data_dir / filename

        with gzip.open(path, "rb") as f:
            header = f.read(16)

            if len(header) != 16:
                raise ValueError(f"Cabecera incompleta: {filename}")

            magic, n_images, rows, cols = struct.unpack(">IIII", header)

            if magic != 2051:
                raise ValueError(f"Archivo de imágenes inválido: {filename}")

            images = np.frombuffer(f.read(), dtype=np.uint8)

            expected_size = n_images * rows * cols

            if images.size != expected_size:
                raise ValueError(f"Datos de imagen inválidos: {filename}")

            images = images.reshape(n_images, rows * cols)

        return images.astype(np.float32) / 255.0

    def load_labels(self, filename, num_classes=10):
        path = self.data_dir / filename

        with gzip.open(path, "rb") as f:
            header = f.read(8)

            if len(header) != 8:
                raise ValueError(f"Cabecera incompleta: {filename}")

            magic, n_labels = struct.unpack(">II", header)

            if magic != 2049:
                raise ValueError(f"Archivo de etiquetas inválido: {filename}")

            labels = np.frombuffer(f.read(), dtype=np.uint8)

            if labels.size != n_labels:
                raise ValueError(f"Datos de etiqueta inválidos: {filename}")

            if np.any(labels >= num_classes):
                raise ValueError("Etiqueta fuera del rango de clases válido")

        return np.eye(num_classes, dtype=np.float32)[labels]

    def load(self):
        # Garantizar que los archivos estén disponibles
        self.download()

        x_train = self.load_images(self.FILES["train_images"])
        y_train = self.load_labels(self.FILES["train_labels"])

        x_test = self.load_images(self.FILES["test_images"])
        y_test = self.load_labels(self.FILES["test_labels"])

        if len(x_train) != len(y_train):
            raise ValueError("Las imágenes de entrenamiento y etiquetas no coinciden")

        if len(x_test) != len(y_test):
            raise ValueError("Las imágenes de prueba y etiquetas no coinciden")

        return (x_train, y_train), (x_test, y_test)

if __name__ == "__main__":
    loader = MNISTLoader()

    (x_train, y_train), (x_test, y_test) = loader.load()

    print("Entrenamiento:", x_train.shape, y_train.shape)
    print("Prueba:", x_test.shape, y_test.shape)
