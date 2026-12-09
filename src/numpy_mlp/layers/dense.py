import numpy as np

class Dense:
    def __init__(self, n_in, n_out):
        self.w = np.random.randn(n_out, n_in) * np.sqrt(2. / n_in)
        self.b = np.zeros(n_out)

        self.dw = None
        self.db = None

        self.dw_acc = None
        self.db_acc = None

    def forward(self, x):
        self.x = x
        z = self.w.dot(x) + self.b
        return z

    def backward(self, dz):
        """dW = dz x^T, db = dz, dx = W^T dz (docs/MATH.md, sección 4)."""
        self.dw = np.outer(dz, self.x)
        self.db = dz
        dy = self.w.T.dot(dz)

        return dy

    def spec(self):
        return {"kind": "dense", "n_in": self.w.shape[1], "n_out": self.w.shape[0]}