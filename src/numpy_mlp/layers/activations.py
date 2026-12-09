from abc import ABC, abstractmethod
import numpy as np

class Activation(ABC):
    kind = None

    def spec(self):
        return {"kind": self.kind}

    @abstractmethod
    def forward(self, z):
        pass

    @abstractmethod
    def derivative(self):
        pass

    @abstractmethod
    def backward(self, dz):
        pass

class ReLU(Activation):
    kind = "relu"

    def forward(self, z):
        self.z = z
        a = np.maximum(0, z)
        return a

    def derivative(self):
        da = np.where(self.z > 0, 1, 0)
        return da

    def backward(self, dy):
        """dz = dy * 1[z > 0]"""
        dz = dy * self.derivative()
        return dz

class Sigmoid(Activation):
    kind = "sigmoid"

    def forward(self, z):
        self.a = 1 / (1 + np.exp(-z))
        return self.a

    def derivative(self):
        da = self.a * (1 - self.a)
        return da

    def backward(self, dy):
        """dz = dy * a(1 - a)"""
        dz = dy * self.derivative()
        return dz

class Softmax(Activation):
    kind = "softmax"

    def forward(self, z):
        # Se cambia np.divide(np.exp(z), np.sum(np.exp(z)))
        # Por una más estable numéricamente para evitar overflow
        z_stable = z - np.max(z)
        self.a = np.divide(np.exp(z_stable), np.sum(np.exp(z_stable)))
        return self.a

    def derivative(self):
        ja = np.diag(self.a) - np.outer(self.a, self.a)
        return ja

    def backward(self, dy):
        """dz = J dy, con J = diag(a) - a a^T (docs/MATH.md, sección 3.2)."""
        ja = self.derivative()
        dz = np.dot(ja, dy)
        return dz
