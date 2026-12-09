import numpy as np
from abc import ABC, abstractmethod

class Loss(ABC):
    @abstractmethod
    def forward(self, y_true, y_pred):
        pass

    @abstractmethod
    def backward(self):
        pass

class CrossEntropy(Loss):
    def forward(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        protection = np.clip(y_pred, 1e-12, 1.0)
        return -np.dot(y_true, np.log(protection))

    def backward(self):
        """dL/dy_pred = -y_true / y_pred (con clip); combinado con softmax da y_pred - y_true."""
        protection = np.clip(self.y_pred, 1e-12, 1.0)
        dloss = -np.divide(self.y_true, protection)
        return dloss
