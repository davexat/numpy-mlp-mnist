from abc import ABC, abstractmethod
import numpy as np
from numpy_mlp.layers.dense import Dense

class Optimizer(ABC):
    @abstractmethod
    def zero_grad(self, layers):
        pass

    @abstractmethod
    def accumulate(self, layers):
        pass

    @abstractmethod
    def step(self, layers, batch_size=1):
        pass

class MBGD(Optimizer):
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
    
    def zero_grad(self, layers):
        for layer in layers:
            if isinstance(layer, Dense):
                layer.dw_acc = np.zeros_like(layer.w)
                layer.db_acc = np.zeros_like(layer.b)

    def accumulate(self, layers):
        for layer in layers:
            if isinstance(layer, Dense):
                layer.dw_acc += layer.dw
                layer.db_acc += layer.db

    def step(self, layers, batch_size=1):
        for layer in layers:
            if isinstance(layer, Dense):
                layer.w -= self.learning_rate * layer.dw_acc / batch_size
                layer.b -= self.learning_rate * layer.db_acc / batch_size