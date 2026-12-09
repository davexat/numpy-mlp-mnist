from numpy_mlp.optimizers import Optimizer
from numpy_mlp.losses import Loss
from numpy_mlp.models import Model

class Trainer:
    def __init__(self, model: Model, loss_fn: Loss, optimizer: Optimizer):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def train(self, samples, epochs=1, batch_size=32):
        history = []

        for epoch in range(epochs):
            epoch_loss = 0

            for start in range(0, len(samples), batch_size):
                batch = samples[start:start + batch_size]

                self.optimizer.zero_grad(self.model.layers)

                batch_loss = 0

                for x, y_true in batch:
                    # Forward
                    y_pred = self.model.forward(x)
                    loss = self.loss_fn.forward(y_true, y_pred)

                    # Backward
                    dz = self.loss_fn.backward()
                    self.model.backward(dz)

                    # Acumulación
                    self.optimizer.accumulate(self.model.layers)
                    batch_loss += loss

                # Actualización
                self.optimizer.step(self.model.layers, batch_size=len(batch))
                epoch_loss += batch_loss

            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss / len(samples):.6f}")

            history.append({
                "epoch": epoch + 1,
                "loss": float(epoch_loss / len(samples))
            })

        return history