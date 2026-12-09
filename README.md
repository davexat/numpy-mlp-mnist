# numpy-mlp

[![tests](https://github.com/davexat/numpy-mlp-mnist/actions/workflows/tests.yml/badge.svg)](https://github.com/davexat/numpy-mlp-mnist/actions/workflows/tests.yml)

MLP implementada **desde cero con numpy puro**, sin frameworks, para clasificar los dígitos de
MNIST. Forward, backpropagation, softmax + entropía cruzada y descenso de gradiente por
mini-lotes, con métricas, persistencia de pesos y figuras propias.

Arquitectura 784-128-64-10 entrenada 8 epochs sobre las 60 000 muestras (seed 42):
**95,92 % de accuracy** y **F1 ponderado 0,9592** en test.

## Resultados

| Métrica | Valor |
|---|---|
| Accuracy (test, 10 000) | 95,92 % |
| F1 ponderado | 0,9592 |
| F1 macro | 0,9588 |
| Mejor clase | 1 (F1 0,983) |
| Peor clase | 9 (F1 0,937) |
| Loss de entrenamiento | 0,575 (epoch 1) → 0,129 (epoch 8) |
| Error del gradiente analítico vs numérico | 2,4 × 10⁻¹¹ |

![Matriz de confusión](docs/figures/confusion_matrix.png)
![Dígitos mal clasificados](docs/figures/misclassified.png)

## Instalación

```bash
pip install -e ".[dev]"
```

El dataset MNIST (11,6 MB) se descarga automáticamente en `data/` la primera vez que se ejecuta
cualquier script.

## Uso

```bash
python experiments/train_mnist.py      # entrena 8 epochs y guarda models/mlp_mnist.npz
python experiments/evaluate_mnist.py   # reporte, matriz de confusión y figuras en reports/
pytest                                 # 15 tests, ~1 s
```

```python
from numpy_mlp import MLP, Dense, ReLU, Softmax

model = MLP([Dense(784, 128), ReLU(), Dense(128, 64), ReLU(), Dense(64, 10), Softmax()])
model.save("models/mlp.npz")
model = MLP.load("models/mlp.npz")
```

## Matemática

La derivación completa está en [`docs/MATH.md`](docs/MATH.md), con cada fórmula junto al código
que la implementa. Con $y^{(0)}$ la entrada, $a^{(l)}$ las activaciones, $\hat{y} = a^{(L)}$ la
predicción, $y$ la etiqueta y $\delta = \partial L/\partial z$:

$$
\delta = \hat{y} - y, \qquad
\frac{\partial L}{\partial W} = \delta\,\big(a^{(l-1)}\big)^\top, \qquad
W \leftarrow W - \frac{\eta}{\lvert B \rvert}\sum_{i \in B} \nabla W_i
$$

## Experimentos

Cada script aísla una tesis y guarda su figura en `reports/`.

| Script | Qué demuestra | Números medidos |
|---|---|---|
| `inspect_data.py` | El loader entrega lo que promete | 60 000 × 784 en [0, 1], clases entre 5 421 y 6 742 |
| `compare_activations.py` | Sigmoid satura y aprende más lento que ReLU | loss final 0,294 (ReLU) vs 1,902 (Sigmoid), 10 000 muestras, 6 epochs |
| `learning_rate.py` | Demasiado lr no converge mejor | loss 1,425 (lr 0,001) · 0,334 (0,01) · 0,102 (0,1) |
| `softmax_stability.py` | Restar el máximo evita el overflow | con $z=[1000,1001,1002]$ el naive da `[nan nan nan]`; el estable `[0,090 0,245 0,665]` |
| `train_overfit.py` | Más datos generalizan mejor | 100 muestras → 1,000 train / 0,750 test; 1 000 → 0,943 / 0,873; 60 000 → 0,940 / 0,941 |

![Activaciones](docs/figures/activations.png)
![Learning rate](docs/figures/learning_rate.png)
![Overfit](docs/figures/overfit.png)

## Estructura

```
src/numpy_mlp/   librería: capas, pérdidas, optimizador, trainer, modelo, evaluación, datos
experiments/     scripts reproducibles, uno por tesis
tests/           pytest: gradientes, softmax, métricas, aprendizaje, persistencia
docs/            derivación matemática y figuras
```

## Límites

- **Una muestra por vector**: el bucle de entrenamiento no está vectorizado por lote. Medido:
  ~14 s por epoch en MNIST.
- **Jacobiana completa** en softmax: correcta, pero $O(k^2)$ por muestra.
- **Sin regularización**: ni weight decay, ni dropout, ni early stopping.
- **Etiquetas one-hot**: `CrossEntropy` no acepta índices de clase.

## Licencia

MIT.
