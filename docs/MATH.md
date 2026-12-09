# Derivación y código

Este documento deriva exactamente lo que ejecuta `src/numpy_mlp`, con las fórmulas y los
fragmentos de código reales al lado. El objetivo es poder leer "fórmula → variable → línea" sin
adivinar nada.

Notación adoptada: la entrada de la red es $y^{(0)}$, las activaciones son $a^{(l)}$, la
predicción es $\hat{y}$ y la etiqueta one-hot es $y$. El superíndice distingue la entrada
($y^{(0)}$) de la etiqueta ($y$); se declara aquí para que no haya ambigüedad. En la literatura
habitual la entrada se llama $x$; la tabla siguiente hace la traducción.

## 1. Notación: documento ↔ código

| Documento | Código | Significado |
|---|---|---|
| $y^{(0)}$ | `x` (parámetro de `MLP.forward` y `Dense.forward`) | entrada, 784 valores |
| $z^{(l)}$ | `z` local en `Dense.forward`, `self.z` en `ReLU` | pre-activación de la capa $l$ |
| $a^{(l)}$ | retorno de `forward`, `self.a` en Softmax/Sigmoid | activación de la capa $l$ |
| $\hat{y} = a^{(L)}$ | `y_pred` | predicción (softmax de 10 clases) |
| $y$ | `y_true` | etiqueta one-hot |
| $W^{(l)}$ | `layer.w`, forma `(n_out, n_in)` | pesos |
| $b^{(l)}$ | `layer.b` | sesgos |
| $\partial L/\partial a^{(l)}$ | `dy` | gradiente entrante a una capa |
| $\delta^{(l)} = \partial L/\partial z^{(l)}$ | `dz` | gradiente local de una capa |
| $\eta$ | `learning_rate` | tasa de aprendizaje |
| $\lvert B \rvert$ | `batch_size` | tamaño del lote |

Convención del código: **`dy` siempre es el gradiente respecto a una activación** y **`dz`
respecto a una pre-activación**. En `Dense.backward` entra `dz` y sale `dy`; en las activaciones
entra `dy` y sale `dz`. Es consistente, aunque el nombre parezca cambiado de sitio.

## 2. Forward

$$
z^{(l)} = W^{(l)}\,a^{(l-1)} + b^{(l)},
\qquad
a^{(l)} = \varphi\big(z^{(l)}\big),
\qquad
a^{(0)} := y^{(0)}
$$

`src/numpy_mlp/layers/dense.py` — el parámetro `x` es $a^{(l-1)}$, que se guarda en `self.x`
porque `backward` lo necesitará:

```python
def forward(self, x):
    self.x = x
    z = self.w.dot(x) + self.b
    return z
```

`src/numpy_mlp/models.py` — el encadenado de capas:

```python
def forward(self, x):
    for layer in self.layers:
        x = layer.forward(x)
    return x
```

## 3. Softmax + entropía cruzada

### 3.1 Forward

$$
\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
\qquad\text{o, equivalente,}\qquad
\hat{y}_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}},\quad m = \max_j z_j
$$

`src/numpy_mlp/layers/activations.py` — la forma estable es la que se ejecuta; restando $m$
los exponentes no desbordan y el resultado es idéntico porque $e^{-m}$ se cancela:

```python
def forward(self, z):
    z_stable = z - np.max(z)
    self.a = np.divide(np.exp(z_stable), np.sum(np.exp(z_stable)))
    return self.a
```

`src/numpy_mlp/losses.py` — pérdida y su derivada respecto a la predicción:

$$
L = -\sum_k y_k \log \hat{y}_k
\quad\Longrightarrow\quad
\frac{\partial L}{\partial \hat{y}_k} = -\frac{y_k}{\hat{y}_k}
$$

```python
def forward(self, y_true, y_pred):
    self.y_true = y_true
    self.y_pred = y_pred
    protection = np.clip(y_pred, 1e-12, 1.0)
    return -np.dot(y_true, np.log(protection))
```

`protection` es el clip que evita `log(0)`; `np.dot` es la suma sobre las 10 clases.

### 3.2 Derivada: camino largo (lo que hace el código)

La jacobiana del softmax:

$$
J_{ij} = \frac{\partial \hat{y}_i}{\partial z_j}
= \hat{y}_i\big(\mathbb{1}_{i=j} - \hat{y}_j\big)
\quad\Longrightarrow\quad
J = \operatorname{diag}(\hat{y}) - \hat{y}\,\hat{y}^\top
$$

Regla de la cadena, $\delta = J\,\partial L/\partial \hat{y}$:

$$
\delta_i = \sum_j \hat{y}_i \big(\mathbb{1}_{i=j} - \hat{y}_j\big)\left(-\frac{y_j}{\hat{y}_j}\right)
= -y_i + \hat{y}_i \sum_j y_j
= \hat{y}_i - y_i
$$

El último paso usa que $y$ es one-hot ($\sum_j y_j = 1$). El código lo hace en dos llamadas:

```python
# losses.py: devuelve -y / ŷ
def backward(self):
    protection = np.clip(self.y_pred, 1e-12, 1.0)
    dloss = -np.divide(self.y_true, protection)
    return dloss

# activations.py: multiplica por J = diag(a) - a a^T
def derivative(self):
    ja = np.diag(self.a) - np.outer(self.a, self.a)
    return ja

def backward(self, dy):
    ja = self.derivative()
    dz = np.dot(ja, dy)
    return dz
```

### 3.3 Derivada: camino corto (la práctica estándar)

Softmax y entropía cruzada juntas colapsan el resultado anterior:

$$
\boxed{\delta = \hat{y} - y}
$$

Evita construir y multiplicar una matriz $k \times k$ por muestra ($O(k^2)$ frente a $O(k)$).
Aquí el camino largo se conserva a propósito: deja ver la regla de la cadena, que es el objetivo
didáctico. Con $k=10$ la diferencia de velocidad es despreciable.

## 4. Capa densa: gradientes

$$
\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)}\,\big(a^{(l-1)}\big)^\top,
\qquad
\frac{\partial L}{\partial b^{(l)}} = \delta^{(l)},
\qquad
\frac{\partial L}{\partial a^{(l-1)}} = \big(W^{(l)}\big)^\top \delta^{(l)}
$$

`src/numpy_mlp/layers/dense.py` — `np.outer(dz, self.x)` es exactamente $\delta\,(a^{(l-1)})^\top$,
`self.db = dz` es el gradiente del sesgo y `self.w.T.dot(dz)` es el que se propaga hacia atrás:

```python
def backward(self, dz):
    self.dw = np.outer(dz, self.x)
    self.db = dz
    dy = self.w.T.dot(dz)

    return dy
```

## 5. Activaciones

| Activación | $\varphi(z)$ | $\varphi'(z)$ |
|---|---|---|
| ReLU | $\max(0, z)$ | $\mathbb{1}[z > 0]$ |
| Sigmoid | $\dfrac{1}{1 + e^{-z}}$ | $a\,(1 - a)$ |

Regla de la cadena: $\delta = \varphi'(z) \odot \dfrac{\partial L}{\partial a^{(l)}}$,
es decir `dz = dy * derivative()`:

```python
# ReLU: derivative()
da = np.where(self.z > 0, 1, 0)

# Sigmoid: derivative()
da = self.a * (1 - self.a)
```

Sigmoid satura: con $|z|$ grande su derivada tiende a 0 y el gradiente se desvanece. ReLU no
satura en la zona positiva, y eso se aprecia en `experiments/compare_activations.py`
(loss 0.294 vs 1.902 tras 6 epochs). El precio de ReLU es que las neuronas con $z < 0$ dejan de
aprender.

## 6. MBGD: de muestras a lote

$$
W \leftarrow W - \frac{\eta}{\lvert B \rvert}\sum_{i \in B} \frac{\partial L_i}{\partial W},
\qquad
b \leftarrow b - \frac{\eta}{\lvert B \rvert}\sum_{i \in B} \frac{\partial L_i}{\partial b}
$$

`src/numpy_mlp/optimizers.py` — los tres verbos que materializan la fórmula:
`dw_acc`/`db_acc` son el sumatorio, `zero_grad` lo pone a cero al empezar el lote y `step`
aplica la división por $\lvert B \rvert$:

```python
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
```

## 7. Un paso de entrenamiento completo

`src/numpy_mlp/trainer.py` orquesta todo. Léelo con la tabla del punto 1 al lado:

```python
for start in range(0, len(samples), batch_size):
    batch = samples[start:start + batch_size]

    self.optimizer.zero_grad(self.model.layers)      # dw_acc = db_acc = 0

    for x, y_true in batch:
        y_pred = self.model.forward(x)               # ŷ
        loss = self.loss_fn.forward(y_true, y_pred)  # L

        dz = self.loss_fn.backward()                 # dL/dŷ = -y / ŷ
        self.model.backward(dz)                      # J -> Dense -> ...

        self.optimizer.accumulate(self.model.layers) # dw_acc += dw
        batch_loss += loss

    self.optimizer.step(self.model.layers, batch_size=len(batch))
    epoch_loss += batch_loss
```

Qué vale cada variable en ese recorrido, para una muestra:

1. `zero_grad`: `dw_acc` y `db_acc` de cada capa `Dense` vuelven a cero.
2. `forward`: `Dense` guarda `self.x = a^{(l-1)}`; `Softmax` guarda `self.a = ŷ`.
3. `loss_fn.backward()`: devuelve `-y / ŷ`.
4. `model.backward(dz)`: recorre las capas al revés. `Softmax.backward` lo multiplica por $J$
   y entrega $\delta = \hat{y} - y$; `Dense.backward` calcula `dw = δ (a^{(l-1)})ᵀ`,
   `db = δ` y `dy = Wᵀδ`, que es la entrada de la capa anterior.
5. `accumulate`: `dw_acc += dw` por muestra, sin dividir todavía.
6. `step` (una vez por lote): divide por `len(batch)` y actualiza `w`, `b`.

El loss que se imprime es $\frac{1}{N}\sum_{i=1}^{N} L_i$ sobre todas las muestras del epoch
(`epoch_loss / len(samples)`), consistente con el promedio del punto 6.

## 8. Verificación numérica

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}
\qquad
\text{error} = \frac{\lVert g_{\text{analítico}} - g_{\text{numérico}} \rVert}
{\lVert g_{\text{analítico}} \rVert + \lVert g_{\text{numérico}} \rVert}
$$

`tests/test_gradient.py` perturba cada peso y cada sesgo de una red 4-5-3 y exige error
$< 10^{-7}$:

```python
def numerical_gradient(loss_fn, model, x, y_true, parameter, index, epsilon=1e-5):
    original = parameter[index]

    parameter[index] = original + epsilon
    loss_plus = loss_fn.forward(y_true, model.forward(x))

    parameter[index] = original - epsilon
    loss_minus = loss_fn.forward(y_true, model.forward(x))

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * epsilon)
```

Medido en este repo: $2.4 \times 10^{-11}$.

## 9. Limitaciones de esta implementación

- **Una muestra por vector**: no hay versión vectorizada por lote. Medido: 14 s por epoch en MNIST,
  suficiente aquí; un framework lo haría en menos de un segundo.
- **Jacobiana completa** en softmax: correcta pero $O(k^2)$ por muestra.
- **Sin shuffle entre epochs**: el SGD recorre el dataset en orden fijo.
- **$y$ debe ser one-hot**: `CrossEntropy` no acepta índices de clase.
- **Sin regularización**: ni weight decay, ni dropout, ni early stopping.
