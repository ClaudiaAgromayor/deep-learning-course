# 2. Neural networks

A neural network is a function with adjustable weights, built from simple pieces stacked in layers. This topic goes from one neuron to the loss and its gradients.

**Code:** [neuron_and_layers.py](neuron_and_layers.py) · [manual_network.py](manual_network.py) · [losses_and_backprop.py](losses_and_backprop.py)

## A bit of history

The biological neuron (Cajal and Golgi, Nobel Prize 1906) inspired the artificial one.

![Good years and AI winters from 1943 to today](images/timeline.svg)

| Year | Milestone |
|---|---|
| 1943 | McCulloch and Pitts: the artificial neuron |
| 1957 | Rosenblatt: the perceptron |
| 1969 | Minsky and Papert: a perceptron cannot solve XOR (first AI winter) |
| 1986 | Rumelhart, Hinton and Williams: backpropagation trains hidden layers |
| 1998 | LeCun: CNN (LeNet) for digits |
| 2012 | AlexNet wins ImageNet on GPUs |
| 2014 | GANs (Goodfellow) and seq2seq with attention (Bahdanau) |
| 2017 | Vaswani et al.: the Transformer |
| 2022 | ChatGPT |

## Tasks and data

Every network maps an input `X` to an output `Y`. The task (classification, regression, sequence modelling, generation or control) decides the last layer and the loss.

The usual workflow is: load, preprocess, split, batch (DataLoader), pick loss and optimizer, train, save, measure and deploy.

Preprocessing means describing the data, handling missing values, encoding categories, scaling numbers and splitting into train, validation and test.

```python
X = pd.get_dummies(df.drop(columns="churn"), drop_first=True)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=0)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=0)
scaler = StandardScaler().fit(X_tr)          # fit on train only
X_tr, X_va, X_te = (scaler.transform(a) for a in (X_tr, X_va, X_te))
```

> **Common mistake.** Fitting the scaler on the whole dataset leaks test information into training.

Train learns the weights, validation picks the settings and test reports once at the end. If you tune on the validation set, it does influence the model, which is why a separate test set exists.

**Scaling.** A feature measured in thousands produces much larger gradients than one between 0 and 1, so training slows or oscillates. Standardise to mean 0 and standard deviation 1.

**Encoding.** One-hot makes one 0/1 column per category and invents no order. Label encoding (0, 1, 2) implies an order, so use it only for ordered categories or for the class label.

### Missing values

Count them with `df.isna().sum()`. Drop rows or columns only when very little is missing; otherwise impute with the mean, median, mode or a constant that means something.

```python
imp = SimpleImputer(strategy="mean").fit(X_train)   # train rows only
X_train, X_test = imp.transform(X_train), imp.transform(X_test)
```

## The neuron

A neuron multiplies each input by a weight, adds them and adds a bias: $z = w_1x_1 + w_2x_2 + b$.

![A neuron: inputs times weights, plus a bias](images/neuron.svg)

Training only changes the weights and the bias. Without the bias, the output would be forced to 0 when all inputs are 0.

A house price is a neuron you already know: each input times what it is worth, plus a base price: $80 \text{ m}^2 \times 2.5 + 3 \text{ rooms} \times 10 + 50 = 280$ thousand euros.

The biological parallel is: dendrites are inputs, synapses are weights, the cell body is the sum and the axon is the output.

## The layer

A layer is many neurons reading the same input. `nn.Linear(in, out)` maps `(B, in)` to `(B, out)`, with a weight of shape `(out, in)` and a bias of shape `(out,)`.

![A layer: many neurons read the same two inputs](images/layer.svg)

$$\text{params} = \text{in} \times \text{out} + \text{out}$$

PyTorch computes `x @ W.T + b` for the whole batch at once. The batch size never appears in the parameter count.

```python
layer = nn.Linear(2, 64)
layer.weight.shape, layer.bias.shape   # (64, 2), (64,)
layer(X_batch).shape                   # (32, 2) → (32, 64)
```

## Activation functions

Stacked linear layers collapse into a single linear layer. A non-linear activation between them lets the decision boundary bend.

![Without an activation the boundary is a straight line; with ReLU it bends](images/why-activation.svg)

![Common activation functions](images/activations.svg)

| Function | PyTorch | Range | Notes |
|---|---|---|---|
| Identity | | (−∞, ∞) | regression output |
| Binary step | `torch.heaviside` | {0, 1} | zero slope, can't be trained with backprop |
| Sigmoid $1/(1+e^{-x})$ | `nn.Sigmoid()` | (0, 1) | not zero-centred, saturates |
| Tanh | `nn.Tanh()` | (−1, 1) | zero-centred, still saturates |
| ReLU $\max(0,x)$ | `nn.ReLU()` | [0, ∞) | default for hidden layers; a neuron can die |
| Leaky ReLU | `nn.LeakyReLU()` | (−∞, ∞) | small fixed slope (0.01) for x < 0 |
| PReLU | `nn.PReLU()` | (−∞, ∞) | learns that slope (starts at 0.25) |
| ELU | `nn.ELU()` | (−1, ∞) | smooth negative side |
| GELU | `nn.GELU()` | ≈ (−0.17, ∞) | smooth ReLU, used in Transformers |
| SiLU | `nn.SiLU()` | ≈ (−0.28, ∞) | $x \cdot \sigma(x)$ |
| Softplus | `nn.Softplus()` | (0, ∞) | $\ln(1+e^x)$ |
| Softmax | `torch.softmax(z, dim=1)` | (0, 1), sums to 1 | output layer only |

Backpropagation multiplies one activation slope per layer, so small slopes make gradients vanish:

| Activation | Derivative | Effect over many layers |
|---|---|---|
| Sigmoid | $\sigma(z)(1-\sigma(z))$, at most 0.25 | 5 layers give at most $0.25^5 \approx 0.001$ |
| Tanh | $1-\tanh^2 z$, at most 1 | better, but 0.00018 at z = 5 |
| ReLU | 1 if z > 0, else 0 | no shrinking; dead units get 0 |
| Leaky / PReLU | 1 if z > 0, else α | the negative side keeps a gradient |

Without ReLU, two layers compute $W_2(W_1x+b_1)+b_2$, which is one matrix and one bias. With ReLU, each hidden unit adds one corner.

A simple tax rule is exactly one ReLU: $\text{tax} = 0.2 \cdot \max(0,\ \text{income} - 12000)$, so 30,000 pays 3,600 and 10,000 pays nothing.

### The output layer

The last layer depends only on the task. In PyTorch the model returns raw scores (**logits**), because the loss applies sigmoid or softmax itself.

| Task | Output neurons | Activation in the maths | Loss | Targets |
|---|---|---|---|---|
| Binary | 1 | sigmoid | `BCEWithLogitsLoss` | float `(B, 1)` |
| Multi-class | C | softmax | `CrossEntropyLoss` | long `(B,)` |
| Multi-label | L | sigmoid per output | `BCEWithLogitsLoss` | float `(B, L)` |
| Regression | T | identity | `MSELoss` / `L1Loss` | float, same shape |

For multi-label, predict each label with `torch.sigmoid(logits) > 0.5`. Softmax would be wrong, because it forces the probabilities to sum to 1.

> **Common mistake.** Adding `nn.Softmax` before `CrossEntropyLoss`, or `nn.Sigmoid` before `BCEWithLogitsLoss`, squashes twice. It runs, but learns badly.

## Why one neuron is not enough: XOR

One neuron splits the plane with one line, $w \cdot x + b = 0$. XOR (output 1 when exactly one input is 1) can't be separated by any line.

![XOR cannot be split by one line, but two lines do it](images/xor.svg)

A **perceptron** connects inputs straight to one output. A **feed-forward** network adds a hidden layer, and a **deep** one stacks several.

```python
s = X[:, 0] + X[:, 1]
y = torch.relu(s) - 2 * torch.relu(s - 1)   # tensor([0., 1., 1., 0.])
```

Remove the ReLUs and it becomes $2 - s$, a single straight line. More layers alone don't help; layers plus a non-linearity do.

## Forward pass and `nn.Module`

The forward pass chains layers and activations from input to logits. `argmax` picks the class, and gives the same answer before or after softmax.

![Shapes through the forward pass of a 2-64-2 network](images/forward-pass.svg)

```python
class Model(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()               # required before creating layers
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))   # logits
```

`__init__` creates the layers and `forward` says how data flows. Call `model(x)`, never `model.forward(x)`. The loss, `backward()` and the optimizer step are not part of the forward pass.

`Model(2, 64, 2)` has 192 + 130 = 322 parameters.

### Skip connections

`nn.Sequential` only builds a straight chain. For skips, several inputs or branches, write your own `forward`.

![A plain chain of layers and the same chain with a skip connection](images/skip-connection.svg)

A residual connection computes $y = F(x) + x$, so both tensors need the same shape. It adds no parameters and lets the gradient pass straight back, which is how ResNet trains very deep networks.

```python
def forward(self, x):                  # (B, 10)
    h1 = self.relu(self.fc1(x))        # (B, 20)
    h2 = self.relu(self.fc2(h1))       # (B, 20)
    return self.fc3(h2 + h1)           # (B, 1)
```

Adding with `+` keeps the width; `torch.cat([h1, h2], dim=1)` doubles it.

> **Common mistake.** Adding `h1` after the output layer gives `(B, 1) + (B, 20)`. PyTorch broadcasts it to `(B, 20)` without an error.

### Python class details that bite

- A class variable is shared by all instances. Assigning it through one instance creates a new instance variable only there.
- If `__init__` stores `self.value` and a method reads `self.valor`, you get `AttributeError`.

## Loss functions

The loss turns the outputs and the true answers into one number. Lower is better.

**MSE** by hand: targets `[3, 5]` and predictions `[2, 7]` give $(1^2+2^2)/2 = 2.5$.

**Cross-entropy** is $-\ln p$ of the true class. Logits `[2, 1, 0]` give probabilities `[0.665, 0.245, 0.090]`, so the loss is 0.408 if the true class is 0 and 2.408 if it is 2.

| p(true class) | 0.9 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|
| $-\ln p$ | 0.105 | 0.693 | 2.303 | 4.605 |

A confident wrong answer costs the most. `nn.BCELoss` expects probabilities, while the `WithLogits` version is numerically stable.

### Choosing a loss

| Loss | Formula | Use |
|---|---|---|
| MSE | $\frac1n\sum (y-\hat y)^2$ | regression; big errors cost much more |
| MAE | $\frac1n\sum \lvert y-\hat y\rvert$ | regression, robust to outliers |
| Huber | quadratic near 0, linear far away | regression with outliers |
| Log-cosh | $\sum \log\cosh(\hat y - y)$ | smooth, similar to MAE |
| Quantile (pinball) | asymmetric penalty | predicting a percentile (write it yourself) |
| Binary cross-entropy | $-\overline{y\log\hat y + (1-y)\log(1-\hat y)}$ | two classes, multi-label |
| Categorical cross-entropy | $-\log \hat y_{\text{true}}$ | several exclusive classes |
| Focal | $-\alpha(1-p)^\gamma \log p$ | strong class imbalance (`torchvision.ops`) |
| Hinge | $\max(0, 1 - y\hat y)$, $y=\pm1$ | SVM-style margins |
| KL divergence | $\sum P \log(P/Q)$ | comparing distributions |
| Contrastive | pulls similar pairs together | ranking, similarity |
| Triplet | anchor closer to positive than negative | embeddings |
| TD | $(r + \gamma \max Q(s',a') - Q(s,a))^2$ | learning a value function |
| Policy gradient | $-\sum \log\pi(a\mid s)\,R$ | learning a policy |

Loss is not accuracy. With 99 % of samples in one class, always predicting it gives 99 % accuracy and detects nothing, so report precision, recall or F1.

## Gradients and backpropagation

The gradient is the vector of partial derivatives of the loss, one per weight. It points where the loss grows fastest, so training steps the other way: $w \leftarrow w - \text{lr}\,\partial L/\partial w$.

Backpropagation gets all those derivatives at once with the chain rule, from the loss back to the first layer.

![Forward computes the values, backward passes the gradient back](images/backprop.svg)

```python
w = torch.tensor(3.0, requires_grad=True)
loss = (torch.relu(w * 2.0) - 4.0) ** 2   # 4.0
loss.backward()
w.grad                                    # tensor(8.)
```

Each `.grad` has the same shape as its parameter. The house-price neuron shows the pattern: every weight's gradient is the error signal times its own input.

On a graph, an **add** node copies the incoming gradient to both inputs. A **multiply** node gives each input the gradient times the other factor.

| Function | Forward | Backward |
|---|---|---|
| $(x+y)z$ with −3, 5, −2 | q = 2, f = −4 | ∂f/∂z = 2, ∂f/∂x = ∂f/∂y = −2 |
| $(wx-1)^2$ with w = 3, x = 2 | u = 5, f = 25 | ∂f/∂w = 20, ∂f/∂x = 30 |

---

Previous: [1. Foundations](../01-foundations/README.md) · Next: [3. Training](../03-training/README.md)
