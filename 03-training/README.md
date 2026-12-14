# 3. Training

The training loop turns gradients into learning. This is the skeleton every later model reuses.

**Code:** [training_loop.py](training_loop.py) · [optimizers.py](optimizers.py)

## One iteration

One iteration processes one batch with five calls.

```python
optimizer.zero_grad()              # reset: PyTorch accumulates gradients
y_pred = model(X_batch)            # predict
loss = criterion(y_pred, y_batch)  # measure: prediction first, target second
loss.backward()                    # gradients
optimizer.step()                   # learn
```

`backward()` changes nothing in the model; only `step()` moves the weights.

> **Common mistake.** Forgetting `zero_grad()`, calling `step()` before `backward()`, or swapping the arguments of the loss.

## Optimizers and learning rate

The optimizer moves each weight a small step against its gradient: $w \leftarrow w - \text{lr} \cdot \partial L/\partial w$. The learning rate sets the step size.

One step by hand with $\hat y = wx+b$, $x=2$, $y=1$, $w=0.2$, $b=0.1$, lr = 0.1:

| Stage | Numbers |
|---|---|
| Forward | ŷ = 0.5, L = 0.25 |
| Backward | ∂L/∂ŷ = −1, ∂L/∂w = −2, ∂L/∂b = −1 |
| Step | w = 0.4, b = 0.2 |
| Check | new ŷ = 1.0, loss 0 |

![SGD, momentum and Adam walking down the same valley](images/optimizers.svg)

| Optimizer | Update | When | Code |
|---|---|---|---|
| SGD | $w \leftarrow w - \eta g$ | simple, controlled; computer vision, research | `optim.SGD(p, lr=0.01)` |
| Momentum | $v \leftarrow \mu v + g$; $w \leftarrow w - \eta v$ | SGD is slow or oscillates | `optim.SGD(p, lr=0.01, momentum=0.9)` |
| Nesterov | momentum with the gradient at the look-ahead point | better anticipation | `..., momentum=0.9, nesterov=True` |
| Adagrad | $G \leftarrow G + g^2$; $w \leftarrow w - \eta g/(\sqrt G + \epsilon)$ | sparse features; its step only shrinks | `optim.Adagrad(p, lr=0.01)` |
| Adadelta | Adagrad with a decaying average, no global lr | avoid the shrinking step | `optim.Adadelta(p, rho=0.9)` |
| RMSprop | $E \leftarrow \rho E + (1-\rho)g^2$; $w \leftarrow w - \eta g/(\sqrt E + \epsilon)$ | changing gradients, RNNs | `optim.RMSprop(p, lr=0.001)` |
| Adam | $w \leftarrow w - \eta \hat m/(\sqrt{\hat v} + \epsilon)$ | general default (momentum + RMSprop) | `optim.Adam(p, lr=0.001)` |
| AdamW | Adam with weight decay applied to $w$ directly | Transformers, modern models | `optim.AdamW(p, lr=0.001, weight_decay=0.01)` |

All of them use the same gradients; they only differ in how they turn a gradient into a step. The stored `lr` never changes unless you use a scheduler.

With lr = 0.1 and a gradient that is always 2:

| Optimizer | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| SGD | 0.200 | 0.200 | 0.200 |
| Momentum 0.9 | 0.200 | 0.380 | 0.542 |
| Adagrad | 0.100 | 0.071 | 0.058 |
| RMSprop | 1.000 | 0.709 | 0.580 |
| Adam | 0.100 | 0.100 | 0.100 |

Adam's step is about `lr` whatever the gradient size. That is why a good lr is around 0.01–0.1 for SGD and 0.001 for Adam.

> **Common mistake.** A higher learning rate does not guarantee faster convergence.

## Batches and epochs

`TensorDataset(X, y)` pairs each row with its label. `DataLoader` serves them in batches and, with `shuffle=True`, in a new order every epoch.

![The DataLoader shuffles the samples and serves them in batches](images/dataloader.svg)

All tensors in a `TensorDataset` need the same number of samples. For torch datasets such as torchvision images, split with `random_split`.

| Term | Meaning |
|---|---|
| Batch | the samples used for one update |
| Iteration | one batch: forward, loss, backward, step |
| Epoch | one full pass over the training set |

Batches per epoch are $\lceil N / B \rceil$. With `drop_last=True` the short last batch is skipped.

For 12,000 samples, batch size 200 and 10 epochs: 60 iterations per epoch and 600 steps in total.

| Variant | Batch size | Behaviour |
|---|---|---|
| Full batch | all N samples (60,000 for MNIST, not the 784 pixels) | smooth, one update per epoch |
| Stochastic (SGD) | 1 | noisy, many updates |
| Mini-batch | 16–256 | the usual compromise |

A large batch uses more memory and updates less often. The noise of small batches often helps generalisation, so bigger is not always better.

Shuffle only the training loader. Validation and test don't need it, and a fixed order makes runs repeatable.

## CPU and GPU

The model and every batch must be on the same device.

```python
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)                       # once: modules move in place
for X_batch, y_batch in train_loader:
    X_batch = X_batch.to(device)       # tensors return a new copy: reassign
    y_batch = y_batch.to(device)
```

`torch.cuda.device_count()`, `torch.cuda.get_device_name(0)` and `nvidia-smi` tell you what hardware you have.

## Train mode and eval mode

Dropout and BatchNorm behave differently when learning and when measuring. `model.train()` and `model.eval()` switch between both.

| Layer | `train()` | `eval()` |
|---|---|---|
| Dropout | zeroes random values, scales the rest by $1/(1-p)$ | does nothing |
| BatchNorm | uses the batch mean and variance, updates running averages | uses the running averages |
| Linear, Conv, ReLU, LSTM, LayerNorm | same in both | |

In train mode, a sample's BatchNorm output depends on the rest of its batch, and a batch of one raises an error.

`model.eval()` is not `torch.no_grad()`. The first changes how layers compute, the second stops building the gradient graph. Evaluation needs both, and neither freezes weights (`requires_grad = False` does that).

## The full loop

![One training step: zero_grad, forward, loss, backward, step](images/training-loop.svg)

```python
for epoch in range(epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_val, y_val in val_loader:
            val_loss += criterion(model(X_val), y_val).item()   # .item(): a float
    val_loss /= len(val_loader)
```

Validation chooses the epoch and the hyperparameters. The test set is used once, at the end.

For accuracy, count `(logits.argmax(dim=1) == y).sum().item()` and divide by `len(loader.dataset)`. Losses are averaged over batches, accuracy over samples.

### The first loss

With random weights the first loss is near $\ln 2 \approx 0.69$, the loss of a 50/50 guess between two classes.

## Reading the learning rate from the curve

![Loss curves for learning rates that are too small, good and too large](images/lr-curves.svg)

| Curve | Diagnosis |
|---|---|
| falls fast to a low value | good |
| slow, almost straight line | too low (or too few epochs) |
| drops fast, then stays high and jumpy | too high |
| goes above its starting value | far too high: diverging |

A training loss that goes up points to the learning rate or a bug, not to overfitting.

## Overfitting and regularisation

Overfitting is memorising: the training loss keeps falling while the validation loss rises.

![Validation loss starts to rise while training loss keeps falling](images/overfitting.svg)

| Case | Curves | What to change |
|---|---|---|
| Underfitting | both high and close | bigger model, more epochs, less regularisation |
| Overfitting | training falls, validation rises or the gap grows | more data, augmentation, dropout, weight decay, early stopping |
| Good fit | both low and close | keep it, confirm once on test |
| Unstable | both oscillate | lower the lr or enlarge the batch |

Other options are changing the architecture or the batch size.

```python
self.drop = nn.Dropout(p=0.5)                    # in __init__
x = self.drop(self.relu(self.fc1(x)))            # in forward
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
```

Each dropout layer draws a new mask on every forward pass, as the data goes through it. It removes nothing permanently and has no parameters.

![Dropout switches neurons off only in training mode](images/dropout.svg)

**L2** (weight decay) pulls each weight in proportion to its size. **L1** pulls by a fixed amount and can reach exactly 0.

---

Previous: [2. Neural networks](../02-neural-networks/README.md) · Next: [4. Convolutional networks](../04-cnn/README.md)
