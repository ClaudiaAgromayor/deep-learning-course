# 6. Optimization

How to train well: how big each step should be, how it changes during training, when to stop, and how to keep weights and gradients under control.

**Code:** [training_toolbox.py](training_toolbox.py) · [schedules_and_search.py](schedules_and_search.py)

## Learning rate

Every step is $w \leftarrow w - \text{lr}\cdot\nabla L$. The weights and biases are **parameters** (learned); the learning rate, batch size and layer sizes are **hyperparameters** (you choose them on the validation set).

![Gradient descent with a learning rate that is too small, good and too large](images/learning-rate.svg)

The learning rate usually matters most. Too large and the loss oscillates or diverges; too small and training crawls.

## Normalisation

Each update changes the earlier layers, so the values a layer receives keep drifting. Normalising them to mean 0 and std 1, then scaling with learnable γ and β, allows a larger learning rate.

![BatchNorm normalises each column, LayerNorm normalises each row](images/batchnorm-layernorm.svg)

| | BatchNorm | LayerNorm |
|---|---|---|
| Normalises | each feature over the batch | each sample over its features |
| Batch size | noisy with tiny batches, fails with 1 in `train()` | irrelevant |
| `train()` vs `eval()` | batch statistics / running statistics | identical |
| Used in | MLPs and CNNs | RNNs and Transformers |
| Code | `nn.BatchNorm1d(64)`, `nn.BatchNorm2d(C)` | `nn.LayerNorm(64)` |

The usual order is Linear or Conv → BatchNorm → ReLU → Dropout, never after the output layer. Since BatchNorm subtracts the mean, the previous layer's bias can be dropped (`bias=False`). The running mean and variance are buffers, not parameters.

Still scale the inputs once, fitting the scaler on the training set only.

## Learning-rate schedules

Big steps help at the start and small steps help at the end.

![Three learning rate schedules: steps, cosine and reduce on plateau](images/schedulers.svg)

| Scheduler | Call once per epoch | Follows |
|---|---|---|
| `StepLR(opt, step_size=10, gamma=0.1)` | `scheduler.step()` | a fixed timetable: $\text{lr}_0\,\gamma^{\lfloor \text{epoch}/\text{step}\rfloor}$ |
| `CosineAnnealingLR(opt, T_max=50)` | `scheduler.step()` | a cosine down to 0 |
| `ReduceLROnPlateau(opt, factor=0.5, patience=5)` | `scheduler.step(val_loss)` | the validation loss |

`ReduceLROnPlateau` cuts after `patience + 1` epochs without improvement. Schedules help Adam too, because its steps stay close to `lr` even when gradients are small. Transformers add a warm-up first.

Warm-up followed by cosine, stepped once per batch:

```python
warm, total = 100, 1000                           # steps (batches), not epochs
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warm if s < warm
                    else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
# every batch: backward -> clip_grad_norm_ -> optimizer.step() -> scheduler.step()
```

> **Common mistake.** `StepLR.step(val_loss)` reads the loss as an epoch number and silently never decays.

## Early stopping

Train loss keeps falling, but validation loss eventually rises. Stop when it hasn't improved by `min_delta` for `patience` epochs, and restore the best weights.

![Stop after some epochs without improvement and go back to the best weights](images/early-stopping.svg)

```python
# at the end of every epoch, inside the training loop
if val_loss < best_loss - min_delta:
    best_loss, wait = val_loss, 0
    best_state = copy.deepcopy(model.state_dict())
else:
    wait += 1
    if wait >= patience:
        break
# after the loop
model.load_state_dict(best_state)
```

> **Common mistake.** Saving `model.state_dict()` without `deepcopy`: it points to the live weights, so your "best" keeps changing.

## Weight decay, L1 and Elastic Net

Small weights give smoother models. Weight decay (L2) pulls each weight towards 0 at every step: $w \leftarrow w - \text{lr}\,(\partial L/\partial w + \lambda w)$.

| Penalty | Effect | How |
|---|---|---|
| L2 (ridge) | shrinks every weight | `weight_decay=...` in the optimizer |
| L1 (lasso) | many weights become exactly 0 | add `λ` × the sum of absolute weights to the loss |
| Elastic Net | both | add both terms to the loss |

With Adam use `AdamW`, which applies the decay outside the adaptive step. Too large a λ underfits.

## Gradient clipping

In deep and recurrent networks gradients multiply and can explode. Clip after `backward()` and before `step()`.

![Clipping by norm keeps the direction of the gradient, clipping by value does not](images/gradient-clipping.svg)

| | By norm | By value |
|---|---|---|
| Call | `clip_grad_norm_(params, max_norm=1.0)` | `clip_grad_value_(params, clip_value=1.0)` |
| Gradient `[3, 4]` | `[0.6, 0.8]` | `[1, 1]` |
| Direction | kept | can change |

Clipping doesn't fix vanishing gradients. That needs skip connections or an LSTM.

## Mixed precision

Many operations can run in 16-bit floats, using half the memory and running faster on GPU, while the weights stay in 32 bits.

```python
scaler = torch.amp.GradScaler("cuda")
with torch.autocast("cuda", dtype=torch.float16):
    loss = criterion(model(X), y)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                                   # only if you clip
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

FP16 turns tiny gradients such as `1e-8` into 0, so the scaler multiplies the loss first and divides before the step. BF16 has the range of FP32 and needs no scaler.

## Hyperparameter search

Choose on validation, test once.

| Method | Idea | Trade-off |
|---|---|---|
| Grid | every combination | simple, cost multiplies |
| Random | random combinations | more distinct values for the same budget |
| Bayesian (Optuna, TPE) | past trials guide the next one | fewer trials, more complex |
| Hyperband | many short runs, only the best continue | cheap, can drop slow starters |

Random search helps because a few hyperparameters, often the learning rate, matter much more than the rest.

An Optuna sketch with Hyperband pruning (Optuna is not in `requirements.txt`):

```python
def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    bs = trial.suggest_categorical("batch_size", [32, 64, 128])
    for epoch in range(10):
        acc = train_and_validate(lr, bs)          # on VALIDATION
        trial.report(acc, epoch)
        if trial.should_prune():                  # stop weak trials early
            raise optuna.TrialPruned()
    return acc

study = optuna.create_study(direction="maximize", pruner=optuna.pruners.HyperbandPruner())
study.optimize(objective, n_trials=10)
```

## Which tool for which problem

| Symptom | Tool |
|---|---|
| Validation loss rises while train loss falls | early stopping, weight decay, dropout, augmentation |
| Both losses high | bigger model, more epochs, less regularisation |
| Loss jumps or becomes `nan` | clipping, smaller learning rate |
| Slow or unstable start | normalisation |
| Want fast progress and a fine finish | scheduler |
| Out of GPU memory | mixed precision |

## Where each one goes

| Tool | Where | How often |
|---|---|---|
| Input scaling | data preparation | once |
| BatchNorm, Dropout | `forward()` | every forward pass |
| Learning rate, weight decay | optimizer | every step |
| Clipping | between `backward()` and `step()` | every batch |
| Scheduler, early stopping | after validation | every epoch |

Most combine well. Two need care: the scheduler's patience must be smaller than early stopping's, and clipping goes after `unscale_`.

| Architecture | Normalisation | Dropout | Also |
|---|---|---|---|
| MLP | `BatchNorm1d` | after hidden layers | weight decay, scheduler |
| CNN | `BatchNorm2d`, `bias=False` | before the classifier | augmentation |
| LSTM | `LayerNorm` on the output, if any | between layers | clipping |
| Transformer | `LayerNorm` in each Add & Norm | attention and FFN | AdamW, warm-up + cosine |

---

Previous: [5. Transfer learning](../05-transfer-learning/README.md) · Next: [7. Recurrent networks](../07-rnn/README.md)
