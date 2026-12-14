# 7. Recurrent networks: RNN, LSTM, GRU

For sequences: words, sensor readings, daily passengers. A recurrent network reads one step at a time and carries a hidden state, a summary of what it has seen, using the same weights at every step.

**Code:** [cells_from_scratch.py](cells_from_scratch.py) · [forecasting.py](forecasting.py) · [next_word.py](next_word.py)

## Why sequences need memory

A dense layer only accepts a fixed number of inputs and remembers nothing. A recurrent cell handles any length, because its weight shapes don't depend on the number of steps.

| | Dense network | RNN |
|---|---|---|
| Input | independent samples | sequences |
| Memory | none | hidden state |
| Weights shared across | samples | time steps |
| Training | backpropagation | backpropagation through time |

It's used for text, speech, time series, sensors, anomaly detection and recommendation. Transformers have replaced RNNs in many language tasks.

## The hidden state

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b), \qquad y = W_y h_t$$

![The same cell used three times, passing its memory forward](images/unrolled.svg)

At step 3 the input is 0 but the state is still 0.61: that's the memory. The matrices are `W_x (H × F)`, `W_h (H × H)` and `W_y (O × H)`.

```python
h = torch.zeros(B, H)
states = []
for t in range(T):
    h = torch.tanh(input_to_hidden(x[:, t, :]) + hidden_to_hidden(h))   # (B, H)
    states.append(h)
out = torch.stack(states, dim=1)                                        # (B, T, H)
```

## Backpropagation through time

Training unrolls the network and sends the gradient back through every step, multiplying by one factor each time. Below 1 it vanishes, above 1 it explodes.

![The gradient shrinks or grows by one factor at every step back](images/bptt.svg)

$0.5^{20} \approx 10^{-6}$ while $1.5^{20} \approx 3325$. So in a trained forecaster the last days of the window usually move the prediction far more than the first ones.

Each factor contains `tanh′`, which is at most 1 and almost 0 when the unit saturates. `sigmoid′` is at most 0.25, so sigmoid is used for gates, not for the state.

| Problem | Remedy |
|---|---|
| Exploding gradients | gradient clipping |
| Vanishing gradients, short memory | gated cells (LSTM, GRU) |
| Slow: step `t` needs step `t − 1` | attention ([unit 8](../08-transformers/README.md)) |
| Very long sequences | shorter windows |

## LSTM

The LSTM adds a cell state `c` that is only multiplied and added to, so the gradient can flow back almost intact. Three sigmoid gates decide what to keep, write and show.

![An LSTM cell: a memory line with a forget, an input and an output gate](images/lstm-cell.svg)

| Step | Equation |
|---|---|
| Forget | $f_t = \sigma(W_f[h_{t-1}, x_t] + b_f)$ |
| Input | $i_t = \sigma(W_i[h_{t-1}, x_t] + b_i)$ |
| Candidate | $\tilde c_t = \tanh(W_c[h_{t-1}, x_t] + b_c)$ |
| Cell | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$ |
| Output | $o_t = \sigma(W_o[h_{t-1}, x_t] + b_o)$ |
| Hidden | $h_t = o_t \odot \tanh(c_t)$ |

With $c_{t-1} = [2, -1]$, $f = [1, 0]$, $i = [0.5, 1]$, $\tilde c = [0.4, 0.8]$ and $o = [1, 0.5]$ you get $c_t = [2.2, 0.8]$ and $h_t = [0.976, 0.332]$.

## GRU

A lighter version: two gates and no separate cell state.

| Step | Equation (PyTorch form) |
|---|---|
| Reset | $r_t = \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr})$ |
| Update | $z_t = \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz})$ |
| Candidate | $n_t = \tanh(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn}))$ |
| Hidden | $h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$ |

In PyTorch a high `z` keeps the old state. Some texts define it the other way round.

## RNN, GRU or LSTM

One block has `H(F + H + 2)` parameters. An RNN uses one, a GRU three, an LSTM four.

| | RNN | GRU | LSTM |
|---|---|---|---|
| Parameters (F=1, H=32) | 1,120 | 3,360 | 4,480 |
| States | h | h | h, c |
| Long-term memory | limited | good | strong |
| Use it for | short, simple sequences | a balance of cost and accuracy | long dependencies |

Neither sequence length nor batch size changes the count. Which works best is decided on the validation set.

## Shapes in PyTorch

```python
nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=False, dropout=0.0, bidirectional=False)
output, h_n = rnn(x)              # nn.RNN, nn.GRU
output, (h_n, c_n) = lstm(x)      # nn.LSTM
```

| Tensor | `batch_first=True` | Default |
|---|---|---|
| `x` | `(B, T, F)` | `(T, B, F)` |
| `output` (top layer, every step) | `(B, T, D·H)` | `(T, B, D·H)` |
| `h_n`, `c_n` (last step, every layer) | `(D·L, B, H)` | `(D·L, B, H)` |

`F` is features per step, `H` the hidden size, `L` the number of layers and `D` is 2 if bidirectional. `dropout` only acts between stacked layers.

![Two bidirectional layers: the output and the final states](images/stacked-bidirectional.svg)

| `nn.LSTM(1, 32)` variant | Parameters | Use |
|---|---|---|
| one direction, one layer | 4,480 | forecasting |
| bidirectional | 8,960 | the whole sequence is known: sentiment, NER |
| two layers | 12,928 | more abstract patterns |

> **Common mistake.** Forgetting `batch_first=True` raises nothing: `(B, T, F)` is silently read as `(T, B, F)`. Also, `out[-1]` is then the last sample, not the last step: use `out[:, -1, :]`.

`nn.LSTMCell` and `nn.GRUCell` do a single step with states `(B, H)`, so you write the `for t` loop yourself. To swap the layer type with one argument, pick the class from a dictionary, and clip the gradients when training:

```python
rnn_class = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[model_type]
self.rnn = rnn_class(input_size, hidden_size, num_layers=num_layers, batch_first=True)
...
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # before step()
optimizer.step()
```

## Which steps the head reads

![One-to-many, many-to-one and many-to-many](images/task-types.svg)

| Type | Example | Code |
|---|---|---|
| Many-to-one | sentiment, next-day forecast | `head(out[:, -1, :])` → `(B, O)` |
| Many-to-many aligned | tag every word | `head(out)` → `(B, T, O)` |
| One-to-many | image captioning, music | feed each output back in |
| Many-to-many with delay | translation | encoder's final state starts a decoder |

One-to-many turns the input into the first state, then reads its own previous output:

```python
class OneToMany(nn.Module):                       # one input -> a sequence out
    def __init__(self, input_size, hidden_size, output_size, steps):
        super().__init__()
        self.steps = steps
        self.init_h = nn.Linear(input_size, hidden_size)     # input -> first memory h0
        self.gru = nn.GRU(output_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x):                         # (B, F)
        h = self.init_h(x).unsqueeze(0)           # (1, B, H)
        y = torch.zeros(x.size(0), 1, self.head.out_features)
        outs = []
        for t in range(self.steps):
            out, h = self.gru(y, h)
            y = self.head(out)                    # fed back at the next step
            outs.append(y)
        return torch.cat(outs, dim=1)             # (B, steps, O)
```

In the encoder-decoder, the whole input must fit in one state, the bottleneck that attention removes. During training the decoder reads the true previous target (teacher forcing).

For tagging, `CrossEntropyLoss` wants classes on axis 1: `logits.permute(0, 2, 1)`. In padded batches the last step may be padding, so take each sequence's true last step.

| Task | Head | Loss | Target |
|---|---|---|---|
| Regression | `Linear(H, 1)` | `MSELoss` or `L1Loss` | float `(B, 1)` |
| Classes | `Linear(H, C)` logits | `CrossEntropyLoss` | long `(B,)` |
| Yes / no | `Linear(H, 1)` | `BCEWithLogitsLoss` | float `(B, 1)` |

> **Common mistake.** A `(B,)` target with a `(B, 1)` prediction only warns, and compares every prediction with every target.

## Time series

Cut the series into windows: 28 days in, the next day out. `N` values give `N − L − k + 1` pairs for window `L` and horizon `k`.

![Each window of past values is used to predict the next one](images/windows.svg)

Split by time, never at random, and compute the scaling statistics on the training part only. Undo the scaling before reporting errors.

[forecasting.py](forecasting.py) trains the three cells and compares them with a naive baseline that repeats the value from a week before:

![Real values and forecasts on the test period](images/forecast.png)

![Training and validation loss](images/forecast-loss.png)

| Model | Test MAE | Test RMSE |
|---|---|---|
| same day last week | 941 | 1,220 |
| RNN | 609 | 801 |
| LSTM | 606 | 790 |
| GRU | 556 | 728 |

The data is a synthetic daily series with weekly and yearly patterns. Pass `--csv` to use your own.

## Text

Words become vectors first. `nn.Embedding(V, d)` is a lookup table with one learned row per word, so `(B, T)` ids become `(B, T, d)`.

| Representation | Problem |
|---|---|
| Word id | invents an order between words |
| One-hot | huge, and every pair is equally far apart |
| Embedding | short and dense; similar words end up close |

```python
class NextWord(nn.Module):
    def __init__(self, V, d, H):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.lstm = nn.LSTM(d, H, batch_first=True)
        self.fc = nn.Linear(H, V)

    def forward(self, ids):                       # (B, T) long
        out, _ = self.lstm(self.emb(ids))         # (B, T, H)
        return self.fc(out[:, -1, :])             # (B, V) logits
```

`padding_idx=0` keeps the padding row at zero, and pretrained vectors (Word2Vec, GloVe) load with `nn.Embedding.from_pretrained`. Perplexity is $e^{\text{loss}}$: roughly how many words the model hesitates between.

`from_pretrained(vectors, freeze=True)` keeps the vectors fixed; `freeze=False` fine-tunes them.

> **Common mistake.** Ids must be `long`, and an id ≥ V raises `index out of range`: add an `<unk>` token.

---

Previous: [6. Optimization](../06-optimization/README.md) · Next: [8. Transformers](../08-transformers/README.md)
