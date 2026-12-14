# 8. Attention and Transformers

An RNN reads word by word, so it is slow and early words fade. Attention looks at every word at once and takes a weighted average of them. The Transformer is built from that idea.

**Code:** [attention.py](attention.py) · [tagger.py](tagger.py) · [language_model.py](language_model.py) · [bpe.py](bpe.py)

## From RNNs to attention

![An RNN passes information word by word; attention connects every pair at once](images/rnn-steps.svg)

A sequence-to-sequence model also squeezes the whole input into one vector. With attention, each output step reads all encoder states with its own weights α.

![One summary vector against attention over all the encoder states](images/seq2seq-attention.svg)

### Bahdanau attention

A small network scores the decoder state against each encoder state, $e = v^\top\tanh(Ws + Ua)$. Softmax turns the scores into α and the context is $c_t = \sum \alpha\, a$.

## Query, key, value

The **query** is what a token looks for, the **key** is what each token offers and the **value** is what it passes on. Softmax over query·key gives the shares used to mix the values.

![A query is compared with the keys and the values are mixed by those shares](images/query-key-value.svg)

For “it” with query `[1]` and keys `2, 0, −1` for *cat, sat, mat*, the shares are `0.84, 0.11, 0.04`.

Q, K and V come from three learned matrices applied to the same token vectors: $Q = XW_Q$, $K = XW_K$, $V = XW_V$.

### Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Without $\sqrt{d_k}$ the scores grow with the dimension, the softmax becomes almost one-hot and its gradient vanishes. Scores `[4, 2, 0]` with `d_k = 4` become `[2, 1, 0]` and give `[0.67, 0.24, 0.09]` instead of `[0.87, 0.12, 0.02]`.

```python
scores = Q @ K.transpose(-2, -1) / math.sqrt(K.shape[-1])   # (T, T)
A = torch.softmax(scores, dim=-1)                           # each row sums to 1
Z = A @ V
```

## Self-attention

Q, K and V come from the same sentence, so every word gathers context from the others in one step.

| | CNN | RNN | Self-attention |
|---|---|---|---|
| Sees | a local window | everything, step by step | every pair directly |
| Sequential steps | — | T | 1 |
| Cost per layer | | | O(T²) scores, parallel |

### Masks

A blocked score is set to −∞ **before** the softmax, so its weight is 0.

![The causal mask hides the future and the padding mask hides empty positions](images/masks.svg)

| Mask | Hides | Where |
|---|---|---|
| Padding | pad tokens | every attention |
| Causal | future tokens | decoder self-attention only |

> **Common mistake.** Filling with 0 instead of −∞ (since `e⁰ = 1`), or masking after the softmax.

| Where | Code | Meaning |
|---|---|---|
| by hand | `torch.tril(torch.ones(T, T))`, then `scores.masked_fill(mask == 0, -1e9)` | 1 = may look |
| `nn.MultiheadAttention`, bool | `torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)` | True = blocked |
| float | `nn.Transformer.generate_square_subsequent_mask(T)` | 0 keeps, −inf blocks |
| padding | `key_padding_mask = ids == PAD_ID` | True = padded key |

## Multi-head attention

Several heads run in parallel, each with its own projections in `d_model / h` dimensions. Their outputs are concatenated and mixed by $W_O$.

![Several attention heads run in parallel and are mixed at the end](images/multi-head.svg)

The score matrix of each head is still `T × T`. There are `4d² + 4d` parameters whatever the number of heads, and `d_model` must be divisible by `h`.

## Positional encoding

Attention ignores order: “dog bites man” and “man bites dog” look the same. A position vector is added to each embedding.

![Without positions both sentences look like the same set of words](images/positions.svg)

Sinusoidal codes are fixed, $PE_{(p,2i)} = \sin(p / 10000^{2i/d})$ and $PE_{(p,2i+1)} = \cos(\cdot)$, and work for any length. Learned positions (`nn.Embedding(max_len, d)`) stop at `max_len`. Recent LLMs use rotary embeddings (RoPE).

## Encoder and decoder blocks

Attention moves information between positions; the feed-forward network (`d → d_ff → d`) processes each position on its own. Each is wrapped in a residual connection and LayerNorm, so the shape stays `(B, T, d)`.

```python
x = norm1(x + attention(x))     # post-norm (original paper)
x = norm2(x + ffn(x))
# pre-norm, common today: x = x + attention(norm1(x))
```

![An encoder block and a decoder block with cross-attention](images/encoder-decoder.svg)

The decoder adds a causal mask and a second attention, **cross-attention**: queries come from the decoder, keys and values from the encoder output.

| | Self-attention | Cross-attention |
|---|---|---|
| K, V from | the same sequence | the encoder output |
| Weights | `T × T` | `T_tgt × T_src` |
| Causal mask | decoder only | never |

A decoder block, using the `MultiHead` class of [attention.py](attention.py):

```python
class DecoderBlock(nn.Module):
    def __init__(self, d, heads, d_ff):
        super().__init__()
        self.self_attn, self.cross_attn = MultiHead(d, heads), MultiHead(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))

    def forward(self, x, memory, causal):
        h = self.n1(x)
        x = x + self.self_attn(h, causal)[0]                  # 1. look back only
        x = x + self.cross_attn(self.n2(x), memory=memory)[0] # 2. K, V from the encoder
        return x + self.ffn(self.n3(x))                       # 3. feed-forward
```

PyTorch also ships the whole model as `nn.Transformer`. Shapes through both sides, with `D` split into `H` heads of size `Dh`:

| Step | Encoder | Decoder |
|---|---|---|
| input ids | `(B, T_src)` | `(B, T_tgt)`, shifted right |
| embedding + positions | `(B, T_src, D)` | `(B, T_tgt, D)` |
| self-attention scores | `(B, H, T_src, T_src)` | `(B, H, T_tgt, T_tgt)` |
| cross-attention scores | none | `(B, H, T_tgt, T_src)` |
| block output | `(B, T_src, D)` | `(B, T_tgt, D)` |
| head | tagger: `(B, T, C)` | `(B, T_tgt, V)` |

## Training and generation

The target is the input shifted by one, so all positions train in parallel. Generation is sequential: start at `<sos>`, append the predicted token and stop at `<eos>`, choosing greedily or with beam search.

The loss is cross-entropy per position, ignoring padding with `ignore_index`. Perplexity is $e^{L}$: a random model scores about the vocabulary size.

```python
logits = model(x[:, :-1])                                   # predict token t from tokens < t
loss = F.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1), ignore_index=PAD)
```

With an encoder, generation runs it once and then loops over the decoder:

```python
@torch.no_grad()
def translate(model, src, sos, eos, max_len=20):
    memory = model.encoder(src)                   # runs once
    ys = torch.tensor([sos])
    for _ in range(max_len):
        logits = model.head(model.decoder(ys, memory))[-1]    # last position only
        ys = torch.cat([ys, logits.argmax().reshape(1)])
        if ys[-1] == eos:
            break
    return ys
```

| Family | Example | Used for |
|---|---|---|
| Encoder-only | BERT | classifying and tagging |
| Decoder-only | GPT | generating text |
| Encoder-decoder | original Transformer | translation, summarising |

## Tokens: Byte Pair Encoding

Models read pieces of words. BPE starts from characters and repeatedly merges a neighbouring pair into a new symbol.

Frequent words end up as one token and rare words split into known pieces.

## Parameters

Embeddings, `W_Q, W_K, W_V, W_O`, the feed-forward layers, LayerNorm and the head are learned. Masks, softmax, sinusoidal positions and Q, K, V are not.

Encoder block: $(4d^2+4d) + (2\,d\,d_{ff} + d_{ff} + d) + 4d$.

## Today's LLMs and ViT

![A Vision Transformer treats image patches as words](images/vit.svg)

A Vision Transformer cuts the image into patches, treats them as tokens and classifies from an extra `<cls>` token. It needs more data than a CNN because it has no built-in sense of locality.

| | 2017 Transformer | Modern LLM |
|---|---|---|
| Architecture | encoder-decoder | decoder-only |
| Norm | post-norm LayerNorm | pre-norm RMSNorm |
| Positions | sinusoidal | RoPE |
| Feed-forward | ReLU | SwiGLU, sometimes mixture of experts |
| Attention | one K/V per head | shared K/V (GQA), FlashAttention, KV cache |

They are pre-trained on next-token prediction and then tuned on instructions and preferences (SFT, RLHF or DPO).

## A working tagger

[tagger.py](tagger.py) labels each word of short maintenance reports. The reports are generated from templates, so it soon scores close to 1.0.

![Entity F1 on validation during training](images/tagger-f1.png)

![Attention weights for two reports that share a word](images/tagger-attention.png)

---

Previous: [7. Recurrent networks](../07-rnn/README.md)
