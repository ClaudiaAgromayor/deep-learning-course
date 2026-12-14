"""Attention and the encoder block, built step by step and checked against PyTorch."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def scaled_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """q: [..., Tq, Dh], k: [..., Tk, Dh] -> [..., Tq, Tk]."""
    return q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])


def mix_values(scores: torch.Tensor, values: torch.Tensor, valid: torch.Tensor | None = None):
    """valid is True where attention is allowed; everything else gets weight 0."""
    if valid is not None:
        scores = scores.masked_fill(~valid, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ values, weights


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    B, T, D = x.shape
    return x.view(B, T, heads, D // heads).transpose(1, 2)  # [B, H, T, Dh]


def join_heads(z: torch.Tensor) -> torch.Tensor:
    B, H, T, Dh = z.shape
    return z.transpose(1, 2).reshape(B, T, H * Dh)  # [B, T, D]


def causal_mask(length: int) -> torch.Tensor:
    return torch.tril(torch.ones(length, length, dtype=torch.bool))


class MultiHead(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        assert d % heads == 0, "d_model must be divisible by the number of heads"
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x, valid=None, memory=None):
        """memory=None is self-attention; otherwise keys and values come from memory."""
        source = x if memory is None else memory
        q = split_heads(self.q(x), self.heads)
        k = split_heads(self.k(source), self.heads)
        v = split_heads(self.v(source), self.heads)
        mixed, weights = mix_values(scaled_scores(q, k), v, valid)
        return self.out(join_heads(mixed)), weights


class EncoderBlock(nn.Module):
    """Attention mixes positions; the feed-forward network works on each one alone."""

    def __init__(self, d: int, heads: int, d_ff: int | None = None) -> None:
        super().__init__()
        d_ff = d_ff or 2 * d
        self.attn = MultiHead(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, valid=None):
        attended, weights = self.attn(x, valid)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ff(x)), weights


def sinusoidal(length: int, d: int) -> torch.Tensor:
    position = torch.arange(length)[:, None]
    frequency = 1 / (10_000 ** (torch.arange(d // 2) / (d / 2)))
    code = torch.zeros(length, d)
    code[:, 0::2] = torch.sin(position * frequency)
    code[:, 1::2] = torch.cos(position * frequency)
    return code


def main() -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 5, 8) for _ in range(3))
    mine, _ = mix_values(scaled_scores(q, k), v)
    print("matches F.scaled_dot_product_attention:",
          torch.allclose(mine, F.scaled_dot_product_attention(q, k, v), atol=1e-6))

    Q = torch.tensor([[2.0, 0], [0, 3], [1, 1]])
    K = torch.tensor([[1.0, 1], [2, 1], [2, 0]])
    V = torch.tensor([[1.0, 0], [0, 1], [1, 1]])
    Z, A = mix_values(scaled_scores(Q, K), V)
    print("'cat' weights:", [round(a, 2) for a in A[1].tolist()], "-> z =", [round(z, 2) for z in Z[1].tolist()])

    _, causal = mix_values(torch.zeros(4, 4), torch.eye(4), causal_mask(4))
    print("causal weights of the first two tokens:", [[round(a, 2) for a in row] for row in causal[:2].tolist()])

    block = EncoderBlock(d=32, heads=4, d_ff=64)
    out, weights = block(torch.randn(2, 7, 32))
    print("block:", tuple(out.shape), "| weights:", tuple(weights.shape),
          "| parameters:", sum(p.numel() for p in block.parameters()))
    print("position 1, d=4:", [round(x, 4) for x in sinusoidal(2, 4)[1].tolist()])


if __name__ == "__main__":
    main()
