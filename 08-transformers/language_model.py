"""A tiny decoder-only model (GPT style): causal mask, teacher forcing, generation."""
import torch
from torch import nn
from torch.nn import functional as F

from attention import EncoderBlock, causal_mask

TEXT = "the cat sat on the mat . the dog sat on the log . the cat saw the dog . the dog saw the cat . "
CONTEXT = 8


class LanguageModel(nn.Module):
    def __init__(self, vocab_size: int, d: int = 32, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(CONTEXT, d)  # learned positions
        # A decoder-only block is the encoder block plus a causal mask
        self.blocks = nn.ModuleList(EncoderBlock(d, heads, 2 * d) for _ in range(layers))
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):  # (B, T)
        length = ids.shape[1]
        x = self.token(ids) + self.position(torch.arange(length))
        for block in self.blocks:
            x, _ = block(x, causal_mask(length))
        return self.head(x)  # (B, T, V) logits, no softmax


@torch.no_grad()
def generate(model, ids, steps: int):
    model.eval()
    for _ in range(steps):
        next_id = model(ids[:, -CONTEXT:])[:, -1].argmax(dim=-1, keepdim=True)  # greedy
        ids = torch.cat([ids, next_id], dim=1)
    return ids


def main() -> None:
    torch.set_num_threads(min(2, torch.get_num_threads()))  # tiny model: more CPU threads run slower
    torch.manual_seed(0)
    words = (TEXT * 3).split()
    vocabulary = sorted(set(words))
    to_id = {w: i for i, w in enumerate(vocabulary)}
    data = torch.tensor([to_id[w] for w in words])
    windows = torch.stack([data[i:i + CONTEXT + 1] for i in range(len(data) - CONTEXT)])

    model = LanguageModel(len(vocabulary))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(1, 201):
        batch = windows[torch.randint(len(windows), (32,))]
        inputs, targets = batch[:, :-1], batch[:, 1:]  # shifted by one
        loss = F.cross_entropy(model(inputs).reshape(-1, len(vocabulary)), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            print(f"step {step} | loss {loss.item():.3f} | perplexity {loss.exp().item():.2f}")

    prompt = torch.tensor([[to_id[w] for w in "the cat".split()]])
    print(" ".join(vocabulary[i] for i in generate(model, prompt, 12)[0].tolist()))


if __name__ == "__main__":
    main()
