"""Next-word prediction with an embedding and an LSTM on a tiny text."""
import torch
from torch import nn

TEXT = """in the morning i drink coffee . in the evening i drink tea .
in the morning i read the news . in the evening i read a book ."""
CONTEXT = 4


class NextWord(nn.Module):
    def __init__(self, vocab_size: int, embedding_size: int = 16, hidden_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embedding_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, ids):  # (B, T) long
        out, _ = self.lstm(self.emb(ids))  # (B, T, H)
        return self.fc(out[:, -1, :])  # (B, V) logits


def main() -> None:
    torch.set_num_threads(min(2, torch.get_num_threads()))  # tiny model: more CPU threads run slower
    torch.manual_seed(0)
    words = TEXT.split()
    vocabulary = sorted(set(words))
    to_id = {word: i for i, word in enumerate(vocabulary)}
    ids = [to_id[word] for word in words]
    X = torch.tensor([ids[i:i + CONTEXT] for i in range(len(ids) - CONTEXT)])
    y = torch.tensor(ids[CONTEXT:])

    model = NextWord(len(vocabulary))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()

    print(f"vocabulary {len(vocabulary)} words | loss {loss.item():.3f} | perplexity {loss.exp().item():.2f}")
    print("parameters:", sum(p.numel() for p in model.parameters()))
    model.eval()
    for prompt in ["the morning i drink", "the evening i read"]:
        context = torch.tensor([[to_id[w] for w in prompt.split()]])
        with torch.no_grad():
            probabilities = model(context).softmax(dim=1)[0]
        best = probabilities.argmax().item()
        print(f"{prompt!r} -> {vocabulary[best]!r} ({probabilities[best].item():.2f})")


if __name__ == "__main__":
    main()
