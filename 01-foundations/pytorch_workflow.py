"""The five blocks of a PyTorch program, on the two-spirals problem."""
# 1. Imports and setup
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

SEED = 0


def make_spirals(n: int = 600, noise: float = 0.02, seed: int = SEED):
    """Two interleaved spirals: (n, 2) points and their class (0 or 1)."""
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0.02, 1.0, n // 2)) * 2 * np.pi
    arm = np.c_[t * np.cos(t), t * np.sin(t)] / (2 * np.pi)
    X = np.vstack([arm, -arm]) + rng.normal(0, noise, (n, 2))
    y = np.repeat([0, 1], n // 2)
    order = rng.permutation(n)
    return X[order].astype(np.float32), y[order]


class SpiralNet(nn.Module):
    # 3. Architecture: layers in __init__, their route in forward()
    def __init__(self, n_hidden: int = 12) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, n_hidden)
        self.fc2 = nn.Linear(n_hidden, 2)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))  # logits


def main() -> None:
    torch.manual_seed(SEED)

    # 2. Data pipeline: 336 train / 84 validation / 180 test
    X, y = make_spirals()
    X, y = torch.from_numpy(X), torch.from_numpy(y).long()
    train = TensorDataset(X[:336], y[:336])
    X_val, y_val = X[336:420], y[336:420]
    X_test, y_test = X[420:], y[420:]
    loader = DataLoader(train, batch_size=32, shuffle=True)

    model = SpiralNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.02)

    # 4. Training engine
    for epoch in range(1, 201):
        model.train()
        total = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_val), y_val)
            print(f"epoch {epoch:3d} | train {total / len(loader):.3f} | val {val_loss.item():.3f}")

    # 5. Evaluation and storage
    model.eval()
    with torch.no_grad():
        accuracy = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
    print(f"test accuracy: {accuracy:.3f}")
    torch.save(model.state_dict(), "spiral_net.pt")


if __name__ == "__main__":
    main()
