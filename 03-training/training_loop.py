"""A complete, reusable training loop with validation, test and checkpoints."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

SEED = 0


def make_ring(n: int = 1000, seed: int = SEED):
    """Regression target on 2-D points: height of a ring-shaped surface."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, (n, 2)).astype(np.float32)
    radius = np.sqrt((X**2).sum(axis=1))
    y = np.exp(-((radius - 1.0) ** 2) / 0.1).astype(np.float32)[:, None]
    return torch.from_numpy(X), torch.from_numpy(y)


def load_data(batch_size: int = 32):
    """64 % train, 16 % validation, 20 % test."""
    dataset = TensorDataset(*make_ring())
    n_train = int(0.64 * len(dataset))
    n_val = int(0.16 * len(dataset))
    n_test = len(dataset) - n_train - n_val
    splits = random_split(dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(SEED))
    return tuple(DataLoader(s, batch_size=batch_size, shuffle=i == 0) for i, s in enumerate(splits))


def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()
    total = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> float:
    model.eval()
    total = 0.0
    for X_batch, y_batch in loader:
        total += loss_fn(model(X_batch.to(device)), y_batch.to(device)).item()
    return total / len(loader)


def fit(model, train_loader, val_loader, device, epochs: int = 100, lr: float = 1e-2,
        checkpoint: Path = Path("best_model.pt")):
    """Train and keep the weights of the epoch with the lowest validation loss."""
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "val": []}
    best = float("inf")
    for epoch in range(1, epochs + 1):
        history["train"].append(train_one_epoch(model, train_loader, loss_fn, optimizer, device))
        history["val"].append(evaluate(model, val_loader, loss_fn, device))
        if history["val"][-1] < best:
            best = history["val"][-1]
            torch.save(model.state_dict(), checkpoint)
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d} | train {history['train'][-1]:.4f} | val {history['val'][-1]:.4f}")
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return history


def main() -> None:
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = load_data()
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
    fit(model, train_loader, val_loader, device)
    print(f"test MSE: {evaluate(model, test_loader, nn.MSELoss(), device):.4f}")


if __name__ == "__main__":
    main()
