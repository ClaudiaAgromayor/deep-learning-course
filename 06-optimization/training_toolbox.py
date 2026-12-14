"""One training loop with every tool from this topic in its place.

Task: classify the two interleaved moons from scikit-learn.
"""
import copy

import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x)


def make_data():
    X, y = make_moons(n_samples=600, noise=0.25, random_state=0)
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.44, random_state=0)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=180, random_state=0)
    scaler = StandardScaler().fit(X_train)  # statistics from the training set only

    def loader(features, labels, shuffle=False):
        data = TensorDataset(torch.tensor(scaler.transform(features), dtype=torch.float32),
                             torch.tensor(labels, dtype=torch.long))
        return DataLoader(data, batch_size=32, shuffle=shuffle)

    return loader(X_train, y_train, True), loader(X_val, y_val), loader(X_test, y_test)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss, correct = 0.0, 0
    for X, y in loader:
        logits = model(X)
        loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
    return loss / len(loader.dataset), correct / len(loader.dataset)


def main(max_epochs: int = 200) -> None:
    torch.manual_seed(0)
    train_loader, val_loader, test_loader = make_data()
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    patience, min_delta = 15, 1e-4
    best_loss, best_epoch, wait = float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, max_epochs + 1):
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)
        if val_loss < best_loss - min_delta:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if epoch % 5 == 0 or wait >= patience:
            print(f"epoch {epoch:3d} | val loss {val_loss:.4f} | val acc {val_acc:.3f} "
                  f"| lr {optimizer.param_groups[0]['lr']:g}")
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    _, test_acc = evaluate(model, test_loader, criterion)
    print(f"best epoch {best_epoch} (val loss {best_loss:.4f}) | test accuracy {test_acc:.3f}")
    print("parameters:", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
