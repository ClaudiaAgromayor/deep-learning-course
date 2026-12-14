"""A small CNN on the 8x8 digits that ship with scikit-learn (no download)."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


class DigitsCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(32 * 2 * 2, num_classes)

    def forward(self, x):  # (B, 1, 8, 8)
        x = self.pool(self.relu(self.conv1(x)))  # (B, 16, 4, 4)
        x = self.pool(self.relu(self.conv2(x)))  # (B, 32, 2, 2)
        return self.fc(torch.flatten(x, 1))  # (B, 10) logits


def loader(X, y, shuffle: bool = False) -> DataLoader:
    # unsqueeze(1) adds the channel axis: (N, 8, 8) -> (N, 1, 8, 8)
    data = TensorDataset(torch.tensor(X, dtype=torch.float32).unsqueeze(1), torch.tensor(y, dtype=torch.long))
    return DataLoader(data, batch_size=32, shuffle=shuffle)


@torch.no_grad()
def accuracy(model: nn.Module, data: DataLoader) -> float:
    model.eval()
    correct = sum((model(X).argmax(dim=1) == y).sum().item() for X, y in data)
    return correct / len(data.dataset)


def main(epochs: int = 30) -> None:
    torch.manual_seed(0)
    digits = load_digits()
    X, y = digits.images / 16.0, digits.target
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.2, random_state=12)
    train, val, test = loader(X_train, y_train, True), loader(X_val, y_val), loader(X_test, y_test)

    model = DigitsCNN()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for X_batch, y_batch in train:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 5 == 0:
            print(f"epoch {epoch:2d} | loss {total / len(train):.4f} | val acc {accuracy(model, val):.4f}")

    print(f"test accuracy: {accuracy(model, test):.4f}")


if __name__ == "__main__":
    main()
