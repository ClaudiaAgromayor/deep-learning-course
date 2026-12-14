"""Land-use classification on EuroSAT satellite tiles with a CNN.

    python eurosat_cnn.py --epochs 10            # all 27,000 images
    python eurosat_cnn.py --per-class 500        # quicker run
    python eurosat_cnn.py --data path/to/EuroSAT_RGB   # a copy you already have
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class CNNModel(nn.Module):
    """Groups of three 3x3 convolutions; the middle one of each group downsamples."""

    def __init__(self, hidden_sizes=(32, 64, 128), input_channels=3, output_channels=10, block_strides=None):
        super().__init__()
        block_strides = block_strides or (2,) * len(hidden_sizes)
        if len(block_strides) != len(hidden_sizes):
            raise ValueError("block_strides needs one stride per block.")
        convs, in_ch = [], input_channels
        for hidden, stride in zip(hidden_sizes, block_strides):
            for position in range(3):
                convs.append(nn.Conv2d(in_ch, hidden, 3, stride=stride if position == 1 else 1, padding=1))
                in_ch = hidden
        self.convs = nn.ModuleList(convs)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(hidden_sizes[-1], output_channels)

    def forward(self, x):
        for conv in self.convs:
            x = self.relu(conv(x))
        return self.classifier(torch.flatten(self.pool(x), 1))  # raw logits


def load_eurosat(root: str, transform):
    """A folder with one subfolder per class if there is one; otherwise torchvision downloads EuroSAT."""
    if (Path(root) / "Forest").is_dir():
        return datasets.ImageFolder(root, transform=transform)
    return datasets.EuroSAT(root, download=True, transform=transform)


def make_loaders(root: str, per_class: int | None, batch_size: int = 64):
    """Stratified 70/15/15 split. Only the training split is augmented."""
    base = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    augment = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    train_data = load_eurosat(root, transforms.Compose(augment + base))
    eval_data = load_eurosat(root, transforms.Compose(base))

    rng = np.random.default_rng(0)
    targets = np.array(train_data.targets)
    split = {"train": [], "val": [], "test": []}
    for label in range(len(train_data.classes)):
        index = rng.permutation(np.flatnonzero(targets == label))[:per_class]
        a, b = int(0.7 * len(index)), int(0.85 * len(index))
        split["train"] += index[:a].tolist()
        split["val"] += index[a:b].tolist()
        split["test"] += index[b:].tolist()

    loaders = {
        "train": DataLoader(Subset(train_data, split["train"]), batch_size, shuffle=True),
        "val": DataLoader(Subset(eval_data, split["val"]), batch_size),
        "test": DataLoader(Subset(eval_data, split["test"]), batch_size),
    }
    return loaders, train_data.classes


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    outputs = [(model(X.to(device)).argmax(dim=1).cpu(), y) for X, y in loader]
    return torch.cat([p for p, _ in outputs]), torch.cat([y for _, y in outputs])


def save_figures(model, loader, classes, device, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    predicted, true = predict(model, loader, device)

    matrix = torch.zeros(len(classes), len(classes), dtype=torch.int)
    for t, p in zip(true, predicted):
        matrix[t, p] += 1
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Predicted", ylabel="True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(folder / "eurosat-confusion.png", dpi=110)
    plt.close(fig)

    order = np.random.default_rng(1).choice(len(predicted), 8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6))
    for ax, i in zip(axes.flat, order):
        image, _ = loader.dataset[int(i)]
        image = image * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]
        ax.imshow(image.permute(1, 2, 0).clip(0, 1))
        ax.set_title(f"predicted: {classes[predicted[i]]}\ntrue: {classes[true[i]]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(folder / "eurosat-predictions.png", dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--figures", default="images")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders, classes = make_loaders(args.data, args.per_class)
    model = CNNModel().to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for X, y in loaders["train"]:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        predicted, true = predict(model, loaders["val"], device)
        print(f"epoch {epoch:2d} | loss {total / len(loaders['train']):.3f} "
              f"| val acc {(predicted == true).float().mean().item():.3f}", flush=True)

    predicted, true = predict(model, loaders["test"], device)
    print(f"test accuracy: {(predicted == true).float().mean().item():.3f}")
    save_figures(model, loaders["test"], classes, device, Path(args.figures))


if __name__ == "__main__":
    main()
