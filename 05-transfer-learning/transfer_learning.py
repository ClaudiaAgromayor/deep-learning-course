"""Compare training from scratch with three transfer-learning strategies.

Uses MobileNetV3-Small on a small sample of EuroSAT satellite tiles.

    python transfer_learning.py                    # all four modes
    python transfer_learning.py --mode partial
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

MODES = ["scratch", "features", "partial", "full"]
HEAD_LR, PRETRAINED_LR = 1e-3, 1e-4


def load_eurosat(root: str, transform):
    """A folder with one subfolder per class if there is one; otherwise torchvision downloads EuroSAT."""
    if (Path(root) / "Forest").is_dir():
        return datasets.ImageFolder(root, transform=transform)
    return datasets.EuroSAT(root, download=True, transform=transform)


def make_loaders(root: str, train_per_class: int, batch_size: int = 32):
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    data = load_eurosat(root, transform)
    targets = np.array(data.targets)
    rng = np.random.default_rng(0)
    split = {"train": [], "val": [], "test": []}
    for label in range(len(data.classes)):
        index = rng.permutation(np.flatnonzero(targets == label))
        split["train"] += index[:train_per_class].tolist()
        split["val"] += index[train_per_class:train_per_class + 30].tolist()
        split["test"] += index[train_per_class + 30:train_per_class + 90].tolist()
    loaders = {name: DataLoader(Subset(data, ids), batch_size, shuffle=name == "train")
               for name, ids in split.items()}
    return loaders, len(data.classes)


def build_model(mode: str, num_classes: int) -> nn.Module:
    weights = None if mode == "scratch" else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    if mode in ("features", "partial"):
        for param in model.parameters():
            param.requires_grad = False
    if mode == "partial":
        for param in model.features[-1].parameters():
            param.requires_grad = True
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    if mode == "scratch":
        # MobileNetV3 updates its BatchNorm statistics very slowly (momentum 0.01): too slow from zero
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = 0.1
    return model


def parameter_groups(model: nn.Module, mode: str) -> list[dict]:
    """The new head takes bigger steps than the pretrained weights."""
    head = list(model.classifier[3].parameters())
    rest = [p for p in model.parameters() if p.requires_grad and all(p is not h for h in head)]
    rest_lr = HEAD_LR if mode == "scratch" else PRETRAINED_LR
    return [{"params": head, "lr": HEAD_LR}] + ([{"params": rest, "lr": rest_lr}] if rest else [])


def set_train_mode(model: nn.Module, mode: str) -> None:
    """Frozen blocks stay in eval() so their BatchNorm statistics don't change."""
    if mode in ("scratch", "full"):
        model.train()
        return
    model.eval()
    model.classifier.train()
    if mode == "partial":
        model.features[-1].train()


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = sum((model(X.to(device)).argmax(dim=1).cpu() == y).sum().item() for X, y in loader)
    return correct / len(loader.dataset)


def run(mode: str, loaders, num_classes: int, epochs: int, device: str) -> tuple[int, float, float]:
    torch.manual_seed(0)
    model = build_model(mode, num_classes).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameter_groups(model, mode))
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        set_train_mode(model, mode)
        total = 0.0
        for X, y in loaders["train"]:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"  [{mode}] epoch {epoch} | loss {total / len(loaders['train']):.3f} "
              f"| val acc {accuracy(model, loaders['val'], device):.3f}", flush=True)

    count = sum(p.numel() for p in trainable)
    return count, accuracy(model, loaders["val"], device), accuracy(model, loaders["test"], device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-per-class", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders, num_classes = make_loaders(args.data, args.train_per_class)
    results = {mode: run(mode, loaders, num_classes, args.epochs, device)
               for mode in ([args.mode] if args.mode else MODES)}

    print("\n| Strategy | Trainable weights | Validation | Test |\n|---|---|---|---|")
    for mode, (count, val, test) in results.items():
        print(f"| {mode} | {count:,} | {val:.1%} | {test:.1%} |")


if __name__ == "__main__":
    main()
