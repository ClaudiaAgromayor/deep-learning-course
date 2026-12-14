"""Regenerate the figures of the notes that are not produced by a topic script.

    python scripts/make_figures.py                           # downloads EuroSAT if needed
    python scripts/make_figures.py --eurosat path/to/EuroSAT_RGB
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import datasets, models, transforms

TOPICS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOPICS / "01-foundations"))
from pytorch_workflow import make_spirals  # noqa: E402


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path.relative_to(TOPICS))


def spirals() -> None:
    X, y = make_spirals()
    fig, ax = plt.subplots(figsize=(4, 4))
    for label, colour in [(0, "#2f5bd3"), (1, "#b8460f")]:
        ax.scatter(*X[y == label].T, s=10, color=colour, label=f"class {label}")
    ax.set(xlabel="x1", ylabel="x2", aspect="equal")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, TOPICS / "01-foundations/images/spirals.png")


def rgb_channels() -> None:
    images = TOPICS / "01-foundations/images"
    photo = np.array(Image.open(images / "macaw.jpg").convert("RGB"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.4))
    axes[0].imshow(photo)
    axes[0].set_title(f"image {photo.shape}")
    for i, (ax, name) in enumerate(zip(axes[1:], ["red", "green", "blue"])):
        ax.imshow(photo[:, :, i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{name}: img[:, :, {i}]")
    for ax in axes:
        ax.axis("off")
    save(fig, images / "rgb-channels.png")


def resnet_filters() -> None:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    filters = model.conv1.weight.detach()  # (64, 3, 7, 7)
    fig, axes = plt.subplots(4, 16, figsize=(12, 3.2))
    for ax, kernel in zip(axes.flat, filters):
        kernel = (kernel - kernel.min()) / (kernel.max() - kernel.min())
        ax.imshow(kernel.permute(1, 2, 0))
        ax.axis("off")
    save(fig, TOPICS / "05-transfer-learning/images/resnet-filters.png")


def augmentations(root: str) -> None:
    if (Path(root) / "Forest").is_dir():
        data = datasets.ImageFolder(root)
    else:
        data = datasets.EuroSAT(root, download=True)
    highway = [i for i, t in enumerate(data.targets) if t == data.class_to_idx["Highway"]][:60]
    tile = max((data[i][0] for i in highway), key=lambda image: np.asarray(image).std())  # the most contrasted one
    options = {
        "original": transforms.Lambda(lambda x: x),
        "horizontal flip": transforms.RandomHorizontalFlip(p=1),
        "rotation": transforms.RandomRotation((30, 30)),
        "crop and zoom": transforms.RandomResizedCrop(64, scale=(0.4, 0.4)),
        "colour jitter": transforms.ColorJitter(brightness=0.6, saturation=0.8),
        "blur": transforms.GaussianBlur(5, sigma=1.5),
        "noise": transforms.Compose([transforms.ToTensor(), lambda x: (x + 0.1 * torch.randn_like(x)).clamp(0, 1),
                                     transforms.ToPILImage()]),
        "random erasing": transforms.Compose([transforms.ToTensor(), transforms.RandomErasing(p=1),
                                              transforms.ToPILImage()]),
    }
    torch.manual_seed(3)
    fig, axes = plt.subplots(2, 4, figsize=(9, 5))
    for ax, (name, transform) in zip(axes.flat, options.items()):
        ax.imshow(transform(tile))
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    save(fig, TOPICS / "04-cnn/images/augmentations.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eurosat", default="data")
    args = parser.parse_args()
    spirals()
    rgb_channels()
    resnet_filters()
    augmentations(args.eurosat)


if __name__ == "__main__":
    main()
