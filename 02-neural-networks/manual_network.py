"""Rebuild a two-layer network without nn.Linear and check it against PyTorch."""
import torch
from torch import Tensor, nn


class ManualReLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.maximum(x, torch.zeros_like(x))


class ManualLinear(nn.Module):
    """y = x W^T + b"""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.T + self.bias


def main() -> None:
    torch.manual_seed(0)
    reference = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2))
    manual = nn.Sequential(ManualLinear(2, 64), ManualReLU(), ManualLinear(64, 2))

    # Copy the weights so both networks compute the same function
    with torch.no_grad():
        for source, target in zip(reference.parameters(), manual.parameters()):
            target.copy_(source)

    X = torch.randn(32, 2)
    logits = manual(X)
    print("output shape:", tuple(logits.shape))
    print("same as PyTorch:", torch.allclose(logits, reference(X)))
    print("parameters:", sum(p.numel() for p in manual.parameters()))
    print("classes of the first five points:", logits.argmax(dim=1)[:5].tolist())


if __name__ == "__main__":
    main()
