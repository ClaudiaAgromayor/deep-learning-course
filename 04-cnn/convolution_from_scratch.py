"""A convolution layer written with unfold, checked against PyTorch."""
import torch
from torch import nn
from torch.nn import functional as F


class Conv2d(nn.Module):
    """Valid (no padding), stride-one convolution: output side is H - K + 1."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        if min(in_channels, out_channels, kernel_size) <= 0:
            raise ValueError("Channel counts and kernel_size must be positive.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.rand(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.rand(out_channels))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(f"Expected [B, {self.in_channels}, H, W], got {tuple(inputs.shape)}.")
        # unfold slides a K x K window and flattens each patch into a column
        patches = F.unfold(inputs, self.kernel_size)
        out = self.weight.view(self.out_channels, -1) @ patches
        out = out + self.bias.view(1, self.out_channels, 1)
        height = inputs.shape[2] - self.kernel_size + 1
        width = inputs.shape[3] - self.kernel_size + 1
        return out.view(inputs.shape[0], self.out_channels, height, width)


def output_size(size: int, k: int, s: int = 1, p: int = 0) -> int:
    return (size + 2 * p - k) // s + 1


def main() -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 3, 8, 8)
    mine = Conv2d(3, 4, 3)
    print("matches F.conv2d:", torch.allclose(mine(x), F.conv2d(x, mine.weight, mine.bias), atol=1e-6))
    print("parameters:", sum(p.numel() for p in mine.parameters()), "= (3*3*3+1)*4")

    for size, k, s, p in [(6, 3, 1, 0), (28, 3, 1, 0), (64, 5, 2, 1), (32, 5, 2, 0)]:
        layer = nn.Conv2d(1, 1, k, s, p)
        got = layer(torch.zeros(1, 1, size, size)).shape[-1]
        print(f"{size} k={k} s={s} p={p} -> {got} (formula {output_size(size, k, s, p)})")

    image = torch.tensor([[1.0, 2, 0], [0, 1, 3], [2, 1, 1]]).view(1, 1, 3, 3)
    kernel = torch.tensor([[1.0, 0], [0, -1]]).view(1, 1, 2, 2)
    print("by hand:", F.conv2d(image, kernel).squeeze().tolist())

    window = torch.tensor([[1.0, 2, 3, 4], [5, 8, 2, 1], [3, 1, 9, 2], [0, 4, 2, 6]]).view(1, 1, 4, 4)
    print("max pool:", F.max_pool2d(window, 2).squeeze().tolist())
    print("avg pool:", F.avg_pool2d(window, 2).squeeze().tolist())


if __name__ == "__main__":
    main()
