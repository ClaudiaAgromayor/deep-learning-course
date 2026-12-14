"""A neuron, a layer, activations, XOR by hand and a skip connection."""
import torch
from torch import nn


class SkipNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 20)
        self.fc3 = nn.Linear(20, 1)
        self.relu = nn.ReLU()

    def forward(self, x):  # (B, 10)
        h1 = self.relu(self.fc1(x))
        h2 = self.relu(self.fc2(h1))
        return self.fc3(h2 + h1)  # residual, then (B, 1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    # One neuron: z = w1*x1 + w2*x2 + b
    neuron = nn.Linear(2, 1)
    with torch.no_grad():
        neuron.weight[:] = torch.tensor([[0.5, 1.5]])
        neuron.bias[:] = 0.25
    print("neuron:", neuron(torch.tensor([[2.0, -1.0]])).item())  # -0.25

    # A layer is many neurons at once
    layer = nn.Linear(2, 64)
    X_batch = torch.randn(32, 2)
    print(layer.weight.shape, layer.bias.shape, layer(X_batch).shape, count_params(layer))

    # Activations
    z = torch.tensor([-2.0, 0.0, 1.0])
    for act in [nn.ReLU(), nn.LeakyReLU(), nn.PReLU(), nn.ELU(), nn.GELU(), nn.SiLU(), nn.Sigmoid(), nn.Tanh()]:
        print(f"{type(act).__name__:10s}", [round(v, 3) for v in act(z).tolist()])

    # XOR with two hidden ReLU units
    X = torch.tensor([[0.0, 0], [1, 0], [0, 1], [1, 1]])
    s = X[:, 0] + X[:, 1]
    print("XOR:", (torch.relu(s) - 2 * torch.relu(s - 1)).tolist())

    model = SkipNet()
    print("skip:", model(torch.randn(4, 10)).shape, "params:", count_params(model))


if __name__ == "__main__":
    main()
