"""The same learning rate gives a different step with each optimizer."""
import torch
from torch import optim

OPTIMIZERS = {
    "SGD": lambda p: optim.SGD(p, lr=0.1),
    "Momentum 0.9": lambda p: optim.SGD(p, lr=0.1, momentum=0.9),
    "Adagrad": lambda p: optim.Adagrad(p, lr=0.1),
    "RMSprop": lambda p: optim.RMSprop(p, lr=0.1),
    "Adam": lambda p: optim.Adam(p, lr=0.1),
}


def first_steps(make_optimizer, gradient: float = 2.0, n: int = 3) -> list[float]:
    """Step sizes of one weight whose gradient is always the same."""
    w = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = make_optimizer([w])
    steps = []
    for _ in range(n):
        before = w.item()
        w.grad = torch.tensor(gradient)
        optimizer.step()
        steps.append(round(before - w.item(), 3))
    return steps


def bowl(name: str, steps: int = 30) -> float:
    """Minimise f(x, y) = 0.5x^2 + 5y^2 from (-4, 1.5)."""
    point = torch.nn.Parameter(torch.tensor([-4.0, 1.5]))
    optimizer = OPTIMIZERS[name]([point])
    for _ in range(steps):
        optimizer.zero_grad()
        loss = 0.5 * point[0] ** 2 + 5 * point[1] ** 2
        loss.backward()
        optimizer.step()
    return (0.5 * point[0] ** 2 + 5 * point[1] ** 2).item()


def main() -> None:
    for name, make_optimizer in OPTIMIZERS.items():
        print(f"{name:14s} steps {first_steps(make_optimizer)} | f after 30 steps {bowl(name):.4f}")


if __name__ == "__main__":
    main()
