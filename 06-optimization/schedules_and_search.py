"""Learning-rate schedules, gradient clipping and a small hyperparameter search."""
import itertools
import random

import torch
from torch import nn, optim

from training_toolbox import MLP, evaluate, make_data


def learning_rates(make_scheduler, epochs: int = 30) -> list[float]:
    optimizer = optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = make_scheduler(optimizer)
    history = []
    for _ in range(epochs):
        history.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return history


def clipping_demo() -> None:
    for name, clip in [("by norm", nn.utils.clip_grad_norm_), ("by value", nn.utils.clip_grad_value_)]:
        weight = nn.Parameter(torch.zeros(2))
        weight.grad = torch.tensor([3.0, 4.0])
        clip([weight], 1.0)
        print(f"clip {name}: [3, 4] -> {[round(g, 3) for g in weight.grad.tolist()]}")


def train(lr: float, weight_decay: float, epochs: int = 20) -> float:
    torch.manual_seed(0)
    train_loader, val_loader, _ = make_data()
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            criterion(model(X), y).backward()
            optimizer.step()
    return evaluate(model, val_loader, criterion)[0]


def main() -> None:
    step = learning_rates(lambda o: optim.lr_scheduler.StepLR(o, step_size=10, gamma=0.1))
    cosine = learning_rates(lambda o: optim.lr_scheduler.CosineAnnealingLR(o, T_max=30))
    print("StepLR  epochs 0, 10, 20:", [f"{step[i]:g}" for i in (0, 10, 20)])
    print("Cosine  epochs 0, 15, 29:", [f"{cosine[i]:.4f}" for i in (0, 15, 29)])
    clipping_demo()

    grid = list(itertools.product([1e-3, 1e-2, 1e-1], [0.0, 1e-2, 1e-1]))
    random.seed(0)
    sampled = [(10 ** random.uniform(-3, -1), 10 ** random.uniform(-4, -1)) for _ in grid]
    for name, trials in [("grid", grid), ("random", sampled)]:
        best_loss, best_lr, best_wd = min((train(lr, wd), lr, wd) for lr, wd in trials)
        print(f"{name:6s} search, {len(trials)} trials: val loss {best_loss:.4f} "
              f"(lr={best_lr:.4g}, weight_decay={best_wd:.4g})")


if __name__ == "__main__":
    main()
