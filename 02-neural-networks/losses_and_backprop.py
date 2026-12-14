"""Loss functions and backpropagation, checked against the hand calculations."""
import torch
from torch import nn


def pinball_loss(pred, target, q: float = 0.9):
    """Quantile loss: under-predicting costs q, over-predicting costs 1 - q."""
    error = target - pred
    return torch.maximum(q * error, (q - 1) * error).mean()


def main() -> None:
    pred, target = torch.tensor([2.0, 7.0]), torch.tensor([3.0, 5.0])
    print("MSE  :", nn.MSELoss()(pred, target).item())  # 2.5
    print("MAE  :", nn.L1Loss()(pred, target).item())
    print("Huber:", nn.HuberLoss(delta=1.0)(pred, target).item())
    print("Pinball q=0.9:", round(pinball_loss(pred, target).item(), 3))

    logits = torch.tensor([[2.0, 1.0, 0.0]])
    print("softmax:", torch.softmax(logits, dim=1))
    for true_class in [0, 2]:
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([true_class]))
        print(f"cross-entropy, true class {true_class}: {loss.item():.3f}")

    # Multi-label: one logit per label, float targets
    logits = torch.tensor([[2.0, -1.0, 0.5, -3.0]])
    labels = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    print("multi-label BCE:", nn.BCEWithLogitsLoss()(logits, labels).item())
    print("predicted labels:", (torch.sigmoid(logits) > 0.5).int().tolist())

    # Backprop through z = w*x, y = relu(z), L = (y - 4)^2
    w = torch.tensor(3.0, requires_grad=True)
    loss = (torch.relu(w * 2.0) - 4.0) ** 2
    loss.backward()
    print("loss:", loss.item(), "| dL/dw:", w.grad.item())  # 4.0, 8.0


if __name__ == "__main__":
    main()
