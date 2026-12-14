"""Tensors: shapes, dtypes and the bridge with NumPy."""
import numpy as np
import torch


def main() -> None:
    X = np.random.default_rng(0).normal(size=(32, 2))
    y = np.random.default_rng(1).integers(0, 2, size=32)
    print("NumPy default dtype:", X.dtype, "->", torch.tensor(X).dtype)

    X_t = torch.tensor(X, dtype=torch.float32)  # features
    y_t = torch.tensor(y, dtype=torch.long)  # class ids
    print(X_t.shape, y_t.shape)

    x = torch.arange(12)
    print(x.view(2, 6).shape, x.reshape(2, 6).shape, x.reshape(-1, 1).shape)

    swapped = x.reshape(3, 4).transpose(0, 1)  # no longer contiguous
    try:
        swapped.view(12)
    except RuntimeError:
        print("view() fails after transpose; reshape() copies:", swapped.reshape(12).shape)

    # Element-wise product vs matrix product
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(a * a)
    print(a @ a)

    # Back to NumPy
    w = torch.ones(3, requires_grad=True)
    print(w.detach().cpu().numpy())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("running on:", X_t.to(device).device)


if __name__ == "__main__":
    main()
