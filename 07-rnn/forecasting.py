"""Next-day forecasting with RNN, LSTM and GRU against a weekly baseline.

By default it uses a synthetic daily series with a weekly and a yearly pattern.
To use your own data, pass a CSV with one numeric column of daily values:

    python forecasting.py --csv passengers.csv --column passengers
"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

WINDOW = 28


def synthetic_ridership(days: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    weekly = np.array([1.0, 1.05, 1.05, 1.03, 1.0, 0.62, 0.48])[t % 7]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * t / 365.25)
    noise = np.zeros(days)
    for i in range(1, days):  # noise that carries over from one day to the next
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.035)
    return 20_000 * weekly * yearly * (1 + noise)


class Forecaster(nn.Module):
    def __init__(self, cell: str = "LSTM", hidden_size: int = 32) -> None:
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell](1, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):  # (B, T, 1)
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])  # last step -> (B, 1)


def make_splits(series: np.ndarray):
    """Chronological 70/15/15. Each window belongs to the split of its target day."""
    n_train, n_val = int(0.70 * len(series)), int(0.85 * len(series))
    mean, std = series[:n_train].mean(), series[:n_train].std()
    scaled = (series - mean) / std
    X = np.stack([scaled[i - WINDOW:i] for i in range(WINDOW, len(series))])
    y = scaled[WINDOW:]
    target_day = np.arange(WINDOW, len(series))
    masks = {"train": target_day < n_train,
             "val": (target_day >= n_train) & (target_day < n_val),
             "test": target_day >= n_val}
    data = {name: TensorDataset(torch.tensor(X[m], dtype=torch.float32).unsqueeze(-1),
                                torch.tensor(y[m], dtype=torch.float32).unsqueeze(-1))
            for name, m in masks.items()}
    return data, (mean, std), target_day[masks["test"]]


def train(cell: str, data, epochs: int = 50, patience: int = 8):
    torch.manual_seed(0)
    loader = DataLoader(data["train"], batch_size=32, shuffle=True)
    model = Forecaster(cell)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_loss, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": []}

    for _ in range(epochs):
        model.train()
        total = 0.0
        for X, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        with torch.no_grad():
            X_val, y_val = data["val"].tensors
            val_loss = criterion(model(X_val), y_val).item()
        history["train"].append(total / len(data["train"]))
        history["val"].append(val_loss)
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def errors(real: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    difference = real - predicted
    return np.abs(difference).mean(), np.sqrt((difference ** 2).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    parser.add_argument("--column")
    parser.add_argument("--figures", default="images")
    args = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))  # tiny model: more CPU threads run slower

    if args.csv:
        series = pd.read_csv(args.csv)[args.column].dropna().to_numpy(dtype=float)
    else:
        series = synthetic_ridership()
    data, (mean, std), test_days = make_splits(series)
    real = series[test_days]

    forecasts = {"same day last week": series[test_days - 7]}
    histories = {}
    for cell in ("RNN", "LSTM", "GRU"):
        model, histories[cell] = train(cell, data)
        with torch.no_grad():
            forecasts[cell] = model(data["test"].tensors[0]).squeeze(1).numpy() * std + mean

    print("| Model | Test MAE | Test RMSE |\n|---|---|---|")
    for name, predicted in forecasts.items():
        mae, rmse = errors(real, predicted)
        print(f"| {name} | {mae:,.0f} | {rmse:,.0f} |")

    folder = Path(args.figures)
    folder.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test_days[:60], real[:60], color="black", linewidth=2, label="real")
    for name in ("same day last week", "LSTM", "GRU"):
        ax.plot(test_days[:60], forecasts[name][:60], label=name, alpha=0.85)
    ax.set(xlabel="day", ylabel="value", title="Next-day forecast, first 60 test days")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "forecast.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, (cell, history) in zip(axes, histories.items()):
        ax.plot(history["train"], label="train")
        ax.plot(history["val"], label="validation")
        ax.set(title=cell, xlabel="epoch")
    axes[0].set_ylabel("L1 loss (scaled)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(folder / "forecast-loss.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
