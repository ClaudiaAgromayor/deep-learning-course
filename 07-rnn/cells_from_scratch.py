"""The RNN, LSTM and GRU loops written by hand, checked against PyTorch."""
import torch
from torch import nn


def rnn_forward(layer: nn.RNN, x: torch.Tensor) -> torch.Tensor:
    w_x, w_h, b_x, b_h = (p for p in layer.parameters())
    h = x.new_zeros(x.size(0), layer.hidden_size)
    states = []
    for t in range(x.size(1)):
        h = torch.tanh(x[:, t] @ w_x.T + b_x + h @ w_h.T + b_h)
        states.append(h)
    return torch.stack(states, dim=1)  # (B, T, H)


def lstm_forward(layer: nn.LSTM, x: torch.Tensor) -> torch.Tensor:
    w_x, w_h, b_x, b_h = (p for p in layer.parameters())
    h = c = x.new_zeros(x.size(0), layer.hidden_size)
    states = []
    for t in range(x.size(1)):
        # PyTorch stacks the four blocks in the order input, forget, candidate, output
        i, f, g, o = (x[:, t] @ w_x.T + b_x + h @ w_h.T + b_h).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        states.append(h)
    return torch.stack(states, dim=1)


def gru_forward(layer: nn.GRU, x: torch.Tensor) -> torch.Tensor:
    w_x, w_h, b_x, b_h = (p for p in layer.parameters())
    h = x.new_zeros(x.size(0), layer.hidden_size)
    states = []
    for t in range(x.size(1)):
        x_r, x_z, x_n = (x[:, t] @ w_x.T + b_x).chunk(3, dim=1)
        h_r, h_z, h_n = (h @ w_h.T + b_h).chunk(3, dim=1)
        r, z = torch.sigmoid(x_r + h_r), torch.sigmoid(x_z + h_z)
        candidate = torch.tanh(x_n + r * h_n)
        h = (1 - z) * candidate + z * h
        states.append(h)
    return torch.stack(states, dim=1)


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 28, 1)  # (batch, time, features)
    for name, layer_type, forward in [("RNN", nn.RNN, rnn_forward), ("LSTM", nn.LSTM, lstm_forward),
                                      ("GRU", nn.GRU, gru_forward)]:
        layer = layer_type(1, 32, batch_first=True)
        with torch.no_grad():
            expected = layer(x)[0]
            same = torch.allclose(forward(layer, x), expected, atol=1e-5)
        params = sum(p.numel() for p in layer.parameters())
        print(f"{name:4s} matches nn.{name}: {same} | {params} parameters")

    stacked = nn.LSTM(10, 20, num_layers=2, bidirectional=True, batch_first=True)
    out, (h_n, _) = stacked(torch.randn(32, 50, 10))
    print("stacked bidirectional:", tuple(out.shape), tuple(h_n.shape),
          sum(p.numel() for p in stacked.parameters()), "parameters")


if __name__ == "__main__":
    main()
