"""Define model architectures and load trained checkpoints."""

from pathlib import Path

import torch
from torch import nn


MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models"
DEFAULT_MODEL = MODEL_DIR / "603019_daily_lstm.pt"


class MLP(nn.Module):
    """Map each feature vector to a single binary-classification logit."""

    def __init__(self, input_size, hidden_sizes=(32, 16)):
        super().__init__()
        layers = []
        for hidden_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, hidden_size), nn.ReLU()))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network(features).squeeze(-1)


class LSTM(nn.Module):
    """Classify a sequence using the hidden state at its last observation."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.recurrent = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, features):
        states, _ = self.recurrent(features)
        return self.output(states[:, -1]).squeeze(-1)


def build_model(model_type, input_shape, hidden_sizes):
    if model_type == "mlp" and len(input_shape) == 1:
        return MLP(input_shape[0], hidden_sizes)
    if model_type == "lstm" and len(input_shape) == 2 and len(hidden_sizes) == 1:
        return LSTM(input_shape[1], hidden_sizes[0])
    raise ValueError("模型类型与输入形状或隐藏层配置不匹配")


def load_model(path=DEFAULT_MODEL):
    """Restore an inference-ready model and its feature metadata on CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(
        checkpoint["model_type"], checkpoint["input_shape"], checkpoint["hidden_sizes"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint
