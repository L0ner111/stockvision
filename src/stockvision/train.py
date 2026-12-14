"""Fit an LSTM and save the checkpoint with the lowest validation loss."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .dataset import DATASET_DIR, DEFAULT_SEQUENCE_LENGTH, make_sequences
    from .model import MODEL_DIR, build_model
else:
    from dataset import DATASET_DIR, DEFAULT_SEQUENCE_LENGTH, make_sequences
    from model import MODEL_DIR, build_model


DEFAULT_DATASET = DATASET_DIR / "603019_daily_dataset.npz"


def train_model(dataset_path=DEFAULT_DATASET, output_path=None, *, epochs=100,
                batch_size=64, learning_rate=0.001, patience=15, seed=42,
                sequence_length=DEFAULT_SEQUENCE_LENGTH):
    if min(epochs, batch_size, patience) < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("训练轮数、批量大小、耐心值和学习率必须为正数")
    dataset_path = Path(dataset_path)
    output_path = Path(output_path) if output_path else (
        MODEL_DIR / f"{dataset_path.stem.removesuffix('_dataset')}_lstm.pt"
    )
    if output_path.resolve() == dataset_path.resolve():
        raise ValueError("模型输出路径不能覆盖输入数据集")

    torch.manual_seed(seed)
    with np.load(dataset_path, allow_pickle=False) as data:
        feature_columns = data["feature_columns"].tolist()
        tensors = []
        for split in ("train", "validation"):
            windows, endpoints = make_sequences(
                data[f"X_{split}"], data[f"dates_{split}"],
                data[f"target_dates_{split}"], sequence_length,
            )
            if not len(endpoints):
                raise ValueError(f"{split} 没有足够连续的特征记录")
            tensors.extend((
                torch.as_tensor(windows, dtype=torch.float32),
                torch.as_tensor(data[f"y_{split}"][endpoints], dtype=torch.float32),
            ))
        train_x, train_y, val_x, val_y = tensors
        mean = torch.from_numpy(data["scaler_mean"])
        scale = torch.from_numpy(data["scaler_scale"])

    input_shape = list(train_x.shape[1:])
    hidden_sizes = [32]
    model = build_model("lstm", input_shape, hidden_sizes)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    batches = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for features, labels in batches:
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_loss = criterion(model(val_x), val_y).item()
        if not np.isfinite(validation_loss):
            raise ValueError("验证损失异常，请检查输入特征和训练参数")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_type": "lstm",
        "input_shape": input_shape,
        "hidden_sizes": hidden_sizes,
        "state_dict": best_state,
        "feature_columns": feature_columns,
        "scaler_mean": mean,
        "scaler_scale": scale,
        "majority_label": int(train_y.mean().item() > 0.5),
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
    }, output_path)
    return output_path, best_epoch, best_loss


def main():
    parser = argparse.ArgumentParser(description="训练日线涨跌 LSTM")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    args = parser.parse_args()
    path, epoch, loss = train_model(
        args.dataset, args.output, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, patience=args.patience, sequence_length=args.sequence_length,
    )
    print(f"最佳轮次 {epoch}，验证损失 {loss:.4f}")
    print(path)


if __name__ == "__main__":
    main()
