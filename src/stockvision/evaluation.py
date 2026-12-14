"""Evaluate direction probabilities on a held-out dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from .dataset import DATASET_DIR, make_sequences
    from .model import DEFAULT_MODEL, load_model
else:
    from dataset import DATASET_DIR, make_sequences
    from model import DEFAULT_MODEL, load_model


def evaluate_predictions(labels, probabilities):
    """Return threshold metrics and rank-based ROC AUC with ties averaged."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if (labels.ndim != 1 or labels.shape != probabilities.shape or not labels.size
            or not np.isin(labels, (0, 1)).all()
            or not np.all((probabilities >= 0) & (probabilities <= 1))):
        raise ValueError("需要长度一致的二元标签和有效上涨概率")

    positive = labels == 1
    predicted = probabilities >= 0.5
    true_positive = int((positive & predicted).sum())
    positives = int(positive.sum())
    negatives = len(labels) - positives
    predicted_positives = int(predicted.sum())
    auc = None
    if positives and negatives:
        ranks = pd.Series(probabilities).rank().to_numpy()
        auc = float((ranks[positive].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    return {
        "samples": len(labels),
        "accuracy": float((positive == predicted).mean()),
        "roc_auc": auc,
        "precision": true_positive / predicted_positives if predicted_positives else None,
        "recall": true_positive / positives if positives else None,
        "f1": 2 * true_positive / (positives + predicted_positives) if positives + predicted_positives else None,
        "confusion_matrix": [
            [negatives - predicted_positives + true_positive, predicted_positives - true_positive],
            [positives - true_positive, true_positive],
        ],
    }


def evaluate_model(dataset_path, model_path=DEFAULT_MODEL):
    model, checkpoint = load_model(model_path)
    with np.load(dataset_path, allow_pickle=False) as data:
        if (data["feature_columns"].tolist() != checkpoint["feature_columns"]
                or not np.array_equal(data["scaler_mean"], checkpoint["scaler_mean"].numpy())
                or not np.array_equal(data["scaler_scale"], checkpoint["scaler_scale"].numpy())):
            raise ValueError("数据集的特征列或标准化参数与模型不匹配")
        features = data["X_test"]
        labels = data["y_test"]
        if checkpoint["model_type"] == "lstm":
            features, endpoints = make_sequences(
                features, data["dates_test"], data["target_dates_test"], checkpoint["input_shape"][0],
            )
            labels = labels[endpoints]
    if not len(labels):
        raise ValueError("测试集没有足够连续的特征记录")
    with torch.inference_mode():
        probabilities = model(torch.as_tensor(features, dtype=torch.float32)).sigmoid().numpy()
    metrics = evaluate_predictions(labels, probabilities)
    metrics["training_majority_baseline_accuracy"] = float((labels == checkpoint["majority_label"]).mean())
    return metrics


def main():
    parser = argparse.ArgumentParser(description="在测试集上评估涨跌模型")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR / "603019_daily_dataset.npz")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(json.dumps(evaluate_model(args.dataset, args.model), indent=2))


if __name__ == "__main__":
    main()
