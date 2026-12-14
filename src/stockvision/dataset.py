"""Prepare chronological, standardized datasets for binary classification."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .features import FEATURE_COLUMNS, PROCESSED_DIR
else:
    from features import FEATURE_COLUMNS, PROCESSED_DIR


DEFAULT_INPUT = PROCESSED_DIR / "603019_daily_features.csv"
DATASET_DIR = PROCESSED_DIR.with_name("dataset")
DEFAULT_SEQUENCE_LENGTH = 20


def make_sequences(features, dates, target_dates, sequence_length):
    """Return windows and their endpoint indices without bridging missing feature rows."""
    if not 1 <= sequence_length <= len(features):
        raise ValueError("样本数量不足，无法构造指定长度的序列")
    windows = np.lib.stride_tricks.sliding_window_view(features, sequence_length, axis=0)
    adjacent = target_dates[:-1] == dates[1:]
    breaks = np.r_[0, np.cumsum(~adjacent)]
    endpoints = np.arange(sequence_length - 1, len(features))
    valid = breaks[endpoints] == breaks[endpoints - sequence_length + 1]
    return np.ascontiguousarray(windows[valid].swapaxes(1, 2)), endpoints[valid]


def load_feature_data(path=DEFAULT_INPUT):
    """Read labeled historical features and preserve stock codes as text."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": "string"})


def split_by_time(data, train_ratio=0.70, validation_ratio=0.15):
    """Split by feature date and exclude targets that reach the following split."""
    if not (0 < train_ratio < 1 and 0 < validation_ratio < 1 - train_ratio):
        raise ValueError("训练集和验证集比例必须大于零，且总和必须小于 1")

    ordered = data.sort_values("date")
    train_end = int(len(ordered) * train_ratio)
    validation_end = int(len(ordered) * (train_ratio + validation_ratio))
    train = ordered.iloc[:train_end]
    validation = ordered.iloc[train_end:validation_end]
    test = ordered.iloc[validation_end:]
    if train.empty or validation.empty or test.empty:
        raise ValueError("样本数量不足，无法划分训练集、验证集和测试集")

    train = train.loc[train["target_date"] < validation["date"].iloc[0]]
    validation = validation.loc[validation["target_date"] < test["date"].iloc[0]]
    if train.empty or validation.empty:
        raise ValueError("排除跨分区标签后，训练集或验证集没有可用样本")

    return {"train": train, "validation": validation, "test": test}


def prepare_datasets(data, train_ratio=0.70, validation_ratio=0.15):
    """Return model-ready arrays for each split and the fitted training scaler."""
    required = set(FEATURE_COLUMNS) | {"date", "symbol", "target_date", "label"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"缺少必需字段：{', '.join(sorted(missing))}")

    prepared = data.copy()
    symbols = prepared["symbol"].astype("string").str.strip()
    if symbols.nunique() != 1 or not symbols.str.fullmatch(r"[0-9]{6}", na=False).all():
        raise ValueError("请输入一只股票的历史特征，股票代码须为六位数字")

    for column in ("date", "target_date"):
        prepared[column] = pd.to_datetime(prepared[column], format="%Y-%m-%d", errors="coerce").dt.normalize()
    if prepared["date"].isna().any() or prepared["date"].duplicated().any():
        raise ValueError("特征日期存在无效值或重复值")
    if not prepared["target_date"].gt(prepared["date"]).all():
        raise ValueError("目标日期必须晚于对应的特征日期")

    for column in FEATURE_COLUMNS:
        values = pd.to_numeric(prepared[column], errors="coerce").astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"特征 {column} 含缺失值或非有限值")
        prepared[column] = values

    labels = pd.to_numeric(prepared["label"], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("涨跌标签必须为 0 或 1")
    prepared["label"] = labels.astype(np.int64)

    splits = split_by_time(prepared, train_ratio, validation_ratio)
    training_features = splits["train"][FEATURE_COLUMNS].to_numpy()
    mean = training_features.mean(axis=0)
    scale = training_features.std(axis=0)
    scale[scale == 0] = 1
    scaler = {"scaler_mean": mean, "scaler_scale": scale}
    datasets = {}
    for name, split in splits.items():
        features = ((split[FEATURE_COLUMNS].to_numpy() - mean) / scale).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError(f"{name} 的标准化特征超出可用数值范围")
        datasets[name] = {
            "X": features,
            "y": split["label"].to_numpy(dtype=np.int64),
            "dates": split["date"].to_numpy(dtype="datetime64[D]"),
            "target_dates": split["target_date"].to_numpy(dtype="datetime64[D]"),
        }
    return datasets, scaler


def save_datasets(datasets, scaler, path):
    """Save the arrays, feature order, and training scaler parameters in one NPZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{field}_{split}": values
        for split, dataset in datasets.items()
        for field, values in dataset.items()
    }
    with path.open("wb") as output:
        np.savez_compressed(
            output,
            **arrays,
            feature_columns=np.asarray(FEATURE_COLUMNS),
            **scaler,
        )
    return path


def main():
    parser = argparse.ArgumentParser(description="按时间划分并标准化日线特征数据")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    args = parser.parse_args()

    stem = args.input.stem.removesuffix("_features")
    output = args.output or DATASET_DIR / f"{stem}_dataset.npz"
    if output.resolve() == args.input.resolve():
        parser.error("输出文件不能覆盖输入 CSV")

    try:
        datasets, scaler = prepare_datasets(
            load_feature_data(args.input), args.train_ratio, args.validation_ratio
        )
        save_datasets(datasets, scaler, output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")

    for name, dataset in datasets.items():
        dates = dataset["dates"]
        print(f"{name}  {len(dates)} 行  {dates[0]} 至 {dates[-1]}")
    print(output)


if __name__ == "__main__":
    main()
