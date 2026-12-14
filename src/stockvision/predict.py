"""Predict direction for the session following a feature row."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .features import DEFAULT_INPUT, PROCESSED_DIR, build_features, load_clean_data, prepare_daily_bars
    from .model import DEFAULT_MODEL, load_model
else:
    from features import DEFAULT_INPUT, PROCESSED_DIR, build_features, load_clean_data, prepare_daily_bars
    from model import DEFAULT_MODEL, load_model


DEFAULT_FEATURES = DEFAULT_INPUT


def predict_next_session(feature_path=None, model_path=DEFAULT_MODEL):
    model, checkpoint = load_model(model_path)
    sequence_model = checkpoint["model_type"] == "lstm"
    if feature_path is None:
        feature_path = DEFAULT_FEATURES if sequence_model else PROCESSED_DIR / "603019_daily_latest_features.csv"
    data = load_clean_data(feature_path)
    columns = checkpoint["feature_columns"]
    if sequence_model:
        daily = prepare_daily_bars(data)
        window = checkpoint["input_shape"][0]
        if len(daily) < window:
            raise ValueError(f"预测需要至少 {window} 条连续的有效特征")
        data = daily[["date", "symbol"]].join(build_features(daily)).tail(window)
    missing = set(columns + ["date", "symbol"]).difference(data.columns)
    if missing:
        raise ValueError(f"预测文件缺少字段：{', '.join(sorted(missing))}")
    if not sequence_model and len(data) != 1:
        raise ValueError("预测文件须包含一条最新交易日的特征记录")

    raw = data[columns].to_numpy(dtype=np.float64, na_value=np.nan)
    standardized = ((raw - checkpoint["scaler_mean"].numpy()) / checkpoint["scaler_scale"].numpy()).astype(np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError("预测窗口含缺失或无效特征，请检查最新日线及其回看区间")
    if sequence_model:
        standardized = standardized[None, :, :]
    with torch.inference_mode():
        probability = model(torch.from_numpy(standardized)).sigmoid().item()

    return {
        "symbol": str(data["symbol"].iloc[-1]),
        "as_of_date": str(data["date"].iloc[-1])[:10],
        "horizon_sessions": 1,
        "up_probability": probability,
        "direction": "上涨" if probability >= 0.5 else "非上涨",
    }


def main():
    parser = argparse.ArgumentParser(description="预测下一交易日的涨跌方向")
    parser.add_argument("--features", type=Path, help="LSTM 使用清洗后的日线 CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(json.dumps(predict_next_session(args.features, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
