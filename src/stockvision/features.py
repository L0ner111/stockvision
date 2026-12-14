"""Build daily model inputs and next-session direction labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_INPUT = PROCESSED_DIR / "603019_daily_clean.csv"
IDENTIFIER_COLUMNS = ["date", "symbol"]
LABEL_COLUMNS = ["target_date", "future_return", "label"]
FEATURE_COLUMNS = [
    "return_1d", "return_5d", "return_20d",
    "close_to_ma_5d", "close_to_ma_20d", "ma_5d_to_ma_20d",
    "relative_volume_20d", "relative_amount_20d", "turnover_rate",
    "return_volatility_5d", "return_volatility_20d", "intraday_range",
]
PRICE_COLUMNS = ["close", "high", "low"]
LIQUIDITY_COLUMNS = ["volume", "amount", "turnover_rate"]


def load_clean_data(path=DEFAULT_INPUT):
    """Read the cleaned CSV and preserve leading zeros in stock codes."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": "string"})


def calculate_momentum_features(data):
    """Calculate close-to-close returns over 1, 5, and 20 observed sessions."""
    close = data["close"]
    return pd.DataFrame({
        f"return_{window}d": close.div(close.shift(window)).sub(1)
        for window in (1, 5, 20)
    })


def calculate_trend_features(data):
    """Calculate relative distances between the close and trailing averages."""
    close = data["close"]
    ma_5 = close.rolling(5).mean()
    ma_20 = close.rolling(20).mean()
    return pd.DataFrame({
        "close_to_ma_5d": close.div(ma_5).sub(1),
        "close_to_ma_20d": close.div(ma_20).sub(1),
        "ma_5d_to_ma_20d": ma_5.div(ma_20).sub(1),
    })


def calculate_liquidity_features(data):
    """Measure relative trading activity and retain the daily turnover ratio."""
    volume, amount = data["volume"], data["amount"]
    volume_average = volume.rolling(20).mean()
    amount_average = amount.rolling(20).mean()
    return pd.DataFrame({
        "relative_volume_20d": volume.div(volume_average.where(volume_average.gt(0))),
        "relative_amount_20d": amount.div(amount_average.where(amount_average.gt(0))),
        "turnover_rate": data["turnover_rate"],
    })


def calculate_volatility_features(data, daily_returns=None):
    """Calculate rolling daily-return volatility and relative high-low range."""
    close = data["close"]
    if daily_returns is None:
        daily_returns = close.div(close.shift(1)).sub(1)
    high, low = data["high"], data["low"]
    return pd.DataFrame({
        "return_volatility_5d": daily_returns.rolling(5).std(),
        "return_volatility_20d": daily_returns.rolling(20).std(),
        "intraday_range": high.sub(low).where(high.ge(low)).div(close),
    })


def build_features(data):
    """Build numeric features from chronological daily bars for one stock."""
    momentum = calculate_momentum_features(data)
    features = pd.concat([
        momentum,
        calculate_trend_features(data),
        calculate_liquidity_features(data),
        calculate_volatility_features(data, momentum["return_1d"]),
    ], axis=1)
    return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def create_labels(data):
    """Label the next observed close-to-close return in chronological data."""
    close = data["close"]
    future_return = close.shift(-1).div(close).sub(1).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({
        "target_date": data["date"].shift(-1),
        "future_return": future_return,
        "label": future_return.gt(0).where(future_return.notna()).astype("Int8"),
    })


def extract_latest_features(features):
    """Return the newest dated feature row and report incomplete inputs."""
    if features.empty:
        raise ValueError("没有可用于预测的交易记录")
    latest = features.nlargest(1, "date")[IDENTIFIER_COLUMNS + FEATURE_COLUMNS]
    valid = np.isfinite(latest[FEATURE_COLUMNS].to_numpy(dtype=float, na_value=np.nan))[0]
    if not valid.all():
        missing = ", ".join(name for name, usable in zip(FEATURE_COLUMNS, valid) if not usable)
        date = latest["date"].iloc[0].strftime("%Y-%m-%d")
        raise ValueError(f"最新交易日 {date} 的特征不完整：{missing}")
    return latest.reset_index(drop=True)


def prepare_daily_bars(data):
    """Validate, sort and sanitize daily bars before computing features."""
    required = set(IDENTIFIER_COLUMNS + PRICE_COLUMNS + LIQUIDITY_COLUMNS)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"缺少必需字段：{', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("清洗数据没有交易记录")

    daily = data.copy()
    daily["symbol"] = daily["symbol"].astype("string").str.strip()
    if daily["symbol"].nunique() != 1 or not daily["symbol"].str.fullmatch(r"[0-9]{6}", na=False).all():
        raise ValueError("请输入一只股票的日线数据，股票代码须为六位数字")

    daily["date"] = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="coerce").dt.normalize()
    if daily["date"].isna().any() or daily["date"].duplicated().any():
        raise ValueError("请先核查无效或重复的交易日期")
    daily = daily.sort_values("date").reset_index(drop=True)

    for column in PRICE_COLUMNS + LIQUIDITY_COLUMNS:
        values = pd.to_numeric(daily[column], errors="coerce").astype(float)
        valid = values.gt(0) if column in PRICE_COLUMNS else values.ge(0)
        daily[column] = values.where(valid & np.isfinite(values))

    return daily


def prepare_feature_dataset(data):
    """Return chronological labeled history and a single current feature row."""
    daily = prepare_daily_bars(data)
    features = daily[IDENTIFIER_COLUMNS].join(build_features(daily))
    latest = extract_latest_features(features)
    history = features.join(create_labels(daily)).dropna(subset=FEATURE_COLUMNS + LABEL_COLUMNS)
    return history.reset_index(drop=True), latest


def save_feature_data(data, path):
    """Write a feature table to CSV and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    return path


def main():
    parser = argparse.ArgumentParser(description="从清洗后的日线构建模型特征")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="清洗后的日线 CSV")
    parser.add_argument("--output-dir", type=Path, help="输出目录，默认与输入文件相同")
    args = parser.parse_args()

    output_dir = args.output_dir or args.input.parent
    stem = args.input.stem.removesuffix("_clean")
    history_path = output_dir / f"{stem}_features.csv"
    latest_path = output_dir / f"{stem}_latest_features.csv"
    if args.input.resolve() in {history_path.resolve(), latest_path.resolve()}:
        parser.error("输出文件不能覆盖输入 CSV")

    try:
        history, latest = prepare_feature_dataset(load_clean_data(args.input))
    except ValueError as error:
        parser.exit(1, f"{error}\n")

    save_feature_data(history, history_path)
    save_feature_data(latest, latest_path)
    print(f"历史样本 {len(history)} 行：{history_path}")
    print(f"最新样本 {latest['date'].iloc[0]:%Y-%m-%d}：{latest_path}")


if __name__ == "__main__":
    main()
