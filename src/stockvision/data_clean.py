"""Clean raw AKShare A-share daily CSV files."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COLUMN_NAMES = {
    "日期": "date",
    "股票代码": "symbol",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amplitude",
    "涨跌幅": "pct_change",
    "涨跌额": "price_change",
    "换手率": "turnover_rate",
}
NUMERIC_COLUMNS = list(COLUMN_NAMES.values())[2:]
PERCENT_COLUMNS = ["amplitude", "pct_change", "turnover_rate"]


def load_raw_data(path=RAW_DIR / "603019_daily.csv"):
    """Read raw fields as text, preserving leading zeros and original values."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype="string", keep_default_na=False)


def rename_columns(data):
    """Map AKShare column names to the project's English names."""
    renamed = data.rename(columns=COLUMN_NAMES)
    if not renamed.columns.is_unique:
        raise ValueError("字段重命名后出现重复列")
    missing = set(COLUMN_NAMES.values()).difference(renamed.columns)
    if missing:
        raise ValueError(f"缺少必需字段：{', '.join(sorted(missing))}")
    return renamed


def convert_data_types(data):
    """Parse ISO dates, six-digit stock codes, and finite numeric values."""
    converted = data.copy()
    converted["date"] = pd.to_datetime(
        converted["date"].astype("string").str.strip(),
        format="%Y-%m-%d",
        errors="coerce",
    )
    symbols = converted["symbol"].astype("string").str.strip()
    converted["symbol"] = symbols.where(symbols.str.fullmatch(r"[0-9]{6}", na=False))
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(converted[column], errors="coerce")
        converted[column] = values.replace([float("inf"), float("-inf")], pd.NA)
    return converted


def normalize_units(data):
    """Convert hands to shares and percentage points to ratios. Amount is in CNY."""
    normalized = data.copy()
    normalized["volume"] = normalized["volume"] * 100
    normalized[PERCENT_COLUMNS] = normalized[PERCENT_COLUMNS] / 100
    return normalized


def remove_duplicates(data):
    """Drop identical rows and preserve records with conflicting field values."""
    return data.drop_duplicates().copy()


def handle_missing_values(data, *, symbol=None, blank_symbol=None):
    """Repair blank codes when the stock identity is known and flag remaining gaps."""
    cleaned = data.copy()
    if symbol is not None:
        cleaned.loc[blank_symbol, "symbol"] = symbol
    required = list(COLUMN_NAMES.values())
    missing = cleaned[required].isna()
    cleaned["has_missing_values"] = missing.any(axis=1)
    cleaned["missing_fields"] = [
        ",".join(column for column, absent in zip(required, row) if absent)
        for row in missing.itertuples(index=False, name=None)
    ]
    return cleaned


def sort_data(data):
    """Sort chronologically, keeping rows with unknown dates at the end."""
    return data.sort_values("date", kind="stable", na_position="last").reset_index(drop=True)


def clean_data(data, *, symbol=None):
    """Run the cleaning pipeline on raw AKShare data."""
    renamed = rename_columns(remove_duplicates(data))
    codes = renamed["symbol"].astype("string").str.strip()
    blank = codes.isna() | codes.eq("").fillna(False)
    if symbol is not None:
        if len(symbol) != 6 or not symbol.isascii() or not symbol.isdecimal():
            raise ValueError("股票代码必须是六位数字")
        observed = codes[codes.str.fullmatch(r"[0-9]{6}", na=False)]
        if observed.ne(symbol).any():
            raise ValueError("指定的股票代码与原始数据不一致")
    converted = convert_data_types(renamed)
    return sort_data(handle_missing_values(normalize_units(converted), symbol=symbol, blank_symbol=blank))


def save_clean_data(data, path=PROCESSED_DIR / "603019_daily_clean.csv"):
    """Save the cleaned CSV and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    return path


def main():
    parser = argparse.ArgumentParser(description="清洗本地 A 股日线 CSV")
    parser.add_argument("--input", type=Path, default=RAW_DIR / "603019_daily.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--symbol", help="用明确指定的六位股票代码补齐空白代码")
    args = parser.parse_args()

    output = args.output or PROCESSED_DIR / f"{args.input.stem}_clean.csv"
    if output.resolve() == args.input.resolve():
        parser.error("清洗结果的输出路径必须与原始文件不同")
    cleaned = clean_data(load_raw_data(args.input), symbol=args.symbol)
    path = save_clean_data(cleaned, output)
    print(f"已保存 {len(cleaned)} 行，含缺失字段的行数为 {cleaned['has_missing_values'].sum()}")
    print(path)


if __name__ == "__main__":
    main()
