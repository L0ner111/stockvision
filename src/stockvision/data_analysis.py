"""Research reports for a single stock's cleaned daily bars."""

import argparse
from os import environ
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "603019_daily_clean.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "data" / "reports"


def descriptive_statistics(data):
    """Summarize numeric fields, including the number of missing values."""
    numeric = data.select_dtypes(include="number")
    summary = numeric.describe().T
    summary["missing"] = numeric.isna().sum()
    return summary.rename_axis("field")


def analyze_price_trend(close, windows=(5, 20, 60)):
    """Compute trailing simple moving averages in observed sessions."""
    trend = close.rename("close").to_frame()
    for window in windows:
        trend[f"ma_{window}"] = close.rolling(window).mean()
    return trend


def analyze_returns(close):
    """Compute close-to-close simple returns and distribution statistics."""
    returns = close.div(close.shift(1)).sub(1).rename("return")
    summary = returns.describe()
    summary["skewness"] = returns.skew()
    summary["excess_kurtosis"] = returns.kurt()
    return returns, summary.rename("value")


def analyze_autocorrelation(returns, max_lag=20):
    """Compute lagged Pearson correlations on the original session grid."""
    rows = []
    for lag in range(1, max_lag + 1):
        shifted = returns.shift(lag)
        pair_count = (returns.notna() & shifted.notna()).sum()
        correlation = returns.corr(shifted) if pair_count >= 2 else float("nan")
        rows.append((lag, correlation, pair_count))
    return pd.DataFrame(rows, columns=["lag", "autocorrelation", "paired_count"]).set_index("lag")


def analyze_volatility(returns, window=20, sessions_per_year=252):
    """Measure annualized rolling volatility and clustering via squared-return ACF."""
    volatility = returns.rolling(window).std() * sessions_per_year ** 0.5
    return volatility.rename("annualized_volatility"), analyze_autocorrelation(returns.pow(2))


def analyze_volume(volume, returns, window=20):
    """Summarize volume and its same-session relationship with price changes."""
    daily = pd.DataFrame({
        "volume": volume,
        "volume_ma": volume.rolling(window).mean(),
        "return": returns,
        "absolute_return": returns.abs(),
    })
    return daily, daily[["volume", "return", "absolute_return"]].corr()


def analyze_feature_ic(features, future_returns):
    """Compute time-series Pearson IC and Spearman rank IC for each feature."""
    rows = []
    for name, feature in features.items():
        paired = pd.concat([feature.rename("feature"), future_returns.rename("target")], axis=1).dropna()
        pearson = rank_ic = float("nan")
        if paired["feature"].nunique() > 1 and paired["target"].nunique() > 1:
            pearson = paired["feature"].corr(paired["target"])
            ranks = paired.rank()
            rank_ic = ranks["feature"].corr(ranks["target"])
        rows.append((name, len(paired), pearson, rank_ic))
    return pd.DataFrame(
        rows, columns=["feature", "paired_count", "pearson_ic", "spearman_ic"]
    ).set_index("feature")


def analyze_label_distribution(future_returns):
    """Count up and non-up labels using usable next-session returns."""
    valid = future_returns.dropna()
    up = int(valid.gt(0).sum())
    distribution = pd.DataFrame(
        {"count": [len(valid) - up, up]}, index=pd.Index(["non_up", "up"], name="label")
    )
    distribution["proportion"] = distribution["count"].div(len(valid) or float("nan"))
    return distribution


def generate_report(data, output_dir=DEFAULT_REPORT_DIR):
    """Save research tables and figures for one stock."""
    required = {"date", "symbol", "close", "volume"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if data.empty or data["symbol"].nunique(dropna=False) != 1 or data["symbol"].isna().any():
        raise ValueError("Expected daily bars for exactly one identified stock.")
    daily = data.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    if daily["date"].isna().any() or daily["date"].duplicated().any():
        raise ValueError("Resolve missing, invalid, or duplicate dates in the cleaned data first.")
    daily = daily.set_index("date").sort_index()
    daily["close"] = daily["close"].where(daily["close"].gt(0) & daily["close"].lt(float("inf")))
    daily["volume"] = daily["volume"].where(daily["volume"].ge(0) & daily["volume"].lt(float("inf")))

    trend = analyze_price_trend(daily["close"])
    returns, return_summary = analyze_returns(daily["close"])
    future_returns = returns.shift(-1)
    acf = analyze_autocorrelation(returns)
    volatility, squared_acf = analyze_volatility(returns)
    volume, volume_corr = analyze_volume(daily["volume"], returns)
    features = pd.DataFrame({
        "return": returns,
        "close_to_ma_20": trend["close"].div(trend["ma_20"]).sub(1),
        "annualized_volatility": volatility,
        "relative_volume_20": volume["volume"].div(volume["volume_ma"].where(volume["volume_ma"].gt(0))),
    })
    ic = analyze_feature_ic(features, future_returns)
    labels = analyze_label_distribution(future_returns)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "descriptive_statistics": descriptive_statistics(daily),
        "price_trend": trend,
        "daily_returns": returns,
        "return_distribution": return_summary,
        "return_autocorrelation": acf,
        "rolling_volatility": volatility,
        "squared_return_autocorrelation": squared_acf,
        "daily_volume": volume,
        "volume_correlations": volume_corr,
        "feature_ic": ic,
        "label_distribution": labels,
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", encoding="utf-8-sig")

    figure = Figure(figsize=(12, 15), layout="constrained")
    FigureCanvasAgg(figure)
    windows_font = Path(environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    chinese_font = FontProperties(
        fname=windows_font if windows_font.is_file() else None,
        family=["Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", "SimHei", "sans-serif"],
    )
    axes = figure.subplots(5, 2).ravel()
    for column in trend:
        label = "收盘价" if column == "close" else f"{column.removeprefix('ma_')} 日均线"
        axes[0].plot(trend.index, trend[column], label=label, linewidth=0.9)
    axes[0].legend(prop=chinese_font)
    axes[1].plot(returns.index, returns, linewidth=0.7)
    axes[2].hist(returns.dropna(), bins=50)
    axes[3].bar(acf.index, acf["autocorrelation"])
    axes[4].plot(volatility.index, volatility, linewidth=0.9)
    axes[5].bar(squared_acf.index, squared_acf["autocorrelation"])
    axes[6].plot(volume.index, volume["volume"], alpha=0.5)
    axes[6].plot(volume.index, volume["volume_ma"], label="20 日均量")
    axes[6].legend(prop=chinese_font)
    axes[7].scatter(volume["volume"], volume["absolute_return"], s=5, alpha=0.3)
    feature_labels = {
        "return": "当日收益率",
        "close_to_ma_20": "收盘价相对 20 日均线偏离率",
        "annualized_volatility": "年化波动率",
        "relative_volume_20": "相对 20 日均量",
    }
    axes[8].barh(range(len(ic)), ic["spearman_ic"])
    axes[8].set_yticks(range(len(ic)), labels=[feature_labels[name] for name in ic.index],
                       fontproperties=chinese_font)
    label_names = {"non_up": "非上涨", "up": "上涨"}
    axes[9].bar(range(len(labels)), labels["count"])
    axes[9].set_xticks(range(len(labels)), labels=[label_names[name] for name in labels.index],
                       fontproperties=chinese_font)
    chart_labels = (
        ("收盘价与均线", "交易日期", "价格（元）"),
        ("日收益率", "交易日期", "收益率"),
        ("日收益率分布", "收益率", "频数"),
        ("收益率自相关", "滞后阶数", "自相关系数"),
        ("20 日滚动年化波动率", "交易日期", "年化波动率"),
        ("平方收益率自相关", "滞后阶数", "自相关系数"),
        ("成交量与均量", "交易日期", "成交量（股）"),
        ("成交量与绝对收益率", "成交量（股）", "绝对收益率"),
        ("特征与下一交易日收益率的秩相关", "斯皮尔曼秩相关系数", "特征"),
        ("下一交易日涨跌类别分布", "类别", "样本数"),
    )
    for axis, (title, xlabel, ylabel) in zip(axes, chart_labels):
        axis.set_title(title, fontproperties=chinese_font)
        axis.set_xlabel(xlabel, fontproperties=chinese_font)
        axis.set_ylabel(ylabel, fontproperties=chinese_font)
        axis.grid(axis="y", alpha=0.2)
    for index in (1, 4, 7):
        axes[index].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[2].xaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.suptitle(f"{daily['symbol'].iloc[0]} 日线行情研究", fontproperties=chinese_font, fontsize=16)
    figure.savefig(output_dir / "research_charts.png", dpi=160)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Analyze a cleaned A-share daily CSV")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.input, encoding="utf-8-sig", dtype={"symbol": "string"})
    output_dir = args.output_dir or DEFAULT_REPORT_DIR / args.input.stem
    print(generate_report(data, output_dir))


if __name__ == "__main__":
    main()
