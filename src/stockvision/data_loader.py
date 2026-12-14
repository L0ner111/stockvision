"""Download and inspect historical A-share daily prices."""

import akshare as ak
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# 股票基本信息
symbol = "603019"
stock_name = "中科曙光"

# 排除当天尚未确认的行情
end_date = (
    datetime.now(ZoneInfo("Asia/Shanghai"))
    - timedelta(days=1)
).strftime("%Y%m%d")

# 下载历史日线数据
data = ak.stock_zh_a_hist_em(
    symbol=symbol,
    period="daily",
    start_date="20141106",
    end_date=end_date,
    # adjust="hfq"              #后复权
    adjust=""                   #不复权
)

# 检查是否下载成功
if data.empty:
    raise ValueError("股票数据下载失败")

# 查看数据
print("\n股票名称：", stock_name)
print("\n前5行数据：")
print(data.head())

print("\n最近5行数据：")
print(data.tail())

print("\n数据规模：", data.shape)

print("\n缺失值统计：")
print(data.isnull().sum())

# 保存至项目根目录下的 data/raw
root = Path(__file__).resolve().parents[2]
save_dir = root / "data" / "raw"
save_dir.mkdir(parents=True, exist_ok=True)

file_path = save_dir / "603019_daily.csv"

# 保存到 test.py 所在目录
# file_path = Path(__file__).resolve().parent / "603019_daily.csv"

data.to_csv(
    file_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n数据下载成功！")
print("保存路径：", file_path)
