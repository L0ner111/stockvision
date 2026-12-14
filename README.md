# StockVision AI

用单只股票的历史日线估计下一交易日的上涨概率。

## 目录结构

```text
src/stockvision/
  __init__.py
  app.py           Streamlit 页面入口
  data_loader.py   下载、缓存和检查日线行情
  features.py      计算特征和次日涨跌标签
  model.py         按时间划分样本、训练并预测
  evaluation.py    计算样本外指标并比较基准
data/
  raw/             下载的日线行情
  processed/       清洗结果、特征和标签表
  dataset/         训练、验证和测试数据集
requirements.txt   Python 依赖
```

数据目录中的生成文件由 Git 忽略。

## 本地启动

在项目根目录的 PowerShell 中运行。已有 `.venv` 时跳过第一条命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/stockvision/app.py
```

当前页面为占位界面。先在 `src/stockvision/data_loader.py` 实现 AAPL 日线下载和检查，再把结果保存到 `data/raw/`。
