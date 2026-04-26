# F1 Undercut Strategy Prediction Project
## Pit stops analysis anf try to pridict the proper pit in time

本项目基于 Formula 1 历史比赛数据，构建用于分析和预测 undercut 策略效果的机器学习流程。项目从进站记录、圈速、比赛结果、车手、车队和赛道信息中提取特征，最终训练逻辑回归和随机森林模型，分别预测：

- **综合成功**：包括反超成功，以及虽然没有反超但与前车差距缩小；
- **反超成功**：只统计进站策略后实际完成对前车的反超。

## 1. Project Structure

```text
F1/
├── analysis.py                    # 数据加载、清洗、特征工程和最终数据集构建
├── logistic_regression_model.py   # 逻辑回归模型训练、评估和 SHAP 解释
├── random_forest_model.py         # 随机森林模型训练、评估和 SHAP 解释
├── data/                          # 原始 CSV 数据和部分输出图像
│   ├── races.csv
│   ├── drivers.csv
│   ├── constructors.csv
│   ├── pit_stops.csv
│   ├── lap_times.csv
│   ├── results.csv
│   └── circuits.csv
└── plots/                         # 模型生成的 SHAP 图像
```

`analysis.py` 会自动在常见路径中查找 CSV 文件，例如当前目录下的 `data/`、`F1/data/` 或 `F1/data/archive/`。因此，只要数据文件位于这些目录之一，通常不需要手动修改路径。

## 2. Data Sources
来源：https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020/data
项目主要使用以下 CSV 文件：

| File | Purpose |
|---|---|
| `races.csv` | 比赛年份、赛道、总圈数等信息 |
| `drivers.csv` | 车手基础信息，用于计算年龄等特征 |
| `constructors.csv` | 车队信息 |
| `pit_stops.csv` | 进站圈数、进站时长等核心数据 |
| `lap_times.csv` | 每位车手每圈用时与名次 |
| `results.csv` | 比赛结果、发车位、车队 ID 等信息 |
| `circuits.csv` | 赛道名称和赛道 ID |

## 3. Main Workflow

### 3.1 Data Loading and Cleaning

`analysis.py` 首先加载项目所需的 CSV 文件，并对 `pit_stops.csv` 进行清洗：

1. 将 `milliseconds` 转换为数值型；
2. 新增 `seconds` 列；
3. 删除无效进站时间；
4. 使用 IQR 方法去除异常进站时间；
5. 对进站时间生成 Z-score 标准化列。

清洗后的数据会保存为：

```python
data['pit_stops_clean']
```

### 3.2 2024 Season Dataset Construction

项目进一步构建 2024 赛季的增强数据集，将进站数据与比赛、车手、车队和赛道信息合并，形成：

```python
data['enhanced_2024']
```

该数据集用于后续计算赛道平均进站时间、车队平均进站时间等特征。

### 3.3 First Pit Stop Extraction

项目以每位车手在每场比赛中的第一次进站为分析对象。主要步骤包括：

1. 选取每位车手每场比赛的首次进站；
2. 找到进站前一圈；
3. 根据 `lap_times.csv` 计算该车手在进站前一圈的累计用时；
4. 找到该圈位于其前方的车手；
5. 计算与前车的时间差。

核心中间数据包括：

```python
data['first_pit_df']
data['first_pit_with_cum_before']
data['first_pit_with_gap']
```

### 3.4 Undercut Candidate Selection

本项目将 undercut candidate 定义为：

> 当前车手比目标对手更早进站。

也就是说，若当前车手的首次进站圈数小于前车的首次进站圈数，则该记录会被保留为 undercut 候选样本。

对应输出为：

```python
data['first_pit_undercut_candidates']
```

### 3.5 Outcome Definition

项目在对手进站后两圈观察双方累计用时和位置变化，并构造两个标签：

| Label | Meaning |
|---|---|
| `label_overall` | 综合成功：反超成功，或没有反超但差距缩小 |
| `label_hard` | 反超成功：只统计实际完成反超的情况 |

其中：

- `hard_success = 1` 表示进站策略后当前车手累计用时小于对手，即完成反超；
- `soft_success = 1` 表示没有完成反超，但 `gap_after < gap_before`，即与前车差距缩小；
- `label_overall = 1` 表示 `hard_success` 或 `soft_success` 至少一个成立；
- `label_hard = 1` 只表示 `hard_success` 成立。

### 3.6 Feature Engineering

最终机器学习数据集保存为：

```python
data['undercut_dataset']
```

主要特征包括：

| Feature | Meaning |
|---|---|
| `gap_before_sec` | 进站前与对手的时间差 |
| `position_in` | 进站前一圈的当前名次 |
| `race_progress` | 进站发生时的比赛进度 |
| `driver_age` | 车手年龄 |
| `circuit_avg_pit_sec` | 对应赛道的平均进站时间 |
| `team_avg_pit_sec` | 对应车队的平均进站时间 |
| `gain_est_sec` | 估计的新胎收益 |
| `net_advantage_sec` | 估计收益与进站前差距之间的相对优势 |
| `overtake_difficulty` | 赛道超车难度，基于历史位置变化估计 |

## 4. Model Training

项目包含两个模型脚本。

### 4.1 Logistic Regression

运行：

```bash
python logistic_regression_model.py
```

该脚本会：

1. 导入 `analysis.py` 生成的 `undercut_dataset`；
2. 分别训练 `label_overall` 和 `label_hard` 两个逻辑回归模型；
3. 使用 `StandardScaler` 对特征做 Z-score 标准化；
4. 输出 Accuracy、Precision、Recall、F1、ROC AUC；
5. 计算 F1 最优阈值和 Youden J 最优阈值；
6. 输出混淆矩阵和分类报告；
7. 使用 SHAP 生成模型解释图。

逻辑回归使用的主要特征为：

```python
[
    'gap_before_sec',
    'circuit_avg_pit_sec',
    'position_in',
    'race_progress',
    'team_avg_pit_sec',
    'driver_age',
    'gain_est_sec',
    'overtake_difficulty'
]
```

### 4.2 Random Forest

运行：

```bash
python random_forest_model.py
```

该脚本会：

1. 导入 `analysis.py` 生成的 `undercut_dataset`；
2. 分别训练 `label_overall` 和 `label_hard` 两个随机森林模型；
3. 输出 Accuracy、Precision、F1、ROC AUC；
4. 输出分类报告和混淆矩阵；
5. 输出特征重要性；
6. 使用 SHAP 生成模型解释图。

随机森林对两个标签使用了不同的特征组合：

```python
# label_overall
[
    'gap_before_sec',
    'circuit_avg_pit_sec',
    'position_in',
    'team_avg_pit_sec',
    'driver_age',
    'overtake_difficulty'
]

# label_hard
[
    'gap_before_sec',
    'circuit_avg_pit_sec',
    'position_in',
    'race_progress',
    'team_avg_pit_sec',
    'overtake_difficulty'
]
```

## 5. Outputs

运行脚本后，项目会生成以下输出：

| Output | Description |
|---|---|
| Console logs | 数据清洗、样本量、标签分布、模型指标等信息 |
| `data['undercut_dataset']` | 最终用于机器学习的 DataFrame |
| `data/gap_pre_boxplot.png` | 进站前与前车时间差的箱线图 |
| `plots/lr_label_overall_shap_summary.png` | 逻辑回归综合成功模型 SHAP summary plot |
| `plots/lr_label_overall_shap_bar.png` | 逻辑回归综合成功模型 SHAP bar plot |
| `plots/lr_label_hard_shap_summary.png` | 逻辑回归反超成功模型 SHAP summary plot |
| `plots/lr_label_hard_shap_bar.png` | 逻辑回归反超成功模型 SHAP bar plot |
| `plots/rf_label_overall_shap_summary.png` | 随机森林综合成功模型 SHAP summary plot |
| `plots/rf_label_overall_shap_bar.png` | 随机森林综合成功模型 SHAP bar plot |
| `plots/rf_label_hard_shap_summary.png` | 随机森林反超成功模型 SHAP summary plot |
| `plots/rf_label_hard_shap_bar.png` | 随机森林反超成功模型 SHAP bar plot |

## 6. Installation

建议使用 Python 3.10 或以上版本。

安装依赖：

```bash
pip install pandas numpy matplotlib scikit-learn shap
```

如果使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
pip install pandas numpy matplotlib scikit-learn shap
```

## 7. How to Run

推荐运行顺序：

```bash
python analysis.py
python logistic_regression_model.py
python random_forest_model.py
```

也可以直接运行模型脚本，因为两个模型脚本都会导入 `analysis.py`，并自动触发数据构建流程。

## 8. Key Concepts

### Undercut

Undercut 指车手比前方对手更早进站，希望通过新胎速度优势在对手进站后完成反超，或至少缩小时间差。

### 综合成功

综合成功包括两类结果：

1. 当前车手在对手进站后完成反超；
2. 当前车手虽然没有反超，但与对手之间的时间差缩小。

### 反超成功

反超成功只统计更严格的结果：当前车手在策略窗口后实际领先对手。

### Net Advantage

`net_advantage_sec` 用于估计 undercut 的相对收益。它将新胎带来的潜在圈速收益与进站前时间差进行比较，用于衡量该次提前进站是否具备策略优势。

## 9. Notes

- 当前项目主要分析 2024 赛季数据。
- `label_overall` 和 `label_hard` 是两个不同难度的预测任务，前者口径更宽，后者口径更严格。
- 逻辑回归模型更便于解释特征方向，随机森林模型更适合捕捉非线性关系。
- SHAP 图用于辅助解释模型如何使用各项策略特征进行预测。
- 数据量较小时，模型指标可能受到训练/测试划分和标签分布影响，建议在论文或报告中结合样本量说明结果。
