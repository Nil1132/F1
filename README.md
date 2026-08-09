# F1 Undercut Strategy Prediction (v3)

> v3 实现说明：`build_dataset.py` 现在会独立生成
> `data/undercut_dataset_v3.csv`；v3 的实验入口为 `run_v3.py`。
> v2 数据集和报告保留为历史输出。

## v3：条件可行性分析

v3 保持原始任务边界：预测**已经发生的**首次 undercut 的结果。不推荐车队是否应当 undercut，因此不对未发生的 overcut 或继续留场结果作因果推断。

### 无泄露新增特征

对于第 P 圈进站，v3 仅从 P−5 至 P−1 圈派生：

- 我方/对手最近三圈的中位圈速；
- 双方最近五圈的圈速退化斜率及其差值；
- 可在进站前观察到的异常慢圈标记（最后一圈超过此前圈速中位数的 1.15 倍）。

实际进站耗时、自己的出站后 gain、对手未来进站圈，以及结算窗口内的 SC/VSC 信息仍不作为特征。`pre_pit_anomaly` 也用于正常窗口的敏感性报告，但不被宣称为所有被迫进站的完整识别规则。

为聚焦正常比赛中的主动 undercut，v3 剔除决策时已经检测到 SC/VSC 的进站（P−1 或 P 圈）。这不同于结算窗口内后续发生的 SC/VSC：后者在决策时未知，不能用于训练时过滤，只保留为事后可预测性诊断。现有数据没有逐圈官方 VSC 状态，因此该过滤仅覆盖由圈速与赛级闸门检测到的 SC/VSC 区间。

### 开发期与最终评估协议

特征与模型决策使用滚动的外层测试：

| 外层测试年 | 训练数据 |
|---|---|
| 2022 | 2018、2019、2021 |
| 2023 | 2018、2019、2021、2022 |
| 2024 | 2024 年之前的全部数据 |

所有模型使用同一特征集合。XGB 在训练集最后一个时间有效区块上选择树数，随后以完整外层训练集重新拟合。v3 同时比较小型 MLP（d→16→1）和复杂 MLP（d→64→32→1，含 BatchNorm 与  Dropout）；两者均在最后一个时间有效区块上选择训练轮数，再以完整训练集重训并平均五个随机种子。报告包含 ROC-AUC、PR-AUC、Brier score、以比赛为聚类单位的 bootstrap AUC 区间，以及两个 MLP 的配对 AUC差值区间。

当前 v3 结果（`results/v3_report.json`）中，RF 在 2024 的点估计最佳（AUC 0.8209；比赛级 bootstrap 95% CI 0.7338–0.8817），XGB 为 0.7893（0.7045–0.8560）。区间重叠，因此 v3 不宣称 RF 显著优于 XGB。复杂 MLP 在 2024 的 AUC 为 0.7323，小型 MLP 为 0.7029；配对差值为 0.0294（95% CI −0.0157–0.0701），且三个外层测试年的差值区间均跨 0，因此没有证据表明复杂架构稳定优于小型架构。由于 v2 已经查看过 2024 结果，它应表述为时间外推评估，而非新的、未接触的锁箱测试。

### 3 秒假设

v3 预先指定的假设以已发生 undercut 为条件：

> `gap_before_sec <= 3` 的样本，其 Y+2 hard-success 率高于车距超过 3 秒的样本。

报告提供 2.0 / 2.5 / 3.0 / 3.5 秒的敏感性行，以及 3 秒成功率差的比赛级bootstrap CI。2018–2024 总体差异为正（95% CI 0.2963–0.4153），支持它是一个可行窗口，而非唯一最优的不连续阈值。v3 还会在 ≤3 秒子集内重新训练 RF，并报告移除 `gap_before_sec` 的消融，以检验在控制基本车距约束后，赛前圈速与先验信息的额外价值。

运行 v3：

```bash
python build_dataset.py
python run_v3.py
```

### 总结

- v3 数据集包含 867 个 undercut 决策样本（2018–2024），其中 2024 时间外推测试集为 186 个样本。
- RF 在 2024 的 ROC-AUC 为 **0.8209**（比赛级 bootstrap 95% CI 0.7338–0.8817），XGB 为 0.7893（0.7045–0.8560）；区间重叠，因此不宣称 RF 显著优于 XGB。
- 复杂 MLP 在 2024 的 AUC 为 0.7323，小型 MLP 为 0.7029；配对差值的 95% CI 为 −0.0157–0.0701，三个外层测试年的区间均跨 0，没有证据表明复杂架构稳定更优。
- 3 秒可行窗口的 2018–2024 成功率差为正（比赛级 bootstrap 95% CI 0.2963–0.4153）；该结果支持 3 秒是可行窗口，但不支持把它解释为唯一最优的硬阈值。

## v2：历史方法与结果

预测车手**首次进站**能否对正前方车手完成 undercut(反超 / 缩小差距)。二分类、决策辅助定位:**只允许使用"进站决策那一刻"物理上已产生的信息**。

v2 是对 v1 管线的方法论重建,核心不是"做了个分类器",而是解决三个方法论问题:

1. **数据泄露的形式化修正** — 把每个特征按"决策时刻是否已发生"分类,黑名单特征只留作诊断;
2. **era 自然实验** — 用 2022 地面效应规则变化检验数据边界该不该合并 2018–2021;
3. **Empirical Bayes 统一框架** — 所有估计类特征(pit 时间、新胎收益、超车难度)统一为"往年先验 + 本场实时更新"的收缩估计,彻底消除全季聚合泄露。

### 结果速览(2024 测试集,时序切分)

| 模型 | 特征方式 | label_hard AUC | F1(最优阈值) | label_overall AUC |
|---|---|---|---|---|
| **RF(主力)** | B(prior/sample/n 三元组) | **0.788** | 0.640 | 0.623 |
| LR | A(EB 收缩单值) | 0.731 | 0.584 | 0.643 |
| MLP(PyTorch) | A | 0.724 | 0.618 | 0.434 |
| XGB | B | 0.717 | 0.641 | 0.539 |

- 训练 2022–2023(315 样本)→ 测试 2024(194 样本);LR、RF、XGB 的调参和阈值搜索走**比赛级时序 CV**，MLP 使用训练集最后 3 场作时间有效验证集。
- 合并 2018–2023(剔 2020)+ era 控制变量训练后:RF 0.788→**0.796**,LR 0.731→0.740(见 era 检验)。
- 树模型 > MLP,符合小表格数据的预期(Grinsztajn 2022)。

### 数据

Ergast/Kaggle F1 数据集(`data/archive/`:races/circuits/drivers/constructors/results/pit_stops/lap_times)+ 两个补充表:

- `circuit_data.csv` — circuit_type(street/traditional)、phy_diff;按大奖赛名称连接(含 São Paulo→Brazilian 等别名映射)
- `safety_car_predictor.csv` — 逐场 weather、num_of_sc、num_of_vsc;作 SC 圈推断的闸门

**数据边界**:2022–2024 为主(train 2022–23 / test 2024),2018/2019/2021 作 era 对照,2020 剔除(COVID)。最终数据集 `data/undercut_dataset_v2.csv`:916 样本(2022–24 共 509)。

### W1:era 自然实验

问题:2022 地面效应规则(设计目标就是改善跟车)是否改变超车模式,决定能否合并 2018–2021 数据。

方法:取新旧两 era 都办过的 **23 条赛道**,逐场统计真实超车次数(成对位置交换;排除第 1–2 圈、进站导致的交换、SC 圈及重启后 2 圈——SC 圈由圈速中位数 >1.3× 基线推断,race 级 SC 计数作闸门),各 era 取赛道中位数,Wilcoxon signed-rank 配对单侧检验(H1: 新规则超车更多)。

结果(`era_test.py`,`results/era_test_circuit_medians.csv`):

- 中位超车数 27 → 34(**+25.9%**),15/23 条赛道上升
- **p = 0.079**(排除 2021 sprint 周末 3 场后 p = 0.083)——方向明确但 **不显著**
- 已知混杂:Albert Park / Yas Marina / Barcelona 在两 era 之间改过布局

**决策(预注册规则)**:不显著 → 加 `is_ground_effect` 控制变量合并 2018–2024 训练。实证上合并确实略优(RF +0.008,LR +0.009 AUC),与检验结论自洽——这是偏差-方差在数据边界上的权衡:旧 era 分布略偏(era 检验的 +26% 方向性变化),但 +407 样本带来的方差收益更大。

### W2:标签与泄露修正

#### 标签(结算点 Y = 对手首停圈)

- `gap_before` = my_cum − opp_cum(我进站前一圈);`gap_after` 同理在 Y+2
- `label_hard` = gap_after < 0(反超);`label_overall` = hard | gap_change < 0
- **Y+5 双标签**:`label_sustained` = hard(Y2) & hard(Y5);`label_delayed` = ~hard(Y2) & hard(Y5)。Y+5 仅在退赛/DSQ/比赛结束时缺失(98.6% 可结算);SC 不排除(比赛固有部分)

**Y+2 充分性检验**:delayed 仅占 Y+5 正例 **0.7%**(2/298),远低于 15% 阈值 → Y+2 单点结算充分;87.6%(296/338)的 Y+2 反超在 Y+5 仍保持。

#### 泄露黑名单

`gap_after / gap_change`(即标签)、`pit_seconds`(实际进站耗时,决策时未发生)、自己的 `gain`(出站后圈速收益)、`num_dnfs`(赛后统计量)、`sc_in_window`(事后信息)。关键认知:**别人的 gain 是合法的**——比我早 ≥5 圈进站的车手,其出站后圈速在我决策时已发生。

#### Empirical Bayes 统一框架(`f1u/eb.py`)

所有估计特征:`estimate = (n·sample_median + k·prior_median) / (n + k)`,聚合统一 IQR 清洗后中位数(1.5×IQR,样本 <4 跳过)。**先验只用往年数据**([year−3, year−1] 剔 2020),更新只用本场决策时刻前已发生的数据:

| 特征 | 先验 | 本场更新 | 调优 k |
|---|---|---|---|
| circuit_pit | 往年该赛道全部进站 | 本场已完成进站 | 12 |
| my/opp_team_off | 往年该队相对本场中位的偏移 | 本场该队已完成进站 | 10 |
| gain | 往年同赛道首停 gain | 本场首停且 P+4 < 我进站圈的车手 | 8 |
| overtake_difficulty | 往年该赛道超车次数中位数(SC 圈剔除) | 纯先验,不更新 | — |

- **方式A**(LR/MLP):`tune_k()` 网格 + 时序 CV 调优后的收缩单值,只保留独立成分(circuit_pit_est / my_team_off_est / opp_team_off_est / gain_est / OD),不放 my/opp_pit_est 与 pit_time_diff 这类线性组合
- **方式B**(RF/XGB):prior / sample / n 三元组共 13 列,模型自学何时信先验何时信本场样本

`total_cost / net_advantage`(v1 特征)是已有特征的线性组合,直接删除,只保留成分。

#### 泄露量化(`quantify_leakage.py`)

| 协议 | AUC(label_hard) |
|---|---|
| v2 干净特征 + 时序切分(2024 测试) | **0.788**(时序 CV 0.717) |
| 加回 v1 式泄露特征 + 时序切分 | 0.787(时序 CV 0.738) |
| v1 式:随机 5 折 + 泄露特征 | 0.779 ± 0.037 |
| 随机 5 折 + 干净特征 | 0.755 ± 0.044 |

诚实结论:在重建后的干净管线上,泄露特征的虚高主要体现在 **CV 环节(+0.021)** 与随机切分协议(随机折内 +0.024);决策时刻特征(尤其 gap_before)已携带大部分信号,补泄露特征对 2024 测试几乎无增益。v1 的问题更多是**协议级**(随机切分跨年混合 + 全季聚合特征)而非单列特征。

### W3:模型、消融与诊断

- **LR**:StandardScaler + L2,C 时序 CV 搜索;VIF 诊断(my_pit_lap 16.6 / race_progress 19.8 为已知共线对,其余 <5)
- **RF(主力)**:max_depth/max_features/min_samples_leaf 网格,class_weight=balanced;最优 {depth=3, mf=0.5, leaf=5}
- **XGB**:两阶段调参(树结构 → 正则 + 降 lr),early stopping 20,scale_pos_weight
- **MLP**:d→64→32→1,BN+ReLU+Dropout(0.3),BCEWithLogitsLoss(pos_weight),标签平滑 0.05,梯度裁剪 1.0,验证集 = 训练集最后 3 场

#### 消融(2024 测试 AUC,label_hard / label_overall)

| 消融 | LR | RF |
|---|---|---|
| 基线 | 0.731 / 0.643 | 0.788 / 0.623 |
| ① 加回 total_cost & net_advantage | 0.730 / 0.648 | 0.790 / 0.601 |
| ② EB 特征换常数 | 0.739 / **0.585** | 0.788 / **0.554** |
| ③ RF 方式B → 方式A | — | 0.788 / 0.622 |
| ④ 删 phy_diff | 0.742 / 0.674 | 0.784 / 0.645 |

- **EB 特征的信息增量集中在 label_overall**(+0.058 LR / +0.069 RF):判断"能否缩小差距"需要 pit 时间/新胎收益的量化估计;而 label_hard 主要由 gap_before 决定(permutation importance 0.234,一档独大),EB 增量≈0
- 共线组合加回后 LR/RF 都几乎不动 → 泄露修正后共线性问题已被成分化解决
- phy_diff 可删(LR 上还略有提升),与预期一致(24/39 赛道都是 2,区分度低)
- 方式B vs 方式A 在 RF 上打平 → 三元组的自适应混合在此样本量下未体现优势

#### SC 分组诊断(RF,事后诊断)

| 窗口内有 SC | n | label_hard AUC |
|---|---|---|
| 无 | 163 | **0.822** |
| 有 | 31 | 0.493 |

安全车把 undercut 结算变成近似抛硬币——这正是 `sc_in_window` 必须排除在特征外的原因(事后信息),也界定了该问题的可预测性上限。

#### SHAP

最优 RF(方式B)上运行:`plots/v2_rf_shap_summary.png` / `v2_rf_shap_bar.png`;PR 曲线 `plots/v2_pr_curves_*.png`。gap_before 主导,其后为 circuit_pit_prior、车队偏移先验——方式B下模型主要在信先验,与小样本下收缩估计的预期一致。

### 复现

```bash
python era_test.py           # W1: era 检验 (results/era_test_*.csv)
python build_dataset.py      # W2: data/undercut_dataset_v2.csv (916×45)
python run_models.py         # W3: results/model_comparison.json + plots/
python quantify_leakage.py   # 泄露量化对照
```

```text
f1u/
├── common.py     # 数据加载、SC 圈推断、超车计数、累计圈速
├── eb.py         # Empirical Bayes 收缩框架
└── modeling.py   # 特征集定义、时序 CV、tune_k、指标
```

v1 遗留脚本(`analysis.py`、`logistic_regression_model.py`、`random_forest_model.py` 等)保留作对照,不再维护。
