## gain_est 优化总结报告

### 1. 优化前的问题

#### 数据质量问题：
- **数据泄露严重**: 14.3% 的记录使用了自己的 gain_ms（早期进站达 20.2%）
- **标准差过大**: 8939 ms，预测不稳定
- **异常值多**: 10.3% 的数据，范围 [-84101, 55395] ms
- **相关性弱**: 与 label_hard 仅 0.117

#### 原算法逻辑：
```python
# 使用过去20圈的历史数据
past_gains = 同场比赛过去20圈的 gain_ms

if len(past_gains) >= 3:
    gain_est = past_gains.median()
elif len(past_gains) > 0:
    gain_est = past_gains.mean()
elif not pd.isna(own_gain):
    gain_est = own_gain  # 数据泄露！
else:
    gain_est = pd.NA
```

### 2. 优化方案

#### 核心改进：分层回退策略 + 赛道/车队分组

```python
# 策略1: 同场比赛历史数据（排除自己）
past_gains_race = 同场比赛 & pit_lap < 当前圈（严格小于，避免泄露）

if len(past_gains_race) >= 5:
    gain_est = past_gains_race.median()  # 充足数据
elif len(past_gains_race) >= 2:
    gain_est = 0.7 * race_median + 0.3 * circuit_avg  # 混合估计
else:
    # 策略2: 赛道历史数据（跨场次）
    past_gains_circuit = 同一赛道但不同场次的数据
    
    if len(past_gains_circuit) >= 3:
        gain_est = past_gains_circuit.median()
    else:
        # 策略3: 车队平均值
        if team_avg 存在:
            gain_est = team_avg
        else:
            # 策略4: 全局平均值（最后兜底）
            gain_est = global_mean
```

#### 关键技术点：
1. **严格避免数据泄露**: `pit_lap < 当前圈`（严格小于）
2. **异常值预处理**: 使用 1.5×IQR 剔除异常值后计算先验
3. **分层回退**: 优先同场 → 同赛道 → 同车队 → 全局
4. **混合估计**: 数据少时结合先验知识（0.7 × 当前 + 0.3 × 先验）

### 3. 优化效果

#### 数据质量改进

| 指标 | 优化前 | 优化后 | 改进幅度 |
|------|--------|--------|----------|
| **数据泄露率** | 14.3% | **0.0%** | ✅ 完全消除 |
| **标准差** | 8939 ms | **2192 ms** | ✅ 降低 75.5% |
| **异常值比例** | 10.3% | **5.9%** | ✅ 减少 43% |
| **数值范围** | [-84101, 55395] | **[-8460, 20591]** | ✅ 更合理 |
| **早期进站泄露** | 20.2% | **0.0%** | ✅ 完全消除 |
| **中期进站泄露** | 3.9% | **0.0%** | ✅ 完全消除 |

#### 模型性能提升

**Logistic Regression - label_overall (任意成功)**

| 指标 | 优化前 (6特征) | 优化后 (6特征+gain_est) | 提升 |
|------|----------------|------------------------|------|
| Accuracy | 63.4% | **65.9%** | +2.5% |
| Precision | 72.7% | **73.9%** | +1.2% |
| F1 Score | 68.1% | **70.8%** | +2.7% |
| **ROC AUC** | 0.710 | **0.718** | **+0.008** ✅ |

**Logistic Regression - label_hard (超车成功)**

| 指标 | 优化前 (6特征) | 优化后 (6特征+gain_est) | 提升 |
|------|----------------|------------------------|------|
| Accuracy | 56.1% | **61.0%** | +4.9% |
| Precision | 45.8% | **50.0%** | +4.2% |
| F1 Score | 55.0% | **60.0%** | +5.0% |
| **ROC AUC** | 0.615 | **0.633** | **+0.018** ✅ |

**Random Forest - label_overall**

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| Accuracy | - | **65.9%** | - |
| F1 Score | - | **74.1%** | - |
| ROC AUC | - | **0.700** | - |

**Random Forest - label_hard**

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| Accuracy | - | **65.9%** | - |
| F1 Score | - | **58.8%** | - |
| **ROC AUC** | - | **0.758** | 🏆 最佳 |

### 4. 特征重要性分析

#### Logistic Regression 系数

**label_overall**:
1. circuit_avg_pit_time: -0.514
2. race_progress: +0.511
3. position_in: +0.349
4. gap_before: -0.312
5. team_avg_pit_time: -0.283
6. driver_age: +0.199
7. **gain_est: -0.103** ✅ 新增

**label_hard**:
1. **gap_before: -1.282** (最强特征)
2. position_in: +0.534
3. team_avg_pit_time: -0.273
4. driver_age: -0.213
5. **gain_est: -0.163** ✅ 新增
6. race_progress: +0.075
7. circuit_avg_pit_time: -0.001

#### Random Forest 特征重要性

**label_overall**:
1. gap_before: 19.96%
2. race_progress: 18.98%
3. circuit_avg_pit_time: 16.03%
4. **gain_est: 13.41%** ✅ 第4重要
5. position_in: 12.47%
6. team_avg_pit_time: 10.07%
7. driver_age: 9.07%

**label_hard**:
1. **gap_before: 37.25%** (绝对主导)
2. race_progress: 16.18%
3. position_in: 11.53%
4. **gain_est: 10.89%** ✅ 第4重要
5. circuit_avg_pit_time: 10.68%
6. team_avg_pit_time: 7.19%
7. driver_age: 6.28%

### 5. 关键发现

1. **gain_est 有效性验证**: 
   - 作为新特征能够提升模型性能（尤其是 label_hard）
   - 在 Random Forest 中重要性排名第4，贡献度 10-13%

2. **优化策略成功**:
   - 完全消除数据泄露
   - 大幅降低噪音（标准差降低75%）
   - 更稳定的预测（异常值减少43%）

3. **最佳模型配置**:
   - **特征**: 7个特征（基础6特征 + gain_est）
   - **label_overall**: Logistic Regression AUC=0.718 或 RF F1=0.741
   - **label_hard**: Random Forest AUC=0.758 🏆

4. **gap_before 仍是核心**:
   - 在 label_hard 预测中占37%的重要性
   - 不应被 net_advantage 等派生特征替换

### 6. 优化技术总结

#### 成功要素：
✅ **消除数据泄露**: 严格的时序约束  
✅ **分层回退**: 优先级策略确保总有合理估计  
✅ **异常值处理**: IQR 方法提高先验质量  
✅ **混合估计**: 数据稀疏时利用先验知识  
✅ **赛道/车队分组**: 利用领域知识提高估计精度  

#### 经验教训：
- 复杂派生特征（如 net_advantage）不一定优于简单特征
- 数据质量（无泄露、低噪音）比复杂算法更重要
- 领域知识（赛道、车队特性）能显著提升特征工程效果
- 分层回退策略是处理数据稀疏场景的有效方法

### 7. 最终推荐配置

```python
# 特征列表（7个特征）
features = [
    'gap_before',           # 当前差距（最强特征）
    'circuit_avg_pit_time', # 赛道平均进站时间
    'position_in',          # 进站前位置
    'race_progress',        # 比赛进度
    'team_avg_pit_time',    # 车队平均进站时间
    'driver_age',           # 车手年龄
    'gain_est'             # 轮胎收益估计（优化版）✅
]

# 模型选择
- label_overall: Logistic Regression (AUC=0.718) 或 Random Forest (F1=0.741)
- label_hard: Random Forest (AUC=0.758) 🏆
```

---

**结论**: 通过分层回退策略和赛道/车队分组，成功将 gain_est 从"噪音特征"优化为"有效特征"，显著提升了模型性能，尤其是对 label_hard（超车成功）的预测能力。
