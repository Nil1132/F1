import pandas as pd
import numpy as np
import sys
sys.path.append('.')

from analysis import data, build_undercut_dataset

# 获取数据
df = build_undercut_dataset(data)

print("="*80)
print("label_hard Precision 低的原因分析")
print("="*80)

# 1. 类别不平衡分析
print("\n1. 类别不平衡情况:")
print(f"   label_hard=1 (超车成功): {(df['label_hard']==1).sum()} ({(df['label_hard']==1).sum()/len(df)*100:.1f}%)")
print(f"   label_hard=0 (未超车): {(df['label_hard']==0).sum()} ({(df['label_hard']==0).sum()/len(df)*100:.1f}%)")
print(f"   不平衡比例: {(df['label_hard']==0).sum() / (df['label_hard']==1).sum():.2f}:1")

# 2. 特征分布分析
print("\n2. 关键特征在两类中的分布:")
features = ['gap_before', 'position_in', 'race_progress', 'gain_est']

for feat in features:
    hard_success = df[df['label_hard']==1][feat]
    no_hard = df[df['label_hard']==0][feat]
    
    print(f"\n   {feat}:")
    print(f"      超车成功: mean={hard_success.mean():.2f}, std={hard_success.std():.2f}, median={hard_success.median():.2f}")
    print(f"      未超车:   mean={no_hard.mean():.2f}, std={no_hard.std():.2f}, median={no_hard.median():.2f}")
    print(f"      差异:     {abs(hard_success.mean() - no_hard.mean()):.2f}")
    
    # 计算重叠度
    q1_success = hard_success.quantile(0.25)
    q3_success = hard_success.quantile(0.75)
    q1_fail = no_hard.quantile(0.25)
    q3_fail = no_hard.quantile(0.75)
    
    if q1_success < q3_fail and q3_success > q1_fail:
        overlap = min(q3_success, q3_fail) - max(q1_success, q1_fail)
        total_range = max(q3_success, q3_fail) - min(q1_success, q1_fail)
        overlap_pct = overlap / total_range * 100
        print(f"      IQR重叠度: {overlap_pct:.1f}%")

# 3. 混淆案例分析
print("\n3. 边界案例分析 (gap_before):")
# 找出 gap_before 在中间范围的案例（最难预测）
gap_median = df['gap_before'].median()
gap_std = df['gap_before'].std()
boundary_cases = df[
    (df['gap_before'] >= gap_median - 0.5*gap_std) &
    (df['gap_before'] <= gap_median + 0.5*gap_std)
]
print(f"   中间区域 (median±0.5std): {len(boundary_cases)} 条记录")
print(f"   其中超车成功: {(boundary_cases['label_hard']==1).sum()} ({(boundary_cases['label_hard']==1).sum()/len(boundary_cases)*100:.1f}%)")
print(f"   未超车: {(boundary_cases['label_hard']==0).sum()} ({(boundary_cases['label_hard']==0).sum()/len(boundary_cases)*100:.1f}%)")

# 4. 特征相关性
print("\n4. 特征与 label_hard 的相关性:")
corr_features = ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 
                 'team_avg_pit_time', 'driver_age', 'gain_est', 'net_advantage']
for feat in corr_features:
    if feat in df.columns:
        corr = df[feat].corr(df['label_hard'])
        print(f"   {feat:25s}: {corr:6.3f} {'***' if abs(corr) > 0.3 else '**' if abs(corr) > 0.2 else '*' if abs(corr) > 0.1 else ''}")

# 5. 成功案例的特征范围
print("\n5. 超车成功案例的特征范围:")
success_cases = df[df['label_hard']==1]
print(f"   gap_before: [{success_cases['gap_before'].min():.2f}, {success_cases['gap_before'].max():.2f}]")
print(f"   position_in: [{success_cases['position_in'].min():.0f}, {success_cases['position_in'].max():.0f}]")
print(f"   race_progress: [{success_cases['race_progress'].min():.3f}, {success_cases['race_progress'].max():.3f}]")
print(f"   gain_est: [{success_cases['gain_est'].min():.2f}, {success_cases['gain_est'].max():.2f}]")

# 6. 建议的改进方案
print("\n" + "="*80)
print("改进建议")
print("="*80)

print("\n方案1: 调整分类阈值")
print("   - 当前使用默认阈值 0.5")
print("   - 可以提高阈值到 0.6-0.7 来提升 Precision")
print("   - 代价: Recall 会下降")

print("\n方案2: 使用更复杂的模型")
print("   - Random Forest 已经在用，AUC=0.758 表现更好")
print("   - 可以尝试 XGBoost 或 LightGBM")
print("   - 或使用集成方法 (Ensemble)")

print("\n方案3: 特征工程")
print("   - 创建交互特征，如 gap_before * gain_est")
print("   - 创建非线性特征，如 gap_before^2")
print("   - 使用 position_in 的分箱 (binning)")

print("\n方案4: 重采样技术")
print("   - 对少数类 (label_hard=1) 进行过采样 (SMOTE)")
print("   - 或对多数类进行欠采样")
print("   - 当前已使用 class_weight='balanced'")

print("\n方案5: 使用代价敏感学习")
print("   - 手动设置 class_weight，如 {0:1, 1:2}")
print("   - 让模型更重视预测正类的准确性")

# 7. 类别重叠可视化统计
print("\n" + "="*80)
print("gap_before 分布的重叠统计")
print("="*80)

bins = np.linspace(df['gap_before'].min(), df['gap_before'].max(), 10)
for i in range(len(bins)-1):
    bin_data = df[(df['gap_before'] >= bins[i]) & (df['gap_before'] < bins[i+1])]
    if len(bin_data) > 0:
        hard_pct = (bin_data['label_hard']==1).sum() / len(bin_data) * 100
        print(f"   [{bins[i]:6.1f}, {bins[i+1]:6.1f}): {len(bin_data):3d} 条, 超车率 {hard_pct:5.1f}%")
