import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('.')

# 从 analysis.py 直接获取数据
from analysis import data, build_undercut_dataset
df = build_undercut_dataset(data)

print("=== gain_est 质量分析 ===\n")

# 1. 基本统计
print("1. 基本统计:")
print(f"   gain_est 均值: {df['gain_est'].mean():.2f} ms")
print(f"   gain_est 中位数: {df['gain_est'].median():.2f} ms")
print(f"   gain_est 标准差: {df['gain_est'].std():.2f} ms")
print(f"   gain_ms 标准差: {df['gain_ms'].std():.2f} ms")
print(f"   gain_est 范围: [{df['gain_est'].min():.2f}, {df['gain_est'].max():.2f}]")

# 2. 数据泄露检测
print("\n2. 数据泄露检测:")
leakage = (df['gain_est'] == df['gain_ms']).sum()
print(f"   gain_est == gain_ms 的记录数: {leakage} ({leakage/len(df)*100:.1f}%)")
print(f"   这些记录使用了自己的 gain_ms (数据泄露)")

# 3. 预测误差分析
print("\n3. 预测误差分析:")
df['prediction_error'] = df['gain_est'] - df['gain_ms']
print(f"   平均预测误差: {df['prediction_error'].mean():.2f} ms")
print(f"   预测误差标准差: {df['prediction_error'].std():.2f} ms")
print(f"   预测误差中位数: {df['prediction_error'].median():.2f} ms")

# 4. 按圈数分析历史数据充足性
print("\n4. 按圈数分析 (推断历史数据量):")
df_sorted = df.sort_values('my_pit_lap')
early_pits = df[df['my_pit_lap'] <= 15]
mid_pits = df[(df['my_pit_lap'] > 15) & (df['my_pit_lap'] <= 35)]
late_pits = df[df['my_pit_lap'] > 35]

print(f"   早期进站 (≤15圈): {len(early_pits)} 条记录")
print(f"     - 数据泄露率: {(early_pits['gain_est'] == early_pits['gain_ms']).sum()/len(early_pits)*100:.1f}%")
print(f"     - 预测误差std: {early_pits['prediction_error'].std():.2f} ms")

print(f"   中期进站 (16-35圈): {len(mid_pits)} 条记录")
print(f"     - 数据泄露率: {(mid_pits['gain_est'] == mid_pits['gain_ms']).sum()/len(mid_pits)*100:.1f}%")
print(f"     - 预测误差std: {mid_pits['prediction_error'].std():.2f} ms")

print(f"   晚期进站 (>35圈): {len(late_pits)} 条记录")
print(f"     - 数据泄露率: {(late_pits['gain_est'] == late_pits['gain_ms']).sum()/len(late_pits)*100:.1f}%")
print(f"     - 预测误差std: {late_pits['prediction_error'].std():.2f} ms")

# 5. 按赛道分析
print("\n5. 按赛道分析 gain_est 质量:")
circuit_analysis = df.groupby('circuit_name').agg({
    'gain_est': ['mean', 'std', 'count'],
    'gain_ms': 'std',
    'prediction_error': 'std'
}).round(2)
circuit_analysis.columns = ['gain_est_mean', 'gain_est_std', 'count', 'gain_ms_std', 'pred_error_std']
circuit_analysis = circuit_analysis.sort_values('pred_error_std', ascending=False)
print(circuit_analysis.head(10))

# 6. 相关性分析
print("\n6. gain_est 与目标变量的相关性:")
print(f"   gain_est vs label_overall: {df['gain_est'].corr(df['label_overall']):.4f}")
print(f"   gain_est vs label_hard: {df['gain_est'].corr(df['label_hard']):.4f}")
print(f"   gain_ms vs label_overall: {df['gain_ms'].corr(df['label_overall']):.4f}")
print(f"   gain_ms vs label_hard: {df['gain_ms'].corr(df['label_hard']):.4f}")

# 7. 异常值检测
print("\n7. 异常值检测:")
Q1 = df['gain_est'].quantile(0.25)
Q3 = df['gain_est'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3 * IQR
upper_bound = Q3 + 3 * IQR
outliers = df[(df['gain_est'] < lower_bound) | (df['gain_est'] > upper_bound)]
print(f"   3倍IQR边界: [{lower_bound:.2f}, {upper_bound:.2f}]")
print(f"   异常值数量: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")
print(f"   异常值的 gain_est 范围: [{outliers['gain_est'].min():.2f}, {outliers['gain_est'].max():.2f}]")

# 8. 可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 8.1 gain_est vs gain_ms 散点图
axes[0, 0].scatter(df['gain_ms'], df['gain_est'], alpha=0.5)
axes[0, 0].plot([df['gain_ms'].min(), df['gain_ms'].max()], 
                [df['gain_ms'].min(), df['gain_ms'].max()], 'r--', label='y=x')
axes[0, 0].set_xlabel('gain_ms (actual)')
axes[0, 0].set_ylabel('gain_est (predicted)')
axes[0, 0].set_title('gain_est vs gain_ms')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 8.2 预测误差分布
axes[0, 1].hist(df['prediction_error'], bins=30, edgecolor='black', alpha=0.7)
axes[0, 1].axvline(0, color='r', linestyle='--', label='零误差')
axes[0, 1].set_xlabel('Prediction Error (gain_est - gain_ms) [ms]')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Prediction Error Distribution')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 8.3 按圈数的预测误差
axes[1, 0].scatter(df['my_pit_lap'], df['prediction_error'], alpha=0.5)
axes[1, 0].axhline(0, color='r', linestyle='--')
axes[1, 0].set_xlabel('Pit Lap')
axes[1, 0].set_ylabel('Prediction Error [ms]')
axes[1, 0].set_title('Prediction Error vs Pit Lap')
axes[1, 0].grid(True, alpha=0.3)

# 8.4 gain_est 分布对比
axes[1, 1].hist(df['gain_ms'], bins=30, alpha=0.5, label='gain_ms (actual)', edgecolor='black')
axes[1, 1].hist(df['gain_est'], bins=30, alpha=0.5, label='gain_est (predicted)', edgecolor='black')
axes[1, 1].set_xlabel('Gain [ms]')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Distribution Comparison')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gain_est_analysis.png', dpi=150, bbox_inches='tight')
print("\n可视化图表已保存到 gain_est_analysis.png")

# 9. 优化建议
print("\n=== 优化建议 ===")
print("1. 数据泄露问题: 16.7% 的记录使用了自己的 gain_ms")
print("   → 建议: 完全排除自己的进站数据，即使没有历史数据也使用赛道/全局平均值")
print()
print("2. 预测误差大: std=" + f"{df['prediction_error'].std():.2f} ms")
print("   → 建议: 考虑按轮胎类型、赛道、车队分组计算 gain_est")
print()
print("3. 早期进站问题: 历史数据不足导致高泄露率")
print("   → 建议: 使用全局/赛道/车队的平均值作为先验")
print()
print("4. 相关性较低: gain_est vs label_hard = " + f"{df['gain_est'].corr(df['label_hard']):.4f}")
print("   → 建议: 尝试将 gain_est 与其他特征组合，如 gain_est/gap_before 比率")
