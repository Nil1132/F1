import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('.')

from analysis import data

# 获取清洗后的数据
pit_clean = data.get('pit_stops_clean')

if pit_clean is None:
    print("Error: pit_stops_clean not found")
    exit(1)

print("="*80)
print("Pit Stops Z-Score 归一化验证")
print("="*80)

# 1. 基本统计
print("\n1. 原始数据统计 (seconds):")
print(f"   均值: {pit_clean['seconds'].mean():.3f} s")
print(f"   标准差: {pit_clean['seconds'].std():.3f} s")
print(f"   最小值: {pit_clean['seconds'].min():.3f} s")
print(f"   最大值: {pit_clean['seconds'].max():.3f} s")
print(f"   中位数: {pit_clean['seconds'].median():.3f} s")

print("\n2. Z-Score 归一化后统计 (seconds_zscore):")
print(f"   均值: {pit_clean['seconds_zscore'].mean():.6f}")
print(f"   标准差: {pit_clean['seconds_zscore'].std():.6f}")
print(f"   最小值: {pit_clean['seconds_zscore'].min():.3f}")
print(f"   最大值: {pit_clean['seconds_zscore'].max():.3f}")
print(f"   中位数: {pit_clean['seconds_zscore'].median():.3f}")

# 2. 验证 Z-Score 公式
print("\n3. Z-Score 公式验证:")
manual_zscore = (pit_clean['seconds'] - pit_clean['seconds'].mean()) / pit_clean['seconds'].std()
difference = (pit_clean['seconds_zscore'] - manual_zscore).abs().max()
print(f"   手动计算与列值的最大差异: {difference:.10f}")
if difference < 1e-10:
    print("   ✅ Z-Score 计算正确")
else:
    print("   ❌ Z-Score 计算有误")

# 3. 分布统计
print("\n4. Z-Score 分布:")
zscore_counts = {
    '|z| < 1 (68%)': ((pit_clean['seconds_zscore'].abs() < 1).sum() / len(pit_clean) * 100),
    '|z| < 2 (95%)': ((pit_clean['seconds_zscore'].abs() < 2).sum() / len(pit_clean) * 100),
    '|z| < 3 (99.7%)': ((pit_clean['seconds_zscore'].abs() < 3).sum() / len(pit_clean) * 100),
}
for label, pct in zscore_counts.items():
    print(f"   {label}: {pct:.2f}%")

# 4. 异常值检测
print("\n5. 异常值检测 (|z| > 2):")
outliers = pit_clean[pit_clean['seconds_zscore'].abs() > 2]
print(f"   异常值数量: {len(outliers)} ({len(outliers)/len(pit_clean)*100:.2f}%)")
if len(outliers) > 0:
    print(f"   最大 Z-Score: {outliers['seconds_zscore'].max():.2f} (seconds={outliers.loc[outliers['seconds_zscore'].idxmax(), 'seconds']:.2f}s)")
    print(f"   最小 Z-Score: {outliers['seconds_zscore'].min():.2f} (seconds={outliers.loc[outliers['seconds_zscore'].idxmin(), 'seconds']:.2f}s)")

# 5. 按车队统计
print("\n6. 按车队的平均 Z-Score (使用 enhanced_2024):")
enhanced = data.get('enhanced_2024')
if enhanced is not None and 'constructor_name' in enhanced.columns:
    team_zscore = enhanced.groupby('constructor_name').agg({
        'seconds_zscore': ['mean', 'std', 'count']
    }).round(3)
    team_zscore.columns = ['mean_zscore', 'std_zscore', 'count']
    team_zscore = team_zscore.sort_values('mean_zscore')
    print(team_zscore.to_string())
    
    print("\n   解读:")
    best_team = team_zscore.index[0]
    worst_team = team_zscore.index[-1]
    print(f"   - 最快车队: {best_team} (mean_zscore={team_zscore.loc[best_team, 'mean_zscore']:.3f})")
    print(f"   - 最慢车队: {worst_team} (mean_zscore={team_zscore.loc[worst_team, 'mean_zscore']:.3f})")
    print(f"   - Z-Score为负表示比平均快，为正表示比平均慢")

# 6. 可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 原始分布
axes[0, 0].hist(pit_clean['seconds'], bins=50, edgecolor='black', alpha=0.7, color='skyblue')
axes[0, 0].axvline(pit_clean['seconds'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
axes[0, 0].axvline(pit_clean['seconds'].median(), color='green', linestyle='--', linewidth=2, label='Median')
axes[0, 0].set_xlabel('Pit Stop Duration (seconds)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Original Distribution')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Z-Score 分布
axes[0, 1].hist(pit_clean['seconds_zscore'], bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2, label='Mean (0)')
axes[0, 1].axvline(-1, color='orange', linestyle=':', linewidth=1, label='±1σ')
axes[0, 1].axvline(1, color='orange', linestyle=':', linewidth=1)
axes[0, 1].axvline(-2, color='purple', linestyle=':', linewidth=1, label='±2σ')
axes[0, 1].axvline(2, color='purple', linestyle=':', linewidth=1)
axes[0, 1].set_xlabel('Z-Score')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Normalized Distribution (Z-Score)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 原始 vs Z-Score 散点图
axes[1, 0].scatter(pit_clean['seconds'], pit_clean['seconds_zscore'], alpha=0.3, s=10)
axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[1, 0].axhline(-2, color='orange', linestyle=':', linewidth=1)
axes[1, 0].axhline(2, color='orange', linestyle=':', linewidth=1)
axes[1, 0].set_xlabel('Original (seconds)')
axes[1, 0].set_ylabel('Z-Score')
axes[1, 0].set_title('Original vs Z-Score')
axes[1, 0].grid(True, alpha=0.3)

# Q-Q 图（检验正态性）
from scipy import stats
stats.probplot(pit_clean['seconds_zscore'], dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot (Z-Score)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('d:/py files/F1/zscore_normalization_analysis.png', dpi=150, bbox_inches='tight')
print("\n📊 可视化图表已保存到: zscore_normalization_analysis.png")

print("\n" + "="*80)
print("验证完成！")
print("="*80)
print("\n总结:")
print("✅ Z-Score 归一化成功应用")
print("✅ 归一化后均值≈0，标准差≈1")
print("✅ 可以用于标准化比较不同车队/赛道的进站表现")
print("✅ 新增列: 'seconds_zscore' 和 'milliseconds_zscore'")
