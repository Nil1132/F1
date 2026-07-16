import analysis
import pandas as pd

df = analysis.data['undercut_dataset']

print("=" * 80)
print("特征与标签的相关性分析")
print("=" * 80)

# 计算所有可能特征与标签的相关性
features = ['team_avg_pit_time', 'driver_age', 'circuit_avg_pit_time', 'race_progress', 
            'position_in', 'gap_before', 'net_advantage', 'total_cost', 'gain_ms', 'gain_est']

print("\n与 label_overall 的相关性：")
correlations_overall = []
for feat in features:
    if feat in df.columns:
        corr = df[[feat, 'label_overall']].corr().iloc[0, 1]
        correlations_overall.append((feat, corr))
        
correlations_overall.sort(key=lambda x: abs(x[1]), reverse=True)
for feat, corr in correlations_overall:
    print(f"  {feat:25s}: {corr:7.4f}")

print("\n与 label_hard 的相关性：")
correlations_hard = []
for feat in features:
    if feat in df.columns:
        corr = df[[feat, 'label_hard']].corr().iloc[0, 1]
        correlations_hard.append((feat, corr))
        
correlations_hard.sort(key=lambda x: abs(x[1]), reverse=True)
for feat, corr in correlations_hard:
    print(f"  {feat:25s}: {corr:7.4f}")

print("\n" + "=" * 80)
print("Net Advantage 问题诊断")
print("=" * 80)
print(f"\nnet_advantage 统计：")
print(f"  均值: {df['net_advantage'].mean():.2f} ms")
print(f"  中位数: {df['net_advantage'].median():.2f} ms")
print(f"  标准差: {df['net_advantage'].std():.2f} ms")
print(f"  最小值: {df['net_advantage'].min():.2f} ms")
print(f"  最大值: {df['net_advantage'].max():.2f} ms")

print(f"\ngain_est 统计：")
print(f"  均值: {df['gain_est'].mean():.2f} ms")
print(f"  中位数: {df['gain_est'].median():.2f} ms")

print(f"\ntotal_cost 统计：")
print(f"  均值: {df['total_cost'].mean():.2f} ms")
print(f"  中位数: {df['total_cost'].median():.2f} ms")

print(f"\ngap_before 统计：")
print(f"  均值: {df['gap_before'].mean():.2f} ms")
print(f"  中位数: {df['gap_before'].median():.2f} ms")

print("\n" + "=" * 80)
print("建议的特征组合")
print("=" * 80)
print("\n基于相关性分析，推荐的特征列表：")
print("  label_overall: gap_before, position_in, race_progress")
print("  label_hard: position_in, gap_before, race_progress")
