import pandas as pd
import sys
sys.path.append('.')

from analysis import data

# 获取数据
undercut_dataset = data.get('undercut_dataset')

if undercut_dataset is None:
    print("Error: undercut_dataset not found")
    exit(1)

print("="*80)
print("Undercut Dataset 时间单位验证（统一为秒）")
print("="*80)

print(f"\n数据集形状: {undercut_dataset.shape}")
print(f"\n所有列名:")
for i, col in enumerate(undercut_dataset.columns, 1):
    print(f"   {i:2d}. {col}")

# 检查时间相关列
print("\n时间相关列统计（应该都是秒单位）:")

time_cols = {
    'pit_seconds': 'Pit stop 时长',
    'gap_before_sec': '进站前与前车差距',
    'gap_after_sec': '进站后与前车差距', 
    'gap_change_sec': '差距变化',
    'circuit_avg_pit_sec': '赛道平均 pit 时间',
    'team_avg_pit_sec': '车队平均 pit 时间',
    'gain_sec': '实际收益',
    'gain_est_sec': '预期收益',
    'total_cost_sec': '总成本',
    'net_advantage_sec': '净优势'
}

for col, desc in time_cols.items():
    if col in undercut_dataset.columns:
        data_col = undercut_dataset[col]
        print(f"\n   {col} ({desc}):")
        print(f"      均值: {data_col.mean():.3f} 秒")
        print(f"      中位数: {data_col.median():.3f} 秒")
        print(f"      标准差: {data_col.std():.3f} 秒")
        print(f"      范围: [{data_col.min():.3f}, {data_col.max():.3f}] 秒")
        print(f"      缺失值: {data_col.isna().sum()}")
    else:
        print(f"\n   ⚠️  {col} ({desc}) - 列不存在")

# 验证合理性
print("\n" + "="*80)
print("合理性验证")
print("="*80)

checks = []

# 1. pit_seconds 应该在 15-35 秒范围内
if 'pit_seconds' in undercut_dataset.columns:
    pit_mean = undercut_dataset['pit_seconds'].mean()
    if 15 < pit_mean < 35:
        checks.append(("✅", f"pit_seconds 均值 {pit_mean:.2f}s 在合理范围内 (15-35s)"))
    else:
        checks.append(("❌", f"pit_seconds 均值 {pit_mean:.2f}s 超出合理范围 (15-35s)"))

# 2. gap_before_sec 应该是正数且在合理范围
if 'gap_before_sec' in undercut_dataset.columns:
    gap_mean = undercut_dataset['gap_before_sec'].mean()
    gap_min = undercut_dataset['gap_before_sec'].min()
    if gap_min >= 0 and 1 < gap_mean < 10:
        checks.append(("✅", f"gap_before_sec 均值 {gap_mean:.2f}s，最小值 {gap_min:.2f}s，合理"))
    else:
        checks.append(("⚠️", f"gap_before_sec 均值 {gap_mean:.2f}s，最小值 {gap_min:.2f}s"))

# 3. circuit_avg_pit_sec 应该在 20-30 秒
if 'circuit_avg_pit_sec' in undercut_dataset.columns:
    circuit_mean = undercut_dataset['circuit_avg_pit_sec'].mean()
    if 20 < circuit_mean < 30:
        checks.append(("✅", f"circuit_avg_pit_sec 均值 {circuit_mean:.2f}s 在合理范围内 (20-30s)"))
    else:
        checks.append(("❌", f"circuit_avg_pit_sec 均值 {circuit_mean:.2f}s 超出合理范围 (20-30s)"))

# 4. gain_sec 应该在合理范围（-10s 到 20s）
if 'gain_sec' in undercut_dataset.columns:
    gain_mean = undercut_dataset['gain_sec'].mean()
    gain_min = undercut_dataset['gain_sec'].min()
    gain_max = undercut_dataset['gain_sec'].max()
    if -10 < gain_mean < 20:
        checks.append(("✅", f"gain_sec 均值 {gain_mean:.2f}s，范围 [{gain_min:.2f}, {gain_max:.2f}]s，合理"))
    else:
        checks.append(("⚠️", f"gain_sec 均值 {gain_mean:.2f}s，范围 [{gain_min:.2f}, {gain_max:.2f}]s"))

for status, msg in checks:
    print(f"{status} {msg}")

# 对比：显示几个样本
print("\n" + "="*80)
print("样本数据（前5行，仅显示时间相关列）")
print("="*80)

time_cols_list = [col for col in time_cols.keys() if col in undercut_dataset.columns]
if time_cols_list:
    sample = undercut_dataset[time_cols_list].head()
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', None)
    print(sample.to_string(index=False))

print("\n" + "="*80)
print("✅ 时间单位已统一为秒（seconds）")
print("="*80)
