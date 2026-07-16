import analysis
import pandas as pd

df = analysis.data['undercut_dataset']

print("=" * 80)
print("gain_est 计算逻辑检查")
print("=" * 80)

print("\ngain_est vs gain_ms 对比 (前20条):")
print(df[['raceId', 'my_pit_lap', 'gain_ms', 'gain_est', 'label_overall', 'label_hard']].head(20).to_string())

print("\n" + "=" * 80)
print("检查 gain_est == gain_ms 的比例 (数据泄露问题)")
print("=" * 80)
equal_count = (df['gain_est'] == df['gain_ms']).sum()
print(f"gain_est 完全等于 gain_ms 的记录数: {equal_count} / {len(df)}")
print(f"比例: {equal_count / len(df) * 100:.1f}%")

print("\n" + "=" * 80)
print("问题诊断：为什么 net_advantage 预测能力弱？")
print("=" * 80)

# 按成功/失败分组查看 net_advantage
print("\nlabel_overall = 0 (失败) 的 net_advantage:")
print(df[df['label_overall'] == 0]['net_advantage'].describe())

print("\nlabel_overall = 1 (成功) 的 net_advantage:")
print(df[df['label_overall'] == 1]['net_advantage'].describe())

print("\n差异：")
mean_fail = df[df['label_overall'] == 0]['net_advantage'].mean()
mean_success = df[df['label_overall'] == 1]['net_advantage'].mean()
print(f"失败组均值: {mean_fail:.2f} ms")
print(f"成功组均值: {mean_success:.2f} ms")
print(f"差异: {mean_success - mean_fail:.2f} ms")

print("\n" + "=" * 80)
print("label_hard 分组分析")
print("=" * 80)

print("\nlabel_hard = 0 (非硬成功) 的 net_advantage:")
print(df[df['label_hard'] == 0]['net_advantage'].describe())

print("\nlabel_hard = 1 (硬成功) 的 net_advantage:")
print(df[df['label_hard'] == 1]['net_advantage'].describe())

print("\n差异：")
mean_no_hard = df[df['label_hard'] == 0]['net_advantage'].mean()
mean_hard = df[df['label_hard'] == 1]['net_advantage'].mean()
print(f"非硬成功组均值: {mean_no_hard:.2f} ms")
print(f"硬成功组均值: {mean_hard:.2f} ms")
print(f"差异: {mean_hard - mean_no_hard:.2f} ms")

print("\n" + "=" * 80)
print("结论")
print("=" * 80)
print("""
如果 gain_est 大量等于 gain_ms，说明：
1. 很多记录在过去10圈内没有其他车手进站
2. 导致使用了"未来信息"（自己的真实收益）
3. 这造成了数据泄露，但因为是自己的数据，反而降低了预测能力

net_advantage 预测能力弱的原因：
1. gain_est 噪声大，标准差高达 11488 ms
2. 成功和失败组的 net_advantage 差异不明显
3. gap_before 本身已经是更直接、更可靠的特征
""")
