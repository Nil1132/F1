import pandas as pd
from pathlib import Path

# 基于脚本位置查找并加载指定的 CSV 文件（支持 data/, F1/data/, archive/ 等结构）
base = Path(__file__).resolve().parent

def find_csv(filename: str) -> Path | None:
	"""尝试在常见位置查找文件，若失败则递归搜索若干根目录下的匹配项。

	返回第一个匹配的绝对 Path 或 None。
	"""
	candidates = [
		base / "data" / filename,
		base / "F1" / "data" / filename,
		base / "F1" / "data" / "archive" / filename,
		base / ".." / "F1" / "data" / filename,
	]
	for p in candidates:
		try:
			p_res = p.resolve()
		except Exception:
			p_res = p
		if p_res.exists():
			return p_res

	# 递归搜索常见根目录
	search_roots = [base, base / "F1", base.parent]
	for root in search_roots:
		if not root.exists():
			continue
		matches = list(root.rglob(filename))
		if matches:
			return matches[0].resolve()

	return None


to_load = [
	"races.csv",
	"drivers.csv",
	"constructors.csv",
	"pit_stops.csv",
	"lap_times.csv",
	"results.csv",
	"circuits.csv",
]

data = {}
missing = []
for name in to_load:
	p = find_csv(name)
	if p is None:
		print(f"Missing: {name}")
		missing.append(name)
		continue
	try:
		df = pd.read_csv(p)
	except Exception as e:
		print(f"Failed to read {p}: {e}")
		missing.append(name)
		continue
	key = name[:-4] if name.endswith('.csv') else name
	data[key] = df
	print(f"Loaded: {name} <- {p}")


if missing:
	print("Warning: some files were not found or failed to load:", missing)
else:
	print("All datasets ready")


# 现在，data 字典中包含了所有成功加载的 DataFrame，可以在后续分析中使用
# 清洗 pit_stops（不修改原始 DataFrame）
def clean_pit_stops_iqr(pit_df: pd.DataFrame, iqr_multiplier: float = 1.5) -> pd.DataFrame:
	"""使用标准 IQR 方法清洗 pit_stops 数据。

	步骤：
	1. 复制输入 DataFrame，避免修改原始数据。
	2. 将 `milliseconds` 列转换为数值型，无法解析的值变为 NaN。
	3. 新增 `seconds` 列 = milliseconds / 1000。
	4. 删除 `seconds` 为 NaN 的行。
	5. 使用 IQR (Q1 - k*IQR, Q3 + k*IQR) 去除异常值，返回清洗后的 DataFrame。
	"""
	if pit_df is None:
		raise ValueError("pit_df is None")

	df = pit_df.copy()

	# 2. 转换 milliseconds 为数值型
	if 'milliseconds' in df.columns:
		df['milliseconds'] = pd.to_numeric(df['milliseconds'], errors='coerce')
	else:
		# 如果没有 milliseconds 列，尝试从 duration 或其他列推断会更复杂，这里直接抛错
		raise KeyError("'milliseconds' 列未在 pit_stops 数据中找到")

	# 3. 新增 seconds 列
	df['seconds'] = df['milliseconds'] / 1000.0

	# 4. 删除 seconds 为 NaN 的行
	before = len(df)
	df = df.dropna(subset=['seconds'])
	after_dropna = len(df)

	# 5. IQR 清洗
	q1 = df['seconds'].quantile(0.25)
	q3 = df['seconds'].quantile(0.75)
	iqr = q3 - q1
	if pd.isna(iqr) or iqr == 0:
		# 如果 IQR 无效（极少量数据），则不做 IQR 过滤
		lower = -float('inf')
		upper = float('inf')
	else:
		lower = q1 - iqr_multiplier * iqr
		upper = q3 + iqr_multiplier * iqr

	df_iqr = df[(df['seconds'] >= lower) & (df['seconds'] <= upper)].copy()
	after_iqr = len(df_iqr)

	# 在新 DataFrame 上重置索引（可选）
	df_iqr = df_iqr.reset_index(drop=True)

	# 6. Z-Score 归一化处理
	# 计算 seconds 和 milliseconds 的均值和标准差
	seconds_mean = df_iqr['seconds'].mean()
	seconds_std = df_iqr['seconds'].std()
	milliseconds_mean = df_iqr['milliseconds'].mean()
	milliseconds_std = df_iqr['milliseconds'].std()
	
	# 添加 Z-Score 归一化列
	if seconds_std > 0:
		df_iqr['seconds_zscore'] = (df_iqr['seconds'] - seconds_mean) / seconds_std
	else:
		df_iqr['seconds_zscore'] = 0.0
	
	if milliseconds_std > 0:
		df_iqr['milliseconds_zscore'] = (df_iqr['milliseconds'] - milliseconds_mean) / milliseconds_std
	else:
		df_iqr['milliseconds_zscore'] = 0.0

	# 打印简要统计信息
	print(f"pit_stops: original={before}, after_dropna={after_dropna}, after_iqr={after_iqr}")
	print(f"Z-Score normalization: seconds_mean={seconds_mean:.2f}s, seconds_std={seconds_std:.2f}s")
	print(f"Z-Score range: [{df_iqr['seconds_zscore'].min():.2f}, {df_iqr['seconds_zscore'].max():.2f}]")

	return df_iqr


# 如果存在 pit_stops，则执行清洗并将结果保存在 data['pit_stops_clean']
pit_orig = data.get('pit_stops')
if pit_orig is not None:
	try:
		data['pit_stops_clean'] = clean_pit_stops_iqr(pit_orig)
	except Exception as e:
		print(f"pit_stops 清洗失败: {e}")
else:
	print("Warning: 'pit_stops' dataset not found in data dict; skipping cleaning")



# ---------------------------
# 整理特征并构建增强的 2024 年数据集
# 合并步骤：以 pit_stops_clean 为主表，加入 results, constructors, drivers, races(已合并 circuits)，并筛选 2024 年
# 要求：
#  1) 复制所有表，避免修改原始表
#  2) 重命名可能冲突的列
#  3) 将 drivers 加入 age_2024 特征
#  4) races + circuits 先合并
# ---------------------------

def build_enhanced_2024(data_dict: dict) -> pd.DataFrame | None:
	# 必要表存在性检查
	required = ['pit_stops_clean', 'results', 'constructors', 'drivers', 'races', 'circuits']
	missing_req = [k for k in required if k not in data_dict]
	if missing_req:
		print(f"Cannot build enhanced dataset, missing: {missing_req}")
		return None

	# 1) 复制表
	pit = data_dict['pit_stops_clean'].copy()
	results = data_dict['results'].copy()
	constructors = data_dict['constructors'].copy()
	drivers = data_dict['drivers'].copy()
	races = data_dict['races'].copy()
	circuits = data_dict['circuits'].copy()

	# 2) 重命名避免冲突
	# constructors: name -> constructor_name
	if 'name' in constructors.columns:
		constructors = constructors.rename(columns={'name': 'constructor_name'})
	# circuits: name -> circuit_name
	if 'name' in circuits.columns:
		circuits = circuits.rename(columns={'name': 'circuit_name'})
	# races: name -> race_name；确保有 year、date、circuitId
	if 'name' in races.columns:
		races = races.rename(columns={'name': 'race_name'})
	# drivers: 保留 dob 列用于年龄计算

	# 3) drivers 增加 age_2024 特征（以年为准）
	if 'dob' in drivers.columns:
		drivers['dob'] = pd.to_datetime(drivers['dob'], errors='coerce')
		drivers['age_2024'] = 2024 - drivers['dob'].dt.year
	else:
		drivers['age_2024'] = pd.NA

	# 4) races + circuits 先 merge
	if 'circuitId' in races.columns and 'circuitId' in circuits.columns:
		races_circuits = races.merge(circuits, on='circuitId', how='left', suffixes=('', '_c'))
	else:
		races_circuits = races.copy()

	# 5) 仅保留 2024 年的 races
	if 'year' in races_circuits.columns:
		races_2024 = races_circuits[races_circuits['year'] == 2024].copy()
	else:
		# 如果没有 year 字段，尝试从 date 推断
		if 'date' in races_circuits.columns:
			races_circuits['date'] = pd.to_datetime(races_circuits['date'], errors='coerce')
			races_2024 = races_circuits[races_circuits['date'].dt.year == 2024].copy()
		else:
			print("races 数据中没有 'year' 或 'date' 字段，无法筛选 2024 年")
			return None

	# 如果没有任何 2024 的比赛，终止
	if races_2024.empty:
		print("No races found for 2024")
		return None

	# 6) 将 pit 过滤到 2024 的 raceId
	race_ids_2024 = races_2024['raceId'].unique()
	pit_2024 = pit[ pit['raceId'].isin(race_ids_2024) ].copy()

	# 7) 与 results 合并（按 raceId 和 driverId）以获取 constructorId / position 等
	# 先选取 results 中实用列（保守选择，存在则用）
	res_cols = [c for c in ['raceId','driverId','constructorId','position','grid','statusId'] if c in results.columns]
	results_small = results[res_cols].copy()

	enhanced = pit_2024.merge(results_small, on=['raceId','driverId'], how='left', suffixes=('','_res'))

	# 8) 加入 constructors
	if 'constructorId' in enhanced.columns and 'constructorId' in constructors.columns:
		constructors_small = constructors[[c for c in ['constructorId','constructor_name'] if c in constructors.columns]].copy()
		enhanced = enhanced.merge(constructors_small, on='constructorId', how='left')

	# 9) 加入 drivers（包括 age_2024 和 driverRef）
	drv_cols = [c for c in ['driverId','driverRef','code','nationality','age_2024'] if c in drivers.columns]
	drivers_small = drivers[drv_cols].copy()
	enhanced = enhanced.merge(drivers_small, on='driverId', how='left')

	# 10) 加入 races_2024 信息
	race_cols = [c for c in races_2024.columns if c != 'index']
	races_small = races_2024[race_cols].copy()
	enhanced = enhanced.merge(races_small, on='raceId', how='left', suffixes=('','_race'))

	# 11) 重命名/整理列名冲突（若有）——这里不做复杂重命名，保持用户可以查看列

	# 12) 保存结果到 data_dict
	data_dict['enhanced_2024'] = enhanced

	# 打印最终信息
	print("Enhanced 2024 Dataset Shape:", enhanced.shape)
	print("Total Pit Stops Analyzed:", len(enhanced))

	return enhanced


# 执行构建
enh = build_enhanced_2024(data)


# 计算累计用时（cumulative time）的函数
def calc_cumulative_lap_time(lap_df: pd.DataFrame) -> pd.DataFrame:
	"""
	输入：lap_times DataFrame，包含 raceId, driverId, lap, milliseconds
	输出：DataFrame，包含 raceId, driverId, lap, milliseconds, cumulative_ms
	不修改原始 DataFrame。
	"""
	# 复制，避免修改原始
	df = lap_df.copy()
	# 确保 milliseconds 为数值型
	df['milliseconds'] = pd.to_numeric(df['milliseconds'], errors='coerce')
	# 排序
	df = df.sort_values(['raceId', 'driverId', 'lap'], ascending=[True, True, True])
	# 计算累计用时
	df['cumulative_ms'] = df.groupby(['raceId', 'driverId'])['milliseconds'].cumsum()
	# 只保留所需列（如果存在 position 列则一并保留）
	cols = ['raceId', 'driverId', 'lap', 'milliseconds', 'cumulative_ms']
	if 'position' in df.columns:
		# 将 position 放在 lap 之后，保留原始位置数据
		cols = ['raceId', 'driverId', 'lap', 'position', 'milliseconds', 'cumulative_ms']
	out = df[cols].copy()
	return out


# ---------------------------
# Step1: 提取每位车手在每场比赛的第一次 pit stop，并合并进站前一圈的累计时间（仅2024年数据）
# ---------------------------
def build_first_pit_with_cumulative(data_dict: dict) -> pd.DataFrame | None:
	pit = data_dict.get('pit_stops_clean')
	lap_times = data_dict.get('lap_times')
	races = data_dict.get('races')
	if pit is None:
		print("Cannot build first_pit: 'pit_stops_clean' not found")
		return None
	if lap_times is None:
		print("Cannot compute cumulative times: 'lap_times' not found")
		return None
	if races is None:
		print("Cannot build first_pit: 'races' not found")
		return None

	# 筛选2024年的raceId
	races_2024 = races[races['year'] == 2024].copy() if 'year' in races.columns else races.copy()
	race_ids_2024 = races_2024['raceId'].unique()

	# 1) 复制 pit 表，避免修改原始，并筛选2024年数据
	pit_df = pit[pit['raceId'].isin(race_ids_2024)].copy()
	
	# 同样筛选lap_times为2024年
	lap_times = lap_times[lap_times['raceId'].isin(race_ids_2024)].copy()

	# 确保有 raceId, driverId, lap 列
	for col in ['raceId','driverId','lap']:
		if col not in pit_df.columns:
			raise KeyError(f"Required column '{col}' not found in pit_stops_clean")

	# 2) 按 raceId, driverId, lap 排序，然后取每组的第一条（即第一次进站，按最小 lap）
	pit_sorted = pit_df.sort_values(['raceId','driverId','lap'], ascending=[True,True,True])
	# 使用 groupby.nth(0) 保证不改变其他列
	first_pit = pit_sorted.groupby(['raceId','driverId'], sort=False).nth(0).reset_index()

	# 3) 新增 lap_in = pit_lap - 1（进站前一圈）
	first_pit = first_pit.copy()
	first_pit['lap_in'] = first_pit['lap'] - 1

	# 4) 计算累计圈速表（不修改原始 lap_times）
	lap_cum = calc_cumulative_lap_time(lap_times)

	# 5) 合并：按 ['raceId','driverId','lap_in'] 与 lap_cum 的 ['raceId','driverId','lap'] 匹配
	merged = first_pit.merge(
		lap_cum,
		left_on=['raceId','driverId','lap_in'],
		right_on=['raceId','driverId','lap'],
		how='left',
		suffixes=('','_lap')
	)

	# 将累计时间列命名为 my_cum_before
	if 'cumulative_ms' in merged.columns:
		merged = merged.rename(columns={'cumulative_ms': 'my_cum_before'})
	else:
		merged['my_cum_before'] = pd.NA

	# 清理重复的右侧 lap 列（来自 lap_cum），保留原 first_pit 的 lap
	if 'lap_lap' in merged.columns:
		merged = merged.drop(columns=['lap_lap'])
	if 'lap' in merged.columns and 'lap_in' in merged.columns:
		# 保持原始 pit 的 lap 列
		pass

	# 保存到 data_dict 以便后续使用
	data_dict['first_pit_df'] = first_pit
	data_dict['first_pit_with_cum_before'] = merged

	# 打印摘要
	total_first_pits = len(first_pit)
	non_null_cum = merged['my_cum_before'].notna().sum()
	print(f"first_pit_df rows: {total_first_pits}")
	print(f"my_cum_before non-null: {non_null_cum}")

	return merged


# 执行构建 first-pit + cumulative
first_pit_enh = build_first_pit_with_cumulative(data)


# ---------------------------
# Step 2: 计算与前一位车手的累计时间差（gap_pre）
# ---------------------------
def compute_gap_to_leader_before_pit(data_dict: dict) -> pd.DataFrame | None:
	"""
	对 data_dict['first_pit_with_cum_before'] 中的每条记录，找到 lap_in 那一圈的 position，并找到前一位车手的 cumulative_ms，计算 gap_pre = my_cum_before - front_cum_before。

	返回带有新列的 DataFrame 并保存为 data_dict['first_pit_with_gap']。
	"""
	first = data_dict.get('first_pit_with_cum_before')
	lap_times = data_dict.get('lap_times')
	if first is None:
		print("Cannot compute gaps: 'first_pit_with_cum_before' not found")
		return None
	if lap_times is None:
		print("Cannot compute gaps: 'lap_times' not found")
		return None

	# 不修改原始
	first_df = first.copy()
	lap_df = lap_times.copy()

	# 确保 milliseconds 数值并保留 position
	lap_df['milliseconds'] = pd.to_numeric(lap_df['milliseconds'], errors='coerce')

	# 计算累计（group by raceId, driverId） - 使用同名列 cumulative_ms
	lap_df = lap_df.sort_values(['raceId','driverId','lap'], ascending=[True,True,True])
	lap_df['cumulative_ms'] = lap_df.groupby(['raceId','driverId'])['milliseconds'].cumsum()

	# 为合并准备 lap_times 的位置表
	lap_pos = lap_df[['raceId','lap','position','driverId','cumulative_ms']].copy()

	# 1) 在 first_df 中查找我的 position_in：用 raceId, driverId, lap_in -> lap_pos (lap)
	first_df = first_df.merge(
		lap_pos,
		left_on=['raceId','driverId','lap_in'],
		right_on=['raceId','driverId','lap'],
		how='left',
		suffixes=('','_lap')
	)
	# 合并后，lap 列来自 lap_pos 与 first_df 的 lap_in：我们只需要 position
	first_df = first_df.rename(columns={'position': 'position_in', 'cumulative_ms': 'my_cum_before_check'})

	# 如果 my_cum_before 存在，优先使用已有的 my_cum_before（来自之前合并），否则使用计算出的 my_cum_before_check
	if 'my_cum_before' not in first_df.columns:
		first_df['my_cum_before'] = first_df['my_cum_before_check']

	# 2) 计算前车 position
	first_df['front_pos'] = first_df['position_in'] - 1

	# 3) 将前车信息合并进来：按 raceId, lap_in -> lap, front_pos -> position
	# 准备前车表
	front_table = lap_pos.rename(columns={'driverId': 'front_driverId', 'cumulative_ms': 'front_cum_before'})

	merged = first_df.merge(
		front_table,
		left_on=['raceId','lap_in','front_pos'],
		right_on=['raceId','lap','position'],
		how='left',
		suffixes=('','_front')
	)

	# 4) 计算 gap_pre
	merged['gap_pre'] = merged['my_cum_before'] - merged['front_cum_before']

	# 标记没有前车的样本（position_in == 1 或 position_in NaN）
	merged['has_front'] = (~merged['front_cum_before'].isna()) & (~merged['position_in'].isna()) & (merged['position_in'] > 1)

	# 保存结果
	data_dict['first_pit_with_gap'] = merged

	# 打印统计
	total = len(merged)
	has_front = merged['has_front'].sum()
	print(f"Computed gaps for {total} first-pit records; {has_front} have a valid front driver and gap_pre")

	return merged


# 执行 gap 计算
first_pit_gap = compute_gap_to_leader_before_pit(data)


# ---------------------------
# Step 3: 绘制 gap_pre 的箱线图并基于 IQR 计算 outlier 阈值
# ---------------------------
def plot_gap_pre_boxplot(data_dict: dict, iqr_multiplier: float = 1.5):
	try:
		import matplotlib.pyplot as plt
		has_plt = True
	except Exception:
		has_plt = False

	df = data_dict.get('first_pit_with_gap')
	if df is None:
		print("No 'first_pit_with_gap' found; skipping boxplot")
		return None

	# 只使用有前车且 gap_pre 非空的记录
	s = pd.to_numeric(df.loc[df['has_front'] == True, 'gap_pre'], errors='coerce').dropna()
	if s.empty:
		print('No gap_pre values available for plotting')
		return None

	# 计算 IQR 与阈值
	q1 = s.quantile(0.25)
	q3 = s.quantile(0.75)
	iqr = q3 - q1
	lower = q1 - iqr_multiplier * iqr
	upper = q3 + iqr_multiplier * iqr

	# 统计异常值数
	outliers_low = (s < lower).sum()
	outliers_high = (s > upper).sum()
	outliers_total = outliers_low + outliers_high

	print(f"gap_pre Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}")
	print(f"Outlier thresholds: lower={lower:.2f}, upper={upper:.2f}")
	print(f"Outliers: low={outliers_low}, high={outliers_high}, total={outliers_total}")

	# 绘图并保存到 F1/data（如果 matplotlib 可用）
	base = Path(__file__).resolve().parent
	out_dir = base / 'data'
	out_dir.mkdir(parents=True, exist_ok=True)
	out_path = out_dir / 'gap_pre_boxplot.png'

	stats = {
		'q1': q1,
		'q3': q3,
		'iqr': iqr,
		'lower': lower,
		'upper': upper,
		'outliers_low': int(outliers_low),
		'outliers_high': int(outliers_high),
		'outliers_total': int(outliers_total),
		'plot_path': None
	}

	if not has_plt:
		print('matplotlib is not installed; skipping plot generation.')
		return stats

	try:
		fig, ax = plt.subplots(figsize=(8, 3))

		# 只显示最大的 outlier（若其超过 upper）
		max_val = float(s.max())
		fliers = []
		if max_val > upper:
			fliers = [max_val]

		# 构建 bxp 统计结构，手动指定 q1/q3/median/whiskers/fliers
		med = float(s.quantile(0.5))
		bxp_stats = [{
			'med': med,
			'q1': float(q1),
			'q3': float(q3),
			'whislo': float(lower),
			'whishi': float(upper),
			'fliers': fliers
		}]

		ax.bxp(bxp_stats, vert=False, showfliers=True, widths=0.6)
		ax.set_xlabel('gap_pre (ms)')
		ax.set_yticks([])
		ax.set_title('Boxplot of gap_pre (only records with front driver)')

		# 在图上画出阈值线以便参考（可选）
		ax.axvline(lower, color='red', linestyle='--')
		ax.axvline(upper, color='red', linestyle='--')

		fig.tight_layout()
		fig.savefig(out_path)
		plt.close(fig)
		stats['plot_path'] = str(out_path)
		print(f"Saved boxplot to: {out_path}")
	except Exception as e:
		print(f"Failed to generate/save plot: {e}")

	return stats


# 运行并生成箱线图与阈值
plot_stats = plot_gap_pre_boxplot(data)


# ---------------------------
# Step 4: 选择对手并计算相应的累计时间差
# ---------------------------
def select_opponent_based_on_gap(data_dict: dict, stats: dict | None = None):
	"""
	对 data_dict['first_pit_with_gap'] 中的每条记录选择对手：
	  - 默认选择前车（front_driverId）。
	  - 若 gap_pre > stats['upper']，则将该记录视为 outlier 并从后续分析中移除（不再作为候选）。
	保存并返回带有新列的数据表（data_dict['first_pit_with_opponent']）。

	新增列：opponent_driverId, opponent_type ('front'/'none'), opp_cum_before, gap_pre_opponent
	"""
	first = data_dict.get('first_pit_with_gap')
	lap_times = data_dict.get('lap_times')
	if first is None:
		print("No 'first_pit_with_gap' found; skipping opponent selection")
		return None
	if lap_times is None:
		print("No 'lap_times' found; skipping opponent selection")
		return None

	if stats is None:
		# 尝试从全局 plot_stats 获取
		stats = globals().get('plot_stats')

	upper = None
	if stats and isinstance(stats, dict) and 'upper' in stats:
		upper = stats['upper']

	df = first.copy()

	# 确保关键列存在
	for col in ['position_in','my_cum_before','gap_pre']:
		if col not in df.columns:
			df[col] = pd.NA

	# 如果上阈值已知，则将 gap_pre > upper 的样本视为 outlier 并移除，不再参与后续分析
	removed_count = 0
	if upper is not None:
		outlier_mask = df['gap_pre'].notna() & (df['gap_pre'] > upper)
		removed_count = int(outlier_mask.sum())
		if removed_count > 0:
			df = df.loc[~outlier_mask].reset_index(drop=True)
			print(f"Removed {removed_count} records as gap_pre outliers (gap_pre > upper={upper})")

	# 准备 lap_pos 表用于按 (raceId, lap, position) 查找 driver 和 cumulative
	lap_df = lap_times.copy()
	lap_df['milliseconds'] = pd.to_numeric(lap_df['milliseconds'], errors='coerce')
	lap_df = lap_df.sort_values(['raceId','driverId','lap'], ascending=[True,True,True])
	lap_df['cumulative_ms'] = lap_df.groupby(['raceId','driverId'])['milliseconds'].cumsum()
	lap_pos = lap_df[['raceId','lap','position','driverId','cumulative_ms']].copy()

	# 默认使用前车信息（如果存在已有列 front_driverId/front_cum_before）
	df['opponent_driverId'] = df.get('front_driverId')
	df['opponent_type'] = pd.NA
	df['opp_cum_before'] = df.get('front_cum_before')

	# 将有前车的记录标记为默认 'front'
	df.loc[df['opponent_driverId'].notna(), 'opponent_type'] = 'front'

	# 对于仍然没有 opponent_driverId 的记录标为 'none'
	df.loc[df['opponent_driverId'].isna(), 'opponent_type'] = 'none'

	# 计算 gap_pre_opponent = opp_cum_before - my_cum_before
	df['gap_pre_opponent'] = pd.to_numeric(df['opp_cum_before'], errors='coerce') - pd.to_numeric(df['my_cum_before'], errors='coerce')

	data_dict['first_pit_with_opponent'] = df

	total = len(df)
	print(f"Opponent selection done: total={total}, removed_outliers={removed_count}")

	return df


# 执行对手选择
first_pit_opponents = select_opponent_based_on_gap(data, plot_stats)


# ---------------------------
# Step 5: 筛选“我比对手更早进站”的样本（undercut candidates）
# ---------------------------
def filter_undercut_candidates(data_dict: dict) -> pd.DataFrame | None:
	"""
	对 data_dict['first_pit_with_opponent'] 中的每条记录，查找 opponent 在同一 raceId 的第一次进站（最小 pit lap），
	并保留满足 my_pit_lap < opponent_first_pit_lap 的样本（即我比对手更早进站）。

	保存结果到 data_dict['first_pit_undercut_candidates']，并返回该 DataFrame。
	"""
	first = data_dict.get('first_pit_with_opponent')
	pit_clean = data_dict.get('pit_stops_clean')
	if first is None:
		print("No 'first_pit_with_opponent' found; skipping undercut filtering")
		return None
	if pit_clean is None:
		print("No 'pit_stops_clean' found; skipping undercut filtering")
		return None

	# 复制以避免修改原始
	df = first.copy()

	# 确保有 opponent_driverId 列
	if 'opponent_driverId' not in df.columns:
		df['opponent_driverId'] = pd.NA

	# 计算每个 (raceId, driverId) 的第一次停站 lap（最小 lap）——来自 pit_stops_clean
	grp = (
		pit_clean.groupby(['raceId','driverId'], sort=False)['lap']
		.min()
		.reset_index()
		.rename(columns={'lap': 'opponent_first_pit_lap', 'driverId': 'opponent_driverId'})
	)

	# 将 opponent 的首停信息合并到 df（基于 raceId 和 opponent_driverId）
	merged = df.merge(grp, on=['raceId','opponent_driverId'], how='left')

	# my_pit_lap 来自 first_pit 的 lap 列（确保列名为 'lap'）
	if 'lap' not in merged.columns:
		print("Warning: 'lap' (my pit lap) not found in first_pit records")
		return None

	merged = merged.copy()
	merged['my_pit_lap'] = pd.to_numeric(merged['lap'], errors='coerce')
	merged['opponent_first_pit_lap'] = pd.to_numeric(merged['opponent_first_pit_lap'], errors='coerce')

	# 标记 undercut（我比对手更早进站）
	merged['is_undercut_candidate'] = (merged['my_pit_lap'].notna() & merged['opponent_first_pit_lap'].notna() & (merged['my_pit_lap'] < merged['opponent_first_pit_lap']))

	# 保存并打印摘要
	data_dict['first_pit_undercut_candidates'] = merged[ merged['is_undercut_candidate'] ].reset_index(drop=True)

	total = len(merged)
	candidates = len(data_dict['first_pit_undercut_candidates'])
	print(f"Undercut filtering: total_first_pit={total}, undercut_candidates={candidates}")

	return data_dict['first_pit_undercut_candidates']


# 执行筛选
first_pit_undercut = filter_undercut_candidates(data)


# ---------------------------
# Step 6: 对手一停后两圈的累计时间（opp_cum_after, my_cum_after）
# ---------------------------
def compute_after2_cumulative(data_dict: dict) -> pd.DataFrame | None:
	"""
	对 data_dict['first_pit_undercut_candidates'] 中的每条记录，计算 opponent_first_pit_lap + 2 (lap_after)，
	并从 lap_times 的累计表中获取对手和我在 lap_after 的 cumulative_ms（分别为 opp_cum_after, my_cum_after）。
	丢弃在该圈任一方没有记录的样本。

	结果保存为 data_dict['first_pit_undercut_after2']。
	"""
	df = data_dict.get('first_pit_undercut_candidates')
	lap_times = data_dict.get('lap_times')
	if df is None:
		print("No 'first_pit_undercut_candidates' found; skipping after-2 cumulative computation")
		return None
	if lap_times is None:
		print("No 'lap_times' found; skipping after-2 cumulative computation")
		return None

	# 复制
	df2 = df.copy()

	# 计算 lap_after = opponent_first_pit_lap + 2
	df2['opponent_first_pit_lap'] = pd.to_numeric(df2.get('opponent_first_pit_lap'), errors='coerce')
	df2['lap_after'] = df2['opponent_first_pit_lap'] + 2

	# 计算 lap_times 的累计表
	lap_cum = calc_cumulative_lap_time(lap_times)

	# 为合并准备表格：对手表 (raceId, driverId -> opponent_driverId, lap -> lap_after)
	# 保留 position 以便检查对手在 lap_after 是否有有效位置
	opp_table = lap_cum.rename(columns={'driverId': 'opponent_driverId', 'cumulative_ms': 'opp_cum_after'}).copy()
	# 合并对手累计（基于 raceId, opponent_driverId, lap_after == lap）
	merged = df2.merge(
		opp_table[['raceId','opponent_driverId','lap','opp_cum_after','position']],
		left_on=['raceId','opponent_driverId','lap_after'],
		right_on=['raceId','opponent_driverId','lap'],
		how='left'
	)
	# 将对手合并来的 position 重命名为 opp_position_after
	if 'position' in merged.columns:
		merged = merged.rename(columns={'position': 'opp_position_after'})

	# 合并我自己的累计与位置（基于 raceId, driverId, lap_after==lap）
	# lap_cum 可能包含 position 列（calc_cumulative_lap_time 已保留），我们同时获取累计和 position
	my_table = lap_cum.rename(columns={'driverId': 'driverId', 'cumulative_ms': 'my_cum_after'}).copy()
	# 合并 my cumulative 和 my position
	my_merge_cols = ['raceId','driverId','lap','my_cum_after']
	if 'position' in my_table.columns:
		my_merge_cols.append('position')
	merged = merged.merge(
		my_table[my_merge_cols],
		left_on=['raceId','driverId','lap_after'],
		right_on=['raceId','driverId','lap'],
		how='left'
	)
	# 若存在 position，则重命名为 my_position_after
	if 'position' in merged.columns:
		merged = merged.rename(columns={'position': 'my_position_after'})

	# 清理临时重复列 'lap_x' / 'lap_y' 等
	merged = merged.drop(columns=[c for c in ['lap_x','lap_y'] if c in merged.columns], errors='ignore')

	# 丢弃任一方在 lap_after 没有累计时间，或对手/我在 lap_after 没有有效 position 的样本
	before = len(merged)
	required = ['opp_cum_after','my_cum_after']
	# 如果有 opp_position_after/my_position_after 则也作为必需条件，并确保其为数值且大于 0
	if 'opp_position_after' in merged.columns:
		merged['opp_position_after'] = pd.to_numeric(merged['opp_position_after'], errors='coerce')
		required.append('opp_position_after')
	if 'my_position_after' in merged.columns:
		merged['my_position_after'] = pd.to_numeric(merged['my_position_after'], errors='coerce')
		required.append('my_position_after')

	merged = merged.dropna(subset=required).reset_index(drop=True)

	# 过滤掉 position 非正的行（例如 NaN/0/-1）
	invalid_before_pos = 0
	if 'opp_position_after' in merged.columns:
		invalid_before_pos += int((merged['opp_position_after'] <= 0).sum())
		merged = merged[ merged['opp_position_after'] > 0 ].reset_index(drop=True)
	if 'my_position_after' in merged.columns:
		invalid_before_pos += int((merged['my_position_after'] <= 0).sum())
		merged = merged[ merged['my_position_after'] > 0 ].reset_index(drop=True)

	after = len(merged)

	dropped_missing = before - after

	data_dict['first_pit_undercut_after2'] = merged
	print(f"After-2 cumulative: before={before}, after_drop_missing={after}, dropped_missing={dropped_missing}")

	# 额外统计：对手和我在 lap_after 的位置分布（如果存在）
	if 'opp_position_after' in merged.columns and 'my_position_after' in merged.columns:
		valid_positions = len(merged)
		print(f"Valid position pairs at lap_after: {valid_positions}")
		pos_stats = merged[['opp_position_after','my_position_after']].describe().loc[['min','25%','50%','75%','max']]
		print('Position stats (opp,my):')
		print(pos_stats.to_string())

		# 额外统计：统计在 lap_after 我是否比对手名次更前（my_position_after < opp_position_after）
		try:
			opp_pos = pd.to_numeric(merged['opp_position_after'], errors='coerce')
			my_pos = pd.to_numeric(merged['my_position_after'], errors='coerce')
			ahead_mask = my_pos.lt(opp_pos).fillna(False)
			# 将布尔列保存以便后续分析
			merged['my_ahead_after'] = ahead_mask
			ahead_count = int(ahead_mask.sum())
			total_pairs = len(merged)
			ahead_pct = (ahead_count / total_pairs * 100) if total_pairs > 0 else 0.0
			print(f"Cases where my_position_after < opp_position_after: {ahead_count} / {total_pairs} ({ahead_pct:.1f}%)")
		except Exception as _:
			# 避免因意外类型问题导致流程中断
			print('Could not compute my_position_after < opp_position_after statistics')

	return merged


# 执行 Step 6
first_pit_undercut_after2 = compute_after2_cumulative(data)


# ---------------------------
# Step 7: 计算 gap_post 并构造成功/失败标签
# ---------------------------
def compute_undercut_outcome(data_dict: dict) -> pd.DataFrame | None:
	"""
	使用 data_dict['first_pit_undercut_after2'] 计算：
	  - gap_before = opp_cum_before - my_cum_before
	  - gap_after = opp_cum_after - my_cum_after
	  - gap_change = gap_after - gap_before

	成功定义：
	  - hard_success（反超成功）：gap_after < 0，即我在 lap_after 的累计时间小于对手（时间口径）。
	  - soft_success（差距缩小）：未反超但 gap_after < gap_before（差距变小）。

	机器学习标签仅输出：
      - label_overall (hard 或 soft 为 1）
      - label_hard（只有 hard 为 1）
	"""
	df = data_dict.get('first_pit_undercut_after2')
	if df is None:
		print("No 'first_pit_undercut_after2' found; skipping outcome computation")
		return None

	out = df.copy()

	# 确保相关列为数值
	for col in ['opp_cum_before','my_cum_before','opp_cum_after','my_cum_after']:
		if col in out.columns:
			out[col] = pd.to_numeric(out[col], errors='coerce')
		else:
			out[col] = pd.NA

	# 计算 gaps
	# 按新规则计算 gaps（以我 - 对手 的差距）
	# gap_before = my_cum_before - opp_cum_before
	# gap_after = my_cum_after - opp_cum_after
	out['gap_before'] = pd.to_numeric(out['my_cum_before'], errors='coerce') - pd.to_numeric(out['opp_cum_before'], errors='coerce')
	out['gap_after'] = pd.to_numeric(out['my_cum_after'], errors='coerce') - pd.to_numeric(out['opp_cum_after'], errors='coerce')
	# gap_change = gap_after - gap_before
	out['gap_change'] = out['gap_after'] - out['gap_before']

	# 计算 success 类型：hard / soft / none
	# 先确保 position 列存在并为数值
	if 'opp_position_after' in out.columns:
		out['opp_position_after'] = pd.to_numeric(out['opp_position_after'], errors='coerce')
	else:
		out['opp_position_after'] = pd.NA
	if 'my_position_after' in out.columns:
		out['my_position_after'] = pd.to_numeric(out['my_position_after'], errors='coerce')
	else:
		out['my_position_after'] = pd.NA

	# hard_success: 当 gap_after < 0 （我在 lap_after 的累计时间小于对手，表示反超）
	out['hard_success'] = 0
	gap_after_series = pd.to_numeric(out['gap_after'], errors='coerce')
	hard_mask = gap_after_series.lt(0).fillna(False)
	# out.loc[hard_mask, 'hard_success'] = 1
	out['hard_success'] = hard_mask.astype(int)

	# soft_success: 非 hard 且 gap_change < 0（gap_after - gap_before < 0 表示差距缩小）
	out['soft_success'] = 0
	gap_change_series = pd.to_numeric(out['gap_change'], errors='coerce')
	soft_mask = (~hard_mask) & gap_change_series.lt(0).fillna(False)
	# out.loc[soft_mask, 'soft_success'] = 1
	out['soft_success'] = soft_mask.astype(int)

	# outcome_type 文本标签
	out['outcome_type'] = 'none'
	out.loc[hard_mask, 'outcome_type'] = 'hard'
	out.loc[soft_mask, 'outcome_type'] = 'soft'

	# label: hard 或 soft 均视为成功 (1)，否则 0
	# 新增两套标签：
	# label_overall = 1 当且仅当 hard 或 soft 成功
	out['label_overall'] = 0
	out.loc[hard_mask | soft_mask, 'label_overall'] = 1
	# label_hard = 1 仅当 hard_success（soft/none 都为 0）
	out['label_hard'] = 0
	out.loc[hard_mask, 'label_hard'] = 1
	# 兼容旧代码：保持原来的 'label' 等于 label_overall
	# out['label'] = out['label_overall']

	# 保存并打印统计
	data_dict['first_pit_outcome'] = out
	total = len(out)
	hard = int(out['hard_success'].sum())
	soft = int(out['soft_success'].sum())
	none = int((out['outcome_type'] == 'none').sum())

	overall_successes = int(out['label_overall'].sum())
	hard_only_successes = int(out['label_hard'].sum())

	print(
		f"Outcome computed: total={total}, "
		f"hard_success={hard}, soft_success={soft}, none={none}, "
		f"overall_success(label_overall=1)={overall_successes}, "
		f"hard_only_success(label_hard=1)={hard_only_successes}"
	)



	# Validate: time-based (gap_after<0) vs position-based (my_pos<opp_pos)
	if "my_position_after" in out.columns and "opp_position_after" in out.columns:
		pos_hard = pd.to_numeric(out["my_position_after"], errors="coerce") < pd.to_numeric(out["opp_position_after"], errors="coerce")
		time_hard = out["hard_success"].astype(bool)
		both_valid = pos_hard.notna() & time_hard.notna()
		agree = (pos_hard[both_valid] == time_hard[both_valid]).sum()
		total_valid = both_valid.sum()
		agree_rate = agree / total_valid * 100 if total_valid > 0 else float("nan")
		time_only = (time_hard[both_valid] & ~pos_hard[both_valid]).sum()
		pos_only = (pos_hard[both_valid] & ~time_hard[both_valid]).sum()
		print(
			f"Hard-success definition check: time(gap_after<0) vs position(my_pos<opp_pos) "
			f"agree={agree}/{total_valid} ({agree_rate:.1f}%), "
			f"time_only={time_only}, pos_only={pos_only}"
		)

	return out


# 执行 Step 7
first_pit_outcome = compute_undercut_outcome(data)


# ---------------------------
# Step 8: 计算比赛进度并划分四分区
# 将比赛平分成4个区间，Q1 0-25，Q2 25-50，Q3 50-75，Q4 75-100
# race_progress = my_pit_lap / total_laps
# 结果保存为 data_dict['first_pit_with_progress']，以供后续 Step 使用
def assign_race_progress_quartile(data_dict: dict) -> pd.DataFrame | None:
	first = data_dict.get('first_pit_outcome')
	if first is None:
		print("No 'first_pit_outcome' found; skipping race progress assignment")
		return None

	df = first.copy()

	# 获取每场比赛的总圈数：优先使用 races.laps，否则从 lap_times 推断最大 lap
	races = data_dict.get('races')
	lap_times = data_dict.get('lap_times')
	total_laps_series = None
	if races is not None and 'laps' in races.columns:
		try:
			total_laps_series = races.set_index('raceId')['laps']
		except Exception:
			total_laps_series = None
	if total_laps_series is None and lap_times is not None and 'lap' in lap_times.columns:
		try:
			total_laps_series = lap_times.groupby('raceId')['lap'].max()
		except Exception:
			total_laps_series = None

	# 映射 total_laps
	if total_laps_series is not None:
		df['total_laps'] = df['raceId'].map(total_laps_series)
	else:
		df['total_laps'] = pd.NA

	# 确保 my_pit_lap 列存在并为数值
	df['my_pit_lap'] = pd.to_numeric(df.get('my_pit_lap', df.get('lap')), errors='coerce')

	# 计算 race_progress（0-1）
	df['race_progress'] = pd.to_numeric(df['my_pit_lap'], errors='coerce') / pd.to_numeric(df['total_laps'], errors='coerce')

	# 划分四分区函数
	def _quartile_label(p):
		try:
			if p is None or (isinstance(p, float) and pd.isna(p)):
				return pd.NA
			pct = float(p) * 100.0
		except Exception:
			return pd.NA
		if pct <= 25.0:
			return 'Q1'
		if pct <= 50.0:
			return 'Q2'
		if pct <= 75.0:
			return 'Q3'
		return 'Q4'

	df['race_quartile'] = df['race_progress'].apply(_quartile_label)

	data_dict['first_pit_with_progress'] = df
	print(f"Assigned race_progress and race_quartile for {len(df)} records")
	return df


# 执行 Step 8
first_pit_with_progress = assign_race_progress_quartile(data)


# ==========================================
# Step 8.5: 计算超车难度 (Overtake Difficulty)
# ==========================================
def compute_overtake_difficulty(data_dict: dict) -> dict:
	"""
	计算每个赛道的平均超车次数，用于衡量赛道的超车难度。
	
	步骤：
	1. 从 lap_times 计算每圈 position 变化
	2. 排除第一圈和进站相关的圈
	3. 累计每场比赛的超车次数
	4. 按赛道聚合出平均超车次数
	5. 返回 {circuitId: avg_overtakes} 的字典
	"""
	
	laps = data_dict.get('lap_times')
	races = data_dict.get('races')
	
	if laps is None:
		print("Warning: lap_times not found, skipping overtake_difficulty computation")
		return {}
	
	# 复制并排序
	laps = laps.copy()
	laps = laps.sort_values(['raceId', 'driverId', 'lap'])
	
	# 确保 position 是数值类型
	laps['position'] = pd.to_numeric(laps['position'], errors='coerce')
	
	# 计算每个车手相邻两圈的 position 变化
	laps['pos_prev'] = laps.groupby(['raceId', 'driverId'])['position'].shift(1)
	
	# pos_gain: 正值表示超车（排名上升），负值表示被超车
	# pos_gain = pos_prev - position，示例：pos_prev=5, position=4 => gain=1（超车）
	laps['pos_gain'] = laps['pos_prev'] - laps['position']
	
	# 排除第一圈相关的所有变化
	# - lap = 1 本身不能用（第一圈结束后才有 position 信息）
	# - lap = 2 的 pos_prev 是 lap=1 的 position，也要排除
	mask_not_first = (laps['lap'] != 1) & (laps['lap'] != 2)
	laps_clean = laps[mask_not_first].copy()
	
	# 排除进站相关的圈
	# 检查是否有 pit_lap 或其他进站标记，如果没有则跳过此步
	if 'is_pit_related' in laps_clean.columns:
		laps_clean = laps_clean[~laps_clean['is_pit_related']].copy()
	elif 'pit_duration' in laps_clean.columns:
		# 如果有 pit_duration 且不为 NaN，则认为是进站圈
		laps_clean = laps_clean[laps_clean['pit_duration'].isna()].copy()
	
	# 统计每场比赛的超车次数（只计算正的 pos_gain）
	# 超车次数 = 所有 pos_gain > 0 的记录数
	race_overtake_counts = {}
	for race_id, race_group in laps_clean.groupby('raceId'):
		# 计算超车次数（pos_gain > 0）
		overtakes = (race_group['pos_gain'] > 0).sum()
		race_overtake_counts[race_id] = overtakes
	
	# 获取 races 表中的 raceId -> circuitId 映射
	circuit_map = {}
	if races is not None and 'raceId' in races.columns and 'circuitId' in races.columns:
		circuit_map = dict(zip(races['raceId'], races['circuitId']))
	
	# 将 race overtakes 聚合到 circuit 级别
	circuit_overtake_list = {}
	for race_id, overtakes in race_overtake_counts.items():
		circuit_id = circuit_map.get(race_id)
		if circuit_id is not None and not pd.isna(circuit_id):
			if circuit_id not in circuit_overtake_list:
				circuit_overtake_list[circuit_id] = []
			circuit_overtake_list[circuit_id].append(overtakes)
	
	# 计算每个赛道的平均超车次数
	circuit_avg_overtakes = {}
	for circuit_id, overtake_list in circuit_overtake_list.items():
		avg = sum(overtake_list) / len(overtake_list)
		circuit_avg_overtakes[circuit_id] = avg
	
	print(f"Computed overtake_difficulty for {len(circuit_avg_overtakes)} circuits")
	if circuit_avg_overtakes:
		avg_val = sum(circuit_avg_overtakes.values()) / len(circuit_avg_overtakes)
		print(f"  Average overtakes across all circuits: {avg_val:.2f}")
	
	data_dict['circuit_avg_overtakes'] = circuit_avg_overtakes
	return circuit_avg_overtakes


# 执行 Step 8.5
circuit_avg_overtakes = compute_overtake_difficulty(data)


# ---------------------------
# Step 8.6: 计算 Net Advantage 特征（已整合到 Step 9 中）
# ---------------------------
# Net Advantage 的计算现在在 build_undercut_dataset 函数中进行
# 因为需要先计算 circuit_avg_pit_time 和 team_avg_pit_time

# 保留原函数定义以供参考（不再调用）
def calculate_net_advantage_deprecated(data_dict: dict) -> pd.DataFrame | None:
	"""
	为每个进站记录计算 Net Advantage 特征：
	1. 计算每个车手的 gain_ms = time_old - time_new
	   - time_old: 进站前3圈（L-1, L-2, L-3）圈速中位数
	   - time_new: 出站后3圈（L+2, L+3, L+4）圈速中位数
	2. 为每一圈估计"新胎市场价" gain_est（过去10圈进站车手的 gain_ms 中位数）
	3. Net Advantage = gain_est - total_cost
	
	输入：data_dict['first_pit_with_progress'] 和 data_dict['lap_times']
	输出：添加了 gain_ms, gain_est, net_advantage 列的 DataFrame
	"""
	first_pit = data_dict.get('first_pit_with_progress')
	lap_times = data_dict.get('lap_times')
	
	if first_pit is None:
		print("No 'first_pit_with_progress' found; skipping net advantage calculation")
		return None
	if lap_times is None:
		print("No 'lap_times' found; skipping net advantage calculation")
		return None
	
	df = first_pit.copy()
	lap_df = lap_times.copy()
	
	# 确保数值类型
	lap_df['milliseconds'] = pd.to_numeric(lap_df['milliseconds'], errors='coerce')
	lap_df['lap'] = pd.to_numeric(lap_df['lap'], errors='coerce')
	df['my_pit_lap'] = pd.to_numeric(df['my_pit_lap'], errors='coerce')
	
	# 为每个进站记录计算 gain_ms
	gain_list = []
	
	for idx, row in df.iterrows():
		race_id = row['raceId']
		driver_id = row['driverId']
		pit_lap = row['my_pit_lap']
		
		if pd.isna(pit_lap):
			gain_list.append(pd.NA)
			continue
		
		# 获取该车手该场比赛的所有圈速
		driver_laps = lap_df[
			(lap_df['raceId'] == race_id) & 
			(lap_df['driverId'] == driver_id)
		].copy()
		
		if driver_laps.empty:
			gain_list.append(pd.NA)
			continue
		
		# 进站前3圈: L-1, L-2, L-3
		laps_before = driver_laps[
			driver_laps['lap'].isin([pit_lap-1, pit_lap-2, pit_lap-3])
		]['milliseconds'].dropna()
		
		# 出站后3圈: L+2, L+3, L+4
		laps_after = driver_laps[
			driver_laps['lap'].isin([pit_lap+2, pit_lap+3, pit_lap+4])
		]['milliseconds'].dropna()
		
		# 计算中位数
		if len(laps_before) > 0 and len(laps_after) > 0:
			time_old = laps_before.median()
			time_new = laps_after.median()
			gain_ms = time_old - time_new
			gain_list.append(gain_ms)
		else:
			gain_list.append(pd.NA)
	
	df['gain_ms'] = gain_list
	
	# 为每一圈估计"新胎市场价" gain_est
	# 创建一个按 (raceId, lap) 分组的 gain_ms 映射表
	pit_gain_map = df[['raceId', 'my_pit_lap', 'gain_ms']].copy()
	pit_gain_map = pit_gain_map.dropna(subset=['my_pit_lap', 'gain_ms'])
	pit_gain_map['my_pit_lap'] = pit_gain_map['my_pit_lap'].astype(int)
	
	gain_est_list = []
	
	for idx, row in df.iterrows():
		race_id = row['raceId']
		pit_lap = row['my_pit_lap']
		own_gain = row['gain_ms']
		
		if pd.isna(pit_lap):
			gain_est_list.append(pd.NA)
			continue
		
		# 获取该场比赛过去10圈（pit_lap-10 到 pit_lap-1）进站的车手的 gain_ms
		past_gains = pit_gain_map[
			(pit_gain_map['raceId'] == race_id) &
			(pit_gain_map['my_pit_lap'] >= pit_lap - 10) &
			(pit_gain_map['my_pit_lap'] < pit_lap)
		]['gain_ms']
		
		if len(past_gains) > 0:
			# 有历史数据，使用中位数
			gain_est = past_gains.median()
		elif not pd.isna(own_gain):
			# 没有历史数据，使用自己的真实收益
			gain_est = own_gain
		else:
			gain_est = pd.NA
		
		gain_est_list.append(gain_est)
	
	df['gain_est'] = gain_est_list
	
	# 计算 total_cost（如果还没有的话）
	if 'total_cost' not in df.columns:
		if 'gap_before' in df.columns and 'circuit_avg_pit_time' in df.columns:
			df['total_cost'] = pd.to_numeric(df['gap_before'], errors='coerce') + (pd.to_numeric(df['circuit_avg_pit_time'], errors='coerce') / 1000.0)
		else:
			df['total_cost'] = pd.NA
	
	# 计算 Net Advantage = gain_est - total_cost
	df['net_advantage'] = pd.to_numeric(df['gain_est'], errors='coerce') - pd.to_numeric(df['total_cost'], errors='coerce')
	
	# 保存结果
	data_dict['first_pit_with_net_advantage'] = df
	
	# 打印统计
	valid_gain = df['gain_ms'].notna().sum()
	valid_gain_est = df['gain_est'].notna().sum()
	valid_net_adv = df['net_advantage'].notna().sum()
	
	print(f"Net Advantage calculation: total={len(df)}")
	print(f"  valid gain_ms: {valid_gain}")
	print(f"  valid gain_est: {valid_gain_est}")
	print(f"  valid net_advantage: {valid_net_adv}")
	
	if valid_gain > 0:
		print(f"  gain_ms stats: mean={df['gain_ms'].mean():.2f}, median={df['gain_ms'].median():.2f}")
	if valid_net_adv > 0:
		print(f"  net_advantage stats: mean={df['net_advantage'].mean():.2f}, median={df['net_advantage'].median():.2f}")
	
	return df


# ---------------------------
# Step 9: FeatureEngineering - 构造最终用于 ML 的 DataFrame
# ---------------------------
def build_undercut_dataset(data_dict: dict) -> pd.DataFrame | None:
	"""
	构造用于 ML 的 DataFrame，包含至少以下列：
	  - raceId, driverId, teamId (constructorId), driver_age
	  - my_pit_lap, pit_milliseconds, position_in, opponent_driverId
	  - gap_before, gap_after, gap_change
	  - label_overall, label_hard (0/1 标签)
	  - total_laps, race_progress, race_quartile (比赛进度信息)
	  - gain_ms, gain_est, total_cost, net_advantage (Net Advantage 特征)

	优先使用 first_pit_with_progress，其次使用 first_pit_outcome。
	首先计算平均 pit 时间和 total_cost，然后计算 Net Advantage。
	结果保存到 data_dict['undercut_dataset'] 并返回该 DataFrame。
	"""
	# 优先使用 first_pit_with_progress (包含进度信息)，其次使用 first_pit_outcome
	src = data_dict.get('first_pit_with_progress')
	if src is None:
		src = data_dict.get('first_pit_outcome')
	if src is None:
		print("No 'first_pit_with_progress' or 'first_pit_outcome' found; cannot build undercut_dataset")
		return None

	df = src.copy()

	# 确保需要的列存在；如果缺失则创建空列以保持一致性
	required_cols = ['raceId','driverId','my_pit_lap','position_in','opponent_driverId','gap_before','gap_after','gap_change','label_overall','label_hard']
	for c in required_cols:
		if c not in df.columns:
			df[c] = pd.NA

	# 选择 pit 毫秒列：优先使用 pit 原表的 milliseconds（若存在），否则尝试其他可能的列名
	pit_col_candidates = ['milliseconds','pit_milliseconds','pit_ms','duration']
	pit_col = None
	for c in pit_col_candidates:
		if c in df.columns:
			pit_col = c
			break

	if pit_col is not None:
		df['pit_milliseconds'] = pd.to_numeric(df[pit_col], errors='coerce')
	else:
		# 作为备选，尝试从 data_dict['pit_stops_clean'] 中匹配 (raceId, driverId, my_pit_lap)
		pit_src = data_dict.get('pit_stops_clean')
		if pit_src is not None:
			tmp = pit_src.copy()
			tmp['lap'] = pd.to_numeric(tmp['lap'], errors='coerce')
			tmp = tmp.rename(columns={'milliseconds': 'pit_milliseconds'})
			merged = df.merge(tmp[['raceId','driverId','lap','pit_milliseconds']], left_on=['raceId','driverId','my_pit_lap'], right_on=['raceId','driverId','lap'], how='left')
			df['pit_milliseconds'] = pd.to_numeric(merged['pit_milliseconds'], errors='coerce')
		else:
			df['pit_milliseconds'] = pd.NA

	# 保证数值类型
	df['my_pit_lap'] = pd.to_numeric(df['my_pit_lap'], errors='coerce')
	df['position_in'] = pd.to_numeric(df['position_in'], errors='coerce')
	df['gap_before'] = pd.to_numeric(df['gap_before'], errors='coerce')
	df['gap_after'] = pd.to_numeric(df['gap_after'], errors='coerce')
	df['gap_change'] = pd.to_numeric(df['gap_change'], errors='coerce')
	df['label_overall'] = pd.to_numeric(df.get('label_overall', pd.NA), errors='coerce')
	df['label_hard'] = pd.to_numeric(df.get('label_hard', pd.NA), errors='coerce')

	# 添加 teamId (constructorId)
	if 'constructorId' not in df.columns:
		# 尝试从 results 表中获取
		results = data_dict.get('results')
		if results is not None and 'constructorId' in results.columns:
			try:
				res_small = results[['raceId','driverId','constructorId']].copy()
				df = df.merge(res_small, on=['raceId','driverId'], how='left')
			except Exception:
				pass

	if 'constructorId' in df.columns:
		df['teamId'] = pd.to_numeric(df['constructorId'], errors='coerce')
	else:
		df['teamId'] = pd.NA

	# 添加 driver_age: 基于 race year 与 driver dob 计算
	drivers = data_dict.get('drivers')
	races = data_dict.get('races')
	
	# 获取 race_year (优先从 races 表)
	race_year_series = None
	if races is not None:
		if 'year' in races.columns:
			try:
				race_year_series = races.set_index('raceId')['year']
			except Exception:
				race_year_series = None
		elif 'date' in races.columns:
			try:
				races_tmp = races.copy()
				races_tmp['date'] = pd.to_datetime(races_tmp['date'], errors='coerce')
				race_year_series = races_tmp.set_index('raceId')['date'].dt.year
			except Exception:
				race_year_series = None

	# 合并 drivers.dob 或 age_2024
	if drivers is not None:
		try:
			drv_cols = ['driverId']
			if 'dob' in drivers.columns:
				drv_cols.append('dob')
			if 'age_2024' in drivers.columns:
				drv_cols.append('age_2024')
			drv_small = drivers[drv_cols].copy()
			if 'dob' in drv_small.columns:
				drv_small['dob'] = pd.to_datetime(drv_small['dob'], errors='coerce')
			df = df.merge(drv_small, on='driverId', how='left')
		except Exception:
			pass

	# 计算 driver_age
	df['driver_age'] = pd.NA
	if race_year_series is not None and 'dob' in df.columns:
		try:
			df['race_year'] = df['raceId'].map(race_year_series)
			df['driver_age'] = pd.to_numeric(df['race_year'], errors='coerce') - df['dob'].dt.year
		except Exception:
			df['driver_age'] = pd.NA
	
	# 如果未能从 race_year + dob 计算，退而求其次使用 age_2024
	if df['driver_age'].isna().all() and 'age_2024' in df.columns:
		df['driver_age'] = pd.to_numeric(df['age_2024'], errors='coerce')

	# 添加赛道信息：通过 races 和 circuits 表合并获取 circuitId 和 circuit_name
	circuits = data_dict.get('circuits')
	if races is not None and circuits is not None:
		try:
			# 先获取 raceId -> circuitId 的映射
			if 'circuitId' in races.columns:
				race_circuit_map = races[['raceId','circuitId']].copy()
				df = df.merge(race_circuit_map, on='raceId', how='left')
			
			# 再获取 circuitId -> circuit_name 的映射
			if 'circuitId' in df.columns and 'circuitId' in circuits.columns:
				circuit_info = circuits[['circuitId']].copy()
				if 'name' in circuits.columns:
					circuit_info['circuit_name'] = circuits['name']
				elif 'circuit_name' in circuits.columns:
					circuit_info['circuit_name'] = circuits['circuit_name']
				df = df.merge(circuit_info, on='circuitId', how='left')
		except Exception as e:
			# 如果合并失败，添加空列
			if 'circuitId' not in df.columns:
				df['circuitId'] = pd.NA
			if 'circuit_name' not in df.columns:
				df['circuit_name'] = pd.NA
	else:
		df['circuitId'] = pd.NA
		df['circuit_name'] = pd.NA

	# 保留 age_2024 列（不删除），仅清理其他临时列
	for tmp_col in ['dob','race_year','constructorId']:
		if tmp_col in df.columns:
			try:
				df = df.drop(columns=[tmp_col])
			except Exception:
				pass

	# 确保 age_2024 为数值类型
	if 'age_2024' in df.columns:
		df['age_2024'] = pd.to_numeric(df['age_2024'], errors='coerce')
	else:
		df['age_2024'] = pd.NA

	# 计算赛道平均pit stop时间 (circuit_avg_pit_time) 和车队平均pit stop时间 (team_avg_pit_time)
	enhanced_2024 = data_dict.get('enhanced_2024')
	if enhanced_2024 is not None:
		try:
			# 从 enhanced_2024 中计算赛道平均pit时间
			enh = enhanced_2024.copy()
			if 'milliseconds' in enh.columns and 'circuitId' in enh.columns:
				enh['milliseconds'] = pd.to_numeric(enh['milliseconds'], errors='coerce')
				circuit_avg = enh.groupby('circuitId')['milliseconds'].mean().reset_index()
				circuit_avg = circuit_avg.rename(columns={'milliseconds': 'circuit_avg_pit_time'})
				df = df.merge(circuit_avg, on='circuitId', how='left')
			else:
				df['circuit_avg_pit_time'] = pd.NA
			
			# 从 enhanced_2024 中计算车队平均pit时间
			if 'milliseconds' in enh.columns and 'constructorId' in enh.columns:
				enh['constructorId'] = pd.to_numeric(enh['constructorId'], errors='coerce')
				team_avg = enh.groupby('constructorId')['milliseconds'].mean().reset_index()
				team_avg = team_avg.rename(columns={'milliseconds': 'team_avg_pit_time', 'constructorId': 'teamId'})
				df = df.merge(team_avg, on='teamId', how='left')
			else:
				df['team_avg_pit_time'] = pd.NA
		except Exception as e:
			print(f"Warning: Failed to compute avg pit times: {e}")
			df['circuit_avg_pit_time'] = pd.NA
			df['team_avg_pit_time'] = pd.NA
	else:
		df['circuit_avg_pit_time'] = pd.NA
		df['team_avg_pit_time'] = pd.NA

	# 计算 total_cost 和 Net Advantage（现在 circuit_avg_pit_time 已经存在）
	if 'gap_before' in df.columns and 'circuit_avg_pit_time' in df.columns:
		df['total_cost'] = pd.to_numeric(df['gap_before'], errors='coerce') + (pd.to_numeric(df['circuit_avg_pit_time'], errors='coerce') / 1000.0)
	else:
		df['total_cost'] = pd.NA
	
	# 计算 gain_ms 和 gain_est（如果还没有）
	if 'gain_ms' not in df.columns or 'gain_est' not in df.columns:
		lap_times = data_dict.get('lap_times')
		if lap_times is not None:
			lap_df = lap_times.copy()
			lap_df['milliseconds'] = pd.to_numeric(lap_df['milliseconds'], errors='coerce')
			lap_df['lap'] = pd.to_numeric(lap_df['lap'], errors='coerce')
			df['my_pit_lap'] = pd.to_numeric(df['my_pit_lap'], errors='coerce')
			
			# 计算 gain_ms
			gain_list = []
			for idx, row in df.iterrows():
				race_id = row['raceId']
				driver_id = row['driverId']
				pit_lap = row['my_pit_lap']
				
				if pd.isna(pit_lap):
					gain_list.append(pd.NA)
					continue
				
				driver_laps = lap_df[
					(lap_df['raceId'] == race_id) & 
					(lap_df['driverId'] == driver_id)
				].copy()
				
				if driver_laps.empty:
					gain_list.append(pd.NA)
					continue
				
				laps_before = driver_laps[
					driver_laps['lap'].isin([pit_lap-1, pit_lap-2, pit_lap-3])
				]['milliseconds'].dropna()
				
				laps_after = driver_laps[
					driver_laps['lap'].isin([pit_lap+2, pit_lap+3, pit_lap+4])
				]['milliseconds'].dropna()
				
				if len(laps_before) > 0 and len(laps_after) > 0:
					time_old = laps_before.median()
					time_new = laps_after.median()
					gain_ms = time_old - time_new
					gain_list.append(gain_ms)
				else:
					gain_list.append(pd.NA)
			
			df['gain_ms'] = gain_list
			
			# 计算 gain_est（优化版：分层回退策略 + 赛道/车队分组）
			pit_gain_map = df[['raceId', 'circuitId', 'teamId', 'my_pit_lap', 'gain_ms']].copy()
			pit_gain_map = pit_gain_map.dropna(subset=['my_pit_lap', 'gain_ms'])
			pit_gain_map['my_pit_lap'] = pit_gain_map['my_pit_lap'].astype(int)
			
			# 预先计算全局、赛道、车队的历史平均值（排除异常值）
			# 使用 IQR 方法剔除异常值
			q1_global = pit_gain_map['gain_ms'].quantile(0.25)
			q3_global = pit_gain_map['gain_ms'].quantile(0.75)
			iqr_global = q3_global - q1_global
			gain_clean = pit_gain_map[
				(pit_gain_map['gain_ms'] >= q1_global - 1.5 * iqr_global) &
				(pit_gain_map['gain_ms'] <= q3_global + 1.5 * iqr_global)
			]
			

			# --- n_prior_pits: 本场比赛中在 my_pit_lap 之前已完成首停的车手数量 ---
			pit_clean_ref = data_dict.get("pit_stops_clean")
			if pit_clean_ref is not None:
				first_pits_all = pit_clean_ref.groupby(["raceId", "driverId"])["lap"].min().reset_index()
				first_pits_all = first_pits_all.rename(columns={"lap": "first_pit_lap"})
				n_prior_list = []
				for idx2, row2 in df.iterrows():
					race_pits = first_pits_all[first_pits_all["raceId"] == row2["raceId"]]
					count = int((race_pits["first_pit_lap"] < row2["my_pit_lap"]).sum())
					n_prior_list.append(count)
				df["n_prior_pits"] = n_prior_list
			else:
				df["n_prior_pits"] = pd.NA

			global_mean = gain_clean['gain_ms'].median()
			circuit_means = gain_clean.groupby('circuitId')['gain_ms'].median().to_dict()
			team_means = gain_clean.groupby('teamId')['gain_ms'].median().to_dict()
			
			gain_est_list = []
			gain_est_source_list = []
			for idx, row in df.iterrows():
				race_id = row['raceId']
				circuit_id = row['circuitId']
				team_id = row['teamId']
				pit_lap = row['my_pit_lap']
				
				if pd.isna(pit_lap):
					gain_est_source_list.append(pd.NA)
					gain_est_list.append(pd.NA)
					continue
				
				# 策略1: 使用同场比赛历史数据（排除自己，避免数据泄露）
				past_gains_race = pit_gain_map[
					(pit_gain_map['raceId'] == race_id) &
					(pit_gain_map['my_pit_lap'] < pit_lap)  # 严格小于，排除自己
				]['gain_ms']
				
				if len(past_gains_race) >= 5:
					# 有充足的同场历史数据，使用中位数
					gain_est = past_gains_race.median()
					gain_est_source = "race"
				elif len(past_gains_race) >= 2:
					# 同场历史数据较少，结合赛道平均值
					race_median = past_gains_race.median()
					circuit_avg = circuit_means.get(circuit_id, global_mean)
					gain_est = 0.7 * race_median + 0.3 * circuit_avg
					gain_est_source = "blend"
				else:
					# 策略2: 使用赛道历史数据（同一赛道，不同场次）
					past_gains_circuit = pit_gain_map[
						(pit_gain_map['circuitId'] == circuit_id) &
						(pit_gain_map['raceId'] != race_id)
					]['gain_ms']
					
					if len(past_gains_circuit) >= 3:
						# 有赛道历史数据
						gain_est = past_gains_circuit.median()
						gain_est_source = "circuit"
					else:
						# 策略3: 使用车队平均值
						team_avg = team_means.get(team_id, None)
						if team_avg is not None:
							gain_est = team_avg
							gain_est_source = "team"
						else:
							# 策略4: 最后使用全局平均值
							gain_est = global_mean
							gain_est_source = "global"
				
				gain_est_list.append(gain_est)
				gain_est_source_list.append(gain_est_source)
			
			df['gain_est'] = gain_est_list	# 计算 Net Advantage = gain_est - gap_before（带异常值截断）
			df['gain_est_source'] = gain_est_source_list
		else:
			df["gain_ms"] = pd.NA
			df["gain_est"] = pd.NA
	if 'gain_est' in df.columns and 'gap_before' in df.columns:
		net_adv_raw = pd.to_numeric(df['gain_est'], errors='coerce') - pd.to_numeric(df['gap_before'], errors='coerce')
		
		# 对 net_advantage 进行异常值截断处理（使用 IQR 方法）
		q1 = net_adv_raw.quantile(0.25)
		q3 = net_adv_raw.quantile(0.75)
		iqr = q3 - q1
		lower_bound = q1 - 3 * iqr  # 使用3倍IQR，比1.5倍更宽松
		upper_bound = q3 + 3 * iqr
		
		# 截断异常值
		df['net_advantage'] = net_adv_raw.clip(lower=lower_bound, upper=upper_bound)
		
		# 打印截断信息
		clipped_count = ((net_adv_raw < lower_bound) | (net_adv_raw > upper_bound)).sum()
		if clipped_count > 0:
			print(f"Net advantage: clipped {clipped_count} outliers (bounds: [{lower_bound:.0f}, {upper_bound:.0f}])")
	else:
		df['net_advantage'] = pd.NA

	# 构造最终数据集列顺序（包括进度信息、赛道信息和 Net Advantage 特征）
	# 注：age_2024 与 driver_age 在 2024 年数据中重复，仅保留 driver_age
	out_cols = ['raceId','driverId','teamId','driver_age','circuitId','circuit_name','my_pit_lap','pit_milliseconds','position_in','opponent_driverId','gap_before','gap_after','gap_change','label_overall','label_hard']
	
	# 若存在进度列则加入
	progress_cols = ['total_laps','race_progress','race_quartile']
	for p_col in progress_cols:
		if p_col in df.columns:
			out_cols.append(p_col)
	
	# 加入新的平均pit时间特征
	avg_cols = ['circuit_avg_pit_time','team_avg_pit_time']
	for avg_col in avg_cols:
		if avg_col in df.columns:
			out_cols.append(avg_col)
	
	# 加入 Net Advantage 相关特征
	net_adv_cols = ['gain_ms','gain_est','total_cost','net_advantage']
	for na_col in net_adv_cols:
		if na_col in df.columns:
			out_cols.append(na_col)


	# 新增特征：n_prior_pits + gain_est_source
	new_feature_cols = ["n_prior_pits", "gain_est_source"]
	for nf_col in new_feature_cols:
		if nf_col in df.columns:
			out_cols.append(nf_col)
	undercut_dataset = df[out_cols].copy()

	# 统一时间单位为秒（将 milliseconds 转换为 seconds）
	time_cols_to_convert = {
		'pit_milliseconds': 'pit_seconds',
		'gap_before': 'gap_before_sec',
		'gap_after': 'gap_after_sec',
		'gap_change': 'gap_change_sec',
		'circuit_avg_pit_time': 'circuit_avg_pit_sec',
		'team_avg_pit_time': 'team_avg_pit_sec',
		'gain_ms': 'gain_sec',
		'gain_est': 'gain_est_sec',
		'total_cost': 'total_cost_sec',
		'net_advantage': 'net_advantage_sec'
	}
	
	converted_cols = []
	for old_col, new_col in time_cols_to_convert.items():
		if old_col in undercut_dataset.columns:
			# 转换为秒
			undercut_dataset[new_col] = pd.to_numeric(undercut_dataset[old_col], errors='coerce') / 1000.0
			converted_cols.append(f"{old_col} -> {new_col}")
			# 删除原始的 milliseconds 列
			undercut_dataset = undercut_dataset.drop(columns=[old_col])
	
	if converted_cols:
		print(f"Time unit conversion (ms -> s): {len(converted_cols)} columns converted")

	# 添加超车难度特征
	# overtake_difficulty = -avg_overtakes_per_race（负值表示超车困难）
	circuit_avg_overtakes = data_dict.get('circuit_avg_overtakes', {})
	if circuit_avg_overtakes:
		undercut_dataset['overtake_difficulty'] = undercut_dataset['circuitId'].map(
			lambda cid: -circuit_avg_overtakes.get(cid, 0) if cid is not None and not pd.isna(cid) else pd.NA
		)
		print(f"Added overtake_difficulty feature (mapped {len(circuit_avg_overtakes)} circuits)")
	else:
		undercut_dataset['overtake_difficulty'] = pd.NA
		print("overtake_difficulty feature set to NA (circuit_avg_overtakes not computed)")

	# 保存为 undercut_dataset
	data_dict['undercut_dataset'] = undercut_dataset
	print(f"Built undercut_dataset with shape: {undercut_dataset.shape}")

	return undercut_dataset


# 执行 Step 9：构建 Undercut 数据集
undercut_dataset = build_undercut_dataset(data)

# --- 落盘数据集 ---
if undercut_dataset is not None:
    csv_path = base / 'data' / 'undercut_dataset.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    undercut_dataset.to_csv(csv_path, index=False)
    print(f"Saved undercut_dataset to: {csv_path}  shape={undercut_dataset.shape}")

