import runpy
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent
out_dir = base / 'data'
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / 'hard_success_gap_dataset.csv'

# 运行主分析脚本以构建中间表
g = runpy.run_path(str(base / 'analysis.py'))
data = g.get('data', {})
src = data.get('first_pit_outcome')
if src is None:
    print("No 'first_pit_outcome' found after running analysis.py; aborting")
    raise SystemExit(1)

df = src.copy()

# 构造以 hard_success 为目标的 label：1 for hard_success, 0 otherwise
if 'hard_success' in df.columns:
    df['hard_success_label'] = pd.to_numeric(df['hard_success'], errors='coerce').fillna(0).astype(int)
else:
    # 若无该列则全部标为 0
    df['hard_success_label'] = 0

# 尝试取 pit 毫秒列或从 pit_stops_clean 匹配
pit_col_candidates = ['milliseconds','pit_milliseconds','pit_ms','duration']
pit_col = None
for c in pit_col_candidates:
    if c in df.columns:
        pit_col = c
        break

if pit_col is not None:
    df['pit_milliseconds'] = pd.to_numeric(df[pit_col], errors='coerce')
else:
    pit_src = data.get('pit_stops_clean')
    if pit_src is not None:
        tmp = pit_src.copy()
        tmp['lap'] = pd.to_numeric(tmp['lap'], errors='coerce')
        tmp = tmp.rename(columns={'milliseconds': 'pit_milliseconds'})
        merged = df.merge(tmp[['raceId','driverId','lap','pit_milliseconds']], left_on=['raceId','driverId','my_pit_lap'], right_on=['raceId','driverId','lap'], how='left')
        df['pit_milliseconds'] = pd.to_numeric(merged['pit_milliseconds'], errors='coerce')
    else:
        df['pit_milliseconds'] = pd.NA

# 确保关键列存在
for c in ['raceId','driverId','my_pit_lap','position_in','opponent_driverId','opponent_type','gap_before','gap_after','gap_change']:
    if c not in df.columns:
        df[c] = pd.NA

# 强制数值类型
df['my_pit_lap'] = pd.to_numeric(df['my_pit_lap'], errors='coerce')
df['position_in'] = pd.to_numeric(df['position_in'], errors='coerce')
df['gap_before'] = pd.to_numeric(df['gap_before'], errors='coerce')
df['gap_after'] = pd.to_numeric(df['gap_after'], errors='coerce')
df['gap_change'] = pd.to_numeric(df['gap_change'], errors='coerce')

auto_label = pd.to_numeric(df['hard_success_label'], errors='coerce').fillna(0).astype(int)
df['label'] = auto_label

# 最终列顺序（便于建模）
out_cols = ['raceId','driverId','my_pit_lap','pit_milliseconds','position_in','opponent_driverId','opponent_type','gap_before','gap_after','gap_change','label']
final = df[out_cols].copy()

# 保存 CSV
final.to_csv(out_path, index=False)

# 打印摘要
total = len(final)
hard_count = int((final['label'] == 1).sum())
print(f"Built hard-success ML dataset: {out_path}")
print(f"Total samples: {total}; hard_success (label=1): {hard_count}")
print(final.head(5).to_string())
