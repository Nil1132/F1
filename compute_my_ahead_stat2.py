import runpy
import pandas as pd

g = runpy.run_path(r'd:\\py files\\F1\\analysis.py')
data = g.get('data', {})
df = data.get('first_pit_undercut_after2')
if df is None:
    print("No 'first_pit_undercut_after2' found in data dict")
else:
    # 寻找可能的对手位置列
    candidates = ['opp_position_after','position_y','position_x','position_lap','position_in']
    opp_col = None
    for c in candidates:
        if c in df.columns:
            opp_col = c
            break
    if opp_col is None:
        print('No suitable opponent position column found. Columns available:', list(df.columns))
    else:
        opp = pd.to_numeric(df[opp_col], errors='coerce')
        # my position column
        my_col = 'my_position_after' if 'my_position_after' in df.columns else None
        if my_col is None:
            print("No 'my_position_after' column found")
        else:
            my = pd.to_numeric(df[my_col], errors='coerce')
            mask = my.lt(opp).fillna(False)
            cnt = int(mask.sum())
            total = len(df)
            pct = (cnt/total*100) if total>0 else 0.0
            print(f"Using opponent column '{opp_col}' -> Cases where my_position_after < {opp_col}: {cnt} / {total} ({pct:.1f}%)")
