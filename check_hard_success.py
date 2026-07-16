import runpy
import pandas as pd

g = runpy.run_path(r'd:\\py files\\F1\\analysis.py')
data = g.get('data', {})
df = data.get('first_pit_outcome')
if df is None:
    print("No 'first_pit_outcome' found")
else:
    if 'hard_success' in df.columns:
        hard = pd.to_numeric(df['hard_success'], errors='coerce').fillna(0).astype(int).sum()
        total = len(df)
        print(f"hard_success count = {hard} / {total}")
    else:
        print("'hard_success' column missing")
