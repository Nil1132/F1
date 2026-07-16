import runpy
import pandas as pd

g = runpy.run_path(r'd:\\py files\\F1\\analysis.py')
data = g.get('data', {})
df = data.get('gap_dataset')
if df is None:
    print("gap_dataset not found")
else:
    print('gap_dataset shape:', df.shape)
    print('columns:', list(df.columns))
    for col in ['label','label_overall','label_hard']:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int).sum()
            print(f"{col} sum = {s}")
        else:
            print(f"{col} missing")
