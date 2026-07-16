import runpy
import pandas as pd

g = runpy.run_path(r'd:\\py files\\F1\\analysis.py')
data = g.get('data', {})
df = data.get('first_pit_undercut_after2')
if df is None:
    print("No 'first_pit_undercut_after2' found")
else:
    print('Columns:', list(df.columns))
    print('\nFirst 5 rows:')
    print(df.head(5).to_string())
