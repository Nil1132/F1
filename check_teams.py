# -*- coding: utf-8 -*-
import analysis
import pandas as pd

df = analysis.data['undercut_dataset']
constructors = analysis.data['constructors']

team_stats = df[['teamId', 'team_avg_pit_time']].drop_duplicates().sort_values('team_avg_pit_time')

print('2024年各车队平均pit stop时间 (从快到慢):\n')

for _, row in team_stats.iterrows():
    tid = int(row['teamId'])
    avg_time = row['team_avg_pit_time']
    team = constructors[constructors['constructorId'] == tid]
    if not team.empty:
        name_col = 'constructor_name' if 'constructor_name' in team.columns else 'name'
        team_name = team.iloc[0][name_col]
        print(f'{team_name:20s} (ID={tid:3d}): {avg_time:7.1f} ms = {avg_time/1000:.2f}秒')

print(f'\n共 {len(team_stats)} 支车队')
print(f'最快: {team_stats.iloc[0]["team_avg_pit_time"]/1000:.2f}秒')
print(f'最慢: {team_stats.iloc[-1]["team_avg_pit_time"]/1000:.2f}秒')
