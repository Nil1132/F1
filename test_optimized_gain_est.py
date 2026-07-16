import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score
import sys
sys.path.append('.')

from analysis import data, build_undercut_dataset

# 获取数据
dataset = build_undercut_dataset(data)
print(f"\nDataset shape: {dataset.shape}")
print(f"\ngain_est stats:")
print(f"  Mean: {dataset['gain_est'].mean():.2f} ms")
print(f"  Std: {dataset['gain_est'].std():.2f} ms")
print(f"  Min: {dataset['gain_est'].min():.2f} ms")
print(f"  Max: {dataset['gain_est'].max():.2f} ms")

print(f"\nnet_advantage stats:")
print(f"  Mean: {dataset['net_advantage'].mean():.2f} ms")
print(f"  Std: {dataset['net_advantage'].std():.2f} ms")
print(f"  Correlation with label_overall: {dataset['net_advantage'].corr(dataset['label_overall']):.4f}")
print(f"  Correlation with label_hard: {dataset['net_advantage'].corr(dataset['label_hard']):.4f}")

# 测试不同的特征组合
test_configs = [
    {
        'name': '基准配置 (无 gain_est)',
        'features': ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age']
    },
    {
        'name': '添加 gain_est',
        'features': ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age', 'gain_est']
    },
    {
        'name': '添加 net_advantage',
        'features': ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age', 'net_advantage']
    },
    {
        'name': '用 net_advantage 替换 gap_before',
        'features': ['net_advantage', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age']
    },
    {
        'name': '添加 gain_est + net_advantage',
        'features': ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age', 'gain_est', 'net_advantage']
    }
]

results = []

for config in test_configs:
    print(f"\n{'='*80}")
    print(f"测试配置: {config['name']}")
    print(f"特征: {config['features']}")
    print('='*80)
    
    # 准备数据
    feature_cols = config['features']
    data_cols = feature_cols + ['label_overall', 'label_hard']
    df_clean = dataset[data_cols].dropna()
    
    # 对 label_overall 测试
    X = df_clean[feature_cols]
    y_overall = df_clean['label_overall']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_overall, test_size=0.2, random_state=42, stratify=y_overall
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr_overall = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr_overall.fit(X_train_scaled, y_train)
    
    y_pred_overall = lr_overall.predict(X_test_scaled)
    y_pred_proba_overall = lr_overall.predict_proba(X_test_scaled)[:, 1]
    
    acc_overall = accuracy_score(y_test, y_pred_overall)
    prec_overall = precision_score(y_test, y_pred_overall)
    f1_overall = f1_score(y_test, y_pred_overall)
    auc_overall = roc_auc_score(y_test, y_pred_proba_overall)
    
    # 对 label_hard 测试
    y_hard = df_clean['label_hard']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_hard, test_size=0.2, random_state=42, stratify=y_hard
    )
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr_hard = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr_hard.fit(X_train_scaled, y_train)
    
    y_pred_hard = lr_hard.predict(X_test_scaled)
    y_pred_proba_hard = lr_hard.predict_proba(X_test_scaled)[:, 1]
    
    acc_hard = accuracy_score(y_test, y_pred_hard)
    prec_hard = precision_score(y_test, y_pred_hard)
    f1_hard = f1_score(y_test, y_pred_hard)
    auc_hard = roc_auc_score(y_test, y_pred_proba_hard)
    
    print(f"\nlabel_overall: Acc={acc_overall:.3f}, Prec={prec_overall:.3f}, F1={f1_overall:.3f}, AUC={auc_overall:.3f}")
    print(f"label_hard:    Acc={acc_hard:.3f}, Prec={prec_hard:.3f}, F1={f1_hard:.3f}, AUC={auc_hard:.3f}")
    
    results.append({
        'Configuration': config['name'],
        'Overall_Acc': acc_overall,
        'Overall_Prec': prec_overall,
        'Overall_F1': f1_overall,
        'Overall_AUC': auc_overall,
        'Hard_Acc': acc_hard,
        'Hard_Prec': prec_hard,
        'Hard_F1': f1_hard,
        'Hard_AUC': auc_hard
    })

# 汇总结果
print(f"\n{'='*80}")
print("结果汇总")
print('='*80)
results_df = pd.DataFrame(results)
print("\nlabel_overall 性能:")
print(results_df[['Configuration', 'Overall_Acc', 'Overall_Prec', 'Overall_F1', 'Overall_AUC']].to_string(index=False))
print("\nlabel_hard 性能:")
print(results_df[['Configuration', 'Hard_Acc', 'Hard_Prec', 'Hard_F1', 'Hard_AUC']].to_string(index=False))

# 找出最佳配置
best_overall_auc = results_df.loc[results_df['Overall_AUC'].idxmax()]
best_hard_auc = results_df.loc[results_df['Hard_AUC'].idxmax()]

print(f"\n最佳 label_overall 配置: {best_overall_auc['Configuration']}")
print(f"  AUC={best_overall_auc['Overall_AUC']:.3f}, F1={best_overall_auc['Overall_F1']:.3f}")

print(f"\n最佳 label_hard 配置: {best_hard_auc['Configuration']}")
print(f"  AUC={best_hard_auc['Hard_AUC']:.3f}, F1={best_hard_auc['Hard_F1']:.3f}")
