"""
对比不同特征组合的模型性能

根据对话历史：
1. 最初版本（修改前）：使用了哪些特征？需要查看
2. 当前版本：['gap_before', 'position_in', 'race_progress', 'team_avg_pit_time', 'net_advantage']
"""

# 测试不同的特征组合
import analysis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_auc_score
import pandas as pd

dataset = analysis.data.get('undercut_dataset')

# 定义不同的特征组合方案
feature_sets = {
    '1. 最初推荐（相关性最强）': ['gap_before', 'circuit_avg_pit_time', 'race_progress', 'position_in', 'team_avg_pit_time'],
    '2. 当前版本（+net_advantage）': ['gap_before', 'position_in', 'race_progress', 'team_avg_pit_time', 'net_advantage'],
    '3. 仅核心特征': ['gap_before', 'position_in', 'race_progress'],
    '4. 添加driver_age': ['gap_before', 'position_in', 'race_progress', 'driver_age'],
    '5. 完整版本': ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age'],
}

print("=" * 100)
print("不同特征组合的性能对比")
print("=" * 100)

results = []

for name, feature_cols in feature_sets.items():
    # 检查特征是否存在
    available_features = [f for f in feature_cols if f in dataset.columns]
    if len(available_features) != len(feature_cols):
        missing = set(feature_cols) - set(available_features)
        print(f"\n{name}: 跳过（缺失特征: {missing}）")
        continue
    
    # 准备数据
    df = dataset[available_features + ['label_overall', 'label_hard']].dropna()
    X = df[available_features]
    y_overall = df['label_overall']
    y_hard = df['label_hard']
    
    # 训练 label_overall 模型
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_overall, test_size=0.2, random_state=42, stratify=y_overall
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    y_pred_proba = lr.predict_proba(X_test_scaled)[:, 1]
    
    acc_overall = accuracy_score(y_test, y_pred)
    prec_overall = precision_score(y_test, y_pred)
    f1_overall = f1_score(y_test, y_pred)
    auc_overall = roc_auc_score(y_test, y_pred_proba)
    
    # 训练 label_hard 模型
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_hard, test_size=0.2, random_state=42, stratify=y_hard
    )
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    y_pred_proba = lr.predict_proba(X_test_scaled)[:, 1]
    
    acc_hard = accuracy_score(y_test, y_pred)
    prec_hard = precision_score(y_test, y_pred)
    f1_hard = f1_score(y_test, y_pred)
    auc_hard = roc_auc_score(y_test, y_pred_proba)
    
    results.append({
        'Feature Set': name,
        'Features': ', '.join(available_features),
        'Overall_Acc': acc_overall,
        'Overall_AUC': auc_overall,
        'Overall_F1': f1_overall,
        'Hard_Acc': acc_hard,
        'Hard_Prec': prec_hard,
        'Hard_AUC': auc_hard,
        'Hard_F1': f1_hard,
    })

# 显示结果
results_df = pd.DataFrame(results)
print("\n" + "=" * 100)
print("性能对比表")
print("=" * 100)
for idx, row in results_df.iterrows():
    print(f"\n{row['Feature Set']}")
    print(f"  特征数: {len(row['Features'].split(', '))}")
    print(f"  label_overall: Acc={row['Overall_Acc']:.3f}, AUC={row['Overall_AUC']:.3f}, F1={row['Overall_F1']:.3f}")
    print(f"  label_hard:    Acc={row['Hard_Acc']:.3f}, AUC={row['Hard_AUC']:.3f}, Prec={row['Hard_Prec']:.3f}, F1={row['Hard_F1']:.3f}")

# 找出最佳配置
print("\n" + "=" * 100)
print("最佳配置")
print("=" * 100)
best_overall_auc = results_df.loc[results_df['Overall_AUC'].idxmax()]
best_hard_auc = results_df.loc[results_df['Hard_AUC'].idxmax()]
best_hard_f1 = results_df.loc[results_df['Hard_F1'].idxmax()]

print(f"\nlabel_overall 最佳 AUC: {best_overall_auc['Feature Set']}")
print(f"  AUC={best_overall_auc['Overall_AUC']:.4f}")

print(f"\nlabel_hard 最佳 AUC: {best_hard_auc['Feature Set']}")
print(f"  AUC={best_hard_auc['Hard_AUC']:.4f}, Prec={best_hard_auc['Hard_Prec']:.4f}, F1={best_hard_auc['Hard_F1']:.4f}")

print(f"\nlabel_hard 最佳 F1: {best_hard_f1['Feature Set']}")
print(f"  F1={best_hard_f1['Hard_F1']:.4f}, AUC={best_hard_f1['Hard_AUC']:.4f}")
