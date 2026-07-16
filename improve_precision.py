import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, classification_report
import sys
sys.path.append('.')

from analysis import data, build_undercut_dataset

# 获取数据
dataset = build_undercut_dataset(data)

# 特征列表
features = ['gap_before', 'circuit_avg_pit_time', 'position_in', 'race_progress', 'team_avg_pit_time', 'driver_age', 'gain_est']

# 准备数据
X = dataset[features]
y = dataset['label_hard']

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("="*80)
print("提升 label_hard Precision 的改进方案测试")
print("="*80)

results = []

# ============================================================================
# 方案1: 基准模型 (当前配置)
# ============================================================================
print("\n方案1: 基准模型 (class_weight='balanced', threshold=0.5)")
lr_baseline = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr_baseline.fit(X_train_scaled, y_train)
y_pred_proba = lr_baseline.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['基准 (threshold=0.5)', acc, prec, rec, f1, auc])

# ============================================================================
# 方案2: 提高阈值 (0.6)
# ============================================================================
print("\n方案2: 提高阈值到 0.6")
y_pred = (y_pred_proba >= 0.6).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['阈值=0.6', acc, prec, rec, f1, auc])

# ============================================================================
# 方案3: 提高阈值 (0.7)
# ============================================================================
print("\n方案3: 提高阈值到 0.7")
y_pred = (y_pred_proba >= 0.7).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['阈值=0.7', acc, prec, rec, f1, auc])

# ============================================================================
# 方案4: 手动调整 class_weight
# ============================================================================
print("\n方案4: 手动调整 class_weight={0:1, 1:2}")
lr_weighted = LogisticRegression(max_iter=1000, random_state=42, class_weight={0:1, 1:2})
lr_weighted.fit(X_train_scaled, y_train)
y_pred_proba = lr_weighted.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['class_weight={0:1, 1:2}', acc, prec, rec, f1, auc])

# ============================================================================
# 方案5: 更强的 class_weight
# ============================================================================
print("\n方案5: 更强的 class_weight={0:1, 1:3}")
lr_weighted2 = LogisticRegression(max_iter=1000, random_state=42, class_weight={0:1, 1:3})
lr_weighted2.fit(X_train_scaled, y_train)
y_pred_proba = lr_weighted2.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['class_weight={0:1, 1:3}', acc, prec, rec, f1, auc])

# ============================================================================
# 方案6: Random Forest (已知 AUC=0.758 更好)
# ============================================================================
print("\n方案6: Random Forest (基准)")
rf_baseline = RandomForestClassifier(
    n_estimators=100, max_depth=10, min_samples_split=5, 
    min_samples_leaf=2, random_state=42, class_weight='balanced'
)
rf_baseline.fit(X_train, y_train)
y_pred_proba = rf_baseline.predict_proba(X_test)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['Random Forest (0.5)', acc, prec, rec, f1, auc])

# ============================================================================
# 方案7: Random Forest + 提高阈值
# ============================================================================
print("\n方案7: Random Forest + 阈值=0.6")
y_pred = (y_pred_proba >= 0.6).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['RF + 阈值=0.6', acc, prec, rec, f1, auc])

# ============================================================================
# 方案8: Random Forest + 更高阈值
# ============================================================================
print("\n方案8: Random Forest + 阈值=0.65")
y_pred = (y_pred_proba >= 0.65).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"   Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, AUC: {auc:.3f}")
results.append(['RF + 阈值=0.65', acc, prec, rec, f1, auc])

# ============================================================================
# 汇总结果
# ============================================================================
print("\n" + "="*80)
print("结果汇总")
print("="*80)

results_df = pd.DataFrame(results, columns=['方案', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])
print(results_df.to_string(index=False))

# 找出最佳 Precision
best_precision_idx = results_df['Precision'].idxmax()
print(f"\n🏆 最高 Precision 方案: {results_df.loc[best_precision_idx, '方案']}")
print(f"   Precision: {results_df.loc[best_precision_idx, 'Precision']:.3f}")
print(f"   Recall: {results_df.loc[best_precision_idx, 'Recall']:.3f}")
print(f"   F1: {results_df.loc[best_precision_idx, 'F1']:.3f}")

# 找出最佳平衡（F1）
best_f1_idx = results_df['F1'].idxmax()
print(f"\n⚖️  最佳平衡 (F1) 方案: {results_df.loc[best_f1_idx, '方案']}")
print(f"   Precision: {results_df.loc[best_f1_idx, 'Precision']:.3f}")
print(f"   Recall: {results_df.loc[best_f1_idx, 'Recall']:.3f}")
print(f"   F1: {results_df.loc[best_f1_idx, 'F1']:.3f}")

# 找出 Precision >= 0.60 且 F1 最高的
good_precision = results_df[results_df['Precision'] >= 0.60]
if len(good_precision) > 0:
    best_balanced_idx = good_precision['F1'].idxmax()
    print(f"\n💡 推荐方案 (Precision≥0.60 且 F1最高): {results_df.loc[best_balanced_idx, '方案']}")
    print(f"   Precision: {results_df.loc[best_balanced_idx, 'Precision']:.3f}")
    print(f"   Recall: {results_df.loc[best_balanced_idx, 'Recall']:.3f}")
    print(f"   F1: {results_df.loc[best_balanced_idx, 'F1']:.3f}")
    print(f"   AUC: {results_df.loc[best_balanced_idx, 'AUC']:.3f}")
