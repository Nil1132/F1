import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

PLOTS_DIR = Path(__file__).resolve().parent / 'plots'
PLOTS_DIR.mkdir(exist_ok=True)


def save_shap_plots(model_tag, shap_values, feature_df):
	"""Save SHAP summary plot and global importance bar plot for a model."""
	summary_path = PLOTS_DIR / f"{model_tag}_shap_summary.png"
	bar_path = PLOTS_DIR / f"{model_tag}_shap_bar.png"
	plt.figure()
	shap.summary_plot(shap_values, feature_df, show=False)
	plt.tight_layout()
	plt.savefig(summary_path, dpi=200)
	plt.close()
	plt.figure()
	shap.summary_plot(shap_values, feature_df, plot_type='bar', show=False)
	plt.tight_layout()
	plt.savefig(bar_path, dpi=200)
	plt.close()
	print(f"Saved SHAP summary plot to: {summary_path}")
	print(f"Saved SHAP bar plot to: {bar_path}")

# 导入 analysis.py 中的数据
import analysis


def temporal_split_by_race(race_ids, train_frac=0.70, val_frac=0.15):
	"""按 raceId 排序后按时间顺序切分。同一场比赛的样本绝不跨集合。"""
	uniq = np.sort(np.unique(race_ids))
	n = len(uniq)
	n_tr = int(n * train_frac)
	n_va = int(n * val_frac)

	tr_races = set(uniq[:n_tr])
	va_races = set(uniq[n_tr:n_tr + n_va])
	te_races = set(uniq[n_tr + n_va:])

	tr = np.array([r in tr_races for r in race_ids])
	va = np.array([r in va_races for r in race_ids])
	te = np.array([r in te_races for r in race_ids])

	print(f"  时序切分: train={tr.sum()}行/{len(tr_races)}场, val={va.sum()}行/{len(va_races)}场, test={te.sum()}行/{len(te_races)}场")
	return tr, va, te


# ============================================
# LEAKY_COLS blacklist: explicit, donot rely on memory
# ============================================
# Rule: only use info physically available at the moment of pit entry.
LEAKY_COLS = {
	# label itself & direct label sources
	"label_hard", "label_overall", "hard_success", "soft_success", "outcome_type",
	"gap_after", "gap_after_sec",
	"gap_change", "gap_change_sec",
	"my_cum_after", "opp_cum_after",
	"my_position_after", "opp_position_after", "my_ahead_after",

	# post-pit observations: unknowable at decision time
	"gain_ms", "gain_sec",

	# ID columns: grouping keys / high-cardinality noise
	"raceId", "driverId", "opponent_driverId", "circuit_name",
	"circuitId", "total_laps",
}

# 获取 undercut_dataset
dataset = analysis.data.get('undercut_dataset')
if dataset is None:
	print("Error: undercut_dataset not found. Please run analysis.py first.")
	exit(1)

print(f"Dataset shape: {dataset.shape}")
print(f"\nDataset columns: {dataset.columns.tolist()}")

# 为 label_overall 和 label_hard 使用不同的最优特征组合
# 注意：时间单位已统一为秒（_sec 后缀）
feature_cols_overall = ['gap_before_sec', 'circuit_avg_pit_sec', 'position_in', 'team_avg_pit_sec', 'driver_age', 'overtake_difficulty']
feature_cols_hard = ['gap_before_sec', 'circuit_avg_pit_sec', 'position_in', 'race_progress', 'team_avg_pit_sec', 'overtake_difficulty']

# 合并所有需要的特征列
all_feature_cols = list(set(feature_cols_overall + feature_cols_hard))

# 检查所有特征是否存在
missing_features = [col for col in all_feature_cols if col not in dataset.columns]
if missing_features:
	print(f"\nWarning: Missing features: {missing_features}")
	all_feature_cols = [col for col in all_feature_cols if col in dataset.columns]
	feature_cols_overall = [col for col in feature_cols_overall if col in dataset.columns]
	feature_cols_hard = [col for col in feature_cols_hard if col in dataset.columns]

# LEAKY_COLS check
leaky_in_features = [col for col in all_feature_cols if col in LEAKY_COLS]
if leaky_in_features:
	print(f"ERROR: Leaky columns found in feature list: {leaky_in_features}")
	feature_cols_overall = [col for col in feature_cols_overall if col not in LEAKY_COLS]
	feature_cols_hard = [col for col in feature_cols_hard if col not in LEAKY_COLS]
	all_feature_cols = [col for col in all_feature_cols if col not in LEAKY_COLS]
else:
	print("LEAKY_COLS check passed: no leaky columns in feature list")

# 准备数据
df = dataset[all_feature_cols + ['label_overall', 'label_hard']].copy()

# 显示数据概况
print(f"\nOriginal dataset shape: {df.shape}")
print(f"\nMissing values per column:")
print(df.isnull().sum())

print(f"\nFeatures for label_overall: {feature_cols_overall}")
print(f"Features for label_hard: {feature_cols_hard}")

# 删除包含缺失值的行
df_clean = df.dropna()
print(f"\nAfter removing missing values: {df_clean.shape}")

# 检查标签分布
print(f"\nLabel distribution:")
print(f"label_overall: {df_clean['label_overall'].value_counts().to_dict()}")
print(f"label_hard: {df_clean['label_hard'].value_counts().to_dict()}")

# 准备标签
y_overall = df_clean['label_overall']
y_hard = df_clean['label_hard']

# 提取 raceId 用于时序切分对比
race_ids_all = dataset.loc[df_clean.index, 'raceId'].values


# ============================================
# 模型 1: 预测 label_overall (Random Forest)
# ============================================
print("\n" + "="*80)
print("MODEL 1: Random Forest for label_overall (hard or soft success)")
print("="*80)

X_overall = df_clean[feature_cols_overall]

# 划分训练集和测试集
X_train, X_test, y_train_overall, y_test_overall = train_test_split(
	X_overall, y_overall, test_size=0.2, random_state=42, stratify=y_overall
)

print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train label distribution: {y_train_overall.value_counts().to_dict()}")
print(f"Test label distribution: {y_test_overall.value_counts().to_dict()}")
print(f"Features used: {feature_cols_overall}")

# 训练随机森林模型
rf_overall = RandomForestClassifier(
	n_estimators=100,
	max_depth=10,
	min_samples_split=5,
	min_samples_leaf=2,
	random_state=42,
	class_weight='balanced',
	n_jobs=-1
)
rf_overall.fit(X_train, y_train_overall)

# 预测
y_pred_overall = rf_overall.predict(X_test)
y_pred_proba_overall = rf_overall.predict_proba(X_test)[:, 1]

# 评估指标
accuracy_overall = accuracy_score(y_test_overall, y_pred_overall)
precision_overall = precision_score(y_test_overall, y_pred_overall)
f1_overall = f1_score(y_test_overall, y_pred_overall)
try:
	roc_auc_overall = roc_auc_score(y_test_overall, y_pred_proba_overall)
except Exception:
	roc_auc_overall = None

print(f"\n--- Performance Metrics (label_overall) ---")
print(f"Accuracy: {accuracy_overall:.4f}")
print(f"Precision: {precision_overall:.4f}")
print(f"F1 Score: {f1_overall:.4f}")
if roc_auc_overall is not None:
	print(f"ROC AUC: {roc_auc_overall:.4f}")

print(f"\n--- Classification Report (label_overall) ---")
print(classification_report(y_test_overall, y_pred_overall, target_names=['Failure', 'Success']))

print(f"\n--- Confusion Matrix (label_overall) ---")
cm_overall = confusion_matrix(y_test_overall, y_pred_overall)
print(f"                Predicted")
print(f"              Failure  Success")
print(f"Actual Failure  {cm_overall[0,0]:6d}  {cm_overall[0,1]:7d}")
print(f"       Success  {cm_overall[1,0]:6d}  {cm_overall[1,1]:7d}")

# 特征重要性
print(f"\n--- Feature Importance (label_overall) ---")
importance_df_overall = pd.DataFrame({
	'Feature': feature_cols_overall,
	'Importance': rf_overall.feature_importances_
}).sort_values('Importance', ascending=False)
print(importance_df_overall.to_string(index=False))

# SHAP 可解释性输出
print(f"\n--- SHAP (label_overall) ---")
X_test_overall_df = pd.DataFrame(X_test, columns=feature_cols_overall)
explainer_overall = shap.TreeExplainer(rf_overall)
shap_values_overall = explainer_overall.shap_values(X_test)
shap_overall_positive = shap_values_overall[1] if isinstance(shap_values_overall, list) else shap_values_overall
save_shap_plots("rf_label_overall", shap_overall_positive, X_test_overall_df)


# ============================================
# 模型 2: 预测 label_hard (Random Forest)
# ============================================
print("\n\n" + "="*80)
print("MODEL 2: Random Forest for label_hard (hard success only)")
print("="*80)

X_hard = df_clean[feature_cols_hard]

# 划分训练集和测试集
X_train, X_test, y_train_hard, y_test_hard = train_test_split(
	X_hard, y_hard, test_size=0.2, random_state=42, stratify=y_hard
)

print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train label distribution: {y_train_hard.value_counts().to_dict()}")
print(f"Test label distribution: {y_test_hard.value_counts().to_dict()}")
print(f"Features used: {feature_cols_hard}")

# 训练随机森林模型
rf_hard = RandomForestClassifier(
	n_estimators=100,
	max_depth=10,
	min_samples_split=5,
	min_samples_leaf=2,
	random_state=42,
	class_weight='balanced',
	n_jobs=-1
)
rf_hard.fit(X_train, y_train_hard)

# 预测
y_pred_hard = rf_hard.predict(X_test)
y_pred_proba_hard = rf_hard.predict_proba(X_test)[:, 1]

# 评估指标
accuracy_hard = accuracy_score(y_test_hard, y_pred_hard)
precision_hard = precision_score(y_test_hard, y_pred_hard)
f1_hard = f1_score(y_test_hard, y_pred_hard)
try:
	roc_auc_hard = roc_auc_score(y_test_hard, y_pred_proba_hard)
except Exception:
	roc_auc_hard = None

print(f"\n--- Performance Metrics (label_hard) ---")
print(f"Accuracy: {accuracy_hard:.4f}")
print(f"Precision: {precision_hard:.4f}")
print(f"F1 Score: {f1_hard:.4f}")
if roc_auc_hard is not None:
	print(f"ROC AUC: {roc_auc_hard:.4f}")

print(f"\n--- Classification Report (label_hard) ---")
print(classification_report(y_test_hard, y_pred_hard, target_names=['No Hard Success', 'Hard Success']))

print(f"\n--- Confusion Matrix (label_hard) ---")
cm_hard = confusion_matrix(y_test_hard, y_pred_hard)
print(f"                      Predicted")
print(f"              No Hard  Hard")
print(f"Actual No Hard  {cm_hard[0,0]:6d}  {cm_hard[0,1]:4d}")
print(f"       Hard     {cm_hard[1,0]:6d}  {cm_hard[1,1]:4d}")

# 特征重要性
print(f"\n--- Feature Importance (label_hard) ---")
importance_df_hard = pd.DataFrame({
	'Feature': feature_cols_hard,
	'Importance': rf_hard.feature_importances_
}).sort_values('Importance', ascending=False)
print(importance_df_hard.to_string(index=False))

# SHAP 可解释性输出
print(f"\n--- SHAP (label_hard) ---")
X_test_hard_df = pd.DataFrame(X_test, columns=feature_cols_hard)
explainer_hard = shap.TreeExplainer(rf_hard)
shap_values_hard = explainer_hard.shap_values(X_test)
shap_hard_positive = shap_values_hard[1] if isinstance(shap_values_hard, list) else shap_values_hard
save_shap_plots("rf_label_hard", shap_hard_positive, X_test_hard_df)


# ============================================
# 模型比较总结 (Random Forest vs Logistic Regression)
# ============================================
print("\n\n" + "="*80)
print("SUMMARY: Random Forest Model Performance")
print("="*80)

summary_df = pd.DataFrame({
	'Model': ['RF_label_overall', 'RF_label_hard'],
	'Accuracy': [accuracy_overall, accuracy_hard],
	'Precision': [precision_overall, precision_hard],
	'F1 Score': [f1_overall, f1_hard],
	'ROC AUC': [roc_auc_overall if roc_auc_overall else 0, roc_auc_hard if roc_auc_hard else 0]
})
print(summary_df.to_string(index=False))

# ============================================
# 时序切分 vs 随机切分 对比
# ============================================
print("\n\n" + "="*80)
print("SPLIT COMPARISON: Random vs Temporal (by raceId)")
print("="*80)

tr, va, te = temporal_split_by_race(race_ids_all)
temporal_results = {}
for label_name, feature_cols, y_full in [
	("label_overall", feature_cols_overall, y_overall),
	("label_hard", feature_cols_hard, y_hard),
]:
	X_full = df_clean[feature_cols]
	X_tr, y_tr = X_full[tr].values, y_full[tr].values
	X_va, y_va = X_full[va].values, y_full[va].values
	X_te, y_te = X_full[te].values, y_full[te].values

	clf = RandomForestClassifier(
		n_estimators=100, max_depth=10, min_samples_split=5, min_samples_leaf=2,
		random_state=42, class_weight="balanced", n_jobs=-1,
	)
	clf.fit(X_tr, y_tr)
	p_te = clf.predict_proba(X_te)[:, 1]
	pred_te = clf.predict(X_te)

	acc_t = accuracy_score(y_te, pred_te)
	f1_t = f1_score(y_te, pred_te, zero_division=0)
	try:
		auc_t = roc_auc_score(y_te, p_te)
	except Exception:
		auc_t = float("nan")

	temporal_results[label_name] = (acc_t, f1_t, auc_t)
	print(f"\n[TEMPORAL] {label_name}: Acc={acc_t:.4f}, F1={f1_t:.4f}, AUC={auc_t:.4f}")
	print(f"  Train races={len(set(race_ids_all[tr]))}, Val races={len(set(race_ids_all[va]))}, Test races={len(set(race_ids_all[te]))}")

# Print comparison table
print("\n--- Split Method Comparison ---")
print(f"{'Label':<16} {'Metric':<10} {'Random(Old)':<14} {'Temporal(New)':<14} {'Delta':<10}")
print("-" * 64)
for label_name, acc_old, f1_old, auc_old in [
	("label_overall", accuracy_overall, f1_overall,
	 roc_auc_overall if roc_auc_overall else float("nan")),
	("label_hard", accuracy_hard, f1_hard,
	 roc_auc_hard if roc_auc_hard else float("nan")),
]:
	acc_new, f1_new, auc_new = temporal_results[label_name]
	print(f"{label_name:<16} {'Accuracy':<10} {acc_old:<14.4f} {acc_new:<14.4f} {acc_new-acc_old:<+10.4f}")
	print(f"{label_name:<16} {'F1':<10} {f1_old:<14.4f} {f1_new:<14.4f} {f1_new-f1_old:<+10.4f}")
	print(f"{label_name:<16} {'AUC':<10} {auc_old:<14.4f} {auc_new:<14.4f} {auc_new-auc_old:<+10.4f}")

print("\nNOTE: 时序切分下测试集来自未来的比赛，指标下降是预期行为——原随机切分存在比赛级别的数据泄露。")

print("\n" + "="*80)
print("Analysis complete!")
print("="*80)
