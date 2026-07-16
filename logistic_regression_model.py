import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, classification_report, confusion_matrix, roc_curve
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


def find_best_thresholds(y_true, y_proba):
	"""根据 F1 最大化和 Youden J (TPR - FPR) 选择最优阈值。"""
	# F1 最大化：在 0.01-0.99 扫描 99 个阈值
	thresholds_f1 = np.linspace(0.01, 0.99, 99)
	best_f1 = -1.0
	best_f1_thr = 0.5
	for thr in thresholds_f1:
		pred = (y_proba >= thr).astype(int)
		f1 = f1_score(y_true, pred)
		if f1 > best_f1:
			best_f1 = f1
			best_f1_thr = thr

	# Youden J（ROC）：使用 roc_curve 提供的阈值
	fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
	youden = tpr - fpr
	max_idx = np.argmax(youden)
	youden_thr = roc_thresholds[max_idx]
	youden_j = youden[max_idx]

	return {
		'best_f1_thr': float(best_f1_thr),
		'best_f1': float(best_f1),
		'youden_thr': float(youden_thr),
		'youden_j': float(youden_j)
	}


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


# 导入 analysis.py 中的数据
import analysis

# ============================================
# 泄露黑名单 —— 显式声明，不依赖人工记忆
# ============================================
# 规则：只允许使用「我进站那一刻」物理上已经存在的信息。
LEAKY_COLS = {
	# 标签本身 & 标签的直接来源
	"label_hard", "label_overall", "hard_success", "soft_success", "outcome_type",
	"gap_after", "gap_after_sec",          # label_hard 就是 gap_after < 0
	"gap_change", "gap_change_sec",        # label_overall 就是 gap_change < 0
	"my_cum_after", "opp_cum_after",
	"my_position_after", "opp_position_after", "my_ahead_after",

	# post-pit 观测量：进站决策时不可能知道
	# gain_ms 用了 pit_lap+2/+3/+4 的圈速 -> 决策时不存在，且与结算窗口重叠
	"gain_ms", "gain_sec",

	# ID 类：不是特征，是分组键 / 高基数噪声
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

# 为 label_overall 和 label_hard 使用相同的最优特征组合
# 注意：时间单位已统一为秒（_sec 后缀）
# 所有特征由 StandardScaler 统一归一化处理（均值=0，标准差=1）
feature_cols_overall = ['gap_before_sec', 'circuit_avg_pit_sec', 'position_in', 'race_progress', 'team_avg_pit_sec', 'driver_age', 'gain_est_sec', 'overtake_difficulty']
feature_cols_hard = ['gap_before_sec', 'circuit_avg_pit_sec', 'position_in', 'race_progress', 'team_avg_pit_sec', 'driver_age', 'gain_est_sec', 'overtake_difficulty']

# 合并所有需要的特征列
all_feature_cols = list(set(feature_cols_overall + feature_cols_hard))

# 检查所有特征是否存在
missing_features = [col for col in all_feature_cols if col not in dataset.columns]
if missing_features:
	print(f"\nWarning: Missing features: {missing_features}")
	all_feature_cols = [col for col in all_feature_cols if col in dataset.columns]
	feature_cols_overall = [col for col in feature_cols_overall if col in dataset.columns]
	feature_cols_hard = [col for col in feature_cols_hard if col in dataset.columns]

# 泄露黑名单检查：确保没有泄露列混入特征集
leaky_in_features = [col for col in all_feature_cols if col in LEAKY_COLS]
if leaky_in_features:
	print(f"ERROR: Leaky columns found in feature list: {leaky_in_features}")
	feature_cols_overall = [col for col in feature_cols_overall if col not in LEAKY_COLS]
	feature_cols_hard = [col for col in feature_cols_hard if col not in LEAKY_COLS]
	all_feature_cols = [col for col in all_feature_cols if col not in LEAKY_COLS]
else:
	print("LEAKY_COLS check passed: no leaky columns in feature list")

print(f"\nFeatures for label_overall: {feature_cols_overall}")
print(f"Features for label_hard: {feature_cols_hard}")

# 准备数据
df = dataset[all_feature_cols + ['label_overall', 'label_hard']].copy()

# 显示数据概况
print(f"\nOriginal dataset shape: {df.shape}")
print(f"\nMissing values per column:")
print(df.isnull().sum())

# 处理 circuit_name（分类变量）- 使用 Label Encoding
if 'circuit_name' in df.columns:
	le = LabelEncoder()
	df['circuit_name_encoded'] = le.fit_transform(df['circuit_name'].fillna('Unknown'))
	# 保存编码器以便后续使用
	circuit_name_encoder = le
	print(f"\nCircuit names encoded: {len(le.classes_)} unique circuits")
	# 移除原始 circuit_name 列
	df = df.drop(columns=['circuit_name'])
	# 更新特征列表
	feature_cols_overall = [col if col != 'circuit_name' else 'circuit_name_encoded' for col in feature_cols_overall]
	feature_cols_hard = [col if col != 'circuit_name' else 'circuit_name_encoded' for col in feature_cols_hard]
else:
	feature_cols_overall = [col for col in feature_cols_overall if col != 'circuit_name']
	feature_cols_hard = [col for col in feature_cols_hard if col != 'circuit_name']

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
# 模型 1: 预测 label_overall
# ============================================
print("\n" + "="*80)
print("MODEL 1: Predicting label_overall (hard or soft success)")
print("="*80)
print(f"Features used: {feature_cols_overall}")

# 准备 label_overall 的特征矩阵
X_overall = df_clean[feature_cols_overall]

# 划分训练集和测试集
X_train, X_test, y_train_overall, y_test_overall = train_test_split(
	X_overall, y_overall, test_size=0.2, random_state=42, stratify=y_overall
)

print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train label distribution: {y_train_overall.value_counts().to_dict()}")
print(f"Test label distribution: {y_test_overall.value_counts().to_dict()}")

# 特征标准化（Z-Score归一化）
# 将所有特征转换为均值=0，标准差=1
scaler_overall = StandardScaler()
X_train_scaled = scaler_overall.fit_transform(X_train)
X_test_scaled = scaler_overall.transform(X_test)

# 验证归一化效果
print(f"\n--- Normalization Verification (label_overall) ---")
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols_overall)
print(f"Training set after normalization:")
print(f"  Means: {X_train_scaled_df.mean().to_dict()}")
print(f"  Stds:  {X_train_scaled_df.std().to_dict()}")

# 训练逻辑回归模型
lr_overall = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr_overall.fit(X_train_scaled, y_train_overall)

# 预测
y_pred_overall = lr_overall.predict(X_test_scaled)
y_pred_proba_overall = lr_overall.predict_proba(X_test_scaled)[:, 1]

# 评估指标
accuracy_overall = accuracy_score(y_test_overall, y_pred_overall)
precision_overall = precision_score(y_test_overall, y_pred_overall)
f1_overall = f1_score(y_test_overall, y_pred_overall)
recall_overall = recall_score(y_test_overall, y_pred_overall)
try:
	roc_auc_overall = roc_auc_score(y_test_overall, y_pred_proba_overall)
except Exception:
	roc_auc_overall = None

# 阈值优化（F1 最大化与 Youden J）
thr_overall = find_best_thresholds(y_test_overall, y_pred_proba_overall)
y_pred_overall_f1 = (y_pred_proba_overall >= thr_overall['best_f1_thr']).astype(int)
y_pred_overall_j = (y_pred_proba_overall >= thr_overall['youden_thr']).astype(int)

# 使用优化后阈值重新计算指标
accuracy_overall_f1 = accuracy_score(y_test_overall, y_pred_overall_f1)
accuracy_overall_j = accuracy_score(y_test_overall, y_pred_overall_j)

f1_overall_opt = f1_score(y_test_overall, y_pred_overall_f1)
precision_overall_opt = precision_score(y_test_overall, y_pred_overall_f1)
recall_overall_opt = recall_score(y_test_overall, y_pred_overall_f1)

f1_overall_j = f1_score(y_test_overall, y_pred_overall_j)
precision_overall_j = precision_score(y_test_overall, y_pred_overall_j)
recall_overall_j = recall_score(y_test_overall, y_pred_overall_j)

print(f"\n--- Performance Metrics (label_overall) ---")
print(f"Accuracy: {accuracy_overall:.4f}")
print(f"Precision: {precision_overall:.4f}")
print(f"F1 Score: {f1_overall:.4f}")
if roc_auc_overall is not None:
	print(f"ROC AUC: {roc_auc_overall:.4f}")

print(f"\n--- Optimal Thresholds (label_overall) ---")
print(f"Best F1 threshold: {thr_overall['best_f1_thr']:.3f}, F1={f1_overall_opt:.4f}, Precision={precision_overall_opt:.4f}, Recall={recall_overall_opt:.4f}")
print(f"Best Youden J threshold: {thr_overall['youden_thr']:.3f}, J={thr_overall['youden_j']:.4f}, F1={f1_overall_j:.4f}, Precision={precision_overall_j:.4f}, Recall={recall_overall_j:.4f}")

print(f"\n--- Classification Report (label_overall) ---")
print(classification_report(y_test_overall, y_pred_overall, target_names=['Failure', 'Success']))

print(f"\n--- Confusion Matrix (label_overall) ---")
cm_overall = confusion_matrix(y_test_overall, y_pred_overall)
print(f"                Predicted")
print(f"              Failure  Success")
print(f"Actual Failure  {cm_overall[0,0]:6d}  {cm_overall[0,1]:7d}")
print(f"       Success  {cm_overall[1,0]:6d}  {cm_overall[1,1]:7d}")

# 特征重要性（系数）
print(f"\n--- Feature Coefficients (label_overall) ---")
coef_df_overall = pd.DataFrame({
	'Feature': feature_cols_overall,
	'Coefficient': lr_overall.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False)
print(coef_df_overall.to_string(index=False))

# SHAP 可解释性输出
print(f"\n--- SHAP (label_overall) ---")
explainer_overall = shap.Explainer(lr_overall, X_train_scaled, feature_names=feature_cols_overall)
shap_values_overall = explainer_overall(X_test_scaled)
X_test_overall_df = pd.DataFrame(X_test_scaled, columns=feature_cols_overall)
save_shap_plots("lr_label_overall", shap_values_overall.values, X_test_overall_df)


# ============================================
# 模型 2: 预测 label_hard
# ============================================
print("\n\n" + "="*80)
print("MODEL 2: Predicting label_hard (hard success only)")
print("="*80)
print(f"Features used: {feature_cols_hard}")

# 准备 label_hard 的特征矩阵
X_hard = df_clean[feature_cols_hard]

# 划分训练集和测试集
X_train, X_test, y_train_hard, y_test_hard = train_test_split(
	X_hard, y_hard, test_size=0.2, random_state=42, stratify=y_hard
)

print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train label distribution: {y_train_hard.value_counts().to_dict()}")
print(f"Test label distribution: {y_test_hard.value_counts().to_dict()}")

# 特征标准化（Z-Score归一化）
# 将所有特征转换为均值=0，标准差=1
scaler_hard = StandardScaler()
X_train_scaled = scaler_hard.fit_transform(X_train)
X_test_scaled = scaler_hard.transform(X_test)

# 验证归一化效果
print(f"\n--- Normalization Verification (label_hard) ---")
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols_hard)
print(f"Training set after normalization:")
print(f"  Means: {X_train_scaled_df.mean().to_dict()}")
print(f"  Stds:  {X_train_scaled_df.std().to_dict()}")

# 训练逻辑回归模型
lr_hard = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr_hard.fit(X_train_scaled, y_train_hard)

# 预测
y_pred_hard = lr_hard.predict(X_test_scaled)
y_pred_proba_hard = lr_hard.predict_proba(X_test_scaled)[:, 1]

# 评估指标
accuracy_hard = accuracy_score(y_test_hard, y_pred_hard)
precision_hard = precision_score(y_test_hard, y_pred_hard)
f1_hard = f1_score(y_test_hard, y_pred_hard)
recall_hard = recall_score(y_test_hard, y_pred_hard)
try:
	roc_auc_hard = roc_auc_score(y_test_hard, y_pred_proba_hard)
except Exception:
	roc_auc_hard = None

# 阈值优化（F1 最大化与 Youden J）
thr_hard = find_best_thresholds(y_test_hard, y_pred_proba_hard)
y_pred_hard_f1 = (y_pred_proba_hard >= thr_hard['best_f1_thr']).astype(int)
y_pred_hard_j = (y_pred_proba_hard >= thr_hard['youden_thr']).astype(int)

# 使用优化后阈值重新计算指标
accuracy_hard_f1 = accuracy_score(y_test_hard, y_pred_hard_f1)
accuracy_hard_j = accuracy_score(y_test_hard, y_pred_hard_j)

f1_hard_opt = f1_score(y_test_hard, y_pred_hard_f1)
precision_hard_opt = precision_score(y_test_hard, y_pred_hard_f1)
recall_hard_opt = recall_score(y_test_hard, y_pred_hard_f1)

f1_hard_j = f1_score(y_test_hard, y_pred_hard_j)
precision_hard_j = precision_score(y_test_hard, y_pred_hard_j)
recall_hard_j = recall_score(y_test_hard, y_pred_hard_j)

print(f"\n--- Performance Metrics (label_hard) ---")
print(f"Accuracy: {accuracy_hard:.4f}")
print(f"Precision: {precision_hard:.4f}")
print(f"F1 Score: {f1_hard:.4f}")
if roc_auc_hard is not None:
	print(f"ROC AUC: {roc_auc_hard:.4f}")

print(f"\n--- Optimal Thresholds (label_hard) ---")
print(f"Best F1 threshold: {thr_hard['best_f1_thr']:.3f}, F1={f1_hard_opt:.4f}, Precision={precision_hard_opt:.4f}, Recall={recall_hard_opt:.4f}")
print(f"Best Youden J threshold: {thr_hard['youden_thr']:.3f}, J={thr_hard['youden_j']:.4f}, F1={f1_hard_j:.4f}, Precision={precision_hard_j:.4f}, Recall={recall_hard_j:.4f}")

print(f"\n--- Classification Report (label_hard) ---")
print(classification_report(y_test_hard, y_pred_hard, target_names=['No Hard Success', 'Hard Success']))

print(f"\n--- Confusion Matrix (label_hard) ---")
cm_hard = confusion_matrix(y_test_hard, y_pred_hard)
print(f"                      Predicted")
print(f"              No Hard  Hard")
print(f"Actual No Hard  {cm_hard[0,0]:6d}  {cm_hard[0,1]:4d}")
print(f"       Hard     {cm_hard[1,0]:6d}  {cm_hard[1,1]:4d}")

# 特征重要性（系数）
print(f"\n--- Feature Coefficients (label_hard) ---")
coef_df_hard = pd.DataFrame({
	'Feature': feature_cols_hard,
	'Coefficient': lr_hard.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False)
print(coef_df_hard.to_string(index=False))

# SHAP 可解释性输出
print(f"\n--- SHAP (label_hard) ---")
explainer_hard = shap.Explainer(lr_hard, X_train_scaled, feature_names=feature_cols_hard)
shap_values_hard = explainer_hard(X_test_scaled)
X_test_hard_df = pd.DataFrame(X_test_scaled, columns=feature_cols_hard)
save_shap_plots("lr_label_hard", shap_values_hard.values, X_test_hard_df)


# ============================================
# 模型比较总结
# ============================================
print("\n\n" + "="*80)
print("SUMMARY: Model Comparison")
print("="*80)

summary_df = pd.DataFrame({
	'Model': ['label_overall', 'label_overall', 'label_overall', 'label_hard', 'label_hard', 'label_hard'],
	'Threshold': ['Default (0.5)', f"Best F1 ({thr_overall['best_f1_thr']:.3f})", f"Best J ({thr_overall['youden_thr']:.3f})",
				  'Default (0.5)', f"Best F1 ({thr_hard['best_f1_thr']:.3f})", f"Best J ({thr_hard['youden_thr']:.3f})"],
	'Accuracy': [accuracy_overall, accuracy_overall_f1, accuracy_overall_j, accuracy_hard, accuracy_hard_f1, accuracy_hard_j],
	'Precision': [precision_overall, precision_overall_opt, precision_overall_j, precision_hard, precision_hard_opt, precision_hard_j],
	'Recall': [recall_overall, recall_overall_opt, recall_overall_j, recall_hard, recall_hard_opt, recall_hard_j],
	'F1 Score': [f1_overall, f1_overall_opt, f1_overall_j, f1_hard, f1_hard_opt, f1_hard_j],
	'ROC AUC': [roc_auc_overall if roc_auc_overall else 0, roc_auc_overall if roc_auc_overall else 0, roc_auc_overall if roc_auc_overall else 0,
				roc_auc_hard if roc_auc_hard else 0, roc_auc_hard if roc_auc_hard else 0, roc_auc_hard if roc_auc_hard else 0]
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

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    p_te = clf.predict_proba(X_te_s)[:, 1]
    pred_te = clf.predict(X_te_s)

    acc_t = accuracy_score(y_te, pred_te)
    f1_t = f1_score(y_te, pred_te, zero_division=0)
    try:
        auc_t = roc_auc_score(y_te, p_te)
    except Exception:
        auc_t = float("nan")

    temporal_results[label_name] = (acc_t, f1_t, auc_t)
    print(f"\n[TEMPORAL] {label_name}: Acc={acc_t:.4f}, F1={f1_t:.4f}, AUC={auc_t:.4f}")
    print(f"  Train races={len(set(race_ids_all[tr]))}, Val races={len(set(race_ids_all[va]))}, Test races={len(set(race_ids_all[te]))}")

# Print comparison table using variables from the random-split runs above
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
