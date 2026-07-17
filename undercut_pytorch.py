"""
undercut_pytorch.py
===================
F1 Undercut 成功预测 —— PyTorch 版本

设计要点（面试时可以逐条讲）：
  1. 显式泄露黑名单：标签衍生列、post-pit 观测量一律剔除
  2. 按 raceId 分组 / 按时间切分，绝不随机切行
  3. StandardScaler 只在训练集上 fit
  4. pos_weight 处理类别不平衡
  5. 早停看验证集 AUC，不看 loss
  6. 决策阈值在验证集上调，不用默认 0.5
  7. 与 LogisticRegression / RandomForest 基线对比

用法:
    python undercut_pytorch.py --csv undercut_dataset.csv --label label_hard
"""

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, classification_report,
    average_precision_score,
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 1. 泄露黑名单 —— 这是整个脚本最重要的部分
# ============================================================
# 规则：只允许使用「我进站那一刻」物理上已经存在的信息。
LEAKY_COLS = {
    # --- 标签本身 & 标签的直接来源 ---
    "label_hard", "label_overall", "hard_success", "soft_success", "outcome_type",
    "gap_after", "gap_after_sec",          # label_hard 就是 gap_after < 0
    "gap_change", "gap_change_sec",        # label_overall 就是 gap_change < 0
    "my_cum_after", "opp_cum_after",
    "my_position_after", "opp_position_after", "my_ahead_after",

    # --- post-pit 观测量：进站决策时不可能知道 ---
    # gain_ms 用了 pit_lap+2/+3/+4 的圈速 -> 决策时不存在，且与结算窗口重叠
    "gain_ms", "gain_sec",

    # --- ID 类：不是特征，是分组键 / 高基数噪声 ---
    "raceId", "driverId", "opponent_driverId", "circuit_name",

    # --- circuitId：2024 赛季每条赛道只出现一次，它和 raceId 一一对应，
    #     等于分组键本身。时序切分下测试集的 circuitId 训练时从未见过，
    #     当连续特征用是纯噪声。赛道信息应该通过「往年算好的赛道先验」
    #     (overtake_difficulty / circuit_avg_pit_sec / 赛道轮胎代理) 进入模型。
    "circuitId",
    # total_laps 同理：它由赛道唯一决定，是 circuitId 的另一种编码
    "total_laps",
}

# 低基数类别特征 -> one-hot（teamId 每场都出现，可以安全编码）
CATEGORICAL_COLS = ["teamId", "race_quartile", "gain_est_source"]

# 需要保留但只作为分组键、不进特征矩阵的列
GROUP_COL = "raceId"


def load_features(csv_path: str, label_col: str):
    df = pd.read_csv(csv_path)
    print(f"载入 {csv_path}: shape={df.shape}")

    if label_col not in df.columns:
        raise KeyError(f"标签列 {label_col} 不存在。可用列: {list(df.columns)}")

    y = pd.to_numeric(df[label_col], errors="coerce")
    groups = df[GROUP_COL].values if GROUP_COL in df.columns else np.arange(len(df))

    drop = LEAKY_COLS | {label_col}
    feat_cols = [c for c in df.columns if c not in drop]

    # --- 类别特征 one-hot ---
    cat_present = [c for c in CATEGORICAL_COLS if c in feat_cols]
    num_cols = [c for c in feat_cols if c not in cat_present]

    X = df[num_cols].apply(pd.to_numeric, errors="coerce")

    # 关键修复：to_numeric(errors='coerce') 会把字符串列整列变成 NaN 的 float 列，
    # 这种列能通过 select_dtypes(number) 但 median() 也是 NaN，fillna 填不掉，
    # 最终导致 StandardScaler 和 roc_auc_score 报 "Input contains NaN"。
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan:
        print(f"丢弃非数值列（to_numeric 后整列 NaN）: {all_nan}")
        X = X.drop(columns=all_nan)

    # 常数列对模型无用，且会让 StandardScaler 除以 0
    const = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    if const:
        print(f"丢弃常数列: {const}")
        X = X.drop(columns=const)

    if cat_present:
        # 统一转为字符串再 one-hot（兼容 Int64 编码的 teamId 和纯字符串的 race_quartile 等）
        cat_df = df[cat_present].copy()
        for c in cat_present:
            cat_df[c] = cat_df[c].astype(str)
        dummies = pd.get_dummies(cat_df, prefix=cat_present, dummy_na=False, dtype=float)
        X = pd.concat([X, dummies], axis=1)
        print(f"one-hot 编码: {cat_present} -> {dummies.shape[1]} 列")

    # 丢掉标签缺失的行
    ok = y.notna().values
    X, y, groups = X[ok], y[ok].values, np.asarray(groups)[ok]

    print(f"使用特征 ({X.shape[1]} 个): {list(X.columns)}")
    print(f"标签 {label_col} 分布: {pd.Series(y).value_counts().to_dict()}  "
          f"正例率={y.mean():.3f}")
    print(f"剔除的泄露/分组列: {sorted(drop & set(df.columns))}")
    # 注意：此处**不填补缺失值**，填补要在切分后用训练集的中位数做
    return X, y.astype(np.float32), groups, list(X.columns)


# ============================================================
# 2. 按比赛时序切分（模拟真实部署：用过去的比赛预测未来的比赛）
# ============================================================
def temporal_split(groups, train_frac=0.70, val_frac=0.15):
    """按 raceId 排序后切分。同一场比赛的样本绝不跨集合。"""
    uniq = np.sort(np.unique(groups))
    n = len(uniq)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)

    tr_races = set(uniq[:n_tr])
    va_races = set(uniq[n_tr:n_tr + n_va])
    te_races = set(uniq[n_tr + n_va:])

    tr = np.array([g in tr_races for g in groups])
    va = np.array([g in va_races for g in groups])
    te = np.array([g in te_races for g in groups])

    print(f"\n时序切分: train={tr.sum()}行/{len(tr_races)}场, "
          f"val={va.sum()}行/{len(va_races)}场, "
          f"test={te.sum()}行/{len(te_races)}场")
    return tr, va, te


# ============================================================
# 3. 模型
# ============================================================
class UndercutMLP(nn.Module):
    """
    500 行数据 -> 最多 2 个隐藏层。
    hidden=() 时退化成逻辑回归，可用来做消融对比。
    """

    def __init__(self, in_dim: int, hidden=(64, 32), p_drop=0.3):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [
                nn.Linear(d, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(p_drop),
            ]
            d = h
        layers.append(nn.Linear(d, 1))   # 输出 logit，不加 Sigmoid
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)   # (B,)


# ============================================================
# 4. 训练
# ============================================================
def train_mlp(Xtr, ytr, Xva, yva, in_dim, hidden=(64, 32),
              epochs=300, lr=1e-3, wd=1e-4, bs=32, patience=30):

    model = UndercutMLP(in_dim, hidden).to(DEVICE)

    # 类别不平衡：pos_weight = 负例数 / 正例数
    n_pos, n_neg = ytr.sum(), len(ytr) - ytr.sum()
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=DEVICE)
    print(f"pos_weight = {pos_weight.item():.3f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10
    )

    tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=len(tr_ds) > bs)

    Xva_t = torch.from_numpy(Xva).to(DEVICE)

    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        # ---- train ----
        model.train()
        tot = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tot += loss.item() * len(xb)

        # ---- validate（早停看 AUC，不看 loss）----
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(Xva_t)).cpu().numpy()
        auc = roc_auc_score(yva, p_va) if len(np.unique(yva)) > 1 else 0.5
        scheduler.step(auc)

        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"早停于 epoch {ep} (best val AUC={best_auc:.4f})")
                break

        if ep % 20 == 0:
            print(f"  ep {ep:3d} | train loss {tot/len(tr_ds):.4f} | val AUC {auc:.4f}")

    model.load_state_dict(best_state)
    print(f"最佳 val AUC = {best_auc:.4f}")
    return model


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(X).to(DEVICE))).cpu().numpy()


def best_threshold(y_true, p, grid=np.linspace(0.05, 0.95, 91)):
    """在验证集上挑 F1 最优阈值 —— 不要默认用 0.5。"""
    f1s = [f1_score(y_true, (p >= t).astype(int), zero_division=0) for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])


def report(name, y_true, p, thr):
    pred = (p >= thr).astype(int)
    auc = roc_auc_score(y_true, p) if len(np.unique(y_true)) > 1 else float("nan")
    ap = average_precision_score(y_true, p) if len(np.unique(y_true)) > 1 else float("nan")
    print(f"\n--- {name} (thr={thr:.2f}) ---")
    print(f"ROC-AUC = {auc:.4f} | PR-AUC = {ap:.4f} | F1 = {f1_score(y_true, pred, zero_division=0):.4f}")
    print("混淆矩阵 [[TN FP],[FN TP]]:")
    print(confusion_matrix(y_true, pred))
    print(classification_report(y_true, pred, digits=3, zero_division=0))
    return auc


# ============================================================
# 5. 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/undercut_dataset.csv")
    ap.add_argument("--label", default="label_hard",
                    choices=["label_hard", "label_overall"])
    ap.add_argument("--hidden", default="64,32",
                    help="隐藏层宽度，逗号分隔；留空 '' 表示逻辑回归")
    args = ap.parse_args()

    hidden = tuple(int(h) for h in args.hidden.split(",") if h.strip())

    Xdf, y, groups, names = load_features(args.csv, args.label)
    tr, va, te = temporal_split(groups)

    # 缺失值填补：中位数只从训练集算 —— 和 scaler 一样，这是常见泄露点
    med = Xdf[tr].median()
    med = med.fillna(0.0)                      # 兜底：训练集整列缺失时填 0
    Xdf = Xdf.fillna(med)
    X = Xdf.values.astype(np.float32)
    assert not np.isnan(X).any(), "填补后仍有 NaN"

    # StandardScaler 只在训练集 fit
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va]), scaler.transform(X[te])
    Xtr, Xva, Xte = Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32)
    ytr, yva, yte = y[tr], y[va], y[te]

    # ---------- PyTorch MLP ----------
    print(f"\n{'='*60}\nPyTorch MLP  hidden={hidden}\n{'='*60}")
    model = train_mlp(Xtr, ytr, Xva, yva, in_dim=Xtr.shape[1], hidden=hidden)

    p_va = predict_proba(model, Xva)
    thr, f1_va = best_threshold(yva, p_va)
    print(f"验证集最优阈值 = {thr:.2f} (val F1={f1_va:.3f})")

    p_te = predict_proba(model, Xte)
    report("MLP / Test", yte, p_te, thr)

    # ---------- 基线对比 ----------
    print(f"\n{'='*60}\n基线模型\n{'='*60}")

    lr_clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr_clf.fit(Xtr, ytr)
    p = lr_clf.predict_proba(Xte)[:, 1]
    t, _ = best_threshold(yva, lr_clf.predict_proba(Xva)[:, 1])
    report("LogisticRegression / Test", yte, p, t)

    rf = RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
    )
    rf.fit(Xtr, ytr)
    p = rf.predict_proba(Xte)[:, 1]
    t, _ = best_threshold(yva, rf.predict_proba(Xva)[:, 1])
    report("RandomForest / Test", yte, p, t)

    print("\nRF 特征重要性 Top 10:")
    for n, v in sorted(zip(names, rf.feature_importances_),
                       key=lambda x: -x[1])[:10]:
        print(f"  {n:32s} {v:.4f}")

    print("\n" + "=" * 60)
    print("提示：若 MLP 打不赢 RF，这是 500 行表格数据上的正常结果，"
          "不是 bug —— 说明瓶颈在特征而非模型容量。")


if __name__ == "__main__":
    main()
