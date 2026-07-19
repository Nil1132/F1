"""W3: 模型对比 (LR/RF/XGB/MLP) + 数据边界对比 + 消融 + SC 诊断 + SHAP。

评估协议: 训练 2022-2023, 测试 2024;调参/阈值全部走比赛级时序 CV。
主指标 ROC-AUC, 辅助 F1 (OOF 搜索最优阈值 + 0.5 基线)。
"""
import sys, json, random
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from f1u.modeling import (BASE_FEATURES, WEATHER_DUMMIES, EB_A, EB_B,
                          add_weather_dummies, add_eb_a, temporal_folds,
                          lr_pipeline, cv_auc, tune_k, best_threshold_f1,
                          evaluate)

SEED = 42
np.random.seed(SEED); random.seed(SEED)
RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
PLOTS = Path("plots"); PLOTS.mkdir(exist_ok=True)

FEATS_A = BASE_FEATURES + WEATHER_DUMMIES + EB_A
FEATS_B = BASE_FEATURES + WEATHER_DUMMIES + EB_B


def rf_pipeline(**kw):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      random_state=SEED, n_jobs=-1, **kw)),
    ])


def tune_lr(train, label, folds):
    best, best_auc = None, -1
    for C in [0.001, 0.01, 0.1, 1, 10]:
        auc = cv_auc(lambda: lr_pipeline(C), train, FEATS_A, label, folds)
        if auc > best_auc:
            best_auc, best = auc, C
    return best, best_auc


def tune_rf(train, label, folds, feats):
    best, best_auc = None, -1
    for depth in [3, 5, 7, None]:
        for mf in ["sqrt", "log2", 0.5]:
            for leaf in [5, 10]:
                auc = cv_auc(lambda: rf_pipeline(max_depth=depth, max_features=mf,
                                                 min_samples_leaf=leaf),
                             train, feats, label, folds)
                if auc > best_auc:
                    best_auc, best = auc, dict(max_depth=depth, max_features=mf,
                                               min_samples_leaf=leaf)
    return best, best_auc


def tune_xgb(train, label, folds, spw):
    """两阶段: 先树结构, 后正则+降 lr。早停用每折验证块。"""
    def cv(params):
        aucs = []
        for tr, va in folds:
            m = XGBClassifier(n_estimators=500, early_stopping_rounds=20,
                              scale_pos_weight=spw, random_state=SEED,
                              eval_metric="auc", **params)
            m.fit(train.loc[tr, FEATS_B], train.loc[tr, label],
                  eval_set=[(train.loc[va, FEATS_B], train.loc[va, label])],
                  verbose=False)
            p = m.predict_proba(train.loc[va, FEATS_B])[:, 1]
            aucs.append(roc_auc_score(train.loc[va, label], p))
        return float(np.mean(aucs))

    best1, best_auc = None, -1
    for d in [3, 4, 5, 6]:
        for mcw in [1, 3, 5]:
            auc = cv(dict(learning_rate=0.1, max_depth=d, min_child_weight=mcw))
            if auc > best_auc:
                best_auc, best1 = auc, dict(max_depth=d, min_child_weight=mcw)
    best2, best_auc2 = None, -1
    for a in [0, 0.1, 1, 10]:
        for l in [0, 0.1, 1, 10]:
            auc = cv(dict(learning_rate=0.05, reg_alpha=a, reg_lambda=l, **best1))
            if auc > best_auc2:
                best_auc2, best2 = auc, dict(reg_alpha=a, reg_lambda=l)
    params = dict(learning_rate=0.05, **best1, **best2)
    return params, best_auc2


def fit_xgb(train, label, params, spw):
    """最终拟合: 用训练集最后 15% 比赛作早停验证。"""
    races = (train[["raceId", "year", "round"]].drop_duplicates()
             .sort_values(["year", "round"])["raceId"].tolist())
    cut = races[: int(0.85 * len(races))]
    tr = train.index[train["raceId"].isin(cut)].to_numpy()
    va = train.index[~train["raceId"].isin(cut)].to_numpy()
    m = XGBClassifier(n_estimators=500, early_stopping_rounds=20,
                      scale_pos_weight=spw, random_state=SEED,
                      eval_metric="auc", **params)
    m.fit(train.loc[tr, FEATS_B], train.loc[tr, label],
          eval_set=[(train.loc[va, FEATS_B], train.loc[va, label])], verbose=False)
    return m


# ---------------- MLP (PyTorch) ----------------
def train_mlp(train, test, label):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)

    races = (train[["raceId", "year", "round"]].drop_duplicates()
             .sort_values(["year", "round"])["raceId"].tolist())
    val_races = races[-3:]
    va_mask = train["raceId"].isin(val_races)
    tr_df, va_df = train[~va_mask], train[va_mask]

    imp = SimpleImputer(strategy="median").fit(tr_df[FEATS_A])
    sc = StandardScaler().fit(imp.transform(tr_df[FEATS_A]))
    def prep(d):
        return torch.tensor(sc.transform(imp.transform(d[FEATS_A])),
                            dtype=torch.float32)
    Xtr, Xva, Xte = prep(tr_df), prep(va_df), prep(test)
    ytr = torch.tensor(tr_df[label].to_numpy(), dtype=torch.float32)
    yva = torch.tensor(va_df[label].to_numpy(), dtype=torch.float32)

    d = Xtr.shape[1]
    model = nn.Sequential(
        nn.Linear(d, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(32, 1),
    )
    pos_w = torch.tensor([(ytr == 0).sum() / (ytr == 1).sum()])
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5)

    smooth = 0.05
    best_auc, best_state, patience, wait = -1, None, 20, 0
    n = len(Xtr)
    for epoch in range(300):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            if len(idx) < 2:
                continue  # BatchNorm 需要 >1 样本
            opt.zero_grad()
            out = model(Xtr[idx]).squeeze(1)
            tgt = ytr[idx] * (1 - smooth) + 0.5 * smooth
            loss = crit(out, tgt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xva).squeeze(1)).numpy()
        auc = roc_auc_score(yva.numpy(), pva) if len(np.unique(yva)) > 1 else 0.5
        sched.step(1 - auc)
        if auc > best_auc:
            best_auc, wait = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(Xte).squeeze(1)).numpy()
        p_va = torch.sigmoid(model(Xva).squeeze(1)).numpy()
    thr = best_threshold_f1(yva.numpy(), p_va)
    return p_te, thr, best_auc


def oof_threshold(factory, train, feats, label, folds):
    ys, ps = [], []
    for tr, va in folds:
        m = factory()
        m.fit(train.loc[tr, feats], train.loc[tr, label])
        ps.append(m.predict_proba(train.loc[va, feats])[:, 1])
        ys.append(train.loc[va, label].to_numpy())
    return best_threshold_f1(np.concatenate(ys), np.concatenate(ps))


def main():
    df = pd.read_csv("data/undercut_dataset_v2.csv")
    df = add_weather_dummies(df)
    report = {"labels": {}}

    train = df[df["year"].isin([2022, 2023])].reset_index(drop=True)
    test = df[df["year"] == 2024].reset_index(drop=True)
    train_merged = df[df["year"] != 2024].reset_index(drop=True)
    print(f"train 2022-23: {len(train)}, test 2024: {len(test)}, "
          f"merged 2018-23: {len(train_merged)}")

    for label in ["label_hard", "label_overall"]:
        print(f"\n{'='*60}\n主实验 label = {label}\n{'='*60}")
        res = {}

        # ---- tune_k (方式A 收缩强度) ----
        (kp, kt, kg), k_auc = tune_k(train, label)
        print(f"tune_k: k_pit={kp}, k_team={kt}, k_gain={kg} (CV AUC {k_auc:.3f})")
        res["k"] = dict(k_pit=kp, k_team=kt, k_gain=kg, cv_auc=k_auc)

        tr_a = add_eb_a(train, kp, kt, kg)
        te_a = add_eb_a(test, kp, kt, kg)
        folds = temporal_folds(tr_a)

        y_te = test[label].to_numpy()
        preds = {}

        # ---- LR ----
        C, lr_cv = tune_lr(tr_a, label, folds)
        lr = lr_pipeline(C).fit(tr_a[FEATS_A], tr_a[label])
        thr = oof_threshold(lambda: lr_pipeline(C), tr_a, FEATS_A, label, folds)
        p = lr.predict_proba(te_a[FEATS_A])[:, 1]
        res["LR"] = evaluate(y_te, p, thr) | dict(C=C, cv_auc=lr_cv)
        preds["LR"] = p

        # VIF 诊断
        from numpy.linalg import lstsq
        X = SimpleImputer(strategy="median").fit_transform(tr_a[FEATS_A])
        X = StandardScaler().fit_transform(X)
        vifs = {}
        for i, f in enumerate(FEATS_A):
            others = np.delete(X, i, axis=1)
            coef, _, _, _ = lstsq(others, X[:, i], rcond=None)
            r2 = 1 - ((X[:, i] - others @ coef) ** 2).sum() / (X[:, i] ** 2).sum()
            vifs[f] = round(1 / max(1 - r2, 1e-9), 1)
        res["vif"] = vifs

        # ---- RF (主力, 方式B) ----
        rf_params, rf_cv = tune_rf(train, label, temporal_folds(train), FEATS_B)
        rf = rf_pipeline(**rf_params).fit(train[FEATS_B], train[label])
        thr = oof_threshold(lambda: rf_pipeline(**rf_params), train, FEATS_B,
                            label, temporal_folds(train))
        p = rf.predict_proba(test[FEATS_B])[:, 1]
        res["RF"] = evaluate(y_te, p, thr) | dict(params=str(rf_params), cv_auc=rf_cv)
        preds["RF"] = p

        # ---- XGB (方式B) ----
        spw = float((train[label] == 0).sum() / (train[label] == 1).sum())
        xgb_params, xgb_cv = tune_xgb(train, label, temporal_folds(train), spw)
        xgb = fit_xgb(train, label, xgb_params, spw)
        # OOF 阈值
        ys, pp = [], []
        for tr_i, va_i in temporal_folds(train):
            m = XGBClassifier(n_estimators=500, early_stopping_rounds=20,
                              scale_pos_weight=spw, random_state=SEED,
                              eval_metric="auc", **xgb_params)
            m.fit(train.loc[tr_i, FEATS_B], train.loc[tr_i, label],
                  eval_set=[(train.loc[va_i, FEATS_B], train.loc[va_i, label])],
                  verbose=False)
            pp.append(m.predict_proba(train.loc[va_i, FEATS_B])[:, 1])
            ys.append(train.loc[va_i, label].to_numpy())
        thr = best_threshold_f1(np.concatenate(ys), np.concatenate(pp))
        p = xgb.predict_proba(test[FEATS_B])[:, 1]
        res["XGB"] = evaluate(y_te, p, thr) | dict(params=str(xgb_params), cv_auc=xgb_cv)
        preds["XGB"] = p

        # ---- MLP (方式A) ----
        p, thr, mlp_val_auc = train_mlp(tr_a, te_a, label)
        res["MLP"] = evaluate(y_te, p, thr) | dict(val_auc=mlp_val_auc)
        preds["MLP"] = p

        for m in ["LR", "RF", "XGB", "MLP"]:
            r = res[m]
            print(f"{m:4s} test AUC={r['auc']:.3f}  F1*={r['f1_best']:.3f} "
                  f"(thr={r['thr']:.2f})  F1@.5={r['f1_at_05']:.3f}  CM={r['cm']}")

        # ---- PR 曲线 ----
        plt.figure(figsize=(6, 5))
        for m, p in preds.items():
            prec, rec, _ = precision_recall_curve(y_te, p)
            plt.plot(rec, prec, label=f"{m} (AUC={res[m]['auc']:.3f})")
        plt.axhline(y_te.mean(), ls="--", c="gray", label=f"base rate {y_te.mean():.2f}")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"PR curves on 2024 test ({label})")
        plt.legend(); plt.tight_layout()
        plt.savefig(PLOTS / f"v2_pr_curves_{label}.png", dpi=120); plt.close()

        # ---- 数据边界对比 (era 检验后续): merged 2018-23 + era flag ----
        fb_m = FEATS_B + ["is_ground_effect"]
        rfm_params, _ = tune_rf(train_merged, label, temporal_folds(train_merged), fb_m)
        rfm = rf_pipeline(**rfm_params).fit(train_merged[fb_m], train_merged[label])
        auc_m = roc_auc_score(y_te, rfm.predict_proba(test[fb_m])[:, 1])
        tr_am = add_eb_a(train_merged, kp, kt, kg)
        fa_m = FEATS_A + ["is_ground_effect"]
        lrm = lr_pipeline(C).fit(tr_am[fa_m], tr_am[label])
        auc_lm = roc_auc_score(y_te, lrm.predict_proba(add_eb_a(test, kp, kt, kg)[fa_m])[:, 1])
        res["boundary"] = {"RF_2022_23": res["RF"]["auc"], "RF_merged": auc_m,
                           "LR_2022_23": res["LR"]["auc"], "LR_merged": auc_lm}
        print(f"数据边界: RF 2022-23={res['RF']['auc']:.3f} vs merged={auc_m:.3f}; "
              f"LR {res['LR']['auc']:.3f} vs {auc_lm:.3f}")

        # ---- 消融 ----
        abl = {}
        # ① 加回 total_cost / net_advantage (共线组合)
        for d_ in (tr_a, te_a):
            d_["total_cost"] = d_["gap_before_sec"] + d_["circuit_pit_est"]
            d_["net_advantage"] = d_["gain_est"] - d_["total_cost"]
        fa_plus = FEATS_A + ["total_cost", "net_advantage"]
        abl["LR_plus_collinear"] = roc_auc_score(
            y_te, lr_pipeline(C).fit(tr_a[fa_plus], tr_a[label])
            .predict_proba(te_a[fa_plus])[:, 1])
        fb_plus = FEATS_B + ["total_cost", "net_advantage"]
        trb = train.copy(); teb = test.copy()
        trb["total_cost"] = tr_a["total_cost"]; trb["net_advantage"] = tr_a["net_advantage"]
        teb["total_cost"] = te_a["total_cost"]; teb["net_advantage"] = te_a["net_advantage"]
        abl["RF_plus_collinear"] = roc_auc_score(
            y_te, rf_pipeline(**rf_params).fit(trb[fb_plus], trb[label])
            .predict_proba(teb[fb_plus])[:, 1])
        # ② EB 特征换常数 (训练中位数) → 信息增量
        tr_c, te_c = tr_a.copy(), te_a.copy()
        for f in EB_A:
            const = tr_c[f].median()
            tr_c[f] = const; te_c[f] = const
        abl["LR_eb_const"] = roc_auc_score(
            y_te, lr_pipeline(C).fit(tr_c[FEATS_A], tr_c[label])
            .predict_proba(te_c[FEATS_A])[:, 1])
        tr_cb, te_cb = train.copy(), test.copy()
        for f in EB_B:
            const = tr_cb[f].median()
            tr_cb[f] = const; te_cb[f] = const
        abl["RF_eb_const"] = roc_auc_score(
            y_te, rf_pipeline(**rf_params).fit(tr_cb[FEATS_B], tr_cb[label])
            .predict_proba(te_cb[FEATS_B])[:, 1])
        # ③ RF: 方式B vs 方式A
        abl["RF_methodA"] = roc_auc_score(
            y_te, rf_pipeline(**rf_params).fit(tr_a[FEATS_A], tr_a[label])
            .predict_proba(te_a[FEATS_A])[:, 1])
        # ⑤ phy_diff 去留
        fa_nophy = [f for f in FEATS_A if f != "phy_diff"]
        fb_nophy = [f for f in FEATS_B if f != "phy_diff"]
        abl["LR_no_phy"] = roc_auc_score(
            y_te, lr_pipeline(C).fit(tr_a[fa_nophy], tr_a[label])
            .predict_proba(te_a[fa_nophy])[:, 1])
        abl["RF_no_phy"] = roc_auc_score(
            y_te, rf_pipeline(**rf_params).fit(train[fb_nophy], train[label])
            .predict_proba(test[fb_nophy])[:, 1])
        res["ablation"] = {k: round(v, 3) for k, v in abl.items()}
        print("消融:", res["ablation"])

        # ---- SC 分组诊断 (sc_in_window 是事后信息, 仅诊断) ----
        p_rf = preds["RF"]
        diag = {}
        for v, tag in [(0, "no_sc"), (1, "sc")]:
            m = test["sc_in_window"] == v
            if m.sum() > 10 and test.loc[m, label].nunique() > 1:
                diag[tag] = dict(n=int(m.sum()),
                                 auc=round(roc_auc_score(test.loc[m, label], p_rf[m.to_numpy()]), 3))
        res["sc_diagnostic"] = diag
        print("SC 诊断 (RF):", diag)

        # ---- permutation importance + SHAP (最优 RF) ----
        if label == "label_hard":
            pi = permutation_importance(rf, test[FEATS_B], y_te, n_repeats=20,
                                        random_state=SEED, scoring="roc_auc")
            order = np.argsort(pi.importances_mean)[::-1]
            res["perm_importance"] = {FEATS_B[i]: round(float(pi.importances_mean[i]), 4)
                                      for i in order[:10]}
            import shap
            Ximp = pd.DataFrame(rf.named_steps["imp"].transform(train[FEATS_B]),
                                columns=FEATS_B)
            Xte_imp = pd.DataFrame(rf.named_steps["imp"].transform(test[FEATS_B]),
                                   columns=FEATS_B)
            ex = shap.TreeExplainer(rf.named_steps["rf"])
            sv = ex.shap_values(Xte_imp)
            sv1 = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
            shap.summary_plot(sv1, Xte_imp, show=False, max_display=15)
            plt.tight_layout(); plt.savefig(PLOTS / "v2_rf_shap_summary.png", dpi=120)
            plt.close()
            shap.summary_plot(sv1, Xte_imp, plot_type="bar", show=False, max_display=15)
            plt.tight_layout(); plt.savefig(PLOTS / "v2_rf_shap_bar.png", dpi=120)
            plt.close()
            print("SHAP 图已存 plots/v2_rf_shap_*.png")

        report["labels"][label] = res

    with open(RESULTS / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print("\n结果已存 results/model_comparison.json")


if __name__ == "__main__":
    main()
