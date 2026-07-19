"""W3 建模工具: 特征集定义、时序 CV、tune_k、指标。"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, f1_score, confusion_matrix,
                             precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1u.eb import eb_blend_cols

BASE_FEATURES = [
    "position_in", "gap_before_sec", "my_pit_lap", "race_progress",
    "race_quartile", "n_prior_pits", "driver_age",
    "is_street_circuit", "phy_diff",
]
WEATHER_DUMMIES = ["weather_light_rain", "weather_heavy_rain"]
# 方式A: EB 收缩后的独立成分 (不含 my/opp_pit_est 与 pit_time_diff 的线性组合)
EB_A = ["circuit_pit_est", "my_team_off_est", "opp_team_off_est",
        "gain_est", "overtake_difficulty"]
# 方式B: prior/sample/n 三元组, 模型自学混合
EB_B = ["circuit_pit_prior", "circuit_pit_sample", "circuit_pit_n",
        "my_team_off_prior", "my_team_off_sample", "my_team_off_n",
        "opp_team_off_prior", "opp_team_off_sample", "opp_team_off_n",
        "gain_prior", "gain_sample", "gain_n", "overtake_difficulty"]


def add_weather_dummies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["weather_light_rain"] = (df["race_weather"] == "light_rain").astype(int)
    df["weather_heavy_rain"] = (df["race_weather"] == "heavy_rain").astype(int)
    return df


def add_eb_a(df: pd.DataFrame, k_pit: float, k_team: float, k_gain: float) -> pd.DataFrame:
    df = df.copy()
    df["circuit_pit_est"] = eb_blend_cols(df, "circuit_pit", k_pit)
    df["my_team_off_est"] = eb_blend_cols(df, "my_team_off", k_team)
    df["opp_team_off_est"] = eb_blend_cols(df, "opp_team_off", k_team)
    df["gain_est"] = eb_blend_cols(df, "gain", k_gain)
    # 派生列 (供消融/展示, 不进 A 特征集): my/opp_pit_est, pit_time_diff
    df["my_pit_est"] = df["circuit_pit_est"] + df["my_team_off_est"].fillna(0)
    df["opp_pit_est"] = df["circuit_pit_est"] + df["opp_team_off_est"].fillna(0)
    df["pit_time_diff"] = df["my_pit_est"] - df["opp_pit_est"]
    return df


def temporal_folds(df: pd.DataFrame, n_folds: int = 4):
    """按 (year, round) 排序的比赛级扩展窗口切分, 返回 (train_idx, val_idx) 列表。"""
    races = (df[["raceId", "year", "round"]].drop_duplicates()
             .sort_values(["year", "round"])["raceId"].tolist())
    n = len(races)
    folds = []
    # 前 50% 起步, 之后均分为 n_folds 个验证块
    starts = np.linspace(0.5, 1.0, n_folds + 1)
    for i in range(n_folds):
        tr_races = races[: int(starts[i] * n)]
        va_races = races[int(starts[i] * n): int(starts[i + 1] * n)]
        tr = df.index[df["raceId"].isin(tr_races)].to_numpy()
        va = df.index[df["raceId"].isin(va_races)].to_numpy()
        if len(va) and len(tr):
            folds.append((tr, va))
    return folds


def lr_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=C, penalty="l2", max_iter=2000,
                                  class_weight="balanced")),
    ])


def cv_auc(model_factory, df, feats, label, folds) -> float:
    aucs = []
    for tr, va in folds:
        m = model_factory()
        m.fit(df.loc[tr, feats], df.loc[tr, label])
        p = m.predict_proba(df.loc[va, feats])[:, 1]
        if df.loc[va, label].nunique() > 1:
            aucs.append(roc_auc_score(df.loc[va, label], p))
    return float(np.mean(aucs)) if aucs else np.nan


def tune_k(train: pd.DataFrame, label: str,
           grid_pit=(4, 8, 12), grid_team=(5, 10, 15), grid_gain=(1, 3, 5, 8)):
    """LR + 时序 CV 网格搜索 EB 收缩强度 k。"""
    folds = temporal_folds(train)
    best, best_auc = None, -1
    for kp in grid_pit:
        for kt in grid_team:
            for kg in grid_gain:
                d = add_eb_a(train, kp, kt, kg)
                feats = BASE_FEATURES + WEATHER_DUMMIES + EB_A
                auc = cv_auc(lambda: lr_pipeline(1.0), d, feats, label, folds)
                if auc > best_auc:
                    best_auc, best = auc, (kp, kt, kg)
    return best, best_auc


def best_threshold_f1(y_true, y_prob):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def evaluate(y_true, y_prob, thr: float) -> dict:
    y_hat = (y_prob >= thr).astype(int)
    y_05 = (y_prob >= 0.5).astype(int)
    return dict(
        auc=roc_auc_score(y_true, y_prob),
        f1_best=f1_score(y_true, y_hat), thr=thr,
        f1_at_05=f1_score(y_true, y_05),
        cm=confusion_matrix(y_true, y_hat).tolist(),
    )
