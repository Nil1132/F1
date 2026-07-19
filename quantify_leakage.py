"""量化数据泄露: 在同一数据集/协议下, 加回旧管线式泄露特征, 对比 AUC 虚高幅度。

旧管线泄露源 (v1):
  - pit_seconds: 本次进站实际耗时 (决策时未发生)
  - gain_own_sec: 自己的出站后圈速收益 (决策时未发生)
  - circuit/team_pit_full: 全时段 (含测试年) 聚合的平均 pit 时间
  - num_dnfs: 全场退赛数 (赛后统计量)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from f1u.common import load_data
from f1u.modeling import (BASE_FEATURES, WEATHER_DUMMIES, EB_B,
                          add_weather_dummies, temporal_folds)
from run_models import rf_pipeline, tune_rf

FEATS_B = BASE_FEATURES + WEATHER_DUMMIES + EB_B


def main():
    df = pd.read_csv("data/undercut_dataset_v2.csv")
    df = add_weather_dummies(df)
    data = load_data()

    # 自己的 gain (出站后收益, 事后信息)
    lt = data["lap_times"]
    lt_ix = {k: g.set_index("lap")["milliseconds"] for k, g in
             lt[lt["raceId"].isin(df["raceId"].unique())].groupby(["raceId", "driverId"])}
    def own_gain(r):
        s = lt_ix.get((r.raceId, r.driverId))
        if s is None: return np.nan
        P = r.my_pit_lap
        b = s.reindex([P-3, P-2, P-1]).dropna(); a = s.reindex([P+2, P+3, P+4]).dropna()
        return (b.median() - a.median()) / 1000 if len(b) and len(a) else np.nan
    df["gain_own_sec"] = [own_gain(r) for r in df.itertuples()]

    # 全时段聚合 (含测试年 → 泄露)
    df["circuit_pit_full"] = df.groupby("circuitId")["pit_seconds"].transform("mean")
    df["team_pit_full"] = df.groupby("teamId")["pit_seconds"].transform("mean")

    # 全场退赛数 (赛后统计)
    res = data["results"]
    status = data["status"]
    fin = res.merge(status, on="statusId")
    dnf = fin[~fin["status"].str.contains("Finished|\\+")].groupby("raceId").size()
    df["num_dnfs"] = df["raceId"].map(dnf).fillna(0)

    LEAKY = ["pit_seconds", "gain_own_sec", "circuit_pit_full", "team_pit_full",
             "num_dnfs"]

    train = df[df["year"].isin([2022, 2023])].reset_index(drop=True)
    test = df[df["year"] == 2024].reset_index(drop=True)
    label = "label_hard"

    for tag, feats in [("干净 (v2)", FEATS_B), ("加泄露特征", FEATS_B + LEAKY)]:
        params, cv = tune_rf(train, label, temporal_folds(train), feats)
        m = rf_pipeline(**params).fit(train[feats], train[label])
        auc = roc_auc_score(test[label], m.predict_proba(test[feats])[:, 1])
        cv_str = f"CV={cv:.3f}"
        print(f"{tag}: test AUC={auc:.3f} ({cv_str}, params={params})")

    # v1 风格协议: 随机切分 (跨年混合, 含测试年) + 泄露特征
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    sub = df[df["year"].isin([2022, 2023, 2024])].reset_index(drop=True)
    feats = FEATS_B + LEAKY
    aucs = cross_val_score(rf_pipeline(max_depth=None, max_features="sqrt",
                                       min_samples_leaf=5),
                           sub[feats], sub[label],
                           cv=StratifiedKFold(5, shuffle=True, random_state=42),
                           scoring="roc_auc")
    print(f"v1 风格 (随机5折 + 泄露特征): AUC={aucs.mean():.3f} ± {aucs.std():.3f}")
    aucs2 = cross_val_score(rf_pipeline(max_depth=None, max_features="sqrt",
                                        min_samples_leaf=5),
                            sub[FEATS_B], sub[label],
                            cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            scoring="roc_auc")
    print(f"随机5折 + 干净特征: AUC={aucs2.mean():.3f} ± {aucs2.std():.3f}")


if __name__ == "__main__":
    main()
