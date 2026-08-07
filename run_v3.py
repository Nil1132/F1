"""v3 experiments: leakage-safe dynamic features and honest temporal evaluation.

All model selection happens on development years (2022 and 2023).  The 2024
block is produced once as a final temporal report.  Every model receives the
same features and, after early stopping / epoch selection, is retrained on the
complete outer training set.
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from f1u.modeling import (BASE_FEATURES, EB_B, add_weather_dummies,
                          temporal_folds)

SEED = 42
RESULTS = Path("results")
DATA = Path("data/undercut_dataset_v3.csv")
LABEL = "label_hard"
DEV_TEST_YEARS = [2022, 2023]
FINAL_TEST_YEAR = 2024
DYNAMIC = [
    "my_recent_pace_sec", "opp_recent_pace_sec", "pre_pace_diff_sec",
    "my_degradation_sec_per_lap", "opp_degradation_sec_per_lap",
    "pre_degradation_diff_sec_per_lap", "pre_pit_anomaly",
]
FEATURES = [f for f in BASE_FEATURES if f != "phy_diff"] + [
    "weather_light_rain", "weather_heavy_rain", "is_ground_effect",
] + EB_B + DYNAMIC


def metric_dict(y, p):
    return {
        "n": int(len(y)), "positives": int(np.sum(y)),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def race_bootstrap_auc(df, y, p, draws=500, seed=SEED):
    """Race-cluster bootstrap confidence interval for AUC."""
    rng = np.random.default_rng(seed)
    races = df["raceId"].unique()
    values = []
    for _ in range(draws):
        chosen = rng.choice(races, len(races), replace=True)
        idx = np.concatenate([np.flatnonzero(df["raceId"].to_numpy() == r)
                              for r in chosen])
        if np.unique(y[idx]).size == 2:
            values.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(v), 4) for v in np.quantile(values, [0.025, 0.975])]


def race_bootstrap_auc_difference(df, y, left, right, draws=500, seed=SEED):
    """Race-cluster bootstrap CI for the paired AUC(left) - AUC(right)."""
    rng = np.random.default_rng(seed)
    races = df["raceId"].unique()
    values = []
    for _ in range(draws):
        chosen = rng.choice(races, len(races), replace=True)
        idx = np.concatenate([np.flatnonzero(df["raceId"].to_numpy() == r)
                              for r in chosen])
        if np.unique(y[idx]).size == 2:
            values.append(roc_auc_score(y[idx], left[idx]) -
                          roc_auc_score(y[idx], right[idx]))
    return [round(float(v), 4) for v in np.quantile(values, [0.025, 0.975])]


def race_bootstrap_rate_difference(df, threshold=3.0, draws=1000, seed=SEED):
    """Cluster bootstrap CI for P(success | gap<=t) - P(success | gap>t)."""
    rng = np.random.default_rng(seed)
    races = df["raceId"].unique()
    values = []
    for _ in range(draws):
        chosen = rng.choice(races, len(races), replace=True)
        sample = pd.concat([df[df.raceId.eq(r)] for r in chosen], ignore_index=True)
        inside = sample.gap_before_sec.le(threshold)
        if inside.any() and (~inside).any():
            values.append(sample.loc[inside, LABEL].mean() - sample.loc[~inside, LABEL].mean())
    return [round(float(v), 4) for v in np.quantile(values, [0.025, 0.975])]


def latest_race_split(df, fraction=0.2):
    races = (df[["raceId", "year", "round"]].drop_duplicates()
             .sort_values(["year", "round"])["raceId"].to_numpy())
    cut = max(1, int(len(races) * (1 - fraction)))
    train_races, valid_races = races[:cut], races[cut:]
    return (df.index[df.raceId.isin(train_races)].to_numpy(),
            df.index[df.raceId.isin(valid_races)].to_numpy())


def lr_predict(train, test, features, label):
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
    ])
    return model.fit(train[features], train[label]).predict_proba(test[features])[:, 1]


def rf_predict(train, test, features, label):
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=600, max_depth=3, max_features=0.5,
            min_samples_leaf=5, class_weight="balanced", random_state=SEED,
            n_jobs=-1)),
    ])
    return model.fit(train[features], train[label]).predict_proba(test[features])[:, 1]


def xgb_predict(train, test, features, label):
    """Choose iterations on the latest training block, then refit on all rows."""
    tr_idx, va_idx = latest_race_split(train)
    scale = float((train[label] == 0).sum() / (train[label] == 1).sum())
    params = dict(max_depth=3, min_child_weight=5, learning_rate=0.05,
                  reg_lambda=10, reg_alpha=0, subsample=0.9,
                  colsample_bytree=0.8, eval_metric="auc", random_state=SEED,
                  scale_pos_weight=scale)
    selector = XGBClassifier(n_estimators=500, early_stopping_rounds=25, **params)
    selector.fit(train.loc[tr_idx, features], train.loc[tr_idx, label],
                 eval_set=[(train.loc[va_idx, features], train.loc[va_idx, label])],
                 verbose=False)
    rounds = max(1, int(getattr(selector, "best_iteration", 99)) + 1)
    model = XGBClassifier(n_estimators=rounds, **params)
    model.fit(train[features], train[label], verbose=False)
    return model.predict_proba(test[features])[:, 1]


def _torch_arrays(train, test, features):
    imp = SimpleImputer(strategy="median").fit(train[features])
    scale = StandardScaler().fit(imp.transform(train[features]))
    return (scale.transform(imp.transform(train[features])).astype("float32"),
            scale.transform(imp.transform(test[features])).astype("float32"))


def _mlp_fit_predict(x_train, y_train, x_test, epochs, seed, architecture):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    if architecture == "small":
        model = nn.Sequential(
            nn.Linear(x_train.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    elif architecture == "complex":
        model = nn.Sequential(
            nn.Linear(x_train.shape[1], 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1))
    else:
        raise ValueError(f"Unknown MLP architecture: {architecture}")
    positives = max(float(y_train.sum()), 1.0)
    weight = torch.tensor([(len(y_train) - positives) / positives])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x = torch.tensor(x_train); y = torch.tensor(y_train.astype("float32"))
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward(); optimizer.step()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x_test)).squeeze(1)).numpy()


def mlp_predict(train, test, features, label, architecture, seeds=(42, 43, 44, 45, 46)):
    """Select epoch on a time-valid block, then refit every seed on all data."""
    tr_idx, va_idx = latest_race_split(train)
    x_inner, x_valid = _torch_arrays(train.loc[tr_idx], train.loc[va_idx], features)
    y_inner = train.loc[tr_idx, label].to_numpy()
    y_valid = train.loc[va_idx, label].to_numpy()
    candidates = [25, 50, 100, 150]
    scores = []
    for epoch in candidates:
        pred = np.mean([_mlp_fit_predict(x_inner, y_inner, x_valid, epoch, seed, architecture)
                        for seed in seeds], axis=0)
        scores.append(roc_auc_score(y_valid, pred))
    epochs = candidates[int(np.argmax(scores))]
    x_full, x_test = _torch_arrays(train, test, features)
    y_full = train[label].to_numpy()
    return np.mean([_mlp_fit_predict(x_full, y_full, x_test, epochs, seed, architecture)
                    for seed in seeds], axis=0), epochs


def predict_all(train, test, features):
    output = {
        "LR": lr_predict(train, test, features, LABEL),
        "RF": rf_predict(train, test, features, LABEL),
        "XGB": xgb_predict(train, test, features, LABEL),
    }
    output["MLP_small"], output["MLP_small_epochs"] = mlp_predict(
        train, test, features, LABEL, "small")
    output["MLP_complex"], output["MLP_complex_epochs"] = mlp_predict(
        train, test, features, LABEL, "complex")
    return output


def report_block(train, test, tag):
    predictions = predict_all(train, test, FEATURES)
    y = test[LABEL].to_numpy()
    result = {"train_years": sorted(train.year.unique().tolist()),
              "test_year": int(test.year.iloc[0]), "models": {}}
    for name in ["LR", "RF", "XGB", "MLP_small", "MLP_complex"]:
        p = predictions[name]
        row = metric_dict(y, p)
        row["auc_ci_race_bootstrap"] = race_bootstrap_auc(test, y, p)
        result["models"][name] = row
    result["mlp_epochs"] = {
        "small": int(predictions["MLP_small_epochs"]),
        "complex": int(predictions["MLP_complex_epochs"]),
    }
    result["mlp_comparison"] = {
        "complex_minus_small_auc": round(float(
            roc_auc_score(y, predictions["MLP_complex"]) -
            roc_auc_score(y, predictions["MLP_small"])), 4),
        "complex_minus_small_auc_ci_race_bootstrap": race_bootstrap_auc_difference(
            test, y, predictions["MLP_complex"], predictions["MLP_small"]),
    }

    # Does gap explain the model?  These are the requested conditional analyses.
    rf_full = predictions["RF"]
    no_gap = [f for f in FEATURES if f != "gap_before_sec"]
    rf_no_gap = rf_predict(train, test, no_gap, LABEL)
    window = test.gap_before_sec <= 3
    train_window = train[train.gap_before_sec <= 3]
    result["rf_without_gap"] = metric_dict(y, rf_no_gap)
    result["window_3s"] = {"n": int(window.sum()), "positives": int(y[window].sum())}
    if (len(train_window) >= 30 and window.sum() >= 20 and
            train_window[LABEL].nunique() == 2 and np.unique(y[window]).size == 2):
        window_rf = rf_predict(train_window, test.loc[window], FEATURES, LABEL)
        window_no_gap = rf_predict(train_window, test.loc[window], no_gap, LABEL)
        result["window_3s"]["rf_auc"] = round(float(roc_auc_score(y[window], window_rf)), 4)
        result["window_3s"]["rf_without_gap_auc"] = round(
            float(roc_auc_score(y[window], window_no_gap)), 4)
    result["normal_window"] = metric_dict(y[test.pre_pit_anomaly.eq(0)],
                                           rf_full[test.pre_pit_anomaly.eq(0)])
    return result


def threshold_report(df):
    """Pre-specified 3 s hypothesis plus a transparent sensitivity analysis."""
    rows = []
    for year, block in df.groupby("year"):
        y = block[LABEL].to_numpy()
        for threshold in [2.0, 2.5, 3.0, 3.5]:
            inside = block.gap_before_sec.le(threshold)
            rows.append({"year": int(year), "threshold": threshold,
                         "n_inside": int(inside.sum()),
                         "success_inside": round(float(block.loc[inside, LABEL].mean()), 4),
                         "success_outside": round(float(block.loc[~inside, LABEL].mean()), 4)})
    return {"by_year": rows,
            "three_second_rate_difference_ci": race_bootstrap_rate_difference(df, 3.0)}


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Run build_dataset.py first: {DATA}")
    df = add_weather_dummies(pd.read_csv(DATA))
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Missing v3 features: {missing}")
    report = {"protocol": {
        "label": LABEL, "features": FEATURES,
        "development_outer_tests": DEV_TEST_YEARS,
        "final_test": FINAL_TEST_YEAR,
        "note": "2024 must not guide feature or model changes.",
    }, "rolling": {}, "threshold_sensitivity": threshold_report(df)}
    for year in DEV_TEST_YEARS + [FINAL_TEST_YEAR]:
        train = df[df.year < year].reset_index(drop=True)
        test = df[df.year.eq(year)].reset_index(drop=True)
        report["rolling"][str(year)] = report_block(train, test, str(year))
        print(year, report["rolling"][str(year)]["models"])
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "v3_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print("Saved results/v3_report.json")


if __name__ == "__main__":
    main()
