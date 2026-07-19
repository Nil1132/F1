"""W1: era 检验 — 2022 地面效应规则是否改变超车模式。

方法: 取新旧两 era 都办过的赛道, 各算两 era 超车次数中位数,
Wilcoxon signed-rank 配对单侧检验 (H1: 新规则超车更多)。
超车计数排除第 1-2 圈、进站相关交换、SC 及重启后 2 圈。
敏感性: 排除 2021 sprint 周末再跑一版。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from f1u.common import (load_data, race_meta, detect_sc_laps, count_overtakes,
                        OLD_ERA_YEARS, NEW_ERA_YEARS, SPRINT_2021_ROUNDS)


def era_medians(counts: pd.Series, meta: pd.DataFrame) -> pd.DataFrame:
    df = meta.set_index("raceId").join(counts)
    df = df.dropna(subset=["overtakes"])
    df["era"] = np.where(df["year"].isin(NEW_ERA_YEARS), "new", "old")
    med = df.groupby(["circuitId", "era"])["overtakes"].median().unstack()
    return med.dropna(subset=["old", "new"])


def run_test(med: pd.DataFrame, label: str):
    diff = med["new"] - med["old"]
    stat, p = wilcoxon(med["new"], med["old"], alternative="greater")
    pct = (med["new"].median() - med["old"].median()) / med["old"].median() * 100
    print(f"\n=== {label} ===")
    print(f"配对赛道数: {len(med)}")
    print(f"旧 era 中位数(赛道中位数的中位数): {med['old'].median():.1f}, "
          f"新 era: {med['new'].median():.1f}  (变化 {pct:+.1f}%)")
    print(f"逐赛道差值 (new-old): 中位数 {diff.median():+.1f}, "
          f"上升赛道 {(diff > 0).sum()}/{len(diff)}")
    print(f"Wilcoxon signed-rank (单侧 H1: new > old): W={stat:.1f}, p={p:.4f}")
    return p, pct


def main():
    data = load_data()
    years = OLD_ERA_YEARS + NEW_ERA_YEARS
    meta = race_meta(data, years)
    print(f"races: {len(meta)}, SC 数据缺失: {meta['num_of_sc'].isna().sum()}")

    sc_laps = detect_sc_laps(data["lap_times"], meta)
    n_sc = sum(len(v) > 0 for v in sc_laps.values())
    print(f"含 SC/VSC 推断圈的比赛: {n_sc}/{len(sc_laps)}")

    counts = count_overtakes(data["lap_times"], data["pit_stops"],
                             meta["raceId"], sc_laps)
    med = era_medians(counts, meta)
    p_main, _ = run_test(med, "主检验: 2018/19/21 vs 2022-24")

    # 敏感性: 排除 2021 sprint 周末
    mask = ~meta.apply(lambda r: (r["year"], r["round"]) in SPRINT_2021_ROUNDS, axis=1)
    med_s = era_medians(counts[meta.loc[mask, "raceId"]], meta[mask])
    run_test(med_s, "敏感性: 排除 2021 sprint 周末 (3 场)")

    out = med.round(1)
    out["diff"] = (med["new"] - med["old"]).round(1)
    circ = data["circuits"][["circuitId", "name"]].set_index("circuitId")
    out = out.join(circ)
    out.to_csv("results/era_test_circuit_medians.csv")
    print("\n逐赛道中位数已存 results/era_test_circuit_medians.csv")
    print(out.sort_values("diff").to_string())

    if p_main < 0.05:
        print("\n结论: 显著 → 锁定 2022+ 数据边界")
    else:
        print("\n结论: 不显著 → 可加 era 控制变量合并 2018-2024")


if __name__ == "__main__":
    from pathlib import Path
    Path("results").mkdir(exist_ok=True)
    main()
