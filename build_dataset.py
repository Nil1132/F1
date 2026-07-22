"""W2: 泄露修正管线 — 生成 data/undercut_dataset_v2.csv。

样本: 2018/2019/2021/2022/2023/2024 (2020 剔除) 每场每车手首停,
对手 = 进站前一圈的正前方车手, 且我先于对手进站 (undercut candidate)。

标签 (结算点 Y = 对手首停圈):
  label_hard      = gap(Y+2) < 0        (反超)
  label_overall   = hard | gap_change<0 (反超或缩小差距)
  label_hard_y5   = gap(Y+5) < 0        (仅退赛/DSQ/比赛结束时缺失)
  label_sustained = hard & hard_y5
  label_delayed   = ~hard & hard_y5

泄露黑名单列仅作诊断保留, 不进模型:
  gap_after_sec, gap_change_sec, pit_seconds, sc_in_window, gain_own_sec

EB 组件 (方式B, prior/sample/n 三元组): circuit_pit, my_team_off,
opp_team_off, gain + overtake_difficulty (纯先验)。先验只用往年数据。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd

from f1u.common import (load_data, race_meta, detect_sc_laps, count_overtakes,
                        cumulative_lap_times)
from f1u.eb import iqr_median

MODEL_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
PRIOR_POOL_YEARS = list(range(2015, 2025))  # 先验可取的年份池 (往年)
RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)


def prior_years(year: int) -> list[int]:
    """往年窗口: [year-3, year-1] 剔除 2020。"""
    return [y for y in range(year - 3, year) if y != 2020]


def get_overtake_counts(data, years) -> pd.DataFrame:
    """逐场超车次数 (SC 圈排除), 带缓存。"""
    cache = RESULTS / "overtake_counts_2015_2024.csv"
    if cache.exists():
        return pd.read_csv(cache)
    meta = race_meta(data, years)
    sc_laps = detect_sc_laps(data["lap_times"], meta)
    counts = count_overtakes(data["lap_times"], data["pit_stops"],
                             meta["raceId"], sc_laps)
    out = meta[["raceId", "year", "circuitId"]].merge(
        counts.rename("overtakes"), left_on="raceId", right_index=True)
    out.to_csv(cache, index=False)
    return out


def compute_first_stop_gains(lap_ms: dict, first_pits: pd.DataFrame) -> pd.DataFrame:
    """gain_ms = median(P-3..P-1) − median(P+2..P+4), 每个首停一行。"""
    rows = []
    for r in first_pits.itertuples():
        s = lap_ms.get((r.raceId, r.driverId))
        if s is None:
            continue
        P = r.first_pit_lap
        before = s.reindex([P - 3, P - 2, P - 1]).dropna()
        after = s.reindex([P + 2, P + 3, P + 4]).dropna()
        if len(before) and len(after):
            rows.append((r.raceId, r.driverId, P,
                         float(before.median() - after.median())))
    return pd.DataFrame(rows, columns=["raceId", "driverId", "pit_lap", "gain_ms"])


def pre_stop_dynamics(series: pd.Series, pit_lap: int) -> dict:
    """Return features observable before the pit lap only (P-5 through P-1)."""
    recent = series.reindex(range(pit_lap - 3, pit_lap)).dropna()
    longer = series.reindex(range(pit_lap - 5, pit_lap)).dropna()
    pace = float(recent.median() / 1000) if len(recent) else np.nan
    if len(longer) >= 3:
        slope = float(np.polyfit(longer.index.to_numpy(), longer.to_numpy(), 1)[0] / 1000)
    else:
        slope = np.nan
    previous = series.reindex(range(pit_lap - 4, pit_lap - 1)).dropna()
    last = series.get(pit_lap - 1, np.nan)
    anomaly = int(pd.notna(last) and len(previous) >= 2 and
                  last > 1.15 * previous.median())
    return {"pace_sec": pace, "degradation_sec_per_lap": slope,
            "pre_pit_anomaly": anomaly}


def main():
    data = load_data()
    races = data["races"]
    all_years = sorted(set(MODEL_YEARS) | set(PRIOR_POOL_YEARS))
    meta_all = race_meta(data, all_years)
    meta_all_ix = meta_all.set_index("raceId")
    rid_year = meta_all_ix["year"].to_dict()
    rid_circ = meta_all_ix["circuitId"].to_dict()

    lt = data["lap_times"][data["lap_times"]["raceId"].isin(meta_all["raceId"])]
    ps = data["pit_stops"][data["pit_stops"]["raceId"].isin(meta_all["raceId"])].copy()
    ps["seconds"] = ps["milliseconds"] / 1000.0

    # ---- 基础表 ----
    lap_cum = cumulative_lap_times(lt)
    cum_ix = lap_cum.set_index(["raceId", "driverId", "lap"])[["cum_ms", "position"]]
    total_laps = lt.groupby("raceId")["lap"].max().to_dict()
    # (raceId, lap, position) -> driverId
    pos_ix = lap_cum.set_index(["raceId", "lap", "position"])["driverId"]

    first_pits = (ps.sort_values("lap").groupby(["raceId", "driverId"])
                  .first().reset_index()
                  .rename(columns={"lap": "first_pit_lap"}))
    fp_ix = first_pits.set_index(["raceId", "driverId"])["first_pit_lap"]

    teams = data["results"][["raceId", "driverId", "constructorId"]].drop_duplicates(
        ["raceId", "driverId"])
    team_ix = teams.set_index(["raceId", "driverId"])["constructorId"]

    lap_ms = {k: g.set_index("lap")["milliseconds"]
              for k, g in lt.groupby(["raceId", "driverId"])}
    print("计算首停 gain (2015-2024)...")
    gains = compute_first_stop_gains(lap_ms, first_pits)
    gains["year"] = gains["raceId"].map(rid_year)
    gains["circuitId"] = gains["raceId"].map(rid_circ)

    # ---- 先验表 (只用往年) ----
    ps["year"] = ps["raceId"].map(rid_year)
    ps["circuitId"] = ps["raceId"].map(rid_circ)
    ps["constructorId"] = ps.set_index(["raceId", "driverId"]).index.map(team_ix)

    # 每场清洗后中位 pit 时间 → 车队偏移用
    race_pit_med = {rid: iqr_median(g["seconds"])[0]
                    for rid, g in ps.groupby("raceId")}
    ps["off"] = ps["seconds"] - ps["raceId"].map(race_pit_med)

    circuit_pit_prior, team_off_prior, gain_prior, od_prior = {}, {}, {}, {}
    global_pit_prior, global_gain_prior, global_od_prior = {}, {}, {}
    ot_counts = get_overtake_counts(data, all_years)
    for year in MODEL_YEARS:
        pys = prior_years(year)
        pp = ps[ps["year"].isin(pys)]
        gg = gains[gains["year"].isin(pys)]
        oo = ot_counts[ot_counts["year"].isin(pys)]
        global_pit_prior[year] = iqr_median(pp["seconds"])[0]
        global_gain_prior[year] = iqr_median(gg["gain_ms"])[0]
        global_od_prior[year] = float(oo["overtakes"].median()) if len(oo) else np.nan
        for cid, g in pp.groupby("circuitId"):
            circuit_pit_prior[(year, cid)] = iqr_median(g["seconds"])[0]
        for tid, g in pp.groupby("constructorId"):
            team_off_prior[(year, tid)] = iqr_median(g["off"])[0]
        for cid, g in gg.groupby("circuitId"):
            gain_prior[(year, cid)] = iqr_median(g["gain_ms"])[0]
        for cid, g in oo.groupby("circuitId"):
            od_prior[(year, cid)] = float(g["overtakes"].median())

    # ---- SC 圈 (诊断) ----
    meta_model = meta_all[meta_all["year"].isin(MODEL_YEARS)]
    sc_laps = detect_sc_laps(data["lap_times"], meta_model)

    # ---- 赛道/天气静态特征 ----
    cd = data["circuit_data"].rename(columns={"name": "gp_name"})
    cd_ix = cd.set_index("gp_name")[["circuit_type", "phy_diff"]]
    drivers = data["drivers"].copy()
    drivers["dob_year"] = pd.to_datetime(drivers["dob"], errors="coerce").dt.year
    dob_ix = drivers.set_index("driverId")["dob_year"]

    per_race_ps = {rid: g for rid, g in ps.groupby("raceId")}
    per_race_gains = {rid: g for rid, g in gains.groupby("raceId")}
    per_race_fp = {rid: g for rid, g in first_pits.groupby("raceId")}

    def cum_at(rid, did, lap):
        try:
            return cum_ix.at[(rid, did, lap), "cum_ms"]
        except KeyError:
            return np.nan

    rows = []
    print("构建候选样本...")
    for mrow in meta_model.itertuples():
        rid, year, cid = mrow.raceId, mrow.year, mrow.circuitId
        tl = total_laps.get(rid)
        fp_race = per_race_fp.get(rid)
        if fp_race is None:
            continue
        ps_race = per_race_ps.get(rid)
        gains_race = per_race_gains.get(rid)
        first_laps = fp_race.set_index("driverId")["first_pit_lap"]
        for prow in fp_race.itertuples():
            did, P = prow.driverId, prow.first_pit_lap
            lap_in = P - 1
            if lap_in < 1:
                continue
            try:
                my_cum, my_pos = cum_ix.loc[(rid, did, lap_in)]
            except KeyError:
                continue
            if pd.isna(my_pos) or my_pos < 2:
                continue
            try:
                opp = pos_ix.at[(rid, lap_in, my_pos - 1)]
            except KeyError:
                continue
            opp_first = fp_ix.get((rid, opp), np.nan)
            if pd.isna(opp_first) or opp_first <= P:
                continue  # 对手必须晚于我进站
            opp_cum = cum_at(rid, opp, lap_in)
            gap_before = my_cum - opp_cum
            if pd.isna(gap_before) or gap_before <= 0:
                continue
            Y = int(opp_first)
            g_af = cum_at(rid, did, Y + 2) - cum_at(rid, opp, Y + 2)
            if pd.isna(g_af):
                continue  # Y+2 缺数据 (任一方退赛), 无法结算
            # Y+5
            if tl is not None and Y + 5 <= tl:
                g_a5 = cum_at(rid, did, Y + 5) - cum_at(rid, opp, Y + 5)
                y5_status = "ok" if pd.notna(g_a5) else "dnf"
            else:
                g_a5, y5_status = np.nan, "race_end"
            hard = int(g_af < 0)
            overall = int(hard or (g_af - gap_before) < 0)
            hard5 = int(g_a5 < 0) if pd.notna(g_a5) else np.nan
            # This is observable at the decision point, unlike SC/VSC that
            # begins later in the settlement window.
            sc_at_decision = int(bool(sc_laps.get(rid, set()) & {P - 1, P}))
            sc_win = int(bool(sc_laps.get(rid, set())
                              & set(range(P, min(Y + 5, tl or Y + 5) + 1))))

            # ---- EB 样本组件 (决策时刻前信息) ----
            my_team = team_ix.get((rid, did), np.nan)
            opp_team = team_ix.get((rid, opp), np.nan)
            pre = ps_race[ps_race["lap"] < P] if ps_race is not None else None
            if pre is not None and len(pre):
                cp_sample, cp_n = iqr_median(pre["seconds"])
                ref = cp_sample
            else:
                cp_sample, cp_n = np.nan, 0
                ref = circuit_pit_prior.get((year, cid), global_pit_prior[year])
            def team_off(t):
                if pre is None or pd.isna(t):
                    return np.nan, 0
                v = pre.loc[pre["constructorId"] == t, "seconds"] - ref
                return iqr_median(v)
            mto_sample, mto_n = team_off(my_team)
            oto_sample, oto_n = team_off(opp_team)
            if gains_race is not None:
                gsub = gains_race[gains_race["pit_lap"] + 4 <= P - 1]
                gn_sample, gn_n = iqr_median(gsub["gain_ms"])
            else:
                gn_sample, gn_n = np.nan, 0

            od = od_prior.get((year, cid), global_od_prior[year])
            n_prior_pits = int((first_laps < P).sum())
            ctype = cd_ix["circuit_type"].get(mrow.gp_name, np.nan)
            my_dyn = pre_stop_dynamics(lap_ms[(rid, did)], P)
            opp_dyn = pre_stop_dynamics(lap_ms[(rid, opp)], P)
            rows.append(dict(
                raceId=rid, year=year, round=mrow.round, circuitId=cid,
                gp_name=mrow.gp_name, driverId=did, teamId=my_team,
                opp_driverId=opp, opp_teamId=opp_team,
                # 标签
                label_hard=hard, label_overall=overall, label_hard_y5=hard5,
                label_sustained=(hard and hard5 == 1) * 1 if pd.notna(hard5) else np.nan,
                label_delayed=((not hard) and hard5 == 1) * 1 if pd.notna(hard5) else np.nan,
                y5_status=y5_status,
                # 诊断 (泄露黑名单, 不进模型)
                gap_after_sec=g_af / 1000, gap_change_sec=(g_af - gap_before) / 1000,
                gap_after5_sec=g_a5 / 1000 if pd.notna(g_a5) else np.nan,
                pit_seconds=prow.seconds, sc_at_decision=sc_at_decision,
                sc_in_window=sc_win,
                # 基础特征
                position_in=float(my_pos), gap_before_sec=gap_before / 1000,
                my_pit_lap=P, total_laps=tl, race_progress=P / tl,
                race_quartile=min(int((P / tl) * 4) + 1, 4),
                n_prior_pits=n_prior_pits,
                driver_age=year - dob_ix.get(did, np.nan),
                is_street_circuit=int(ctype == "street"),
                phy_diff=cd_ix["phy_diff"].get(mrow.gp_name, np.nan),
                race_weather=mrow.weather if pd.notna(mrow.weather) else "dry",
                is_ground_effect=int(year >= 2022),
                # Decision-time dynamics: P-5 through P-1 only.
                my_recent_pace_sec=my_dyn["pace_sec"],
                opp_recent_pace_sec=opp_dyn["pace_sec"],
                pre_pace_diff_sec=my_dyn["pace_sec"] - opp_dyn["pace_sec"],
                my_degradation_sec_per_lap=my_dyn["degradation_sec_per_lap"],
                opp_degradation_sec_per_lap=opp_dyn["degradation_sec_per_lap"],
                pre_degradation_diff_sec_per_lap=(
                    my_dyn["degradation_sec_per_lap"] - opp_dyn["degradation_sec_per_lap"]),
                pre_pit_anomaly=my_dyn["pre_pit_anomaly"],
                # EB 组件 (秒 / gain 为 ms→秒)
                circuit_pit_prior=circuit_pit_prior.get((year, cid), global_pit_prior[year]),
                circuit_pit_sample=cp_sample, circuit_pit_n=cp_n,
                my_team_off_prior=team_off_prior.get((year, my_team), 0.0),
                my_team_off_sample=mto_sample, my_team_off_n=mto_n,
                opp_team_off_prior=team_off_prior.get((year, opp_team), 0.0),
                opp_team_off_sample=oto_sample, opp_team_off_n=oto_n,
                gain_prior=(gain_prior.get((year, cid), global_gain_prior[year]) or np.nan) / 1000,
                gain_sample=gn_sample / 1000 if pd.notna(gn_sample) else np.nan,
                gain_n=gn_n,
                overtake_difficulty=-od if pd.notna(od) else np.nan,
            ))

    df = pd.DataFrame(rows)
    n_sc_decision = int(df["sc_at_decision"].sum())
    df = df[df["sc_at_decision"] == 0].reset_index(drop=True)
    print(f"剔除决策时检测到 SC/VSC 的进站: {n_sc_decision} 行")
    # gap_before 离群剔除: 阈值只在 2022-23 上估计, 应用到全部 (避免测试信息回流)
    tr = df[df["year"].isin([2022, 2023])]["gap_before_sec"]
    q1, q3 = tr.quantile(0.25), tr.quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)
    n0 = len(df)
    df = df[df["gap_before_sec"] <= upper].reset_index(drop=True)
    print(f"gap_before 离群剔除: 阈值 {upper:.1f}s (2022-23 IQR), 剔除 {n0 - len(df)} 行")

    out = Path("data/undercut_dataset_v3.csv")
    df.to_csv(out, index=False)
    print(f"已保存 {out}: {df.shape}")
    for yrs, tag in [([2022, 2023, 2024], "2022-24"), (MODEL_YEARS, "全部")]:
        sub = df[df["year"].isin(yrs)]
        print(f"[{tag}] n={len(sub)}, hard={sub.label_hard.mean():.3f}, "
              f"overall={sub.label_overall.mean():.3f}, "
              f"y5可结算={sub.label_hard_y5.notna().mean():.2%}")
    pos = df[df["label_overall"] == 1]
    d = df["label_delayed"].sum()
    print(f"delayed 正例: {int(d)} / hard_y5 正例 {int(df.label_hard_y5.sum())}; "
          f"delayed 占 Y5 正例比例: {d / max(df.label_hard_y5.sum(), 1):.1%}")
    print(f"sustained: {int(df.label_sustained.sum())} / hard(Y2) {int(df.label_hard.sum())}")
    print(f"sc_in_window=1 占比: {df.sc_in_window.mean():.1%}")


if __name__ == "__main__":
    main()
