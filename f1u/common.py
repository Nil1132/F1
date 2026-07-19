"""共享数据加载与基础工具:SC 圈推断、超车计数、累计圈速。

数据边界约定:
- 训练/测试: 2022-2024;era 对照: 2018, 2019, 2021;2020 剔除 (COVID)。
- safety_car_predictor.csv / circuit_data.csv 按大奖赛名称连接,需别名映射。
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
ARCHIVE = BASE / "data" / "archive"

# races.name -> safety_car_predictor / circuit_data 中的大奖赛名称
RACE_NAME_ALIASES = {
    "Mexico City Grand Prix": "Mexican Grand Prix",
    "São Paulo Grand Prix": "Brazilian Grand Prix",
    "Styrian Grand Prix": "Austrian Grand Prix",
    "70th Anniversary Grand Prix": "British Grand Prix",
    "Sakhir Grand Prix": "Bahrain Grand Prix",
}

OLD_ERA_YEARS = [2018, 2019, 2021]
NEW_ERA_YEARS = [2022, 2023, 2024]
TRAIN_YEARS = [2022, 2023]
TEST_YEARS = [2024]

# 2021 sprint 周末 (英国/意大利/巴西), 敏感性分析用
SPRINT_2021_ROUNDS = {(2021, 10), (2021, 14), (2021, 19)}


def load_data() -> dict:
    names = [
        "races", "circuits", "drivers", "constructors", "results",
        "pit_stops", "lap_times", "status",
    ]
    data = {n: pd.read_csv(ARCHIVE / f"{n}.csv") for n in names}
    data["circuit_data"] = pd.read_csv(ARCHIVE / "circuit_data.csv")
    data["safety_car"] = pd.read_csv(ARCHIVE / "safety_car_predictor.csv")

    races = data["races"]
    races["gp_name"] = races["name"].replace(RACE_NAME_ALIASES)
    data["races"] = races

    lt = data["lap_times"]
    lt["milliseconds"] = pd.to_numeric(lt["milliseconds"], errors="coerce")
    data["lap_times"] = lt

    ps = data["pit_stops"]
    ps["milliseconds"] = pd.to_numeric(ps["milliseconds"], errors="coerce")
    data["pit_stops"] = ps
    return data


def race_meta(data: dict, years: list[int]) -> pd.DataFrame:
    """raceId -> year/round/circuitId/gp_name/weather/num_of_sc/num_of_vsc"""
    races = data["races"]
    sub = races[races["year"].isin(years)][
        ["raceId", "year", "round", "circuitId", "gp_name"]
    ].copy()
    sc = data["safety_car"][["year", "name", "weather", "num_of_sc", "num_of_vsc"]].copy()
    sc = sc.rename(columns={"name": "gp_name"})
    sc["num_of_sc"] = pd.to_numeric(sc["num_of_sc"], errors="coerce")
    sc["num_of_vsc"] = pd.to_numeric(sc["num_of_vsc"], errors="coerce")
    out = sub.merge(sc, on=["year", "gp_name"], how="left")
    return out


def cumulative_lap_times(lap_times: pd.DataFrame) -> pd.DataFrame:
    df = lap_times.sort_values(["raceId", "driverId", "lap"]).copy()
    df["cum_ms"] = df.groupby(["raceId", "driverId"])["milliseconds"].cumsum()
    return df


def detect_sc_laps(lap_times: pd.DataFrame, meta: pd.DataFrame,
                   slow_factor: float = 1.3, restart_laps: int = 2) -> dict[int, set]:
    """按圈速推断每场比赛的 SC/VSC 圈 (含重启后 restart_laps 圈)。

    race 级 SC 数据 (safety_car_predictor) 作为闸门:该场 num_of_sc+num_of_vsc==0
    时不标任何圈,避免雨战慢圈被误判。返回 {raceId: set(laps)}。
    """
    gate = {}
    for _, r in meta.iterrows():
        tot = (0 if pd.isna(r.get("num_of_sc")) else r["num_of_sc"]) + \
              (0 if pd.isna(r.get("num_of_vsc")) else r["num_of_vsc"])
        # SC 数据缺失的场次保守处理: 仍做圈速推断
        gate[r["raceId"]] = not (pd.notna(r.get("num_of_sc")) and tot == 0)

    out: dict[int, set] = {}
    lt = lap_times[lap_times["raceId"].isin(meta["raceId"])]
    med = lt.groupby(["raceId", "lap"])["milliseconds"].median().reset_index()
    for rid, g in med.groupby("raceId"):
        laps = set()
        if gate.get(rid, True):
            base = g.loc[g["lap"] > 1, "milliseconds"].median()
            slow = set(g.loc[g["milliseconds"] > slow_factor * base, "lap"])
            laps |= slow
            for lap in sorted(slow):
                if lap + 1 not in slow:  # 重启圈
                    laps |= {lap + i for i in range(1, restart_laps + 1)}
        out[rid] = laps
    return out


def count_overtakes(lap_times: pd.DataFrame, pit_stops: pd.DataFrame,
                    race_ids, sc_laps: dict[int, set]) -> pd.Series:
    """逐场统计真实超车次数 (成对位置交换)。

    规则: 排除第 1-2 圈、SC 圈及重启后圈;剔除交换双方任一在
    lap 或 lap-1 进站的交换 (进站导致的位置变化不算超车)。
    """
    pit_set = set(zip(pit_stops["raceId"], pit_stops["driverId"], pit_stops["lap"]))
    counts = {}
    lt = lap_times[lap_times["raceId"].isin(race_ids)]
    for rid, g in lt.groupby("raceId"):
        excl = sc_laps.get(rid, set())
        n = 0
        orders = {lap: gg.sort_values("position")["driverId"].tolist()
                  for lap, gg in g.groupby("lap")}
        for lap in sorted(orders):
            if lap <= 2 or lap in excl or (lap - 1) not in orders:
                continue
            prev, cur = orders[lap - 1], orders[lap]
            common = set(prev) & set(cur)
            p = [d for d in prev if d in common]
            c = [d for d in cur if d in common]
            rank_prev = {d: i for i, d in enumerate(p)}
            for i, a in enumerate(c):
                for b in c[i + 1:]:
                    if rank_prev[a] > rank_prev[b]:  # a 在上一圈落后于 b, 本圈超前
                        if any((rid, d, l) in pit_set
                               for d in (a, b) for l in (lap, lap - 1)):
                            continue
                        n += 1
        counts[rid] = n
    return pd.Series(counts, name="overtakes")
