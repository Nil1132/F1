"""Empirical Bayes 统一框架。

所有估计特征共用: estimate = (n * sample_median + k * prior_median) / (n + k)
聚合统一 IQR 清洗后中位数 (1.5×IQR, 样本 < 4 跳过清洗)。
先验只用往年数据, 更新只用本场决策时刻前已发生的数据。
"""
import numpy as np
import pandas as pd


def iqr_median(values, min_n_for_clean: int = 4):
    """IQR 清洗后中位数。返回 (median, n_after_clean); 空输入 → (nan, 0)。"""
    s = pd.Series(values).dropna()
    if len(s) == 0:
        return np.nan, 0
    if len(s) >= min_n_for_clean:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            s = s[(s >= q1 - 1.5 * iqr) & (s <= q3 + 1.5 * iqr)]
    return float(s.median()), int(len(s))


def eb_blend(sample_median, n, prior_median, k):
    """EB 收缩。sample 缺失时退回 prior; prior 也缺失 → nan。"""
    sample_ok = pd.notna(sample_median) and n > 0
    prior_ok = pd.notna(prior_median)
    if sample_ok and prior_ok:
        return (n * sample_median + k * prior_median) / (n + k)
    if prior_ok:
        return prior_median
    if sample_ok:
        return sample_median
    return np.nan


def eb_blend_cols(df: pd.DataFrame, stem: str, k) -> pd.Series:
    """对含 {stem}_prior / {stem}_sample / {stem}_n 三列的 df 向量化混合。"""
    p = df[f"{stem}_prior"]
    s = df[f"{stem}_sample"]
    n = df[f"{stem}_n"].fillna(0)
    out = (n * s.fillna(0) + k * p.fillna(0)) / (n + k)
    both = s.notna() & p.notna() & (n > 0)
    out = out.where(both, p.where(p.notna(), s))
    return out
