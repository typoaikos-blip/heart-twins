"""Drift statistics used by the monitoring simulation and the tests."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

PSI_ALERT = 0.2      # common rule of thumb: <0.1 stable, 0.1-0.2 moderate, >0.2 significant
KS_ALPHA = 0.01


def psi_numeric(ref, cur, bins: int = 5, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins from the reference; missing values get their own bin."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    r, c = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    rp = np.r_[np.histogram(r, edges)[0], np.isnan(ref).sum()] / len(ref)
    cp = np.r_[np.histogram(c, edges)[0], np.isnan(cur).sum()] / len(cur)
    rp, cp = np.clip(rp, eps, None), np.clip(cp, eps, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def psi_categorical(ref, cur, eps: float = 1e-4) -> float:
    ref, cur = np.asarray(ref).astype(str), np.asarray(cur).astype(str)
    levels = np.union1d(np.unique(ref), np.unique(cur))
    rp = np.clip(np.array([(ref == lv).mean() for lv in levels]), eps, None)
    cp = np.clip(np.array([(cur == lv).mean() for lv in levels]), eps, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def ks_pvalue(ref, cur) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    return float(ks_2samp(ref[~np.isnan(ref)], cur[~np.isnan(cur)]).pvalue)
