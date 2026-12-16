"""Residual income model (RIM) valuation functions. ROE is an input; nothing here estimates it.

All per-share quantities use common-share BPS and the common-share close (same share basis).
no-growth   : V = BPS + BPS*(ROE-Ke)/Ke = BPS*ROE/Ke
persistence : V = BPS + BPS*(ROE-Ke)*w/(1+Ke-w)      (Ohlson-style abnormal-earnings fade, 0<=w<1)
growth      : V = BPS + BPS*(ROE-Ke)/(Ke-g)           (requires Ke>g)
Invalid inputs (BPS<=0, missing, Ke<=0, Ke<=g for growth) yield NaN, never a substitute value.
A negative formula value is floored at 0 (limited liability) and flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_OMEGA = 0.62  # documented parameter (abnormal-earnings persistence from Dechow-Hutton-Sloan 1999)


def _valid(bps, ke):
    return (bps > 0) & (ke > 0)


def rim_no_growth(bps, roe, ke):
    bps, roe, ke = (np.asarray(x, float) for x in (bps, roe, ke))
    return np.where(_valid(bps, ke), bps + bps * (roe - ke) / ke, np.nan)


def rim_persistence(bps, roe, ke, omega=DEFAULT_OMEGA):
    bps, roe, ke = (np.asarray(x, float) for x in (bps, roe, ke))
    if not 0 <= omega < 1:
        raise ValueError("omega must satisfy 0 <= omega < 1")
    return np.where(_valid(bps, ke), bps + bps * (roe - ke) * omega / (1 + ke - omega), np.nan)


def rim_growth(bps, roe, ke, g):
    bps, roe, ke, g = (np.asarray(x, float) for x in (bps, roe, ke, g))
    ok = _valid(bps, ke) & (ke > g)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, bps + bps * (roe - ke) / (ke - g), np.nan)


def compute_rim(df: pd.DataFrame, roe_col: str, bps_col: str = "bps_krw", ke_col: str = "ke",
                price_col: str = "close", omega: float = DEFAULT_OMEGA, g: float | None = None) -> pd.DataFrame:
    for c in (roe_col, bps_col, ke_col, price_col):
        if c not in df.columns:
            raise ValueError(f"missing column {c}")
    out = df.copy()
    bps, roe, ke = out[bps_col].astype(float), out[roe_col].astype(float), out[ke_col].astype(float)
    out["rim_flag_bps_nonpositive"] = bps.notna() & (bps <= 0)
    out["rim_flag_roe_missing"] = roe.isna()
    out["rim_flag_ke_invalid"] = ke.isna() | (ke <= 0)
    variants = {"nogrowth": rim_no_growth(bps, roe, ke), "persist": rim_persistence(bps, roe, ke, omega)}
    if g is not None:
        variants["growth"] = rim_growth(bps, roe, ke, g)
        out["rim_flag_ke_le_g"] = ke.notna() & (ke <= g)
    price = out[price_col].astype(float).where(lambda s: s > 0)
    for name, v in variants.items():
        v = pd.Series(v, index=out.index)
        out[f"rim_{name}_negative"] = v < 0
        v = v.clip(lower=0)
        out[f"fair_value_{name}"] = v
        out[f"undervaluation_{name}"] = (v - price) / price
        out[f"price_to_value_{name}"] = price / v.where(v > 0)
    return out


def sustainable_growth(roe, retention, cap: float = 0.05):
    """g = ROE x retention, bounded to [0, cap]. Same signature as payout.sustainable_growth
    (local fallback; the runner prefers payout.py's version when it exists). NaN if an input is NaN."""
    g = np.asarray(roe, float) * np.asarray(retention, float)
    return np.clip(g, 0.0, cap)
