"""Independent re-computation of the PR #111 RIM results (STEP 31). Does not import src.preprocessing.rim.

Standard RIM with forward residual income RI1 = (ROE - Ke) x BPS valued in perpetuity:
  no-growth   V = BPS + RI1 / Ke                       (= BPS x ROE / Ke)
  persistence V = BPS + RI1 x w / (1 + Ke - w)         (Ohlson 1995 linear information dynamics, w = 0.62)
  growth      V = BPS + RI1 / (Ke - g), Ke > g         (Gordon growth of residual income)
PR #111 conventions: g = min(ROE x retention, 5%) as stored (no floor at 0, although rim.py and the STEP 31
README describe [0, 5%]; with ROE < 0 both choices give V <= 0, floored to 0, so outputs are identical),
negative V floored to 0, undervaluation = (V - close) / close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["dt", "market", "code"]
OMEGA, G_CAP, KE_CAP = 0.62, 0.05, 0.30
MODELS = ("nogrowth", "persist", "growth")


def recompute(d: pd.DataFrame, ke=None, omega=OMEGA, cap=G_CAP, floor=None) -> pd.DataFrame:
    bps, roe, close = (d[c].astype(float).to_numpy() for c in ("bps_krw", "roe", "close"))
    ke = d.ke.astype(float).to_numpy() if ke is None else np.asarray(ke, float)
    g = np.clip(roe * d.retention_treated.astype(float).to_numpy(), floor, cap)
    ok = np.isfinite(bps) & (bps > 0) & np.isfinite(roe) & np.isfinite(ke) & (ke > 0)
    ri = (roe - ke) * bps
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = dict(nogrowth=np.where(ok, bps + ri / ke, np.nan),
                   persist=np.where(ok, bps + ri * omega / (1 + ke - omega), np.nan),
                   growth=np.where(ok & np.isfinite(g) & (ke > g), bps + ri / (ke - g), np.nan))
    out = pd.DataFrame({"g": g}, index=d.index)
    price = np.where(close > 0, close, np.nan)
    for m, v in raw.items():
        out[f"negative_{m}"] = v < 0
        v = np.where(np.isnan(v), np.nan, np.maximum(v, 0))
        out[f"fair_{m}"] = v
        out[f"under_{m}"] = (v - price) / price
    return out


def recompute_ke(d: pd.DataFrame) -> np.ndarray:
    raw = d.rf.astype(float) + d.beta_for_ke.astype(float) * d.erp.astype(float)
    return raw.clip(lower=d.rf.astype(float)).clip(upper=KE_CAP).to_numpy()


def _agree(a, b, rtol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    same_presence = np.isfinite(a) == np.isfinite(b)
    close = np.isclose(a, b, rtol=rtol, atol=1e-9)
    return same_presence & (~both | close)


def formula_checks(d: pd.DataFrame, version: str) -> pd.DataFrame:
    """Row counts where the stored value and the independent value disagree (presence or value)."""
    r = recompute(d)
    rows = [dict(version=version, check="key_duplicates", model="all", rows=len(d),
                 computed=int(d.duplicated(KEYS).sum()), mismatches=int(d.duplicated(KEYS).sum()))]
    ke = recompute_ke(d)
    rows.append(dict(version=version, check="ke_capm_recompute", model="all", rows=len(d),
                     computed=int(np.isfinite(d.ke).sum()), mismatches=int((~_agree(d.ke, ke)).sum())))
    rows.append(dict(version=version, check="growth_g_recompute", model="growth", rows=len(d),
                     computed=int(d.growth_g.notna().sum()), mismatches=int((~_agree(d.growth_g, r.g)).sum())))
    floored = recompute(d, floor=0.0)
    rows.append(dict(version=version, check="growth_g_floor0_changes_value", model="growth", rows=len(d),
                     computed=int((r.g < 0).sum()), mismatches=int((~_agree(r.fair_growth, floored.fair_growth)).sum())))
    for m in MODELS:
        for kind, stored, mine in (("fair_value", f"fair_value_{m}", f"fair_{m}"),
                                   ("undervaluation", f"undervaluation_{m}", f"under_{m}")):
            rows.append(dict(version=version, check=f"{kind}_recompute", model=m, rows=len(d),
                             computed=int(d[stored].notna().sum()), mismatches=int((~_agree(d[stored], r[mine])).sum())))
        u = d[f"undervaluation_{m}"].astype(float)
        rows.append(dict(version=version, check="nonfinite_undervaluation", model=m, rows=len(d),
                         computed=int(u.notna().sum()), mismatches=int(np.isinf(u).sum())))
        rows.append(dict(version=version, check="negative_value_floored", model=m, rows=len(d),
                         computed=int(d[f"rim_{m}_negative"].sum()), mismatches=0))
    rows.append(dict(version=version, check="growth_ke_le_g_flag", model="growth", rows=len(d),
                     computed=int(d.rim_flag_ke_le_g.sum()),
                     mismatches=int((d.rim_flag_ke_le_g != (d.ke.notna() & (d.ke <= d.growth_g))).sum())))
    return pd.DataFrame(rows)


def growth_difference(orig: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Row-level trace of every growth-RIM row computed in one version but not the other."""
    cols = KEYS + ["ke", "growth_g", "roe", "bps_krw", "retention_treated", "close", "erp", "rf", "beta_for_ke",
                   "fair_value_growth", "available_on"]
    m = orig[cols].merge(cur[cols], on=KEYS, suffixes=("_pr111", "_current"), validate="one_to_one")
    lost = m.fair_value_growth_pr111.notna() & m.fair_value_growth_current.isna()
    gained = m.fair_value_growth_pr111.isna() & m.fair_value_growth_current.notna()
    t = m.loc[lost | gained].copy()
    t["direction"] = np.where(lost[lost | gained], "dropped_in_current", "added_in_current")
    same = {c: (t[f"{c}_pr111"].eq(t[f"{c}_current"]) | (t[f"{c}_pr111"].isna() & t[f"{c}_current"].isna()))
            for c in ("growth_g", "roe", "bps_krw", "retention_treated", "close", "beta_for_ke", "rf")}
    t["only_ke_changed"] = np.logical_and.reduce(list(same.values())) & t.ke_pr111.ne(t.ke_current)
    t["spread_pr111"] = t.ke_pr111 - t.growth_g_pr111
    t["spread_current"] = t.ke_current - t.growth_g_current
    t["cause"] = np.select(
        [t.only_ke_changed & t.spread_current.le(0) & t.spread_pr111.gt(0),
         t.only_ke_changed & t.spread_current.gt(0) & t.spread_pr111.le(0)],
        ["ke_fell_below_g_after_ep_recovery", "ke_rose_above_g_after_ep_recovery"], default="other")
    keep = KEYS + ["direction", "cause", "ke_pr111", "ke_current", "growth_g_current", "spread_pr111",
                   "spread_current", "erp_pr111", "erp_current", "roe_current", "retention_treated_current",
                   "fair_value_growth_pr111", "fair_value_growth_current"]
    return t[keep].sort_values(KEYS).reset_index(drop=True)


def spread_sensitivity(d: pd.DataFrame, bump=0.001) -> pd.DataFrame:
    """How far the growth value moves when Ke shifts by +-bump (0.1%p), by Ke - g bucket."""
    ok = d.fair_value_growth.notna()
    x = d.loc[ok]
    spread = x.ke - x.growth_g
    bucket = pd.cut(spread, [0, 0.001, 0.005, 0.01, 0.02, np.inf], right=True,
                    labels=["(0,0.1%p]", "(0.1,0.5%p]", "(0.5,1%p]", "(1,2%p]", ">2%p"])
    base = x.fair_value_growth.to_numpy()
    up = recompute(x, ke=x.ke + bump).fair_growth.to_numpy()
    down = recompute(x, ke=x.ke - bump).fair_growth.to_numpy()
    rows = []
    for b in bucket.cat.categories:
        s = (bucket == b).to_numpy()
        v = np.where(base[s] > 0, base[s], np.nan)
        up_ratio, down_ratio = up[s] / v, down[s] / v
        u = x.undervaluation_growth.to_numpy()[s]
        rows.append(dict(spread_bucket=b, rows=int(s.sum()), share=float(s.mean()),
                         undervaluation_median=float(np.nanmedian(u)) if s.any() else np.nan,
                         undervaluation_p99=float(np.nanquantile(u, .99)) if s.any() else np.nan,
                         undervaluation_gt_10x=int((u > 10).sum()),
                         value_ratio_ke_up_median=float(np.nanmedian(up_ratio)) if s.any() else np.nan,
                         value_ratio_ke_down_median=float(np.nanmedian(down_ratio)) if s.any() else np.nan,
                         ke_down_undefined=int(np.isnan(down[s]).sum()),
                         sign_flip_ke_down=int(((down[s] - x.close.to_numpy()[s]) * (base[s] - x.close.to_numpy()[s]) < 0).sum())))
    return pd.DataFrame(rows)


def supplement(cur: pd.DataFrame, pit_unproven: pd.Series, bps_corrected=None, bump=0.001,
               unstable_spread=0.001) -> pd.DataFrame:
    """STEP 37 additions next to the PR #111 RIM (which stays unchanged); one row per security-month.

    - value_price_ratio_*: V / close before the 0 floor; keeps the order of loss firms that the floor ties at -1
    - undervaluation_*_1mp: 1 - close / V for V > 0, the definition used by the relative valuation
    - growth_spread, growth_value_ratio_ke_up: Ke - g and V(Ke + 0.1%p) / V; growth_unstable: Ke - g <= 0.1%p,
      the threshold PR #111 already reports
    - *_bps_fixed: the three RIM values with the STEP 37 BPS (KRX BPS where STEP 31 was off by >= 10x)
    - roe_pit_unproven: ROE with no availability date anywhere (STEP 30 baseline); *_pit_strict drops them
    """
    out = cur[KEYS].copy()
    price = cur.close.where(cur.close > 0)
    ri = (cur.roe - cur.ke) * cur.bps_krw
    ok = cur.bps_krw.gt(0) & cur.ke.gt(0) & cur.roe.notna()
    raw = dict(nogrowth=(cur.bps_krw + ri / cur.ke).where(ok),
               persist=(cur.bps_krw + ri * OMEGA / (1 + cur.ke - OMEGA)).where(ok),
               growth=(cur.bps_krw + ri / (cur.ke - cur.growth_g)).where(ok & cur.ke.gt(cur.growth_g)))
    for m, v in raw.items():
        out[f"value_price_ratio_{m}"] = v / price
        fv = cur[f"fair_value_{m}"]
        out[f"undervaluation_{m}_1mp"] = (1 - price / fv).where(fv > 0)
    out["growth_spread"] = (cur.ke - cur.growth_g).where(cur.fair_value_growth.notna())
    up = recompute(cur, ke=cur.ke + bump).fair_growth
    out["growth_value_ratio_ke_up"] = (up / cur.fair_value_growth.where(cur.fair_value_growth > 0)).to_numpy()
    out["growth_unstable"] = out.growth_spread.le(unstable_spread)
    out["roe_pit_unproven"] = pit_unproven.to_numpy()
    for m in MODELS:
        out[f"undervaluation_{m}_pit_strict"] = cur[f"undervaluation_{m}"].where(~out.roe_pit_unproven)
    if bps_corrected is not None:
        fixed = cur.assign(bps_krw=np.asarray(bps_corrected, float), growth_g=cur.growth_g)
        r = recompute(fixed)
        # keep PR #111's stored g (negative for loss firms); recompute() would floor nothing here
        g_ok = fixed.ke.gt(fixed.growth_g)
        ri = (fixed.roe - fixed.ke) * fixed.bps_krw
        ok = fixed.bps_krw.gt(0) & fixed.ke.gt(0) & fixed.roe.notna()
        growth = (fixed.bps_krw + ri / (fixed.ke - fixed.growth_g)).where(ok & g_ok).clip(lower=0)
        for m, v in (("nogrowth", r.fair_nogrowth), ("persist", r.fair_persist), ("growth", growth)):
            out[f"fair_value_{m}_bps_fixed"] = np.asarray(v, float)
            out[f"undervaluation_{m}_bps_fixed"] = (out[f"fair_value_{m}_bps_fixed"] - price) / price
        out["bps_corrected_to_krx"] = ~np.isclose(fixed.bps_krw, cur.bps_krw, equal_nan=True)
    return out
