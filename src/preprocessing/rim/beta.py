"""Beta preparation for RIM cost of equity (PIT, no row dropping).

Treatment of beta_252d (estimated vs the stock's own market index):
1. Winsorise raw beta at the same-month, same-market cross-sectional 1%/99% quantiles
   (uses only information of month dt; negative / extreme betas are kept but bounded).
2. Blume adjustment: beta_adj = 0.67 * beta_w + 0.33. Chosen over Vasicek because
   Vasicek needs a per-stock standard error, which the panel does not provide; Blume has
   fixed, sample-independent weights and therefore no look-ahead parameter.
3. Missing beta (listing history < 180 pairs, no verified returns) is filled with the
   same-month median adjusted beta of industry peers (industry known at dt, same market,
   >= min_peers measured peers), then the same-month market median. beta_source records it.
4. KOSPI-scale beta: beta_kospi_scale = beta_own_index * beta_kosdaq_on_kospi for KOSDAQ
   stocks (single-factor chain approximation beta_i,KOSPI ~ beta_i,KOSDAQ * beta_KOSDAQ,KOSPI,
   exact only if stock residuals are uncorrelated with the KOSPI index). KOSPI stocks unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BLUME_WEIGHT = 0.67
BLUME_PRIOR = 0.33
KEYS = ["dt", "market", "code"]
REQUIRED = KEYS + ["beta_252d", "beta_observations", "beta_missing_reason", "industry_raw", "industry_available_on"]


def winsorise_cross_section(beta: pd.Series, groups: list[pd.Series], lower=0.01, upper=0.99) -> pd.Series:
    g = beta.groupby(groups)
    lo, hi = g.transform(lambda s: s.quantile(lower)), g.transform(lambda s: s.quantile(upper))
    return beta.clip(lower=lo, upper=hi)


def blume(beta: pd.Series) -> pd.Series:
    return BLUME_WEIGHT * beta + BLUME_PRIOR


def prepare_beta(panel: pd.DataFrame, market_beta: pd.DataFrame | None = None,
                 min_peers: int = 5, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in panel.columns]
    if missing:
        raise ValueError(f"beta input missing columns: {missing}")
    out = panel[REQUIRED].copy().reset_index(drop=True)
    out = out.rename(columns={"beta_252d": "beta_raw"})
    out["beta_negative_raw"] = out["beta_raw"] < 0
    out["beta_winsorised"] = winsorise_cross_section(out["beta_raw"], [out["dt"], out["market"]], lower, upper)
    out["beta_winsor_clipped"] = out["beta_raw"].notna() & (out["beta_winsorised"] != out["beta_raw"])
    out["beta_adj_measured"] = blume(out["beta_winsorised"])
    # PIT industry: only industry information available on or before dt
    industry = out["industry_raw"].where(out["industry_available_on"] <= out["dt"])
    out["industry_pit"] = industry
    grp_i = [out["dt"], out["market"], industry]
    ind_med = out["beta_adj_measured"].groupby(grp_i).transform("median")
    ind_n = out["beta_adj_measured"].groupby(grp_i).transform("count")
    mkt_med = out["beta_adj_measured"].groupby([out["dt"], out["market"]]).transform("median")
    measured = out["beta_adj_measured"].notna()
    use_ind = ~measured & industry.notna() & (ind_n >= min_peers) & ind_med.notna()
    use_mkt = ~measured & ~use_ind & mkt_med.notna()
    out["beta_own_index"] = out["beta_adj_measured"].where(measured, np.where(use_ind, ind_med, np.where(use_mkt, mkt_med, np.nan)))
    out["beta_source"] = np.select([measured, use_ind, use_mkt], ["measured", "industry_median", "market_median"], default="missing")
    out["beta_low_obs"] = out["beta_observations"].fillna(0) < 252
    if market_beta is not None:
        mb = market_beta[["dt", "beta_kosdaq_on_kospi"]].drop_duplicates("dt")
        out = out.merge(mb, on="dt", how="left")
        scale = np.where(out["market"] == "KOSDAQ", out["beta_kosdaq_on_kospi"], 1.0)
        out["beta_kospi_scale"] = out["beta_own_index"] * scale
    else:
        out["beta_kosdaq_on_kospi"] = np.nan
        out["beta_kospi_scale"] = np.nan
    return out.drop(columns=["industry_available_on"])


def beta_diagnostics(beta: pd.DataFrame, market_cap: pd.Series | None = None) -> pd.DataFrame:
    """Long table: negative/extreme raw beta by observation count, market, size tercile."""
    rows = []
    b = beta.assign(obs_bin=pd.cut(beta["beta_observations"], [-1, 0, 179, 251, 252], labels=["0", "1-179", "180-251", "252"]))
    for scope, key in [("overall", None), ("market", "market"), ("obs_bin", "obs_bin")]:
        groups = [("all", b)] if key is None else b.groupby(key, observed=True)
        for k, g in groups:
            r = g["beta_raw"].dropna()
            rows.append(dict(scope=scope, key=str(k), n_rows=len(g), n_raw=len(r),
                             negative_share=float((r < 0).mean()) if len(r) else np.nan,
                             p01=r.quantile(.01), median=r.median(), p99=r.quantile(.99),
                             winsor_clipped_share=float(g["beta_winsor_clipped"].mean()),
                             filled_share=float((g["beta_source"] != "measured").mean())))
    if market_cap is not None:
        q = pd.qcut(market_cap.rank(method="first"), 3, labels=["small", "mid", "large"])
        for k, g in b.groupby(q, observed=True):
            r = g["beta_raw"].dropna()
            rows.append(dict(scope="size_tercile", key=str(k), n_rows=len(g), n_raw=len(r),
                             negative_share=float((r < 0).mean()), p01=r.quantile(.01), median=r.median(),
                             p99=r.quantile(.99), winsor_clipped_share=float(g["beta_winsor_clipped"].mean()),
                             filled_share=float((g["beta_source"] != "measured").mean())))
    return pd.DataFrame(rows)
