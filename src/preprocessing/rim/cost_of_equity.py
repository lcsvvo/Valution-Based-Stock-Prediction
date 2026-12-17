"""Cost of equity Ke = Rf + beta * ERP (CAPM), two market-consistent variants.

kospi_scale : ERP of the KOSPI scope x KOSPI-scale beta, for every stock. One ERP estimate and
              one benchmark (KOSPI) for all stocks; KOSDAQ systematic risk enters through
              beta_kosdaq_on_kospi. Default primary.
own_market  : ERP of the stock's own market x beta vs own index. Internally consistent per
              index, but ERP(KOSDAQ) is a noisy small-index estimate and Ke levels are not
              comparable across markets.
Rf is taken from the ERP table (same dt, same rf_tenor) so ERP and Rf share a definition.

Guards (Ke must exceed Rf for RIM to be defined): Ke is floored at Rf + floor_spread (default 0: CAPM with non-negative beta gives Ke >= Rf) and capped
at cap; floored/capped rows are flagged, never dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ERP_COLUMNS = ["dt", "market_scope", "method", "rf_tenor", "rf", "expected_market_return", "erp", "is_primary", "n_firms"]
METHODS = ("kospi_scale", "own_market")


def primary_erp(erp: pd.DataFrame, rf_tenor: str = "10y") -> pd.DataFrame:
    missing = [c for c in ERP_COLUMNS if c not in erp.columns]
    if missing:
        raise ValueError(f"ERP table missing columns: {missing}")
    p = erp[(erp["rf_tenor"] == rf_tenor) & erp["is_primary"].astype(bool)]
    dup = p.duplicated(["dt", "market_scope"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicated primary ERP rows per (dt, market_scope)")
    return p[["dt", "market_scope", "rf", "erp", "method"]]


def apply_guard(ke_raw: pd.Series, rf: pd.Series, floor_spread: float, cap: float):
    floor = rf + floor_spread
    ke = ke_raw.clip(lower=floor).clip(upper=cap)
    floored = ke_raw.notna() & (ke_raw < floor)
    capped = ke_raw.notna() & (ke_raw > cap)
    return ke, floored, capped


def compute_ke(stocks: pd.DataFrame, erp: pd.DataFrame, primary: str = "kospi_scale",
               floor_spread: float = 0.0, cap: float = 0.30, rf_tenor: str = "10y") -> pd.DataFrame:
    """stocks: dt, market, code, beta_own_index, beta_kospi_scale. Returns stocks + Ke columns."""
    if primary not in METHODS:
        raise ValueError(f"primary must be one of {METHODS}")
    for c in ["dt", "market", "code", "beta_own_index", "beta_kospi_scale"]:
        if c not in stocks.columns:
            raise ValueError(f"stocks missing column {c}")
    pe = primary_erp(erp, rf_tenor)
    kospi = pe[pe["market_scope"] == "KOSPI"].rename(columns={"rf": "rf_kospi", "erp": "erp_kospi"})[["dt", "rf_kospi", "erp_kospi"]]
    own = pe[pe["market_scope"].isin(["KOSPI", "KOSDAQ"])].rename(columns={"market_scope": "market", "rf": "rf_own", "erp": "erp_own"})[["dt", "market", "rf_own", "erp_own"]]
    out = stocks.merge(kospi, on="dt", how="left").merge(own, on=["dt", "market"], how="left")
    for m, beta, erp_c, rf_c in [("kospi_scale", "beta_kospi_scale", "erp_kospi", "rf_kospi"), ("own_market", "beta_own_index", "erp_own", "rf_own")]:
        raw = out[rf_c] + out[beta] * out[erp_c]
        ke, fl, cp = apply_guard(raw, out[rf_c], floor_spread, cap)
        out[f"ke_{m}_raw"], out[f"ke_{m}"], out[f"ke_{m}_floored"], out[f"ke_{m}_capped"] = raw, ke, fl, cp
    sel = primary
    out["rf"] = out["rf_kospi"] if sel == "kospi_scale" else out["rf_own"]
    out["erp"] = out["erp_kospi"] if sel == "kospi_scale" else out["erp_own"]
    out["beta_for_ke"] = out["beta_kospi_scale"] if sel == "kospi_scale" else out["beta_own_index"]
    out["ke"] = out[f"ke_{sel}"]
    out["ke_floored"], out["ke_capped"] = out[f"ke_{sel}_floored"], out[f"ke_{sel}_capped"]
    out["ke_method"] = np.where(out["ke"].notna(), f"capm_{sel}_{rf_tenor}", "missing")
    out["ke_flag"] = np.select([out["ke"].isna(), out["ke_floored"], out["ke_capped"]], ["missing_input", "floored", "capped"], default="ok")
    return out
