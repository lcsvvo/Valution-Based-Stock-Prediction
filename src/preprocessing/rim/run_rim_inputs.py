"""Build RIM inputs (beta, Rf, ERP, Ke, BPS) and optionally the RIM valuation.

python -m src.preprocessing.rim.run_rim_inputs [--roe-column roe_verified_ratio] [--ke-primary kospi_scale|own_market]
       [--omega 0.62] [--growth-cap 0.05] [--floor-spread 0.0] [--ke-cap 0.30]
Requires: data/processed/31_rim_inputs/{erp_monthly,market_beta_monthly,bps_monthly}.parquet.
Optional: payout_monthly.parquet (retention_treated) -> constant-growth RIM with g = ROE*retention (capped).
"""
from __future__ import annotations

import argparse
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.rim.beta import beta_diagnostics, prepare_beta
from src.preprocessing.rim.cost_of_equity import compute_ke
from src.preprocessing.rim.rim import compute_rim, sustainable_growth as local_growth

PANEL = "data/processed/30_integrated_financial_features/opendart_statement_scope_final/*/year=*/valuation_pit_panel.parquet"
OUT = Path("data/processed/31_rim_inputs")
TABLES = Path("outputs/31_rim_inputs/tables")
KEYS = ["dt", "market", "code"]


def need(name: str) -> pd.DataFrame:
    p = OUT / name
    if not p.exists():
        raise FileNotFoundError(f"required input missing: {p} (produced by the ERP/market-beta/BPS steps)")
    return pd.read_parquet(p)


def load_panel(roe_column: str | None) -> pd.DataFrame:
    cols = KEYS + ["close", "observed_eligible", "beta_252d", "beta_observations", "beta_missing_reason",
                   "industry_raw", "industry_available_on", "market_cap_krw", "risk_free_rate"]
    if roe_column:
        cols.append(roe_column)
    files = sorted(glob.glob(PANEL))
    if not files:
        raise FileNotFoundError(f"panel not found: {PANEL}")
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return d[d["observed_eligible"] == True].drop(columns="observed_eligible").reset_index(drop=True)  # noqa: E712


def missing_rates(df: pd.DataFrame, metrics: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    year = df["dt"].dt.year
    for m, ok in metrics.items():
        miss = ~ok
        for scope, key in [("overall", None), ("year", year), ("market", df["market"])]:
            g = miss.groupby(np.zeros(len(df)) if key is None else key)
            for k, s in g:
                rows.append(dict(metric=m, scope=scope, key="all" if key is None else str(k), n=len(s), missing_rate=float(s.mean())))
    return pd.DataFrame(rows)


def ke_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ("kospi_scale", "own_market"):
        for scope, groups in [("overall", [("all", df)]), *[("market", [(k, g)]) for k, g in df.groupby("market")]]:
            for k, g in groups:
                for stage in ("raw", "final"):
                    s = g[f"ke_{m}_raw" if stage == "raw" else f"ke_{m}"].dropna()
                    rows.append(dict(method=m, stage=stage, scope=scope, key=k, n=len(s), mean=s.mean(), std=s.std(),
                                     min=s.min(), p01=s.quantile(.01), p05=s.quantile(.05), median=s.median(),
                                     p95=s.quantile(.95), p99=s.quantile(.99), max=s.max(),
                                     share_le_rf=float((g.loc[s.index, f"ke_{m}_raw"] <= g.loc[s.index, "rf_kospi"]).mean()) if len(s) else np.nan,
                                     share_floored=float(g[f"ke_{m}_floored"].mean()), share_capped=float(g[f"ke_{m}_capped"].mean())))
    return pd.DataFrame(rows)


def growth_function():
    try:
        from src.preprocessing.rim.payout import sustainable_growth
        return sustainable_growth
    except ImportError:
        return local_growth


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roe-column", default=None, help="panel ROE column to value with; default: ROE left to be joined")
    ap.add_argument("--ke-primary", default="kospi_scale", choices=["kospi_scale", "own_market"])
    ap.add_argument("--omega", type=float, default=0.62)
    ap.add_argument("--growth-cap", type=float, default=0.05)
    ap.add_argument("--floor-spread", type=float, default=0.0)
    ap.add_argument("--ke-cap", type=float, default=0.30)
    a = ap.parse_args(argv)
    erp, mbeta, bps = need("erp_monthly.parquet"), need("market_beta_monthly.parquet"), need("bps_monthly.parquet")
    TABLES.mkdir(parents=True, exist_ok=True)
    panel = load_panel(a.roe_column)
    beta = prepare_beta(panel, mbeta)
    beta.drop(columns=["industry_pit"]).to_parquet(OUT / "beta_monthly.parquet", index=False)
    beta_diagnostics(beta, panel["market_cap_krw"]).to_csv(TABLES / "beta_diagnostics.csv", index=False)
    ke = compute_ke(beta[KEYS + ["beta_own_index", "beta_kospi_scale", "beta_source", "beta_raw", "beta_negative_raw", "beta_low_obs"]],
                    erp, a.ke_primary, a.floor_spread, a.ke_cap)
    df = ke.merge(panel[KEYS + ["close"] + ([a.roe_column] if a.roe_column else [])], on=KEYS, how="left")
    bcols = [c for c in ["bps_krw", "bps_source", "bps_flag"] if c in bps.columns]
    df = df.merge(bps[KEYS + bcols], on=KEYS, how="left", validate="one_to_one")
    pf = OUT / "payout_monthly.parquet"
    if pf.exists():
        df = df.merge(pd.read_parquet(pf)[KEYS + ["retention_treated"]], on=KEYS, how="left")
    else:
        warnings.warn(f"{pf} not found: retention_treated left empty, growth RIM skipped")
        df["retention_treated"] = np.nan
    df["roe"] = df[a.roe_column] if a.roe_column else np.nan
    df["roe_source"] = a.roe_column if a.roe_column else "pending_join"
    ready = df["ke"].notna() & (df["ke"] > 0) & (df["bps_krw"] > 0) & df["close"].gt(0)
    if a.roe_column:
        ready &= df["roe"].notna()
    df["rim_ready"] = ready
    df = df.drop(columns=[a.roe_column] if a.roe_column and a.roe_column != "roe" else [])
    df.to_parquet(OUT / "rim_inputs_monthly.parquet", index=False)
    metrics = {"erp": df["erp"].notna(), "ke": df["ke"].notna(), "bps": df["bps_krw"].notna() & (df["bps_krw"] > 0),
               "beta": df["beta_for_ke"].notna(), "rf": df["rf"].notna(), "retention": df["retention_treated"].notna(),
               "rim_ready": df["rim_ready"]}
    missing_rates(df, metrics).to_csv(TABLES / "rim_input_missing_rates.csv", index=False)
    ke_distribution(df).to_csv(TABLES / "ke_distribution.csv", index=False)
    if a.roe_column:
        val = compute_rim(df, "roe", omega=a.omega)
        if df["retention_treated"].notna().any():
            g = pd.Series(growth_function()(df["roe"], df["retention_treated"], a.growth_cap), index=df.index)
            gv = compute_rim(df.assign(g=g), "roe", g=g, omega=a.omega)
            for c in [c for c in gv.columns if c.endswith("_growth") or c == "rim_flag_ke_le_g"]:
                val[c] = gv[c]
            val["growth_g"] = g
        val.to_parquet(OUT / "rim_valuation_monthly.parquet", index=False)
    print(f"rows={len(df)} rim_ready={df['rim_ready'].mean():.4f} ke_missing={df['ke'].isna().mean():.4f}")


if __name__ == "__main__":
    main()
