"""Point-in-time equity risk premium (ERP) series for the RIM pipeline.

Run: python -m src.preprocessing.rim.erp

Every value at month-end t uses only data observable on or before t.
ERP is a decimal (0.06 = 6%); expected_market_return = rf + erp.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
INDEX_PATH = ROOT / "data/processed/05_data_collection/run_20261204_190320_742594/prior/market_indices.parquet"
RF_PATH = ROOT / "data/processed/ecos/risk_free_rate_daily.csv"
PANEL_GLOB = "data/processed/30_integrated_financial_features/opendart_statement_scope_final/*/year=*/valuation_pit_panel.parquet"
DIVIDEND_PATH = ROOT / "data/processed/16_corporate_actions/cash_dividends.parquet"
OUT_DATA = ROOT / "data/processed/31_rim_inputs"
OUT_TABLES = ROOT / "outputs/31_rim_inputs/tables"
OUT_FIGURES = ROOT / "outputs/31_rim_inputs/figures"

SCOPES = ("KOSPI", "KOSDAQ", "ALL")
PANEL_COLUMNS = [
    "dt", "market", "code", "observed_eligible", "market_cap_krw", "krx_listed_shares",
    "earnings_yield_ttm", "per", "roe_verified_ratio", "pbr_with_supplement", "financial_available_on",
    "per_linked_financial_available_on",
]
MIN_FIRMS = 100  # minimum firms with usable earnings for a raw implied observation
MIN_COVERAGE = 0.30  # minimum share of scope market cap covered by usable earnings
WINSOR = (0.01, 0.99)  # cross-sectional winsorisation of firm-level yields (per month-end)
SMOOTH_MONTHS = 12
ROLLING_MONTHS = 60
BETA_WINDOW = 252
CARRY_DAYS = 366  # max age of a carried-forward earnings observation
SENSITIVITY_FLOOR = 0.03  # only for the labelled sensitivity method, never the primary
PRIMARY_METHOD = "implied_ey_lf_smooth12"
FLOOR_METHOD = "implied_ey_lf_smooth12_floor3"
FALLBACK_METHOD = "historical_fallback"


# --------------------------------------------------------------------------- inputs
def load_indices(path: Path = INDEX_PATH) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["date", "close", "market"])
    d["date"] = pd.to_datetime(d["date"])
    return d.pivot(index="date", columns="market", values="close").sort_index()


def load_risk_free(path: Path = RF_PATH) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").set_index("date")
    return d[["treasury_3y_rate", "treasury_10y_rate"]].rename(columns={"treasury_3y_rate": "3y", "treasury_10y_rate": "10y"})


def load_panel(root: Path = ROOT, *, paths=None) -> pd.DataFrame:
    files = sorted(root.glob(PANEL_GLOB)) if paths is None else paths
    if not files:
        raise FileNotFoundError(PANEL_GLOB)
    d = pd.concat([pd.read_parquet(f, columns=PANEL_COLUMNS) for f in files], ignore_index=True)
    d = d[d["observed_eligible"].astype(bool)].copy()
    d["dt"] = pd.to_datetime(d["dt"]).astype("datetime64[ns]")
    # safeguard: drop financial values whose availability date is after the observation date
    late = d["financial_available_on"].notna() & (pd.to_datetime(d["financial_available_on"]) > d["dt"])
    late |= d["per_linked_financial_available_on"].notna() & (pd.to_datetime(d["per_linked_financial_available_on"]) > d["dt"])
    for c in ("earnings_yield_ttm", "per", "roe_verified_ratio"):
        d.loc[late, c] = np.nan
    return d.drop(columns="per_linked_financial_available_on")


def add_carry_forward_earnings(panel: pd.DataFrame, max_days: int = CARRY_DAYS, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ey_used / ey_source ('fresh', 'filing' or 'carry').

    fresh: earnings_yield_ttm, else 1/per (per>0), observable at dt.
    filing / dart_q3_2013 (2013 Q3 originals from OpenDART document.xml): where fresh is missing, latest filing-based TTM net income (earnings_history, available_on <= dt, at most
    ~18 months past its period end) / market cap at dt. Consolidated parent NI preferred, separate NI otherwise
    (recorded in earnings_history.basis).
    carry: last fresh total TTM earnings E_obs = ey*mcap at the firm's last observation (<= dt, at most
    `max_days` old) divided by current market cap, i.e. E/P_t = E_obs / mcap_t (split-robust).
    """
    d = panel.sort_values(["code", "dt"]).copy()
    fresh = d["earnings_yield_ttm"].where(np.isfinite(d["earnings_yield_ttm"]))
    fresh = fresh.fillna((1.0 / d["per"]).where(d["per"] > 0))
    ok = fresh.notna() & (d["market_cap_krw"] > 0)
    d["_e_obs"] = (fresh * d["market_cap_krw"]).where(ok)
    d["_obs_dt"] = d["dt"].where(ok)
    if "ey_uses_issuer_cap" in d:
        # Issuer E/P is usable at this month-end, but the common class alone
        # cannot supply a comparable denominator in a later month's carry.
        d["_e_obs"] = d["_e_obs"].mask(d["ey_uses_issuer_cap"])
    g = d.groupby("code", sort=False)
    e_ff, dt_ff = g["_e_obs"].ffill(), g["_obs_dt"].ffill()
    age = (d["dt"] - dt_ff).dt.days
    carry = fresh.isna() & e_ff.notna() & (age <= max_days) & (d["market_cap_krw"] > 0)
    if "ey_uses_issuer_cap" in d:
        last_basis = d["ey_uses_issuer_cap"].where(ok).groupby(d["code"]).ffill()
        carry &= ~last_basis.eq(True)
    d["ey_used"] = fresh.where(ok)
    d["ey_source"] = np.where(ok, "fresh", None)
    use_filing = pd.Series(False, index=d.index)
    if hist is not None and len(hist):
        from src.preprocessing.rim.earnings_history import ttm_asof
        cand = d[~ok & (d["market_cap_krw"] > 0)]
        t = ttm_asof(hist, cand["code"].to_numpy(), cand["dt"].to_numpy())
        t.index = cand.index
        use_filing = pd.Series(False, index=d.index)
        use_filing.loc[cand.index] = t["ttm_net_income"].notna().to_numpy()
        d.loc[use_filing, "ey_used"] = t.loc[use_filing[use_filing].index, "ttm_net_income"] / d.loc[use_filing, "market_cap_krw"]
        d.loc[use_filing, "ey_source"] = np.where(t.loc[use_filing[use_filing].index, "source"] == "dart_q3_2013", "dart_q3_2013", "filing")
    carry = carry & ~use_filing
    d.loc[carry, "ey_used"] = e_ff[carry] / d.loc[carry, "market_cap_krw"]
    d.loc[carry, "ey_source"] = "carry"
    return d.drop(columns=["_e_obs", "_obs_dt"]).sort_index()


def load_earnings_history(path: Path = OUT_DATA / "earnings_history.parquet", calendar=None, *,
                          q3_path: Path = OUT_DATA / "earnings_2013q3.parquet") -> pd.DataFrame | None:
    """Filing-based PIT TTM net income (python -m src.preprocessing.rim.earnings_history); None if not built."""
    if not path.exists():
        return None
    h = pd.read_parquet(path)
    q3 = q3_path
    if q3.exists():
        from src.preprocessing.rim.earnings_history import ttm_from_q3_2013
        h = pd.concat([h, ttm_from_q3_2013(pd.read_parquet(q3), calendar)], ignore_index=True)
    return h


def load_dividends(path: Path = DIVIDEND_PATH) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["stock_code", "cash_dividend_per_share", "cash_payment_date", "mapping_status", "share_class"])
    d = d[(d["mapping_status"] == "matched") & d["stock_code"].notna()].copy()
    d["dps"] = pd.to_numeric(d["cash_dividend_per_share"], errors="coerce")
    d["pay"] = pd.to_datetime(d["cash_payment_date"], errors="coerce").astype("datetime64[ns]")
    return d.dropna(subset=["dps", "pay"])[["stock_code", "dps", "pay"]]


# --------------------------------------------------------------------------- helpers
def scope_frame(panel: pd.DataFrame, scope: str) -> pd.DataFrame:
    return panel if scope == "ALL" else panel[panel["market"] == scope]


def winsorise(s: pd.Series, bounds=WINSOR) -> pd.Series:
    if s.notna().sum() < 5:
        return s
    lo, hi = s.quantile(bounds[0]), s.quantile(bounds[1])
    return s.clip(lo, hi)


def rf_at(rf: pd.DataFrame, dates) -> pd.DataFrame:
    """Latest observed treasury yield on or before each date."""
    return rf.reindex(rf.index.union(pd.DatetimeIndex(dates))).ffill().loc[pd.DatetimeIndex(dates)]


def month_key(dates) -> pd.DatetimeIndex:
    """Calendar month-end (midnight) for each date."""
    return pd.DatetimeIndex(dates).to_period("M").to_timestamp(how="end").normalize()


def month_end_returns(prices: pd.Series) -> pd.Series:
    """Monthly simple price return indexed by calendar month-end; price = last trading day of the month."""
    me = prices.groupby(prices.index.to_period("M")).last().pct_change()
    me.index = me.index.to_timestamp(how="end").normalize()
    return me


def trailing_dividend_yield(panel: pd.DataFrame, divs: pd.DataFrame, dates, scope: str) -> pd.Series:
    """Cash dividends paid in (t-12m, t] over scope market cap at t. Needs a full 12m of data (first payment 2014-04)."""
    sub = scope_frame(panel, scope)
    shares = sub[["dt", "code", "krx_listed_shares"]].dropna().sort_values("dt")
    codes = set(sub["code"])
    mcap = sub.groupby("dt")["market_cap_krw"].sum()
    first_pay = divs["pay"].min()
    d = divs[divs["stock_code"].isin(codes)].sort_values("pay")
    m = pd.merge_asof(d, shares, left_on="pay", right_on="dt", left_by="stock_code", right_by="code", direction="backward")
    m["amt"] = m["dps"] * m["krx_listed_shares"]
    m = m.dropna(subset=["amt"])
    out = {}
    for t in dates:
        w = m[(m["pay"] <= t) & (m["pay"] > t - pd.DateOffset(years=1))]["amt"].sum()
        full = t - pd.DateOffset(years=1) >= first_pay - pd.Timedelta(days=20)
        out[t] = w / mcap.get(t, np.nan) if full and mcap.get(t, 0) > 0 else np.nan
    return pd.Series(out)


# --------------------------------------------------------------------------- implied (cross-section)
def implied_raw(panel: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Raw cross-sectional implied cost of equity (earnings yield) per month-end.

    ey_vw: value-weighted mean of winsorised firm earnings yield (losses included).
    ey_median: median firm earnings yield.
    ey_lf: loss-floored (limited liability) value-weighted yield, sum(max(y_i,0)*mcap_i)/sum(mcap_i).
    roe_pbr: value-weighted mean of winsorised ROE_i/PBR_i (= E/P again, from the RIM ROE and PBR inputs).
    """
    sub = scope_frame(panel, scope)
    rows = []
    for dt, g in sub.groupby("dt"):
        g = g[g["market_cap_krw"] > 0]
        tot = g["market_cap_krw"].sum()
        rec = {"dt": dt, "scope_mcap": tot}
        e = g.dropna(subset=["ey_used"])
        e = e[np.isfinite(e["ey_used"])]
        if len(e):
            y = winsorise(e["ey_used"])
            w = e["market_cap_krw"]
            rec.update(n_ey=len(e), n_fresh=int((e["ey_source"] == "fresh").sum()), n_carry=int((e["ey_source"] == "carry").sum()),
                       n_filing=int((e["ey_source"] == "filing").sum()), n_q3_2013=int((e["ey_source"] == "dart_q3_2013").sum()),
                       cov_ey=w.sum() / tot, ey_vw=(y * w).sum() / w.sum(), ey_median=y.median(),
                       ey_lf=(y.clip(lower=0) * w).sum() / w.sum(), share_loss=(e["ey_used"] < 0).mean())
        r = g.dropna(subset=["roe_verified_ratio", "pbr_with_supplement"])
        r = r[(r["pbr_with_supplement"] > 0) & np.isfinite(r["roe_verified_ratio"])]
        if len(r):
            y = winsorise(r["roe_verified_ratio"] / r["pbr_with_supplement"])
            w = r["market_cap_krw"]
            rec.update(n_rp=len(r), cov_rp=w.sum() / tot, roe_pbr=(y * w).sum() / w.sum())
        rows.append(rec)
    out = pd.DataFrame(rows).set_index("dt")
    for c in ("n_ey", "n_rp", "n_fresh", "n_carry", "n_filing", "n_q3_2013"):
        if c not in out:
            out[c] = np.nan
    return out


def smooth_trailing(s: pd.Series, months: int = SMOOTH_MONTHS) -> pd.Series:
    """Trailing mean of valid raw observations in the last `months` month-ends (PIT)."""
    return s.rolling(months, min_periods=1).mean()


# --------------------------------------------------------------------------- historical
def historical_erp(ret: pd.Series, rf_m: pd.Series, dy: pd.Series, window=None) -> pd.Series:
    """ERP_t = 12*mean(r_s) + dy_t - mean(rf_s) over months s<=t (expanding from 2008 or last `window`)."""
    r = ret.copy()
    roll = (lambda x: x.rolling(window, min_periods=window)) if window else (lambda x: x.expanding(min_periods=24))
    mean_ret = roll(r).mean() * 12
    mean_rf = roll(rf_m).mean()
    return mean_ret + dy.fillna(0.0) - mean_rf


# --------------------------------------------------------------------------- beta
def rolling_beta_kosdaq_on_kospi(idx: pd.DataFrame, dates, window: int = BETA_WINDOW) -> pd.DataFrame:
    r = idx[["KOSDAQ", "KOSPI"]].pct_change().dropna()
    cov = r["KOSDAQ"].rolling(window).cov(r["KOSPI"])
    var = r["KOSPI"].rolling(window).var()
    beta = cov / var
    n = r["KOSDAQ"].rolling(window).count()
    pos = r.index.searchsorted(pd.DatetimeIndex(dates), side="right") - 1
    ok = pos >= 0
    b = np.where(ok, beta.to_numpy()[np.clip(pos, 0, None)], np.nan)
    k = np.where(ok, n.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return pd.DataFrame({"dt": pd.DatetimeIndex(dates), "beta_kosdaq_on_kospi": b, "n_obs": pd.array(k, dtype="Int64")})


# --------------------------------------------------------------------------- assembly
def build_erp(panel: pd.DataFrame, idx: pd.DataFrame, rf: pd.DataFrame, divs: pd.DataFrame, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    panel = add_carry_forward_earnings(panel, hist=hist)
    dates = pd.DatetimeIndex(sorted(panel["dt"].unique()))
    rf_t = rf_at(rf, dates)
    # monthly series 2008.. for the historical method
    me_dates = pd.DatetimeIndex(idx.groupby(idx.index.to_period("M")).apply(lambda x: x.index.max()).values)
    rf_me = rf_at(rf, me_dates)
    rf_me.index = month_key(me_dates)
    parts = []
    for scope in SCOPES:
        base_idx = "KOSDAQ" if scope == "KOSDAQ" else "KOSPI"  # ALL uses KOSPI (broad proxy) for realised returns
        ret_all = month_end_returns(idx[base_idx])
        dy = trailing_dividend_yield(panel, divs, dates, scope)
        dy_m = pd.Series(dy.values, index=month_key(dates)).reindex(ret_all.index)
        imp = implied_raw(panel, scope)
        for tenor in ("10y", "3y"):
            rf_s = rf_t[tenor]
            rfm = rf_me[tenor].reindex(ret_all.index)
            frames = {}
            for name, win in (("historical_expanding", None), ("historical_rolling60", ROLLING_MONTHS)):
                h = historical_erp(ret_all, rfm, dy_m, win)
                frames[name] = (h.reindex(month_key(dates)).set_axis(dates), None)
            raw = {}
            for name, col, ncol, ccol in (("implied_ey_vw", "ey_vw", "n_ey", "cov_ey"), ("implied_ey_median", "ey_median", "n_ey", "cov_ey"),
                                          ("implied_ey_lf", "ey_lf", "n_ey", "cov_ey"), ("implied_roe_pbr", "roe_pbr", "n_rp", "cov_rp")):
                if col not in imp:
                    continue
                v = imp[col].reindex(dates)
                n = imp[ncol].reindex(dates)
                ok = (n >= MIN_FIRMS) & (imp[ccol].reindex(dates) >= MIN_COVERAGE)
                er = (v - rf_s).where(ok)
                raw[name] = (er, n)
                frames[name] = (er, n)
                sm = smooth_trailing(er)
                frames[name + "_smooth12"] = (sm, n.where(sm.notna()))
                if name == "implied_ey_lf":
                    frames[FLOOR_METHOD] = (sm.clip(lower=SENSITIVITY_FLOOR), n.where(sm.notna()))
            for name, (er, n) in frames.items():
                parts.append(pd.DataFrame({"dt": dates, "market_scope": scope, "method": name, "rf_tenor": tenor,
                                           "rf": rf_s.values, "erp": er.values, "n_firms": n.values if n is not None else np.nan}))
    out = pd.concat(parts, ignore_index=True)
    out["expected_market_return"] = out["rf"] + out["erp"]
    out["is_primary"] = False
    out = add_primary(out)
    out["n_firms"] = out["n_firms"].astype("Int64")
    cols = ["dt", "market_scope", "method", "rf_tenor", "rf", "expected_market_return", "erp", "is_primary", "n_firms"]
    return out[cols].sort_values(["market_scope", "rf_tenor", "method", "dt"]).reset_index(drop=True)


def add_primary(out: pd.DataFrame) -> pd.DataFrame:
    """Primary (10y only): unbounded smoothed loss-floored implied ERP computed on the scope's own firms.

    KOSDAQ primary is set equal to the KOSPI primary (not an independent KOSDAQ estimate): KOSDAQ aggregate
    earnings are near zero so its own implied ERP is not usable. Months without a data-based implied value use
    the KOSPI-index historical_expanding ERP if positive (label FALLBACK_METHOD), otherwise stay missing
    (label 'primary_missing'). No constants are injected.
    """
    base = out[(out["method"] == PRIMARY_METHOD) & (out["rf_tenor"] == "10y")].copy()
    hist = out[(out["method"] == "historical_expanding") & (out["rf_tenor"] == "10y") & (out["market_scope"] == "KOSPI")].set_index("dt")["erp"]
    kospi = base[base["market_scope"] == "KOSPI"].set_index("dt")
    k = base["market_scope"] == "KOSDAQ"
    for c in ("erp", "n_firms"):
        base.loc[k, c] = base.loc[k, "dt"].map(kospi[c]).values
    miss = base["erp"].isna()
    h = base["dt"].map(hist)
    use_h = miss & (h > 0)
    base.loc[use_h, "erp"] = h[use_h]
    base.loc[use_h, "n_firms"] = np.nan
    base["method"] = np.where(use_h, FALLBACK_METHOD, np.where(base["erp"].isna(), "primary_missing", "primary_" + PRIMARY_METHOD))
    base["expected_market_return"] = base["rf"] + base["erp"]
    base["is_primary"] = True
    return pd.concat([out, base], ignore_index=True)


def carry_forward_table(panel: pd.DataFrame, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    p = add_carry_forward_earnings(panel, hist=hist)
    rows = []
    for scope in SCOPES:
        imp = implied_raw(p, scope)
        t = imp[["n_fresh", "n_filing", "n_q3_2013", "n_carry", "n_ey", "cov_ey", "scope_mcap"]].copy()
        t["market_scope"] = scope
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def comparison_table(erp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    e = erp.copy()
    e["year"] = e["dt"].dt.year
    for (method, scope, tenor), g in e.groupby(["method", "market_scope", "rf_tenor"]):
        for yr, gg in [("all", g)] + [(y, x) for y, x in g.groupby("year")]:
            v = gg["erp"]
            stats = {"n_months": len(gg), "missing_rate": v.isna().mean(), "mean": v.mean(), "median": v.median(), "std": v.std(),
                     "min": v.min(), "max": v.max(), "share_negative": (v < 0).sum() / max(v.notna().sum(), 1),
                     "share_outside_3_12pct": ((v < 0.03) | (v > 0.12)).sum() / max(v.notna().sum(), 1)}
            for k, val in stats.items():
                rows.append({"method": method, "market_scope": scope, "rf_tenor": tenor, "year": yr, "stat": k, "value": val})
    return pd.DataFrame(rows)


def plot_figures(erp: pd.DataFrame, out_dir: Path = OUT_FIGURES) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    e = erp[(erp["rf_tenor"] == "10y")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, scope in zip(axes, SCOPES):
        for m, g in e[e["market_scope"] == scope].groupby("method"):
            if m.endswith("_smooth12") or m.startswith("historical") or m in ("implied_ey_vw", "implied_roe_pbr"):
                ax.plot(g["dt"], g["erp"] * 100, label=m, lw=1)
        p = e[(e["market_scope"] == scope) & e["is_primary"]].dropna(subset=["erp"])
        ax.plot(p["dt"], p["erp"] * 100, "k", lw=2.4, label="primary")
        ax.axhline(0, c="grey", lw=.5)
        ax.set_title(f"{scope} (Rf 10Y)")
        ax.set_ylim(-15, 20)
    axes[0].set_ylabel("ERP (%)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / "erp_by_method.png", dpi=150)
    plt.close(fig)


def main() -> None:
    idx, rf, panel, divs = load_indices(), load_risk_free(), load_panel(), load_dividends()
    hist = load_earnings_history(calendar=idx.index)
    erp = build_erp(panel, idx, rf, divs, hist)
    dates = pd.DatetimeIndex(sorted(panel["dt"].unique()))
    beta = rolling_beta_kosdaq_on_kospi(idx, dates)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    erp.to_parquet(OUT_DATA / "erp_monthly.parquet", index=False)
    beta.to_parquet(OUT_DATA / "market_beta_monthly.parquet", index=False)
    comparison_table(erp).to_csv(OUT_TABLES / "erp_method_comparison.csv", index=False, encoding="utf-8-sig")
    carry_forward_table(panel, hist).to_csv(OUT_TABLES / "erp_earnings_coverage.csv", index=False, encoding="utf-8-sig")
    plot_figures(erp)
    print(json.dumps({"rows": len(erp), "months": len(dates)}))


if __name__ == "__main__":
    main()
