"""Point-in-time BPS (book value per share) for the RIM inputs (STEP 31).

Source hierarchy (first available wins, evidence in ``bps_consistency.csv``):

1. ``dart_verified``       STEP 26 strict BPS: equity / outstanding common from the filing.
2. ``dart_supplement``     DART/KRX share reconciliation within 0.1% (equity / outstanding).
3. ``filing_net_treasury`` filing equity / (KRX listed shares - treasury shares of the same filing).
4. ``filing_listed``       filing equity / KRX listed shares (KRX BPS convention, treasury not removed).
5. ``krx_published``       KRX daily published BPS on dt, else the latest earlier KRX trading day (<= 10).
6. ``filing_unvalidated`` equity / listed shares from filings that failed the strict financial gates
                           (equity_definition missing); agrees with KRX BPS (median 1.00) so it fills gaps only.
7. ``fnguide_proxy``       vendor BPS for a matched filing version (vintage unverified, last resort).

Filing based candidates are fresher than KRX BPS, which is annual-statement based and lags
until the next annual update; they also track the strict BPS more closely (see consistency table).
Equity of a filing is only used from ``financial_available_on <= dt`` (panel timing gates).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STAGE = "31_rim_inputs"
KEY = ["dt", "market", "code"]
PANEL_ROOT = Path("data/processed/30_integrated_financial_features/opendart_statement_scope_final")
KRX_DIR = Path("data/processed/krx_bps_pbr_yearly")
OUT_DATA = Path("data/processed") / STAGE
OUT_TABLES = Path("outputs") / STAGE / "tables"
OUT_FIGURES = Path("outputs") / STAGE / "figures"
MAX_KRX_STALE_TRADING_DAYS = 10
CROSS_GAP = 0.50
PANEL_COLUMNS = [
    "dt", "market", "code", "observed_eligible", "close", "krx_close", "bps_verified_krw", "bps_supplement_krw",
    "bps_fnguide_proxy_krw", "krx_bps_observed_krw", "krx_pbr_observed", "equity", "equity_definition",
    "equity_currency", "scope", "issued_common", "treasury_common", "outstanding_common", "krx_listed_shares",
    "family_classes", "corporate_action", "changed_listed_shares", "financial_available_on", "period_end",
    "bps_missing_reason", "currency", "valid_financial",
]
# hierarchy order; candidate column -> source label
SOURCES = [
    ("bps_verified_krw", "dart_verified"),
    ("bps_supplement_krw", "dart_supplement"),
    ("bps_filing_net_treasury_krw", "filing_net_treasury"),
    ("bps_filing_listed_krw", "filing_listed"),
    ("bps_krx_published_krw", "krx_published"),
    ("bps_filing_unvalidated_krw", "filing_unvalidated"),
    ("bps_fnguide_proxy_krw", "fnguide_proxy"),
]
UNIT_POWERS = (3, 6)


def load_panel(root=PANEL_ROOT):
    parts = [pd.read_parquet(path, columns=PANEL_COLUMNS) for path in sorted(root.glob("*/year=*/valuation_pit_panel.parquet"))]
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.loc[panel.observed_eligible.eq(True)].sort_values(KEY, ignore_index=True)
    if panel.duplicated(KEY).any():
        raise ValueError("duplicate (dt, market, code) keys")
    return panel


def _number(text):
    return pd.to_numeric(text.astype("string").str.replace(",", "", regex=False), errors="coerce")


def load_krx(directory=KRX_DIR):
    """Daily KRX BPS (positive finite values) and the KRX trading calendar."""
    frames = []
    for path in sorted(directory.glob("krx_bps_pbr_*.parquet")):
        frames.append(pd.read_parquet(path, columns=["stock_code", "market", "date", "BPS"]))
    krx = pd.concat(frames, ignore_index=True)
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(krx.date.unique())))
    krx = krx.assign(code=krx.stock_code.astype(str), market=krx.market.astype(str), krx_obs_date=pd.to_datetime(krx.date).astype("datetime64[ns]"), bps=_number(krx.BPS).astype(float))
    krx = krx.loc[np.isfinite(krx.bps) & krx.bps.gt(0), ["market", "code", "krx_obs_date", "bps"]]
    return krx, calendar


def trading_position(dates, calendar):
    """Trading-day index of ``dates``; days after the calendar end advance by business days."""
    dates = pd.DatetimeIndex(dates)
    pos = calendar.searchsorted(dates, side="right") - 1
    beyond = dates > calendar[-1]
    extra = np.zeros(len(dates), dtype=int)
    if beyond.any():
        extra[beyond] = np.busday_count(calendar[-1].date(), dates[beyond].values.astype("datetime64[D]"))
    return pos + extra


def krx_asof(panel, krx, calendar, max_stale=MAX_KRX_STALE_TRADING_DAYS):
    """Latest KRX BPS observed on or before dt (backward as-of join, staleness in KRX trading days)."""
    left = panel[KEY].astype({"market": str, "code": str, "dt": "datetime64[ns]"}).reset_index().sort_values("dt")
    right = krx.astype({"market": str, "code": str, "krx_obs_date": "datetime64[ns]"}).sort_values("krx_obs_date")
    joined = pd.merge_asof(left, right, left_on="dt", right_on="krx_obs_date", by=["market", "code"],
                           direction="backward")
    stale = pd.Series(np.nan, index=joined.index)
    seen = joined.krx_obs_date.notna()
    stale[seen] = (trading_position(joined.dt[seen], calendar) - trading_position(joined.krx_obs_date[seen], calendar))
    joined["krx_stale_days"] = stale
    joined.loc[joined.krx_stale_days.gt(max_stale), ["bps", "krx_obs_date"]] = np.nan
    joined.loc[joined.bps.isna(), "krx_stale_days"] = np.nan
    joined = joined.set_index("index").sort_index()
    return joined.bps.rename("bps_krx_published_krw"), joined.krx_stale_days.rename("krx_stale_days")


def fix_unit(candidate, reference):
    """Rescale a candidate by 10**k when it equals the reference within 5% after the shift.

    Only corroborated shifts are applied (a unit error in equity or in the share count).
    Returns the corrected series and the applied exponent (0 when unchanged).
    """
    ratio = candidate / reference
    fixed = candidate.copy()
    power = pd.Series(0, index=candidate.index)
    for k in UNIT_POWERS:
        for sign in (1, -1):
            factor = 10.0 ** (sign * k)
            hit = ratio.gt(0) & ((ratio / factor) - 1).abs().lt(0.05) & power.eq(0)
            fixed[hit] = candidate[hit] / factor
            power[hit] = -sign * k
    return fixed, power


def krw_equity(panel):
    """KRW equity: explicit KRW, or unlabeled equity whose filing currency is KRW (USD rows stay excluded)."""
    return panel.equity_currency.eq("KRW") | (panel.equity_currency.isna() & panel.currency.eq("KRW"))


def filing_candidates(panel, krx_bps):
    """Equity based BPS candidates (KRW equity only; no value is invented when inputs are missing)."""
    equity = panel.equity.where(krw_equity(panel) & np.isfinite(panel.equity))
    listed = panel.krx_listed_shares.where(panel.krx_listed_shares.gt(0))
    treasury = panel.treasury_common
    net_shares = (listed - treasury).where(treasury.ge(0) & treasury.lt(listed))
    # filings published after dt never reach here: the panel only carries filings with financial_available_on <= dt
    known = panel.financial_available_on.le(panel.dt)
    net = (equity / net_shares).where(known)
    gross = (equity / listed).where(known)
    net, net_power = fix_unit(net, krx_bps)
    gross, gross_power = fix_unit(gross, krx_bps)
    validated = panel.equity_definition.notna()
    unvalidated = gross.where(~validated)
    gross = gross.where(validated)
    return net.where(validated), gross, unvalidated, net_power.where(net.notna(), 0), gross_power.where(gross.notna(), 0)


def build(panel, krx, calendar):
    krx_bps, stale = krx_asof(panel, krx, calendar)
    net, gross, unvalidated, net_power, gross_power = filing_candidates(panel, krx_bps)
    out = panel[KEY].copy()
    for column in ("bps_verified_krw", "bps_supplement_krw", "bps_fnguide_proxy_krw"):
        out[column] = panel[column]
    out["bps_filing_net_treasury_krw"] = net
    out["bps_filing_listed_krw"] = gross
    out["bps_filing_unvalidated_krw"] = unvalidated
    out["bps_krx_published_krw"] = krx_bps
    out["krx_stale_days"] = stale
    out["unit_fix_power10"] = np.where(net_power.ne(0), net_power, gross_power).astype(int)
    out["bps_krw"] = np.nan
    out["bps_source"] = pd.Series(pd.NA, index=out.index, dtype="string")
    for column, label in SOURCES:
        open_ = out.bps_krw.isna() & out[column].notna() & np.isfinite(out[column].astype(float))
        out.loc[open_, "bps_krw"] = out.loc[open_, column].astype(float)
        out.loc[open_, "bps_source"] = label
    out["bps_flag"] = flags(out, panel)
    return out


def flags(out, panel):
    """Semicolon separated review flags; rows are never dropped for them."""
    parts = pd.DataFrame(index=out.index)
    parts["nonpositive_equity"] = out.bps_krw.le(0)
    krx = out.bps_krx_published_krw
    gap = (out.bps_krw / krx - 1).abs().gt(CROSS_GAP) & out.bps_source.ne("krx_published") & krx.gt(0)
    parts["cross_source_gap"] = gap
    parts["multi_class_equity"] = panel.family_classes.gt(1) & out.bps_source.isin(["filing_net_treasury", "filing_listed", "filing_unvalidated"])
    parts["krx_stale"] = out.bps_source.eq("krx_published") & out.krx_stale_days.gt(0)
    parts["unit_fixed"] = out.unit_fix_power10.ne(0) & out.bps_source.isin(["filing_net_treasury", "filing_listed", "filing_unvalidated"])
    parts["vendor_vintage_unverified"] = out.bps_source.eq("fnguide_proxy")
    parts = parts.fillna(False).astype(bool)
    text = pd.Series("", index=out.index)
    for name in parts:
        text = text.where(~parts[name], text + np.where(text.eq(""), "", ";") + name)
    return text.replace("", pd.NA).astype("string")


def ratio_stats(check, scope, a, b):
    mask = a.notna() & b.notna() & a.gt(0) & b.gt(0)
    ratio = (a / b)[mask]
    row = {"check": check, "scope": scope, "n": int(mask.sum())}
    if len(ratio):
        row |= {"median": ratio.median(), "p5": ratio.quantile(.05), "p95": ratio.quantile(.95),
                "share_within_5pct": ((ratio - 1).abs() <= .05).mean(),
                "share_within_20pct": ((ratio - 1).abs() <= .20).mean(),
                "share_gap_over_50pct": ((ratio - 1).abs() > .50).mean()}
    return row


def consistency_table(panel, out, raw_net, raw_gross):
    rows = []
    cols = {label: out[column] for column, label in SOURCES}
    pairs = [("dart_verified", "krx_published"), ("dart_verified", "fnguide_proxy"), ("dart_supplement", "krx_published"),
             ("filing_net_treasury", "dart_verified"), ("filing_listed", "dart_verified"), ("krx_published", "dart_verified"),
             ("filing_net_treasury", "krx_published"), ("filing_listed", "krx_published"), ("fnguide_proxy", "krx_published"), ("filing_unvalidated", "krx_published")]
    for a, b in pairs:
        rows.append(ratio_stats("pairwise_ratio", f"{a}/{b}", cols[a], cols[b]))
    krx = out.bps_krx_published_krw
    exact = out.krx_stale_days.eq(0)
    rows.append(ratio_stats("krx_timing_vs_filing", "krx_exact_dt/filing_listed", krx.where(exact), out.bps_filing_listed_krw))
    for family, mask in (("1", panel.family_classes.eq(1)), ("2", panel.family_classes.eq(2)), ("3plus", panel.family_classes.ge(3))):
        rows.append(ratio_stats("preferred_share_classes", f"filing_listed/krx family_classes={family}",
                                out.bps_filing_listed_krw.where(mask), krx))
    month = out.dt.dt.month
    for m in range(1, 13):
        rows.append(ratio_stats("krx_staleness_by_month", f"month={m:02d} filing_listed/krx",
                                out.bps_filing_listed_krw.where(month.eq(m) & panel.family_classes.eq(1)), krx))
    # why the strict BPS is sparse (non exclusive causes among rows with equity but no strict BPS)
    base = panel.equity.notna() & panel.bps_verified_krw.isna()
    causes = {
        "no_dart_share_table (outstanding_common missing)": panel.outstanding_common.isna(),
        "krx_listed_shares != issued_common": panel.outstanding_common.notna() & panel.krx_listed_shares.ne(panel.issued_common),
        "multiple share classes (family_classes>1)": panel.family_classes.gt(1),
        "corporate_action flag": panel.corporate_action.eq(True),
        "equity_definition missing (financial gate failed)": panel.equity_definition.isna(),
    }
    for name, mask in causes.items():
        rows.append({"check": "why_strict_bps_missing", "scope": name, "n": int(base.sum()), "value": int((base & mask).sum()),
                     "note": "rows with equity but no dart_verified BPS"})
    rows.append({"check": "why_strict_bps_missing", "scope": "rows without equity", "n": len(panel), "value": int(panel.equity.isna().sum()),
                 "note": "no usable filing equity at dt"})
    # look-ahead guard on filing based candidates
    late = panel.equity.notna() & panel.financial_available_on.gt(panel.dt)
    undated = panel.equity.notna() & panel.financial_available_on.isna()
    filing_used = out.bps_source.isin(["filing_net_treasury", "filing_listed", "filing_unvalidated"])
    rows.append({"check": "lookahead_guard", "scope": "equity rows with financial_available_on > dt", "n": int(late.sum()),
                 "value": int((late & filing_used).sum()), "note": "value = such rows used as final BPS (must be 0)"})
    rows.append({"check": "lookahead_guard", "scope": "equity rows without financial_available_on", "n": int(undated.sum()),
                 "value": int((undated & filing_used).sum()), "note": "no availability date: filing candidate withheld; value = used (must be 0)"})
    # currency
    usd = panel.equity_currency.eq("USD")
    rows.append({"check": "currency", "scope": "unlabeled equity, filing currency KRW (accepted)", "n": int((panel.equity_currency.isna() & panel.currency.eq("KRW")).sum()),
                 "value": int((panel.equity_currency.isna() & panel.currency.eq("KRW") & panel.equity.notna()).sum()), "note": "equity present; accepted as KRW, ratio to KRX in pairwise table"})
    rows.append({"check": "currency", "scope": "equity_currency=USD rows", "n": int(usd.sum()),
                 "value": int((usd & panel.equity.notna()).sum()), "note": "USD rows with equity value (no FX data used)"})
    rows.append({"check": "currency", "scope": "equity_currency missing rows", "n": int(panel.equity_currency.isna().sum()),
                 "value": int((panel.equity_currency.isna() & panel.equity.notna()).sum()), "note": "equity present but currency label missing"})
    # units (before fix, vs KRX)
    for label, series in (("filing_net_treasury", raw_net), ("filing_listed", raw_gross), ("dart_verified", out.bps_verified_krw)):
        ratio = series / krx
        for k in (3, 6):
            for sign, tag in ((1, "x"), (-1, "/")):
                f = 10.0 ** (sign * k)
                hit = ratio.gt(0) & ((ratio / f) - 1).abs().lt(0.05)
                rows.append({"check": "unit_error", "scope": f"{label} {tag}1e{k}", "n": int(ratio.gt(0).sum()),
                             "value": int(hit.sum()), "note": "ratio to KRX within 5% of power of ten"})
    rows.append({"check": "unit_error", "scope": "applied fixes", "n": int(out.unit_fix_power10.ne(0).sum()),
                 "value": int(out.unit_fix_power10.ne(0).sum()), "note": "rescaled candidates (KRX corroborated)"})
    # nonpositive
    neg = out.bps_krw.le(0)
    rows.append({"check": "nonpositive_equity", "scope": "final bps<=0 rows", "n": int(neg.sum()),
                 "value": int((neg & krx.gt(0)).sum()), "note": "of which KRX still publishes positive BPS (stale/other basis)"})
    rows.append({"check": "nonpositive_equity", "scope": "distinct codes", "n": int(out.loc[neg, "code"].nunique()), "note": "kept, flagged"})
    # share count jumps
    listed = panel.krx_listed_shares
    prev = listed.groupby([panel.market, panel.code]).shift(1)
    jump = (listed / prev - 1).abs().gt(.2) & prev.notna()
    act = panel.corporate_action.eq(True) | panel.changed_listed_shares.eq(True)
    rows.append({"check": "share_count_jump", "scope": "monthly listed shares change >20%", "n": int(jump.sum()),
                 "value": int((jump & act).sum()), "note": "of which flagged corporate_action/changed_listed_shares"})
    bps_jump = (out.bps_krw / out.bps_krw.groupby([out.market, out.code]).shift(1) - 1).abs().gt(.5)
    rows.append({"check": "bps_jump", "scope": "monthly final BPS change >50%", "n": int(bps_jump.sum()),
                 "value": int((bps_jump & act).sum()), "note": "of which with corporate action flag"})
    # PBR sanity
    pbr = panel.close / out.bps_krw
    for label in ["dart_verified", "dart_supplement", "filing_net_treasury", "filing_listed", "krx_published", "filing_unvalidated", "fnguide_proxy"]:
        s = pbr[out.bps_source.eq(label)]
        s = s[s > 0]
        rows.append({"check": "pbr_sanity", "scope": label, "n": int(len(s)), "median": s.median(), "p5": s.quantile(.05),
                     "p95": s.quantile(.95), "value": int((s > 20).sum()), "note": "value = rows with PBR>20"})
    rows.append(ratio_stats("pbr_vs_krx_pbr", "close/final_bps over krx_pbr_observed", pbr, panel.krx_pbr_observed))
    return pd.DataFrame(rows)


def coverage_table(out):
    rows = []
    year = out.dt.dt.year
    final = out.bps_krw.isna()
    rows.append({"check": "final_missing", "scope": "overall", "n": len(out), "missing": int(final.sum()), "missing_rate": final.mean()})
    for y, g in final.groupby(year):
        rows.append({"check": "final_missing", "scope": f"year={y}", "n": len(g), "missing": int(g.sum()), "missing_rate": g.mean()})
    for m, g in final.groupby(out.market):
        rows.append({"check": "final_missing", "scope": f"market={m}", "n": len(g), "missing": int(g.sum()), "missing_rate": g.mean()})
    for label, g in out.groupby(out.bps_source.fillna("missing")):
        rows.append({"check": "rows_by_source", "scope": label, "n": len(g), "missing": np.nan, "missing_rate": len(g) / len(out)})
    for y, g in out.groupby(year):
        for label, h in g.groupby(g.bps_source.fillna("missing")):
            rows.append({"check": "source_share_by_year", "scope": f"year={y} {label}", "n": len(h), "missing": np.nan, "missing_rate": len(h) / len(g)})
    for m, g in out.groupby("market"):
        for label, h in g.groupby(g.bps_source.fillna("missing")):
            rows.append({"check": "source_share_by_market", "scope": f"market={m} {label}", "n": len(h), "missing": np.nan, "missing_rate": len(h) / len(g)})
    # cumulative reduction along the hierarchy
    seen = pd.Series(False, index=out.index)
    for column, label in SOURCES:
        seen |= out[column].notna()
        rows.append({"check": "cumulative_missing_by_step", "scope": f"through {label}", "n": len(out), "missing": int((~seen).sum()),
                     "missing_rate": (~seen).mean()})
    for column, label in SOURCES:
        rows.append({"check": "single_source_missing", "scope": label, "n": len(out), "missing": int(out[column].isna().sum()),
                     "missing_rate": out[column].isna().mean()})
    stale = out.krx_stale_days
    rows.append({"check": "krx_asof_gain", "scope": "krx exact dt", "n": int(stale.eq(0).sum()), "missing": np.nan, "missing_rate": stale.eq(0).mean()})
    rows.append({"check": "krx_asof_gain", "scope": "krx prior trading day (1-10)", "n": int(stale.between(1, MAX_KRX_STALE_TRADING_DAYS).sum()),
                 "missing": np.nan, "missing_rate": stale.between(1, MAX_KRX_STALE_TRADING_DAYS).mean()})
    return pd.DataFrame(rows)


def missing_causes(panel, out):
    miss = out.bps_krw.isna()
    cause = np.select(
        [panel.equity.isna() & out.bps_krx_published_krw.isna(), panel.equity.isna(), panel.equity_currency.eq("USD")],
        ["no_filing_equity_and_no_krx_bps", "no_filing_equity", "usd_equity"], "other")
    return panel.loc[miss, KEY + ["bps_missing_reason", "equity", "equity_currency", "krx_listed_shares"]].assign(cause=cause[miss.values])


def write_outputs(out, panel, raw_net, raw_gross, data_dir=OUT_DATA, table_dir=OUT_TABLES, figure_dir=OUT_FIGURES):
    data_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(data_dir / "bps_monthly.parquet", index=False)
    consistency_table(panel, out, raw_net, raw_gross).to_csv(table_dir / "bps_consistency.csv", index=False, encoding="utf-8-sig")
    coverage_table(out).to_csv(table_dir / "bps_coverage.csv", index=False, encoding="utf-8-sig")
    causes = missing_causes(panel, out)
    causes.to_csv(table_dir / "bps_missing_rows.csv", index=False, encoding="utf-8-sig")
    figure(out, figure_dir / "bps_source_share_by_year.png")


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share = (out.assign(year=out.dt.dt.year, source=out.bps_source.fillna("missing"))
             .groupby(["year", "source"]).size().unstack(fill_value=0))
    share = share.div(share.sum(axis=1), axis=0)
    order = [label for _, label in SOURCES] + ["missing"]
    share = share[[c for c in order if c in share]]
    ax = share.plot.bar(stacked=True, figsize=(9, 4.5), colormap="tab10", width=.85)
    ax.set_xlabel("year")
    ax.set_ylabel("share of sample rows")
    ax.set_title("Final BPS source by year")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel-root", type=Path, default=PANEL_ROOT)
    parser.add_argument("--krx-dir", type=Path, default=KRX_DIR)
    args = parser.parse_args()
    panel = load_panel(args.panel_root)
    krx, calendar = load_krx(args.krx_dir)
    out = build(panel, krx, calendar)
    # raw (pre-fix) filing candidates for the unit-error table
    equity = panel.equity.where(krw_equity(panel))
    listed = panel.krx_listed_shares.where(panel.krx_listed_shares.gt(0))
    treasury = panel.treasury_common
    raw_net = equity / (listed - treasury).where(treasury.ge(0) & treasury.lt(listed))
    raw_gross = equity / listed
    write_outputs(out, panel, raw_net, raw_gross)
    print(f"rows={len(out):,} missing={out.bps_krw.isna().mean():.4%}")
    print(out.bps_source.fillna("missing").value_counts().to_string())


if __name__ == "__main__":
    main()
