"""Load STEP 37 inputs: the STEP 31 RIM sample, STEP 30 panel fields, STEP 32 debt ratio, STEP 26 history."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import verified_period_versions

KEYS = ["dt", "market", "code"]
PANEL_GLOB = "data/processed/30_integrated_financial_features/opendart_statement_scope_final/*/year=*/valuation_pit_panel.parquet"
PANEL_COLUMNS = KEYS + ["observed_eligible", "corp_code", "industry_raw", "taxonomy_version", "industry_available_on",
                        "industry_timing_ok", "scope", "revenue_yoy", "financial_available_on", "size_band",
                        "market_cap_krw", "residual_financial_financial_available_on", "period_end", "currency",
                        "receipt", "receipt_date", "operating_income_q", "revenue_q", "krx_bps_observed_krw"]
RIM_ORIGINAL = "data/processed/31_rim_inputs/rim_valuation_monthly.parquet"
RIM_CURRENT = "data/processed/31_rim_inputs/ep_recovery/rim_valuation_monthly.parquet"
METRIC_PANEL = "data/processed/32_metric_gap_recovery/final/metric_panel.parquet"
HISTORY_GLOB = "data/processed/26_valuation_research_preprocessing/*/year=*/financial_history_pit.parquet"
RIM_COLUMNS = KEYS + ["close", "bps_krw", "bps_source", "bps_flag", "roe", "available_on", "period_end", "ke",
                      "growth_g", "retention_treated", "undervaluation_nogrowth", "undervaluation_persist",
                      "undervaluation_growth", "fair_value_nogrowth", "fair_value_persist", "fair_value_growth"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_panel(root: Path, *, history_metadata=False) -> pd.DataFrame:
    files = sorted(root.glob(PANEL_GLOB))
    if not files:
        raise FileNotFoundError(PANEL_GLOB)
    columns = [*PANEL_COLUMNS, "financial_timing_ok", "issuer_timing_ok"] if history_metadata else PANEL_COLUMNS
    d = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    d = d[d.observed_eligible.astype(bool)].drop(columns="observed_eligible")
    d["dt"] = pd.to_datetime(d.dt).astype("datetime64[ns]")
    return d.reset_index(drop=True)


def load_history(root: Path) -> pd.DataFrame:
    files = sorted(root.glob(HISTORY_GLOB))
    if not files:
        raise FileNotFoundError(HISTORY_GLOB)
    h = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if h.duplicated().any():
        raise ValueError("STEP 26 history partitions overlap")
    return h


def load_report_quarters(root: Path) -> pd.DataFrame:
    """Read the official report classification keyed by both DART issuer and receipt."""
    codes = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
    dates = pd.read_parquet(root / "data/processed/financial_disclosure_dates.parquet",
                            columns=["corp_code", "rcept_no", "reprt_code", "rcept_dt"])
    dates = dates.rename(columns={"rcept_dt": "receipt_date"})
    ledger = root / "data/processed/filing_and_valuation/10_filing_financials/filing_receipts_full.parquet"
    if ledger.is_file():
        with ledger.open("rb") as stream:
            materialized = stream.read(4) == b"PAR1"
        if materialized:
            rows = pd.read_parquet(ledger, columns=["corp_code", "rcept_no", "report_code", "receipt_date"])
            dates = pd.concat([dates, rows.rename(columns={"report_code": "reprt_code"})], ignore_index=True)
    dates["fiscal_quarter"] = dates.pop("reprt_code").astype(str).map(codes)
    dates["receipt_date"] = pd.to_datetime(dates["receipt_date"]).astype("datetime64[ns]")
    keys = ["corp_code", "rcept_no", "receipt_date"]
    return dates.dropna().drop_duplicates().drop_duplicates(keys, keep=False)


def augment_history(history: pd.DataFrame, panel: pd.DataFrame, pre2014: pd.DataFrame | None = None, *,
                    scoped_history=False, supplements=(), report_quarters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fill STEP 26 history gaps from STEP 30 panel quarters; an existing history value is never replaced.

    Where both hold the same receipt and quarter, operating income and availability date agree on every
    row, so the panel carries the same verified quarterly values (mostly 2023-2026, absent from STEP 26).
    Same receipt and quarter: fill only missing amounts. Receipt absent from history: add a version.
    `pre2014` (PR #63 2009-2013 verified quarters) is merged the same way first.
    """
    fields = ["corp_code", "period_end", "financial_available_on", "receipt"]
    if not scoped_history:
        fields.append("operating_income_q")
    v = panel.dropna(subset=fields)
    v = v.loc[v.currency.eq("KRW") & v.scope.isin(["CFS", "OFS"])]
    if scoped_history:
        for flag in ("financial_timing_ok", "issuer_timing_ok"):
            if flag in v:
                v = v.loc[v[flag].eq(True)]
    v = v.sort_values("dt").drop_duplicates(["corp_code", "period_end", "scope", "receipt"])
    q = pd.to_datetime(v.period_end).astype("datetime64[ns]")
    panel_versions = pd.DataFrame({
        "corp_code": v.corp_code.astype(str).to_numpy(), "rcept_no": v.receipt.astype(str).to_numpy(),
        "receipt_date": pd.to_datetime(v.receipt_date).to_numpy(),
        "available_on": pd.to_datetime(v.financial_available_on).to_numpy(),
        "ordering_end": q.to_numpy(), "period_end": q.to_numpy(), "fiscal_quarter": q.dt.quarter.to_numpy(),
        "version_verified": True, "max_input_available_date": pd.to_datetime(v.financial_available_on).to_numpy(),
        "currency": "KRW", "scope": v.scope.astype(str).to_numpy(),
        "operating_income_q": v.operating_income_q.astype(float).to_numpy(),
        "revenue_q": v.revenue_q.astype(float).to_numpy(), "history_source": "STEP30_panel"})
    h = history.copy()
    h["history_source"] = h.history_source.astype(object)
    h["corp_code"], h["rcept_no"] = h.corp_code.astype(str), h.rcept_no.astype(str)
    h["period_end"] = pd.to_datetime(h.period_end).astype("datetime64[ns]")
    if scoped_history:
        key = ["corp_code", "rcept_no", "receipt_date"]
        labels = h.loc[verified_period_versions(h), [*key, "fiscal_quarter"]].drop_duplicates()
        labels = labels.drop_duplicates(key, keep=False)
        if report_quarters is not None:
            labels = pd.concat([labels, report_quarters], ignore_index=True).drop_duplicates()
            labels = labels.drop_duplicates(key, keep=False)
        panel_versions = panel_versions.drop(columns="fiscal_quarter").merge(labels, on=key, how="left", validate="m:1")
        if pre2014 is not None:
            verified_pre = pre2014_versions(pre2014, verify_quarter=True, report_quarters=labels)
            h = add_scoped_versions(h, verified_pre, "PR63")
        h = add_scoped_versions(h, panel_versions, "STEP30_panel", keep_period_evidence=True)
        for label, versions in supplements:
            h = add_scoped_versions(h, versions, label)
        return h
    if pre2014 is not None:
        h = add_versions(h, pre2014_versions(pre2014), "PR63")
    h = add_versions(h, panel_versions, "STEP30_panel")
    for label, versions in supplements:
        h = add_pit_legacy_versions(h, versions, label)
    return h


PRE2014 = "data/processed/10_filing_financials_history/dart_quarterly_accounts_2009_2013.parquet"  # PR #63 (main)


def pre2014_versions(accounts: pd.DataFrame, *, verify_quarter=False,
                     report_quarters: pd.DataFrame | None = None) -> pd.DataFrame:
    """PR #63 verified 2009-2013 quarterly revenue and operating income as STEP 19-style receipt versions.
    A subtraction value is usable only once its earlier cumulative filing is also available."""
    a = accounts.loc[accounts.currency.eq("KRW") & accounts.fs_div.isin(["CFS", "OFS"])].copy()
    if verify_quarter:
        end = pd.to_datetime(a.quarter_end)
        expected_start = (end + pd.Timedelta(days=1)) - pd.DateOffset(months=3)
        a = a.loc[end.dt.is_quarter_end & pd.to_datetime(a.quarter_start).eq(expected_start)]
    a["usable_on"] = a[["available_on", "prior_available_on"]].max(axis=1)
    keys = ["corp_code", "rcept_no", "fs_div", "quarter_end", "receipt_date", "available_on", "usable_on"]
    if verify_quarter:
        key = [*keys, "metric"]
        a = a.drop_duplicates([*key, "amount"]).drop_duplicates(key, keep=False)
    wide = a.pivot_table(index=keys, columns="metric", values="amount", aggfunc="first").reset_index()
    wide = wide.reindex(columns=[*keys, "operating_income", "revenue"])
    q = pd.to_datetime(wide.quarter_end).astype("datetime64[ns]")
    versions = pd.DataFrame({
        "corp_code": wide.corp_code.astype(str), "rcept_no": wide.rcept_no.astype(str),
        "receipt_date": pd.to_datetime(wide.receipt_date), "available_on": pd.to_datetime(wide.usable_on),
        "ordering_end": q, "period_end": q, "fiscal_quarter": q.dt.quarter, "version_verified": True,
        "max_input_available_date": pd.to_datetime(wide.usable_on), "currency": "KRW", "scope": wide.fs_div.astype(str),
        "operating_income_q": wide.get("operating_income", np.nan).astype(float),
        "revenue_q": wide.get("revenue", np.nan).astype(float), "history_source": "PR63_2009_2013"})
    if report_quarters is not None:
        key = ["corp_code", "rcept_no", "receipt_date"]
        versions["receipt_date"] = versions.receipt_date.astype("datetime64[ns]")
        versions = versions.drop(columns="fiscal_quarter").merge(report_quarters, on=key, how="left", validate="m:1")
    return versions


def add_versions(history: pd.DataFrame, versions: pd.DataFrame, label: str) -> pd.DataFrame:
    """Fill missing amounts of the same receipt and quarter; append receipts the history lacks. Never replaces."""
    h = history.copy()
    key = ["corp_code", "rcept_no", "period_end", "scope"]
    v = versions.drop_duplicates(key)
    fill = h[key].merge(v[key + ["operating_income_q", "revenue_q"]], on=key, how="left", validate="many_to_one")
    for col in ("operating_income_q", "revenue_q"):
        use = h[col].isna().to_numpy() & fill[col].notna().to_numpy()
        h.loc[use, col] = fill.loc[use, col].to_numpy()
        h.loc[use, "history_source"] = f"filled_from_{label}"
    # Append only quarters with no version on the same availability day: the STEP 19 selector keys on
    # (corp_code, ordering_end) without scope and drops every same-day duplicate, so a CFS + OFS pair
    # would erase a quarter that was usable before. Among new same-day candidates CFS wins (STEP 26 rule).
    taken = set(zip(h.corp_code, h.period_end, pd.to_datetime(h.available_on)))
    new = v.loc[[k not in taken for k in zip(v.corp_code, v.period_end, pd.to_datetime(v.available_on))]]
    new = (new.assign(_cfs=new.scope.ne("CFS")).sort_values(["corp_code", "period_end", "available_on", "_cfs", "rcept_no"])
           .drop_duplicates(["corp_code", "period_end", "available_on"]).drop(columns="_cfs"))
    return pd.concat([h, new], ignore_index=True)


def add_scoped_versions(history: pd.DataFrame, versions: pd.DataFrame, label: str, *,
                        keep_period_evidence=False) -> pd.DataFrame:
    """Keep receipt vintages and scope separate, with each supplement's own verified availability."""
    key = ["corp_code", "rcept_no", "period_end", "scope"]
    amounts = ["operating_income_q", "revenue_q"]
    v = versions.copy()
    for column in ("period_end", "ordering_end", "receipt_date", "available_on", "max_input_available_date"):
        v[column] = pd.to_datetime(v[column]).astype("datetime64[ns]")
    if "invalid_from" in v:
        v["invalid_from"] = pd.to_datetime(v["invalid_from"]).astype("datetime64[ns]")
    v = v.loc[
        verified_period_versions(v) & v.scope.isin(["CFS", "OFS"]) & v.currency.eq("KRW")
        & v.max_input_available_date.le(v.available_on) & v.corp_code.notna() & v.rcept_no.notna()
    ].copy()
    if v.empty:
        return history
    v["corp_code"], v["rcept_no"] = v.corp_code.astype(str), v.rcept_no.astype(str)
    existing = history.loc[verified_period_versions(history)]
    identity = [*key, "receipt_date"]
    # An existing verified value from this exact receipt remains authoritative. Supplements
    # with another receipt stay distinct and cannot change the earlier information set.
    for field in amounts:
        direct = existing.get("recovery_only", pd.Series(False, index=existing.index)).ne(True).fillna(True)
        old = existing.loc[
            np.isfinite(existing[field].astype(float)) & existing.max_input_available_date.le(existing.available_on)
            & existing.currency.eq("KRW") & direct
        ]
        first_known = old.groupby(identity, sort=False, observed=True).available_on.min()
        duplicate = pd.Series(first_known.reindex(pd.MultiIndex.from_frame(v[identity])).to_numpy(), index=v.index)
        v.loc[duplicate.le(v.available_on), field] = np.nan
    keep = np.isfinite(v[amounts].astype(float)).any(axis=1)
    if keep_period_evidence:
        event = [*identity, "available_on", "fiscal_quarter"]
        keep |= ~pd.MultiIndex.from_frame(v[event]).isin(pd.MultiIndex.from_frame(existing[event]))
    v = v.loc[keep].copy()
    v["history_source"] = v.get("history_source", pd.Series(index=v.index, dtype=object)).fillna(label)
    return pd.concat([history, v], ignore_index=True)


def add_pit_legacy_versions(history: pd.DataFrame, versions: pd.DataFrame, label: str) -> pd.DataFrame:
    """Add verified supplements for the original unscoped selector during stage comparisons."""
    validated = add_scoped_versions(history, versions, label)
    v = validated.iloc[len(history):].copy()
    if v.empty:
        return history
    h = history.copy()
    vintage = ["corp_code", "period_end", "available_on"]
    identity = [*vintage, "scope", "rcept_no", "receipt_date", "fiscal_quarter"]
    fields = ["operating_income_q", "revenue_q"]
    recovery = v.get("recovery_only", pd.Series(False, index=v.index)).eq(True).fillna(False)
    direct = h.get("recovery_only", pd.Series(False, index=h.index)).ne(True).fillna(True)
    usable = h.loc[direct & verified_period_versions(h) & h.scope.isin(["CFS", "OFS"]) & h.currency.eq("KRW")
                   & h.max_input_available_date.le(h.available_on)]
    key = ["corp_code", "period_end"]
    for field in fields:
        known = usable.loc[np.isfinite(usable[field].astype(float))].groupby(key, sort=False).available_on.min()
        prior = pd.Series(known.reindex(pd.MultiIndex.from_frame(v[key])).to_numpy(), index=v.index)
        v.loc[recovery & prior.le(v.available_on), field] = np.nan
        # Same-vintage fills use dates and report labels from both sources.
        unexpired = v.get("invalid_from", pd.Series(pd.NaT, index=v.index)).isna()
        supplied = v.loc[unexpired, identity + [field]].dropna().drop_duplicates().drop_duplicates(identity, keep=False)
        matched = h[identity].merge(supplied, on=identity, how="left", validate="m:1")
        fills = (h[field].isna() & verified_period_versions(h)
                 & h.max_input_available_date.le(h.available_on) & matched[field].notna().to_numpy())
        h.loc[fills, field] = matched.loc[fills.to_numpy(), field].to_numpy()
        h.loc[fills, "history_source"] = f"filled_from_{label}"
    fresh = v.loc[
        np.isfinite(v[fields].astype(float)).any(axis=1)
        & ~pd.MultiIndex.from_frame(v[vintage]).isin(pd.MultiIndex.from_frame(h[vintage]))
        & v.period_end.dt.is_quarter_end & v.fiscal_quarter.eq(v.period_end.dt.quarter)
    ]
    fresh = (fresh.sort_values(["scope", "receipt_date"], ascending=[True, False])
             .drop_duplicates([*vintage, "scope", *fields, "fiscal_quarter"])
             .drop_duplicates([*vintage, "scope"], keep=False)
             .drop_duplicates(vintage))
    return pd.concat([h, fresh], ignore_index=True)


def build_sample(root: Path, metric_panel: Path | None = None) -> pd.DataFrame:
    """One row per STEP 31 security-month, with the PIT-checked fields the peer rules need."""
    rim = pd.read_parquet(root / RIM_CURRENT, columns=RIM_COLUMNS)
    panel = load_panel(root)
    debt = pd.read_parquet(metric_panel or root / METRIC_PANEL,
                           columns=["dt", "code", "debt_to_equity", "debt_available_on"])
    debt["dt"] = pd.to_datetime(debt.dt).astype("datetime64[ns]")
    d = rim.merge(panel, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not d._merge.eq("both").all():
        raise ValueError("STEP 31 and STEP 30 samples differ")
    d = d.drop(columns="_merge").merge(debt, on=["dt", "code"], how="left", validate="one_to_one")
    # PIT guards: a value is used only if its availability date is on or before the month-end. Baseline
    # STEP 30 values carry the panel filing date; residual-recovery revenue carries its own receipt date.
    filing = pd.to_datetime(d.financial_available_on)
    residual = pd.to_datetime(d.residual_financial_financial_available_on)
    d["roe_known_on"] = d.available_on.fillna(filing)
    d["revenue_known_on"] = filing.fillna(residual)
    d["debt_known_on"] = pd.to_datetime(d.debt_available_on).fillna(filing)
    d["roe_pit_ok"] = d.roe.isna() | d.roe_known_on.le(d.dt)
    d["revenue_pit_ok"] = d.revenue_yoy.isna() | d.revenue_known_on.le(d.dt)
    d["debt_pit_ok"] = d.debt_to_equity.isna() | d.debt_known_on.le(d.dt)
    d["industry_pit_ok"] = pd.to_datetime(d.industry_available_on).le(d.dt) | d.industry_raw.isna()
    for col, flag in (("roe", "roe_pit_ok"), ("revenue_yoy", "revenue_pit_ok"), ("debt_to_equity", "debt_pit_ok")):
        d.loc[~d[flag], col] = np.nan
    for col in ("roe", "revenue_yoy", "debt_to_equity"):
        d.loc[~np.isfinite(d[col].astype(float)), col] = np.nan
    d = correct_bps(d)
    return d.sort_values(KEYS).reset_index(drop=True)


def correct_bps(d: pd.DataFrame, orders: float = 1.0) -> pd.DataFrame:
    """Use the KRX published BPS of the same day where a filing-based STEP 31 BPS is off by >= one order of
    magnitude (unit or share-count error). STEP 31 rescaled only exact powers of ten
    (within 5%) and only flagged other gaps; its file is left unchanged and the original value is kept."""
    krx = d.krx_bps_observed_krw.astype(float)
    bps = d.bps_krw.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(np.log10(bps / krx))
    fix = d.bps_source.ne("krx_published").fillna(True) & krx.gt(0) & bps.gt(0) & (gap >= orders)
    d["bps_krw_step31"] = bps
    d["bps_corrected_to_krx"] = fix.to_numpy(bool)
    d["bps_krw"] = bps.where(~fix, krx)
    return d
