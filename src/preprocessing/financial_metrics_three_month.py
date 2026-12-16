"""Publish the PR #103 PIT metrics on the existing eligible monthly sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .cashflow_metric_recovery import file_sha256, git_commit, verified_cashflow_candidates
from .final_financial_metric_recovery import common_sample
from .financial_timing import within

KEY = ["dt", "market", "code"]
FILING = ["corp_code", "receipt", "scope", "period_end", "available_on"]
LISTING = ["market", "code", "isin", "listing_date", "spell"]
STAGE = "financial_metrics_three_month"
PROCESSED = Path("data/processed")
CASHFLOW = PROCESSED / "30_integrated_financial_features/cashflow_recovery"
GAPS = PROCESSED / "32_metric_gap_recovery"
LEDGER = PROCESSED / "financial_disclosure_dates.parquet"
REGISTRY = PROCESSED / "filing_and_valuation/10_filing_financials/filing_receipts_full.parquet"
GAP_METRICS = ("roe_verified_ratio", "debt_to_equity", "roa_operating_ttm_review")
CASH_METRICS = ("ocf_yield_ttm_review", "ocf_to_sales_ttm", "fcf_yield")
METRICS = (*GAP_METRICS, "operating_margin_q", "revenue_yoy", *CASH_METRICS,
           "earnings_yield_ttm", "per", "psr_ttm")
LEGACY_CASH = dict(zip(CASH_METRICS, ("ocf_yield_final", "ocf_to_sales_ttm", "fcf_yield_final")))
# STEP 30 lineage of the stored cash-flow values themselves (not of the panel's general filing).
CASH_LINEAGE = ("cashflow_receipt", "cashflow_scope", "cashflow_available_on", "capex_available_on",
                "capex_intangible_zero_rule", "cashflow_ttm_method", "ocf_ttm_final", "capex_ttm_final",
                "revenue_ttm_recomputed", "capex_method", "capex_ttm_recomputed", "cashflow_source", "fcf_ocf_ttm", "ocf_to_sales_ocf_ttm", "ocf_previous_source_available_on")
REUSE_CAUSES = ("input_unlinked", "beyond_lag_limit", "pit_or_scope_failed", "ttm_component_missing",
                "calculation_mismatch")
GAP_FILES = {"roe": "roe/roe_panel.parquet", "debt": "debt/debt_panel.parquet", "roa": "roa/roa_panel.parquet"}
GAP_FIELDS = {
    "roe": ["roe_verified_ratio_recovered", "roe_tier", "issuer_timing_ok", "rcept_no", "scope_used", "period_end", "available_on"],
    "debt": ["debt_to_equity_recovered", "corp_code", "rcept_no", "scope", "period_end", "available_on"],
    "roa": ["roa_recovered_average_assets", "corp_code", "rcept_no", "filing_scope", "period_end", "available_on",
            "assets_prior_same_period_receipt"],
    "final": list(GAP_METRICS),
}


def dates(values):
    return pd.to_datetime(values, errors="coerce").astype("datetime64[ns]").dt.normalize()


def numeric(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def agrees(left, right):
    return pd.Series(np.isclose(numeric(left), numeric(right), rtol=1e-10, atol=1e-12), index=left.index)


def normalize_keys(frame):
    frame = frame.copy()
    frame["dt"] = dates(frame.dt)
    frame["code"] = frame.code.astype("string")
    return frame


def read_panel(paths):
    columns = [*KEY, *LISTING, "vendor_name", "observed_eligible", "issuer_available_on", "issuer_timing_ok", "financial_timing_ok", "industry_timing_ok",
               "industry_raw", "finance_class", "market_cap_krw", "pbr_verified", "pbr_with_supplement",
               "momentum_252d_skip20", "assets", "net_income_ttm", "revenue_ttm", "per_filing_recovered",
               "currency", "revenue_ttm_currency", "operating_cash_flow_ttm", "ppe_purchases_ttm", "intangible_purchases_ttm",
               "capex_ttm", "ocf_previous_source_available_on", "cash_replay_filled",
               "per_recovery_income_ttm_krw", "per_linked_official_receipt_confirmed",
               "per_linked_verified_statement_scope", "cashflow_period_end", "fcf_period_end",
               "ocf_to_sales_period_end", *CASH_LINEAGE, *METRICS, *LEGACY_CASH.values()]
    lineage_prefixes = ("financial_recovery_", "residual_financial_", "residual_cached_",
                        "debt_to_equity_evidence_", "verified_replay_source_", "per_linked_")
    base = [*FILING[:-1], "financial_available_on", "source_input_available_on", "ocf_comparative_available_on"]
    columns += base + [f"{name}_source" for name in METRICS]
    frames = []
    for path in paths:
        existing = pq.ParquetFile(path).schema_arrow.names
        selected = [name for name in existing if name in columns or name.startswith(lineage_prefixes)]
        frame = pd.read_parquet(path, columns=selected)
        frames.append(frame.loc[frame.observed_eligible.eq(True)])
    panel = normalize_keys(pd.concat(frames, ignore_index=True))
    if panel[KEY].isna().any(axis=None) or duplicate_company_months(panel):
        raise ValueError("Missing or duplicate eligible decision key")
    panel["dated_issuer_corp_code"] = dated_issuers(panel)
    return panel


def duplicate_company_months(frame):
    return int(frame.assign(month=frame.dt.dt.to_period("M")).duplicated(["month", "code"]).sum())


def dated_issuers(panel):
    """Reuse available issuer evidence within the identical dated KRX listing spell."""
    rows = panel.dropna(subset=LISTING)
    source = rows.loc[rows.issuer_timing_ok.eq(True) & rows.corp_code.notna(), LISTING + ["corp_code", "issuer_available_on"]].copy()
    source["issuer_available_on"] = dates(source.issuer_available_on)
    source = source.groupby(LISTING + ["corp_code"], as_index=False).issuer_available_on.min()
    keys = rows[LISTING + ["dt"]].assign(row=rows.index)
    candidates = keys.merge(source, on=LISTING, how="inner")
    candidates = candidates.loc[candidates.issuer_available_on.le(candidates.dt)]
    candidates = candidates.loc[~candidates.row.duplicated(keep=False)]
    return candidates.set_index("row").corp_code.reindex(panel.index)


def read_receipts(ledger, registry):
    cols = ["rcept_no", "corp_code", "stock_code", "corp_name", "corp_cls", "period_year", "period_month", "rcept_dt", "available_date"]
    actual = pd.read_parquet(ledger, filters=[("rcept_dt_source", "=", "actual")], columns=cols)
    actual = actual.rename(columns={"rcept_no": "receipt", "stock_code": "code", "rcept_dt": "receipt_date"})
    month = pd.to_datetime(dict(year=actual.period_year, month=actual.period_month, day=1), errors="coerce")
    actual["period_month"] = month.dt.to_period("M")
    actual["receipt_date"] = dates(actual.receipt_date)
    actual["available_date"] = dates(actual.available_date)
    expected_day = pd.to_datetime(actual.receipt.str[:8], format="%Y%m%d", errors="coerce")
    actual = actual.loc[expected_day.eq(actual.receipt_date) & actual.available_date.ge(actual.receipt_date)]
    actual["market"] = actual.corp_cls.map({"Y": "KOSPI", "K": "KOSDAQ"})
    actual = actual[["receipt", "corp_code", "code", "corp_name", "market", "period_month", "receipt_date", "available_date"]].drop_duplicates()
    actual = actual.loc[~actual.receipt.duplicated(keep=False)].set_index("receipt")

    exact = pd.read_parquet(registry, columns=["rcept_no", "report_period_end", "corp_code", "ticker", "receipt_date"])
    exact["period_end"] = dates(exact.report_period_end)
    exact["receipt_date"] = dates(exact.receipt_date)
    exact = exact[["rcept_no", "period_end", "corp_code", "ticker", "receipt_date"]].drop_duplicates()
    exact = exact.loc[~exact.rcept_no.duplicated(keep=False)].set_index("rcept_no")
    matched = actual.join(exact.rename(columns={"corp_code": "corp_code_exact", "receipt_date": "receipt_date_exact"}))
    consistent = matched.corp_code.eq(matched.corp_code_exact) & matched.receipt_date.eq(matched.receipt_date_exact)
    consistent &= matched.period_month.eq(matched.period_end.dt.to_period("M"))
    matched["exact_period_end"] = matched.period_end.where(consistent)
    return matched[[*actual.columns, "exact_period_end"]]


def issuer_name(values):
    return (values.astype("string").str.normalize("NFKC").str.casefold().str.replace(r"\s+", "", regex=True)
            .str.replace(r"^(?:주식회사|\(주\))|(?:주식회사|\(주\))$", "", regex=True).replace("", pd.NA))


def historical_issuers(panel, receipts):
    """Link missing issuers by contemporaneous official names, ticker, market and current listing spell."""
    missing = panel.corp_code.isna() & panel.per_linked_corp_code.isna()
    missing &= panel[LISTING].notna().all(axis=1) & panel.vendor_name.notna()
    rows = panel.loc[missing, KEY + ["listing_date", "vendor_name"]].copy()
    rows["name"] = issuer_name(rows.vendor_name)
    rows["listing_date"] = dates(rows.listing_date)
    official = receipts.reset_index()[["receipt", "market", "code", "corp_name", "corp_code", "receipt_date", "available_date"]].copy()
    official["name"] = issuer_name(official.corp_name)
    official = official.dropna(subset=["market", "code", "name", "corp_code"])
    matching = rows.dropna(subset=["name"])
    matching = matching.assign(row=matching.index)
    matching = matching.merge(official, on=["market", "code", "name"])
    matching = matching.loc[matching.receipt_date.ge(matching.listing_date) & matching.available_date.le(matching.dt)]
    matching = matching.loc[matching.groupby("row").corp_code.transform("nunique").eq(1)]
    matching = matching.sort_values(["available_date", "receipt"]).drop_duplicates("row", keep="last").set_index("row")
    return matching[["corp_code", "receipt", "available_date"]].add_prefix("historical_issuer_").reindex(panel.index)


def panel_filing(panel, prefix="", dependencies=()):
    out = pd.DataFrame(index=panel.index)
    for field in FILING[:-1]:
        out[field] = panel[f"{prefix}{field}"]
    available = [f"{prefix}financial_available_on", *dependencies]
    out["available_on"] = pd.concat([dates(panel[name]) for name in available], axis=1).max(axis=1)
    return out


def verified_filing(frame, panel, receipts):
    receipt = frame.receipt.astype("string")
    period, available = dates(frame.period_end), dates(frame.available_on)
    official = receipts.reindex(receipt).set_axis(frame.index)
    matching_issuer = frame.corp_code.eq(official.corp_code) & frame.corp_code.notna()
    own = panel.issuer_timing_ok.eq(True) & panel.corp_code.eq(frame.corp_code)
    alternate = (panel.per_linked_official_receipt_confirmed.eq(True)
                 & panel.per_linked_corp_code.eq(frame.corp_code)
                 & dates(panel.per_linked_issuer_available_on).le(panel.dt))
    dated = panel.dated_issuer_corp_code.eq(frame.corp_code) & official.code.eq(panel.code)
    recovered = panel.get("historical_issuer_corp_code", pd.Series(pd.NA, index=panel.index))
    safe_issuer = matching_issuer & (own | alternate | dated | recovered.eq(frame.corp_code))
    scope = frame.scope.isin(("CFS", "OFS")) & (~panel.scope.isin(("CFS", "OFS")) | frame.scope.eq(panel.scope))
    safe_period = period.dt.to_period("M").eq(official.period_month) & (
        official.exact_period_end.isna() | period.eq(official.exact_period_end))
    safe_time = (available.ge(official.available_date) & available.le(panel.dt)
                 & period.lt(official.receipt_date) & period.le(panel.dt))
    return (safe_issuer & scope & safe_period & safe_time).fillna(False)


def candidate(filing, values, source):
    return filing.assign(value=numeric(values), source=source)


def base_candidate(panel, metric):
    source = panel.get(f"{metric}_source", pd.Series(pd.NA, index=panel.index, dtype="string"))
    replay_name = {"roa_operating_ttm_review": "roa", "ocf_yield_ttm_review": "ocf_yield"}.get(metric, metric)
    replay = panel.get(f"verified_replay_source_{replay_name}", pd.Series(pd.NA, index=panel.index, dtype="string"))
    own_dependencies = ["source_input_available_on"]
    if metric in CASH_METRICS:
        own_dependencies.append("ocf_comparative_available_on")
    filing = panel_filing(panel, dependencies=own_dependencies)
    known = panel.financial_timing_ok.eq(True)
    origin = pd.Series("step30_panel", index=panel.index, dtype="string")
    routes = [
        (source.isin(("dart_integrated_accounts", "dart_relinked_actual_receipt")), "financial_recovery_"),
        (replay.notna(), "residual_financial_"),
    ]
    if metric == "debt_to_equity":
        routes.append((source.eq("same_statement_balance_totals"), "debt_to_equity_evidence_"))
    for mask, prefix in routes:
        dependencies = [name for name in panel if name.startswith(prefix) and name.endswith("_available_on")]
        if prefix == "residual_financial_" and metric == "roe_verified_ratio":
            dependencies.append("residual_cached_roe_opening_available_on")
        alternative = panel_filing(panel, prefix, dependencies)
        mask = mask.fillna(False)
        filing.loc[mask] = alternative.loc[mask]
        known |= mask
        origin.loc[mask] = prefix.rstrip("_")
    return candidate(filing, panel[metric].where(known), origin)


def valuation_candidates(panel, metric):
    base = base_candidate(panel, metric)
    cap = numeric(panel.market_cap_krw).where(lambda values: values.gt(0))
    if metric == "psr_ttm":
        return [base.assign(value=base.value.where(agrees(base.value, cap / panel.revenue_ttm)))]
    income = numeric(panel.per_recovery_income_ttm_krw)
    own_income = numeric(panel.net_income_ttm)
    if metric == "per":
        own_value = cap / own_income.where(own_income.gt(0))
        linked_value = cap / income.where(income.gt(0))
    else:
        own_value, linked_value = own_income / cap, income / cap
    base["value"] = base.value.where(agrees(base.value, own_value))
    linked = (panel.per_linked_official_receipt_confirmed.eq(True) & panel.per_linked_verified_statement_scope.eq(True)
              & agrees(panel[metric], linked_value))
    # A matching amount alone cannot disambiguate two filings carrying the same amount.
    linked &= base.value.isna() | panel.per_filing_recovered.eq(True)
    base["value"] = base.value.mask(panel.per_filing_recovered.eq(True))
    return [base, candidate(panel_filing(panel, "per_linked_"), panel[metric].where(linked), "verified_per_link")]


def align(frame, panel, *, market=True):
    keys = KEY if market else ["dt", "code"]
    keyed = normalize_keys(frame).set_index(keys)
    target = pd.MultiIndex.from_frame(panel[keys])
    if not keyed.index.is_unique or not target.isin(keyed.index).all() or len(keyed) != len(target):
        raise ValueError(f"Recovery decision keys do not match the original sample ({keys})")
    return keyed.reindex(target).set_axis(panel.index)


def gap_candidate(panel, frame, name):
    if name == "roe":
        value = frame.roe_verified_ratio_recovered.where(frame.roe_tier.eq("T1_strict") & frame.issuer_timing_ok.eq(True))
        filing = frame.rename(columns={"rcept_no": "receipt", "scope_used": "scope"}).assign(corp_code=panel.corp_code)
        return candidate(filing[FILING], value, "step32_roe")
    if name == "debt":
        return candidate(frame.rename(columns={"rcept_no": "receipt"})[FILING], frame.debt_to_equity_recovered, "step32_debt")
    filing = frame.rename(columns={"rcept_no": "receipt", "filing_scope": "scope"})[FILING].copy()
    prior_on = pd.to_datetime(frame.assets_prior_same_period_receipt.str[:8], format="%Y%m%d", errors="coerce")
    valid = prior_on.notna() & prior_on.le(dates(filing.available_on))
    return candidate(filing, frame.roa_recovered_average_assets.where(valid), "step32_roa")


def choose(panel, receipts, baseline, proposals, months):
    """Prefer the newest eligible filing period, retaining the baseline for the same period."""
    result = baseline.assign(period_end=dates(baseline.period_end), available_on=dates(baseline.available_on))
    kept = (result.value.notna() & verified_filing(result, panel, receipts)
            & within(panel.dt, result.period_end, months))
    result = result.where(kept)
    for frame in proposals:
        frame = frame.assign(period_end=dates(frame.period_end), available_on=dates(frame.available_on))
        valid = frame.value.notna() & verified_filing(frame, panel, receipts) & within(panel.dt, frame.period_end, months)
        newer = frame.period_end.gt(result.period_end) | (frame.period_end.eq(result.period_end)
                                                           & frame.available_on.gt(result.available_on))
        take = valid & (result.value.isna() | (newer & ~kept) | frame.period_end.gt(result.period_end))
        result.loc[take, :] = frame.loc[take, result.columns]
    result["baseline_eligible"] = kept
    return result


def cashflow_links(panel, receipts):
    own = panel_filing(panel)
    alt = panel_filing(panel, "per_linked_")
    own_ok = verified_filing(own, panel, receipts)
    alt_ok = verified_filing(alt, panel, receipts) & panel.per_linked_verified_statement_scope.eq(True)
    parts = []
    for filing, eligible in ((own, own_ok), (alt, alt_ok)):
        matched = panel.loc[eligible, KEY + ["market_cap_krw"]].join(filing.loc[eligible, ["corp_code", "scope"]])
        parts.append(matched)
    # An official receipt on its own still does not establish a statement scope. Search
    # both scopes only for verified issuers whose existing filing has no scope evidence.
    unknown = ~(own_ok | alt_ok) & ~panel.scope.isin(("CFS", "OFS"))
    for filing in (own, alt):
        proof = filing.assign(scope="CFS")
        eligible = unknown & verified_filing(proof, panel, receipts)
        matched = panel.loc[eligible, KEY + ["market_cap_krw"]].join(filing.loc[eligible, ["corp_code"]])
        parts.extend(matched.assign(scope=scope) for scope in ("CFS", "OFS"))
    proved_issuer = panel.dated_issuer_corp_code
    if "historical_issuer_corp_code" in panel:
        proved_issuer = proved_issuer.combine_first(panel.historical_issuer_corp_code)
    dated = ~(own_ok | alt_ok) & proved_issuer.notna()
    dated_rows = panel.loc[dated, KEY + ["market_cap_krw", "scope"]].assign(corp_code=proved_issuer.loc[dated])
    known_scope = dated_rows.scope.isin(("CFS", "OFS"))
    parts.append(dated_rows.loc[known_scope])
    parts.extend(dated_rows.loc[~known_scope].assign(scope=scope) for scope in ("CFS", "OFS"))
    return pd.concat(parts, ignore_index=True).drop_duplicates(KEY + ["corp_code", "scope"])


def finance_subindustry(panel):
    industry = panel.industry_raw.where(panel.industry_timing_ok.eq(True)).astype("string")
    result = pd.Series("비금융", index=panel.index, dtype="string")
    finance = panel.finance_class.eq("financial") | industry.str.contains("금융|은행|보험|증권", na=False)
    result.loc[finance] = "기타 금융"
    result.loc[finance & industry.str.contains("은행|저축기관|신용조합", na=False)] = "은행 및 금융업"
    result.loc[finance & industry.str.contains("증권|선물중개|금융투자", na=False)] = "증권"
    result.loc[finance & industry.str.contains("보험|재보험|연금", na=False)] = "보험"
    return result


def account_slice(cash, panel, metric):
    selected = cash.loc[cash.metric.eq(LEGACY_CASH[metric])].set_index(KEY)
    target = pd.MultiIndex.from_frame(panel[KEY])
    if not selected.index.is_unique or not selected.index.isin(target).all():
        raise ValueError(f"Invalid receipt-backed cash-flow decision keys for {metric}")
    return selected.reindex(target).set_axis(panel.index)


def original_cashflow(panel, metric, before):
    """Carry over the identifiable same-filing STEP 30 amounts with complete CAPEX provenance."""
    dependencies = ["source_input_available_on", "ocf_comparative_available_on", "ocf_previous_source_available_on"]
    filing = panel_filing(panel, dependencies=dependencies)
    safe = panel.financial_timing_ok.eq(True) & panel.currency.eq("KRW")
    cap = numeric(panel.market_cap_krw).where(lambda value: value.gt(0))
    ocf = numeric(panel.operating_cash_flow_ttm)
    details = pd.DataFrame({"ocf_ttm": ocf, "method": "existing_step30_contiguous_quarters"}, index=panel.index)
    if metric == "fcf_yield":
        ppe = -numeric(panel.ppe_purchases_ttm)
        intangible = -numeric(panel.intangible_purchases_ttm)
        safe &= ppe.ge(0) & intangible.ge(0) & agrees(panel.capex_ttm, ppe + intangible)
        safe &= ~panel.cash_replay_filled.eq(True)
        computed = (ocf - ppe - intangible) / cap
        details["capex_tangible_ttm"], details["capex_intangible_ttm"] = ppe, intangible
    elif metric == "ocf_to_sales_ttm":
        revenue = numeric(panel.revenue_ttm).where(lambda value: value.ne(0))
        safe &= panel.revenue_ttm_currency.eq("KRW")
        computed = ocf / revenue
        details["revenue_ttm"] = revenue
    else:
        computed = ocf / cap
    safe &= agrees(before, computed)
    return candidate(filing, before.where(safe), "step30_verified_cashflow"), details


def krw_cashflow_receipts(paths):
    """Receipts whose stored OCF account rows are all denominated in KRW."""
    with duckdb.connect() as con:
        rows = con.execute("""
            select rcept_no from read_parquet(?, union_by_name = true)
            where item = 'ocf' and rcept_no is not null
            group by rcept_no having bool_and(coalesce(currency, '') = 'KRW')""",
                           [[Path(path).as_posix() for path in paths]]).fetchall()
    return {receipt for (receipt,) in rows}


def cashflow_lineage(panel, receipts, metric):
    """Filing evidence of the stored STEP 30 cash-flow value: its own anchor receipt and dependencies."""
    receipt = panel.cashflow_receipt.astype("string")
    official = receipts.reindex(receipt).set_axis(panel.index)
    anchor = dates(panel.cashflow_period_end)
    own_end = {"fcf_yield": "fcf_period_end", "ocf_to_sales_ttm": "ocf_to_sales_period_end"}.get(metric)
    oldest = anchor if own_end is None else pd.concat([anchor, dates(panel[own_end])], axis=1).min(axis=1)
    dependencies = ["cashflow_available_on", "ocf_comparative_available_on", "ocf_previous_source_available_on"]
    if metric == "fcf_yield":
        dependencies.append("capex_available_on")
    available = pd.concat([dates(panel[name]) for name in dependencies], axis=1).max(axis=1)
    filing = pd.DataFrame({"corp_code": official.corp_code, "receipt": receipt, "scope": panel.cashflow_scope,
                           "period_end": anchor, "available_on": available}, index=panel.index)
    return filing, oldest, official


def cashflow_reuse(panel, receipts, metric, before, months):
    """Classify each stored value: NA when it is reusable, otherwise the first failed requirement."""
    filing, oldest, official = cashflow_lineage(panel, receipts, metric)
    cap = numeric(panel.market_cap_krw).where(lambda value: value.gt(0))
    ocf = numeric(panel.ocf_ttm_final)
    details = pd.DataFrame(index=panel.index)
    if metric == "fcf_yield":
        ocf = numeric(panel.fcf_ocf_ttm).combine_first(ocf)
        capex = numeric(panel.capex_ttm_final).abs()
        tangible, intangible = -numeric(panel.ppe_purchases_ttm), -numeric(panel.intangible_purchases_ttm)
        computed = (ocf - capex) / cap
        # Both acquisition lines must be observed; an intangible total assumed to be zero is not evidence.
        # STEP 30 recomputation parsed both lines (tangible + intangible) unless it flagged the zero rule;
        # it kept only their sum, so the total stands as the evidence for those rows.
        split = tangible.ge(0) & intangible.ge(0) & agrees(capex, tangible + intangible)
        parsed_sum = (panel.capex_method.isin(("total", "component_sum")) & panel.capex_intangible_zero_rule.eq(False)
                      & agrees(capex, numeric(panel.capex_ttm_recomputed).abs()))
        components = (split | parsed_sum) & capex.ge(0) & ~panel.capex_intangible_zero_rule.eq(True)
        details["capex_tangible_ttm"] = tangible.where(split)
        details["capex_intangible_ttm"] = intangible.where(split)
        details["capex_total_ttm"] = capex
    elif metric == "ocf_to_sales_ttm":
        ocf = numeric(panel.ocf_to_sales_ocf_ttm).combine_first(ocf)
        revenue = numeric(panel.revenue_ttm_recomputed).combine_first(numeric(panel.revenue_ttm))
        computed = ocf / revenue.where(revenue.ne(0))
        components = revenue.notna()
        details["revenue_ttm"] = revenue
    else:
        computed = ocf / cap
        components = ocf.notna()
    details["ocf_ttm"] = ocf
    details["method"] = "step30_" + panel.cashflow_ttm_method.astype("string")
    components &= panel.cashflow_ttm_method.notna()
    linked = filing.receipt.notna() & official.corp_code.notna() & filing.period_end.notna()
    fresh = oldest.notna() & within(panel.dt, oldest, months)
    # STEP 30 recomputation only reads KRW facts, so a missing panel currency is not a doubt for those values.
    krw = panel.currency.eq("KRW") | (panel.currency.isna() & (
        panel.cashflow_source.astype("string").str.startswith("recomputed")
        | panel.get("cashflow_receipt_krw", pd.Series(False, index=panel.index)).eq(True)))
    pit = verified_filing(filing, panel, receipts) & filing.available_on.le(panel.dt) & krw
    cause = pd.Series(pd.NA, index=panel.index, dtype="string")
    for name, failed in zip(REUSE_CAUSES, (~linked, ~fresh, ~pit, ~components, ~agrees(before, computed))):
        cause = cause.mask(cause.isna() & before.notna() & failed.fillna(True), name)
    return candidate(filing, before.where(before.notna() & cause.isna()), "step30_cashflow_lineage"), cause, details


def metric_results(panel, receipts, gaps, cash, lag=3):
    gap_names = dict(zip(GAP_METRICS, GAP_FILES))
    for metric in METRICS:
        baseline = base_candidate(panel, metric)
        before = numeric(panel[metric])
        proposals = []
        details = None
        if metric in gap_names:
            name = gap_names[metric]
            before = numeric(gaps["final"][metric])
            proposals = [gap_candidate(panel, gaps[name], name)]
        if metric in LEGACY_CASH:
            before = numeric(panel[LEGACY_CASH[metric]])
            proof = account_slice(cash, panel, metric)
            baseline, baseline_detail = original_cashflow(panel, metric, before)
            # A stored value is also reusable through its own cash-flow lineage when the panel's
            # general filing cannot prove it; both routes are re-verified in choose().
            lineage, causes, lineage_detail = cashflow_reuse(panel, receipts, metric, before, lag)
            general = baseline.assign(period_end=dates(baseline.period_end), available_on=dates(baseline.available_on))
            general_ok = (general.value.notna() & verified_filing(general, panel, receipts)
                          & within(panel.dt, general.period_end, lag))
            lineage = lineage.assign(period_end=dates(lineage.period_end), available_on=dates(lineage.available_on))
            baseline = general.where(general_ok, lineage)
            proposal = candidate(proof[FILING], proof.value, "receipt_accounts")
            same = agrees(before, proposal.value)
            proposal["source"] = proposal.source.where(~same, "verified_previous_cashflow")
            proposal["value"] = proposal.value.where(~same, before)
            selected = choose(panel, receipts, baseline, [proposal], lag)
            existing = selected.source.isin(("step30_verified_cashflow", "step30_cashflow_lineage"))
            details = proof.where(~existing)
            for field in baseline_detail:
                details[field] = details[field].where(~existing, baseline_detail[field])
            reused = selected.source.eq("step30_cashflow_lineage")
            for field in lineage_detail:
                kept = details[field] if field in details else pd.Series(pd.NA, index=panel.index)
                details[field] = lineage_detail[field].where(reused, kept)
            details["reuse_cause"] = causes.where(~general_ok)
            yield metric, before, selected, details
            continue
        elif metric in {"earnings_yield_ttm", "per", "psr_ttm"}:
            baseline, *proposals = valuation_candidates(panel, metric)
        yield metric, before, choose(panel, receipts, baseline, proposals, lag), details


def coverage_rows(panel, metric, before, selected):
    industry = panel.industry_raw.where(panel.industry_timing_ok.eq(True)).fillna("미분류")
    finance = finance_subindustry(panel)
    dimensions = {
        "overall": pd.Series("all", index=panel.index), "year": panel.dt.dt.year.astype(str),
        "market": panel.market, "industry": industry,
    }
    if metric == "ocf_yield_ttm_review":
        dimensions["finance_sector"] = finance.where(finance.eq("비금융"), "금융업 전체")
        dimensions["finance_subindustry"] = finance
    observed = {"previous": before, "primary": selected.value}
    observations = pd.DataFrame({f"{name}_missing": values.isna() for name, values in observed.items()})
    observations["recovered_from_previous_missing"] = before.isna() & selected.value.notna()
    observations["previous_excluded"] = before.notna() & selected.value.isna()
    for name, groups in dimensions.items():
        summary = observations.groupby(groups, dropna=False).agg(["size", "sum"])
        for group, row in summary.iterrows():
            n = int(row["primary_missing", "size"])
            missing = {name: int(row[f"{name}_missing", "sum"]) for name in observed}
            yield {"metric": metric, "dimension": name, "group": group, "sample": n,
                   "recovered_from_previous_missing": int(row["recovered_from_previous_missing", "sum"]),
                   "previous_excluded": int(row["previous_excluded", "sum"]),
                   **{f"{name}_missing": total for name, total in missing.items()},
                   **{f"{name}_missing_pct": round(100 * total / n, 6) for name, total in missing.items()}}


def cash_reconciliation(panel, metric, before, selected, details, lag):
    """Account for every stored STEP 30 cash-flow value: kept, reused, replaced or lost and why."""
    present = before.notna()
    status = pd.Series(pd.NA, index=panel.index, dtype="string")
    status.loc[present & selected.source.eq("step30_verified_cashflow")] = "kept_general_filing"
    status.loc[present & selected.source.eq("step30_cashflow_lineage")] = "reused_cashflow_lineage"
    status.loc[present & selected.source.eq("verified_previous_cashflow")] = "reconfirmed_by_receipt_accounts"
    status.loc[present & selected.source.eq("receipt_accounts")] = "replaced_by_verified_receipt"
    lost = present & selected.value.isna()
    status.loc[lost] = "lost_" + details.reuse_cause.where(lost).fillna("unexplained")
    frame = pd.DataFrame({"year": panel.dt.dt.year.astype(str), "status": status}).loc[present]
    for dimension, groups in (("overall", pd.Series("all", index=frame.index)), ("year", frame.year)):
        counts = frame.groupby([groups.rename("group"), "status"]).size()
        for (group, name), rows in counts.items():
            yield {"metric": metric, "lag_months": lag, "dimension": dimension, "group": group, "status": name,
                   "rows": int(rows)}


def fcf_causes(panel, primary, ocf_details):
    missing = primary.isna()
    labels = ocf_details.fcf_anchor_missing_cause.astype("string").fillna("no_verified_ocf_ttm")
    labels = labels.mask(ocf_details.value.notna() & ocf_details.fcf_anchor_missing_cause.isna(), "other_fcf_lineage_failure")
    labels = labels.mask(~numeric(panel.market_cap_krw).gt(0), "missing_market_cap")
    frame = pd.DataFrame({"year": panel.dt.dt.year, "cause": labels, "industry": finance_subindustry(panel)})
    return frame.loc[missing].groupby(["year", "industry", "cause"]).size().reset_index(name="rows")


def audit_links(panel, output, links):
    """Reproduce the previous OCF missing-link cohorts and retain exact evidence by decision key."""
    missing = numeric(panel.ocf_yield_final).isna() & numeric(panel.market_cap_krw).gt(0)
    issuer = panel.corp_code.notna() | panel.per_linked_corp_code.notna()
    scope = panel.scope.isin(("CFS", "OFS")) | (
        panel.per_linked_scope.isin(("CFS", "OFS")) & panel.per_linked_receipt.notna())
    fields = [f"ocf_yield_ttm_review_{field}" for field in FILING]
    records = output[KEY + fields].copy()
    records = records.join(panel[["historical_issuer_corp_code", "historical_issuer_receipt", "historical_issuer_available_date"]])
    records["previous_link_cohort"] = pd.Series(pd.NA, index=panel.index, dtype="string")
    records.loc[missing & ~issuer, "previous_link_cohort"] = "issuer_unlinked"
    records.loc[missing & issuer & ~scope, "previous_link_cohort"] = "statement_scope_unknown"
    records = records.loc[records.previous_link_cohort.notna()].copy()
    dated_rows = pd.MultiIndex.from_frame(links[KEY])
    has_candidate = pd.MultiIndex.from_frame(records[KEY]).isin(dated_rows)
    verified = records.ocf_yield_ttm_review_receipt.notna()
    has_issuer = records.historical_issuer_receipt.notna()
    records["resolution"] = np.select(
        [verified, has_issuer, has_candidate], ["receipt_scope_and_ocf_verified", "issuer_verified_ocf_unverified",
                                                "issuer_scope_candidate_ocf_unverified"],
        default="unresolved")
    return records, records.groupby(["previous_link_cohort", "resolution"]).size().reset_index(name="rows")


def sample_rows(panel, previous, primary, lag=6):
    counts = []
    periods = {"all": panel.dt.notna(), "development": panel.dt.dt.year.le(2023), "evaluation": panel.dt.dt.year.ge(2024)}
    market_fields = ["pbr_verified", "pbr_with_supplement", "momentum_252d_skip20"]
    variants = {"previous": previous, f"primary_{lag}m": primary}
    for variant, metrics in variants.items():
        values = panel[market_fields].join(metrics[list(METRICS)])
        for scope, mask in periods.items():
            rows = values.loc[mask]
            counts.append({"variant": variant, "phase": scope, "eligible_rows": len(rows), **common_sample(rows),
                           "all_cashflow_metrics": int(rows[list(CASH_METRICS)].notna().all(axis=1).sum())})
    return pd.DataFrame(counts)


def validation_rows(panel, receipts, metric, before, selected, details, lag=3):
    admitted = selected.value.notna()
    verified = verified_filing(selected, panel, receipts)
    past = within(panel.dt, selected.period_end, lag)
    timing = selected.available_on.le(panel.dt)
    missing = ~admitted
    before_present = before.notna()
    changed = before_present & admitted & ~agrees(before, selected.value)
    bad_capex = pd.Series(False, index=panel.index)
    bad_dependency = pd.Series(False, index=panel.index)
    if details is not None:
        for name in (column for column in details if column.endswith("annual_receipt") or column == "prior_interim_receipt"):
            dependency = details[name].astype("string")
            official = receipts.reindex(dependency).set_axis(dependency.index)
            valid = (official.available_date.le(selected.available_on)
                     & official.corp_code.eq(selected.corp_code))
            bad_dependency |= admitted & dependency.notna() & ~valid.fillna(False)
    if metric == "fcf_yield":
        tangible, intangible = details.capex_tangible_ttm, details.capex_intangible_ttm
        split = tangible.ge(0) & intangible.ge(0)
        total = (tangible + intangible).where(split)
        if "capex_total_ttm" in details:
            # A parsed tangible + intangible sum without its split (STEP 30 lineage) is checked as a total.
            reused = selected.source.eq("step30_cashflow_lineage")
            total = total.where(~reused | split, details.capex_total_ttm.where(reused))
        implied = (details.ocf_ttm - total) / panel.market_cap_krw
        bad_capex = admitted & (~total.ge(0) | ~agrees(selected.value, implied))
    checks = {"available_after_dt": admitted & ~timing, "period_outside_limit": admitted & ~past,
              "unverified_issuer_scope_or_receipt": admitted & ~verified, "invalid_capex": bad_capex,
              "unverified_or_late_cashflow_dependency": bad_dependency,
              "eligible_baseline_lost": selected.baseline_eligible & missing}
    if any(mask.any() for mask in checks.values()):
        raise ValueError(f"PIT validation failed for {metric}")
    audit = {"previous_available": before_present, "final_available": admitted,
             "recovered_from_missing": ~before_present & admitted, "previous_excluded": before_present & missing,
             "previous_changed": changed, "eligible_baseline": selected.baseline_eligible}
    for name, mask in (checks | audit).items():
        yield {"metric": metric, "lag_months": lag, "check": name, "rows": int(mask.sum())}


def input_manifest(paths):
    root = Path.cwd()
    return [{"name": path.name, "path": (path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name)
             if path.is_absolute() else path.as_posix(),
             "sha256": file_sha256(path), "bytes": path.stat().st_size} for path in paths]


def read_gaps(args, panel):
    if args.gap_evidence:
        bundled = align(pd.read_parquet(args.gap_evidence), panel)
        gaps = {name: bundled[[f"{name}_{field}" for field in fields]].set_axis(fields, axis=1)
                for name, fields in GAP_FIELDS.items()}
        inputs = {"published_gap_evidence": input_manifest([args.gap_evidence])[0]}
        if args.updated_gap_final is not None:
            refresh_roa(args.updated_gap_final, args.roa_input, panel, gaps)
            inputs["updated_gap_final"] = input_manifest([args.updated_gap_final])[0]
            if args.roa_input is not None:
                inputs["updated_roa_lineage"] = input_manifest([args.roa_input])[0]
        return gaps, inputs
    paths = {name: args.gaps / path for name, path in GAP_FILES.items()}
    paths["final"] = args.gaps / "final/metric_panel.parquet"
    if args.roa_input:
        paths["roa"] = args.roa_input
    gaps = {}
    for name, path in paths.items():
        keys = KEY if name == "roe" else ["dt", "code"]
        gaps[name] = align(pd.read_parquet(path, columns=keys + GAP_FIELDS[name]), panel, market=name == "roe")
    return gaps, {name: input_manifest([path])[0] for name, path in paths.items()}


def refresh_roa(final_path, detail_path, panel, gaps):
    """Pin the newest shared values and reuse new source lineage only for exact matches."""
    metric = "roa_operating_ttm_review"
    shared = align(pd.read_parquet(final_path, columns=["dt", "code", *GAP_METRICS, "roa_rcept_no", "roa_available_on"]),
                   panel, market=False)
    changed = ~gaps["final"][metric].eq(shared[metric]) & (gaps["final"][metric].notna() | shared[metric].notna())
    gaps["final"] = shared[list(GAP_METRICS)]
    gaps["roa"].loc[changed, "roa_recovered_average_assets"] = np.nan
    if detail_path is None:
        return
    detail = align(pd.read_parquet(detail_path, columns=["dt", "code", *GAP_FIELDS["roa"]]), panel, market=False)
    matches = (changed & agrees(shared[metric], detail.roa_recovered_average_assets)
               & shared.roa_rcept_no.eq(detail.rcept_no) & dates(shared.roa_available_on).eq(dates(detail.available_on)))
    gaps["roa"].loc[matches] = detail.loc[matches]


def build(args):
    paths = sorted(args.panel.glob("*/year=*/valuation_pit_panel.parquet"))
    if not paths:
        raise FileNotFoundError(f"No materialized STEP 30 partitions in {args.panel}")
    panel = read_panel(paths)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    gaps, gap_inputs = read_gaps(args, panel)
    receipts = read_receipts(args.ledger, args.registry)
    panel = panel.join(historical_issuers(panel, receipts))
    panel["cashflow_receipt_krw"] = panel.cashflow_receipt.isin(krw_cashflow_receipts(args.accounts))
    links = cashflow_links(panel, receipts)
    print(f"Eligible firm-months {len(panel):,}, verified issuer-scope candidates {len(links):,}", flush=True)
    cash = verified_cashflow_candidates(links, ledger_path=args.ledger, extra_accounts=args.accounts, max_lag_months=args.max_lag_months)
    print(f"Receipt-backed CF ratios {args.max_lag_months}m {len(cash):,}", flush=True)
    previous, primary, coverage, validation, reconciliation = {}, {}, [], [], []
    columns = {name: panel[name] for name in [*KEY, "observed_eligible", "industry_raw", "finance_class"]}
    columns["finance_subindustry"] = finance_subindustry(panel)
    for metric, before, selected, details in metric_results(panel, receipts, gaps, cash, args.max_lag_months):
        previous[metric], primary[metric] = before, selected.value
        columns[metric], columns[f"{metric}_previous"] = selected.value, before
        columns.update({f"{metric}_{field}": selected[field] for field in [*FILING, "source"]})
        if details is not None:
            proof = details
            evidence = ["method", "annual_receipt", "prior_interim_receipt", "ocf_ttm"]
            if metric == "fcf_yield":
                evidence += ["capex_tangible_ttm", "capex_intangible_ttm", "tangible_annual_receipt", "intangible_annual_receipt",
                             "capex_component_sum"]
            elif metric == "ocf_to_sales_ttm":
                evidence += ["revenue_ttm", "revenue_annual_receipt"]
            columns.update({f"{metric}_{field}": proof[field].where(selected.value.notna()) for field in evidence})
        coverage += coverage_rows(panel, metric, before, selected)
        if details is not None:
            reconciliation += cash_reconciliation(panel, metric, before, selected, details, args.max_lag_months)
        validation += validation_rows(panel, receipts, metric, before, selected, details, args.max_lag_months)
        print(f"{metric}: {args.max_lag_months}m available {selected.value.notna().sum():,}", flush=True)
    final, previous = pd.DataFrame(primary), pd.DataFrame(previous)
    outside = pd.DataFrame(columns)
    recovered, link_counts = audit_links(panel, outside, links)
    validation.append({"metric": "all", "lag_months": args.max_lag_months, "check": "duplicate_company_month", "rows": duplicate_company_months(outside)})
    tables = {
        "coverage": pd.DataFrame(coverage), "validation": pd.DataFrame(validation),
        "vqm_common_sample": sample_rows(panel, previous, final, args.max_lag_months),
        "fcf_missing_causes": fcf_causes(panel, final.fcf_yield, account_slice(cash, panel, "ocf_yield_ttm_review")),
        "link_resolution": link_counts, "cash_reconciliation": pd.DataFrame(reconciliation),
    }
    code_paths = [Path(__file__).with_name(f"{name}.py") for name in (
        "financial_metrics_three_month", "cashflow_metric_recovery", "cashflow_account_extraction",
        "financial_metrics_three_month_sources", "financial_metrics_finance_originals", "financial_metrics_finance_layout",
        "financial_metrics_finance_collection", "financial_metrics_finance_documents",
    )]
    code_digests = {path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    for path in code_paths}
    manifest = {"base_commit": git_commit(), "code_sha256_normalized_lf": code_digests, "primary_months": args.max_lag_months,
                "eligible_rows": len(panel),
                "key_sha256": hashlib.sha256(panel[KEY].to_csv(index=False).encode()).hexdigest(),
                "inputs": {"panel": input_manifest(paths), "ledger": input_manifest([args.ledger, args.registry]),
                           "gap_recoveries": gap_inputs,
                           "cashflow_accounts": input_manifest(args.accounts)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp) / STAGE
        work.mkdir()
        panel_name = f"primary_lag_le_{args.max_lag_months}m.parquet"
        outside.to_parquet(work / panel_name, index=False, compression="zstd")
        recovered.to_parquet(work / "verified_links.parquet", index=False, compression="zstd")
        gap_evidence = pd.concat([panel[KEY], *[frame.add_prefix(f"{name}_") for name, frame in gaps.items()]], axis=1)
        gap_evidence.to_parquet(work / "stage32_evidence.parquet", index=False, compression="zstd")
        check = pd.read_parquet(work / panel_name, columns=KEY + list(METRICS))
        pd.testing.assert_frame_equal(outside[KEY + list(METRICS)], check)
        manifest["outputs"] = [entry | {"path": entry["name"]} for entry in input_manifest(sorted(work.glob("*.parquet")))]
        (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        args.output.mkdir()
        for artifact in work.iterdir():
            copyfile(artifact, args.output / artifact.name)
    args.tables.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(args.tables / f"{name}.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=CASHFLOW)
    parser.add_argument("--gaps", type=Path, default=GAPS)
    parser.add_argument("--roa-input", type=Path)
    parser.add_argument("--gap-evidence", type=Path, help="Published minimal STEP 32 data and lineage for replay")
    parser.add_argument("--updated-gap-final", type=Path, help="Newly published STEP 32 comparison panel")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--accounts", type=Path, nargs="+", default=[CASHFLOW / "inputs" / f"cashflow_{item}.parquet"
                                                                      for item in ("accounts", "components")])
    parser.add_argument("--max-lag-months", type=int, choices=(3, 6), default=6,
                        help="Period-end to decision month-end limit; 6 is the primary analysis, 3 the comparison")
    parser.add_argument("--output", type=Path, default=PROCESSED / STAGE)
    parser.add_argument("--tables", type=Path, default=Path("outputs") / STAGE / "tables")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
