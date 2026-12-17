"""Point-in-time issuer-quarter research panel from the integrated STEP 11 snapshot.

One row per first original release of an issuer-quarter. Every value is computed only from receipts
available on that row's decision date (available_date). Quarter, TTM and growth values use a single
consolidation scope and currency; mixed CFS/OFS calculations are never formed. Valuation ratios are
reported together with explicit reasons when they cannot be computed. Nothing here estimates values.
"""

import argparse
from collections import Counter
from datetime import timedelta
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.preprocessing.filing_availability import next_session
from src.preprocessing.collect_filing_financials import read_sessions
from src.preprocessing.filing_facts import EQUITY, INCOME, OPERATING, REVENUE
from src.preprocessing.filing_repair_coverage import (
    continuous_quarters, initial_releases, market_data, read_current, read_receipts, receipt_facts,
    reporting_quarter, single_amount, split_for,
)
from src.preprocessing import research_panel_repair as repair

ROOT = Path(__file__).resolve().parents[2]
STAGE = "11_filing_financial_repair"
SNAPSHOT = ROOT / "data/processed/filing_and_valuation" / STAGE / "parser_v2/snapshot"
PRIOR_SCOPE = ROOT / "private" / STAGE / "remaining_pr36/team_release_extra_combined/processed/scope_evidence.parquet"
PAIRS = ROOT / "data/processed/filing_and_valuation" / STAGE / "parser_v2/pair_diagnostics.parquet"
OUTPUT = ROOT / "data/processed/filing_and_valuation" / STAGE / "research_panel"
TABLES = ROOT / "outputs" / STAGE / "tables/research_panel"
INDUSTRY = ROOT / "data/processed/industry/industry_panel_v2.parquet"
INDUSTRY_V1_MAP = ROOT / "data/processed/industry/industry_common_map_v1.csv"
OVERLAY = OUTPUT / "residual_parser_overlay.parquet"
STEP10_RECEIPTS = ROOT / "data/processed/filing_and_valuation/10_filing_financials/filing_receipts_full.parquet"

OFS_BASIS = {"complete_ofs_only", "partial_ofs_only"}
FLOWS = (REVENUE, OPERATING, INCOME)
RATIOS = ("per", "pbr", "psr", "roe")
KEY = ["ticker", "corp_code", "report_period_end"]
TTM_GAPS = ("current_value_missing", "history_short", "middle_quarter_missing", "quarter_value_missing")
REASON_ORDER = ("timing_unverified", "financial_missing", "currency_mismatch", "scope_inconsistent", *TTM_GAPS,
                "not_yet_traded", "market_cap_missing", "nonpositive_earnings", "nonpositive_revenue",
                "capital_impairment")
FLOW_NAMES = {REVENUE: "revenue", OPERATING: "operating_income", INCOME: "net_income"}


def basis_for(repair_status):
    return "OFS" if repair_status in OFS_BASIS else "CFS"


def quarter_before(end, quarters):
    """Month-end `quarters` quarters earlier."""
    return (pd.Timestamp(end) - pd.offsets.MonthEnd(3 * quarters)).normalize()


def scope_currency(facts, scope):
    currencies = {currency for _, div, _, currency, *_ in facts if div == scope}
    return (next(iter(currencies)) if len(currencies) == 1 else None), len(currencies)


def quarter_value(facts, preceding, scope, metric, currency):
    value = reporting_quarter(facts, preceding, scope, metric, currency) if currency else None
    return None if value is None else value[2]


def ratio_reasons(row):
    """Every reason a ratio is not computed; several reasons can apply to one issuer-quarter."""
    reasons = {name: [] for name in RATIOS}
    common = []
    if not row["timing_verified"]:
        common.append("timing_unverified")
    if row["currency"] is None:
        common.append("currency_mismatch" if row["currency_count"] > 1 else "financial_missing")
    elif row["currency"] != "KRW":
        common.append("currency_mismatch")
    cap_missing = not (pd.notna(row["market_cap_krw"]) and row["market_cap_krw"] > 0)

    def ttm_reason(name):
        if row[f"{name}_q"] is None and row[f"{name}_ttm_gap"] == "current_value_missing":
            return "financial_missing"
        return row[f"{name}_ttm_gap"] or "financial_missing"

    if row["net_income_ttm"] is None:
        reasons["per"].append(ttm_reason("net_income"))
        reasons["roe"].append(ttm_reason("net_income"))
    elif row["net_income_ttm"] <= 0:
        reasons["per"].append("nonpositive_earnings")
    if row["revenue_ttm"] is None:
        reasons["psr"].append(ttm_reason("revenue"))
    elif row["revenue_ttm"] <= 0:
        reasons["psr"].append("nonpositive_revenue")
    if row["equity"] is None:
        reasons["pbr"].append("financial_missing")
        reasons["roe"].append("financial_missing")
    elif row["equity"] <= 0:
        reasons["pbr"].append("capital_impairment")
        reasons["roe"].append("capital_impairment")
    if row["net_income_ttm"] is not None and row["opening_equity"] is None:
        reasons["roe"].append("financial_missing")
    elif row["opening_equity"] is not None and row["opening_equity"] <= 0:
        reasons["roe"].append("capital_impairment")
    for name in ("per", "pbr", "psr"):
        if cap_missing:
            reasons[name].append("not_yet_traded" if row.get("market_cap_state") == "not_yet_traded"
                                 else "market_cap_missing")
    order = {reason: i for i, reason in enumerate(REASON_ORDER)}
    return {name: sorted(set(common + found), key=order.get) for name, found in reasons.items()}


def valuation(row):
    """Ratios only where every input is present, positive where required, KRW and point-in-time."""
    reasons = ratio_reasons(row)
    cap = row["market_cap_krw"]
    values = {
        "per": cap / row["net_income_ttm"] if not reasons["per"] else None,
        "pbr": cap / row["equity"] if not reasons["pbr"] else None,
        "psr": cap / row["revenue_ttm"] if not reasons["psr"] else None,
        "roe": (row["net_income_ttm"] / ((row["opening_equity"] + row["equity"]) / 2)
                if not reasons["roe"] else None),
    }
    return values, reasons


def issuer_rows(issuer, anchors, by_receipt, basis, methods, caps, comparatives=None):
    """Replay one issuer's receipts in availability order; compute each anchor from versions known then."""
    issuer = issuer.sort_values(["available_date", "receipt_date", "rcept_no"])
    selected, output = {}, []
    for day, events_on_day in groupby(issuer.itertuples(index=False), key=lambda row: row.available_date):
        events = list(events_on_day)
        latest = {}
        for row in events:
            stored = latest.get(row.report_period_end)
            if stored is None or stored[0] < row.receipt_date:
                latest[row.report_period_end] = row.receipt_date, row.rcept_no, row.available_date
            elif stored[0] == row.receipt_date:
                latest[row.report_period_end] = row.receipt_date, None, row.available_date
        selected.update((period, (number, available)) for period, (_, number, available) in latest.items())
        for row in events:
            anchor = anchors.get(row.rcept_no)
            if anchor is None:
                continue
            output.append(anchor_row(anchor, selected, by_receipt, basis, methods, caps, comparatives or {}))
    return output


def anchor_row(anchor, selected, by_receipt, basis, methods, caps, comparatives):
    end, number = anchor.report_period_end, anchor.rcept_no
    scope = basis_for(anchor.repair_status)
    current = by_receipt.get(number, [])

    def version(period):
        entry = selected.get(period)
        return entry if entry and entry[0] else (None, None)

    prior_ends = sorted(period for period in selected if period < end)[-8:]
    earlier = [by_receipt.get(version(period)[0], []) for period in prior_ends]
    window_receipts = [version(period)[0] for period in prior_ends[-4:]]
    used_dates = [version(period)[1] for period in prior_ends if version(period)[0]]
    currency, currency_count = scope_currency(current, scope)
    preceding = earlier[-1] if earlier else ()
    values = {metric: quarter_value(current, preceding, scope, metric, currency) for metric in FLOWS}
    equity = single_amount(current, scope, EQUITY, currency, {"instant"}) if currency else None
    four = [*earlier[-3:], current] if len(earlier) >= 3 else []
    window = {metric: continuous_quarters(four, scope, metric, currency, earlier[-4] if len(earlier) >= 4 else ())
              if four and currency else None for metric in FLOWS}
    window_bases = {basis.get(receipt) for receipt in window_receipts if receipt}
    switch = len(window_bases - {None}) > 1 or bool(window_bases and scope not in window_bases)
    # Recovery when four quarters do not chain: current annual, or current YTD + prior annual - prior YTD.
    prior_end = quarter_before(end, 4)
    ttm, ttm_source, ttm_gaps, bridge_agrees = {}, {}, {}, {}
    for metric in FLOWS:
        bridged = None
        cumulative = single_amount(current, scope, metric, currency, repair.CUMULATIVE) if currency else None
        if cumulative and pd.notna(cumulative[0]):
            annual_end = cumulative[0] - timedelta(days=1)
            annual_receipt, annual_date = version(annual_end)
            ytd_receipt, ytd_date = version(prior_end)
            bridged = repair.bridge_ttm(
                current, by_receipt.get(annual_receipt, []), by_receipt.get(ytd_receipt, []),
                comparatives.get(number, []), scope=scope, metric=metric, currency=currency, prior_end=prior_end)
            if bridged and bridged[2] != "annual":
                used = [annual_date] + ([ytd_date] if bridged[2] == "ytd_bridge_prior_report" else [])
                bridged = (*bridged, [day for day in used if day is not None])
            elif bridged:
                bridged = (*bridged, [])
        if window[metric]:
            ttm[metric], ttm_source[metric] = (window[metric][0], window[metric][1]), "four_quarters"
            # Validation only: relative gap between the bridge and the four-quarter sum on the same row.
            bridge_agrees[metric] = (None if not bridged else
                                     (bridged[1] - window[metric][1]) / max(abs(window[metric][1]), 1.0))
        elif bridged:
            ttm[metric], ttm_source[metric] = (bridged[0], bridged[1]), bridged[2]
            used_dates.extend(bridged[3])
        else:
            ttm[metric], ttm_source[metric] = None, ""
        ttm_gaps[metric] = "" if ttm[metric] else repair.ttm_gap(
            set(selected), end, quarter_before, window_basis_switch=switch, has_current=values[metric] is not None
            or bool(cumulative))
    ttm_income = ttm[INCOME]
    opening = None
    if ttm_income:
        opening_end = pd.Timestamp(ttm_income[0] - timedelta(days=1))
        opening_receipt = version(opening_end)[0]
        found = single_amount(by_receipt.get(opening_receipt, []), scope, EQUITY, currency, {"instant"})
        opening = found[2] if found else None
    # Same-quarter year-over-year growth in the same scope and currency.
    year_ago = quarter_before(end, 4)
    year_ago_facts = by_receipt.get(version(year_ago)[0], [])
    year_ago_preceding = by_receipt.get(version(quarter_before(end, 5))[0], [])
    growth, growth_reason = {}, {}
    for metric in FLOWS:
        base = quarter_value(year_ago_facts, year_ago_preceding, scope, metric, currency)
        now = values[metric]
        if now is None or base is None:
            other = "CFS" if scope == "OFS" else "OFS"
            switched = version(year_ago)[0] and basis.get(version(year_ago)[0]) == other
            growth[metric], growth_reason[metric] = None, ("scope_inconsistent" if switched else "financial_missing")
        elif base <= 0:
            growth[metric], growth_reason[metric] = None, "nonpositive_base"
        else:
            growth[metric], growth_reason[metric] = now / base - 1, ""
    previous = version(prior_ends[-1])[0] if prior_ends else None
    cap = caps.get((anchor.ticker, anchor.available_date))
    row = {
        "ticker": anchor.ticker, "corp_code": anchor.corp_code, "report_period_end": end,
        "rcept_no": number, "receipt_date": anchor.receipt_date, "available_date": anchor.available_date,
        "timing_verified": bool(anchor.timing_verified), "repair_status": anchor.repair_status,
        "scope": scope, "currency": currency, "currency_count": currency_count,
        "revenue_q": values[REVENUE], "operating_income_q": values[OPERATING],
        "net_income_q": values[INCOME], "equity": equity[2] if equity else None,
        **{f"{FLOW_NAMES[m]}_ttm": ttm[m][1] if ttm[m] else None for m in FLOWS},
        **{f"{FLOW_NAMES[m]}_ttm_source": ttm_source[m] for m in FLOWS},
        **{f"{FLOW_NAMES[m]}_ttm_gap": ttm_gaps[m] for m in FLOWS},
        **{f"{FLOW_NAMES[m]}_ttm_bridge_gap": bridge_agrees.get(m) for m in FLOWS},
        "opening_equity": opening,
        "revenue_yoy": growth[REVENUE], "operating_income_yoy": growth[OPERATING], "net_income_yoy": growth[INCOME],
        "revenue_yoy_reason": growth_reason[REVENUE], "operating_income_yoy_reason": growth_reason[OPERATING],
        "net_income_yoy_reason": growth_reason[INCOME],
        "scope_switch_from_previous": bool(previous and basis.get(previous) and basis[previous] != scope),
        "window_basis_switch": switch,
        "market_cap_krw": cap * 1_000_000 if cap is not None and pd.notna(cap) else None,
        "value_sources": "|".join(sorted(methods.get(number, {}).get(scope, set()))),
        "max_input_available_date": max([anchor.available_date, *used_dates]),
    }
    ratios, reasons = valuation(row)
    for name in RATIOS:
        row[name] = ratios[name]
        row[f"{name}_reason"] = "|".join(reasons[name])
    return row


def fact_methods(current):
    """Recovery methods behind each receipt's current values, by scope; empty means a STEP 10 original."""
    frame = current[["rcept_no", "fs_div", "recovery_method"]].copy()
    frame["recovery_method"] = frame.recovery_method.fillna("").replace("", "step10_original")
    result = {}
    for (number, scope), group in frame.drop_duplicates().groupby(["rcept_no", "fs_div"], sort=False):
        result.setdefault(number, {})[scope] = set(group.recovery_method)
    return result


def build_panel(receipts, current, caps, sessions, *, comparatives=None, first_valid_cap=None, by_receipt=None):
    """receipts: read_receipts frame; current: read_current frame; caps: ticker, available_date, market_cap.

    comparatives: read_comparatives dict for the TTM bridge; first_valid_cap: ticker -> first date with a
    positive market cap, used only to say whether a missing cap means the stock had not traded yet.
    """
    valid, anchors = initial_releases(receipts)
    anchors = anchors.copy()
    anchors["timing_verified"] = (next_session(anchors.receipt_date, sessions).eq(anchors.available_date)
                                  if len(sessions) else False)
    by_receipt = receipt_facts(current) if by_receipt is None else by_receipt
    basis = {row.rcept_no: basis_for(row.repair_status) for row in valid.itertuples(index=False)}
    methods = fact_methods(current) if "recovery_method" in current else {}
    cap_lookup = {(row.ticker, row.available_date): row.market_cap for row in caps.itertuples(index=False)}
    anchor_lookup = {row.rcept_no: row for row in anchors.itertuples(index=False)}
    rows = []
    for _, issuer in valid.groupby(["ticker", "corp_code"], sort=False):
        rows.extend(issuer_rows(issuer, anchor_lookup, by_receipt, basis, methods, cap_lookup, comparatives))
    panel = pd.DataFrame(rows)
    if panel.empty:
        return panel
    if first_valid_cap is not None:
        panel["market_cap_state"] = repair.cap_state(panel, first_valid_cap)
        stale = panel.market_cap_state.eq("not_yet_traded")
        for name in ("per", "pbr", "psr"):
            panel.loc[stale, f"{name}_reason"] = panel.loc[stale, f"{name}_reason"].str.replace(
                "market_cap_missing", "not_yet_traded", regex=False)
    panel["split"] = split_for(panel.available_date)
    return panel.sort_values(KEY).reset_index(drop=True)


def panel_checks(panel, anchors_total):
    """Leakage, key, scope and loss checks; every count must be zero except the totals."""
    future = int((panel.max_input_available_date > panel.available_date).sum())
    return [
        {"check": "issuer_quarter_rows", "count": len(panel), "denominator": anchors_total},
        {"check": "anchor_rows_lost", "count": anchors_total - len(panel)},
        {"check": "duplicate_issuer_quarter_keys", "count": int(panel.duplicated(KEY).sum())},
        {"check": "inputs_available_after_decision_date", "count": future},
        {"check": "mixed_cfs_ofs_calculations", "count": int((panel.scope != panel.repair_status.map(basis_for)).sum()),
         "note": "values filter facts to the row's single basis and currency; this counts basis assignment errors"},
        {"check": "ttm_window_basis_switch_rows", "count": int(panel.window_basis_switch.sum()),
         "note": "TTM not formed across a CFS/OFS basis change; reported as scope_inconsistent"},
        {"check": "scope_switch_from_previous_quarter", "count": int(panel.scope_switch_from_previous.sum())},
        {"check": "timing_unverified_rows", "count": int((~panel.timing_verified).sum())},
    ]


def reason_table(panel):
    """Counts by ratio and reason: rows with the reason, rows where it is the only reason, and overlaps."""
    rows = []
    for name in RATIOS:
        reasons = panel[f"{name}_reason"].fillna("")
        split = reasons.str.split("|").map(lambda items: [item for item in items if item])
        rows.append({"ratio": name, "reason": "computed", "rows": int(split.map(len).eq(0).sum()),
                     "only_reason": None, "denominator": len(panel)})
        counts, alone, pairs = Counter(), Counter(), Counter()
        for items in split:
            counts.update(items)
            if len(items) == 1:
                alone[items[0]] += 1
            pairs.update(f"{a}+{b}" for i, a in enumerate(items) for b in items[i + 1:])
        rows += [{"ratio": name, "reason": reason, "rows": count, "only_reason": alone[reason],
                  "denominator": len(panel)} for reason, count in counts.most_common()]
        rows += [{"ratio": name, "reason": f"overlap:{pair}", "rows": count, "denominator": len(panel)}
                 for pair, count in pairs.most_common(10)]
    return pd.DataFrame(rows)


def coverage_table(panel):
    """Availability by split, industry and size for the values a valuation model needs."""
    features = {
        "four_metrics": panel[["revenue_q", "operating_income_q", "net_income_q", "equity"]].notna().all(axis=1),
        "revenue_ttm": panel.revenue_ttm.notna(), "net_income_ttm": panel.net_income_ttm.notna(),
        "revenue_yoy": panel.revenue_yoy.notna(), **{name: panel[name].notna() for name in RATIOS},
    }
    frame = panel.assign(all="all", **{f"has_{k}": v for k, v in features.items()})
    rows = []
    for dimension in ("all", "split", "industry", "size", "scope"):
        if dimension not in frame:
            continue
        for label, group in frame.groupby(dimension, dropna=False):
            for feature in features:
                hits = int(group[f"has_{feature}"].sum())
                rows.append({"group_by": dimension, "group": label, "check": feature,
                             "issuer_quarters": len(group), "available": hits, "share": hits / len(group)})
    return pd.DataFrame(rows)


def origin_table(panel, prior_scope):
    """Separate newly recovered values from scope reclassification so neither is counted as the other."""
    prior = dict(zip(prior_scope.rcept_no, prior_scope.status)) if prior_scope is not None else {}
    complete = panel[["revenue_q", "operating_income_q", "net_income_q", "equity"]].notna().all(axis=1)
    reclassified = panel.scope.eq("OFS") & ~panel.rcept_no.map(prior).isin(["confirmed_ofs_only"])
    recovered = panel.value_sources.str.split("|").map(lambda items: bool(set(items) - {"step10_original", ""}))
    return pd.DataFrame([
        {"check": "complete_rows", "count": int(complete.sum())},
        {"check": "complete_rows_ofs_basis_from_reclassification", "count": int((complete & reclassified).sum())},
        {"check": "complete_rows_using_step11_recovered_values", "count": int((complete & recovered).sum())},
        {"check": "complete_rows_both", "count": int((complete & reclassified & recovered).sum())},
        {"check": "complete_rows_ofs_basis", "count": int((complete & panel.scope.eq("OFS")).sum())},
    ])


def industry_assignment(periods, panel_path, tolerance_days=100, carry_days=None, *, v1_map_path=None,
                        crosswalk=None):
    """Point-in-time industry and size with the reason when no industry is assigned.

    `industry` is the common sector of the latest panel row no more than `tolerance_days` before the period
    end: the v1 mapping, or for 2024 taxonomy labels the crosswalk (research_panel_repair.industry_crosswalk)
    when the label is resolved and the row is on or after the label's first date. `industry_extended`
    additionally carries the issuer's own latest earlier mapped sector for unresolved labels (auxiliary only).
    No later row is ever used.
    """
    panel = pd.read_parquet(panel_path, columns=["date", "market", "stock_code", "industry_raw", "taxonomy_version",
                                                  "common_sector", "market_cap"])
    if crosswalk is None and v1_map_path is not None and Path(v1_map_path).is_file():
        crosswalk = repair.industry_crosswalk(panel, pd.read_csv(v1_map_path, dtype=str))
    panel = panel.rename(columns={"stock_code": "ticker"})
    panel["date"] = pd.to_datetime(panel.date)
    panel = panel.loc[~panel.duplicated(["date", "ticker"], keep=False) & panel.market_cap.gt(0)].copy()
    panel["crosswalk_sector"] = (repair.apply_crosswalk(panel, crosswalk) if crosswalk is not None
                                 else pd.Series(pd.NA, index=panel.index, dtype="string"))
    ranks = panel.groupby("date").market_cap.rank(pct=True)
    panel["size"] = pd.cut(ranks, [0, .25, .5, .75, 1], labels=["Q1_small", "Q2", "Q3", "Q4_large"]).astype("string")
    panel = panel.sort_values(["date", "ticker"])
    left = periods[["ticker", "report_period_end"]].assign(row=np.arange(len(periods)))
    left["report_period_end"] = pd.to_datetime(left.report_period_end)
    left = left.sort_values(["report_period_end", "ticker"])
    near = pd.merge_asof(left, panel, left_on="report_period_end", right_on="date", by="ticker",
                         direction="backward", tolerance=pd.Timedelta(days=tolerance_days))
    mapped = panel.dropna(subset=["common_sector"]).rename(columns={"date": "mapped_date", "common_sector": "mapped_sector"})
    carry = pd.merge_asof(left, mapped[["mapped_date", "ticker", "mapped_sector"]], left_on="report_period_end",
                          right_on="mapped_date", by="ticker", direction="backward",
                          tolerance=pd.Timedelta(days=carry_days) if carry_days else None)
    near = near.set_index("row").sort_index()
    carry = carry.set_index("row").sort_index()
    span = panel.groupby("ticker").date.agg(["min", "max"])
    result = pd.DataFrame(index=range(len(periods)))
    v1 = near.common_sector.astype("string")
    crossed = near.crosswalk_sector.astype("string")
    result["industry"] = v1.fillna(crossed)
    result["size"] = near["size"].astype("string")
    result["industry_raw"] = near.industry_raw.astype("string")
    result["industry_taxonomy"] = near.taxonomy_version.astype("string")
    end = left.set_index("row").sort_index().report_period_end
    first = periods.ticker.map(span["min"]).values
    last = periods.ticker.map(span["max"]).values
    cause = np.select(
        [v1.notna().values, crossed.notna().values,
         ~periods.ticker.isin(span.index).values,
         near.date.notna().values & result.industry.isna().values,
         (end.values < first),
         (end.values - last) > np.timedelta64(tolerance_days, "D")],
        ["mapped", "mapped_2024_crosswalk", "ticker_not_in_industry_panel", "taxonomy_label_unresolved_after_2024",
         "before_first_panel_observation", "after_last_panel_observation"],
        default="gap_over_tolerance")
    result["industry_cause"] = cause
    use_carry = result.industry.isna() & carry.mapped_sector.notna() & result.industry_cause.eq(
        "taxonomy_label_unresolved_after_2024")
    result["industry_extended"] = result.industry.where(~use_carry, carry.mapped_sector).astype("string")
    result["industry_source"] = np.select(
        [v1.notna().values, crossed.notna().values, use_carry.values],
        ["quarter_end_panel_v1", "crosswalk_2024", "carried_issuer_v1_sector"], default="unassigned")
    result["industry_age_days"] = np.where(use_carry, (end - carry.mapped_date).dt.days, np.nan)
    result.index = periods.index
    for column in ("industry", "industry_extended", "size"):
        result[column] = result[column].fillna("unknown")
    return result


def industry_table(panel):
    rows = [{"section": "cause", "group": cause, "split": split, "issuer_quarters": n}
            for (cause, split), n in panel.groupby(["industry_cause", "split"]).size().items()]
    rows += [{"section": "extended_source", "group": source, "split": split, "issuer_quarters": n}
             for (source, split), n in panel.groupby(["industry_source", "split"]).size().items()]
    return pd.DataFrame(rows)


def residual_queue(pairs, final_gaps, panel):
    """Remaining parser-error and new-rule pairs that are still missing, ranked by research impact."""
    final = set(final_gaps[["rcept_no", "metric"]].itertuples(index=False, name=None))
    focus = pairs[pairs.category.isin(["parser_error", "new_rule_candidate"])].copy()
    focus = focus[[pair in final for pair in focus[["rcept_no", "metric"]].itertuples(index=False, name=None)]]
    missing_per_receipt = final_gaps.groupby("rcept_no").metric.nunique()
    focus["receipt_missing_metrics"] = focus.rcept_no.map(missing_per_receipt).fillna(0).astype(int)
    focus["completes_issuer_quarter"] = focus.receipt_missing_metrics.eq(1)
    anchors = set(panel.rcept_no) if panel is not None else set()
    focus["is_research_anchor"] = focus.rcept_no.isin(anchors)
    focus["dart_url"] = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + focus.rcept_no.astype(str)
    columns = ["rcept_no", "corp_code", "ticker", "report_period_end", "metric", "category", "reason",
               "v2_value", "v2_rule", "receipt_missing_metrics", "completes_issuer_quarter", "is_research_anchor",
               "dart_url"]
    focus = focus.reindex(columns=columns)
    return focus.sort_values(["is_research_anchor", "completes_issuer_quarter", "category"],
                             ascending=[False, False, True]).reset_index(drop=True)


def overlay_facts(path, current):
    """Adopted residual-parser values, kept only where the snapshot has no value for that receipt and metric."""
    if path is None or not Path(path).is_file():
        return current.iloc[0:0].copy()
    overlay = pd.read_parquet(path)
    if overlay.empty:
        return current.iloc[0:0].copy()
    for column in ("start", "end", "report_period_end"):
        overlay[column] = pd.to_datetime(overlay[column], errors="coerce")
    key = ["rcept_no", "metric", "fs_div"]
    merged = overlay.merge(current[key].drop_duplicates(), on=key, how="left", indicator=True)
    return merged.loc[merged["_merge"].eq("left_only"), [c for c in current.columns if c in overlay.columns]]


def restore_previous_rules(panel):
    """The same rows under the rules before this step: four-quarter TTM (annual for net income only),
    v1 industry only. Ratios are recomputed from those values with the same reason logic."""
    frame = panel.copy()
    for metric, name in FLOW_NAMES.items():
        allowed = {"four_quarters", "annual"} if metric == INCOME else {"four_quarters"}
        keep = frame[f"{name}_ttm_source"].isin(allowed)
        frame[f"{name}_ttm"] = frame[f"{name}_ttm"].where(keep, None)
        frame.loc[~keep & frame[f"{name}_ttm_gap"].eq(""), f"{name}_ttm_gap"] = "quarter_value_missing"
    frame["industry"] = frame.industry.where(frame.industry_source.eq("quarter_end_panel_v1"), "unknown")
    records = frame.to_dict("records")
    for record in records:
        for key in ("revenue_ttm", "operating_income_ttm", "net_income_ttm", "opening_equity", "equity",
                    "revenue_q", "net_income_q"):
            if record.get(key) is not None and pd.isna(record[key]):
                record[key] = None
        ratios, _ = valuation(record)
        for name in RATIOS:
            record[name] = ratios[name]
    return pd.DataFrame(records, index=frame.index)


def coverage_flags(panel):
    return {
        "four_metrics": panel[["revenue_q", "operating_income_q", "net_income_q", "equity"]].notna().all(axis=1),
        **{f"{name}_ttm": panel[f"{name}_ttm"].notna() for name in FLOW_NAMES.values()},
        **{name: panel[name].notna() for name in RATIOS},
        "industry_assigned": panel.industry.ne("unknown"),
        "market_cap_valid": panel.market_cap_krw.notna() & panel.market_cap_krw.gt(0),
    }


def before_after_table(before, after):
    """Availability on the same issuer-quarter rows and definitions, before and after the recoveries."""
    rows = []
    first, second = coverage_flags(before), coverage_flags(after)
    for split in ("all", "development", "evaluation"):
        mask = pd.Series(True, index=after.index) if split == "all" else after.split.eq(split)
        for check in first:
            b, a = int(first[check][mask].sum()), int(second[check][mask].sum())
            rows.append({"split": split, "check": check, "issuer_quarters": int(mask.sum()), "before": b,
                         "after": a, "gained": a - b, "lost": int((first[check] & ~second[check])[mask].sum())})
    return pd.DataFrame(rows)


def ttm_table(panel):
    """TTM sources, bridge agreement where four quarters also exist, and remaining gap reasons."""
    rows = []
    for name in FLOW_NAMES.values():
        for split, group in [("all", panel), *panel.groupby("split")]:
            for source, n in group[f"{name}_ttm_source"].replace("", "missing").value_counts().items():
                rows.append({"metric": name, "split": split, "section": "source", "group": source, "rows": int(n)})
            gap = group[f"{name}_ttm_bridge_gap"].dropna().astype(float).abs()
            bands = pd.cut(gap, [-1, 1e-6, 1e-3, 1e-2, 1e-1, np.inf],
                           labels=["equal", "under_0.1pct", "0.1_to_1pct", "1_to_10pct", "over_10pct"])
            rows += [{"metric": name, "split": split, "section": "bridge_vs_four_quarters", "group": str(label),
                      "rows": int(n)} for label, n in bands.value_counts(sort=False).items()]
            gaps = group.loc[group[f"{name}_ttm"].isna(), f"{name}_ttm_gap"].value_counts()
            rows += [{"metric": name, "split": split, "section": "remaining_gap", "group": gap, "rows": int(n)}
                     for gap, n in gaps.items()]
    return pd.DataFrame(rows)


def step06_reconciliation(panel, by_receipt, step10_anchor_receipts):
    """Why STEP 06 (102,458 / 91,080) and this panel (rows / complete rows) differ, row by row."""
    added = ~panel.rcept_no.isin(step10_anchor_receipts)
    rows = [{"section": "denominator", "check": "step06_anchor_rows", "count": int((~added).sum())},
            {"section": "denominator", "check": "rows_from_receipts_added_in_step11", "count": int(added.sum()),
             "note": "first releases absent from the STEP 10 receipt table that STEP 06 uses as its denominator"}]
    complete = panel[["revenue_q", "operating_income_q", "net_income_q", "equity"]].notna().all(axis=1)
    presence, reasons = [], []
    for row in panel[["rcept_no", "repair_status", "scope", "equity"]].itertuples(index=False):
        scope06 = "OFS" if row.repair_status == "complete_ofs_only" else "CFS"
        facts = by_receipt.get(row.rcept_no, [])
        currency, _ = scope_currency(facts, scope06)
        present = {metric for _, div, metric, cur, *_ in facts if (div, cur) == (scope06, currency)}
        presence.append({REVENUE, OPERATING, INCOME, EQUITY} <= present)
        reasons.append("scope_basis_partial_ofs_only" if scope06 != row.scope else
                       "equity_instant_not_unique" if row.equity is None and EQUITY in present else
                       "quarter_value_not_derivable")
    step06 = pd.Series(presence, index=panel.index)
    reason = pd.Series(reasons, index=panel.index)
    rows.append({"section": "four_metrics", "check": "step06_definition_on_step06_rows",
                 "count": int((step06 & ~added).sum()),
                 "note": "any duration present in the scope STEP 06 assigns (OFS only for complete_ofs_only)"})
    rows.append({"section": "four_metrics", "check": "step07_definition_all_rows", "count": int(complete.sum()),
                 "note": "a quarter value for each flow and one instant equity in the row's own scope"})
    rows.append({"section": "four_metrics", "check": "both_definitions", "count": int((step06 & complete).sum())})
    for label, n in reason[step06 & ~complete].value_counts().items():
        rows.append({"section": "four_metrics_only_step06", "check": label, "count": int(n)})
    only07 = complete & ~step06
    for label, n in panel.loc[only07, "repair_status"].map(
            lambda status: "scope_basis_partial_ofs_only" if status == "partial_ofs_only" else "other").value_counts().items():
        rows.append({"section": "four_metrics_only_step07", "check": label, "count": int(n)})
    return pd.DataFrame(rows)


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if path.suffix == ".csv":
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT, help="integrated STEP 11 snapshot (read-only)")
    parser.add_argument("--prior-scope", type=Path, default=PRIOR_SCOPE,
                        help="scope evidence before integration, to separate reclassification from recovery")
    parser.add_argument("--pairs", type=Path, default=PAIRS, help="parser v2 pair diagnostics")
    parser.add_argument("--industry", type=Path, default=INDUSTRY)
    parser.add_argument("--industry-v1-map", type=Path, default=INDUSTRY_V1_MAP)
    parser.add_argument("--overlay", type=Path, default=OVERLAY,
                        help="adopted residual-parser values (08_fix_residual_parser.ps1); skipped when absent")
    parser.add_argument("--step10-receipts", type=Path, default=STEP10_RECEIPTS,
                        help="STEP 10 receipt table, the denominator of STEP 06, for the reconciliation table")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    inputs = {"receipts": args.snapshot / "repaired_filing_receipts.parquet",
              "facts": args.snapshot / "repaired_filing_facts.parquet",
              "gaps": args.snapshot / "unresolved_facts.parquet", "daily": args.raw_dir / "daily.parquet",
              "industry": args.industry, "industry_v1_map": args.industry_v1_map, "pairs": args.pairs,
              "prior_scope": args.prior_scope, "overlay": args.overlay, "step10_receipts": args.step10_receipts}
    optional = {"prior_scope", "overlay", "step10_receipts"}
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.is_file() and name not in optional]
    for name, path in inputs.items():
        print(f"{name:16s} {'ok' if path.is_file() else 'MISSING'} {path}", flush=True)
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    if args.output.resolve() == args.snapshot.resolve():
        raise SystemExit("the snapshot is read-only")
    if args.dry_run:
        print(f"dry run: would write {args.output} and {args.tables}", flush=True)
        return 0
    receipts = read_receipts(inputs["receipts"])
    base_current = read_current(inputs["facts"])
    added = overlay_facts(inputs["overlay"], base_current)
    current = pd.concat([base_current, added], ignore_index=True) if len(added) else base_current
    sessions = read_sessions(inputs["daily"])
    _, anchors = initial_releases(receipts)
    print(f"receipts={len(receipts)} anchors={len(anchors)} current_facts={len(base_current)} "
          f"overlay_facts={len(added)}", flush=True)
    _, caps = market_data(inputs["daily"], anchors)
    comparatives = repair.read_comparatives(inputs["facts"], set(anchors.rcept_no))
    first_valid = repair.first_valid_cap(inputs["daily"], anchors.ticker)
    base_by_receipt = receipt_facts(base_current)
    by_receipt = dict(base_by_receipt)
    if len(added):
        touched = set(added.rcept_no)
        by_receipt.update(receipt_facts(current.loc[current.rcept_no.isin(touched)]))
    options = {"comparatives": comparatives, "first_valid_cap": first_valid}
    panel = build_panel(receipts, current, caps, sessions, by_receipt=by_receipt, **options)
    crosswalk = repair.industry_crosswalk(pd.read_parquet(inputs["industry"]),
                                          pd.read_csv(inputs["industry_v1_map"], dtype=str))
    panel = panel.join(industry_assignment(panel, inputs["industry"], crosswalk=crosswalk))
    # Previous state on the same rows: no overlay values, four-quarter TTM, v1 industry only.
    before = panel
    if len(added):
        issuers = receipts.loc[receipts.rcept_no.isin(set(added.rcept_no)), ["ticker", "corp_code"]].drop_duplicates()
        subset = receipts.merge(issuers, on=["ticker", "corp_code"])
        rebuilt = build_panel(subset, base_current.loc[base_current.rcept_no.isin(set(subset.rcept_no))], caps,
                              sessions, by_receipt=base_by_receipt, **options)
        rebuilt = rebuilt.join(industry_assignment(rebuilt, inputs["industry"], crosswalk=crosswalk))
        before = pd.concat([panel.loc[~panel.rcept_no.isin(set(rebuilt.rcept_no))], rebuilt])
        before = before.set_index("rcept_no").loc[panel.rcept_no].reset_index().set_index(panel.index)
    before = restore_previous_rules(before)
    prior_scope = (pd.read_parquet(inputs["prior_scope"], columns=["rcept_no", "status"])
                   if inputs["prior_scope"].is_file() else None)
    checks = pd.DataFrame(panel_checks(panel, len(anchors)))
    pairs = pd.read_parquet(inputs["pairs"])
    queue = residual_queue(pairs, pd.read_parquet(inputs["gaps"], columns=["rcept_no", "metric"]), panel)
    resolved = set(added[["rcept_no", "metric"]].itertuples(index=False, name=None)) if len(added) else set()
    queue["resolved_by_overlay"] = [pair in resolved for pair in queue[["rcept_no", "metric"]].itertuples(
        index=False, name=None)]
    write(panel, args.output / "issuer_quarter_panel.parquet")
    write(queue, args.output / "residual_parser_queue.parquet")
    write(reason_table(panel), args.tables / "valuation_missing_reasons.csv")
    write(coverage_table(panel), args.tables / "research_panel_coverage.csv")
    write(industry_table(panel), args.tables / "industry_assignment.csv")
    write(crosswalk, args.tables / "industry_crosswalk_2024.csv")
    write(ttm_table(panel), args.tables / "ttm_recovery.csv")
    write(before_after_table(before, panel), args.tables / "before_after_coverage.csv")
    if inputs["step10_receipts"].is_file():
        _, step10_anchors = initial_releases(read_receipts(inputs["step10_receipts"]))
        write(step06_reconciliation(before, base_by_receipt, set(step10_anchors.rcept_no)),
              args.tables / "step06_reconciliation.csv")
    origin = origin_table(panel, prior_scope)
    residual = queue.groupby(["category", "reason", "metric"]).agg(
        pairs=("rcept_no", "size"), research_anchor=("is_research_anchor", "sum"),
        completes_issuer_quarter=("completes_issuer_quarter", "sum"),
        resolved_by_overlay=("resolved_by_overlay", "sum")).reset_index()
    cap_states = panel.market_cap_state.value_counts().rename_axis("check").reset_index(name="count")
    write(pd.concat([checks.assign(section="panel_checks"), origin.assign(section="origin"),
                     cap_states.assign(section="market_cap_state"),
                     residual.rename(columns={"pairs": "count"}).assign(section="residual_parser_queue")],
                    ignore_index=True), args.tables / "panel_checks.csv")
    print(checks.to_string(index=False), flush=True)
    print(before_after_table(before, panel).query("split == 'all'").to_string(index=False), flush=True)
    failed = checks.loc[checks.check.isin(["anchor_rows_lost", "duplicate_issuer_quarter_keys",
                                            "inputs_available_after_decision_date",
                                            "mixed_cfs_ofs_calculations"]) & checks["count"].gt(0)]
    (args.output / "panel_manifest.json").write_text(json.dumps({
        "inputs": {name: str(path) for name, path in inputs.items()}, "rows": len(panel),
        "overlay_facts": len(added), "failed_checks": failed.check.tolist()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    if len(failed):
        print(f"failed checks: {failed.check.tolist()}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
