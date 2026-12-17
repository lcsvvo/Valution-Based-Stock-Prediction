"""Select receipt-specific recovery values with explicit period and currency evidence."""

from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import json
from numbers import Real
import re

import pandas as pd

from src.preprocessing.filing_facts import (
    EQUITY, INCOME, METRICS, OF_EQUITY, OF_INCOME, OPERATING, QUARTER, REVENUE,
    NCI_EQUITY, NCI_INCOME, TOTAL_EQUITY, TOTAL_INCOME, normalized_label,
)

VERSION = "task11-v1"
OFS_METRIC = {REVENUE: REVENUE, OPERATING: OPERATING, INCOME: OF_INCOME, EQUITY: OF_EQUITY}
METHODS = {"xbrl": "direct_xbrl", "document": "direct_document",
           "api": "financial_statement_api", "financial_statement_api": "financial_statement_api",
           "official_document": "alternative_official_source"}
FORMULAS = {EQUITY: (TOTAL_EQUITY, NCI_EQUITY), INCOME: (TOTAL_INCOME, NCI_INCOME)}


def as_date(value):
    if value is None or pd.isna(value) or value == "":
        return None
    return date.fromisoformat(str(value)[:10])


def months_after(day, months):
    return (pd.Timestamp(day) + pd.DateOffset(months=months)).date()


@lru_cache(maxsize=4096)
def calendar_start(end, months):
    return months_after(end.replace(day=1), 1 - months)


@lru_cache(maxsize=4096)
def is_month_end(end):
    return end == (pd.Timestamp(end) + pd.offsets.MonthEnd(0)).date()


def confirmed_quarter(quarter):
    """True only for a whole fiscal quarter 1-4; None, NaN, text and other values are unconfirmed."""
    if isinstance(quarter, bool) or not isinstance(quarter, Real) or pd.isna(quarter):
        return False
    return quarter == int(quarter) and 1 <= quarter <= 4


def quarter_duration(fact, quarter, fiscal_start):
    if fact.start is None:
        return "instant" if fact.metric in {EQUITY, OF_EQUITY, TOTAL_EQUITY, NCI_EQUITY} else None
    # A duration needs a confirmed fiscal quarter; an unknown report code is never given one.
    if not confirmed_quarter(quarter) or not is_month_end(fact.end):
        return None
    if quarter == 4 and fiscal_start == fact.start == calendar_start(fact.end, 12):
        return "annual"
    if quarter < 4 and fiscal_start == fact.start == calendar_start(fact.end, 3 * quarter):
        return "ytd"
    if quarter > 1 and fact.start == calendar_start(fact.end, 3):
        return "quarter"
    return None


def fiscal_starts(facts, end, quarter):
    if not quarter or not is_month_end(end):
        return {}
    expected = calendar_start(end, quarter * 3)
    starts = {}
    for fact in facts:
        if fact.end == end and fact.start == expected and fact.metric in {
            REVENUE, OPERATING, INCOME, OF_INCOME, TOTAL_INCOME,
        }:
            starts[fact.fs_div] = expected
    return starts


def valid_date(row, sessions):
    end = as_date(row["report_period_end"])
    received = as_date(row["receipt_date"])
    available = as_date(row["available_date"])
    if not (end and received and available and end < received < available):
        return False
    if str(row["rcept_no"])[:8] != received.strftime("%Y%m%d"):
        return False
    index = sessions.searchsorted(pd.Timestamp(received), side="right")
    return index < len(sessions) and sessions[index].date() == available


def corroborated(left, right):
    return abs(left.amount - right.amount) <= (left.precision_unit + right.precision_unit) / 2


def reconcile(facts, document_currencies, end):
    """Resolve the exact semantic key and retain every material disagreement."""
    grouped = defaultdict(list)
    seen_currencies = defaultdict(set)
    for fact in facts:
        grouped[fact.key].append(fact)
        if fact.end == end:
            seen_currencies[fact.key[:4]].add(fact.currency)
    accepted, conflicts = {}, []
    for key, versions in grouped.items():
        scope, metric, start, period_end, currency = key
        category = "BS" if start is None else "IS"
        primary = document_currencies.get((scope, category), set())
        if period_end == end and primary and (len(primary) != 1 or currency not in primary):
            conflicts.append((key, "currency_scope_disagreement", versions))
            continue
        if period_end == end and not primary and len(seen_currencies[key[:4]]) > 1:
            conflicts.append((key, "multiple_statement_currencies", versions))
            continue
        # A pair of broad rounded intervals can agree with distinct precise values.
        # Pairwise checks therefore include all candidates before choosing precision.
        if any(not corroborated(value, candidate) for i, value in enumerate(versions)
               for candidate in versions[i + 1:]):
            conflicts.append((key, "amount_disagreement", versions))
            continue
        best = min(versions, key=lambda value: (value.precision_unit,
                   {"xbrl": 0, "document": 1, "official_document": 2}.get(value.source, 3),
                   value.reference))
        accepted[key] = best
    return accepted, conflicts


def identity_source_semantics(whole, part):
    if whole.metric != TOTAL_INCOME or whole.source in {"document", "official_document"}:
        return True
    # Flat API rows and XBRL contexts do not by themselves establish the
    # attribution heading. The standardized profit/loss concepts do.
    codes = ("ProfitLoss", "ProfitLossAttributableToNoncontrollingInterests")
    return all(re.fullmatch(r"(?:dart|ifrs|ifrs-full)[:_]" + code, fact.account_id)
               for fact, code in zip((whole, part), codes))


def identity(accepted, blocked, source_facts=()):
    """Subtract explicitly reported components from the same source statement."""
    derived = []
    for total in accepted.values():
        for metric, (total_name, nci_name) in FORMULAS.items():
            if total.metric != total_name or total.fs_div != "CFS":
                continue
            target_key = (total.fs_div, metric, total.start, total.end, total.currency)
            nci_key = (total.fs_div, nci_name, total.start, total.end, total.currency)
            nci = accepted.get(nci_key)
            if target_key in accepted or target_key in blocked or nci is None or nci_key in blocked:
                continue
            totals = [total, *(fact for fact in source_facts if fact.key == total.key and corroborated(fact, total))]
            minorities = [nci, *(fact for fact in source_facts if fact.key == nci.key and corroborated(fact, nci))]
            pairs = {(whole, part) for whole in totals for part in minorities
                     if whole.statement and (whole.source, whole.statement) == (part.source, part.statement)
                     and identity_source_semantics(whole, part)}
            if not pairs:
                continue
            if any(abs((a.amount - b.amount) - (c.amount - d.amount)) >
                   (a.precision_unit + b.precision_unit + c.precision_unit + d.precision_unit) / 2
                   for a, b in pairs for c, d in pairs):
                continue
            whole, part = min(pairs, key=lambda pair: (sum(fact.precision_unit for fact in pair),
                                                        tuple(fact.reference for fact in pair)))
            item = replace(whole, metric=metric, amount=whole.amount - part.amount,
                           precision_unit=whole.precision_unit + part.precision_unit,
                           account_id="", account_name=metric)
            derived.append((item, f"{total_name} - {nci_name}", (whole, part)))
    return derived


def recovery_record(row, fact, duration, *, formula="", components=()):
    receipt = str(row["rcept_no"])
    evidence = []
    for piece in components:
        evidence.append({
            "rcept_no": receipt, "metric": piece.metric, "account_id": piece.account_id,
            "account_name": piece.account_name, "fs_div": piece.fs_div,
            "currency": piece.currency, "start": str(piece.start or ""), "end": str(piece.end),
            "amount": str(piece.amount), "precision_unit": str(piece.precision_unit),
            "source_type": piece.source, "source_reference": piece.reference, "statement": piece.statement,
            "unit": piece.source_unit, "available_date": str(row.get("available_date", "")),
        })
    method = "accounting_identity" if formula else METHODS.get(fact.source, fact.source)
    return {key: str(row.get(key, "") or "") for key in (
        "ticker", "corp_code", "rcept_no", "receipt_date", "available_date", "correction_tag",
        "report_code", "report_period_end",
    )} | {
        "fs_div": fact.fs_div, "metric": fact.metric, "start": str(fact.start or ""), "end": str(fact.end),
        "period_start": str(fact.start or ""), "period_end": str(fact.end), "currency": fact.currency,
        "amount": str(fact.amount), "precision_unit": str(fact.precision_unit),
        "source": fact.source, "reference": fact.reference, "duration": duration, "period_role": "current",
        "source_check": "task11_verified", "fiscal_quarter": QUARTER[row["report_code"]],
        "account_id": fact.account_id, "account_name": fact.account_name,
        "unit": fact.source_unit or fact.currency, "source_type": fact.source,
        "source_reference": fact.reference, "recovery_method": method,
        "verification_status": "verified_original_currency", "parser_version": VERSION,
        "calculation_formula": formula, "component_evidence": json.dumps(evidence, ensure_ascii=False),
    }


QUARTER_METRICS = {REVENUE, OPERATING}
CUMULATIVE_DURATIONS = {"annual", "ytd", "quarter_and_ytd"}
DIRECT_QUARTER = {"quarter", "quarter_and_ytd", "derived_quarter"}
QUARTER_CONCEPTS = {
    "Revenue": REVENUE, "RevenueFromOrdinaryActivities": REVENUE,
    "OperatingIncomeLoss": OPERATING, "ProfitLossFromOperatingActivities": OPERATING,
}
QUARTER_LABELS = {
    "매출액": REVENUE, "매출": REVENUE, "수익(매출액)": REVENUE, "수익(매출)": REVENUE,
    "영업이익": OPERATING, "영업이익(손실)": OPERATING, "영업이익(영업손실)": OPERATING,
    "영업손익": OPERATING, "영업이익(손익)": OPERATING, "영업손실": OPERATING,
    "영업손실(이익)": OPERATING, "영업손실(영업이익)": OPERATING,
}
ALLOWED_DOCUMENT_STATEMENTS = {"손익계산서", "포괄손익계산서"}


def canonical_definition(row):
    """Identify exactly reported codes or labels. Legacy XBRL uses a retained instance identifier."""
    source = row.get("source") or row.get("source_type") or ""
    reference = row.get("reference") or row.get("source_reference") or ""
    account = row.get("account_id") or ""
    metric = row.get("metric")
    parsed = re.fullmatch(r"(dart|ifrs|ifrs-full)[:_]([A-Za-z][A-Za-z0-9]*)", account)
    if parsed and QUARTER_CONCEPTS.get(parsed[2]) == metric:
        return "standard:" + parsed[2]
    if source == "xbrl" and not account:
        instance, sep, rest = reference.partition(".xbrl:")
        concept, _, context = rest.partition(":")
        basename = instance.rsplit("/", 1)[-1]
        corp = row.get("corp_code") or ""
        if (sep and corp and re.fullmatch(rf"(?:entity)?{re.escape(corp)}_\d{{4}}-\d{{2}}-\d{{2}}", basename)
                and context.endswith("_ConsolidatedMember") and QUARTER_CONCEPTS.get(concept) == metric):
            # Legacy exports excluded the concept namespace. Only a same-instance-family
            # comparison can establish that the two identically named concepts match.
            return f"legacy_xbrl:{basename}:{concept}"
    if source in {"document", "official_document"} and not account:
        name = row.get("account_name") or ""
        parts = reference.split(".xml:", 1)[-1].split(":", 2)
        if not name and len(parts) == 3 and parts[0] in ALLOWED_DOCUMENT_STATEMENTS and parts[1].isdigit():
            name = parts[2]
        label = normalized_label(name)
        if QUARTER_LABELS.get(label) == metric:
            return f"document:{label}"
    return ""


def usable_period(row, *, cumulative):
    try:
        start, end = as_date(row.get("start")), as_date(row.get("end"))
        fiscal_start = as_date(row.get("fiscal_start"))
        quarter = int(row["fiscal_quarter"])
        amount, precision = Decimal(row["amount"]), Decimal(row["precision_unit"])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return False
    if (not (start and end and 1 <= quarter <= 4 and is_month_end(end)
            and amount.is_finite() and precision.is_finite() and precision > 0
            and re.fullmatch(r"[A-Z]{3}", row.get("currency") or ""))
            or as_date(row.get("report_period_end") or end) != end):
        return False
    if cumulative:
        return (row.get("duration") in CUMULATIVE_DURATIONS
                and start == fiscal_start == calendar_start(end, 3 * quarter))
    return row.get("duration") in DIRECT_QUARTER and start == calendar_start(end, 3)


def version_key(row):
    return row.get("ticker"), row.get("corp_code"), as_date(row.get("report_period_end") or row.get("end"))


def time_key(row):
    return as_date(row.get("available_date")), as_date(row.get("receipt_date"))


def quarter_key(row):
    return row["rcept_no"], row["fs_div"], row["metric"], row["currency"]


def select_component(rows):
    if not rows:
        return None, "missing"
    values = {(r["currency"], Decimal(r["amount"])) for r in rows}
    if len(values) != 1:
        return None, "conflict"
    definitions = {canonical_definition(row) for row in rows} - {""}
    if len(definitions) != 1:
        return None, "definition_unverified" if not definitions else "definition_conflict"
    definition = next(iter(definitions))
    return min((r for r in rows if canonical_definition(r) == definition), key=lambda row: (
        Decimal(row["precision_unit"]), row.get("reference") or row.get("source_reference") or "",
    )), ""


def quarter_record(row, previous, quarter_start):
    keys = ("rcept_no", "available_date", "receipt_date", "ticker", "corp_code", "fs_div", "metric",
            "account_id", "account_name", "amount", "currency", "precision_unit", "start", "end", "unit")
    evidence = [{column: piece.get(column) or "" for column in keys} | {
        "source_reference": piece.get("source_reference") or piece.get("reference") or "",
        "source_type": piece.get("source_type") or piece.get("source") or "",
        "unit": piece.get("unit") or piece["currency"],
        "account_definition": canonical_definition(piece),
    } for piece in (row, previous)]
    return row | {
        "start": str(quarter_start), "period_start": str(quarter_start), "duration": "quarter",
        "period_end": str(row["end"]), "account_id": row.get("account_id") or "",
        "account_name": row.get("account_name") or "",
        "source_type": row.get("source_type") or row.get("source") or "",
        "source_reference": evidence[0]["source_reference"], "unit": row.get("unit") or row["currency"],
        "amount": str(Decimal(row["amount"]) - Decimal(previous["amount"])),
        "precision_unit": str(Decimal(row["precision_unit"]) + Decimal(previous["precision_unit"])),
        "recovery_method": "accounting_identity", "calculation_formula": "current_ytd - previous_ytd",
        "source_check": "task11_verified", "verification_status": "verified_original_currency",
        "parser_version": VERSION, "component_evidence": json.dumps(evidence, ensure_ascii=False, default=str),
    }


def compare_with_direct(derived, direct):
    matching = [row for row in direct if row["currency"] == derived["currency"]
                and canonical_definition(row) == canonical_definition(derived)]
    if not matching:
        return "direct_definition_unverified"
    if len({Decimal(row["amount"]) for row in matching}) != 1:
        return "direct_value_conflict"
    value = min(matching, key=lambda row: Decimal(row["precision_unit"]))
    error = abs(Decimal(value["amount"]) - Decimal(derived["amount"]))
    tolerance = (Decimal(value["precision_unit"]) + Decimal(derived["precision_unit"])) / 2
    return "within_precision" if error <= tolerance else "outside_precision"


def quarter_accounting(targets, history, receipt_versions, blocked=(), *, compare_direct=False):
    """Evaluate CFS quarter windows against the full earlier release sequence."""
    by_receipt, versions = defaultdict(list), defaultdict(dict)
    for fact in history:
        if fact.get("period_role") == "current" and fact.get("fs_div") == "CFS" and fact.get("metric") in QUARTER_METRICS:
            by_receipt[fact["rcept_no"], fact["metric"]].append(fact)
    for version in receipt_versions:
        if all(time_key(version)):
            versions[version_key(version)][version["rcept_no"]] = version
    blocked_pairs = {candidate[:3] for candidate in blocked}
    issues, results = [], []
    for target in targets:
        quarter, end, metric = target["fiscal_quarter"], version_key(target)[2], target["metric"]
        key = (target["rcept_no"], metric)
        issue = {"rcept_no": key[0], "metric": metric, "fiscal_quarter": quarter,
                 "report_period_end": str(end or ""), "current_component": "", "prior_component": "",
                 "prior_rcept_no": "", "assessment": ""}
        if not end or quarter not in {2, 3, 4} or not is_month_end(end) or not all(time_key(target)):
            issue["assessment"] = "receipt_or_period_unverified"
        else:
            quarter_start = calendar_start(end, 3)
            previous_end = quarter_start - timedelta(days=1)
            current_rows = by_receipt[key]
            direct = [row for row in current_rows if usable_period(row, cumulative=False)]
            if direct and not compare_direct:
                issue["assessment"] = "direct_quarter_preserved"
                issues.append(issue)
                continue
            own = [r for r in current_rows if usable_period(r, cumulative=True)]
            current, reason = select_component(own)
            issue["current_component"] = reason or "available"
            if (key[0], "CFS", metric) in blocked_pairs:
                issue["assessment"] = "target_value_conflict"
            elif current is None:
                issue["assessment"] = "current_component_" + reason
            else:
                available, received = time_key(target)
                prior_key = target["ticker"], target["corp_code"], previous_end
                candidates = [r for r in versions[prior_key].values() if time_key(r)[0] <= available
                              and time_key(r)[1] < received]
                latest_time = max(map(time_key, candidates), default=None)
                latest = [r for r in candidates if time_key(r) == latest_time]
                if len(latest) != 1:
                    issue["assessment"] = "prior_version_conflict" if latest else "prior_receipt_unavailable"
                elif QUARTER.get(latest[0].get("report_code"), latest[0].get("fiscal_quarter")) != quarter - 1:
                    issue["assessment"] = "prior_report_code_or_period_unverified"
                else:
                    prior_receipt = latest[0]["rcept_no"]
                    issue["prior_rcept_no"] = prior_receipt
                    prior_rows = [row for row in by_receipt[prior_receipt, metric]
                                  if usable_period(row, cumulative=True) and as_date(row["start"]) == as_date(current["start"])]
                    previous, reason = select_component(prior_rows)
                    issue["prior_component"] = reason or "available"
                    if (prior_receipt, "CFS", metric) in blocked_pairs:
                        issue["assessment"] = "prior_component_conflict"
                    elif previous is None:
                        issue["assessment"] = "prior_component_" + reason
                    elif previous["currency"] != current["currency"]:
                        issue["assessment"] = "currency_mismatch"
                    elif canonical_definition(previous) != canonical_definition(current):
                        issue["assessment"] = "account_definition_mismatch"
                    else:
                        derived = quarter_record(current, previous, quarter_start)
                        issue["assessment"] = "verified_quarter"
                        if direct:
                            issue["direct_crosscheck"] = compare_with_direct(derived, direct)
                        else:
                            results.append(derived)
            if direct:
                issue.setdefault("direct_crosscheck", issue["assessment"])
                issue["assessment"] = "direct_quarter_preserved"
        issues.append(issue)
    return results, issues


def derive_quarters(recovered, history, blocked=(), *, receipt_versions=None):
    """Compatibility entry point for the repair runner and its existing checkpoint."""
    history = list(history)
    targets = {(row["rcept_no"], row["metric"]): row for row in recovered if row["fs_div"] == "CFS"
               and row["metric"] in QUARTER_METRICS and row.get("fiscal_quarter") in {2, 3, 4}
               and row.get("duration") in {"annual", "ytd"}}
    versions = history if receipt_versions is None else receipt_versions
    return quarter_accounting(targets.values(), history, versions, blocked)[0]


def status_for(row, cfs, ofs, *, ofs_only=False, no_statements=False, cfs_seen=False):
    if len(cfs) == len(METRICS):
        return "complete_cfs"
    if cfs or cfs_seen:
        return "partial_cfs"
    if ofs_only and ofs:
        return "complete_ofs_only" if len(ofs) == len(METRICS) else "partial_ofs_only"
    if no_statements:
        return "no_financial_statements"
    return "unresolved"
