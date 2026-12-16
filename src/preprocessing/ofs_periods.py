"""PIT issuer-quarter calculations for independently scoped OFS evidence."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache

import pandas as pd

from src.preprocessing.filing_facts import QUARTER
from src.preprocessing.filing_repair_rules import as_date, calendar_start, is_month_end

FLOWS = ("separate_revenue", "separate_operating_income", "separate_net_income")
EQUITY = "separate_equity"
OPENING_EQUITY = "opening_separate_equity"
KEY = ["corp_code", "report_period_end"]
ANCHOR_COLUMNS = ["corp_code", "ticker", "report_period_end", "rcept_no", "receipt_date", "available_date",
                  "timing_verified"]
RECEIPT_COLUMNS = ["corp_code", "report_period_end", "rcept_no", "receipt_date", "available_date", "report_code"]
LINEAGE_COLUMNS = [
    *ANCHOR_COLUMNS[:-1], "financial_statement_scope", "output_metric", "output_start", "output_end",
    "method", "component", "component_start", "component_end", "input_role", "source_rcept_no", "source_receipt_date", "source_available_date",
    "source_report_period_end", "source_start", "source_end", "source_metric", "source_amount", "source_currency",
    "source_period_role", "source_reference",
]
SOURCE_AVAILABILITY = LINEAGE_COLUMNS.index("source_available_date")
DAY = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class Observation:
    rcept_no: str
    available_date: date
    receipt_date: date
    report_end: date
    start: date | None
    end: date
    metric: str
    currency: str
    amount: Decimal
    period_role: str
    reference: str
    fiscal_start: date | None


@dataclass(frozen=True, slots=True)
class Value:
    amount: Decimal
    currency: str
    start: date | None
    end: date
    method: str
    inputs: tuple[tuple[str, Observation, date | None, date], ...]


@dataclass(frozen=True, slots=True)
class Receipt:
    rcept_no: str
    period: date
    received: date
    available: date
    quarter: int | None
    facts: tuple[Observation, ...]


@lru_cache(maxsize=4096)
def move_quarters(end, offset):
    return (pd.Timestamp(end) + pd.offsets.MonthEnd(offset * 3)).date()


def report_code(value):
    if pd.isna(value):
        return None
    return QUARTER.get(str(value).split(".")[0])


def read_receipt_ledger(facts, receipts):
    """Keep zero-fact versions in the ledger to avoid silently going back to a superseded report."""
    frame = facts if receipts is None else receipts
    versions = frame[RECEIPT_COLUMNS].drop_duplicates()
    if versions.rcept_no.duplicated().any():
        raise ValueError("Conflicting receipt metadata in the OFS version ledger")
    observations = defaultdict(list)
    for row in facts.itertuples(index=False):
        reference = getattr(row, "source_reference", "")
        observations[row.rcept_no].append((
            row.corp_code,
            Observation(row.rcept_no, as_date(row.available_date), as_date(row.receipt_date),
                        as_date(row.report_period_end), as_date(row.start), as_date(row.end), row.metric, row.currency,
                        Decimal(str(row.amount)), row.period_role, "" if pd.isna(reference) else str(reference),
                        as_date(getattr(row, "fiscal_start", None))),
        ))
    ledger = defaultdict(list)
    by_number = {}
    for row in versions.itertuples(index=False):
        period, received, available = map(as_date, (row.report_period_end, row.receipt_date, row.available_date))
        entries = observations.pop(row.rcept_no, [])
        if not (period and received and available and period < received < available):
            if entries:
                raise ValueError(f"Invalid source receipt dates for {row.rcept_no}")
            continue
        kept = []
        for corp, fact in entries:
            if (corp, fact.report_end, fact.receipt_date, fact.available_date) != (
                row.corp_code, period, received, available,
            ):
                raise ValueError(f"OFS source facts disagree with receipt ledger for {row.rcept_no}")
            if not fact.end or fact.end > period or not fact.amount.is_finite() or pd.isna(fact.currency) or not fact.currency:
                raise ValueError(f"Invalid OFS source amount, currency or period for {row.rcept_no}")
            if fact.period_role not in {"current", "comparative"} or (
                fact.period_role == "current" and fact.end != period
            ) or (fact.period_role == "comparative" and fact.end >= period):
                raise ValueError(f"OFS source period role disagrees with dates for {row.rcept_no}")
            kept.append(fact)
        receipt = Receipt(row.rcept_no, period, received, available, report_code(row.report_code), tuple(kept))
        ledger[row.corp_code].append(receipt)
        by_number[row.rcept_no] = (row.corp_code, receipt)
    if observations:
        raise ValueError("OFS source facts are missing from the receipt ledger")
    return ledger, by_number


def direct(receipt, metric, start, end, *, currency=None, role="current", fiscal_start=None):
    if receipt is None:
        return None, "receipt_missing"
    candidates = [fact for fact in receipt.facts if fact.metric == metric and fact.period_role == role]
    if not candidates:
        return None, "account_missing"
    exact_period = [fact for fact in candidates if (fact.start, fact.end) == (start, end)
                    and (fiscal_start is None or fact.fiscal_start in {None, fiscal_start})]
    if not exact_period:
        return None, "period_mismatch"
    applicable = [fact for fact in exact_period if currency is None or fact.currency == currency]
    if not applicable:
        return None, "currency_mismatch"
    if len({fact.currency for fact in applicable}) != 1:
        return None, "currency_conflict"
    if len({fact.amount for fact in applicable}) != 1:
        return None, "source_value_conflict"
    fact = min(applicable, key=lambda item: item.reference)
    return Value(fact.amount, fact.currency, start, end, "reported", (("add", fact, start, end),)), ""


def window_receipt(history, end, quarter=None):
    entries = history.get(end, ())
    if len(entries) != 1:
        return None, "ambiguous_receipt" if entries else "receipt_missing"
    receipt, = entries
    if quarter is not None and receipt.quarter != quarter:
        return None, "period_mismatch"
    return receipt, ""


def fiscal_ytd(receipt, metric, *, currency=None):
    if not receipt or receipt.quarter is None or not is_month_end(receipt.period):
        return None, "period_mismatch"
    start = calendar_start(receipt.period, 3 * receipt.quarter)
    return direct(receipt, metric, start, receipt.period, currency=currency, fiscal_start=start)


def standalone(receipt, history, metric):
    if receipt is None:
        return None, "receipt_missing"
    end, quarter = receipt.period, receipt.quarter
    if quarter is None or not is_month_end(end):
        return None, "period_mismatch"
    start = calendar_start(end, 3)
    fiscal_start = calendar_start(end, 3 * quarter)
    amount, reason = direct(receipt, metric, start, end, fiscal_start=fiscal_start)
    if amount or quarter == 1 or reason in {"currency_conflict", "source_value_conflict"}:
        return amount, reason
    ytd, reason = fiscal_ytd(receipt, metric)
    if not ytd:
        return None, reason
    earlier, reason = window_receipt(history, start - DAY, quarter - 1)
    if not earlier:
        return None, reason
    prior, reason = direct(earlier, metric, fiscal_start, start - DAY, currency=ytd.currency, fiscal_start=fiscal_start)
    if not prior:
        return None, reason
    return Value(ytd.amount - prior.amount, ytd.currency, start, end, "same_fiscal_year_ytd_difference",
                 (("add", ytd.inputs[0][1], start, end), ("subtract", prior.inputs[0][1], start, end))), ""


def four_quarters(receipt, history, metric, current, current_reason):
    if current is None:
        return None, current_reason
    values = [current]
    for offset in (1, 2, 3):
        period = move_quarters(receipt.period, -offset)
        quarter = (receipt.quarter - offset - 1) % 4 + 1
        prior, reason = window_receipt(history, period, quarter)
        if not prior:
            return None, reason
        amount, reason = standalone(prior, history, metric)
        if amount is None:
            return None, reason
        if amount.currency != current.currency:
            return None, "currency_mismatch"
        if amount.end + DAY != values[-1].start:
            return None, "period_mismatch"
        values.append(amount)
    values.reverse()
    if values[0].start != calendar_start(receipt.period, 12):
        return None, "period_mismatch"
    return Value(sum(value.amount for value in values), current.currency, values[0].start, receipt.period,
                 "four_quarters", tuple(item for value in values for item in value.inputs)), ""


def bridge(receipt, history, metric, current_ytd, current_reason):
    if not current_ytd:
        return None, current_reason
    start = current_ytd.start
    annual_end = start - DAY
    annual_receipt, reason = window_receipt(history, annual_end, 4)
    if not annual_receipt:
        return None, reason
    annual, reason = fiscal_ytd(annual_receipt, metric, currency=current_ytd.currency)
    if not annual:
        return None, reason
    previous_end = move_quarters(receipt.period, -4)
    ttm_start = previous_end + DAY
    if (ttm_start != calendar_start(receipt.period, 12)
            or annual.start != calendar_start(previous_end, 3 * receipt.quarter)):
        return None, "period_mismatch"
    previous_receipt, reason = window_receipt(history, previous_end, receipt.quarter)
    if previous_receipt:
        previous, reason = fiscal_ytd(previous_receipt, metric, currency=current_ytd.currency)
    else:
        previous = None
    if previous:
        method = "ytd_bridge_prior_receipt"
    elif reason in {"receipt_missing", "account_missing", "period_mismatch"}:
        previous, reason = direct(receipt, metric, annual.start, previous_end,
                                  currency=current_ytd.currency, role="comparative")
        method = "ytd_bridge_current_receipt_comparative"
    if not previous:
        return None, reason
    inputs = current_ytd.inputs + annual.inputs + (("subtract", previous.inputs[0][1], previous.start, previous.end),)
    return Value(current_ytd.amount + annual.amount - previous.amount, current_ytd.currency, ttm_start, receipt.period,
                 method, inputs), ""


def yoy(current, base, current_reason, base_reason):
    if current is None or base is None:
        return None, current_reason if current is None else base_reason
    if current.currency != base.currency:
        return None, "currency_mismatch"
    if current.start is not None and (
        base.start != calendar_start(base.end, 3) or current.start != calendar_start(current.end, 3)
    ):
        return None, "period_mismatch"
    if current.start is None and base.start is not None:
        return None, "period_mismatch"
    if base.amount <= 0:
        return None, "nonpositive_base"
    return Value(current.amount / base.amount - 1, current.currency, current.start, current.end, "year_over_year",
                 current.inputs + tuple(("base_" + role, fact, start, end) for role, fact, start, end in base.inputs)), ""


def add_output(row, entries, name, result):
    value, reason = result
    row[name] = float(value.amount) if value is not None and name.endswith("_yoy") else (
        value.amount if value is not None else None)
    row[f"{name}_reason"] = reason
    row[f"{name}_currency"] = value.currency if value else None
    row[f"{name}_method"] = value.method if value else None
    if not value:
        return
    anchor = tuple(row[key] for key in (*ANCHOR_COLUMNS[:-1], "financial_statement_scope"))
    entries.extend((
        *anchor, name, value.start, value.end, value.method, component, start, end, role, fact.rcept_no,
        fact.receipt_date, fact.available_date, fact.report_end, fact.start, fact.end, fact.metric, str(fact.amount),
        fact.currency, fact.period_role, fact.reference,
    ) for component, (role, fact, start, end) in enumerate(value.inputs, 1))


def build_anchor(anchor, receipt, history, block_reason):
    row = {key: getattr(anchor, key) for key in ANCHOR_COLUMNS}
    row["financial_statement_scope"] = "OFS"
    row["fiscal_quarter"] = receipt.quarter if receipt else None
    row["fiscal_year"] = (move_quarters(anchor.report_period_end, 4 - receipt.quarter).year
                          if receipt and receipt.quarter and is_month_end(anchor.report_period_end) else None)
    entries = []
    if block_reason:
        names = [f"{metric}_{kind}" for metric in FLOWS for kind in ("q", "ytd", "ttm", "yoy")]
        for name in (*names, EQUITY, f"{EQUITY}_yoy", OPENING_EQUITY):
            add_output(row, entries, name, (None, block_reason))
        row["max_input_available_date"] = None
        return row, entries

    end = receipt.period
    prior_year_end = move_quarters(end, -4)
    prior_year, historical_reason = window_receipt(history, prior_year_end, receipt.quarter)
    income_ttm = None
    for metric in FLOWS:
        current, current_reason = standalone(receipt, history, metric)
        current_ytd, ytd_reason = fiscal_ytd(receipt, metric)
        ttm, ttm_reason = four_quarters(receipt, history, metric, current, current_reason)
        if not ttm:
            fallback, fallback_reason = bridge(receipt, history, metric, current_ytd, ytd_reason)
            if fallback:
                ttm, ttm_reason = fallback, ""
            else:
                # Retain distinct diagnostics for unavailable four-quarter inputs and the bridge.
                ttm_reason = "|".join(dict.fromkeys((ttm_reason, fallback_reason)))
        base, base_reason = (standalone(prior_year, history, metric) if prior_year else (None, historical_reason))
        add_output(row, entries, f"{metric}_q", (current, current_reason))
        add_output(row, entries, f"{metric}_ytd", (current_ytd, ytd_reason))
        add_output(row, entries, f"{metric}_ttm", (ttm, ttm_reason))
        add_output(row, entries, f"{metric}_yoy", yoy(current, base, current_reason, base_reason))
        if metric == "separate_net_income":
            income_ttm = ttm

    equity, equity_reason = direct(receipt, EQUITY, None, end)
    if prior_year and is_month_end(end):
        prior_equity, prior_reason = direct(prior_year, EQUITY, None, prior_year_end)
    else:
        prior_equity, prior_reason = None, historical_reason or "period_mismatch"
    add_output(row, entries, EQUITY, (equity, equity_reason))
    add_output(row, entries, f"{EQUITY}_yoy", yoy(equity, prior_equity, equity_reason, prior_reason))

    opening, reason = None, "income_ttm_missing"
    if income_ttm:
        opening_end = income_ttm.start - DAY
        opening_receipt, reason = window_receipt(history, opening_end)
        if opening_receipt:
            opening, reason = direct(opening_receipt, EQUITY, None, opening_end, currency=income_ttm.currency)
        if reason in {"receipt_missing", "account_missing", "period_mismatch"}:
            opening, reason = direct(receipt, EQUITY, None, opening_end, currency=income_ttm.currency,
                                     role="comparative")
    add_output(row, entries, OPENING_EQUITY, (opening, reason))
    row["max_input_available_date"] = max((item[SOURCE_AVAILABILITY] for item in entries), default=None)
    return row, entries


def build_ofs_panel(anchors, facts, receipts=None):
    """Replay original and corrected OFS receipts known by each frozen issuer-quarter decision."""
    if anchors.duplicated(KEY).any() or anchors.rcept_no.duplicated().any():
        raise ValueError("Duplicate OFS issuer-quarter anchors")
    if not facts.financial_statement_scope.eq("OFS").fillna(False).all() or (
        "fs_div" in facts and not facts.fs_div.eq("OFS").fillna(False).all()
    ):
        raise ValueError("OFS calculations received mixed statement scopes")
    if not facts.metric.isin((*FLOWS, EQUITY)).all():
        raise ValueError("OFS calculations received unmapped metrics")

    anchors = anchors[ANCHOR_COLUMNS].copy()
    for name in ("report_period_end", "receipt_date", "available_date"):
        anchors[name] = anchors[name].map(as_date)
    if anchors[["corp_code", "report_period_end", "rcept_no", "available_date"]].isna().any(axis=None):
        raise ValueError("Incomplete frozen issuer-period keys")
    ledger, by_number = read_receipt_ledger(facts, receipts)
    records, provenance = [], []
    for corp, issuer in anchors.groupby("corp_code", sort=False):
        events = iter(sorted(ledger.get(corp, ()), key=lambda entry: (entry.available, entry.received, entry.rcept_no)))
        upcoming = next(events, None)
        history = {}
        for row in issuer.sort_values(["available_date", "report_period_end"]).itertuples(index=False):
            while upcoming and upcoming.available <= row.available_date:
                existing = history.get(upcoming.period, ())
                if not existing or upcoming.received > existing[0].received:
                    history[upcoming.period] = (upcoming,)
                elif upcoming.received == existing[0].received:
                    history[upcoming.period] = (*existing, upcoming)
                upcoming = next(events, None)
            version = by_number.get(row.rcept_no)
            receipt = version[1] if version and version[0] == corp and version[1].period == row.report_period_end else None
            if pd.isna(row.timing_verified) or not row.timing_verified or not row.receipt_date or row.receipt_date >= row.available_date:
                block = "timing_unverified"
            elif not receipt:
                block = "anchor_receipt_missing"
            elif receipt.received != row.receipt_date or receipt.available > row.available_date:
                block = "timing_unverified"
            else:
                block = ""
            record, used = build_anchor(row, receipt, history, block)
            records.append(record)
            provenance.extend(used)
    panel = pd.DataFrame(records)
    if panel.empty:
        raise ValueError("No frozen issuer-quarter anchors for the OFS panel")
    for column in ("report_period_end", "receipt_date", "available_date", "max_input_available_date"):
        panel[column] = pd.to_datetime(panel[column])
    lineage = pd.DataFrame(provenance, columns=LINEAGE_COLUMNS)
    for column in ("report_period_end", "receipt_date", "available_date", "output_start", "output_end",
                   "component_start", "component_end", "source_receipt_date", "source_available_date",
                   "source_report_period_end", "source_start", "source_end"):
        lineage[column] = pd.to_datetime(lineage[column])
    return panel.sort_values(KEY).reset_index(drop=True), lineage
