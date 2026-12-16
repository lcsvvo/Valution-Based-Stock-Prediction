"""Compose the final PIT research panel from immutable STEP 11 and STEP 15 assets."""

from collections import defaultdict
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import cfs_preparation as scope, ofs_periods as period, research_panel as prior
from src.preprocessing import ofs_valuation, residual_extra_ofs
from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_facts import EQUITY, INCOME, METRICS, OPERATING, REVENUE
from src.preprocessing.final_missing import standard_duration
from src.preprocessing.ofs_source import LEGACY_OFS_METRIC

KEY = ["corp_code", "report_period_end"]
ANCHOR = period.ANCHOR_COLUMNS
RATIOS = prior.RATIOS
FLOW_NAMES = {REVENUE: "revenue", OPERATING: "operating_income", INCOME: "net_income"}
CORE = [f"{name}_q" for name in FLOW_NAMES.values()] + ["equity"]
TTM = [f"{name}_ttm" for name in FLOW_NAMES.values()]
YOY = [f"{name}_yoy" for name in FLOW_NAMES.values()] + ["equity_yoy"]
VALUES = [*CORE, *TTM, *YOY, "opening_equity", *RATIOS]
FACT_COLUMNS = [*period.RECEIPT_COLUMNS, "metric", "amount", "start", "end", "currency", "period_role",
                "fiscal_start", "source_reference", "recovery_method"]
OFS_OUTPUTS = {
    **{f"separate_{name}_{suffix}": f"{name}_{suffix}" for name in FLOW_NAMES.values()
       for suffix in ("q", "ttm", "yoy")},
    "separate_equity": "equity", "separate_equity_yoy": "equity_yoy",
    "opening_separate_equity": "opening_equity",
    **{f"{name.upper()}_OFS": name for name in RATIOS},
}
OFS_FILES = {
    "company": "ofs_company_quarter_panel.parquet", "ttm": "ofs_ttm_growth.parquet",
    "valuation": "ofs_valuations.parquet", "lineage": "ofs_calculation_lineage.parquet",
}
OFS_SOURCE_FILE = "ofs_source_values.parquet"
OFS_FACT_COLUMNS = [*period.RECEIPT_COLUMNS, "metric", "start", "end", "currency", "amount",
                    "period_role", "source_reference", "fiscal_start", "fs_div", "financial_statement_scope",
                    "verification_complete"]
OFS_OVERLAY_METHODS = {"step15_complete_same_receipt_reuse", "same_receipt_xml_xbrl_match",
                       "same_receipt_snapshot_replay", "same_receipt_total_income_document_xbrl"}
STATUS = {
    "confirmed_cfs_exists": scope.CONFIRMED_PRESENT,
    "confirmed_ofs_only": scope.CONFIRMED_ABSENT,
    "confirmed_cfs_absent_ofs_unverified": scope.CONFIRMED_ABSENT,
}
DATE_COLUMNS = ("receipt_date", "available_date", "report_period_end")


def status_rows(receipts, scopes):
    statuses = scopes[["rcept_no", "status"]].copy()
    statuses["status"] = statuses.status.replace(STATUS)
    statuses["proof"] = scopes["proof"] if "proof" in scopes else scopes.status
    statuses["publication_date"] = scopes["publication_date"] if "publication_date" in scopes else pd.NaT
    statuses["publication_date"] = pd.to_datetime(statuses.publication_date)
    ledger = receipts.merge(statuses, on="rcept_no", how="left", validate="one_to_one")
    ledger["status"] = ledger.status.fillna(scope.UNCONFIRMED)
    # Snapshot proof is receipt-local. A supplied date must be within the verified receipt window.
    verified = ledger.publication_date.isna() | (
        ledger.publication_date.ge(ledger.receipt_date) & ledger.publication_date.le(ledger.available_date))
    if "source_rcept_no" in scopes:
        cited = ledger.rcept_no.map(scopes.set_index("rcept_no").source_rcept_no)
        verified &= cited.isna() | cited.eq(ledger.rcept_no)
    ledger.loc[~verified, "status"] = scope.UNCONFIRMED
    ledger.loc[~verified, "proof"] = "scope_evidence_timing_unverified"
    return ledger


def same_anchor(frame, anchors):
    result = anchors[ANCHOR].merge(frame, on=[*KEY, "ticker", "rcept_no"], how="left", validate="one_to_one",
                                  suffixes=("", "_source"), indicator=True)
    matched = result._merge.eq("both")
    if (matched & (~result.receipt_date.eq(result.receipt_date_source)
                   | ~result.available_date.eq(result.available_date_source)
                   | ~result.timing_verified.eq(result.timing_verified_source))).any():
        raise ValueError("STEP 15 OFS anchor metadata differs from the frozen panel")
    if not result.loc[matched, "financial_statement_scope"].eq("OFS").all():
        raise ValueError("Unexpected financial statement scope in a STEP 15 panel asset")
    return result.drop(columns=["_merge", "receipt_date_source", "available_date_source", "timing_verified_source",
                                "financial_statement_scope"])


def load_ofs(base_dir, anchors, inputs):
    """Reuse the completed strict OFS build and its original-archive calculation lineage."""
    keys = anchors[ANCHOR]
    if anchors.empty:
        return pd.DataFrame(columns=[*KEY, *VALUES]), pd.DataFrame(columns=period.LINEAGE_COLUMNS)
    result = keys.copy()
    branches = {}
    for kind, name in OFS_FILES.items():
        frame = (inputs[kind] if inputs is not None else pd.read_parquet(
            Path(base_dir) / name, filters=[("rcept_no", "in", sorted(set(anchors.rcept_no)))],
        ))
        frame = frame[frame.rcept_no.isin(anchors.rcept_no)]
        if kind == "lineage":
            financial = frame.output_metric.map(OFS_OUTPUTS)
            branches[kind] = frame.loc[financial.notna()].assign(output_metric=financial[financial.notna()])
            continue
        aligned = same_anchor(frame, anchors)
        for old, new in OFS_OUTPUTS.items():
            if old not in aligned:
                continue
            branches[new] = aligned[old]
            for qual in ("currency", "method", "reason"):
                if f"{old}_{qual}" in aligned:
                    branches[f"{new}_{qual}"] = aligned[f"{old}_{qual}"]
    result = pd.concat([result, pd.DataFrame({key: val for key, val in branches.items() if key != "lineage"})],
                       axis=1)
    return result, branches["lineage"]



def accepted_ofs_sources(overlay, ledger):
    """Validate a STEP 17 OFS overlay against the receipt ledger and its official dates."""
    if overlay is None or overlay.empty:
        return pd.DataFrame(columns=OFS_FACT_COLUMNS)
    key = ["rcept_no", "metric"]
    if overlay.duplicated(key).any():
        raise ValueError("Duplicate receipt-account OFS overlay")
    source_fields = [*key, "ofs_metric", "corp_code", "report_period_end", "source_rcept_no",
                     "source_available_date", "amount", "currency", "start", "end", "unit_multiplier",
                     "fs_div", "period_role", "source_type", "source_path", "validation"]
    candidate = overlay[source_fields].copy()
    for name in ("source_reference", "evidence_location", "publication_date", "official_date_reference",
                 "corroborating_source_path", "corroborating_source_reference"):
        candidate[name] = overlay[name] if name in overlay else pd.NA
    candidate.source_reference = candidate.source_reference.fillna(candidate.evidence_location)
    metadata = ["rcept_no", "corp_code", "ticker", *DATE_COLUMNS, "report_code", "status", "pit_verified",
                "official_ofs_date_reference"]
    data = candidate.merge(ledger[metadata], on="rcept_no", suffixes=("", "_ledger"), validate="many_to_one", how="left")
    for name in ("start", "end", "source_available_date", "publication_date", "report_period_end"):
        data[name] = pd.to_datetime(data[name], format="mixed", errors="coerce")
    timing = data.pit_verified.eq(True) & data.source_available_date.eq(data.available_date)
    alternative = data.official_ofs_date_reference.fillna("").ne("")
    timing &= ~alternative | (
        data.official_date_reference.eq(data.official_ofs_date_reference).fillna(False)
        & data.publication_date.eq(data.receipt_date)
    )
    valid_period = pd.Series([
        bool(residual_extra_ofs._duration(code, metric, start, end)) if pd.notna(end) else False
        for code, metric, start, end in zip(data.report_code, data.metric, data.start, data.end)
    ], index=data.index)
    amount = data.amount.map(exact_number)
    unit = data.unit_multiplier.map(exact_number)
    total_income_recheck = data.validation.eq("same_receipt_total_income_document_xbrl")
    corroborated = ~total_income_recheck | (
        data.ofs_metric.eq("separate_net_income") & data.source_type.eq("document")
        & data.corroborating_source_path.fillna("").ne("")
        & data.corroborating_source_path.ne(data.source_path)
        & data.corroborating_source_reference.fillna("").ne("")
    )
    verified = (
        timing & data.rcept_no.eq(data.source_rcept_no) & data.corp_code.eq(data.corp_code_ledger)
        & data.status.eq(scope.CONFIRMED_ABSENT) & data.fs_div.eq("OFS") & data.period_role.eq("current")
        & data.ofs_metric.eq(data.metric.map(LEGACY_OFS_METRIC))
        & data.report_period_end.eq(data.report_period_end_ledger) & data.end.eq(data.report_period_end_ledger)
        & valid_period & data.currency.str.fullmatch("[A-Z]{3}").fillna(False)
        & amount.notna() & unit.map(lambda number: number is not None and number > 0)
        & data.source_type.isin(["document", "xbrl"]) & data.source_path.fillna("").ne("")
        & data.source_reference.fillna("").ne("") & data.validation.isin(OFS_OVERLAY_METHODS) & corroborated
    )
    if not verified.fillna(False).all():
        bad = data.loc[~verified.fillna(False), key].head(5).to_dict("records")
        raise ValueError(f"OFS overlay lacks same-receipt dated original evidence: {bad}")
    return data.assign(metric=data.ofs_metric, financial_statement_scope="OFS",
                       verification_complete=True, fiscal_start=pd.NaT)[[*OFS_FACT_COLUMNS, "validation"]].copy()


def exact_number(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def merge_ofs_sources(frozen, accepted):
    """Add distinct verified contexts and preserve original STEP 15 amounts."""
    context = ["rcept_no", "metric", "period_role", "start", "end"]
    for frame in (frozen, accepted):
        for column in ("start", "end", *DATE_COLUMNS):
            frame[column] = pd.to_datetime(frame[column], format="mixed", errors="coerce")
    if not frozen.verification_complete.eq(True).all() or not frozen.fs_div.eq("OFS").all():
        raise ValueError("STEP 15 source history contains unverified or mixed-scope values")
    if (frozen.duplicated(context + ["currency"]).any()
            or accepted.duplicated(context).any()):
        raise ValueError("Duplicate OFS source context")
    same_period = accepted.merge(frozen[context + ["amount", "currency"]], on=context, how="inner",
                                 suffixes=("", "_frozen"), validate="one_to_many")
    if (same_period.currency.ne(same_period.currency_frozen)
            | same_period.amount.map(exact_number).ne(same_period.amount_frozen.map(exact_number))).any():
        raise ValueError("STEP 17 OFS source conflicts with an existing STEP 15 amount or currency")
    duplicate = pd.MultiIndex.from_frame(accepted[context]).isin(pd.MultiIndex.from_frame(same_period[context]))
    reused = accepted.validation.eq("step15_complete_same_receipt_reuse")
    if (reused & ~duplicate).any():
        raise ValueError("STEP 17 STEP15-reuse row has no original matching STEP 15 context")
    return pd.concat([frozen, accepted[~duplicate]], ignore_index=True), accepted.loc[~duplicate].copy()


def incremental_ofs(anchors, ledger, base_dir, inputs, additional, frozen, lineage):
    """Fill affected OFS outputs using reviewed original source contexts and their PIT lineage."""
    accepted = accepted_ofs_sources(additional, ledger)
    if accepted.empty:
        return frozen, lineage
    markets = anchors.loc[anchors.corp_code.isin(accepted.corp_code)].copy()
    if markets.empty:
        return frozen, lineage
    issuer_scope = set(markets.corp_code)
    history = (inputs["source"] if inputs is not None else pd.read_parquet(
        Path(base_dir) / OFS_SOURCE_FILE, columns=OFS_FACT_COLUMNS,
        filters=[("corp_code", "in", sorted(issuer_scope))],
    ))
    history = history.loc[history.corp_code.isin(issuer_scope), OFS_FACT_COLUMNS].copy()
    active = accepted[accepted.corp_code.isin(issuer_scope)].copy()
    source, new = merge_ofs_sources(history, active)
    if new.empty:
        return frozen, lineage
    markets = markets[markets.corp_code.isin(new.corp_code)].copy()
    markets["timing_verified"] = True
    receipt_history = ledger[ledger.corp_code.isin(markets.corp_code)]
    source = source[source.corp_code.isin(markets.corp_code)]
    updated, operands = period.build_ofs_panel(markets[ANCHOR], source, receipts=receipt_history)

    which_source = {
        "rcept_no": "source_rcept_no", "metric": "source_metric", "start": "source_start", "end": "source_end",
        "currency": "source_currency", "source_reference": "source_reference",
    }
    source_key = list(which_source.values())
    evidence = new[list(which_source)].rename(columns=which_source)
    for name in ("source_start", "source_end"):
        evidence[name] = pd.to_datetime(evidence[name])
    uses_new = pd.MultiIndex.from_frame(operands[source_key]).isin(pd.MultiIndex.from_frame(evidence[source_key]))
    output_key = ["rcept_no", "output_metric"]
    changed = set(operands.loc[uses_new, output_key].itertuples(index=False, name=None))
    operands["source_recovery_method"] = np.where(uses_new, "step17_original_ofs", "step15_archive_verified")
    out = frozen.set_index("rcept_no").copy()
    by_receipt = updated.set_index("rcept_no")
    new_outputs = []
    financial = {old: name for old, name in OFS_OUTPUTS.items() if name not in RATIOS}
    for old, name in financial.items():
        if old not in by_receipt:
            continue
        if name not in out:
            out[name] = pd.Series(pd.NA, index=out.index, dtype=object)
        available = by_receipt[old].dropna()
        filling = [rid for rid in available.index if (rid, old) in changed and pd.isna(out.at[rid, name])]
        if not filling:
            continue
        out[name] = out[name].astype(object)
        out.loc[filling, name] = available.loc[filling].astype(object)
        for suffix in ("currency", "method", "reason"):
            column = f"{name}_{suffix}"
            if column not in out:
                out[column] = pd.Series(pd.NA, index=out.index, dtype=object)
            out.loc[filling, column] = by_receipt.loc[filling, f"{old}_{suffix}"]
        new_outputs.extend((rid, old) for rid in filling)
    if not new_outputs:
        return frozen, lineage

    additions = operands[pd.MultiIndex.from_frame(operands[output_key]).isin(new_outputs)].copy()
    additions.output_metric = additions.output_metric.map(financial)
    replaced = pd.MultiIndex.from_frame(lineage[output_key]).isin(pd.MultiIndex.from_frame(additions[output_key]))
    lineage = pd.concat([lineage[~replaced], additions], ignore_index=True)
    affected = set(additions.rcept_no)
    valuation_anchors = markets[markets.rcept_no.isin(affected)].reset_index(drop=True)
    with_valuation = valuation_anchors[ANCHOR].assign(financial_statement_scope="OFS")
    valuation_source = out.reindex(with_valuation.rcept_no).reset_index(drop=True)
    for old, name in financial.items():
        with_valuation[old] = valuation_source.get(name, pd.Series(pd.NA, index=with_valuation.index))
        with_valuation[f"{old}_currency"] = valuation_source.get(
            f"{name}_currency", pd.Series(pd.NA, index=with_valuation.index),
        ).astype("string")
    ratios = ofs_valuation.add_ofs_valuations(with_valuation, valuation_anchors).set_index("rcept_no")
    for old, name in OFS_OUTPUTS.items():
        if name not in RATIOS:
            continue
        if name not in out:
            out[name] = pd.Series(np.nan, index=out.index)
        if f"{name}_reason" not in out:
            out[f"{name}_reason"] = pd.Series(pd.NA, index=out.index, dtype=object)
        if f"{name}_method" not in out:
            out[f"{name}_method"] = pd.Series(pd.NA, index=out.index, dtype=object)
        out[name] = pd.to_numeric(out[name], errors="coerce").astype(float)
        missing = ratios.index[out.loc[ratios.index, name].isna()]
        out.loc[missing, name] = ratios.loc[missing, old]
        out.loc[missing, f"{name}_reason"] = ratios.loc[missing, f"{old}_reason"]
        filled = missing[ratios.loc[missing, old].notna()]
        out.loc[filled, f"{name}_method"] = "step17_ofs_valuation"
    frozen_columns = [name for name in VALUES if name in frozen]
    before = frozen.set_index("rcept_no")[frozen_columns]
    after = out.loc[before.index, frozen_columns]
    unchanged = before.eq(after).fillna(False) | before.isna()
    if not unchanged.all(axis=None):
        raise ValueError("Incremental OFS calculation changed a populated STEP 15 output")
    return out.reset_index(), lineage

def snapshot_facts(snapshot_path, overlay_path, ledger, recoveries):
    numbers = ledger[["rcept_no", "corp_code", "receipt_date", "available_date", "report_period_end", "report_code"]]
    valid = set(ledger.loc[ledger.status.eq(scope.CONFIRMED_PRESENT) & ledger.pit_verified, "rcept_no"])
    filters = [("corp_code", "in", sorted(set(ledger.corp_code))), ("fs_div", "=", "CFS"),
               ("metric", "in", list(METRICS)), ("period_role", "in", ["current", "comparative"])]
    column_names = [*FACT_COLUMNS, "reference"]
    if isinstance(snapshot_path, pd.DataFrame):
        stored = snapshot_path[snapshot_path.corp_code.isin(ledger.corp_code)
                               & snapshot_path.fs_div.eq("CFS") & snapshot_path.metric.isin(METRICS)].copy()
        stored = stored[column_names]
    else:
        stored = pd.read_parquet(snapshot_path, columns=column_names, filters=filters)
    stored = stored[stored.rcept_no.isin(valid)].copy()
    stored["source_reference"] = stored.source_reference.fillna("").where(stored.source_reference.fillna("").ne(""),
                                                                           stored.reference)
    stored["recovery_method"] = stored.recovery_method.fillna("").replace("", "snapshot_cfs")
    base_current = stored[stored.period_role.eq("current")][["rcept_no", "metric"]]
    seen = set(base_current.itertuples(index=False, name=None))
    parts = [stored[FACT_COLUMNS]]
    if overlay_path is not None:
        overlay = overlay_path if isinstance(overlay_path, pd.DataFrame) else pd.read_parquet(overlay_path)
        overlay = overlay[overlay.fs_div.eq("CFS") & overlay.rcept_no.isin(valid)].copy()
        retain = [(rid, metric) not in seen for rid, metric in zip(overlay.rcept_no, overlay.metric)]
        overlay = overlay.loc[retain]
        seen.update(overlay[["rcept_no", "metric"]].itertuples(index=False, name=None))
        overlay = overlay.drop(columns=[col for col in numbers if col != "rcept_no" and col in overlay])
        overlay = overlay.merge(numbers, on="rcept_no", validate="many_to_one")
        parts.append(overlay.reindex(columns=FACT_COLUMNS))
    if not recoveries.empty:
        accepted = recoveries[recoveries.rcept_no.isin(valid)].copy()
        accepted = accepted.merge(numbers, on="rcept_no", validate="many_to_one", suffixes=("","_ledger"))
        for column in numbers.columns.drop("rcept_no"):
            ledger_name = f"{column}_ledger"
            if ledger_name in accepted:
                accepted[column] = accepted.pop(ledger_name)
        overlaps = any((r.rcept_no, r.metric) in seen for r in accepted.itertuples())
        if overlaps:
            raise ValueError("CFS recovery overlaps a frozen current value for the same receipt-account")
        accepted["source_reference"] = accepted.evidence_location
        if "recovery_method" not in accepted:
            accepted["recovery_method"] = "same_receipt_" + accepted.validation
        parts.append(accepted.reindex(columns=FACT_COLUMNS))
    facts = pd.concat(parts, ignore_index=True)
    dates = ("start", "end", "fiscal_start", *DATE_COLUMNS)
    facts = facts.assign(**{name: pd.to_datetime(facts[name], errors="coerce") for name in dates})
    date_valid = facts.end.notna() & facts.end.le(facts.report_period_end) & (
        (facts.period_role.eq("current") & facts.end.eq(facts.report_period_end))
        | (facts.period_role.eq("comparative") & facts.end.lt(facts.report_period_end))
    )
    matched = facts.merge(numbers, on="rcept_no", suffixes=("", "_receipt"), validate="many_to_one")
    agree = pd.Series(True, index=matched.index)
    for col in ("corp_code", *DATE_COLUMNS):
        agree &= matched[col].eq(matched[f"{col}_receipt"])
    usable = (date_valid & agree & facts.amount.notna() & facts.currency.str.fullmatch("[A-Z]{3}").fillna(False)
              & facts.source_reference.fillna("").ne("")
              & ((facts.metric.eq(EQUITY) & facts.start.isna())
                 | (~facts.metric.eq(EQUITY) & facts.start.notna() & facts.start.le(facts.end))))
    # Snapshot-quality failures are held as operands. New recovery candidates must meet the same input criteria.
    return facts.loc[usable].copy()


def cfs_calculations(receipt, history):
    results = {}
    prior_year_end = period.move_quarters(receipt.period, -4)
    prior_year, yearly_reason = period.window_receipt(history, prior_year_end, receipt.quarter)
    income_ttm = None
    for metric, name in FLOW_NAMES.items():
        current, reason = period.standalone(receipt, history, metric)
        results[f"{name}_q"] = current, reason
        ttm, ttm_reason = period.four_quarters(receipt, history, metric, current, reason)
        if ttm is None:
            cumulative, cumulative_reason = period.fiscal_ytd(receipt, metric)
            if receipt.quarter == 4 and cumulative:
                ttm, ttm_reason = replace(cumulative, method="annual_reported"), ""
            else:
                ttm, ttm_reason = period.bridge(receipt, history, metric, cumulative, cumulative_reason)
        results[f"{name}_ttm"] = ttm, ttm_reason
        base, base_reason = period.standalone(prior_year, history, metric) if prior_year else (None, yearly_reason)
        results[f"{name}_yoy"] = period.yoy(current, base, reason, base_reason)
        if metric == INCOME:
            income_ttm = ttm

    equity, equity_reason = period.direct(receipt, EQUITY, None, receipt.period)
    results["equity"] = equity, equity_reason
    base, base_reason = (period.direct(prior_year, EQUITY, None, prior_year_end)
                         if prior_year else (None, yearly_reason))
    results["equity_yoy"] = period.yoy(equity, base, equity_reason, base_reason)
    if income_ttm:
        opening_end = income_ttm.start - period.DAY
        opening, reason = period.window_receipt(history, opening_end)
        results["opening_equity"] = (period.direct(opening, EQUITY, None, opening_end, currency=income_ttm.currency)
                                     if opening else (None, reason))
    else:
        results["opening_equity"] = None, "income_ttm_missing"
    return results


def incremental_cfs(anchors, ledger, snapshot_path, overlay_path, recoveries):
    if recoveries.empty:
        return {}, pd.DataFrame(columns=period.LINEAGE_COLUMNS)
    issuers = set(ledger.loc[ledger.rcept_no.isin(recoveries.rcept_no), "corp_code"])
    affected = anchors[anchors.corp_code.isin(issuers) & anchors.status.eq(scope.CONFIRMED_PRESENT)
                       & anchors.timing_verified].copy()
    if affected.empty:
        return {}, pd.DataFrame(columns=period.LINEAGE_COLUMNS)
    histories = ledger[ledger.corp_code.isin(issuers) & ledger.pit_verified]
    facts = snapshot_facts(snapshot_path, overlay_path, histories, recoveries)
    by_corp, by_number = period.read_receipt_ledger(facts, histories)
    recovery_keys = set(recoveries[["rcept_no", "metric"]].itertuples(index=False, name=None))
    references = facts[["rcept_no", "source_reference", "recovery_method"]].drop_duplicates()
    source_methods = references.groupby(["rcept_no", "source_reference"]).recovery_method.agg(
        lambda m: "|".join(sorted(set(m.dropna()))))
    outputs, provenance = {}, []
    for corp_code, group in affected.groupby("corp_code", sort=False):
        sorted_anchors = group.sort_values(["available_date", "report_period_end", "rcept_no"])
        events = iter(sorted(by_corp.get(corp_code, ()), key=lambda r: (r.available, r.received, r.rcept_no)))
        upcoming = next(events, None)
        history = {}
        for anchor in sorted_anchors.to_dict("records"):
            available = anchor["available_date"].date()
            while upcoming and upcoming.available <= available:
                previous = history.get(upcoming.period, ())
                if not previous or upcoming.received > previous[0].received:
                    history[upcoming.period] = (upcoming,)
                elif upcoming.received == previous[0].received:
                    history[upcoming.period] = (*previous, upcoming)
                upcoming = next(events, None)
            if anchor["rcept_no"] not in by_number:
                continue
            receipt = by_number[anchor["rcept_no"]][1]
            if receipt.quarter is None or (receipt.received, receipt.available) != (anchor["receipt_date"].date(), available):
                continue
            fields = cfs_calculations(receipt, history)
            existing = anchor.get("scope") == "CFS"
            previous_currency = anchor.get("currency") if existing else None
            missing = {
                name: pair for name, pair in fields.items()
                if (not existing or pd.isna(anchor.get(name)))
                and pair[0] is not None
                and any((fact.rcept_no, fact.metric) in recovery_keys for _, fact, _, _ in pair[0].inputs)
            }
            currencies = {pair[0].currency for pair in missing.values() if pair[0] is not None}
            row = {key: anchor[key] for key in ANCHOR} | {"financial_statement_scope": "CFS"}
            for name, (value, reason) in missing.items():
                if value is not None and (
                    (pd.notna(previous_currency) and previous_currency != value.currency)
                    or (pd.isna(previous_currency) and len(currencies) > 1)
                ):
                    value, reason = None, "currency_conflict"
                period.add_output(row, provenance, name, (value, reason))
            outputs[anchor["rcept_no"]] = row
    lineage = pd.DataFrame(provenance, columns=period.LINEAGE_COLUMNS)
    lineage["source_recovery_method"] = [source_methods.get((rid, ref), "") for rid, ref in zip(
        lineage.source_rcept_no, lineage.source_reference)]
    return outputs, lineage


def numeric(frame, name):
    values = pd.to_numeric(frame[name], errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def coverage_table(old, new):
    source = new[KEY].merge(old, on=KEY, validate="one_to_one")
    metrics = CORE + TTM + YOY + list(RATIOS)
    old_available = source.reindex(columns=metrics).notna()
    new_available = new[metrics].notna()
    for flags in (old_available, new_available):
        flags["any_core"] = flags[CORE].any(axis=1)
        flags["all_four_core"] = flags[CORE].all(axis=1)
        flags["all_three_ttm"] = flags[TTM].all(axis=1)
        flags["all_four_valuation"] = flags[list(RATIOS)].all(axis=1)
    groups = {"all": pd.Series("all", index=new.index), "split": new.split.fillna("unknown"),
              "year": pd.to_datetime(new.report_period_end).dt.year.astype(str),
              "industry": new.industry.fillna("unknown")}
    rows = []
    for section, labels in groups.items():
        for label, keys in labels.groupby(labels).groups.items():
            b, a = old_available.loc[keys], new_available.loc[keys]
            before_counts, after_counts = b.sum(), a.sum()
            gained, lost = (a & ~b).sum(), (b & ~a).sum()
            for name in b:
                rows.append({"section": section, "group": label, "metric": name, "firm_quarters": len(keys),
                             "before_available": before_counts[name], "after_available": after_counts[name],
                             "before_rate": before_counts[name] / len(keys), "after_rate": after_counts[name] / len(keys),
                             "gained": gained[name], "lost": lost[name]})
    return pd.DataFrame(rows)


def ratio_checks(panel):
    def invalid(name, expected):
        current = numeric(panel, name)
        return int((current.notna() & ~np.isclose(current, expected, rtol=1e-10, atol=0, equal_nan=True)).sum())
    market = numeric(panel, "market_cap_krw").where(lambda cap: cap.gt(0))
    earnings, sales = numeric(panel, "net_income_ttm"), numeric(panel, "revenue_ttm")
    equity, opening = numeric(panel, "equity"), numeric(panel, "opening_equity")
    return {
        "per_math_mismatch": invalid("per", market / earnings.where(earnings.gt(0))),
        "psr_math_mismatch": invalid("psr", market / sales.where(sales.gt(0))),
        "pbr_math_mismatch": invalid("pbr", market / equity.where(equity.gt(0))),
        "roe_math_mismatch": invalid("roe", earnings / ((equity + opening) / 2).where(equity.add(opening).ne(0))),
    }


def panel_checks(old, new, lineage, scope_ledger):
    raw = new[KEY].merge(old, on=KEY, validate="one_to_one")
    retained = raw.scope.eq("CFS")
    frozen_columns = [name for name in VALUES if name in raw]
    frozen_values = raw[frozen_columns]
    same_value = new[frozen_columns].eq(frozen_values) | (
        new[frozen_columns].apply(pd.to_numeric, errors="coerce").eq(
            frozen_values.apply(pd.to_numeric, errors="coerce")))
    cfs_lost = (retained & (frozen_values.notna() & ~same_value.fillna(False)).any(axis=1)).sum()
    lin = lineage.merge(new[["rcept_no", "scope", "available_date"]], on="rcept_no",
                        suffixes=("", "_anchor"), validate="many_to_one")
    effective = scope_ledger.set_index("rcept_no").status
    known_paths = lin.source_reference.fillna("").ne("") & lin.source_rcept_no.fillna("").ne("")
    date_valid = (pd.to_datetime(lin.source_available_date).notna()
                  & pd.to_datetime(lin.source_available_date).le(pd.to_datetime(lin.available_date_anchor)))
    finance = new[VALUES].notna().any(axis=1)
    no_scope = ~new.scope.isin(["CFS", "OFS"])
    has_exact_date = pd.to_datetime(new.max_input_available_date).le(new.available_date)
    amount_columns = [name for name in VALUES if name not in RATIOS]
    details = {
        "duplicate_quarter_keys": new.duplicated(KEY).sum(),
        "anchor_universe_missing": len(old) - len(new),
        "frozen_market_cap_or_industry_changed": sum(
            (~(new[column].eq(raw[column]).fillna(False)
               | (new[column].isna() & raw[column].isna()))).sum()
            for column in ("market_cap_krw", "industry", "split")),
        "frozen_cfs_data_loss": cfs_lost,
        "selected_ofs_without_absence_proof": (new.scope.eq("OFS")
                                                & ~new.rcept_no.map(effective).eq(scope.CONFIRMED_ABSENT)).sum(),
        "selected_cfs_without_presence_proof": (new.scope.eq("CFS")
                                                 & ~new.rcept_no.map(effective).eq(scope.CONFIRMED_PRESENT)).sum(),
        "facts_without_verified_timing": (finance & (~has_exact_date | ~new.timing_verified)).sum(),
        "amount_with_no_scope": (no_scope & finance).sum(),
        "mixed_scope_lineage": lin.financial_statement_scope.ne(lin.scope).sum(),
        "input_published_after_anchor": (~date_valid).sum(),
        "lineage_without_source": (~known_paths).sum(),
        "lineage_currency_conflict": lin.groupby(["rcept_no", "output_metric"]).source_currency.nunique().gt(1).sum(),
        "mixed_lineage_source_metrics": (
            ~((lin.scope.eq("CFS") & lin.source_metric.isin(METRICS))
              | (lin.scope.eq("OFS") & lin.source_metric.isin([*period.FLOWS, period.EQUITY])))).sum(),
        "amount_lineage_period_mismatch": ((pd.to_datetime(lin.source_start).gt(pd.to_datetime(lin.source_end)))
                                            | (pd.to_datetime(lin.source_end).gt(
                                                pd.to_datetime(lin.source_report_period_end)))
                                            | (pd.to_datetime(lin.output_end).ne(
                                                pd.to_datetime(lin.report_period_end))
                                               & ~lin.output_metric.eq("opening_equity"))).sum(),
        "amount_without_existing_or_derived_provenance": ((new[amount_columns].notna().any(axis=1))
                                                          & new.amount_origin.fillna("").eq("")).sum(),
        **ratio_checks(new),
    }
    return pd.DataFrame({"check": list(details), "count": [int(value) for value in details.values()], "expected": 0})


def align_receipts(receipts, scopes, sessions, additional_ofs=None):
    ledger = receipts.copy()
    for name in DATE_COLUMNS:
        ledger[name] = pd.to_datetime(ledger[name])
    ledger["pit_verified"] = (ledger.report_period_end.lt(ledger.receipt_date)
                              & ledger.receipt_date.lt(ledger.available_date)
                              & ledger.receipt_date.dt.strftime("%Y%m%d").eq(ledger.rcept_no.str[:8]))
    ledger["official_ofs_date_reference"] = ""
    if sessions is not None:
        ledger["pit_verified"] &= next_session(ledger.receipt_date, sessions).eq(ledger.available_date)
        if additional_ofs is not None and not additional_ofs.empty:
            declared = ledger.rcept_no.isin(additional_ofs.rcept_no) & ~ledger.pit_verified
            proof = residual_extra_ofs.confirmed_dates(ledger[declared], sessions)
            ledger.loc[proof.index, "pit_verified"] = proof.timing_verified
            ledger.loc[proof.index, "official_ofs_date_reference"] = proof.official_date_reference
    return status_rows(ledger, scopes)


def validate_recoveries(recoveries, ledger):
    if recoveries.empty:
        return
    key = ["rcept_no", "metric"]
    if recoveries.duplicated(key).any():
        raise ValueError("Duplicate receipt-account CFS recoveries")
    gate = ledger[["rcept_no", "receipt_date", "available_date", "status", "pit_verified", "report_code",
                   "report_period_end"]]
    # Select the proven fields explicitly so receipt metadata always comes from the ledger.
    columns = [*key, "amount", "unit_multiplier", "source_available_date", "source_rcept_no", "start", "end",
               "fs_div", "period_role", "evidence_location", "validation"]
    records = recoveries[columns].merge(gate, on="rcept_no", how="left", validate="many_to_one")
    for row in records.itertuples(index=False):
        try:
            amount = Decimal(str(row.amount))
            unit = Decimal(str(row.unit_multiplier))
        except InvalidOperation:
            raise ValueError(f"Invalid CFS recovery amount or unit {row.rcept_no}") from None
        source_date = pd.to_datetime(row.source_available_date)
        end, start = pd.to_datetime(row.end), pd.to_datetime(row.start)
        if (
            row.metric not in METRICS or row.fs_div != "CFS" or row.period_role != "current"
            or row.source_rcept_no != row.rcept_no or row.status != scope.CONFIRMED_PRESENT
            or pd.isna(row.pit_verified) or not row.pit_verified
            or pd.isna(source_date) or not row.receipt_date <= source_date <= row.available_date
            or end != row.report_period_end or not standard_duration(row.report_code, row.metric, start, end)
            or not amount.is_finite() or not unit.is_finite() or unit <= 0
            or pd.isna(row.evidence_location) or not row.evidence_location
            or pd.isna(row.validation) or not row.validation
        ):
            raise ValueError(f"Recovery lacks same-receipt dated CFS evidence for {row.rcept_no}/{row.metric}")


def build_final_panel(frozen_panel, receipts, snapshot_path, overlay_path, ofs_base_dir,
                      verified_recoveries, scope_ledger, *, sessions=None, ofs_inputs=None, additional_ofs=None):
    """Return final panel, coverage, quality counts and incremental/exact valuation operand lineage."""
    old = frozen_panel.sort_values(KEY).reset_index(drop=True).copy()
    for name in DATE_COLUMNS:
        old[name] = pd.to_datetime(old[name])
    ledger = align_receipts(receipts, scope_ledger, sessions, additional_ofs)
    validate_recoveries(verified_recoveries, ledger)
    scope_columns = ["rcept_no", "status", "proof", "pit_verified", "report_code", "publication_date",
                     "official_ofs_date_reference"]
    base = old.merge(ledger[scope_columns], on="rcept_no", how="left", validate="one_to_one")
    base["status"] = base.status.fillna(scope.UNCONFIRMED)
    anchor_identity = base[ANCHOR].merge(ledger[[*period.RECEIPT_COLUMNS, "ticker"]], on=["corp_code", "rcept_no"],
                                         how="left", validate="one_to_one", suffixes=("", "_ledger"))
    official_date = base.official_ofs_date_reference.fillna("").ne("") & base.status.eq(scope.CONFIRMED_ABSENT)
    timing = (base.timing_verified.fillna(False) | official_date) & base.pit_verified.fillna(False)
    for name in ("ticker", *DATE_COLUMNS):
        timing &= anchor_identity[name].eq(anchor_identity[f"{name}_ledger"])
    base.loc[~timing, "status"] = scope.UNCONFIRMED
    base.loc[~timing, "proof"] = "receipt_or_availability_unverified"
    absent = base[base.status.eq(scope.CONFIRMED_ABSENT)]
    ofs, ofs_lineage = load_ofs(ofs_base_dir, absent.reset_index(drop=True), ofs_inputs)
    ofs, ofs_lineage = incremental_ofs(absent, ledger, ofs_base_dir, ofs_inputs, additional_ofs, ofs, ofs_lineage)
    cfs_updates, cfs_lineage = incremental_cfs(base, ledger, snapshot_path, overlay_path, verified_recoveries)

    source = ofs.set_index("rcept_no") if "rcept_no" in ofs else pd.DataFrame()
    final = base[[*ANCHOR, "report_code", "industry", "split", "market_cap_krw"]].copy()
    for column in ["market_cap_state", "industry_source", "industry_taxonomy", "industry_raw", "size"]:
        if column in base:
            final[column] = base[column]
    final["fiscal_quarter"] = final.report_code.map(period.report_code).astype("Int64")
    year = final.report_period_end.dt.year
    final["fiscal_year"] = (year + (final.report_period_end.dt.month + (4 - final.fiscal_quarter) * 3 > 12)
                            .fillna(False).astype(int)).where(final.fiscal_quarter.notna()).astype("Int64")
    final["cfs_preparation_status"] = base.status
    final["scope_evidence"] = base.proof.fillna("")
    final["scope_evidence_publication_date"] = base.publication_date
    final["official_ofs_date_reference"] = base.official_ofs_date_reference.fillna("")
    final["timing_verified"] = final.timing_verified.fillna(False) | (timing & official_date)
    is_cfs = timing & base.status.eq(scope.CONFIRMED_PRESENT)
    has_ofs = source.reindex(columns=CORE + TTM).notna().any(axis=1)
    is_ofs = timing & base.status.eq(scope.CONFIRMED_ABSENT) & final.rcept_no.map(has_ofs).fillna(False)
    final["scope"] = np.select([is_cfs, is_ofs], ["CFS", "OFS"], default="")
    selected = final["scope"]
    final["financial_statement_scope"] = selected
    final["scope_selection_reason"] = np.select(
        [~timing, is_cfs, is_ofs, base.status.eq(scope.CONFIRMED_ABSENT), base.status.eq(scope.SCOPE_CHANGED)],
        ["timing_unverified", "confirmed_cfs", "confirmed_cfs_absent_verified_ofs", "confirmed_absent_missing_verified_ofs",
         "connection_scope_change_pending"], default="cfs_status_unconfirmed",
    )
    cfs_baseline = is_cfs & base.scope.eq("CFS")
    updates = pd.DataFrame.from_dict(cfs_updates, orient="index")
    inherited_cfs = pd.Series(False, index=final.index)
    for name in VALUES:
        frozen = numeric(base.reindex(columns=VALUES), name).where(cfs_baseline)
        inherited_cfs |= frozen.notna()
        new = final.rcept_no.map(updates.get(name, pd.Series(dtype=float))).where(is_cfs)
        of = final.rcept_no.map(source.get(name, pd.Series(dtype=float))).where(is_ofs)
        final[name] = frozen.fillna(pd.to_numeric(new, errors="coerce")).fillna(pd.to_numeric(of, errors="coerce"))
        for suffix in ("currency", "method", "reason"):
            original = f"{name}_{suffix}"
            if suffix == "method" and name.endswith("_ttm"):
                original = f"{name}_source"
            if suffix == "reason" and name.endswith("_ttm"):
                original = f"{name}_gap"
            inherited = (base[original] if original in base else (
                base.currency if suffix == "currency" else pd.Series(pd.NA, index=base.index))).where(cfs_baseline)
            inherited = inherited.where(frozen.notna()) if suffix != "reason" else inherited
            replacement = final.rcept_no.map(updates.get(f"{name}_{suffix}", pd.Series(dtype=str))).where(is_cfs)
            alternative = final.rcept_no.map(source.get(f"{name}_{suffix}", pd.Series(dtype=str))).where(is_ofs)
            if suffix == "method":
                inherited = inherited.fillna("frozen_step11").where(frozen.notna())
            values = inherited.combine_first(replacement).combine_first(alternative)
            if suffix == "reason":
                fallback = final.scope_selection_reason.where(final.scope.eq(""), "account_missing")
                values = values.mask(values.fillna("").eq(""), fallback).mask(final[name].notna(), "")
            final[f"{name}_{suffix}"] = values

    final["currency"] = pd.Series(pd.NA, dtype="string", index=final.index)
    currencies = final[[f"{name}_currency" for name in CORE + TTM]]
    unique_currency = currencies.nunique(axis=1)
    for name in currencies:
        fill = final.currency.isna() & unique_currency.eq(1)
        final.loc[fill, "currency"] = currencies.loc[fill, name]
    repriced = is_cfs & final.rcept_no.isin(cfs_lineage.rcept_no)
    cfs_prices = final.loc[repriced, ["rcept_no", "currency", "market_cap_krw", "timing_verified", "revenue_q", "net_income_q",
                                   "revenue_ttm", "net_income_ttm", "equity", "opening_equity"]].copy()
    cfs_prices["currency_count"] = np.where(cfs_prices.currency.notna(), 1, 0)
    ratio_reason = final.set_index("rcept_no")
    new_ratios = {}
    for row in cfs_prices.itertuples(index=False):
        rec = row._asdict()
        if ratio_reason.loc[row.rcept_no, list(RATIOS)].notna().all():
            continue
        rec = {key: (None if pd.isna(value) else value) for key, value in rec.items()}
        rec["market_cap_state"] = ratio_reason.loc[row.rcept_no].get("market_cap_state")
        rec["revenue_ttm_gap"] = ratio_reason.loc[row.rcept_no, "revenue_ttm_reason"]
        rec["net_income_ttm_gap"] = ratio_reason.loc[row.rcept_no, "net_income_ttm_reason"]
        v, reasons = prior.valuation(rec)
        new_ratios[row.rcept_no] = {**v, **{f"{n}_reason": "|".join(r) for n, r in reasons.items()}}
    for name in RATIOS:
        old_present = final[name].notna()
        vals = final.rcept_no.map({r: value[name] for r, value in new_ratios.items()})
        final[name] = final[name].fillna(pd.to_numeric(vals, errors="coerce"))
        why = final.rcept_no.map({r: value[f"{name}_reason"] for r, value in new_ratios.items()})
        final[f"{name}_reason"] = final[f"{name}_reason"].mask(~old_present & why.notna(), why).where(
            final[name].isna(), "")
        final[f"{name}_method"] = final[f"{name}_method"].mask(~old_present & final[name].notna(), "cfs_valuation")

    current_scope = final.set_index("rcept_no").scope
    ofs_lineage = ofs_lineage[ofs_lineage.rcept_no.map(current_scope).eq("OFS")].copy()
    if "source_recovery_method" not in ofs_lineage:
        ofs_lineage["source_recovery_method"] = "step15_archive_verified"
    else:
        ofs_lineage["source_recovery_method"] = ofs_lineage.source_recovery_method.fillna("step15_archive_verified")
    lineage = pd.concat([cfs_lineage, ofs_lineage], ignore_index=True)
    for col in ("available_date", "source_available_date", "source_receipt_date", "report_period_end",
                "source_report_period_end", "source_start", "source_end", "output_start", "output_end",
                "component_start", "component_end"):
        lineage[col] = pd.to_datetime(lineage[col])
    history_dates = final.rcept_no.map(lineage.groupby("rcept_no").source_available_date.max())
    hold_date = pd.to_datetime(base.max_input_available_date).where(inherited_cfs)
    final["max_input_available_date"] = pd.concat([history_dates, hold_date], axis=1).max(axis=1)
    ofs_methods = ofs_lineage.groupby("rcept_no").source_recovery_method.agg(set)
    new_ofs = final.rcept_no.isin(ofs_methods[ofs_methods.map(lambda methods: "step17_original_ofs" in methods)].index)
    old_ofs = final.rcept_no.isin(ofs_methods[ofs_methods.map(lambda methods: "step15_archive_verified" in methods)].index)
    final["amount_origin"] = np.select(
        [is_ofs & new_ofs & old_ofs, is_ofs & new_ofs, is_ofs,
         inherited_cfs & history_dates.notna(), inherited_cfs, is_cfs & history_dates.notna()],
        ["step15_archive_verified|step17_original_ofs", "step17_original_ofs", "step15_archive_verified",
         "frozen_step11|same_receipt_recovery", "frozen_step11", "same_receipt_recovery"],
        default="",
    )
    final["value_sources"] = base.value_sources.where(inherited_cfs, "").fillna("")
    final["value_sources"] = final.value_sources.where(final.value_sources.ne(""), final.amount_origin)
    final["net_income_definition"] = np.select(
        [is_cfs, is_ofs], ["parent_attributable_net_income", "separate_net_income"], default="")
    final["equity_definition"] = np.select(
        [is_cfs, is_ofs], ["parent_attributable_equity", "separate_total_equity"], default="")
    return final, coverage_table(old, final), panel_checks(old, final, lineage, ledger), lineage
