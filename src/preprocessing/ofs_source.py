"""Reconcile STEP 11 OFS candidate keys and read receipt-linked OFS facts for STEP 15."""

from decimal import Decimal, InvalidOperation
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
from lxml import etree

from src.preprocessing import filing_facts as facts
from src.preprocessing.cfs_preparation_evidence import archive_paths
from src.preprocessing.filing_availability import next_session

OFS_METRIC = {
    facts.REVENUE: "separate_revenue",
    facts.OPERATING: "separate_operating_income",
    facts.OF_INCOME: facts.OF_INCOME,
    facts.OF_EQUITY: facts.OF_EQUITY,
}
LEGACY_OFS_METRIC = {
    facts.REVENUE: OFS_METRIC[facts.REVENUE],
    facts.OPERATING: OFS_METRIC[facts.OPERATING],
    facts.INCOME: facts.OF_INCOME,
    facts.EQUITY: facts.OF_EQUITY,
}
CANDIDATE_KEY = ["rcept_no", "corp_code", "report_period_end", "metric"]
CANDIDATE_FLAGS = ["in_step10", "cause", "state", "ofs_present", "pair_reason"]
RECEIPT_META = ["corp_code", "ticker", "receipt_date", "available_date", "report_period_end", "report_code"]
RECEIPT_DATES = ["receipt_date", "available_date", "report_period_end"]
SOURCE_KEY = ["rcept_no", "metric", "currency", "start", "end"]
SOURCE_COLUMNS = ["rcept_no", *RECEIPT_META, "correction_tag", "fiscal_start", "fiscal_quarter", "fs_div",
                  "metric", "start", "end", "currency", "amount", "precision_unit", "duration", "period_role",
                  "source", "reference", "source_check", "archive_sha256", "account_id", "account_name", "unit",
                  "source_type", "source_reference", "recovery_method", "verification_status"]
ORIGINAL_DIRECT = {"xbrl_only", "document_only", "document_key_ambiguous", "document_resolves_xbrl_ambiguity",
                   "matched_document"}


def reconcile_candidates(classification, substitutes):
    """Compare the fixed STEP 10 structural cohort with the saved all-snapshot substitute inventory."""
    selected = classification.loc[:, [*CANDIDATE_KEY, *CANDIDATE_FLAGS]].copy()
    listed = substitutes.loc[:, CANDIDATE_KEY].copy()
    for frame in (selected, listed):
        frame["report_period_end"] = pd.to_datetime(frame.report_period_end, errors="raise")
        if frame[CANDIDATE_KEY].isna().any().any() or frame.duplicated(CANDIDATE_KEY).any():
            raise ValueError("Missing or duplicate OFS candidate key")
    selected["in_confirmed_cfs_absent"] = (
        selected.in_step10 & selected.cause.str.startswith("cfs_absent")
        & selected.state.eq("not_recoverable_official") & selected.ofs_present
    )
    detail = selected.merge(listed.assign(in_ofs_substitutes=True), on=CANDIDATE_KEY, how="outer", validate="one_to_one")
    for column in ("in_confirmed_cfs_absent", "in_ofs_substitutes"):
        detail[column] = detail[column].eq(True)
    detail = detail.loc[detail.in_confirmed_cfs_absent | detail.in_ofs_substitutes].copy()
    detail["ofs_metric"] = detail.metric.map(LEGACY_OFS_METRIC)
    if detail.ofs_metric.isna().any():
        raise ValueError("Unknown account in OFS candidate inventory")
    detail["membership"] = "both"
    detail.loc[~detail.in_ofs_substitutes, "membership"] = "confirmed_only"
    detail.loc[~detail.in_confirmed_cfs_absent, "membership"] = "substitutes_only"
    detail["difference_reason"] = detail.cause.where(detail.membership.ne("both"), "").fillna("classification_not_found")
    detail.loc[detail.in_step10.eq(False) & detail.membership.ne("both"), "difference_reason"] = "outside_step10"
    summary_rows = []
    for membership in ("both", "confirmed_only", "substitutes_only"):
        group = detail.loc[detail.membership.eq(membership)]
        summary_rows.append({"group": "membership", "membership": membership, "cause": "", "pair_reason": "",
                             "receipts": group.rcept_no.nunique(), "pairs": len(group)})
    for (membership, cause, reason), group in detail.loc[detail.membership.ne("both")].groupby(
        ["membership", "difference_reason", "pair_reason"], dropna=False,
    ):
        summary_rows.append({"group": "difference_reason", "membership": membership, "cause": cause,
                             "pair_reason": reason, "receipts": group.rcept_no.nunique(), "pairs": len(group)})
    return detail.sort_values(CANDIDATE_KEY).reset_index(drop=True), pd.DataFrame(summary_rows)


def read_candidate_reconciliation(directory):
    directory = Path(directory)
    classification = pd.read_parquet(directory / "final_missing_classification.parquet",
                                     columns=[*CANDIDATE_KEY, *CANDIDATE_FLAGS])
    substitutes = pd.read_parquet(directory / "ofs_substitutes.parquet", columns=CANDIDATE_KEY)
    return reconcile_candidates(classification, substitutes)


def _decimal(text):
    try:
        value = Decimal(str(text))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _dates(frame, columns):
    return frame.assign(**{column: pd.to_datetime(frame[column], errors="coerce").dt.normalize() for column in columns})


def _known_receipts(receipts, sessions):
    receipts = _dates(receipts, RECEIPT_DATES)
    number_matches = receipts.rcept_no.str.fullmatch(r"\d{14}").fillna(False) & receipts.rcept_no.str[:8].eq(
        receipts.receipt_date.dt.strftime("%Y%m%d"))
    receipts["timing_verified"] = (number_matches & receipts.report_period_end.lt(receipts.receipt_date)
                                   & next_session(receipts.receipt_date, sessions).eq(receipts.available_date))
    return receipts


def _unit_currency(unit):
    if pd.isna(unit) or not str(unit).strip():
        return None
    recognized = facts.statement_unit(f"(단위: {unit})")
    return recognized[0] if recognized else ""


def qualify_sources(source, receipts, sessions):
    """Hold observations unless the own-report scope, period, amount and PIT lineage are verifiable."""
    source = _dates(source, [*RECEIPT_DATES, "fiscal_start", "start", "end"])
    receipts = _known_receipts(receipts, sessions)
    data = source.merge(receipts[["rcept_no", *RECEIPT_META, "timing_verified"]], on="rcept_no",
                        how="left", suffixes=("", "_receipt"), validate="many_to_one")
    same_receipt = pd.Series(True, index=data.index)
    for column in RECEIPT_META:
        same_receipt &= data[column].eq(data[f"{column}_receipt"]).fillna(False)
    data["source_metric"] = data.metric
    data["metric"] = data.metric.map(OFS_METRIC)
    scope_ok = data.fs_div.eq("OFS") & data.metric.notna()
    same_period = data.period_role.eq("current") & data.end.eq(data.report_period_end)
    prior_period = data.period_role.eq("comparative") & data.end.lt(data.report_period_end)
    durations = data.start.notna() & data.start.le(data.end) & data.duration.ne("instant")
    instant = data.start.isna() & data.duration.eq("instant")
    quarter = data.report_code.map(facts.QUARTER)
    period_ok = ((same_period | prior_period) & quarter.eq(data.fiscal_quarter)
                 & instant.where(data.metric.eq(facts.OF_EQUITY), durations))

    source_ref = data.source_reference.replace("", None).fillna(data.reference)
    source_type = data.source_type.replace("", None).fillna(data.source)
    method = data.recovery_method.fillna("")
    baseline_original = method.eq("") & data.source_check.isin(ORIGINAL_DIRECT)
    repair_original = data.verification_status.eq("verified_original_currency") & ~method.isin(
        ["", "accounting_identity", "major_accounts_api", "financial_statement_api", "alternative_official_source"])
    source_ok = source_ref.fillna("").ne("") & source_type.isin(["xbrl", "document"]) & (
        baseline_original | repair_original)
    # A recognized scope in the snapshot keeps supplementary exchange-rate presentations out of OFS.
    source_ok &= ~source_ref.str.contains(r"(?<![A-Za-z])ConsolidatedMember\b", na=False)
    document_receipt = source_ref.str.extract(r"(?:^|/)(\d{14})(?:_\d+)?\.xml:", expand=False)
    source_ok &= ~source_type.eq("document") | document_receipt.eq(data.rcept_no).fillna(False)
    unit_currency = data.unit.map(_unit_currency)
    amount = data.amount.map(_decimal)
    precision = data.precision_unit.map(_decimal)
    currency_ok = data.currency.str.fullmatch(r"[A-Z]{3}").fillna(False) & (
        unit_currency.isna() | unit_currency.eq(data.currency))
    amount_ok = amount.notna() & precision.map(lambda value: value is not None and value > 0)
    printed_label = data.account_name.replace("", None).fillna(
        source_ref.str.extract(r"\.xml:[^:]+:\d+:(.+)$", expand=False))
    loss_only = printed_label.str.contains("손실", regex=False, na=False) & ~printed_label.str.contains(
        "이익", regex=False, na=False)
    sign_ok = ~(source_type.eq("document") & loss_only & amount.map(lambda value: value is not None and value > 0))

    data["source_quality_reason"] = "accepted"
    for reason, test in (
        ("wrong_scope_or_account", scope_ok),
        ("receipt_metadata_mismatch", same_receipt),
        ("receipt_or_availability_unverified", data.timing_verified.eq(True)),
        ("report_period_or_duration_unverified", period_ok),
        ("missing_direct_original_evidence", source_ok),
        ("currency_or_unit_unverified", currency_ok),
        ("amount_or_precision_unverified", amount_ok),
        ("reported_loss_sign_unverified", sign_ok),
    ):
        data.loc[data.source_quality_reason.eq("accepted") & ~test.fillna(False), "source_quality_reason"] = reason
    good = data.source_quality_reason.eq("accepted")
    unique = data.loc[good, SOURCE_KEY].assign(_amount=amount.loc[good]).groupby(
        SOURCE_KEY, dropna=False)["_amount"].transform("nunique")
    data.loc[unique.index[unique.gt(1)], "source_quality_reason"] = "conflicting_source_amounts"

    kept = data.loc[data.source_quality_reason.eq("accepted")].copy()
    kept["source_reference"] = source_ref.loc[kept.index]
    kept["source_type"] = source_type.loc[kept.index]
    kept["amount"] = amount.loc[kept.index].map(str)
    kept["precision_unit"] = precision.loc[kept.index].map(str)
    kept["original_match"] = "snapshot_direct_original_extraction"
    kept.loc[baseline_original & kept.source_check.eq("matched_document"), "original_match"] = (
        "snapshot_xbrl_document_agreement")
    kept.loc[repair_original, "original_match"] = "snapshot_verified_repair_original"
    kept["original_source_replayed_in_step15"] = False
    kept["extraction_method"] = method.loc[kept.index].where(method.ne(""), "direct_" + kept.source_type)
    kept["reported_unit"] = kept.unit
    kept["unit"] = kept.currency
    kept["unit_multiplier"] = 1
    kept["financial_statement_scope"] = "OFS"
    component = kept.source_reference.str.extract(r"\.xbrl:([^:]+):", expand=False)
    kept["account_name"] = printed_label.loc[kept.index].fillna(component)
    annual_year = kept.report_period_end.dt.year + (
        kept.report_period_end.dt.month + 3 * (4 - kept.fiscal_quarter) > 12)
    kept["fiscal_year"] = annual_year.astype("Int64")
    kept["_precision"] = precision.loc[kept.index]
    kept["_evidence_priority"] = kept.original_match.map({
        "snapshot_xbrl_document_agreement": 0, "snapshot_verified_repair_original": 1,
        "snapshot_direct_original_extraction": 2,
    })
    kept = kept.sort_values(["_evidence_priority", "_precision", "source_reference"])
    duplicate_indices = kept.index[kept.duplicated(SOURCE_KEY)]
    kept = kept.drop(index=duplicate_indices)
    data.loc[duplicate_indices, "source_quality_reason"] = "duplicate_same_amount_dropped"

    quality = data[["rcept_no", "corp_code", "ticker", "report_period_end", "metric", "period_role", "start", "end",
                    "currency", "source_quality_reason"]].copy()
    private = [column for column in kept if column.endswith("_receipt") or column.startswith("_")]
    kept = kept.drop(columns=[*private, "source_quality_reason"])
    return kept.sort_values(SOURCE_KEY).reset_index(drop=True), quality.reset_index(drop=True)


def read_sources(snapshot, issuers, *, sessions):
    """Read only OFS source accounts, restricting the parquet scan to requested issuers when supplied."""
    snapshot = Path(snapshot)
    issuer_filters = [("corp_code", "in", sorted(issuers))] if issuers is not None else []
    receipts = pd.read_parquet(snapshot / "repaired_filing_receipts.parquet",
                               columns=["rcept_no", *RECEIPT_META], filters=issuer_filters or None)
    originals = pd.read_parquet(snapshot / "repaired_filing_facts.parquet", columns=SOURCE_COLUMNS,
                                filters=[*issuer_filters, ("fs_div", "=", "OFS"),
                                         ("metric", "in", list(OFS_METRIC))])
    return qualify_sources(originals, receipts, sessions)


def replay_original_sample(raw, roots, *, maximum_receipts=8):
    """Reopen a bounded deterministic sample of directly cited XML/XBRL archives for numeric audit."""
    cache = {}
    current = raw.loc[raw.period_role.eq("current")].sort_values(SOURCE_KEY)
    receipts = current.rcept_no.drop_duplicates()
    chosen = set(receipts.iloc[::max(1, len(receipts) // maximum_receipts)].head(maximum_receipts))
    outcomes = []
    for row in current.loc[current.rcept_no.isin(chosen)].itertuples(index=False):
        key = (row.rcept_no, row.source_type)
        if key not in cache:
            path = archive_paths(row.rcept_no, roots)[row.source_type]
            parsed, failure = [], ""
            if path is None:
                failure = "archive_not_cached"
            else:
                report_end = row.report_period_end.date()
                try:
                    parsed = (facts.xbrl_facts(path, row.corp_code, report_end) if row.source_type == "xbrl"
                              else facts.document_facts(path, row.rcept_no, report_end))
                except (BadZipFile, OSError, ValueError, etree.LxmlError):
                    failure = "archive_replay_failed"
            cache[key] = parsed, failure
        parsed, failure = cache[key]
        start = row.start.date() if pd.notna(row.start) else None
        context = ("OFS", row.source_metric, start, row.end.date(), row.currency)
        comparable = [fact for fact in parsed if fact.key == context]
        cited = [fact for fact in comparable if fact.reference == row.source_reference]
        if failure:
            status = failure
        elif not comparable:
            status = "exact_context_not_reparsed"
        elif {fact.amount for fact in cited or comparable} != {Decimal(row.amount)}:
            status = "source_value_differs"
        else:
            status = "exact_reference_and_value" if cited else "exact_context_and_value"
        outcomes.append({"rcept_no": row.rcept_no, "corp_code": row.corp_code, "metric": row.metric, "start": row.start,
                         "end": row.end, "currency": row.currency, "source_reference": row.source_reference,
                         "status": status})
    columns = ["rcept_no", "corp_code", "metric", "start", "end", "currency", "source_reference", "status"]
    return pd.DataFrame(outcomes, columns=columns)
