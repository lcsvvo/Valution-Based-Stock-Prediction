"""Translate the existing gap audit into exact, prioritized OpenDART requests."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


PIT = Path("data/processed/26_valuation_research_preprocessing")
AUDIT = Path("private/financial_gap_audit/additional_collection_candidates.csv")
SOURCE_AVAILABILITY = AUDIT.with_name("source_availability.csv")
FILINGS = Path("data/processed/financial_disclosure_dates.parquet")
IDENTITY = ["corp_code", "receipt", "period_end", "scope"]
REQUEST = ["corp_code", "bsns_year", "reprt_code", "scope"]
QUARTER = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
CHANGE_OR_TTM = (
    "ttm|yield|_yoy|roe_verified_ratio|^roa$|asset_turnover|prior_year_verified_assets"
)


def verified_history(directory, filings):
    fields = ["corp_code", "rcept_no", "scope", "period_end", "receipt_date",
              "available_on", "report_code", "fiscal_quarter", "version_verified"]
    files = sorted(directory.glob("*/*/financial_history_pit.parquet"))
    if not files:
        raise FileNotFoundError("STEP 26 financial_history_pit.parquet files are required")
    frames = []
    for path in files:
        columns = fields + (["fiscal_year"] if "fiscal_year" in pq.ParquetFile(path).schema.names else [])
        frames.append(pd.read_parquet(path, columns=columns).reindex(columns=[*fields, "fiscal_year"]))
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.rename(columns={"rcept_no": "receipt", "report_code": "reprt_code"})
    for col in ("period_end", "receipt_date", "available_on"):
        rows[col] = pd.to_datetime(rows[col])
    rows = rows.loc[
        rows.version_verified.fillna(False)
        & rows.corp_code.str.fullmatch(r"[0-9]{8}", na=False)
        & rows.receipt.str.fullmatch(r"[0-9]{14}", na=False)
        & rows.scope.isin(["CFS", "OFS"])
        & rows.period_end.dt.is_month_end
        & rows.period_end.lt(rows.receipt_date)
        & rows.receipt_date.lt(rows.available_on)
        & rows.reprt_code.map(QUARTER).eq(rows.fiscal_quarter)
    ].drop(columns="version_verified").drop_duplicates()
    receipt_day = pd.to_datetime(rows.receipt.str[:8], format="%Y%m%d", errors="coerce")
    rows = rows.loc[receipt_day.le(rows.receipt_date)].copy()
    keys = ["corp_code", "receipt", "reprt_code", "period_end"]
    ledger = pd.read_parquet(filings, columns=["corp_code", "rcept_no", "reprt_code",
        "period_year", "period_month", "bsns_year", "fye_assumed"])
    ledger = ledger.rename(columns={"rcept_no": "receipt", "period_year": "year",
                                    "period_month": "month", "bsns_year": "ledger_year"})
    ledger["period_end"] = pd.to_datetime(
        ledger[["year", "month"]].assign(day=1), errors="coerce") + pd.offsets.MonthEnd(0)
    ledger = ledger.loc[ledger.fye_assumed.eq(False), [*keys, "ledger_year"]].drop_duplicates()
    ledger = ledger.loc[~ledger.duplicated(keys, keep=False)]
    rows = rows.merge(ledger, on=keys, how="left", validate="many_to_one")
    recorded = pd.to_numeric(rows.fiscal_year, errors="coerce").astype("Int64")
    official = pd.to_numeric(rows.ledger_year, errors="coerce").astype("Int64")
    clash = recorded.notna() & official.notna() & recorded.ne(official)
    # Older STEP 19 delivery has no recorded year. The calendar fallback
    # applies only when the report type and closing month agree.
    calendar = rows.period_end.dt.month.eq(rows.fiscal_quarter * 3)
    rows["bsns_year"] = official.fillna(recorded).fillna(
        rows.period_end.dt.year.where(calendar)).where(~clash).astype("Int64")
    rows["fiscal_year_source"] = "december_calendar"
    rows.loc[recorded.notna(), "fiscal_year_source"] = "step26_fiscal_year"
    rows.loc[official.notna(), "fiscal_year_source"] = "disclosure_ledger"
    rows.loc[clash, "fiscal_year_source"] = "conflicting_fiscal_year"
    return rows.loc[~rows.duplicated(IDENTITY, keep=False)].drop(columns=["fiscal_year", "ledger_year"])


def dependency_receipts(anchors, history):
    """Use prior receipts known by the anchor filing, in its fiscal calendar."""
    anchors = anchors.loc[anchors.needs_history].reset_index(drop=True)
    anchor_keys = anchors[["corp_code", "scope", "period_end", "fiscal_quarter", "available_on",
                           "priority", "missing_month_rows"]]
    known = history.sort_values("available_on")
    # Same-day version collisions are ineligible for the dependent period.
    same_day = ["corp_code", "scope", "period_end", "fiscal_quarter", "available_on"]
    known = known.assign(ambiguous=known.duplicated(same_day, keep=False))
    pieces = []
    for lag in range(1, 9):
        previous = anchor_keys.copy()
        previous["period_end"] = previous.period_end - pd.offsets.MonthEnd(lag * 3)
        previous["fiscal_quarter"] = (previous.fiscal_quarter - lag - 1).mod(4) + 1
        bound = previous.pop("available_on")
        # Group by period and scope so merge_asof never steps over an absent fiscal quarter.
        previous["anchor_available"] = bound
        matched = pd.merge_asof(
            previous.sort_values("anchor_available"), known,
            left_on="anchor_available", right_on="available_on",
            by=["corp_code", "scope", "period_end", "fiscal_quarter"],
        )
        pieces.append(matched.loc[matched.receipt.notna() & matched.ambiguous.eq(False)]
                      .drop(columns=["anchor_available", "ambiguous"]))
    return pd.concat(pieces, ignore_index=True).assign(target_kind="dependency")


def mark_known_older_versions(targets, history):
    """Use earlier exact receipts directly when a later filing is already known."""
    period_key = [*REQUEST, "period_end"]
    newest = (history.dropna(subset=period_key).groupby(period_key).receipt_date.max()
              .rename("latest_known_receipt_date").reset_index())
    result = targets.merge(newest, on=period_key, how="left", validate="many_to_one")
    older = result.state.eq("queue") & result.receipt_date.lt(result.latest_known_receipt_date)
    result.loc[older, "state"] = "known_older_version"
    return result


def local_recovery_queue(source_availability, history, evaluation_dependencies):
    """Reuse originals already found by the audit even when no API key is needed."""
    fields = [*IDENTITY, "phase", "source_status", "missing_month_rows"]
    batches = []
    stream = pd.read_csv(source_availability, usecols=fields, dtype={"corp_code": str, "receipt": str},
                         parse_dates=["period_end"], chunksize=100_000)
    for part in stream:
        part = part.loc[part.source_status.isin(["local_document", "shared_document"])].copy()
        part["priority"] = 1 - part.phase.eq("evaluation").astype(int)
        batches.append(part.groupby(IDENTITY, as_index=False).agg(
            priority=("priority", "min"), missing_month_rows=("missing_month_rows", "sum")))
    found = pd.concat(batches, ignore_index=True).groupby(IDENTITY, as_index=False).agg(
        priority=("priority", "min"), missing_month_rows=("missing_month_rows", "sum"))
    result = found.merge(history, on=IDENTITY, how="inner", validate="one_to_one")
    result = result.merge(evaluation_dependencies.assign(evaluation_dependency=True), on=IDENTITY,
                          how="left", validate="one_to_one")
    result.loc[result.evaluation_dependency.eq(True), "priority"] = 0
    return result.assign(state="local_archive", api_result="local_archive")


def build_plan(audit, directory, filings, output, source_availability=None):
    history = verified_history(directory, filings)
    candidates = pd.read_csv(audit, dtype={"corp_code": str, "receipt": str},
                             parse_dates=["period_end"])
    candidates["priority"] = 1 - candidates.phase.eq("evaluation").astype(int)
    candidates["needs_history"] = candidates.metric.str.contains(CHANGE_OR_TTM, regex=True)
    anchors = candidates.groupby(IDENTITY, as_index=False).agg(
        priority=("priority", "min"), needs_history=("needs_history", "max"),
        missing_month_rows=("missing_month_rows", "sum"),
    ).merge(history, on=IDENTITY, how="left", validate="one_to_one")
    anchors["target_kind"] = "anchor"
    targets = pd.concat([anchors, dependency_receipts(anchors.loc[anchors.reprt_code.notna()], history)],
                        ignore_index=True)
    targets["state"] = "queue"
    targets.loc[targets.bsns_year.lt(2015).fillna(False), "state"] = "api_unsupported_year"
    targets.loc[targets.reprt_code.notna() & targets.bsns_year.isna(), "state"] = "fiscal_year_unconfirmed"
    targets.loc[targets.reprt_code.isna(), "state"] = "verified_receipt_metadata_unmatched"
    targets = mark_known_older_versions(targets, history)
    identity = [*IDENTITY, "bsns_year", "reprt_code", "available_on", "receipt_date", "state"]
    targets = targets.sort_values(["priority", "target_kind", "missing_month_rows"],
                                  ascending=[True, True, False]).drop_duplicates(identity)
    queued = targets.loc[targets.state.eq("queue")].groupby(REQUEST, as_index=False).agg(
        priority=("priority", "min"), missing_month_rows=("missing_month_rows", "max"),
        expected_receipts=("receipt", lambda values: "|".join(sorted(set(values)))),
    )
    queued = queued.sort_values(["priority", "missing_month_rows", *REQUEST],
                                ascending=[True, False, True, False, True, True])
    output.mkdir(parents=True, exist_ok=True)
    artifacts = [("receipt_targets.parquet", targets), ("request_queue.parquet", queued)]
    if source_availability is not None and source_availability.is_file():
        dependencies = targets.loc[targets.priority.eq(0) & targets.target_kind.eq("dependency"), IDENTITY]
        local = local_recovery_queue(source_availability, history, dependencies.drop_duplicates())
        artifacts.append(("local_recovery_queue.parquet", local))
        print(f"Exact local archive receipt/scope targets: {len(local):,}")
    for name, data in artifacts:
        path = output / name
        staging = path.with_suffix(".tmp")
        data.to_parquet(staging, index=False)
        staging.replace(path)
    print(targets.groupby(["priority", "state", "target_kind"]).size().to_string())
    print(f"Unique DART requests before local full-statement cache check: {len(queued):,}")
    return queued
