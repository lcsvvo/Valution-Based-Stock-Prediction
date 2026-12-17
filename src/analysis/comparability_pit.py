"""Reconcile saved development price features to source receipts and dated issuer evidence."""

from pathlib import Path

import duckdb
import pandas as pd

from .comparability_validation import CORE, DAILY, FINAL_PANEL, HISTORY, PIT, RECEIPTS


PRICE_CALENDAR = Path("data/processed/10_price_mapping/price_panel.parquet")
STEP09 = Path("data/processed/09_pre_eda_financial_readiness/followup")
TIMING = STEP09 / "filing_timing.parquet"
IDENTITY = STEP09 / "research_input.parquet"
RAW_FILINGS = Path("data/raw/dart/filings.parquet")
ISSUER_EVIDENCE = PIT / "issuer_evidence.parquet"
RAW_RECEIPT_FIELDS = ["corp_code", "stock_code", "rcept_no"]
FINANCIAL_VALUES = [*CORE, "quarter_pbr", "quarter_roe", "quarter_bps_krw"]


def _same(left, right):
    return left.eq(right).fillna(False) | (left.isna() & right.isna())


def _receipt_index(frame):
    indexed = frame.set_index("rcept_no")
    if not indexed.index.is_unique:
        raise ValueError("Duplicate receipt in a versioned source")
    return indexed


def receipt_availability(history, calendar):
    """Date-only receipts are first usable after both plausible receipt days."""
    rcept = history["rcept_no"].astype("string")
    number_day = pd.to_datetime(rcept.str[:8], format="%Y%m%d", errors="coerce")
    filed = pd.to_datetime(history["receipt_date"]).dt.normalize()
    valid = rcept.str.fullmatch(r"\d{14}", na=False) & number_day.notna() & filed.notna()
    day = pd.concat([filed, number_day], axis=1).max(axis=1)
    sessions = pd.DatetimeIndex(calendar).dropna().unique().sort_values().append(pd.DatetimeIndex([pd.NaT]))
    following = sessions.take(sessions[:-1].searchsorted(day, side="right"))
    return pd.Series(following, index=history.index).where(valid)


def original_links(history):
    """Validate a recorded original link without inferring one from a later correction."""
    orig = _receipt_index(history)
    key = history["original_receipt"]
    mapped = key.isin(orig.index) & key.notna()
    orig_receipt_day = key.map(orig["receipt_date"])
    orig_available = key.map(orig["available_on"])
    same_record = history["rcept_no"].eq(key).fillna(False)
    chronology = orig_receipt_day.le(history["receipt_date"]) & orig_available.le(history["available_on"])
    valid = (
        mapped & key.map(orig["receipt_version"]).eq("original").fillna(False)
        & history["corp_code"].eq(key.map(orig["corp_code"])).fillna(False)
        & history["ordering_end"].eq(key.map(orig["ordering_end"])).fillna(False)
        & history["report_code"].eq(key.map(orig["report_code"])).fillna(False) & chronology
        & history["receipt_version"].eq("original").eq(same_record)
    )
    return pd.DataFrame({"target_present": mapped, "valid_link": valid,
                         "same_receipt_day": mapped & orig_receipt_day.eq(history["receipt_date"]),
                         "future_original": mapped & (orig_receipt_day.gt(history["receipt_date"])
                                                       | orig_available.gt(history["available_on"])),
                         "original_values": valid & key.map(orig["value_verified"]).eq(True).fillna(False)},
                        index=history.index)


def register_replayed_events(con, history):
    """Compute newest public-period states from per-day maxima and receipt counts."""
    con.register("source_history", history)
    con.execute("""
        create or replace temp table replayed_events as
        with days as (
            select corp_code, available_on, max(ordering_end) as latest_day_period
            from source_history where corp_code is not null and available_on is not null group by all
        ), public_periods as (
            select *, max(latest_day_period) over (partition by corp_code order by available_on
                rows between unbounded preceding and current row) as public_period
            from days
        ), candidates as (
            select h.*, p.public_period,
                count(*) over (partition by h.corp_code, h.available_on) as alternatives,
                row_number() over (partition by h.corp_code, h.available_on order by h.rcept_no) as position
            from source_history h join public_periods p using (corp_code, available_on)
            where h.ordering_end is null or h.ordering_end = p.public_period
        ) select * exclude (alternatives, position),
            case when alternatives=1 and ordering_end is not null then rcept_no end as selected_receipt,
            alternatives>1 or ordering_end is null as blocked
        from candidates where position=1
    """)


def _metric(rows, scope, check, count, denominator=None, *, year=None, axis="reconciliation", zero=False,
            classification=None, note=None):
    value = int(count)
    rows.append({"scope": scope, "axis": axis, "year": year, "check": check, "observed": value,
                 "denominator": denominator, "expected": 0 if zero else None,
                 "passed": value == 0 if zero else None, "verification_status": classification, "note": note})


def _audit_history(root, con, history, rows):
    con.read_parquet(str(root / PRICE_CALENDAR)).create_view("calendar_price")
    calendar = con.sql("select distinct dt from calendar_price order by dt").df()["dt"]
    expected = receipt_availability(history, calendar)
    links = original_links(history)
    timing = _receipt_index(pd.read_parquet(root / TIMING, columns=[
        *RAW_RECEIPT_FIELDS, "receipt_date", "available_on", "original_receipt", "receipt_version",
        "receipt_date_disagrees", "receipt_time_kst",
    ]))
    prior = timing.reindex(history["rcept_no"]).set_axis(history.index)
    ledger = _receipt_index(pd.read_parquet(root / RECEIPTS, columns=[
        "corp_code", "ticker", "rcept_no", "receipt_date", "available_date", "report_code", "report_period_end",
    ])).reindex(history["rcept_no"]).set_axis(history.index)
    for col in ["receipt_date", "available_date", "report_period_end"]:
        ledger[col] = pd.to_datetime(ledger[col], format="mixed", errors="coerce")

    raw = pd.read_parquet(root / RAW_FILINGS, columns=[*RAW_RECEIPT_FIELDS, "rcept_dt", "is_correction"])
    raw["rcept_dt"] = pd.to_datetime(raw["rcept_dt"])
    raw = raw.drop_duplicates(RAW_RECEIPT_FIELDS).set_index(RAW_RECEIPT_FIELDS)
    raw = raw.reindex(pd.MultiIndex.from_frame(history[RAW_RECEIPT_FIELDS])).set_axis(history.index)
    timing_agrees = pd.concat([_same(history[col], prior[col]) for col in [
        "corp_code", "stock_code", "receipt_date", "available_on", "original_receipt", "receipt_version",
    ]], axis=1).all(axis=1)
    ledger_agrees = pd.concat([history[col].eq(ledger[source]).fillna(False) for col, source in [
        ("corp_code", "corp_code"), ("stock_code", "ticker"), ("receipt_date", "receipt_date"),
        ("available_on", "available_date"), ("report_code", "report_code"), ("period_end", "report_period_end"),
    ]], axis=1).all(axis=1)
    version_verified = history["version_verified"].eq(True)
    raw_present = raw["rcept_dt"].notna()
    raw_amendment = raw["is_correction"].eq(True)
    raw_class_diff = ~_same(history["receipt_version"].eq("amendment"), raw_amendment)
    checks = {
        "receipt_not_on_first_exchange_session_after_later_date": (~_same(history["available_on"], expected), len(history)),
        "saved_receipt_differs_from_step09_timing": (~timing_agrees, len(history)),
        "verified_receipt_differs_from_step10_ledger": (version_verified & ~ledger_agrees, int(version_verified.sum())),
        "verified_receipt_with_invalid_original_lineage": (version_verified & ~links["valid_link"], int(version_verified.sum())),
        "receipt_raw_present_but_date_differs": (raw_present & ~_same(history["receipt_date"], raw["rcept_dt"]), int(raw_present.sum())),
        "verified_version_disagrees_with_raw_amendment_flag": (raw_present & version_verified & raw_class_diff,
                                                               int((raw_present & version_verified).sum())),
        "value_on_unverified_receipt": (history[FINANCIAL_VALUES].notna().any(axis=1) & ~version_verified, len(history)),
        "original_usable_after_its_correction": (links["future_original"], len(history)),
    }
    for name, (flag, denominator) in checks.items():
        _metric(rows, "pit_receipt_replay", name, flag.sum(), denominator, zero=True)

    for name, flag in {
        "date_conflicts_resolved_conservatively": prior["receipt_date_disagrees"].eq(True) & expected.notna(),
        "intraday_publication_time_available": prior["receipt_time_kst"].notna(),
        "raw_source_date_and_identity_present": raw_present,
        "raw_attachment_not_marked_as_substantive_correction": (
            raw_present & history["receipt_version"].eq("attachment") & ~raw_amendment
        ),
    }.items():
        _metric(rows, "pit_receipt_replay", name, flag.sum(), len(history))

    for version, subset in history.groupby("receipt_version", sort=True):
        linked = links.loc[subset.index]
        for name, count in {
            "receipt_versions": len(subset), "original_target_present": linked["target_present"].sum(),
            "independently_valid_original_link": linked["valid_link"].sum(),
            "original_and_correction_same_receipt_date": (linked["same_receipt_day"] & subset["receipt_version"].ne("original")).sum(),
            "verified_version_and_period": subset["version_verified"].sum(),
            "verified_core_value": subset["value_verified"].sum(),
            "linked_original_verified_values": linked["original_values"].sum(),
        }.items():
            _metric(rows, "pit_receipt_replay", name, count, len(subset), axis=version)


def _audit_price_year(root, con, year, rows):
    con.read_parquet(str(root / DAILY / f"{year}.parquet")).create_view("saved_daily", replace=True)
    values_differ = " or ".join(f"d.{column} is distinct from e.{column}" for column in FINANCIAL_VALUES)
    row = con.sql(f"""
        select count(*) as security_days, count_if(d.price_signal_eligible) as eligible,
            count_if(d.price_signal_eligible and d.corp_code is null) as unresolved_eligible,
            count_if(e.blocked) as blocked_days,
            count_if(d.available_on is distinct from e.available_on or d.rcept_no is distinct from e.selected_receipt
                  or d.ambiguous_version is distinct from e.blocked) as saved_selection_mismatch,
            count_if(d.rcept_no is not null and (d.period_end is distinct from e.period_end
                     or d.scope is distinct from e.scope or {values_differ})) as financial_values_differ_from_selected_receipt,
            count_if(d.corp_code is null and (d.rcept_no is not null or d.daily_pbr is not null)) as values_without_dated_issuer,
            count_if(e.blocked and (d.rcept_no is not null or d.financial_values_verified or d.daily_pbr is not null))
                as leaked_values_on_blocked_day,
            count_if(d.available_on>d.dt or d.max_input_available_date>d.dt) as saved_financial_availability_after_trade
        from saved_daily d asof left join replayed_events e on d.corp_code=e.corp_code and d.dt>=e.available_on
    """).df().iloc[0]
    for name, value in row.items():
        _metric(rows, "pit_security_day_replay", name, value, int(row["security_days"]), year=year,
                zero=name not in ("security_days", "eligible", "unresolved_eligible", "blocked_days"))

    identity = con.sql("""
        select count_if(d.issuer_source='step09_approved') as step09_links,
            count_if(d.issuer_source='step09_approved' and
                (d.corp_code is distinct from s.dart_corp_code or d.isin is distinct from s.isin
                 or d.listing_date is distinct from s.listing_date or d.spell_id is distinct from s.spell_id
                 or d.share_class is distinct from s.share_class
                 or d.issuer_available_on is distinct from s.issuer_evidence_available_on
                 or d.issuer_available_on>d.dt)) as approved_link_source_mismatch,
            count_if(d.issuer_source in ('local','collected')) as restored_links,
            count_if(d.issuer_source in ('local','collected') and
                (r.rcept_no is null or d.issuer_available_on>d.dt)) as restored_link_source_mismatch
        from saved_daily d left join approved_source s using (dt, market, code)
        left join original_issuer_evidence r
           on d.market=r.market and d.code=r.code and d.isin=r.isin and d.listing_date=r.listing_date
            and d.spell_id=r.spell_id and d.corp_code=r.corp_code and d.issuer_receipt=r.rcept_no
            and d.issuer_available_on=r.dt and d.issuer_source=r.origin
    """).df().iloc[0]
    for name, value in identity.items():
        _metric(rows, "pit_security_identity_replay", name, value, int(row["security_days"]), year=year,
                zero=name.endswith("mismatch"))

    return con.sql("""
        select market, code as stock_code, spell_id, listing_date, issuer_link_status, safe_security_id,
               min(dt) as first_date, max(dt) as last_date, count(*) as unresolved_eligible_days
        from saved_daily where price_signal_eligible and corp_code is null group by all
    """).df().assign(year=year, issue="price_signal_without_dated_issuer")


def run_pit_reconciliation(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return shareable aggregates and a local-only list of unresolved security spells."""
    root = Path(root)
    rows = []
    exceptions = []
    fields = [*RAW_RECEIPT_FIELDS, "original_receipt", "receipt_version", "receipt_date", "available_on",
              "ordering_end", "period_end", "report_code", "scope", "version_verified", "value_verified", *FINANCIAL_VALUES]
    history = pd.read_parquet(root / HISTORY, columns=fields)
    with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as con:
        _audit_history(root, con, history, rows)
        register_replayed_events(con, history)
        con.read_parquet(str(root / IDENTITY)).create_view("approved_source")
        con.read_parquet(str(root / ISSUER_EVIDENCE)).create_view("issuer_evidence_source")
        con.execute("""create temp table original_issuer_evidence as
            select distinct market,code,isin,listing_date,spell_id,corp_code,rcept_no,dt,origin
            from issuer_evidence_source where receipt_date<dt and listing_date<=receipt_date""")
        for year in range(2014, 2024):
            exceptions.append(_audit_price_year(root, con, year, rows))

    status = pd.DataFrame(rows)
    group_checks = status.loc[status["expected"].eq(0), "passed"]
    _metric(rows, "pit_research_readiness", "development_version_selection_and_dated_identity", group_checks.sum(),
            len(group_checks), classification="verified" if group_checks.all() else "partially_verified",
            note="Price features and source evidence replayed on the archived calendar and available versions.")
    quarter = pd.read_parquet(root / FINAL_PANEL, columns=["available_date", "split", "timing_verified"])
    for year in range(2024, 2027):
        selected = quarter.loc[quarter["available_date"].dt.year.eq(year) & quarter["split"].eq("evaluation")]
        latest = selected["available_date"].max()
        _metric(rows, "pit_research_readiness", "evaluation_quarter_rows_with_verified_timing",
                selected["timing_verified"].eq(True).sum(), len(selected), year=year, classification="partially_verified",
                note=f"Selected quarterly inputs through {latest.date() if pd.notna(latest) else 'no date'}. Daily replay not performed.")
        path = root / DAILY / f"{year}.parquet"
        present = False
        if path.is_file():
            with path.open("rb") as stream:
                present = stream.read(4) == b"PAR1"
        _metric(rows, "pit_research_readiness", "evaluation_daily_integrated_partition", present, 1, year=year,
                classification="partially_verified" if present else "source_required",
                note="Materialized input inventory only. Evaluation daily selection requires a separate full replay.")
    verified_period = history["receipt_version"].eq("amendment") & history["version_verified"].eq(True)
    no_original_values = ~original_links(history)["original_values"]
    _metric(rows, "pit_research_readiness", "version_verified_amendments_without_verified_original_values",
            (verified_period & no_original_values).sum(), int(verified_period.sum()), classification="source_required",
            note="Find the original receipt's archived financial accounts or preserve the missing value.")
    _metric(rows, "pit_research_readiness", "exact_intraday_disclosure_time", 0, len(history),
            classification="unverifiable_with_current_data", note="The receipt list contains dates; elapsed time is not verified.")
    return pd.DataFrame(rows).convert_dtypes(), pd.concat(exceptions, ignore_index=True).convert_dtypes()
