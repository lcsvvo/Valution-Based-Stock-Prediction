"""Audit STEP 04 operating-income receipt dates and cached version amounts."""

import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing.build_research_inputs import SPLIT_CUTOFF
from src.preprocessing.financial_preprocessing import KEY
from src.preprocessing.ttm_resolution import (
    DART_DIR,
    STEP03_SNAPSHOT,
    TABLES,
    dart_cache,
    operating_income_versions,
    quarterly_resolution,
    read_audit,
)


def next_session(receipt_dates, trading_dates):
    """Use the first KRX session strictly after the Korean receipt date."""
    sessions = pd.DatetimeIndex(pd.to_datetime(trading_dates, format="%Y-%m-%d", errors="raise"))
    if sessions.empty or sessions.hasnans or sessions.has_duplicates:
        raise ValueError("KRX trade_date must contain unique, nonempty session dates")
    sessions = sessions.sort_values()
    position = sessions.searchsorted(receipt_dates, side="right")
    covered = receipt_dates.ge(sessions[0]) & (position < len(sessions))
    next_dates = pd.Series(pd.NaT, index=receipt_dates.index, dtype="datetime64[ns]")
    next_dates.loc[covered] = sessions.take(position[covered])
    return next_dates


def filing_availability(versions, trading_dates=None):
    """Preserve original, amendment and attachment receipts without selecting a version."""
    fields = KEY + [
        "corp_code", "period_end", "rcept_no", "rcept_dt", "correction_tag",
        "report_operating_income_krw", "nine_month_operating_income_krw", "needs_nine_month",
    ]
    result = versions[fields].copy()
    number = result["rcept_no"].astype("string")
    date = pd.to_datetime(result.pop("rcept_dt"), errors="coerce")
    valid_date = date.gt(result["period_end"]) & number.str[:8].eq(date.dt.strftime("%Y%m%d")).fillna(False)
    result["receipt_date"] = date.where(valid_date)
    tag = result["correction_tag"].fillna("")
    result["filing_version"] = tag.map({
        "": "original",
        "[기재정정]": "body_amendment",
        "[첨부추가]": "attachment",
        "[첨부정정]": "attachment",
    }).fillna("other_amendment").where(number.notna(), "receipt_missing")
    result["version_amount_complete"] = result["report_operating_income_krw"].notna() & (
        ~result["needs_nine_month"] | result["nine_month_operating_income_krw"].notna()
    )
    result["available_trade_date"] = pd.NaT
    if trading_dates is not None:
        has_calendar_date = next_session(result["receipt_date"], trading_dates)
        result["available_trade_date"] = has_calendar_date.where(result["version_amount_complete"])
    result["available_trade_split"] = pd.Series(pd.NA, index=result.index, dtype="string")
    known = result["available_trade_date"].notna()
    result.loc[known, "available_trade_split"] = "development"
    result.loc[known & result["available_trade_date"].ge(SPLIT_CUTOFF), "available_trade_split"] = "holdout"
    return result.sort_values(KEY + ["receipt_date", "rcept_no"], ignore_index=True)


def availability_summary(evidence):
    rows = []
    split = evidence["fiscal_year"].lt(SPLIT_CUTOFF.year)
    for scope, frame in (
        ("all", evidence), ("development_fiscal", evidence.loc[split]), ("holdout_fiscal", evidence.loc[~split])
    ):
        receipts = frame["rcept_no"].notna()
        dated = frame["receipt_date"].notna()
        complete = dated & frame["version_amount_complete"]
        original = frame["filing_version"].eq("original")
        corrected = frame["filing_version"].eq("body_amendment")
        rows.append({
            "scope": scope,
            "target_quarters": len(frame[KEY].drop_duplicates()),
            "quarters_with_valid_receipt_date": len(frame.loc[dated, KEY].drop_duplicates()),
            "quarters_with_exact_version_amount": len(frame.loc[complete, KEY].drop_duplicates()),
            "receipt_versions": int(receipts.sum()),
            "receipt_versions_with_valid_date": int(dated.sum()),
            "originals_with_exact_amount": int((complete & original).sum()),
            "body_amendments": int(corrected.sum()),
            "body_amendments_with_exact_amount": int((complete & corrected).sum()),
            "versions_with_exact_amount_and_date": int(complete.sum()),
            "versions_linked_to_trading_date": int(frame["available_trade_date"].notna().sum()),
        })
    return pd.DataFrame(rows)


def run(step03_snapshot=STEP03_SNAPSHOT, dart_dir=DART_DIR, audit_dir=TABLES, trading_calendar=None):
    validity = pd.read_parquet(step03_snapshot)
    negative = read_audit(audit_dir / "negative_sales_validation.csv", ["ticker"])
    resolved = quarterly_resolution(validity, negative)
    registry, filings, amounts = dart_cache(dart_dir)
    versions = operating_income_versions(resolved, registry, filings, amounts)
    trading_dates = None
    if trading_calendar is not None:
        trading_dates = pd.read_csv(trading_calendar, usecols=["trade_date"], dtype="string")["trade_date"]
    evidence = filing_availability(versions, trading_dates)
    return evidence, availability_summary(evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step03-snapshot", type=Path, default=STEP03_SNAPSHOT)
    parser.add_argument("--dart-dir", type=Path, default=DART_DIR)
    parser.add_argument("--audit-dir", type=Path, default=TABLES)
    parser.add_argument("--trading-calendar", type=Path, help="KRX session dates CSV with a trade_date column")
    parser.add_argument("--summary", type=Path, default=TABLES / "filing_availability_summary.csv")
    parser.add_argument("--version-evidence", type=Path, help="Optional receipt-level audit Parquet output")
    args = parser.parse_args()
    evidence, summary = run(args.step03_snapshot, args.dart_dir, args.audit_dir, args.trading_calendar)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, lineterminator="\n")
    if args.version_evidence is not None:
        args.version_evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.to_parquet(args.version_evidence, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
