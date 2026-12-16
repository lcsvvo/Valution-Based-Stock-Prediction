"""Inventory point-in-time inputs and independently check their dated keys."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


FINANCIAL = Path("data/processed/filing_and_valuation")
FINAL_PANEL = FINANCIAL / "16_final_financial_panel/integrated/issuer_quarter_final_panel.parquet"
RECEIPTS = FINANCIAL / "10_filing_financials/filing_receipts_full.parquet"
PIT = Path("data/processed/18_price_financial_pit")
HISTORY = PIT / "issuer_quarter_versions.parquet"
DAILY = PIT / "price_financial.parquet"
PUBLISHED_CHECKS = Path("outputs/18_price_financial_pit/tables/quality_checks.csv")
CORE = ["revenue_q", "operating_income_q", "net_income_q", "equity"]
SOURCE_ACCESS = "Recheck source redistribution terms and team sharing rights before sharing underlying rows."

SOURCE_NOTES = {
    "step16_quarter": "Selected issuer-quarter rows. Coverage inventory only in 2024–2026.",
    "step18_history": "Receipt versions, including corrections. Development window only.",
    "step18_daily": "Issuer and financial joins on security-trading days. Development window only.",
    "step10_receipts": "OpenDART receipt and collection inventory. Receipt dates alone do not verify values.",
}


def _source(root: Path, relative: Path, scope: str) -> dict:
    path = root / relative
    status = "absent"
    digest = None
    if path.is_file():
        with path.open("rb") as stream:
            signature = stream.read(4)
            if signature == b"PAR1":
                status = "materialized"
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            elif (signature + stream.readline(80)).strip() == b"version https://git-lfs.github.com/spec/v1":
                status = "lfs_pointer"
            else:
                status = "invalid_parquet"
    return {
        "scope": scope,
        "source_path": relative.as_posix(),
        "source_status": status,
        "source_sha256": digest,
        "source_access": SOURCE_ACCESS,
        "note": SOURCE_NOTES[scope],
    }


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    return pq.ParquetFile(path).read(columns=columns).to_pandas()


def _coverage(date_column: str, dates: pd.Series, entity: pd.Series, checks: dict) -> list[dict]:
    values = pd.DataFrame({"date": dates, "issuer": entity, **checks})
    rows = []
    for year, group in values.groupby(dates.dt.year, dropna=False):
        scope = {"axis": date_column, "year": year, "first_date": group.date.min(), "last_date": group.date.max()}
        metrics = {"rows": len(group), "issuers": group.issuer.nunique(), **group[list(checks)].sum().to_dict()}
        rows.extend({**scope, "check": name, "observed": value} for name, value in metrics.items())
    return rows


def _quality_rows(observed: dict, expected: dict) -> list[dict]:
    return [
        {"axis": "quality", "check": name, "observed": value,
         "expected": expected[name], "passed": value == expected[name]}
        for name, value in observed.items()
    ]


def _quarter_rows(path: Path) -> list[dict]:
    frame = _read(path, ["corp_code", "report_period_end", "timing_verified", "scope", "pbr", "per", "roe",
                         "split", "available_date", "receipt_date", "max_input_available_date", "rcept_no", *CORE])
    available = frame.available_date
    latest_input = frame.max_input_available_date
    has_timing = frame.timing_verified.eq(True).fillna(False)
    evaluation = frame.split.eq("evaluation")
    checks = {
        "timing_verified": has_timing,
        "scope_cfs": frame.scope.eq("CFS"),
        "scope_ofs": frame.scope.eq("OFS"),
        "pbr_available": np.isfinite(frame.pbr),
        "per_available": np.isfinite(frame.per),
        "roe_available": np.isfinite(frame.roe),
        "core_complete": frame[CORE].notna().all(axis=1),
        "evaluation_rows": evaluation,
        "development_rows": frame.split.eq("development"),
    }
    bad_dates = available.le(frame.receipt_date) | frame.report_period_end.ge(frame.receipt_date) | latest_input.gt(available)
    bad_timing = ~has_timing | available.isna() | latest_input.isna() | frame.rcept_no.isna()
    audit = {
        "duplicate_issuer_quarter": frame.duplicated(["corp_code", "report_period_end"]).sum(),
        "date_order_violation": bad_dates.sum(),
        "valuation_without_verified_timing": (frame[["per", "pbr", "roe"]].notna().any(axis=1) & bad_timing).sum(),
        "evaluation_split_mismatch": (available.ge(pd.Timestamp("2024-01-01")) != evaluation).sum(),
    }
    return [
        *_coverage("report_period_end", frame.report_period_end, frame.corp_code, checks),
        *_coverage("available_date", available, frame.corp_code, checks),
        *_quality_rows(audit, dict.fromkeys(audit, 0)),
    ]


def _history_rows(path: Path) -> list[dict]:
    frame = _read(path, ["corp_code", "rcept_no", "original_receipt", "version_verified", "value_verified",
                         "period_end", "available_on", "receipt_date", "max_input_available_date", "currency", "scope"])
    available = frame.available_on
    receipt_date = frame.receipt_date
    linked = frame.original_receipt.notna()
    first_receipt = frame.rcept_no.eq(frame.original_receipt)
    checks = {
        "version_verified": frame.version_verified.eq(True),
        "value_verified": frame.value_verified.eq(True),
        "original_receipt": linked & first_receipt,
        "different_receipt_from_original": linked & ~first_receipt,
        "original_receipt_unlinked": ~linked,
    }
    bad_source = (frame.version_verified.eq(False) | frame.period_end.ge(receipt_date)
                  | frame.max_input_available_date.gt(available) | (frame.currency.notna() & frame.currency.ne("KRW"))
                  | (frame.scope.notna() & ~frame.scope.isin(["CFS", "OFS"])) | ~linked)
    bad_dates = (available.le(receipt_date) | receipt_date.ge(pd.Timestamp("2024-01-01"))
                 | receipt_date.lt(pd.Timestamp("2014-01-01")))
    audit = {
        "duplicate_receipt": len(frame) - frame.rcept_no.nunique(),
        "invalid_timestamp_period_currency_or_scope": (bad_dates | (checks["value_verified"] & bad_source)).sum(),
    }
    return [
        *_coverage("period_end", frame.period_end, frame.corp_code, checks),
        *_coverage("available_on", available, frame.corp_code, checks),
        *_quality_rows(audit, dict.fromkeys(audit, 0)),
    ]


def _receipt_rows(path: Path) -> list[dict]:
    dates = ["report_period_end", "receipt_date", "available_date"]
    frame = _read(path, [*dates, "corp_code", "correction_tag", "fact_count"])
    for name in dates:
        frame[name] = pd.to_datetime(frame[name], errors="coerce", format="mixed")
    corrected = frame.correction_tag.fillna("").str.strip().ne("")
    has_facts = frame.fact_count.gt(0)
    checks = {
        "labelled_corrections": corrected,
        "labelled_corrections_with_facts": corrected & has_facts,
        "receipts_with_facts": has_facts,
        "receipts_with_available_date": frame.available_date.notna(),
    }
    return [row for name in dates for row in _coverage(name, frame[name], frame.corp_code, checks)]


def _daily_counts(path: Path, year: int) -> dict:
    dated = ["available_on", "latest_receipt_available_on", "max_input_available_date",
             "industry_available_date", "industry_date"]
    metrics = [*CORE, "quarter_pbr", "quarter_roe"]
    frame = _read(path, ["dt", "code", "market", "corp_code", "issuer_available_on", *dated, *metrics,
                         "receipt_date", "period_end", "rcept_no", "latest_period_order", "version_verified",
                         "ambiguous_version", "price_signal_eligible", "daily_pbr", "common_sector",
                         "industry_publication_verified"])
    dt = frame.dt
    eligible = frame.price_signal_eligible.eq(True)
    industry = eligible & frame.common_sector.notna() & frame.industry_available_date.le(dt)
    has_financial = frame[metrics].notna().any(axis=1)
    unverified = (~frame.version_verified.eq(True) | frame.receipt_date.ge(frame.available_on)
                  | frame.period_end.ge(frame.receipt_date) | frame.period_end.isna() | frame.rcept_no.isna()
                  | frame.ambiguous_version.eq(True)
                  | (frame.latest_period_order.notna() & frame.period_end.ne(frame.latest_period_order)))
    return {
        "panel_rows": len(frame),
        "duplicate_keys": frame.duplicated(["code", "dt"]).sum(),
        "bad_date_or_key": (frame.code.isna() | dt.isna() | frame.market.isna() | dt.dt.year.ne(year)).sum(),
        "future_identity": (frame.corp_code.notna() & (frame.issuer_available_on.isna() | frame.issuer_available_on.gt(dt))).sum(),
        "future_financial_or_industry": frame[dated].gt(dt, axis=0).any(axis=1).sum(),
        "fundamentals_without_version": (has_financial & unverified).sum(),
        "price_signal_eligible": eligible.sum(),
        "daily_pbr_eligible": (eligible & np.isfinite(frame.daily_pbr) & frame.daily_pbr.gt(0)).sum(),
        "quarter_roe_eligible": (eligible & np.isfinite(frame.quarter_roe)).sum(),
        "industry_snapshot_eligible": industry.sum(),
        "industry_publication_verified_eligible": (industry & frame.industry_publication_verified.eq(True)).sum(),
    }


def _published_checks(root: Path) -> dict[tuple[str, str], int]:
    path = root / PUBLISHED_CHECKS
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype=str)
    numeric = pd.to_numeric(frame["observed"], errors="coerce")
    return {
        (scope, check): int(value)
        for scope, check, value in zip(frame["scope"], frame["check"], numeric)
        if pd.notna(value) and scope in {"daily", "history"}
    }


def run_validation(root: Path) -> dict[str, pd.DataFrame]:
    """Return aggregate coverage and quality checks without fitting on 2024–2026."""
    root = Path(root)
    published = _published_checks(root)
    rows = []
    for scope, relative, collect in [
        ("step16_quarter", FINAL_PANEL, _quarter_rows),
        ("step18_history", HISTORY, _history_rows),
        ("step10_receipts", RECEIPTS, _receipt_rows),
    ]:
        source = _source(root, relative, scope)
        materialized = source["source_status"] == "materialized"
        rows.append({**source, "axis": "inventory", "check": "source_materialized", "observed": int(materialized)})
        if materialized:
            for result in collect(root / relative):
                row = {**source, **result}
                if scope == "step18_history" and result["axis"] == "quality":
                    row["published_observed"] = published.get(("history", result["check"]))
                rows.append(row)

    daily = []
    for year in range(2014, 2024):
        relative = DAILY / f"{year}.parquet"
        source = _source(root, relative, "step18_daily")
        materialized = source["source_status"] == "materialized"
        rows.append({**source, "axis": "inventory", "year": year, "check": "source_materialized",
                     "observed": int(materialized)})
        if materialized:
            observed = _daily_counts(root / relative, year)
            daily.append(observed)
            rows.extend({**source, "axis": "trading_year", "year": year, "check": name, "observed": value}
                        for name, value in observed.items())
    if len(daily) == 10:
        for (scope, name), expected in published.items():
            if scope == "daily" and name in daily[0]:
                observed = sum(item[name] for item in daily)
                rows.append({"scope": "step18_daily", "source_path": DAILY.as_posix(),
                             "source_status": "all_partitions_materialized", "axis": "published_comparison",
                             "check": name, "observed": observed, "expected": expected,
                             "published_observed": expected, "passed": observed == expected,
                             "source_access": SOURCE_ACCESS, "note": SOURCE_NOTES["step18_daily"]})
    for row in rows:
        if row.get("published_observed") is not None:
            row["matches_published"] = row["observed"] == row["published_observed"]
    frame = pd.DataFrame(rows, columns=[
        "scope", "axis", "year", "check", "observed", "expected", "passed", "published_observed",
        "matches_published", "first_date", "last_date", "source_path", "source_status", "source_sha256",
        "source_access", "note",
    ])
    for column in ("year", "observed", "expected", "published_observed"):
        frame[column] = frame[column].astype("Int64")
    return {"validation_coverage": frame}
