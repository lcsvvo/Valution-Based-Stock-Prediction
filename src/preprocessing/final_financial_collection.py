"""Plan or collect receipt-specific official originals without touching earlier caches."""

import argparse
import json
import re
import sqlite3
import zipfile
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
import sys

import pandas as pd

from src.preprocessing import cfs_preparation, final_missing
from src.preprocessing.filing_facts import QUARTER
from src.quality.dart_protocol import StopFetch
from src.quality.filing_archive import NO_ARCHIVE

ROOT = final_missing.ROOT
STAGE = "16_final_financial_panel"
OUTPUT = ROOT / "data/processed/filing_and_valuation" / STAGE
TABLES = ROOT / "outputs" / STAGE / "tables"
PRIVATE = ROOT / "private" / STAGE
ARCHIVE_CACHE = PRIVATE / "archives"
LEDGER = PRIVATE / "collection.sqlite3"
STEP11_PLAN = final_missing.OUTPUT / "collection_targets.parquet"
STEP14_PLAN = cfs_preparation.OUTPUT / "cfs_additional_collection_targets.parquet"
CLASSIFICATION = final_missing.OUTPUT / "final_missing_classification.parquet"
RECEIPTS = cfs_preparation.RECEIPTS
KIND = {"document.xml": "document", "fnlttXbrl.xml": "xbrl"}
ENDPOINT = {value: key for key, value in KIND.items()}
KEY = ["rcept_no", "endpoint"]
MANIFEST_COLUMNS = KEY + ["source_kind", "archive_path", "sha256"]
TERMINAL = {"archive_saved", "known_unavailable"}
RECEIPT_RE = re.compile(r"\d{14}\Z")
ACCOUNT = ["rcept_no", "metric", "state", "cause"]
RECEIPT_FIELDS = ["rcept_no", "corp_code", "report_code", "report_period_end", "receipt_date", "available_date"]
INCOMPLETE = 3

PLAN_COLUMNS = [
    *KEY, "source_kind", "corp_code", "report_code", "report_period_end", "receipt_date", "available_date",
    "previous_plans", "request_entries", "priority", "metrics", "pairs", "evidence_sought", "scope_sought",
    "status", "api_needed", "prior_response_status", "archive_path", "sha256", "new_original",
]


def _hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _valid_archive(path, kind, receipt):
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = [Path(name).name for name in archive.namelist()]
            if kind == "document":
                matched = any(re.fullmatch(rf"{receipt}(?:_\d+)?\.xml", name, re.I) for name in names)
            else:
                matched = any(name.lower().endswith(".xbrl") for name in names)
            return matched and archive.testzip() is None
    except (OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError):
        return False


def _negative(path):
    if not path.is_file():
        return ""
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeError, ValueError):
        return ""
    status = value.get("status") if isinstance(value, dict) else None
    return status if isinstance(status, str) and status in NO_ARCHIVE else ""


def _cached(roots, kind, receipt):
    negatives = set()
    corrupt = False
    for root in roots:
        stem = Path(root) / kind / receipt
        archive = stem.with_suffix(".zip")
        if archive.is_file():
            if _valid_archive(archive, kind, receipt):
                return archive.resolve(), "", corrupt
            corrupt = True
        status = _negative(stem.with_suffix(".json"))
        if status:
            negatives.add(status)
    return None, min(negatives, default=""), corrupt


def _metadata(value):
    return "" if pd.isna(value) else str(value).strip()


def _metric_map(gaps):
    part = gaps[gaps.metric.notna()]
    return part.groupby("rcept_no").metric.agg(lambda values: set(values)).to_dict()


def build_collection_plan(step11, step14, classification, receipts, roots, *, private_cache=ARCHIVE_CACHE):
    """Deduplicate official archive requests, with an audit row for every union member.

    Both official endpoints use a receipt number. The XBRL archive also requires the
    report code. Different filing versions remain separate requests even if the
    corporation, fiscal year and report type are identical.
    """
    previous = step11.assign(
        source_plan="step11", priority=2, evidence_sought="core_cfs_accounts", previously_absent=~step11.already_cached,
    )
    scope = step14.assign(
        endpoint=step14.source_kind.map(ENDPOINT), source_plan="step14", previously_absent=~step14.already_cached,
    )
    combined = pd.concat([previous, scope], ignore_index=True)
    if combined[KEY].isna().any().any() or not combined.endpoint.isin(KIND).all():
        raise ValueError("Collection plans contain missing or unrecognized request keys")
    fields = receipts[RECEIPT_FIELDS].drop_duplicates()
    if fields.rcept_no.duplicated().any():
        raise ValueError("Conflicting receipt metadata in the repaired filings inventory")
    receipt_info = fields.set_index("rcept_no").to_dict(orient="index")
    accounts11 = _metric_map(classification[classification.state.eq("needs_official_collection")])
    accounts14 = _metric_map(classification[classification.cause.eq(cfs_preparation.CAUSE)])
    private_cache = Path(private_cache).resolve()
    roots = list(dict.fromkeys([private_cache, *(Path(root).resolve() for root in roots)]))
    rows = []
    for (receipt, endpoint), group in combined.groupby(KEY, sort=True):
        kind = KIND[endpoint]
        meta = receipt_info.get(receipt, {})
        report_code = _metadata(meta.get("report_code"))
        corp = _metadata(meta.get("corp_code"))
        period = pd.to_datetime(meta.get("report_period_end"), errors="coerce")
        stages = sorted(group.source_plan.unique())
        metrics = set()
        if "step11" in stages:
            metrics.update(accounts11.get(receipt, ()))
        if "step14" in stages:
            metrics.update(accounts14.get(receipt, ()))
        periods = pd.to_datetime(group.report_period_end.dropna(), errors="raise")
        conflicting_keys = (
            any(_metadata(value) not in {"", corp} for value in group.corp_code)
            or any(_metadata(value) not in {"", report_code} for value in group.report_code)
            or (len(periods) > 0 and not periods.eq(period).all())
        )
        archive = None
        prior_response = ""
        if not isinstance(receipt, str) or not RECEIPT_RE.fullmatch(receipt):
            status = "invalid_receipt_number"
        elif not corp or pd.isna(period):
            status = "missing_receipt_metadata"
        elif conflicting_keys:
            status = "conflicting_request_metadata"
        elif kind == "xbrl" and report_code not in QUARTER:
            status = "invalid_report_code"
        else:
            archive, prior_response, _ = _cached(roots, kind, receipt)
            private_stem = private_cache / kind / receipt
            if archive is not None:
                status = "cached_archive"
            elif (private_stem.with_suffix(".zip").is_file()
                  or (private_stem.with_suffix(".json").is_file() and not _negative(private_stem.with_suffix(".json")))):
                status = "invalid_private_cache"
            elif prior_response:
                status = "known_unavailable"
            else:
                status = "pending"
        rows.append({
            "rcept_no": receipt, "endpoint": endpoint, "source_kind": kind, "corp_code": corp,
            "report_code": report_code, "report_period_end": period,
            "receipt_date": pd.to_datetime(meta.get("receipt_date"), errors="coerce"),
            "available_date": pd.to_datetime(meta.get("available_date"), errors="coerce"),
            "previous_plans": "|".join(stages), "request_entries": len(group), "priority": int(group.priority.min()),
            "metrics": "|".join(sorted(metrics)), "pairs": len(metrics),
            "evidence_sought": "|".join(sorted(set(group.evidence_sought.dropna()))),
            "scope_sought": "confirmed_cfs_present_or_absent" if "step14" in stages else "cfs_account_recovery",
            "status": status, "api_needed": status == "pending", "prior_response_status": prior_response,
            "archive_path": str(archive) if archive else "", "sha256": _hash(archive) if archive else "",
            "new_original": archive is not None and bool(group.previously_absent.any()),
        })
    return (pd.DataFrame(rows, columns=PLAN_COLUMNS)
            .sort_values(["priority", "pairs", "rcept_no", "endpoint"], ascending=[True, False, True, True])
            .reset_index(drop=True))


def summarize_plan(plan):
    rows = []
    for scope, subset in [("all", plan), *plan.groupby("endpoint", sort=True)]:
        for status, status_rows in [("all", subset), *subset.groupby("status", sort=True)]:
            rows.append({
                "scope": scope, "status": status, "receipts": status_rows.rcept_no.nunique(),
                "requests": len(status_rows), "pending_requests": int(status_rows.api_needed.sum()),
                "duplicate_entries": int(status_rows.request_entries.sum()) - len(status_rows),
            })
    return pd.DataFrame(rows)


def plan_from_saved_inputs(roots, *, private_cache=ARCHIVE_CACHE):
    return build_collection_plan(
        pd.read_parquet(STEP11_PLAN),
        pd.read_parquet(STEP14_PLAN),
        pd.read_parquet(CLASSIFICATION, columns=ACCOUNT),
        pd.read_parquet(RECEIPTS, columns=RECEIPT_FIELDS),
        roots,
        private_cache=private_cache,
    )


def _validated_destination(path, cache, kind, receipt):
    expected = (Path(cache).resolve() / kind / f"{receipt}.zip").resolve()
    if path is None or Path(path).resolve() != expected or not expected.is_relative_to(Path(cache).resolve()):
        return None
    return expected if _valid_archive(expected, kind, receipt) else None


def _create_ledger(connection):
    connection.execute(
        """CREATE TABLE IF NOT EXISTS requests (
            rcept_no TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            status TEXT NOT NULL,
            response_status TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (rcept_no, endpoint)
        )"""
    )


def new_source_manifest(ledger=LEDGER, cache=ARCHIVE_CACHE):
    """Read validated STEP 16 acquisitions. A changed or invalid ZIP cannot enter replay."""
    ledger = Path(ledger)
    if not ledger.is_file():
        return pd.DataFrame({name: pd.Series(dtype="string") for name in MANIFEST_COLUMNS})
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='requests'").fetchone():
            return pd.DataFrame(columns=MANIFEST_COLUMNS)
        entries = connection.execute(
            "SELECT rcept_no, endpoint, sha256 FROM requests WHERE status = 'archive_saved' ORDER BY rcept_no, endpoint"
        ).fetchall()
    rows = []
    for receipt, endpoint, digest in entries:
        if not RECEIPT_RE.fullmatch(receipt) or endpoint not in KIND:
            raise ValueError("Invalid receipt or endpoint in collection ledger")
        kind = KIND[endpoint]
        target = Path(cache) / kind / f"{receipt}.zip"
        official = _validated_destination(target, cache, kind, receipt)
        if official is None or _hash(official) != digest:
            raise ValueError(f"Collected archive did not pass integrity verification: {receipt} {endpoint}")
        rows.append((receipt, endpoint, kind, str(official), digest))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def collect_pending(plan, ledger, cache, client):
    """Record each request separately and resume with cached archives and negative responses."""
    # A cached private ZIP can be committed to the ledger on resume after an interruption.
    private_cache = Path(cache).resolve()
    private_hits = plan.status.eq("cached_archive") & plan.archive_path.map(
        lambda value: bool(value) and Path(value).is_relative_to(private_cache)
    )
    todo = plan[plan.api_needed | private_hits]
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    saved = unavailable = retryable = 0
    with closing(sqlite3.connect(ledger, timeout=1)) as connection:
        _create_ledger(connection)
        for row in todo.itertuples(index=False):
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                prior = connection.execute(
                    "SELECT status, sha256 FROM requests WHERE rcept_no = ? AND endpoint = ?", (row.rcept_no, row.endpoint),
                ).fetchone()
                if prior and prior[0] in TERMINAL:
                    if prior[0] == "archive_saved":
                        target = private_cache / row.source_kind / f"{row.rcept_no}.zip"
                        if not _valid_archive(target, row.source_kind, row.rcept_no) or _hash(target) != prior[1]:
                            raise ValueError(f"Collection ledger archive changed: {row.rcept_no} {row.endpoint}")
                    continue
                code = row.report_code if row.source_kind == "xbrl" else None
                archive, response = client.get(row.rcept_no, code)
                official = _validated_destination(archive, cache, row.source_kind, row.rcept_no)
                digest = _hash(official) if official else ""
                response = str(response)
                if official is not None and response == "000":
                    status = "archive_saved"
                    saved += 1
                elif response in NO_ARCHIVE:
                    status = "known_unavailable"
                    unavailable += 1
                else:
                    status = "retryable"
                    retryable += 1
                connection.execute(
                    "INSERT OR REPLACE INTO requests VALUES (?, ?, ?, ?, ?)",
                    (row.rcept_no, row.endpoint, status, response, digest),
                )
    return saved, unavailable, retryable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run explicitly approved OpenDART archive collection")
    parser.add_argument("--dry-run", action="store_true", help="Calculate request counts without writing files")
    parser.add_argument("--max-requests", type=int, default=0, help="Actual API call budget for this execution")
    parser.add_argument("--archive-root", type=Path, action="append", default=[], help="Extra read-only archive root")
    parser.add_argument("--key-file", type=Path, help="Private OpenDART key file for explicit collection")
    args = parser.parse_args(argv)
    if args.max_requests < 0:
        parser.error("--max-requests must be nonnegative")
    roots = [*args.archive_root, *final_missing.known_archive_roots()]
    if any(not path.is_dir() for path in args.archive_root):
        parser.error("every --archive-root must be a directory")
    plan = plan_from_saved_inputs(roots)
    summary = summarize_plan(plan)
    print(summary.to_string(index=False), flush=True)
    if args.dry_run:
        return 0
    final_missing.write(plan, OUTPUT / "collection_plan.parquet")
    final_missing.write(summary, TABLES / "collection_plan_summary.csv")
    if not args.execute:
        return 0

    from src.preprocessing.filing_repair_sources import RepairArchives

    client = RepairArchives(primary=ARCHIVE_CACHE, cache=ARCHIVE_CACHE, cache_only=False, key_file=args.key_file)
    client.transport.max_calls = args.max_requests or None
    try:
        saved, unavailable, retryable = collect_pending(plan, LEDGER, ARCHIVE_CACHE, client)
    except StopFetch as error:
        print(f"collection paused; actual_api_calls={client.api_calls} ({error})", flush=True)
        return INCOMPLETE
    print(f"actual_api_calls={client.api_calls} archive_saved={saved} "
          f"known_unavailable={unavailable} retryable={retryable}", flush=True)
    return INCOMPLETE if retryable else 0


if __name__ == "__main__":
    sys.exit(main())
