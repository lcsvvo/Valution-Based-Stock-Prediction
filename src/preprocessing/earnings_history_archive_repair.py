"""Reconcile STEP 38 residual document gaps with verified prior request results."""

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd

from src.preprocessing import earnings_history_historical as historical
from src.preprocessing.earnings_history_interval_recovery import interval_versions
from src.quality.filing_archive import FilingArchives, atomic_bytes


def prior_document_statuses(manifest):
    fields = ["kind", "endpoint", "state", "request_id"]
    frame = pd.read_csv(manifest, usecols=fields, dtype=str)
    valid = (frame.kind.eq("api_request") & frame.endpoint.eq("document.xml")
             & frame.request_id.str.fullmatch(r"\d{14}", na=False) & frame.state.isin(["000", "013", "014"]))
    groups = frame.loc[valid].groupby("request_id").state.agg(set)
    return {receipt: ("success" if states == {"000"} else "conflict" if "000" in states else "terminal")
            for receipt, states in groups.items()}


def _pointer(path):
    if not path.is_file() or path.stat().st_size > 300:
        return None
    match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\r?\noid sha256:([a-f0-9]{64})\r?\nsize (\d+)\r?\n?", path.read_bytes())
    return (match[1].decode(), int(match[2])) if match else None


def local_documents(root, receipts):
    """Scan existing ZIPs and materialized LFS objects without fetching or changing raw assets."""
    gitdir = Path(subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], cwd=root, text=True).strip())
    archives, pointer_keys, verified_lfs, terminal = {}, set(), set(), set()
    for folder in (root / "data", root / "private"):
        for path in folder.rglob("*"):
            if path.suffix not in {".zip", ".json"} or path.stem not in receipts:
                continue
            receipt = path.stem
            if path.suffix == ".json":
                if path.parent.name == "document" and path.stat().st_size < 2048:
                    try:
                        result = json.loads(path.read_bytes())
                    except ValueError:
                        continue
                    if isinstance(result, dict) and result.get("status") in {"013", "014"}:
                        terminal.add(receipt)
                continue
            # XBRL archives contain statement instances, not original documents.
            if any("xbrl" in part.lower() for part in path.relative_to(root).parts[:-1]):
                continue
            if receipt in archives:
                continue
            if pointer := _pointer(path):
                pointer_keys.add(receipt)
                oid, size = pointer
                body = gitdir / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
                if not body.is_file() or body.stat().st_size != size:
                    continue
                with body.open("rb") as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != oid:
                        continue
                if is_zipfile(body):
                    archives[receipt] = body
                    verified_lfs.add(receipt)
            elif is_zipfile(path):
                archives[receipt] = path
    return archives, pointer_keys, verified_lfs, terminal


def interval_receipts(targets, listed):
    """Add other quarters from the same fiscal year, including later cumulative filings."""
    periods = historical._filing_periods(listed)
    result = {r["rcept_no"]: r for r in historical.candidate_receipts(targets, listed)}
    kinds = {1: "quarter", 2: "half", 3: "quarter", 4: "annual"}
    for need in targets.itertuples(index=False):
        for lag in (0, 12, 24):
            for quarter in kinds:
                end = historical.month_offset(need.period_end, lag + 3 * (quarter - int(need.fiscal_quarter)))
                for receipt in periods[need.corp_code, end]:
                    if receipt["available_on"] <= need.last_needed_on and receipt["kind"] in (None, kinds[quarter]):
                        result.setdefault(receipt["rcept_no"], receipt | {"report_code": historical.REPORT_CODES[quarter]})
    return list(result.values())


def run(root, first_cache, cache, calendar, manifest, budget, workers, inventory_only, plan=None, priority_limit=None,
        follows=False):
    targets = pd.read_parquet(first_cache / "target_gaps.parquet")
    prior = pd.read_parquet(first_cache / "historical_versions.parquet")
    targets = historical.unexplained_gaps(targets, prior)
    if plan is not None:
        additional = pd.read_parquet(plan)
        if follows:
            targets = additional.loc[additional.nearest_missing_quarters.eq(1)]
        else:
            fields = historical.TARGET_COLUMNS[:4]
            targets = pd.concat([targets, additional], ignore_index=True).drop_duplicates(fields)
    days = historical.sessions(calendar)
    corps = set(targets.corp_code)
    list_files = tuple((root / "data/raw/dart_disclosure/list").glob("*_ALL.json"))
    cutoff = targets.last_needed_on.max()
    latest = (cutoff.year, cutoff.month) if follows else historical.LATEST_REPORT
    listed = historical.cached_disclosures(list_files, days, corps, last_signal=cutoff, latest_report=latest)
    historical.previous_collection(manifest, days, corps, listed)
    checkpoint = (first_cache / "progress.sqlite3").resolve().as_uri()
    with closing(sqlite3.connect(checkpoint + "?mode=ro", uri=True)) as db:
        historical.checkpoint_disclosures(db, listed, days, corps)
    candidates = interval_receipts(targets, listed) if follows else historical.candidate_receipts(targets, listed)
    statuses = prior_document_statuses(manifest)
    archives, pointers, lfs, negative = local_documents(root, {row["rcept_no"] for row in candidates})
    handoff = historical.handoff_receipts(root)
    rows = pd.DataFrame(candidates)
    rows["prior_status"] = rows.rcept_no.map(statuses).fillna("unknown")
    rows["body_found"] = rows.rcept_no.isin(archives)
    rows["prior_terminal_local"] = rows.rcept_no.isin(negative)
    rows["lfs_pointer_found"] = rows.rcept_no.isin(pointers)
    rows["lfs_body_verified"] = rows.rcept_no.isin(lfs)
    rows["handoff_body_found"] = rows.rcept_no.isin(handoff & set(archives))
    rows["eligible_for_retry"] = (rows.prior_status.eq("success") & ~rows.body_found & ~rows.prior_terminal_local)
    cache.mkdir(parents=True, exist_ok=True)
    historical.atomic_parquet(cache / "archive_ledger.parquet", rows)
    audit = Counter(target_scope_gaps=len(targets), candidate_receipts=len(rows), archive_body_found=len(archives),
                    lfs_pointer_found=len(pointers), verified_lfs_bodies=len(lfs), handoff_bodies=int(rows.handoff_body_found.sum()),
                    eligible_for_retry=int(rows.eligible_for_retry.sum()))
    if follows:
        audit["follow_up_additional_receipts"] = len(candidates) - len(historical.candidate_receipts(targets, listed))
    for (status, present), count in rows.groupby(["prior_status", "body_found"]).size().items():
        audit[f"prior_{status}_{'body_found' if present else 'body_missing'}"] = int(count)
    print(json.dumps(audit, sort_keys=True), flush=True)
    if inventory_only:
        return

    selected_keys = set(rows.loc[rows.eligible_for_retry, "rcept_no"])
    if priority_limit is not None:
        periods = historical._filing_periods(listed)
        prioritized = []
        for target in targets.itertuples(index=False):
            relevant = list(historical.matching_receipts(target, periods))
            if any(order[:2] == (0, False) and row["rcept_no"] in selected_keys for order, row in relevant):
                prioritized.append(target)
                if len(prioritized) >= priority_limit:
                    break
        targets = pd.DataFrame(prioritized, columns=targets.columns)
        candidates = historical.candidate_receipts(targets, listed)
        audit["prioritized_scope_gaps_replayed"] = len(targets)
    local = [row for row in candidates if row["rcept_no"] in archives]
    statuses_by_receipt = {}
    observations, replay = historical.replay_documents(local, archives, statuses_by_receipt, workers)
    audit.update(replay)
    amendment_days = historical.amendment_dates(listed)
    existing, _ = historical.quarter_versions(observations, amendments=amendment_days)
    existing = historical.only_target_versions(existing, targets)
    historical.atomic_parquet(cache / "archive_local_versions.parquet", existing)
    remaining = historical.unexplained_gaps(targets, pd.concat([prior, existing], ignore_index=True))
    requested = [row for row in historical.candidate_receipts(remaining, listed) if row["rcept_no"] in selected_keys]
    audit["retry_receipts_after_local_replay"] = len(requested)
    print(f"After local replay: {len(remaining):,} scope gaps, {len(requested):,} prior successes eligible for retry", flush=True)
    client = FilingArchives(cache / "archives")
    client.max_calls = budget
    if budget:
        client.key = historical.signed_key(root / ".env")

    def publish(fresh):
        recovered, _ = historical.quarter_versions([*observations, *fresh], amendments=amendment_days)
        recovered = historical.only_target_versions(recovered, targets)
        historical.atomic_parquet(cache / "archive_versions_partial.parquet", recovered)

    fresh, live = historical.collect_documents(requested, client, set(), statuses_by_receipt,
                                                offline=not budget, workers=workers, progress=publish)
    audit.update(live)
    final, conversions = historical.quarter_versions([*observations, *fresh], amendments=amendment_days)
    audit.update(conversions)
    final = historical.only_target_versions(final, targets)
    if follows:
        direct_new = final.operating_income_q.notna()
        window = final[["corp_code", "scope", "period_end"]]
        audit["follow_up_direct_company_quarters"] = len(window.loc[direct_new, ["corp_code", "period_end"]].drop_duplicates())
    historical.atomic_parquet(cache / "archive_versions.parquet", final)
    algebra, algebra_audit = interval_versions([*observations, *fresh], amendments=amendment_days)
    algebra = historical.only_target_versions(algebra, targets)
    historical.atomic_parquet(cache / "archive_interval_versions.parquet", algebra)
    audit.update({f"interval_{name}": value for name, value in algebra_audit.items()})
    audit["interval_target_versions"] = len(algebra)
    audit["actual_document_requests"] = client.calls
    audit["verified_operating_income_versions"] = int(final.operating_income_q.notna().sum())
    audit["remaining_scope_gaps_after_replay"] = len(historical.unexplained_gaps(
        targets, pd.concat([prior, final], ignore_index=True)))
    atomic_bytes(cache / "archive_audit.json", (json.dumps(audit, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(audit, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--first-cache", type=Path, default=Path("private/step38_historical"))
    parser.add_argument("--cache", type=Path, default=Path("private/step38_second_pass"))
    parser.add_argument("--calendar", type=Path, default=Path(
        "data/processed/05_data_collection/run_20261204_190320_742594/prior/calendar.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path(
        "private/step38_inputs/outputs/quarterly_financial_supplement/collection_manifest.csv"))
    parser.add_argument("--api-budget", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--target-plan", type=Path)
    parser.add_argument("--priority-limit", type=int, help="Process the first N gaps with a prior successful exact-period request")
    parser.add_argument("--follow-up-local", action="store_true", help="Replay companion filings for planned single-quarter gaps")
    args = parser.parse_args()
    if args.api_budget < 0 or args.workers < 1 or (args.priority_limit is not None and args.priority_limit < 1):
        parser.error("API budget must be nonnegative and workers must be positive")
    if args.follow_up_local and (args.target_plan is None or args.api_budget or args.priority_limit is not None):
        parser.error("Follow-up replay needs --target-plan and uses only local archives")
    run(args.root, args.first_cache, args.cache, args.calendar, args.manifest,
        args.api_budget, args.workers, args.inventory_only, args.target_plan, args.priority_limit, args.follow_up_local)


if __name__ == "__main__":
    main()
