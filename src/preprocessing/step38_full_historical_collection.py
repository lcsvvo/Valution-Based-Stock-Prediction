"""Resume full-population collection of early STEP 38 DART periodic filings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.preprocessing.collect_filing_history import checkpoint, pages
from src.preprocessing.earnings_history_historical import (
    ARCHIVE_ROOTS, FIRST, LAST, add_list_rows, archive_index, atomic_parquet, sessions, signed_key,
)
from src.quality.collect_disclosure_dates import windows
from src.quality.filing_archive import FilingArchives, StopFetch, atomic_bytes

CACHE = Path("private/step38_full_historical")
UNIVERSE = Path("private/step38_second_pass/phase1_universe.parquet")
CALENDAR = Path("data/processed/05_data_collection/run_20261204_190320_742594/prior/calendar.parquet")
LISTS = Path("data/raw/dart_disclosure/list")
STEP38_PRIORITY_ARCHIVES = Path("private/step38_2017_recovery/archives/document")
ROOTS = (
    STEP38_PRIORITY_ARCHIVES,
    Path("private/step38_historical/archives/document"),
    Path("private/step38_second_pass/retry/archives/document"),
    *(Path(root) for root in ARCHIVE_ROOTS),
)


def discover(db, api, days, corps, through):
    listed, incomplete = {}, []
    cutoff = min(through, "20261205")
    ranges = [*windows("20090101", cutoff), *windows("20261206", through)]
    for start, end in ranges:
        local = LISTS / f"{start}_{end}_ALL.json"
        try:
            entries = json.loads(local.read_bytes()) if local.is_file() else pages(
                db, api, {"bgn_de": start, "end_de": end}, offline=api.max_calls == 0)
            add_list_rows(listed, entries, days, corps, latest_report=(2015, 12), earliest_report=(2009, 3),
                          require_session=False)
        except StopFetch as error:
            incomplete.append({"start": start, "end": end, "reason": str(error)})
            if not str(error).startswith(("configured API", "Uncached list page")):
                api.stopped = str(error)
    return listed, incomplete


def download(rows, api, archives, workers, *, terminal=None):
    terminal = terminal or {}
    network_failures = 0

    def fetch(row):
        nonlocal network_failures
        receipt = row["rcept_no"]
        if receipt in archives:
            return receipt, "reused", str(archives[receipt])
        if receipt in terminal:
            return receipt, f"document_status_{terminal[receipt]}", None
        if (api.cache / "document" / f"{receipt}.zip").is_file():
            return receipt, "local_archive_verification_failed", None
        if api.max_calls == 0:
            return receipt, "pending", None
        try:
            path, status = api.get(receipt)
        except StopFetch as error:
            reason = str(error)
            if reason.startswith("document.xml network failure ("):
                with api.lock:
                    network_failures += 1
                    if network_failures >= 8:
                        api.stopped = api.stopped or f"{reason}; eight consecutive receipts failed"
                return receipt, "pending_network", None
            if not reason.startswith("configured API"):
                with api.lock:
                    api.stopped = api.stopped or reason
            return receipt, "pending", None
        with api.lock:
            network_failures = 0
        return receipt, "downloaded" if path else f"document_status_{status}", str(path) if path else None

    receipts = {}
    reported_bucket = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for receipt, state, path in pool.map(fetch, rows):
            receipts[receipt] = (state, path)
            bucket = api.calls // 100
            if state == "downloaded" and bucket > reported_bucket:
                reported_bucket = bucket
                print(f"{len(receipts):,}/{len(rows):,} receipts scanned; {api.calls:,} API calls.", flush=True)
    return receipts


def collect(args):
    universe = pd.read_parquet(args.universe, columns=["market", "code", "corp_code"])
    universe = universe.loc[universe.market.isin(["KOSPI", "KOSDAQ"])]
    verified = universe.corp_code.astype("string").str.fullmatch(r"\d{8}", na=False)
    corps = set(universe.loc[verified, "corp_code"])
    if not corps:
        raise ValueError("STEP 38 universe did not contain verified DART issuer codes")
    print(f"Collecting filings for {len(corps):,} linked issuers (17 target quarters each).", flush=True)
    days = sessions(args.calendar)
    api = FilingArchives(args.cache / "archives")
    api.max_calls = args.list_budget
    if args.api_budget:
        api.key = signed_key(Path(".env"))
    with closing(checkpoint(args.cache)) as db:
        listed, incomplete = discover(db, api, days, corps, args.through)
    list_calls = api.calls
    rows = sorted(listed.values(), key=lambda row: (
        not FIRST <= row["period_end"] <= LAST, row["period_end"], row["rcept_no"]))
    archives = archive_index((api.cache / "document", *ROOTS), listed, require_document_member=True)
    terminal = {}
    for path in STEP38_PRIORITY_ARCHIVES.glob("*.json"):
        if path.stem in listed and path.stem not in archives:
            try:
                status = json.loads(path.read_bytes()).get("status")
            except (OSError, AttributeError, ValueError):
                continue
            if status in {"013", "014"}:
                terminal[path.stem] = status
    print(f"{len(rows):,} receipts and {len(archives):,} cached ZIPs; {list_calls:,} list calls.", flush=True)
    api.max_calls = args.api_budget
    paths = download(rows, api, archives, args.workers, terminal=terminal)
    ledger = pd.DataFrame(rows, columns=[
        "corp_code", "rcept_no", "period_end", "receipt_date", "available_on", "kind", "corrected",
    ])
    paths_frame = pd.DataFrame(
        [(receipt, *data) for receipt, data in paths.items()], columns=["rcept_no", "state", "archive"])
    atomic_parquet(args.cache / "receipts.parquet", ledger.merge(paths_frame, on="rcept_no", validate="one_to_one"))
    unlinked = (universe.assign(linked=verified).groupby(["market", "code"])["linked"].any()
                .loc[lambda values: ~values].index.to_frame(index=False))
    atomic_parquet(args.cache / "unresolved_securities.parquet", unlinked)
    summary = dict(issuers=len(corps), issuer_quarters=17 * len(corps), list_calls=list_calls,
                   document_calls=api.calls - list_calls, incomplete_list_windows=incomplete,
                   receipts_without_session=int(ledger.available_on.isna().sum()),
                   unresolved_market_codes=len(unlinked),
                   document_status=dict(Counter(state for state, _ in paths.values())), halted=api.stopped)
    atomic_bytes(args.cache / "collection.json", json.dumps(summary, indent=2).encode())
    print(json.dumps({**summary, "incomplete_list_windows": len(incomplete)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--universe", type=Path, default=UNIVERSE)
    parser.add_argument("--calendar", type=Path, default=CALENDAR)
    parser.add_argument("--through", default="20261212")
    parser.add_argument("--api-budget", type=int, default=10000)
    parser.add_argument("--list-budget", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 0 <= args.list_budget <= args.api_budget or args.workers < 1:
        parser.error("Require 0 <= list budget <= API budget and at least one worker")
    pd.to_datetime(args.through, format="%Y%m%d")
    collect(args)


if __name__ == "__main__":
    main()
