"""Collect exact 2009-2013 periodic disclosures for the STEP 13 issuer universe."""

from src.private_evidence import read_evidence

import argparse
import json
import re
import sqlite3
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd

from src.quality.collect_disclosure_dates import classify, windows
from src.quality.filing_archive import FilingArchives, StopFetch, atomic_bytes
from src.preprocessing.filing_history_originals import declared_accounting_basis, extract_document, load_pr34

STAGE = "10_filing_financials_history"
PRIVATE = Path("private") / STAGE
PERIOD = re.compile(r"\((\d{4})[.\-](\d{1,2})\)")
FIRST, LAST = "2009-01-01", "2013-12-31"
CACHED_SEARCH_END = "20261205"
SEARCH_END = "20261209"


def universe(node_root):
    files = sorted(node_root.glob("snapshot=*/nodes.parquet"))
    files = [p for p in files if "2014" <= p.parent.name.split("=")[1] <= "2018-12-31"]
    if len(files) != 20:
        raise ValueError(f"Expected 20 STEP 13 node files, found {len(files)}")
    cols = ["as_of", "issuer_id", "market", "issuer_evidence_available_on"]
    result = pd.concat([pd.read_parquet(p, columns=cols) for p in files], ignore_index=True).drop_duplicates()
    if not result.issuer_id.str.fullmatch(r"DART:\d{8}").all():
        raise ValueError("Unexpected STEP 13 issuer key")
    if not result.issuer_evidence_available_on.le(result.as_of).all():
        raise ValueError("Future issuer evidence in STEP 13 nodes")
    result["corp_code"] = result.issuer_id.str[5:]
    if result.duplicated(["as_of", "corp_code"]).any():
        raise ValueError("Conflicting STEP 13 issuer metadata")
    return result.sort_values(["as_of", "corp_code"])


def checkpoint(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "progress.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS pages (query TEXT PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS parsed (
            receipt TEXT PRIMARY KEY, status TEXT NOT NULL, evidence TEXT NOT NULL
        );
    """)
    return db


def historic_report(row):
    name = row["report_nm"]
    kind = classify(name)
    match = PERIOD.search(name)
    if not kind or not match:
        return None
    try:
        end = (pd.Timestamp(int(match[1]), int(match[2]), 1) + pd.offsets.MonthEnd()).date().isoformat()
        received = date.fromisoformat(row["rcept_dt"]).isoformat()
    except ValueError:
        return None
    if not FIRST <= end <= LAST or end >= received:
        return None
    if not re.fullmatch(r"\d{14}", row["rcept_no"]):
        raise ValueError("Invalid receipt ID")
    tag = re.match(r"\[([^\]]+)\]", name.strip())
    return {**row, "period_end": end, "receipt_date": received, "doc_type": kind,
            "receipt_date_verified": row["rcept_no"][:8] == row["rcept_dt"],
            "correction_tag": tag[1] if tag else None}


def query_page(api, params):
    result = json.loads(api._get("list.json", params))
    status = result.get("status")
    if status == "013":
        return {"list": [], "total_page": 0}
    if status != "000":
        raise StopFetch(f"list.json status {status if str(status).isdigit() else 'unknown'}")
    return result


def pages(db, api, params, offline=False):
    params = dict(pblntf_ty="A", last_reprt_at="N", sort="date", sort_mth="asc", page_count=100, **params)
    page, total = 1, 1
    while page <= total:
        query = dict(params, page_no=page)
        key = json.dumps(query, sort_keys=True)
        stored = db.execute("SELECT data FROM pages WHERE query=?", (key,)).fetchone()
        if stored:
            result = json.loads(stored[0])
        elif offline:
            raise StopFetch(f"Uncached list page; query={key}")
        else:
            try:
                result = query_page(api, query)
            except StopFetch as error:
                raise StopFetch(f"{error}; query={key}") from None
            with db:
                db.execute("INSERT INTO pages VALUES (?,?)", (key, json.dumps(result, ensure_ascii=False)))
        yield from result["list"]
        total = int(result["total_page"])
        page += 1


def ledger(db, api, node_root, lists, offline):
    targets = set(universe(node_root).corp_code)
    receipts = {}
    search_windows = [*windows("20090101", CACHED_SEARCH_END), *windows("20261206", SEARCH_END)]
    for start, end in search_windows:
        cached = lists / f"{start}_{end}_ALL.json" if lists else None
        local = cached is not None and cached.is_file()
        source = json.loads(cached.read_bytes()) if local else pages(
            db, api, {"bgn_de": start, "end_de": end}, offline)
        for raw in source:
            if raw["corp_code"] not in targets:
                continue
            row = historic_report(raw)
            if row:
                prev = receipts.get(row["rcept_no"])
                if prev and any(prev[k] != row[k] for k in ("corp_code", "period_end", "receipt_date")):
                    raise ValueError(f"Conflicting list evidence for {row['rcept_no']}")
                receipts[row["rcept_no"]] = row | {
                    "listing_source": "step09_cached_window" if local else "opendart_list_checkpoint",
                    "listing_search_start": start, "listing_search_end": end,
                }
    return list(receipts.values())


def archive_index(roots, receipts=None):
    index = {}
    for root in roots:
        for path in (root / "document").glob("*.zip"):
            receipt = path.stem
            if receipt in index or receipts is not None and receipt not in receipts:
                continue
            if is_zipfile(path):
                index[receipt] = path
    return index


def fetch_parse(row, api, cached, parser):
    receipt = row["rcept_no"]
    path = cached.get(receipt)
    if path is None:
        path, status = api.get(receipt)
        if path is None:
            return "original_unavailable", {"dart_status": status}
    return extract_document(path, row, parser)


def map_priority(rows, nodes, step18_path):
    """Prioritize issuers whose discovered receipts could complete an actual map window."""
    from src.preprocessing.validate_filing_history import latest_quarters

    columns = ["corp_code", "ordering_end", "period_end", "fiscal_quarter", "receipt_date",
               "available_on", "version_verified", "max_input_available_date", "scope", "currency",
               "revenue_q", "operating_income_q"]
    recent = pd.read_parquet(step18_path, columns=columns)
    legacy = pd.DataFrame(rows)
    legacy["end"] = pd.to_datetime(legacy.period_end)
    legacy["received"] = pd.concat([
        pd.to_datetime(legacy.receipt_date),
        pd.to_datetime(legacy.rcept_no.str[:8], format="%Y%m%d", errors="coerce"),
    ], axis=1).max(axis=1)
    legacy = legacy[legacy.correction_tag.isna() | legacy.correction_tag.eq("기재정정")]
    ranks = Counter()
    for cutoff, issuers in nodes.groupby("as_of"):
        periods = pd.period_range(end=cutoff.to_period("Q-DEC") - 1, periods=20, freq="Q-DEC")
        ends = periods.to_timestamp(how="end").normalize()
        past, existing = ends[ends.year < 2014], ends[ends.year >= 2014]
        identified = issuers.corp_code
        found = legacy.loc[legacy.corp_code.isin(identified) & legacy.end.isin(past) & legacy.received.lt(cutoff)]
        seen = found.groupby("corp_code").end.nunique()
        possible = seen.index[seen.eq(len(past))]
        if len(existing):
            available = latest_quarters(recent, possible, cutoff, existing)
            available = available.dropna(subset=["revenue_q", "operating_income_q"])
            consistent = available.groupby(["corp_code", "scope"]).size()
            possible = consistent[consistent.eq(len(existing))].index.get_level_values("corp_code")
        ranks.update(possible)
    print(f"{len(ranks)} issuers with at least one potentially complete STEP 13 window", flush=True)
    return ranks


def collect(db, api, rows, caches, limit=None, offline=False, priority=None, retry=False):
    parser = load_pr34()
    complete = set()
    for receipt, status, data in db.execute("SELECT receipt, status, evidence FROM parsed"):
        if retry and status == "original_unavailable" and not json.loads(data).get("rechecked_original"):
            continue
        complete.add(receipt)
    pending = [row for row in rows if row["rcept_no"] not in complete]
    existing = archive_index([api.cache, *caches], {row["rcept_no"] for row in pending})
    priority = priority or {}
    pending.sort(key=lambda row: (
        row["rcept_no"] not in existing,
        row["receipt_date"] > "2018-12-28",
        -priority.get(row["corp_code"], 0),
        row["corp_code"] if row["corp_code"] in priority else "",
        -int(row["period_end"].replace("-", "")),
        bool(row["correction_tag"]),
        row["rcept_no"],
    ))
    if offline:
        pending = [r for r in pending if r["rcept_no"] in existing]
    if limit:
        pending = pending[:limit]
    print(f"Ledger {len(rows)} receipts; {len(complete)} checkpointed; {len(pending)} queued", flush=True)
    source, counts = iter(pending), Counter()
    received, stop = 0, None
    with ThreadPoolExecutor(max_workers=16) as pool:
        def enqueue():
            row = next(source, None)
            if row is not None:
                jobs[pool.submit(fetch_parse, row, api, existing, parser)] = row["rcept_no"]

        jobs = {}
        for _ in range(24):
            enqueue()
        while jobs:
            finished, _ = wait(jobs, return_when=FIRST_COMPLETED)
            saves = []
            for job in finished:
                receipt = jobs.pop(job)
                try:
                    status, evidence = job.result()
                    if retry:
                        evidence["rechecked_original"] = True
                    saves.append((receipt, status, json.dumps(evidence, ensure_ascii=False)))
                    counts[status] += 1
                except StopFetch as error:
                    if stop is None:
                        stop = f"{error}; first interrupted receipt {receipt}"
                        print(stop, flush=True)
                if stop is None:
                    enqueue()
            with db:
                db.executemany("INSERT OR REPLACE INTO parsed VALUES (?,?,?)", saves)
            old = received
            received += len(saves)
            if received // 250 != old // 250:
                print(f"Saved {received}/{len(pending)}; calls {api.calls}; {dict(counts)}", flush=True)
    print(f"Saved {received}/{len(pending)}; calls {api.calls}; {dict(counts)}", flush=True)
    if stop:
        atomic_bytes(PRIVATE / "last_interruption.txt", (stop + "\n").encode())
        raise StopFetch(stop)


def replay(db, rows, roots, limit=None):
    """Replay only downloaded receipts affected by the legacy parser recovery."""
    history = {r: (status, json.loads(data)) for r, status, data in
               db.execute("SELECT receipt,status,evidence FROM parsed")}
    selected = []
    for row in rows:
        receipt = row["rcept_no"]
        if receipt not in history:
            continue
        status, evidence = history[receipt]
        revision = evidence.get("parser_revision", 1)
        if revision >= 4:
            continue
        if revision >= 2 and status not in {"parsing_failed", "account_not_disclosed",
                                             "document_period_unverified"}:
            continue
        all_pairs = {(f["fs_div"], f["metric"]) for f in evidence.get("facts", [])
                     if f["verification_status"] == "verified"}
        affected = status != "parsed" or len(all_pairs) < 4 or row["period_end"].startswith("2012")
        if affected:
            selected.append(row)
    cached = archive_index(roots, {row["rcept_no"] for row in selected})
    jobs = [(row, cached[row["rcept_no"]]) for row in selected if row["rcept_no"] in cached]
    if limit:
        jobs = jobs[:limit]
    parser = load_pr34()

    def parse_one(job):
        row, path = job
        status, evidence = extract_document(path, row, parser)
        _, previous = history[row["rcept_no"]]
        for key in ("declared_basis", "basis_reviewed", "rechecked_original"):
            if key in previous:
                evidence[key] = previous[key]
        return row["rcept_no"], status, json.dumps(evidence, ensure_ascii=False)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for index, result in enumerate(pool.map(parse_one, jobs), 1):
            with db:
                db.execute("UPDATE parsed SET status=?,evidence=? WHERE receipt=?", (*result[1:], result[0]))
            if index % 500 == 0:
                print(f"Replayed {index}/{len(jobs)} cached originals", flush=True)
    print(f"Replayed {len(jobs)} cached originals", flush=True)


def review_basis(db, rows, roots):
    """Recheck the preparation notes for potential cumulative deductions."""
    amounts = pd.read_parquet(Path("data/processed") / STAGE / "quarterly_accounts.parquet", columns=[
        "rcept_no", "prior_rcept_no", "verification_status", "quarter_end",
    ])
    disputed = amounts[amounts.verification_status.isin({
        "accounting_basis_unverified", "accounting_basis_mismatch", "operating_income_policy_review_2012",
    }) | (amounts.quarter_end.eq("2012-12-31") & amounts.verification_status.eq("verified_subtraction"))]
    selected = set(disputed.rcept_no) | set(disputed.prior_rcept_no.dropna())
    cached = archive_index(roots, selected)
    parser = load_pr34()
    jobs = []
    for row in rows:
        receipt = row["rcept_no"]
        if receipt not in cached:
            continue
        previous = db.execute("SELECT evidence FROM parsed WHERE receipt=?", (receipt,)).fetchone()
        if previous is None:
            continue
        evidence = json.loads(previous[0])
        if evidence.get("basis_reviewed") or evidence.get("cover_end") != row["period_end"]:
            continue
        jobs.append((row, cached[receipt], evidence))

    def inspect(job):
        row, path, evidence = job
        evidence["basis_reviewed"] = True
        evidence["declared_basis"] = declared_accounting_basis(
            path, row["corp_code"], date.fromisoformat(row["period_end"]), parser)
        return json.dumps(evidence, ensure_ascii=False), row["rcept_no"], bool(evidence["declared_basis"])

    matches = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for index, (evidence, receipt, matches_basis) in enumerate(pool.map(inspect, jobs), 1):
            with db:
                db.execute("UPDATE parsed SET evidence=? WHERE receipt=?", (evidence, receipt))
            matches += matches_basis
            if index % 250 == 0:
                print(f"Accounting basis reviewed {index}/{len(jobs)}, declarations {matches}", flush=True)
    print(f"Accounting basis reviewed {len(jobs)}, declarations {matches}", flush=True)


def pilot(db, api, codes):
    receipts = []
    for code in codes:
        entries = [historic_report(row) for row in pages(
            db, api, {"corp_code": code, "bgn_de": "20090101", "end_de": "20181231"}
        )]
        entries = [row for row in entries if row is not None]
        selected = [row for row in entries if row["period_end"] in {
            "2009-03-31", "2009-06-30", "2009-09-30", "2009-12-31", "2013-09-30", "2013-12-31"
        } and row["correction_tag"] is None]
        selected.extend([row for row in entries if row["correction_tag"] == "기재정정"][:2])
        receipts.extend(selected)
        print(code, len(entries), "history receipts and", len(selected), "pilot receipts", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {row["rcept_no"]: pool.submit(api.get, row["rcept_no"]) for row in receipts}
        for row in receipts:
            path, status = jobs[row["rcept_no"]].result()
            print(row["rcept_no"], row["corp_code"], row["period_end"], row["correction_tag"],
                  status, path.stat().st_size if path else 0, flush=True)
    return receipts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["pilot", "list", "pilot-parse", "collect", "replay", "review-basis"])
    cli.add_argument("--nodes", type=Path)
    cli.add_argument("--lists", type=Path)
    cli.add_argument("--archive", type=Path, default=PRIVATE / "archives")
    cli.add_argument("--reuse", type=Path, nargs="*", default=[])
    cli.add_argument("--step18", type=Path, help="Use validated 2014+ history to prioritize map coverage")
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--pilot-codes", nargs="+")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--retry-unavailable", action="store_true",
                     help="Recheck previous 014 responses in a new archive subdirectory")
    args = cli.parse_args()
    if args.action in {"pilot", "pilot-parse"} and args.pilot_codes is None:
        args.pilot_codes = read_evidence("filing_history_pilot_codes")
    with checkpoint(PRIVATE) as db:
        api = FilingArchives(args.archive / "retry" if args.retry_unavailable else args.archive)
        if args.action == "pilot":
            pilot(db, api, args.pilot_codes)
        if args.action == "pilot-parse":
            cached = archive_index([args.archive, *args.reuse])
            parser = load_pr34()
            for code in args.pilot_codes:
                for raw in pages(db, api, {"corp_code": code, "bgn_de": "20090101", "end_de": "20181231"}, True):
                    row = historic_report(raw)
                    if row and row["rcept_no"] in cached:
                        status, result = extract_document(cached[row["rcept_no"]], row, parser)
                        print(row["rcept_no"], code, row["period_end"], status,
                              [(f["fs_div"], f["metric"], f["start"], f["amount"])
                               for f in result["facts"] if f["verification_status"] == "verified"], flush=True)
        if args.action in {"collect", "list", "replay", "review-basis"}:
            rows = ledger(db, api, args.nodes, args.lists, args.offline or args.action in {"replay", "review-basis"})
            print(f"{len(rows)} receipts", flush=True)
            if args.action == "collect":
                priority = map_priority(rows, universe(args.nodes), args.step18) if args.step18 else None
                roots = [args.archive, args.archive / "retry", *args.reuse]
                collect(db, api, rows, roots, args.limit, args.offline, priority, args.retry_unavailable)
            if args.action == "replay":
                replay(db, rows, [args.archive, args.archive / "retry", *args.reuse], args.limit)
            if args.action == "review-basis":
                review_basis(db, rows, [args.archive, args.archive / "retry", *args.reuse])


if __name__ == "__main__":
    try:
        main()
    except StopFetch as error:
        raise SystemExit(str(error)) from None
