"""Run task 10 with receipt-level provenance and a resumable archive cache."""

from src.private_evidence import read_evidence

import argparse
import csv
import io
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from lxml import etree

from src.preprocessing.filing_amount_units import MILLION, confirmed_million_scale
from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_facts import (
    EQUITY, INCOME, METRICS, OPERATING, QUARTER, REVENUE, document_facts, duration, resolve_facts, xbrl_facts,
)
from src.quality.filing_archive import CACHE, ROOT, FilingArchives, StopFetch, atomic_bytes
from src.quality.paths import RAW_DIR

STAGE = "10_filing_financials"
REQUESTS = "outputs/04_ttm_validation/tables/dart_collection_requests.csv"
DISCLOSURES = "data/processed/financial_disclosure_dates.parquet"
MARKET_DATE = "거래일"
MARKET_TICKER = "종목코드"
FACT_KEYS = [
    "ticker", "corp_code", "rcept_no", "receipt_date", "available_date", "correction_tag", "report_code",
    "report_period_end", "fiscal_start", "fiscal_quarter", "fs_div", "metric", "start", "end",
    "currency", "amount", "precision_unit", "source", "reference", "duration", "period_role", "source_check",
]
RECEIPT_KEYS = [
    "ticker", "corp_code", "rcept_no", "receipt_date", "available_date", "correction_tag", "report_code",
    "report_period_end", "task", "cached_current_accounts", "xbrl_status", "document_status",
    "collection_status", "missing_accounts", "verification_issues", "ambiguous_keys", "fact_count",
]


def tracked_input(path):
    local = ROOT / path
    if local.is_file():
        return local.read_bytes()
    return subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)


def read_sessions(daily_path):
    daily = pq.ParquetFile(daily_path)
    dates = set()
    for batch in daily.iter_batches(batch_size=250000, columns=[MARKET_DATE]):
        dates.update(batch.column(0).unique().to_pylist())
    return pd.DatetimeIndex(pd.to_datetime(list(dates))).sort_values().unique()


def load_inputs(raw_dir, requests_path=None):
    requests = pd.read_csv(requests_path or io.BytesIO(tracked_input(REQUESTS)), dtype=str, keep_default_na=False)
    meta = pd.read_parquet(io.BytesIO(tracked_input(DISCLOSURES)))
    filings = pd.read_parquet(raw_dir / "dart/filings.parquet")
    money = pd.read_parquet(raw_dir / "dart/fin_multi.parquet")
    sessions = read_sessions(raw_dir / "daily.parquet")
    return requests, meta, filings, money, sessions


def make_queue(requests, meta, filings, money, sessions):
    relevant = requests[requests.task.isin({"operating_income_ttm", "negative_sales", "non_december_history",
                                          "non_december_confirmed_example", "separate_statements",
                                          "ebitda_components_after_definition"})]
    selected = {}
    for row in relevant.itertuples():
        if row.task in {"separate_statements", "ebitda_components_after_definition"}:
            continue
        for value in (row.rcept_no, row.ytd_rcept_no, row.cached_receipts):
            for receipt in value.split("|"):
                if receipt.isascii() and receipt.isdigit() and len(receipt) == 14:
                    selected.setdefault(receipt, set()).add(row.task)

    meta = meta.rename(columns={"stock_code": "ticker", "reprt_code": "report_code", "amend_tag": "correction_tag"})
    known = filings[["rcept_no", "stock_code", "corp_code"]].drop_duplicates("rcept_no", keep=False)
    meta = meta.merge(known.rename(columns={"stock_code": "filing_ticker", "corp_code": "filing_corp"}),
                      on="rcept_no", how="left", validate="one_to_one")
    agrees = meta.filing_corp.isna() | (meta.corp_code.eq(meta.filing_corp) & meta.ticker.eq(meta.filing_ticker))
    meta = meta[agrees & meta.ticker.isin(relevant.ticker)]
    meta = meta.dropna(subset=["period_year", "period_month", "rcept_dt", "ticker"]).copy()
    meta = meta[meta.rcept_dt_source.eq("actual")].copy()
    meta["report_period_end"] = pd.to_datetime(
        {"year": meta.period_year.astype(int), "month": meta.period_month.astype(int), "day": 1}
    ) + pd.offsets.MonthEnd(0)
    meta["receipt_date"] = meta.rcept_dt
    meta["available_date"] = next_session(meta.receipt_date, sessions)
    meta = meta[meta.receipt_date.gt(meta.report_period_end)].copy()
    named = meta.rcept_no.isin(selected)
    meta = meta[named | meta.report_code.isin(QUARTER) & meta.available_date.notna()].copy()
    meta["task"] = meta.rcept_no.map(lambda r: "|".join(sorted(selected.get(r, {"valuation_history"}))))
    meta["correction_tag"] = meta.correction_tag.fillna("")

    # The major-accounts API cache is a receipt-level discovery aid. It does not
    # establish parent-only equity/income or freeze an exact document snapshot.
    known_amounts = money[money.thstrm_amount.notna()].copy()
    cached = known_amounts.groupby("rcept_no").account_nm.nunique()
    meta["cached_current_accounts"] = meta.rcept_no.map(cached).fillna(0).astype(int)
    absent = sorted(set(selected) - set(meta.rcept_no))
    gap = relevant[(relevant.task == "operating_income_ttm") & (relevant.missing_reason == "receipt_list_gap")].copy()
    gap["report_period_end"] = pd.to_datetime(gap["fiscal_year"] + "-" + gap["fiscal_quarter"].map(
        {"1": "03-31", "2": "06-30", "3": "09-30", "4": "12-31"}
    ), format="%Y-%m-%d", errors="coerce")
    join_cols = ["ticker", "corp_code", "report_period_end"]
    found = meta[join_cols].drop_duplicates()
    gap = gap.merge(found.assign(metadata_found=True), on=join_cols, how="left")
    gap = gap[gap.metadata_found.isna()]
    extensions = filings[filings.report_nm.str.contains("보고서제출기한연장신고서", na=False)].set_index("rcept_no")
    unresolved = []
    for receipt in absent:
        if receipt in extensions.index:
            extension = extensions.loc[receipt]
            unresolved.append({"reason": "filing_deadline_extension", "rcept_no": receipt,
                               "ticker": extension.stock_code, "corp_code": extension.corp_code})
        else:
            unresolved.append({"reason": "no_valid_receipt_metadata", "rcept_no": receipt})
    unresolved.extend({"reason": row.missing_reason, "ticker": row.ticker, "corp_code": row.corp_code,
                       "fiscal_year": row.fiscal_year, "fiscal_quarter": row.fiscal_quarter}
                      for row in gap.itertuples())
    for column in ("receipt_date", "available_date", "report_period_end"):
        meta[column] = meta[column].dt.strftime("%Y-%m-%d").fillna("")
    # Start on recent annual statements spanning the universe and the exact
    # 2024-05-13 KOSPI quote/share snapshot before older quarterly history.
    snapshot_period = meta.report_period_end.eq("2023-12-31") & meta.report_code.eq("11011")
    meta["priority"] = snapshot_period.astype(int)
    meta = meta.sort_values(["priority", "report_period_end", "ticker", "receipt_date", "rcept_no"],
                            ascending=[False, False, True, True, True])
    return meta, unresolved, len(selected)


def filing_record(row, archives, check_document=False):
    base = {key: getattr(row, key) for key in RECEIPT_KEYS[:10]}
    end = date.fromisoformat(row.report_period_end)
    report_code = row.report_code if row.report_code in QUARTER else None
    if report_code is None:
        return base | {"collection_status": "unknown_report_code", "fact_count": 0}, []
    fiscal_quarter = QUARTER[report_code]
    xp, x_status = archives.get(row.rcept_no, report_code)
    errors = []
    try:
        x, xa = resolve_facts(xbrl_facts(xp, row.corp_code, end)) if xp else ({}, set())
    except (ValueError, etree.XMLSyntaxError) as error:
        x, xa = {}, set()
        errors.append(f"xbrl_{type(error).__name__}")
    present = {f.metric for f in x.values() if f.end == end and f.fs_div == "CFS"}
    million_precision = {
        key for key, fact in x.items()
        if fact.currency == "KRW" and fact.precision_unit == MILLION and fact.amount != 0
    }
    need_original = check_document or not xp or not set(METRICS) <= present
    if need_original:
        dp, d_status = archives.get(row.rcept_no)
    elif million_precision:
        dp, d_status = archives.get(row.rcept_no, cached_only=True)
    else:
        dp, d_status = None, "not_requested"
    try:
        d, da = resolve_facts(document_facts(dp, row.rcept_no, end)) if dp else ({}, set())
    except (ValueError, etree.XMLSyntaxError) as error:
        d, da = {}, set()
        errors.append(f"document_{type(error).__name__}")
    corrected = {
        key for key in million_precision & d.keys()
        if confirmed_million_scale(x[key].amount, d[key].amount, d[key].precision_unit)
    }
    if not need_original:
        # The extra cache lookup only supplies proof for this unit correction.
        d = {key: d[key] for key in corrected}
        da = set()
    resolved = {}
    for key in sorted(x.keys() | d.keys(), key=str):
        from_xbrl, from_document = x.get(key), d.get(key)
        if key in corrected:
            errors.append("xbrl_million_scale_corrected:" + ":".join(map(str, key)))
            resolved[key] = (from_document, "document_resolves_xbrl_ambiguity")
        elif from_xbrl and from_document:
            tolerance = max(from_xbrl.precision_unit, from_document.precision_unit) / 2
            if abs(from_xbrl.amount - from_document.amount) > tolerance:
                errors.append("xbrl_document_disagreement:" + ":".join(map(str, key)))
                continue
            resolved[key] = (from_xbrl, "matched_document")
        elif from_xbrl:
            if key in million_precision:
                errors.append("xbrl_million_precision_unverified:" + ":".join(map(str, key)))
            resolved[key] = (from_xbrl, "document_key_ambiguous" if key in da else "xbrl_only")
        else:
            resolved[key] = (from_document, "document_resolves_xbrl_ambiguity" if key in xa else "document_only")
    facts = []
    for scope in {f.fs_div for f, _ in resolved.values()}:
        group = [(f, check) for f, check in resolved.values() if f.fs_div == scope]
        starts = [f.start for f, _ in group if f.start and f.end == end and f.metric in {REVENUE, OPERATING, INCOME, "separate_net_income"}]
        fiscal_start = min(starts, default=None)
        # A 3M-only interim cannot establish the full fiscal year start.
        if fiscal_start and fiscal_quarter > 1 and (end - fiscal_start).days < 110:
            fiscal_start = None
        for fact, check in group:
            item = asdict(fact)
            for k in ("start", "end", "amount", "precision_unit"):
                item[k] = str(item[k]) if item[k] is not None else ""
            facts.append({k: base[k] for k in RECEIPT_KEYS[:8]} | item | {
                "fiscal_start": str(fiscal_start) if fiscal_start else "",
                "fiscal_quarter": fiscal_quarter,
                "duration": duration(fact, fiscal_quarter, fiscal_start) if fact.end == end else
                ("instant" if fact.start is None else "comparative_duration"),
                "period_role": "current" if fact.end == end else "comparative",
                "source_check": check,
            })
    current = {f["metric"] for f in facts if f["period_role"] == "current" and f["fs_div"] == "CFS"}
    missing = sorted(set(METRICS) - current)
    state = "complete" if not missing else "partial" if facts else "no_recognized_financial_statements"
    if not xp and not dp:
        state = "xbrl_and_document_unavailable"
    receipt = base | {"xbrl_status": x_status, "document_status": d_status, "collection_status": state,
                      "missing_accounts": "|".join(missing), "verification_issues": "|".join(errors),
                      "ambiguous_keys": len((xa | da) - resolved.keys()), "fact_count": len(facts)}
    return receipt, facts


def write_csv(path, rows, columns):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def pilot_checks(receipts, facts, sessions):
    evidence = read_evidence("filing_collection_pilot")
    by_receipt = {row["rcept_no"]: row for row in receipts}
    assert set(by_receipt) == set(evidence["receipts"]) and all(row["collection_status"] == "complete" for row in receipts)
    assert not any("disagreement:CFS:" in row["verification_issues"] for row in receipts)
    checks = []
    for receipt, metrics in evidence["statement_values"].items():
        actual = {f["metric"]: Decimal(f["amount"]) for f in facts
                  if f["rcept_no"] == receipt and f["fs_div"] == "CFS" and f["period_role"] == "current"}
        for metric, disclosed in zip(METRICS, metrics):
            assert actual[metric] == disclosed, (receipt, metric, actual)
            checks.append({"check": "statement_value", "rcept_no": receipt, "metric": metric,
                           "expected": disclosed, "actual": actual[metric]})
    quarter = [f for f in facts if f["rcept_no"] == evidence["quarter_receipt"] and f["fs_div"] == "CFS"
               and f["metric"] == OPERATING and f["period_role"] == "current"]
    expected_quarter = {tuple(row) for row in evidence["quarter_values"]}
    assert {(f["start"], f["duration"], f["amount"]) for f in quarter} == expected_quarter
    checks.append({"check": "non_december_q3", "rcept_no": evidence["quarter_receipt"], "metric": OPERATING,
                   "expected": "verified periods and amounts", "actual": "verified periods and amounts"})
    for r in receipts:
        expected = next(str(d.date()) for d in sessions if str(d.date()) > r["receipt_date"])
        assert r["available_date"] == expected
        checks.append({"check": "next_krx_session", "rcept_no": r["rcept_no"], "expected": expected,
                       "actual": r["available_date"]})
    assert by_receipt[evidence["no_xbrl_receipt"]]["xbrl_status"] in {"013", "014"}
    return checks


def run_pilot(queue, sessions, archives, output):
    selected = queue[queue.rcept_no.isin(read_evidence("filing_collection_pilot")["receipts"])]
    records, facts = [], []
    for row in selected.itertuples(index=False):
        record, amounts = filing_record(row, archives, check_document=True)
        records.append(record)
        facts.extend(amounts)
    write_csv(output / "pilot_receipts.csv", records, RECEIPT_KEYS)
    write_csv(output / "pilot_facts.csv", facts, FACT_KEYS)
    checks = pilot_checks(records, facts, sessions)
    write_csv(output / "pilot_checks.csv", checks, ["check", "rcept_no", "metric", "expected", "actual"])
    print(f"pilot receipts={len(records)} facts={len(facts)} checks={len(checks)}", flush=True)


def run_full(queue, unresolved, archives, output, max_new=None):
    pilot_receipts = set(read_evidence("filing_collection_pilot")["receipts"])
    db = archives.cache.parent / "collection.sqlite3"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db, timeout=30) as state:
        state.execute("PRAGMA journal_mode=WAL")
        state.execute("CREATE TABLE IF NOT EXISTS filing (receipt TEXT PRIMARY KEY, status TEXT, record TEXT, facts TEXT)")
        completed = {r[0] for r in state.execute("SELECT receipt FROM filing")}
        pending = [r for r in queue.itertuples(index=False) if r.rcept_no not in completed][:max_new]
        print(f"queue={len(queue)} completed={len(completed)} pending_this_run={len(pending)}", flush=True)
        stopped = None
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                for start in range(0, len(pending), 60):
                    jobs = [pool.submit(filing_record, row, archives, row.rcept_no in pilot_receipts)
                            for row in pending[start:start + 60]]
                    for job in jobs:
                        try:
                            record, facts = job.result()
                        except StopFetch as error:
                            stopped = str(error)
                            for wait in jobs:
                                wait.cancel()
                            break
                        with state:
                            state.execute("INSERT OR REPLACE INTO filing VALUES (?, ?, ?, ?)",
                                          (record["rcept_no"], record["collection_status"], json.dumps(record, ensure_ascii=False),
                                           json.dumps(facts, ensure_ascii=False)))
                    if stopped:
                        break
                    if start % 600 == 0:
                        print(f"processed_this_run={min(start + 60, len(pending))} api_calls={archives.calls}", flush=True)
        finally:
            state.commit()
            report_collection(queue, unresolved, output, state)
            print(f"OpenDART API calls={archives.calls}", flush=True)
        if stopped:
            print(stopped, flush=True)
    return stopped


def report_collection(queue, unresolved, output, state):
    known = set(queue.rcept_no)
    counts = Counter()
    audit = Counter()
    records = []
    for number, payload in state.execute("SELECT receipt, record FROM filing"):
        if number not in known:
            continue
        record = json.loads(payload)
        records.append(record)
        counts[record["collection_status"]] += 1
        for endpoint in ("xbrl_status", "document_status"):
            if record.get(endpoint):
                audit[endpoint, record[endpoint]] += 1
        for name in record.get("missing_accounts", "").split("|"):
            if name:
                audit["missing_cfs_account", name] += 1
        if record.get("verification_issues"):
            audit["verification_issue", "receipt_with_parser_or_source_conflict"] += 1
    counts["pending"] = len(queue) - sum(counts.values())
    audit.update({("collection_status", k): v for k, v in counts.items()})
    audit.update(Counter(("unmapped_request", row["reason"]) for row in unresolved))
    print(f"task 10 {dict(counts)}", flush=True)
    write_csv(output / "collection_coverage.csv",
              ({"check": check, "status": name, "count": n} for (check, name), n in sorted(audit.items())),
              ["check", "status", "count"])
    write_csv(output / "full_receipts.csv", records, RECEIPT_KEYS)
    write_csv(output / "unmapped_requests.csv", unresolved,
              ["reason", "ticker", "corp_code", "fiscal_year", "fiscal_quarter", "rcept_no"])


def main():
    if any(value in sys.argv[1:] for value in ("audit", "repair", "--mode=audit", "--mode=repair")) or "--repair-report" in sys.argv:
        from src.preprocessing.filing_repair import cli

        return cli([arg for arg in sys.argv[1:] if arg != "--repair-report"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["pilot", "full", "resume", "report"], required=True,
        help="resume continues a populated SQLite checkpoint without downloading the historical pilot again",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--archive-overflow", type=Path, help="read and store additional archives under this directory")
    args = parser.parse_args()
    db = CACHE.parent / "collection.sqlite3"
    if args.mode == "resume":
        if not db.is_file():
            parser.error(f"resume requires a checkpoint at {db}")
        try:
            with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as state:
                if state.execute("SELECT 1 FROM filing LIMIT 1").fetchone() is None:
                    parser.error(f"resume checkpoint has no processed receipts: {db}")
        except sqlite3.DatabaseError:
            parser.error(f"resume checkpoint is not a readable filing database: {db}")
    requests, meta, filings, money, sessions = load_inputs(args.raw_dir, args.requests)
    queue, unresolved, requested = make_queue(requests, meta, filings, money, sessions)
    print(f"request_receipts={requested} queue_receipts={len(queue)} tickers={queue.ticker.nunique()} "
          f"unresolved_requests={len(unresolved)} cached_amount_rows={len(money)} "
          f"session_start={sessions[0].date()} session_end={sessions[-1].date()}", flush=True)
    output = ROOT / "outputs" / STAGE / "tables"
    archives = FilingArchives(CACHE, args.archive_overflow)
    if args.mode == "report":
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as state:
            report_collection(queue, unresolved, output, state)
        return 0
    if args.mode == "pilot":
        run_pilot(queue, sessions, archives, output)
        return 0
    if args.mode == "full":
        # A cached rerun revalidates the same independently transcribed evidence.
        run_pilot(queue, sessions, archives, output)
    return int(bool(run_full(queue, unresolved, archives, output, args.max_new)))


if __name__ == "__main__":
    raise SystemExit(main())
