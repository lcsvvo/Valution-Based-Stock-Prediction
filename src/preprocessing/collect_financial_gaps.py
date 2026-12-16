"""Collect whole DART statements, one request per verified filing and scope key."""

import argparse
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import time
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .plan_financial_gap_collection import AUDIT, FILINGS, PIT, REQUEST, SOURCE_AVAILABILITY, build_plan


OUTPUT = Path("private/financial_gap_collection")
CACHE = Path("private/18_full_recovery/json")
DOCS = Path("step24-dart-inputs/raw_zip")
DOC_MANIFEST = Path("data/raw/24_dart_additional_collection/archives/files.csv")
ENDPOINT = "fnlttSinglAcntAll.json"
NO_DATA = {"013", "014"}
STOP = {"010": "authentication_error", "011": "authentication_error", "012": "ip_not_allowed",
        "020": "quota_exceeded", "101": "access_denied", "800": "service_unavailable",
        "901": "authentication_error"}
TERMINAL = {"listed_receipt_match", "receipt_mismatch", "response_key_mismatch", "no_data"}
RETRY_DELAYS = (2, 5, 15)
RETRYABLE_HTTP = {"408", "500", "502", "503", "504"}
ACCOUNT_COLUMNS = (
    "rcept_no reprt_code bsns_year corp_code fs_div sj_div sj_nm account_id account_nm account_detail "
    "thstrm_nm thstrm_amount thstrm_add_amount frmtrm_nm frmtrm_amount frmtrm_q_nm frmtrm_q_amount "
    "frmtrm_add_amount bfefrmtrm_nm bfefrmtrm_amount ord currency"
).split()
EXPORT_SCHEMA = pa.schema([(name, pa.string()) for name in ACCOUNT_COLUMNS + [
    "requested_scope", "expected_receipts", "receipt_status", "source", "response_sha256",
]])


def open_checkpoint(path):
    db = sqlite3.connect(path, timeout=5)
    db.execute("""
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, request_key TEXT NOT NULL, attempted_at TEXT NOT NULL,
            source TEXT NOT NULL, api_status TEXT NOT NULL, state TEXT NOT NULL,
            expected_receipts TEXT NOT NULL, returned_receipts TEXT NOT NULL,
            network_calls INTEGER NOT NULL, response_sha256 TEXT, raw_gzip BLOB
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS by_request ON attempts(request_key, id)")
    return db


def request_key(row):
    return f"bsns_year={row.bsns_year}&corp_code={row.corp_code}&fs_div={row.scope}&reprt_code={row.reprt_code}"


def classify(payload, row):
    code = str(payload.get("status", ""))
    records = payload.get("list")
    if code in NO_DATA:
        return code, "no_data", ""
    if code in STOP:
        return code, STOP[code], ""
    if code != "000" or not isinstance(records, list) or not records:
        return code, "unexpected_response", ""
    if not all(isinstance(item, dict) for item in records):
        return code, "unexpected_response", ""
    returned = {str(item.get("rcept_no") or "") for item in records}
    numbers = "|".join(sorted(returned))
    if any(str(item.get("fs_div") or row.scope) != row.scope
           or str(item.get("corp_code")) != row.corp_code
           or str(item.get("reprt_code")) != row.reprt_code
           or str(item.get("bsns_year")) != str(row.bsns_year) for item in records):
        return code, "response_key_mismatch", numbers
    exact = len(returned) == 1 and returned.issubset(row.expected_receipts.split("|"))
    return code, "listed_receipt_match" if exact else "receipt_mismatch", numbers


def matching_cache(directory, available, row):
    key = request_key(row)
    token = hashlib.sha256(key.encode("ascii")).hexdigest()
    for name in (f"{ENDPOINT}__{token}.json", f"{ENDPOINT}__{key}.json"):
        if name in available:
            try:
                raw = (directory / name).read_bytes()
                payload = json.loads(raw)
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and classify(payload, row)[1] == "listed_receipt_match":
                return raw, payload
    return None


class ResponseCapture:
    """Capture the status dropped by OpenDartReader and bound its only HTTP call."""

    def __init__(self, session):
        self.session = session
        self.calls = 0
        self.raw = None
        self.response = None

    def get(self, url, *, params):
        if self.calls:
            raise RuntimeError("OpenDartReader attempted a second request")
        self.calls += 1
        self.response = self.session.get(url, params=params, timeout=(10, 45), allow_redirects=False)
        self.raw = self.response.content
        if self.response.status_code != 200:
            raise ValueError(f"http_{self.response.status_code}")
        return self.response


def fetch(library, row, key, session):
    import requests

    capture = ResponseCapture(session)
    try:
        # The pinned package's low-level operation skips both the corporate
        # directory download and the public wrapper's implicit CFS/OFS fallback.
        with patch.object(library, "requests", capture), redirect_stdout(io.StringIO()):
            library.finstate_all(key, row.corp_code, int(row.bsns_year),
                                 reprt_code=row.reprt_code, fs_div=row.scope)
        payload = capture.response.json()
        if not isinstance(payload, dict):
            raise ValueError("invalid_json_object")
    except requests.RequestException:
        return capture, ("", "network_error", "")
    except ValueError as exc:
        message = str(exc)
        if message.startswith("http_") and message[5:].isdigit():
            return capture, (message, "http_error", "")
        return capture, ("", "unexpected_response", "")
    return capture, classify(payload, row)


def record(db, request, expected, source, raw, result, calls):
    code, state, receipts = result
    with db:
        db.execute("""
            INSERT INTO attempts (
                request_key, attempted_at, source, api_status, state, expected_receipts,
                returned_receipts, network_calls, response_sha256, raw_gzip
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (request, datetime.now(timezone.utc).isoformat(), source, code, state,
              expected, receipts, calls,
              hashlib.sha256(raw).hexdigest() if raw else None, gzip.compress(raw) if raw else None))


def api_key(budget):
    from importlib.metadata import version

    from dotenv import load_dotenv

    if version("opendartreader") != "0.4.0":
        raise SystemExit("Install the pinned distribution: opendartreader==0.4.0")
    load_dotenv()
    key = os.getenv("DART_API_KEY")
    if budget and not key:
        raise SystemExit("Set DART_API_KEY in the environment or the existing .env file")
    return key


def quota_used_today(db):
    utc_korea = timezone(timedelta(hours=9))
    today = datetime.now(utc_korea).date()
    already_exceeded = db.execute("""
        SELECT attempted_at FROM attempts WHERE state='quota_exceeded' ORDER BY id DESC LIMIT 1
    """).fetchone()
    return bool(already_exceeded and datetime.fromisoformat(
        already_exceeded[0]).astimezone(utc_korea).date() == today)


def collect(db, queue, cache, budget, interval):
    import requests
    from opendartreader import dart_finstate

    key = api_key(budget)
    available = {path.name for path in cache.glob(f"{ENDPOINT}__*.json")}
    done = {request: (state, expected) for request, state, expected in db.execute("""
        SELECT request_key, state, expected_receipts FROM attempts
        WHERE id IN (SELECT max(id) FROM attempts GROUP BY request_key)
    """)}
    count = 0
    next_request = 0.0
    if budget and quota_used_today(db):
        print("Collection paused: DART quota was exceeded today (KST).")
        return
    with requests.Session() as session:
        for row in queue.itertuples(index=False):
            request = request_key(row)
            state, expected = done.get(request, ("", ""))
            if state in TERMINAL and expected == row.expected_receipts:
                continue
            cached = matching_cache(cache, available, row)
            if cached:
                raw, payload = cached
                record(db, request, row.expected_receipts, "step18_cache", raw,
                       classify(payload, row), 0)
                continue
            if count >= budget:
                if budget == 0:
                    continue
                break
            for delay in (*RETRY_DELAYS, None):
                time.sleep(max(0, next_request - time.monotonic()))
                response, result = fetch(dart_finstate, row, key, session)
                count += response.calls
                code, state, _ = result
                raw = response.raw if code == "000" and response.raw and key.encode() not in response.raw else None
                record(db, request, row.expected_receipts, "opendartreader", raw, result, response.calls)
                next_request = time.monotonic() + interval
                if count and count % 100 == 0:
                    print(f"Network requests this run: {count:,}", flush=True)
                retryable = state == "network_error" or (state == "http_error" and code in RETRYABLE_HTTP)
                if not retryable or delay is None or count >= budget:
                    break
                print(f"Transient error: {state} ({code or 'no DART status'}). Retrying in {max(interval, delay):g}s.",
                      flush=True)
                next_request = time.monotonic() + max(interval, delay)
            if result[1] in {*STOP.values(), "network_error", "http_error", "unexpected_response"}:
                print(f"Collection paused: {result[1]} ({result[0] or 'no DART status'})")
                break
    print(f"Network requests this run: {count:,}")


def original_targets(db, output, *, include_older=True):
    targets = pd.read_parquet(output / "receipt_targets.parquet")
    requests = pd.read_parquet(output / "request_queue.parquet")
    requests["request_key"] = [request_key(row) for row in requests.itertuples(index=False)]
    last = pd.read_sql_query("""
        SELECT request_key, state AS api_result, returned_receipts FROM attempts
        WHERE id IN (SELECT max(id) FROM attempts GROUP BY request_key)
    """, db)
    targets = targets.merge(requests[[*REQUEST, "request_key"]], on=REQUEST, how="left",
                            validate="many_to_one").merge(last, on="request_key", how="left",
                                                           validate="many_to_one")
    unmatched = (targets.api_result.isin(["receipt_mismatch", "response_key_mismatch", "no_data"])
                 | (targets.api_result.eq("listed_receipt_match") & targets.receipt.ne(targets.returned_receipts)))
    unmatched |= targets.state.eq("known_older_version")
    if include_older:
        unmatched |= targets.state.isin(["api_unsupported_year", "fiscal_year_unconfirmed"])
    result = targets.loc[unmatched].copy()
    result["api_result"] = result.api_result.fillna(result.state)
    return result.sort_values(["priority", "missing_month_rows"], ascending=[True, False])


def local_originals():
    available = {file.stem for file in DOCS.glob("*.zip") if file.is_file()}
    if DOC_MANIFEST.is_file():
        rows = pd.read_csv(DOC_MANIFEST, dtype={"rcept_no": str})
        for archive, group in rows.loc[rows.kind.eq("document")].groupby("archive"):
            body = DOC_MANIFEST.parent / archive
            if not body.is_file() or body.stat().st_size < 1024:
                continue
            with ZipFile(body) as source:
                available.update(group.loc[group.member.isin(source.namelist()), "rcept_no"])
    return available


def fetch_original(library, receipt, key, session, report_code=None):
    import requests

    capture = ResponseCapture(session)
    try:
        with patch.object(library, "requests", capture), redirect_stdout(io.StringIO()):
            if report_code is None:
                library.document(key, receipt, cache=False)
            else:
                library.finstate_xml(key, receipt, save_as=os.devnull, reprt_code=report_code)
        with ZipFile(io.BytesIO(capture.raw)) as archive:
            if report_code is None:
                from .dart_additional_collection import receipt_documents

                valid = bool(receipt_documents(archive, receipt))
            else:
                valid = any(item.filename.lower().endswith(".xbrl") and item.file_size
                            for item in archive.infolist())
            if not valid or archive.testzip() is not None:
                return capture, ("", "invalid_document_zip", "")
    except requests.RequestException:
        return capture, ("", "network_error", "")
    except (ValueError, BadZipFile, UnicodeError, IndexError, AttributeError):
        if capture.response is not None and capture.response.status_code != 200:
            return capture, (f"http_{capture.response.status_code}", "http_error", "")
        try:
            code = ElementTree.fromstring(capture.raw or b"").findtext("status", default="")
        except ElementTree.ParseError:
            code = ""
        return capture, (code, STOP.get(code, "no_data" if code in NO_DATA else "unexpected_response"), "")
    return capture, ("000", "document_saved" if report_code is None else "xbrl_saved", receipt)


def collect_originals(db, output, budget, interval):
    import requests
    from opendartreader import dart_list

    queue = original_targets(db, output).drop_duplicates("receipt")
    queue.to_parquet(output / "original_receipt_queue.parquet", index=False)
    known = local_originals()
    directory = output / "original_zip"
    no_data = {row[0] for row in db.execute(
        "SELECT expected_receipts FROM attempts WHERE source='opendartreader_document' AND state='no_data'")}
    pending = [receipt for receipt in queue.receipt if receipt not in known | no_data
               and not (directory / f"{receipt}.zip").is_file()]
    print(f"Original receipt targets: {len(queue):,}; pending originals: {len(pending):,}")
    if not budget or not pending:
        return
    key = api_key(budget)
    if quota_used_today(db):
        print("Collection paused: DART quota was exceeded today (KST).")
        return
    directory.mkdir(exist_ok=True)
    count = 0
    with requests.Session() as session:
        for receipt in pending[:budget]:
            if count:
                time.sleep(interval)
            response, result = fetch_original(dart_list, receipt, key, session)
            count += response.calls
            if result[1] == "document_saved":
                path = directory / f"{receipt}.zip"
                staging = path.with_suffix(".tmp")
                staging.write_bytes(response.raw)
                staging.replace(path)
            record(db, f"document:{receipt}", receipt, "opendartreader_document",
                   None, result, response.calls)
            if result[1] not in {"document_saved", "no_data"}:
                print(f"Collection paused: {result[1]} ({result[0] or 'no DART status'})")
                break
    print(f"Network requests this run: {count:,}")


def export_accounts(db, output):
    path = output / "source_accounts.parquet"
    staging = path.with_suffix(".tmp")
    batch = []
    with pq.ParquetWriter(staging, EXPORT_SCHEMA, compression="zstd") as writer:
        selected = db.execute("""
            SELECT request_key, expected_receipts, state, source, response_sha256, raw_gzip FROM attempts
            WHERE api_status='000' AND raw_gzip IS NOT NULL
              AND state IN ('listed_receipt_match', 'receipt_mismatch', 'response_key_mismatch')
              AND id IN (SELECT max(id) FROM attempts GROUP BY request_key) ORDER BY id
        """)
        for request, expected, state, source, digest, raw in selected:
            fields = dict(part.split("=", 1) for part in request.split("&"))
            for row in json.loads(gzip.decompress(raw))["list"]:
                entry = {name: None if row.get(name) is None else str(row[name])
                         for name in ACCOUNT_COLUMNS}
                entry.update(requested_scope=fields["fs_div"], expected_receipts=expected,
                             receipt_status=state, source=source, response_sha256=digest)
                batch.append(entry)
            if len(batch) >= 10_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=EXPORT_SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=EXPORT_SCHEMA))
    staging.replace(path)


def report_status(db, output):
    counts = pd.read_sql_query("""
        SELECT source, state, api_status, count(*) AS attempts, sum(network_calls) AS http_calls
        FROM attempts GROUP BY source, state, api_status ORDER BY source, state, api_status
    """, db)
    counts.to_csv(output / "collection_status.csv", index=False)
    print(counts.to_string(index=False) if not counts.empty else "No collection attempts yet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "collect", "recover", "reuse-local", "originals", "export"])
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--step26", type=Path, default=PIT)
    parser.add_argument("--filings", type=Path, default=FILINGS)
    parser.add_argument("--source-availability", type=Path, default=SOURCE_AVAILABILITY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--max-requests", type=int, default=20)
    parser.add_argument("--max-receipts", type=int, default=250, help="Local original receipts per reuse-local run")
    parser.add_argument("--interval", type=float, default=0.25)
    args = parser.parse_args()
    if args.max_requests < 0 or args.interval < 0 or args.max_receipts < 1:
        parser.error("Request budget and interval must be nonnegative, and max receipts must be positive")
    if args.action == "plan":
        build_plan(args.audit, args.step26, args.filings, args.output, args.source_availability)
        return
    queue = pd.read_parquet(args.output / "request_queue.parquet")
    if queue.duplicated(REQUEST).any():
        raise ValueError("The request queue has duplicate keys")
    with closing(open_checkpoint(args.output / "checkpoint.sqlite3")) as db:
        try:
            if args.action == "collect":
                collect(db, queue, args.cache, args.max_requests, args.interval)
            elif args.action in {"recover", "reuse-local"}:
                from .recover_financial_receipts import recover

                if args.action == "reuse-local":
                    recover(db, args.output, 0, args.interval, local_limit=args.max_receipts)
                else:
                    recover(db, args.output, args.max_requests, args.interval)
            elif args.action == "originals":
                collect_originals(db, args.output, args.max_requests, args.interval)
            else:
                from .financial_gap_pit_inputs import export_pit_api_accounts

                export_accounts(db, args.output)
                export_pit_api_accounts(db, args.output)
        except KeyboardInterrupt:
            print("Collection interrupted. Completed responses remain in the checkpoint.")
        finally:
            report_status(db, args.output)


if __name__ == "__main__":
    main()
