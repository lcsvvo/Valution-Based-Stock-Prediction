"""Try exact-receipt XBRL for originals that are unavailable or lack core evidence."""

import argparse
from contextlib import closing, nullcontext
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
import shutil
import sqlite3
import time
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree

from src.preprocessing.dart_additional_collection import Collector, MIN_FREE_BYTES, PERMANENT, RETRIES, STOP, now, quarantine
from src.preprocessing.dart_additional_facts import PARSER_VERSION, account_name, duration_role, qualify
from src.preprocessing.dart_additional_manifest import digest
from src.preprocessing.dart_additional_parse import CORE_SCHEMA, LONG_SCHEMA, metadata_by_receipt
from src.preprocessing.filing_facts import ParserDiagnostics, currency_units, korean_labels, statement_context, xbrl_facts, xbrl_xml

ENDPOINT = "https://opendart.fss.or.kr/api/fnlttXbrl.xml"
TARGET_STATES = ("permanent_unavailable", "parsed", "parse_failed", "validation_failed")


def verify_xbrl(path, _receipt):
    with ZipFile(path) as archive:
        if (not any(n.filename.lower().endswith(".xbrl") and n.file_size for n in archive.infolist()) or
                archive.testzip() is not None):
            raise ValueError("invalid XBRL archive or CRC failure")
    return digest(path), path.stat().st_size


def obtain(client, number, metadata, target, cache):
    part = target.with_suffix(".part")
    quarantine_dir = client.root / "quarantine"
    for path in (target, part, *(root / f"{number}.zip" for root in cache)):
        if not path.is_file():
            continue
        try:
            checksum, _ = verify_xbrl(path, number)
        except (BadZipFile, OSError, ValueError, RuntimeError):
            if path in {target, part}:
                quarantine(path, quarantine_dir, "invalid_xbrl")
            continue
        if path == part:
            part.replace(target)
        elif path != target:
            shutil.copyfile(path, part)
            part.replace(target)
        return checksum, "000", "cache"
    if shutil.disk_usage(client.root).free < MIN_FREE_BYTES:
        return None, "disk_space", ""
    for attempt in range(RETRIES + 1):
        result = client.request(number, part, endpoint=ENDPOINT, parameters={"reprt_code": metadata["report_code"]},
                                validator=verify_xbrl)
        status = result.split(";", 1)[0]
        if status == "000":
            checksum, _ = verify_xbrl(part, number)
            part.replace(target)
            return checksum, result, "download"
        if status == "invalid_zip":
            quarantine(part, quarantine_dir, "invalid_xbrl")
        else:
            part.unlink(missing_ok=True)
        if status in PERMANENT | STOP | {"daily_budget"}:
            return None, result, ""
        if attempt < RETRIES:
            time.sleep(2 ** attempt)
    return None, result, ""


def parse(path, metadata, checksum, document_state):
    report_end = date.fromisoformat(metadata["period_end"])
    audit = ParserDiagnostics(include_balance_totals=True)
    facts = xbrl_facts(path, metadata["corp_code"], report_end, diagnostics=audit, include_components=True)
    identity = dict(corp_code=metadata["corp_code"], stock_code=metadata["stock_code"], rcept_no=metadata["rcept_no"],
                    receipt_date=date.fromisoformat(metadata["receipt_date"]),
                    available_on=date.fromisoformat(metadata["available_on"]), bsns_year=int(metadata["fiscal_year"]),
                    reprt_code=metadata["report_code"], source_document="", source_sha256=checksum,
                    parser_version=PARSER_VERSION + "-xbrl")
    facts, summary = qualify(facts, identity, report_end, metadata["scopes"], audit)
    for fact in facts:
        fact["source_document"] = fact["source_location"].split(":", 1)[0]
        if document_state == "validation_failed":
            fact["validation_status"] = "original_conflict_unresolved"
    return facts, list(all_xbrl_facts(path, identity, report_end)), any(
        row["assets"] and row["liabilities"] for row in summary["scopes"].values())


def all_xbrl_facts(path, identity, report_end):
    """Retain every reported numeric XBRL context, including unresolved dimensions."""
    with ZipFile(path) as zipped:
        labels = korean_labels(zipped)
        for member in sorted(zipped.namelist()):
            if not member.lower().endswith(".xbrl"):
                continue
            root = xbrl_xml(zipped.read(member))
            contexts = {node.get("id"): node for node in root.findall("{*}context")}
            units = currency_units(root)
            for fact in root:
                if not isinstance(fact.tag, str) or not fact.get("contextRef") or not fact.get("unitRef") or not fact.text:
                    continue
                raw_amount = fact.text.strip()
                try:
                    amount = Decimal(raw_amount)
                except InvalidOperation:
                    continue
                if not amount.is_finite():
                    continue
                local = etree.QName(fact).localname
                account = f"{fact.prefix}:{local}" if fact.prefix else local
                names = sorted(labels.get(local, ()))
                label = names[0] if len(names) == 1 else local
                context = contexts.get(fact.get("contextRef"))
                scope = start = end = None
                details = []
                if context is not None:
                    verified = statement_context(context, identity["corp_code"])
                    if verified:
                        scope, _, start, end = verified
                    details = [f"{node.get('dimension', '')}={node.text or ''}" for node in context.iter("{*}explicitMember")]
                currency = units.get(fact.get("unitRef"))
                period_type, role = duration_role(start, end, report_end, [(start, end)]) if end else (None, None)
                kind = "BS" if end and not start else None
                metric = account_name(account, label, scope, kind) if scope else None
                yield identity | dict(fs_div=scope, sj_div=kind, account_id=account, account_nm=label,
                                      normalized_account=metric, account_detail=" | ".join(details), period_start=start,
                                      period_end=end, period_type=period_type, value_role=role, raw_amount=raw_amount,
                                      normalized_amount=str(amount), currency=currency, scale=1, source_document=member,
                                      source_unit=fact.get("unitRef"), source_table=fact.get("contextRef"),
                                      source_location=f"line {fact.sourceline} {account}",
                                      validation_status="parsed_xbrl_context" if scope and currency else "unresolved_xbrl_context")


def run(root, env, cache, budget, cadence, *, statuses=TARGET_STATES, request_db_path=None):
    metadata = metadata_by_receipt(root / "manifests" / "targets.csv")
    archives = root / "raw_xbrl"
    archives.mkdir(exist_ok=True)
    core = root / "parsed_financials" / "fallback_core"
    core.mkdir(parents=True, exist_ok=True)
    long = root / "parsed_financials" / "fallback_long"
    long.mkdir(exist_ok=True)
    status_path = root / "manifests" / "xbrl_status.csv"
    requests_db = closing(sqlite3.connect(request_db_path)) if request_db_path else nullcontext()
    with closing(sqlite3.connect(root / "checkpoints" / "receipts.sqlite3")) as db, requests_db as shared:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS xbrl_results (
                rcept_no TEXT PRIMARY KEY, original_state TEXT NOT NULL, status TEXT NOT NULL, reason TEXT,
                zip_sha TEXT, core_sha TEXT, source TEXT, fact_rows INTEGER, updated_at TEXT NOT NULL
            );
        """)
        markers = ",".join("?" for _ in statuses)
        targets = list(db.execute(f"SELECT rcept_no,state FROM receipts WHERE state IN ({markers}) ORDER BY rcept_no", statuses))
        prior = {row[0]: row for row in db.execute("SELECT * FROM xbrl_results")}
        client = Collector(root, db, env, budget, cadence, request_db=shared)
        for index, (number, state) in enumerate(targets, 1):
            target = archives / f"{number}.zip"
            output = core / f"{number}.parquet"
            long_output = long / output.name
            previous = prior.get(number)
            if previous and (previous[2] == "unavailable" or
                             previous[4] and previous[5] and target.is_file() and output.is_file() and long_output.is_file()
                             and digest(target) == previous[4] and digest(output) == previous[5]):
                continue
            checksum, result, source = obtain(client, number, metadata[number], target, cache)
            core_sha, records, all_facts = None, [], []
            status = "unavailable" if result in PERMANENT else "retry_pending"
            if checksum:
                try:
                    records, all_facts, has_balance = parse(target, metadata[number], checksum, state)
                    status = "recovered" if has_balance and state != "validation_failed" else "parsed_without_adoptable_balance"
                except (BadZipFile, ValueError, RuntimeError, etree.XMLSyntaxError, OSError) as error:
                    status, result = "parse_failed", type(error).__name__
                part = output.with_suffix(".part")
                pq.write_table(pa.Table.from_pylist(records, schema=CORE_SCHEMA), part, compression="zstd")
                part.replace(output)
                pq.write_table(pa.Table.from_pylist(all_facts, schema=LONG_SCHEMA), long_output.with_suffix(".part"), compression="zstd")
                long_output.with_suffix(".part").replace(long_output)
                core_sha = digest(output)
            with db:
                db.execute("INSERT OR REPLACE INTO xbrl_results VALUES (?,?,?,?,?,?,?,?,?)",
                           (number, state, status, result, checksum, core_sha, source, len(records), now()))
            if index % 50 == 0 or index == len(targets):
                print(f"XBRL checks {index:,}/{len(targets):,}", flush=True)
            if result.split(";", 1)[0] in STOP | {"daily_budget", "disk_space"}:
                pd.read_sql_query("SELECT * FROM xbrl_results ORDER BY rcept_no", db).to_csv(status_path, index=False)
                return result
        pd.read_sql_query("SELECT * FROM xbrl_results ORDER BY rcept_no", db).to_csv(status_path, index=False)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--cache", type=Path, action="append", default=[])
    parser.add_argument("--budget", type=int, default=17000)
    parser.add_argument("--cadence", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.budget <= 20000 or not args.cadence >= 0.125:
        parser.error("invalid API budget or request interval")
    result = run(args.output, args.env, args.cache, args.budget, args.cadence)
    if result:
        print(f"XBRL fallback paused: {result}", flush=True)
    return 2 if result else 0


if __name__ == "__main__":
    raise SystemExit(main())
