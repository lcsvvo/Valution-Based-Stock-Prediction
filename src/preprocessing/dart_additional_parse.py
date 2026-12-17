"""Parse verified DART ZIPs in bounded batches while collection continues."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from itertools import islice
import json
from pathlib import Path
import sqlite3
import time
from zipfile import BadZipFile

from lxml import etree
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.preprocessing.dart_additional_collection import now, snapshot, stable_bytes, update
from src.preprocessing.dart_additional_facts import PARSER_VERSION, parse_document
from src.preprocessing.dart_additional_manifest import digest

IDENTITY = ["corp_code", "stock_code", "rcept_no", "receipt_date", "available_on", "bsns_year", "reprt_code",
            "source_document", "source_sha256", "parser_version"]
FIELDS = ["fs_div", "normalized_account", "period_start", "period_end", "normalized_amount", "currency",
          "account_id", "account_nm", "source_unit", "source_table", "source_location", "validation_status"]
EXTRA = ["sj_div", "account_detail", "period_type", "value_role", "raw_amount", "scale"]
TYPES = {key: pa.date32() for key in ("receipt_date", "available_on", "period_start", "period_end")}
TYPES.update(bsns_year=pa.int16(), scale=pa.int64())
LONG_SCHEMA = pa.schema([(key, TYPES.get(key, pa.string())) for key in IDENTITY + FIELDS + EXTRA])
CORE_SCHEMA = pa.schema([(key, TYPES.get(key, pa.string())) for key in IDENTITY + FIELDS + ["precision_unit"]])
ARCHIVE_STATES = ("zip_verified", "parsed", "validated", "parse_failed", "validation_failed")


def parse_job(job):
    number, path, checksum, metadata = job
    try:
        if digest(Path(path)) != checksum:
            raise ValueError("archive hash mismatch")
        full, core, findings = parse_document(path, metadata, checksum)
    except (OSError, ValueError, BadZipFile, KeyError, etree.XMLSyntaxError, RuntimeError) as error:
        return number, checksum, [], [], "parse_failed", type(error).__name__, {}
    targets = [findings["scopes"][scope] for scope in metadata["scopes"]]
    if any(row["conflicting"] for row in targets):
        state, reason = "validation_failed", "balance_total_conflict"
    elif targets and all(row["assets"] and row["liabilities"] for row in targets):
        state, reason = "validated", ""
    elif full or core:
        state, reason = "parsed", "core_balance_accounts_unavailable"
    else:
        state, reason = "parse_failed", "no_statement_facts"
    return number, checksum, full, core, state, reason, findings


def parse_checkpoint(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS batches (
            id INTEGER PRIMARY KEY, long_path TEXT NOT NULL, core_path TEXT NOT NULL,
            long_sha TEXT NOT NULL, core_sha TEXT NOT NULL, parser_version TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS parsed (
            rcept_no TEXT PRIMARY KEY, zip_sha TEXT NOT NULL, batch_id INTEGER NOT NULL,
            state TEXT NOT NULL, reason TEXT NOT NULL, findings TEXT NOT NULL, parsed_at TEXT NOT NULL,
            long_rows INTEGER NOT NULL, core_rows INTEGER NOT NULL
        );
    """)
    return db


def verify_prior(db, directory):
    invalid = []
    for batch in db.execute("SELECT * FROM batches"):
        paths = [directory / batch["long_path"], directory / batch["core_path"]]
        if (batch["parser_version"] != PARSER_VERSION or
            any(not path.is_file() or digest(path) != batch[f"{kind}_sha"]
                for kind, path in zip(("long", "core"), paths))):
            invalid.append((batch["id"],))
    with db:
        db.executemany("DELETE FROM parsed WHERE batch_id=?", invalid)
        db.executemany("DELETE FROM batches WHERE id=?", invalid)


def store_batch(db, directory, output):
    batch_id = db.execute("SELECT coalesce(max(id),0)+1 FROM batches").fetchone()[0]
    paths = [directory / kind / f"batch_{batch_id:05}.parquet" for kind in ("long", "core")]
    rows = [[], []]
    states = []
    for number, checksum, full, core, state, reason, findings in output:
        rows[0].extend(full)
        rows[1].extend(core)
        states.append((number, checksum, batch_id, state, reason, json.dumps(findings, ensure_ascii=False), now(),
                       len(full), len(core)))
    for path, items, schema in zip(paths, rows, (LONG_SCHEMA, CORE_SCHEMA)):
        part = path.with_suffix(".part")
        pq.write_table(pa.Table.from_pylist(items, schema=schema), part, compression="zstd")
        if pq.ParquetFile(part).metadata.num_rows != len(items):
            raise ValueError("Parquet row count mismatch")
        part.replace(path)
    with db:
        db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?)",
                   (batch_id, *(p.relative_to(directory).as_posix() for p in paths), *(digest(p) for p in paths), PARSER_VERSION))
        db.executemany("INSERT OR REPLACE INTO parsed VALUES (?,?,?,?,?,?,?,?,?)", states)


def metadata_by_receipt(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {number: rows.iloc[0].to_dict() | {"scopes": sorted(rows.fs_div.unique())}
            for number, rows in frame.groupby("rcept_no", sort=False)}


def seal(db, collected, root):
    rows = [dict(row) for row in db.execute("SELECT * FROM parsed ORDER BY rcept_no")]
    valid = []
    for row in rows:
        prior = collected.execute("SELECT state,sha256 FROM receipts WHERE rcept_no=?", (row["rcept_no"],)).fetchone()
        if prior is None or prior["state"] not in ARCHIVE_STATES or prior["sha256"] != row["zip_sha"]:
            continue
        valid.append(row)
        if prior["state"] != row["state"]:
            update(collected, row["rcept_no"], row["state"], row["reason"])
    manifests = root / "manifests"
    report = pd.DataFrame(valid, columns=list(rows[0]) if rows else ["rcept_no", "state", "reason"])
    stable_bytes(manifests / "parse_status.csv", report.to_csv(index=False, lineterminator="\n").encode())
    batches = [dict(row) for row in db.execute("SELECT * FROM batches ORDER BY id")]
    counts = Counter(row["state"] for row in valid)
    summary = dict(receipts=len(valid), states=dict(counts), long_rows=sum(row["long_rows"] for row in valid),
                   core_rows=sum(row["core_rows"] for row in valid), parser_version=PARSER_VERSION,
                   batch_count=len(batches), checkpoint_at=now())
    for n, payload in [("parse_batches.json", {"batches": batches}), ("parse_progress.json", summary)]:
        stable_bytes(manifests / n, (json.dumps(payload, indent=2) + "\n").encode())
    print(json.dumps(summary), flush=True)


def run(root, workers, batch_size, pilot, watch):
    directory = root / "parsed_financials"
    for kind in ("long", "core"):
        (directory / kind).mkdir(parents=True, exist_ok=True)
    (root / "source_evidence").mkdir(exist_ok=True)
    targets = metadata_by_receipt(root / "manifests" / "targets.csv")
    selected = set(json.loads((root / "manifests" / "pilot.json").read_text())) if pilot else set(targets)
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with (executor as pool, closing(parse_checkpoint(root / "checkpoints" / "parsing.sqlite3")) as parsed,
          closing(sqlite3.connect(root / "checkpoints" / "receipts.sqlite3")) as collected):
        collected.row_factory = sqlite3.Row
        verify_prior(parsed, directory)
        done = dict(parsed.execute("SELECT rcept_no,zip_sha FROM parsed"))
        while True:
            verified = list(collected.execute("SELECT rcept_no,path,sha256,state FROM receipts WHERE sha256 IS NOT NULL"))
            jobs = ((number, path, checksum, targets[number]) for number, path, checksum, state in verified
                    if state in ARCHIVE_STATES and number in selected and done.get(number) != checksum)
            while block := list(islice(jobs, batch_size)):
                results = list(pool.map(parse_job, block, chunksize=2) if pool else map(parse_job, block))
                store_batch(parsed, directory, results)
                done.update((number, checksum) for number, checksum, *_ in results)
                if len(done) % (batch_size * 4) < len(block):
                    print(f"Parsed {len(done):,} verified originals", flush=True)
            seal(parsed, collected, root)
            status_path = root / "manifests" / "progress.json"
            progress = json.loads(status_path.read_text()) if status_path.is_file() else {}
            states = progress.get("states", {})
            if not watch or progress.get("paused_reason") or not (states.get("pending") or states.get("downloading")):
                if not watch:
                    snapshot(collected, root, progress.get("paused_reason"))
                return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.pilot and args.watch:
        parser.error("invalid batch size or incompatible pilot and watch modes")
    run(args.output, args.workers, args.batch_size, args.pilot, args.watch)


if __name__ == "__main__":
    main()
