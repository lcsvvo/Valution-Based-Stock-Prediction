"""Collect the fixed STEP 24 receipt cohort and retain verified original ZIPs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from threading import Lock, local
import time
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

import requests

from src.preprocessing.dart_additional_manifest import digest, freeze, pilot_receipts
from src.preprocessing.filing_repair_bundles import read_manifests
from src.quality.filing_archive import atomic_bytes, root_key

ENDPOINT = "https://opendart.fss.or.kr/api/document.xml"
SEOUL = timezone(timedelta(hours=9))
MIN_FREE_BYTES = 2 * 1024**3
RETRIES = 5
PERMANENT = {"013", "014"}
STOP = {"010", "011", "012", "020", "100", "101", "800", "901", "HTTP 401", "HTTP 403", "HTTP 429"}
VERIFIED_STATES = {"zip_verified", "parsed", "validated", "parse_failed", "validation_failed"}
OUTSTANDING_STATES = {"pending", "downloading", "downloaded", "rate_limited", "retry_pending"}


def now():
    return datetime.now(SEOUL).isoformat(timespec="seconds")


def open_checkpoint(path, targets):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS receipts (
            rcept_no TEXT PRIMARY KEY, state TEXT NOT NULL, updated_at TEXT NOT NULL,
            retry_count INTEGER NOT NULL DEFAULT 0, reason TEXT NOT NULL DEFAULT '',
            path TEXT, source TEXT, sha256 TEXT, bytes INTEGER
        );
        CREATE TABLE IF NOT EXISTS events (
            rcept_no TEXT NOT NULL, state TEXT NOT NULL, checked_at TEXT NOT NULL, reason TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY, rcept_no TEXT NOT NULL, requested_at TEXT NOT NULL, result TEXT
        );
        CREATE INDEX IF NOT EXISTS requests_by_time ON requests(requested_at);
        CREATE INDEX IF NOT EXISTS requests_429 ON requests(id) WHERE result GLOB 'HTTP 429*';
    """)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            existing = {row[0] for row in db.execute("SELECT rcept_no FROM receipts")}
            if existing and existing != set(targets):
                raise ValueError("checkpoint and fixed receipt keys differ")
            if not existing:
                db.executemany("INSERT INTO receipts (rcept_no,state,updated_at) VALUES (?,'pending',?)",
                               ((number, now()) for number in targets))
    except BaseException:
        db.close()
        raise
    return db


def update(db, number, state, reason="", *, path=None, source=None, hash_=None, size=None, retry=0):
    checked = now()
    with db:
        db.execute("""UPDATE receipts SET state=?,updated_at=?,reason=?,retry_count=retry_count+?,
            path=COALESCE(?,path),source=COALESCE(?,source),sha256=COALESCE(?,sha256),
            bytes=COALESCE(?,bytes) WHERE rcept_no=?""",
                   (state, checked, reason, retry, str(path) if path else None, source, hash_, size, number))
        db.execute("INSERT INTO events VALUES (?,?,?,?)", (number, state, checked, reason))


def receipt_documents(archive, receipt):
    pattern = re.compile(rf"{re.escape(receipt)}(?:_[0-9]+)?\.xml", re.I)
    documents = [entry.filename for entry in archive.infolist() if not entry.is_dir() and entry.file_size > 0
                 and pattern.fullmatch(entry.filename.rsplit("/", 1)[-1])]
    names = [name.rsplit("/", 1)[-1].lower() for name in documents]
    if not documents or len(names) != len(set(names)):
        raise ValueError("archive receipt or CRC check failed")
    main = [path for path, name in zip(documents, names) if name == receipt + ".xml"]
    return main or sorted(documents)


def verify(path, receipt):
    with ZipFile(path) as archive:
        receipt_documents(archive, receipt)
        if archive.testzip() is not None:
            raise ValueError("archive receipt or CRC check failed")
    return digest(path), path.stat().st_size


def retry_file_access(operation):
    for attempt in range(9):
        try:
            return operation()
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.1 * 2**attempt, 1))


def stable_bytes(path, data):
    return retry_file_access(lambda: atomic_bytes(path, data))


def locate_cache(roots, bundles, targets):
    cached = {}
    for root in roots:
        for path in root.rglob("*.zip"):
            if path.stem in targets:
                cached.setdefault(path.stem, []).append((path, None))
    for root in bundles:
        metadata, members = read_manifests(root)
        for name, files in members.items():
            path = root / name
            matching = [member for member in files if member.startswith("document/")
                        and member.endswith(".zip") and Path(member).stem in targets]
            if not matching or not path.is_file() or path.stat().st_size != metadata[name][0]:
                continue
            if digest(path) != metadata[name][1]:
                raise ValueError(f"bundle hash mismatch for {name}")
            for member in matching:
                cached.setdefault(Path(member).stem, []).append((path, member))
    return cached


def quarantine(part, folder, reason):
    if part.exists() and part.stat().st_size:
        part.replace(folder / f"{part.stem}.{time.time_ns()}.{reason}.part")


class Collector:
    def __init__(self, root, db, env, budget, cadence, *, request_db=None, schedule=None):
        self.root, self.db, self.env = root, db, env
        self.budget, self.cadence = budget, cadence
        self.key = None
        self.request_db = request_db if request_db is not None else db
        self.schedule = schedule if schedule is not None else RequestSchedule()

    def request(self, number, part, *, endpoint=ENDPOINT, parameters=None, validator=verify):
        request_db = self.request_db
        if self.key is None:
            self.key = os.environ.get("DART_API_KEY") or os.environ.get("OPENDART_API_KEY") or root_key(self.env)
            if re.fullmatch(r"[a-fA-F0-9]{40}", self.key) is None:
                raise ValueError("OpenDART key format is invalid")
        request_id, paused = self.schedule.reserve(request_db, number, self.budget, self.cadence)
        if paused:
            return paused
        result = "unknown"
        try:
            arguments = {"rcept_no": number} if validator is not None else {}
            params = {"crtfc_key": self.key, **arguments, **(parameters or {})}
            with self.schedule.session().get(endpoint, params=params, stream=True, timeout=(10, 25),
                                             allow_redirects=False) as response:
                if response.status_code != 200:
                    raise requests.HTTPError(response=response)
                with part.open("wb") as stream:
                    for chunk in response.iter_content(128 * 1024):
                        stream.write(chunk)
            if validator is None:
                try:
                    status = json.loads(part.read_bytes()).get("status")
                    result = status if re.fullmatch(r"\d{3}", status or "") else "invalid_response"
                except (AttributeError, ValueError, UnicodeError, TypeError):
                    result = "invalid_response"
            else:
                with part.open("rb") as stream:
                    data = stream.read(65536)
                try:
                    if data.startswith(b"PK"):
                        validator(part, number)
                        result = "000"
                    else:
                        report = ET.fromstring(data).findtext("status")
                        result = report if re.fullmatch(r"\d{3}", report or "") else "invalid_response"
                except (BadZipFile, ValueError, ET.ParseError, RuntimeError):
                    result = "invalid_zip" if data.startswith(b"PK") else "invalid_response"
        except requests.HTTPError as error:
            status = error.response.status_code
            result = f"HTTP {status}"
            if status == 429:
                retry_after = error.response.headers.get("Retry-After", "")
                try:
                    delay = int(retry_after) if retry_after.isdecimal() else int(
                        (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    delay = 60
                result += f"; retry_after_seconds={max(0, delay)}"
        except (requests.RequestException, TimeoutError, ConnectionError, OSError) as error:
            result = type(error).__name__
        if result.split(";", 1)[0] in STOP:
            self.schedule.pause(result)
        with request_db:
            request_db.execute("UPDATE requests SET result=? WHERE id=?", (result, request_id))
        return result

    def collect(self, number, candidates):
        target = self.root / "raw_zip" / (number + ".zip")
        part = target.with_suffix(".part")
        folder = self.root / "quarantine"
        prior = self.db.execute("SELECT * FROM receipts WHERE rcept_no=?", (number,)).fetchone()
        if part.exists() and not target.exists():
            try:
                hash_, size = verify(part, number)
            except (BadZipFile, OSError, ValueError, RuntimeError):
                quarantine(part, folder, "interrupted")
            else:
                part.replace(target)
                source = "download" if prior["state"] in {"downloading", "downloaded"} else "cache"
                update(self.db, number, "zip_verified", path=target, source=source, hash_=hash_, size=size)
                return None
        if target.exists():
            try:
                size = target.stat().st_size
                if prior["state"] in VERIFIED_STATES and prior["sha256"]:
                    if size != prior["bytes"]:
                        raise ValueError("checkpoint size differs from local ZIP")
                    hash_ = digest(target)
                    if hash_ == prior["sha256"]:
                        return None
                    raise ValueError("checkpoint hash differs from local ZIP")
                hash_, size = verify(target, number)
            except (BadZipFile, OSError, ValueError, RuntimeError):
                target.replace(folder / f"{number}.{time.time_ns()}.invalid.zip")
            else:
                if prior["state"] not in {"zip_verified", "parsed", "validated", "parse_failed", "validation_failed"}:
                    source = prior["source"] or ("download" if prior["state"] in {"downloading", "downloaded"} else "local")
                    update(self.db, number, "zip_verified", path=target, source=source, hash_=hash_, size=size)
                return None
        for path, member in candidates:
            try:
                if member is None:
                    shutil.copyfile(path, part)
                else:
                    with ZipFile(path) as bundle, bundle.open(member) as source, part.open("wb") as out:
                        shutil.copyfileobj(source, out)
                hash_, size = verify(part, number)
            except (BadZipFile, OSError, ValueError, RuntimeError):
                quarantine(part, folder, "invalid_cache")
                continue
            part.replace(target)
            update(self.db, number, "zip_verified", path=target, source="cache", hash_=hash_, size=size)
            return None
        if prior["reason"] == "invalid_zip":
            for preserved in sorted(folder.glob(f"{number}.*.invalid_response.part"), reverse=True):
                try:
                    hash_, size = verify(preserved, number)
                except (BadZipFile, OSError, ValueError, RuntimeError):
                    continue
                shutil.copyfile(preserved, part)
                part.replace(target)
                update(self.db, number, "zip_verified", path=target, source="download", hash_=hash_, size=size)
                return None
        if prior["state"] == "permanent_unavailable":
            return None
        if prior["state"] in {"zip_verified", "parsed", "validated", "parse_failed", "validation_failed"}:
            update(self.db, number, "retry_pending", "archive_missing_or_damaged")
        if shutil.disk_usage(self.root).free < MIN_FREE_BYTES:
            return "disk_space"
        for attempt in range(RETRIES + 1):
            update(self.db, number, "downloading", retry=int(attempt > 0 or prior["state"] == "retry_pending"))
            result = self.request(number, part)
            status = result.split(";", 1)[0]
            if status == "000":
                hash_, size = verify(part, number)
                update(self.db, number, "downloaded")
                part.replace(target)
                update(self.db, number, "zip_verified", path=target, source="download", hash_=hash_, size=size)
                return None
            if status == "invalid_zip":
                quarantine(part, folder, "invalid_response")
            else:
                part.unlink(missing_ok=True)
            if status in PERMANENT:
                update(self.db, number, "permanent_unavailable", status)
                return None
            if status in STOP or status == "daily_budget":
                state = "rate_limited" if status in {"020", "HTTP 429", "daily_budget"} else "retry_pending"
                update(self.db, number, state, result)
                return result
            update(self.db, number, "retry_pending", result)
            if attempt < RETRIES:
                time.sleep(2 ** attempt)
        return None


class RequestSchedule:
    """Serialize request starts across workers, while allowing two in-flight requests."""

    def __init__(self):
        self.lock = Lock()
        self.local = local()
        self.next_call = 0.0
        self.reason = None

    def session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def reserve(self, db, number, budget, cadence):
        with self.lock:
            if self.reason:
                return None, self.reason
            day = datetime.now(SEOUL).date()
            used = db.execute("SELECT count(*) FROM requests WHERE requested_at>=? AND requested_at<?",
                              (str(day), str(day + timedelta(days=1)))).fetchone()[0]
            if used >= budget:
                self.reason = "daily_budget"
                return None, self.reason
            last = db.execute("SELECT requested_at,result FROM requests WHERE result GLOB 'HTTP 429*' ORDER BY id DESC LIMIT 1").fetchone()
            if last:
                delay = re.search(r"retry_after_seconds=(\d+)", last[1])
                wait = max(60, int(delay[1])) if delay else 60
                if datetime.now(SEOUL) < datetime.fromisoformat(last[0]) + timedelta(seconds=wait):
                    self.reason = last[1]
                    return None, self.reason
            time.sleep(max(0, self.next_call - time.monotonic()))
            with db:
                request_id = db.execute("INSERT INTO requests (rcept_no,requested_at) VALUES (?,?)", (number, now())).lastrowid
            self.next_call = time.monotonic() + cadence
            return request_id, None

    def pause(self, reason):
        with self.lock:
            self.reason = self.reason or reason


def snapshot(db, root, reason=None):
    rows = [dict(row) for row in db.execute("SELECT * FROM receipts ORDER BY rcept_no")]
    for filename, subset in (("receipt_status.csv", rows), ("zip_sha256.csv", [r for r in rows if r["sha256"]]),
                             ("unresolved.csv", [r for r in rows if r["state"] != "validated"])):
        path = root / "manifests" / filename
        part = path.with_suffix(".part")
        with part.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(subset)
        retry_file_access(lambda: part.replace(path))
    states = Counter(row["state"] for row in rows)
    verified = [row for row in rows if row["state"] in {"zip_verified", "parsed", "validated", "parse_failed", "validation_failed"}]
    summary = {"fixed_targets": len(rows), "states": dict(states), "cache_reused": sum(r["source"] == "cache" for r in verified),
               "new_zip": sum(r["source"] == "download" for r in verified), "zip_verified": len(verified),
               "archive_bytes": sum(r["bytes"] for r in verified), "api_requests": db.execute("SELECT count(*) FROM requests").fetchone()[0],
               "checkpoint_at": now(), "paused_reason": reason}
    stable_bytes(root / "manifests" / "progress.json", (json.dumps(summary, indent=2) + "\n").encode())
    return summary


def collect(args):
    for name in ("raw_zip", "quarantine", "checkpoints", "manifests", "logs"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    config = json.loads(args.study_config.read_text(encoding="utf-8"))
    targets = freeze(args.candidates, args.output / "manifests", args.receipts, args.api_cache, config)
    pilot = pilot_receipts(targets)
    atomic_bytes(args.output / "manifests" / "pilot.json", (json.dumps(pilot, indent=2) + "\n").encode())
    keys = sorted(set(targets.rcept_no))
    database = args.output / "checkpoints" / "receipts.sqlite3"
    with closing(open_checkpoint(database, keys)) as db:
        if args.mode == "prepare":
            print(json.dumps(snapshot(db, args.output)), flush=True)
            return 0
        selected = pilot if args.mode == "pilot" else keys
        if args.mode == "collect":
            states = dict(db.execute("SELECT rcept_no,state FROM receipts"))
            selected = sorted(selected, key=lambda number: states[number] not in OUTSTANDING_STATES)
        cache = locate_cache(args.cache, args.bundles, set(selected))
        workers = getattr(args, "download_workers", 1) if args.mode == "collect" else 1
        schedule = RequestSchedule()
        collector = Collector(args.output, db, args.env, args.budget, args.cadence, schedule=schedule)
        remaining_keys = set(selected)
        initial = sum(row["rcept_no"] in remaining_keys and row["state"] in OUTSTANDING_STATES
                      for row in db.execute("SELECT rcept_no,state FROM receipts"))
        start, reason = time.monotonic(), None
        def work(number):
            with closing(sqlite3.connect(database, timeout=30)) as local:
                local.row_factory = sqlite3.Row
                worker = Collector(args.output, local, args.env, args.budget, args.cadence, schedule=schedule)
                return worker.collect(number, cache.get(number, ()))

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for offset in range(0, len(selected), 100):
                    group = selected[offset:offset + 100]
                    if workers == 1:
                        for number in group:
                            reason = collector.collect(number, cache.get(number, ()))
                            if reason:
                                break
                    else:
                        results = pool.map(work, group)
                        reason = next((pause for pause in list(results) if pause), None)
                    index = offset + len(group)
                    summary = snapshot(db, args.output, reason)
                    outstanding = sum(row["rcept_no"] in remaining_keys and row["state"] in OUTSTANDING_STATES
                                      for row in db.execute("SELECT rcept_no,state FROM receipts"))
                    completed = initial - outstanding
                    pace = completed / max(time.monotonic() - start, 0.001)
                    eta = round(outstanding / pace) if completed >= 25 else None
                    print(json.dumps(dict(summary, inspected_this_run=index, resolved_this_run=completed,
                                          per_second=round(pace, 2), estimated_seconds=eta)), flush=True)
                    if reason:
                        return 2
        finally:
            snapshot(db, args.output, reason)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "pilot", "collect"])
    for name in ("output", "candidates", "receipts", "api-cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--study-config", type=Path, default=Path("config/24_synchrony_relative_valuation.json"))
    parser.add_argument("--env", type=Path)
    parser.add_argument("--cache", type=Path, action="append", default=[])
    parser.add_argument("--bundles", type=Path, action="append", default=[])
    parser.add_argument("--budget", type=int, default=17000)
    parser.add_argument("--cadence", type=float, default=0.25)
    parser.add_argument("--download-workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not 0 < args.budget <= 20000 or not args.cadence >= 0.125:
        parser.error("invalid API budget or request interval")
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
