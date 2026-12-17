"""Fill STEP 26 quarterly financial gaps with receipt-specific OpenDART evidence."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from zipfile import BadZipFile, ZipFile

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from lxml import etree

STAGE = "quarterly_financial_supplement"
STEP26 = Path("data/processed/26_valuation_research_preprocessing")
STEP24 = Path("data/processed/24_dart_additional_collection/integration")
STEP10 = Path("data/processed/filing_and_valuation/10_filing_financials")
MONTH = ["dt", "market", "code"]
VERSION = ["corp_code", "rcept_no", "scope", "period_end", "receipt_date", "available_on"]
METRICS = ("revenue_q", "operating_income_q", "equity")
SCOPES = ("CFS", "OFS")
REPORTS = ("11013", "11012", "11014", "11011")
EQUITY = dict(CFS="parent_attributable_equity", OFS="separate_total_equity")
ACCOUNT = {"revenue": "revenue_q", "operating_income": "operating_income_q",
           "parent_equity": "equity", "separate_equity": "equity"}
WINDOW = 24
FIRST = 2008
LAST = 2026
KST = timezone(timedelta(hours=9))
HISTORY_FIELDS = VERSION + [
    "stock_code", "original_receipt", "receipt_version", "ordering_end", "fiscal_year",
    "report_code", "version_verified", "max_input_available_date", "currency", "equity_definition",
    *METRICS, *(m + "_currency" for m in METRICS),
]
MONTH_FIELDS = MONTH + [
    "corp_code", "receipt", "original_receipt", "receipt_version", "period_end", "receipt_date",
    "financial_available_on", "scope", "currency", "source_input_available_on", "issuer_timing_ok",
    "financial_timing_ok", "equity_definition", *METRICS, *(m + "_currency" for m in METRICS),
]
FACT_FIELDS = [
    "corp_code", "rcept_no", "source_receipt", "receipt_date", "source_receipt_date", "available_date",
    "available_on", "source_available_on", "report_period_end", "source_report_period_end", "report_code",
    "reprt_code", "fs_div", "source_scope", "metric", "normalized_account", "start", "source_start",
    "period_start", "end", "source_end", "period_end", "amount", "normalized_amount", "currency",
    "precision_unit", "validation_status", "source_check", "source_location", "source_reference", "reference",
]
CACHE_NAMES = ("json", "_raw", "dart", "cache", "raw_zip", "archives", "document", "checkpoints")


def day(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    value = str(value)[:10]
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def digits(value, width):
    value = str(value).strip().upper().removesuffix(".0")
    if width == 6 and re.fullmatch(r"[0-9A-Z]{6}", value):
        return value
    return value.zfill(width) if value.isascii() and value.isdigit() and len(value) <= width else ""


def receipt(value):
    value = str(value)
    return value if re.fullmatch(r"[0-9]{14}", value) and day(value[:8]) else ""


def money(value):
    try:
        amount = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation:
        return None
    if amount.is_finite() and abs(amount) < 10**18 and amount == amount.to_integral_value():
        return int(amount)
    return None


def truth(value):
    return str(value) in {"True", "true", "1"}


def field(row, *names):
    for name in names:
        value = row.get(name)
        if not pd.isna(value) and value != "":
            return value
    return None


@lru_cache(maxsize=2048)
def quarter_start(end, months=3):
    return (pd.Timestamp(end) - pd.DateOffset(months=months - 1)).replace(day=1).date()


def period_id(end):
    return end.year * 4 + (end.month - 1) // 3


@lru_cache(maxsize=128)
def quarter_end(q):
    return (pd.Timestamp(q // 4, (q % 4 + 1) * 3, 1) + pd.offsets.MonthEnd()).date()


def band(year):
    if year < 2014:
        return "pre-2014"
    return "2024–2026" if year >= 2024 else "2014–2023"


# STEP 26 밖에서 추가한 상장폐지 법인. 확보율을 기존 표본과 따로 집계한다.
EXTRA_CORPS = set()


def coverage_band(corp, year):
    return ("delisted " if corp in EXTRA_CORPS else "") + band(year)


def load_extra_targets(path):
    """STEP 35 상장폐지 수집 대상(targets.csv)을 읽는다."""
    frame = pd.read_csv(path, dtype={"corp_code": str, "code": str},
                        parse_dates=["need_from", "need_to", "delisting_date"])
    frame = frame.loc[frame.corp_code.notna()].copy()
    frame["corp_code"] = frame.corp_code.map(lambda v: digits(v, 8))
    frame["code"] = frame.code.map(lambda v: digits(v, 6))
    if frame.corp_code.eq("").any() or frame.need_from.isna().any() or frame.need_to.isna().any():
        raise SystemExit("추가 수집 대상의 법인코드나 분기 범위가 비어 있습니다.")
    return frame


def extra_demands(extra, ledger, slots):
    """상장폐지 법인의 필요 분기를 기존 수요와 같은 우선순위 규칙으로 더한다."""
    for row in extra.itertuples(index=False):
        cutoff = min(row.delisting_date.date(), ledger.max_date)
        evaluation = row.phase == "evaluation"
        for period in pd.period_range(row.need_from, row.need_to, freq="Q"):
            end = period.end_time.date()
            if end >= cutoff or end.year < FIRST:
                continue
            priority = (0 if end.year >= 2024 else 1) if evaluation else 2
            old = slots.get((row.corp_code, end))
            slots[row.corp_code, end] = (priority, cutoff) if old is None else (
                min(priority, old[0]), max(cutoff, old[1]))
    return slots


@dataclass(frozen=True)
class Filing:
    corp: str
    number: str
    end: date
    received: date
    available: date
    code: str
    year: int
    original: str = ""
    version: str = ""
    stock: str = ""

    @property
    def quarter(self):
        return REPORTS.index(self.code) + 1

    @property
    def start(self):
        return quarter_start(self.end, self.quarter * 3)

    def key(self, scope):
        return (self.corp, self.number, scope, self.end, self.received, self.available)


@dataclass(frozen=True)
class Value:
    amount: int
    source: str
    category: str
    method: str
    input_receipt: str = ""
    input_available: date | None = None
    basis: str = ""


class Sources:
    def __init__(self, root, paths, fetch):
        self.root, self.fetch = root, fetch
        self.roots = list(dict.fromkeys([root / "data", *paths]))
        self.files = defaultdict(list)
        self.inventory = []
        self.resolved = {}
        self.lfs_dir = root / ".git/lfs/objects"
        if (root / ".git").exists():
            result = self.git("rev-parse", "--git-common-dir")
            if result.returncode == 0:
                self.lfs_dir = (root / os.fsdecode(result.stdout).strip()).resolve() / "lfs/objects"
            result = self.git("config", "--path", "--get", "lfs.storage")
            if result.returncode == 0:
                self.lfs_dir = (root / os.fsdecode(result.stdout).strip()).resolve() / "objects"
        for base in self.roots:
            for directory, folders, files in os.walk(base):
                folders[:] = [f for f in folders if f not in {".git", STAGE, "sample", "__pycache__"}]
                for name in files:
                    if name.lower().endswith((".parquet", ".json", ".sqlite", ".sqlite3", ".zip", ".csv")):
                        self.files[name].append(Path(directory) / name)

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, check=False)

    def body(self, path, allow_fetch=False):
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            head = stream.read(160)
        if not head.startswith(b"version https://git-lfs.github.com/spec/"):
            return path
        match = re.search(rb"oid sha256:([0-9a-f]{64})\nsize ([0-9]+)", head)
        if not match:
            return None
        oid = match[1].decode()
        local = self.lfs_dir / oid[:2] / oid[2:4] / oid
        if local.is_file() and local.stat().st_size == int(match[2]):
            return local
        if allow_fetch and self.fetch and path.is_relative_to(self.root) and path not in self.resolved:
            self.resolved[path] = None
            relative = path.relative_to(self.root).as_posix()
            self.git("lfs", "fetch", "--include=" + relative, "--exclude=", "origin", "HEAD")
            if local.is_file() and local.stat().st_size == int(match[2]):
                return local
        return None

    def find(self, relative, *, fetch=False, required=False):
        candidate = self.root / relative
        same_partition = [p for p in self.files[relative.name]
                          if len(relative.parts) < 3 or not relative.parent.name.startswith("year=")
                          or p.parent.name == relative.parent.name]
        paths = list(dict.fromkeys([candidate, *same_partition]))
        body = next((body for p in paths if (body := self.body(p))), None)
        if not body and fetch:
            body = self.body(candidate, allow_fetch=True)
        self.inventory.append(dict(kind="input", source=relative.as_posix(), state="local" if body else "unavailable"))
        if required and not body:
            raise SystemExit(f"필수 STEP 26 입력을 찾을 수 없습니다. {relative.as_posix()}")
        return body

    def archives(self, targets):
        indexed = defaultdict(list)
        for number in targets:
            for path in self.files[number + ".zip"]:
                kind = "xbrl" if any("xbrl" in p.lower() for p in path.parts) else "document"
                indexed[number].append((path, None, None, kind))
        manifests = [
            self.root / "data/raw/24_dart_additional_collection/archives/files.csv",
            self.root / "data/raw/10_filing_financials/archives/file_manifest.csv",
        ]
        for path in manifests:
            body = self.body(path)
            if not body:
                continue
            for row in pd.read_csv(body, dtype=str).fillna("").to_dict("records"):
                member = row.get("member") or row.get("relative_path")
                number = row.get("rcept_no") or Path(member).stem
                if number not in targets or not member.lower().endswith(".zip"):
                    continue
                archive = row.get("archive") or row["bundle"]
                kind = row.get("kind") or member.split("/")[0]
                if kind not in {"document", "xbrl"}:
                    continue
                for location in dict.fromkeys([path.parent / archive, *self.files[archive]]):
                    indexed[number].append((location, member, row.get("sha256"), kind))
        return indexed


def projected(path, columns):
    schema = pq.ParquetFile(path).schema_arrow
    frame = pd.read_parquet(path, columns=list(dict.fromkeys(c for c in columns if c in schema.names)))
    return frame.reindex(columns=columns)


def normalize(frame, dates):
    for col in dates:
        frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.normalize()
    for col, width in (("corp_code", 8), ("code", 6), ("stock_code", 6)):
        if col in frame:
            frame[col] = frame[col].map(lambda x: digits(x, width))
    if "receipt" in frame:
        frame["receipt"] = frame.receipt.map(receipt)
    if "rcept_no" in frame:
        frame["rcept_no"] = frame.rcept_no.map(receipt)
    return frame


def load_baseline(sources):
    panels, histories = [], []
    for year in [2024, 2025, 2026, *range(2023, 2013, -1)]:
        folder = STEP26 / ("evaluation" if year >= 2024 else "development") / f"year={year}"
        h = normalize(projected(sources.find(folder / "financial_history_pit.parquet", fetch=True, required=True),
                                HISTORY_FIELDS),
                      ["period_end", "receipt_date", "available_on", "ordering_end", "max_input_available_date"])
        p = normalize(projected(sources.find(folder / "valuation_pit_panel.parquet", fetch=True, required=True),
                                MONTH_FIELDS),
                      ["dt", "period_end", "receipt_date", "financial_available_on", "source_input_available_on"])
        if not p.dt.dt.year.eq(year).all():
            raise SystemExit(f"STEP 26 월말 파티션 연도가 일치하지 않습니다. {year}")
        panels.append(p.loc[p.market.astype(str).str.upper().isin(["KOSPI", "KOSDAQ", "STK", "KSQ"])])
        histories.append(h)
    panel = pd.concat(panels, ignore_index=True)
    history = pd.concat(histories, ignore_index=True).drop_duplicates()
    if panel.empty or panel[MONTH].isna().any().any() or panel.duplicated(MONTH).any():
        raise SystemExit("STEP 26 월말 키가 비어 있거나 중복됩니다.")
    return panel, history


class Ledger:
    def __init__(self, sources, panel, history, calendar, extra=None):
        self.filings = {}
        self.conflicts = set()
        self.unlinked_periods = set()
        self.scopes = defaultdict(set)
        self.receipt_days = defaultdict(set)
        self.calendar = calendar
        self.max_date = panel.dt.max().date()
        self.corp_by_stock = defaultdict(set)
        self.stocks_by_corp = defaultdict(set)
        valid = panel.loc[panel.issuer_timing_ok.map(truth) & panel.corp_code.ne("")]
        pairs = valid[["code", "corp_code"]]
        if extra is not None:
            pairs = pd.concat([pairs, extra[["code", "corp_code"]]], ignore_index=True)
        for row in pairs.drop_duplicates().itertuples(index=False):
            self.corp_by_stock[row.code].add(row.corp_code)
            self.stocks_by_corp[row.corp_code].add(row.code)
        for name in [Path("data/raw/dart/corp_map.parquet")]:
            if path := sources.find(name):
                for row in projected(path, ["stock_code", "corp_code"]).itertuples(index=False):
                    if digits(row.corp_code, 8) and digits(row.stock_code, 6) in self.corp_by_stock:
                        self.corp_by_stock[digits(row.stock_code, 6)].add(digits(row.corp_code, 8))
        self.corps = set(valid.corp_code) | (set(extra.corp_code) if extra is not None else set())
        for row in history.loc[history.version_verified.map(truth)].to_dict("records"):
            self.add_row(row, trusted=True)
        for row in valid.loc[valid.receipt.map(receipt).ne("")].drop_duplicates(
                ["corp_code", "receipt", "scope", "period_end", "financial_available_on"]).to_dict("records"):
            self.add_row(row, trusted=True)
        self.list_ranges = defaultdict(list)

    def available(self, received):
        observed = self.receipt_days.get(received, ())
        if len(observed) == 1:
            return next(iter(observed))
        index = bisect_right(self.calendar, received)
        return self.calendar[index] if index < len(self.calendar) else None

    def add_row(self, row, *, trusted=False):
        number = receipt(field(row, "rcept_no", "receipt"))
        corp = digits(row.get("corp_code"), 8)
        received = day(field(row, "receipt_date", "rcept_dt")) or day(number[:8])
        available = day(field(row, "available_on", "financial_available_on", "available_date"))
        end = day(field(row, "period_end", "report_period_end"))
        code = str(field(row, "report_code", "reprt_code") or "")
        title = str(field(row, "report_nm") or "")
        if title:
            match = re.search(r'(사업|반기|분기)보고서\s*\((\d{4})\.(\d{2})\)', title)
            if not match:
                return
            end = (pd.Timestamp(int(match[2]), int(match[3]), 1) + pd.offsets.MonthEnd()).date()
            if match[1] in {"사업", "반기"}:
                code = "11011" if match[1] == "사업" else "11012"
            elif end.month in {3, 9}:
                code = REPORTS[0 if end.month == 3 else 2]
        old = self.filings.get(number)
        if code not in REPORTS and old and old.end == end:
            code = old.code
        if code not in REPORTS and trusted and end and end.month % 3 == 0:
            code = REPORTS[(end.month - 1) // 3]
        if not number or corp not in self.corps or not received or not end or code not in REPORTS:
            return
        if number[:8] != received.strftime("%Y%m%d") or end >= received or not FIRST <= end.year <= LAST:
            return
        if available is None:
            available = old.available if old else self.available(received)
        if not available or not received < available <= self.max_date:
            self.unlinked_periods.add((corp, period_id(end)))
            return
        fiscal = field(row, "fiscal_year", "bsns_year")
        year = int(fiscal) if fiscal is not None else end.year
        if not FIRST - 1 <= year <= LAST or not 1 <= end.month <= 12:
            return
        original = receipt(row.get("original_receipt"))
        version = str(field(row, "receipt_version", "correction_tag") or "")
        if title and not version:
            prefix = title.split(match[0], 1)[0]
            version = "correction" if re.search(r"정정|첨부추가", prefix) else "original"
        stock = digits(field(row, "stock_code", "ticker", "code"), 6)
        if not stock:
            candidates = self.stocks_by_corp[corp]
            if len(candidates) == 1:
                only = next(iter(candidates))
                if self.corp_by_stock[only] == {corp}:
                    stock = only
        current = Filing(corp, number, end, received, available, code, year, original, version, stock)
        if old:
            if (old.corp, old.end, old.received, old.code) != (corp, end, received, code):
                if trusted:
                    self.conflicts.add(number)
                return
            if trusted and old.available != available:
                self.conflicts.add(number)
                return
            current = replace(old, original=old.original or original, version=old.version or version,
                              stock=old.stock or stock)
        self.filings[number] = current
        self.receipt_days[received].add(current.available)
        scope = field(row, "scope", "fs_div")
        if scope in SCOPES:
            self.scopes[number].add(scope)

    def usable(self, number):
        return self.filings.get(number) if number not in self.conflicts else None

    def by_period(self):
        grouped = defaultdict(list)
        for number, filing in self.filings.items():
            if number not in self.conflicts:
                grouped[filing.corp, filing.end].append(filing)
        for key, group in grouped.items():
            originals = [f for f in group if f.version == "original"]
            if len(originals) == 1:
                original = originals[0]
                for index, filing in enumerate(group):
                    if not filing.original and filing.code == original.code and original.received <= filing.received:
                        group[index] = self.filings[filing.number] = replace(filing, original=original.number)
        return {key: sorted(group, key=lambda f: (f.available, f.number)) for key, group in grouped.items()}


def calendar_dates(sources, requested):
    if requested:
        paths = [requested]
    else:
        paths = [p for name in ("market_indices.parquet", "calendar.parquet")
                 for p in sources.files[name] if "prior" in p.parts or "calendar" in name]
    dates = set()
    for path in paths:
        body = sources.body(path, allow_fetch=bool(requested))
        if body:
            cols = pq.ParquetFile(body).schema_arrow.names
            name = next((c for c in ("date", "dt", "trade_date", "session_date") if c in cols), None)
            if name:
                dates.update(d for d in map(day, pd.read_parquet(body, columns=[name])[name]) if d)
    return sorted(dates)


def read_json(path):
    try:
        result = json.loads(path.read_bytes())
    except (OSError, UnicodeError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def local_lists(ledger, sources):
    if path := sources.find(Path("data/raw/dart/filings.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
                columns=["corp_code", "stock_code", "rcept_no", "rcept_dt", "report_nm", "correction_tag"]):
            for row in batch.to_pylist():
                ledger.add_row(row)
    for name, paths in sources.files.items():
        if not name.startswith("list.json"):
            continue
        for path in paths:
            if not sources.body(path):
                continue
            result = read_json(path)
            for row in result.get("list") or []:
                ledger.add_row(row)
            match = re.search(r"bgn_de=(\d{8}).*corp_code=(\d{8}).*end_de=(\d{8})", name)
            # Only a complete periodic-report result can suppress a search for a missing period.
            if (match and ("pblntf_ty=A" in name or "pblntf_detail_ty=A" in name)
                    and "last_reprt_at=Y" not in name and "pblntf_detail_ty=" not in name
                    and (str(result.get("status")) == "013" or str(result.get("status")) == "000"
                         and int(result.get("total_page") or 1) == 1 and int(result.get("page_no") or 1) == 1)):
                ledger.list_ranges[match[2]].append((day(match[1]), day(match[3])))


class Facts:
    def __init__(self, ledger, statement_metric):
        self.ledger, self.statement_metric = ledger, statement_metric
        self.baseline = {}
        self.direct = defaultdict(dict)
        self.cumulative = defaultdict(dict)
        self.bad = set()

    def put(self, table, key, value):
        previous = table[key].get(value.category)
        if previous and previous.amount != value.amount:
            self.bad.add((key, value.category))
        elif previous is None:
            table[key][value.category] = value

    def raw(self, filing, scope, account, start, end, value, currency, source, category, basis=""):
        metric = ACCOUNT.get(account)
        value = money(value)
        if (metric is None or value is None or scope not in SCOPES or currency != "KRW" or end != filing.end
                or account == "parent_equity" and scope != "CFS"
                or account == "separate_equity" and scope != "OFS"
                or metric != "equity" and (end - quarter_start(end)).days not in range(89, 92)):
            return
        if metric == "equity" and start is not None:
            return
        key = (filing.number, scope, metric)
        if metric == "equity" or start == quarter_start(end) and (end - start).days in range(89, 92):
            self.put(self.direct, key, Value(value, source, category, "instant" if metric == "equity" else "3m",
                                             basis=basis))
        if metric != "equity" and start == filing.start:
            self.put(self.cumulative, key, Value(value, source, category, "cumulative", basis=basis))

    def add_row(self, row, source, category="existing"):
        number = receipt(field(row, "source_receipt", "rcept_no"))
        filing = self.ledger.usable(number)
        if not filing or digits(row.get("corp_code"), 8) != filing.corp:
            return
        available = day(field(row, "source_available_on", "available_date", "available_on"))
        received = day(field(row, "source_receipt_date", "receipt_date"))
        report_period = day(field(row, "source_report_period_end", "report_period_end"))
        code = field(row, "report_code", "reprt_code")
        if (available != filing.available or received != filing.received
                or report_period is not None and report_period != filing.end
                or code is not None and str(code) != filing.code
                or field(row, "validation_status") not in (None, "eligible")
                or field(row, "source_check") in ("document_key_ambiguous",)):
            return
        self.raw(filing, field(row, "source_scope", "fs_div"), field(row, "normalized_account", "metric"),
                 day(field(row, "source_start", "period_start", "start")),
                 day(field(row, "source_end", "end", "period_end")),
                 field(row, "normalized_amount", "amount"), row.get("currency"), source, category)

    def select(self, table, key):
        values = table.get(key, {})
        if len({v.amount for v in values.values()}) > 1 or any((key, c) in self.bad for c in values):
            return None
        return values.get("existing") or values.get("new")

    def value(self, filing, scope, metric, groups, *, baseline=True):
        if metric != "equity" and (filing.end - quarter_start(filing.end)).days not in range(89, 92):
            return None
        key = (filing.number, scope, metric)
        if baseline and key in self.baseline:
            return self.baseline[key]
        direct = self.select(self.direct, key)
        if direct or metric == "equity" or filing.quarter == 1 or key in self.direct:
            return direct
        current = self.select(self.cumulative, key)
        prior = previous_filing(filing, groups)
        if not current or prior is None:
            return None
        earlier = self.select(self.cumulative, (prior.number, scope, metric))
        if (earlier is None or filing.start != prior.start or filing.year != prior.year
                or current.basis != earlier.basis and bool(current.basis and earlier.basis)):
            return None
        return Value(current.amount - earlier.amount, current.source,
                     "new" if "new" in (current.category, earlier.category) else "existing",
                     "cumulative_difference", prior.number, prior.available)

    def api_rows(self, rows, source, category, request_key=None):
        for row in rows:
            filing = self.ledger.usable(receipt(row.get("rcept_no")))
            if not filing:
                continue
            scope = field(row, "fs_div") or (request_key[3] if request_key else None)
            year, code = str(row.get("bsns_year")), str(row.get("reprt_code"))
            if (digits(row.get("corp_code"), 8) != filing.corp or year != str(filing.year)
                    or code != filing.code or request_key and (filing.corp, year, code, scope) != request_key):
                continue
            kind = row.get("sj_div")
            account = self.statement_metric(row.get("account_id") or "", row.get("account_nm") or "", scope, kind,
                                            allow_operating_revenue=True)
            if account not in ACCOUNT or row.get("currency") != "KRW":
                continue
            context = str(row.get("account_detail") or "").strip()
            if context not in {"", "-", "연결재무제표", "재무제표"}:
                continue
            dates = re.findall(r"(\d{4})[.\-/]\s*(\d{1,2})[.\-/]\s*(\d{1,2})", str(row.get("thstrm_dt", "")))
            if dates and day("-".join(s.zfill(2) for s in dates[-1])) != filing.end:
                continue
            if account in {"parent_equity", "separate_equity"}:
                self.raw(filing, scope, account, None, filing.end, row.get("thstrm_amount"), "KRW", source, category)
                continue
            if filing.quarter < 4:
                # OpenDART defines thstrm_amount for interim IS/CIS as the 3-month amount.
                self.raw(filing, scope, account, quarter_start(filing.end), filing.end, row.get("thstrm_amount"),
                         "KRW", source, category, str(row.get("account_id") or ""))
            cumulative = row.get("thstrm_amount") if filing.quarter == 4 else row.get("thstrm_add_amount")
            self.raw(filing, scope, account, filing.start, filing.end, cumulative, "KRW", source, category,
                     str(row.get("account_id") or ""))


def previous_filing(filing, groups):
    if filing.quarter == 1:
        return None
    previous_end = (pd.Timestamp(quarter_start(filing.end)) - pd.Timedelta(days=1)).date()
    candidates = [f for f in groups.get((filing.corp, previous_end), [])
                  if f.quarter == filing.quarter - 1 and f.available <= filing.available]
    if not candidates:
        return None
    latest = max(f.available for f in candidates)
    same_day = [f for f in candidates if f.available == latest]
    return same_day[0] if len(same_day) == 1 else None


def demands(panel, ledger):
    """Map in-sample issuers to their trailing 20 quarters and four YoY quarters."""
    slots = {}
    eligible = panel.loc[panel.issuer_timing_ok.map(truth) & panel.corp_code.isin(ledger.corps),
                         ["corp_code", "dt", "period_end"]].copy()
    eligible["phase"] = eligible.dt.dt.year.ge(2024)
    eligible["anchor"] = eligible.dt.dt.to_period("Q").astype("int64")
    eligible["anchor"] += 1970 * 4
    for (corp, evaluation, q), part in eligible.groupby(["corp_code", "phase", "anchor"], sort=False):
        max_dt = part.dt.max().date()
        for i in range(WINDOW + 1):
            end = quarter_end(q - i)
            if end >= max_dt or end.year < FIRST:
                continue
            priority = (0 if end.year >= 2024 else 1) if evaluation else 2
            old = slots.get((corp, end))
            slots[corp, end] = (priority, max_dt) if old is None else (min(priority, old[0]), max(max_dt, old[1]))
        for end in set(d for d in map(day, part.period_end) if d and FIRST <= d.year <= LAST):
            priority = (0 if end.year >= 2024 else 1) if evaluation else 2
            old = slots.get((corp, end))
            slots[corp, end] = (priority, max_dt) if old is None else (min(priority, old[0]), max(max_dt, old[1]))
    return slots


def known_targets(slots, ledger):
    periods = ledger.by_period()
    targets = {}
    by_bucket = defaultdict(list)
    for (corp, end), rank in slots.items():
        by_bucket[corp, period_id(end)].append((end, rank))
    for (corp, end), filings in periods.items():
        if (corp, end) in slots:
            priority, cutoff = slots[corp, end]
        elif bucket := by_bucket.get((corp, period_id(end))):
            priority = min(rank[0] for _, rank in bucket)
            cutoff = max(rank[1] for _, rank in bucket)
        else:
            continue
        for filing in filings:
            if filing.available <= cutoff:
                targets[filing.number] = priority
    return periods, targets


def add_ledgers(sources, ledger):
    path = sources.find(STEP10 / "filing_receipts_full.parquet", fetch=True)
    if path:
        cols = ["corp_code", "rcept_no", "report_period_end", "report_code", "receipt_date", "available_date",
                "correction_tag", "ticker"]
        for batch in pq.ParquetFile(path).iter_batches(columns=cols):
            for row in batch.to_pylist():
                ledger.add_row(row)
    else:
        sql = sources.find(Path("data/raw/collection.sqlite3"))
        if sql:
            with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                columns = {row[1] for row in db.execute("PRAGMA table_info(filing)")}
                if "record" in columns:
                    for (record,) in db.execute("SELECT record FROM filing"):
                        row = json.loads(record)
                        if isinstance(row, dict):
                            ledger.add_row(row)
    local_lists(ledger, sources)


def baseline_values(facts, panel, history):
    for frame, is_month in ((history, False), (panel, True)):
        if is_month:
            rows = frame.loc[frame.financial_timing_ok.map(truth) & frame.issuer_timing_ok.map(truth)].copy()
            rows = rows.rename(columns={"receipt": "rcept_no", "financial_available_on": "available_on",
                                        "source_input_available_on": "max_input_available_date"})
            rows = rows.drop_duplicates(VERSION + list(METRICS))
        else:
            rows = frame.loc[frame.version_verified.map(truth)]
        for row in rows.to_dict("records"):
            filing = facts.ledger.usable(receipt(row["rcept_no"]))
            scope = field(row, "scope")
            if (not filing or scope not in SCOPES or filing.corp != row["corp_code"]
                    or day(row["period_end"]) != filing.end or day(row["available_on"]) != filing.available
                    or day(row["receipt_date"]) != filing.received
                    or day(row["max_input_available_date"]) is None
                    or day(row["max_input_available_date"]) > filing.available):
                continue
            for metric in METRICS:
                value = money(row[metric])
                currency = field(row, metric + "_currency", "currency")
                if value is None or currency != "KRW" or metric == "equity" and field(row, "equity_definition") != EQUITY[scope]:
                    continue
                key = (filing.number, scope, metric)
                source = "step26_panel" if is_month else "step26_history"
                previous = facts.baseline.get(key)
                if previous and previous.amount != value:
                    facts.bad.add((key, "baseline"))
                elif (key, "baseline") not in facts.bad:
                    facts.baseline[key] = Value(value, source, "baseline", "instant" if metric == "equity" else "3m")
                if (key, "baseline") in facts.bad:
                    facts.baseline.pop(key, None)


def import_sidecars(sources, facts, panel):
    for name in ("step19_receipt_version_supplement.parquet", "receipt_scope_supplement.parquet",
                 *(f"step77_pit_supplement/{year}.parquet" for year in range(2014, 2024))):
        if not (path := sources.find(STEP24 / name)):
            continue
        columns = list(dict.fromkeys(VERSION + ["receipt", "financial_available_on", *METRICS,
                                               "total_equity", "max_recovery_input_available_on"]))
        for row in projected(path, columns).to_dict("records"):
            filing = facts.ledger.usable(receipt(field(row, "rcept_no", "receipt")))
            scope = field(row, "scope")
            available = day(field(row, "available_on", "financial_available_on"))
            max_input = day(row["max_recovery_input_available_on"])
            if (not filing or scope not in SCOPES or available != filing.available or max_input is None
                    or filing.corp != row["corp_code"] or filing.end != day(row["period_end"])
                    or filing.received != day(row["receipt_date"]) or max_input > available):
                continue
            for metric in METRICS:
                # STEP 24's total_equity is consolidated total for CFS.
                value = money(row["total_equity"] if metric == "equity" else row[metric])
                if value is not None and (metric != "equity" or scope == "OFS"):
                    key = (filing.number, scope, metric)
                    facts.put(facts.direct, key, Value(value, Path(name).name, "existing",
                                                       "instant" if metric == "equity" else "3m"))
    path = sources.find(Path("data/processed/pbr_gap_recovery/pbr_monthly.parquet"))
    if path:
        columns = MONTH + ["corp_code", "receipt", "scope", "period_end", "receipt_date",
                           "financial_available_on", "equity", "document_sha256"]
        pbr = normalize(projected(path, columns), ["dt", "period_end", "receipt_date", "financial_available_on"])
        keys = MONTH + ["corp_code", "receipt", "scope", "period_end", "receipt_date", "financial_available_on"]
        proof = pbr.loc[pbr.equity.notna() & pbr.document_sha256.astype(str).str.fullmatch(r"[a-fA-F0-9]{64}")]
        proof = proof.merge(panel.loc[panel.issuer_timing_ok.map(truth), keys], on=keys, validate="one_to_one")
        for row in proof.drop_duplicates(["receipt", "scope", "equity"]).itertuples(index=False):
            filing = facts.ledger.usable(receipt(row.receipt))
            value = money(row.equity)
            if (filing and row.scope in SCOPES and value is not None and filing.corp == row.corp_code
                    and filing.end == day(row.period_end) and filing.received == day(row.receipt_date)
                    and filing.available == day(row.financial_available_on) <= day(row.dt)):
                facts.put(facts.direct, (filing.number, row.scope, "equity"),
                          Value(value, "pbr_monthly.parquet", "existing", "instant"))


def select_facts(path, targets):
    schema = pq.ParquetFile(path).schema_arrow.names
    names = [c for c in FACT_FIELDS if c in schema]
    key = next((c for c in ("source_receipt", "rcept_no") if c in names), None)
    metric = next((c for c in ("normalized_account", "metric") if c in names), None)
    if not key or not metric or not targets:
        return
    rel = "select " + ", ".join(f'f."{c}"' for c in names)
    rel += f' from read_parquet(?) f join wanted w on cast(f."{key}" as varchar)=w.number'
    rel += f' where f."{metric}" in (?, ?, ?, ?)'
    with duckdb.connect() as db:
        db.register("wanted", pd.DataFrame({"number": list(targets)}))
        reader = db.sql(rel, params=[str(path), *ACCOUNT]).to_arrow_reader(20000)
        for batch in reader:
            yield from batch.to_pylist()


def reuse_facts(sources, facts, targets):
    candidates = [
        (sources.find(STEP24 / "recovery_evidence.parquet"), "recovery_evidence.parquet"),
        (sources.find(STEP10 / "filing_facts_full.parquet", fetch=True), "filing_facts_full.parquet"),
    ]
    for name, paths in sources.files.items():
        if name.endswith(".parquet"):
            for path in paths:
                if any(p in {"core", "filing_facts"} for p in path.parts) and (body := sources.body(path)):
                    candidates.append((body, path.name))
    for path, label in dict.fromkeys(candidates):
        if path is not None:
            for row in select_facts(path, targets):
                facts.add_row(row, label)
    for name, paths in sources.files.items():
        if not name.endswith((".sqlite", ".sqlite3")):
            continue
        for path in paths:
            if not (body := sources.body(path)):
                continue
            with closing(sqlite3.connect(body.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                cols = {row[1] for row in db.execute("PRAGMA table_info(filing)")}
                if not {"receipt", "facts"} <= cols:
                    continue
                pending = iter(targets)
                while batch := list(islice(pending, 500)):
                    marks = ",".join("?" for _ in batch)
                    for (payload,) in db.execute(f"SELECT facts FROM filing WHERE receipt IN ({marks})", batch):
                        for row in json.loads(payload):
                            facts.add_row(row, path.name)


def reuse_api(sources, facts):
    keys = set()
    for name, paths in sources.files.items():
        if not name.startswith(("fnlttSinglAcntAll", "fnlttSinglAcnt.json", "fnlttMultiAcnt")) or not name.endswith(".json"):
            continue
        for path in paths:
            if not sources.body(path):
                continue
            payload = read_json(path)
            rows = payload.get("list") or []
            if name.startswith("fnlttSinglAcntAll"):
                match = {k: x[0] for k in ("corp_code", "bsns_year", "reprt_code", "fs_div")
                         if (x := re.findall(rf"{k}=([A-Z0-9]+)", name))}
                key = tuple(match.get(k) for k in ("corp_code", "bsns_year", "reprt_code", "fs_div"))
                full_key = key if all(key) else None
                if full_key and str(payload.get("status")) in {"000", "013"}:
                    keys.add(full_key)
                contracts = set()
                for row in rows:
                    candidate = (digits(row.get("corp_code"), 8), str(row.get("bsns_year")),
                                 str(row.get("reprt_code")), row.get("fs_div"))
                    if candidate[0] and candidate[1].isdigit() and candidate[2] in REPORTS and candidate[3] in SCOPES:
                        contracts.add(candidate)
                if not full_key and len(contracts) == 1 and str(payload.get("status")) == "000":
                    keys.update(contracts)
                facts.api_rows(rows, "cached_fnlttSinglAcntAll", "existing", full_key)
            else:
                summary_rows(facts, rows)
    path = sources.find(Path("data/raw/dart/fin_multi.parquet"))
    if path:
        columns = ["corp_code", "rcept_no", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm",
                   "account_id", "thstrm_dt", "thstrm_amount", "thstrm_add_amount", "currency"]
        schema = pq.ParquetFile(path).schema_arrow.names
        for batch in pq.ParquetFile(path).iter_batches(columns=[c for c in columns if c in schema]):
            summary_rows(facts, batch.to_pylist())
    return keys


def summary_rows(facts, rows):
    for row in rows:
        # Summary API amounts are accepted only with an explicit, exact date context.
        if not re.search(r"\d{4}[.\-/]", str(row.get("thstrm_dt"))):
            continue
        if row.get("sj_div") == "BS":
            facts.api_rows([row], "cached_summary_accounts", "existing")
            continue
        f = facts.ledger.usable(receipt(row.get("rcept_no")))
        if (not f or digits(row.get("corp_code"), 8) != f.corp or str(row.get("reprt_code")) != f.code
                or str(row.get("bsns_year")) != str(f.year)):
            continue
        scope = row.get("fs_div")
        account = facts.statement_metric(row.get("account_id") or "", row.get("account_nm") or "", scope,
                                         row.get("sj_div"), allow_operating_revenue=True)
        dates = re.findall(r"(\d{4})[.\-/]\s*(\d{1,2})[.\-/]\s*(\d{1,2})", str(row["thstrm_dt"]))
        if len(dates) == 2 and account in {"revenue", "operating_income"}:
            start, end = [day("-".join(s.zfill(2) for s in parts)) for parts in dates]
            facts.raw(f, scope, account, start, end, row.get("thstrm_amount"), row.get("currency"),
                      "cached_summary_accounts", "existing")
            facts.raw(f, scope, account, f.start, end, row.get("thstrm_add_amount"), row.get("currency"),
                      "cached_summary_accounts", "existing")


class Dart:
    def __init__(self, db, root, args, key_loader):
        self.db, self.root, self.args, self.key_loader = db, root, args, key_loader
        self.session = requests.Session()
        self.day = datetime.now(KST).date().isoformat()
        self.key = None
        self.next_call = 0.0
        self.calls = self.daily = 0
        self.key_id = None
        self.stopped = "offline" if args.offline else ""
        self.attempted = {}
        db.executescript("""
          CREATE TABLE IF NOT EXISTS response (
            endpoint TEXT, request_key TEXT, status TEXT, body BLOB,
            PRIMARY KEY (endpoint, request_key));
          CREATE TABLE IF NOT EXISTS calls (
            day TEXT, endpoint TEXT, request_key TEXT, priority INTEGER, status TEXT);
          CREATE INDEX IF NOT EXISTS calls_day ON calls(day);
          CREATE TABLE IF NOT EXISTS search_plan (
            corp TEXT, priority INTEGER, lo TEXT, hi TEXT, next_page INTEGER, complete INTEGER,
            PRIMARY KEY(corp, priority, lo, hi));
          CREATE TABLE IF NOT EXISTS parsed_document (
            receipt TEXT, profile TEXT, digest TEXT, payload TEXT,
            PRIMARY KEY(receipt, profile, digest));
        """)
        if "key_id" not in {row[1] for row in db.execute("PRAGMA table_info(calls)")}:
            # Historical rows predate key attribution. Keep them unchanged.
            db.execute("ALTER TABLE calls ADD COLUMN key_id TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS calls_key_day ON calls(key_id, day)")

    def load_daily_usage(self):
        self.daily, exceeded = self.db.execute(
            "SELECT COUNT(*), MAX(status='020') FROM calls WHERE key_id=? AND day=?",
            (self.key_id, self.day),
        ).fetchone()
        if exceeded:
            self.stopped = "dart_020"

    def get(self, endpoint, key, params, priority):
        key = "|".join(key)
        hit = self.db.execute("SELECT status,body FROM response WHERE endpoint=? AND request_key=?",
                              (endpoint, key)).fetchone()
        if hit is not None:
            return hit
        if (endpoint, key) in self.attempted:
            return self.attempted[endpoint, key], None
        if self.stopped:
            return self.stopped, None
        if self.key is None:
            self.key = os.getenv("DART_API_KEY") or os.getenv("OPENDART_API_KEY")
            if not self.key:
                try:
                    self.key = self.key_loader(self.args.env_file or self.root / ".env")
                except (OSError, RuntimeError, SystemExit, ValueError):
                    self.key = None
            if not re.fullmatch(r"[a-fA-F0-9]{40}", self.key or ""):
                self.stopped = "key_unavailable"
                return self.stopped, None
            self.key_id = sha256(("opendart-quota:" + self.key).encode("ascii")).hexdigest()
            self.day = datetime.now(KST).date().isoformat()
            self.load_daily_usage()
        status = "temporary_error"
        for attempt in range(3):
            today = datetime.now(KST).date().isoformat()
            if today != self.day:
                self.day = today
                self.load_daily_usage()
            if self.stopped:
                return self.stopped, None
            if self.daily >= self.args.daily_limit:
                self.stopped = "daily_limit"
                return self.stopped, None
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + self.args.interval
            with self.db:
                seq = self.db.execute(
                    "INSERT INTO calls (day,endpoint,request_key,priority,status,key_id) VALUES (?,?,?,?,?,?)",
                    (self.day, endpoint, key, priority, "started", self.key_id),
                ).lastrowid
            self.calls += 1
            self.daily += 1
            body = None
            try:
                response = self.session.get("https://opendart.fss.or.kr/api/" + endpoint,
                                            params={"crtfc_key": self.key, **params}, timeout=(10, 65),
                                            allow_redirects=False)
                if response.status_code == 429:
                    status = "020"
                elif response.status_code >= 500:
                    status = "temporary_error"
                elif response.status_code != 200:
                    status = "http_" + str(response.status_code)
                else:
                    data = response.content
                    if endpoint == "document.xml" and data.startswith(b"PK\x03\x04"):
                        status, body = "000", data
                    else:
                        try:
                            status = str(json.loads(data).get("status"))
                        except (ValueError, AttributeError):
                            match = re.search(rb"<status>\s*(\d{3})\s*</status>", data[:2000])
                            status = match[1].decode() if match else "temporary_error"
                        if status in {"000", "013", "014"}:
                            body = data
            except requests.RequestException:
                status = "temporary_error"
            with self.db:
                self.db.execute("UPDATE calls SET status=? WHERE rowid=?", (status, seq))
                if body is not None:
                    self.db.execute("INSERT INTO response VALUES (?,?,?,?)", (endpoint, key, status, body))
            if status in {"020", "010", "011", "012", "901", "http_401", "http_403"}:
                self.stopped = "dart_" + status
            if status not in {"temporary_error", "800", "900"}:
                break
            if attempt < 2:
                time.sleep(2 ** attempt)
        self.attempted[endpoint, key] = status
        return status, body


def discover_filings(dart, ledger, slots, priority):
    pending = defaultdict(list)
    populated = {(corp, period_id(end)) for corp, end in ledger.by_period()} | ledger.unlinked_periods
    for (corp, end), (rank, cutoff) in slots.items():
        if rank != priority or (corp, period_id(end)) in populated:
            continue
        begin = end + timedelta(days=1)
        # A missing periodic list can be filled only through the known panel horizon.
        if cutoff < begin or any(lo <= begin and hi >= cutoff for lo, hi in ledger.list_ranges[corp]):
            continue
        if (cutoff - end).days < (90 if end.month == 12 else 45):
            continue
        pending[corp].append((begin, cutoff))
    with dart.db:
        active = {row[0] for row in dart.db.execute(
            "SELECT corp FROM search_plan WHERE priority=? AND complete=0", (priority,))}
        for corp, ranges in pending.items():
            if corp in active:
                continue
            lo = min(x[0] for x in ranges).strftime("%Y%m%d")
            hi = max(x[1] for x in ranges).strftime("%Y%m%d")
            dart.db.execute("INSERT OR IGNORE INTO search_plan VALUES (?,?,?,?,1,0)", (corp, priority, lo, hi))
    plans = dart.db.execute(
        "SELECT corp,lo,hi,next_page FROM search_plan WHERE priority=? AND complete=0 ORDER BY corp",
        (priority,)).fetchall()
    for index, (corp, lo, hi, page) in enumerate(plans, 1):
        while not dart.stopped:
            status, body = dart.get("list.json", (corp, lo, hi, str(page)),
                                    dict(corp_code=corp, bgn_de=lo, end_de=hi, pblntf_ty="A",
                                         last_reprt_at="N", page_no=page, page_count=100), priority)
            if status not in {"000", "013"} or not body:
                break
            result = json.loads(body)
            for row in result.get("list") or []:
                ledger.add_row(row)
            complete = status == "013" or page >= int(result.get("total_page") or 1)
            page += 1
            with dart.db:
                dart.db.execute("UPDATE search_plan SET next_page=?,complete=? "
                                "WHERE corp=? AND priority=? AND lo=? AND hi=?",
                                (page, int(complete), corp, priority, lo, hi))
            if complete:
                ledger.list_ranges[corp].append((day(lo), day(hi)))
                break
        progress("목록", index, len(plans), dart)
        if dart.stopped:
            break


def restore_lists(dart, ledger):
    for key, status, body in dart.db.execute(
            "SELECT request_key,status,body FROM response WHERE endpoint='list.json'"):
        corp, lo, hi, page = key.split("|")
        data = json.loads(body)
        if status == "013" or status == "000" and page == "1":
            total = int(data.get("total_page") or 1)
            prefix = corp + "|" + lo + "|" + hi + "|"
            count = dart.db.execute(
                "SELECT COUNT(*) FROM response WHERE endpoint='list.json' AND request_key LIKE ?",
                (prefix + "%",)).fetchone()[0]
            if count == total:
                ledger.list_ranges[corp].append((day(lo), day(hi)))
        if status == "000":
            for row in data.get("list") or []:
                ledger.add_row(row)


def restore_accounts(dart, facts):
    for key, body in dart.db.execute(
            "SELECT request_key,body FROM response WHERE endpoint='fnlttSinglAcntAll.json' AND status='000'"):
        facts.api_rows(json.loads(body).get("list") or [], "fnlttSinglAcntAll", "new", tuple(key.split("|")))


def doc_identity(archive, number, corp, end, documents):
    members = documents(archive, number)
    payload = archive.read(members[0])[:50000]
    match = re.search(rb'<COMPANY-NAME\b[^>]*\bAREGCIK=["\']([0-9]{8})["\']', payload, re.I)
    cover = re.search(rb"<COVER\b[^>]*>(.*?)</COVER>", payload, re.S | re.I)
    if not match or match[1].decode() != corp or not cover:
        return False
    dates = re.findall(rb'\bAUNIT=["\']PERIODTO["\']\s+AUNITVALUE=["\']([0-9]{8})["\']', cover[1], re.I)
    return len(dates) == 1 and dates[0].decode() == end.strftime("%Y%m%d")


class Originals:
    def __init__(self, sources, dart, facts, parsers):
        self.sources, self.dart, self.facts, self.parsers = sources, dart, facts, parsers
        self.locations = {}
        self.open_bundles = {}
        self.used = set()
        self.states = {}
        self.scratch = Path(tempfile.mkdtemp(prefix="receipt-", dir=dart.args.cache))

    def close(self):
        for archive in self.open_bundles.values():
            archive.close()
        self.scratch.rmdir()

    def index(self, numbers):
        self.locations.update(self.sources.archives(numbers - self.locations.keys()))
        for number in numbers:
            self.locations.setdefault(number, [])

    def parse(self, filing, data, kind, category):
        checksum = sha256(data).hexdigest()
        token = (filing.number, checksum, kind, category)
        if token in self.used:
            return
        documents, parse_doc, parse_xbrl, version = self.parsers
        profile = "|".join((version, kind, filing.corp, filing.end.isoformat(), filing.available.isoformat()))
        cached = self.dart.db.execute("SELECT payload FROM parsed_document WHERE receipt=? AND profile=? AND digest=?",
                                      (filing.number, profile, checksum)).fetchone()
        if cached:
            rows = json.loads(cached[0])
        else:
            path = self.scratch / (filing.number + ".zip")
            rows = []
            try:
                if kind == "document":
                    with ZipFile(BytesIO(data)) as arc:
                        if not doc_identity(arc, filing.number, filing.corp, filing.end, documents):
                            raise ValueError("unverified_cover")
                path.write_bytes(data)
                if kind == "document":
                    values = parse_doc(path, filing.number, filing.end, include_components=True)
                else:
                    values = parse_xbrl(path, filing.corp, filing.end, include_components=True)
                rows = [(f.fs_div, f.metric, str(f.start or ""), str(f.end), str(f.amount), f.currency)
                        for f in values if f.metric in ACCOUNT and f.end == filing.end]
            except (ValueError, OSError, BadZipFile, KeyError, etree.LxmlError):
                self.states[filing.number] = "document_identity_or_parse_unverified"
            finally:
                path.unlink(missing_ok=True)
            with self.dart.db:
                self.dart.db.execute("INSERT INTO parsed_document VALUES (?,?,?,?)",
                                     (filing.number, profile, checksum, json.dumps(rows)))
        self.used.add(token)
        if not rows:
            self.states[filing.number] = "document_no_verified_target_account"
        for scope, account, start, end, amount, currency in rows:
            self.facts.raw(filing, scope, account, day(start), day(end), amount, currency, kind, category)

    def local(self, filing, *, fetch=False):
        marker = filing.number, fetch
        if marker in self.used:
            return
        self.used.add(marker)
        for path, member, checksum, kind in self.locations.get(filing.number, ()):
            if not (body := self.sources.body(path, allow_fetch=fetch)):
                continue
            try:
                if member:
                    if body not in self.open_bundles:
                        self.open_bundles[body] = ZipFile(body)
                    data = self.open_bundles[body].read(member)
                else:
                    data = body.read_bytes()
                if checksum and sha256(data).hexdigest() != checksum:
                    continue
                self.parse(filing, data, kind, "existing")
            except (BadZipFile, OSError, KeyError):
                self.states[filing.number] = "local_archive_unusable"

    def restore(self):
        cursor = self.dart.db.execute(
            "SELECT request_key,body FROM response WHERE endpoint='document.xml' AND status='000'")
        for number, body in cursor:
            if filing := self.facts.ledger.usable(number):
                self.parse(filing, body, "document", "new")

    def remote(self, filing, priority):
        status, data = self.dart.get("document.xml", (filing.number,), dict(rcept_no=filing.number), priority)
        if status == "000" and data:
            self.parse(filing, data, "document", "new")
        elif status:
            self.states[filing.number] = status


def progress(stage, done, total, dart, *, force=False):
    now = time.monotonic()
    if force or now - dart.args.last_progress >= 10:
        dart.args.last_progress = now
        print(f"{stage} {done / max(1, total):.0%} | 완료 {done:,} | 남음 {max(0, total-done):,} | "
              f"API {dart.calls:,} | {now-dart.args.started:.0f}초", flush=True)


class Collection:
    def __init__(self, facts, dart, originals, cached_keys):
        self.facts, self.dart, self.originals, self.cached_keys = facts, dart, originals, cached_keys
        self.account_status = {}
        self.document_done = set()
        self.api_done = set()

    def missing(self, filing, scope, metrics=METRICS):
        return [m for m in metrics if self.facts.value(filing, scope, m, self.periods) is None]

    def request(self, filing, scope, priority):
        key = (filing.corp, str(filing.year), filing.code, scope)
        if filing.end.year < 2015 or key in self.cached_keys or key in self.api_done:
            return
        self.api_done.add(key)
        status, body = self.dart.get("fnlttSinglAcntAll.json", key,
                                    dict(zip(("corp_code", "bsns_year", "reprt_code", "fs_div"), key)),
                                    priority)
        if status == "000" and body:
            rows = json.loads(body).get("list") or []
            self.facts.api_rows(rows, "fnlttSinglAcntAll", "new", key)
            receipts = {receipt(r.get("rcept_no")) for r in rows}
            self.account_status[key] = ("000", receipts)
        else:
            self.account_status[key] = (status, set())

    def complete(self, filing, scope, priority):
        missing = self.missing(filing, scope)
        if not missing:
            return
        self.originals.local(filing)
        if self.missing(filing, scope):
            self.request(filing, scope, priority)
        prior = previous_filing(filing, self.periods)
        if prior:
            depends = [m for m in self.missing(filing, scope) if m != "equity"
                       and self.facts.select(self.facts.cumulative, (filing.number, scope, m))
                       and not self.facts.select(self.facts.cumulative, (prior.number, scope, m))]
            if depends:
                self.originals.local(prior)
                if any(not self.facts.select(self.facts.cumulative, (prior.number, scope, m)) for m in depends):
                    self.request(prior, scope, priority)
                if any(not self.facts.select(self.facts.cumulative, (prior.number, scope, m)) for m in depends):
                    self.document(prior, priority, scope, depends, cumulative=True)
        if self.missing(filing, scope):
            self.document(filing, priority, scope, self.missing(filing, scope))
        if prior:
            # A document can supply the first usable current cumulative amount.
            depends = [m for m in self.missing(filing, scope) if m != "equity"
                       and self.facts.select(self.facts.cumulative, (filing.number, scope, m))
                       and not self.facts.select(self.facts.cumulative, (prior.number, scope, m))]
            if depends:
                self.originals.local(prior)
                if any(not self.facts.select(self.facts.cumulative, (prior.number, scope, m)) for m in depends):
                    self.request(prior, scope, priority)
                if any(not self.facts.select(self.facts.cumulative, (prior.number, scope, m)) for m in depends):
                    self.document(prior, priority, scope, depends, cumulative=True)

    def document(self, filing, priority, scope, metrics, *, cumulative=False):
        self.originals.local(filing, fetch=True)
        unresolved = (any(not self.facts.select(self.facts.cumulative, (filing.number, scope, m)) for m in metrics)
                      if cumulative else bool(self.missing(filing, scope, metrics)))
        if unresolved and filing.number not in self.document_done:
            self.document_done.add(filing.number)
            self.originals.remote(filing, priority)

    def run_lane(self, periods, targets, priority):
        self.periods = periods
        numbers = sorted((n for n, rank in targets.items() if rank == priority),
                         key=lambda n: (self.facts.ledger.filings[n].end, n), reverse=True)
        dependencies = {prior.number for n in numbers
                        if (prior := previous_filing(self.facts.ledger.filings[n], periods))}
        self.originals.index(set(numbers) | dependencies)
        processed = set()
        for index, number in enumerate(numbers, 1):
            if self.dart.stopped not in {"", "offline"}:
                break
            filing = self.facts.ledger.filings[number]
            scopes = self.facts.ledger.scopes[number]
            for scope in SCOPES:
                if scopes and scope not in scopes:
                    continue
                if not scopes and scope == "OFS" and not self.missing(filing, "CFS"):
                    continue
                self.complete(filing, scope, priority)
            processed.add(number)
            progress("재무", index, len(numbers), self.dart)
        return processed


def reason(collection, filing, scope, metric):
    if filing is None:
        return "no_verified_period_receipt"
    facts = collection.facts
    key = (filing.number, scope, metric)
    if any((key, category) in facts.bad for category in ("baseline", "existing", "new")) or (
            key in facts.direct and facts.select(facts.direct, key) is None):
        return "conflicting_amounts"
    if metric != "equity" and key in facts.cumulative:
        return "prior_cumulative_unverified"
    state, numbers = collection.account_status.get((filing.corp, str(filing.year), filing.code, scope), ("", set()))
    if state == "000" and filing.number not in numbers:
        return "api_receipt_version_mismatch"
    document = collection.originals.states.get(filing.number)
    if document and document not in {"000", "013", "014"}:
        return document
    if collection.dart.stopped:
        return collection.dart.stopped
    if state and state not in {"000", "013", "014"}:
        return state
    return "account_scope_currency_or_period_unverified"


def history_patches(history, collection, targets, bands):
    facts = collection.facts
    protected = set()
    verified = set()
    for row in history.to_dict("records"):
        filing = facts.ledger.usable(row["rcept_no"])
        if (not filing or field(row, "scope") not in SCOPES or filing.corp != row["corp_code"]
                or filing.end != day(row["period_end"]) or filing.received != day(row["receipt_date"])
                or filing.available != day(row["available_on"])):
            continue
        for metric in METRICS:
            if not pd.isna(row[metric]):
                key = (filing.number, row["scope"], metric)
                protected.add(key)
                if (truth(row["version_verified"]) and day(row["max_input_available_date"])
                        and day(row["max_input_available_date"]) <= filing.available
                        and field(row, metric + "_currency", "currency") == "KRW" and money(row[metric]) is not None
                        and (metric != "equity" or field(row, "equity_definition") == EQUITY[row["scope"]])):
                    verified.add(key)
    patches, manifest = [], []
    for number, priority in targets.items():
        filing = facts.ledger.filings[number]
        scopes = proved_scopes(facts, filing)
        for scope in scopes or ["CFS"]:
            before = Counter()
            after = Counter()
            states = {}
            for metric in METRICS:
                key = number, scope, metric
                counts = bands[coverage_band(filing.corp, filing.end.year), "receipt_scope", metric]
                counts["eligible"] += 1
                value = facts.value(filing, scope, metric, collection.periods)
                if key in verified and (key, "baseline") not in facts.bad:
                    counts["before"] += 1
                    before[metric] = 1
                    states[metric] = "before"
                elif key in protected or not value:
                    states[metric] = "protected_unverified_existing" if key in protected else reason(
                        collection, filing, scope, metric)
                    counts[states[metric]] += 1
                else:
                    category = "existing" if value.category == "baseline" else value.category
                    counts[category] += 1
                    after[metric] = 1
                    states[metric] = category
                    patches.append(evidence(filing, scope, metric, value, category))
            manifest.append(dict(kind="receipt_scope", corp_code=filing.corp, rcept_no=number, scope=scope,
                                 band=band(filing.end.year), period_end=filing.end, priority=priority,
                                 before_count=sum(before.values()), recovered_count=sum(after.values()), **states))
    return patches, manifest


def proved_scopes(facts, filing):
    scopes = set(facts.ledger.scopes[filing.number])
    for scope in SCOPES:
        if any(facts.select(table, (filing.number, scope, metric)) is not None
               for table in (facts.direct, facts.cumulative) for metric in METRICS):
            scopes.add(scope)
    return [scope for scope in SCOPES if scope in scopes]


def evidence(filing, scope, metric, value, category):
    return dict(zip(VERSION, filing.key(scope))) | dict(
        stock_code=filing.stock or None, report_code=filing.code, original_receipt=filing.original or None,
        receipt_version=filing.version or None, fiscal_year=filing.year, fiscal_quarter=filing.quarter,
        metric=metric, amount_krw=value.amount, currency="KRW", unit="won",
        equity_definition=EQUITY[scope] if metric == "equity" else None,
        method=value.method, source=value.source, recovery_source=category,
        prior_input_receipt=value.input_receipt or None, prior_input_available_on=value.input_available,
        max_input_available_on=max(filing.available, value.input_available or filing.available),
    )


def transitions(periods):
    by_corp = defaultdict(list)
    for (corp, _), filings in periods.items():
        by_corp[corp].extend(filings)
    out = {}
    for corp, rows in by_corp.items():
        latest = {}
        current_period = date.min
        dates, versions = [], []
        for f in sorted(rows, key=lambda f: (f.available, f.end, f.number)):
            current_period = max(current_period, f.end)
            if f.end != current_period:
                continue
            old = latest.get(f.end)
            same_day = old is not None and old.available == f.available
            selected = None if same_day else f
            latest[f.end] = f
            if dates and dates[-1] == f.available:
                versions[-1] = selected
            else:
                dates.append(f.available)
                versions.append(selected)
        out[corp] = dates, versions
    return out


def monthly_anchor(row, collection, asof, at):
    ledger = collection.facts.ledger
    if not truth(row["issuer_timing_ok"]) or row["corp_code"] not in ledger.corps:
        return None, None, "issuer_unverified"
    if field(row, "currency") not in (None, "KRW") or (
            (source_day := day(row["source_input_available_on"])) is not None and source_day > at):
        return None, None, "panel_currency_or_input_clock_unverified"
    number = receipt(row["receipt"])
    corp, end = row["corp_code"], day(row["period_end"])
    received, available = day(row["receipt_date"]), day(row["financial_available_on"])
    scope = field(row, "scope") if field(row, "scope") in SCOPES else None
    if number:
        filing = ledger.usable(number)
        if (not filing or filing.corp != corp or end not in (None, filing.end)
                or received not in (None, filing.received) or available not in (None, filing.available)
                or filing.available > at):
            return None, None, "panel_receipt_unverified"
        candidates = collection.periods[corp, filing.end]
        current = [f for f in candidates if filing.available <= f.available <= at]
        if len(current) != 1 or current[0].number != number:
            return None, None, "panel_receipt_superseded_or_ambiguous"
    elif end is not None:
        candidates = [f for f in collection.periods.get((corp, end), []) if f.available <= at]
        filing = candidates[-1] if candidates else None
        if (filing is None or len(candidates) > 1 and candidates[-2].available == filing.available
                or received not in (None, filing.received) or available not in (None, filing.available)):
            return None, None, "no_unambiguous_period_receipt"
    else:
        days, filings = asof.get(corp, ([], []))
        idx = bisect_right(days, at) - 1
        filing = filings[idx] if idx >= 0 else None
        if not filing or received not in (None, filing.received) or available not in (None, filing.available):
            return None, None, "no_unambiguous_period_receipt"
    scopes = proved_scopes(collection.facts, filing)
    if scope is None:
        scope = scopes[0] if scopes else None
    if scope is None:
        return filing, None, "scope_unverified"
    return filing, scope, ""


def monthly_patches(panel, collection, bands):
    output = []
    asof = transitions(collection.periods)
    issuer = defaultdict(dict)
    for row in panel.to_dict("records"):
        at = day(row["dt"])
        group = band(at.year)
        filing, scope, clock_error = (None, None, "")
        missing = [metric for metric in METRICS if pd.isna(row[metric])]
        if missing:
            filing, scope, clock_error = monthly_anchor(row, collection, asof, at)
        for metric in METRICS:
            count = bands[group, "security_month", metric]
            count["eligible"] += 1
            if metric not in missing:
                if (truth(row["issuer_timing_ok"]) and truth(row["financial_timing_ok"])
                        and field(row, "scope") in SCOPES
                        and field(row, metric + "_currency", "currency") == "KRW"
                        and money(row[metric]) is not None
                        and (metric != "equity" or field(row, "equity_definition") == EQUITY[row["scope"]])):
                    state = "before"
                else:
                    state = "protected_unverified_existing"
            else:
                value = (collection.facts.value(filing, scope, metric, collection.periods)
                         if filing and scope and not clock_error else None)
                if value:
                    state = "existing" if value.category == "baseline" else value.category
                    output.append(evidence(filing, scope, metric, value, state) | {
                        "dt": at, "market": row["market"], "code": row["code"],
                        "receipt": filing.number, "financial_available_on": filing.available,
                        "panel_receipt": receipt(row["receipt"]) or None,
                        "panel_scope": row["scope"] if field(row, "scope") in SCOPES else None,
                    })
                else:
                    state = clock_error or reason(collection, filing, scope, metric)
            count[state] += 1
            if truth(row["issuer_timing_ok"]) and row["corp_code"]:
                states = issuer[group, metric].setdefault((row["corp_code"], at), set())
                states.add(state)
    for (group, metric), rows in issuer.items():
        count = bands[group, "issuer_month", metric]
        for states in rows.values():
            count["eligible"] += 1
            # An issuer-month can appear under several securities.
            selected = next((s for s in ("before", "existing", "new") if s in states), None)
            count[selected or (next(iter(states)) if len(states) == 1 else "multiple_reasons")] += 1
    return output


def write_atomic(path, writer):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    part = Path(name)
    try:
        writer(part)
        if not part.is_file() or part.stat().st_size == 0:
            raise RuntimeError(f"empty output: {path.name}")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def write_supplement(directory, name, rows, *, monthly=False):
    dates = {"period_end", "receipt_date", "available_on", "prior_input_available_on", "max_input_available_on",
             "dt", "financial_available_on"}
    fields = VERSION + ["stock_code", "report_code", "original_receipt", "receipt_version", "fiscal_year", "fiscal_quarter",
                        "metric", "amount_krw", "currency", "unit", "equity_definition", "method", "source",
                        "recovery_source", "prior_input_receipt", "prior_input_available_on", "max_input_available_on"]
    if monthly:
        fields = MONTH + fields + ["receipt", "financial_available_on", "panel_receipt", "panel_scope"]
    keys = (MONTH if monthly else VERSION) + ["metric"]
    seen = set()
    for row in rows:
        key = tuple(row[c] for c in keys)
        start = quarter_start(row["period_end"])
        if (key in seen or not row["period_end"] < row["receipt_date"] < row["available_on"]
                or row["max_input_available_on"] != row["available_on"]
                or field(row, "scope") not in SCOPES or row["currency"] != "KRW" or row["unit"] != "won"
                or row["metric"] == "equity" and field(row, "equity_definition") != EQUITY[row["scope"]]
                or row["metric"] != "equity" and (row["period_end"] - start).days not in range(89, 92)
                or row["method"] == "cumulative_difference" and (
                    not row["prior_input_receipt"] or not row["prior_input_available_on"] <= row["available_on"])
                or monthly and (row["available_on"] > row["dt"]
                                or row["panel_receipt"] not in (None, row["rcept_no"])
                                or row["panel_scope"] not in (None, row["scope"]))):
            raise RuntimeError(f"invalid supplement key: {key}")
        seen.add(key)
    types = {"amount_krw": pa.int64(), "fiscal_year": pa.int16(), "fiscal_quarter": pa.int8()}
    schema = pa.schema([(key, pa.date32() if key in dates else types.get(key, pa.string())) for key in fields])
    table = pa.Table.from_pylist(rows, schema)
    write_atomic(directory / name, lambda path: pq.write_table(table, path, compression="zstd"))


def save(args, panel, history, slots, targets, collection, sources, state):
    bands = defaultdict(Counter)
    patch, receipts = history_patches(history, collection, targets, bands)
    monthly = monthly_patches(panel, collection, bands)
    occupied = set()
    for metric in METRICS:
        ids = panel.loc[panel[metric].notna(), MONTH]
        occupied.update((day(dt), market, code, metric) for dt, market, code in ids.itertuples(index=False, name=None))
    if any((r["dt"], r["market"], r["code"], r["metric"]) in occupied for r in monthly):
        raise RuntimeError("monthly patch overlaps a populated STEP 26 value")
    available = defaultdict(list)
    for number in targets:
        filing = collection.facts.ledger.filings[number]
        available[filing.corp, period_id(filing.end)].append(filing)
    for (corp, end), (priority, cutoff) in slots.items():
        count = bands[coverage_band(corp, end.year), "issuer_quarter", "filing"]
        count["eligible"] += 1
        matches = [f for f in available[corp, period_id(end)] if f.available <= cutoff]
        if matches:
            count["before"] += 1
        else:
            ledger = collection.facts.ledger
            if (corp, period_id(end)) in ledger.unlinked_periods:
                cause = "receipt_availability_unverified"
            elif any(lo <= end + timedelta(days=1) and hi >= cutoff for lo, hi in ledger.list_ranges[corp]):
                cause = "no_matching_periodic_report"
            elif (cutoff - end).days < (90 if end.month == 12 else 45):
                cause = "report_not_yet_observed_at_cutoff"
            else:
                cause = "periodic_report_list_incomplete"
            count[cause] += 1
            receipts.append(dict(kind="issuer_quarter", corp_code=corp, period_end=end, priority=priority,
                                 band=band(end.year), state=cause))
    calls = list(collection.dart.db.execute("""
        SELECT endpoint,request_key,priority,status,COUNT(*) FROM calls
        GROUP BY endpoint,request_key,priority,status ORDER BY priority,endpoint,request_key,status
    """))
    totals = Counter()
    for endpoint, key, priority, status, n in calls:
        parts = key.split("|")
        label = "2024–2026" if priority < 2 else "2014–2023"
        receipts.append(dict(kind="api_request", endpoint=endpoint, request_id=key, priority=priority,
                             band=label, rcept_no=parts[0] if endpoint == "document.xml" else None,
                             corp_code=parts[0] if endpoint != "document.xml" else None,
                             scope=parts[3] if endpoint == "fnlttSinglAcntAll.json" else None,
                             state=status, api_calls=n))
        totals[label, endpoint] += n

    coverage = []
    for (label, unit, metric), count in sorted(bands.items()):
        eligible = count["eligible"]
        existing, new, before = count["existing"], count["new"], count["before"]
        final = before + existing + new
        residual = eligible - final
        reasons = {k: n for k, n in count.items() if k not in {"eligible", "before", "existing", "new"} and n}
        if residual != sum(reasons.values()):
            raise RuntimeError("coverage count mismatch")
        coverage.append(dict(band=label, unit=unit, metric=metric, eligible=eligible, before=before,
                             recovered_existing=existing, recovered_new=new, final=final,
                             coverage_before=before / eligible if eligible else None,
                             coverage_after=final / eligible if eligible else None, missing=residual,
                             missing_reasons=json.dumps(reasons, ensure_ascii=False, sort_keys=True),
                             run_state=state))
    for label in ("2014–2023", "2024–2026"):
        for endpoint in ("fnlttSinglAcntAll.json", "list.json", "document.xml"):
            requests = {key for name, key, priority, _, _ in calls
                        if name == endpoint and (priority < 2) == (label == "2024–2026")}
            coverage.append(dict(band=label, unit="api_request", metric=endpoint, unique_requests=len(requests),
                                 api_calls=totals[label, endpoint], run_state=state))
    sources.inventory.append(dict(kind="run", state=state, api_calls=collection.dart.calls,
                                  source="git:" + args.revision))
    args.output.mkdir(parents=True, exist_ok=True)
    # The last write makes this set eligible for the upload script.
    coverage_path = args.output / "coverage_before_after.csv"
    write_atomic(coverage_path, lambda p: pd.DataFrame(
        [{"run_state": "saving"}]).to_csv(p, index=False, encoding="utf-8-sig"))
    write_supplement(args.output, "financial_history_supplement.parquet", patch)
    write_supplement(args.output, "monthly_financial_supplement.parquet", monthly, monthly=True)
    write_atomic(args.output / "collection_manifest.csv", lambda p: pd.DataFrame(
        sources.inventory + receipts).to_csv(p, index=False, encoding="utf-8-sig"))
    write_atomic(args.output / "README.md", lambda p: p.write_text(OUTPUT_README, encoding="utf-8"))
    write_atomic(coverage_path, lambda p: pd.DataFrame(
        coverage).to_csv(p, index=False, encoding="utf-8-sig"))


OUTPUT_README = """# 분기 재무 지표 보완

- `financial_history_supplement.parquet`의 키는
  `corp_code, rcept_no, scope, period_end, receipt_date, available_on, metric`이다.
- `monthly_financial_supplement.parquet`은 STEP 26의 `dt, market, code`와 `metric`으로 결합한다.
  `metric`을 열로 피벗한 뒤 STEP 26 결측 셀에만 `amount_krw`를 적용한다.
  접수번호와 회계 범위는 보완 행의 증빙 열을 사용한다.
- `revenue_q`와 `operating_income_q`는 3개월 단독 금액이며 `equity`는 시점 잔액이다.
  연결은 지배기업 소유주 귀속 지분, 별도는 자본총계를 쓴다. 금액은 원 단위다.
- `prior_input_receipt`와 `prior_input_available_on`은 선행 누적을 차감한 경우의 근거다.
  출처는 `source`, 기존 자료 재사용과 이번 수집은 `recovery_source`에서 확인한다.
- 확보율은 지표별 종목·월, 확인된 기업·월, 접수·회계 범위 기준으로 집계한다.
  선행기간은 `pre-2014`로 표시한다. API 호출은 수집 우선순위 기준으로 집계하며 재시도를 포함한다.
- `collection_manifest.csv`에는 입력, 접수별 결과, 공시 미연결 분기와 API 요청 상태를 기록한다.
  `coverage_before_after.csv`의 `run_state`가 한도 도달이나 중단 상태이면 같은 명령으로 재개한다.
"""


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(r"D:\Valution-Based-Stock-Prediction"))
    cli.add_argument("--input-root", type=Path, action="append", default=[],
                     help="Additional local STEP 10/18/24/26/77 or OpenDART cache directory, repeatable.")
    cli.add_argument("--session-calendar", type=Path, help="Existing KRX session dates Parquet for unlinked receipts.")
    cli.add_argument("--env-file", type=Path, help="Existing OpenDART key file. Defaults to repository .env.")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--fetch-lfs", action="store_true", help="Fetch only selected Git LFS objects from origin/HEAD.")
    cli.add_argument("--offline", action="store_true", help="Reuse local data and the checkpoint without new API calls.")
    cli.add_argument("--daily-limit", type=int, default=19000)
    cli.add_argument("--interval", type=float, default=0.25)
    cli.add_argument("--extra-targets", type=Path,
                     help="STEP 35 상장폐지 수집 대상 targets.csv. 같은 폴더의 receipts.csv도 함께 읽는다.")
    args = cli.parse_args()
    args.repo = args.repo.resolve()
    args.output = (args.output or args.repo / "outputs" / STAGE).resolve()
    args.cache = (args.cache or args.repo / ".quarterly_financial_cache").resolve()
    args.input_root = [p.resolve() for p in args.input_root]
    if args.extra_targets:
        args.extra_targets = args.extra_targets.resolve()
        if not args.extra_targets.is_file():
            cli.error("--extra-targets 파일을 찾을 수 없습니다.")
    args.started = time.monotonic()
    args.last_progress = args.started
    if not 1 <= args.daily_limit <= 20000 or not np.isfinite(args.interval) or args.interval < 0.25:
        cli.error("daily-limit must be 1–20000 and interval must be at least 0.25 seconds.")
    if args.output.is_relative_to(args.repo / "data"):
        cli.error("기존 data 폴더 밖에 결과 경로를 지정하십시오.")
    if not (args.repo / "src/preprocessing/filing_facts.py").is_file():
        cli.error("STEP 26 코드가 포함된 저장소 경로를 --repo로 지정하십시오.")
    if args.cache.is_relative_to(args.output) or args.output.is_relative_to(args.cache):
        cli.error("결과 폴더와 캐시 폴더는 서로 포함할 수 없습니다.")
    return args


def run_locked(args, db):
    sys.path.insert(0, str(args.repo))
    from src.preprocessing.dart_additional_collection import receipt_documents
    from src.preprocessing.dart_additional_facts import PARSER_VERSION
    from src.preprocessing.filing_facts import document_facts, statement_metric, xbrl_facts
    from src.quality.dart_protocol import StopFetch
    from src.quality.filing_archive import root_key

    def load_key(path):
        try:
            return root_key(path)
        except StopFetch as error:
            raise ValueError("key_unavailable") from error

    sources = Sources(args.repo, args.input_root, args.fetch_lfs)
    args.revision = "373c246a68f6e6a80d8b4ba811574be0eccca2ff+local-handoff"
    if (args.repo / ".git").exists():
        rev = sources.git("rev-parse", "HEAD")
        if rev.returncode == 0:
            args.revision = os.fsdecode(rev.stdout).strip()
    panel, history = load_baseline(sources)
    extra = load_extra_targets(args.extra_targets) if args.extra_targets else None
    if extra is not None:
        EXTRA_CORPS.update(set(extra.corp_code) - set(panel.corp_code))
    ledger = Ledger(sources, panel, history, calendar_dates(sources, args.session_calendar), extra)
    add_ledgers(sources, ledger)
    if extra is not None and (listed := args.extra_targets.with_name("receipts.csv")).is_file():
        for row in pd.read_csv(listed, dtype=str).to_dict("records"):
            ledger.add_row(row)
    dart = Dart(db, args.repo, args, load_key)
    restore_lists(dart, ledger)
    slots = demands(panel, ledger)
    if extra is not None:
        extra_demands(extra, ledger, slots)
    facts = Facts(ledger, statement_metric)
    baseline_values(facts, panel, history)
    import_sidecars(sources, facts, panel)
    cached_keys = reuse_api(sources, facts)
    originals = Originals(sources, dart, facts, (receipt_documents, document_facts, xbrl_facts, PARSER_VERSION))
    collection = Collection(facts, dart, originals, cached_keys)
    restore_accounts(dart, facts)
    originals.restore()
    periods, targets = known_targets(slots, ledger)
    seen = set()
    state = "completed"
    try:
        for priority in range(3):
            # Process known evaluation receipts before consuming calls on list gaps.
            phases = (False, True) if not dart.stopped else (False,)
            for discover in phases:
                if discover:
                    discover_filings(dart, ledger, slots, priority)
                    periods, targets = known_targets(slots, ledger)
                lane = {n: p for n, p in targets.items() if p == priority and (n, p) not in seen}
                if not lane:
                    continue
                dependencies = {p.number for n in lane if (p := previous_filing(ledger.filings[n], periods))}
                reuse_facts(sources, facts, (set(lane) | dependencies) - {n for n, _ in seen})
                # Replay newly discovered receipt metadata against existing and new account caches.
                if discover:
                    cached_keys.update(reuse_api(sources, facts))
                restore_accounts(dart, facts)
                done = collection.run_lane(periods, lane, priority)
                seen.update((n, priority) for n in done)
        retryable = any(status in {"temporary_error", "800", "900"} for status in dart.attempted.values())
        state = dart.stopped or ("pending_retry" if retryable else "completed")
    except KeyboardInterrupt:
        state = "interrupted"
    except Exception:
        state = "error"
        raise
    finally:
        periods, targets = known_targets(slots, ledger)
        collection.periods = periods
        try:
            save(args, panel, history, slots, targets, collection, sources, state)
        finally:
            originals.close()
            dart.session.close()
    progress("저장", len(seen), len(targets), dart, force=True)
    return 130 if state == "interrupted" else 0 if state in {"completed", "offline"} else 2


def main():
    args = options()
    args.cache.mkdir(parents=True, exist_ok=True)
    # SQLite serializes separate processes across both Windows and POSIX.
    with closing(sqlite3.connect(args.cache / "run_lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise SystemExit("같은 캐시를 사용하는 수집 작업이 이미 실행 중입니다.") from error
        with closing(sqlite3.connect(args.cache / "checkpoint.sqlite3")) as db:
            db.execute("PRAGMA journal_mode=WAL")
            return run_locked(args, db)


if __name__ == "__main__":
    raise SystemExit(main())
