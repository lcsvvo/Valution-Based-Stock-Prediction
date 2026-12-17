"""Official-source adapters for the receipt-specific financial repair."""

import csv
import io
import json
import os
import re
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_facts import METRICS, QUARTER, Fact, statement_metric
from src.quality.filing_archive import CACHE, NO_ARCHIVE, ROOT, STOP, FilingArchives, StopFetch
from src.quality.filing_archive import atomic_bytes

ALL_ACCOUNTS = "fnlttSinglAcntAll.json"
LIST = "list.json"
ARCHIVE_CACHE = ROOT / "private/11_filing_financial_repair/archives"
STATEMENTS = {"BS", "IS", "CIS"}
REPORT_CODES = {"사업": "11011", "반기": "11012"}
REPORT_NAME = re.compile(r"^\s*((?:\[[^\]]+\]\s*)*)(사업|반기|분기)\s*보고서")
REPORT_MONTH = re.compile(r"\(\s*(\d{4})\s*[.\-/]\s*(\d{1,2})\s*\)")
DAYS = re.compile(r"(?<!\d)(\d{4})\s*(?:[./-]\s*|년\s*)?(\d{2})\s*(?:[./-]\s*|월\s*)?(\d{2})(?!\d)")
BULK_FIELDS = {
    "ticker": ("종목코드", "stock_code"),
    "corp_code": ("고유번호", "법인코드", "corp_code"),
    "rcept_no": ("접수번호", "rcept_no"),
    "end": ("결산기준일", "period_end"),
    "report": ("보고서종류", "reprt_code"),
    "currency": ("통화", "currency"),
    "statement": ("재무제표종류", "sj_div"),
    "scope": ("연결별도구분", "fs_div"),
    "account_id": ("항목코드", "계정과목코드", "account_id"),
    "account_name": ("항목명", "계정과목", "계정과목명", "account_nm"),
}


def _field(row, name):
    value = row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)
    return "" if value is None or pd.isna(value) else str(value).strip()


def _dates(value):
    try:
        return tuple(date(*map(int, parts)) for parts in DAYS.findall(value))
    except ValueError:
        return ()


def _amount(value):
    value = value.replace(",", "").replace("−", "-").replace("△", "-").replace("▲", "-")
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1].strip()
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def _status(payload):
    value = _field(payload, "status")
    return value if re.fullmatch(r"[0-9]{3}", value) else "unknown"


def _load_json(path):
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError, UnicodeError):
        return None
    return value if isinstance(value, dict) else None


class RepairArchives(FilingArchives):
    """Reuse immutable archive roots and store any new attempts under STEP 11."""

    def __init__(
        self, primary=CACHE, overflow=(), *, cache=ARCHIVE_CACHE, cache_only=True,
        retry_missing=False, legacy_documents=(), legacy_xbrl=(), json_caches=(), key_file=None,
    ):
        super().__init__(cache)
        if isinstance(overflow, (str, Path)):
            overflow = (overflow,)
        self.archive_roots = tuple(dict.fromkeys([self.cache, Path(primary), *map(Path, overflow)]))
        self.legacy_documents = tuple(map(Path, legacy_documents))
        self.legacy_xbrl = tuple(map(Path, legacy_xbrl))
        self.json_caches = tuple(map(Path, json_caches))
        self.cache_only = cache_only
        self.retry_missing = retry_missing
        self.key_file = Path(key_file) if key_file else None
        self.viewer_calls = 0
        self.transport = FilingArchives(self.cache / "transport")

    @property
    def api_calls(self):
        return self.transport.calls

    def _api(self, endpoint, params):
        if self.cache_only:
            raise RuntimeError("cache-only mode attempted to call OpenDART")
        if self.transport.key is None:
            key = os.getenv("DART_API_KEY") or os.getenv("OPENDART_API_KEY")
            if not key and self.key_file:
                contents = self.key_file.read_text(encoding="utf-8-sig").strip()
                key = contents if re.fullmatch(r"[a-fA-F0-9]{40}", contents) else None
                if key is None:
                    match = re.search(
                        r"(?m)^\s*(?:export\s+)?(?:DART_API_KEY|OPENDART_API_KEY)\s*=\s*['\"]?([a-fA-F0-9]{40})",
                        contents,
                    )
                    if match:
                        key = match[1]
                if key is None:
                    raise StopFetch("configured OpenDART key file has unsupported contents")
            if key:
                if not re.fullmatch(r"[a-fA-F0-9]{40}", key):
                    raise StopFetch("OpenDART key has an unexpected format")
                self.transport.key = key
        return self.transport._get(endpoint, params)

    @staticmethod
    def _relative(receipt, report_code):
        if not re.fullmatch(r"[0-9]{14}", receipt) or (report_code and report_code not in QUARTER):
            raise ValueError("invalid OpenDART archive identity")
        return Path("xbrl" if report_code else "document") / receipt

    def _archive_evidence(self, receipt, report_code):
        relative = self._relative(receipt, report_code)
        stems = [root / relative for root in self.archive_roots]
        if report_code is None:
            stems.extend(root / receipt for root in self.legacy_documents)
        else:
            stems.extend(root / receipt for root in self.legacy_xbrl)
        observed = None
        for stem in stems:
            path = stem.with_suffix(".zip")
            if path.is_file():
                if zipfile.is_zipfile(path):
                    return path, "000", 0
                observed = observed or "corrupt_archive"
        attempts = 0
        for stem in stems:
            payload = _load_json(stem.with_suffix(".json"))
            if payload is not None and _status(payload) in NO_ARCHIVE:
                status = _status(payload)
                observed = observed or status
                if stem == self.cache / relative and isinstance(payload.get("repair_attempts"), int):
                    attempts = payload["repair_attempts"]
                    observed = status
        return None, observed or "cache_miss", attempts

    def archive_plan(self, receipt, report_code=None):
        """Predicted action for one endpoint, without requests or cache writes."""
        path, status, attempts = self._archive_evidence(receipt, report_code)
        if path is not None:
            return "000"
        if status in NO_ARCHIVE:
            if status != "014" or not self.retry_missing or attempts >= 2:
                return status
        return status if self.cache_only else "network_needed"

    def get(self, receipt, report_code=None):
        path, status, attempts = self._archive_evidence(receipt, report_code)
        if path is not None or self.cache_only or status == "013":
            return path, status
        if status == "014" and (not self.retry_missing or attempts >= 2):
            return None, status
        endpoint = "fnlttXbrl.xml" if report_code else "document.xml"
        params = {"rcept_no": receipt}
        if report_code:
            params["reprt_code"] = report_code
        content = self._api(endpoint, params)
        target = self.cache / self._relative(receipt, report_code)
        if zipfile.is_zipfile(io.BytesIO(content)):
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    if not archive.namelist() or archive.testzip() is not None:
                        raise zipfile.BadZipFile
            except zipfile.BadZipFile:
                return None, "corrupt_archive"
            path = target.with_suffix(".zip")
            atomic_bytes(path, content)
            return path, "000"
        raw_status = re.search(rb"<status>\s*([0-9]{3})\s*</status>", content)
        if raw_status:
            status = raw_status[1].decode("ascii")
        else:
            try:
                payload = json.loads(content)
                status = _status(payload) if isinstance(payload, dict) else "unknown"
            except (ValueError, UnicodeError):
                status = "unknown"
        if status in STOP or status == "800":
            self.transport._stop(f"{endpoint}: OpenDART status {status} at {receipt}")
        if status in NO_ARCHIVE:
            payload = {"status": status, "repair_attempts": attempts + 1}
            atomic_bytes(target.with_suffix(".json"), json.dumps(payload).encode("utf-8"))
        return None, status

    @staticmethod
    def _json_name(endpoint, params):
        # Same key-free convention as dart_fetch for these short request identities.
        query = "&".join(f"{key}={params[key]}" for key in sorted(params))
        return f"{endpoint}__{query}.json"

    def get_json(self, endpoint, params):
        if endpoint not in {ALL_ACCOUNTS, LIST} or any(
            not re.fullmatch(r"[A-Za-z0-9_]+", str(v)) for v in params.values()
        ):
            raise ValueError("invalid repair API request")
        name = self._json_name(endpoint, params)
        path = self.cache / "json" / name
        cached = next(
            (payload for root in (path.parent, *self.json_caches)
             if (payload := _load_json(root / name)) is not None),
            None,
        )
        if cached is not None:
            return cached
        if self.cache_only:
            return {"status": "cache_miss"}
        content = self._api(endpoint, params)
        try:
            payload = json.loads(content)
        except (ValueError, UnicodeError):
            return {"status": "invalid_json"}
        if not isinstance(payload, dict):
            return {"status": "invalid_json"}
        status = _status(payload)
        if status in STOP or status == "800":
            self.transport._stop(f"{endpoint}: OpenDART status {status}")
        if status in {"000", "013"}:
            atomic_bytes(path, content)
        return payload

    def full_accounts(self, record, fs_div, fiscal_year=None):
        params = _full_account_params(record, fs_div, fiscal_year)
        return self.get_json(ALL_ACCOUNTS, params) if params else {"status": "api_unsupported_period_or_identity"}


def _full_account_params(record, scope, year):
    corp = _field(record, "corp_code")
    year = str(year) if year is not None else _field(record, "bsns_year")
    report = _field(record, "report_code")
    if (
        scope not in {"CFS", "OFS"} or report not in QUARTER or not re.fullmatch(r"[0-9]{8}", corp)
        or not re.fullmatch(r"[0-9]{4}", year) or int(year) < 2015
    ):
        return None
    return {"corp_code": corp, "bsns_year": year, "reprt_code": report, "fs_div": scope}


def api_facts(payload, record, fs_div, fiscal_start=None, fiscal_year=None, *, period_confirmed=False,
              include_balance_totals=False):
    """Accepted facts are exact-receipt only. An undated response needs independent period proof."""
    status = _field(payload, "status")
    if status != "000":
        return [], status or "invalid_json"
    params = _full_account_params(record, fs_div, fiscal_year)
    report_ends = _dates(_field(record, "report_period_end"))
    receipt = _field(record, "rcept_no")
    received = _dates(_field(record, "receipt_date"))
    items = payload.get("list")
    if not params or len(report_ends) != 1 or not re.fullmatch(r"[0-9]{14}", receipt):
        return [], "api_unsupported_period_or_identity"
    end = report_ends[0]
    if len(received) != 1 or received[0] <= end or received[0].strftime("%Y%m%d") != receipt[:8]:
        return [], "api_receipt_metadata_mismatch"
    if not isinstance(items, list) or not items or any(not isinstance(item, dict) for item in items):
        return [], "api_invalid_rows"
    if any(_field(item, "rcept_no") != receipt for item in items):
        return [], "api_receipt_mismatch"
    if any(_field(item, key) != params[key] for item in items for key in ("corp_code", "reprt_code", "bsns_year")):
        return [], "api_identity_mismatch"
    if any(_field(item, "fs_div") not in {"", fs_div} for item in items):
        return [], "api_scope_mismatch"
    quarter = QUARTER[params["reprt_code"]]
    fiscal_start = pd.Timestamp(fiscal_start).date() if fiscal_start is not None else None
    result = []
    issues = set()
    for number, item in enumerate(items, start=1):
        statement = _field(item, "sj_div")
        if statement not in STATEMENTS:
            continue
        code = _field(item, "account_id")
        name = _field(item, "account_nm")
        metric = statement_metric(code, name, fs_div, statement, include_balance_totals=include_balance_totals)
        if metric is None:
            issues.add("api_unrecognized_accounts")
            continue
        currency = _field(item, "currency")
        if not re.fullmatch(r"[A-Z]{3}", currency):
            issues.add("api_currency_unverified")
            continue
        explicit = _field(item, "thstrm_dt")
        dates = _dates(explicit)
        if (explicit and not dates) or (dates and dates[-1] != end) or (not dates and not period_confirmed):
            issues.add("api_period_unverified")
            continue
        values = [("thstrm_amount", None)]
        if statement != "BS":
            step = pd.Timestamp(end) + pd.Timedelta(days=1)
            quarter_start = (step - pd.DateOffset(months=3)).date()
            full_start = (step - pd.DateOffset(months=3 * quarter)).date()
            start = fiscal_start
            if len(dates) == 2 and (quarter == 4 or dates[0] == full_start):
                if start is not None and start != dates[0]:
                    issues.add("api_period_mismatch")
                    continue
                start = dates[0]
            if quarter == 4 and start is not None and start <= end:
                values = [("thstrm_amount", start)]
            elif quarter < 4 and step.day == 1 and start == full_start:
                values = [("thstrm_amount", quarter_start), ("thstrm_add_amount", start)]
            else:
                issues.add("api_period_unverified")
                continue
        for column, start in values:
            amount = _amount(_field(item, column))
            if amount is None:
                continue
            unit = Decimal(10) ** min(amount.as_tuple().exponent, 0)
            reference = f"{ALL_ACCOUNTS}:{receipt}:{params['corp_code']}:{params['bsns_year']}:{params['reprt_code']}:{fs_div}:{number}:{column}"
            result.append(Fact(fs_div, metric, start, end, currency, amount, unit, "financial_statement_api",
                               reference, account_id=code, account_name=name, source_unit=currency,
                               statement=statement))
    return result, "|".join(sorted(issues)) or ("000" if result else "api_no_usable_accounts")


def _bulk_headers(row):
    fields = {re.sub(r"[\s·]", "", str(key)): (value or "").strip()
              for key, value in row.items() if key}
    return fields, {key: next((fields[k] for k in variants if k in fields), "") for key, variants in BULK_FIELDS.items()}


def _bulk_report_code(value, name):
    if value in QUARTER:
        return value
    if "사업보고서" in value:
        return "11011"
    if "반기보고서" in value:
        return "11012"
    quarter = re.search(r"(?:^|[^\d])([13])(?:분기|Q)(?:[^\d]|$)", value + ":" + name, re.IGNORECASE)
    return {"1": "11013", "3": "11014"}.get(quarter[1], "") if quarter else ""


def _bulk_statement(value, scope, name):
    text = re.sub(r"\s+", "", value)
    if not text:
        text = re.sub(r"\s+", "", name)
    if scope not in {"CFS", "OFS"}:
        scope = "CFS" if "연결" in text or "연결" in name else "OFS"
    if text in STATEMENTS:
        return scope, text
    for keyword, code in (("재무상태표", "BS"), ("포괄손익계산서", "CIS"), ("손익계산서", "IS")):
        if keyword in text:
            return scope, code
    return scope, ""


def _bulk_rows(stream, filename, index):
    def rows(text):
        for line, row in enumerate(csv.DictReader(text, delimiter="\t"), start=2):
            fields, item = _bulk_headers(row)
            end = _dates(item["end"])
            ticker = item["ticker"].strip("[]'").upper()
            report = _bulk_report_code(re.sub(r"\s+", "", item["report"]), filename)
            matches = index.get((ticker, end[0], report), ()) if len(end) == 1 else ()
            if not matches:
                continue
            scope, statement = _bulk_statement(item["statement"], item["scope"], filename)
            metric = statement_metric(item["account_id"], item["account_name"], scope, statement)
            currency = item["currency"]
            if metric not in METRICS or not re.fullmatch(r"[A-Z]{3}", currency):
                continue
            for heading, raw in fields.items():
                if not heading.startswith("당기") or (amount := _amount(raw)) is None:
                    continue
                duration = "instant" if statement == "BS" else "quarter" if "3개월" in heading else (
                    "ytd" if "누적" in heading else "year" if report == "11011" else "unverified"
                )
                for record in matches:
                    if item["corp_code"] and item["corp_code"] != _field(record, "corp_code"):
                        continue
                    if item["rcept_no"] and item["rcept_no"] != _field(record, "rcept_no"):
                        continue
                    yield {
                        "ticker": ticker, "corp_code": _field(record, "corp_code"),
                        "rcept_no": _field(record, "rcept_no"), "source_receipt": item["rcept_no"],
                        "metric": metric, "fs_div": scope, "amount": str(amount), "currency": currency,
                        "unit": currency, "period_end": end[0].isoformat(), "duration": duration,
                        "account_id": item["account_id"], "account_name": item["account_name"],
                        "source_type": "bulk_download", "source_reference": f"{filename}:{line}:{heading}",
                        "verification_status": "bulk_version_unverified",
                    }

    # Read only the header to detect the encoding. Body errors remain visible to the caller.
    header = stream.readline()
    stream.seek(0)
    for encoding in ("utf-8-sig", "utf-16") if header.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp949"):
        try:
            header.decode(encoding)
        except UnicodeError:
            continue
        with io.TextIOWrapper(stream, encoding=encoding, newline="") as text:
            yield from rows(text)
        return
    raise UnicodeError(f"unsupported OpenDART bulk encoding: {filename}")


def iter_bulk_candidates(paths, targets):
    """Stream local official ZIP/TXT/TSV files as version-unverified discovery records."""
    index = defaultdict(list)
    for row in targets:
        end = _dates(_field(row, "report_period_end"))
        if len(end) == 1:
            index[(_field(row, "ticker"), end[0], _field(row, "report_code"))].append(row)
    for path in sorted(map(Path, paths)):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    if Path(name).suffix.lower() in {".txt", ".tsv"}:
                        with archive.open(name) as member:
                            yield from _bulk_rows(member, f"{path.name}:{name}", index)
        elif path.suffix.lower() in {".txt", ".tsv"}:
            with path.open("rb") as stream:
                yield from _bulk_rows(stream, path.name, index)

def list_filing_candidates(archives, record, expected_end, code, sessions, *, min_received=None):
    """Find exact issuer and period titles by OpenDART list, retaining each receipt version."""
    corp = _field(record, "corp_code")
    ticker = _field(record, "ticker")
    if not re.fullmatch(r"[0-9]{8}", corp) or not re.fullmatch(r"[A-Z0-9]{6}", ticker):
        return [], "invalid_historical_issuer"
    title_kind = {"11011": "사업", "11012": "반기", "11013": "분기", "11014": "분기"}.get(code)
    if title_kind is None:
        return [], "report_kind_unverified"
    start = max(expected_end + timedelta(days=1), min_received or expected_end)
    # Late filing and corrections require exact receipt dates. This is a bounded search window.
    last = max(start + timedelta(days=180), expected_end + timedelta(days=240))
    rows = []
    for page in range(1, 11):
        payload = archives.get_json(LIST, {
            "bgn_de": start.strftime("%Y%m%d"), "corp_code": corp, "end_de": last.strftime("%Y%m%d"),
            "page_count": "100", "page_no": str(page), "pblntf_ty": "A",
        })
        status = _field(payload, "status") or "unknown"
        if status != "000":
            return rows, status
        items = payload.get("list", [])
        if not isinstance(items, list):
            return rows, "invalid_list_payload"
        for item in items:
            report = _field(item, "report_nm")
            match = REPORT_NAME.match(report)
            period = REPORT_MONTH.search(report)
            receipt = _field(item, "rcept_no")
            dates = _dates(_field(item, "rcept_dt"))
            if (not match or match[2] != title_kind or not period
                    or (int(period[1]), int(period[2])) != (expected_end.year, expected_end.month)
                    or _field(item, "corp_code") != corp or _field(item, "stock_code") != ticker
                    or not re.fullmatch(r"[0-9]{14}", receipt) or len(dates) != 1):
                continue
            received = dates[0]
            if received.strftime("%Y%m%d") != receipt[:8] or not start <= received <= last:
                continue
            index = sessions.searchsorted(pd.Timestamp(received), side="right")
            if index == len(sessions):
                continue
            rows.append({
                "ticker": ticker, "corp_code": corp, "rcept_no": receipt, "receipt_date": str(received),
                "available_date": str(sessions[index].date()), "correction_tag": match[1].strip(),
                "report_period_end": str(expected_end), "report_code": code, "task": "official_list_repair",
                "cached_current_accounts": 0, "xbrl_status": "", "document_status": "",
                "collection_status": "newly_mapped", "missing_accounts": "|".join(METRICS),
                "verification_issues": "", "ambiguous_keys": 0, "fact_count": 0,
            })
        try:
            total_pages = int(payload.get("total_page", 1))
        except (TypeError, ValueError):
            return rows, "list_pagination_unverified"
        if page >= total_pages:
            return rows, "000"
    return rows, "list_pagination_incomplete"

DART_ROOT = "https://dart.fss.or.kr"
VIEWER_TITLE = re.compile(r"^\s*(?:[IVX]+|\d+)[.)]\s*(?:연결|별도|개별)?\s*재무제표\s*$")
NODE = re.compile(r"\bvar\s+node\d+\s*=\s*\{\};")
NODE_FIELD = re.compile(r"""node\d+\[['"](\w+)['"]\]\s*=\s*"([^"\r\n]*)"\s*;""")
VIEWER_FIELDS = ("rcpNo", "dcmNo", "eleId", "offset", "length", "dtd")


def viewer_items(html, receipt):
    """Use official navigation nodes bound to the requested receipt."""
    seen = set()
    for block in NODE.split(html):
        item = dict(NODE_FIELD.findall(block))
        title = item.get("text", "")
        if not VIEWER_TITLE.fullmatch(title) or item.get("rcpNo") != receipt:
            continue
        if not all(re.fullmatch(r"[0-9]+", item.get(key, "")) for key in VIEWER_FIELDS[:-1]):
            continue
        if not re.fullmatch(r"dart[0-9]*\.xsd", item.get("dtd", "")):
            continue
        key = tuple(item[field] for field in VIEWER_FIELDS)
        if key not in seen:
            seen.add(key)
            yield title, {field: item[field] for field in VIEWER_FIELDS}


def viewer_fallback(archives, receipt, report_end, max_calls, *, include_balance_totals=False):
    """Return exact-receipt HTML statements, preserving the public URL as evidence."""
    from dataclasses import replace
    from urllib.error import URLError
    from urllib.parse import urlencode
    from urllib.request import Request
    from lxml import etree
    from src.preprocessing.filing_facts import ParserDiagnostics, statement_sections

    audit = ParserDiagnostics(include_balance_totals=include_balance_totals)
    collected = []
    directory = archives.cache / "viewer" / receipt

    def get(url, target):
        if target.is_file():
            return target.read_bytes()
        if archives.cache_only or archives.viewer_calls >= max_calls:
            return None
        archives.viewer_calls += 1
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with archives.opener.open(request, timeout=15) as response:
                body = response.read(20_000_001)
        except (URLError, OSError):
            return None
        if len(body) > 20_000_000:
            return None
        atomic_bytes(target, body)
        return body

    cover_url = f"{DART_ROOT}/dsaf001/main.do?rcpNo={receipt}"
    cover = get(cover_url, directory / "main.html")
    if not cover:
        return collected, audit, "viewer_unavailable"
    items = list(viewer_items(cover.decode("utf8", "replace"), receipt))
    if not items:
        return collected, audit, "viewer_statement_nodes_unrecognized"
    for title, params in items:
        url = f"{DART_ROOT}/report/viewer.do?{urlencode(params)}"
        raw = get(url, directory / f"{params['dcmNo']}-{params['eleId']}.html")
        if not raw:
            continue
        try:
            root = etree.HTML(raw, parser=etree.HTMLParser(no_network=True, encoding="utf8"))
            body = root.find(".//body")
            if body is None:
                continue
            section = etree.Element("SECTION-2")
            etree.SubElement(section, "TITLE").text = title
            for item in body:
                for node in item.iter():
                    if isinstance(node.tag, str):
                        node.tag = node.tag.upper()
                        for attr in ("colspan", "rowspan"):
                            if attr in node.attrib:
                                node.set(attr.upper(), node.attrib[attr])
                if item.tag in {"P", "TABLE"}:
                    section.append(item)
            facts = statement_sections(section, receipt, report_end, audit, include_components=True)
        except (etree.LxmlError, ValueError, AttributeError):
            audit.reasons["viewer_html_structure_unrecognized"] += 1
            continue
        collected.extend(replace(fact, source="official_document", reference=f"{url}#{fact.reference}")
                         for fact in facts)
    return collected, audit, "000" if collected else "viewer_no_verified_statements"
