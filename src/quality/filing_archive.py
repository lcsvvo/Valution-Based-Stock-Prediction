"""Download OpenDART archives by receipt, with a persistent key-free cache."""

import io
import json
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.quality.dart_protocol import BASE, StopFetch

ROOT = Path(__file__).resolve().parents[2]

CACHE = ROOT / "private/10_filing_financials/archives"
NO_ARCHIVE = {"013", "014"}
STOP = {"010", "011", "012", "020", "901"}


def root_key(path=None):
    """Read the project's .env, including a file containing only the issued key."""
    path = Path(path) if path is not None else ROOT / ".env"
    if not path.is_file():
        raise StopFetch("root .env is missing")
    key = path.read_text(encoding="utf-8-sig").strip()
    if re.fullmatch(r"[a-fA-F0-9]{40}", key):
        return key
    match = re.search(
        r"""(?m)^\s*(?:export\s+)?(?:DART_API_KEY|OPENDART_API_KEY)\s*=\s*['"]?([a-fA-F0-9]{40})['"]?\s*(?:#.*)?$""",
        key,
    )
    if not match:
        raise StopFetch("OpenDART key format in root .env is unsupported")
    return match[1]


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class FilingArchives:
    def __init__(self, cache=CACHE, archive_overflow=None):
        self.cache = Path(cache)
        self.archive_overflow = Path(archive_overflow) if archive_overflow is not None else None
        self.opener = urllib.request.build_opener(NoRedirect)
        self.key = None
        self.calls = 0
        self.max_calls = None
        self.last_call = 0.0
        self.lock = threading.Lock()
        self.stopped = None

    def get(self, receipt, report_code=None, *, cached_only=False):
        if not re.fullmatch(r"\d{14}", receipt):
            raise ValueError("invalid receipt number")
        if report_code is not None and report_code not in {"11011", "11012", "11013", "11014"}:
            raise ValueError("invalid report code")
        endpoint = "fnlttXbrl.xml" if report_code else "document.xml"
        params = {"rcept_no": receipt}
        if report_code:
            params["reprt_code"] = report_code
        relative = Path("xbrl" if report_code else "document") / receipt
        stem = self.cache / relative
        archive, negative = stem.with_suffix(".zip"), stem.with_suffix(".json")
        if self.archive_overflow is not None and not archive.is_file() and not negative.is_file():
            stem = self.archive_overflow / relative
            archive, negative = stem.with_suffix(".zip"), stem.with_suffix(".json")
        if archive.is_file():
            return archive, "000"
        if negative.is_file():
            return None, json.loads(negative.read_bytes())["status"]
        if cached_only:
            return None, "not_cached"
        content = self._get(endpoint, params)
        if zipfile.is_zipfile(io.BytesIO(content)):
            with zipfile.ZipFile(io.BytesIO(content)) as zipped:
                if not zipped.namelist() or zipped.testzip() is not None:
                    raise StopFetch(f"{endpoint} invalid ZIP response for {receipt}")
            atomic_bytes(archive, content)
            return archive, "000"
        try:
            status = ET.fromstring(content).findtext("status")
        except ET.ParseError:
            try:
                status = json.loads(content).get("status")
            except (UnicodeError, ValueError, AttributeError):
                status = None
        if status in NO_ARCHIVE:
            atomic_bytes(negative, json.dumps({"status": status}).encode())
            return None, status
        if status in STOP:
            checked = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")
            self._stop(f"OpenDART status {status} at {receipt} ({checked}); existing archives retained")
        safe_status = status if re.fullmatch(r"\d{3}", str(status)) else "unknown"
        raise StopFetch(f"{endpoint} unexpected status for {receipt}: {safe_status}")

    def _get(self, endpoint, params):
        for attempt in range(3):
            with self.lock:
                if self.stopped:
                    raise StopFetch(self.stopped)
                if self.max_calls is not None and self.calls >= self.max_calls:
                    raise StopFetch("configured API request budget reached")
                if self.key is None:
                    self.key = root_key()
                query = urllib.parse.urlencode({"crtfc_key": self.key, **params})
                time.sleep(max(0, self.last_call + 0.125 - time.monotonic()))
                self.last_call = time.monotonic()
                self.calls += 1
            try:
                with self.opener.open(f"{BASE}{endpoint}?{query}", timeout=35) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code in {401, 403, 429}:
                    self._stop(f"{endpoint} HTTP {error.code}; existing archives retained")
                failure = f"HTTP {error.code}"
            except (OSError, ValueError) as error:
                failure = type(error).__name__
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise StopFetch(f"{endpoint} network failure ({failure}); existing archives retained")

    def _stop(self, reason):
        with self.lock:
            self.stopped = reason
        raise StopFetch(reason) from None
