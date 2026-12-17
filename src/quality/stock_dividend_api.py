"""OpenDATA stock dividend pages and their resumable response cache."""

import hashlib
import json
import math
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from src.quality.paths import ROOT

ENDPOINT = "https://apis.data.go.kr/1160100/GetStocDiviInfoService_V2/getDiviInfo_V2"
CACHE = Path("D:/Valution-Based-Stock-Prediction-cache/16_corporate_actions")
FIELDS = {"basDt", "isinCd", "scrsItmsKcdNm", "dvdnBasDt", "cashDvdnPayDt", "stckGenrDvdnAmt"}


class DividendAPIError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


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


def service_key():
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"\s*(?:export\s+)?DATA_GO_KR_SERVICE_KEY\s*=\s*(.*?)\s*$", line)
            if match:
                value = match[1].strip().strip("\"'")
                if value:
                    return urllib.parse.unquote(value)
    raise DividendAPIError("LOCAL_KEY_MISSING")


def safe_code(value):
    result = str(value).strip()
    return result if re.fullmatch(r"[-A-Z0-9_]{1,45}", result) else "UNRECOGNIZED_STATUS"


def error_response(payload):
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return "UNRECOGNIZED_RESPONSE"
    for tag in ("returnReasonCode", "resultCode", "returnAuthMsg"):
        value = root.findtext(f".//{{*}}{tag}")
        if value:
            return safe_code(value)
    return "UNRECOGNIZED_RESPONSE"


@dataclass(frozen=True)
class Page:
    total: int
    number: int
    size: int
    rows: list


def decode_page(payload):
    try:
        data = json.loads(payload)
    except (UnicodeError, ValueError):
        raise DividendAPIError(error_response(payload)) from None
    if not isinstance(data, dict):
        raise DividendAPIError("UNRECOGNIZED_RESPONSE")
    outer = data.get("response") or data.get("OpenAPI_ServiceResponse") or {}
    header = outer.get("header", {}) if isinstance(outer, dict) else {}
    code = safe_code(header.get("resultCode") or header.get("returnReasonCode") or "UNRECOGNIZED_STATUS")
    if code not in {"00", "0", "000", "0000"}:
        raise DividendAPIError(code)
    try:
        body = outer["body"]
        items = body.get("items") or {}
        rows = items.get("item", []) if isinstance(items, dict) else items
        if isinstance(rows, dict):
            rows = [rows]
        page = Page(int(body["totalCount"]), int(body["pageNo"]), int(body["numOfRows"]), rows or [])
    except (KeyError, TypeError, ValueError, AttributeError):
        raise DividendAPIError("INVALID_PAGE_METADATA") from None
    if not isinstance(page.rows, list) or any(not isinstance(row, dict) or not FIELDS <= row.keys() for row in page.rows):
        raise DividendAPIError("UNEXPECTED_DIVIDEND_FIELDS")
    return page


class DividendAPI:
    def __init__(self, cache):
        self.cache = Path(cache)
        self.opener = urllib.request.build_opener(NoRedirect)
        self.key = None

    def folder(self, filters, size):
        query = json.dumps({"filters": filters, "size": size}, ensure_ascii=True, sort_keys=True)
        return self.cache / "responses" / hashlib.sha256(query.encode()).hexdigest()[:16]

    def page(self, number, size, **filters):
        folder = self.folder(filters, size)
        path = folder / f"page_{number:05d}.json"
        if path.is_file():
            return self.checked(path.read_bytes(), number, size)
        if self.key is None:
            self.key = service_key()
        args = urllib.parse.urlencode({"serviceKey": self.key, "pageNo": number, "numOfRows": size,
                                       "resultType": "json", **filters})
        try:
            with self.opener.open(ENDPOINT + "?" + args, timeout=45) as response:
                payload = response.read()
        except urllib.error.HTTPError as error:
            try:
                code = error_response(error.read(5000))
            except OSError:
                code = "NO_ERROR_BODY"
            raise DividendAPIError(f"HTTP_{error.code} {code}") from None
        except (OSError, ValueError) as error:
            raise DividendAPIError(type(error).__name__) from None
        if any(key and key.encode() in payload for key in (self.key, urllib.parse.quote(self.key, safe=""))):
            raise DividendAPIError("CREDENTIAL_IN_RESPONSE")
        page = self.checked(payload, number, size)
        atomic_bytes(path, payload)
        return page

    @staticmethod
    def checked(payload, number, size):
        page = decode_page(payload)
        if page.number != number or page.size != size or page.total < 0:
            raise DividendAPIError("PAGE_METADATA_MISMATCH")
        expected = min(size, max(0, page.total - (number - 1) * size))
        if len(page.rows) != expected:
            raise DividendAPIError("PAGE_ROW_COUNT_MISMATCH")
        return page


def verify_pilot(api):
    from src.private_evidence import read_evidence

    first = api.page(1, 5)
    second = api.page(2, 5)
    dates = {str(row["basDt"]) for row in first.rows + second.rows}
    if len(dates) != 1 or not re.fullmatch(r"\d{8}", next(iter(dates))):
        raise DividendAPIError("SNAPSHOT_DATE_UNRESOLVED")
    anchor = dates.pop()
    pinned = api.page(1, 5, basDt=anchor)
    issuer = api.page(1, 500, stckIssuCmpyNm=read_evidence("dividend_pilot_issuer"), basDt=anchor)
    history = sorted(str(row["dvdnBasDt"]) for row in issuer.rows if re.fullmatch(r"\d{8}", str(row["dvdnBasDt"])))
    share_classes = {str(row.get("scrsItmsKcd", "")) for row in issuer.rows}
    if (first.total != second.total or first.total != pinned.total or first.rows == second.rows
            or first.rows != pinned.rows or not any(d.startswith("2014") for d in history)
            or not {"0101", "0201"} <= share_classes):
        raise DividendAPIError("PILOT_VALIDATION_FAILED")
    return {"basDt": anchor, "expected_rows": first.total, "sample_issuer_rows": len(issuer.rows),
            "sample_oldest_record_date": history[0], "sample_latest_record_date": history[-1]}


def collect_snapshot(api, pilot, size=1000):
    anchor = pilot["basDt"]
    total = pilot["expected_rows"]
    pages = math.ceil(total / size)
    status = "complete"
    rows = []
    last_page = 0
    fingerprints = set()
    for number in range(1, pages + 1):
        try:
            page = api.page(number, size, basDt=anchor)
            digest = hashlib.sha256(json.dumps(page.rows, sort_keys=True).encode()).hexdigest()
            if page.total != total or any(str(row["basDt"]) != anchor for row in page.rows):
                raise DividendAPIError("SNAPSHOT_CONTENT_CHANGED")
            if digest in fingerprints:
                raise DividendAPIError("REPEATED_PAGE_CONTENT")
        except DividendAPIError as error:
            status = str(error)
            break
        fingerprints.add(digest)
        rows.extend(page.rows)
        last_page = number
        if number == 1 or number % 10 == 0 or number == pages:
            print(f"API pages {number}/{pages}; rows={len(rows)}", flush=True)
    progress = pilot | {"page_size": size, "expected_pages": pages, "saved_pages": last_page,
                        "received_rows": len(rows), "status": status}
    checkpoint = api.cache / "progress.json"
    encoded = json.dumps(progress, indent=2).encode()
    if not checkpoint.is_file() or checkpoint.read_bytes() != encoded:
        atomic_bytes(checkpoint, encoded)
    return rows, progress
