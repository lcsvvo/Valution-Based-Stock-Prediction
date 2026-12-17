"""Download OpenDART's public BS/PL archives and match version-unverified evidence."""

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener

import pandas as pd

from src.preprocessing.filing_facts import EQUITY, INCOME, METRICS, OF_EQUITY, OF_INCOME, QUARTER, statement_metric
from src.preprocessing.filing_repair_sources import _amount, _dates
from src.quality.filing_archive import ROOT, NoRedirect, atomic_bytes

HOST = "https://opendart.fss.or.kr"
LANDING = HOST + "/disclosureinfo/fnltt/dwld/main.do"
CATALOGUE = HOST + "/disclosureinfo/fnltt/dwld/list.do"
DOWNLOAD = HOST + "/cmm/downloadFnlttZip.do"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
NAVIGATION_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": LANDING,
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-User": "?1",
}
LINK = re.compile(
    r"download_ext002\('(?P<year>[0-9]{4})','(?P<report>FQ|HY|TQ|FY)',\s*"
    r"'(?P<statement>BS|PL)',\s*'(?P<file>[0-9]{4}_[1-4]Q_(?:BS|PL)_[0-9]{14}\.zip)'\)"
)
REPORT = {"FQ": "11013", "HY": "11012", "TQ": "11014", "FY": "11011"}
REPORT_NAMES = {
    "1분기보고서": "11013", "반기보고서": "11012", "3분기보고서": "11014", "사업보고서": "11011",
}
STATEMENTS = (("재무상태표", "BS"), ("포괄손익계산서", "CIS"), ("손익계산서", "IS"))
PARENT_METRIC = {OF_EQUITY: EQUITY, OF_INCOME: INCOME}
MATCH_KEYS = ["rcept_no", "metric"]
TARGETS = ["ticker", "corp_code", "rcept_no", "report_code", "report_period_end", "metric"]
CANDIDATE_FIELDS = TARGETS + [
    "fs_div", "account_id", "account_name", "currency", "amount", "duration", "company_name",
    "industry_code", "source_receipt", "source_corp_code", "source_file", "source_member",
    "source_line", "source_column", "verification_status",
]
DEFAULT_OUT = ROOT / "private/11_filing_financial_repair/agent_bulk"
DEFAULT_DATA = ROOT / "data/processed/filing_and_valuation/11_filing_financial_repair"


@dataclass(frozen=True)
class Entry:
    business_year: int
    report_code: str
    statement: str
    filename: str

    @property
    def download_url(self):
        return DOWNLOAD + "?" + urlencode({"fl_nm": self.filename})


def catalogue_entries(html):
    """Use current links published by the Korean catalogue and validate the archive identity."""
    entries = {}
    for found in LINK.finditer(html):
        year, report, statement, filename = found.group("year", "report", "statement", "file")
        code = REPORT[report]
        expected = f"{year}_{QUARTER[code]}Q_{statement}_"
        if not filename.startswith(expected):
            raise ValueError(f"OpenDART bulk archive has a mismatched identity: {filename}")
        key = int(year), code, statement
        entry = Entry(*key, filename)
        if key in entries and entries[key] != entry:
            raise ValueError(f"OpenDART bulk catalogue supplies multiple archives for {key}")
        entries[key] = entry
    if not entries:
        raise ValueError("OpenDART bulk catalogue contains no recognized BS/PL download links")
    return [entries[key] for key in sorted(entries)]


def _opener():
    opener = build_opener(NoRedirect, HTTPCookieProcessor(CookieJar()))
    opener.addheaders = [("User-Agent", USER_AGENT)]
    return opener


def fetch_catalogue(destination):
    opener = _opener()
    with opener.open(LANDING, timeout=25):
        pass
    request = Request(CATALOGUE, data=b"", headers={"Referer": LANDING, "X-Requested-With": "XMLHttpRequest"})
    with opener.open(request, timeout=25) as response:
        content = response.read()
    entries = catalogue_entries(content.decode("utf-8"))
    atomic_bytes(destination / "catalogue.html", content)
    return entries


def _validate_zip(data):
    with zipfile.ZipFile(io.BytesIO(data), metadata_encoding="cp949") as archive:
        members = [member for member in archive.namelist() if Path(member).suffix.lower() in {".txt", ".tsv"}]
        if not members or archive.testzip() is not None:
            raise zipfile.BadZipFile("missing or invalid statement members")
    return len(members)


def download_archive(entry, directory):
    path = directory / entry.filename
    row = asdict(entry) | {"download_url": entry.download_url, "attempted": False, "http_status": "",
                          "content_type": "", "status": "", "sha256": "", "bytes": 0, "members": 0}
    if path.is_file():
        try:
            data = path.read_bytes()
            members = _validate_zip(data)
            return row | {"status": "already_cached", "sha256": hashlib.sha256(data).hexdigest(),
                          "bytes": len(data), "members": members}
        except (OSError, ValueError, zipfile.BadZipFile):
            pass
    row["attempted"] = True
    opener = _opener()
    try:
        with opener.open(LANDING, timeout=25):
            pass
        request = Request(entry.download_url, headers=NAVIGATION_HEADERS)
        with opener.open(request, timeout=45) as response:
            row["http_status"] = response.status
            row["content_type"] = response.headers.get("Content-Type", "")
            data = response.read()
        members = _validate_zip(data)
    except HTTPError as error:
        return row | {"http_status": error.code, "status": "http_error"}
    except (URLError, TimeoutError, OSError) as error:
        return row | {"status": type(error).__name__}
    except (ValueError, zipfile.BadZipFile):
        return row | {"status": "response_is_html" if data.lstrip().startswith(b"<") else "invalid_zip",
                      "bytes": len(data)}
    atomic_bytes(path, data)
    return row | {"status": "downloaded", "sha256": hashlib.sha256(data).hexdigest(),
                  "bytes": len(data), "members": members}


def _write_csv(path, rows, fields):
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, data.getvalue().encode("utf-8-sig"))


def _member_layout(heading, filename, audit):
    columns = {re.sub(r"\s+", "", text): i for i, text in enumerate(heading) if text.strip()}
    audit["receipt_labeled_members"] += int("접수번호" in columns or "rcept_no" in columns)
    audit["corp_code_labeled_members"] += int(any(label in columns for label in ("고유번호", "법인코드", "corp_code")))
    required = {"재무제표종류", "종목코드", "회사명", "업종", "결산기준일", "보고서종류", "통화", "항목코드", "항목명"}
    if missing := required.difference(columns):
        raise ValueError(f"{filename}: missing required OpenDART columns: {sorted(missing)}")
    return columns


def _period_columns(columns, code, statement):
    for heading, position in columns.items():
        if not heading.startswith("당기"):
            continue
        if statement == "BS":
            yield position, "instant"
        elif "3개월" in heading:
            yield position, "quarter"
        elif "누적" in heading:
            yield position, "ytd"
        elif code == "11011":
            yield position, "year"
        else:
            yield position, "unverified"


def _rows(text, entry, member, targets, periods, audit):
    reader = csv.reader(text, delimiter="\t")
    heading = next(reader, None)
    if heading is None:
        raise ValueError(f"{entry.filename}:{member}: empty statement")
    audit["members"] += 1
    columns = _member_layout(heading, member, audit)
    ticker_col, end_col, report_col = (columns[name] for name in ("종목코드", "결산기준일", "보고서종류"))
    type_col, account_id_col, account_name_col = (columns[name] for name in ("재무제표종류", "항목코드", "항목명"))
    currency_col, name_col, industry_col = (columns[name] for name in ("통화", "회사명", "업종"))
    receipt_col = columns.get("접수번호", columns.get("rcept_no"))
    corp_col = next((columns[name] for name in ("고유번호", "법인코드", "corp_code") if name in columns), None)
    minimum = max(ticker_col, end_col, report_col, type_col, account_id_col, account_name_col, currency_col,
                  name_col, industry_col)
    code = entry.report_code
    period_columns = list(_period_columns(columns, code, entry.statement))
    if not period_columns:
        raise ValueError(f"{entry.filename}:{member}: missing current-period amount columns")
    for row in reader:
        if len(row) <= minimum:
            audit["malformed_rows"] += int(bool(row))
            continue
        audit["rows"] += 1
        if REPORT_NAMES.get(row[report_col].strip().replace(" ", "")) != code:
            audit["report_code_mismatches"] += 1
            continue
        end = row[end_col].strip()
        if not end:
            continue
        periods.add((end, code, entry.statement))
        ticker = row[ticker_col].strip().strip("[]'").upper()
        matches = targets.get((ticker, end, code))
        if not matches:
            continue
        caption = row[type_col].strip()
        scope = "CFS" if re.search(r"-\s*연결", caption) else "OFS" if re.search(r"-\s*별도", caption) else ""
        statement = next((tag for phrase, tag in STATEMENTS if phrase in caption), "")
        if not scope or (statement == "BS") != (entry.statement == "BS"):
            audit["scope_or_statement_mismatches"] += 1
            continue
        account_id, account_name = row[account_id_col].strip(), row[account_name_col].strip()
        found = statement_metric(account_id, account_name, scope, statement)
        metric = PARENT_METRIC.get(found, found)
        if metric not in matches:
            continue
        currency = row[currency_col].strip()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            audit["currency_unverified_rows"] += 1
            continue
        source_receipt = row[receipt_col].strip() if receipt_col is not None and receipt_col < len(row) else ""
        source_corp = row[corp_col].strip() if corp_col is not None and corp_col < len(row) else ""
        for position, duration in period_columns:
            amount = _amount(row[position].strip()) if position < len(row) else None
            if amount is None:
                continue
            for target in matches[metric]:
                if (source_corp and source_corp != target["corp_code"]) or (
                    source_receipt and source_receipt != target["rcept_no"]
                ):
                    continue
                yield target | {
                    "fs_div": scope, "account_id": account_id, "account_name": account_name,
                    "currency": currency, "amount": str(amount), "duration": duration,
                    "company_name": row[name_col].strip(), "industry_code": row[industry_col].strip(),
                    "source_receipt": source_receipt, "source_corp_code": source_corp,
                    "source_file": entry.filename, "source_member": member, "source_line": reader.line_num,
                    "source_column": heading[position].strip(), "verification_status": "bulk_version_unverified",
                }


def archive_candidates(entry, path, targets, periods, audit):
    with zipfile.ZipFile(path, metadata_encoding="cp949") as archive:
        for member in archive.namelist():
            if Path(member).suffix.lower() not in {".txt", ".tsv"}:
                continue
            with archive.open(member) as stream:
                header = stream.readline()
                stream.seek(0)
                if header.startswith((b"\xff\xfe", b"\xfe\xff")):
                    encoding = "utf-16"
                else:
                    try:
                        header.decode("utf-8-sig")
                    except UnicodeError:
                        encoding = "cp949"
                    else:
                        encoding = "utf-8-sig"
                with io.TextIOWrapper(stream, encoding=encoding, newline="", errors="strict") as text:
                    yield from _rows(text, entry, member, targets, periods, audit)


def _target_data(data):
    unresolved = pd.read_parquet(data / "unresolved_facts.parquet", columns=TARGETS).fillna("").astype(str)
    if unresolved.duplicated(MATCH_KEYS).any():
        raise ValueError("unresolved receipt/account keys are not unique")
    identity = TARGETS[:2] + TARGETS[3:5]
    receipts = pd.read_parquet(data / "repaired_filing_receipts.parquet", columns=identity).fillna("").astype(str)
    groups = receipts.groupby(["ticker", "report_period_end", "report_code"])["corp_code"].nunique()
    trusted = set(groups[groups.eq(1)].index)
    index = defaultdict(lambda: defaultdict(list))
    valid = set()
    for row in unresolved.to_dict("records"):
        key = (row["ticker"], row["report_period_end"], row["report_code"])
        if (key in trusted and re.fullmatch(r"[0-9A-Z]{6}", row["ticker"]) and row["report_code"] in QUARTER
            and row["metric"] in METRICS and len(_dates(row["report_period_end"])) == 1
            and re.fullmatch(r"[0-9]{8}", row["corp_code"])):
            index[key][row["metric"]].append(row)
            valid.add((row["rcept_no"], row["metric"]))
    return unresolved, index, valid


def summarize(unresolved, candidates, periods, valid):
    roles = [{"scope": "all", "metric": "all", "year": "all"}]
    roles.extend({"scope": "metric", "metric": value, "year": "all"} for value in METRICS)
    roles.extend({"scope": "year", "metric": "all", "year": year} for year in sorted(set(unresolved["report_period_end"].str[:4])))
    outcomes = defaultdict(set)
    for row in candidates:
        if row["duration"] != "unverified":
            outcomes[row["fs_div"]].add((row["rcept_no"], row["metric"]))
    eligible = {
        (r.rcept_no, r.metric) for r in unresolved.itertuples(index=False)
        if (r.rcept_no, r.metric) in valid
        and (r.report_period_end, r.report_code, "BS" if r.metric == EQUITY else "PL") in periods
    }
    result = []
    for role in roles:
        data = unresolved
        if role["scope"] == "metric":
            data = data[data["metric"].eq(role["metric"])]
        elif role["scope"] == "year":
            data = data[data["report_period_end"].str[:4].eq(role["year"])]
        keys = set(data[MATCH_KEYS].itertuples(index=False, name=None))
        cfs = outcomes["CFS"] & keys
        ofs = outcomes["OFS"] & keys
        result.append(role | {
            "unresolved_receipt_accounts": len(keys), "valid_historical_identity": len(keys & valid),
            "observed_bulk_period_eligible": len(keys & eligible),
            "matched_cfs_candidates": len(cfs), "matched_ofs_only_candidates": len(ofs - cfs),
            "matched_any_scope": len(cfs | ofs),
            "receipt_verified": 0, "promoted_to_research": 0,
        })
    return result


def run(destination, data, download):
    directory = destination / "zips"
    entries = fetch_catalogue(destination) if download else catalogue_entries(
        (destination / "catalogue.html").read_text(encoding="utf-8")
    )
    if download:
        with ThreadPoolExecutor(max_workers=3) as workers:
            manifest = list(workers.map(lambda entry: download_archive(entry, directory), entries))
        _write_csv(destination / "archive_inventory.csv", manifest, list(manifest[0]))
        print(f"OpenDART BS/PL archive results: {dict(Counter(row['status'] for row in manifest))}", flush=True)

    unresolved, index, valid = _target_data(data)
    periods, candidates, scan = set(), [], []
    for entry in entries:
        path = directory / entry.filename
        audit = Counter()
        archive_periods = set()
        archive_rows = []
        status = "unavailable"
        if path.is_file():
            try:
                archive_rows.extend(archive_candidates(entry, path, index, archive_periods, audit))
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                status = str(error) if isinstance(error, ValueError) else type(error).__name__
            else:
                status = "scanned"
                candidates.extend(archive_rows)
                periods.update(archive_periods)
        scan.append(asdict(entry) | {
            "status": status, **{key: audit[key] for key in (
                "members", "rows", "receipt_labeled_members", "corp_code_labeled_members", "malformed_rows",
                "report_code_mismatches", "scope_or_statement_mismatches", "currency_unverified_rows",
            )},
            "candidate_rows": len(archive_rows) if status == "scanned" else 0,
        })
    _write_csv(destination / "archive_scan.csv", scan, list(scan[0]))
    candidate_frame = pd.DataFrame.from_records(candidates, columns=CANDIDATE_FIELDS)
    candidate_frame.to_parquet(destination / "bulk_candidates.parquet", index=False)
    parent = candidate_frame[
        candidate_frame["fs_div"].eq("CFS") & candidate_frame["metric"].isin([EQUITY, INCOME])
        & candidate_frame["duration"].ne("unverified")
    ]
    priority = (
        parent.groupby(["ticker", "corp_code", "rcept_no", "report_code", "report_period_end"], as_index=False)
        .agg(metrics=("metric", lambda values: "|".join(sorted(set(values)))),
             currencies=("currency", lambda values: "|".join(sorted(set(values)))),
             candidate_rows=("account_id", "size"))
    )
    priority.to_csv(destination / "parent_cfs_priority.csv", index=False, encoding="utf-8-sig")
    summary = summarize(unresolved, candidates, periods, valid)
    _write_csv(destination / "bulk_coverage.csv", summary, list(summary[0]))
    print(f"OpenDART archive scans: {dict(Counter(row['status'] for row in scan))}", flush=True)
    print(f"Rows={len(candidates)} {summary[0]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--download", action="store_true", help="refresh the official catalogue and fetch missing ZIPs")
    args = parser.parse_args()
    run(args.destination, args.data, args.download)


if __name__ == "__main__":
    main()
