"""Link locally saved OpenDART bulk statements to verified PIT receipt history."""

from collections import Counter
import csv
from datetime import datetime
from functools import lru_cache
import io
import json
import re
import unicodedata
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .dart_account_aliases import CAPEX_PURCHASES
from .dart_additional_facts import duration_role, valuation_account
from .dart_additional_parse import LONG_SCHEMA
from .dart_archive_repair_rules import decimal
from .filing_facts import QUARTER
from .filing_repair_bulk import REPORT_NAMES, _member_layout


BULK_NAME = re.compile(
    r"(?P<year>\d{4})_(?P<quarter>[1-4])Q_(?P<kind>BS|PL|CF|CE)_(?P<stamp>\d{14})(?: \(\d+\))?\.zip"
)
CODES = {quarter: code for code, quarter in QUARTER.items()}
LEDGER = ["corp_code", "stock_code", "rcept_no", "reprt_code", "bsns_year", "rcept_dt", "rcept_dt_source",
          "available_date", "available_date_source", "period_year", "period_month", "fye_assumed",
          "is_first_filing", "is_amendment", "amend_may_change_numbers", "first_rcept_no", "n_originals"]
FAMILY = ["corp_code", "bsns_year", "reprt_code"]
STATEMENTS = {"BS": {"재무상태표": "BS"}, "PL": {"포괄손익계산서": "CIS", "손익계산서": "IS"},
              "CF": {"현금흐름표": "CF"}}
SCOPE_SUFFIX = re.compile(r"-\s*(연결|별도|개별)\s*(?:재무\s*제표)?\s*$")
PL_SCOPE_SUFFIX = re.compile(r"-\s*(연결|별도|개별)\s*(?:재무\s*제표)?(?:\s*\(선택\))?\s*$")
bulk_account = lru_cache(maxsize=16384)(valuation_account)
PL_METRICS = {"operating_income", "revenue"}
PL_MEMBER_SCOPE = re.compile(r"_(?:포괄)?손익계산서(?:_(연결|별도|개별))?_\d{8}\.(?:txt|tsv)$", re.I)


def receipt_index(ledger, history, validation, export_day, year, code, *, coverage_extension=None,
                  independent_scope=False):
    """Admit only original amounts with no potentially changing revision through export."""
    ledger_end = ledger.rcept_dt.max()
    coverage_end, later_filings = coverage_extension or (ledger_end, {})
    if validation.get("failed_windows") != 0 or max(ledger_end, coverage_end) < export_day:
        return {}, "ledger_does_not_cover_export"
    source = ledger.loc[ledger.bsns_year.eq(year) & ledger.reprt_code.eq(code) &
                        ledger.rcept_dt.le(export_day)].copy()
    if export_day > ledger_end:
        source = source.loc[~source.corp_code.map(later_filings).le(export_day)]
    if source.empty:
        return {}, "no_ledger_families"
    if independent_scope:
        source["unique_stock_issuer"] = source.groupby(
            ["stock_code", "period_year", "period_month"]).corp_code.transform("nunique").eq(1)
    # A family covers the business year/report type even when a correction's
    # period cannot be parsed. Such rows still block attribution.
    blocked = (source.amend_may_change_numbers.ne(False) | source.fye_assumed.ne(False)
               | source.rcept_dt_source.ne("actual") | source.period_year.isna()
               | source.period_month.isna() | source.first_rcept_no.isna()
               | source.n_originals.ne(1) | source.rcept_no.duplicated(keep=False))
    original = source.is_first_filing.eq(True) & source.is_amendment.eq(False)
    groups = source.groupby(FAMILY, sort=False)
    safe = (~blocked.groupby([source[c] for c in FAMILY], sort=False).transform("any")
            & original.groupby([source[c] for c in FAMILY], sort=False).transform("sum").eq(1)
            & groups.first_rcept_no.transform("nunique").eq(1))
    source = source.loc[safe & source.available_date_source.eq("next_trading_day")].copy()
    source["period_end"] = pd.to_datetime({"year": source.period_year, "month": source.period_month, "day": 1}
                                         ) + pd.offsets.MonthEnd(0)
    source = source.rename(columns={"rcept_dt": "receipt_date", "available_date": "available_on"})
    keys = ["corp_code", "stock_code", "rcept_no", "period_end", "receipt_date", "available_on"]
    verified = history.loc[history.version_verified.eq(True) & history.currency.eq("KRW")
                           & history.fiscal_quarter.eq(QUARTER[code]) & history.scope.isin(["CFS", "OFS"])
                           & history.ordering_end.eq(history.period_end)
                           & history.max_input_available_date.le(history.available_on),
                           [*keys, "scope"]].drop_duplicates()
    source = source.loc[source.period_end.lt(source.receipt_date) & source.receipt_date.lt(source.available_on)
                        & source.rcept_no.str[:8].eq(source.receipt_date.dt.strftime("%Y%m%d"))].copy()
    linked = source.merge(verified, on=keys, validate="one_to_many").assign(scope_from_history=True)
    if independent_scope:
        identified = source.loc[source.unique_stock_issuer & source.corp_name.notna()]
        eligible = identified.merge(pd.DataFrame({"scope": ["CFS", "OFS"]}), how="cross")
        eligible = eligible.merge(linked[[*keys, "scope"]].assign(scope_from_history=True),
                                  on=[*keys, "scope"], how="left", validate="one_to_one")
        linked = pd.concat([linked, eligible.loc[eligible.scope_from_history.isna()].assign(scope_from_history=False)],
                           ignore_index=True)
    source = linked
    lookup = ["stock_code", "period_end", "scope"]
    # Multiple number-preserving receipts from the same issuer may be valid.
    # A ticker shared by different issuers in this context is never inferred.
    same_issuer = source.groupby(lookup).corp_code.transform("nunique").eq(1)
    return {key: tuple(group.itertuples(index=False)) for key, group in source.loc[same_issuer].groupby(lookup)}, None


def current_columns(columns, kind, quarter):
    period = ("1분기", "반기", "3분기", "")[quarter - 1]
    leaf = f"당기{period}말" if period else "당기"
    if kind == "BS":
        return [(columns[leaf], 0)] if leaf in columns else []
    if kind == "CF":
        heading = f"당기{period}"
        position = columns.get(heading, columns.get(leaf))
        return [(position, quarter * 3)] if position is not None else []
    if quarter == 4:
        return [(columns["당기"], 12)] if "당기" in columns else []
    if quarter == 1 and leaf in columns:
        return [(columns[leaf], 3)]
    return [(position, 3 if heading.endswith("3개월") else quarter * 3)
            for heading, position in columns.items()
            if heading.startswith("당기") and heading.endswith(("3개월", "누적"))]


def pl_columns(columns, quarter):
    """Read only explicitly labelled interim columns and full-year comparatives."""
    result = [(pos, months, 0, quarter) for pos, months in current_columns(columns, "PL", quarter)]
    word = ("1분기", "반기", "3분기", "")[quarter - 1]
    for heading, pos in columns.items():
        if heading in {"전기", "전전기"}:
            result.append((pos, 12, 1 if heading == "전기" else 2, 4))
        elif quarter < 4 and heading in {f"전기{word}말", f"전기{word}3개월", f"전기{word}누적"}:
            if heading.endswith("말") and quarter != 1:
                continue
            months = quarter * 3 if heading.endswith("누적") else 3
            result.append((pos, months, 1, quarter))
    return result


def statement_rows(text, member, name, checksum, kind, quarter, index, audit, *, pl_periods=None):
    reader = csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
    columns = _member_layout(next(reader, []), member, audit)
    fields = ["종목코드", "결산기준일", "보고서종류", "재무제표종류", "통화", "항목코드", "항목명"]
    positions = [columns[field] for field in fields]
    last_required = max(*positions, columns["회사명"])
    member_match = PL_MEMBER_SCOPE.search(member)
    member_scope = ("CFS" if member_match[1] == "연결" else "OFS") if member_match else None
    amounts = (pl_columns(columns, quarter) if pl_periods is not None
               else [(pos, months, 0, quarter) for pos, months in current_columns(columns, kind, quarter)])
    if not amounts:
        audit["members_with_unverified_amount_period"] += 1
        return
    for row in reader:
        if len(row) <= last_required:
            audit["malformed_rows"] += bool(row)
            continue
        ticker, end, report, caption, currency, account, label = (row[i].strip() for i in positions)
        if currency != "KRW" or REPORT_NAMES.get(report.replace(" ", "")) != CODES[quarter]:
            audit["report_or_currency_unverified"] += 1
            continue
        scope_match = (PL_SCOPE_SUFFIX if pl_periods is not None else SCOPE_SUFFIX).search(caption)
        scope = {"연결": "CFS", "별도": "OFS", "개별": "OFS"}.get(scope_match[1]) if scope_match else None
        stmt = next((tag for phrase, tag in STATEMENTS[kind].items() if phrase in caption), "")
        if not scope or not stmt:
            audit["scope_or_statement_unverified"] += 1
            continue
        metric = bulk_account(account, label, scope, stmt)
        if not metric or (pl_periods is not None and metric not in PL_METRICS):
            continue
        # Lookup uses strings to avoid converting every statement row into a date.
        filings = index.get((ticker.strip("[]'").upper(), end, scope))
        if filings and any(not getattr(filing, "scope_from_history", True) for filing in filings):
            company = "".join(unicodedata.normalize("NFKC", row[columns["회사명"]]).split())
            filings = tuple(
                filing for filing in filings if getattr(filing, "scope_from_history", True)
                or (company and scope == member_scope
                    and company == "".join(unicodedata.normalize("NFKC", filing.corp_name).split()))
            )
        audit["mapped_rows" if filings else "receipt_not_verified"] += 1
        for position, months, lag, target_quarter in amounts:
            amount = decimal(row[position]) if position < len(row) else None
            if amount is None or not amount.is_finite():
                continue
            role = ("current", "prior", "prior2")[lag]
            if pl_periods is not None:
                audit[f"raw_{role}_cells"] += 1
            for filing in filings or ():
                origin = filing.period_end.to_period("M")
                ending = origin if lag == 0 else origin + 3 * (target_quarter - quarter) - 12 * lag
                end_date = ending.end_time.date()
                if lag:
                    known = pl_periods.get((filing.corp_code, end_date, CODES[target_quarter]))
                    if known is None or known >= filing.receipt_date:
                        audit["comparative_fiscal_period_unverified"] += 1
                        continue
                start = (ending - months + 1).start_time.date() if months else None
                period, _ = duration_role(start, end_date, end_date, [])
                value = -abs(amount) if metric in CAPEX_PURCHASES else amount
                audit["written_cells"] += 1
                if not getattr(filing, "scope_from_history", True):
                    audit["independent_scope_cells"] += 1
                yield dict(corp_code=filing.corp_code, stock_code=filing.stock_code, rcept_no=filing.rcept_no,
                           receipt_date=filing.receipt_date.date(), available_on=filing.available_on.date(),
                           bsns_year=int(filing.bsns_year), reprt_code=filing.reprt_code, source_document=name,
                           source_sha256=checksum, parser_version=("opendart-bulk-pl-2" if pl_periods is not None
                                                                   else "opendart-bulk-ledger-1"), fs_div=scope,
                           normalized_account=metric, period_start=start, period_end=end_date,
                           normalized_amount=str(value), currency=currency, account_id=account, account_nm=label,
                           source_unit="KRW", source_table=member, source_location=f"line {reader.line_num}, column {position + 1}",
                           validation_status="parsed", sj_div=stmt, period_type=period, value_role=role,
                           raw_amount=str(amount), scale=1)


def normalize_bulk(archives, ledger_path, validation_path, history, destination, *, include_pl_comparatives=False,
                   coverage_extension=None, independent_scope=False):
    ledger = pd.read_parquet(ledger_path, columns=LEDGER + (["corp_name"] if independent_scope else []))
    validation = json.loads(validation_path.read_text(encoding="utf-8-sig"))
    pl_periods = None
    if include_pl_comparatives:
        verified = ledger.loc[ledger.rcept_dt_source.eq("actual") & ledger.fye_assumed.eq(False)
                              & ledger.period_year.notna() & ledger.period_month.notna()
                              & ledger.is_first_filing.eq(True) & ledger.n_originals.eq(1)].copy()
        periods = pd.to_datetime({"year": verified.period_year, "month": verified.period_month, "day": 1})
        verified["end"] = (periods + pd.offsets.MonthEnd(0)).dt.date
        pl_periods = verified.groupby(["corp_code", "end", "reprt_code"]).rcept_dt.min().to_dict()
    seen, indices, reports = set(), {}, []
    with pq.ParquetWriter(destination, LONG_SCHEMA, compression="zstd") as output:
        for number, (original, copy, checksum) in enumerate(archives, start=1):
            match = BULK_NAME.fullmatch(original.name)
            audit = Counter()
            status = "unrecognized_filename"
            if checksum in seen:
                status = "duplicate_archive"
            elif match:
                seen.add(checksum)
                kind, year, quarter = match["kind"], int(match["year"]), int(match["quarter"])
                stamp = pd.Timestamp(datetime.strptime(match["stamp"], "%Y%m%d%H%M%S")).normalize()
                if kind not in STATEMENTS:
                    status = "no_required_accounts_for_statement"
                else:
                    key = stamp, year, CODES[quarter]
                    if key not in indices:
                        index, issue = receipt_index(
                            ledger, history, validation, *key, coverage_extension=coverage_extension,
                            independent_scope=independent_scope and kind == "PL")
                        indices[key] = ({(ticker, date.strftime("%Y-%m-%d"), scope): rows
                                         for (ticker, date, scope), rows in index.items()}, issue)
                    index, status = indices[key]
                    if status is None or (kind == "PL" and include_pl_comparatives):
                        with ZipFile(copy, metadata_encoding="cp949") as archive:
                            for member in archive.infolist():
                                if not member.filename.lower().endswith((".txt", ".tsv")) or not member.file_size:
                                    continue
                                with archive.open(member) as stream:
                                    encoding = "utf-8-sig"
                                    try:
                                        stream.readline().decode(encoding)
                                    except UnicodeDecodeError:
                                        encoding = "cp949"
                                    stream.seek(0)
                                    with io.TextIOWrapper(stream, encoding=encoding, newline="") as body:
                                        rows = list(statement_rows(body, member.filename, original.name, checksum,
                                                                   kind, quarter, index, audit,
                                                                   pl_periods=pl_periods if kind == "PL" else None))
                                    output.write_table(pa.Table.from_pylist(rows, schema=LONG_SCHEMA))
                                    audit["members"] += 1
                        if status is None:
                            status = "linked" if audit["written_cells"] else "no_verified_account_cells"
            reports.append({"archive": original.name, "sha256": checksum, "status": status, **audit})
            if number % 10 == 0 or number == len(archives):
                print(f"Local OpenDART ZIP files checked: {number:,}/{len(archives):,}", flush=True)
    return pd.DataFrame(reports).fillna({key: 0 for row in reports for key in row if key not in {"archive", "sha256", "status"}})
