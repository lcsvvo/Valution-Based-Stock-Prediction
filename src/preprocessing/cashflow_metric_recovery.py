"""Recover OCF Yield, OCF/Sales and FCF Yield with explicit, point-in-time TTM lineage.

Account rows from every local source are normalised to one long schema (see ACCOUNT_COLUMNS), linked to the
disclosure ledger for availability, reduced to receipt-level facts and turned into TTM candidates:

* Q4 (annual report): TTM = annual amount.
* Q1-Q3: TTM = prior annual + current YTD - prior-year same YTD, all in one statement scope (CFS or OFS).

A panel row takes the most recent fiscal period whose TTM is computable from facts available on or before dt.
"""

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from .final_financial_metric_recovery import BASELINE_COLUMNS, CORE, common_sample
from .financial_metric_calculation import finite

ACCOUNT_COLUMNS = ["source", "rcept_no", "corp_code", "scope", "item", "prio", "role", "pmi", "months", "amount"]
ITEMS = ("ocf", "investing_cf_total", "capex_tangible", "capex_intangible", "revenue")
QUARTER_CODE = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
PERIOD_NAME = {1: "1분기", 2: "반기", 3: "3분기", 4: ""}
MAX_STALENESS_MONTHS = 15
TOLERANCE = 1e-6
SCOPES = ("CFS", "OFS")
PANEL_ROOT = Path("data/processed/30_integrated_financial_features")
PANEL_INPUT = PANEL_ROOT / "opendart_statement_scope_final"
PANEL_OUTPUT = PANEL_ROOT / "cashflow_recovery"
LEDGER = Path("data/processed/financial_disclosure_dates.parquet")
BULK_DIR = Path("data/raw/additional")
CANDIDATE_RUN = Path("private/final_financial_metric_candidates/run_29ed1bfa812f6dbe/financial_metrics.parquet")
LONG_SOURCES = [
    PANEL_ROOT / "per_reproduction/cash_metrics/bulk_receipt_accounts.parquet",
    Path("private/financial_gap_collection/exact_receipt_accounts.parquet"),
    Path("private/financial_gap_collection/local_recovered"),
    PANEL_ROOT / "opendart_final_inputs/base_pit_api_accounts.parquet",
    PANEL_ROOT / "opendart_final_inputs/collection/pit_api_accounts.parquet",
    PANEL_ROOT / "opendart_final_inputs/relinked_accounts/relinked_pit_api_accounts.parquet",
    PANEL_ROOT / "per_reproduction/replayed_accounts",
    Path("private/opendart_relinked_period_verified/pit_api_accounts.parquet"),
    Path("private/statement_scope_evidence_20261212/scope_document_accounts.parquet"),
    Path("private/statement_scope_evidence_20261212/scope_returned_api_accounts.parquet"),
    Path("private/statement_scope_evidence_20261212/scope_step10_accounts.parquet"),
    Path("private/financial_metric_calculation/run_3f3c49d4db354877/bulk_receipt_accounts.parquet"),
]
API_SOURCES = [
    PANEL_ROOT / "opendart_final_inputs/collection/source_accounts.parquet",
    PANEL_ROOT / "per_reproduction/collection/source_accounts.parquet",
    PANEL_ROOT / "opendart_verified_links_inputs/relinked_source_accounts.parquet",
    Path("private/opendart_relinked_period_verified/source_accounts.parquet"),
]
PANEL_COLUMNS = [
    "dt", "market", "code", "corp_code", "scope", "receipt", "period_end", "financial_available_on", "observed_eligible",
    "market_cap_krw", "per_linked_corp_code", "per_linked_scope", "per_linked_receipt", "per_linked_period_end",
    "per_linked_financial_available_on", "per_linked_official_receipt_confirmed", "per_linked_verified_statement_scope",
    "ocf_yield_ttm_review", "ocf_yield_ttm_review_source", "operating_cash_flow_ttm", "ppe_purchases_ttm",
    "intangible_purchases_ttm", "capex_ttm", "fcf_yield", "revenue_ttm", "ocf_yield", "assets", "finance_class",
]
NEW_COLUMNS = [
    "ocf_ttm_final", "capex_ttm_final", "revenue_ttm_final", "ocf_yield_final", "ocf_to_sales_ttm", "fcf_yield_final",
    "cashflow_receipt", "cashflow_scope", "cashflow_period_end", "cashflow_available_on", "cashflow_ttm_method",
    "cashflow_source", "cashflow_staleness_months", "cashflow_link", "capex_available_on", "revenue_available_on",
    "capex_intangible_zero_rule", "capex_method", "ocf_ttm_recomputed", "capex_ttm_recomputed", "revenue_ttm_recomputed",
    "cashflow_lag_months", "fcf_lag_months", "ocf_to_sales_lag_months", "cashflow_mixed_vintage", "fcf_mixed_vintage", "ocf_to_sales_mixed_vintage", "cashflow_financial_sector", "fcf_ocf_ttm", "fcf_period_end", "ocf_to_sales_ocf_ttm", "ocf_to_sales_period_end", "cashflow_fresh", "recomputed_scope", "recomputed_period_end", "recomputed_receipt", "recomputed_ttm_method", "recomputed_available_on",
]

# ---------------------------------------------------------------- account normalisation
_NUM = r"[ⅠⅡⅢⅣⅤⅥIVX0-9.()\[\]가나다라마바사아자차카타파하\-]*"
_NOTE = r"(\(주[^)]*\)|\(\*+\)|\*+|\.)?"  # trailing note reference such as (주석 24)
_CASH = r"(순)?현금(흐름|유입|유출|유입\(유출\)|유출\(유입\)|유출입)?(\(유출\)|\(유입\))?"
_ACQUIRE = r"(의)?(취득|취득액|구입|매입|증가)"
_OCF_LABEL = re.compile(rf"^{_NUM}영업활동(으로인한|으로부터의?|에서의?|으로|에의한)?{_CASH}{_NOTE}$")
_INV_LABEL = re.compile(rf"^{_NUM}투자활동(으로인한|으로부터의?|에서의?|으로|에의한)?{_CASH}{_NOTE}$")
_PPE_LABEL = re.compile(rf"^{_NUM}유형자산{_ACQUIRE}{_NOTE}$")
_INT_LABEL = re.compile(rf"^{_NUM}(영업권이외의)?무형자산{_ACQUIRE}{_NOTE}$")
_REV_LABEL = re.compile(rf"^{_NUM}(매출액|수익\(매출액\)|매출액\(영업수익\)|영업수익|매출|수익|순매출액){_NOTE}$")
_COMBINED = re.compile(rf"^{_NUM}유[ㆍ·.,]?무형자산{_ACQUIRE}{_NOTE}$")
_COMPONENT = re.compile(rf"^{_NUM}(?P<name>[^\d()]+?){_ACQUIRE}{_NOTE}$")
_TANGIBLE_WORDS = ("토지", "건물", "구축물", "기계", "차량", "선박", "항공기", "공구", "기구", "비품", "집기", "시설", "건설중인",
                   "금형", "설비", "장치", "운반구", "렌탈", "사무용", "유형자산")
_INTANGIBLE_WORDS = ("무형자산", "개발비", "소프트웨어", "산업재산권", "회원권", "특허", "상표", "저작권", "라이선스", "라이센스",
                     "프로그램", "용역운영권")
_NOT_PURCHASE_WORDS = ("사용권", "투자부동산", "금융", "관계기업", "종속기업", "공동기업", "공동지배", "처분", "감소", "대여금", "보증금",
                       "자기주식", "지분", "주식", "채권", "사채", "예금", "증권", "펀드", "신탁", "영업권", "사업", "매각예정",
                       "리스", "보조금", "미지급", "투자자산", "투자주식", "상품", "출자")


def component_item(text):
    """Classify a PP&E / intangible component acquisition line (토지, 기계장치, 개발비 ...); never a total line."""
    match = _COMPONENT.match(text)
    if not match:
        return None
    name = match["name"].strip(",.·")
    if name in ("유형자산", "무형자산", "") or any(word in name for word in _NOT_PURCHASE_WORDS):
        return None
    if any(word in name for word in _INTANGIBLE_WORDS):
        return "capex_intangible_component"
    if any(word in name for word in _TANGIBLE_WORDS):
        return "capex_tangible_component"
    return None


@lru_cache(maxsize=65536)
def classify_account(sj_div, account_id, label):
    """Return (item, priority) for a statement line or None. Priority 1 is the IFRS element, 2 the label.

    Component acquisition lines come back as capex_*_component with priority 3 and are only summed when the
    statement has no total line (see build_receipt_facts).
    """
    code = (account_id or "").split("_", 1)[-1]
    text = re.sub(r"\s+", "", label or "")
    if "창출" in text:  # cash generated from operations is a pre interest/tax subtotal, not OCF
        return None
    if sj_div == "CF":
        if code == "CashFlowsFromUsedInOperatingActivities":
            return "ocf", 1
        if code == "CashFlowsFromUsedInInvestingActivities":
            return "investing_cf_total", 1
        if code.startswith("PurchaseOfPropertyPlantAndEquipment"):
            return "capex_tangible", 1
        if code.startswith("PurchaseOfIntangibleAssets"):
            return "capex_intangible", 1
        for pattern, item in ((_OCF_LABEL, "ocf"), (_INV_LABEL, "investing_cf_total"),
                              (_PPE_LABEL, "capex_tangible"), (_INT_LABEL, "capex_intangible")):
            if pattern.match(text):
                return item, 2
        if _COMBINED.match(text):
            return "capex_combined_component", 3
        component = component_item(text)
        if component:
            return component, 3
    elif sj_div in ("IS", "CIS"):
        if code == "Revenue":
            return "revenue", 1
        if _REV_LABEL.match(text):
            return "revenue", 2
    return None


def ttm_cumulative(quarter, current, prior_annual=None, prior_same=None):
    """TTM from cumulative amounts: Q4 is the annual figure, Q1-Q3 add current YTD to prior annual less prior YTD."""
    if quarter == 4:
        return current
    if current is None or prior_annual is None or prior_same is None:
        return None
    return prior_annual + current - prior_same


def month_index(year, month):
    return int(year) * 12 + int(month) - 1


# ---------------------------------------------------------------- bulk archives
BULK_NAME = re.compile(r"(?P<year>\d{4})_(?P<quarter>[1-4])Q_(?P<kind>CF|PL)_(?P<stamp>\d{14})(?: \(\d+\))?\.zip")
STATEMENT_WORD = {"CF": "현금흐름표", "PL": "손익계산서"}


def parse_amount(text):
    text = (text or "").strip().replace(",", "")
    if not text or text in {"-", "—"}:
        return None
    negative = text.startswith("(") and text.endswith(")")
    try:
        value = float(text.strip("()"))
    except ValueError:
        return None
    return -value if negative else value


def value_columns(index):
    """Locate current YTD, prior-year same-period YTD and prior annual columns of a bulk statement."""
    current = [h for h in index if h.startswith("당기") and "3개월" not in h]
    if not current:
        current = [h for h in index if h.startswith("당기")]
    prior_same = [h for h in index if h.startswith("전기") and h not in ("전기", "전전기") and "3개월" not in h]
    return (index[current[0]] if current else None, index[prior_same[0]] if prior_same else None,
            index.get("전기"))


def bulk_rows(path):
    """Yield normalised statement lines from one bulk ZIP (CF or PL)."""
    match = BULK_NAME.fullmatch(path.name)
    kind, quarter, stamp = match["kind"], int(match["quarter"]), match["stamp"]
    sj = "CF" if kind == "CF" else "CIS"
    with ZipFile(path, metadata_encoding="cp949") as archive:
        for member in archive.infolist():
            if not member.filename.lower().endswith((".txt", ".tsv")) or not member.file_size:
                continue
            raw = archive.read(member)
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp949", errors="replace")
            reader = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
            header = [re.sub(r"\s+", "", h) for h in next(reader, [])]
            index = {h: i for i, h in enumerate(header) if h}
            needed = ["재무제표종류", "종목코드", "결산기준일", "통화", "항목코드", "항목명"]
            if any(name not in index for name in needed):
                continue
            current, prior_same, prior_annual = value_columns(index)
            if current is None:
                continue
            width = max(index[name] for name in needed)
            for row in reader:
                if len(row) <= width or row[index["통화"]].strip() != "KRW":
                    continue
                caption = row[index["재무제표종류"]]
                if STATEMENT_WORD[kind] not in caption.replace(" ", ""):
                    continue
                scope = "CFS" if "연결" in caption else "OFS" if ("별도" in caption or "개별" in caption) else None
                found = classify_account(sj, row[index["항목코드"]].strip(), row[index["항목명"]])
                if not scope or not found:
                    continue
                def cell(position):
                    return parse_amount(row[position]) if position is not None and position < len(row) else None
                yield (kind, int(match["year"]), quarter, stamp, row[index["종목코드"]].strip("[] '\"").upper(),
                       row[index["결산기준일"]].strip(), scope, found[0], found[1],
                       cell(current), cell(prior_same) if quarter < 4 else None, cell(prior_annual),
                       re.sub(r"\s+", "", row[index["항목명"]]))


BULK_COLUMNS = ["kind", "year", "quarter", "stamp", "ticker", "period_end", "scope", "item", "prio",
                "cur", "prior_same", "prior_annual", "line"]


def read_bulk_archives(directory, progress=None):
    frames, names = [], sorted(p for p in Path(directory).glob("*.zip") if BULK_NAME.fullmatch(p.name))
    for number, path in enumerate(names, start=1):
        if path.stat().st_size < 1024:  # Git LFS pointer or empty placeholder
            continue
        rows = list(bulk_rows(path))
        frames.append(pd.DataFrame(rows, columns=BULK_COLUMNS))
        if progress and number % 20 == 0:
            progress(f"bulk archives parsed: {number}/{len(names)}")
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=BULK_COLUMNS)
    frame["period_end"] = pd.to_datetime(frame.period_end, errors="coerce")
    frame["stamp"] = pd.to_datetime(frame.stamp, format="%Y%m%d%H%M%S").dt.normalize()
    return frame.dropna(subset=["period_end"])


# ---------------------------------------------------------------- staging
def parquet_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(str(p).replace("\\", "/") for p in path.glob("*.parquet"))
        elif path.exists():
            files.append(str(path).replace("\\", "/"))
    return files


def scalar(con, sql):
    return con.execute(sql).fetchall()[0][0]


def register_ledger(con, ledger_path, *, verified=False):
    # Receipt identifiers in the verified path must have one consistent identity and availability date.
    strict = """having count(distinct (corp_code, stock_code, reprt_code, period_year, period_month,
                                      rcept_dt, available_date)) = 1""" if verified else ""
    con.execute(f"""
        create or replace table led_all as
        select rcept_no, any_value(corp_code) corp_code, any_value(stock_code) stock_code, any_value(reprt_code) reprt_code,
               any_value(case reprt_code when '11013' then 1 when '11012' then 2 when '11014' then 3 when '11011' then 4 end) q,
               any_value(period_year::int * 12 + period_month::int - 1) pmi, any_value(rcept_dt::date) rdt,
               any_value(available_date::date) avail,
               bool_or(coalesce(is_amendment, false) and coalesce(amend_may_change_numbers, true)) number_change_amendment,
               bool_or(coalesce(is_amendment, false)) amendment
        from read_parquet('{ledger_path.as_posix()}')
        where period_year is not null and period_month is not null and rcept_dt_source = 'actual'
          and reprt_code in ('11013','11012','11014','11011')
        group by rcept_no {strict}""")
    con.execute("create or replace table led as select * from led_all where avail is not null")
    # Receipts that cannot change numbers (attachments, clerical corrections) never replace the numbers' receipt.
    con.execute("""
        create or replace table led_link as
        select * from (select stock_code, reprt_code, pmi, rdt, max(rcept_no) rcept_no, any_value(corp_code) corp_code,
                              any_value(avail) avail, count(distinct corp_code) over (partition by stock_code, reprt_code, pmi) issuers
                       from led_all where stock_code is not null and (not amendment or number_change_amendment)
                       group by stock_code, reprt_code, pmi, rdt, corp_code)
        where issuers = 1""")


def stage_bulk(con, bulk):
    """Link bulk rows to the latest number-bearing receipt filed on/before the ZIP extraction date."""
    if bulk.empty:
        con.execute("create or replace table st_bulk as select * from (select ''::varchar source, ''::varchar rcept_no, ''::varchar corp_code, "
                    "''::varchar scope, ''::varchar item, 0::int prio, ''::varchar role, 0::int pmi, 0::int months, 0.0::double amount, ''::varchar line) where false")
        return {}
    b = bulk.copy()
    b["pmi"] = b.period_end.dt.year * 12 + b.period_end.dt.month - 1
    b["reprt_code"] = b.quarter.map({1: "11013", 2: "11012", 3: "11014", 4: "11011"})
    b["sd"] = b.stamp.dt.date
    con.register("bulk_raw", b)
    audit = scalar(con, "select count(*) total from bulk_raw")
    con.execute("""
        create or replace table bulk_linked as
        select r.*, l.rcept_no, l.corp_code, l.avail
        from bulk_raw r asof join led_link l
          on r.ticker = l.stock_code and r.reprt_code = l.reprt_code and r.pmi = l.pmi and r.sd >= l.rdt
        where l.avail is not null""")
    linked = scalar(con, "select count(*) from bulk_linked")
    con.execute("""
        create or replace table st_bulk as
        select 'bulk_zip' source, rcept_no, corp_code, scope, item, prio, role, pmi, months, amount, line from (
          select rcept_no, corp_code, scope, item, prio, 'cur' role, pmi, quarter * 3 as months,
                 case when item like 'capex%' then abs(cur) else cur end amount, line from bulk_linked
          union all
          select rcept_no, corp_code, scope, item, prio, 'prior_same', pmi - 12, quarter * 3,
                 case when item like 'capex%' then abs(prior_same) else prior_same end, line from bulk_linked where quarter < 4
          union all
          select rcept_no, corp_code, scope, item, prio, 'prior_annual', pmi - quarter * 3, 12,
                 case when item like 'capex%' then abs(prior_annual) else prior_annual end, line from bulk_linked)""")
    return {"bulk_rows_parsed": audit, "bulk_rows_linked_to_ledger_receipt": linked}


def classify_pairs(con, table):
    """Classify the distinct (sj_div, account_id, account_nm) combinations of `table` once."""
    pairs = con.execute(f"select distinct sj_div, account_id, account_nm from {table}").df()
    found = [classify_account(*row) for row in pairs.itertuples(index=False, name=None)]
    pairs["item"] = [f[0] if f else None for f in found]
    pairs["prio"] = [f[1] if f else None for f in found]
    return pairs.dropna(subset=["item"])


def stage_long(con, files):
    """Account rows already parsed with periods (value_role current)."""
    if not files:
        return
    con.execute(f"""
        create or replace table long_raw as
        select regexp_extract(filename, '[^/\\\\]+$') source_file, rcept_no, fs_div scope, sj_div, account_id, account_nm,
               period_start::date ps, period_end::date pe, try_cast(normalized_amount as double) amount
        from read_parquet({files!r}, union_by_name = true, filename = true)
        where sj_div in ('CF','IS','CIS') and value_role = 'current' and currency = 'KRW' and fs_div in ('CFS','OFS')
          and validation_status = 'parsed' and period_start is not null and period_end is not null""")
    con.register("long_map", classify_pairs(con, "long_raw"))
    con.execute("""
        create or replace table st_long as
        select 'long:' || any_value(r.source_file) source, r.rcept_no, g.corp_code, r.scope, m.item, m.prio, 'cur' role, g.pmi,
               g.q * 3 as months, case when m.item like 'capex%' then abs(r.amount) else r.amount end amount,
               regexp_replace(coalesce(r.account_nm, ''), '\\s+', '', 'g') line
        from long_raw r join long_map m using (sj_div, account_id, account_nm) join led g using (rcept_no)
        where date_diff('month', r.ps, r.pe) + 1 = g.q * 3
          and year(r.pe) * 12 + month(r.pe) - 1 = g.pmi
        group by all""")


def stage_api(con, files):
    """OpenDART API rows: thstrm/frmtrm columns of the full statements."""
    if not files:
        return
    num = lambda c: f"try_cast(replace({c}, ',', '') as double)"
    con.execute(f"""
        create or replace table api_raw as
        select regexp_extract(filename, '[^/\\\\]+$') source_file, rcept_no, requested_scope scope, sj_div, account_id, account_nm,
               {num('thstrm_amount')} th, {num('thstrm_add_amount')} th_add, {num('frmtrm_amount')} fr, {num('frmtrm_add_amount')} fr_add
        from read_parquet({files!r}, union_by_name = true, filename = true)
        where sj_div in ('CF','IS','CIS') and requested_scope in ('CFS','OFS') and coalesce(fs_div, '') in ('', requested_scope)
          and receipt_status = 'listed_receipt_match' and coalesce(currency, 'KRW') = 'KRW'""")
    con.register("api_map", classify_pairs(con, "api_raw"))
    con.execute("""
        create or replace table api_item as
        select 'api:' || r.source_file source, r.rcept_no, g.corp_code, r.scope, m.item, m.prio, g.pmi, g.q,
               regexp_replace(coalesce(r.account_nm, ''), '\\s+', '', 'g') line,
               case when m.item like 'capex%' then 1 else 0 end is_capex,
               case when m.item = 'revenue' and g.q in (2, 3) then r.th_add else r.th end cur,
               case when m.item = 'revenue' and g.q in (2, 3) then r.fr_add else r.fr end prior
        from api_raw r join api_map m using (sj_div, account_id, account_nm) join led g using (rcept_no)""")
    con.execute("""
        create or replace table st_api as
        select source, rcept_no, corp_code, scope, item, prio, 'cur' role, pmi, q * 3 as months,
               case when is_capex = 1 then abs(cur) else cur end amount, line from api_item
        union all
        select source, rcept_no, corp_code, scope, item, prio, case when q = 4 then 'prior_annual' else 'prior_same' end,
               pmi - 12, q * 3, case when is_capex = 1 then abs(prior) else prior end, line from api_item""")


def stage_extra(con, paths):
    """Optional long account file from the XBRL/document parse (private/cashflow_recovery/accounts).

    Rows carry their own period (comparatives are separate value_role='prior' rows), so facts are keyed by period_end and
    period_months. Rows without a ledger-linked rcept_no are dropped; conflict rows only prove that the line is present.
    """
    con.execute(f"""
        create or replace table extra_raw as
        select * from read_parquet({[Path(p).as_posix() for p in ([paths] if isinstance(paths, (str, Path)) else paths)]!r}, union_by_name = true)
        where item in ('ocf','investing_cf_total','capex_tangible','capex_intangible','revenue','capex_tangible_component','capex_intangible_component') and fs_div in ('CFS','OFS')
          and not (coalesce(account_nm, '') like '%창출%')
          and currency = 'KRW' and rcept_no is not null and period_end is not null and period_kind in ('ytd','annual')
          and period_months in (3, 6, 9, 12)""")
    con.execute("""
        create or replace table st_extra as
        select 'extra:' || r.source source, r.rcept_no, g.corp_code, r.fs_div scope, r.item, coalesce(r.item_rank, 1) + 1 prio,
               case when r.value_role = 'current' then 'cur' when r.period_kind = 'annual' then 'prior_annual' else 'prior_same' end role,
               year(r.period_end) * 12 + month(r.period_end) - 1 pmi, r.period_months::int as months,
               case when coalesce(r.conflict, false) then null
                    when r.item like 'capex%' then coalesce(abs(r.capex_abs), abs(r.amount)) else r.amount end amount,
               regexp_replace(coalesce(r.account_nm, r.account_id, ''), '\\s+', '', 'g') line
        from extra_raw r join led g using (rcept_no)
        where r.value_role in ('current', 'prior')
          and (r.value_role = 'prior' or (year(r.period_end) * 12 + month(r.period_end) - 1 = g.pmi and r.period_months = g.q * 3))""")


def add_component_sums(con):
    """Sum PP&E / intangible component acquisition lines when the same source statement has no total line.

    Sums are formed inside one source and one (receipt, scope, period column), never across sources, so a line
    reported by two sources is not counted twice. A statement that has a total line keeps the total (priority 1/2
    beats the component sum at priority 3).
    """
    # A combined PP&E + intangible acquisition line is the whole CAPEX when the statement has no other capex line.
    con.execute("""
        insert into acct
        select c.source || '|component_sum', c.rcept_no, any_value(c.corp_code), c.scope, 'capex_tangible', 3, c.role, c.pmi, c.months,
               min(c.amount), ''
        from acct c
        where c.item = 'capex_combined_component' and c.amount is not null
          and not exists (select 1 from acct o where o.source = c.source and o.rcept_no = c.rcept_no and o.scope = c.scope
                          and o.item in ('capex_tangible', 'capex_intangible', 'capex_tangible_component', 'capex_intangible_component'))
        group by c.source, c.rcept_no, c.scope, c.role, c.pmi, c.months
        having count(distinct c.amount) = 1""")
    con.execute("""
        create or replace table comp_total as
        select source, rcept_no, scope, bool_or(item = 'capex_tangible') has_tangible_total,
               bool_or(item = 'capex_intangible') has_intangible_total from acct group by all""")
    con.execute("""
        create or replace table comp_lines as
        select source, rcept_no, scope, item, role, pmi, months, line, min(amount) amount, count(distinct amount) nv
        from acct where item in ('capex_tangible_component', 'capex_intangible_component') group by all""")
    con.execute("""
        insert into acct
        select r.source || '|component_sum', r.rcept_no, any_value(r.corp_code), r.scope,
               replace(r.item, '_component', ''), 3, r.role, r.pmi, r.months, sum(coalesce(c.amount, 0)), ''
        from (select source, rcept_no, scope, item, role, pmi, months, any_value(corp_code) corp_code, count(amount) n
              from acct where item in ('capex_tangible_component', 'capex_intangible_component') group by all) r
        join (select distinct source, rcept_no, scope, item, line from comp_lines) l using (source, rcept_no, scope, item)
        left join comp_lines c on c.source = l.source and c.rcept_no = l.rcept_no and c.scope = l.scope and c.item = l.item
             and c.line = l.line and c.role = r.role and c.pmi = r.pmi and c.months = r.months
        join comp_total t on t.source = r.source and t.rcept_no = r.rcept_no and t.scope = r.scope
        where r.n > 0 and not (r.item = 'capex_tangible_component' and t.has_tangible_total)
          and not (r.item = 'capex_intangible_component' and t.has_intangible_total)
        group by r.source, r.rcept_no, r.scope, r.item, r.role, r.pmi, r.months
        having coalesce(max(c.nv), 1) = 1""")


def build_receipt_facts(con, tables):
    """Union staged rows, resolve conflicts, add the explicit intangible=0 rule and attach availability."""
    parts = []
    for table in tables:
        names = [column[0] for column in con.execute(f"select * from {table} limit 0").description]
        line = "line" if "line" in names else "''::varchar line"
        parts.append(f"select {', '.join(ACCOUNT_COLUMNS)}, {line} from {table}")
    con.execute(f"create or replace table acct as {' union all '.join(parts)}")
    # Rows whose line exists in a receipt (even blank) prove presence for the intangible rule.
    con.execute("""
        create or replace table presence as
        select rcept_no, scope, bool_or(item in ('capex_intangible', 'capex_intangible_component')) has_intangible_row
        from acct group by all""")
    add_component_sums(con)
    con.execute("delete from acct where item in ('capex_tangible_component', 'capex_intangible_component', 'capex_combined_component')")
    con.execute("""
        create or replace table acct_best as
        select * from acct a where prio = (select min(prio) from acct b where b.rcept_no = a.rcept_no and b.scope = a.scope
            and b.item = a.item and b.role = a.role and b.pmi = a.pmi and b.months = a.months and b.amount is not null)
          and amount is not null""")
    con.execute("""
        create or replace table rf_raw as
        select rcept_no, any_value(corp_code) corp_code, scope, item, role, pmi, months, min(amount) amount, max(amount) amount_max,
               count(distinct amount) n_values, string_agg(distinct source, '|' order by source) sources
        from acct_best group by rcept_no, scope, item, role, pmi, months""")
    con.execute("""
        create or replace table conflicts_receipt as
        select r.*, g.avail from rf_raw r left join led g using (rcept_no) where n_values > 1""")
    con.execute("""
        create or replace table rf as
        select r.rcept_no, r.corp_code, r.scope, r.item, r.role, r.pmi, r.months, r.amount, r.sources, g.avail
        from rf_raw r join led g using (rcept_no) where r.n_values = 1""")
    # A parsed cash-flow statement (OCF and tangible purchases parsed for the same column) that has no
    # intangible-purchase line at all reports no such purchase: store an explicit zero.
    con.execute("""
        insert into rf
        select t.rcept_no, t.corp_code, t.scope, 'capex_intangible', t.role, t.pmi, t.months, 0.0,
               'rule_intangible_line_absent', t.avail
        from rf t
        join rf o on o.rcept_no = t.rcept_no and o.scope = t.scope and o.role = t.role and o.pmi = t.pmi and o.months = t.months and o.item = 'ocf'
        join presence p on p.rcept_no = t.rcept_no and p.scope = t.scope
        where t.item = 'capex_tangible' and t.role = 'cur' and not p.has_intangible_row""")
    # The line is absent from the whole statement, so its comparative columns (same receipt, OCF and tangible purchases
    # parsed in that column) are zero as well. Only statements whose current-period column triggered the rule qualify.
    con.execute("""
        insert into rf
        select t.rcept_no, t.corp_code, t.scope, 'capex_intangible', t.role, t.pmi, t.months, 0.0,
               'rule_intangible_line_absent', t.avail
        from rf t
        join rf o on o.rcept_no = t.rcept_no and o.scope = t.scope and o.role = t.role and o.pmi = t.pmi and o.months = t.months and o.item = 'ocf'
        join rf z on z.rcept_no = t.rcept_no and z.scope = t.scope and z.item = 'capex_intangible' and z.role = 'cur'
             and z.sources = 'rule_intangible_line_absent'
        where t.item = 'capex_tangible' and t.role in ('prior_same', 'prior_annual')""")
    con.execute("""
        create or replace table conflicts_fact as
        select corp_code, scope, item, pmi, months, avail, count(distinct amount) n_values, min(amount) amount_min, max(amount) amount_max,
               string_agg(distinct rcept_no, '|') receipts
        from rf group by corp_code, scope, item, pmi, months, avail having count(distinct amount) > 1""")
    con.execute("""
        create or replace table F as
        select f.corp_code, f.scope, f.item, f.pmi, f.months, f.avail, min(f.amount) amount,
               coalesce(max(f.rcept_no) filter (where f.role = 'cur'), max(f.rcept_no)) rcept_no,
               bool_or(f.role = 'cur') via_current, bool_or(f.sources = 'rule_intangible_line_absent') zero_rule,
               bool_or(f.sources like '%component_sum%') comp,
               string_agg(distinct f.sources, '|') sources
        from rf f where not exists (select 1 from conflicts_fact c where c.corp_code = f.corp_code and c.scope = f.scope
            and c.item = f.item and c.pmi = f.pmi and c.months = f.months and c.avail = f.avail)
        group by f.corp_code, f.scope, f.item, f.pmi, f.months, f.avail""")
    con.execute("create or replace table rejects (reason varchar, n bigint)")
    # (1) unit errors: versions of one fact whose magnitudes differ by ~1e3 or ~1e6 cannot both be right; drop the fact
    con.execute("""
        create or replace table scale_conflict_keys as
        select corp_code, scope, item, pmi, months from F where amount <> 0 group by all
        having count(*) > 1 and (max(abs(amount)) / min(abs(amount)) between 800 and 1250
                                 or max(abs(amount)) / min(abs(amount)) between 800000 and 1250000)""")
    con.execute("""insert into rejects select 'scale_conflict_fact_versions_dropped', count(*) from F
        where exists (select 1 from scale_conflict_keys k where k.corp_code = F.corp_code and k.scope = F.scope and k.item = F.item
                      and k.pmi = F.pmi and k.months = F.months)""")
    con.execute("""delete from F where exists (select 1 from scale_conflict_keys k where k.corp_code = F.corp_code and k.scope = F.scope
        and k.item = F.item and k.pmi = F.pmi and k.months = F.months)""")
    # (2) CAPEX line errors: a year-to-date amount above 105% of the same fiscal year's annual amount
    con.execute("""
        create or replace table ytd_over_annual as
        select y.corp_code, y.scope, y.item, y.pmi, y.months, y.avail from F y
        join (select corp_code, scope, item, pmi, max(amount) annual from F where months = 12 group by all) a
          on a.corp_code = y.corp_code and a.scope = y.scope and a.item = y.item and a.pmi = y.pmi + 12 - y.months
        where y.item in ('capex_tangible', 'capex_intangible') and y.months in (3, 6, 9) and a.annual > 0
          and y.amount > 1.05 * a.annual""")
    con.execute("insert into rejects select 'capex_ytd_above_annual_facts_dropped', count(*) from ytd_over_annual")
    con.execute("""delete from F where exists (select 1 from ytd_over_annual k where k.corp_code = F.corp_code and k.scope = F.scope
        and k.item = F.item and k.pmi = F.pmi and k.months = F.months and k.avail = F.avail)""")


# ---------------------------------------------------------------- TTM candidates and as-of selection
def build_ttm_candidates(con):
    """Table TC(corp_code, scope, item, pmi, q, avail, ttm, method, receipt, ...) from cumulative facts F."""
    con.execute("""
        create or replace table tc_raw as
        select corp_code, scope, item, pmi, 4 q, avail, amount ttm,
               case when via_current then 'annual_report' else 'annual_comparative' end method, rcept_no receipt,
               zero_rule, comp, sources, 1 rank
        from F where months = 12""")
    # Same-filing comparatives: current YTD, prior annual and prior same-period YTD of one receipt.
    con.execute("""
        insert into tc_raw
        select c.corp_code, c.scope, c.item, c.pmi, c.months / 3, c.avail, a.amount + c.amount - p.amount,
               'ttm_same_filing_comparatives', c.rcept_no, c.sources = 'rule_intangible_line_absent',
               (c.sources like '%component_sum%' or a.sources like '%component_sum%' or p.sources like '%component_sum%'), c.sources, 2
        from rf c
        join rf a on a.rcept_no = c.rcept_no and a.scope = c.scope and a.item = c.item and a.role = 'prior_annual'
          and a.months = 12 and a.pmi = c.pmi - c.months
        join rf p on p.rcept_no = c.rcept_no and p.scope = c.scope and p.item = c.item and p.role = 'prior_same'
          and p.months = c.months and p.pmi = c.pmi - 12
        where c.role = 'cur' and c.months in (3, 6, 9)""")
    # Cross-filing: each component as the latest version published on/before every event time.
    con.execute("""
        create or replace table ev as
        select distinct corp_code, scope, item, pmi pt, months / 3 q, avail t from F where months in (3, 6, 9)
        union select distinct corp_code, scope, item, pmi + 3 * k, k, avail from F, (values (1), (2), (3)) k(k) where months = 12
        union select distinct corp_code, scope, item, pmi + 12, months / 3, avail from F where months in (3, 6, 9)""")
    con.execute("""
        insert into tc_raw
        select corp_code, scope, item, pt, q, greatest(ca, aa, pa), aamt + camt - pamt, 'ttm_cross_filing', crcpt, (czr or azr or pzr), (ccp or acp or pcp), '', 3 from (
          select e.corp_code, e.scope, e.item, e.pt, e.q, c.avail ca, c.amount camt, c.rcept_no crcpt, c.zero_rule czr, a.zero_rule azr, p.zero_rule pzr, c.comp ccp, a.comp acp, p.comp pcp,
                 a.avail aa, a.amount aamt, p.avail pa, p.amount pamt
          from ev e
          asof join (select *, months m from F) c on e.corp_code = c.corp_code and e.scope = c.scope and e.item = c.item
               and e.pt = c.pmi and e.q * 3 = c.m and e.t >= c.avail
          asof join (select *, months m from F) a on e.corp_code = a.corp_code and e.scope = a.scope and e.item = a.item
               and e.pt - e.q * 3 = a.pmi and 12 = a.m and e.t >= a.avail
          asof join (select *, months m from F) p on e.corp_code = p.corp_code and e.scope = p.scope and e.item = p.item
               and e.pt - 12 = p.pmi and e.q * 3 = p.m and e.t >= p.avail)""")
    con.execute("""insert into rejects select 'negative_capex_ttm_candidates_dropped', count(*) from tc_raw
        where item like 'capex%' and ttm < -0.5""")
    con.execute("delete from tc_raw where item like 'capex%' and ttm < -0.5")
    # one candidate per fiscal period and availability date; prefer annual/same-filing over cross-filing methods
    con.execute("""
        create or replace table TC as
        select * exclude (rn) from (select *, row_number() over (partition by corp_code, scope, item, pmi, avail order by rank, receipt desc) rn
                                    from tc_raw) where rn = 1""")
    return con.execute("select method, count(*) n from TC group by 1 order by 1").df()


def best_steps(con, item="ocf"):
    """Step function: for each (corp, scope, availability date) the candidate with the latest fiscal period known then."""
    con.execute(f"""
        create or replace table steps as
        select corp_code, scope, t, max(best) best from (
          select corp_code, scope, avail t,
                 max(pmi * 100000 + (avail - date '1970-01-01')) over (partition by corp_code, scope order by avail
                      rows between unbounded preceding and current row) best
          from TC where item = '{item}') group by corp_code, scope, t""")


def select_as_of(con, links):
    """For each link row (rid, corp_code, scope, d) return the best OCF candidate and same-period lookups on/before d."""
    con.register("links", links)
    con.execute("""
        create or replace table pick as
        select l.rid, l.link, l.corp_code, l.scope, l.d, s.best // 100000 pmi, date '1970-01-01' + cast(s.best % 100000 as int) pick_avail
        from links l asof join steps s on l.corp_code = s.corp_code and l.scope = s.scope and l.d >= s.t""")
    con.execute("""
        create or replace table picked as
        select p.rid, p.link, p.corp_code, p.scope, p.d, p.pmi, t.avail, t.ttm ocf, t.method, t.receipt, t.sources ocf_sources,
               (year(p.d) * 12 + month(p.d) - 1) - p.pmi staleness_months
        from pick p join TC t on t.corp_code = p.corp_code and t.scope = p.scope and t.item = 'ocf' and t.pmi = p.pmi
             and t.avail = p.pick_avail
        where (year(p.d) * 12 + month(p.d) - 1) - p.pmi between 0 and """ + str(MAX_STALENESS_MONTHS))
    lookups = []
    for item, name in (("capex_tangible", "tangible"), ("capex_intangible", "intangible"), ("revenue", "revenue")):
        con.execute(f"""
            create or replace table look_{name} as
            select k.rid, k.link, t.ttm, t.avail, t.zero_rule
            from picked k asof join (select * from TC where item = '{item}') t
              on k.corp_code = t.corp_code and k.scope = t.scope and k.pmi = t.pmi and k.d >= t.avail""")
        lookups.append(name)
    return con.execute("""
        select k.*, a.ttm tangible, a.avail tangible_avail, i.ttm intangible, i.avail intangible_avail, i.zero_rule intangible_zero,
               r.ttm revenue, r.avail revenue_avail
        from picked k left join look_tangible a using (rid, link) left join look_intangible i using (rid, link)
             left join look_revenue r using (rid, link)""").df()


PAIRS = {"fcf": ("ocf", "capex_tangible", "capex_intangible"), "sales": ("ocf", "revenue")}


def build_pairs(con, name):
    """TP_<name>: fiscal periods where every component TTM is known, with the latest version of each as of every event time."""
    items = PAIRS[name]
    quoted = ", ".join(f"'{i}'" for i in items)
    joins, columns = [], []
    for k, item in enumerate(items):
        joins.append(f"""asof join (select * from TC where item = '{item}') a{k}
            on e.corp_code = a{k}.corp_code and e.scope = a{k}.scope and e.pmi = a{k}.pmi and e.t >= a{k}.avail""")
        columns.append(f"a{k}.ttm v{k}, a{k}.avail av{k}, a{k}.zero_rule z{k}, a{k}.comp c{k}, a{k}.method m{k}")
    avail = "greatest(" + ", ".join(f"av{k}" for k in range(len(items))) + ")"
    con.execute(f"""
        create or replace table TP_{name} as
        select * exclude (rn) from (
          select *, {avail} avail, row_number() over (partition by corp_code, scope, pmi, {avail} order by t desc) rn from (
            select e.corp_code, e.scope, e.pmi, e.t, a0.receipt, a0.method, {", ".join(columns)}
            from (select distinct corp_code, scope, pmi, avail t from TC where item in ({quoted})) e {" ".join(joins)})
        ) where rn = 1""")
    con.execute(f"""
        create or replace table steps_{name} as
        select corp_code, scope, t, max(best) best from (
          select corp_code, scope, avail t,
                 max(pmi * 100000 + (avail - date '1970-01-01')) over (partition by corp_code, scope order by avail
                      rows between unbounded preceding and current row) best
          from TP_{name}) group by corp_code, scope, t""")


def _verified_cashflow_facts(con, paths):
    """Stage receipt-confirmed KRW observations and sum known acquisition components within one source."""
    con.execute("""
        create or replace table strict_cashflow_values as
        select r.rcept_no receipt, r.corp_code, r.fs_div scope, r.currency, r.value_role,
               r.period_start::date period_start, r.period_end::date period_end, r.period_months as months,
               g.avail available_on, r.item, try_cast(r.amount as double) amount,
               r.source, r.source_file, r.account_id, r.account_nm
        from read_parquet(?, union_by_name = true) r join led g on g.rcept_no = r.rcept_no
        where r.corp_code = g.corp_code and r.currency = 'KRW' and r.fs_div in ('CFS', 'OFS')
          and r.rcept_dt::date = g.rdt and g.rdt <= g.avail
          and r.period_months in (3, 6, 9, 12) and r.period_kind in ('ytd', 'annual')
          and r.period_start <= r.period_end and r.period_end <= g.rdt
          and date_diff('month', r.period_start, r.period_end) + 1 = r.period_months
          and r.period_start::date = case when r.period_end::date = last_day(r.period_end::date)
                then date_trunc('month', r.period_end::date) - to_months(r.period_months::int - 1)
                else r.period_end::date - to_months(r.period_months::int) + interval '1 day' end
          and r.value_role in ('current', 'prior')
          and (r.value_role = 'prior' or (year(r.period_end) * 12 + month(r.period_end) - 1 = g.pmi
                                        and r.period_months = 3 * g.q))
          and ((r.source in ('xbrl_instance', 'document_xml') and r.period_end_basis = 'filing_period'
                and r.fs_div_basis = 'context_axis_or_section')
               or (r.source = 'api_json' and r.receipt_status = 'listed_receipt_match'
                   and r.period_end_basis = 'registry' and r.fs_div_basis = 'requested_scope')
               or (r.source = 'bulk_receipt_linked' and r.period_end_basis = 'bulk_settlement_date'
                   and r.fs_div_basis = 'caption')
               or (r.source = 'bulk_linked' and r.value_role = 'current' and r.period_end_basis = 'parsed_table'
                   and r.fs_div_basis = 'parsed_table'))
          and not coalesce(r.conflict, false) and isfinite(try_cast(r.amount as double))
          and ((r.item = 'ocf' and r.sj_div = 'CF'
                and not regexp_matches(coalesce(r.account_nm, ''), '창출|중단영업|계속영업')
                and not regexp_matches(coalesce(r.account_id, ''), 'ContinuingOperations|DiscontinuedOperations'))
               or (r.item in ('capex_tangible', 'capex_intangible', 'capex_tangible_component',
                              'capex_intangible_component') and r.sj_div = 'CF')
               or (r.item = 'revenue' and r.sj_div in ('IS', 'CIS')))""", [paths])
    # Receipt-level originals take precedence; a bulk snapshot only fills an item the originals lack.
    # Rank: originals (0) > bulk rows linked here (1) > bulk rows linked in STEP 30 (2).
    con.execute("""
        delete from strict_cashflow_values b
        where b.source in ('bulk_receipt_linked', 'bulk_linked') and exists (
            select 1 from strict_cashflow_values o
            where o.receipt = b.receipt and o.scope = b.scope
              and o.value_role = b.value_role and o.item = b.item
              and o.period_start = b.period_start and o.period_end = b.period_end
              and case o.source when 'bulk_linked' then 2 when 'bulk_receipt_linked' then 1 else 0 end
                < case b.source when 'bulk_linked' then 2 else 1 end)""")
    # A component total covers one context column. An absent or unparsed intangible total never implies zero.
    con.execute("""
        create or replace table strict_cashflow_facts as
        with lines as (
          select receipt, corp_code, scope, currency, value_role, period_start, period_end, months, available_on,
                 item, source, source_file, coalesce(nullif(account_id, ''), account_nm) line,
                 min(abs(amount)) amount, count(distinct abs(amount)) variants
          from strict_cashflow_values
          where item like '%_component' and (source = 'xbrl_instance'
                or (source = 'document_xml' and regexp_matches(account_nm, '취득|구입|매입')))
          group by all
        ), total_or_component as (
          select receipt, corp_code, scope, currency, value_role, period_start, period_end, months, available_on,
                 item, case when item like 'capex%' then abs(amount) else amount end amount, 0 priority
          from strict_cashflow_values where item not like '%_component'
          union all
          select receipt, corp_code, scope, currency, value_role, period_start, period_end, months, available_on,
                 replace(item, '_component', '') item, sum(amount), 1 priority
          from lines group by receipt, corp_code, scope, currency, value_role, period_start, period_end, months,
                          available_on, item, source, source_file
          having max(variants) = 1 and count(line) = count(*)
        ), preferred as (
          select * from total_or_component qualify priority = min(priority) over
            (partition by receipt, corp_code, scope, currency, value_role, period_start, period_end, months, item)
        )
        select receipt, corp_code, scope, currency, value_role, period_start, period_end, months, available_on,
               item, min(amount) amount, bool_or(priority = 1) component_sum
        from preferred group by all having count(distinct amount) = 1""")


def _verified_cashflow_ttm(con):
    """Use proven cumulative amounts, including earlier exact OCF reports available at the anchor receipt."""
    con.execute("""
        create or replace table strict_cashflow_ttm as
        with comparable as (
            select c.receipt, c.corp_code, c.scope, c.currency, c.period_start, c.period_end, c.available_on, c.item,
                   c.amount - p.amount difference, c.component_sum or p.component_sum component_sum,
                   (c.period_start - interval '1 year')::date annual_start,
                   (c.period_start - interval '1 day')::date annual_end, p.receipt prior_interim_receipt,
                   dense_rank() over (partition by c.receipt, c.corp_code, c.scope, c.currency, c.item, c.period_start, c.period_end
                       order by (c.receipt = p.receipt) desc, p.available_on desc) comparable_rank
            from strict_cashflow_facts c join strict_cashflow_facts p using (corp_code, scope, currency, item, months)
            where c.value_role = 'current' and c.months in (3, 6, 9)
              and ((c.receipt = p.receipt and p.value_role = 'prior')
                   or (c.item = 'ocf' and p.value_role = 'current' and p.available_on <= c.available_on))
              and p.period_start = (c.period_start - interval '1 year')::date
              and p.period_end = case when c.period_end = last_day(c.period_end)
                     then last_day(c.period_end - interval '1 year') else (c.period_end - interval '1 year')::date end
        ), bridges as (
            select i.receipt, i.corp_code, i.scope, i.currency, i.period_start, i.period_end, i.available_on, i.item,
                   i.difference + a.amount amount, i.component_sum or a.component_sum component_sum,
                   a.receipt annual_receipt, i.prior_interim_receipt,
                   case when i.receipt <> i.prior_interim_receipt then 'prior_interim_and_annual_receipts'
                        when i.receipt = a.receipt then 'same_receipt_comparatives' else 'prior_annual_receipt' end method,
                   dense_rank() over (partition by i.receipt, i.corp_code, i.scope, i.currency, i.item, i.period_end
                       order by (i.receipt = a.receipt) desc, a.available_on desc) n
            from comparable i join strict_cashflow_facts a on i.corp_code = a.corp_code and i.scope = a.scope
              and i.currency = a.currency and i.item = a.item and i.annual_end = a.period_end
              and i.annual_start = a.period_start and a.months = 12 and i.available_on >= a.available_on
              and (i.receipt = a.receipt or a.value_role = 'current')
            where i.comparable_rank = 1
        )
        select receipt, corp_code, scope, currency, period_start, period_end, available_on, item, amount,
               component_sum, receipt annual_receipt, null::varchar prior_interim_receipt, 'annual' method
        from strict_cashflow_facts where value_role = 'current' and months = 12
        union all
        select receipt, corp_code, scope, currency, period_start, period_end, available_on, item, min(amount),
               bool_or(component_sum), max(annual_receipt), max(prior_interim_receipt), min(method) from bridges
        where n = 1 group by receipt, corp_code, scope, currency, period_start, period_end, available_on, item
        having count(distinct amount) = 1""")


def verified_cashflow_candidates(links, *, ledger_path=LEDGER, extra_accounts, max_lag_months=6):
    """Return each latest fully evidenced OCF/FCF/Sales observation for the supplied issuer-scope links.

    Links carry dt, market, code, corp_code, scope and market_cap_krw. The caller verifies historical
    issuer identity and permissible statement scope for every link. Period timing and disclosure timing
    are evaluated separately. The amount columns retain the components of each accepted ratio.
    """
    if max_lag_months not in (3, 6):
        raise ValueError("max_lag_months must be 3 (primary) or 6 (comparison)")
    paths = [Path(path).as_posix() for path in extra_accounts]
    if not paths:
        raise ValueError("receipt-linked cash-flow account inputs are required")
    with duckdb.connect(config={"threads": 4}) as con:
        register_ledger(con, Path(ledger_path), verified=True)
        _verified_cashflow_facts(con, paths)
        _verified_cashflow_ttm(con)
        con.register("strict_links", links)
        return con.execute("""
            with anchors as (
                select o.*, t.amount tangible, i.amount intangible, r.amount revenue,
                       t.annual_receipt tangible_annual_receipt, i.annual_receipt intangible_annual_receipt,
                       r.annual_receipt revenue_annual_receipt,
                       coalesce(t.component_sum, false) or coalesce(i.component_sum, false) capex_component_sum
                from strict_cashflow_ttm o
                left join (select * from strict_cashflow_ttm where item = 'capex_tangible') t
                  using (receipt, corp_code, scope, currency, period_start, period_end, available_on)
                left join (select * from strict_cashflow_ttm where item = 'capex_intangible') i
                  using (receipt, corp_code, scope, currency, period_start, period_end, available_on)
                left join (select * from strict_cashflow_ttm where item = 'revenue') r
                  using (receipt, corp_code, scope, currency, period_start, period_end, available_on)
                where o.item = 'ocf'
            ), eligible as (
                select l.dt, l.market, l.code, l.market_cap_krw, a.*,
                       date_diff('month', a.period_end, l.dt) staleness_months
                from strict_links l join anchors a using (corp_code, scope)
                where a.available_on <= l.dt::date and a.period_end <= l.dt::date
                  and l.dt::date <= case when a.period_end = last_day(a.period_end)
                         then last_day(a.period_end + to_months(?)) else a.period_end + to_months(?) end
            )
            select dt, market, code, corp_code, scope, currency, metric, value, period_end, available_on,
                   receipt, method, annual_receipt, prior_interim_receipt, tangible_annual_receipt, intangible_annual_receipt,
                   revenue_annual_receipt, staleness_months, amount ocf_ttm, tangible capex_tangible_ttm,
                   intangible capex_intangible_ttm, revenue revenue_ttm, capex_component_sum,
                   case when tangible is null and intangible is null then 'missing_both_capex_components'
                        when tangible is null then 'missing_tangible_capex'
                        when intangible is null then 'missing_intangible_capex'
                        when tangible < 0 or intangible < 0 then 'negative_capex_ttm'
                        when not coalesce(market_cap_krw > 0, false) then 'missing_market_cap'
                   end fcf_anchor_missing_cause
            from eligible
            cross join lateral (values
                ('ocf_yield_final', amount / case when market_cap_krw > 0 then market_cap_krw end),
                ('ocf_to_sales_ttm', amount / nullif(revenue, 0)),
                ('fcf_yield_final', case when tangible >= 0 and intangible >= 0 and market_cap_krw > 0
                                   then (amount - tangible - intangible) / market_cap_krw end)
            ) candidate(metric, value)
            where isfinite(value)
            qualify row_number() over (partition by dt, market, code, metric
                order by period_end desc, available_on desc, scope, receipt desc) = 1
            order by dt, market, code, metric""", [max_lag_months, max_lag_months]).df()


def pick_pairs(con, links, name):
    """Best complete component set for each link row, same staleness rule as the OCF pick."""
    con.register("links", links)
    return con.execute(f"""
        with pick as (
          select l.rid, l.link, l.corp_code, l.scope, l.d, s.best // 100000 pmi,
                 date '1970-01-01' + cast(s.best % 100000 as int) pick_avail
          from links l asof join steps_{name} s on l.corp_code = s.corp_code and l.scope = s.scope and l.d >= s.t)
        select p.rid, p.link, p.pmi, t.* exclude (corp_code, scope, pmi, t),
               (year(p.d) * 12 + month(p.d) - 1) - p.pmi staleness_months
        from pick p join TP_{name} t on t.corp_code = p.corp_code and t.scope = p.scope and t.pmi = p.pmi and t.avail = p.pick_avail
        where (year(p.d) * 12 + month(p.d) - 1) - p.pmi between 0 and {MAX_STALENESS_MONTHS}""").df()


# ---------------------------------------------------------------- panel
def panel_files(root=PANEL_INPUT):
    return sorted(Path(root).glob("*/year=*/valuation_pit_panel.parquet"))


def read_panel_keys(files):
    frames = []
    for path in files:
        schema = duckdb.sql(f"select * from read_parquet('{path.as_posix()}') limit 0").columns
        columns = [c for c in PANEL_COLUMNS if c in schema]
        frame = duckdb.sql(f"select {', '.join(columns)} from read_parquet('{path.as_posix()}')").df()
        frame["panel_file"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def month_of(series):
    return series.dt.year * 12 + series.dt.month - 1


def build_links(panel):
    """Own filing link and the verified per_linked filing link for every panel row (PIT checked)."""
    rid = np.arange(len(panel))
    d = panel.dt.dt.normalize()
    own = pd.DataFrame({"rid": rid, "link": "panel_filing", "corp_code": panel.corp_code, "scope": panel.scope, "d": d})
    own = own[own.scope.isin(SCOPES) & own.corp_code.notna()]
    verified = (panel.per_linked_receipt.notna() & panel.per_linked_scope.isin(SCOPES) & panel.per_linked_corp_code.notna()
                & panel.per_linked_verified_statement_scope.fillna(False).astype(bool)
                & panel.per_linked_official_receipt_confirmed.fillna(False).astype(bool)
                & (panel.per_linked_financial_available_on <= panel.dt))
    alt = pd.DataFrame({"rid": rid, "link": "per_linked_verified", "corp_code": panel.per_linked_corp_code,
                        "scope": panel.per_linked_scope, "d": d})[verified.to_numpy()]
    links = pd.concat([own, alt], ignore_index=True)
    links["d"] = links.d.dt.date
    return links.drop_duplicates(["rid", "corp_code", "scope"])


def recompute(panel, con):
    """Own engine values for every panel row; own filing link first, verified per_linked link second."""
    links = build_links(panel)
    picked = select_as_of(con, links)
    picked["link_rank"] = picked.link.map({"panel_filing": 0, "per_linked_verified": 1})
    picked = picked.sort_values(["rid", "link_rank"]).drop_duplicates("rid")
    out = pd.DataFrame({"rid": np.arange(len(panel))}).merge(picked, on="rid", how="left")
    mc = panel.market_cap_krw.to_numpy()
    valid_mc = mc > 0
    out["market_cap_ok"] = valid_mc
    out["ocf_yield_recomputed"] = np.where(valid_mc, out.ocf / mc, np.nan)
    for name, prefix in (("fcf", "fcf_"), ("sales", "sales_")):
        frame = pick_pairs(con, links, name)
        frame["link_rank"] = frame.link.map({"panel_filing": 0, "per_linked_verified": 1})
        frame = frame.sort_values(["rid", "link_rank"]).drop_duplicates("rid").drop(columns=["link_rank", "t"], errors="ignore")
        out = out.merge(frame.add_prefix(prefix).rename(columns={prefix + "rid": "rid"}), on="rid", how="left")
    out["capex"] = out.fcf_v1 + out.fcf_v2  # tangible required; intangible is a parsed value or explicit zero
    out["capex_available_on"] = out.fcf_avail
    out["intangible_zero"] = out.fcf_z2
    out["capex_method"] = np.where(out.capex.isna(), None, np.where(out.fcf_c1.fillna(False).astype(bool) | out.fcf_c2.fillna(False).astype(bool), "component_sum", "total"))
    out["revenue"] = out.sales_v1
    out["revenue_avail"] = out.sales_avail
    out["fcf_yield_recomputed"] = np.where(valid_mc, (out.fcf_v0 - out.capex) / mc, np.nan)
    out["ocf_to_sales_recomputed"] = out.sales_v0 / out.revenue.where(out.revenue.abs() > 0)
    # lag of the chosen period behind the filing the panel row is linked to (0 = same or newer period)
    own_pe = month_of(panel.period_end).to_numpy()
    alt_pe = month_of(panel.per_linked_period_end).to_numpy()
    for column, link_column, pmi_column in (("lag_ocf", "link", "pmi"), ("lag_fcf", "fcf_link", "fcf_pmi"), ("lag_sales", "sales_link", "sales_pmi")):
        link_pe = np.where(out[link_column].eq("per_linked_verified"), alt_pe, own_pe)
        out[column] = np.where(np.isnan(link_pe), 0.0, np.maximum(link_pe - out[pmi_column], 0)) + 0 * out[pmi_column]
    out["fcf_mixed"] = out[["fcf_m0", "fcf_m1", "fcf_m2"]].eq("ttm_cross_filing").any(axis=1) & out.fcf_pmi.notna()
    out["sales_mixed"] = out[["sales_m0", "sales_m1"]].eq("ttm_cross_filing").any(axis=1) & out.sales_pmi.notna()
    out["ocf_mixed"] = out.method.eq("ttm_cross_filing")
    # scale sanity: a cash-flow TTM above twice total assets is a unit error, not a business fact (assets from the panel)
    assets = number(panel.assets).where(lambda a: a > 0).to_numpy()
    rejects = {}
    def reject(label, mask, columns):
        mask = np.asarray(mask & ~np.isnan(assets), dtype=bool)
        rejects[label] = int(mask.sum())
        out.loc[mask, columns] = np.nan
    reject("ocf_above_2x_assets", out.ocf.abs().to_numpy() > 2 * assets, ["ocf", "ocf_yield_recomputed"])
    reject("fcf_ocf_above_2x_assets", out.fcf_v0.abs().to_numpy() > 2 * assets, ["fcf_v0", "fcf_yield_recomputed"])
    reject("capex_above_2x_assets", out.capex.abs().to_numpy() > 2 * assets, ["capex", "fcf_yield_recomputed"])
    reject("ocf_to_sales_ocf_above_2x_assets", out.sales_v0.abs().to_numpy() > 2 * assets, ["sales_v0", "ocf_to_sales_recomputed"])
    out.attrs["rejects"] = rejects
    return out


def apply_lag(own, max_lag):
    """Blank recomputed values whose fiscal period lags the panel-linked filing by more than max_lag months."""
    if max_lag is None:
        return own
    o = own.copy()
    for lag, columns in (("lag_ocf", ["ocf", "ocf_yield_recomputed"]), ("lag_fcf", ["fcf_v0", "fcf_v1", "fcf_v2", "capex", "fcf_yield_recomputed"]),
                         ("lag_sales", ["sales_v0", "sales_v1", "revenue", "ocf_to_sales_recomputed"])):
        o.loc[o[lag] > max_lag, columns] = np.nan
    return o


def number(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def combine(panel, own, candidate):
    """Preserve existing values, fill the rest from the recomputed engine and the unreflected candidate run."""
    n = len(panel)
    mc = number(panel.market_cap_krw).where(lambda s: s > 0)
    res = pd.DataFrame(index=range(n))
    p = panel.reset_index(drop=True)
    o = own.reset_index(drop=True)
    pe_month = month_of(p.period_end)
    existing_ocf_yield = number(p.ocf_yield_ttm_review)
    existing_ocf = number(p.operating_cash_flow_ttm)
    existing_capex = number(p.capex_ttm)
    existing_fcf = number(p.fcf_yield)
    existing_rev = number(p.revenue_ttm)
    # lineage of the recomputed value
    res["ocf_ttm_recomputed"] = o.ocf
    res["capex_ttm_recomputed"] = o.capex
    res["revenue_ttm_recomputed"] = o.revenue
    res["recomputed_period_end"] = pd.to_datetime(
        (o.pmi // 12).astype("Int64").astype(str) + "-" + (o.pmi % 12 + 1).astype("Int64").astype(str) + "-01",
        errors="coerce") + pd.offsets.MonthEnd(0)
    res["recomputed_receipt"] = o.receipt
    res["recomputed_scope"] = o.scope
    link_pe = month_of(p.per_linked_period_end).where(o.link.eq("per_linked_verified"), month_of(p.period_end))
    # fresh = the recomputed period is at least as recent as the filing the panel itself is linked to
    res["cashflow_fresh"] = ((o.pmi >= link_pe) | link_pe.isna()).where(o.pmi.notna())
    res["recomputed_ttm_method"] = o.method
    res["recomputed_available_on"] = pd.to_datetime(o.avail)
    own_ok = o.ocf.notna() & mc.notna()
    cand = candidate.reset_index(drop=True) if candidate is not None else None
    # --- OCF
    use_existing = existing_ocf_yield.notna()
    res["ocf_yield_final"] = existing_ocf_yield.where(use_existing, o.ocf_yield_recomputed)
    cand_ocf = cand.operating_cash_flow_ttm if cand is not None else pd.Series(np.nan, index=p.index)
    cand_ok = ~use_existing & ~own_ok & cand_ocf.notna() & mc.notna()
    res.loc[cand_ok, "ocf_yield_final"] = (cand_ocf / mc)[cand_ok]
    res["ocf_ttm_final"] = existing_ocf.where(use_existing & existing_ocf.notna(),
                                              np.where(use_existing, existing_ocf_yield * mc, o.ocf))
    res.loc[cand_ok, "ocf_ttm_final"] = cand_ocf[cand_ok]
    source = pd.Series(np.nan, index=p.index, dtype=object)
    source[own_ok] = "recomputed_" + o.link[own_ok].astype(str)
    source[cand_ok] = "candidate_run_29ed1bfa812f6dbe"
    source[use_existing] = "existing_" + p.ocf_yield_ttm_review_source.fillna("panel").astype(str)[use_existing]
    res["cashflow_source"] = source
    # --- lineage columns (own engine values; existing values keep panel lineage)
    from_own = ~use_existing & own_ok
    res["cashflow_receipt"] = o.receipt.where(from_own, p.receipt.where(use_existing))
    res["cashflow_scope"] = o.scope.where(from_own, p.scope.where(use_existing))
    res["cashflow_period_end"] = pd.to_datetime(
        (o.pmi // 12).astype("Int64").astype(str) + "-" + (o.pmi % 12 + 1).astype("Int64").astype(str) + "-01",
        errors="coerce") + pd.offsets.MonthEnd(0)
    res.loc[~from_own, "cashflow_period_end"] = p.period_end.where(use_existing)[~from_own]
    res["cashflow_available_on"] = pd.to_datetime(o.avail).where(from_own, p.financial_available_on.where(use_existing))
    res["cashflow_ttm_method"] = o.method.where(from_own, "existing_panel_value")
    res.loc[~from_own & ~use_existing & ~cand_ok, "cashflow_ttm_method"] = np.nan
    res.loc[cand_ok, "cashflow_ttm_method"] = "candidate_run_ttm"
    res["cashflow_link"] = o.link.where(from_own)
    res.loc[cand_ok, "cashflow_receipt"] = p.receipt[cand_ok]
    res.loc[cand_ok, "cashflow_scope"] = p.scope[cand_ok]
    res.loc[cand_ok, "cashflow_period_end"] = p.period_end[cand_ok]
    res.loc[cand_ok, "cashflow_available_on"] = cand.cand_avail[cand_ok]
    res["cashflow_lag_months"] = o.lag_ocf.where(from_own, 0.0).where(from_own | use_existing | cand_ok).astype("Float64")
    res["cashflow_mixed_vintage"] = o.ocf_mixed.where(from_own).astype("boolean")
    res["cashflow_financial_sector"] = p.finance_class.eq("financial").where(p.finance_class.notna()).astype("boolean")
    res["cashflow_fresh"] = res.cashflow_fresh.astype("boolean").where(from_own, True).where(from_own | use_existing | cand_ok, pd.NA)
    stale = o.staleness_months.where(from_own)
    existing_stale = month_of(p.dt) - pe_month
    res["cashflow_staleness_months"] = stale.where(from_own, existing_stale.where(use_existing)).astype("Float64")
    # --- capex, FCF
    res["capex_available_on"] = pd.to_datetime(o.capex_available_on).where(o.capex.notna())
    res["revenue_available_on"] = pd.to_datetime(o.revenue_avail).where(o.revenue.notna())
    res["capex_intangible_zero_rule"] = o.intangible_zero.astype("boolean").where(o.capex.notna())
    res["capex_method"] = o.capex_method.where(o.capex.notna())
    own_fcf = o.fcf_yield_recomputed
    cand_fcf = cand.fcf_yield if cand is not None else pd.Series(np.nan, index=p.index)
    fcf_existing = existing_fcf.notna()
    fcf_own = ~fcf_existing & own_fcf.notna()
    fcf_cand = ~fcf_existing & ~fcf_own & cand_fcf.notna()
    res["fcf_yield_final"] = existing_fcf.where(fcf_existing, own_fcf).where(~fcf_cand, cand_fcf)
    cand_capex = cand.capex_ttm if cand is not None else pd.Series(np.nan, index=p.index)
    res["capex_ttm_final"] = existing_capex.where(fcf_existing, o.capex).where(~fcf_cand, cand_capex)
    res.loc[fcf_existing, "capex_method"] = "existing_panel_value"
    res["fcf_source"] = np.where(fcf_existing, "existing_panel_value", np.where(fcf_own, "recomputed", np.where(fcf_cand, "candidate_run_29ed1bfa812f6dbe", None)))
    # --- revenue and OCF/Sales
    ocf_pair = existing_ocf.notna() & existing_rev.notna() & existing_rev.abs().gt(0)
    res["revenue_ttm_final"] = existing_rev.where(ocf_pair, o.revenue)
    existing_ratio = (existing_ocf / existing_rev.where(existing_rev.abs() > 0)).where(ocf_pair)
    own_ratio = o.ocf_to_sales_recomputed
    # fall back to the final OCF amount over the panel revenue only when both come from the same panel filing
    derived_ok = use_existing & existing_ocf.isna() & existing_rev.abs().gt(0)
    derived_ratio = ((existing_ocf_yield * mc) / existing_rev.where(existing_rev.abs() > 0)).where(derived_ok)
    # panel revenue TTM of the same filing and scope as the recomputed OCF fills gaps of the bulk statement files
    panel_revenue_ok = (existing_rev.abs().gt(0) & p.scope.isin(SCOPES) & (p.scope == o.scope) & (pe_month == o.pmi)
                        & o.ocf.notna() & ~ocf_pair & own_ratio.isna() & ~derived_ratio.notna())
    panel_revenue_ratio = (o.ocf / existing_rev.where(existing_rev.abs() > 0)).where(panel_revenue_ok)
    ratio = existing_ratio.where(ocf_pair, own_ratio)
    ratio = ratio.where(ratio.notna() | ~panel_revenue_ok, panel_revenue_ratio)
    ratio = ratio.where(lambda s: s.notna() | ~derived_ok, derived_ratio)
    res["ocf_to_sales_ttm"] = ratio
    res["revenue_ttm_final"] = res.revenue_ttm_final.where(~panel_revenue_ok | res.revenue_ttm_final.notna(), existing_rev)
    res["ocf_to_sales_source"] = np.where(ocf_pair, "existing_panel_amounts",
                                          np.where(own_ratio.notna(), "recomputed",
                                                   np.where(panel_revenue_ratio.notna(), "recomputed_ocf_over_panel_revenue",
                                                            np.where(derived_ratio.notna() & ratio.notna(), "existing_ocf_yield_over_panel_revenue", None))))
    def month_end(index):
        text = (index // 12).astype("Int64").astype(str) + "-" + (index % 12 + 1).astype("Int64").astype(str) + "-01"
        return pd.to_datetime(text, errors="coerce") + pd.offsets.MonthEnd(0)
    res["fcf_lag_months"] = o.lag_fcf.where(fcf_own, 0.0).where(fcf_own | fcf_existing | fcf_cand).astype("Float64")
    res["fcf_mixed_vintage"] = o.fcf_mixed.where(fcf_own).astype("boolean")
    sales_lag = o.lag_sales.where(~ocf_pair & own_ratio.notna(), 0.0).where(~panel_revenue_ok, o.lag_ocf)
    res["ocf_to_sales_lag_months"] = sales_lag.where(ratio.notna()).astype("Float64")
    res["ocf_to_sales_mixed_vintage"] = o.sales_mixed.where(~ocf_pair & own_ratio.notna()).astype("boolean")
    res.loc[fcf_cand, "capex_available_on"] = cand.cand_avail[fcf_cand]
    res.loc[fcf_cand, "fcf_period_end"] = p.period_end[fcf_cand]
    res["fcf_ocf_ttm"] = o.fcf_v0.where(fcf_own)
    res["fcf_period_end"] = month_end(o.fcf_pmi).where(fcf_own)
    res["ocf_to_sales_ocf_ttm"] = o.sales_v0.where(~ocf_pair & own_ratio.notna()).where(~panel_revenue_ok, o.ocf)
    res["ocf_to_sales_period_end"] = month_end(o.sales_pmi).where(~ocf_pair & own_ratio.notna()).where(~panel_revenue_ok, month_end(o.pmi))
    res["_own_ocf_yield"] = o.ocf_yield_recomputed
    res["_own_fcf_yield"] = own_fcf
    res["_own_ratio"] = own_ratio
    res["_existing_ratio"] = existing_ratio
    return res


# ---------------------------------------------------------------- diagnostics
def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def missing_pct(series):
    return round(100 * float(series.isna().mean()), 3)


VARIANTS = (("primary_lag_le_3m", 3), ("fresh_only_lag_0", 0), ("sensitivity_lag_le_15m", None))


def coverage_table(rows, results):
    """Before/after missing rates on the eligible sample, overall and by year, for each lag variant.

    `results` maps the variant name to the combined result (same row order as `rows`).
    """
    ratio_before = rows.operating_cash_flow_ttm / rows.revenue_ttm.where(rows.revenue_ttm.abs() > 0)
    metrics = {"ocf_yield": (rows.ocf_yield_ttm_review, "ocf_yield_final"), "ocf_to_sales": (ratio_before, "ocf_to_sales_ttm"),
               "fcf_yield": (rows.fcf_yield, "fcf_yield_final")}
    out, year = [], rows.dt.dt.year
    masks = [("overall", pd.Series(True, index=rows.index))] + [(str(y), year.eq(y)) for y in sorted(year.unique())]
    for variant, frame in results.items():
        for metric, (before, column) in metrics.items():
            before, after = number(before), number(frame[column])
            for scope, mask in masks:
                b, a = before[mask], after[mask]
                out.append(dict(variant=variant, metric=metric, scope=scope, sample=int(mask.sum()), missing_before=int(b.isna().sum()),
                                missing_after=int(a.isna().sum()), missing_before_pct=missing_pct(b), missing_after_pct=missing_pct(a),
                                added=int((b.isna() & a.notna()).sum()), lost=int((b.notna() & a.isna()).sum())))
    return pd.DataFrame(out)


def validation_rows(rows, res, con, rejects=None):
    """Agreement of recomputed with existing values, conflicts, PIT and lineage checks."""
    out = []
    def add(check, scope, n, value, note=""):
        out.append(dict(check=check, scope=scope, n=int(n), value=value, note=note))
    def agreement(name, mine, theirs):
        both = mine.notna() & theirs.notna()
        same = (mine[both] - theirs[both]).abs() <= TOLERANCE * np.maximum(theirs[both].abs(), 1e-12) + 1e-15
        add(f"{name}_agreement_rate", "eligible_overlap", both.sum(), round(float(same.mean()), 6) if both.any() else np.nan,
            f"relative tolerance {TOLERANCE}")
        add(f"{name}_disagreeing_rows", "eligible_overlap", (~same).sum(), int((~same).sum()))
    agreement("ocf_yield", number(res._own_ocf_yield), number(rows.ocf_yield_ttm_review))
    same = (res.recomputed_period_end == rows.period_end) & (res.recomputed_scope == rows.scope)
    agreement("ocf_yield_same_period_scope", number(res._own_ocf_yield).where(same), number(rows.ocf_yield_ttm_review))
    agreement("fcf_yield_same_period_scope", number(res._own_fcf_yield).where(same), number(rows.fcf_yield))
    agreement("fcf_yield", number(res._own_fcf_yield), number(rows.fcf_yield))
    agreement("ocf_to_sales", number(res._own_ratio).where(same), number(res._existing_ratio))
    for name, column in (("ocf_ttm", "ocf_ttm_recomputed"), ("capex_ttm", "capex_ttm_recomputed")):
        existing = number(rows.operating_cash_flow_ttm if name == "ocf_ttm" else rows.capex_ttm)
        agreement(name, number(res[column]), existing)
    new = res.cashflow_available_on.notna() & res.cashflow_source.fillna("").str.startswith("recomputed")
    add("look_ahead_violations_cashflow_available_on_after_dt", "recomputed_rows", new.sum(),
        int((res.cashflow_available_on[new] > rows.dt[new]).sum()))
    for column in ("capex_available_on", "revenue_available_on"):
        valid = res[column].notna()
        add(f"look_ahead_violations_{column}", "all_rows", valid.sum(), int((res[column][valid] > rows.dt[valid]).sum()))
    stale = res.cashflow_staleness_months[new].astype(float)
    for q in (0.5, 0.9, 1.0):
        add(f"staleness_months_q{int(q * 100)}", "recomputed_rows", stale.notna().sum(), float(stale.quantile(q)))
    add("staleness_over_6_months_share", "recomputed_rows", stale.notna().sum(), round(float((stale > 6).mean()), 4))
    add("intangible_zero_rule_rows", "capex_recomputed", res.capex_ttm_recomputed.notna().sum(),
        int(res.capex_intangible_zero_rule.fillna(False).sum()))
    for reason, count in {**(rejects or {}), **dict(con.execute("select reason, n from rejects").fetchall())}.items():
        add(f"rejected_{reason}", "all_rows", count, int(count), "evidenced errors removed, no winsorizing")
    for column, label, limit in (("ocf_yield_final", "ocf_yield", 2), ("fcf_yield_final", "fcf_yield", 2), ("ocf_to_sales_ttm", "ocf_to_sales", 5)):
        new_rows = res[column].notna() & rows[{"ocf_yield_final": "ocf_yield_ttm_review", "fcf_yield_final": "fcf_yield", "ocf_to_sales_ttm": "revenue_ttm"}[column]].isna()
        add(f"new_rows_abs_{label}_above_{limit}", "recovered_rows", new_rows.sum(), int((res[column][new_rows].abs() > limit).sum()), "kept (not winsorized)")
    for table, label in (("conflicts_receipt", "receipt_level"), ("conflicts_fact", "fact_level")):
        add(f"conflict_keys_{label}", "all_sources", scalar(con, f"select count(*) from {table}"), np.nan, "dropped")
    return pd.DataFrame(out)


def cause_table(rows, res, con):
    """Why the metric stays missing, by year (for eligible rows still missing after recovery)."""
    year = rows.dt.dt.year
    corp = rows.corp_code.notna() | rows.per_linked_corp_code.notna()
    scope_known = rows.scope.isin(SCOPES) | (rows.per_linked_scope.isin(SCOPES) & rows.per_linked_receipt.notna())
    have_cf = con.execute("select distinct corp_code, scope from F where item = 'ocf'").df()
    keys = set(map(tuple, have_cf.itertuples(index=False, name=None)))
    own_has = pd.Series([(c, s) in keys for c, s in zip(rows.corp_code, rows.scope)], index=rows.index)
    alt_has = pd.Series([(c, s) in keys for c, s in zip(rows.per_linked_corp_code, rows.per_linked_scope)], index=rows.index)
    mc_ok = number(rows.market_cap_krw).gt(0)
    ocf_miss = res.ocf_yield_final.isna()
    causes = pd.Series("recovered", index=rows.index, dtype=object)
    def label(mask, text):
        causes[mask & causes.eq("recovered")] = text
    label(ocf_miss & ~mc_ok, "market_cap_missing")
    label(ocf_miss & ~corp, "no_issuer_link")
    label(ocf_miss & ~scope_known, "statement_scope_unknown_or_unverified")
    label(ocf_miss & ~own_has & ~alt_has, "no_cash_flow_account_in_local_sources")
    label(ocf_miss, "cash_flow_present_but_no_computable_ttm_within_15_months")
    metric_cause = {"ocf_yield": causes.where(ocf_miss, "recovered")}
    sales = causes.copy()
    sales[~ocf_miss & res.ocf_to_sales_ttm.isna()] = "revenue_ttm_missing_or_zero"
    sales[ocf_miss] = causes[ocf_miss]
    metric_cause["ocf_to_sales"] = sales.where(res.ocf_to_sales_ttm.isna(), "recovered")
    fcf = causes.copy()
    fcf[~ocf_miss & res.fcf_yield_final.isna()] = "capex_tangible_missing"
    fcf[ocf_miss] = causes[ocf_miss]
    metric_cause["fcf_yield"] = fcf.where(res.fcf_yield_final.isna(), "recovered")
    out = []
    for metric, series in metric_cause.items():
        table = pd.DataFrame({"year": year, "cause": series})
        table = table[table.cause.ne("recovered")].groupby(["year", "cause"]).size().reset_index(name="rows")
        table.insert(0, "metric", metric)
        out.append(table)
    return pd.concat(out, ignore_index=True)


def vqm_table(rows, res):
    """Common VQM sample (final_financial_metric_recovery.common_sample) with the recovered cash-flow metrics."""
    frame = rows.copy()
    for column in ("pbr_with_supplement", "pbr_verified", "earnings_yield_ttm", "momentum_252d_skip20", "roa_operating_ttm_review",
                   *CORE):
        if column not in frame:
            frame[column] = np.nan
    frame["ocf_yield_final"] = number(res.ocf_yield_final).to_numpy()
    frame["ocf_to_sales_ttm"] = number(res.ocf_to_sales_ttm).to_numpy()
    frame["fcf_yield_final"] = number(res.fcf_yield_final).to_numpy()
    year = frame.dt.dt.year
    conditions = {
        "core": pd.Series(True, index=frame.index),
        "with_roa": frame[BASELINE_COLUMNS["roa"]].notna(),
        "with_ocf_yield_baseline": frame[BASELINE_COLUMNS["ocf_yield"]].notna(),
        "with_ocf_yield_final": frame.ocf_yield_final.notna(),
        "with_ocf_yield_and_roa_final": frame.ocf_yield_final.notna() & frame[BASELINE_COLUMNS["roa"]].notna(),
        "with_ocf_to_sales": frame.ocf_to_sales_ttm.notna(),
        "with_fcf_yield": frame.fcf_yield_final.notna(),
        "with_ocf_yield_ocf_to_sales_fcf_yield": frame.ocf_yield_final.notna() & frame.ocf_to_sales_ttm.notna() & frame.fcf_yield_final.notna(),
        "with_roa_and_all_three": frame[BASELINE_COLUMNS["roa"]].notna() & frame.ocf_yield_final.notna()
                                  & frame.ocf_to_sales_ttm.notna() & frame.fcf_yield_final.notna(),
    }
    out = []
    for scope, ymask in [("overall", pd.Series(True, index=frame.index))] + [(str(y), year.eq(y)) for y in sorted(year.unique())]:
        row = {"scope": scope}
        for name, mask in conditions.items():
            row[name] = common_sample(frame[ymask & mask])["vqm_step30_core"]
        out.append(row)
    return pd.DataFrame(out)


BIAS_FEATURES = ("log_market_cap", "pbr", "momentum_252d_skip20", "roe_verified_ratio")


def missing_bias_table(rows, res):
    """Missingness by group and standardized mean differences of key features (rows with vs without the metric).

    A group is flagged when its missing rate exceeds twice the overall rate with n >= 1,000; a feature is flagged
    when |SMD| > 0.2.
    """
    frame = rows.reset_index(drop=True).copy()
    pbr = finite(frame.pbr_with_supplement).combine_first(finite(frame.pbr_verified)) if "pbr_with_supplement" in frame else pd.Series(np.nan, index=frame.index)
    frame["pbr"] = pbr
    frame["log_market_cap"] = np.log(number(frame.market_cap_krw).where(lambda x: x > 0))
    value_momentum = pbr.gt(0) & finite(frame.earnings_yield_ttm).notna() & finite(frame.momentum_252d_skip20).notna()
    core = frame[CORE].apply(finite).notna().all(axis=1)
    month = frame.dt.dt.to_period("M")
    frame["cap_decile"] = frame.groupby(month).market_cap_krw.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False, duplicates="drop") + 1)
    dimensions = {
        "year": frame.dt.dt.year.astype(str),
        "market": frame.market.astype(str),
        "market_cap_decile_within_month": frame.cap_decile.astype("Int64").astype(str),
        "industry": frame.industry_raw.astype(str) if "industry_raw" in frame else pd.Series("na", index=frame.index),
        "financial_sector": frame.finance_class.astype(str),
        "vqm_step30_sample": np.where(core & value_momentum, "in_vqm", "out_vqm"),
        "linked_filing_calendar_quarter": pd.Series("no_link", index=frame.index).mask(frame.period_end.notna(), "Q" + frame.period_end.dt.quarter.astype("Int64").astype(str)),
    }
    out = []
    for metric, column in (("ocf_yield", "ocf_yield_final"), ("ocf_to_sales", "ocf_to_sales_ttm"), ("fcf_yield", "fcf_yield_final")):
        missing = number(res[column]).isna().reset_index(drop=True)
        overall = float(missing.mean())
        out.append(dict(metric=metric, dimension="overall", group="all", n=len(missing), missing_pct=round(100 * overall, 3), flag=False))
        for dimension, labels in dimensions.items():
            grouped = missing.groupby(pd.Series(labels).reset_index(drop=True).astype(str))
            for group, values in grouped:
                if len(values) < 500:
                    continue
                rate = float(values.mean())
                out.append(dict(metric=metric, dimension=dimension, group=group, n=len(values), missing_pct=round(100 * rate, 3),
                                flag=bool(len(values) >= 1000 and rate > 2 * overall)))
        for feature in BIAS_FEATURES:
            x = number(frame[feature]) if feature in frame else pd.Series(np.nan, index=frame.index)
            a, b = x[~missing & x.notna()], x[missing & x.notna()]
            if len(a) < 100 or len(b) < 100:
                continue
            pooled = np.sqrt((a.var() + b.var()) / 2)
            smd = float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan
            out.append(dict(metric=metric, dimension=f"smd_{feature}", group="with_minus_without", n=len(a) + len(b),
                            missing_pct=round(100 * overall, 3), smd=round(smd, 4), mean_with=float(a.mean()), mean_without=float(b.mean()),
                            median_with=float(a.median()), median_without=float(b.median()), flag=bool(abs(smd) > 0.2)))
    return pd.DataFrame(out)


def rule_changes_table(rows, res, audit):
    """Old strict rules, replacement rules and the number of eligible rows each one added."""
    added = (rows.ocf_yield_ttm_review.isna() & res.ocf_yield_final.notna())
    src = res.cashflow_source.fillna("")
    method = res.cashflow_ttm_method.fillna("")
    def n(mask):
        return int((added & mask).sum())
    fcf_added = rows.fcf_yield.isna() & res.fcf_yield_final.notna()
    table = [
        ("Comparative columns", "bulk ZIP 당기 columns only", "bulk 전기 동기 누적 and 전기 annual columns also read", "OCF yield rows added by same-filing/cross-filing comparative TTM", n(method.str.startswith("ttm"))),
        ("Bulk-to-receipt link", "STEP 26 history match required", "ledger (stock_code, reprt_code, period) latest receipt on/before extraction", "OCF yield rows added from recomputed bulk or API facts", n(src.str.startswith("recomputed"))),
        ("Ledger coverage gap", "whole ZIP rejected when ledger ends before extraction", "accepted; only receipts present in the ledger are linked", "bulk rows linked from ZIPs extracted after the ledger's last receipt date", audit.get("bulk_rows_extracted_after_ledger_end", 0)),
        ("Amendments", "family blocked when any amendment exists", "latest number-changing receipt supplies availability date", "bulk rows attributed to an amendment receipt's availability date", audit.get("bulk_rows_linked_to_amendment_receipt", 0)),
        ("Intangible CAPEX", "tangible and intangible both required", "tangible required; absent intangible line in parsed statement = explicit 0", "FCF yield rows added using the zero rule", int((fcf_added & res.capex_intangible_zero_rule.fillna(False).astype(bool)).sum())),
        ("Verified link reuse", "per_linked filing used only for debt ratio", "per_linked verified link used for cash flow when panel link missing", "OCF yield rows added through per_linked_verified", n(res.cashflow_link.fillna("").eq("per_linked_verified"))),
        ("Component capex", "no total acquisition line => CAPEX missing",
         "PP&E and intangible component acquisition lines summed within one source statement when it has no total line",
         "FCF yield rows added with capex_method=component_sum",
         int((fcf_added & res.capex_method.fillna("").eq("component_sum") & res.fcf_source.fillna("").eq("recomputed")).sum())),
        ("Candidate run", "run_29ed1bfa fcf_yield not reflected", "reused when PIT-verified and key-matched", "FCF yield rows added from candidate run", int((fcf_added & res.fcf_source.fillna("").str.startswith("candidate")).sum())),
        ("Staleness", "latest filing only", f"most recent computable period within {MAX_STALENESS_MONTHS} months", "OCF yield rows added with staleness above 6 months", n(res.cashflow_staleness_months.astype(float).gt(6))),
    ]
    return pd.DataFrame(table, columns=["criterion", "old_rule", "new_rule", "rows_affected_measure", "rows_affected"])


# ---------------------------------------------------------------- orchestration
def load_candidates(path, panel):
    if not Path(path).exists():
        return None
    frame = duckdb.sql(f"""select dt, market, code, receipt cand_receipt, scope cand_scope, period_end cand_period_end,
        financial_available_on cand_avail, pit_verified, operating_cash_flow_ttm, capex_ttm, fcf_yield from read_parquet('{Path(path).as_posix()}')
        where fcf_yield is not null or operating_cash_flow_ttm is not null""").df()
    keyed = panel[["dt", "market", "code", "receipt", "scope", "period_end"]].reset_index().merge(frame, on=["dt", "market", "code"], how="left")
    keyed = keyed.drop_duplicates("index").set_index("index")
    ok = (keyed.pit_verified.fillna(False).astype(bool) & keyed.cand_receipt.eq(keyed.receipt) & keyed.cand_scope.eq(keyed.scope)
          & (keyed.cand_avail <= keyed.dt) & keyed.cand_period_end.eq(keyed.period_end))
    keyed.loc[~ok, ["operating_cash_flow_ttm", "capex_ttm", "fcf_yield"]] = np.nan
    return keyed.reindex(panel.index)[["operating_cash_flow_ttm", "capex_ttm", "fcf_yield", "cand_avail"]]


def write_outputs(args, panel_paths, result, rows_eligible_mask):
    for path in panel_paths:
        frame = pd.read_parquet(path)
        part = result[result.panel_file.eq(str(path))].reset_index(drop=True)
        if len(part) != len(frame):
            raise ValueError(f"row count mismatch for {path}")
        output = frame.copy()
        for column in NEW_COLUMNS:
            output[column] = part[column].to_numpy()
        destination = args.output / path.parent.parent.name / path.parent.name / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.to_parquet(destination, index=False, compression="zstd")
        check = pd.read_parquet(destination)
        if not check[list(frame.columns)].equals(frame):
            raise ValueError(f"existing columns changed in {destination}")


def run(args):
    con = duckdb.connect(config={"threads": 8})
    log = lambda text: print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)
    manifest = {"code_commit": git_commit(), "api_calls": 0, "max_staleness_months": MAX_STALENESS_MONTHS,
                "input_sha256": {}, "audit": {}}
    register_ledger(con, args.ledger)
    log("ledger registered")
    manifest["audit"]["ledger_receipts"] = scalar(con, "select count(*) from led")
    staged = []
    cache = args.bulk_cache
    manifest["bulk_cache_reused"] = bool(cache and Path(cache).exists())
    if cache and Path(cache).exists():
        bulk = pd.read_parquet(cache)
    else:
        bulk = read_bulk_archives(args.bulk_dir, log)
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            bulk.to_parquet(cache)
    manifest["audit"].update(stage_bulk(con, bulk))
    if not bulk.empty:
        manifest["audit"]["bulk_rows_extracted_after_ledger_end"] = scalar(
            con, "select count(*) from bulk_raw where sd > (select max(rdt) from led)")
        manifest["audit"]["bulk_rows_linked_to_amendment_receipt"] = scalar(
            con, "select count(*) from bulk_linked b join led l using (rcept_no) where l.amendment")
    staged.append("st_bulk")
    log("bulk linked")
    stage_long(con, parquet_files(LONG_SOURCES))
    staged.append("st_long")
    log("long sources staged")
    stage_api(con, parquet_files(API_SOURCES))
    staged.append("st_api")
    log("api sources staged")
    if args.extra_accounts:
        stage_extra(con, args.extra_accounts)
        staged.append("st_extra")
    build_receipt_facts(con, staged)
    manifest["audit"]["receipt_fact_rows"] = scalar(con, "select count(*) from rf")
    manifest["audit"]["candidate_methods"] = build_ttm_candidates(con).to_dict("records")
    best_steps(con)
    for name in PAIRS:
        build_pairs(con, name)
    log("ttm candidates ready")
    panel_paths = panel_files(args.panel)
    panel = read_panel_keys(panel_paths)
    own = recompute(panel, con)
    manifest["audit"]["scale_and_sanity_rejects"] = {**own.attrs.get("rejects", {}),
                                                     **dict(con.execute("select reason, n from rejects").fetchall())}
    candidate = load_candidates(args.candidates, panel)
    variants = {name: combine(panel, apply_lag(own, lag), candidate) for name, lag in VARIANTS}
    res = variants["primary_lag_le_3m"]
    res["panel_file"] = panel.panel_file.to_numpy()
    log("panel combined")
    eligible = panel.observed_eligible.fillna(False).astype(bool)
    rows = panel[eligible].reset_index(drop=True)
    rows_res = res[eligible].reset_index(drop=True)
    variant_rows = {name: frame[eligible].reset_index(drop=True) for name, frame in variants.items()}
    # VQM common-sample columns come from the original panel files
    extra_cols = ["pbr_with_supplement", "pbr_verified", "earnings_yield_ttm", "momentum_252d_skip20", "roa_operating_ttm_review",
                  "industry_raw", "log_market_cap", *CORE]
    pieces = []
    for path in panel_paths:
        schema = duckdb.sql(f"select * from read_parquet('{path.as_posix()}') limit 0").columns
        cols = [c for c in dict.fromkeys(["dt", "market", "code", "observed_eligible", *extra_cols]) if c in schema]
        pieces.append(duckdb.sql(f"select {', '.join(cols)} from read_parquet('{path.as_posix()}')").df())
    vqm_rows = pd.concat(pieces, ignore_index=True)
    vqm_rows = vqm_rows[vqm_rows.observed_eligible.fillna(False).astype(bool)].reset_index(drop=True)
    for column in vqm_rows.columns.difference(rows.columns):
        rows[column] = vqm_rows[column].to_numpy()
    tables = args.tables
    tables.mkdir(parents=True, exist_ok=True)
    coverage = coverage_table(rows, variant_rows)
    coverage.to_csv(tables / "coverage.csv", index=False)
    cause_table(rows, rows_res, con).to_csv(tables / "remaining_missing_causes.csv", index=False)
    rule_changes_table(rows, rows_res, manifest["audit"]).to_csv(tables / "rule_changes.csv", index=False)
    vqm_table(rows, rows_res).to_csv(tables / "vqm_overlap.csv", index=False)
    missing_bias_table(rows, rows_res).to_csv(tables / "missing_bias.csv", index=False)
    validation_rows(rows, rows_res, con, own.attrs.get("rejects", {})).to_csv(tables / "validation.csv", index=False)
    con.execute(f"""copy (select 'receipt' level, rcept_no receipts, corp_code, scope, item, pmi, months, n_values, amount amount_min,
        amount_max, sources from conflicts_receipt union all select 'fact', receipts, corp_code, scope, item, pmi, months, n_values,
        amount_min, amount_max, '' from conflicts_fact limit 20000) to '{(tables / "conflicts.csv").as_posix()}' (header, delimiter ',')""")
    log("tables written")
    write_outputs(args, panel_paths, res, eligible)
    extra = [Path(p) for p in args.extra_accounts or []]
    for source in (args.ledger, *Path(args.bulk_dir).glob("*.zip"), *map(Path, parquet_files(LONG_SOURCES + API_SOURCES)),
                   *extra, *panel_paths):
        if Path(source).is_file() and Path(source).stat().st_size > 1024:
            manifest["input_sha256"][str(source).replace("\\", "/")] = file_sha256(source)
    manifest["audit"]["panel_rows"] = int(len(panel))
    manifest["audit"]["eligible_rows"] = int(eligible.sum())
    manifest["output_files"] = sorted(str(p.relative_to(args.output)).replace("\\", "/") for p in args.output.rglob("*.parquet"))
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(coverage[coverage.scope.eq("overall")].to_string(index=False))
    manifest["bulk_cache_rows"] = int(len(bulk))
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_INPUT)
    parser.add_argument("--output", type=Path, default=PANEL_OUTPUT)
    parser.add_argument("--tables", type=Path, default=Path("outputs/cashflow_metric_recovery/tables"))
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--bulk-dir", type=Path, default=BULK_DIR)
    parser.add_argument("--bulk-cache", type=Path, default=Path("private/cashflow_metric_recovery/bulk_rows.parquet"))
    parser.add_argument("--candidates", type=Path, default=CANDIDATE_RUN)
    parser.add_argument("--extra-accounts", type=Path, nargs="*", default=None,
                        help="long account parquet files (cashflow_accounts.parquet, cashflow_components.parquet)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
