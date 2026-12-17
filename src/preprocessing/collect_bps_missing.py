"""STEP 18의 ⑤ 법인 연결과 ⑭ BPS를 보완한다.

저장소 루트에서 python collect_bps_missing.py 로 로컬 자료를 먼저 점검한다.
--max-calls N은 두 단계에 합산 적용되는 신규 OpenDART 요청 상한이다.
2014~2023년 STEP 18과 당시 KRX 기본정보, STEP 09 공시 시점 이력이 필요하다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import zipfile
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from src.preprocessing import pit_price_panel as price
from src.preprocessing.pit_history import HISTORY, latest_events
from src.preprocessing.pit_originals import DATA, RAW, STEP09, read_document
from src.preprocessing.stock_master_listing import _name_key
from src.quality.filing_archive import FilingArchives, StopFetch
from src.quality.financial_followup_evidence import krx_issuer_code

YEARS = range(2014, 2024)
EXPECTED = (6548317, 4516185, 4237474, 3430155, 2415364, 152972, 6966)
BUNDLES = Path("data/raw/10_filing_financials/archives")
CACHE = Path("private/18_issuer_bps_recovery")
OUT = Path("data/processed/18_issuer_bps_recovery")
REPORT = Path("outputs/18_issuer_bps_recovery")
TIMING = STEP09 / "filing_timing.parquet"
A_KEYS = DATA / "step09_unlinked_candidates.parquet"
ORIGINALS = DATA / "original_evidence.parquet"
SHARES = ["issued_common", "treasury_common", "outstanding_common"]
Q, D = "quarter_bps_krw", "latest_report_bps_krw"
SPELL = ["market", "code", "isin", "listing_date", "spell_id"]
ISSUER = ["corp_code", "issuer_available_on", "issuer_source", "issuer_receipt"]
VALUES = ["revenue_q", "operating_income_q", "net_income_q", "equity", "quarter_pbr", "quarter_roe"]
EVENTS = [
    "rcept_no", "original_receipt", "receipt_version", "receipt_date", "available_on",
    "period_end", "latest_period_order", "version_verified", "max_input_available_date",
    "ambiguous_version", "scope", "currency", "net_income_definition", "equity_definition",
    *VALUES, "equity_source", *SHARES, Q, "new_document_value",
]
STATES = ["financial_values_verified", "core_financial_complete", "new_document_value",
          "ambiguous_version", "version_verified"]
ANCHOR_FIELDS = [*SPELL, "dt", "security_name", "short_name", "corp_code", "rcept_no",
                 "receipt_date", "historical_name", "origin", "kind", "sha256"]
PIT = """period_end < receipt_date and receipt_date < available_on and available_on <= dt
    and issuer_available_on <= dt and max_input_available_date <= dt
    and version_verified and not ambiguous_version"""
SHARE_GATE = """corp_code is not null and rcept_no is not null and equity > 0
    and currency='KRW' and scope in ('CFS','OFS') and family_classes=1
    and share_class='보통주' and historical_shares > 0 and historical_shares=krx_listed_shares"""
BPS_READY = f"({PIT}) and ({SHARE_GATE})"


def sql_path(path):
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def materialized(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return not stream.read(80).startswith(b"version https://git-lfs.github.com/spec/")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Documents:
    """접수번호별 원문과 파싱 결과를 두 단계에서 공유한다."""

    def __init__(self, args, stack):
        self.args = args
        self.stack = stack
        self.client = FilingArchives(cache=CACHE / "archives")
        self.client.max_calls = args.max_calls
        self.stop = None
        self.book = stack.enter_context(closing(sqlite3.connect(CACHE / "checkpoint.sqlite3")))
        self.book.execute("""create table if not exists documents
            (receipt text primary key, sha text, parser text, result text not null)""")
        # 파서 변경 시 원문을 재사용해 다시 파싱한다.
        self.parser = digest(Path(read_document.__code__.co_filename))
        self.records = {}
        self.opened = {}
        self.index = {}
        roots = [CACHE / "archives", Path("private/10_filing_financials/archives"), RAW, *args.archives]
        for root in roots:
            for path in sorted(root.rglob("*.zip")):
                if path.parent.name == "document" and re.fullmatch(r"[0-9]{14}", path.stem) and materialized(path):
                    self.index.setdefault(path.stem, path)
        manifest = BUNDLES / "file_manifest.csv"
        self.bundles = {}
        if materialized(manifest):
            frame = pd.read_csv(manifest, dtype=str)
            frame = frame[frame.relative_path.str.fullmatch(r"document/[0-9]{14}\.zip", na=False)]
            if frame.relative_path.duplicated().any():
                raise ValueError("Duplicate document entry in STEP 10 archive manifest")
            self.bundles = {Path(r.relative_path).stem: (r.bundle, r.relative_path)
                            for r in frame.itertuples(index=False)}

    def prepare(self, receipts):
        paths = {BUNDLES / self.bundles[rid][0] for rid in receipts
                 if rid not in self.index and rid in self.bundles}
        missing = sorted(str(p) for p in paths if not materialized(p))
        if missing and self.args.fetch_bundles:
            subprocess.run(["git", "lfs", "pull", "--include=" + ",".join(missing), "--exclude="], check=True)

    def local_first(self, rid):
        if rid in self.index:
            path = self.index[rid]
            return self.parse(rid, path, str(path), digest(path))
        if rid in self.bundles:
            name, member = self.bundles[rid]
            path = BUNDLES / name
            if not materialized(path):
                return {"status": "bundle_not_local", "source": str(path)}
            try:
                if name not in self.opened:
                    archive = self.stack.enter_context(zipfile.ZipFile(path))
                    members = {}
                    for entry in archive.namelist():
                        members.setdefault("/".join(entry.split("/")[-2:]), []).append(entry)
                    self.opened[name] = (archive, members)
                archive, members = self.opened[name]
                matches = members.get(member, [])
                if len(matches) != 1:
                    return {"status": "bundle_member_unverified", "source": str(path)}
                raw = archive.read(matches[0])
            except (OSError, ValueError, zipfile.BadZipFile):
                return {"status": "bundle_read_error", "source": str(path)}
            with TemporaryDirectory(dir=CACHE) as temporary:
                local = Path(temporary) / (rid + ".zip")
                local.write_bytes(raw)
                return self.parse(rid, local, f"{path}/{member}", hashlib.sha256(raw).hexdigest())
        return None

    def parse(self, rid, path, source, sha):
        cached = self.book.execute("select result from documents where receipt=? and sha=? and parser=?",
                                   (rid, sha, self.parser)).fetchone()
        if cached:
            return dict(json.loads(cached[0]), source=source)
        try:
            parsed = read_document(path)
            status = "parsed" if parsed else "document_header_unverified"
        except (OSError, ValueError, UnicodeError, SyntaxError, zipfile.BadZipFile):
            parsed, status = None, "document_parse_error"
        result = dict(parsed or {}, status=status, sha256=sha)
        with self.book:
            self.book.execute("insert or replace into documents values (?,?,?,?)",
                              (rid, sha, self.parser, json.dumps(result, ensure_ascii=False)))
        return dict(result, source=source)

    def fetch(self, rid):
        if self.stop:
            return {"status": "request_paused"}
        try:
            path, status = self.client.get(rid)
        except StopFetch as error:
            self.stop = str(error)
            print(f"OpenDART 요청 중단 ({self.stop})", flush=True)
            return {"status": "request_paused"}
        return self.parse(rid, path, str(path), digest(path)) if path else {"status": f"dart_{status}"}

    def collect(self, plan, phase, covered=None, on_result=None):
        unseen = plan.loc[~plan.rcept_no.isin(self.records), "rcept_no"]
        self.prepare(unseen)
        for rid in plan.rcept_no:
            if rid not in self.records:
                record = self.local_first(rid) or {"status": "not_requested"}
                self.records[rid] = dict(record, rcept_no=rid, phase=phase)
        for rid in plan.rcept_no:
            if self.records[rid]["status"] != "not_requested":
                continue
            if covered and covered(rid):
                self.records[rid]["status"] = "earlier_issuer_proof_available"
                continue
            if not self.args.max_calls:
                continue
            result = self.fetch(rid)
            self.records[rid] = dict(result, rcept_no=rid, phase=phase)
            if on_result:
                on_result(rid, result)

    def frame(self):
        columns = ["rcept_no", "phase", "status", "source", "sha256", "doc_corp",
                   "historical_name", "cover_end", *SHARES]
        frame = pd.DataFrame(self.records.values()).reindex(columns=columns)
        for col in columns:
            if col not in SHARES:
                frame[col] = frame[col].astype("string")
        return frame


def register_inputs(con, args):
    files = [price.DAILY / f"{year}.parquet" for year in YEARS]
    required = [*files, HISTORY, price.LINKS, TIMING, A_KEYS, ORIGINALS]
    missing = [str(path) for path in required if not materialized(path)]
    if missing:
        raise FileNotFoundError("실제 STEP 18/09 파일이 필요합니다 (Git LFS 포인터 포함 미확보)\n" + "\n".join(missing))
    con.read_parquet(list(map(str, files))).create_view("baseline")
    if args.krx_basic:
        price.BASIC = args.krx_basic
    price.historical_basic(con)
    con.read_parquet(str(A_KEYS)).create_view("a_keys")
    con.read_parquet(str(TIMING)).create_view("timing")
    con.execute("""create temp table unresolved as
        select d.market,d.code,d.isin,d.listing_date,d.spell_id,d.dt,d.safe_security_id,d.issuer_link_status,
               exists(select 1 from a_keys a where a.code=d.code and a.dt=d.dt) as a_candidate
        from baseline d where d.corp_code is null and (d.price_signal_eligible or
            exists(select 1 from a_keys a where a.code=d.code and a.dt=d.dt))""")
    baseline = con.sql(f"""select count(*), count_if(price_signal_eligible),
        count_if(price_signal_eligible and corp_code is not null),
        count_if(price_signal_eligible and daily_pbr is not null),
        count_if(price_signal_eligible and quarter_roe is not null),
        count_if(price_signal_eligible and {D} is not null),
        (select count(*) from unresolved where a_candidate) from baseline""").fetchall()[0]
    if baseline != EXPECTED:
        raise ValueError(f"STEP 18 baseline differs ({baseline}, expected {EXPECTED})")
    return files


def issuer_targets(con):
    spell_join = " and ".join(f"d.{field}=c.{field}" for field in SPELL)
    return con.sql(f"""with spells as (
        select {','.join(SPELL)}, min(dt) as first_dt, max(dt) as last_dt
        from unresolved where safe_security_id
          and issuer_link_status in ('no_dated_issuer_link','spac_no_dated_link') group by all
    ), candidates as (
        select d.market,d.code,d.isin,d.listing_date,d.spell_id,
            b.security_name,b.short_name,t.corp_code,t.rcept_no,t.receipt_date,t.available_on as dt
        from spells s join timing t on t.stock_code=s.code and t.available_on<=s.last_dt
        join baseline d on d.code=s.code and d.market=s.market and d.isin=s.isin
            and d.listing_date=s.listing_date and d.spell_id=s.spell_id and d.dt=t.available_on
        join basic b on b.code=d.code and b.dt=d.dt and b.market=d.market and b.isin=d.isin
            and b.listing_date=d.listing_date and b.share_class=d.share_class
        where t.receipt_version='original' and not t.receipt_date_disagrees
          and t.receipt_date>=s.listing_date and t.receipt_date<t.available_on
          and year(t.receipt_date) between 2014 and 2023 and d.safe_security_id
          and d.share_class='보통주' and b.security_group='주권'
          and b.security_name is not null and b.short_name is not null
          and not b.flag_join_excluded and not b.flag_duplicate_key
          and regexp_full_match(t.rcept_no,'[0-9]{{14}}')
          and regexp_full_match(t.corp_code,'[0-9]{{8}}')
    ) select c.*, count(*) as issuer_days, count_if(d.a_candidate) as a_days
      from candidates c join unresolved d on {spell_join} and d.dt>=c.dt
      group by all order by c.dt,c.rcept_no""").df()


def anchor_matches(candidates, docs):
    if candidates.empty or docs.empty:
        return pd.DataFrame(columns=ANCHOR_FIELDS)
    proofs = docs.dropna(subset=["doc_corp", "historical_name"]).drop_duplicates()
    if proofs.empty:
        return pd.DataFrame(columns=ANCHOR_FIELDS)
    matches = candidates.merge(proofs, left_on=["rcept_no", "corp_code"], right_on=["rcept_no", "doc_corp"])
    expected = _name_key(matches.historical_name)
    named = (_name_key(matches.security_name).str.removesuffix("보통주").eq(expected)
             | _name_key(matches.short_name).eq(expected))
    return matches.loc[named & expected.ne("") & krx_issuer_code(matches["isin"]).notna(), ANCHOR_FIELDS]


def bps_targets(con, relation):
    return con.sql(f"""select rcept_no, count(*) as bps_days from {relation}
        where price_signal_eligible and {D} is null and {Q} is null and {BPS_READY}
          and (issued_common is null or issued_common=historical_shares)
        group by rcept_no""").df()


def collection_plan(issuer, bps, already_proven):
    issuer = issuer[~issuer.rcept_no.isin(already_proven)]
    key = ["rcept_no", "issuer_days", "a_days"]
    leads = issuer[key].groupby("rcept_no", as_index=False).sum()
    plan = leads.merge(bps, on="rcept_no", how="outer").fillna(0)
    plan["joint"] = plan.issuer_days.gt(0) & plan.bps_days.gt(0)
    plan["a_priority"] = plan.a_days.gt(0)
    return plan.sort_values(["joint", "a_priority", "issuer_days", "bps_days", "rcept_no"],
                            ascending=[False, False, False, False, True])


def price_with_krx(con, source, year):
    con.execute(f"""create or replace temp table reference as select *,
        count(distinct market) over(partition by dt) as markets_present
        from basic where dt>='{year}-01-01' and dt<'{year+1}-01-01'""")
    con.execute(f"""create or replace temp view with_krx as select d.*, b.listed_shares as historical_shares,
        b.security_name,b.short_name,b.markets_present,b.security_group as historical_group
        from {sql_path(source)} d left join reference b
        on b.code=d.code and b.dt=d.dt and b.market=d.market and b.isin=d.isin
           and b.listing_date=d.listing_date and b.share_class=d.share_class
           and not b.flag_join_excluded and not b.flag_duplicate_key""")


def add_issuers(con, history, anchors, files, stage):
    price.register_anchors(con, anchors)
    con.register("financial_events", latest_events(history).rename(columns={"rank_end": "latest_period_order"}))
    con.register("filing_days", history[["corp_code", "available_on"]].drop_duplicates().rename(
        columns={"available_on": "latest_receipt_available_on"}))
    spell = " and ".join(f"d.{field}=l.{field}" for field in SPELL)
    events = ", ".join(
        f"case when j.new_corp is not null then coalesce(e.{c},j.{c}) else j.{c} end as {c}"
        if c in STATES else f"coalesce(j.{c},case when j.new_corp is not null then e.{c} end) as {c}"
        for c in EVENTS
    )
    intermediate = stage / "issuer_pass"
    intermediate.mkdir()
    for year, source in zip(YEARS, files):
        price_with_krx(con, source, year)
        path = intermediate / source.name
        con.execute(f"""copy (
            with matched as (
                select d.*, l.corp_code as candidate_corp,l.origin,l.evidence_on,l.issuer_receipt as evidence_receipt,
                    d.corp_code is null and d.safe_security_id
                    and (d.price_signal_eligible or exists(
                        select 1 from a_keys a where a.code=d.code and a.dt=d.dt))
                    and d.issuer_link_status in ('no_dated_issuer_link','spac_no_dated_link')
                    and d.security_name=l.security_name and d.short_name=l.short_name
                    and l.evidence_on<=d.dt as can_link
                from with_krx d asof left join dated_links l on {spell} and d.dt>=l.dt
            ), j as (
                select * exclude(candidate_corp,can_link),
                    case when can_link then candidate_corp end as new_corp from matched
            ), f as (
                select j.* replace (
                    coalesce(j.corp_code,j.new_corp) as corp_code,
                    case when j.new_corp is not null then j.origin else j.issuer_source end as issuer_source,
                    coalesce(j.issuer_available_on,case when j.new_corp is not null then j.evidence_on end) as issuer_available_on,
                    coalesce(j.issuer_receipt,case when j.new_corp is not null then j.evidence_receipt end) as issuer_receipt,
                    coalesce(j.latest_receipt_available_on,fd.latest_receipt_available_on) as latest_receipt_available_on,
                    {events}
                ) from j asof left join financial_events e on j.new_corp=e.corp_code and j.dt>=e.available_on
                asof left join filing_days fd on j.new_corp=fd.corp_code and j.dt>=fd.latest_receipt_available_on
            ), counted as (
                select *, count(*) over(partition by dt,corp_code) as issuer_rows from f
            )
            select * exclude (security_name,short_name,markets_present,historical_group,
                    origin,evidence_on,evidence_receipt,new_corp,issuer_rows) replace (
                case when new_corp is not null then coalesce(revenue_q,operating_income_q,net_income_q,equity)
                    is not null else financial_values_verified end as financial_values_verified,
                case when new_corp is not null then revenue_q is not null and operating_income_q is not null
                    and net_income_q is not null and equity is not null else core_financial_complete end as core_financial_complete,
                coalesce(daily_pbr,case when new_corp is not null and ({BPS_READY})
                    and market_cap_usable_eod and krx_market_cap_krw>0 and markets_present=2
                    and issuer_rows=1 and historical_group='주권'
                    and krx_price_issuer_key='KRX:'||substr(isin,4,5)
                    and krx_close>0 and abs(krx_close*historical_shares-krx_market_cap_krw)<=0.5
                    then krx_market_cap_krw/equity end) as daily_pbr)
            from counted
        ) to {sql_path(path)} (format parquet, compression zstd)""")
    return sorted(intermediate.glob("*.parquet"))


def baseline_bps_targets(con):
    con.execute("""create temp view baseline_krx as select d.*,b.listed_shares as historical_shares
        from baseline d left join basic b
          on b.code=d.code and b.dt=d.dt and b.market=d.market and b.isin=d.isin
          and b.listing_date=d.listing_date and b.share_class=d.share_class
          and not b.flag_join_excluded and not b.flag_duplicate_key""")
    return bps_targets(con, "baseline_krx")


def share_counts(history, docs, targets):
    source = docs.dropna(subset=["doc_corp", "cover_end", *SHARES]).rename(
        columns={"doc_corp": "corp_code"})
    source["doc_period_end"] = pd.to_datetime(source.cover_end, format="%Y%m%d", errors="coerce")
    source = source[source.doc_period_end.notna()]
    rows = history.loc[history.rcept_no.isin(targets) & history[Q].isna(), [
        "rcept_no", "corp_code", "period_end", "receipt_date", "available_on", "max_input_available_date",
        "version_verified", "original_receipt", "currency", "scope", "equity", *SHARES]]
    candidates = rows.merge(source, left_on=["rcept_no", "corp_code", "period_end"],
                            right_on=["rcept_no", "corp_code", "doc_period_end"], suffixes=("", "_doc"))
    candidates = candidates[
        candidates.version_verified.eq(True) & candidates.original_receipt.notna()
        & candidates.period_end.lt(candidates.receipt_date) & candidates.receipt_date.lt(candidates.available_on)
        & candidates.max_input_available_date.le(candidates.available_on)
        & candidates.currency.eq("KRW") & candidates.scope.isin(["CFS", "OFS"]) & candidates.equity.gt(0)
    ].copy()
    issued, treasury, outstanding = [pd.to_numeric(candidates[c + "_doc"], errors="coerce") for c in SHARES]
    valid = (issued.ge(0) & treasury.ge(0) & outstanding.gt(0)
             & issued.sub(treasury).eq(outstanding)
             & issued.mod(1).eq(0) & treasury.mod(1).eq(0) & outstanding.mod(1).eq(0))
    for col in SHARES:
        valid &= candidates[col].isna() | candidates[col].eq(candidates[col + "_doc"])
    accepted = candidates.loc[valid, ["rcept_no", "sha256", "source", *[c + "_doc" for c in SHARES]]]
    unique = accepted.drop_duplicates(["rcept_no", *[c + "_doc" for c in SHARES]])
    conflicted = unique.loc[unique.rcept_no.duplicated(keep=False), "rcept_no"]
    result = unique.loc[~unique.rcept_no.isin(conflicted)].rename(
        columns={c + "_doc": c for c in SHARES}).copy()
    for col in SHARES:
        result[col] = result[col].astype("Int64")
    return result


def enrich_history(history, accepted):
    repaired = history.copy().set_index("rcept_no")
    shares = accepted.set_index("rcept_no")[SHARES]
    for col in SHARES:
        repaired.loc[shares.index, col] = shares[col].astype(repaired[col].dtype)
    repaired.loc[shares.index, Q] = repaired.loc[shares.index, "equity"].div(shares.outstanding_common)
    result = repaired.reset_index()[history.columns]
    immutable = [c for c in history if c not in [*SHARES, Q]]
    pd.testing.assert_frame_equal(history[immutable], result[immutable])
    for col in [*SHARES, Q]:
        old = history[col].notna()
        if not history.loc[old, col].eq(result.loc[old, col]).all():
            raise ValueError(f"기존 이력 값 변경 ({col})")
    return result


def apply_bps(con, source, destination):
    share_conflict = " or ".join(f"(d.{c} is not null and d.{c}<>h.{c})" for c in SHARES)
    join = f"""d.rcept_no=h.rcept_no and d.corp_code=h.corp_code and d.period_end=h.period_end
        and d.available_on=h.available_on and d.equity=h.equity and d.scope=h.scope
        and not ({share_conflict}) and d.version_verified and not d.ambiguous_version
        and d.receipt_date<d.available_on and d.available_on<=d.dt and d.issuer_available_on<=d.dt"""
    replace = ", ".join(f"coalesce(d.{c},h.{c}) as {c}" for c in [*SHARES, Q])
    con.execute(f"""copy (
        with d as (select *,coalesce(({BPS_READY}),false) as bps_ready from {sql_path(source)})
        select d.* exclude (historical_shares,bps_ready) replace (
            {replace},
            coalesce(d.{D},case when d.bps_ready and h.issued_common=d.historical_shares
                then h.{Q} end) as {D}
        ) from d left join bps_history h on {join} and d.price_signal_eligible order by d.code,d.dt
    ) to {sql_path(destination)} (format parquet, compression zstd, row_group_size 65536)""")


def validate_year(con, source, destination, work_file, year):
    cols = con.read_parquet(str(source)).columns
    state = [*STATES, "issuer_source"]
    editable = {*ISSUER, *EVENTS, *STATES, "latest_receipt_available_on", "daily_pbr", D}
    differences = []
    for col in cols:
        check = f'a."{col}" is distinct from b."{col}"'
        if col in state:
            check += " and a.corp_code is not null"
        elif col in editable:
            check += f' and a."{col}" is not null'
        differences.append(f"({check})")
    differences = " or ".join(differences)
    rows, keys, future, formula, financial = con.sql(f"""select count(*),count(distinct(code,dt)),
        count_if((b.corp_code is not null and (b.issuer_available_on is null or b.issuer_available_on>b.dt))
            or b.available_on>b.dt or b.max_input_available_date>b.dt or b.latest_receipt_available_on>b.dt),
        count_if(b.{D} is not null and a.{D} is null and not coalesce(
            b.issued_common-b.treasury_common=b.outstanding_common and b.outstanding_common>0
            and b.issued_common=b.krx_listed_shares and b.issued_common=a.historical_shares
            and b.period_end<b.receipt_date and b.receipt_date<b.available_on
            and b.version_verified and not b.ambiguous_version and b.available_on<=b.dt
            and b.issuer_available_on<=b.dt and b.max_input_available_date<=b.dt
            and b.family_classes=1 and b.share_class='보통주' and b.equity>0
            and b.currency='KRW' and b.scope in ('CFS','OFS')
            and abs(b.{D}*b.outstanding_common-b.equity)<=greatest(0.5,abs(b.equity)*1e-12),false)),
        count_if(b.corp_code is not null and exists (
            select 1 from unresolved u where u.code=b.code and u.dt=b.dt
        ) and coalesce(b.revenue_q,b.operating_income_q,b.net_income_q,b.equity,
                      b.quarter_pbr,b.quarter_roe) is not null and not coalesce(
             b.rcept_no is not null and b.version_verified and not b.ambiguous_version
             and b.period_end=b.latest_period_order and b.period_end<b.receipt_date
             and b.receipt_date<b.available_on and b.available_on<=b.dt,false))
        from {sql_path(destination)} b join {sql_path(work_file)} a using(code,dt)""").fetchall()[0]
    old_changes = con.sql(f"""select count(*) from {sql_path(source)} a full join {sql_path(destination)} b
        using(code,dt) where a.code is null or b.code is null or {differences}""").fetchall()[0][0]
    dest_rows = con.read_parquet(str(destination)).count("*").fetchall()[0][0]
    if rows != dest_rows or keys != rows or any((future, formula, financial, old_changes)):
        raise ValueError(f"{year} 검증 실패 (rows={rows}/{dest_rows}, keys={keys}, PIT={future}, BPS={formula}, financial={financial}, old={old_changes})")
    return dict(year=year, rows=rows, duplicate_keys=rows-keys, future_information=future,
                new_bps_formula_violations=formula, new_financial_version_violations=financial,
                approved_value_changes=old_changes)


def coverage(con):
    metrics = {"issuer": "corp_code is not null", "daily_pbr": "daily_pbr is not null",
               "quarter_roe": "quarter_roe is not null", "bps": f"{D} is not null"}
    stats = ", ".join(f"count_if({expr}) as {name}" for name, expr in metrics.items())
    frames = []
    for phase, table in [("before", "baseline"), ("after", "repaired")]:
        frame = con.sql(f"""with eligible as (
            select *,year(dt) as year,
                case when not market_cap_usable_eod or not coalesce(krx_market_cap_krw>0,false) then 'unknown'
                    when krx_market_cap_krw<1e11 then '<100bn' when krx_market_cap_krw<1e12 then '100bn-1tn'
                    when krx_market_cap_krw<1e13 then '1tn-10tn' else '>=10tn' end as size_band
            from {table} where price_signal_eligible
        ) select year,market,taxonomy_version,industry_raw,size_band,
            case when grouping(size_band)=0 then 'size' when grouping(industry_raw)=0 then 'industry'
                when grouping(market)=0 then 'market' when grouping(year)=0 then 'year' else 'all' end as dimension,
            count(*) as eligible, {stats} from eligible
        group by grouping sets((),(year),(year,market),(year,market,taxonomy_version,industry_raw),(year,size_band))""").df()
        frame["phase"] = phase
        for metric in metrics:
            frame[metric + "_missing_rate"] = 1 - frame[metric] / frame.eligible
            totals = frame.groupby(["year", "dimension"], dropna=False)[metric].transform("sum")
            frame[metric + "_sample_share"] = frame[metric].div(totals.where(totals.gt(0)))
        frame["eligible_sample_share"] = frame.eligible.div(
            frame.groupby(["year", "dimension"], dropna=False).eligible.transform("sum"))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def missing_reasons(con):
    return con.sql(f"""with evidence as (
        select rcept_no,status,doc_corp,cover_end from collection_evidence
    ), categorized as (
        select year(d.dt) as year,case
           when d.corp_code is null and exists(select 1 from issuer_leads l
                where l.code=d.code and l.market=d.market and l.isin=d.isin
                and l.listing_date=d.listing_date and l.spell_id=d.spell_id and l.dt<=d.dt)
                then 'dated_dart_lead_unconfirmed'
           when d.corp_code is null and exists(select 1 from timing t where t.stock_code=d.code
                and t.receipt_date>=d.listing_date and t.available_on<=d.dt)
                then 'dart_index_lead_without_safe_historical_match'
           when d.corp_code is null then 'no_dated_dart_lead_for_security_day'
           when d.rcept_no is null or not coalesce(d.version_verified,false)
                or coalesce(d.ambiguous_version,true) then 'receipt_version_unverified'
           when not coalesce(d.equity>0,false) then 'positive_equity_missing'
           when not coalesce(d.family_classes=1 and d.share_class='보통주',false) then 'security_class_unverified'
           when d.{Q} is not null then 'daily_share_agreement_missing'
           when e.status in ('request_paused','bundle_not_local','not_requested') then e.status
           when e.status='parsed' and (e.doc_corp is distinct from d.corp_code
                or e.cover_end is distinct from strftime(d.period_end,'%Y%m%d')) then 'receipt_corp_or_period_mismatch'
           when e.status='parsed' then 'share_table_missing_or_conflicting'
           when e.status is not null then e.status
           else 'remaining_pit_or_krx_share_requirements' end as reason
        from repaired d left join evidence e using(rcept_no)
        where d.price_signal_eligible and d.{D} is null
    ) select year,reason,count(*) as observations from categorized group by all order by year,reason""").df()


def run(args, con, stack):
    files = register_inputs(con, args)
    history = pd.read_parquet(HISTORY)
    if history.rcept_no.isna().any() or history.rcept_no.duplicated().any():
        raise ValueError("STEP 18 접수 이력 키가 유일하지 않습니다.")
    old_docs = pd.read_parquet(ORIGINALS)
    old_docs["source"] = str(ORIGINALS)
    old_anchors = pd.read_parquet(price.LINKS)
    leads = issuer_targets(con)
    con.register("issuer_leads", leads)
    local_anchors = anchor_matches(leads, old_docs)
    local_shares = old_docs[old_docs.kind.eq("document")]
    first = baseline_bps_targets(con)
    local_first = share_counts(history, local_shares, first.rcept_no)
    plan = collection_plan(leads, first[~first.rcept_no.isin(local_first.rcept_no)], local_anchors.rcept_no)
    documents = Documents(args, stack)
    print(f"공통 수집 후보 {len(plan):,}접수 (법인 근거 후보 {leads.rcept_no.nunique():,}접수)", flush=True)
    prior = {}
    names = {}
    proof_fields = [*SPELL, "security_name", "short_name", "corp_code"]
    for frame in (leads, old_anchors):
        dated_names = frame.dropna(subset=["security_name", "short_name", "dt"])
        for row in dated_names[[*SPELL, "security_name", "short_name", "dt"]].itertuples(index=False, name=None):
            spell, name_and_day = row[:len(SPELL)], row[len(SPELL):]
            names.setdefault(spell, set()).add(name_and_day)
    lead_groups = dict(tuple(leads.groupby("rcept_no")))
    def remember(proofs):
        for row in proofs[proof_fields + ["dt"]].itertuples(index=False, name=None):
            key, day = row[:-1], row[-1]
            prior[key] = min(day, prior.get(key, day))

    # Read every relevant local source before using the request budget.
    documents.prepare(plan.rcept_no)
    for rid in plan.rcept_no:
        record = documents.local_first(rid) or {"status": "not_requested"}
        documents.records[rid] = dict(record, rcept_no=rid, phase="initial")
    remember(old_anchors)
    remember(local_anchors)
    remember(anchor_matches(leads, documents.frame().assign(origin="local", kind="document")))
    needs_bps = set(first.rcept_no) - set(local_first.rcept_no)
    def covered(rid):
        group = lead_groups.get(rid)
        if rid in needs_bps or group is None:
            return False
        for row in group[proof_fields + ["dt"]].itertuples(index=False, name=None):
            key, day = row[:-1], row[-1]
            if key not in prior or prior[key] > day:
                return False
            spell, expected_names = key[:len(SPELL)], key[len(SPELL):-1]
            if any(prior[key] < other_day <= day and (security_name, short_name) != expected_names
                   for security_name, short_name, other_day in names[spell]):
                return False
        return True

    def remember_receipt(rid, result):
        if rid in lead_groups and result.get("status") == "parsed":
            proof = pd.DataFrame([dict(result, rcept_no=rid, origin="collected", kind="document")])
            remember(anchor_matches(lead_groups[rid], proof))

    documents.collect(plan, "initial", covered, remember_receipt)

    fetched = documents.frame().assign(kind="document")
    fetched["origin"] = fetched.source.str.startswith(str(CACHE), na=False).map(
        {True: "collected", False: "local"})
    additions = [proofs for proofs in [local_anchors, anchor_matches(leads, fetched)] if not proofs.empty]
    anchors = pd.concat(additions + ([old_anchors] if not old_anchors.empty else []),
                        ignore_index=True).drop_duplicates() if additions else old_anchors

    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as out_temp, TemporaryDirectory(dir=REPORT) as report_temp:
        out_tmp, report_tmp = Path(out_temp), Path(report_temp)
        data_out, tables = out_tmp / "data", report_tmp / "tables"
        data_out.mkdir()
        tables.mkdir()
        final_daily = data_out / price.DAILY.name
        final_daily.mkdir()
        issuer_files = add_issuers(con, history, anchors, files, out_tmp)
        con.read_parquet(list(map(str, issuer_files))).create_view("issuer_pass")
        refreshed = bps_targets(con, "issuer_pass")
        local_refreshed = share_counts(history, local_shares, refreshed.rcept_no)
        extra = refreshed[~refreshed.rcept_no.isin(local_refreshed.rcept_no) &
                          ~refreshed.rcept_no.isin([
                              rid for rid, record in documents.records.items()
                              if record["status"] != "earlier_issuer_proof_available"])]
        extra = extra.sort_values(["bps_days", "rcept_no"], ascending=[False, True])
        print(f"법인 연결 반영 후 BPS 후보 {len(refreshed):,}접수, 추가 확인 {len(extra):,}접수", flush=True)
        for rid in extra.rcept_no:
            documents.records.pop(rid, None)
        documents.collect(extra, "after_issuer")
        evidence = documents.frame()
        share_sources = [source.dropna(subset=SHARES) for source in (local_shares, evidence)]
        relevant_sources = [source for source in share_sources if not source.empty]
        share_docs = pd.concat(relevant_sources, ignore_index=True) if relevant_sources else share_sources[0]
        accepted = share_counts(history, share_docs, refreshed.rcept_no)
        enriched = enrich_history(history, accepted)
        con.register("bps_history", enriched.loc[enriched[Q].notna(), [
            "rcept_no", "corp_code", "period_end", "available_on", "equity", "scope", *SHARES, Q]])
        checks = []
        for year, original, intermediate in zip(YEARS, files, issuer_files):
            result = final_daily / original.name
            apply_bps(con, intermediate, result)
            checks.append(validate_year(con, original, result, intermediate, year))
        enriched.to_parquet(data_out / HISTORY.name, index=False)
        anchors.to_parquet(data_out / price.LINKS.name, index=False)
        accepted.to_parquet(data_out / "bps_evidence.parquet", index=False)
        con.read_parquet(str(final_daily / "*.parquet")).create_view("repaired")
        con.register("collection_evidence", evidence)
        initial = plan[~plan.rcept_no.isin(extra.rcept_no)]
        revisited = extra.merge(plan[["rcept_no", "issuer_days", "a_days", "joint", "a_priority"]],
                                on="rcept_no", how="left")
        all_plan = pd.concat([initial.assign(phase="initial"), revisited.assign(phase="after_issuer")],
                             ignore_index=True)
        all_plan.merge(evidence, on=["rcept_no", "phase"], how="left", validate="1:1").to_parquet(
            data_out / "collection_evidence.parquet", index=False)
        compare = coverage(con)
        compare.to_csv(tables / "coverage.csv", index=False, encoding="utf-8-sig")
        missing_reasons(con).to_csv(tables / "residual_reasons.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(checks).to_csv(tables / "quality_checks.csv", index=False)
        a_before, a_after = [con.sql(f"""select count(*) from a_keys a join {table} d using(code,dt)
            where d.corp_code is null""").fetchall()[0][0] for table in ("baseline", "repaired")]
        summary = {
            "years": list(YEARS), "a_candidates_unlinked_before": a_before,
            "a_candidates_unlinked_after": a_after, "requested": documents.client.calls,
            "open_dart_stop_reason": documents.stop, "initial_receipts": len(plan),
            "additional_bps_receipts": len(extra), "accepted_bps_receipts": len(accepted),
            "code_sha256": digest(Path(__file__)), "history_sha256": digest(HISTORY),
            "price_sha256": {path.name: digest(path) for path in files},
            "step09_timing_sha256": digest(TIMING),
            "step09_a_keys_sha256": digest(A_KEYS),
            "step18_anchor_sha256": digest(price.LINKS),
            "step18_original_evidence_sha256": digest(ORIGINALS),
        }
        overall = compare[compare.dimension.eq("all")].set_index("phase")
        for metric in ("issuer", "daily_pbr", "quarter_roe", "bps"):
            before, after = map(int, overall.loc[["before", "after"], metric])
            if after < before:
                raise ValueError(f"확보 건수 감소 ({metric} {before} → {after})")
            summary[metric] = {"before": before, "after": after}
        if a_after > a_before:
            raise ValueError("STEP 09 A 후보 법인 미연결 증가")
        recent = compare.loc[compare.dimension.eq("year") & compare.year.between(2018, 2023)]
        summary["bps_2018_2023"] = {phase: int(recent.loc[recent.phase.eq(phase), "bps"].sum())
                                   for phase in ("before", "after")}
        (report_tmp / "README.md").write_text(
            "# STEP 18 ⑤ 법인 연결·⑭ BPS 보완\n\n"
            "저장소 루트에서 `python collect_bps_missing.py`로 기존 원문과 캐시를 확인한다. "
            "`--max-calls N`은 신규 OpenDART 호출을 허용한다. "
            "중단 후 같은 명령으로 실행하면 원문 캐시와 파싱 결과를 재사용한다.\n\n"
            "법인 연결은 당시 DART 회사명과 KRX 증권 구간을 대조한다. "
            "BPS는 검증된 동일 접수·결산일의 자기자본을 유통주식 수로 나눈다. "
            "일별 BPS의 공시 발행량은 해당 거래일 KRX 상장량과 일치해야 한다. "
            "보완본의 가격 신호 적격 분모와 기존 승인 값은 입력과 대조했다. "
            "자료 미확보와 대조 실패는 잔여 사유 표에 기록한다. "
            "회복 기준가에 사용할 때는 신호일의 검증 BPS와 목표 PBR의 주식 수 기준이 일치해야 한다.\n\n"
            "```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n", encoding="utf-8")
        run_name = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
        final, reports = OUT / run_name, REPORT / run_name
        data_out.rename(final)
        try:
            report_tmp.rename(reports)
        except OSError:
            final.rename(data_out)
            raise
    print(f"완료 {final} / {reports}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-calls", type=int, default=0, help="두 단계의 합산 OpenDART 신규 요청 상한")
    parser.add_argument("--archives", type=Path, action="append", default=[], help="추가 로컬 원문 디렉터리")
    parser.add_argument("--krx-basic", type=Path, help="연·월별 과거 KRX 증권 기본정보 디렉터리")
    parser.add_argument("--fetch-bundles", action="store_true", help="필요한 기존 STEP 10 Git LFS ZIP만 내려받기")
    args = parser.parse_args()
    if args.max_calls < 0:
        parser.error("--max-calls must be nonnegative")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        con = stack.enter_context(closing(duckdb.connect(config={
            "threads": 2, "memory_limit": "1800MB", "temp_directory": str(CACHE / "duckdb_tmp"),
        })))
        run(args, con, stack)


if __name__ == "__main__":
    main()
