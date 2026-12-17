"""Join KRX security-days to dated issuer evidence and the latest known reporting period."""
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from src.preprocessing.pit_history import CORE, HISTORY, latest_events
from src.preprocessing.pit_originals import DATA, PRICE, PROCESSED, STEP09
from src.preprocessing.stock_master_listing import _name_key
from src.quality.financial_followup_evidence import krx_issuer_code

BASIC = PROCESSED / "05_data_collection/run_20261206_012336/historical_securities"
DAILY = DATA / "price_financial.parquet"
LINKS = DATA / "issuer_evidence.parquet"
ID = STEP09 / "research_input.parquet"


def historical_basic(con):
    # Inspect only the development partition filenames.
    paths = [str(BASIC / f"{market}_{year}_{month:02}.parquet")
             for market in ("kospi","kosdaq") for year in range(2014,2024) for month in range(1,13)]
    con.read_parquet(paths).create_view("basic_source")
    con.execute("""create view basic as select stock_code as code,date as dt,market,isin,
                   try_strptime(listing_date,'%Y%m%d') as listing_date,share_class,security_group,
                   security_name,short_name,try_cast(listed_shares_raw as bigint) as listed_shares,
                   flag_join_excluded,flag_duplicate_key
                   from basic_source""")
    if con.sql("""select count(*)-count(distinct (dt,market,code)) from basic
                  where not flag_join_excluded and not flag_duplicate_key""").fetchall()[0][0]:
        raise ValueError("Duplicate KRX basic key")


def issuer_evidence(con):
    docs = pd.read_parquet(DATA / "original_evidence.parquet")
    timing = pd.read_parquet(STEP09 / "filing_timing.parquet",
                             columns=["rcept_no","stock_code","corp_code","available_on","receipt_date","receipt_date_disagrees"])
    candidates = docs.merge(timing, left_on=["rcept_no","doc_corp"], right_on=["rcept_no","corp_code"],
                            validate="m:1")
    candidates = candidates[~candidates.receipt_date_disagrees & candidates.available_on.dt.year.between(2014,2023)]
    con.register("evidence_source", candidates)
    matches = con.sql(f"""select b.*,p.spell_id,s.corp_code,s.rcept_no,s.kind,s.origin,s.sha256,
                     s.historical_name,s.receipt_date from evidence_source s join basic b
                     on b.code=s.stock_code and b.dt=s.available_on join '{PRICE.as_posix()}' p
                     using (dt,code,market,isin,listing_date,share_class)
                     where p.safe_security_id and b.share_class='보통주' and b.security_group='주권'
                       and b.listing_date<=s.receipt_date and not b.flag_join_excluded
                       and not b.flag_duplicate_key""").df()
    expected = _name_key(matches.historical_name)
    matched = (_name_key(matches.security_name).str.removesuffix("보통주").eq(expected)
               | _name_key(matches.short_name).eq(expected))
    matches = matches.loc[matched & krx_issuer_code(matches["isin"]).notna()].copy()
    fields = ["market","code","isin","listing_date","spell_id","dt","security_name","short_name","corp_code",
              "rcept_no","receipt_date","historical_name","origin","kind","sha256"]
    return matches[fields].sort_values(["market","code","dt","origin","rcept_no","kind"])


def register_anchors(con, anchors):
    con.register("anchors", anchors)
    con.execute("""create temp table dated_links as
        with days as (
         select market,code,isin,listing_date,spell_id,dt, min(corp_code) as first_id,max(corp_code) as last_id,
                first(security_name order by origin desc,rcept_no,kind) as security_name,
                first(short_name order by origin desc,rcept_no,kind) as short_name,
                first(rcept_no order by origin desc,rcept_no,kind) as issuer_receipt,
                first(origin order by origin desc,rcept_no,kind) as origin
         from anchors group by all
        ) select * exclude(issuer_receipt, origin),
          coalesce(first_value(case when origin='local' then issuer_receipt end ignore nulls) over proof,
                   first_value(issuer_receipt) over proof) as issuer_receipt,
          case when count_if(origin='local') over proof>0 then 'local' else 'collected' end as origin,
          coalesce(min(case when origin='local' then dt end) over proof,min(dt) over proof) as evidence_on,
          case when min(first_id) over w=max(last_id) over w then first_id end as corp_code
          from days window w as (partition by market,code,isin,listing_date,spell_id order by dt),
                           proof as (partition by market,code,isin,listing_date,spell_id,security_name,short_name
                                     order by dt rows between unbounded preceding and current row)""")


def build_year(con, year, path):
    lower, upper = f"{year}-01-01", f"{year+1}-01-01"
    price = PRICE.as_posix()
    con.execute(f"""create or replace temp table market_reference as
        select *,count(*) over(partition by dt,substr(isin,4,5)) as family_classes,
         count(distinct market) over(partition by dt) as markets_present
        from basic where dt>='{lower}' and dt<'{upper}'""")
    con.execute(f"""create or replace temp table security_days as
        with p as (select * from '{price}' where dt>='{lower}' and dt<'{upper}'),
        i as (select code,dt,market,isin,listing_date,spell_id,share_class,dart_corp_code,
              issuer_evidence_available_on,krx_close from '{ID.as_posix()}' where dt>='{lower}' and dt<'{upper}'),
        source as (
        select p.*,i.dart_corp_code,i.issuer_evidence_available_on,
          i.krx_close,b.security_name,b.short_name,b.family_classes,b.markets_present,b.listed_shares as basic_shares,
          p.safe_security_id and i.isin=p.isin and i.listing_date=p.listing_date and i.spell_id=p.spell_id
             and i.share_class is not distinct from p.share_class as matched_identity
          from p join i using(code,dt,market)
          left join market_reference b on p.code=b.code and p.market=b.market and p.dt=b.dt
             and p.isin=b.isin and p.listing_date=b.listing_date and p.share_class=b.share_class
             and not b.flag_join_excluded and not b.flag_duplicate_key
        ), linked as (
        select s.*, case when issuer_link_confirmed_asof and matched_identity and
           regexp_full_match(dart_corp_code,'[0-9]{{8}}') and issuer_evidence_available_on<=s.dt
           then dart_corp_code end as approved,
           case when matched_identity and s.security_name=l.security_name and s.short_name=l.short_name
                and s.issuer_link_status in ('no_dated_issuer_link','spac_no_dated_link')
                then l.corp_code end as restored,l.issuer_receipt,l.origin,l.evidence_on as restore_date
        from source s asof left join dated_links l
          on s.market=l.market and s.code=l.code and s.isin=l.isin and s.listing_date=l.listing_date
            and s.spell_id=l.spell_id and s.dt>=l.dt
        ) select * exclude(dart_corp_code,issuer_evidence_available_on,matched_identity,approved,restored,
                 security_name,short_name,origin,restore_date,issuer_receipt),
            coalesce(approved,restored) as corp_code,
            case when approved is not null then 'step09_approved' when restored is not null then origin
                 else 'unresolved' end as issuer_source,
            case when approved is not null then issuer_evidence_available_on
                 when restored is not null then restore_date end as issuer_available_on,
            case when approved is null and restored is not null then issuer_receipt end as issuer_receipt
        from linked""")
    if con.sql("""select count(*) from security_days where issuer_link_confirmed_asof
                    and issuer_source<>'step09_approved'""").fetchall()[0][0]:
        raise ValueError("Could not reproduce approved issuer")
    # The additional exchange-only securities include preferred classes absent from the main price panel.
    # Use positive, validated single-class listed capitalization only. Never divide just the common
    # class cap of a multi-class issuer by the issuer's entire equity.
    con.execute(f"""copy (
       with joined as (
        select s.*,e.rcept_no,e.original_receipt,e.receipt_version,e.receipt_date,e.available_on,
         e.period_end,e.rank_end as latest_period_order,e.version_verified,e.max_input_available_date,
         e.ambiguous_version,e.scope,e.currency,e.net_income_definition,e.equity_definition,
         e.revenue_q,e.operating_income_q,e.net_income_q,e.equity,e.equity_source,e.quarter_pbr,e.quarter_roe,
         e.issued_common,e.treasury_common,e.outstanding_common,e.quarter_bps_krw,e.new_document_value,
         f.latest_receipt_available_on,
         count(*) over(partition by s.dt,s.corp_code) as issuer_rows
         from security_days s asof left join financial_events e on s.corp_code=e.corp_code and s.dt>=e.available_on
         asof left join filing_days f on s.corp_code=f.corp_code and s.dt>=f.latest_receipt_available_on
       ) select * exclude (basic_shares,markets_present,issuer_rows),
         coalesce(revenue_q,operating_income_q,net_income_q,equity) is not null as financial_values_verified,
         revenue_q is not null and operating_income_q is not null and net_income_q is not null
           and equity is not null as core_financial_complete,
         case when equity>0 and currency='KRW' and market_cap_usable_eod and krx_market_cap_krw>0
           and markets_present=2 and family_classes=1 and issuer_rows=1 and security_group='주권'
           and share_class='보통주' and krx_price_issuer_key='KRX:'||substr(isin,4,5)
           and basic_shares=krx_listed_shares and basic_shares>0 and krx_close>0
           and abs(krx_close*basic_shares-krx_market_cap_krw)<=0.5 then krx_market_cap_krw/equity end as daily_pbr,
         case when share_class='보통주' and family_classes=1 and basic_shares=issued_common
           and basic_shares=krx_listed_shares then quarter_bps_krw end as latest_report_bps_krw
       from joined order by code,dt
     ) to '{path.as_posix()}' (format parquet,compression zstd,row_group_size 65536)""")
    result = con.sql(f"""select count(*),count(distinct(code,dt)),count_if(corp_code is not null),
                 count(daily_pbr),count(latest_report_bps_krw) from '{path.as_posix()}'""").fetchall()[0]
    source_rows = con.sql(f"select count(*) from '{price}' where dt>='{lower}' and dt<'{upper}'").fetchall()[0][0]
    if result[:2] != (source_rows,source_rows):
        raise ValueError(f"Price key/row loss in {year}: {result}")
    print(year, result, flush=True)


def main():
    if DAILY.exists() or LINKS.exists():
        raise FileExistsError("Choose a fresh build destination")
    history = pd.read_parquet(HISTORY)
    events = latest_events(history)
    con = duckdb.connect(config={"threads": 3, "memory_limit":"2100MB"})
    con.register("financial_events", events)
    con.register("filing_days", history[["corp_code", "available_on"]].drop_duplicates().rename(
        columns={"available_on": "latest_receipt_available_on"}))
    historical_basic(con)
    anchors = issuer_evidence(con)
    register_anchors(con, anchors)
    with TemporaryDirectory(dir=DATA) as tmp:
        directory = Path(tmp) / DAILY.name
        directory.mkdir()
        for year in range(2014,2024):
            build_year(con, year, directory / f"{year}.parquet")
        if DAILY.exists() or LINKS.exists():
            raise FileExistsError("Concurrent build")
        evidence = Path(tmp) / LINKS.name
        anchors.to_parquet(evidence, index=False)
        directory.rename(DAILY)
        evidence.rename(LINKS)


if __name__ == "__main__":
    main()
