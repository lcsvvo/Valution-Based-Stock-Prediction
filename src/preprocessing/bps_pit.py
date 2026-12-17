"""Reuse FnGuide and the STEP 18/PR #52 evidence without network requests."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.backtest_support.financials import quarter_end
from src.preprocessing.bps_stock_cache import reuse_stock_cache
from src.preprocessing.collect_bps_missing import sql_path
from src.preprocessing.pit_price_panel import BASIC

STAGE = "18_bps_pit"
RAW = Path("data/raw")
BASE = Path("data/processed/18_price_financial_pit")
PR52 = Path("data/processed/18_full_recovery/run_20261209_021008_344603")
PR52_REV = "3ff906ed24059068f0f1f71069f7f637b23aa5be"
FINAL = Path("data/processed/filing_and_valuation/16_final_financial_panel/integrated/issuer_quarter_final_panel.parquet")
FUND = {
    "종목코드": "code", "시장": "market", "회계연도": "fiscal_year", "회계분기": "fiscal_quarter",
    "결산월": "closing_month", "BPS(원)": "fnguide_bps", "ROE(당기순이익)(%)": "fnguide_roe_pct",
}
KEY = ["code", "fiscal_year", "fiscal_quarter"]
SHARES = ["issued_common", "treasury_common", "outstanding_common"]
VERSION = ["rcept_no", "corp_code", "period_end"]
VALID_EQUITY = """scope='CFS' and equity_definition='parent_attributable_equity'
    or scope='OFS' and equity_definition='separate_total_equity'"""


def pr52_parquet(name, folder):
    path = folder / f"{name}.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    from io import BytesIO

    blob = subprocess.check_output(["git", "show", f"{PR52_REV}:{PR52.as_posix()}/{name}.parquet"])
    return pd.read_parquet(BytesIO(blob))


def source_panels(inputs):
    history = pr52_parquet("issuer_quarter_versions", inputs)
    evidence = pr52_parquet("bps_evidence", inputs)
    if history.rcept_no.duplicated().any() or evidence.rcept_no.duplicated().any():
        raise ValueError("Duplicate PR #52 filing receipts")
    history["period_end"] = pd.to_datetime(history.period_end)
    history = history.rename(columns={"stock_code": "code"}).merge(
        evidence[["rcept_no", "source", *SHARES]].rename(
            columns={"source": "share_source", **{field: f"{field}_evidence" for field in SHARES}}
        ), on="rcept_no", how="left", validate="one_to_one",
    )
    conflict = pd.Series(False, index=history.index)
    for field in SHARES:
        observed = history.pop(f"{field}_evidence")
        conflict |= history[field].notna() & observed.notna() & history[field].ne(observed).fillna(False)
        history[field] = history[field].combine_first(observed)
    if conflict.any():
        raise ValueError("PR #52 share evidence differs from receipt history")
    history["share_source"] = history.share_source.fillna("verified_step18_history").where(
        history.issued_common.notna()
    )
    return history


def recalculate(history):
    history["recalculated_bps"] = history.equity.div(history.outstanding_common.where(
        history.outstanding_common.gt(0) & history.treasury_common.ge(0)
        & history.issued_common.sub(history.treasury_common).eq(history.outstanding_common)
    )).where(
        history.version_verified & history.currency.eq("KRW")
        & history.max_input_available_date.le(history.available_on)
        & ((history.scope.eq("CFS") & history.equity_definition.eq("parent_attributable_equity"))
           | (history.scope.eq("OFS") & history.equity_definition.eq("separate_total_equity")))
    )


def quarter_panels(history):
    vendor = pd.read_parquet(RAW / "quarterly.parquet", columns=list(FUND)).rename(columns=FUND)
    if vendor.duplicated(KEY).any():
        raise ValueError("Duplicate FnGuide quarterly keys")
    vendor["period_end"] = quarter_end(vendor.fiscal_year, vendor.fiscal_quarter, vendor.closing_month)
    vendor["period_end"] = vendor.period_end.astype("datetime64[ns]")
    for field in ("fnguide_bps", "fnguide_roe_pct"):
        vendor[field] = vendor[field].where(np.isfinite(vendor[field]))
    identity = pd.read_parquet(FINAL, columns=[
        "rcept_no", "corp_code", "ticker", "report_period_end", "fiscal_year", "fiscal_quarter", "receipt_date",
    ]).rename(columns={"report_period_end": "period_end", "ticker": "code"})
    identity["period_end"] = identity.period_end.astype("datetime64[ns]")
    known_latest = identity.groupby(["corp_code", "period_end"]).receipt_date.max()
    identity = identity.drop(columns="receipt_date").drop_duplicates()
    unique_receipt = ~identity.duplicated([*VERSION, "code"], keep=False)
    revisions = history.merge(
        identity.loc[unique_receipt].rename(columns={"fiscal_quarter": "confirmed_fiscal_quarter"}),
        on=[*VERSION, "code"], how="left", validate="one_to_one",
    )
    revisions["fiscal_year"] = revisions.fiscal_year.fillna(revisions.period_end.dt.year)
    revisions["period_end"] = revisions.period_end.astype("datetime64[ns]")
    exact_quarter = revisions.merge(
        vendor, on=[*KEY, "period_end"], how="inner", validate="many_to_one",
    )
    exact_quarter = exact_quarter.loc[exact_quarter.closing_month.eq(12)
        | exact_quarter.confirmed_fiscal_quarter.eq(exact_quarter.fiscal_quarter)]
    # Use the snapshot from the latest known version of that period. Older revisions
    # can still carry the independently reconstructed BPS.
    newest = revisions.groupby(["corp_code", "ordering_end"]).available_on.transform("max")
    latest = revisions.loc[revisions.available_on.eq(newest)]
    latest = latest.loc[~latest.duplicated(["corp_code", "ordering_end"], keep=False)]
    exact_quarter["vendor_version_proxy"] = (
        exact_quarter.rcept_no.isin(latest.rcept_no) & exact_quarter.version_verified
        & ~exact_quarter.duplicated(KEY + ["available_on"], keep=False)
        & exact_quarter.groupby(KEY).corp_code.transform("nunique").eq(1)
    )
    known_date = known_latest.reindex(pd.MultiIndex.from_frame(exact_quarter[["corp_code", "period_end"]]))
    known_date.index = exact_quarter.index
    exact_quarter["vendor_version_proxy"] &= (
        known_date.isna() | exact_quarter.receipt_date.ge(known_date)
    )
    fields = ["rcept_no", "corp_code", "available_on", "scope", "share_source",
              "recalculated_bps", *KEY]
    selected = exact_quarter.loc[exact_quarter.vendor_version_proxy, fields]
    if selected.duplicated(KEY).any():
        selected = selected.loc[~selected.duplicated(KEY, keep=False)]
        exact_quarter["vendor_version_proxy"] &= exact_quarter.rcept_no.isin(selected.rcept_no)
    panel = vendor.merge(selected, on=KEY, how="left", validate="one_to_one")
    panel["bps_quarter"] = panel.fnguide_bps.combine_first(panel.recalculated_bps)
    panel["bps_source"] = np.select(
        [panel.fnguide_bps.notna(), panel.recalculated_bps.notna()], ["fnguide", "dart"], default="missing",
    )
    return panel, exact_quarter


def daily_sql(base, original, date_from, date_to, raw_daily=RAW / "daily.parquet"):
    return f"""
    with prices as (
        select "종목코드" as code, cast("거래일" as date) as dt,
            "PBR(배)" as fnguide_pbr, "종가(원)" as vendor_close, "거래량(주)" as vendor_volume
        from {sql_path(raw_daily)}
        where cast("거래일" as date) between date '{date_from}' and date '{date_to}'
    ), step18 as (
        select *, cast(dt as date) as date_key from {sql_path(base)}
        where cast(dt as date) between date '{date_from}' and date '{date_to}'
    ), matched as (
        select p.*, d.code is not null as has_step18, coalesce(d.market,k.market) as market,
            d.corp_code, d.isin, d.spell_id, coalesce(d.share_class,k.share_class) as share_class,
            d.price_signal_eligible, d.krx_close, d.krx_listed_shares, d.family_classes,
            d.industry_raw, d.taxonomy_version, b.period_listed_shares,
            d.rcept_no, d.period_end, d.latest_period_order, d.receipt_date, d.available_on,
            d.issuer_available_on, d.scope, d.equity, d.equity_definition, d.currency,
            coalesce(h.issued_common,d.issued_common) as issued_common,
            coalesce(h.treasury_common,d.treasury_common) as treasury_common,
            coalesce(h.outstanding_common,d.outstanding_common) as outstanding_common,
            d.listing_action_types_scheduled,
            o.latest_report_bps_krw as original_bps, d.latest_report_bps_krw as pr52_bps,
            h.recalculated_bps, h.share_source, q.fnguide_bps,
            coalesce(d.corp_code is not null and d.issuer_available_on<=p.dt and d.spell_id is not null
                and d.period_end=d.latest_period_order and d.period_end<d.receipt_date
                and d.receipt_date<d.available_on and d.available_on<=p.dt
                and d.available_on=cal.first_session and d.version_verified and not d.ambiguous_version
                and d.rcept_no is not null, false) as filing_pit,
            q.vendor_version_proxy,
            q.fnguide_roe_pct as vendor_roe,
            d.rcept_no is not null and d.max_input_available_date<=d.available_on as dated_equity
        from prices p
        left join step18 d on p.code=d.code and p.dt=d.date_key
        left join {sql_path(original)} o on p.code=o.code and p.dt=cast(o.dt as date)
        left join history h on h.rcept_no=d.rcept_no and h.corp_code=d.corp_code
            and h.period_end=d.period_end and h.available_on=d.available_on and h.scope=d.scope
            and h.equity=d.equity and (d.issued_common is null or h.issued_common=d.issued_common)
            and (d.treasury_common is null or h.treasury_common=d.treasury_common)
            and (d.outstanding_common is null or h.outstanding_common=d.outstanding_common)
        left join vendor_versions q on q.rcept_no=d.rcept_no and q.code=d.code and q.market=d.market
        left join krx_metadata k on k.code=p.code and k.dt=p.dt
            and (d.market is null or d.market=k.market)
        left join quarter_basis b on b.code=p.code and b.period_end=cast(d.period_end as date)
            and b.isin=d.isin and b.listing_date=cast(d.listing_date as date)
        left join calendar cal on cal.public_date=cast(d.receipt_date as date)
    ), gates as (
        select *,
            coalesce(coalesce(issued_common,period_listed_shares)<>krx_listed_shares, false) as share_change,
            coalesce(filing_pit and dated_equity and currency='KRW' and ({VALID_EQUITY})
                and family_classes=1 and share_class='보통주'
                and krx_listed_shares=issued_common and treasury_common>=0
                and issued_common-treasury_common=outstanding_common and outstanding_common>0
                and isfinite(recalculated_bps), false) as dart_ok
        from matched
    ), chosen as (
        select *,
            coalesce(filing_pit and vendor_version_proxy and isfinite(fnguide_bps)
                and share_class in ('보통주','우선주') and not share_change
                and coalesce(cast(listing_action_types_scheduled as varchar), '') in ('','[]'),
                false) as vendor_ok
        from gates
    )
    select * exclude (vendor_roe, dated_equity),
        case when vendor_ok then fnguide_bps when dart_ok then recalculated_bps end as bps_signal_krw,
        case when vendor_ok then 'fnguide_filing_proxy'
             when dart_ok then 'dart_exact_receipt' end as bps_source,
        case when dart_ok then recalculated_bps end as bps_verified_krw,
        case when filing_pit and vendor_version_proxy then vendor_roe end as fnguide_roe_pct,
        case when vendor_ok or dart_ok then null
             when not has_step18 then 'daily_pit_base_missing'
             when corp_code is null then 'issuer_link_missing'
             when not filing_pit then 'receipt_version_or_timing_missing'
             when share_change then 'share_basis_changed'
             when not coalesce(share_class='보통주' and family_classes=1,false) then 'class_basis_missing'
             when isfinite(fnguide_bps) and not coalesce(vendor_version_proxy,false) then 'vendor_revision_unverified'
             when not coalesce(dated_equity and isfinite(equity) and currency='KRW',false)
                then 'equity_basis_missing'
             when issued_common is null then 'share_table_missing'
             else 'share_or_action_evidence_missing' end as missing_reason
    from chosen
    """


def build_daily(con, history, vendor_versions, pit, out):
    con.register("history", history)
    con.register("vendor_versions", vendor_versions)
    dates = con.sql(f"""select distinct cast("거래일" as date) as dt
        from {sql_path(RAW / 'daily.parquet')} where "거래량(주)">0 order by dt""").df().dt.to_numpy()
    public = pd.date_range(pd.Timestamp(dates[0]) - pd.Timedelta(days=90), pd.Timestamp(dates[-1]))
    location = dates.searchsorted(public, side="right")
    keep = location < len(dates)
    con.register("calendar", pd.DataFrame({"public_date": public[keep], "first_session": dates[location[keep]]}))
    periods = history.period_end.dropna().drop_duplicates().sort_values().to_numpy()
    before = dates.searchsorted(periods, side="right") - 1
    matched = before >= 0
    con.register("quarter_close", pd.DataFrame({
        "period_end": periods[matched], "last_session": dates[before[matched]],
    }))
    paths = sorted(BASIC.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Missing historical KRX securities at {BASIC}")
    sources = "[" + ", ".join(sql_path(path) for path in paths) + "]"
    con.execute(f"""create temp view krx_basic as
        select stock_code as code, cast(date as date) as dt, market, isin, share_class,
            cast(try_strptime(listing_date,'%Y%m%d') as date) as listing_date,
            try_cast(listed_shares_raw as bigint) as listed_shares
        from read_parquet({sources}) where not flag_join_excluded and not flag_duplicate_key""")
    con.execute("""create temp table quarter_basis as
        select code, cast(q.period_end as date) as period_end, isin, listing_date,
            max(k.listed_shares) as period_listed_shares
        from krx_basic k join quarter_close q on k.dt=q.last_session
        where date_diff('day', k.dt, q.period_end)<=7
        group by code, cast(q.period_end as date), isin, listing_date having count(*)=1""")
    con.execute("""create temp table krx_metadata as select code, dt, market, share_class
        from krx_basic where dt>=date '2024-01-01'
        qualify count(*) over(partition by code,dt)=1""")
    daily = out / "daily"
    daily.mkdir()
    for year in range(2014, 2027):
        path = pit / f"{year}.parquet"
        old = BASE / "price_financial.parquet" / f"{year}.parquet"
        if not old.is_file():
            old = BASE / "price_financial.parquet" / "2023.parquet"
        if not path.is_file():
            path = old
        print(f"Daily {year}", flush=True)
        con.execute(f"""copy ({daily_sql(path, old, f'{year}-01-01', f'{year}-12-31')})
            to {sql_path(daily / f'{year}.parquet')} (format parquet, compression zstd)""")
    return daily


def main():
    from src.analysis.bps_map_valuation import build_map
    from src.preprocessing.bps_pit_report import build_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr52-inputs", type=Path, default=Path(f"private/{STAGE}/inputs"))
    parser.add_argument("--pit", type=Path, default=PR52 / "price_financial.parquet")
    parser.add_argument("--map-cache", type=Path, default=Path("private/13_price_contagion_map"))
    run = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
    parser.add_argument("--out", type=Path, default=Path(f"private/{STAGE}/{run}"))
    args = parser.parse_args()
    if not (args.pit / "2023.parquet").is_file():
        parser.error("A materialized STEP 18 price-financial panel is required")
    args.out.mkdir(parents=True)
    history = source_panels(args.pr52_inputs)
    cache_audit = reuse_stock_cache(history, PR52_REV)
    cache_audit.to_parquet(args.out / "pr52_cache_review.parquet", index=False)
    recalculate(history)
    quarter, versions = quarter_panels(history)
    history.to_parquet(args.out / "receipt_bps.parquet", index=False)
    quarter.to_parquet(args.out / "quarterly_bps.parquet", index=False)
    with duckdb.connect(config={"threads": 3, "memory_limit": "2GB"}) as con:
        daily = build_daily(con, history, versions, args.pit, args.out)
        build_map(con, daily, args.map_cache, args.out)
        build_reports(con, daily, quarter, versions, cache_audit, args.out)
    write_manifest(args.out, args.pit)
    print(args.out)


def write_manifest(out, pit):
    tracked_inputs = [RAW / "daily.parquet", RAW / "quarterly.parquet", FINAL,
                      Path("src/preprocessing/bps_pit.py"), Path("src/preprocessing/bps_stock_cache.py"),
                      Path("src/preprocessing/bps_pit_report.py"), Path("src/analysis/bps_map_valuation.py")]
    hashes = {}
    for path in tracked_inputs:
        with path.open("rb") as stream:
            hashes[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "manifest.json").write_text(json.dumps({
        "base_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "pr52_source_sha": PR52_REV, "step18_daily": pit.as_posix(),
        "external_calls": 0, "duckdb": duckdb.__version__, "pandas": pd.__version__,
        "sha256": hashes,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
