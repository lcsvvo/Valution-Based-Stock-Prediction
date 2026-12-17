"""Build and freeze research inputs, then apply the same rules to the evaluation period."""

import argparse
import json
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis.comparability_map_inputs import DISCLOSURES, FINAL_PANEL, INDUSTRY, RECEIPTS, SECURITIES
from src.analysis.comparability_map_inputs import _register_evaluation
from src.analysis.synchrony_validation_sample import strict_name
from src.preprocessing import bps_pit, final_preprocessing_sql as sql
from src.preprocessing.company_classification_validation import KIND_DOCUMENT_ROOT
from src.private_evidence import read_evidence
from src.preprocessing.financial_preprocessing import prepare_quarterly, sha256, ttm_features

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/final_preprocessing.json"
CASH_EVIDENCE = ROOT / "config/final_preprocessing_dividend_evidence.csv"
BALANCE = Path("data/raw/dart/fin_multi.parquet")
COLLECTION = Path("data/processed/05_data_collection/run_20261204_190320_742594")
STEP64 = ROOT / "data/processed/18_issuer_exception_recovery"
STEP04 = ROOT / "outputs/04_ttm_validation/tables"
LEGACY_DEL = ROOT / "data/processed/delisting/delisting_outcomes.csv"
HISTORY = ROOT / "data/processed/10_filing_financials_history/dart_quarterly_accounts_2009_2013.parquet"
NUMERIC_CORE = ("sales", "operating_income", "net_income", "assets", "debt", "equity")
EXTREME = {"R05": "per", "R06": "pbr", "R07": "psr"}


def quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def parquet(con, files, name):
    con.read_parquet(str(files) if isinstance(files, Path) else list(map(str, files)),
                     union_by_name=True).create_view(name, replace=True)


def directory(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def export(con, query, path, *, ordered_daily=False):
    directory(path.parent)
    target = path.with_suffix(".partial")
    if ordered_daily:
        # Stream month-sized sorted row groups to keep the wide annual panel within host memory limits.
        months = con.sql(f"select distinct date_trunc('month',dt)::date from ({query}) order by 1").fetchall()
        writer = None
        try:
            for (month,) in months:
                batch = con.sql(f"""select * from ({query}) where dt>=date '{month}'
                    and dt<date '{month}'+interval 1 month order by dt,market,code""").to_arrow_table()
                if writer is None:
                    writer = pq.ParquetWriter(target, batch.schema, compression="zstd")
                writer.write_table(batch, row_group_size=65536)
        finally:
            if writer is not None:
                writer.close()
        if not months:
            con.execute(f"copy ({query}) to {quote(target)} (format parquet, compression zstd)")
    else:
        con.execute(f"copy ({query}) to {quote(target)} (format parquet, compression zstd)")
    target.replace(path)


def save_json(path, value):
    directory(path.parent)
    path.write_text(json.dumps(value, ensure_ascii=False, default=str, indent=2) + "\n", encoding="utf-8")


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def paths_manifest(inputs):
    return [{"source": label, "path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
            for label, path in sorted(inputs.items())]


def fingerprints():
    dependencies = [CONFIG, CASH_EVIDENCE, ROOT / "docs/FINAL_PREPROCESSING_RULES.md",
                    *Path(__file__).parent.glob("final_preprocessing*.py"),
                    ROOT / "src/preprocessing/bps_pit.py", ROOT / "src/preprocessing/financial_preprocessing.py",
                    ROOT / "src/analysis/comparability_map_inputs.py", ROOT / "src/analysis/comparability_pit.py",
                    ROOT / "src/analysis/synchrony_validation_sample.py",
                    ROOT / "src/preprocessing/company_classification_validation.py"]
    return {str(path.relative_to(ROOT).as_posix()): sha256(path) for path in dependencies}


def register_common(con, args):
    base = args.team / COLLECTION
    parquet(con, args.team / "data/raw/daily.parquet", "raw_prices")
    parquet(con, args.team / FINAL_PANEL, "financial_raw")
    con.execute("""create temp table financial as select * from financial_raw
        qualify count(*) over(partition by corp_code,ticker,rcept_no,report_period_end,available_date,scope)=1""")
    parquet(con, args.team / BALANCE, "balance_raw")
    con.execute("""create temp table official_balance as
        with parsed as (
            select stock_code as ticker,corp_code,rcept_no,fs_div as scope,
                regexp_extract(thstrm_dt,'([0-9]{4})[.]([0-9]{2})[.]([0-9]{2})',1) || '-' ||
                regexp_extract(thstrm_dt,'([0-9]{4})[.]([0-9]{2})[.]([0-9]{2})',2) || '-' ||
                regexp_extract(thstrm_dt,'([0-9]{4})[.]([0-9]{2})[.]([0-9]{2})',3) as period_text,
                account_nm,thstrm_amount::double as amount
            from balance_raw where sj_div='BS' and currency='KRW' and fs_div in ('CFS','OFS')
                and account_nm in ('자산총계','부채총계') and isfinite(thstrm_amount) and thstrm_amount>=0
        ), resolved as (
            select ticker,corp_code,rcept_no,scope,try_cast(period_text as date) as report_period_end,account_nm,
                min(amount) as amount from parsed group by all having count(distinct amount)=1
        ) select ticker,corp_code,rcept_no,scope,report_period_end,
            max(amount) filter(where account_nm='자산총계') as assets,
            max(amount) filter(where account_nm='부채총계') as liabilities
        from resolved where report_period_end is not null group by all""")
    parquet(con, list((base / "daily_external").glob("*.parquet")), "quote_archive")
    parquet(con, list((args.team / SECURITIES).glob("*.parquet")), "security_archive")
    parquet(con, base / "prior/calendar.parquet", "calendar_archive")
    con.execute("""create temp table session_calendar as
        select dt,row_number() over(order by dt) as session from
        (select distinct date::date as dt from security_archive where not coalesce(flag_date_mismatch,true))""")
    parquet(con, base / "prior/share_listing_events.parquet", "actions_raw")
    # A KRX listing date identifies the effective day. It does not provide a public notice timestamp.
    con.execute("""create temp table actions_day as
        select stock_code as code, upper(market) as market, announced_listing_date::date as dt,
            company_name, string_agg(distinct listing_type, '|' order by listing_type) as action_types,
            null::date as known_on from actions_raw
        where announced_listing_date is not null group by all""")
    parquet(con, args.dividends, "dividends_raw")
    con.execute(f"""create temp view dividends_day as
        select d.*,v.dividend_kind,v.amount_publication_date,v.official_base_krw,v.amount_source
        from dividends_raw d join read_csv_auto({quote(CASH_EVIDENCE)},types={{'stock_code':'VARCHAR'}}) v
            using(stock_code,isin,ex_dividend_date,record_date,cash_dividend_per_share)
        where d.ex_dividend_evidence like 'https://kind.krx.co.kr/%' and d.mapping_status='matched'
          and d.cash_dividend_per_share>0 and d.currency='KRW'
        qualify count(*) over(partition by d.stock_code,d.isin,d.ex_dividend_date)=1""")
    parquet(con, args.adjusted, "adjusted_raw")
    con.execute("""create temp view adjusted as
        select dt::date as dt,code,ret_adj from adjusted_raw
        where return_type='price_return_ex_dividend' and isfinite(ret_adj)
        qualify count(*) over(partition by dt,code)=1""")
    parquet(con, STEP64 / "issuer_updates.parquet", "issuer_updates")
    parquet(con, base / "prior/delistings.parquet", "exits_raw")
    con.execute("create temp view exits as select *,year(delisting_date) as exit_year from exits_raw")
    official_spac = pd.DataFrame(
        [(code, strict_name(name), pd.Timestamp(day), KIND_DOCUMENT_ROOT + link)
         for code, (name, day, link) in read_evidence("kind_spac_documents").items()],
        columns=["code","company_name_key","evidence_date","evidence_url"],
    )
    con.register("official_spac", official_spac)
    for key, frame in load_bps(args).items():
        con.register(key, frame)


def load_bps(args):
    bps_pit.RAW = args.team / "data/raw"
    bps_pit.FINAL = args.team / FINAL_PANEL
    history = bps_pit.source_panels(args.bps)
    bps_pit.recalculate(history)
    _, vendor = bps_pit.quarter_panels(history)
    return {
        "bps_history": history[["corp_code","rcept_no","period_end","available_on","scope","equity",
                                "issued_common","treasury_common","outstanding_common","recalculated_bps","share_source"]],
        "bps_vendor": vendor[["rcept_no","code","market","fnguide_bps","vendor_version_proxy"]]
            .drop_duplicates(keep=False),
    }


def configure_year(con, args, phase, year):
    con.execute(f"""create or replace temp table krx_quotes as
        select * from quote_archive where year(date)={year} and krx_present and not flag_invalid_numeric__krx
        qualify count(*) over(partition by market,stock_code,date)=1""")
    # Exchange listing section is recorded on the observation date. Unrecognized sections stay unclassified.
    con.execute(f"""create or replace temp table security_types as
        select market,stock_code,date::date as dt,isin,try_strptime(listing_date,'%Y%m%d')::date as listing_date,
            case when s.code is not null then 'spac_kind_official'
                 when section_label like '%기업인수목적%' or section_label like '%스팩%' then 'spac_exchange_section'
                 when security_group='부동산투자회사' or section_label like '%부동산투자%' or section_label like '%리츠%' then 'reit_exchange_section'
                 when share_class like '%우선주' then 'preferred_exchange_class'
                 else 'type_unclassified' end as security_type,
            coalesce(s.evidence_date::date,date::date) as security_type_known_on,
            s.evidence_url as security_type_evidence_url
        from security_archive k left join official_spac s on k.stock_code=s.code
            and k.date>s.evidence_date
            and s.evidence_date>=try_strptime(k.listing_date,'%Y%m%d')::date
            and s.company_name_key in (regexp_replace(replace(replace(lower(k.security_name),'주식회사',''),
                '(주)',''),'[^a-z0-9가-힣]','','g'),regexp_replace(replace(replace(lower(k.short_name),'주식회사',''),
                '(주)',''),'[^a-z0-9가-힣]','','g'))
        where year(date)={year} and not flag_join_excluded and not flag_duplicate_key
            and not flag_date_mismatch
        qualify count(*) over(partition by market,stock_code,date)=1""")
    con.execute(f"create or replace temp table vendor_year as {sql.period_prices(year)}")
    source = sql.development(args.dev_pit / f"{year}.parquet", quote) if phase == "development" else sql.evaluation(con, year)
    con.execute(f"""create or replace temp table pit_year as
        select * from ({source}) where dt is not null
        qualify count(*) over(partition by market,code,dt)=1""")
    # Independently verify the first known session after the date-only receipt.
    con.execute("""create or replace temp table first_available as
        with receipts as (select distinct receipt,receipt_date from pit_year where receipt_date is not null
            and regexp_full_match(receipt,'[0-9]{14}'))
        select r.receipt,r.receipt_date,min(c.dt) as first_session from receipts r left join session_calendar c
            on c.dt>greatest(r.receipt_date,try_strptime(substr(r.receipt,1,8),'%Y%m%d')::date)
            group by all""")


def quarterly(con, args, raw, year, phase, thresholds):
    # Study provider comparisons only within the current phase (evaluation may use earlier history).
    visible = raw.loc[raw.fiscal_year.le(year)].copy().reset_index(drop=True)
    direct = ttm_features(visible)
    result = visible.assign(
        operating_income_ttm_direct_k=direct.operating_income_ttm_sum4,
        ebitda_ttm_direct_k=direct.ebitda_ttm_sum4,
        operating_income_ttm_comparison=direct.operating_income_ttm_check,
        ebitda_ttm_comparison=direct.ebitda_ttm_check,
    )
    result = result.loc[result.fiscal_year.eq(year)].copy()
    result["phase"] = phase
    result["fnguide_vintage_verified"] = False
    result["provider_negative_sales"] = result["sales"].lt(0)
    result["fiscal_period_status"] = np.where(result.closing_month.eq(12), "december_label_only",
                                               "requires_exact_official_period")
    for key, threshold in thresholds.items():
        result[f"{key}_extreme_review"] = result[key].abs().gt(threshold) & np.isfinite(result[key])
    con.register("provider_quarter_output", result)
    return result


def verified_quarter_query(year):
    # Retain canonical receipt/scope evidence separately from final-vintage vendor values.
    return f"""select f.*,b.assets as verified_assets,b.liabilities as verified_liabilities
        from financial f left join official_balance b
            using(ticker,corp_code,rcept_no,scope,report_period_end)
        where year(report_period_end)={year} and timing_verified
        and regime_end_guard(report_period_end,receipt_date,available_date)
        and max_input_available_date<=available_date and scope in ('CFS','OFS') and currency='KRW'
        order by f.corp_code,f.report_period_end,f.available_date,f.rcept_no,f.scope"""


def recover_delisted(con, output):
    names = con.sql("""select company_name as name from exits union select security_name from security_archive
        union select short_name from security_archive""").df().dropna()
    con.register("exit_names", names.assign(normal=names.name.map(strict_name)))
    query = """
        with matched as (
            select s.market,s.stock_code,s.isin,
                try_strptime(s.listing_date,'%Y%m%d')::date as listing_date,s.date::date as dt,
                e.delisting_date::date as delisting_date,e.reason,e.company_name,
                q.close__krx::double as close_krw,q.volume__krx::double as volume_shares
            from exits e join security_archive s on s.market=e.market and s.stock_code=e.stock_code
                and s.date<e.delisting_date and try_strptime(s.listing_date,'%Y%m%d')<=s.date
            join exit_names n on n.name=e.company_name and n.normal<>''
            left join exit_names a on a.name=s.security_name
            left join exit_names b on b.name=s.short_name
            join krx_quotes q on s.market=q.market and s.stock_code=q.stock_code and s.date=q.date
            where (n.normal=a.normal or n.normal=b.normal) and s.isin is not null
              and not s.flag_join_excluded and not s.flag_duplicate_key and not s.flag_date_mismatch
              and not regexp_matches(coalesce(e.reason,''),'시장 상장|코스닥시장|코스닥으로|유가증권시장')
              and isfinite(q.close__krx) and q.close__krx>0 and q.volume__krx>0
            qualify count(distinct e.delisting_date) over(partition by s.market,s.stock_code,s.isin,s.listing_date,s.date)=1
        )
        select distinct m.*,'krx_dated_security_and_quote' as price_source
        from matched m anti join final_pit p on m.market=p.market and m.stock_code=p.code and m.dt=p.dt
          and m.isin=p.isin and m.listing_date=p.listing_date and p.price_observed
        order by dt,market,stock_code,isin,listing_date
    """
    export(con, query, output)
    return con.read_parquet(str(output)).aggregate("count(*) as rows, count(distinct (market, stock_code, isin, listing_date)) as spells").fetchall()[0]


def evidence_references(con, out, phase, year):
    refs = {
        "issuer_mapping": """select dt,market,code,isin,listing_date,spell,original_corp_code,corp_code,
            issuer_available_on,issuer_verified,issuer_recovered,issuer_source,issuer_receipt
            from final_pit where corp_code is not null""",
        "industry_history": """select dt,market,code,isin,listing_date,taxonomy_version,industry_raw,industry_date,
            industry_available_on,industry_publication_verified from final_pit where industry_raw is not null""",
        "listing_history": """select market,code,isin,listing_date,spell,min(dt) as first_observed,
            max(dt) as last_observed,any_value(share_class) as share_class,any_value(security_group) as security_group
            from final_pit where isin is not null group by market,code,isin,listing_date,spell order by market,code,listing_date""",
        "trading_status": """select dt,market,code,isin,listing_date,price_observed,trading_status,
            observed_eligible,halt_confirmed,volume from final_pit""",
        "corporate_actions": f"select * from actions_raw where year(announced_listing_date)={year}",
        "dividends": f"select * from dividends_raw where year(coalesce(ex_dividend_date,record_date))={year}",
        "delisting_settlement": f"""select * exclude(recovery_assumed_last_price,recovery_assumed_zero)
            from read_csv_auto({quote(LEGACY_DEL)}, types={{'stock_code':'VARCHAR'}})
            where year(try_cast(delist_date as date))={year}""",
    }
    for name, query in refs.items():
        export(con, query, out / "reference" / name / f"{year}.parquet")
    unresolved = {
        "issuer": ("not issuer_verified", "coalesce(issuer_source,'dated_issuer_or_listing_evidence_missing')"),
        "financial": ("financial_missing_reason is not null", "financial_missing_reason"),
        "bps": ("bps_missing_reason is not null", "bps_missing_reason"),
    }
    parts = [f"""select '{name}' as topic,{reason} as reason,market,code,isin,listing_date,corp_code,receipt,
                     min(dt) as earliest,max(dt) as latest,count(*) as observations
                     from final_pit where {predicate} group by all""" for name, (predicate, reason) in unresolved.items()]
    export(con, " union all ".join(parts), out / phase / "unresolved" / f"{year}.parquet")


def run(args):
    from src.preprocessing.final_preprocessing_report import collect_year, summarize

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    years = list(range(cfg[args.phase][0], cfg[args.phase][1] + 1))
    out, reports = directory(args.output), directory(args.reports)
    state = out / "metadata"
    freeze_path = state / "development_freeze.json"
    rule_hashes = fingerprints()
    raw_paths = {name: args.team / f"data/raw/{name}.parquet" for name in ("daily", "quarterly")}
    raw_hash = {key: sha256(path) for key, path in raw_paths.items()}
    if args.phase == "evaluation":
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if (freeze["rule_hashes"] != rule_hashes or freeze["raw_sha256"] != raw_hash
                or freeze["qa_sha256"] != sha256(state / "development_qa.csv")):
            raise ValueError("Evaluation requires the verified development freeze and identical input snapshots.")
        thresholds = freeze["thresholds"]
    else:
        source = pd.read_csv(ROOT / cfg["quarterly_extreme_source"]).set_index("rule_id")
        thresholds = {metric: float(source.loc[key, "threshold_value"]) for key, metric in EXTREME.items()}
    if args.smoke:
        years = years[-1:]
    if args.smoke and args.phase == "evaluation":
        raise ValueError("Evaluation requires a complete development run.")
    phase = args.phase
    print(f"{phase}: years={years}; thresholds={thresholds}", flush=True)
    catalog = directory(out / "scratch")
    con = duckdb.connect()
    con.execute(f"set threads={args.threads}")
    con.execute("set preserve_insertion_order=false")
    con.execute(f"set memory_limit={quote(args.memory)}")
    con.execute(f"set temp_directory={quote(catalog)}")
    con.execute("""create macro regime_end_guard(period_end,receipt_date,available_date)
        as (period_end<receipt_date and receipt_date<available_date)""")
    register_common(con, args)
    if phase == "evaluation":
        _register_evaluation(con, args.team)
    raw = prepare_quarterly(pd.read_parquet(raw_paths["quarterly"]))
    if phase == "development":
        if not args.smoke:
            parquet(con, HISTORY, "historical_financials")
            export(con, """select * from historical_financials
                where receipt_date<available_on and quarter_end<receipt_date and currency='KRW'
                order by corp_code,quarter_end,available_on,rcept_no,fs_div,metric""",
                out / "reference" / "historical_financials" / "2009-2013.parquet")
    inventory, checks, records = [], [], []
    for year in years:
        print(f"{phase} {year}: build", flush=True)
        configure_year(con, args, phase, year)
        q = quarterly(con, args, raw, year, phase, thresholds)
        outputs = {
            "quarterly": "select * from provider_quarter_output order by ticker,fiscal_year,fiscal_quarter",
            "verified_quarterly": verified_quarter_query(year),
            "daily": "select * from daily",
            "price_financial_pit": "select * from final_pit",
        }
        prior_phase = "development" if year == cfg["evaluation"][0] else phase
        previous = out / prior_phase / "daily" / f"{year-1}.parquet"
        if previous.exists():
            previous_sql = f"""select market,code,dt,isin,listing_date,spell,vendor_name,close,krx_listed_shares
                from read_parquet({quote(previous)}) where dt=(select max(dt) from session_calendar
                    where dt<date '{year}-01-01') and spell is not null"""
        else:
            previous_sql = """select null::varchar as market,null::varchar as code,null::date as dt,
                null::varchar as isin,null::date as listing_date,null::varchar as spell,null::varchar as vendor_name,
                null::double as close,null::double as krx_listed_shares where false"""
        con.execute("create or replace temp view previous_prices as " + previous_sql)
        con.execute("create or replace temp table daily as " + sql.daily_query())
        con.execute("create or replace temp table final_pit as " + sql.pit_query())
        qa = con.sql(sql.qa_query()).df()
        qa["year"], qa["phase"] = year, phase
        n = int(qa.rows.iloc[0])
        if n != con.sql("select count(*) from vendor_year").fetchall()[0][0]:
            raise ValueError(f"{year}: daily/PIT rows differ from vendor; check a join.")
        violations = qa.drop(columns=["year","phase","rows"]).iloc[0].to_dict()
        if any(violations.values()):
            raise ValueError(f"{year}: quality gate failed: {violations}")
        checks.append(qa)
        for kind, query in outputs.items():
            path = out / phase / kind / f"{year}.parquet"
            print(f"{phase} {year}: save {kind}", flush=True)
            export(con, query, path, ordered_daily=kind in {"daily", "price_financial_pit"})
            rel = con.read_parquet(str(path))
            inventory.append(dict(phase=phase, year=year, dataset=kind, rows=rel.shape[0], bytes=path.stat().st_size,
                                  sha256=sha256(path), path=path.relative_to(out).as_posix()))
        supplement = out / phase / "delisted_price_supplement" / f"{year}.parquet"
        recovery = recover_delisted(con, supplement)
        evidence_references(con, out, phase, year)
        records.append(collect_year(con, q, phase, year, recovery))
        print(f"{phase} {year}: {n:,} rows; {recovery[0]:,} delisted prices recovered; zero blocking violations", flush=True)
    if raw_hash != {key: sha256(path) for key, path in raw_paths.items()}:
        raise ValueError("Vendor originals changed during run.")
    save_json(state / f"{phase}_inventory.json", inventory)
    qa_path = state / f"{phase}_qa.csv"
    pd.concat(checks).to_csv(qa_path, index=False, encoding="utf-8")
    snapshot = raw_paths | {
        "selected_financials": args.team / FINAL_PANEL, "industry_history": args.team / INDUSTRY,
        "issuer_delta": STEP64 / "issuer_updates.parquet", "krx_delistings": args.team / COLLECTION / "prior/delistings.parquet",
        "krx_actions": args.team / COLLECTION / "prior/share_listing_events.parquet", "dividends": args.dividends,
        "adjusted": args.adjusted, "delisting_legacy_settlement": LEGACY_DEL,
        "official_cash_evidence": CASH_EVIDENCE, "balance_api": args.team / BALANCE,
        "step03_extreme_rules": ROOT / cfg["quarterly_extreme_source"], "bps_evidence": args.bps / "bps_evidence.parquet", "bps_filing_history": args.bps / "issuer_quarter_versions.parquet",
    }
    for year in years:
        if phase == "development":
            snapshot[f"pit_{year}"] = args.dev_pit / f"{year}.parquet"
        for key, folder in [("krx_security", args.team / SECURITIES),
                            ("krx_quote", args.team / COLLECTION / "daily_external")]:
            snapshot.update({f"{key}_{p.stem}": p for p in folder.glob(f"*_{year}_*.parquet")})
    if phase == "evaluation":
        snapshot["receipt_ledger"] = args.team / RECEIPTS
        snapshot.update({f"dart_{p.stem}": p for p in (args.team / DISCLOSURES).glob("202[4-6]*.json")})
    else:
        snapshot["historical_financials"] = HISTORY
    manifest = dict(phase=phase, sources=paths_manifest(snapshot), sha256_original_before=raw_hash,
                    sha256_original_after=raw_hash, rule_version=cfg["rule_version"], code_commit=git_commit(),
                    base_main=cfg["base_main"])
    save_json(state / f"{phase}_inputs.json", manifest)
    summarize(con, records, out, reports, phase)
    if phase == "development" and not args.smoke:
        save_json(freeze_path, dict(rule_version=cfg["rule_version"], rule_hashes=rule_hashes,
            thresholds=thresholds, raw_sha256=raw_hash, code_commit=git_commit(), base_main=cfg["base_main"],
            qa_sha256=sha256(qa_path), input_manifest_sha256=sha256(state / "development_inputs.json")))
    print(f"{phase}: complete; QA and manifests in {state}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["development", "evaluation"], required=True)
    parser.add_argument("--team", type=Path, required=True, help="Existing cache including professor raw and DART/KRX inputs")
    parser.add_argument("--dev-pit", type=Path, required=True, help="PR #52 price_financial.parquet directory")
    parser.add_argument("--dividends", type=Path, required=True)
    parser.add_argument("--adjusted", type=Path, required=True)
    parser.add_argument("--bps", type=Path, default=ROOT / bps_pit.PR52)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/final_preprocessing")
    parser.add_argument("--reports", type=Path, default=ROOT / "outputs/final_preprocessing")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory", default="1800MB")
    parser.add_argument("--smoke", action="store_true", help="Development last year only; never writes a rule freeze")
    args = parser.parse_args()
    if args.smoke and (args.output.exists() or args.reports.exists()):
        parser.error("Smoke runs require new, separate --output and --reports directories.")
    run(args)


if __name__ == "__main__":
    main()
