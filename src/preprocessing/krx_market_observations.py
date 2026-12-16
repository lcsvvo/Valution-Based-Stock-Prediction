"""Dated official price, listing and reference-price evidence for trailing features."""

from pathlib import Path

MARKET_SERVICE = {"KOSPI": "stk", "KOSDAQ": "ksq"}
TRADE_FIELDS = ("BAS_DD", "ISU_CD", "TDD_CLSPRC", "CMPPREVDD_PRC", "FLUC_RT", "ACC_TRDVOL", "LIST_SHRS")
LISTING_FIELDS = ("ISU_SRT_CD", "ISU_CD", "LIST_DD", "PARVAL")


def source_batches(raw, listings, years):
    for market, service in MARKET_SERVICE.items():
        for year in years:
            quotes = sorted((raw / f"{service}_bydd_trd").glob(f"{year}????.json"))
            if year < 2013:
                securities = sorted((raw / f"{service}_isu_base_info").glob(f"{year}????.json"))
                if {p.stem for p in quotes} != {p.stem for p in securities}:
                    raise ValueError(f"Missing dated KRX history for {market} {year}")
            else:
                securities = sorted(listings.glob(f"{market.lower()}_{year}_??.parquet"))
            if not quotes or not securities:
                raise FileNotFoundError(f"Expected official trades and listings for {market} {year}")
            yield market, year, quotes, securities


def json_view(db, name, paths, fields):
    schema = ", ".join(f"{field} VARCHAR" for field in fields)
    files = [p.as_posix() for p in paths]
    db.read_json(files, columns={"OutBlock_1": f"STRUCT({schema})[]"},
                 filename=True).create_view(name + "_json", replace=True)
    db.execute(f"""
        create or replace temp view {name} as
        select try_strptime(regexp_extract(filename,'([0-9]{{8}})[.]json$',1),'%Y%m%d')::date as requested,
            unnest(OutBlock_1,recursive:=true) from {name}_json
    """)


def stage_krx_prices(db, batches, actions, directory, cut):
    db.read_parquet(str(actions)).create_view("krx_action_input", replace=True)
    db.execute("""
        create temp table krx_actions as
        select distinct upper(market) as market, stock_code as code, announced_listing_date::date as dt
        from krx_action_input where announced_listing_date is not null
    """)
    directory.mkdir()
    staged = []
    for market, year, trades, listings in batches:
        json_view(db, "krx_trades", trades, TRADE_FIELDS)
        if year < 2013:
            json_view(db, "krx_security_raw", listings, LISTING_FIELDS)
            listing_select = """
                select requested as dt, ISU_SRT_CD as code, ISU_CD as isin,
                    try_strptime(LIST_DD,'%Y%m%d')::date as listing_date,
                    try_cast(replace(PARVAL,',','') as double) as par_value
                from krx_security_raw
            """
        else:
            db.read_parquet([str(p) for p in listings]).create_view("krx_security_parquet", replace=True)
            listing_select = """
                select date::date as dt, stock_code as code, isin,
                    try_strptime(listing_date,'%Y%m%d')::date as listing_date,
                    try_cast(replace(par_value_raw,',','') as double) as par_value
                from krx_security_parquet
                where not flag_invalid_key and not flag_duplicate_key and not flag_date_mismatch
            """
        dest = directory / f"{market}_{year}.parquet"
        db.sql(f"""
            with listings as ({listing_select}), identities as (
                select * from listings where length(isin)=12 and listing_date<=dt
                qualify count(*) over (partition by dt,code)=1
            ), quote_values as (
                select requested as dt, ISU_CD as code,
                    try_cast(replace(TDD_CLSPRC,',','') as double) as close,
                    try_cast(replace(CMPPREVDD_PRC,',','') as double) as price_difference,
                    try_cast(replace(FLUC_RT,',','') as double)/100 as quoted_rate,
                    try_cast(replace(ACC_TRDVOL,',','') as double) as volume,
                    try_cast(replace(LIST_SHRS,',','') as double) as shares
                from krx_trades
                where BAS_DD=strftime(requested,'%Y%m%d') and requested<=date '{cut:%Y-%m-%d}'
                qualify count(*) over (partition by dt,code)=1
            ), quotes as (
                select *, close-price_difference as reference_price
                from quote_values where isfinite(close) and close>0 and volume>=0 and shares>0
            )
            select dt, '{market}' as market, code, isin, listing_date, close, volume, shares, par_value,
                reference_price,
                case when volume>0 and reference_price>0 and
                    abs(close/reference_price-1-quoted_rate)<=0.000050001
                    then close/reference_price-1 end as krx_return,
                exists (select 1 from krx_actions a where a.dt=q.dt and a.code=q.code
                    and a.market='{market}') as corporate_action
            from quotes q join identities using(dt,code)
        """).write_parquet(str(dest), compression="zstd")
        staged.append(dest)
    db.read_parquet([str(p) for p in staged]).create_view("krx_observations", replace=True)
    return staged


def checked_batches(raw, listings, index):
    batches = list(source_batches(Path(raw), listings, range(2011, 2027)))
    days = set(index.loc[index.date.between("2011-01-11", "2012-12-31"), "date"].dt.strftime("%Y%m%d"))
    for market, year, trades, _ in batches:
        if year < 2013 and {day for day in days if day.startswith(str(year))} - {p.stem for p in trades}:
            raise FileNotFoundError(f"Incomplete warm-up sessions for {market} {year}")
    return batches


def register_feature_history(db, market):
    """Use exchange evidence for prices and identities that STEP 77 could not verify."""
    if market not in MARKET_SERVICE:
        raise ValueError("Unknown KRX market")
    db.execute(f"""
        create or replace temp view feature_price_history as
        with matched as (
            select dt,market,code,p.isin,p.listing_date,p.spell,p.corp_code,p.close,p.volume,
                p.krx_listed_shares,p.base,p.price_observed,p.krx_price_agrees,p.halt_confirmed,
                p.trading_status,p.corporate_action,p.consecutive_price,p.adjusted_price_return,
                q.isin as krx_isin,q.listing_date as krx_listing_date,q.close as official_close,
                q.volume as official_volume,q.shares,q.par_value,q.reference_price,q.krx_return,
                q.corporate_action as official_action,
                coalesce(q.isin is not null and (p.isin is null or p.isin=q.isin)
                    and (p.listing_date is null or p.listing_date=q.listing_date),false) as official_identity,
                coalesce(p.price_observed and p.krx_price_agrees,false) as prior_verified_close
            from (select * from price_input where market='{market}') p
            full join (select * from krx_observations where market='{market}') q using(dt,market,code)
        ), choice as (
            select *, official_identity and not prior_verified_close as use_krx_close
            from matched
        )
        select dt,market,code,
            coalesce(isin,case when official_identity then krx_isin end) as isin,
            coalesce(listing_date,case when official_identity then krx_listing_date end) as listing_date,
            spell,corp_code,
            case when use_krx_close then official_close else close end as close,
            case when official_identity then official_volume else volume end as volume,
            coalesce(case when official_identity then shares end,krx_listed_shares) as shares,
            case when official_identity then par_value end as par_value,
            case when not use_krx_close or close=official_close then base end as base,
            prior_verified_close or use_krx_close as verified_close,
            coalesce(halt_confirmed,false) or coalesce(trading_status='official_halt',false) as halted,
            coalesce(corporate_action,false) or (official_identity and coalesce(official_action,false))
                as corporate_action,
            case when prior_verified_close and consecutive_price
                  and isfinite(adjusted_price_return) and adjusted_price_return>-1 then adjusted_price_return
                end as adjusted_return,
            dt<date '2014-01-01' as warmup, official_identity,
            case when official_identity and (use_krx_close or close=official_close)
                 then krx_return end as official_return,
            case when official_identity and (use_krx_close or close=official_close)
                 then reference_price end as official_reference
        from choice
    """)
