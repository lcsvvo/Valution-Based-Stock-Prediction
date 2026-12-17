"""Regression tests for final preprocessing time, pricing and file-order rules."""

import duckdb
import pyarrow.parquet as pq

from src.preprocessing.final_preprocessing import export
from src.preprocessing.final_preprocessing_sql import daily_query


def daily_inputs(con):
    tables = {
        "vendor_year": """select date '2026-03-25'+i::int as dt,'KOSPI' as market,
            'TST001' as code,'Company' as vendor_name,
            case when i=1 then 100.0 else 105.0 end as base,
            100.0 as open,case when i=2 then 0.0 else 105.0 end as close,
            case when i=2 then 0.0 else 1000.0 end as volume,
            1.0 as vendor_pbr,1e9 as vendor_market_cap_krw from range(3) t(i)""",
        "pit_year": """select dt,market,code,'FIXTURE-ISIN' as isin,date '2007-01-01' as listing_date,
            'current' as spell,'보통주' as share_class,'주권' as security_group,'00100000' as corp_code,
            '00100000' as original_corp_code,date '2026-01-06' as issuer_available_on,
            null::varchar as issuer_source,null::varchar as issuer_receipt,false as issuer_recovered,
            true as issuer_evidence_verified,'Industry' as industry_raw,'v1' as taxonomy_version,
            date '2026-01-02' as industry_date,date '2026-01-05' as industry_available_on,
            true as industry_publication_verified,true as prior_eligible,true as prior_tradable,
            false as halt_confirmed,false as confirmed_halt_and_zero_volume,false as signal_eligible_confirmed_halt,
            null::double as network_return,null::double as prior_bps,null::varchar as scheduled_action,
            close as krx_close,100.0 as krx_listed_shares,1e9 as krx_market_cap_krw from vendor_year""",
        "krx_quotes": """select market,code as stock_code,dt as date,null::double as close__krx,
            null::double as market_cap_krw__krx,null::double as listed_shares__krx from vendor_year where false""",
        "session_calendar": """select date '2026-03-24'+i::int as dt,i as session from range(4) t(i)""",
        "dividends_day": """select 'TST001' as stock_code,'FIXTURE-ISIN' as isin,date '2026-03-25' as ex_dividend_date,
            2.0 as cash_dividend_per_share,'official_ex_date' as ex_dividend_evidence,'annual' as dividend_kind,
            date '2026-04-01' as amount_publication_date,'official_amount' as amount_source,105.0 as official_base_krw""",
        "actions_day": """select market,code,dt,vendor_name as company_name,null::varchar as action_types,
            null::date as known_on from vendor_year where false""",
        "adjusted": """select dt,code,0.0 as ret_adj from vendor_year""",
        "security_types": """select dt,market,code as stock_code,isin,listing_date,
            null::varchar as security_type,null::date as security_type_known_on,null::varchar as security_type_evidence_url
            from pit_year where false""",
        "previous_prices": """select market,code,date '2026-03-24' as dt,isin,listing_date,
            'prior' as spell,'Company' as vendor_name,105.0 as close,100.0 as krx_listed_shares
            from pit_year limit 1""",
    }
    for key, sql in tables.items():
        con.execute(f"create table {key} as {sql}")


def test_verified_dividend_remains_realized_only_and_missing_close_has_no_return():
    con = duckdb.connect()
    daily_inputs(con)
    data = con.sql(daily_query()).df().sort_values("dt").reset_index(drop=True)
    with_cash, cash_unknown, price_missing = data.iloc[0], data.iloc[1], data.iloc[2]
    assert abs(with_cash.total_return - 2 / 105) < 1e-10
    assert with_cash.realized_total_public_date.strftime("%Y-%m-%d") == "2026-04-01"
    assert cash_unknown.total_return_missing_reason == "cash_and_no_dividend_coverage_unverified"
    assert price_missing.volume == 0 and price_missing.trading_status == "zero_volume_unconfirmed"
    assert data.loc[2, ["raw_return", "adjusted_price_return", "base_return", "total_return"]].isna().all()


def test_different_security_cannot_bridge_even_with_same_code_and_cash():
    con = duckdb.connect()
    daily_inputs(con)
    con.execute("update previous_prices set isin='different'")
    d = con.sql(daily_query()).df().sort_values("dt").iloc[0]
    assert not d.consecutive_price
    assert d.total_return_missing_reason == "cash_price_basis_not_reconciled"


def test_action_without_matching_base_return_does_not_reuse_adjustment():
    con = duckdb.connect()
    daily_inputs(con)
    con.execute("""insert into actions_day values
        ('KOSPI','TST001',date '2026-03-26','Company','right_offer',date '2026-03-20')""")
    d = con.sql(daily_query()).df().sort_values("dt").iloc[1]
    assert d.corporate_action
    assert d.adjustment_missing_reason == "validated_adjustment_missing"


def test_partition_export_preserves_sorted_keys(tmp_path):
    con = duckdb.connect()
    path = tmp_path / "example.parquet"
    export(con, """
        select * from (values (date '2023-02-01','KOSPI','000100'),
            (date '2023-01-02','KOSDAQ','000003'),(date '2023-01-02','KOSDAQ','000002'))
        v(dt,market,code)""", path, ordered_daily=True)
    assert pq.read_table(path).column("code").to_pylist() == ["000002","000003","000100"]
