"""Aggregate coverage and keep the actionable missing-receipt list locally."""

from src.preprocessing.collect_bps_missing import sql_path

FACTS = "data/processed/filing_and_valuation/10_filing_financials/filing_facts_full.parquet"


def build_reports(con, daily, quarter, versions, cache_audit, out):
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    con.execute(f"""create temp view all_days as select * from {sql_path(daily / '*.parquet')}""")
    con.register("quarters", quarter)
    con.register("version_comparison", versions)
    daily_totals = """count(*) as observations, count(fnguide_pbr) as vendor_pbr,
        count(fnguide_roe_pct) as vendor_roe, count(original_bps) as step18_bps,
        count(pr52_bps) as pr52_bps, count(bps_signal_krw) as signal_bps,
        count(bps_verified_krw) as verified_bps,
        count_if(bps_source='fnguide_filing_proxy') as vendor_bps,
        count_if(bps_source='dart_exact_receipt') as dart_bps"""
    con.sql(f"""
        with x as (
            select *, year(dt) as year, quarter(dt) as q, coalesce(market,'unknown') as board,
                coalesce(share_class,'unknown') as class
            from all_days where price_signal_eligible or (year(dt)>=2024 and vendor_close>0)
        )
        select year, q as quarter, board as market, class as share_class, {daily_totals}
        from x group by grouping sets ((year),(year,q),(year,board),(year,class),())
        order by year, quarter, market, share_class
    """).df().to_csv(tables / "daily_coverage.csv", index=False)
    con.sql("""
        select code, corp_code, fiscal_year, fiscal_quarter, market,
            count(*) as rows, count(fnguide_bps) as fnguide_bps, count(bps_quarter) as combined_bps,
            count_if(bps_source='dart') as dart_fills, count(fnguide_roe_pct) as fnguide_roe
        from quarters group by grouping sets (
            (code,corp_code,fiscal_year,fiscal_quarter,market), (fiscal_year,fiscal_quarter),
            (fiscal_year,market), (fiscal_year), ())
        order by code, fiscal_year, fiscal_quarter, market
    """).df().to_csv(tables / "quarter_coverage.csv", index=False)
    comparison = con.sql("""
        select code, corp_code, fiscal_year, fiscal_quarter, period_end, rcept_no, scope,
            fnguide_bps, recalculated_bps, recalculated_bps-fnguide_bps as difference_krw,
            abs(recalculated_bps-fnguide_bps)<=0.5 as match_to_0_5_krw, vendor_version_proxy
        from version_comparison where isfinite(fnguide_bps) and isfinite(recalculated_bps)
    """).df()
    comparison.to_parquet(out / "bps_value_comparison.parquet", index=False)
    con.register("comparison", comparison)
    con.execute(f"""
        create temp view scope_comparison as
        with equity as (
            select corp_code, rcept_no, try_cast("end" as date) as period_end, fs_div,
                min(try_cast(amount as double)) as equity
            from {sql_path(FACTS)} where period_role='current'
                and try_cast("end" as date)=try_cast(report_period_end as date)
                and currency='KRW' and source_check is distinct from 'document_key_ambiguous'
                and ((fs_div='CFS' and metric='parent_equity') or (fs_div='OFS' and metric='separate_equity'))
            group by corp_code, rcept_no, try_cast("end" as date), fs_div
            having count(distinct try_cast(amount as double))=1
        )
        select c.corp_code, c.rcept_no, c.period_end, c.equity as cfs_equity, o.equity as ofs_equity,
            (c.equity-o.equity)/h.outstanding_common as difference_bps_krw
        from equity c join equity o using(corp_code,rcept_no,period_end)
        join history h using(corp_code,rcept_no,period_end)
        where c.fs_div='CFS' and o.fs_div='OFS' and h.recalculated_bps is not null
    """)
    con.sql("""
        select fiscal_year, scope, vendor_version_proxy, count(*) as compared_receipts,
            count_if(match_to_0_5_krw) as matches_0_5_krw,
            median(abs(difference_krw)) as median_abs_diff_krw
        from comparison group by grouping sets ((fiscal_year,scope),(scope),(vendor_version_proxy),())
        order by fiscal_year, scope, vendor_version_proxy
    """).df().to_csv(tables / "bps_comparison.csv", index=False)
    con.sql("""
        select year(period_end) as year, count(*) as paired_filings,
            count_if(abs(difference_bps_krw)>0.5) as scope_diff_gt_0_5_krw,
            median(abs(difference_bps_krw)) as median_abs_diff_krw
        from scope_comparison group by grouping sets ((year), ()) order by year
    """).df().to_csv(tables / "scope_comparison.csv", index=False)
    con.sql("""
        select year(dt) as year, missing_reason, count(*) as security_days,
            count(distinct rcept_no) as receipts
        from all_days where missing_reason is not null
            and (price_signal_eligible or (year(dt)>=2024 and vendor_close>0))
        group by year, missing_reason order by year, security_days desc
    """).df().to_csv(tables / "residual_reasons.csv", index=False)
    # One existing receipt at a time, weighted by actual affected STEP 13 receiver dates.
    map_file = out / "price_map_event_valuation.parquet"
    if map_file.is_file():
        con.register("cache_audit", cache_audit)
        con.execute(f"""create temp view map_values as select * from {sql_path(map_file)}""")
        con.sql("""
            select year(dt) as year, validation_status, count(*) as pair_lag_days,
                count(distinct (b_code,dt)) as receiver_days, count(fnguide_pbr) as pbr,
                count(fnguide_roe_pct) as roe, count(bps_signal_krw) as bps,
                count(prior_b_discount) as prior_discount, count(indicative_recovery_price) as indicative_target,
                count(recovery_target_krw) as verified_target
            from map_values group by grouping sets ((year,validation_status), (year), ())
            order by year, validation_status
        """).df().to_csv(tables / "map_coverage.csv", index=False)
        con.sql("""
            select d.rcept_no, d.corp_code, d.period_end, d.scope,
                count(distinct (d.code,d.dt)) as map_receiver_days, min(d.dt) as first_signal_date,
                max(d.dt) as last_signal_date, max(c.status) as existing_cache_status,
                'exact receipt issued/treasury/outstanding shares' as item
            from all_days d join map_values m on d.code=m.b_code and d.dt=m.dt and d.rcept_no=m.rcept_no
            left join cache_audit c on c.rcept_no=d.rcept_no
            where d.dt >= date '2018-01-01' and d.dt < date '2024-01-01'
                and d.missing_reason='share_table_missing' and m.validation_status in ('confirmed','exploratory')
            group by d.rcept_no,d.corp_code,d.period_end,d.scope
            order by map_receiver_days desc,d.rcept_no
        """).df().to_parquet(out / "signal_share_review_queue.parquet", index=False)
        if con.sql("""
            select count(*) from map_values
            where (previous_dt>=dt or available_on>dt and (bps_signal_krw is not null or fnguide_roe_pct is not null))
                or (recovery_target_krw is not null and not coalesce(
                    verified_peer_count>=5 and bps_verified_krw>0
                    and abs(recovery_target_krw - verified_reference_pbr * bps_verified_krw)<=1e-8,false))
        """).fetchall()[0][0]:
            raise ValueError("Map timing or recovery-price validation failed")
    audit = con.sql("""
        select year(dt) as year, count(*)-count(distinct(code,dt)) as duplicate_keys,
            count_if((bps_signal_krw is not null or fnguide_roe_pct is not null)
               and not coalesce(period_end<receipt_date and receipt_date<available_on
                   and available_on<=dt and issuer_available_on<=dt and filing_pit,false)) as early_values,
            count_if(bps_verified_krw is not null and not coalesce(
                krx_listed_shares=issued_common and issued_common-treasury_common=outstanding_common
                and abs(bps_verified_krw*outstanding_common-equity)<=greatest(0.5,abs(equity)*1e-12)
                and ((scope='CFS' and equity_definition='parent_attributable_equity')
                  or (scope='OFS' and equity_definition='separate_total_equity')),false)) as basis_violations,
            count_if(pr52_bps is not null and not coalesce(dart_ok,false)) as prior_bps_not_reproduced,
            count_if(share_change) as share_change_days,
            count_if(bps_verified_krw is not null and treasury_common>0) as treasury_adjusted_days,
            count_if(krx_close>0 and bps_signal_krw>0 and fnguide_pbr>0) as pbr_compared,
            count_if(krx_close>0 and bps_signal_krw>0 and fnguide_pbr>0 and
                abs(krx_close/bps_signal_krw-fnguide_pbr)<=greatest(0.01,0.05*fnguide_pbr)) as pbr_within_5_percent
        from all_days group by year order by year
    """).df()
    audit.to_csv(tables / "quality_checks.csv", index=False)
    if audit[["duplicate_keys", "early_values", "basis_violations"]].to_numpy().any():
        raise ValueError("Daily BPS validation failed")
