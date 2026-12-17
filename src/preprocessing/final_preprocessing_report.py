"""Summarize executed coverage and retain evidence provenance at the aggregate level."""

from pathlib import Path

import numpy as np
import pandas as pd


def dataset(con, query, phase, year):
    return con.sql(query).df().assign(phase=phase, year=year)


def collect_year(con, q, phase, year, recovery):
    tables = {}
    tables["annual"] = dataset(con, """
        select count(*) as vendor_rows, min(dt) as first_day,max(dt) as vendor_last_day,
          min(dt) filter(where price_observed) as first_positive_close,
          max(dt) filter(where price_observed) as final_positive_close,
          count(*) filter(where price_observed) as positive_close,
          count(*) filter(where prior_eligible) as step18_eligible,
          count(*) filter(where prior_eligible and original_corp_code is not null) as step18_issuer_before,
          count(*) filter(where prior_eligible and corp_code is not null) as step18_issuer_after,
          count(*) filter(where issuer_recovered) as issuer_recovered,
          count(*) filter(where observed_eligible) as observed_eligible,
          count(*) filter(where issuer_verified) as issuer_verified,
          count(*) filter(where observed_eligible and issuer_verified) as eligible_issuer_verified,
          count(*) filter(where industry_raw is not null) as industry_joined,
          count(*) filter(where industry_raw is not null and industry_publication_verified) as industry_publication_verified,
          count(*) filter(where valid_financial) as valid_financial,
          count(*) filter(where revenue_q is not null and operating_income_q is not null and net_income_q is not null
              and equity is not null) as four_core_accounts,
          count(*) filter(where assets is not null and liabilities is not null and revenue_q is not null
              and operating_income_q is not null and net_income_q is not null and equity is not null) as six_core_accounts,
          count(*) filter(where corp_code is not null and industry_raw is not null
              and revenue_q is not null and operating_income_q is not null and net_income_q is not null
              and equity is not null) as simultaneous_observed,
          count(*) filter(where observed_eligible and issuer_verified and industry_raw is not null and valid_financial
              and revenue_q is not null and operating_income_q is not null and net_income_q is not null
              and equity is not null) as simultaneous_eligible,
          count(*) filter(where issuer_verified and industry_raw is not null and industry_publication_verified
              and revenue_q is not null and operating_income_q is not null and net_income_q is not null
              and equity is not null) as simultaneous_publication_verified,
          count(prior_bps) as step52_bps,count(bps_verified_krw) as verified_bps,
          count(bps_fnguide_proxy_krw) as fnguide_proxy_bps,count(pbr_verified) as verified_pbr,
          count(roe_verified_ratio) as verified_roe,count(operating_income_ttm) as verified_operating_ttm,
          count(operating_income_yoy) as verified_operating_yoy,
          count(*) filter(where bps_verified_krw<=0) as nonpositive_verified_bps,
          count(*) filter(where valuation_eligible) as valuation_eligible,
          count(adjusted_price_return) as adj_return,count(raw_return) as raw_return,count(base_return) as base_return,
          count(network_return) as network_return,count(total_return) as total_return,
          count(*) filter(where trading_status='official_halt') as official_halt,
          count(*) filter(where trading_status='zero_volume_unconfirmed') as zero_volume_unconfirmed,
          count(*) filter(where corporate_action) as observed_corporate_action,
          count(*) filter(where changed_listed_shares) as observed_changed_listed_shares,
          count(*) filter(where ex_dividend_evidence is not null) as ex_dividend_on_price
        from final_pit
    """, phase, year)
    tables["representation"] = dataset(con, """
        select market,coalesce(industry_raw,'unlinked') as industry,
            case when krx_market_cap_krw>=1e12 then '1tn_and_above'
                 when krx_market_cap_krw>=1e11 then '100bn_to_1tn'
                 when krx_market_cap_krw>0 then 'under_100bn' else 'unverified' end as descriptive_size_krw,
            count(*) as rows,count(*) filter(where observed_eligible) as eligible,
            count(*) filter(where issuer_verified) as issuer_verified,
            count(*) filter(where valid_financial) as valid_financial,
            count(bps_verified_krw) as bps_verified,
            count(bps_fnguide_proxy_krw) as fnguide_proxy_bps
        from final_pit group by all order by market,industry,descriptive_size_krw
    """, phase, year)
    tables["trading"] = dataset(con, """
        select market,trading_status,count(*) as rows,count(*) filter(where price_observed) as price_observed,
          count(*) filter(where observed_eligible) as eligible
        from final_pit group by all order by market,trading_status
    """, phase, year)
    tables["issues"] = dataset(con, """
        with states as (
            select 'issuer' as topic,case when issuer_verified then null
                when spell is null then 'dated_listing_spell_missing'
                when corp_code is null then 'official_issuer_mapping_missing' else 'issuer_evidence_or_date_missing' end as reason
            from final_pit
            union all select 'industry',case when industry_raw is null then 'industry_source_missing'
                when not coalesce(industry_publication_verified,false) then 'industry_publication_date_unverified' end from final_pit
            union all select 'financial',financial_missing_reason from final_pit
            union all select 'bps',bps_missing_reason from final_pit
            union all select 'adjusted_return',adjustment_missing_reason from final_pit
            union all select 'total_return',total_return_missing_reason from final_pit
        ) select topic,reason,count(*) as observations from states where reason is not null group by all order by topic,reason
    """, phase, year)
    tables["financial"] = dataset(con, """
        select coalesce(scope,'unlinked') as scope,count(*) as rows,
            count(revenue_q) as revenue_q,count(operating_income_q) as operating_income_q,count(net_income_q) as net_income_q,
            count(assets) as assets,count(liabilities) as liabilities,count(equity) as equity,count(revenue_ttm) as revenue_ttm,
            count(operating_income_ttm) as operating_income_ttm,count(net_income_ttm) as net_income_ttm,
            count(revenue_yoy) as revenue_yoy,count(operating_income_yoy) as operating_income_yoy,
            count(net_income_yoy) as net_income_yoy,count(roe_verified_ratio) as roe
        from final_pit group by all order by scope
    """, phase, year)
    tables["actions"] = dataset(con, """
        select coalesce(action_types,scheduled_action,'no_dated_ledger_match') as evidence_type,
          count(*) as observations,count(raw_return) as raw_available,count(base_return) as base_available,
          count(adjusted_price_return) as adjusted_available,
          median(abs(raw_return)) as median_abs_raw_price_return,
          median(abs(adjusted_price_return)) as median_abs_adjusted_price_return,
          count(*) filter(where changed_listed_shares) as changed_listed_shares
        from final_pit where corporate_action or changed_listed_shares group by all order by evidence_type
    """, phase, year)
    tables["returns"] = dataset(con, """
        select corporate_action,changed_listed_shares,count(*) as rows,count(raw_return) as raw_available,
          count(base_return) as base_available,count(adjusted_price_return) as adjusted_available,
          count(total_return) as total_return_available
        from final_pit group by all order by corporate_action,changed_listed_shares
    """, phase, year)
    tables["dividends"] = dataset(con, f"""
        select count(*) as cash_ledger_rows,
          count(*) filter(where mapping_status='matched') as matched_security,
          count(*) filter(where ex_dividend_date is not null and ex_dividend_evidence like 'http%') as sourced_ex_date,
          count(*) filter(where cash_payment_date is not null) as sourced_payment_date
        from dividends_raw where year(coalesce(ex_dividend_date,record_date))={year}
    """, phase, year)
    tables["delist_price"] = dataset(con, f"""
        select count(*) as krx_exits,
          count(*) filter(where regexp_matches(coalesce(reason,''),'시장 상장|코스닥시장|코스닥으로|유가증권시장'))
            as market_transfers,
          {recovery[0]} as preexit_quotes_recovered,{recovery[1]} as recovered_spells
        from exits where exit_year={year}
    """, phase, year)
    tables["type"] = dataset(con, """
        select coalesce(security_type,'no_exact_listing_type_match') as security_type,
          count(*) as observations,count(distinct (market,isin,listing_date)) filter(where isin is not null) as distinct_spells
        from final_pit group by all order by security_type
    """, phase, year)
    ttm = []
    for metric in ("operating_income", "ebitda"):
        grouped = q.groupby([f"{metric}_ttm_comparison","fiscal_period_status"], observed=True).size()
        frame = grouped.rename("rows").reset_index().rename(columns={f"{metric}_ttm_comparison": "comparison"})
        ttm.append(frame.assign(metric=metric, phase=phase, year=year, evidence="provider_comparison_no_pit_vintage"))
    tables["ttm"] = pd.concat(ttm, ignore_index=True)
    fiscal = q.loc[q.closing_month.ne(12)]
    tables["fiscal"] = pd.DataFrame([dict(phase=phase,year=year,non_december_or_unknown_rows=len(fiscal),
        non_december_or_unknown_tickers=fiscal.ticker.nunique(), unknown_closing_month_rows=fiscal.closing_month.isna().sum(),
        provider_period_for_pit_approved=0)])
    tables["negative"] = pd.DataFrame([dict(phase=phase,year=year,provider_negative_sales_rows=q.sales.lt(0).sum(),
        signed_provider_amount_kept=q.sales.lt(0).sum())])
    tables["provider_quarterly"] = pd.DataFrame([dict(phase=phase,year=year,rows=len(q), tickers=q.ticker.nunique(),
        any_six_core=q[["sales","operating_income","net_income","assets","debt","equity"]].notna().any(axis=1).sum(),
        all_six_core=q[["sales","operating_income","net_income","assets","debt","equity"]].notna().all(axis=1).sum())])
    return tables


def summarize(con, records, out, reports, phase):
    tables = reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    cache = out / "metadata"
    for name in records[0]:
        pd.concat([year[name] for year in records], ignore_index=True).to_csv(
            cache / f"{phase}_{name}.csv", index=False, encoding="utf-8")
