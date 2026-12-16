"""Shared PIT, pricing and integrity queries for the two periods."""

from src.analysis.comparability_map_inputs import _evaluation_year


def development(path, quote):
    return f"""
        select d.market,d.code,d.dt::date as dt,d.isin,d.listing_date::date as listing_date,
            d.spell_id::varchar as spell,d.share_class,d.security_group,
            d.corp_code::varchar as original_corp_code, coalesce(d.corp_code,u.corp_code)::varchar as corp_code,
            coalesce(d.issuer_available_on,u.issuer_available_on)::date as issuer_available_on,
            coalesce(d.issuer_source,u.issuer_source)::varchar as issuer_source,
            coalesce(d.issuer_receipt,u.issuer_receipt)::varchar as issuer_receipt,
            u.corp_code is not null as issuer_recovered,
            coalesce(d.issuer_link_confirmed_asof,false) or u.corp_code is not null as issuer_evidence_verified,
            d.industry_raw,d.taxonomy_version,d.industry_date::date as industry_date,
            d.industry_available_date::date as industry_available_on,
            coalesce(d.industry_publication_verified,false) as industry_publication_verified,
            d.rcept_no::varchar as receipt,d.original_receipt::varchar as original_receipt,
            d.receipt_version::varchar as receipt_version,d.receipt_date::date as receipt_date,
            d.available_on::date as financial_available_on,d.period_end::date as period_end,
            d.scope,d.currency,d.max_input_available_date::date as source_input_available_on,
            coalesce(d.version_verified and not d.ambiguous_version and d.financial_values_verified
                and d.period_end=d.latest_period_order and d.latest_receipt_available_on<=d.available_on,
                false) as verified_fin,
            d.revenue_q,d.operating_income_q,d.net_income_q,d.equity,d.equity_definition,
            d.issued_common::double as issued_common,d.treasury_common::double as treasury_common,
            d.outstanding_common::double as outstanding_common,d.family_classes::bigint as family_classes,
            d.latest_report_bps_krw as prior_bps,d.quarter_roe as source_roe_pct,
            d.krx_close,d.krx_listed_shares::double as krx_listed_shares,d.krx_market_cap_krw,
            coalesce(d.price_signal_eligible,false) as prior_eligible,d.tradable as prior_tradable,
            d.official_halt_start_confirmed as halt_confirmed,d.confirmed_halt_and_zero_volume,
            d.signal_eligible_confirmed_halt,d.r as network_return,
            d.listing_action_types_scheduled::varchar as scheduled_action
        from read_parquet({quote(path)}) d left join issuer_updates u
            on d.code=u.code and d.dt::date=u.dt::date and d.corp_code is null and d.spell_id is not null
            and u.issuer_available_on<=d.dt
    """


def evaluation(con, year):
    _evaluation_year(con, year).create_view("evaluation_inputs", replace=True)
    return """
        select e.market,e.code,e.dt::date as dt,e.isin,e.listing_date::date as listing_date,
            case when e.isin is not null and e.listing_date is not null
                then concat(e.market,':',e.isin,':',e.listing_date,':',e.span) end as spell,
            e.share_class,e.security_group,
            e.corp_code::varchar as original_corp_code,e.corp_code::varchar as corp_code,
            e.issuer_available_on::date as issuer_available_on,'dated_dart_krx_name' as issuer_source,
            null::varchar as issuer_receipt,false as issuer_recovered,e.corp_code is not null as issuer_evidence_verified,
            e.industry_raw,e.taxonomy_version,e.industry_date::date as industry_date,
            e.industry_available_on::date as industry_available_on,e.industry_publication_verified,
            e.selected_receipt::varchar as receipt,null::varchar as original_receipt,
            null::varchar as receipt_version, f.receipt_date::date as receipt_date,
            e.financial_available_on::date as financial_available_on,e.public_period::date as period_end,
            e.scope,f.currency,f.max_input_available_date::date as source_input_available_on,
            coalesce(e.source_receipt_matched and not e.blocked and e.scope is not null and f.timing_verified,false) as verified_fin,
            e.revenue_q,e.operating_income_q,e.net_income_q,e.equity,f.equity_definition,
            null::double as issued_common,null::double as treasury_common,null::double as outstanding_common,
            null::bigint as family_classes,null::double as prior_bps,null::double as source_roe_pct,
            null::double as krx_close,null::double as krx_listed_shares,null::double as krx_market_cap_krw,
            null::boolean as prior_eligible,null::boolean as prior_tradable,null::boolean as halt_confirmed,
            null::boolean as confirmed_halt_and_zero_volume,null::boolean as signal_eligible_confirmed_halt,
            null::double as network_return,null::varchar as scheduled_action
        from evaluation_inputs e left join financial f
            on e.corp_code=f.corp_code and e.code=f.ticker and e.selected_receipt=f.rcept_no
            and e.public_period=f.report_period_end and e.financial_available_on=f.available_date and e.scope=f.scope
    """


def period_prices(year):
    return f"""
        select try_cast("거래일" as date) as dt,upper(trim("시장")) as market,
            "종목코드"::varchar as code,"종목명" as vendor_name,
            "기준가(원)"::double as base,"시가(원)"::double as open,"종가(원)"::double as close,
            "거래량(주)"::double as volume,"PBR(배)"::double as vendor_pbr,
            "시가총액(상장예정주식수 포함)(백만원)"::double*1000000 as vendor_market_cap_krw
        from raw_prices where year(try_cast("거래일" as date))={year}
    """


def daily_query():
    return """
        with joined as (
            select v.*,p.isin,p.listing_date,p.spell,p.share_class,p.security_group,
                p.original_corp_code,p.corp_code,p.issuer_available_on,p.issuer_source,p.issuer_receipt,
                coalesce(p.issuer_recovered,false) as issuer_recovered,p.issuer_evidence_verified,
                p.industry_raw,p.taxonomy_version,p.industry_date,p.industry_available_on,p.industry_publication_verified,
                p.prior_eligible,p.prior_tradable,p.halt_confirmed,p.confirmed_halt_and_zero_volume,p.signal_eligible_confirmed_halt,
                p.network_return,p.prior_bps,p.scheduled_action,
                coalesce(q.close__krx,p.krx_close)::double as krx_close,
                coalesce(q.market_cap_krw__krx,p.krx_market_cap_krw)::double as krx_market_cap_krw,
                coalesce(q.listed_shares__krx,p.krx_listed_shares)::double as krx_listed_shares,
                c.session, a.action_types,a.known_on as action_known_on,
                d.cash_dividend_per_share,d.ex_dividend_evidence,d.dividend_kind,d.amount_publication_date,
                d.amount_source,d.official_base_krw,r.ret_adj as candidate_adj,
                s.security_type,s.security_type_known_on,s.security_type_evidence_url
            from vendor_year v left join pit_year p using(market,code,dt)
            left join krx_quotes q on v.market=q.market and v.code=q.stock_code and v.dt=q.date and p.spell is not null
            left join session_calendar c on v.dt=c.dt
            left join actions_day a on v.market=a.market and v.code=a.code and v.dt=a.dt
                and v.vendor_name=a.company_name
            left join dividends_day d on v.code=d.stock_code and v.dt=d.ex_dividend_date and p.isin=d.isin
            left join adjusted r on v.code=r.code and v.dt=r.dt
            left join security_types s on v.market=s.market and v.code=s.stock_code and v.dt=s.dt
                and p.isin=s.isin and p.listing_date=s.listing_date
        ), lagged as (
            select *,
                lag(close) over history as prev_close,lag(session) over history as prev_session,
                lag(krx_listed_shares) over history as prev_listed_shares,
                lag(spell) over history as prev_spell
            from joined window history as (partition by market,code order by dt)
        ), bridged as (
            select v.* replace (coalesce(v.prev_close,a.close) as prev_close,
                coalesce(v.prev_session,c.session) as prev_session,
                coalesce(v.prev_spell,v.spell) as prev_spell,
                coalesce(v.prev_listed_shares,a.krx_listed_shares) as prev_listed_shares)
            from lagged v left join previous_prices a on v.prev_session is null and v.market=a.market and v.code=a.code
                and v.isin=a.isin and v.listing_date=a.listing_date and v.vendor_name=a.vendor_name and v.spell is not null
            left join session_calendar c on a.dt=c.dt and v.session=c.session+1
        ), gates as (
            select *,coalesce(spell=prev_spell and session=prev_session+1 and isfinite(prev_close)
                and prev_close>0 and isfinite(close) and close>0, false) as consecutive_price,
                coalesce(isfinite(close) and close>0,false) as price_observed,
                coalesce(krx_close=close and isfinite(krx_close) and krx_close>0,false) as krx_price_agrees,
                coalesce(krx_listed_shares<>prev_listed_shares,false) as changed_listed_shares,
                coalesce(action_types is not null or coalesce(scheduled_action,'') not in ('','[]'),false) as corporate_action
            from bridged
        ), returns as (
            select *,
                case when consecutive_price then close/prev_close-1 end as raw_return,
                case when price_observed and isfinite(base) and base>0 then close/base-1 end as base_return,
                case when consecutive_price and isfinite(candidate_adj) and candidate_adj>=-1
                    and confirmed_halt_and_zero_volume is not true and halt_confirmed is not true
                    and (corporate_action is false or abs(candidate_adj-(close/nullif(base,0)-1))<=1e-6)
                    then candidate_adj end as adjusted_price_return,
                case when halt_confirmed or confirmed_halt_and_zero_volume then 'official_halt'
                    when volume=0 then 'zero_volume_unconfirmed'
                    when not price_observed then 'price_missing'
                    when spell is null or session is null then 'listing_or_session_unverified'
                    when prior_tradable is true then 'step18_tradable'
                    when volume>0 and krx_price_agrees then 'krx_positive_trade'
                    else 'trading_status_unverified' end as trading_status
            from gates
        ), confirmed as (
            select *,coalesce(
                adjusted_price_return is not null and ex_dividend_evidence is not null
                and krx_price_agrees and isfinite(cash_dividend_per_share) and cash_dividend_per_share>0
                and base=prev_close and base=official_base_krw and amount_publication_date is not null
                and abs(adjusted_price_return-raw_return)<=1e-6
                and not changed_listed_shares and not corporate_action,false) as cash_total_verified
            from returns
        )
        select * exclude(candidate_adj,prev_spell,prev_session,prev_listed_shares,session),
            coalesce(issuer_evidence_verified and corp_code is not null and issuer_available_on<=dt and listing_date<=dt,false)
                as issuer_verified,
            coalesce(trading_status in ('step18_tradable','krx_positive_trade') and listing_date<=dt
                and isin is not null and share_class='보통주' and security_group='주권',false) as observed_eligible,
            case when cash_total_verified then (close+cash_dividend_per_share)/prev_close-1 end as total_return,
            case when cash_total_verified then greatest(dt,amount_publication_date) end as realized_total_public_date,
            case when not price_observed then 'price_missing'
                when ex_dividend_evidence is null then 'cash_and_no_dividend_coverage_unverified'
                when not cash_total_verified then 'cash_price_basis_not_reconciled' end as total_return_missing_reason,
            case when not consecutive_price then 'same_spell_consecutive_price_missing'
                when adjusted_price_return is null then 'validated_adjustment_missing' end as adjustment_missing_reason
        from confirmed
    """


def pit_query():
    return """
        with matched as (
            select d.*,p.receipt,p.original_receipt,p.receipt_version,p.receipt_date,p.financial_available_on,p.period_end,
                p.scope,p.currency,p.source_input_available_on,p.revenue_q,p.operating_income_q,p.net_income_q,p.equity,
                p.equity_definition,coalesce(h.issued_common,p.issued_common) as issued_common,
                coalesce(h.treasury_common,p.treasury_common) as treasury_common,
                coalesce(h.outstanding_common,p.outstanding_common) as outstanding_common,
                p.family_classes,h.recalculated_bps,h.share_source,b.fnguide_bps,b.vendor_version_proxy,
                f.revenue_ttm,f.revenue_ttm_method,f.revenue_ttm_currency,
                f.operating_income_ttm,f.operating_income_ttm_method,f.operating_income_ttm_currency,
                f.net_income_ttm,f.net_income_ttm_method,f.net_income_ttm_currency,
                f.revenue_yoy,f.revenue_yoy_method,f.operating_income_yoy,f.operating_income_yoy_method,
                f.net_income_yoy,f.net_income_yoy_method,f.roe,f.roe_method,
                f.net_income_ttm as roe_numerator,f.opening_equity,f.equity as roe_closing_equity,
                f.net_income_ttm_currency as roe_numerator_currency,f.opening_equity_currency,f.equity_currency,
                b2.assets as source_assets,b2.liabilities as source_liabilities,
                coalesce(d.issuer_verified and p.verified_fin and p.receipt is not null
                  and p.period_end<p.receipt_date and p.receipt_date<p.financial_available_on
                  and p.financial_available_on<=d.dt and p.source_input_available_on<=p.financial_available_on
                  and p.financial_available_on=cal.first_session
                  and p.scope in ('CFS','OFS') and p.currency='KRW',false) as valid_financial
            from daily d left join pit_year p using(market,code,dt)
            left join financial f on p.corp_code=f.corp_code and p.code=f.ticker and p.receipt=f.rcept_no
                and p.period_end=f.report_period_end and p.financial_available_on=f.available_date and p.scope=f.scope
                and f.max_input_available_date<=f.available_date
            left join first_available cal on p.receipt=cal.receipt and p.receipt_date=cal.receipt_date
            left join official_balance b2 on f.rcept_no=b2.rcept_no and f.corp_code=b2.corp_code
                and f.ticker=b2.ticker and f.scope=b2.scope and f.report_period_end=b2.report_period_end
            left join bps_history h on p.corp_code=h.corp_code and p.receipt=h.rcept_no
                and p.period_end=h.period_end and p.financial_available_on=h.available_on and p.scope=h.scope
                and p.equity=h.equity and (p.issued_common is null or p.issued_common=h.issued_common)
                and (p.treasury_common is null or p.treasury_common=h.treasury_common)
                and (p.outstanding_common is null or p.outstanding_common=h.outstanding_common)
            left join bps_vendor b on p.receipt=b.rcept_no and d.code=b.code and d.market=b.market
        ), gates as (
            select *,
                case when valid_financial and family_classes=1 and share_class='보통주'
                    and krx_listed_shares=issued_common and isfinite(recalculated_bps) and not corporate_action
                    then recalculated_bps end as bps_verified_krw,
                case when valid_financial and vendor_version_proxy and share_class in ('보통주','우선주')
                    and isfinite(fnguide_bps) and not corporate_action and not changed_listed_shares
                    and (issued_common is null or krx_listed_shares=issued_common)
                    then fnguide_bps end as bps_fnguide_proxy_krw
            from matched
        )
        select * exclude(revenue_q,operating_income_q,net_income_q,equity,recalculated_bps, fnguide_bps,vendor_version_proxy,
                revenue_ttm,operating_income_ttm,net_income_ttm,revenue_yoy,operating_income_yoy,net_income_yoy,roe,source_assets,source_liabilities),
            case when valid_financial and isfinite(revenue_q) then revenue_q end as revenue_q,
            case when valid_financial and isfinite(operating_income_q) then operating_income_q end as operating_income_q,
            case when valid_financial and isfinite(net_income_q) then net_income_q end as net_income_q,
            case when valid_financial then source_assets end as assets,
            case when valid_financial then source_liabilities end as liabilities,
            case when valid_financial and isfinite(equity) then equity end as equity,
            case when valid_financial and revenue_ttm_method='four_quarters'
                and revenue_ttm_currency='KRW' and isfinite(revenue_ttm) then revenue_ttm end as revenue_ttm,
            case when valid_financial and operating_income_ttm_method='four_quarters'
                and operating_income_ttm_currency='KRW' and isfinite(operating_income_ttm)
                then operating_income_ttm end as operating_income_ttm,
            case when valid_financial and net_income_ttm_method='four_quarters'
                and net_income_ttm_currency='KRW' and isfinite(net_income_ttm) then net_income_ttm end as net_income_ttm,
            case when valid_financial and revenue_yoy_method='year_over_year' and isfinite(revenue_yoy) then revenue_yoy end as revenue_yoy,
            case when valid_financial and operating_income_yoy_method='year_over_year' and isfinite(operating_income_yoy) then operating_income_yoy end as operating_income_yoy,
            case when valid_financial and net_income_yoy_method='year_over_year' and isfinite(net_income_yoy) then net_income_yoy end as net_income_yoy,
            case when valid_financial and isfinite(roe) and roe_numerator_currency='KRW'
                and equity_currency='KRW' and opening_equity_currency='KRW'
                and opening_equity>0 and roe_closing_equity>0
                and abs(roe-roe_numerator/((opening_equity+roe_closing_equity)/2))<=1e-10 then roe end as roe_verified_ratio,
            case when bps_verified_krw>0 and krx_price_agrees then close/bps_verified_krw end as pbr_verified,
            coalesce(bps_verified_krw>0 and krx_price_agrees and observed_eligible,false) as valuation_eligible,
            case when not issuer_verified then 'issuer_or_spell_unverified'
                when not valid_financial then 'receipt_scope_time_or_currency_unverified'
                when revenue_q is null or operating_income_q is null or net_income_q is null or equity is null or source_assets is null or source_liabilities is null
                    then 'core_accounts_incomplete' end as financial_missing_reason,
            case when not valid_financial then 'filing_missing'
                when bps_verified_krw is null then 'equity_share_or_corporate_action_basis_unverified'
                when bps_verified_krw<=0 then 'nonpositive_bps' end as bps_missing_reason
        from gates
    """


def qa_query():
    return """
        select count(*) as rows,
            count(*) filter(where dt is null or market is null or code is null or not regexp_full_match(code,'[A-Z0-9]{6}')) as null_or_invalid_key,
            count(*)-count(distinct (dt,market,code)) as duplicate_key,
            count(*) filter(where corp_code is not null and not regexp_full_match(corp_code,'[0-9]{8}')) as invalid_corp_code,
            count(*) filter(where issuer_verified and (issuer_available_on is null or issuer_available_on>dt or spell is null
                or listing_date is null or listing_date>dt)) as issuer_timing_violation,
            count(*) filter(where valid_financial and (receipt_date>=financial_available_on or financial_available_on>dt
                or source_input_available_on>financial_available_on or period_end>=receipt_date or scope not in ('CFS','OFS')))
                as filing_scope_or_timing_violation,
            count(*) filter(where industry_raw is not null and industry_available_on>dt) as industry_timing_violation,
            count(*) filter(where price_observed is false and (raw_return is not null or base_return is not null
                or adjusted_price_return is not null or total_return is not null)) as return_without_price,
            count(*) filter(where bps_verified_krw is not null and (krx_listed_shares<>issued_common or corporate_action
                or abs(bps_verified_krw-equity/nullif(outstanding_common,0))>1e-7)) as bps_formula_violation,
            count(*) filter(where pbr_verified is not null and abs(pbr_verified-close/bps_verified_krw)>1e-7) as pbr_formula_violation,
            count(*) filter(where total_return is not null and (not cash_total_verified
                or abs(total_return-((close+cash_dividend_per_share)/prev_close-1))>1e-9)) as total_return_violation,
            count(*) filter(where roe_verified_ratio is not null
                and abs(roe_verified_ratio-roe_numerator/((opening_equity+roe_closing_equity)/2))>1e-10)
                as roe_formula_violation,
            count(*) filter(where operating_income_ttm is not null and operating_income_ttm_method<>'four_quarters'
                or revenue_ttm is not null and revenue_ttm_method<>'four_quarters'
                or net_income_ttm is not null and net_income_ttm_method<>'four_quarters') as ttm_method_violation,
            count(*) filter(where operating_income_yoy is not null and operating_income_yoy_method<>'year_over_year'
                or revenue_yoy is not null and revenue_yoy_method<>'year_over_year'
                or net_income_yoy is not null and net_income_yoy_method<>'year_over_year') as yoy_method_violation,
            count(*) filter(where total_return is not null and (realized_total_public_date<dt
                or realized_total_public_date<amount_publication_date)) as realized_return_timestamp_violation,
            count(*) filter(where trading_status='official_halt'  and observed_eligible) as halt_eligibility_violation,
            count(*) filter(where adjusted_price_return is not null and corporate_action
                and abs(adjusted_price_return-base_return)>1e-6) as overlapping_action_violation
        from final_pit
    """
