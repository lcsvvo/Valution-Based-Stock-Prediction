"""Trailing exchange features and security-session eligibility for STEP 26."""

import numpy as np
import pandas as pd

from .market_return_windows import CORE, calculate_windows

KEY = ["dt", "market", "code"]
SPELL = ["market", "code", "isin", "listing_date", "spell"]


def market_features(index, settings, last_price_date):
    rows = index.rename(columns={"date": "dt"}).sort_values(["market", "dt"]).copy()
    rows = rows.loc[rows.dt.le(last_price_date)]
    calendars = [pd.DatetimeIndex(group.dt) for _, group in rows.groupby("market")]
    if (set(rows.market) != {"KOSPI", "KOSDAQ"} or not calendars[0].equals(calendars[1])
            or rows.duplicated(["market", "dt"]).any() or not (np.isfinite(rows.close) & rows.close.gt(0)).all()):
        raise ValueError("Expected one shared KRX calendar with positive market index closes")
    grouped = rows.groupby("market", sort=False)
    rows["pos"] = grouped.cumcount()
    rows["index_return_1d"] = grouped.close.pct_change(fill_method=None)
    rows["index_observed_on"] = rows.dt
    for n in settings["market_windows"]:
        ret = grouped.close.pct_change(n, fill_method=None)
        rows[f"index_return_{n}d"] = ret
        rows[f"index_ma_{n}d"] = grouped.close.transform(lambda x: x.rolling(n).mean())
        rows[f"index_ma_gap_{n}d"] = rows.close / rows[f"index_ma_{n}d"] - 1
        rows[f"index_volatility_{n}d"] = rows.groupby("market").index_return_1d.transform(
            lambda x: x.rolling(n).std())
        rows[f"index_drawdown_{n}d"] = rows.close / grouped.close.transform(lambda x: x.rolling(n).max()) - 1
        rows[f"index_return_change_{n}d"] = ret - ret.groupby(rows.market).shift(n)
    rows["trend_change_60d"] = rows.index_ma_gap_60d - rows.groupby("market").index_ma_gap_60d.shift(20)
    rows["drawdown_since_available_peak"] = rows.close / grouped.close.cummax() - 1
    rows["economic_period"] = pd.Series(pd.NA, index=rows.index, dtype="string")
    for years, name in settings["economic_periods"].items():
        lo, hi = map(int, years.split("–"))
        rows.loc[rows.dt.dt.year.between(lo, hi), "economic_period"] = name
    return rows


def security_features(db, paths, index, year, cut, settings, quotes=(), *, warmup=False, adjusted=None):
    """Port the STEP 25 trailing windows with their spell and continuity gates."""
    db.register("exchange_sessions", index[["dt", "market", "pos", "index_return_1d"]])
    db.read_parquet([str(p) for p in paths]).create_view("price_input", replace=True)
    if quotes:
        db.read_parquet([str(p) for p in quotes]).create_view("krx_quotes", replace=True)
        db.execute("""
            create or replace temp view traded_value as
            select market, stock_code as code, date as dt, min(close) as quote_close,
                min(turnover_krw) as traded_value_krw
            from krx_quotes where not flag_join_excluded and turnover_krw >= 0
            group by market,stock_code,date having count(distinct (close,turnover_krw))=1
        """)
    else:
        db.execute("""create or replace temp view traded_value as select
            null::varchar market,null::varchar code,null::date dt,null::double quote_close,
            null::double traded_value_krw where false""")
    fields = ", ".join(SPELL)
    db.execute(f"""
        create or replace temp table security_features as
        with daily as (
            select dt,{fields},corp_code,close,volume,price_observed,krx_price_agrees,
                observed_eligible,trading_status,corporate_action,action_types,action_known_on,
                changed_listed_shares,consecutive_price,cash_total_verified,
                total_return_missing_reason,adjustment_missing_reason,halt_confirmed,
                case when d.krx_price_agrees and d.krx_market_cap_krw > 0
                    then d.krx_market_cap_krw end as market_cap_krw,
                case when d.krx_price_agrees and d.volume >= 0 then d.close*d.volume end as turnover_proxy,
                case when d.krx_price_agrees and d.krx_close=q.quote_close then q.traded_value_krw end as traded_value_krw,
                case when d.price_observed and d.krx_price_agrees and d.consecutive_price
                          and isfinite(d.adjusted_price_return) and d.adjusted_price_return > -1
                    then d.adjusted_price_return end as r,
                i.pos,i.index_return_1d
            from price_input d left join exchange_sessions i using (market,dt)
            left join traded_value q using (market,code,dt)
            where d.dt <= date '{cut:%Y-%m-%d}'
        ), windows as (
            select dt,{fields},corp_code,pos,r as adjusted_price_return_1d,index_return_1d,
                case when count(turnover_proxy) over v = 60 and pos - min(pos) over v = 59
                    then avg(turnover_proxy) over v end as mean_turnover_proxy_60d,
                count(turnover_proxy) over v as turnover_60d_observations,
                case when count(traded_value_krw) over v = 60 and pos - min(pos) over v = 59
                    then avg(traded_value_krw) over v end as mean_traded_value_60d,
                count(traded_value_krw) over v as traded_value_60d_observations
            from daily where isin is not null and listing_date is not null and spell is not null and pos is not null
            window w as (partition by {fields},corp_code order by pos),
                v as (w rows between 59 preceding and current row)
        ), scores as (
            select d.*,w.* exclude(dt,{fields},corp_code,pos,index_return_1d),
                case when observed_eligible and krx_price_agrees and turnover_proxy is not null
                    then rank() over (partition by d.dt, d.market order by
                       case when observed_eligible and krx_price_agrees then turnover_proxy end nulls last) end
                    as turnover_proxy_rank,
                count(*) filter (where observed_eligible and krx_price_agrees and turnover_proxy is not null)
                    over (partition by d.dt,d.market) as turnover_rank_denominator,
                case when observed_eligible and traded_value_krw is not null then rank() over
                    (partition by d.dt,d.market order by
                        case when observed_eligible then traded_value_krw end nulls last) end as traded_value_rank,
                count(*) filter (where observed_eligible and traded_value_krw is not null)
                    over (partition by d.dt,d.market) as traded_value_rank_denominator
            from daily d left join windows w on d.dt=w.dt and d.market=w.market and d.code=w.code
                and d.isin=w.isin and d.listing_date=w.listing_date and d.spell=w.spell
                and d.corp_code is not distinct from w.corp_code
            where year(d.dt)={year}
        )
        select * exclude(r,index_return_1d), ln(market_cap_krw) as log_market_cap,
            turnover_proxy_rank <= floor(turnover_rank_denominator*0.10) as turnover_bottom_10pct,
            traded_value_rank <= floor(traded_value_rank_denominator*0.10) as traded_value_bottom_10pct,
            case when pos is null then 'missing_index_session'
                 when spell is null or isin is null or listing_date is null then 'unverified_listing_spell'
                 end as beta_missing_reason,
            case when mean_turnover_proxy_60d is null then 'insufficient_contiguous_price_volume' end
                as turnover_missing_reason
        from scores
    """)
    calculate_windows(db, settings, cut, warmup=warmup, adjusted=adjusted, long=False)
    columns = (*CORE, "beta_observations", *(f"momentum_{n}d_observations" for n in settings["market_windows"]))
    replacements = ", ".join(
        f"r.{name}" if name != "beta_observations" else "r.beta_observations::bigint as beta_observations"
        for name in columns)
    db.execute(f"""
        create or replace temp table security_features as
        select d.* exclude (beta_missing_reason), {replacements},
            r.feature_adjusted_price_return_1d,
            case when r.pos is null then d.beta_missing_reason else r.beta_missing_reason end as beta_missing_reason,
            case when r.volatility_60d is null then 'insufficient_contiguous_verified_returns'
                end as volatility_missing_reason
        from security_features d left join feature_windows r using(dt,market,code)
    """)
    db.execute("drop table feature_windows")
