"""Point-in-time trailing features on dated KRX security identities."""

KEY = ("dt", "market", "code")
IDENTITY = ("market", "code", "isin", "listing_date")
MOMENTUM_WINDOWS = (20, 60, 120, 252, 756)
MOMENTUM = (*(f"momentum_{size}d" for size in MOMENTUM_WINDOWS), "momentum_252d_skip20")
METRICS = ("beta_252d", *MOMENTUM, "volatility_60d", "daily_realized_volatility")
CORE = ("beta_252d", *MOMENTUM[:3], "volatility_60d", "daily_realized_volatility")
OBSERVATIONS = ("beta_observations", *(f"{name}_observations" for name in MOMENTUM))
PANEL_FIELDS = (*METRICS, "beta_observations", "beta_missing_reason")
MARKET_VARIANCE_FLOOR = 1e-12


def skip20_momentum_sql(contiguous, frame):
    return f"""
        case when {contiguous}
            and min(pos) over {frame}=pos-251 and max(pos) over {frame}=pos-20
            then exp(sum(log_r) over {frame})-1 end as momentum_252d_skip20
    """


def volatility_60d_sql():
    return """
        case when count(r) over v=60 and pos-min(pos) over v=59
            then stddev_samp(r) over v end as volatility_60d
    """


def add_krx_warmup(db, quotes, securities, actions):
    """Use dated exchange quotes and listings to qualify pre-2014 history."""
    for name, paths in (("warmup_quotes", quotes), ("warmup_listings", securities),
                        ("warmup_actions", actions)):
        db.read_parquet([str(p) for p in paths]).create_view(name, replace=True)
    db.execute("""
        create or replace temp view krx_warmup as
        with listings as (
            select market, stock_code as code, date::date as dt, isin,
                try_strptime(listing_date, '%Y%m%d')::date as listing_date,
                try_cast(par_value_raw as double) as par_value
            from warmup_listings
            where not flag_invalid_key and not flag_duplicate_key and not flag_date_mismatch
            qualify count(*) over (partition by market, stock_code, date)=1
        ), quotes as (
            select market, stock_code as code, date::date as dt, close__krx::double as close,
                volume__krx::double as volume, listed_shares__krx::double as shares
            from warmup_quotes
            where krx_present and not flag_invalid_numeric__krx
            qualify count(*) over (partition by market, stock_code, date)=1
        )
        select dt, market, code, isin, listing_date, 'krx_warmup'::varchar as spell,
            null::varchar as corp_code, close, volume, shares, par_value, null::double as base,
            close>0 and isfinite(close) as verified_close, false as halted,
            exists (select 1 from warmup_actions a where upper(a.market)=q.market and a.stock_code=q.code
                and a.announced_listing_date::date=q.dt) as corporate_action, null::double as adjusted_return,
            true as warmup, false as official_identity, null::double as official_return,
            null::double as official_reference
        from quotes q join listings using (dt,market,code)
        where dt<date '2014-01-01' and listing_date<=dt and isin is not null
    """)


def calculate_windows(db, settings, cut, market=None, warmup=False, adjusted=None, long=True, official=False,
                      verified_pauses=False):
    """Read price_input/exchange_sessions and materialize feature_windows."""
    if adjusted is not None:
        db.read_parquet(str(adjusted)).create_view("validated_adjustments", replace=True)
        db.execute("""
            create or replace temp view candidate_adjustments as
            select dt::date as dt, code, r
            from validated_adjustments
            where return_type='price_return_ex_dividend' and isfinite(r) and r > -1
            qualify count(*) over (partition by dt,code)=1
        """)
    else:
        db.execute("""create or replace temp view candidate_adjustments as
            select null::date dt, null::varchar code, null::double r where false""")
    key = ", ".join(KEY)
    identity = ", ".join(IDENTITY)
    source_identity = ", ".join(f"s.{column}" for column in IDENTITY)
    if market not in (None, "KOSPI", "KOSDAQ"):
        raise ValueError("Unknown KRX market")
    if verified_pauses and not official:
        raise ValueError("Verified pauses require dated KRX observations")
    market_filter = f" and market='{market}'" if market else ""
    warmup_union = f"union all select * from krx_warmup where true{market_filter}" if warmup else ""
    history = f"""
        select dt, market, code, isin, listing_date, spell, corp_code, close, volume,
            krx_listed_shares::double as shares, null::double as par_value, base,
            price_observed and krx_price_agrees as verified_close,
            (coalesce(halt_confirmed,false) or trading_status='official_halt') as halted,
            coalesce(corporate_action,false) as corporate_action,
            case when consecutive_price and isfinite(adjusted_price_return)
                  and adjusted_price_return > -1 then adjusted_price_return end as adjusted_return,
            false as warmup, false as official_identity, null::double as official_return,
            null::double as official_reference
        from price_input where dt<=date '{cut:%Y-%m-%d}'{market_filter}
        {warmup_union}
    """
    if official:
        history = f"""select * from feature_price_history
            where dt<=date '{cut:%Y-%m-%d}'{market_filter}"""
    beta_window, beta_min = int(settings["beta_window"]), int(settings["beta_min_pairs"])
    momentum = []
    windows = (*settings["market_windows"], 252, 756) if long else settings["market_windows"]
    for size in dict.fromkeys(windows):
        frame = f"(w rows between {size - 1} preceding and current row)"
        contiguous = f"count(log_r) over {frame}={size}"
        if verified_pauses:
            contiguous = f"""({contiguous} or (r is not null and lag(traded_anchor,{size}) over w
                and count(*) filter (where log_r is not null or verified_flat_session) over {frame}={size}))"""
        momentum.append(f"""
            case when {contiguous} and pos-min(pos) over {frame}={size - 1}
                then exp(sum(log_r) over {frame})-1 end as momentum_{size}d,
            count(log_r) over {frame} as momentum_{size}d_observations
        """)
    if long:
        frame = "(w rows between 251 preceding and 20 preceding)"
        contiguous = f"count(log_r) over {frame}=232"
        if verified_pauses:
            contiguous = f"""({contiguous} or (lag(traded_anchor,20) over w and lag(traded_anchor,252) over w
                and count(*) filter (where log_r is not null or verified_flat_session) over {frame}=232))"""
        momentum.append(f"""
            {skip20_momentum_sql(contiguous, frame)},
            count(log_r) over {frame} as momentum_252d_skip20_observations
        """)
    db.execute(f"""
        create or replace temp table feature_windows as
        with source as ({history}), dated as (
            select s.*, i.pos, i.index_return_1d, i.pos-l.pos as listing_age_sessions,
                last_value(corp_code ignore nulls) over
                    (x rows between unbounded preceding and 1 preceding) as prior_known_issuer,
                last_value(spell ignore nulls) over
                    (x rows between unbounded preceding and 1 preceding) as prior_spell,
                last_value(case when spell is not null then year(s.dt) end ignore nulls) over
                    (x rows between unbounded preceding and 1 preceding) as prior_year,
                lag(warmup) over x as prior_warmup,
                lag(official_identity) over x as prior_official_identity,
                lag(isin) over ticker as prior_ticker_isin,
                lag(listing_date) over ticker as prior_ticker_listing
            from source s join exchange_sessions i using (market,dt)
            left join exchange_sessions l on l.market=s.market and l.dt=s.listing_date
            where isin is not null and listing_date<=s.dt and (spell is not null or official_identity)
            window x as (partition by {source_identity} order by i.pos),
                ticker as (partition by s.market,s.code order by i.pos)
        ), segmented as (
            select *, sum(case when (corp_code is not null and prior_known_issuer is not null
                          and corp_code<>prior_known_issuer)
                       or isin<>prior_ticker_isin or listing_date<>prior_ticker_listing
                       or (spell<>prior_spell and not (prior_warmup and not warmup)
                           and not (official_identity and coalesce(prior_official_identity,false))
                           and not (prior_year<={int(settings["development"][1])}
                                    and year(dt)>{int(settings["development"][1])}))
                       then 1 else 0 end) over
                       (partition by {identity} order by pos rows unbounded preceding) as segment
            from dated
        ), lagged as (
            select *, lag(pos) over h as prev_pos, lag(close) over h as prev_close,
                lag(verified_close) over h as prev_verified_close,
                lag(shares) over h as prev_shares, lag(par_value) over h as prev_par
            from segmented
            window h as (partition by {identity}, segment order by pos)
        ), evidence as (
            select l.*, a.r as listed_adjustment,
                coalesce(verified_close and volume>0 and not halted and prev_verified_close
                    and prev_pos=pos-1,false) as usable_session,
                coalesce(verified_close and volume>0 and not halted,false) as traded_anchor,
                coalesce(official_identity and prior_official_identity and verified_close
                    and prev_verified_close and prev_pos=pos-1 and volume=0 and not corporate_action
                    and close=prev_close and official_reference=prev_close
                    and shares>0 and shares=prev_shares and (not warmup or par_value=prev_par),false)
                    as verified_flat_session,
                case when official_return is not null and ((not corporate_action
                        and official_reference=prev_close and shares=prev_shares
                        and (not warmup or par_value=prev_par))
                      or (not warmup and base=official_reference and
                          (corporate_action or ({str(verified_pauses).lower()} and prior_official_identity))))
                    then official_return end as verified_krx_return
            from lagged l left join candidate_adjustments a using(dt,code)
        ), returns as (
            select e.*, case when not usable_session then null
                when adjusted_return is not null then adjusted_return
                when verified_krx_return is not null then verified_krx_return
                when not warmup and listed_adjustment is not null
                       and (official_reference is null or official_reference=base) and
                       ((not corporate_action and base=prev_close and shares=prev_shares
                         and abs(listed_adjustment-(close/prev_close-1))<=1e-6)
                       or (corporate_action and base>0 and abs(listed_adjustment-(close/base-1))<=1e-6))
                    then listed_adjustment
                when not warmup and not corporate_action and base=prev_close and shares=prev_shares
                       and (official_reference is null or official_reference=base)
                    then close/prev_close-1
                when warmup and not official_identity and not corporate_action
                       and shares=prev_shares and par_value=prev_par
                       and abs(close/prev_close-1)<=0.15
                    then close/prev_close-1
                end as r
            from evidence e
        ), logs as (
            select *, ln(1+r) as log_r from returns
        ), rolling as (
            select {key}, isin, listing_date, pos, listing_age_sessions, index_return_1d, official_identity,
                r as feature_adjusted_price_return_1d,
                adjusted_return as prior_adjusted_price_return_1d,
                usable_session and adjusted_return is null and verified_krx_return is not null as krx_return_used,
                verified_flat_session,
                {", ".join(momentum)},
                {volatility_60d_sql()},
                abs(r) as daily_realized_volatility,
                regr_count(r,index_return_1d) over b as beta_observations,
                count(r) over b as beta_stock_observations,
                count(*) over b as beta_listing_sessions,
                var_pop(index_return_1d) filter (where r is not null) over b as beta_market_variance,
                regr_slope(r,index_return_1d) over b as slope
            from logs
            window w as (partition by {identity}, segment order by pos),
                v as (w rows between 59 preceding and current row),
                b as (w range between {beta_window - 1} preceding and current row)
        )
        select * exclude(slope), case when beta_observations>={beta_min}
                   and beta_market_variance>={MARKET_VARIANCE_FLOOR} then slope end as beta_252d,
            case when beta_listing_sessions<{beta_min} then 'insufficient_listing_history'
                 when beta_stock_observations<{beta_min} then 'insufficient_verified_stock_returns'
                 when beta_observations<{beta_min} then 'insufficient_index_return_matches'
                 when beta_market_variance is null or beta_market_variance<{MARKET_VARIANCE_FLOOR}
                      then 'near_zero_market_variance' end as beta_missing_reason
        from rolling
    """)
