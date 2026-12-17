"""Attach valuation at actual STEP 13 A→B event dates."""

import pandas as pd

from src.analysis.price_map_b4_groups.b4_inputs import peer_median
from src.preprocessing.collect_bps_missing import sql_path

PEER_KEYS = ["dt", "market", "taxonomy_version", "industry_raw", "scope"]


def reference_prices(frame):
    eligible = (
        frame.price_signal_eligible.eq(True) & frame.filing_pit
        & frame.share_class.eq("보통주") & frame.fnguide_pbr.gt(0)
        & frame[PEER_KEYS].notna().all(axis=1) & frame.corp_code.notna()
    )
    peers = frame.loc[eligible]
    peers = peers.loc[~peers.duplicated(["dt", "corp_code"], keep=False)].copy()
    peers["daily_pbr"] = peers.fnguide_pbr
    base = peer_median(peers, PEER_KEYS)
    peers["peer_count"] = base.peers
    peers["reference_pbr"] = base["median"].where(base.peers.ge(5))
    # Establish that the vendor multiple and the per-share value have the same economic basis.
    quote_multiple = peers.krx_close.div(peers.bps_verified_krw.where(peers.bps_verified_krw.gt(0)))
    comparable = peers.krx_close.gt(0) & peers.daily_pbr.sub(quote_multiple).abs().le(
        (quote_multiple.abs() * 0.05).clip(lower=0.01)
    )
    strict = peer_median(peers.loc[comparable], PEER_KEYS)
    peers["verified_peer_count"] = strict.peers
    peers["verified_reference_pbr"] = strict["median"].where(strict.peers.ge(5))
    peers["pbr_discount"] = 1 - peers.fnguide_pbr.div(peers.reference_pbr)
    peers["indicative_recovery_price"] = peers.reference_pbr.mul(
        peers.bps_signal_krw.where(peers.bps_signal_krw.gt(0))
    )
    peers["recovery_target_krw"] = peers.verified_reference_pbr.mul(
        peers.bps_verified_krw.where(peers.bps_verified_krw.gt(0))
    )
    return peers[["dt", "code", "corp_code", "spell_id", "peer_count", "reference_pbr",
                  "verified_peer_count", "verified_reference_pbr", "pbr_discount",
                  "indicative_recovery_price", "recovery_target_krw"]]


def build_map(con, daily, cache, out):
    panel, edges = cache / "panel.parquet", cache / "edges.parquet"
    if not panel.is_file() or not edges.is_file():
        print(f"STEP 13 cache unavailable: {cache}", flush=True)
        return
    con.execute(f"""create temp view map_panel as select * from {sql_path(panel)}""")
    con.execute(f"""create temp view map_edges as
        select src_id, dst_id, lag, validation_status, effect from {sql_path(edges)}""")
    previous = con.sql(f"""select * from {sql_path(daily / '2017.parquet')}
        where price_signal_eligible and dt=(select max(dt) from {sql_path(daily / '2017.parquet')})""").df()
    prior_fields = ["dt", "code", "corp_code", "spell_id", "pbr_discount"]
    con.register("previous_refs", reference_prices(previous)[prior_fields])
    results = []
    columns = """v.fnguide_pbr, v.fnguide_roe_pct, v.bps_signal_krw, v.bps_verified_krw,
                v.bps_source, v.rcept_no, v.period_end, v.available_on, v.missing_reason"""
    for year in range(2018, 2024):
        path = sql_path(daily / f"{year}.parquet")
        previous_path = sql_path(daily / f"{year - 1}.parquet")
        frame = con.sql(f"""select * from {path} where price_signal_eligible""").df()
        refs = reference_prices(frame)
        con.register("references_at_close", refs)
        # Derive candidate membership with the same single-A rule as price_map_stats.pair_days.
        results.append(con.sql(f"""
            with p as (select *, cast(dt as date) as date_key from map_panel where year(dt)={year}),
            prices as (select * from {path}),
            prior_prices as (
                select dt, code, corp_code, spell_id, fnguide_pbr, fnguide_roe_pct, bps_signal_krw from prices
                union all
                select dt, code, corp_code, spell_id, fnguide_pbr, fnguide_roe_pct, bps_signal_krw
                from {previous_path} where dt=(select max(dt) from {previous_path} where vendor_volume>0)
            ),
            all_refs as (
                select dt, code, corp_code, spell_id, pbr_discount from references_at_close
                union all by name
                select * from previous_refs where year(dt)={year-1}
            ), market_days as (
                select dt, lag(dt) over(order by dt) as previous_dt
                from (select distinct dt from {path} where vendor_volume>0 union
                      select max(dt) from {previous_path} where vendor_volume>0)
            )
            select a.date_key as dt, e.src_id, e.dst_id, e.lag, e.validation_status, e.effect,
                a.code as a_code, b.code as b_code, m.previous_dt,
                prior.pbr_discount as prior_b_discount, pp.fnguide_pbr as prior_b_pbr,
                pp.fnguide_roe_pct as prior_b_roe_pct, pp.bps_signal_krw as prior_b_bps,
                {columns}, r.peer_count, r.reference_pbr,
                r.verified_peer_count, r.verified_reference_pbr, r.pbr_discount, r.indicative_recovery_price,
                r.recovery_target_krw, v.krx_close as signal_close_krw,
                case when r.recovery_target_krw is not null and v.krx_close>0
                    then v.krx_close>=r.recovery_target_krw end as already_at_target
            from p a join p b on a.dt=b.dt and a."group"=b."group" and a.corp_code<>b.corp_code
            join map_edges e on e.src_id='DART:'||a.corp_code and e.dst_id='DART:'||b.corp_code
            left join prices v on v.code=b.code and v.dt=b.date_key and v.corp_code=b.corp_code
                and v.spell_id=b.spell_id
            left join references_at_close r on r.code=b.code and r.dt=b.date_key
                and r.corp_code=b.corp_code and r.spell_id=b.spell_id
            left join market_days m on m.dt=b.date_key
            left join all_refs prior on prior.code=b.code and prior.dt=m.previous_dt
                and prior.corp_code=b.corp_code and prior.spell_id=b.spell_id
            left join prior_prices pp on pp.code=b.code and pp.dt=m.previous_dt
                and pp.corp_code=b.corp_code and pp.spell_id=b.spell_id
            where a.a and a.k=1 and b.b_ok
                and isfinite(case e.lag when 1 then b.ar_E3_1 when 2 then b.ar_E3_2 when 3 then b.ar_E3_3 end)
        """).df())
        con.register("previous_refs", refs[prior_fields])
    events = pd.concat(results, ignore_index=True)
    if events.duplicated(["dt", "src_id", "dst_id", "lag"]).any():
        raise ValueError("Duplicate STEP 13 event valuation key")
    events.to_parquet(out / "price_map_event_valuation.parquet", index=False)
