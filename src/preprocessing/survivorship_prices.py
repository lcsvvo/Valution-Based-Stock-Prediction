"""Preserve STEP 77 observations and fill independently identified KRX dates."""

import duckdb
import numpy as np
import pandas as pd

from .survivorship_sources import EQUITY_GROUPS, IDENTITY, KEY, MARKETS, SPELL, SYMBOL_DAY
from .survivorship_sources import classify_exits, dated, krx_month, normalize_code, unique

DAILY = [*KEY, "corp_code", "issuer_available_on", "issuer_verified", "close", "volume", "krx_price_agrees",
         "price_observed", "observed_eligible", "adjusted_price_return", "trading_status", "halt_confirmed",
         "krx_market_cap_krw", "krx_listed_shares", "share_class", "action_types"]
PRICE = ["close", "volume", "turnover_krw", "listed_shares", "market_cap_krw"]
EPISODE = ["market", "code", "listing_date", "delisting_date"]


def expand_official_exits(official, prior, mapped, sessions):
    """Reuse STEP 32's five-session test for a single common-share spell in STEP 10."""
    fields = ["market", "stock_code", "company_name", "delisting_date", "reason"]
    earlier = pd.read_parquet(prior, columns=fields).rename(columns={"stock_code": "code", "company_name": "security_name"})
    earlier = dated(earlier, "delisting_date")
    earlier["code"] = normalize_code(earlier.code)
    keys = ["market", "code", "delisting_date"]
    earlier = unique(earlier.loc[earlier.market.isin(MARKETS) & earlier.delisting_date.between(sessions.min(), sessions.max())], keys)
    earlier = earlier.merge(official[keys].drop_duplicates().assign(already_in_krx=True), on=keys, how="left")
    earlier = earlier.loc[earlier.already_in_krx.isna()].drop(columns="already_in_krx")
    with duckdb.connect(config={"threads": 3, "memory_limit": "1GB"}) as db:
        db.register("prior_exits", earlier[keys])
        db.read_parquet(str(mapped)).create_view("mapping")
        candidates = db.sql("""
            select e.*, s.isin, s.listing_date, s.spell_id, s.share_class, s.security_group, max(s.dt) as last_seen
            from prior_exits e join mapping s using (market,code)
            where s.dt < e.delisting_date and s.listing_date <= s.dt and s.isin is not null and s.spell_id is not null
              and s.share_class is not null group by all
        """).df()
    candidates = dated(candidates, "delisting_date", "listing_date", "last_seen")
    distance = sessions.searchsorted(candidates.delisting_date) - sessions.searchsorted(candidates.last_seen)
    candidates = unique(candidates, keys)
    candidates = candidates.loc[(distance[candidates.index] > 0) & (distance[candidates.index] <= 5)
                                & candidates.share_class.eq("보통주") & candidates.security_group.isin(EQUITY_GROUPS)]
    additions = earlier.merge(candidates[[*keys, "listing_date", "share_class", "security_group"]], on=keys, validate="one_to_one")
    additions = additions.assign(listing_source="STEP05_prior_and_STEP10", reason_source="STEP05_prior",
                                 liq_start=pd.NaT, liq_end=pd.NaT, successor_code=pd.NA)
    return pd.concat([official, classify_exits(additions)], ignore_index=True)


def price_files(paths, year, cache):
    return [paths[year, "daily"], cache / f"krx_{year}.parquet"]


def stage_quotes(paths, years, cache):
    spans = []
    listing = []
    for year in years:
        print(f"STEP05: {year}", flush=True)
        path = cache / f"krx_{year}.parquet"
        if not path.exists():
            parts = [krx_month(paths[year, month, market, "securities"], paths[year, month, market, "quotes"])
                     for month in range(1, 13) for market in MARKETS]
            rows = pd.concat(parts, ignore_index=True)
            if not rows.dt.dt.year.eq(year).all() or rows.duplicated(SYMBOL_DAY).any():
                raise ValueError(f"Invalid KRX year or repeated date, market and code in {year}")
            temporary = path.with_suffix(".tmp")
            rows.to_parquet(temporary, compression="zstd", index=False)
            temporary.replace(path)
        else:
            rows = pd.read_parquet(path, columns=["dt", *IDENTITY, "security_name"])
        rows = rows.rename(columns={"dt": "date"})
        spans.append(rows.sort_values("date").groupby(IDENTITY, as_index=False).agg(
            first_observed=("date", "min"), last_observed=("date", "max"), security_name=("security_name", "last")))
        listing.append(dated(pd.read_parquet(paths[year, "listing_history"]), "listing_date", "first_observed",
                             "last_observed"))
    observed = pd.concat(spans).sort_values("last_observed").groupby(IDENTITY, as_index=False).agg(
        first_observed=("first_observed", "min"), last_observed=("last_observed", "max"), security_name=("security_name", "last"))
    official = pd.concat(listing).groupby(SPELL, as_index=False).agg(
        existing_first=("first_observed", "min"), existing_last=("last_observed", "max"), share_class=("share_class", "last"))
    matched = observed.merge(official, on=IDENTITY, how="left", validate="one_to_many")
    matched["multi_spell"] = matched.duplicated(IDENTITY, keep=False)
    matched["spell"] = matched.spell.fillna("krx")
    matched["share_class"] = "보통주"
    matched["first_observed"] = matched.first_observed.where(~matched.multi_spell, matched.existing_first)
    matched["last_observed"] = matched.last_observed.where(~matched.multi_spell, matched.existing_last)
    return matched


def link_exits(official, spells):
    identity = ["market", "code", "listing_date"]
    exits = official.reset_index(drop=True).reset_index(names="exit_id")
    candidates = exits[["exit_id", *identity, "delisting_date"]].merge(
        spells[[*SPELL, "last_observed", "first_observed"]], on=identity, validate="many_to_many")
    candidates = candidates.loc[candidates.first_observed.lt(candidates.delisting_date)
                                & candidates.last_observed.le(candidates.delisting_date)]
    links = unique(candidates, ["exit_id"])
    links = unique(links, SPELL)
    result = exits.merge(links[["exit_id", "isin", "spell"]], on="exit_id", how="left", validate="one_to_one")
    result["exit_identity"] = np.select([result.spell.notna(), result.exit_id.isin(candidates.exit_id)],
                                        ["linked", "ambiguous"], default="no_exact_listing")
    return result


def integrate_prices(base, krx, supplements, registry, exits, calendar):
    base = dated(base, "dt", "listing_date", "issuer_available_on")
    base = base.loc[base.share_class.eq("보통주") & base[SPELL].notna().all(axis=1) & base.dt.ge(base.listing_date)].copy()
    if base.duplicated(KEY).any():
        raise ValueError("STEP77 common-share listing-spell/date is repeated")
    estimated = registry.loc[~registry.multi_spell, SPELL]
    krx = krx.merge(estimated, on=IDENTITY, how="left", validate="many_to_one")
    exact = base[KEY].rename(columns={"spell": "baseline_spell"})
    krx = krx.merge(unique(exact, ["dt", *IDENTITY]), on=["dt", *IDENTITY], how="left", validate="one_to_one")
    krx["spell"] = krx.baseline_spell.fillna(krx.spell)
    krx = krx.dropna(subset=SPELL).drop(columns="baseline_spell")
    # Supplement observations are permitted only for the same confirmed identity and dated securities row.
    supplements = dated(supplements.rename(columns={"stock_code": "code", "close_krw": "supp_close",
                         "volume_shares": "supp_volume"}), "dt", "listing_date", "delisting_date")
    supplements = supplements.loc[supplements.dt.lt(supplements.delisting_date), ["dt", *IDENTITY, "supp_close", "supp_volume"]]
    krx = krx.merge(unique(supplements, ["dt", *IDENTITY]), on=["dt", *IDENTITY], how="left", validate="one_to_one")
    supplement_price = krx.close.isna() & krx.supp_close.gt(0) & krx.supp_volume.gt(0)
    krx["close"] = krx.close.where(~supplement_price, krx.supp_close)
    krx["volume"] = krx.volume.where(~supplement_price, krx.supp_volume)
    krx["price_source"] = np.select([supplement_price, krx.close.gt(0)], ["STEP77_supplement", "STEP05_KRX"],
                                     default="missing_quote")
    krx = krx.drop(columns=["supp_close", "supp_volume"])
    matched = base.merge(krx[[*KEY, *PRICE, "reference_krw", "krx_reported_return", "price_source"]],
                         on=KEY, how="left", suffixes=("", "_krx"), validate="one_to_one")
    same_close = matched.close.eq(matched.close_krx) & matched.close.gt(0)
    matched["turnover_krw"] = matched.turnover_krw.where(same_close)
    matched["listed_shares"] = matched.krx_listed_shares.fillna(matched.listed_shares.where(same_close))
    matched["market_cap_krw"] = matched.krx_market_cap_krw.fillna(matched.market_cap_krw.where(same_close))
    matched["price_source"] = "STEP77"
    matched = matched.drop(columns=["close_krx", "volume_krx"])
    occupied = base[SYMBOL_DAY].drop_duplicates().assign(occupied=True)
    added = krx.merge(occupied, on=SYMBOL_DAY, how="left", validate="one_to_one")
    added = added.loc[added.occupied.isna()].drop(columns="occupied").copy()
    added["price_observed"] = added.close.gt(0)
    added["krx_price_agrees"] = added.price_observed
    added["observed_eligible"] = added.price_observed & added.volume.gt(0)
    added["trading_status"] = np.select([added.observed_eligible, added.price_observed & added.volume.eq(0)],
                                        ["observed", "zero_volume_unverified_halt"], default="missing_quote")
    combined = pd.concat([matched, added], ignore_index=True)
    boundary = exits.dropna(subset=SPELL)[[*SPELL, "delisting_date", "liq_start", "liq_end"]]
    combined = combined.merge(boundary, on=SPELL, how="left", validate="many_to_one")
    combined = combined.loc[combined.delisting_date.isna() | combined.dt.lt(combined.delisting_date)].copy()
    liquidation = combined.dt.between(combined.liq_start, combined.liq_end)
    combined.loc[liquidation, "trading_status"] = "liquidation"
    combined.loc[liquidation, "observed_eligible"] = False
    combined = combined.merge(calendar[["dt", "market", "pos"]], on=["dt", "market"], how="inner", validate="many_to_one")
    combined["turnover_ratio"] = combined.volume.div(combined.listed_shares.where(combined.listed_shares.gt(0)))
    return combined


def adjusted_returns(rows):
    """Derive ordinary KRX returns only when the price basis and adjacent session agree."""
    rows = rows.sort_values([*SPELL, "pos"]).copy()
    previous = rows.groupby(SPELL, sort=False)[["pos", "close", "volume", "listed_shares", "trading_status"]].shift()
    ordinary = (rows.pos.sub(previous.pos).eq(1) & rows.close.gt(0) & rows.volume.gt(0) & previous.volume.gt(0)
                & rows.listed_shares.gt(0) & rows.listed_shares.eq(previous.listed_shares)
                & rows.reference_krw.eq(previous.close) & previous.trading_status.ne("liquidation"))
    computed = rows.close.div(rows.reference_krw.where(rows.reference_krw.gt(0))).sub(1)
    valid = (rows.price_source.eq("STEP05_KRX") & rows.observed_eligible.fillna(False) & ordinary
             & computed.sub(rows.krx_reported_return).abs().le(.00011))
    rows.loc[valid, "adjusted_price_return"] = computed[valid]
    return rows
