"""Attach dated KRX classifications to verified security spells in the expanded sample."""

import pandas as pd

from src.preprocessing.filing_availability import next_session


KEYS = ["dt", "market", "code"]
SPELL = ["market", "code", "isin", "listing_date"]
CLASSIFICATION = ["industry_raw", "taxonomy_version"]
SNAPSHOTS = ["data/processed/industry_2013_rebuild/industry_panel_v2.parquet",
             "data/processed/industry/industry_panel_v2.parquet"]
PRICES = "data/processed/krx_bps_pbr_yearly"
CALENDAR = "data/processed/05_data_collection/run_20261204_190320_742594/prior/calendar.parquet"


def link_industry(targets, snapshots, lag_days):
    """Use only the latest snapshot on the same registered spell by the signal cutoff."""
    columns = [*SPELL, "industry_date", "industry_available_on", *CLASSIFICATION]
    out = [*KEYS, "industry_date", "industry_available_on", *CLASSIFICATION]
    if targets.empty or snapshots.empty:
        return pd.DataFrame(columns=out)
    targets = targets[KEYS + ["isin", "listing_date"]].dropna().copy()
    snapshots = snapshots[columns].dropna().copy()
    for frame in (targets, snapshots):
        frame["listing_date"] = pd.to_datetime(frame.listing_date).astype("datetime64[ns]")
        frame[["market", "code", "isin"]] = frame[["market", "code", "isin"]].astype("string")
    for field in ("industry_date", "industry_available_on"):
        snapshots[field] = pd.to_datetime(snapshots[field]).astype("datetime64[ns]")
    good = (snapshots.listing_date.le(snapshots.industry_date)
            & snapshots.industry_date.lt(snapshots.industry_available_on))
    snapshots = snapshots.loc[good].drop_duplicates().drop_duplicates([*SPELL, "industry_available_on"], keep=False)
    targets["cutoff"] = pd.to_datetime(targets.dt).astype("datetime64[ns]") - pd.Timedelta(days=lag_days)
    joined = pd.merge_asof(targets.sort_values("cutoff"), snapshots.sort_values("industry_available_on"),
                           left_on="cutoff", right_on="industry_available_on", by=SPELL,
                           direction="backward", tolerance=pd.Timedelta(days=100))
    return joined.loc[joined.industry_raw.notna(), out].reset_index(drop=True)


def panel_proven_industry_links(root, panel, targets, lag_days):
    """Prove snapshot identity with the verified panel spell's same-day close.

    The KRX yearly price files lack most delisted securities. A snapshot on a panel
    signal date whose close equals that spell's close is attached to the same spell.
    """
    calendar = root / CALENDAR
    fields = ["date", "market", "stock_code", "close", *CLASSIFICATION]
    industry = pd.concat([pd.read_parquet(root / name, columns=fields) for name in SNAPSHOTS], ignore_index=True)
    industry = industry.loc[industry.stock_code.isin(targets.code)].dropna(subset=fields)
    industry["date"] = pd.to_datetime(industry.date).astype("datetime64[ns]")
    industry = industry.drop_duplicates().drop_duplicates(["date", "market", "stock_code"], keep=False)
    industry = industry.rename(columns={"date": "dt", "stock_code": "code"})
    industry["close"] = pd.to_numeric(industry.close, errors="coerce")
    spells = panel[[*KEYS, "close", "isin", "listing_date"]].copy()
    spells["close"] = pd.to_numeric(spells.close, errors="coerce")
    rows = industry.merge(spells, on=[*KEYS, "close"], how="inner", validate="one_to_one")
    rows = rows.rename(columns={"dt": "industry_date"})
    days = pd.read_parquet(calendar, columns=["date", "is_session"])
    rows["industry_available_on"] = next_session(rows.industry_date, days.loc[days.is_session, "date"].drop_duplicates())
    return link_industry(targets, rows, lag_days), [*(root / name for name in SNAPSHOTS), calendar]


def continuity_industry_links(root, targets, lag_days, before):
    """Attach pre-panel snapshots to a spell already listed on the snapshot date.

    No dated ISIN price exists locally before the panel starts. One listing spell is
    continuous and a code is held by one listed security at a time, so a same-market,
    same-code snapshot after the spell's listing date belongs to that spell.
    """
    calendar = root / CALENDAR
    fields = ["date", "market", "stock_code", "close", *CLASSIFICATION]
    industry = pd.concat([pd.read_parquet(root / name, columns=fields) for name in SNAPSHOTS], ignore_index=True)
    industry = industry.loc[industry.stock_code.isin(targets.code)].dropna(subset=fields)
    industry["date"] = pd.to_datetime(industry.date).astype("datetime64[ns]")
    industry = industry.loc[industry.date.lt(before) & pd.to_numeric(industry.close, errors="coerce").gt(0)]
    industry = industry.drop_duplicates().drop_duplicates(["date", "market", "stock_code"], keep=False)
    spells = targets[SPELL].drop_duplicates()
    spells["listing_date"] = pd.to_datetime(spells.listing_date).astype("datetime64[ns]")
    rows = industry.rename(columns={"date": "industry_date", "stock_code": "code"}).merge(
        spells, on=["market", "code"], how="inner")
    rows = rows.loc[rows.listing_date.le(rows.industry_date)]
    rows = rows.loc[~rows.duplicated(["industry_date", "market", "code"], keep=False)]
    days = pd.read_parquet(calendar, columns=["date", "is_session"])
    rows["industry_available_on"] = next_session(rows.industry_date, days.loc[days.is_session, "date"].drop_duplicates())
    return link_industry(targets, rows, lag_days), [*(root / name for name in SNAPSHOTS), calendar]


def local_industry_links(root, targets, lag_days):
    """Establish snapshot identity with both same-day KRX price and listing-spell evidence."""
    paths = [root / name for name in SNAPSHOTS]
    calendar = root / CALENDAR
    if not all(p.is_file() for p in [*paths, calendar]):
        raise FileNotFoundError("Materialized KRX snapshot and session files are needed for the expanded cohort")
    fields = ["date", "market", "stock_code", "close", *CLASSIFICATION]
    industry = pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)
    industry = industry.loc[industry.stock_code.isin(targets.code)].dropna(subset=fields)
    industry["date"] = pd.to_datetime(industry.date).astype("datetime64[ns]")
    industry = industry.loc[industry.date.lt(targets.dt.max())]
    keys = ["date", "market", "stock_code"]
    industry = industry.drop_duplicates().drop_duplicates(keys, keep=False)
    ranges, prices = [], []
    for year, rows in industry.groupby(industry.date.dt.year):
        price_path = root / PRICES / f"krx_bps_pbr_{year}.parquet"
        if not price_path.is_file():
            continue
        keys_and_price = [*keys, "close"]
        date_strings = rows.date.dt.strftime("%Y%m%d").unique().tolist()
        proven = pd.read_parquet(price_path, columns=[*keys_and_price, "isin", "listing_date"],
                                 filters=[("date", "in", date_strings)])
        for field in ("date", "listing_date"):
            proven[field] = pd.to_datetime(proven[field], format="%Y%m%d", errors="coerce").astype("datetime64[ns]")
        proven["close"] = pd.to_numeric(proven.close, errors="coerce")
        proven = proven.dropna(subset=["listing_date", "isin", "close"]).drop_duplicates().drop_duplicates(keys, keep=False)
        prices.append(rows.merge(proven, on=keys_and_price, validate="one_to_one"))
        ranges.append(price_path)
    if not prices:
        return link_industry(targets, pd.DataFrame(), lag_days), [*paths, calendar]
    rows = pd.concat(prices, ignore_index=True).rename(columns={"date": "industry_date", "stock_code": "code"})
    days = pd.read_parquet(calendar, columns=["date", "is_session"])
    rows["industry_available_on"] = next_session(rows.industry_date, days.loc[days.is_session, "date"].drop_duplicates())
    return link_industry(targets, rows, lag_days), [*paths, calendar, *ranges]
