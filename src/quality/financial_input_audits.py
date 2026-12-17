"""Independent evidence checks used by the financial research input build."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.preprocessing.event_values import append_event_evidence_review, resume_price_evidence
from src.quality.financial_input_linkage import KEY, MARKET_KEY, dates, require_keys

PR12_REF = "5e59a4a7010be675438ada8b0210a1e036109a36"
PR12_DATA = "data/processed/07_integrated_data_validation"
PR12_OUTPUT = "outputs/07_integrated_data_validation/tables"
QUOTE_RUN = Path("data/processed/05_data_collection/run_20261204_190320_742594")
SECURITY_RUN = Path("data/processed/05_data_collection/run_20261206_012336/historical_securities")
PATCH_DAYS = {"KOSDAQ": ["2013-07-26"], "KOSPI": ["2016-03-14", "2024-05-13"]}
DATE_PATCH = {pd.Timestamp(date): market for market, values in PATCH_DAYS.items() for date in values}


def pr12_csv(root, path, **kwargs):
    content = subprocess.check_output(["git", "show", f"{PR12_REF}:{path}"], cwd=root)
    return pd.read_csv(BytesIO(content), encoding="utf-8-sig", **kwargs)


def normalized_keys(frame):
    p = frame.rename(columns={"stock_code": "code", "date": "dt"})
    p["code"] = p["code"].astype("str")
    p["market"] = p["market"].astype("str")
    p["dt"] = dates(p["dt"])
    return p


def monthly_sources(root, directory, year, columns, *, months=range(1, 13)):
    paths = [root / directory / f"{market}_{year}_{month:02d}.parquet"
             for market in ("kospi", "kosdaq") for month in months]
    frames = []
    for path in paths:
        with path.open("rb") as source:
            if source.read(4) != b"PAR1":
                raise ValueError(f"Missing materialized Parquet input: {path.relative_to(root)}")
        frames.append(pd.read_parquet(path, columns=columns))
    return normalized_keys(pd.concat(frames, ignore_index=True))


def securities(root, year, months=range(1, 13)):
    x = monthly_sources(root, SECURITY_RUN, year, [
        "market", "stock_code", "date", "isin", "listing_date", "security_group", "share_class",
        "flag_join_excluded",
    ], months=months)
    valid = x.loc[~x["flag_join_excluded"].fillna(True)].dropna(subset=MARKET_KEY + ["isin"]).copy()
    valid["listing_date"] = pd.to_datetime(valid["listing_date"], format="%Y%m%d", errors="coerce")
    valid = valid.dropna(subset=["listing_date"])
    valid = valid.loc[~valid.duplicated(MARKET_KEY, keep=False)
                      & ~valid.duplicated(["dt", "isin"], keep=False)]
    return valid.drop(columns="flag_join_excluded"), len(x) - len(valid)


def compatible_quotes(root, year):
    x = monthly_sources(root, QUOTE_RUN / "krx_quotes", year, [
        "market", "stock_code", "date", "close", "volume", "raw_cmpprevdd_prc",
        "raw_fluc_rt", "price_basis", "flag_unusual_value", "flag_join_excluded",
    ])
    valid = x.loc[~x["flag_join_excluded"].fillna(True)].dropna(subset=MARKET_KEY)
    valid = valid.loc[~valid.duplicated(MARKET_KEY, keep=False)].copy()
    require_keys(valid, MARKET_KEY, "KRX quotes")
    valid["krx_change"] = pd.to_numeric(valid.pop("raw_cmpprevdd_prc").str.replace(",", ""), errors="coerce")
    valid["krx_change_pct"] = pd.to_numeric(valid.pop("raw_fluc_rt").str.replace(",", ""), errors="coerce")
    return valid.rename(columns={"close": "krx_close", "volume": "krx_volume"}), len(x) - len(valid)


def market_index_returns(root, calendar):
    """Read the KRX close series and PR #23's adjudication of conflicting closes."""
    path = root / QUOTE_RUN / "prior/market_indices.parquet"
    index = pd.read_parquet(path, columns=["date", "market", "close"]).rename(columns={"date": "dt"})
    index["dt"] = dates(index["dt"])
    require_keys(index, ["market", "dt"], "KRX market indices")
    evidence = pd.read_csv(root / "data/processed/06_market_data_validation/krx_index_disagreements.csv",
                           usecols=["market", "date", "krx_api_close"]).rename(columns={"date": "dt"})
    evidence["dt"] = dates(evidence["dt"])
    matched = evidence.merge(index, on=["market", "dt"], how="left", validate="one_to_one")
    if not matched["close"].eq(matched["krx_api_close"]).all():
        raise ValueError("Market index closes differ from PR #23 official reference")
    i = index.sort_values(["market", "dt"]).copy()
    if (~i["close"].gt(0)).any() or any(
        not pd.DatetimeIndex(g["dt"]).equals(calendar) for _, g in i.groupby("market")
    ):
        raise ValueError("Market index dates or close do not match the validated session calendar")
    i["market_index_return"] = i["close"].div(i.groupby("market")["close"].shift()).sub(1)
    return i[["market", "dt", "market_index_return"]]


def patch_review(root, daily, anomaly):
    parts = []
    for day, market in sorted(DATE_PATCH.items()):
        filename = f"{market.lower()}_{day:%Y_%m}.parquet"
        cols = ["market", "stock_code", "date", "open", "high", "low", "close", "volume", "turnover_krw",
                "raw_fluc_rt", "flag_unusual_value", "flag_join_excluded"]
        x = normalized_keys(pd.read_parquet(root / QUOTE_RUN / "krx_quotes" / filename, columns=cols))
        x = x[x["dt"].eq(day)]
        require_keys(x, MARKET_KEY, "PR #20 recovered day")
        x = x.rename(columns={"close": "krx_close", "volume": "krx_volume"})
        x = x.merge(daily[MARKET_KEY + ["close", "volume", "base"]], on=MARKET_KEY, how="left",
                    validate="one_to_one", indicator="daily_key")
        x = x.merge(anomaly[KEY + ["legacy_anomaly"]], on=KEY, how="left", validate="one_to_one")
        x["legacy_anomaly"] = x["legacy_anomaly"].fillna(False) & x["daily_key"].eq("both")
        x["close_match"] = x["close"].eq(x["krx_close"]).where(x["close"].notna())
        x["volume_match"] = x["volume"].eq(x["krx_volume"]).where(x["volume"].notna())
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def review_resumptions(root, daily, legacy, halt_history):
    """Recompute PR #12 event statuses with this run's observed closes and spells."""
    p = legacy.merge(daily[KEY + ["spell_id"]], on=KEY, how="left", validate="one_to_one")
    p["spell_id"] = p["spell_id"].astype("int64")
    observed = resume_price_evidence(daily[KEY + ["spell_id", "volume", "close"]], p)
    official = pr12_csv(root, f"{PR12_DATA}/corporate_evidence.csv", dtype={"code": "str"})
    reported = pr12_csv(root, f"{PR12_OUTPUT}/event_verification.csv", dtype={"code": "str"})
    events = reported.loc[reported.scope.eq("resume")].copy()
    events["event_date"] = dates(events["event_date"])
    reviewed = append_event_evidence_review(events, observed, official, halt_history)
    # The reported audit is the reference only. Values below come from this run.
    obs_cols = ["last_positive_volume_date", "last_positive_volume_close", "halted_quote_changed",
                "unchanged_original_holding_return"]
    prices = observed[KEY + ["in_universe", "spell_id", "close", "halt_episode_id", "halt_reason", *obs_cols]]
    prices = prices.rename(columns={"dt": "event_date", "close": "observed_trade_price"})
    joined = reviewed.drop(columns=["observed_trade_price", *obs_cols]).merge(
        prices,
        on=["code", "event_date"], validate="one_to_one",
    )
    actual = daily[KEY + ["volume"]].rename(columns={"dt": "event_date"})
    joined = joined.merge(actual, on=["code", "event_date"], validate="one_to_one")
    joined["observed_trade_price"] = joined["observed_trade_price"].where(joined["volume"].gt(0))
    return joined.merge(
        events[["code", "event_date", "holder_return_use"]].rename(
            columns={"holder_return_use": "pr12_holder_return_use"}),
        on=["code", "event_date"], validate="one_to_one",
    )


def price_quality(panel):
    """Compare quoted definitions without replacing any provider price."""
    p = panel
    quoted = p["krx_close"].notna()
    comparable = quoted & p["price_basis"].eq("krx_unadjusted") & p["krx_volume"].gt(0) & p["volume"].gt(0)
    close_conflict = comparable & p["close"].gt(0) & p["krx_close"].gt(0) & p["close"].ne(p["krx_close"])
    implied_base = p["krx_close"] - p["krx_change"]
    return pd.DataFrame({
        "quote_linked": quoted,
        "close_conflict": close_conflict,
        "volume_conflict": comparable & p["volume"].ne(p["krx_volume"]),
        "base_comparable": comparable & implied_base.gt(0) & p["base"].gt(0),
        "base_difference": p["base"] - implied_base,
        "return_pct_difference": p["r_raw"].mul(100) - p["krx_change_pct"],
    }, index=p.index)
