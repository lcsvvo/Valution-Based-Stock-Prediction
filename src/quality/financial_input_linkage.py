"""Point-in-time joins and observable trading states for the development panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["code", "dt"]
MARKET_KEY = ["market", *KEY]
INDUSTRY_KEY = ["market", "code", "isin", "listing_date", "spell_id"]


def dates(values):
    return pd.to_datetime(values).astype("datetime64[ns]")


def require_keys(frame, keys, label):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{label}: missing or duplicate key {keys}")


def apply_historical_market(panel, securities, quotes):
    """Use KRX's dated market when identity and both trading fields corroborate it."""
    reference = securities[MARKET_KEY + ["isin"]].merge(
        quotes[MARKET_KEY + ["krx_close", "krx_volume"]], on=MARKET_KEY, validate="one_to_one",
    )
    reference = reference.loc[reference["isin"].notna() & ~reference.duplicated(KEY, keep=False)]
    reference = reference.rename(columns={"market": "krx_market"}).drop(columns="isin")
    p = panel.merge(reference, on=KEY, how="left", validate="one_to_one")
    differs = p["krx_market"].notna() & p["market"].ne(p["krx_market"])
    confirmed = (differs & p["close"].gt(0) & p["close"].eq(p["krx_close"])
                 & p["volume"].ge(0) & p["volume"].eq(p["krx_volume"]))
    p["provider_market"] = p["market"].where(differs)
    p["market"] = p["market"].where(~confirmed, p["krx_market"])
    return p.drop(columns=["krx_market", "krx_close", "krx_volume"])


def prepare_snapshots(snapshots, securities, spells, calendar):
    """A label becomes a candidate on the next session, pending publication evidence."""
    p = snapshots.rename(columns={"date": "dt", "stock_code": "code"}).copy()
    p["dt"] = dates(p["dt"])
    require_keys(p, MARKET_KEY, "industry snapshots")
    p = p.merge(securities, on=MARKET_KEY, how="left", validate="one_to_one")
    p = p.merge(spells, on=MARKET_KEY, how="left", validate="one_to_one")
    # The provider sample begins in 2014. A pre-sample snapshot can seed only
    # the first spell and only with an exact, already listed KRX security.
    verified = p["isin"].notna() & p["listing_date"].le(p["dt"])
    p.loc[verified & p["dt"].lt(spells["dt"].min()), "spell_id"] = 1
    p.loc[~verified, "spell_id"] = pd.NA
    p["spell_id"] = p["spell_id"].astype("Int64")
    sessions = pd.DatetimeIndex(calendar)
    next_pos = sessions.searchsorted(p["dt"], side="right")
    p["industry_available_date"] = sessions.append(pd.DatetimeIndex([pd.NaT])).take(next_pos)
    return p.rename(columns={"dt": "industry_date"})


def join_industry(panel, snapshots):
    """Use the latest market vintage without filling omissions or bridging spells."""
    data = panel.copy()
    data["_row"] = np.arange(len(data))
    dated = snapshots.dropna(subset=["industry_available_date"])
    latest = dated[["market", "industry_date", "industry_available_date"]].drop_duplicates()
    # If multiple dated versions map to the same next official session, use the
    # latest already observed market snapshot.
    latest = latest.sort_values(["industry_available_date", "industry_date"])
    latest = latest.drop_duplicates(["market", "industry_available_date"], keep="last")
    current = pd.merge_asof(
        data[["_row", "dt", "market"]].sort_values("dt"), latest,
        left_on="dt", right_on="industry_available_date", by="market",
    )
    data = data.merge(current.drop(columns=["dt", "market"]), on="_row", validate="one_to_one")
    fields = ["industry_raw", "taxonomy_version", "common_sector", "common_sector_status", "source_file"]
    join_keys = [*INDUSTRY_KEY, "industry_date"]
    usable = dated.dropna(subset=join_keys)
    require_keys(usable, join_keys, "identified industry snapshots")
    data = data.merge(usable[join_keys + fields], on=join_keys, how="left", validate="many_to_one")
    data["industry_available_date_basis"] = "next_session_assumption_publication_unverified"
    data["industry_available_date_basis"] = data["industry_available_date_basis"].where(data["source_file"].notna())
    data["common_sector_status"] = data["common_sector_status"].fillna("missing_snapshot_or_identity")
    return data.sort_values("_row").drop(columns="_row").reset_index(drop=True)


def covered_days(panel, intervals, start_col, end_col):
    """Mark inclusive intervals without expanding dates or multiplying panel rows."""
    out = np.zeros(len(panel), dtype=bool)
    known = intervals.dropna(subset=["stock_code", start_col])
    known = known[known[end_col].isna() | known[end_col].ge(known[start_col])]
    if known.empty:
        return out
    groups = panel.groupby("code", sort=False).indices
    date_array = panel["dt"].to_numpy(dtype="datetime64[ns]")
    for code, episode in known.groupby("stock_code", sort=False):
        rows = groups.get(code)
        if rows is None:
            continue
        order = np.argsort(date_array[rows])
        rows = rows[order]
        traded_dates = date_array[rows]
        starts = episode[start_col].to_numpy(dtype="datetime64[ns]")
        ends = dates(episode[end_col]).fillna(pd.Timestamp.max).to_numpy()
        count = np.zeros(len(rows) + 1, dtype=np.int32)
        np.add.at(count, traded_dates.searchsorted(starts), 1)
        np.add.at(count, traded_dates.searchsorted(ends, side="right"), -1)
        out[rows] = count[:-1].cumsum() > 0
    return out


def add_trading_states(panel, restrictions, notices, legacy_resumes):
    """Apply historical restrictions and keep execution evidence separate."""
    p = panel.copy()
    # Exclude start-unknown episodes and inverted core bounds from factual core.
    # The final restriction bounds still govern conservative signal eligibility.
    h = restrictions[~restrictions["start_unknown"]].copy()
    observed = h[h["start_basis"].isin(["OBSERVED", "OBSERVED_ZERO_RUN"])
                 & h["end_basis"].isin(["OBSERVED", "OBSERVED_ZERO_RUN", "KRX_DELIST_LIST", "OPEN_CURRENT_LIST"])]
    p["halt_core"] = covered_days(p, h, "core_start", "core_end")
    p["halt_observed_core"] = covered_days(p, observed, "core_start", "core_end")
    p["halt_restricted"] = covered_days(p, restrictions, "restrict_start", "restrict_end")
    visible = restrictions.dropna(subset=["start_notice_date", "restrict_start"]).copy()
    visible["visible_start"] = visible[["start_notice_date", "restrict_start"]].max(axis=1)
    p["halt_restricted_notice_known"] = covered_days(p, visible, "visible_start", "restrict_end")
    p["resume_notice_flag"] = pd.MultiIndex.from_frame(p[KEY]).isin(pd.MultiIndex.from_frame(notices[KEY]))
    p["resume_base_reset_flag"] = pd.MultiIndex.from_frame(p[KEY]).isin(pd.MultiIndex.from_frame(legacy_resumes[KEY]))
    # A positive daily volume establishes some execution that day. A short or
    # uncertain restriction can still block a daily-only signal on that date.
    p["tradable"] = pd.Series(pd.NA, index=p.index, dtype="boolean")
    block = (p["halt_restricted_notice_known"] | p["in_universe"].eq(False).fillna(False)
             | p["pos"].isna() | p["volume"].eq(0) | p["listing_date"].eq(p["dt"]))
    observed_trade = p["isin"].notna() & p["volume"].gt(0) & p["close"].gt(0) & p["in_universe"].eq(True)
    p.loc[observed_trade.fillna(False), "tradable"] = True
    p.loc[block, "tradable"] = False
    return p


def leave_one_out(panel, group_keys, eligible):
    """Equal-weight comparison using other eligible securities on the same day."""
    valid = panel.loc[eligible & panel[group_keys].notna().all(axis=1), [*group_keys, "r"]]
    grouped = valid.groupby(group_keys, observed=True)["r"]
    n = grouped.transform("size") - 1
    value = (grouped.transform("sum") - valid["r"]).div(n.where(n.gt(0)))
    return value.reindex(panel.index), n.reindex(panel.index).astype("Int32")
