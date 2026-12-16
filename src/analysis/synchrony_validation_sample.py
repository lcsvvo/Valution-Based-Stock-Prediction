"""Audit who enters the development map and reconcile exchange delisting sources."""
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .comparability_synchrony import VERSION_COLUMNS, _latest_calendar_quarters
from .earnings_synchrony_reliability import snapshot_growth
from .earnings_synchrony_map import METRICS, PANEL_COLUMNS, price_universe
from .run_earnings_synchrony_reliability import ID_BASE, overlay_issuer_delta
from .synchrony_validation_edges import load_edges

MARKETS = {"KOSPI": "kospi", "KOSDAQ": "kosdaq"}
SECURITY_FIELDS = ["market","stock_code","date","isin","security_name","short_name","listing_date",
                   "share_class","flag_join_excluded"]
PRIOR = Path("data/processed/05_data_collection/run_20261204_190320_742594")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def strict_name(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[^0-9a-z가-힣]", "", text.replace("주식회사", "").replace("(주)", ""))


def snapshot_prices(price, years, delta):
    for year in years:
        file = price / f"{year}.parquet"
        dates = pd.read_parquet(file, columns=["dt"]).dt.drop_duplicates().sort_values()
        anchors = dates.groupby(dates.dt.to_period("Q-DEC")).max()
        columns = ["dt", "isin", "listing_date", "krx_turnover_krw", *PANEL_COLUMNS]
        rows = pd.read_parquet(file, columns=columns, filters=[("dt", "in", anchors.tolist())])
        for as_of, raw in rows.groupby("dt", sort=True):
            lined, _ = overlay_issuer_delta(raw, delta.loc[delta.dt.eq(as_of)])
            yield as_of, lined


def _counts(data, mask):
    return data.loc[mask].groupby("corp_code").size()


def delisting_status(prices, market_folder, official, legacy, as_of, c_issuers):
    rows = []
    for market, slug in MARKETS.items():
        parquet = market_folder / f"{slug}_{as_of:%Y_%m}.parquet"
        if not parquet.is_file():
            rows.append(dict(as_of=as_of, market=market, source="KRX", status="missing_security_archive", n=np.nan))
            continue
        daily = pd.read_parquet(parquet, columns=SECURITY_FIELDS, filters=[("date","==",as_of)])
        daily = daily.loc[daily.share_class.eq("보통주") & ~daily.flag_join_excluded.fillna(True)].copy()
        daily["listing_date"] = pd.to_datetime(daily.listing_date, format="mixed", errors="coerce").dt.normalize()
        daily = daily.drop_duplicates(["stock_code", "isin", "listing_date"])
        events = official.loc[official.market.eq(market) & official.delisting_date.gt(as_of)]
        joined = daily.merge(events, on=["market","stock_code"], validate="many_to_many")
        joined = joined.loc[joined.listing_date.le(as_of)].copy()
        matched_name = joined.company_name.map(strict_name)
        name_ok = matched_name.ne("") & (matched_name.eq(joined.security_name.map(strict_name)) |
                                         matched_name.eq(joined.short_name.map(strict_name)))
        joined = joined.loc[name_ok].sort_values("delisting_date").drop_duplicates(["stock_code","isin","listing_date"])
        lookup = prices.loc[prices.market.eq(market), ["code","isin","listing_date","price_signal_eligible",
                                                      "corp_code","issuer_available_on","issuer_link_confirmed_asof"]]
        lookup = lookup.rename(columns={"code":"stock_code"}).assign(present=True)
        lookup["listing_date"] = pd.to_datetime(lookup.listing_date, format="mixed", errors="coerce").dt.normalize()
        matched = joined.merge(lookup, on=["stock_code","isin","listing_date"], how="left", validate="one_to_one")
        present = matched.present.eq(True)
        linked = matched.issuer_link_confirmed_asof.eq(True) & matched.issuer_available_on.le(as_of)
        eligible = matched.price_signal_eligible.eq(True)
        # Market transfers and closure events are reported separately.
        transfer = matched.reason.fillna("").str.contains("시장 상장|코스닥시장|코스닥으로|유가증권시장")
        cohort = np.select([~present, ~eligible, ~linked, matched.corp_code.isin(c_issuers)],
                           ["missing_in_step18", "price_ineligible", "unverified_issuer", "connected_c"],
                           default="not_connected_c")
        matched["status"] = cohort
        matched["exit_type"] = np.where(transfer, "market_transfer", "other_exchange_exit")
        matched["legacy_match"] = matched.stock_code.isin(legacy.loc[
            legacy.market.eq(market) & legacy.first_obs_date.le(as_of) & legacy.delist_date.gt(as_of), "stock_code"])
        rows.extend(dict(as_of=as_of, market=market, source="KRX", status=status, exit_type=event_type,
                         n=len(group), also_in_old_outcomes=int(group.legacy_match.sum()))
                    for (status, event_type), group in matched.groupby(["status","exit_type"], observed=True))
        rows.append(dict(as_of=as_of, market=market, source="KRX", status="code_date_match_before_name_check",
                         n=len(name_ok), name_rejected=int((~name_ok).sum())))
    return rows


def profile_phase(root, source, output, edge_cache, archive_root, securities, config):
    years = range(config["map_years"][0], config["map_years"][1]+1)
    delta = pd.read_parquet(root / "data/processed/18_issuer_exception_recovery/issuer_updates.parquet")
    versions = pd.read_parquet(source / "inputs/issuer_quarter_versions_combined.parquet", columns=VERSION_COLUMNS)
    for col in ("ordering_end", "period_end", "receipt_date", "available_on", "max_input_available_date"):
        versions[col] = pd.to_datetime(versions[col])
    actual = archive_root / "prior/delistings.parquet"
    pointer = (root / PRIOR / "prior/delistings.parquet").read_bytes()
    if pointer[:4] != b"PAR1":
        expected = re.search(r"oid sha256:([0-9a-f]{64})", pointer.decode("ascii")).group(1)
        if sha256(actual) != expected:
            raise ValueError("Delisting archive does not match Git LFS SHA-256")
    official = pd.read_parquet(actual, filters=[("delisting_date",">=",pd.Timestamp("2014-01-01")),
                                               ("delisting_date","<",pd.Timestamp("2024-01-01"))])
    legacy = pd.read_csv(root / "data/processed/delisting/delisting_outcomes.csv",
                         usecols=["stock_code","market","first_obs_date","delist_date"],
                         dtype={"stock_code":"string"}, parse_dates=["first_obs_date","delist_date"])
    legacy = legacy.loc[legacy.delist_date.lt("2024-01-01")]
    profiles, exits = [], []
    previous_ofs = set()
    latest = source / "inputs/latest/price_financial.parquet"
    for as_of, rows in snapshot_prices(latest, years, delta):
        frame, _ = price_universe(rows, as_of)
        labels = rows.loc[rows.corp_code.isin(frame.index) & rows.price_signal_eligible.eq(True)
                          & rows.issuer_available_on.le(as_of)].copy()
        groups = labels.groupby("corp_code")
        turnover = groups.krx_turnover_krw.first().where(groups.size().eq(1)).reindex(frame.index)
        frame["turnover"] = np.where(turnover.notna(), np.where(turnover < turnover.median(), "below_median",
                                                              "at_or_above_median"), "unknown")
        listed = groups.listing_date.first().where(groups.listing_date.nunique().eq(1)).reindex(frame.index)
        age = (as_of-pd.to_datetime(listed)).dt.days
        frame["listing_age"] = pd.cut(age, [0,366,1096,3653,np.inf], right=False,
                                     labels=["under_1y","1_to_3y","3_to_10y","10y_or_more"]).astype("string").fillna("unknown")
        q = pd.period_range(end=as_of.to_period("Q-DEC")-1, periods=20, freq="Q-DEC")
        history = _latest_calendar_quarters(versions, frame.index, as_of, q)
        has_history = _counts(history, history.scope.notna()).reindex(frame.index, fill_value=0)
        cfs_now = set()
        active_cfs_or_ofs = set()
        for scope, metric, _, growth in snapshot_growth(versions, frame.index, as_of, q[-1]):
            if metric != METRICS["operating_income_q"]:
                continue
            cached = load_edges(edge_cache, scope, as_of.strftime("%Y-%m-%d"))
            k, common_a = cached["key"], cached["common_a"]
            active = set(np.r_[k//ID_BASE,k%ID_BASE])
            a_keys = k[common_a]
            active_a = set(np.r_[a_keys//ID_BASE,a_keys%ID_BASE])
            ids = frame.index.astype("int64")
            data = frame.assign(cohort=np.select([ids.isin(active_a), ids.isin(active)],
                                                 ["A_included","C_new"], default="C_excluded")).copy()
            n_obs = np.isfinite(growth).sum(axis=1)
            n_scope = _counts(history, history.scope.eq(scope)).reindex(frame.index, fill_value=0)
            n_value = _counts(history, history.scope.eq(scope) & history.operating_income_q.notna()
                              ).reindex(frame.index, fill_value=0)
            data["history_reason"] = np.select([n_obs >= 12, has_history.eq(0), n_scope.eq(0),
                                                n_value.lt(n_scope), n_scope.lt(20)],
                                               ["eligible_yoy", "no_accepted_period", "other_scope_only",
                                                "missing_account", "limited_or_mixed_scope_window"],
                                               default="missing_common_yoy")
            data["new_listing"] = np.select([age.isna(), age.lt(366)], ["unknown","yes"], default="no")
            for dimension in ("market","industry","size","turnover","listing_age","new_listing","history_reason"):
                for (cohort, label), subset in data.groupby(["cohort",dimension], observed=True, dropna=False):
                    profiles.append(dict(as_of=as_of, scope=scope, cohort=cohort, dimension=dimension,
                                         level=str(label), n=len(subset)))
            active_strings = {f"{i:08d}" for i in active}
            active_cfs_or_ofs |= active_strings
            if scope == "CFS":
                cfs_now = active_strings
            else:
                gone = previous_ofs - active_strings
                still = gone.intersection(data.index)
                recent = history.loc[history.quarter.eq(q[-1])]
                recent_cfs = set(recent.loc[recent.scope.eq("CFS"), "corp_code"])
                recent_ofs = set(recent.loc[recent.scope.eq("OFS"), "corp_code"])
                covers_2014_boundary = q[-1] >= pd.Period("2014Q1") and q[0] < pd.Period("2014Q1")
                for label, count in (("lost_total", len(gone)),
                                     ("lost_left_dated_universe", len(gone - set(data.index))),
                                     ("lost_linked_to_cfs_graph", len(still & cfs_now)),
                                     ("lost_newest_quarter_cfs_verified", len(still & recent_cfs)),
                                     ("lost_newest_quarter_ofs_verified", len(still & recent_ofs)),
                                     ("lost_newest_quarter_not_verified", len(still - recent_cfs - recent_ofs)),
                                     ("lost_at_pre2014_input_boundary", len(still) if covers_2014_boundary else 0),
                                     ("lost_fewer_than_12_ofs_yoy", int((data.index.isin(still-cfs_now) & (n_obs<12)).sum())),
                                     ("lost_eligible_but_no_ofs_pair", int((data.index.isin(still-cfs_now) & (n_obs>=12)).sum()))):
                    profiles.append(dict(as_of=as_of,scope="OFS",cohort="prior_quarter_C",
                                         dimension="ofs_exit_diagnostic",level=label,n=count))
                previous_ofs = active_strings
        exits.extend(delisting_status(rows, securities, official, legacy, as_of,
                                      active_cfs_or_ofs))
        if as_of.month == 12:
            print(f"Representation and exit-source audit {as_of.date()}", flush=True)
    pd.DataFrame(profiles).to_csv(output / "sample_representativeness.csv", index=False)
    pd.DataFrame(exits).to_csv(output / "delisting_audit.csv", index=False)
