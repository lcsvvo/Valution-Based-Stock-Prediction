"""Develop dated A-signal and liquidity inputs from the STEP 18 price archive."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .a_candidate_sensitivity import prior_regression_residual
from .investment_universe_eda import FIELDS, liquidity_filters


PIT = Path("data/processed/18_price_financial_pit/price_financial.parquet")
VECTORS = Path("private/11_map_input_readiness/development_earnings_vectors.parquet")
CONFIG = Path("config/12_map_design_pilot.json")
VARIANTS = ("native", "common21")
KEY = ["corp_code", "dt"]


def read_config(root):
    return json.loads((root / CONFIG).read_text(encoding="utf-8"))


def _peer_return(frame, industry):
    """Equal issuer weight and leave the focal issuer out, including its other securities."""
    by = ["dt", *industry]
    keys = [*by, "benchmark_id"]
    eligible = frame[keys].notna().all(axis=1) & np.isfinite(frame["r"])
    take = frame.loc[eligible, [*keys, "r"]]
    issuers = take.groupby(keys, observed=True, sort=False)["r"].mean().reset_index()
    totals = issuers.groupby(by, observed=True, sort=False)["r"].agg(["sum", "count"]).reset_index()
    issuers = issuers.merge(totals, on=by, validate="many_to_one", sort=False)
    issuers["comparison_return"] = (issuers["sum"] - issuers["r"]) / (issuers["count"] - 1).where(issuers["count"].gt(1))
    return frame[keys].join(issuers.set_index(keys)["comparison_return"], on=keys)["comparison_return"]


def historical_signals(panel, field, levels, *, width=120, direction=1, include_thresholds=False):
    """Use prior sessions only, break discontinuities, and evaluate several tails on identical rows."""
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 (upper tail) or -1 (lower tail)")
    p = panel.loc[np.isfinite(panel[["r", "market_index_return", field]]).all(axis=1)].sort_values(["corp_code", "pos"]).copy()
    breaks = p["pos"].diff().ne(1)
    for name in ("corp_code", "code", "market", "isin", "spell_id"):
        breaks |= p[name].ne(p[name].shift()).fillna(True)
    limits = np.r_[np.flatnonzero(breaks), len(p)]
    expected = np.full(len(p), np.nan)
    flags = {f"top{n}": np.zeros(len(p), dtype=bool) for n in levels}
    cutoffs = {f"cutoff{n}": np.full(len(p), np.nan) for n in levels} if include_thresholds else {}
    usable = np.zeros(len(p), dtype=bool)
    realized, market, industry = p[["r", "market_index_return", field]].to_numpy(float).T
    if direction == -1:
        # OLS with the same regressors is linear in y. Ranking -residual selects the lower tail
        # of the original residual and the positivity gate becomes actual return < 0.
        realized = -realized
    for start, end in zip(limits[:-1], limits[1:]):
        if end - start <= 2 * width:
            continue
        base = prior_regression_residual(realized[start:end], market[start:end], industry[start:end], width)
        expected[start:end] = base
        past = pd.Series(base).shift().rolling(width, min_periods=width)
        if not levels:
            usable[start:end] = np.isfinite(base) & past.count().eq(width).to_numpy()
        for n in levels:
            threshold = past.quantile(1 - n / 100).to_numpy()
            if include_thresholds:
                cutoffs[f"cutoff{n}"][start:end] = threshold
            ready = np.isfinite(threshold) & np.isfinite(base)
            usable[start:end] = ready
            flags[f"top{n}"][start:end] = ready & (realized[start:end] > 0) & (base > 0) & (base >= threshold)
    p["residual"] = expected
    p["signal_evaluable"] = usable
    return p.assign(**flags, **cutoffs)[["residual", "signal_evaluable", *flags, *cutoffs]].reindex(panel.index)


def _annual_input(root, year):
    return annual_frames(root, year)[0]


def annual_frames(root, year, *, pit=PIT, first_sessions=None, issuer_updates=None, raw=None, final_input=None):
    """Return the approved legal common-share rows and the full dated benchmark they were compared with."""
    columns = list(dict.fromkeys([*FIELDS, "corp_code", "issuer_available_on", "krx_price_issuer_key", "pos",
                                  "market_index_return", "taxonomy_version", "industry_raw", "common_sector",
                                  "industry_date", "industry_available_date"]))
    path = root / pit / f"{year}.parquet"
    filters = None
    if first_sessions is not None:
        initial = pd.read_parquet(path, columns=["dt"]).dt.dropna().drop_duplicates().nsmallest(first_sessions)
        filters = [("dt", "in", initial.tolist())]
    if raw is not None and final_input is not None:
        raise ValueError("Provide raw or final_input, not both.")
    if raw is None:
        raw = (pd.read_parquet(path, columns=columns, filters=filters) if final_input is None
               else final_input.read_year(year))
    if issuer_updates is not None:
        patch = issuer_updates.set_index(["code", "dt"])
        keys = pd.MultiIndex.from_frame(raw[["code", "dt"]])
        mask = keys.isin(patch.index)
        if (not patch.index.is_unique or mask.sum() != len(patch)
                or raw.loc[mask, "corp_code"].notna().any()
                or not raw.loc[mask, "price_signal_eligible"].eq(True).all()):
            raise ValueError(f"Invalid or unmatched issuer corrections in {year}.")
        dated = patch.reindex(keys[mask])
        if not dated.issuer_available_on.le(dated.index.get_level_values("dt")).all():
            raise ValueError(f"Issuer correction predates its evidence in {year}.")
        for field in ("corp_code", "issuer_available_on"):
            raw.loc[mask, field] = dated[field].to_numpy()
    flags = liquidity_filters(raw)
    # Keep network-return liquidity gates; use verified adjusted returns for price signals.
    if final_input is not None or "adjusted_price_return" in raw:
        raw["r"] = raw.pop("adjusted_price_return")
    legal = raw["corp_code"].astype("string").str.fullmatch(r"[0-9]{8}", na=False) & raw["issuer_available_on"].le(raw["dt"])
    benchmark = raw.loc[raw["price_signal_eligible"].eq(True) & raw["industry_date"].lt(raw["industry_available_date"])
                        & raw["industry_available_date"].le(raw["dt"])].copy()
    benchmark["benchmark_id"] = ("DART:" + benchmark["corp_code"].astype("string")).where(
        legal.loc[benchmark.index], benchmark["krx_price_issuer_key"].astype("string"))
    for name, groups in [("native", ["market", "taxonomy_version", "industry_raw"]), ("common21", ["common_sector"])]:
        benchmark[name] = _peer_return(benchmark, groups)
    approved = benchmark.loc[legal.loc[benchmark.index]].copy()
    # A legal issuer can have multiple securities. Retain one dated eligible domestic common share only.
    both_common = approved["share_class"].eq("보통주") & approved["security_group"].eq("주권")
    approved = approved.loc[both_common & approved["safe_security_id"].eq(True)]
    approved = approved.loc[~approved.duplicated(KEY, keep=False)]
    # The universe spells and relative market-cap ranks use PR #40's existing rules.
    kept = approved.join(flags[["no_cut", "bottom_10", "bottom_20", "relative_size"]])
    kept = kept[[*KEY, "code", "isin", "market", "spell_id", "pos", "industry_raw", "taxonomy_version", "common_sector",
                 "native", "common21", "relative_size", "krx_market_cap_krw", "r", "market_index_return",
                 "no_cut", "bottom_10", "bottom_20"]]
    return kept, benchmark[["dt", "market", "taxonomy_version", "industry_raw", "benchmark_id", "r"]]


def run_price_inputs(root, config):
    """Export no raw data here. Return the dated price stream with new A decisions."""
    frames = [_annual_input(root, year) for year in range(config["price_warmup_year"], 2024)]
    frame = pd.concat(frames, ignore_index=True)
    for variant in VARIANTS:
        chosen = historical_signals(frame, variant, config["a_tail_candidates"], width=config["a_lookback"])
        frame[f"{variant}_residual"] = chosen["residual"]
        for field in chosen.columns.difference(["residual"]):
            frame[f"{variant}_{field}"] = chosen[field].eq(True)
    return frame.loc[frame["dt"].dt.year.ge(config["price_report_first_year"])].copy()


def anchor_metadata(price, anchor):
    rows = price.loc[price["dt"].eq(anchor) & price["no_cut"], [
        "corp_code", "market", "taxonomy_version", "industry_raw", "common_sector", "relative_size", "bottom_10", "bottom_20",
    ]].copy()
    rows["issuer_id"] = "DART:" + rows["corp_code"].astype(str)
    return rows.set_index("issuer_id", verify_integrity=True)


def pilot_ids(price, vectors, config):
    """Sample once at the training cutoff, without looking at later events or edge strength."""
    as_of = pd.Timestamp(config["pilot_anchor"])
    metadata = anchor_metadata(price, as_of)
    source = vectors.loc[vectors["as_of"].eq(as_of) & vectors["metric"].eq("operating_income_symmetric_yoy")]
    metadata = metadata.loc[
        metadata.index.isin(source["issuer_id"]) & metadata["bottom_10"]].copy()
    metadata["rank_hash"] = pd.util.hash_pandas_object(pd.Series(metadata.index, dtype="string"), index=False).to_numpy()
    metadata = metadata.sort_values("rank_hash").assign(
        stratum_rank=lambda rows: rows.groupby(["market", "relative_size"], observed=True).cumcount())
    return metadata.sort_values(["stratum_rank", "rank_hash"])


def summarize_prices(price, vectors, cohort, config):
    """Audit denominators and price availability by development year and decision-day strata."""
    audit = []
    for year, p in price.groupby(price["dt"].dt.year):
        for variant in VARIANTS:
            for cut in ("no_cut", "bottom_10", "bottom_20"):
                for n in config["a_tail_candidates"]:
                    signal = p[f"{variant}_top{n}"] & p[cut]
                    events = p.loc[signal, ["corp_code", "dt", "market", "industry_raw", "relative_size", f"{variant}_residual"]]
                    per_issuer = events.groupby("corp_code").size()
                    audit.append({"year": year, "variant": variant, "liquidity": cut, "tail_pct": n,
                                  "stratum_type": "all", "sample": "all", "universe_days": int(p[cut].sum()),
                                  "universe_issuers": p.loc[p[cut], "corp_code"].nunique(),
                                  "events": len(events), "a_issuers": len(per_issuer), "p10_events_per_issuer": per_issuer.quantile(.1),
                                  "median_events_per_issuer": per_issuer.median(), "p90_events_per_issuer": per_issuer.quantile(.9),
                                  "unique_event_days": events["dt"].nunique(),
                                  "top_issuer_share": per_issuer.max() / len(events) if len(events) else np.nan,
                                  "max_abs_residual": events[f"{variant}_residual"].abs().max()})
                    if cut == "bottom_10":
                        for dimension in ("market", "industry_raw", "relative_size"):
                            for label, subgroup in p.loc[p[cut]].groupby(dimension, observed=True, dropna=False):
                                activity = subgroup.loc[subgroup[f"{variant}_top{n}"]]
                                audit.append({"year":year,"variant":variant,"liquidity":cut,"tail_pct":n,"stratum_type":dimension,
                                              "sample":label,"universe_days":len(subgroup),"universe_issuers":subgroup["corp_code"].nunique(),
                                              "events":len(activity),"a_issuers":activity["corp_code"].nunique()})
    status = []
    for anchor, finances in vectors.groupby("as_of"):
        p = anchor_metadata(price, anchor)
        earnings = finances.loc[finances["metric"].eq("operating_income_symmetric_yoy"), "issuer_id"].unique()
        for cut in ("no_cut", "bottom_10", "bottom_20"):
            active = p.index if cut == "no_cut" else p.index[p[cut]]
            supported = p.loc[active].assign(earnings=p.loc[active].index.isin(earnings))
            for key in ("market", "industry_raw", "relative_size"):
                for value, group in supported.groupby(key, observed=True, dropna=False):
                    status.append({"as_of":anchor,"liquidity":cut,"dimension":key,"stratum":value,"universe_issuers":len(group),
                                   "earnings16_issuers":int(group["earnings"].sum()),
                                   "pilot50_issuers":int(group.index.isin(cohort.head(50).index).sum())})
    return pd.DataFrame(audit).convert_dtypes(), pd.DataFrame(status).convert_dtypes()
