"""Development-quarter prediction tests defined in PR #88."""

from itertools import product

import numpy as np
import pandas as pd

from src.backtest_support.delisting import terminal_value
from src.preprocessing.build_research_inputs import LIMIT_CHANGE, SPLIT_CUTOFF
from src.preprocessing.valuation_research_market import SPELL

from .relative_valuation_inputs import positive_finite
from .relative_valuation_outcomes import _paired_block, fixed_target_path
from .relative_valuation_peers import MODELS, POOL_KEYS
from .upside_contagion_models import adjust

FIRST_YEAR = 2014
LAST_YEAR = SPLIT_CUTOFF.year - 1
HOLDOUT = SPLIT_CUTOFF
MARKETS = ("KOSPI", "KOSDAQ")
SCORE_KEY = ["dt", "corp_code", *POOL_KEYS]
SECURITY_KEY = ["dt", *SPELL, "corp_code"]
SIGNALS = ("low_pbr", *MODELS)
POOLS = ("native", "m1_m4_common")
CONTRASTS = (("M2", "M1"), ("M3", "M1"), ("M4", "M2"), ("M4", "M3"))
METRICS = ("rank_ic", "top_minus_bottom")
MIN_PEERS = 5

PANEL_COLUMNS = [*SECURITY_KEY, "scope", "taxonomy_version", "industry_raw", "close",
                 "quarter_end_anchor", "strict_value", "peer_base", "industry_timing_ok",
                 "pbr_verified", "peer_eligibility_reason", "industry_publication_verified",
                 "industry_lag_eligible", "size_band"]
SCORE_COLUMNS = [*SCORE_KEY, "model", "pool", "valuation_ready", "estimated_price",
                 "relative_discount", "candidate_count", "strict_value_candidate_count",
                 "strict_value_peer_count"]
PAIR_COLUMNS = [*SCORE_KEY, "peer_corp_code", "m4_candidate", "both_strict_value"]
MARKET_COLUMNS = ["dt", "market", "pos", "close"]
DAILY_COLUMNS = [*SECURITY_KEY, "pos", "close", "volume", "adjusted_price_return_1d",
                 "price_observed", "krx_price_agrees", "consecutive_price", "trading_status",
                 "adjustment_missing_reason", "halt_confirmed", "corporate_action", "changed_listed_shares"]


def as_mask(series):
    return series.eq(True).fillna(False).astype(bool)


def check_unique(rows, columns, label):
    if rows.duplicated(columns).any():
        raise ValueError(f"Duplicate {label} for {columns}")


def market_calendar(market):
    """Use the same exchange session and price-index horizon in both markets."""
    check_unique(market, ["dt", "market"], "index session")
    calendars = {}
    for name in MARKETS:
        rows = market.loc[market.market.eq(name)].sort_values("dt").set_index("dt")
        if (rows.empty or rows.index.hasnans or rows.index.min().year < FIRST_YEAR
                or rows.index.max() >= HOLDOUT or not positive_finite(rows.close).all()
                or not rows.pos.diff().iloc[1:].eq(1).all() or rows.pos.isna().any()):
            raise ValueError(f"Incomplete or invalid development index calendar for {name}")
        calendars[name] = rows.close
    if not calendars["KOSPI"].index.equals(calendars["KOSDAQ"].index):
        raise ValueError("KOSPI and KOSDAQ must share the STEP 26 exchange calendar")
    return calendars


def quarter_anchors(panel, calendars):
    anchors = pd.DatetimeIndex(panel.loc[as_mask(panel.quarter_end_anchor), "dt"].unique()).sort_values()
    index = calendars["KOSPI"].index
    expected = index.to_series().groupby(index.to_period("Q")).max()
    if not expected.index.equals(pd.period_range(index.min(), index.max(), freq="Q")):
        raise ValueError("A development quarter is missing from the market calendar")
    if not anchors.equals(pd.DatetimeIndex(expected)):
        raise ValueError("STEP 26 valuation anchors must match the last market session of every quarter")
    return expected


def pair_counts(pairs):
    common = pairs.loc[as_mask(pairs.m4_candidate)]
    check_unique(common, [*SCORE_KEY, "peer_corp_code"], "common candidate pair")
    if common.corp_code.eq(common.peer_corp_code).any():
        raise ValueError("STEP 26 common candidates contain self peers")
    return common.groupby(SCORE_KEY, observed=True).agg(
        candidate_pairs=("peer_corp_code", "size"), valued_pairs=("both_strict_value", "sum"))


def build_sample(panel, scores, common_pair_counts):
    """Preserve all quarter-end rows for attrition, then attach STEP 26 model results."""
    rows = panel.loc[as_mask(panel.quarter_end_anchor) & panel.market.isin(MARKETS)].copy()
    check_unique(rows, ["dt", "market", "code"], "valuation security date")
    eligible = (as_mask(rows.peer_base) & as_mask(rows.industry_timing_ok)
                & rows[[*SPELL, "corp_code", *POOL_KEYS]].notna().all(axis=1))
    base = rows.loc[eligible, [*SCORE_KEY, "close"]]
    check_unique(base, ["dt", "corp_code"], "eligible issuer quarter")
    rows["signal_status"] = "ineligible_anchor"
    rows.loc[eligible, "signal_status"] = "invalid_verified_pbr_or_value"
    value_ok = (eligible & as_mask(rows.strict_value) & positive_finite(rows.pbr_verified)
                & positive_finite(rows.close))
    rows.loc[value_ok, "signal_status"] = "model_pending"
    rows["low_pbr"] = -rows.pbr_verified.where(value_ok)
    rows["year"] = rows.dt.dt.year
    scores = scores.loc[scores.dt.isin(rows.dt) & scores.model.isin(MODELS) & scores.pool.isin(POOLS)].copy()
    check_unique(scores, ["dt", "corp_code", "model", "pool"], "model valuation")
    linked = scores.merge(base, on=SCORE_KEY, how="left", indicator=True, validate="many_to_one")
    if not linked["_merge"].eq("both").all():
        raise ValueError("STEP 26 scores and eligible quarter-end PIT issuer keys disagree")

    common = scores.loc[scores.pool.eq("m1_m4_common")].join(common_pair_counts, on=SCORE_KEY)
    if (not common.candidate_count.eq(common.candidate_pairs.fillna(0)).all()
            or not common.strict_value_candidate_count.eq(common.valued_pairs.fillna(0)).all()):
        raise ValueError("STEP 26 common candidate counts disagree with the pair file")

    ready = (as_mask(scores.valuation_ready) & positive_finite(scores.estimated_price)
             & np.isfinite(scores.relative_discount) & scores.strict_value_peer_count.ge(MIN_PEERS))
    ready_scores = linked.loc[ready.to_numpy()]
    discounts_agree = np.isclose(ready_scores.relative_discount,
                                 1 - ready_scores.close / ready_scores.estimated_price,
                                 rtol=1e-9, atol=1e-9)
    if (as_mask(scores.valuation_ready) & ~ready).any() or not discounts_agree.all():
        raise ValueError("STEP 26 has an invalid valuation marked ready")
    scores["score_status"] = np.select(
        [ready, scores.strict_value_peer_count.lt(MIN_PEERS)],
        ["ready", "insufficient_verified_peers"], default="valuation_unavailable")
    scores.loc[~ready, ["relative_discount", "estimated_price"]] = np.nan

    samples = {}
    for pool in POOLS:
        fields = ["relative_discount", "estimated_price", "strict_value_peer_count", "score_status"]
        part = scores.loc[scores.pool.eq(pool)].pivot(index=SCORE_KEY, columns="model", values=fields)
        part = part.reindex(columns=pd.MultiIndex.from_product([fields, MODELS]))
        part.columns = [f"{model}_{field}" for field, model in part.columns]
        sample = rows.join(part, on=SCORE_KEY, validate="many_to_one")
        for model in MODELS:
            sample[model] = sample[f"{model}_relative_discount"].astype(float)
            name = f"{model}_score_status"
            sample[name] = sample[name].fillna("missing_model_row")
        all_ready = sample[list(MODELS)].notna().all(axis=1)
        pending = sample.signal_status.eq("model_pending")
        sample.loc[pending, "signal_status"] = "incomplete_model_valuation"
        sample.loc[pending & all_ready, "signal_status"] = "ready"
        samples[pool] = sample

    equal = samples["m1_m4_common"].copy()
    # M1 uses the whole common pool. Matching its count would force all other
    # models to select every peer and mechanically produce the same valuation.
    counts = equal[[f"{model}_strict_value_peer_count" for model in MODELS[1:]]]
    equal.loc[equal.signal_status.eq("ready") & counts.nunique(axis=1).ne(1),
              "signal_status"] = "unequal_peer_counts"
    samples["common_equal_peer_count"] = equal
    return samples


def _liquidation_exit(anchor, path, episodes, end):
    """Accept a dated liquidation sale only when it ties to the same STEP 26 security path."""
    if episodes.empty:
        return None, None, pd.NaT
    delisted = episodes.delist_date.gt(anchor.dt) & episodes.delist_date.le(end)
    sold = (episodes.recovery_status.eq("CONFIRMED_TRADE")
            & episodes.settlement_date.gt(anchor.dt) & episodes.settlement_date.le(end))
    matched = episodes.loc[delisted | sold]
    if matched.empty:
        return None, None, pd.NaT
    event_date = matched.delist_date.min()
    if len(matched) != 1:
        return None, "ambiguous_delisting_episode", event_date
    exit_row = matched.iloc[0]
    event = terminal_value(exit_row)
    if event.status == "LINKED_TRANSFER":
        return None, "market_transfer_path_unverified", event_date
    if event.status != "CONFIRMED_TRADE":
        reason = ("merger_consideration_unverified" if exit_row.treatment_type == "MERGER"
                  else "delisting_settlement_unverified")
        return None, reason, event_date
    day = event.value_date
    event_date = day if pd.notna(day) else event_date
    if (pd.isna(day) or not anchor.dt < day <= min(end, exit_row.delist_date)
            or day not in path.index or not exit_row.liq_start <= day <= exit_row.liq_end
            or pd.isna(exit_row.first_obs_date)
            or not anchor.listing_date <= exit_row.first_obs_date <= anchor.dt
            or not np.isfinite(event.value) or event.value <= 0):
        return None, "liquidation_sale_unreconciled", event_date
    observed = path.loc[day]
    if not (positive_finite(path.loc[[day], "volume"]).iat[0]
            and as_mask(path.loc[[day], "krx_price_agrees"]).iat[0]
            and np.isclose(observed.close, event.value, atol=1e-8, rtol=0)):
        return None, "liquidation_sale_unreconciled", event_date
    return day, None, pd.NaT


def link_outcome(anchor, path, index_close, end, episodes):
    """Compound the verified same-spell path from after signal close to next quarter close.

    Use the full next-quarter benchmark even when the stock exits at a verified sale.
    Keep sale proceeds in cash through quarter end with no assumed cash yield.
    """
    result = dict(label_end=end, stock_return=np.nan, market_return=np.nan,
                  market_adjusted_return=np.nan, failure_date=pd.NaT, outcome_detail="",
                  verified_action_days=0, outcome_status="cross_development_boundary")
    if pd.isna(end) or end >= HOLDOUT:
        return result
    day = anchor.dt
    session_index = index_close.index
    sessions = session_index[(session_index >= day) & (session_index <= end)]
    result["market_return"] = index_close.loc[end] / index_close.loc[day] - 1
    price = path.set_index("dt").reindex(sessions)
    initial = price.iloc[0]
    if not (as_mask(price.iloc[:1].price_observed).iat[0]
            and as_mask(price.iloc[:1].krx_price_agrees).iat[0]
            and np.isclose(initial.close, anchor.close, rtol=0, atol=1e-8)):
        return result | dict(outcome_status="anchor_price_unreconciled", failure_date=day)

    sale, exit_issue, event_date = _liquidation_exit(anchor, price, episodes, end)
    if exit_issue:
        return result | dict(outcome_status=exit_issue, failure_date=event_date)
    raw_return = price.close.pct_change(fill_method=None)
    if sale is not None:
        price = price.loc[:sale]
    path_end = price.index[-1]
    raw_return = raw_return.reindex(price.index)
    adjusted = price.adjusted_price_return_1d
    observed = as_mask(price.price_observed) & as_mask(price.krx_price_agrees) & positive_finite(price.close)
    continuous = as_mask(price.consecutive_price) & price.pos.diff().eq(1)
    action = as_mask(price.corporate_action)
    shares = as_mask(price.changed_listed_shares)

    # For verified actions STEP 77 reconciles the adjustment to the same-day base.
    # Ordinary days must tie to consecutive closes when an official base is unavailable.
    same_basis = pd.Series(np.isclose(adjusted, raw_return, atol=1e-6, rtol=0), index=price.index)
    if "official_base_krw" in price:
        official = price.close / price.official_base_krw.where(positive_finite(price.official_base_krw)) - 1
    else:
        official = pd.Series(np.nan, index=price.index)
    limit_return = official.fillna(adjusted.where(action | same_basis))
    agrees_official = pd.Series(np.isclose(adjusted, official, atol=1e-6, rtol=0), index=price.index)
    action_basis = action & (official.isna() | agrees_official)
    basis_ok = action_basis | (~action & same_basis & ~shares)
    limit = np.where(price.index < LIMIT_CHANGE, 0.15, 0.30)
    outside_band = limit_return.abs().gt(limit + 0.002)
    if sale is not None:
        # A reconciled KRX liquidation trade is a price-limit exception.
        outside_band.loc[sale] = False
    halted = as_mask(price.halt_confirmed) | price.trading_status.eq("official_halt").fillna(False)
    inactive = ~(price.volume.gt(0).fillna(False))
    adjusted_ok = np.isfinite(adjusted) & adjusted.gt(-1)
    status = pd.Series(np.select(
        [halted, price.close.isna() & price.pos.isna(), ~observed, inactive, ~continuous,
         outside_band, (action | shares) & (~adjusted_ok | ~basis_ok), ~adjusted_ok, ~basis_ok],
        ["trading_halt", "missing_security_session", "unreconciled_close", "no_confirmed_trade",
         "discontinuous_price_or_listing_spell", "unexplained_price_limit",
         "corporate_action_adjustment_unverified", "invalid_or_missing_adjusted_return", "unverified_price_basis"],
        default="complete"), index=price.index)
    bad = status.iloc[1:].loc[status.iloc[1:].ne("complete")]
    if not bad.empty:
        failure = bad.index[0]
        detail = price.at[failure, "adjustment_missing_reason"]
        return result | dict(outcome_status=bad.iloc[0], failure_date=failure,
                             outcome_detail="" if pd.isna(detail) else detail)

    # STEP 24 validates and compounds a fixed, same-identity price path.
    verified = price.iloc[1:].rename(columns={"adjusted_price_return_1d": "adjusted_price_return"})
    verified = verified.assign(price_basis_verified=True).rename_axis("dt").reset_index()
    fixed = fixed_target_path({"dt": day, "close": anchor.close, "estimated_price": anchor.close,
                               **{key: getattr(anchor, key) for key in SPELL}},
                              verified, index_close.pct_change(fill_method=None), price.index,
                              len(verified), HOLDOUT - pd.Timedelta(days=1))
    stock = fixed["price_return"]
    if fixed["status"] != "complete" or not np.isfinite(stock):
        return result | dict(outcome_status="invalid_compounded_return", failure_date=path_end)
    return result | dict(stock_return=stock, market_adjusted_return=stock - result["market_return"],
                         verified_action_days=int(action.iloc[1:].sum()),
                         outcome_status="verified_liquidation_sale" if sale is not None else "complete")


def quarter_metrics(sample, fraction=0.20):
    """Use common observations and keep tied scores together at the tail cutoffs."""
    n = len(sample)
    r = sample.market_adjusted_return
    count = int(n * fraction)
    rows = []
    for model in SIGNALS:
        signal = sample[model]
        distinct = signal.nunique() > 1
        rank_ic = signal.rank().corr(r.rank()) if distinct and r.nunique() > 1 else np.nan
        # Boundary ties are omitted from the tail rather than broken by issuer ID.
        bottom = r[signal.rank(method="max").le(count)] if count >= 2 and distinct else r.iloc[:0]
        top = r[signal.rank(method="min").gt(n - count)] if count >= 2 and distinct else r.iloc[:0]
        bottom_mean = bottom.mean() if len(bottom) >= 2 else np.nan
        top_mean = top.mean() if len(top) >= 2 else np.nan
        rows.append(dict(model=model, n_firms=n, rank_ic=rank_ic, n_top=len(top), n_bottom=len(bottom),
                         top_excess=top_mean, bottom_excess=bottom_mean, top_minus_bottom=top_mean-bottom_mean))
    return pd.DataFrame(rows)


def paired_comparisons(quarterly, periods, *, block=4, reps=4999, seed=88, minimum=8):
    """Pointwise percentile intervals for within-quarter differences in circular blocks."""
    rng = np.random.default_rng(seed)
    results = []
    for sample, group in quarterly.groupby("sample", sort=False):
        contrasts = CONTRASTS[2:] if sample == "common_equal_peer_count" else CONTRASTS
        for metric in METRICS:
            aligned = group.pivot(index="quarter", columns="model", values=metric).reindex(periods)
            comparisons = []
            for left, right in contrasts:
                delta = (aligned[left] - aligned[right]).to_numpy(float)
                summary = _paired_block(delta, block, reps, rng, minimum)
                n = summary.pop("months")
                summary["estimate"] = float(np.nanmean(delta)) if n else np.nan
                comparisons.append(dict(sample=sample, metric=metric, model=left, comparator=right,
                                        n_paired_quarters=n, block_quarters=block, **summary))
            for row, p in zip(comparisons, adjust([x["p_value"] for x in comparisons], "Holm")):
                row["p_holm"] = p
            results.extend(comparisons)
    return pd.DataFrame(results)
