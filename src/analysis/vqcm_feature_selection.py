"""Screen STEP 39 signals on historical trading-eligible cross-sections."""

from __future__ import annotations

import argparse
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import scipy
from scipy.stats import rankdata

from src.analysis.relative_rim_validation.report import _nw_t
from src.analysis.vqm_value_trap_analysis import (
    MIN_CELL_SECURITIES, RETURN_COLUMNS, quintiles,
)
from src.preprocessing.financial_timing import within


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/41_vqcm_feature_selection.json"
KEY = ["dt", "market", "code"]
LISTING_KEY = [*KEY, "isin", "listing_date", "spell"]
MARKETS = ("KOSPI", "KOSDAQ")
MARKET_EQUAL = "market_equal"
POOLED = "pooled"
CORR_KEY = ["scope", "split", "market", "left", "right"]
EVAL_KEY = ["scope", "sample", "split", "market", "feature"]
Y = "actual_return"
LABEL_PREFIX = "label_h60_"
LABEL_FIELDS = [f"{LABEL_PREFIX}{field}" for field in
                ("entry_date", "label_end", "value_date", "split", "label_status", "entry_status")]
PANEL_ACCOUNTING = ("Q", "C")
EVAL_METRICS = ["rank_ic", "spread", *RETURN_COLUMNS, "middle_minus_tails"]
EVAL_COUNTS = ["formed_rows", "labeled_rows", "evaluated_rows"]
PRIOR_MAP = {"roe": "roe_verified_ratio", "revenue_yoy": "revenue_yoy",
             "debt_to_equity": "debt_to_equity", "momentum_60d": "momentum_60d",
             "turnover": "turnover_ratio"}


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def split_mask(dates, bounds):
    start, stop = map(pd.Timestamp, bounds)
    return dates.ge(start) & dates.lt(stop)


def trading_features(raw, features, roa_path, turnover_paths, date_filter):
    """Validate dated features and connect missing STEP 39 columns to existing panels."""
    panel = raw.loc[raw.signal_tradable.eq(True)].copy()
    if panel[LISTING_KEY].isna().any(axis=None) or panel.duplicated(KEY).any():
        raise ValueError("STEP 39 trading rows lack unique security/listing keys")
    excluded = {}
    for name, spec in features.items():
        column = spec["column"]
        if name in ("roa", "turnover"):
            continue
        available = panel[f"{column}_available_on"].le(panel.dt)
        if spec["group"] in PANEL_ACCOUNTING:
            available &= within(panel.dt, panel[f"{column}_period_end"], 6)
        if spec["group"] == "C":
            available &= (panel[f"{column}_receipt"].notna()
                          & panel[f"{column}_scope"].isin(["CFS", "OFS"])
                          & panel[f"{column}_corp_code"].notna())
        if name == "low_pbr":
            available &= panel[column].gt(0)
        finite = np.isfinite(panel[column])
        excluded[name] = int((finite & ~available).sum())
        panel[name] = (panel[column] * spec["direction"]).where(finite & available)

    roa = features["roa"]["column"]
    roa_fields = ("corp_code", "available_on", "period_end", "scope", "receipt")
    accounting = pd.read_parquet(roa_path, columns=[*KEY, roa, *(f"{roa}_{f}" for f in roa_fields)],
                                 filters=date_filter)
    panel = panel.merge(accounting, on=KEY, how="left", validate="one_to_one")
    valid_roa = (panel.corp_code.notna() & panel.corp_code.eq(panel[f"{roa}_corp_code"])
                 & panel[f"{roa}_available_on"].le(panel.dt)
                 & within(panel.dt, panel[f"{roa}_period_end"], 6)
                 & panel[f"{roa}_scope"].isin(["CFS", "OFS"]) & panel[f"{roa}_receipt"].notna())
    excluded["roa"] = int((panel[roa].notna() & ~valid_roa.fillna(False)).sum())
    panel["roa"] = (panel[roa] * features["roa"]["direction"]).where(valid_roa & np.isfinite(panel[roa]))

    turnover = features["turnover"]["column"]
    columns = [*LISTING_KEY, turnover, "volume", "listed_shares"]
    market = pd.concat([pd.read_parquet(path, columns=columns) for path in turnover_paths], ignore_index=True)
    panel = panel.merge(market, on=LISTING_KEY, how="left", validate="one_to_one")
    ratio = panel.volume.div(panel.listed_shares.where(panel.listed_shares.gt(0)))
    valid_turnover = np.isfinite(ratio) & panel.volume.gt(0) & np.isclose(
        ratio, panel[turnover], rtol=1e-10, atol=1e-14
    )
    excluded["turnover"] = int((panel[turnover].notna() & ~valid_turnover).sum())
    panel["turnover"] = (panel[turnover] * features["turnover"]["direction"]).where(valid_turnover)
    return panel, excluded


def observed_returns(panel, config):
    """Keep only observed outcomes whose full evaluation interval stays in its split."""
    entry, end, value_date, split, status, entry_status = (panel[c] for c in LABEL_FIELDS)
    observed = (status.eq(config["label"]["status"]) & entry_status.eq(config["label"]["entry_status"])
                & entry.gt(panel.dt) & end.gt(entry) & (value_date.isna() | value_date.ge(end)))
    in_window = pd.Series(False, index=panel.index)
    for name, bounds in config["splits"].items():
        in_window |= (split.eq(name) & split_mask(panel.dt, bounds) & split_mask(entry, bounds)
                      & split_mask(end, bounds) & (value_date.isna() | split_mask(value_date, bounds)))
    values = panel[config["label"]["column"]]
    return values.where(observed & in_window & np.isfinite(values))


def load_inputs(root, config):
    settings, features = config["inputs"], config["features"]
    paths = {name: root / value for name, value in settings.items()
             if name in ("panel", "roa", "regimes", "prior_low_pbr", "prior_low_pbr_regime")}
    splits = config["splits"]
    first, last = pd.Timestamp(next(iter(splits.values()))[0]), pd.Timestamp(list(splits.values())[-1][1])
    turnover_paths = [root / settings["turnover"].format(year=year) for year in range(first.year, last.year)]
    hashes = {path.relative_to(root).as_posix(): sha256(path) for path in [*paths.values(), *turnover_paths]}
    if hashes[settings["panel"]] != settings["panel_sha256"]:
        raise ValueError("The STEP 39 input does not match the configured panel hash")
    parquet = pq.ParquetFile(paths["panel"])
    if parquet.metadata.num_rows != settings["panel_rows"]:
        raise ValueError("Unexpected STEP 39 row count")
    if parquet.metadata.num_columns != settings.get("panel_columns", parquet.metadata.num_columns):
        raise ValueError("Unexpected STEP 39 column count")
    columns = [*LISTING_KEY, "corp_code", "signal_tradable", *LABEL_FIELDS, config["label"]["column"]]
    if config.get("exclude_spac"):
        columns.append("is_spac")
    for name, spec in features.items():
        if name in ("roa", "turnover"):
            continue
        column = spec["column"]
        columns.extend([column, f"{column}_available_on"])
        if spec["group"] in PANEL_ACCOUNTING:
            columns.append(f"{column}_period_end")
        if spec["group"] == "C":
            columns.extend(f"{column}_{field}" for field in ("receipt", "scope", "corp_code"))
    filters = [("dt", ">=", first), ("dt", "<", last)]
    raw = pd.read_parquet(paths["panel"], columns=columns, filters=filters)
    if not raw.dt.between(first, last, inclusive="left").all() or raw.duplicated(KEY).any():
        raise ValueError("Historical STEP 39 rows fall outside scope or have duplicate keys")
    spac = raw.is_spac.eq(True) if config.get("exclude_spac") else pd.Series(False, index=raw.index)
    panel, excluded = trading_features(raw.loc[~spac], features, paths["roa"], turnover_paths, filters)
    for split, bounds in splits.items():
        panel.loc[split_mask(panel.dt, bounds), "split"] = split
    if panel.split.isna().any() or not panel.market.isin(MARKETS).all():
        raise ValueError("An eligible row has no configured split or market")
    panel["month"] = panel.dt.dt.to_period("M").dt.to_timestamp()
    if panel.duplicated(["month", "market", "code"]).any():
        raise ValueError("An eligible security has multiple signals in one month")
    regime_fields = ["dt", "market", "regime_adaptive", "regime_fixed", "threshold_as_of"]
    regimes = pd.read_csv(paths["regimes"], usecols=regime_fields, parse_dates=["dt", "threshold_as_of"])
    regimes = regimes.loc[regimes.dt.between(first, last, inclusive="left")]
    active = regimes.regime_adaptive.notna()
    if not regimes.loc[active, "threshold_as_of"].lt(regimes.loc[active, "dt"]).all():
        raise ValueError("PR #116 regime thresholds use information from the signal date or later")
    panel = panel.merge(regimes.drop(columns="threshold_as_of"), on=["dt", "market"],
                        how="left", validate="many_to_one")
    panel[Y] = observed_returns(panel, config)
    audit = {"historical_rows": len(raw), "spac_rows_excluded": int(spac.sum()), "trading_rows": len(panel),
             "observed_label_rows": int(panel[Y].notna().sum()), "date_or_lineage_rejections": excluded,
             "last_signal_date": panel.dt.max().date().isoformat()}
    prior = pd.concat([pd.read_csv(paths["prior_low_pbr"]), pd.read_csv(paths["prior_low_pbr_regime"])],
                      ignore_index=True)
    return panel, prior, hashes, audit


def feature_groups(features):
    groups = {}
    for name, spec in features.items():
        groups.setdefault(spec["group"], []).append(name)
    return groups


def reporting_partitions(panel):
    for (split, market), rows in panel.groupby(["split", "market"], sort=True):
        yield split, market, rows
    for split, rows in panel.groupby("split", sort=True):
        yield split, "ALL", rows


def coverage_and_distribution(panel, features, groups):
    coverage, distribution, by_year = [], [], []
    samples = {**{f"group:{group}": fields for group, fields in groups.items()}, "all_features": list(features)}
    for split, market, rows in reporting_partitions(panel):
        base = {"split": split, "market": market}
        for scope, columns in {**{name: [name] for name in features}, **samples}.items():
            available = rows[columns].notna().all(axis=1)
            n = int(available.sum())
            coverage.append(dict(base, scope=scope, eligible_rows=len(rows), available_rows=n,
                                 missing_rows=len(rows) - n, coverage=n / len(rows), missing_rate=1 - n / len(rows)))
        for name in features:
            values = rows[name].dropna()
            quantiles = values.quantile([.01, .05, .25, .75, .95, .99])
            iqr = quantiles.loc[.75] - quantiles.loc[.25]
            lo, hi = quantiles.loc[.25] - 3 * iqr, quantiles.loc[.75] + 3 * iqr
            extreme = int((values.lt(lo) | values.gt(hi)).sum()) if iqr > 0 else np.nan
            distribution.append(dict(base, feature=name, valid_rows=len(values), mean=values.mean(),
                                     std=values.std(), median=values.median(), minimum=values.min(),
                                     maximum=values.max(), negative_share=values.lt(0).mean(),
                                     zero_share=values.eq(0).mean(), extreme_rows_3iqr=extreme,
                                     has_extreme=(extreme > 0 if pd.notna(extreme) else np.nan),
                                     **{f"p{int(q * 100):02}": value for q, value in quantiles.items()}))
        for year, annual in rows.groupby(rows.dt.dt.year):
            for scope, columns in {**{name: [name] for name in features}, **samples}.items():
                n = int(annual[columns].notna().all(axis=1).sum())
                by_year.append(dict(base, year=year, scope=scope, eligible_rows=len(annual), available_rows=n,
                                    missing_rows=len(annual) - n, missing_rate=1 - n / len(annual),
                                    coverage=n / len(annual)))
    return pd.DataFrame(coverage), pd.DataFrame(by_year), pd.DataFrame(distribution)


def cross_sections(panel):
    for (split, month), rows in panel.groupby(["split", "month"], sort=True):
        yield split, month, POOLED, rows
        for market, market_rows in rows.groupby("market", sort=True):
            yield split, month, market, market_rows


def correlation_block(rows, features, minimum, left, right):
    scores = rows[features]
    mask = scores.notna().to_numpy(dtype=np.int32)
    counts = (mask.T @ mask)[left, right]
    spearman = scores.corr(method="spearman", min_periods=minimum).to_numpy()[left, right]
    pearson = scores.corr(method="pearson", min_periods=minimum).to_numpy()[left, right]
    return pd.DataFrame({"left": np.asarray(features)[left], "right": np.asarray(features)[right],
                         "common_rows": counts, "spearman": spearman, "pearson": pearson,
                         "effective_rows": np.where(np.isfinite(spearman), counts, 0)})


def monthly_correlations(panel, features, minimum, selected_pairs=None, scope="pairwise"):
    left, right = np.triu_indices(len(features))
    blocks = []
    for split, month, market, rows in cross_sections(panel):
        if selected_pairs is None:
            block = correlation_block(rows, features, minimum, left, right)
            blocks.append(block.assign(split=split, month=month, market=market, scope=scope))
        else:
            for first, second, common in selected_pairs:
                pair = [first, second]
                common_rows = rows.dropna(subset=common)
                block = correlation_block(common_rows, pair, minimum, np.array([0]), np.array([1]))
                blocks.append(block.assign(split=split, month=month, market=market, scope=scope))
    monthly = pd.concat(blocks, ignore_index=True)
    counts = ["common_rows", "effective_rows"]
    combined = (monthly.loc[monthly.market.isin(MARKETS)]
                .groupby(["scope", "split", "month", "left", "right"], as_index=False)
                .agg(spearman=("spearman", "mean"), pearson=("pearson", "mean"),
                     common_rows=("common_rows", "sum"), effective_rows=("effective_rows", "sum"),
                     valid_markets=("spearman", "count"))
                .assign(market=MARKET_EQUAL))
    monthly["valid_markets"] = monthly.spearman.notna().astype(int).where(monthly.market.ne(POOLED))
    return pd.concat([monthly, combined], ignore_index=True)


def summarize_correlations(monthly, threshold):
    result = monthly.assign(
        abs_spearman=monthly.spearman.abs(),
        abs_pearson=monthly.pearson.abs(),
        high=monthly.spearman.abs().ge(threshold).where(monthly.spearman.notna()),
        discrepancy=(monthly.spearman - monthly.pearson).abs(),
        paired_valid_rows=monthly.effective_rows.where(monthly.spearman.notna()),
    ).groupby(CORR_KEY, as_index=False).agg(
        mean_spearman=("spearman", "mean"), median_spearman=("spearman", "median"),
        mean_abs_spearman=("abs_spearman", "mean"), sd_spearman=("spearman", "std"),
        share_abs_ge_threshold=("high", "mean"), mean_pearson=("pearson", "mean"),
        median_pearson=("pearson", "median"), mean_abs_pearson=("abs_pearson", "mean"),
        sd_pearson=("pearson", "std"), mean_abs_method_difference=("discrepancy", "mean"),
        valid_months=("spearman", "count"), pearson_months=("pearson", "count"),
        common_rows=("common_rows", "sum"), effective_rows=("effective_rows", "sum"),
        mean_common_rows_per_valid_month=("paired_valid_rows", "mean"),
        median_common_rows_per_valid_month=("paired_valid_rows", "median"),
        min_common_rows_per_valid_month=("paired_valid_rows", "min"),
    )
    result["abs_mean_spearman_band"] = pd.cut(
        result.mean_spearman.abs(), [-np.inf, .3, .5, .7, .8, np.inf],
        labels=["below_0.3", "0.3_to_0.5", "0.5_to_0.7", "0.7_to_0.8", "at_least_0.8"], right=False,
    )
    return result


def repeated_pairs(summary, config):
    policy = config["high_correlation"]
    learning = summary.loc[summary.split.eq("development") & summary.market.eq(MARKET_EQUAL)
                           & summary.scope.eq("pairwise") & summary.left.ne(summary.right)]
    high = (learning.mean_spearman.abs().ge(policy["spearman_threshold"])
            | learning.share_abs_ge_threshold.ge(policy["minimum_share_of_months"]))
    return learning.loc[high, ["left", "right"]].reset_index(drop=True)


def evaluate_signal(score, actual, minimum):
    """Assign tied scores to quintiles before joining any labels."""
    values = score.to_numpy(dtype=float)
    formed = np.isfinite(values)
    x = values[formed]
    y = actual.to_numpy(dtype=float)[formed]
    labeled = np.isfinite(y)
    n = int(labeled.sum())
    ic = np.nan
    profile = np.full(5, np.nan)
    if len(x) >= minimum and np.unique(x).size >= len(profile):
        buckets = np.floor(len(profile) * (rankdata(x) - .5) / len(x)).astype(np.intp)[labeled]
        counts = np.bincount(buckets, minlength=len(profile))
        sums = np.bincount(buckets, weights=y[labeled], minlength=len(profile))
        np.divide(sums, counts, out=profile, where=counts >= MIN_CELL_SECURITIES)
    if n >= minimum and np.ptp(x[labeled]) > 0 and np.ptp(y[labeled]) > 0:
        ic = float(np.corrcoef(rankdata(x[labeled]), rankdata(y[labeled]))[0, 1])
    middle = profile[1:4].mean() - (profile[0] + profile[-1]) / 2
    return dict(formed_rows=len(x), labeled_rows=n,
                evaluated_rows=n if np.isfinite(ic) else 0, rank_ic=ic,
                spread=profile[-1] - profile[0], middle_minus_tails=middle,
                **dict(zip(RETURN_COLUMNS, profile, strict=True)))


def partial_signal(rows, name, minimum):
    matched = rows[[name, "low_pbr", "m1", Y]].dropna()
    n = len(matched)
    partial = np.nan
    if n >= minimum:
        ranks = matched.rank().to_numpy()
        controls = np.column_stack([np.ones(n), ranks[:, 1:3]])
        target = ranks[:, [0, 3]]
        coefficients, _, rank, _ = np.linalg.lstsq(controls, target, rcond=None)
        residuals = target - controls @ coefficients
        if rank == 3 and (np.linalg.norm(residuals, axis=0) > 1e-8).all():
            partial = float(np.corrcoef(residuals.T)[0, 1])
    return dict(formed_rows=len(rows), labeled_rows=n, evaluated_rows=n if np.isfinite(partial) else 0,
                rank_ic=partial)


def prediction_monthly(panel, features, groups, same_sample_pairs, minimum, *,
                       value_extensions=(), targets=None, common_groups=True):
    field_groups = {field: group for group, fields in groups.items() for field in fields}
    evaluations = []
    for split, month, market, rows in cross_sections(panel):
        if common_groups:
            grouped = {group: rows.dropna(subset=fields) for group, fields in groups.items()}
            all_complete = rows.dropna(subset=features)
        low_pbr = rows.loc[quintiles(-rows.low_pbr).eq(1)] if market != POOLED else None
        base = dict(split=split, month=month, market=market)
        if market != POOLED:
            for method in ("adaptive", "fixed"):
                labels = rows[f"regime_{method}"].drop_duplicates()
                if len(labels) != 1:
                    raise ValueError("A market-month has conflicting regime classifications")
                base[f"regime_{method}"] = labels.iloc[0]
        for name in features if targets is None else targets:
            part = field_groups[name]
            universes = [("single", "available", rows)]
            if common_groups:
                universes.extend([("common", f"group:{part}", grouped[part]),
                                  ("common", "all_features", all_complete)])
            complementary = part != "V" or name in value_extensions
            if complementary and low_pbr is not None:
                universes.append(("low_pbr", "available", low_pbr))
            for scope, sample, universe in universes:
                metrics = evaluate_signal(universe[name], universe[Y], minimum)
                evaluations.append(dict(base, feature=name, scope=scope, sample=sample, **metrics))
            if complementary:
                partial = partial_signal(rows, name, minimum)
                evaluations.append(dict(base, feature=name, scope="partial", sample="value_common", **partial))
        for first, second in same_sample_pairs:
            common = rows.dropna(subset=[first, second])
            pair_sample = f"pair:{first}|{second}"
            common_low = (low_pbr.dropna(subset=[first, second]) if low_pbr is not None
                          and field_groups[first] != "V" and field_groups[second] != "V" else None)
            for name in (first, second):
                metrics = evaluate_signal(common[name], common[Y], minimum)
                evaluations.append(dict(base, feature=name, scope="common", sample=pair_sample, **metrics))
                if common_low is not None:
                    metrics = evaluate_signal(common_low[name], common_low[Y], minimum)
                    evaluations.append(dict(base, feature=name, scope="low_pbr_pair", sample=pair_sample, **metrics))
    return pd.DataFrame(evaluations)


def equal_markets(monthly, extra_keys=()):
    keys = ["scope", "sample", "split", "month", "feature", *extra_keys]
    actual_markets = monthly.loc[monthly.market.isin(MARKETS)]
    precision = (actual_markets.groupby(keys, as_index=False)
                 .agg({**dict.fromkeys(EVAL_METRICS, "mean"), **dict.fromkeys(EVAL_COUNTS, "sum")})
                 .assign(market=MARKET_EQUAL))
    return pd.concat([monthly, precision], ignore_index=True)


def summarize_predictions(monthly, lags, extra_keys=()):
    keys = [*EVAL_KEY, *extra_keys]
    rows = []
    for values, subset in monthly.groupby(keys, sort=True):
        subset = subset.sort_values("month")
        ic = subset.rank_ic.dropna()
        stdev = ic.std()
        rows.append(dict(zip(keys, values, strict=True), rank_ic_months=len(ic),
                         spread_months=int(subset.spread.notna().sum()),
                         mean_rank_ic=ic.mean(), median_rank_ic=ic.median(), sd_rank_ic=stdev,
                         icir=ic.mean() / stdev if stdev > 0 else np.nan,
                         newey_west_2lag_t=_nw_t(ic, lags=lags) if lags is not None else np.nan,
                         positive_ic_share=ic.gt(0).mean(), **subset[EVAL_COUNTS].sum().to_dict(),
                         **{f"mean_{name}": subset[name].mean() for name in EVAL_METRICS if name != "rank_ic"}))
    return pd.DataFrame(rows)


def previous_low_pbr(comparison, prior):
    former = prior.assign(
        feature=prior.variable.map({old: new for new, old in PRIOR_MAP.items()}),
        market=prior.market.replace({"ALL": MARKET_EQUAL}),
        scope="low_pbr",
    ).dropna(subset="feature")
    fields = ["mean_rank_ic", "rank_ic_months", "spread_months", "mean_raw_high_minus_low", "mean_middle_minus_tails"]
    keys = ["scope", "split", "market", "feature", "method", "regime"]
    former = former[[*keys, *fields]].rename(columns={field: f"pr117_{field}" for field in fields})
    comparison = comparison.merge(former, on=keys, how="left", validate="one_to_one")
    comparison["mean_pr117_oriented_spread"] = comparison.mean_spread.where(
        comparison.feature.ne("debt_to_equity"), -comparison.mean_spread
    )
    comparison["spread_change_from_pr117"] = comparison.mean_spread - comparison.pr117_mean_raw_high_minus_low
    return comparison


def evaluate_predictability(monthly, prior, config):
    summary = summarize_predictions(equal_markets(monthly), config["newey_west_lags"])
    low_pbr = previous_low_pbr(summary.loc[summary.scope.eq("low_pbr")].assign(method="all", regime="all"), prior)
    market_only = monthly.loc[monthly.market.isin(MARKETS) & monthly.scope.isin(["single", "low_pbr"])]
    regimes = pd.concat([
        market_only.dropna(subset=f"regime_{method}")
        .rename(columns={f"regime_{method}": "regime"}).assign(method=method)
        for method in ("adaptive", "fixed")
    ], ignore_index=True)
    conditional = summarize_predictions(
        equal_markets(regimes, ("method", "regime")), None, ("method", "regime")
    )
    conditional = previous_low_pbr(conditional, prior)
    return {
        "single_feature_rank_ic": summary.loc[summary.scope.eq("single")],
        "common_sample_rank_ic": summary.loc[summary.scope.isin(["common", "low_pbr_pair"])],
        "low_pbr_conditional_rank_ic": low_pbr,
        "partial_rank_correlation": summary.loc[summary.scope.eq("partial")].drop(
            columns=["spread_months", *(f"mean_{name}" for name in EVAL_METRICS if name != "rank_ic")]
        ),
        "regime_feature_predictability": conditional,
    }


def named_values(table, split, market, field, value):
    return table.loc[table.split.eq(split) & table.market.eq(market)].set_index(field)[value]


def representative_comparison(correlations, high, pairs, tables, config):
    parts = []
    for pair in pairs.itertuples(index=False):
        stats = correlations.loc[correlations.left.eq(pair.left) & correlations.right.eq(pair.right)
                                 & correlations.market.eq(MARKET_EQUAL) & correlations.scope.eq("pairwise")]
        common = tables["common_sample_rank_ic"]
        common = common.loc[common["sample"].eq(f"pair:{pair.left}|{pair.right}")]
        common_low = common.loc[common.market.eq(MARKET_EQUAL) & common.scope.eq("low_pbr_pair")]
        common = common.loc[common.market.eq(POOLED) & common.scope.eq("common")]
        native = tables["single_feature_rank_ic"]
        native = native.loc[native.market.eq(POOLED)]
        low = tables["low_pbr_conditional_rank_ic"]
        low = low.loc[low.market.eq(MARKET_EQUAL)]
        cover = tables["feature_coverage"].loc[lambda t: t.market.eq("ALL")]
        for name in (pair.left, pair.right):
            metrics = common.loc[common.feature.eq(name),
                                 ["split", "mean_rank_ic", "rank_ic_months", "evaluated_rows"]]
            for source, column, output, key in [
                (native, "mean_rank_ic", "available_rank_ic", "feature"),
                (low, "mean_rank_ic", "low_pbr_rank_ic", "feature"),
                (common_low, "mean_rank_ic", "same_sample_low_pbr_rank_ic", "feature"),
                (common_low, "rank_ic_months", "same_sample_low_pbr_rank_ic_months", "feature"),
                (cover, "coverage", "coverage", "scope"),
            ]:
                addition = source.loc[source[key].eq(name), ["split", column]].rename(columns={column: output})
                metrics = metrics.merge(addition, on="split", how="left", validate="one_to_one")
            parts.append(metrics.merge(stats[["split", "mean_spearman", "mean_abs_spearman",
                                              "share_abs_ge_threshold"]], on="split", validate="one_to_one")
                         .assign(left=pair.left, right=pair.right, feature=name,
                                 high_correlation=(high.left.eq(pair.left) & high.right.eq(pair.right)).any(),
                                 economic_definition=config["features"][name]["formula"]))
    return pd.concat(parts, ignore_index=True)


def selection_tables(panel, tables, config, groups):
    decisions = config["selection"]["decisions"]
    features = config["features"]
    main = tables["single_feature_rank_ic"]
    low = tables["low_pbr_conditional_rank_ic"]
    cover = tables["feature_coverage"]
    rows = []
    for name, spec in features.items():
        row = dict(feature=name, group=spec["group"], name=spec["name"],
                   **decisions.get(name, {"status": "pending", "reason": "", "next_check": ""}))
        row["balanced"] = name in config["selection"]["balanced"].get(spec["group"], [])
        for split in config["splits"]:
            fields = [
                ("coverage", cover, "coverage", "scope", "ALL"),
                ("pooled_rank_ic", main, "mean_rank_ic", "feature", POOLED),
                ("low_pbr_rank_ic", low, "mean_rank_ic", "feature", MARKET_EQUAL),
            ]
            for field, table, value, key, market in fields:
                row[f"{split}_{field}"] = named_values(table, split, market, key, value).get(name, np.nan)
        rows.append(row)
    selection = pd.DataFrame(rows)
    core = selection.loc[selection.status.eq("core"), "feature"].tolist()
    balanced = [name for names in config["selection"]["balanced"].values() for name in names]
    samples = {"all_features": list(features), **{f"group:{key}": val for key, val in groups.items()},
               **({"core": core, "balanced": balanced} if core and balanced else {})}
    coverage = []
    for split, market, frame in reporting_partitions(panel):
        for sample, fields in samples.items():
            complete = frame[fields].notna().all(axis=1)
            n = int(complete.sum())
            coverage.append(dict(split=split, market=market, sample=sample, feature_count=len(fields),
                                 eligible_rows=len(frame), complete_rows=n, coverage=n / len(frame),
                                 complete_observed_labels=int((complete & frame[Y].notna()).sum())))
    return selection, pd.DataFrame(coverage)


def correlation_tables(panel, config, groups):
    features = list(config["features"])
    settings = config["high_correlation"]
    minimum = config["minimum_securities"]
    threshold = settings["spearman_threshold"]
    preliminary = monthly_correlations(panel, features, minimum)
    initial = summarize_correlations(preliminary, threshold)
    high = repeated_pairs(initial, config)
    watch = {frozenset(pair) for pair in config["comparison_pairs"]}
    watch.update(frozenset(pair) for pair in high.itertuples(index=False, name=None))
    pairs = [pair for pair in combinations(features, 2) if frozenset(pair) in watch]
    group_complete = []
    group_for = {field: group for group, fields in groups.items() for field in fields}
    for left, right in pairs:
        columns = sorted(set(groups[group_for[left]]) | set(groups[group_for[right]]))
        group_complete.append((left, right, columns))
    blocks = [preliminary]
    if group_complete:
        blocks.append(monthly_correlations(panel, features, minimum, group_complete, "group_complete"))
    sensitivity = config["pearson_sensitivity"]
    raw_train = initial.loc[initial.market.eq(MARKET_EQUAL) & initial.split.eq("development")
                            & initial.left.ne(initial.right)]
    outlier_pairs = raw_train.nlargest(sensitivity["largest_training_method_gaps"], "mean_abs_method_difference")
    selected_pairs = [(r.left, r.right, [r.left, r.right]) for r in outlier_pairs.itertuples()]
    if selected_pairs:
        bounds = panel.loc[panel.split.eq("development"), features].quantile(
            sensitivity["development_clip_quantiles"]
        )
        clipped = panel[["split", "month", "market", *features]].copy()
        clipped[features] = clipped[features].clip(bounds.iloc[0], bounds.iloc[1], axis=1)
        blocks.append(monthly_correlations(clipped, features, minimum, selected_pairs, "train_winsorized"))
    monthly = pd.concat(blocks, ignore_index=True)
    summary = summarize_correlations(monthly, threshold)
    summary["left_group"] = summary.left.map(group_for)
    summary["right_group"] = summary.right.map(group_for)
    group = summary.loc[summary.left_group.eq(summary.right_group)].copy()
    grouped = ["mean_spearman", "median_spearman", "mean_abs_spearman", "sd_spearman",
               "share_abs_ge_threshold", "abs_mean_spearman_band"]
    pearson = ["mean_pearson", "median_pearson", "mean_abs_pearson", "sd_pearson", "mean_abs_method_difference"]
    counts = ["valid_months", "pearson_months", "common_rows", "effective_rows",
              "mean_common_rows_per_valid_month", "median_common_rows_per_valid_month",
              "min_common_rows_per_valid_month"]
    focus = pd.DataFrame(pairs, columns=["left", "right"])
    emphasis = summary.merge(focus.merge(high.assign(high_correlation=True), on=["left", "right"], how="left"),
                             on=["left", "right"], validate="many_to_one")
    emphasis["high_correlation"] = emphasis.high_correlation.eq(True)
    tables = {
        "group_spearman_correlation": group[[*CORR_KEY, "left_group", *grouped, *counts]],
        "group_pearson_correlation": group[[*CORR_KEY, "left_group", *pearson, *counts]],
        "all_feature_correlation": summary,
        "monthly_feature_correlation": monthly,
        "correlation_sample_counts": summary[[*CORR_KEY, *counts]],
        "high_correlation_pairs": emphasis,
    }
    return tables, pairs, focus, high


def run(config_path=CONFIG, input_root=ROOT, output_root=ROOT, *, figures=True, font=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "final_review" in config:
        from . import vqcm_feature_selection_review as review

        review.validate_history(config)
    features = config["features"]
    groups = feature_groups(features)
    panel, prior, hashes, audit = load_inputs(input_root, config)
    print(f"시점·거래 적격 검증 {len(panel):,}증권·월, 관측 라벨 {audit['observed_label_rows']:,}건", flush=True)
    coverage, years, distribution = coverage_and_distribution(panel, features, groups)
    tables, pairs, focus, high = correlation_tables(panel, config, groups)
    print(f"월별 단면 상관 계산, 학습 고상관 쌍 {len(high)}개", flush=True)
    tables.update(feature_coverage=coverage, feature_coverage_by_year=years, feature_distribution=distribution)
    dictionary = pd.DataFrame.from_dict(features, orient="index").rename_axis("feature").reset_index()
    dictionary["pit_verified"] = True
    dictionary["pit_rejected_available_rows"] = dictionary.feature.map(audit["date_or_lineage_rejections"])
    for split in config["splits"]:
        dictionary[f"{split}_missing_rate"] = dictionary.feature.map(
            named_values(coverage, split, "ALL", "scope", "missing_rate")
        )
    tables["feature_dictionary"] = dictionary
    monthly = prediction_monthly(panel, list(features), groups, pairs, config["minimum_securities"])
    tables.update(evaluate_predictability(monthly, prior, config))
    tables["redundant_feature_comparison"] = representative_comparison(
        tables["all_feature_correlation"], high, focus, tables, config
    )
    tables["feature_selection_summary"], tables["selected_feature_sample_coverage"] = selection_tables(
        panel, tables, config, groups
    )
    if "final_review" in config:
        additions, review_hashes, review_audit = review.run(input_root, config, panel, tables)
        tables.update(additions)
        hashes.update(review_hashes)
        audit.update(review_audit)
    destination = output_root / "outputs" / config["stage_id"]
    (destination / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig",
                     lineterminator="\n")
    manifest = dict(stage=config["stage_id"], base=config["source_commit"], inputs=hashes, audit=audit,
                    config_sha256=sha256(config_path), table_rows={key: len(value) for key, value in tables.items()},
                    environment=dict(python=platform.python_version(), numpy=np.__version__,
                                     pandas=pd.__version__, pyarrow=pyarrow.__version__, scipy=scipy.__version__))
    if "final_review" in config:
        sources = [Path(__file__), Path(review.__file__), Path(__file__).with_name("vqcm_baseline_data.py"),
                   Path(__file__).with_name("vqcm_feature_selection_figures.py")]
        manifest["analysis_source_sha256"] = {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources}
    if figures:
        import matplotlib

        from .vqcm_feature_selection_figures import write_figures

        manifest["figures"] = write_figures(tables, config, destination / "figures", font)
        if "final_review" in config:
            from .vqcm_feature_selection_figures import write_review_figures

            manifest["figures"].extend(write_review_figures(tables, config, destination / "figures", font))
        manifest["environment"]["matplotlib"] = matplotlib.__version__
    (destination / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    tables = run(args.config, args.input_root.resolve(), args.output_root, figures=not args.tables_only,
                 font=args.font)
    print(f"{len(tables)} result tables")


if __name__ == "__main__":
    main()
