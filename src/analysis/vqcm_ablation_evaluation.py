"""Monthly ablation metrics and same-key incremental comparisons."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import vqcm_baseline_metrics as baseline
from .relative_rim_validation.report import _nw_t
from .vqcm_ablation_training import ALGORITHMS, GROUPS, Y, marginal_edges
from .vqm_value_trap_analysis import quintiles


METHODS = (*ALGORITHMS, "GE", "VE")
FOCUS = {"V", "M", "VM", "VQM", "VCM", "VQCM"}
KEY_EDGES = {("V", "VM"), ("M", "VM"), ("VM", "VQM"), ("VM", "VCM"), ("QCM", "VQCM")}
ERRORS = ["abs_error", "sq_error", "sq_reference", "sq_zero", "abs_reference", "abs_zero"]
CONDITIONAL = {"low_pbr": "low_pbr", "low_volatility": "volatility"}


def conditional_masks(panel):
    # Rank the full same-date eligible universe, then intersect with the forecasts' signal keys.
    group = panel.groupby(["month", "market"], sort=False)
    return {"low_pbr": group["low_pbr"].transform(lambda values: quintiles(-values)).eq(1),
            "low_volatility": group["volatility"].transform(quintiles).eq(1)}


def monthly(forecast, panel, model_id, evaluation_sample, return_units, minimum, *, markets=True, scope="all"):
    data = forecast.join(panel[["month", "split", "market", "regime_adaptive", "regime_fixed"]])
    data["return_units"] = return_units
    rows = []
    for (stage, split, month), cross in data.groupby(["prediction_kind", "split", "month"], sort=True):
        partitions = [("pooled", cross)]
        if markets:
            partitions.extend(cross.groupby("market", sort=True))
        for market, section in partitions:
            rows.append(dict(model_id=model_id, sample_id=evaluation_sample, prediction_kind=stage, split=split,
                             month=month, market=market, evaluation_scope=scope,
                             adaptive=section.regime_adaptive.iat[0] if market != "pooled" else None,
                             fixed=section.regime_fixed.iat[0] if market != "pooled" else None,
                             **baseline.score_cross_section(section, minimum)))
    columns = [*baseline.IDENTIFIERS, "month", "market", "evaluation_scope", "adaptive", "fixed",
               "rank_ic", "spread", "middle_minus_tails", *baseline.QUINTILES,
               "formed_rows", "labeled_rows", "evaluated_rows", *ERRORS]
    return pd.DataFrame(rows, columns=columns)


def market_equal(months):
    observed = months.loc[months.market.isin(["KOSPI", "KOSDAQ"])]
    group = observed.groupby([*baseline.IDENTIFIERS, "month", "evaluation_scope"], sort=False)
    mean = group[["rank_ic", "spread", "middle_minus_tails", *baseline.QUINTILES]].mean()
    counts = group[["formed_rows", "labeled_rows", "evaluated_rows"]].sum()
    errors = group[ERRORS].sum(min_count=1)
    return mean.join(counts).join(errors).reset_index().assign(market="market_equal")


def aggregate_scopes(months, config):
    out = []
    for scope, rows in months.groupby("evaluation_scope", sort=False):
        summary = baseline.aggregate(rows, config["evaluation"]["newey_west_lags"])
        out.append(summary.assign(evaluation_scope=scope))
    return pd.concat(out, ignore_index=True)


def regime_months(months):
    observed = months.loc[months.market.isin(["KOSPI", "KOSDAQ"])]
    regimes = []
    for method in ("adaptive", "fixed"):
        part = observed.dropna(subset=method).rename(columns={method: "regime"}).assign(regime_method=method)
        group = part.groupby([*baseline.IDENTIFIERS, "month", "evaluation_scope", "regime", "regime_method"],
                             as_index=False)
        means = group[["rank_ic", "spread", "middle_minus_tails", *baseline.QUINTILES]].mean()
        counts = group[["formed_rows", "labeled_rows", "evaluated_rows"]].sum()
        errors = group[ERRORS].sum(min_count=1)
        keys = [*baseline.IDENTIFIERS, "month", "evaluation_scope", "regime", "regime_method"]
        averages = means.merge(counts, on=keys, validate="one_to_one").merge(errors, on=keys, validate="one_to_one")
        regimes.extend([part, averages.assign(market="market_equal")])
    return pd.concat(regimes, ignore_index=True)


def regime_performance(months, config):
    out = []
    for method, rows in months.groupby("regime_method", sort=False):
        summary = baseline.aggregate(rows, config["evaluation"]["newey_west_lags"], regime=True)
        out.append(summary.assign(regime_method=method))
    return pd.concat(out, ignore_index=True)


def pair_months(left, right, config):
    """Compare a fixed evaluation universe using common finite-IC months only."""
    joint = left.set_index("month").join(right.set_index("month"), how="outer", lsuffix="_left", rsuffix="_right",
                                        validate="one_to_one")
    if not (joint.formed_rows_left.eq(joint.formed_rows_right)
            & joint.labeled_rows_left.eq(joint.labeled_rows_right)).all():
        raise ValueError("A fixed comparison has different formation or label support")
    valid = joint.dropna(subset=["rank_ic_left", "rank_ic_right"]).sort_index()
    delta = valid.rank_ic_left - valid.rank_ic_right
    lo, hi = baseline.ic_interval(delta, config)
    t_value = _nw_t(delta, lags=config["evaluation"]["newey_west_lags"])
    df = len(delta) - 1
    approx_p = float(2 * student_t.sf(abs(t_value), df)) if df > 0 and np.isfinite(t_value) else np.nan
    a, b = valid.rank_ic_left, valid.rank_ic_right
    sd_a, sd_b = a.std(), b.std()
    returns = valid.dropna(subset=["spread_left", "spread_right"])
    return dict(left_ic=a.mean(), right_ic=b.mean(), delta=delta.mean(),
                left_icir=a.mean() / sd_a if sd_a > 0 else np.nan,
                right_icir=b.mean() / sd_b if sd_b > 0 else np.nan,
                mean_spread_difference=(returns.spread_left - returns.spread_right).mean(),
                spread_comparison_months=len(returns),
                months=len(valid), label_rows=int(valid.labeled_rows_left.sum()),
                total_common_label_rows=int(joint.labeled_rows_left.sum()),
                t_nw2=t_value, bootstrap_ci_low=lo, bootstrap_ci_high=hi, nw_p_exploratory=approx_p)


def holm(values):
    result = pd.Series(np.nan, index=values.index)
    ordered = values.dropna().sort_values()
    if not ordered.empty:
        coefficients = np.arange(len(ordered), 0, -1)
        result.loc[ordered.index] = np.minimum(1., np.maximum.accumulate(ordered.to_numpy() * coefficients))
    return result


def comparisons(months, regime, config):
    validation = months.loc[months.prediction_kind.eq("validation") & months.sample_id.eq("S9")]
    lookup = {(scope, market, model): rows for (scope, market, model), rows in validation.groupby(
        ["evaluation_scope", "market", "model_id"], sort=False
    )}
    rows = []

    def emit(left, right, kind, *, scope="all", market="pooled", **details):
        a, b = lookup.get((scope, market, left)), lookup.get((scope, market, right))
        if a is None or b is None:
            return
        rows.append(dict(left=left, right=right, comparison=kind, evaluation_scope=scope, market=market,
                         **details, **pair_months(a, b, config)))

    for before, after, added in marginal_edges():
        for method in METHODS:
            flags = dict(before=before, after=after, added=added, method=method, key_comparison=(before, after) in KEY_EDGES)
            emit(f"{GROUPS[after]}_{method}", f"{GROUPS[before]}_{method}", "group_addition", **flags)
            if (before, after) in KEY_EDGES:
                for market in ("KOSPI", "KOSDAQ", "market_equal"):
                    emit(f"{GROUPS[after]}_{method}", f"{GROUPS[before]}_{method}", "group_addition_market",
                         market=market, **flags)
        for method in ALGORITHMS:
            emit(f"{GROUPS[after]}_{method}_fixed", f"{GROUPS[before]}_{method}_fixed", "fixed_group_addition",
                 before=before, after=after, added=added, method=method, key_comparison=(before, after) in KEY_EDGES)
    for group, method in product(GROUPS, METHODS):
        for comparison in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
            emit(f"{GROUPS[group]}_{method}", comparison, "strong_baseline", after=group, method=method,
                 key_comparison=group in {"M", "VM", "VQCM"} and comparison in {"B5", "B9"})
    for group, method, simple in product(GROUPS, ALGORITHMS, ("GE", "VE")):
        emit(f"{GROUPS[group]}_{method}", f"{GROUPS[group]}_{simple}", "ml_vs_simple",
             after=group, method=method, simple=simple)
    for scope in CONDITIONAL:
        for method in METHODS:
            emit(f"A07_{method}", f"A04_{method}", "conditional_addition", scope=scope,
                 before="M", after="VM", added="V", method=method)
    for scope in ("valuation_market",):
        for market in ("KOSPI", "KOSDAQ", "market_equal"):
            for mode, labels in regime.loc[regime.prediction_kind.eq("validation") & regime.market.eq(market)].groupby(
                "regime_method", sort=False
            ):
                for label, block in labels.groupby("regime", sort=False):
                    values = dict(tuple(block.groupby("model_id")))
                    for method, (before, after) in product(METHODS, sorted(KEY_EDGES)):
                        left, right = f"{GROUPS[after]}_{method}", f"{GROUPS[before]}_{method}"
                        if left in values and right in values:
                            rows.append(dict(left=left, right=right, comparison="regime_addition",
                                             evaluation_scope=scope, market=market, before=before, after=after,
                                             method=method, regime_method=mode, regime=label,
                                             **pair_months(values[left], values[right], config)))
    result = pd.DataFrame(rows)
    family = (result.key_comparison.eq(True) & result.comparison.isin(["group_addition", "strong_baseline"])
              & result.market.eq("pooled"))
    result.loc[family, "p_holm_primary_family_exploratory"] = holm(result.loc[family, "nw_p_exploratory"])
    return result


def cohort_performance(panel, forecasts, config):
    reports = []
    thresholds = config["evaluation"]["min_securities"]
    for model_id, (sample, predictions, use_errors) in forecasts.items():
        val = predictions.loc[predictions.prediction_kind.eq("validation")].join(
            panel[["market", "month", "delisted_history", "corp_code"]]
        )
        val["return_units"] = use_errors
        for market, whole in [("pooled", val), *val.groupby("market")]:
            whole = whole.copy()
            percentile = whole.groupby("month").prediction.transform(lambda x: (x.rank() - .5) / x.count())
            whole["top"] = percentile.ge(.8)
            for cohort, rows in whole.groupby("delisted_history"):
                statistics = pd.DataFrame([baseline.score_cross_section(sub, thresholds)
                                           for _, sub in rows.groupby("month")]).reindex(columns=[
                    "rank_ic", "formed_rows", "labeled_rows", "evaluated_rows", "abs_error", "sq_error"
                ])
                actual = int(statistics.labeled_rows.sum())
                errors = statistics.sq_error.sum(min_count=1)
                ntrain = panel.loc[panel[sample] & panel.split.eq("development")
                                   & panel.delisted_history.eq(cohort) & panel[Y].notna()]
                if market != "pooled":
                    ntrain = ntrain.loc[ntrain.market.eq(market)]
                labeled = rows.loc[rows.actual_return.notna()]
                keys = panel.loc[labeled.index, ["market", "code", "isin", "listing_date"]]
                reports.append(dict(model_id=model_id, sample_id=sample, market=market, delisted_history=cohort,
                                    train_label_rows=len(ntrain), eval_signal_rows=len(rows), eval_label_rows=actual,
                                    eval_listings=len(keys.drop_duplicates()), eval_verified_issuers=labeled.corp_code.nunique(),
                                    mae=statistics.abs_error.sum(min_count=1) / actual if actual else np.nan,
                                    rmse=np.sqrt(errors / actual) if actual else np.nan,
                                    mean_rank_ic=statistics.rank_ic.mean(), valid_ic_months=statistics.rank_ic.count(),
                                    top_rows=int(rows.top.sum()),
                                    share_of_market_top_quintile=rows.top.sum() / whole.top.sum() if whole.top.any() else np.nan))
    return pd.DataFrame(reports)
