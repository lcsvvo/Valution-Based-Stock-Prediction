"""Evaluate VQCM return forecasts and score-only baselines on dated cross-sections."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .relative_rim_validation.report import _nw_t
from .vqcm_baseline_data import Y
from .vqcm_baseline_models import EXPERIMENTS, rank_ic
from .vqcm_feature_selection import evaluate_signal


BASELINES = {
    "B0": "제로", "B1": "학습 평균", "B2": "저PBR", "B3": "M1", "B4": "무성장 RIM",
    "B5": "저회전율", "B6": "저변동성", "B7": "60일 모멘텀", "B8": "정보군 균등 가중",
}
SINGLE = {"B2": "low_pbr", "B3": "m1", "B4": "rim", "B5": "turnover", "B6": "volatility", "B7": "momentum_60d"}
IDENTIFIERS = ["sample_id", "model_id", "prediction_kind", "split"]
QUINTILES = [f"q{i}_return" for i in range(1, 6)]


def directions(panel, config):
    fixed = config["evaluation"]["score_directions"]
    train = panel.loc[panel.split.eq("development") & panel[Y].notna()]
    output = {}
    for name in config["features_10"]:
        months = []
        for _, rows in train.groupby("month", sort=True):
            rows = rows.dropna(subset=name)
            months.append(rank_ic(rows[name].to_numpy(), rows[Y].to_numpy(),
                                  config["evaluation"]["min_securities"]))
        values = pd.Series(months, dtype=float)
        mean = values.mean()
        output[name] = dict(direction=fixed.get(name, -1 if mean < 0 else 1),
                            train_rank_ic=float(mean) if np.isfinite(mean) else None,
                            train_months=int(values.notna().sum()),
                            rule="unaltered_economic_direction" if name in fixed else "learning_pooled_ic_sign")
    return output


def baseline_predictions(panel, ranks, groups, orientation, *, sample_features=None):
    scores = panel[[*SINGLE.values()]].multiply({name: orientation[name]["direction"] for name in SINGLE.values()})
    ranked = ranks.multiply({name: values["direction"] for name, values in orientation.items()})
    blocks = []
    samples = list(sample_features) if sample_features is not None else ["S1", "S2", "S3"]
    for sample in [*samples, "available"]:
        use = panel.index if sample == "available" else panel.index[panel[sample]]
        design = scores.loc[use].rename(columns={field: model for model, field in SINGLE.items()})
        rows = panel.loc[use]
        if sample != "available":
            reference = rows.loc[rows.split.eq("development"), Y].mean()
            fields = (sample_features[sample] if sample_features is not None
                      else [f for members in groups.values() for f in members if sample != "S1" or f != "rim"])
            scheme = {group: [f for f in members if f in fields] for group, members in groups.items()}
            design["B0"] = 0.
            design["B1"] = reference
            design["B8"] = pd.DataFrame({
                group: ranked.loc[use, fields].mean(axis=1) for group, fields in scheme.items()
            }).mean(axis=1, skipna=False)
            if sample_features is not None:
                design["B8_variable"] = ranked.loc[use, fields].mean(axis=1)
        else:
            reference = np.nan
        for model in design:
            score = design[model].dropna()
            if score.empty:
                continue
            matching = rows.loc[score.index]
            blocks.append(pd.DataFrame(dict(
                prediction=score, actual_return=matching[Y], fold_id=pd.NA, model_id=model, sample_id=sample,
                prediction_kind=np.where(matching.split.eq("development"), "development_baseline", "validation"),
                reference_mean=reference, return_units=model in ("B0", "B1"),
            ), index=score.index))
    return pd.concat(blocks)


def score_cross_section(rows, minimum):
    metrics = evaluate_signal(rows.prediction.reset_index(drop=True),
                              rows.actual_return.reset_index(drop=True), minimum)
    score = rows.loc[rows.prediction.notna() & rows.actual_return.notna()]
    if rows.return_units.iat[0] and not score.empty:
        errors = score.prediction - score.actual_return
        prior = score.reference_mean - score.actual_return
        metrics.update(abs_error=float(errors.abs().sum()), sq_error=float((errors ** 2).sum()),
                       sq_reference=float((prior ** 2).sum()),
                       sq_zero=float((score.actual_return ** 2).sum()),
                       abs_reference=float(prior.abs().sum()), abs_zero=float(score.actual_return.abs().sum()))
    return metrics


def monthly_statistics(predictions, panel, minimum):
    labeled = predictions.join(panel[["split", "market", "month", "regime_adaptive"]], how="left")
    rows = []
    for keys, experiment in labeled.groupby(IDENTIFIERS, sort=True):
        base = dict(zip(IDENTIFIERS, keys, strict=True))
        for month, cross in experiment.groupby("month", sort=True):
            for market, sub in [("pooled", cross), *cross.groupby("market", sort=True)]:
                regime = sub.regime_adaptive.iat[0] if market != "pooled" else np.nan
                rows.append(dict(base, month=month, market=market, regime=regime,
                                 **score_cross_section(sub, minimum)))
    monthly = pd.DataFrame(rows)
    means = ["rank_ic", "spread", *QUINTILES, "middle_minus_tails"]
    counts = ["formed_rows", "labeled_rows", "evaluated_rows"]
    errors = ["abs_error", "sq_error", "sq_reference", "sq_zero", "abs_reference", "abs_zero"]
    by_market = monthly.loc[monthly.market.ne("pooled")]
    extra = by_market.groupby([*IDENTIFIERS, "month"], sort=True)
    combined = extra[means].mean().join(extra[counts].sum()).join(extra[errors].sum(min_count=1)).reset_index()
    monthly = pd.concat([monthly, combined.assign(market="market_equal")], ignore_index=True)
    return monthly, by_market


def aggregate(monthly, lags, *, regime=False):
    grouped = [*IDENTIFIERS, "market", *(["regime"] if regime else [])]
    rows = []
    for keys, frame in monthly.groupby(grouped, sort=True):
        frame = frame.sort_values("month")
        ic = frame.rank_ic.dropna()
        sd = ic.std()
        total = int(frame.labeled_rows.sum())
        base = frame.sq_reference.sum(min_count=1)
        errors = frame.sq_error.sum(min_count=1)
        zero = frame.sq_zero.sum(min_count=1)
        absolute = frame.abs_error.sum(min_count=1)
        quintiles = frame[QUINTILES].dropna()
        ordered = quintiles.diff(axis=1).iloc[:, 1:].ge(0).all(axis=1)
        rows.append(dict(zip(grouped, keys, strict=True), mean_rank_ic=ic.mean(), median_rank_ic=ic.median(),
                         sd_rank_ic=sd, icir=ic.mean() / sd if sd > 0 else np.nan,
                         positive_ic_share=ic.gt(0).mean(), valid_ic_months=len(ic),
                         newey_west_2lag_t=_nw_t(ic, lags=lags) if not regime else np.nan,
                         formed_months=int(frame.formed_rows.gt(0).sum()), observed_rows=total,
                         evaluated_rows=int(frame.evaluated_rows.sum()), formed_rows=int(frame.formed_rows.sum()),
                         mae=absolute / total if total else np.nan,
                         rmse=np.sqrt(errors / total) if total else np.nan,
                         oos_r2_vs_train_mean=(1 - errors / base if base > 0 and
                                              frame.prediction_kind.iat[0] in ("validation", "development_oof") else np.nan),
                         oos_r2_vs_zero=(1 - errors / zero if zero > 0 and
                                        frame.prediction_kind.iat[0] in ("validation", "development_oof") else np.nan),
                         mae_gain_vs_train_mean=((frame.abs_reference.sum(min_count=1) - absolute) / total
                                                 if total else np.nan),
                         mae_gain_vs_zero=((frame.abs_zero.sum(min_count=1) - absolute) / total if total else np.nan),
                         monotone_quintile_month_share=ordered.mean(),
                         mean_top_20=frame.q5_return.mean(), mean_bottom_20=frame.q1_return.mean(),
                         mean_spread=frame.spread.mean(), spread_months=int(frame.spread.notna().sum())))
    return pd.DataFrame(rows)


def ic_interval(delta, config):
    delta = np.asarray(delta, dtype=float)
    evalu = config["evaluation"]
    block = evalu["bootstrap_block_months"]
    if len(delta) < max(6, block * 2):
        return np.nan, np.nan
    rng = np.random.default_rng(config["seed"])
    starts = rng.integers(len(delta), size=(evalu["bootstrap_draws"], int(np.ceil(len(delta) / block))))
    positions = (starts[:, :, None] + np.arange(block)) % len(delta)
    means = delta[positions.reshape(len(starts), -1)[:, :len(delta)]].mean(axis=1)
    return np.quantile(means, [.025, .975])


def paired_delta(left, right, months, config):
    if left.index.has_duplicates or right.index.has_duplicates:
        raise ValueError("Paired predictions have duplicate security-month keys")
    joint = left[["prediction", "actual_return"]].join(
        right[["prediction", "actual_return"]], how="inner", lsuffix="_left", rsuffix="_right"
    ).dropna()
    if not joint.actual_return_left.eq(joint.actual_return_right).all():
        raise ValueError("Paired predictions disagree on actual returns in the same listing-month")
    joint = joint.assign(month=months.reindex(joint.index))
    rows = []
    minimum = config["evaluation"]["min_securities"]
    for month, group in joint.groupby("month", sort=True):
        y = group.actual_return_left.to_numpy()
        a = rank_ic(group.prediction_left.to_numpy(), y, minimum)
        b = rank_ic(group.prediction_right.to_numpy(), y, minimum)
        if np.isfinite(a) and np.isfinite(b):
            rows.append((month, len(group), a, b))
    monthly = pd.DataFrame(rows, columns=["month", "paired_rows", "rank_ic_left", "rank_ic_right"])
    delta = monthly.rank_ic_left - monthly.rank_ic_right
    lo, hi = ic_interval(delta, config)
    comparison = dict(paired_rows=int(monthly.paired_rows.sum()), months=len(monthly),
                left_ic=monthly.rank_ic_left.mean(), right_ic=monthly.rank_ic_right.mean(), delta=delta.mean(),
                newey_west_2lag_t=_nw_t(delta, lags=config["evaluation"]["newey_west_lags"]),
                bootstrap_ci_low=lo, bootstrap_ci_high=hi, total_joint_labeled_rows=len(joint))
    if len(joint) and left.get("return_units", pd.Series(False, index=left.index)).all() and right.get(
        "return_units", pd.Series(False, index=right.index)
    ).all():
        for side in ("left", "right"):
            error = joint[f"prediction_{side}"] - joint[f"actual_return_{side}"]
            comparison[f"{side}_mae"] = error.abs().mean()
            comparison[f"{side}_rmse"] = float(np.sqrt(error.pow(2).mean()))
        comparison["delta_mae"] = comparison["left_mae"] - comparison["right_mae"]
        comparison["delta_rmse"] = comparison["left_rmse"] - comparison["right_rmse"]
    return comparison


def paired_comparisons(predictions, panel, config):
    available = {(a, b): x for (a, b), x in predictions.groupby(["sample_id", "model_id"], sort=True)}
    pairs = []
    for model, (_, sample, _) in EXPERIMENTS.items():
        pairs.extend((sample, model, baseline) for baseline in ["B2", "B3", "B4", "B5", "B6"]
                     if (sample, model) in available and (sample, baseline) in available)
    pairs.extend((sample, a, b) for sample, a, b in [
        ("S1", "E04", "E01"), ("S2", "E05", "E02"), ("S2", "E06", "E03"),
        ("S2", "E03", "E02"), ("S2", "E06", "E05"), ("S3", "E08", "E07"),
    ] if (sample, a) in available and (sample, b) in available)
    rows = []
    for sample, a, b in pairs:
        left, right = available[sample, a], available[sample, b]
        for stage in ("development_fit", "development_oof", "validation"):
            kind = "development_baseline" if stage == "development_fit" and b.startswith("B") else stage
            first = left.loc[left.prediction_kind.eq(stage)]
            second = right.loc[right.prediction_kind.eq(kind)]
            if first.empty or second.empty:
                continue
            if sample == "S2" and not first.index.equals(second.index):
                raise ValueError(f"{a} and {b} do not forecast the same S2 rows")
            rows.append(dict(sample_id=sample, left=a, right=b, prediction_kind=stage,
                             **paired_delta(first, second, panel.month, config)))
    return pd.DataFrame(rows)


def evaluation_tables(predictions, panel, config):
    settings = config["evaluation"]
    monthly, market = monthly_statistics(predictions, panel, settings["min_securities"])
    summary = aggregate(monthly, settings["newey_west_lags"])
    regime = aggregate(market.dropna(subset="regime"), settings["newey_west_lags"], regime=True)
    full = summary.loc[summary.market.eq("pooled")]
    baselines = full.loc[full.model_id.str.startswith("B")].copy()
    models = full.loc[full.model_id.str.startswith("E")]
    by_market = pd.concat([summary.loc[summary.market.ne("pooled")].assign(scope="overall"),
                           regime.assign(scope="regime")], ignore_index=True)
    paired = paired_comparisons(predictions, panel, config)
    rim = paired.loc[
        (paired.left.eq("E03") & paired.right.eq("E02")) | (paired.left.eq("E06") & paired.right.eq("E05"))
    ]
    return {
        "baseline_performance": baselines,
        "model_performance_summary": models,
        "model_performance_by_market": by_market,
        "monthly_rank_ic": monthly[[*IDENTIFIERS, "month", "market", "rank_ic", "formed_rows", "labeled_rows",
                                    "evaluated_rows"]],
        "monthly_quantile_returns": monthly[[*IDENTIFIERS, "month", "market", *QUINTILES,
                                             "spread", "formed_rows", "labeled_rows"]],
        "paired_model_comparison": paired,
        "rim_incremental_effect": rim,
    }
