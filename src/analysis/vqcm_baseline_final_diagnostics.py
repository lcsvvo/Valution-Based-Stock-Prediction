"""Evaluate STEP 42 cohort, provenance, historical and sensitivity diagnostics."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as metrics
from . import vqcm_baseline_models as models
from . import vqcm_feature_selection as step41


Y = data.Y


def cohort_results(panel, primary, config):
    rows = []
    lookup = panel[["month", "market", "delisted_history", "corp_code", *data.IDENTITY[1:]]].copy()
    for model, forecasts in primary.items():
        forecasts = forecasts.join(lookup)
        for stage, frame in forecasts.groupby("prediction_kind", sort=False):
            for month, cross in frame.groupby("month", sort=True):
                for market, section in [("pooled", cross), *cross.groupby("market", sort=True)]:
                    percentile = (section.prediction.rank() - .5) / len(section)
                    for cohort, members in section.groupby("delisted_history"):
                        selected = percentile.loc[members.index].ge(.8)
                        result = metrics.score_cross_section(members, config["evaluation"]["min_securities"])
                        rows.append(dict(model_id=model, sample_id=members.sample_id.iat[0], prediction_kind=stage,
                                         month=month, market=market, delisted_history=cohort,
                                         top_rows=int(selected.sum()), **result))
    monthly = pd.DataFrame(rows)
    reports = []
    for keys, members in monthly.groupby(["model_id", "sample_id", "prediction_kind", "market", "delisted_history"]):
        ic = members.rank_ic.dropna()
        n = int(members.labeled_rows.sum())
        reports.append(dict(zip(["model_id", "sample_id", "prediction_kind", "market", "delisted_history"],
                                keys, strict=True),
                            eligible_predictions=int(members.formed_rows.sum()), actual_rows=n,
                            valid_ic_months=len(ic), mean_rank_ic=ic.mean(),
                            months_fewer_than_min=int(members.labeled_rows.lt(config["evaluation"]["min_securities"]).sum()),
                            mae=members.abs_error.sum() / n if n else np.nan,
                            rmse=np.sqrt(members.sq_error.sum() / n) if n else np.nan,
                            top_rows=int(members.top_rows.sum())))
    summary = pd.DataFrame(reports)
    denominators = summary.groupby(["model_id", "prediction_kind", "market"]).top_rows.transform("sum")
    summary["share_of_market_top_quintile"] = summary.top_rows.div(denominators.where(denominators.gt(0)))
    # Listing and issuer counts describe the full cohort and are deduplicated across months.
    unique = []
    for model, forecasts in primary.items():
        sample = forecasts.sample_id.iat[0]
        enriched = forecasts.join(lookup).join(panel[Y].rename("full_split_actual"))
        enriched = pd.concat([enriched, enriched.assign(market="pooled")])
        for (kind, market, cohort), part in enriched.groupby(["prediction_kind", "market", "delisted_history"]):
            eligible = panel.loc[(panel.market.eq(market) | (market == "pooled")) & panel.delisted_history.eq(cohort)
                                 & panel.split.eq("internal_validation" if kind == "validation" else "development")]
            if kind == "development_oof":
                eligible = eligible.loc[eligible.dt.dt.year.isin(config["fold_validation_years"])]
            labeled = part.loc[part.actual_return.notna()]
            unique.append(dict(model_id=model, sample_id=sample, prediction_kind=kind, market=market,
                               delisted_history=cohort, signal_universe_rows=len(eligible),
                               excluded_by_sample=len(eligible) - len(part),
                               predicted_missing_actual=len(part) - len(labeled),
                               no_split_eligible_label=int(part.full_split_actual.isna().sum()),
                               fold_boundary_purged=int((part.full_split_actual.notna() & part.actual_return.isna()).sum()),
                               actual_unique_listings=len(labeled[data.IDENTITY].drop_duplicates()),
                               actual_verified_issuers=labeled.corp_code.nunique()))
    return summary.merge(pd.DataFrame(unique), on=[
        "model_id", "sample_id", "prediction_kind", "market", "delisted_history"
    ], validate="one_to_one")


def attach_roe_amount_evidence(extremes, root, settings, history):
    keys = ["dt", *data.IDENTITY]
    columns = [
        "scope", "roe_numerator", "opening_equity", "roe_closing_equity", "roe_numerator_currency",
        "opening_equity_currency", "equity_currency", "roe_verified_ratio", "financial_available_on",
        "source_input_available_on",
    ]
    parts = []
    for year, rows in extremes.groupby(extremes.dt.dt.year):
        path = root / settings["accounting_partition"].format(year=year)
        subset = pd.read_parquet(path, columns=[*keys, *columns],
                                 filters=[("dt", "in", sorted(rows.dt.unique())), *history])
        parts.append(subset.rename(columns={"scope": "accounting_scope"}))
    joined = extremes.merge(pd.concat(parts, ignore_index=True), on=keys, how="left", validate="one_to_one")
    numeric = ["roe_numerator", "opening_equity", "roe_closing_equity"]
    joined["roe_equity_average_krw"] = joined[numeric[1:]].mean(axis=1, skipna=False)
    accounting_available = joined[["financial_available_on", "source_input_available_on"]].max(axis=1)
    currencies = ["roe_numerator_currency", "opening_equity_currency", "equity_currency"]
    comparable = (accounting_available.le(joined.dt) & joined[currencies].eq("KRW").fillna(False).all(axis=1)
                  & joined.opening_equity.gt(0) & joined.roe_closing_equity.gt(0)
                  & data.finite_match(joined.roe_verified_ratio, joined.roe))
    joined["roe_amount_replay_matches"] = comparable & data.finite_match(
        joined.roe_numerator.div(joined.roe_equity_average_krw.where(comparable)), joined.roe
    )
    return joined


def rim_extremes(panel, root, config):
    settings = config["rim"]
    field = settings["column"]
    count = config["final_design"]["rim_extreme_rows_per_split"]
    biggest = (panel.loc[panel.rim.notna(), [*data.LISTING_KEY, "split", "rim"]]
               .sort_values("rim", ascending=False).groupby("split").head(count).copy())
    biggest["value_rank"] = biggest.groupby("split").rim.rank(method="first", ascending=False).astype(int)
    dates = [pd.Timestamp(value) for value in sorted(biggest.dt.unique())]
    filters = [("dt", "in", dates), *data.history_filter(config)]
    source_column = f"{field}_src"
    source = pd.read_parquet(root / config["panel"]["path"], columns=[
        *data.KEY, source_column, "close", "q_roe_scope", "q_roe_receipt", f"{field}_roe_receipt",
        f"{field}_roe_available_on", f"{field}_period_end", f"{field}_bps_available_on",
        f"{field}_bps_period_end",
    ], filters=filters)
    largest = biggest.merge(source, on=data.KEY, validate="one_to_one")
    evidence = pd.read_parquet(root / settings["inputs"]["rim"], columns=[
        *data.KEY, "roe", "bps_krw", "bps_source", "ke", "close", "roe_source", "rcept_no",
    ], filters=filters).rename(columns={"close": "proof_close", "rcept_no": "proof_roe_receipt"})
    legacy_source = "S31.ep_recovery.undervaluation_nogrowth"
    evidence["release_source"] = legacy_source
    supplements = []
    for name, spec in settings["release_evidence"].items():
        release = pd.read_parquet(root / spec["path"], filters=filters)
        if name == "delisted":
            release = release.rename(columns={"q_roe": "roe", "q_roe_scope": "roe_scope"})
            release["release_source"] = data.DELISTED_SOURCE
        else:
            release["release_source"] = data.CORRECTED_SOURCE
        release = release.rename(columns={"close": "proof_close", "roe_receipt": "proof_roe_receipt"})
        supplements.append(release.reindex(columns=[*evidence.columns, "roe_scope", "equity", "equity_scope",
                                                   "equity_definition", "bps_filing_implausible"]))
    selected = largest.merge(pd.concat([evidence, *supplements], ignore_index=True),
                             left_on=[*data.KEY, source_column], right_on=[*data.KEY, "release_source"],
                             how="left", validate="one_to_one")
    if selected[["roe", "bps_krw", "ke", "proof_close"]].isna().any(axis=None):
        raise ValueError("Highest eligible RIM rows are missing their source values")
    rim_receipt = selected[f"{field}_roe_receipt"]
    same_receipt = rim_receipt.notna() & rim_receipt.eq(selected.q_roe_receipt)
    selected["roe_scope"] = selected.roe_scope.fillna(selected.q_roe_scope.where(same_receipt))
    selected["fair_price_krw"] = (selected.bps_krw * selected.roe / selected.ke).clip(lower=0)
    selected["replayed_rim"] = selected.fair_price_krw.div(selected.proof_close) - 1
    selected["same_price_krw"] = data.finite_match(selected.proof_close, selected.close, rtol=1e-7, atol=1e-5)
    selected["formula_matches"] = data.finite_match(selected.rim, selected.replayed_rim)
    selected["bps_positive"] = selected.bps_krw.gt(0)
    selected["ke_positive_at_most_30pct"] = selected.ke.gt(0) & selected.ke.le(.30)
    selected["roe_ratio_abs_gt_1"] = selected.roe.abs().gt(1)
    selected["positive_release_equity"] = selected.equity.notna() & selected.equity.gt(0)
    if not selected[["same_price_krw", "formula_matches", "bps_positive", "ke_positive_at_most_30pct"]].all(axis=None):
        raise ValueError("An extreme RIM fails its stored price, formula, positive BPS or Ke check")
    values = attach_roe_amount_evidence(selected, root, settings, data.history_filter(config))
    return values.sort_values(["split", "value_rank"])


def rim_sensitivity(panel, variants, config):
    forecasts = pd.concat([scores for scores, _, _ in variants])
    monthly, _ = metrics.monthly_statistics(forecasts, panel, config["evaluation"]["min_securities"])
    result = metrics.aggregate(monthly, config["evaluation"]["newey_west_lags"])
    setup = pd.DataFrame([dict(report, primary_fit=primary) for _, report, primary in variants])
    setup["rim_transform"] = setup.representation.map({
        "rank": "rank", "winsorized_rim_rank": "rank", "raw_rim": "raw", "rank_rim_raw": "raw",
        "winsorized": "winsorized", "rank_rim_winsorized": "winsorized",
    })
    setup["other_feature_representation"] = np.where(setup.representation.str.startswith("rank"), "rank", "winsorized")
    return result.merge(setup[["model_id", "algorithm", "representation", "rim_transform",
                               "other_feature_representation", "primary_fit", "params", "final_iterations",
                               "cv_rank_ic", "fit_rows"]], on="model_id", validate="many_to_one")


def old_comparison(panel, primary, baseline, tables, root, analysis_root, config):
    settings = config["final_design"]
    history = analysis_root / "outputs/42_vqcm_baseline/tables"
    prior_model = history / "model_performance_summary.csv"
    prior_base = history / "baseline_performance.csv"
    prior_predictions = root / settings["published_validation"]
    hashes = {str(path.relative_to(analysis_root if path in (prior_model, prior_base) else root).as_posix()):
              step41.sha256(path) for path in (prior_model, prior_base, prior_predictions)}
    reference = pd.concat([pd.read_csv(prior_model), pd.read_csv(prior_base)])
    reference = reference.loc[reference.prediction_kind.eq("validation")].set_index(["sample_id", "model_id"])
    current = pd.concat([tables["model_performance_summary"], tables["baseline_performance"]])
    current = current.loc[current.prediction_kind.eq("validation")].set_index(["sample_id", "model_id"])
    prior = pd.read_parquet(prior_predictions, columns=[
        *data.LISTING_KEY, "sample_id", "model_id", "prediction", "actual_return", "return_units"
    ], filters=[("dt", ">=", pd.Timestamp("2022")), ("dt", "<", pd.Timestamp("2024"))])
    final_keys = panel[data.LISTING_KEY].reset_index(names="panel_row")
    aligned = prior.merge(final_keys, on=data.LISTING_KEY, how="inner", validate="many_to_one").set_index("panel_row")
    new = pd.concat([baseline, *primary.values()])
    new = new.loc[new.prediction_kind.eq("validation")]
    history_blocks = {(sample, model): rows for (sample, model), rows in aligned.groupby(["sample_id", "model_id"])}
    final_blocks = {(sample, model): rows for (sample, model), rows in new.groupby(["sample_id", "model_id"])}
    definitions = [(r.published_sample, r.published_model_id, r.primary_evaluation, r.model_id)
                   for r in tables["experiment_dictionary"].dropna(subset="published_model_id").itertuples()]
    for new_sample, old_sample in [("S9", "S1"), ("S10", "S2"), ("SG", "S3")]:
        definitions.extend((old_sample, key, new_sample, key) for key in data_baseline_ids())
    reports = []
    for old_sample, old_id, new_sample, model_id in definitions:
        a, b = final_blocks[new_sample, model_id], history_blocks[old_sample, old_id]
        common = metrics.paired_delta(a, b, panel.month, config)
        first, second = reference.loc[(old_sample, old_id)], current.loc[(new_sample, model_id)]
        reports.append(dict(comparison="published_and_fixed_evaluation", published_model_id=old_id,
                            model_id=model_id, published_sample=old_sample, sample_id=new_sample,
                            published_native_ic=first.mean_rank_ic, final_native_ic=second.mean_rank_ic,
                            published_native_actual_rows=first.observed_rows, final_native_actual_rows=second.observed_rows,
                            published_non_spac_evaluation_rows=int(b.actual_return.notna().sum()), **common))
    return pd.DataFrame(reports), hashes


def data_baseline_ids():
    return ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]


def controlled_financial_replay(panel, ranks, training, root, analysis_root, config):
    # Freeze the final E1 tuning choices and all listing-month keys. Only feature values vary.
    path = analysis_root / config["final_design"]["published_config"]
    original = json.loads(path.read_text(encoding="utf-8"))
    old_path = analysis_root / original["step41_config"]
    original_step41 = json.loads(old_path.read_text(encoding="utf-8"))
    if original_step41["splits"] != config["splits"]:
        raise ValueError("STEP 42 historical control uses different time boundaries")
    old, _, hashes, _ = step41.load_inputs(root, original_step41)
    hashes.update({path.relative_to(analysis_root).as_posix(): step41.sha256(path),
                   old_path.relative_to(analysis_root).as_posix(): step41.sha256(old_path)})
    fields = config["features_9"]
    old = panel[data.LISTING_KEY].reset_index(names="panel_row").merge(
        old[[*data.LISTING_KEY, Y, *fields]], on=data.LISTING_KEY, validate="one_to_one"
    ).set_index("panel_row").reindex(panel.index)
    if old.dt.isna().any():
        raise ValueError("Old panel does not cover the final non-SPAC listing universe")
    both = old[Y].notna() & panel[Y].notna()
    if not old.loc[both, Y].eq(panel.loc[both, Y]).all():
        raise ValueError("Legacy and final labels differ within the controlled comparison")
    qualified = panel.S9 & old[fields].notna().all(axis=1)
    fit = panel.index[qualified & both & panel.split.eq("development")]
    test = panel.index[qualified & panel.split.eq("internal_validation")]
    old_rank = data.market_percentiles(old, fields)
    rows = []
    for suffix in ("EN", "LGBM"):
        model_id = f"E1_{suffix}"
        record = training.set_index("model_id").loc[model_id]
        algorithm = record.algorithm
        params = json.loads(record.params)
        rep = record.representation
        predictions = {}
        for version, design in (("old", old_rank if rep == "rank" else old),
                                ("final", ranks if rep == "rank" else panel)):
            selected = design[fields]
            with threadpool_limits(limits=config["threads"]):
                processor = models.Preprocessor(rep, algorithm, False,
                                                config["preprocessing"]["clip_quantiles"]).fit(selected.loc[fit])
                model, _, converged = models.fit_model(
                    algorithm, params, processor.transform(selected.loc[fit]), panel.loc[fit, Y], config,
                    iterations=int(record.final_iterations) if algorithm == models.LGBM else None
                )
                estimate = model.predict(processor.transform(selected.loc[test]))
            if not converged:
                raise ValueError("Fixed-parameter historical control did not converge")
            predictions[version] = pd.DataFrame(dict(prediction=estimate, actual_return=panel.loc[test, Y],
                                                     return_units=True), index=test)
        rows.append(dict(comparison="fixed_train_evaluation_and_parameters", published_model_id=None,
                         model_id=model_id, sample_id="S9", representation=rep, fixed_params=record.params,
                         fixed_training_rows=len(fit), fixed_evaluation_signals=len(test),
                         **metrics.paired_delta(predictions["final"], predictions["old"], panel.month, config)))
    return pd.DataFrame(rows), hashes


def diagnostic_tables(panel, ranks, groups, primary, baseline, variants, training, tables, root, analysis_root, config):
    from .vqcm_baseline_rim_exclusion import exclusion_sensitivity

    new_weights = tables["lightgbm_feature_importance"]
    lookup = {feature: group for group, features in groups.items() for feature in features}
    labeled = new_weights.assign(group=new_weights.feature.map(lookup))
    by_group = labeled.groupby(["model_id", "fold_id", "group"], sort=False)[["gain", "splits"]].sum().reset_index()
    for measure in ("gain", "splits"):
        total = by_group.groupby(["model_id", "fold_id"])[measure].transform("sum")
        by_group[f"{measure}_share"] = by_group[measure].div(total.where(total.gt(0)))
    history, hashes = old_comparison(panel, primary, baseline, tables, root, analysis_root, config)
    control, use = controlled_financial_replay(panel, ranks, training, root, analysis_root, config)
    hashes.update(use)
    extremes = rim_extremes(panel, root, config)
    annual, affected, excluded, use = exclusion_sensitivity(panel, extremes, primary, training, root, config)
    hashes.update(use)
    counts = []
    for sample in config["sample_conditions"]:
        members = ranks.loc[panel[sample], config["features_10" if sample in ("S10", "SG") else f"features_{sample[1:]}"]]
        fields = members.notna().sum(axis=1)
        for (split, market), keys in panel.loc[members.index].groupby(["split", "market"]).groups.items():
            grouped = fields.loc[keys].value_counts().sort_index()
            counts.extend(dict(sample_id=sample, split=split, market=market, feature_count=count,
                               used_rows=int(n), participating_groups=4) for count, n in grouped.items())
    return {
        "delisted_model_performance": cohort_results(panel, primary, config),
        "rim_extreme_value_audit": extremes,
        "rim_transformation_sensitivity": rim_sensitivity(panel, variants, config),
        "rim_source_error_evidence": annual,
        "rim_source_error_affected": affected.drop(columns="panel_row"),
        "rim_source_error_exclusion": excluded,
        "before_after_baseline_comparison": pd.concat([history, control], ignore_index=True),
        "feature_group_importance": by_group,
        "baseline_score_coverage": pd.DataFrame(counts),
    }, hashes
