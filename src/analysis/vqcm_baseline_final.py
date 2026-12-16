"""Run the final STEP 42 feature and training-sample comparisons."""

from hashlib import sha256 as bytes_sha256
import json
import platform
import subprocess

import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn

from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as metrics
from . import vqcm_baseline_models as models
from .vqcm_feature_selection import sha256


Y = data.Y
STAGES = ("development_fit", "development_oof", "validation")
PAIRS = {
    "fcf_incremental_effect": ("E1", "E2", "S9"),
    "fcf_sample_expansion_effect": ("E3", "E2", "S9"),
    "rim_incremental_effect": ("E5", "E4", "S10"),
    "missing_sample_expansion_effect": ("E6", "E5", "S10"),
}


def primary_sample(model_id):
    return models.FINAL_DESIGN[model_id.split("_", 1)[0]][0]


def evaluate_on(prediction, panel, sample):
    return prediction.loc[panel[sample].reindex(prediction.index).to_numpy()].assign(sample_id=sample)


def split_stages(frame):
    return {stage: group for stage, group in frame.groupby("prediction_kind", sort=False)}


def evaluate_models(panel, forecasts, primary, config):
    monthly, market = metrics.monthly_statistics(forecasts, panel, config["evaluation"]["min_securities"])
    lags = config["evaluation"]["newey_west_lags"]
    summary = metrics.aggregate(monthly, lags)
    total = summary.loc[summary.market.eq("pooled")].copy()
    baseline = total.loc[total.model_id.str.startswith("B")].copy()
    models_only = total.loc[total.model_id.str.startswith("E")].copy()
    models_only["train_sample"] = models_only.model_id.map(primary_sample)
    models_only["evaluation_scope"] = np.where(models_only.train_sample.eq(models_only.sample_id), "native", "common")
    market_table = pd.concat([summary.loc[summary.market.ne("pooled")].assign(scope="overall"),
                             metrics.aggregate(market.dropna(subset="regime"), lags, regime=True).assign(scope="regime")],
                             ignore_index=True)
    paired, effects = comparison_tables(panel, forecasts, primary, models_only, config)
    return {
        "model_performance_summary": models_only, "baseline_performance": baseline,
        "monthly_model_performance": monthly,
        "model_performance_by_market": market_table, "paired_model_comparison": paired,
        "monthly_rank_ic": monthly[[*metrics.IDENTIFIERS, "month", "market", "rank_ic", "formed_rows",
                                    "labeled_rows", "evaluated_rows"]],
        "monthly_quantile_returns": monthly[[*metrics.IDENTIFIERS, "month", "market", *metrics.QUINTILES,
                                             "spread", "formed_rows", "labeled_rows"]],
        **effects,
    }


def comparison_tables(panel, forecasts, primary, summary, config):
    lookup = {(sample, model): split_stages(rows)
              for (sample, model), rows in forecasts.groupby(["sample_id", "model_id"], sort=False)}
    rows = []

    def compare(sample, left, right, comparison):
        a, b = lookup[sample, left], lookup.get((sample, right), {})
        for stage in STAGES:
            other_stage = "development_baseline" if stage == "development_fit" and right.startswith("B") else stage
            if stage not in a or other_stage not in b:
                continue
            one, two = a[stage], b[other_stage]
            same = one.index.equals(two.index)
            if not same and not right.startswith("B"):
                raise ValueError(f"Evaluation listing keys differ for {sample}, {left}, {right}, {stage}")
            scope = "same" if same else "rim_intersection" if right == "B4" else "baseline_intersection"
            rows.append(dict(sample_id=sample, left=left, right=right, prediction_kind=stage,
                             comparison=comparison, formation_scope=scope,
                             signal_intersection=len(one.index.intersection(two.index)),
                             **metrics.paired_delta(one, two, panel.month, config)))

    for model_id in primary:
        exp = model_id.split("_", 1)[0]
        for sample in models.FINAL_DESIGN[exp][2]:
            for baseline in ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8_variable"]:
                compare(sample, model_id, baseline, "baseline")
    for experiment, (sample, _, _, _) in models.FINAL_DESIGN.items():
        compare(sample, f"{experiment}_LGBM", f"{experiment}_EN", "algorithm")
    for effect, (left, right, sample) in PAIRS.items():
        for algorithm in ("EN", "LGBM"):
            compare(sample, f"{left}_{algorithm}", f"{right}_{algorithm}", effect)
    paired = pd.DataFrame(rows)
    effects = {}
    for effect in PAIRS:
        selected = paired.loc[paired.comparison.eq(effect)].copy()
        for side in ("left", "right"):
            selected[f"{side}_train_sample"] = selected[side].map(primary_sample)
            selected[f"{side}_train_actual_rows"] = selected[f"{side}_train_sample"].map({
                sample: int((panel[sample] & panel.split.eq("development") & panel[Y].notna()).sum())
                for sample in config["sample_conditions"]
            })
        native = summary.loc[summary.prediction_kind.eq("validation") & summary.evaluation_scope.eq("native")]
        selected["left_native_validation_ic"] = selected.left.map(native.set_index("model_id").mean_rank_ic)
        selected["left_native_validation_rows"] = selected.left.map(native.set_index("model_id").observed_rows)
        selected["extra_training_rows"] = selected.left_train_actual_rows - selected.right_train_actual_rows
        effects[effect] = selected
    return paired, effects


def reconcile_coverage(tables, root, config):
    relative = config["final_design"]["step41_coverage"]
    ref = pd.read_csv(root / relative)
    names = {"signal_universe": "signal_universe", "S1": "S9", "S2": "S10", "S3": "SG",
             "comparison_without_fcf": "S8"}
    old = ref.loc[ref.market.eq("ALL") & ref["sample"].isin(names)].copy()
    old["sample"] = old["sample"].map(names)
    old = old[["split", "delisted_history", "sample", "available_rows", "available_actual_rows"]].rename(
        columns={"available_rows": "step41_signal_rows", "available_actual_rows": "step41_actual_rows"}
    )
    keys = ["split", "delisted_history", "sample"]
    new = tables["delisted_sample_coverage"].merge(old, on=keys, validate="one_to_one")
    new["actual_difference"] = new.actual_rows - new.step41_actual_rows
    new["signal_difference"] = new.signal_rows - new.step41_signal_rows
    new["counts_match"] = new.actual_difference.eq(0) & new.signal_difference.eq(0)
    return new, {relative: sha256(root / relative)}


def final_leakage(panel, ranks, folds, forecasts, config):
    from .vqcm_baseline import leakage_audit

    legacy_names = panel.assign(S1=panel.S9, S2=panel.S10)
    existing = leakage_audit(legacy_names, ranks, folds, forecasts, config)
    failures = {
        "fold_training_settlement_overlap": int(folds.last_training_settlement.ge(folds.start_validation).sum()),
        "fold_validation_settlement_overlap": int(folds.last_validation_settlement.ge(folds.stop_validation).sum()),
        "signal_ranks_changed_by_missing_labels": int(not ranks.equals(data.market_percentiles(panel, ranks.columns.tolist()))),
        "sample_inclusion": int(((panel.S10 & ~panel.S9) | (panel.S9 & ~panel.S8) | (panel.S10 & ~panel.SG)).sum()),
    }
    if any(failures.values()):
        raise ValueError(f"Final STEP 42 validation failed: {failures}")
    return pd.concat([existing, pd.DataFrame([
        dict(check=name, violations=count, status="passed") for name, count in failures.items()
    ])], ignore_index=True)


def experiment_dictionary(config):
    rows = []
    for exp, (sample, count, evaluation, old) in models.FINAL_DESIGN.items():
        for suffix, algorithm, previous in zip(("EN", "LGBM"), (models.ELASTIC, models.LGBM), old, strict=True):
            rows.append(dict(experiment_id=exp, model_id=f"{exp}_{suffix}", algorithm=algorithm,
                             feature_set=f"F{count}", features="|".join(config[f"features_{count}"]),
                             train_sample=sample, primary_evaluation=evaluation[0],
                             common_evaluations="|".join(evaluation[1:]),
                             published_model_id=previous, published_sample={"S9": "S1", "S10": "S2", "SG": "S3"}.get(sample)
                             if previous else None))
    return pd.DataFrame(rows)


def write_final_predictions(primary, panel, destination):
    destination.mkdir(parents=True, exist_ok=True)
    keys = panel[[*data.LISTING_KEY, "split", data.STATUS]]
    for kind in STAGES:
        blocks = []
        for model_id, prediction in primary.items():
            forecast = prediction.loc[prediction.prediction_kind.eq(kind)].join(keys)
            forecast["prediction_rank"] = forecast.groupby(["dt", "market"]).prediction.rank(method="average")
            forecast["label_status"] = forecast[data.STATUS].where(forecast.actual_return.notna())
            forecast["fold_id"] = forecast.fold_id.astype("Int16")
            forecast["experiment_id"] = model_id.split("_", 1)[0]
            forecast["algorithm"] = models.FINAL_EXPERIMENTS[model_id][0]
            forecast["train_sample"] = primary_sample(model_id)
            forecast["evaluation_sample"] = forecast.sample_id
            cols = [*data.LISTING_KEY, "split", "experiment_id", "model_id", "algorithm", "prediction_kind", "fold_id",
                    "train_sample", "evaluation_sample", "prediction", "prediction_rank", "actual_return",
                    "label_status", "reference_mean"]
            blocks.append(forecast[cols])
        pd.concat(blocks, ignore_index=True).to_parquet(
            destination / f"{kind}.parquet", index=False, compression="zstd"
        )


def run_final(config_path, input_root, output_root, analysis_root, config, *, figures, font):
    from . import vqcm_baseline_final_diagnostics as diagnostics

    panel, ranks, groups, tables, hashes, audit = data.load_panel(input_root, analysis_root, config)
    orientation = metrics.directions(panel, config)
    tables["feature_dictionary"]["baseline_direction"] = tables["feature_dictionary"].feature.map(
        {key: val["direction"] for key, val in orientation.items()}
    )
    tables["step41_sample_reconciliation"], reference = reconcile_coverage(tables, analysis_root, config)
    hashes.update(reference)
    folds = models.fold_diagnostics(panel, config)
    table_specs = experiment_dictionary(config)
    primary, choices, summaries, terms = {}, [], [], {models.ELASTIC: [], models.LGBM: []}
    sensitivities = []
    for model_id, spec in models.FINAL_EXPERIMENTS.items():
        algorithm = spec[0]
        scores, cv, report, weights = models.fit_experiment(panel, ranks, model_id, config, specification=spec)
        primary[model_id] = scores
        choices.append(cv)
        summaries.append(report)
        terms[algorithm].append(weights)
        print(f"{model_id} · {report['fit_rows']:,} · OOF IC {report['cv_rank_ic']:+.4f}", flush=True)
        if model_id.startswith("E5_"):
            sensitivities.append((scores, report, True))
            variants = (("rank_rim_raw", "rank_rim_winsorized") if report["representation"] == "rank"
                        else ("raw_rim", "winsorized_rim_rank"))
            for representation in variants:
                variant = f"{model_id}_{representation}"
                predicted, cv, train, _ = models.fit_experiment(
                    panel, ranks, variant, config, representations=[representation], specification=spec
                )
                choices.append(cv)
                sensitivities.append((predicted, train, False))
    training = pd.DataFrame(summaries)
    destination = output_root / "outputs" / config["stage_id"]
    write_final_predictions(primary, panel, destination / "predictions")
    print("기본 실험 예측을 저장하고 동일 표본 성능과 진단을 계산함", flush=True)
    evaluation = []
    for model_id, prediction in primary.items():
        experiment = model_id.split("_", 1)[0]
        evaluation.extend(evaluate_on(prediction, panel, sample) for sample in models.FINAL_DESIGN[experiment][2])
    baseline_samples = {sample: config[f"features_{count}"]
                        for sample, count in [("S8", 8), ("S9", 9), ("S10", 10), ("SG", 10)]}
    baselines = metrics.baseline_predictions(panel, ranks, groups, orientation, sample_features=baseline_samples)
    forecasts = pd.concat([baselines, *evaluation])
    tables.update({
        "data_leakage_audit": final_leakage(panel, ranks, folds, forecasts, config),
        "cross_validation_folds": folds, "cross_validation_results": pd.concat(choices, ignore_index=True),
        "experiment_dictionary": table_specs, "model_training_summary": training.assign(status="fitted"),
        "elastic_net_coefficients": pd.concat(terms[models.ELASTIC], ignore_index=True),
        "lightgbm_feature_importance": pd.concat(terms[models.LGBM], ignore_index=True),
    })
    tables.update(evaluate_models(panel, forecasts, primary, config))
    del forecasts, evaluation
    extra, reference = diagnostics.diagnostic_tables(
        panel, ranks, groups, primary, baselines, sensitivities, training, tables, input_root, analysis_root, config
    )
    tables.update(extra)
    hashes.update(reference)
    (destination / "tables").mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        rows.to_csv(destination / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    figure_names = []
    if figures:
        from .vqcm_baseline_final_figures import write_figures

        figure_names = write_figures(tables, destination / "figures", font)
    config_lf = config_path.read_bytes().replace(b"\r\n", b"\n")
    files = [path for folder in ("tables", "figures", "predictions") for path in (destination / folder).glob("*")
             if path.is_file() and (folder != "figures" or path.name in figure_names)]
    manifest = dict(stage=config["stage_id"], base_commit=config["source_commit"],
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=analysis_root, text=True).strip(),
                    config_sha256=sha256(config_path), config_lf_sha256=bytes_sha256(config_lf).hexdigest(),
                    inputs=hashes, sealed_oos=config["sealed_oos"], window=config["splits"],
                    eligible=audit, seed=config["seed"], threads=config["threads"], score_directions=orientation,
                    models=training[["model_id", "representation", "params", "final_iterations", "fit_rows"]]
                    .to_dict("records"),
                    environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                     pyarrow=pyarrow.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                     lightgbm=lightgbm.__version__),
                    source_sha256={path.relative_to(analysis_root).as_posix(): sha256(path)
                                   for path in sorted((analysis_root / "src/analysis").glob("vqcm_baseline*.py"))},
                    output_sha256={path.relative_to(destination).as_posix(): sha256(path) for path in sorted(files)},
                    figures=figure_names, table_rows={name: len(rows) for name, rows in tables.items()})
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return tables
