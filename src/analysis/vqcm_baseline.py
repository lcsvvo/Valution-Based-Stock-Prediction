"""Train and compare the STEP 42 VQCM baseline models on the CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn

from .vqcm_baseline_data import END, ENTRY, ENTRY_STATUS, LISTING_KEY, SETTLED, STATUS, Y, load_panel, write_datasets
from .vqcm_baseline_metrics import baseline_predictions, directions, evaluation_tables
from .vqcm_baseline_models import EXPERIMENTS, fold_diagnostics, fit_experiment
from .vqcm_feature_selection import sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/42_vqcm_baseline.json"


def leakage_audit(panel, ranks, folds, forecasts, config):
    fit = forecasts.actual_return.notna()
    row_meta = panel.loc[forecasts.index, [Y, STATUS, ENTRY_STATUS]].reset_index(drop=True)
    reported = forecasts.actual_return.reset_index(drop=True)
    holdout = pd.Timestamp(config["sealed_oos"][0])
    gates = {
        "duplicate_listing_month": int(panel.duplicated(LISTING_KEY).sum()),
        "oos_signal_rows": int(panel.dt.ge(holdout).sum()),
        "oos_actual_label_end": int((panel[Y].notna() & panel[END].ge(holdout)).sum()),
        "nonobserved_or_unverified_target": int((panel[Y].notna() &
            ~(panel[STATUS].eq("observed") & panel[ENTRY_STATUS].eq("verified"))).sum()),
        "actual_target_not_after_signal": int((panel[Y].notna() & ~(panel[ENTRY].gt(panel.dt)
                                                                  & panel[END].gt(panel[ENTRY]))).sum()),
        "fit_target_outside_split": sum(int((panel[Y].notna() & panel.split.eq(split) &
            (panel[END].ge(pd.Timestamp(stop)) | panel[SETTLED].ge(pd.Timestamp(stop)))).sum())
            for split, (_, stop) in config["splits"].items()),
        "fold_training_label_overlap": int(folds.last_training_label_end.ge(folds.start_validation).sum()),
        "fold_validation_label_overlap": int(folds.last_validation_label_end.ge(folds.stop_validation).sum()),
        "market_ranks_using_different_universe": int(not ranks.notna().equals(panel[ranks.columns].notna())),
        "predictor_allowlist_mismatch": len(set(ranks) ^ set(config["features_10"])),
        "forecast_actual_mismatch": int((reported.notna() & reported.ne(row_meta[Y])).sum()),
        "forecast_actual_status_mismatch": int((fit.to_numpy() &
            ~row_meta[STATUS].eq("observed").fillna(False).to_numpy()).sum()),
        "s1_has_missing_predictors": int(panel.loc[panel.S1, config["features_9"]].isna().any(axis=1).sum()),
        "s2_has_missing_predictors": int(panel.loc[panel.S2, config["features_10"]].isna().any(axis=1).sum()),
    }
    if any(gates.values()):
        raise ValueError(f"STEP 42 leakage or data consistency check failed: {gates}")
    return pd.DataFrame([dict(check=key, violations=value, status="passed") for key, value in gates.items()])


def write_predictions(forecasts, panel, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for split, name in (("development", "development"), ("internal_validation", "validation")):
        keys = panel.loc[panel.split.eq(split), [*LISTING_KEY, "split", STATUS]]
        forecast = forecasts.loc[forecasts.index.isin(keys.index)].join(keys)
        forecast["label_status"] = forecast[STATUS].where(forecast.actual_return.notna())
        forecast["fold_id"] = forecast.fold_id.astype("Int16")
        cols = [*LISTING_KEY, "split", "sample_id", "model_id", "prediction_kind", "fold_id", "prediction",
                "actual_return", "label_status", "return_units"]
        forecast[cols].to_parquet(destination / f"{name}_predictions.parquet", index=False, compression="zstd")


def run(config_path=CONFIG, input_root=ROOT, output_root=ROOT, *, figures=True, font=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "final_design" in config:
        from .vqcm_baseline_final import run_final

        return run_final(config_path, input_root.resolve(), output_root.resolve(), ROOT, config,
                         figures=figures, font=font)
    panel, ranks, groups, tables, hashes, input_audit = load_panel(input_root.resolve(), ROOT, config)
    planned = config["stage_id"]
    results = output_root / "outputs" / planned
    dataset = output_root / "data/processed" / planned
    print(f"STEP 41 재현 {len(panel):,} 거래 적격 행, 검증된 RIM {panel.rim.notna().sum():,}건", flush=True)
    orientation = directions(panel, config)
    tables["feature_dictionary"]["baseline_direction"] = tables["feature_dictionary"].feature.map(
        {key: value["direction"] for key, value in orientation.items()}
    )
    folds = fold_diagnostics(panel, config)
    models, cv, training, elastic, boost = [], [], [], [], []
    for model_id, (algorithm, sample, features) in EXPERIMENTS.items():
        support = folds.loc[folds.sample_id.eq(sample), ["train_rows", "validation_rows"]]
        if (support < config["evaluation"]["min_securities"]).any(axis=None) or (
            features == 10 and not panel.rim.notna().any()
        ):
            training.append(dict(model_id=model_id, algorithm=algorithm, sample_id=sample, features=features,
                                 status="deferred_insufficient_verified_sample"))
            print(f"{model_id} 보류 · 시점 검증 공통표본 부족", flush=True)
            continue
        prediction, selection, report, weights = fit_experiment(panel, ranks, model_id, config)
        models.append(prediction)
        cv.append(selection)
        training.append(dict(report, status="fitted"))
        (elastic if algorithm == "Elastic Net" else boost).append(weights)
        print(f"{model_id} {algorithm} {sample} · 교차검증 IC {report['cv_rank_ic']:+.4f}", flush=True)
    forecasts = pd.concat([baseline_predictions(panel, ranks, groups, orientation), *models])
    tables["data_leakage_audit"] = leakage_audit(panel, ranks, folds, forecasts, config)
    tables["cross_validation_folds"] = folds
    tables["cross_validation_results"] = pd.concat(cv, ignore_index=True)
    tables["model_training_summary"] = pd.DataFrame(training)
    tables["elastic_net_coefficients"] = pd.concat(elastic, ignore_index=True)
    tables["lightgbm_feature_importance"] = pd.concat(boost, ignore_index=True)
    tables.update(evaluation_tables(forecasts, panel, config))
    print(f"{len(forecasts):,}개 점수와 예측을 평가함", flush=True)
    write_datasets(panel, config, dataset)
    write_predictions(forecasts, panel, results / "predictions")
    (results / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    manifest = dict(
        stage=planned, base_commit=config["source_commit"], config_sha256=sha256(config_path), inputs=hashes,
        window=config["splits"], sealed_oos=config["sealed_oos"], allowed_features=config["features_10"],
        audit=input_audit, score_directions=orientation, seed=config["seed"], threads=config["threads"],
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         pyarrow=pyarrow.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                         lightgbm=lightgbm.__version__),
        table_rows={name: len(table) for name, table in tables.items()},
    )
    (dataset / "feature_manifest.json").write_text(json.dumps({
        "stage": planned, "feature_names": config["features_10"], "keys": LISTING_KEY, "units": "ratio",
        "sample_conditions": config["sample_conditions"], "label": config["label"], "input_sha256": hashes,
        "row_levels": "One row per listing-month; labels stored separately and only where observed and split-safe",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if figures:
        from .vqcm_baseline_figures import write_figures

        manifest["figures"] = write_figures(tables, results / "figures", font=font)
    (results / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run(args.config, args.input_root, args.output_root, figures=not args.no_figures, font=args.font)


if __name__ == "__main__":
    main()
