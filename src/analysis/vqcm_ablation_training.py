"""STEP 43 input validation and training on STEP 42's purged folds."""

from hashlib import sha256 as hash_bytes
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as metrics
from . import vqcm_baseline_models as models
from .vqcm_feature_selection import sha256


Y = data.Y
ALGORITHMS = {"EN": models.ELASTIC, "LGBM": models.LGBM}
STAGES = ("development_fit", "development_oof", "validation")
CODES = ("V", "Q", "C", "M")
GROUPS = {"".join(pair): f"A{i:02d}" for i, pair in enumerate(
    (pair for n in range(1, 5) for pair in combinations(CODES, n)), 1
)}
INDIVIDUAL = {
    "V1": ("low_pbr",), "V2": ("m1",), "V3": ("low_pbr", "m1"),
    "M1-single": ("turnover",), "M2-single": ("volatility",), "M3-single": ("momentum_60d",),
    "M4-pair": ("turnover", "volatility"), "M5-pair": ("turnover", "momentum_60d"),
    "M6-pair": ("momentum_60d", "volatility"), "M7-full": ("turnover", "momentum_60d", "volatility"),
    "VM1": ("low_pbr", "turnover"), "VM2": ("low_pbr", "volatility"),
    "VM3": ("m1", "turnover"), "VM4": ("m1", "volatility"),
    "VM5": ("low_pbr", "turnover", "volatility"), "VM6": ("m1", "turnover", "volatility"),
    "VM7": ("low_pbr", "m1", "turnover", "volatility"),
}


def fields_for(groups, configuration):
    return [field for letter in groups for field in configuration[letter]]


def marginal_edges():
    return [(before, after, added) for before in GROUPS if len(before) < 4 for added in CODES
            if added not in before for after in ["".join(g for g in CODES if g in before + added)]]


def prepare(root, config):
    path = root / config["step42_config"]
    previous = json.loads(path.read_text(encoding="utf-8"))
    reference = config["step42_reference"]
    groups = config["groups"]
    if tuple(groups) != CODES or fields_for(CODES, groups) != previous["features_9"] or config["common_sample"] != "S9":
        raise ValueError("STEP 43 must use the existing ordered F9 groups on S9")
    panel, ranks, verified_groups, tables, hashes, audit = data.load_panel(root, root, previous)
    if {g: [f for f in vals if f != "rim"] for g, vals in verified_groups.items()} != groups:
        raise ValueError("STEP 42 feature lineage differs from the proposed groups")
    hashes[config["step42_config"]] = sha256(path)
    coverage = tables["sample_coverage"].loc[lambda x: x["sample"].eq("S9")].set_index("split")
    if (coverage.loc[["development", "internal_validation"], ["signal_rows", "actual_rows"]].to_numpy()
            != [[96542, 89909], [30269, 25210]]).any():
        raise ValueError("The final S9 signal or realized-return sample has changed")
    if not all((not panel.duplicated(data.LISTING_KEY).any(), panel.dt.lt("2024-01-01").all(),
                int(audit["spac_rows_excluded"]) == 3438, len(panel) == 244277)):
        raise ValueError("STEP 43 universe differs from the verified historical non-SPAC panel")
    if not {"regime_adaptive", "regime_fixed"}.issubset(panel.columns) or not panel.index.equals(ranks.index):
        raise ValueError("STEP 42 did not preserve both STEP 116 regime columns and listing alignment")
    orientation = metrics.directions(panel, previous)
    if any(orientation[name]["direction"] != -1 for name in ("turnover", "volatility", "momentum_60d")):
        raise ValueError("STEP 42 market signal orientation changed")
    orientation = {field: orientation[field] for field in previous["features_9"]}
    weighted = ranks[previous["features_9"]].multiply({field: value["direction"] for field, value in orientation.items()})
    return panel, ranks, weighted, previous, reference, hashes, audit, orientation


def rank_scores(weighted, groups, selected, fields=None):
    members = {g: [f for f in groups[g] if fields is None or f in fields] for g in selected}
    members = {group: names for group, names in members.items() if names}
    variable = weighted[[f for names in members.values() for f in names]].mean(axis=1)
    equal = pd.DataFrame({group: weighted[names].mean(axis=1) for group, names in members.items()})
    return equal.mean(axis=1, skipna=False), variable


def stage_frame(panel, score, config, mask, oof=None):
    selected = panel.loc[mask]
    train_mean = selected.loc[selected.split.eq("development"), Y].mean()
    frame = pd.DataFrame(dict(prediction=score.loc[selected.index], actual_return=selected[Y],
                              reference_mean=train_mean, fold_id=pd.NA,
                              prediction_kind=np.where(selected.split.eq("development"),
                                                       "development_fit", "validation")))
    if oof is not None:
        folded = oof.copy()
        folded["prediction"] = score.loc[folded.index]
        return pd.concat([frame, folded[frame.columns]])
    return frame


def baseline_scores(panel, weighted, groups):
    eq, var = rank_scores(weighted, groups, CODES)
    average = panel.loc[panel.S9 & panel.split.eq("development"), Y].mean()
    return {
        "B0": pd.Series(0., index=panel.index), "B1": pd.Series(average, index=panel.index),
        "B2": panel.low_pbr, "B3": panel.m1, "B4": -panel.turnover, "B5": -panel.volatility,
        "B6": -panel.momentum_60d, "B7": var, "B8": eq,
        "B9": weighted[["turnover", "volatility"]].mean(axis=1),
    }


def tuned_fit(panel, ranks, config, model_id, algorithm, fields):
    used = {**config, f"features_{len(fields)}": list(fields)}
    return models.fit_experiment(panel, ranks, model_id, used, specification=(algorithm, "S9", len(fields)))


def fixed_fit(panel, ranks, config, model_id, algorithm, fields, pick, sample, *, folds=False):
    representation = pick["representation"]
    params = json.loads(pick["params"])
    design = models.representation_design(panel, ranks, list(fields), representation)
    selected = panel.loc[panel[sample]]
    training = selected.loc[selected.split.eq("development") & selected[Y].notna()]
    allow_missing = sample == "SG9"

    def predict(train, signal):
        processor = models.Preprocessor(representation, algorithm, allow_missing,
                                         config["preprocessing"]["clip_quantiles"]).fit(design.loc[train.index])
        estimator, iterations, converged = models.fit_model(
            algorithm, params, processor.transform(design.loc[train.index]), train[Y], config,
            iterations=int(pick["final_iterations"]) if algorithm == models.LGBM else None,
        )
        if not converged:
            raise RuntimeError(f"{model_id}: fixed fit did not converge")
        return estimator.predict(processor.transform(design.loc[signal.index])), iterations

    with threadpool_limits(limits=config["threads"]):
        estimated, iterations = predict(training, selected)
        forecast = pd.DataFrame(dict(prediction=estimated, actual_return=selected[Y], fold_id=pd.NA,
                                     reference_mean=training[Y].mean(),
                                     prediction_kind=np.where(selected.split.eq("development"),
                                                              "development_fit", "validation")),
                                index=selected.index)
        if folds:
            parts = []
            for year, train, valid, signal in models.fold_rows(panel, config, sample):
                estimated, _ = predict(train, signal)
                parts.append(pd.DataFrame(dict(
                    prediction=estimated, actual_return=signal[Y].where(signal.index.isin(valid.index)),
                    fold_id=year, reference_mean=train[Y].mean(), prediction_kind="development_oof"
                ), index=signal.index))
            forecast = pd.concat([forecast, *parts])
    report = dict(model_id=model_id, algorithm=algorithm, sample_id=sample, representation=representation,
                  params=pick["params"], fit_rows=len(training), final_iterations=iterations)
    return forecast, report


def write_checkpoint(cache, scores, cv, report, weights):
    base = cache / report["model_id"]
    scores.to_parquet(base.with_suffix(".parquet"), compression="zstd")
    cv.to_csv(base.with_suffix(".cv.csv"), index=False)
    weights.to_csv(base.with_suffix(".weights.csv"), index=False)
    marker = base.with_suffix(".pending")
    marker.write_text(json.dumps(report) + "\n", encoding="utf-8")
    marker.replace(base.with_suffix(".json"))


def read_checkpoint(cache, model):
    base = cache / model
    report = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    return (pd.read_parquet(base.with_suffix(".parquet")), pd.read_csv(base.with_suffix(".cv.csv")),
            report, pd.read_csv(base.with_suffix(".weights.csv")))


def forecast_digest(frame):
    key_bytes = frame[data.LISTING_KEY].to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n")
    values = frame[["actual_return", "prediction"]].to_numpy(dtype="<f8", copy=True)
    values[:, 1] = values[:, 1].round(10)
    values[values == 0] = 0.0
    values[np.isnan(values)] = np.nan
    digest = hash_bytes(key_bytes.encode("utf-8"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def check_baseline(root, config, reference, panel, predictions, benchmarks, previous):
    folder = root / config["step42_results"]
    output = []
    inputs = {}
    for stage in STAGES:
        for name, scores in predictions.items():
            actual = scores.loc[scores.prediction_kind.eq(stage)]
            key = f"E1_{name}"
            fingerprint = forecast_digest(panel.loc[actual.index, data.LISTING_KEY].join(actual, validate="one_to_one"))
            if fingerprint != reference["forecast_digest"][stage][key]:
                raise ValueError(f"STEP 42 key, target or forecast digest differs for {key}, {stage}")
            output.append(dict(check=key, stage=stage, forecast_rows=len(actual), verified=True,
                               verification="ordered_key_target_rounded_forecast_sha256"))
    baseline = folder / "tables/baseline_performance.csv"
    source = pd.read_csv(baseline).query("sample_id == 'S9' and prediction_kind == 'validation'").set_index("model_id")
    inputs[baseline.relative_to(root).as_posix()] = sha256(baseline)
    minimum = previous["evaluation"]["min_securities"]
    validation = panel.loc[panel.S9 & panel.split.eq("internal_validation") & panel[Y].notna()]
    for own, prior in {"B2": "B2", "B3": "B3", "B4": "B5", "B5": "B6", "B6": "B7",
                       "B7": "B8_variable", "B8": "B8"}.items():
        ic = np.mean([models.rank_ic(benchmarks[own].loc[t.index].to_numpy(), t[Y].to_numpy(), minimum)
                      for _, t in validation.groupby("month")])
        difference = float(abs(ic - source.loc[prior, "mean_rank_ic"]))
        if difference > 1e-12:
            raise ValueError(f"STEP 42 score IC differs by {difference:g} for {own}")
        output.append(dict(check=own, stage="validation", forecast_rows=int((panel.S9 &
                           panel.split.eq("internal_validation")).sum()), maximum_difference=difference,
                           mean_rank_ic=float(ic), verified=True, verification="absolute_mean_rank_ic"))
    training = folder / "tables/model_training_summary.csv"
    inputs[training.relative_to(root).as_posix()] = sha256(training)
    return pd.DataFrame(output), inputs, pd.read_csv(training).set_index("model_id")


def train_main(root, cache, config, prepared, *, only_reference=False):
    panel, ranks, weighted, previous, reference, hashes, _, _ = prepared
    cache.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), root / "src/analysis/vqcm_baseline_models.py"]
    signature = dict(config=config, inputs=hashes,
                     source={path.name: sha256(path) for path in files}, models_version=models.LGBMRegressor.__module__)
    marker = cache / "signature.json"
    text = json.dumps(signature, sort_keys=True)
    if marker.exists() and marker.read_text(encoding="utf-8") != text:
        raise ValueError("Training checkpoint input or source changed. Use a new checkpoint directory.")
    marker.write_text(text, encoding="utf-8")

    def ensure(group, suffix):
        model_id = f"{GROUPS[group]}_{suffix}"
        if not (cache / f"{model_id}.json").is_file():
            fit = tuned_fit(panel, ranks, previous, model_id, ALGORITHMS[suffix], fields_for(group, config["groups"]))
            write_checkpoint(cache, *fit)
            print(f"{model_id} {group} · OOF IC {fit[2]['cv_rank_ic']:+.5f}", flush=True)

    for suffix in ALGORITHMS:
        ensure("VQCM", suffix)
    selected = {suffix: read_checkpoint(cache, f"A15_{suffix}")[0] for suffix in ALGORITHMS}
    reproduced, used, original = check_baseline(root, config, reference, panel, selected,
                                              baseline_scores(panel, weighted, config["groups"]), previous)
    print("STEP 42 E1의 두 모델과 7개 S9 기준선 재현 확인", flush=True)
    if not only_reference:
        for group in GROUPS:
            for suffix in ALGORITHMS:
                ensure(group, suffix)
    return reproduced, used, original
