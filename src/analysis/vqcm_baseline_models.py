"""Purged training folds and CPU VQCM baseline estimators."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from time import perf_counter
import warnings

from lightgbm import LGBMRegressor, early_stopping
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .vqcm_baseline_data import END, SETTLED, Y, interval_mask


ELASTIC = "Elastic Net"
LGBM = "LightGBM"
EXPERIMENTS = {
    "E01": (ELASTIC, "S1", 9), "E02": (ELASTIC, "S2", 9), "E03": (ELASTIC, "S2", 10),
    "E04": (LGBM, "S1", 9), "E05": (LGBM, "S2", 9), "E06": (LGBM, "S2", 10),
    "E07": (ELASTIC, "S3", 10), "E08": (LGBM, "S3", 10),
}
FINAL_DESIGN = {
    "E1": ("S9", 9, ("S9",), ("E01", "E04")),
    "E2": ("S9", 8, ("S9",), (None, None)),
    "E3": ("S8", 8, ("S8", "S9"), (None, None)),
    "E4": ("S10", 9, ("S10",), ("E02", "E05")),
    "E5": ("S10", 10, ("S10",), ("E03", "E06")),
    "E6": ("SG", 10, ("SG", "S10"), ("E07", "E08")),
}
FINAL_EXPERIMENTS = {
    f"{experiment}_{suffix}": (algorithm, sample, count)
    for experiment, (sample, count, _, _) in FINAL_DESIGN.items()
    for suffix, algorithm in (("EN", ELASTIC), ("LGBM", LGBM))
}


def rank_ic(x, y, minimum):
    if len(x) < minimum or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def fold_rows(panel, config, sample):
    first = config["splits"]["development"][0]
    signal = panel[sample]
    for year in config["fold_validation_years"]:
        start, stop = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        before, inside = panel.dt.lt(start), panel.dt.ge(start) & panel.dt.lt(stop)
        train = panel.loc[signal & before & interval_mask(panel, first, start)]
        valid = panel.loc[signal & inside & interval_mask(panel, start, stop)]
        forecast = panel.loc[signal & inside]
        if not train.empty and not valid.empty:
            if train[END].max() >= valid.dt.min() or valid[END].max() >= stop:
                raise ValueError(f"Fold {year} contains a label crossing its validation boundaries")
        yield year, train, valid, forecast


@dataclass
class Preprocessor:
    representation: str
    algorithm: str
    allow_missing: bool
    clip_quantiles: list
    lower: pd.Series | None = None
    upper: pd.Series | None = None
    imputer: SimpleImputer | None = None
    scaler: StandardScaler | None = None

    def fit(self, training):
        if not self.allow_missing and training.isna().any(axis=None):
            raise ValueError("Complete-case training contains missing predictors")
        if training.notna().sum().eq(0).any():
            raise ValueError("A training fold has a predictor with no observed values")
        if self.representation in ("winsorized", "raw_rim", "winsorized_rim_rank", "rank_rim_winsorized"):
            clip_fields = training.columns
            if self.representation in ("raw_rim", "winsorized_rim_rank"):
                clip_fields = clip_fields.drop("rim")
            elif self.representation == "rank_rim_winsorized":
                clip_fields = ["rim"]
            bounds = training[clip_fields].quantile(self.clip_quantiles)
            self.lower, self.upper = bounds.iloc[0], bounds.iloc[1]
        train = self.clipped(training)
        if self.algorithm == ELASTIC:
            if self.allow_missing:
                self.imputer = SimpleImputer(strategy="median").fit(train)
                train = self.imputer.transform(train)
            self.scaler = StandardScaler().fit(train)
        return self

    def clipped(self, frame):
        if self.lower is None:
            return frame
        return frame.clip(self.lower.reindex(frame.columns, fill_value=-np.inf),
                          self.upper.reindex(frame.columns, fill_value=np.inf), axis=1)

    def transform(self, frame):
        if not self.allow_missing and frame.isna().any(axis=None):
            raise ValueError("Complete-case evaluation contains missing predictors")
        values = self.clipped(frame)
        if self.imputer is not None:
            values = self.imputer.transform(values)
        return self.scaler.transform(values) if self.scaler is not None else values


def parameter_candidates(algorithm, config):
    if algorithm == ELASTIC:
        options = config["elastic_net"]
        return [{"alpha": a, "l1_ratio": r} for a, r in product(options["alpha"], options["l1_ratio"])]
    return config["lightgbm"]["candidates"]


def fit_model(algorithm, params, x, y, config, *, evaluation=None, iterations=None):
    if algorithm == ELASTIC:
        model = ElasticNet(**params, fit_intercept=True, selection="cyclic", random_state=config["seed"],
                           max_iter=config["elastic_net"]["max_iter"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return model, int(model.n_iter_), converged
    options = config["lightgbm"]
    model = LGBMRegressor(**params, objective="regression", n_estimators=iterations or options["n_estimators"],
                          n_jobs=config["threads"], random_state=config["seed"], deterministic=True,
                          force_col_wise=True, verbosity=-1)
    if evaluation is None:
        model.fit(x, y)
    else:
        model.fit(x, y, eval_set=[evaluation], callbacks=[
            early_stopping(options["early_stopping_rounds"], first_metric_only=True, verbose=False)
        ])
    return model, int(model.best_iteration_ or model.n_estimators_), True


def cv_rank_ics(valid, prediction, minimum):
    y = valid[Y].to_numpy()
    return [rank_ic(prediction[pos], y[pos], minimum)
            for pos in valid.groupby("month", sort=True).indices.values()]


def fold_diagnostics(panel, config):
    rows = []
    for sample in config["sample_conditions"]:
        for year, train, valid, forecast in fold_rows(panel, config, sample):
            start = pd.Timestamp(year, 1, 1)
            stop = pd.Timestamp(year + 1, 1, 1)
            training = panel.loc[panel[sample] & panel.dt.lt(start) & panel[Y].notna()]
            validation = forecast.loc[forecast[Y].notna()]
            rows.append(dict(sample_id=sample, fold_id=year, start_validation=start, stop_validation=stop,
                             last_training_signal=train.dt.max(), last_training_label_end=train[END].max(),
                             last_training_settlement=train[SETTLED].max(), last_validation_label_end=valid[END].max(),
                             last_validation_settlement=valid[SETTLED].max(),
                             first_training_signal=train.dt.min(), first_validation_signal=valid.dt.min(),
                             train_rows=len(train), train_purged=len(training) - len(train), validation_rows=len(valid),
                             validation_purged=len(validation) - len(valid), validation_signal_rows=len(forecast),
                             validation_months=valid.month.nunique()))
    return pd.DataFrame(rows)


def representation_design(panel, ranks, features, representation):
    if representation in ("rank", "rank_rim_raw", "rank_rim_winsorized"):
        design = ranks[features]
        return design if representation == "rank" else design.assign(rim=panel.rim)
    design = panel[features]
    return design.assign(rim=ranks.rim) if representation == "winsorized_rim_rank" else design


def select_parameters(panel, rank, model_id, config, *, representations=None, specification=None):
    algorithm, sample, n = specification or EXPERIMENTS[model_id]
    features = config[f"features_{n}"]
    folds = list(fold_rows(panel, config, sample))
    minimum = config["evaluation"]["min_securities"]
    best = None
    results = []
    representations = representations or config["preprocessing"]["representations"]
    for representation in representations:
        design = representation_design(panel, rank, features, representation)
        split_data = []
        for year, train, valid, forecast in folds:
            processor = Preprocessor(representation, algorithm, sample in ("S3", "SG"),
                                     config["preprocessing"]["clip_quantiles"]).fit(design.loc[train.index])
            train_x = processor.transform(design.loc[train.index])
            valid_x = processor.transform(design.loc[valid.index])
            split_data.append((year, train, valid, forecast, processor, train_x, valid_x))
        for i, params in enumerate(parameter_candidates(algorithm, config), 1):
            records, fits, all_ics = [], [], []
            for year, train, valid, forecast, processor, train_x, valid_x in split_data:
                tick = perf_counter()
                model, iterations, converged = fit_model(
                    algorithm, params, train_x, train[Y], config, evaluation=(valid_x, valid[Y])
                )
                prediction = model.predict(valid_x)
                ics = np.asarray(cv_rank_ics(valid, prediction, minimum))
                ics = ics[np.isfinite(ics)]
                all_ics.extend(ics)
                fits.append((year, model, processor, forecast, valid.index, train[Y].mean()))
                records.append(dict(model_id=model_id, representation=representation, candidate_id=i, fold_id=year,
                                    valid_rows=len(valid), ic_months=len(ics), mean_rank_ic=ics.mean() if len(ics) else np.nan,
                                    rmse=float(np.sqrt(np.mean((prediction - valid[Y]) ** 2))),
                                    best_iterations=iterations, converged=converged,
                                    seconds=perf_counter() - tick, params=json.dumps(params, sort_keys=True)))
            mean_ic = float(np.mean(all_ics)) if all_ics else np.nan
            eligible = all(record["ic_months"] > 0 and record["converged"] for record in records)
            results.extend(records)
            if eligible and (best is None or mean_ic > best["cv_rank_ic"]):
                best = dict(representation=representation, candidate_id=i, cv_rank_ic=mean_ic, params=params,
                            iterations=int(np.median([r["best_iterations"] for r in records])),
                            fits=fits, design=design)
    if best is None:
        raise RuntimeError(f"{model_id}: no converged candidate with valid Rank IC in every fold")
    results = pd.DataFrame(results)
    results["selected"] = results.representation.eq(best["representation"]) & results.candidate_id.eq(best["candidate_id"])
    return best, results


def model_weights(model, algorithm, model_id, fields, fold_id):
    if algorithm == ELASTIC:
        return pd.DataFrame(dict(model_id=model_id, fold_id=fold_id, feature=fields, coefficient=model.coef_,
                                 sign=np.sign(model.coef_), shrunk_to_zero=model.coef_ == 0))
    return pd.DataFrame(dict(model_id=model_id, fold_id=fold_id, feature=fields,
                             gain=model.booster_.feature_importance(importance_type="gain"),
                             splits=model.booster_.feature_importance(importance_type="split")))


def fit_experiment(panel, rank, model_id, config, *, representations=None, specification=None):
    specification = specification or EXPERIMENTS[model_id]
    algorithm, sample, count = specification
    fields = config[f"features_{count}"]
    start = perf_counter()
    with threadpool_limits(limits=config["threads"]):
        best, cv = select_parameters(panel, rank, model_id, config,
                                     representations=representations, specification=specification)
        design = best["design"]
        forecast = panel.loc[panel[sample]]
        train = forecast.loc[forecast.split.eq("development") & forecast[Y].notna()]
        processor = Preprocessor(best["representation"], algorithm, sample in ("S3", "SG"),
                                 config["preprocessing"]["clip_quantiles"]).fit(design.loc[train.index])
        tick = perf_counter()
        model, iterations, converged = fit_model(
            algorithm, best["params"], processor.transform(design.loc[train.index]), train[Y], config,
            iterations=best["iterations"] if algorithm == LGBM else None,
        )
        fit_seconds = perf_counter() - tick
        prediction = pd.DataFrame({"prediction": model.predict(processor.transform(design.loc[forecast.index])),
                                   "actual_return": forecast[Y], "fold_id": pd.NA,
                                   "reference_mean": train[Y].mean()}, index=forecast.index)
        prediction["prediction_kind"] = np.where(forecast.split.eq("development"), "development_fit", "validation")
        oof = []
        for year, fold_model, transform, rows, valid_index, fold_mean in best["fits"]:
            values = fold_model.predict(transform.transform(design.loc[rows.index]))
            oof.append(pd.DataFrame(dict(prediction=values, actual_return=rows[Y].where(rows.index.isin(valid_index)),
                                         fold_id=year, prediction_kind="development_oof",
                                         reference_mean=fold_mean), index=rows.index))
        prediction = pd.concat([prediction, *oof])
    if not converged:
        raise RuntimeError(f"{model_id}: final fit did not converge")
    prediction["model_id"] = model_id
    prediction["sample_id"] = sample
    prediction["return_units"] = True
    training = dict(model_id=model_id, algorithm=algorithm, sample_id=sample, features=count,
                    representation=best["representation"], cv_rank_ic=best["cv_rank_ic"], fit_rows=len(train),
                    fit_seconds=fit_seconds, total_seconds=perf_counter() - start, final_iterations=iterations,
                    converged=converged, params=json.dumps(best["params"], sort_keys=True))
    weights = model_weights(model, algorithm, model_id, fields, "final")
    if "final_design" in config:
        fold_weights = [model_weights(fitted, algorithm, model_id, fields, year)
                        for year, fitted, *_ in best["fits"]]
        weights = pd.concat([weights, *fold_weights], ignore_index=True)
    else:
        weights = weights.drop(columns="fold_id")
    return prediction, cv, training, weights
