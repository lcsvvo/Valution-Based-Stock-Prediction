"""Replay STEP 42 and evaluate STEP 43 VQCM group ablations."""

import argparse
from hashlib import sha256 as bytes_sha256
import json
from pathlib import Path
import platform
import subprocess

import lightgbm
import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn

from . import vqcm_ablation_evaluation as ev
from . import vqcm_ablation_training as train
from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as bm
from . import vqcm_baseline_models as models
from .vqcm_feature_selection import sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/43_vqcm_ablation.json"
Y = data.Y


def validate_frame(panel, ref, frame, model_id):
    for stage in train.STAGES:
        first = ref.loc[ref.prediction_kind.eq(stage)]
        second = frame.loc[frame.prediction_kind.eq(stage)]
        if (not first.index.equals(second.index)
                or not np.allclose(first.actual_return, second.actual_return, rtol=0, atol=0, equal_nan=True)
                or not panel.loc[second.index, "S9"].all()):
            raise ValueError(f"Common S9 keys or returns changed for {model_id}, {stage}")


def fold_weights(panel, ranks, config):
    first = config["splits"]["development"][0]
    fields = config["features_9"]
    return {
        year: ranks[fields].multiply({
            feature: value["direction"] for feature, value in bm.directions(
                panel.loc[data.interval_mask(panel, first, pd.Timestamp(year, 1, 1))],
                {**config, "features_10": fields},
            ).items()
        })
        for year in config["fold_validation_years"]
    }


def use_fold_score(frame, scores, *, mean=False):
    for fold_id in frame.fold_id.dropna().unique():
        selected = frame.fold_id.eq(fold_id)
        if mean:
            frame.loc[selected, "prediction"] = frame.loc[selected, "reference_mean"]
        else:
            index = frame.loc[selected].index
            frame.loc[selected, "prediction"] = scores[fold_id].loc[index].to_numpy()
    return frame


def coverage(panel, flags):
    rows = []
    for sample in flags:
        for split, scope in panel.groupby("split", sort=False):
            for cohort, part in [("all", scope), ("delisted", scope.loc[scope.delisted_history]),
                                 ("other", scope.loc[~scope.delisted_history])]:
                chosen = part.loc[part[sample]]
                rows.append(dict(sample_id=sample, split=split, cohort=cohort, eligible_signals=len(part),
                                 eligible_labels=part[Y].count(), signal_rows=len(chosen), label_rows=chosen[Y].count(),
                                 signal_share=len(chosen) / len(part) if len(part) else np.nan))
    return pd.DataFrame(rows)


def sample_masks(panel, groups):
    result = {"SG9": pd.DataFrame({g: panel[words].notna().any(axis=1)
                                    for g, words in groups.items()}).all(axis=1)}
    for group in train.GROUPS:
        result[f"MAX_{group}"] = panel[train.fields_for(group, groups)].notna().all(axis=1)
    for series in result.values():
        if (panel.S9 & ~series).any():
            raise ValueError("Expanded signal sample lost S9 keys")
    return result


class Study:
    def __init__(self, panel, ranks, weighted, settings, groups, cache):
        self.panel, self.ranks, self.weighted = panel, ranks, weighted
        self.settings, self.groups, self.cache = settings, groups, cache
        self.catalog = []
        self.primary = {}
        self.aux = {}
        self.months = []
        self.cv = []
        self.weights = []
        self.settings_rows = []
        self.picks = {}
        self.minimum = settings["evaluation"]["min_securities"]
        self.folds = fold_weights(panel, ranks, settings)
        self.reference = train.read_checkpoint(cache, "A15_EN")[0]
        self.oof = self.reference.loc[self.reference.prediction_kind.eq("development_oof")]

    def add(self, model, group, method, scenario, fields, sample, forecast, *, alias=None):
        returns = method in train.ALGORITHMS or model in ("B0", "B1")
        if self.panel.loc[forecast.index, "dt"].ge("2024-01-01").any():
            raise ValueError(f"Sealed dates in {model}")
        if sample == "S9" and scenario in ("core", "baseline", "fixed") and model not in ("B0", "B1"):
            validate_frame(self.panel, self.reference, forecast, model)
        self.catalog.append(dict(model_id=model, combination=group, method=method, scenario=scenario,
                                 train_sample=sample, evaluation_sample=sample if scenario != "individual" else "S9",
                                 variable_count=len(fields), features="|".join(fields),
                                 prediction_alias=alias, return_units=returns))
        native = scenario in ("core", "baseline")
        if native:
            self.primary[model] = forecast
        else:
            validation = forecast.loc[forecast.prediction_kind.eq("validation")]
            self.aux[model] = validation
        self.months.append(ev.monthly(forecast, self.panel, model, sample, returns, self.minimum,
                                      markets=native, scope="all"))

    def add_common(self, model, forecast, method, original_sample):
        validation = forecast.loc[forecast.prediction_kind.eq("validation") & self.panel.S9.reindex(forecast.index)]
        expected = self.panel.index[self.panel.S9 & self.panel.split.eq("internal_validation")]
        if not validation.index.equals(expected):
            raise ValueError(f"{model} dropped S9 keys during expanded evaluation")
        self.months.append(ev.monthly(validation, self.panel, model, "S9", method in train.ALGORITHMS,
                                      self.minimum, markets=False, scope=f"trained_{original_sample}"))

    def scores(self, group, fields, sample="S9", include_oof=False):
        eq, var = train.rank_scores(self.weighted, self.groups, group, fields)
        if sample == "S9" and len({sum(f in fields for f in self.groups[g]) for g in group}) == 1:
            eq = var
        out = {}
        for method, score, i in [("GE", eq, 0), ("VE", var, 1)]:
            forecast = train.stage_frame(self.panel, score, self.settings, self.panel[sample],
                                         oof=self.oof if include_oof else None)
            if include_oof:
                fold_scores = {y: train.rank_scores(weighted, self.groups, group, fields)[
                    1 if eq is var else i] for y, weighted in self.folds.items()}
                forecast = use_fold_score(forecast, fold_scores)
            out[method] = forecast
        return out

    def core(self):
        for group, experiment in train.GROUPS.items():
            fields = train.fields_for(group, self.groups)
            for suffix in train.ALGORITHMS:
                model = f"{experiment}_{suffix}"
                forecast, cv, report, weights = train.read_checkpoint(self.cache, model)
                self.picks[(group, suffix)] = report
                self.settings_rows.append(dict(report, scenario="core"))
                self.add(model, group, suffix, "core", fields, "S9", forecast)
                self.cv.append(cv.assign(combination=group))
                self.weights.append(weights.assign(combination=group, algorithm=suffix))
            scored = self.scores(group, fields, include_oof=True)
            duplicate = scored["GE"].prediction.equals(scored["VE"].prediction)
            for method, forecast in scored.items():
                alias = f"{experiment}_GE" if method == "VE" and duplicate else None
                self.add(f"{experiment}_{method}", group, method, "core", fields, "S9", forecast, alias=alias)

    def baselines(self):
        ranked = train.baseline_scores(self.panel, self.weighted, self.groups)
        features = {"B0": [], "B1": [], "B2": ["low_pbr"], "B3": ["m1"], "B4": ["turnover"],
                    "B5": ["volatility"], "B6": ["momentum_60d"], "B7": self.settings["features_9"],
                    "B8": self.settings["features_9"], "B9": ["turnover", "volatility"]}
        for model, score in ranked.items():
            alias = None
            if model in ("B7", "B8"):
                alias = "A15_VE" if model == "B7" else "A15_GE"
                forecast = self.primary[alias]
            else:
                forecast = train.stage_frame(self.panel, score, self.settings, self.panel.S9, oof=self.oof)
                if model == "B1":
                    forecast = use_fold_score(forecast, {}, mean=True)
            self.add(model, "", "", "baseline", features[model], "S9", forecast, alias=alias)

    def add_fixed(self, model, group, fields, suffix, scenario, pick, sample="S9", *, folds=False, alias=None):
        if alias is None:
            forecast, record = train.fixed_fit(self.panel, self.ranks, self.settings, model,
                                                train.ALGORITHMS[suffix], fields, pick, sample, folds=folds)
            self.settings_rows.append(dict(record, scenario=scenario))
        else:
            forecast = self.primary[alias] if alias in self.primary else self.aux[alias]
        self.add(model, group, suffix, scenario, fields, sample, forecast, alias=alias)
        if sample != "S9":
            self.add_common(model, forecast, suffix, sample)

    def robustness(self, prior):
        for group, experiment in train.GROUPS.items():
            fields = train.fields_for(group, self.groups)
            sample = f"MAX_{group}"
            same = self.panel[sample].equals(self.panel.S9)
            for method in train.ALGORITHMS:
                pick = prior.loc[f"E1_{method}"]
                self.add_fixed(f"{experiment}_{method}_fixed", group, fields, method, "fixed", pick,
                               folds=True, alias=f"{experiment}_{method}"
                               if group == "VQCM" and method == "EN" else None)
                maximum = self.picks[(group, method)]
                self.add_fixed(f"{experiment}_{method}_max", group, fields, method, "maximum_available", maximum,
                               sample=sample, alias=f"{experiment}_{method}" if same else None)
            for method, forecast in self.scores(group, fields, sample).items():
                alias = f"{experiment}_{method}" if same else None
                if alias:
                    forecast = self.primary[alias]
                self.add(f"{experiment}_{method}_max", group, method, "maximum_available", fields, sample, forecast,
                         alias=alias)
        print("15개 조합의 STEP 42 고정 파라미터 및 최대 가용 표본 비교 완료", flush=True)
        for exp, members in train.INDIVIDUAL.items():
            group = "".join(letter for letter, fields in self.groups.items() if set(fields).intersection(members))
            reuse = {"V3": "A01", "M7-full": "A04"}.get(exp)
            for suffix in train.ALGORITHMS:
                self.add_fixed(f"{exp}_{suffix}", group, members, suffix, "individual", prior.loc[f"E1_{suffix}"],
                               alias=f"{reuse}_{suffix}" if reuse else None)
            rank = self.scores(group, members)["VE"]
            alias = f"{reuse}_VE" if reuse else None
            self.add(f"{exp}_VE", group, "VE", "individual", members, "S9",
                     self.primary[alias] if alias else rank, alias=alias)
        for group in ("C", "VC", "CM", "VCM", "QCM", "VQCM"):
            fields = [f for f in train.fields_for(group, self.groups) if f != "fcf_yield"]
            exp = train.GROUPS[group]
            for suffix in train.ALGORITHMS:
                pick = self.picks[(group, suffix)]
                self.add_fixed(f"{exp}_{suffix}_F8", group, fields, suffix, "fcf_excluded", pick)
                if group == "VQCM":
                    self.add_fixed(f"{exp}_{suffix}_F8_S8", group, fields, suffix, "fcf_expanded", pick, sample="S8")
            for suffix, frame in self.scores(group, fields).items():
                self.add(f"{exp}_{suffix}_F8", group, suffix, "fcf_excluded", fields, "S9", frame)
        for group in ("V", "M", "VM", "VQM", "VCM", "QCM", "VQCM"):
            fields = train.fields_for(group, self.groups)
            exp = train.GROUPS[group]
            for suffix in train.ALGORITHMS:
                self.add_fixed(f"{exp}_{suffix}_SG9", group, fields, suffix, "expanded_missing",
                               self.picks[(group, suffix)], sample="SG9")
            for suffix, frame in self.scores(group, fields, "SG9").items():
                model_id = f"{exp}_{suffix}_SG9"
                self.add(model_id, group, suffix, "expanded_missing", fields, "SG9", frame)
                self.add_common(model_id, frame, suffix, "SG9")
        print("개별 변수 결합, FCF 제외 및 SG9 비교 완료", flush=True)

    def conditions(self):
        masks = ev.conditional_masks(self.panel)
        benchmark = {"B2", "B3", "B4", "B5"}
        groups = {*ev.FOCUS, "QCM"}
        wanted = {f"{train.GROUPS[g]}_{m}" for g in groups for m in ev.METHODS} | benchmark
        for model, forecast in self.primary.items():
            if model not in wanted:
                continue
            for scope, mask in masks.items():
                part = forecast.loc[forecast.prediction_kind.eq("validation") & mask.reindex(forecast.index)]
                self.months.append(ev.monthly(part, self.panel, model, "S9", model.split("_")[-1] in train.ALGORITHMS,
                                              self.minimum, scope=scope))

    def publish_predictions(self, destination, directory):
        directory.mkdir(parents=True, exist_ok=True)
        catalog = destination.set_index("model_id")
        meta_fields = [*data.LISTING_KEY, "split", data.ENTRY, data.END, data.SETTLED, data.STATUS, data.ENTRY_STATUS]
        for stage in train.STAGES:
            reference = self.reference.loc[self.reference.prediction_kind.eq(stage)]
            meta = self.panel.loc[reference.index, meta_fields].copy()
            meta["actual_return"] = reference.actual_return
            meta["label_status"] = meta[data.STATUS].where(meta.actual_return.notna())
            meta["fold_id"] = reference.fold_id.astype("Int16")
            unique = {key: frame.loc[frame.prediction_kind.eq(stage), "prediction"]
                      for key, frame in self.primary.items() if pd.isna(catalog.loc[key, "prediction_alias"])}
            meta = meta.drop(columns=data.STATUS).join(pd.DataFrame(unique), validate="one_to_one")
            meta.reset_index(drop=True).to_parquet(directory / f"{stage}.parquet", index=False, compression="zstd")
        keys = self.panel.loc[self.panel.split.eq("internal_validation"), meta_fields + [Y]].copy()
        rows = {key: forecast.prediction for key, forecast in self.aux.items()
                if pd.isna(catalog.loc[key, "prediction_alias"])}
        keys = keys.rename(columns={Y: "actual_return"})
        keys["label_status"] = keys[data.STATUS].where(keys.actual_return.notna())
        keys.drop(columns=data.STATUS).join(pd.DataFrame(rows), validate="one_to_one").reset_index(drop=True).to_parquet(
            directory / "robustness_validation.parquet", index=False, compression="zstd"
        )


def candidate_table(performance, pairs):
    validation = performance.query("prediction_kind == 'validation' and market == 'pooled' and evaluation_scope == 'all'")
    core = validation.loc[validation.scenario.eq("core")].copy()
    oof = performance.query("prediction_kind == 'development_oof' and market == 'pooled' and evaluation_scope == 'all'")
    core["oof_ic"] = core.model_id.map(oof.set_index("model_id").mean_rank_ic)
    lowvol = validation.loc[validation.model_id.eq("B5"), "mean_rank_ic"].item()
    core["delta_low_volatility"] = core.mean_rank_ic - lowvol
    core["gap_validation_minus_oof"] = core.mean_rank_ic - core.oof_ic
    pair = pairs.loc[pairs.comparison.eq("group_addition") & pairs.before.eq("M") & pairs.after.eq("VM")]
    records = []
    ordered = core.sort_values("mean_rank_ic", ascending=False)
    for method, group in ordered.groupby("method", sort=False):
        records.append(dict(role=f"best_{method}", **group.iloc[0].to_dict()))
    simple = ordered.loc[ordered.method.isin(["GE", "VE"]) & ordered.variable_count.le(5)]
    stable = simple.loc[simple.mean_rank_ic.ge(simple.mean_rank_ic.quantile(.75))].sort_values(
        ["oof_ic", "icir", "variable_count"], ascending=[False, False, True]
    )
    records.append(dict(role="simple_stable_candidate", **stable.iloc[0].to_dict()))
    market = ordered.loc[ordered.combination.eq("M")].iloc[0]
    records.append(dict(role="market_only_comparator", **market.to_dict()))
    valued = ordered.loc[ordered.combination.eq("VM") & ordered.method.isin(pair.loc[pair.delta.gt(0), "method"])]
    if valued.empty:
        records.append(dict(role="value_increment_candidate", reason="No positive M to VM delta"))
    else:
        best = valued.iloc[0]
        evidence = pair.loc[pair.method.eq(best.method)].iloc[0]
        records.append(dict(role="value_increment_candidate", delta_m_to_vm=evidence.delta,
                            ci_low_m_to_vm=evidence.bootstrap_ci_low, ci_high_m_to_vm=evidence.bootstrap_ci_high,
                            **best.to_dict()))
    sg = validation.loc[validation.model_id.str.match(r"A15_(EN|LGBM)_SG9$")].sort_values("mean_rank_ic", ascending=False)
    records.append(dict(role="representativeness_comparator", **sg.iloc[0].to_dict()))
    return pd.DataFrame(records)


def evaluate(root, cache, config, prepared, destination, *, figures=True, font=None):
    panel, ranks, weighted, previous, reference, hashes, audit, directions = prepared
    reproduced, prior_inputs, old_params = train.train_main(root, cache, config, prepared, only_reference=True)
    hashes.update(prior_inputs)
    group_masks = sample_masks(panel, config["groups"])
    added = pd.DataFrame(group_masks)
    panel = pd.concat([panel, added], axis=1)
    study = Study(panel, ranks, weighted, previous, config["groups"], cache)
    study.core()
    study.baselines()
    study.robustness(old_params)
    study.conditions()
    registry = pd.DataFrame(study.catalog)
    raw = pd.concat(study.months, ignore_index=True)
    regimes = ev.regime_months(raw.loc[raw.evaluation_scope.eq("all") & raw.model_id.isin(study.primary)])
    months = pd.concat([raw, ev.market_equal(raw)], ignore_index=True)
    total = ev.aggregate_scopes(months, previous).merge(
        registry.drop(columns=["evaluation_sample"]), on="model_id", validate="many_to_one", suffixes=("", "_design")
    )
    pairs = ev.comparisons(months, regimes, previous)
    monthly_main = months.loc[months.model_id.isin(study.primary) & months.evaluation_scope.eq("all")]
    regime_summary = ev.regime_performance(regimes, previous)
    coefficients = pd.concat(study.weights, ignore_index=True)
    eligible = panel.loc[panel.S9]
    s9_fold = models.fold_diagnostics(panel, {**previous, "sample_conditions": {"S9": ""}})
    audit_rows = {
        "oos_signal_rows": int(panel.dt.ge("2024-01-01").sum()),
        "duplicate_security_month": int(panel.duplicated(["month", "market", "code"]).sum()),
        "oos_actual_label_dates": int((panel[Y].notna() & ((panel[data.END].ge("2024-01-01")) |
                                                         panel[data.SETTLED].ge("2024-01-01"))).sum()),
        "unverified_label": int((panel[Y].notna() & (~panel[data.STATUS].eq("observed") |
                                                    ~panel[data.ENTRY_STATUS].eq("verified"))).sum()),
        "nonmonotonic_label_dates": int((panel[Y].notna() & ~(panel[data.ENTRY].gt(panel.dt)
                                                               & panel[data.END].gt(panel[data.ENTRY])
                                                               & (panel[data.SETTLED].isna()
                                                                  | panel[data.SETTLED].ge(panel[data.END])))).sum()),
        "fold_training_end_crosses_validation": int(s9_fold.last_training_label_end.ge(s9_fold.start_validation).sum()),
        "fold_training_settlement_crosses_validation": int(s9_fold.last_training_settlement.ge(s9_fold.start_validation).sum()),
        "fold_validation_end_crosses_year": int(s9_fold.last_validation_label_end.ge(s9_fold.stop_validation).sum()),
        "fold_validation_settlement_crosses_year": int(s9_fold.last_validation_settlement.ge(s9_fold.stop_validation).sum()),
        "fold_ranks_depend_on_label": int(not ranks[previous["features_9"]].equals(
            data.market_percentiles(panel, previous["features_9"])
        )),
        "s9_missing_features": int(eligible[previous["features_9"]].isna().any(axis=1).sum()),
        "predictor_not_in_f9": len(set(fields for line in registry.features for fields in line.split("|") if fields)
                                   - set(previous["features_9"])),
    }
    if any(audit_rows.values()):
        raise ValueError(audit_rows)
    audit_table = pd.DataFrame([dict(check=name, violations=count) for name, count in audit_rows.items()])
    core = total.loc[total.scenario.eq("core") & total.evaluation_scope.eq("all")]
    overview = core.loc[core.market.eq("pooled")]
    primary_rank = overview.loc[overview.prediction_kind.eq("validation")]
    strong = pairs.loc[pairs.comparison.eq("strong_baseline")]
    effects = pairs.loc[pairs.comparison.eq("group_addition")]
    ablations = pairs.loc[pairs.after.eq("VQCM") & pairs.before.str.len().eq(3)
                          & pairs.comparison.isin(["group_addition", "fixed_group_addition"])]
    comparisons = pairs.loc[pairs.comparison.eq("ml_vs_simple")]
    selected_for_cohort = {key: ("S9", frame, key.split("_")[-1] in train.ALGORITHMS)
                           for key, frame in study.primary.items()}
    selected_for_cohort.update({key: ("SG9", frame, train_suffix in train.ALGORITHMS)
                                for key, frame in study.aux.items() if key.endswith("_SG9")
                                for train_suffix in [key.split("_")[1]]})
    tables = {
        "experiment_dictionary": registry,
        "group_combination_performance": overview.loc[overview.prediction_kind.ne("development_oof")],
        "group_combination_oof_performance": overview.loc[overview.prediction_kind.eq("development_oof")],
        "group_combination_rank_ic_monthly": monthly_main,
        "baseline_performance": total.loc[total.scenario.eq("baseline") & total.market.eq("pooled")
                                          & total.evaluation_scope.eq("all")],
        "group_incremental_effect": pairs.loc[pairs.comparison.str.startswith("group_addition") & pairs.key_comparison.eq(True)],
        "group_ablation_effect": ablations, "all_marginal_group_effects": effects,
        "strong_baseline_comparison": strong, "simple_vs_ml_comparison": comparisons,
        "fixed_parameter_sensitivity": total.loc[total.scenario.eq("fixed")],
        "individual_feature_combination": total.loc[total.scenario.eq("individual")],
        "low_pbr_conditional_performance": total.loc[total.evaluation_scope.eq("low_pbr")],
        "low_volatility_conditional_performance": total.loc[total.evaluation_scope.eq("low_volatility")],
        "regime_model_performance": regime_summary,
        "market_model_performance": total.loc[total.evaluation_scope.eq("all") & total.market.ne("pooled")
                                              & total.scenario.isin(["core", "baseline"])],
        "fcf_exclusion_robustness": total.loc[total.scenario.isin(["fcf_excluded", "fcf_expanded"])],
        "expanded_sample_robustness": total.loc[total.scenario.isin(["expanded_missing", "maximum_available"])],
        "delisted_model_performance": ev.cohort_performance(panel, selected_for_cohort, previous),
        "elastic_net_coefficients": coefficients.loc[coefficients.algorithm.eq("EN")].drop(columns=["gain", "splits"]),
        "lightgbm_feature_importance": coefficients.loc[coefficients.algorithm.eq("LGBM")].drop(
            columns=["sign", "coefficient", "shrunk_to_zero"]),
        "cross_validation_results": pd.concat(study.cv, ignore_index=True),
        "cross_validation_folds": s9_fold, "model_training_summary": pd.DataFrame(study.settings_rows),
        "sample_coverage": coverage(panel, ["S9", "S8", "SG", *group_masks]),
        "paired_model_comparison": pairs, "data_leakage_audit": audit_table, "step42_reproduction": reproduced,
        "recommended_model_candidates": candidate_table(total, pairs),
    }
    # Compact supporting tables retain the S9 reference in each robustness comparison.
    references = primary_rank.set_index("model_id").mean_rank_ic
    for name in ("fcf_exclusion_robustness", "expanded_sample_robustness", "fixed_parameter_sensitivity"):
        frame = tables[name].copy()
        frame["core_model_id"] = frame.model_id.str.extract(r"^(A\d{2}_(?:EN|LGBM|GE|VE))")[0]
        frame["s9_validation_reference_ic"] = frame.core_model_id.map(references)
        frame["delta_vs_s9_validation"] = (frame.mean_rank_ic - frame.s9_validation_reference_ic).where(
            frame.prediction_kind.eq("validation")
        )
        tables[name] = frame
    (destination / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    study.publish_predictions(registry, destination / "predictions")
    print(f"{len(tables)}개 검증 결과표와 Parquet 예측 저장", flush=True)
    figure_names = []
    if figures:
        from .vqcm_ablation_figures import write_figures

        figure_names = write_figures(tables, destination / "figures", font)
    files = [path for leaf in ("tables", "predictions", "figures") for path in (destination / leaf).glob("*")
             if path.is_file() and (leaf != "figures" or path.name in figure_names)]
    return dict(stage=config["stage_id"], base_commit=config["source_commit"], seed=previous["seed"],
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                historical_audit=audit, inputs=hashes, step42_reference=config["step42_reference"],
                score_directions=directions,
                window=previous["splits"], sealed_oos=previous["sealed_oos"],
                environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                 pyarrow=pyarrow.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                                 lightgbm=lightgbm.__version__),
                primary_design_rows=len(registry.loc[registry.scenario.eq("core")]), figures=figure_names,
                primary_comparisons=len(effects), table_rows={name: len(frame) for name, frame in tables.items()},
                source_sha256={path.relative_to(root).as_posix(): sha256(path)
                               for path in sorted((root / "src/analysis").glob("vqcm_ablation*.py"))},
                output_sha256={path.relative_to(destination).as_posix(): sha256(path) for path in sorted(files)})


def run(config_path=CONFIG, *, root=ROOT, output_root=ROOT, cache=None, train_only=False, figures=True, font=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    prepared = train.prepare(root, config)
    target = output_root / "outputs" / config["stage_id"]
    cache = cache or output_root / ".step43_fits"
    train.train_main(root, cache, config, prepared)
    if train_only:
        return
    manifest = evaluate(root, cache, config, prepared, target, figures=figures, font=font)
    manifest["config_sha256"] = sha256(config_path)
    manifest["config_lf_sha256"] = bytes_sha256(config_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    (target / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    run(args.config, root=args.input_root.resolve(), output_root=args.output_root.resolve(),
        cache=args.cache, train_only=args.train_only, figures=not args.no_figures, font=args.font)


if __name__ == "__main__":
    main()
