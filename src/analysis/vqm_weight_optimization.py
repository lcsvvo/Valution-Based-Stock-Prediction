"""Run STEP 44 with STEP 43 score construction and a sealed final OOS."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import matplotlib
import pandas as pd
import pyarrow
import scipy
from scipy.stats import rankdata

from . import vqcm_ablation as prior
from . import vqcm_ablation_evaluation as evaluation
from . import vqcm_ablation_training as training
from . import vqcm_baseline_data as data
from . import vqcm_baseline_metrics as metrics
from . import vqcm_baseline_models as models
from .relative_rim_validation.report import _nw_t
from .vqcm_feature_selection import evaluate_signal, sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/44_vqm_weight_optimization.json"
FIT, OOF, VALIDATION = training.STAGES
GROUPS = ("V", "Q", "M")
WEIGHTS = ["w_v", "w_q", "w_m"]
VARIABLE_EQUAL = (2 / 7, 2 / 7, 3 / 7)
GROUP_EQUAL = (1 / 3,) * 3
MARKET_ID = "G_0_0_10"
SORT_KEYS = ["code", "isin", "listing_date", "spell"]
CONDITIONAL = ("LOW_VOL", "V", MARKET_ID, "VM", "VQM_VE")
REFERENCE = {"LOW_PBR": "B2", "LOW_VOL": "B5", "DUAL_MARKET": "B9", "V": "A01_VE", MARKET_ID: "A04_VE",
             "VM": "A07_VE", "QM": "A09_VE", "VQM_GE": "A12_GE", "VQM_VE": "A12_VE"}


def weight_grid(units):
    rows = [(f"G_{v}_{q}_{units-v-q}", v / units, q / units, (units-v-q) / units)
            for v in range(units + 1) for q in range(units + 1 - v)]
    rows += [("VQM_VE", *VARIABLE_EQUAL), ("VQM_GE", *GROUP_EQUAL)]
    return pd.DataFrame(rows, columns=["model_id", *WEIGHTS]).set_index("model_id")


def score_design(weighted, panel, groups):
    grouped = pd.DataFrame({g: weighted[groups[g]].mean(axis=1, skipna=False) for g in GROUPS})
    scores = {"LOW_PBR": panel.low_pbr, "LOW_VOL": -panel.volatility,
              "DUAL_MARKET": weighted[["turnover", "volatility"]].mean(axis=1)}
    for group, name in [("V", "V"), ("M", MARKET_ID), ("VM", "VM"), ("QM", "QM"), ("VQM", "VQM_VE")]:
        equal, variable = training.rank_scores(weighted, groups, group)
        scores[name] = variable
        if group == "VQM":
            scores["VQM_GE"] = equal
    return grouped, pd.DataFrame(scores)


def apply_weights(grouped, references, weights):
    combined = {}
    for model, values in weights.iterrows():
        combined[model] = references[model] if model in references else grouped.mul(values.to_numpy()).sum(
            axis=1, skipna=False
        )
    return pd.DataFrame(combined, index=grouped.index)


def make_frames(panel, ranks, weighted, settings, sample, groups):
    def frame(rows, signed, actual):
        scored, reference = score_design(signed.loc[rows.index], rows, groups)
        meta = rows[[*data.LISTING_KEY, "month", "low_volatility_cohort", data.END, data.SETTLED]].copy()
        meta["actual_return"] = actual
        return meta, scored, reference

    universe = panel.loc[panel[sample]]
    out = {stage: frame(rows, weighted, rows[data.Y])
           for stage, rows in [(FIT, universe.loc[universe.split.eq("development")]),
                               (VALIDATION, universe.loc[universe.split.eq("internal_validation")])]}
    fold_scores = prior.fold_weights(panel, ranks, settings)
    folds = []
    for year, _, valid, signal in models.fold_rows(panel, settings, sample):
        result = frame(signal, fold_scores[year], signal[data.Y].where(signal.index.isin(valid.index)))
        folds.append(result)
    out[OOF] = tuple(pd.concat(parts) for parts in zip(*folds, strict=True))
    return out


def validate_history(root, config, step43, frames, inputs, settings):
    folder = root / config["step43_results"]
    manifest = folder / "run_manifest.json"
    expected = json.loads(manifest.read_text(encoding="utf-8"))["output_sha256"]
    inputs[manifest.relative_to(root).as_posix()] = sha256(manifest)

    def verified(relative):
        path = folder / relative
        digest = sha256(path)
        if digest != expected[relative]:
            raise ValueError(f"STEP 43 published artifact changed: {relative}")
        inputs[path.relative_to(root).as_posix()] = digest
        return path

    dictionary = pd.read_csv(verified("tables/experiment_dictionary.csv")).set_index("model_id")
    aliases = dictionary.prediction_alias.dropna().to_dict()
    names = {own: aliases.get(old, old) for own, old in REFERENCE.items()}
    audit = []
    for stage, (meta, _, reference) in frames.items():
        published = pd.read_parquet(verified(f"predictions/{stage}.parquet"),
                                    columns=[*data.LISTING_KEY, "actual_return", *names.values()])
        if not meta[data.LISTING_KEY].reset_index(drop=True).equals(published[data.LISTING_KEY]):
            raise ValueError(f"STEP 43 security keys differ in {stage}")
        if not np.array_equal(meta.actual_return.to_numpy(), published.actual_return.to_numpy(), equal_nan=True):
            raise ValueError(f"STEP 43 actual targets differ in {stage}")
        for new, old in names.items():
            difference = float(np.max(np.abs(reference[new].to_numpy() - published[old].to_numpy())))
            if not np.isfinite(difference) or difference > 1e-12:
                raise ValueError(f"STEP 43 {new} scores differ by {difference:g} in {stage}")
            audit.append(dict(check="score", stage=stage, model_id=new, forecast_rows=len(meta),
                              maximum_difference=difference))
    compact = pd.read_csv(verified("tables/group_combination_performance.csv"))
    baseline = pd.read_csv(verified("tables/baseline_performance.csv"))
    condition = pd.read_csv(verified("tables/low_volatility_conditional_performance.csv"))
    pairs = pd.read_csv(verified("tables/paired_model_comparison.csv"))
    meta, _, scores = frames[VALIDATION]
    minimum = settings["evaluation"]["min_securities"]
    for scope, prior_table, wanted in [("all", pd.concat([compact, baseline]), tuple(REFERENCE)),
                                      ("low_volatility", condition, CONDITIONAL)]:
        expected_ic = prior_table.query("prediction_kind == @VALIDATION and market == 'pooled'").set_index("model_id")
        selected = meta if scope == "all" else meta.loc[meta.low_volatility_cohort]
        result = monthly_metrics(selected, scores.loc[selected.index, list(wanted)], minimum)
        for new in wanted:
            row = expected_ic.loc[REFERENCE[new]]
            observed = result.loc[result.model_id.eq(new)]
            difference = abs(observed.rank_ic.mean() - row.mean_rank_ic)
            if not np.isfinite(difference) or difference > 1e-12 or observed.labeled_rows.sum() != row.observed_rows:
                raise ValueError(f"STEP 43 {scope} Rank IC differs for {new}: {difference:g}")
            audit.append(dict(check=f"{scope}_rank_ic", stage=VALIDATION, model_id=new,
                              forecast_rows=len(selected), maximum_difference=difference))
        if scope == "low_volatility":
            by_model = dict(tuple(result.groupby("model_id")))
            actual = evaluation.pair_months(by_model["VM"], by_model[MARKET_ID], settings)
            reference = pairs.query("comparison == 'conditional_addition' and evaluation_scope == @scope and method == 'VE'").iloc[0]
            for col in ("delta", "bootstrap_ci_low", "bootstrap_ci_high"):
                difference = abs(actual[col] - reference[col])
                if not np.isfinite(difference) or difference > 1e-12:
                    raise ValueError(f"STEP 43 conditional VM-M {col} differs by {difference:g}")
                audit.append(dict(check=f"conditional_{col}", stage=VALIDATION, model_id="VM-M",
                                  forecast_rows=len(selected), maximum_difference=difference))
    inputs[config["step43_config"]] = sha256(root / config["step43_config"])
    if step43["common_sample"] != config["common_sample"]:
        raise ValueError("STEP 43 common sample changed")
    return pd.DataFrame(audit)


def monthly_metrics(meta, scores, minimum):
    rows = []
    for month, cross in meta.groupby("month", sort=True):
        for model_id, score in scores.loc[cross.index].items():
            row = evaluate_signal(score, cross.actual_return, minimum)
            rows.append(dict(month=month, model_id=model_id, **row))
    return pd.DataFrame(rows)


def series_summary(ic):
    values = ic.dropna()
    sd = values.std()
    return dict(mean_rank_ic=values.mean(), icir=values.mean() / sd if sd > 0 else np.nan,
                positive_ic_share=values.gt(0).mean(), valid_ic_months=len(values))


def search_weights(meta, grouped, reference, weights, minimum):
    if meta.month.dt.year.ge(2022).any():
        raise ValueError("Weight search requires training OOF observations only")
    scores = apply_weights(grouped, reference, weights)
    month_rows = []
    for month, rows in meta.dropna(subset="actual_return").groupby("month", sort=True):
        y = rankdata(rows.actual_return.to_numpy())
        x = rankdata(scores.loc[rows.index].to_numpy(), axis=0)
        x -= x.mean(axis=0)
        y -= y.mean()
        denom = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
        ic = np.divide(y @ x, denom, out=np.full(len(weights), np.nan), where=(denom > 0) & (len(rows) >= minimum))
        month_rows.append(pd.Series(ic, index=weights.index, name=month))
    ic = pd.DataFrame(month_rows)
    ic.index.name = "month"
    report = pd.DataFrame({model: series_summary(series) for model, series in ic.items()}).T.join(weights)
    report["valid_ic_months"] = report.valid_ic_months.astype(int)
    report["squared_distance_to_variable_equal"] = ((report[WEIGHTS] - VARIABLE_EQUAL) ** 2).sum(axis=1)
    report.index.name = "model_id"
    report = report.sort_values(["mean_rank_ic", "icir", "squared_distance_to_variable_equal", *WEIGHTS],
                                ascending=[False, False, True, True, True, True], kind="stable").reset_index()
    report.insert(0, "oof_rank", np.arange(1, len(report) + 1))
    overall = report.model_id.iat[0]
    all_positive = report.loc[report[WEIGHTS].gt(0).all(axis=1), "model_id"].iat[0]
    report["selected_overall"] = report.model_id.eq(overall)
    report["selected_all_positive"] = report.model_id.eq(all_positive)
    return report, ic, overall, all_positive


def yearly_stability(report, ic, picks):
    rows = []
    indexed = report.set_index("model_id")
    for role, model in picks.items():
        center = indexed.loc[model, WEIGHTS].to_numpy(dtype=float)
        offsets = (indexed[WEIGHTS] - center).abs()
        neighbors = indexed.loc[indexed.index.str.startswith("G_") & offsets.max(axis=1).le(.100000000001)
                                & offsets.sum(axis=1).le(.200000000001)].index
        selected = [model, *(code for code in neighbors if code != model)]
        for code in selected:
            for year, values in ic[code].groupby(ic.index.year):
                rows.append(dict(reference_role=role, reference_model=model, relation="center" if code == model else "neighbor",
                                 model_id=code, year=year, **indexed.loc[code, WEIGHTS].to_dict(),
                                 **series_summary(values)))
    return pd.DataFrame(rows)


def summarize(months, settings):
    rows = []
    for keys, work in months.groupby(["sample_id", "stage", "scope", "model_id"], sort=False):
        ic = work.rank_ic.dropna()
        lo, hi = metrics.ic_interval(ic, settings)
        rows.append(dict(zip(["sample_id", "stage", "scope", "model_id"], keys, strict=True),
                         **series_summary(ic), formed_rows=int(work.formed_rows.sum()),
                         labeled_rows=int(work.labeled_rows.sum()), evaluated_rows=int(work.evaluated_rows.sum()),
                         spread_months=int(work.spread.count()), mean_top_20=work.q5_return.mean(),
                         mean_bottom_20=work.q1_return.mean(), mean_spread=work.spread.mean(),
                         ic_bootstrap_ci_low=lo, ic_bootstrap_ci_high=hi))
    return pd.DataFrame(rows)


def select_same_count(frame, strategies, divisor, minimum):
    """Apply market-month quotas using scores and listing keys available at formation."""
    if frame[list(strategies.values())].isna().any(axis=None):
        raise ValueError("Selection requires a score for every formation observation")
    records = []
    for (market, month), cross in frame.groupby(["market", "month"], sort=True):
        filtered = cross.loc[cross.low_volatility_cohort]
        quota = min(len(filtered), max(minimum, len(filtered) // divisor)) if len(filtered) else 0
        ranked = {}
        for model, column in strategies.items():
            key = (model == "E", column)
            if key not in ranked:
                universe = filtered if model == "E" else cross
                ranked[key] = universe.sort_values([column, *SORT_KEYS],
                                                   ascending=[False, True, True, True, True]).index[:quota]
            records.append(pd.DataFrame({"market": market, "month": month, "model": model,
                                         "stage_one": cross.low_volatility_cohort,
                                         "selected": cross.index.isin(ranked[key])}, index=cross.index))
    return pd.concat(records)


def selection_months(allocation, actual):
    monthly = []
    joined = allocation.join(actual.rename("actual_return"), validate="many_to_one")
    joined["selected_return"] = joined.actual_return.where(joined.selected)
    for partition in ("market", "pooled"):
        data = joined if partition == "market" else joined.assign(market="pooled")
        group = data.groupby(["model", "market", "month"], sort=True)
        monthly.append(group.agg(formed_rows=("selected", "size"), stage_one_rows=("stage_one", "sum"),
                                 selected_rows=("selected", "sum"), eligible_labels=("actual_return", "count"),
                                 selected_labels=("selected_return", "count"), mean_selected_return=("selected_return", "mean"),
                                 mean_universe_return=("actual_return", "mean")).reset_index())
    out = pd.concat(monthly, ignore_index=True)
    if out.groupby(["market", "month"]).selected_rows.nunique().gt(1).any():
        raise ValueError("Model selection counts differ within a market and month")
    out["mean_excess_vs_universe"] = out.mean_selected_return - out.mean_universe_return
    out["missing_selected_labels"] = out.selected_rows - out.selected_labels
    return out


def selection_performance(months):
    rows = []
    for keys, frame in months.groupby(["stage", "market", "model"], sort=False):
        counts = frame[["formed_rows", "selected_rows", "selected_labels", "missing_selected_labels"]].sum()
        rows.append(dict(zip(["stage", "market", "model"], keys, strict=True), **counts.to_dict(),
                         selected_share=counts.selected_rows / counts.formed_rows,
                         selected_label_share=counts.selected_labels / counts.selected_rows if counts.selected_rows else np.nan,
                         missing_selected_label_share=counts.missing_selected_labels / counts.selected_rows
                         if counts.selected_rows else np.nan,
                         valid_return_months=frame.mean_selected_return.count(),
                         mean_selected_return=frame.mean_selected_return.mean(),
                         mean_universe_return=frame.loc[frame.mean_selected_return.notna(), "mean_universe_return"].mean(),
                         mean_excess_vs_universe=frame.mean_excess_vs_universe.mean()))
    return pd.DataFrame(rows)


def pair_tables(months, selection, best, settings):
    checks = {"low_volatility": [("VM", MARKET_ID), ("VM", "V"), ("VM", "LOW_VOL"), ("VQM_VE", "VM")],
              "all": [(best, "VQM_VE"), (best, "LOW_VOL"), ("VQM_VE", "LOW_VOL")]}
    rows = []
    for keys, work in months.groupby(["sample_id", "scope", "stage"], sort=False):
        sample, scope, stage = keys
        by_model = dict(tuple(work.groupby("model_id")))
        for left, right in checks[scope]:
            rows.append(dict(metric="rank_ic", sample_id=sample, scope=scope, stage=stage, left=left, right=right,
                             **evaluation.pair_months(by_model[left], by_model[right], settings)))
    for stage, work in selection.loc[selection.market.eq("pooled")].groupby("stage", sort=False):
        reference = work.pivot(index="month", columns="model", values="mean_selected_return").sort_index()
        count = work.pivot(index="month", columns="model", values="selected_labels")
        for left, right in [("E", "A"), ("E", "B"), ("E", "C"), ("E", "D"), ("D", "B"), ("D", "C")]:
            common = reference[[left, right]].dropna()
            delta = common[left] - common[right]
            lo, hi = metrics.ic_interval(delta, settings)
            rows.append(dict(metric="selected_return", sample_id="S9", scope="same_market_month_count", stage=stage, left=left,
                             right=right, left_ic=np.nan, right_ic=np.nan, left_mean_return=common[left].mean(),
                             right_mean_return=common[right].mean(), delta=delta.mean(), months=len(delta),
                             left_selected_labels=int(count.loc[delta.index, left].sum()),
                             right_selected_labels=int(count.loc[delta.index, right].sum()),
                             t_nw2=_nw_t(delta, lags=settings["evaluation"]["newey_west_lags"]),
                             bootstrap_ci_low=lo, bootstrap_ci_high=hi))
    return pd.DataFrame(rows)


def candidates(best, weights, scores, selection, pairs):
    design = {"A": "LOW_PBR", "B": "LOW_VOL", "C": "VQM_VE", "D": best, "E": "VM"}
    statuses = dict(A="valuation_baseline", B="primary", C="composite_baseline",
                    D="weight_challenger", E="conditional_challenger")

    def positive(scope, left, right, metric="rank_ic"):
        check = pairs.query("sample_id == 'S9' and scope == @scope and left == @left and right == @right "
                            "and metric == @metric").set_index("stage")
        return check.loc[OOF, "delta"] > 0 and check.loc[VALIDATION, "bootstrap_ci_low"] > 0

    if all(positive("all", best, other) for other in ("VQM_VE", "LOW_VOL")):
        statuses.update(B="market_baseline", D="primary")
    if (all(positive("low_volatility", "VM", other) for other in (MARKET_ID, "LOW_VOL"))
            and positive("same_market_month_count", "E", "B", "selected_return")):
        statuses["E"] = "conditional_finalist"
    if best in (design["A"], design["B"], design["C"]):
        statuses["D"] = "alias"
    rows = []
    for model, score in design.items():
        scope = "low_volatility" if model == "E" else "all"
        rank = scores.query("sample_id == 'S9' and scope == @scope and model_id == @score").set_index("stage")
        result = selection.query("market == 'pooled' and model == @model").set_index("stage")
        mix = weights.loc[score].to_dict() if score in weights.index else {}
        if model == "E":
            mix = dict(zip(WEIGHTS, (.4, 0., .6), strict=True))
        included = {"A": "V", "B": "M"}.get(model, "".join(g for g, w in zip(GROUPS, WEIGHTS) if mix.get(w, 0) > 0))
        rows.append(dict(model=model, score=score, included_groups=included, **mix, role=statuses[model], rank_ic_scope=scope,
                         oof_ic=rank.loc[OOF, "mean_rank_ic"], validation_ic=rank.loc[VALIDATION, "mean_rank_ic"],
                         oof_selected_return=result.loc[OOF, "mean_selected_return"],
                         validation_selected_return=result.loc[VALIDATION, "mean_selected_return"],
                         selection_rule="take matching quota from low-volatility cohort by VM score" if model == "E"
                         else "take matching quota from full S9 by score",
                         alias_of="C" if model == "D" and score == design["C"] else ""))
    return pd.DataFrame(rows)


def run(config_path=CONFIG, *, root=ROOT, output_root=ROOT, figures=True, font=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if tuple(config["group_order"]) != GROUPS or config["grid_units"] != 10 or config["common_sample"] != "S9":
        raise ValueError("STEP 44 requires the pinned VQM design on S9")
    if config["two_stage"]["low_volatility_quintile"] != 1:
        raise ValueError("Low volatility cohort must replay the STEP 43 first quintile")
    step43 = json.loads((root / config["step43_config"]).read_text(encoding="utf-8"))
    panel, ranks, weighted, settings, _, inputs, historical, directions = training.prepare(root, step43)
    dates = panel.loc[panel[data.Y].notna(), [data.END, data.SETTLED]]
    if panel.dt.ge("2024-01-01").any() or dates.ge("2024-01-01").any(axis=None):
        raise ValueError("Sealed OOS date in the STEP 44 inputs")
    sample = config["maximum_sample"]
    panel = panel.assign(**{sample: panel[training.fields_for("VQM", step43["groups"])].notna().all(axis=1)},
                         low_volatility_cohort=evaluation.conditional_masks(panel)["low_volatility"])
    if (panel.S9 & ~panel[sample]).any():
        raise ValueError("Maximum sample does not contain the full S9")
    minimum = settings["evaluation"]["min_securities"]
    frames = make_frames(panel, ranks, weighted, settings, "S9", step43["groups"])
    replay = validate_history(root, config, step43, frames, inputs, settings)
    print(f"STEP 43 재현 검사 {len(replay)}개 통과", flush=True)
    weights = weight_grid(config["grid_units"])
    grid, ic, best, all_positive = search_weights(*frames[OOF], weights, minimum)
    print(f"학습 OOF 선택 {best}, 세 정보군 양수 선택 {all_positive}", flush=True)
    selected = list(dict.fromkeys(["VQM_VE", "VQM_GE", MARKET_ID, best, all_positive]))
    rank_parts = []
    selection_parts = []
    sample_parts = []
    rule = config["two_stage"]
    for stage, (meta, group_scores, reference) in frames.items():
        scores = reference.join(apply_weights(group_scores, reference, weights.loc[selected]).drop(
            columns=reference.columns, errors="ignore"
        ), validate="one_to_one")
        all_months = monthly_metrics(meta, scores, minimum).assign(scope="all")
        cohort = meta.loc[meta.low_volatility_cohort]
        conditional = monthly_metrics(cohort, scores.loc[cohort.index, list(CONDITIONAL)], minimum).assign(
            scope="low_volatility"
        )
        rank_parts.append(pd.concat([all_months, conditional], ignore_index=True).assign(sample_id="S9", stage=stage))
        design = {"A": "LOW_PBR", "B": "LOW_VOL", "C": "VQM_VE", "D": best, "E": "VM"}
        formed = meta.drop(columns="actual_return").join(scores)
        allocation = select_same_count(formed, design, rule["final_divisor"], rule["minimum_if_stage_one_nonempty"])
        selection_parts.append(selection_months(allocation, meta.actual_return).assign(stage=stage))
        sample_parts += [dict(sample_id="S9", stage=stage, scope=scope, signals=len(sub), labels=sub.actual_return.count())
                         for scope, sub in [("all", meta), ("low_volatility", cohort)]]
    available = panel.loc[panel[sample] & panel.split.eq("internal_validation")]
    extended, refs = score_design(weighted.loc[available.index], available, step43["groups"])
    extended_scores = apply_weights(extended, refs, weights.loc[selected]).assign(LOW_VOL=refs.LOW_VOL)
    rank_parts.append(monthly_metrics(available.rename(columns={data.Y: "actual_return"}), extended_scores, minimum)
                      .assign(sample_id=sample, stage=VALIDATION, scope="all"))
    sample_parts.append(dict(sample_id=sample, stage=VALIDATION, scope="all", signals=len(available),
                             labels=available[data.Y].count()))
    rank_months = pd.concat(rank_parts, ignore_index=True)
    selection = pd.concat(selection_parts, ignore_index=True)
    performance = summarize(rank_months, settings)
    for code in selected:
        replayed = performance.query("stage == @OOF and sample_id == 'S9' and scope == 'all' and model_id == @code")
        if not np.isclose(replayed.mean_rank_ic.item(), ic[code].mean(), rtol=0., atol=1e-12):
            raise ValueError(f"OOF search and evaluation Rank IC diverge for {code}")
    selection_summary = selection_performance(selection)
    pairs = pair_tables(rank_months, selection, best, settings)
    summaries = performance.merge(weights.reset_index(), on="model_id", how="left", validate="many_to_one")
    summaries["selected_overall"] = summaries.model_id.eq(best)
    summaries["selected_all_positive"] = summaries.model_id.eq(all_positive)
    yearly_picks = {"overall": best, "variable_equal": "VQM_VE"}
    if all_positive not in yearly_picks.values():
        yearly_picks["all_positive"] = all_positive
    tables = {
        "conditional_value_reproduction": summaries.loc[summaries.scope.eq("low_volatility")],
        "weight_grid_search_oof": grid,
        "weight_grid_search_top10": grid.head(10),
        "selected_weight_performance": summaries.loc[summaries.scope.eq("all")],
        "weight_stability_by_year": yearly_stability(grid, ic, yearly_picks),
        "two_stage_selection_performance": selection_summary,
        "paired_model_comparison": pairs,
        "sample_coverage": pd.DataFrame(sample_parts),
        "final_model_candidates": candidates(best, weights, performance, selection_summary, pairs),
        "monthly_rank_ic": rank_months,
        "two_stage_selection_monthly": selection,
        "step43_reproduction_audit": replay,
    }
    target = output_root / "outputs" / config["stage_id"]
    (target / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(target / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    figure_names = []
    if figures:
        from .vqm_weight_optimization_figures import write_figures

        figure_names = write_figures(tables, target / "figures", font)
    output = [*(target / "tables").glob("*.csv"), *(target / "figures" / name for name in figure_names)]
    source = sorted((root / "src/analysis").glob("vqm_weight_optimization*.py"))
    manifest = dict(stage=config["stage_id"], base_commit=config["source_commit"],
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    config_sha256=sha256(config_path), inputs=inputs, historical_audit=historical,
                    seed=settings["seed"], splits=settings["splits"], sealed_oos=settings["sealed_oos"],
                    directions=directions, selection_rule=rule, weight_selection_order=config["selection_order"],
                    selected={model: weights.loc[model].to_dict() for model in dict.fromkeys([best, all_positive])},
                    selected_roles={"overall": best, "all_positive": all_positive}, figure_names=figure_names,
                    table_rows={name: len(table) for name, table in tables.items()},
                    environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                     scipy=scipy.__version__, pyarrow=pyarrow.__version__, matplotlib=matplotlib.__version__),
                    source_sha256={path.relative_to(root).as_posix(): sha256(path) for path in source},
                    output_sha256={path.relative_to(target).as_posix(): sha256(path) for path in sorted(output)})
    (target / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    print(f"{len(tables)}개 결과표 · {len(figure_names)}개 그림 저장", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    run(args.config, root=args.input_root.resolve(), output_root=args.output_root.resolve(),
        figures=not args.no_figures, font=args.font)


if __name__ == "__main__":
    main()
