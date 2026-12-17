"""Out-of-sample variable ablation and permutation importance for fixed equal VQM."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import vqm_financial_followup as previous
from .vqm_recovery_figures import LABELS
from .vqm_recovery_statistics import confidence
from .vqm_recovery_validation import FIELDS, M, OUTPUT, Q, V

GROUPS = {**{f: [f] for f in FIELDS}, "V": V, "Q": Q, "M": M}
REPEATS = 100
SEED = 45


def effects(baseline, perturbed, settings):
    """Use only paired monthly observations, then summarize calendar uncertainty."""
    difference = baseline.to_numpy()[:, None]-perturbed
    averaged = pd.DataFrame(difference, index=baseline.index).mean(axis=1).dropna()
    baseline_paired = baseline.reindex(averaged.index)
    if averaged.empty:
        return dict(months=0, baseline=np.nan, perturbed=np.nan, delta=np.nan)
    across_draws = pd.DataFrame(difference).mean(axis=0).dropna()
    pairs = np.isfinite(difference).sum(axis=0)
    return dict(**confidence(averaged, settings), baseline=baseline_paired.mean(),
                perturbed=(baseline_paired-averaged).mean(), draw_months_min=int(pairs.min()),
                draw_months_max=int(pairs.max()), draw_p025=across_draws.quantile(.025),
                draw_p975=across_draws.quantile(.975))


def evaluate(signals, labels, settings, data):
    ranks = signals[[f"{f}_rank" for f in FIELDS]].set_axis(FIELDS, axis=1)
    template = signals[["month", "market"]].join(ranks).join(labels.rename("actual"))
    minimum = settings["evaluation"]["min_securities"]
    score = data.features.evaluate_signal
    months = sorted(template.month.unique())
    metric_names = ["rank_ic", "spread"]
    baseline = pd.DataFrame(index=pd.DatetimeIndex(months), columns=metric_names, dtype=float)
    groups = list(template.groupby("month", sort=True))
    omitted = np.full((len(groups), len(GROUPS), len(metric_names)), np.nan)
    permuted = np.full((len(groups), len(GROUPS), len(metric_names), REPEATS), np.nan)
    random = np.random.default_rng(SEED)
    positions = {f: FIELDS.index(f) for f in FIELDS}
    for m, (month, frame) in enumerate(groups):
        values = frame[FIELDS].to_numpy()
        sums = values.sum(axis=1)
        market_positions = list(frame.groupby("market", sort=True).indices.values())
        actual = frame.actual.reset_index(drop=True)
        metrics = score(pd.Series(sums/len(FIELDS)), actual, minimum)
        baseline.loc[month] = [metrics[k] for k in metric_names]
        for j, features in enumerate(GROUPS.values()):
            selected = values[:, [positions[f] for f in features]].sum(axis=1)
            remainder = sums-selected
            reduced = score(pd.Series(remainder/(len(FIELDS)-len(features))), actual, minimum)
            omitted[m, j] = [reduced[k] for k in metric_names]
            for repeat in range(REPEATS):
                shuffled = selected.copy()
                for group in market_positions:
                    shuffled[group] = selected[random.permutation(group)]
                metric = score(pd.Series((remainder+shuffled)/len(FIELDS)), actual, minimum)
                permuted[m, j, :, repeat] = [metric[k] for k in metric_names]
    published = previous.table("oos_monthly_rank_ic").query("market=='pooled' and scope=='all_S9' and model_id=='C'")
    published.index = pd.to_datetime(published.month)
    previous.require(np.allclose(baseline, published.reindex(baseline.index)[metric_names], equal_nan=True,
                                 atol=1e-13, rtol=0), "Unperturbed C does not match published monthly performance")
    rows = []
    for j, (name, shifted) in enumerate(GROUPS.items()):
        for i, metric in enumerate(metric_names):
            for method, distribution in [("ablation", omitted[:, j, i, None]), ("permutation", permuted[:, j, i])]:
                stats = effects(baseline[metric], distribution, settings)
                rows.append(dict(method=method, feature=name, group_size=len(shifted), metric=metric,
                                 repeats=distribution.shape[1], formed_rows=len(signals),
                                 label_rows=int(labels.count()), **stats))
    result = pd.DataFrame(rows)
    result["p_holm"] = result.groupby(["method", "metric", result.group_size.eq(1)]).p.transform(data.ablation.holm)
    return result


def draw(result, path):
    order = result.query("method=='permutation' and metric=='rank_ic' and group_size==1").sort_values("delta").feature
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 5), layout="constrained")
    for ax, method, title in zip(axes, ["ablation", "permutation"],
                                 ["Remove a feature · reweight the rest", "Permute within market-month · keep weights"],
                                 strict=True):
        rows = result.query("method==@method and metric=='rank_ic'").set_index("feature").loc[order]
        for i, row in enumerate(rows.itertuples()):
            ax.hlines(i, row.ci_low, row.ci_high, color="#386f79", linewidth=2)
            ax.scatter(row.delta, i, color="#086f64", zorder=3, marker="o" if method=="ablation" else "D")
        ax.axvline(0, color="#333333", linewidth=.8)
        ax.set(title=title, xlabel="Rank IC decrease vs intact C")
    axes[0].set_yticks(np.arange(len(order)), [LABELS[f] for f in order])
    fig.suptitle("Equal-weight VQM · 38,605 observed H60 labels · 95% three-month block intervals")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    settings = json.loads(previous.published("config/45_final_oos_backtest.json"))
    with tempfile.TemporaryDirectory(prefix="vqm-permutation-") as folder:
        temp = Path(folder)
        for folder in ("src", "config"):
            shutil.copytree(previous.ROOT / folder, temp / folder)
        sys.path.insert(0, str(temp))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        prior = data.read_config(temp, settings)
        settings.update(evaluation=prior[2]["evaluation"], seed=prior[2]["seed"])
        hashes = json.loads(previous.published(f"{previous.STEP45}/run_manifest.json"))["inputs"]
        for path, digest in hashes.items():
            if path.endswith(".parquet"):
                previous.require(data.features.sha256(previous.ROOT / path) == digest, f"STEP 45 hash differs: {path}")
        paths = data.source_paths(previous.ROOT)
        prices, index, sessions = data.raw_close_inputs(paths, pd.Timestamp(settings["oos_start"]))
        signals, _, _ = data.load_signals(previous.ROOT / settings["panel"]["path"],
                                          previous.ROOT / prior[3]["inputs"]["roa"], settings, prior,
                                          paths, prices, sessions, index, [])
        label_input = SimpleNamespace(paths=paths, signals=signals, index=index, sessions=sessions, audit=[])
        labels, _ = data.build_labels(label_input, temp)
        previous.require(len(signals) == 44406 and labels.market_adjusted_return.count() == 38605,
                         "S9 formation or H60 outcomes changed")
        result = evaluate(signals, labels.market_adjusted_return, settings, data)
    target = options.output
    (target / "tables").mkdir(parents=True, exist_ok=True)
    (target / "figures").mkdir(parents=True, exist_ok=True)
    result.to_csv(target / "tables/variable_importance.csv", index=False)
    draw(result, target / "figures/08_variable_importance.png")
    print(f"{len(result)} ablation/permutation rows written")


if __name__ == "__main__":
    main()
