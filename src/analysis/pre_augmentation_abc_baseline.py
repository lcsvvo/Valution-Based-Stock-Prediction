"""Recalculate the pre-augmentation 60-session A/B/C baseline through 2023 only."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.analysis.pbr_scenario_sample_coverage import data_path, krx_fill
from src.analysis.valuation_core import inputs as data, models
from src.preprocessing.valuation_research_inputs import Inputs, digest

matplotlib.use("Agg")
from matplotlib import pyplot as plt

STAGE = "30_pre_augmentation_abc_baseline"
YEARS = range(2014, 2024)
PERIOD_YEARS = {"development": range(2014, 2022), "internal_validation": range(2022, 2024)}
PERIODS = tuple(PERIOD_YEARS)
ABC = ("A", "B", "C")
SETTINGS = ("S0", "S1", "S2")
STEP28 = Path("outputs/28_valuation_core_predictive_validation")
COMMON = "common"
EXTRA = ("C", "A")


def panel_and_history(root, history_path, expected, resolver):
    base = root / "data/processed/26_valuation_research_preprocessing"
    manifest = json.loads((root / "outputs/26_valuation_research_preprocessing/run_manifest.json").read_text(encoding="utf-8"))
    checksums = {row["path"]: row["sha256"] for row in manifest["files"]}
    paths = {}
    for year in YEARS:
        for name in ("valuation_pit_panel", "financial_history_pit", "market_features"):
            candidate = data_path(base, year, name)
            relative = candidate.relative_to(base).as_posix()
            paths[year, name] = resolver.get("STEP26", candidate, relative, expected=checksums[relative])
    panel = data.load_panel(paths, years=YEARS)
    for column in ("dt", "period_end", "financial_available_on"):
        panel[column] = panel[column].astype("datetime64[ns]")
    calendar = data.market_calendar(paths, years=YEARS)
    calendar["dt"] = calendar.dt.astype("datetime64[ns]")
    if history_path is None:
        history = pd.concat([pd.read_parquet(paths[y, "financial_history_pit"],
                                             columns=data.VERSION_COLUMNS) for y in YEARS], ignore_index=True)
        history = history.drop_duplicates()
    else:
        history = pd.read_parquet(resolver.get("STEP19", history_path, expected=expected["STEP19"]),
                                  columns=data.VERSION_COLUMNS)
    history = data._dates(history)
    if history.available_on.ge(data.FINAL).any() or panel.dt.ge(data.FINAL).any() or calendar.dt.ge(data.FINAL).any():
        raise ValueError("Reserved final-period dates in historical data")
    return panel, history, calendar


def frozen_labels(root, panel, calendar, resolver):
    pieces = []
    base = root / "data/processed/final_preprocessing/development/daily"
    anchors = panel.loc[panel.eligible_key & panel.finance_pit]
    for years in PERIOD_YEARS.values():
        start, stop = pd.Timestamp(years.start, 1, 1), pd.Timestamp(years.stop, 1, 1)
        files = [resolver.get("STEP77", base / f"{year}.parquet", f"development/daily/{year}.parquet")
                 for year in years]
        sessions = calendar.loc[calendar.dt.ge(start) & calendar.dt.lt(stop)]
        rows = anchors.loc[anchors.dt.ge(start) & anchors.dt.lt(stop)]
        labels = data.final_labels(rows, sessions, files, start=start)
        labels = labels.loc[labels[data.LABEL].notna()]
        if not labels[data.END].lt(stop).all():
            raise ValueError("A return label crossed an evaluation split")
        pieces.append(labels)
    result = pd.concat(pieces, ignore_index=True)
    if result.duplicated(data.SIGNAL_KEY).any():
        raise ValueError("Duplicate security-month return label")
    return result


def compare(panel, verified_scores, krx_scores):
    metrics, monthly, samples = [], [], []
    for setting, scores, names in (
        ("S0", verified_scores, models.MODELS),
        ("S1", verified_scores, ABC),
        ("S2", krx_scores, ABC),
    ):
        scores = scores.copy()
        month, _ = models.evaluate(scores, model_names=names)
        month = month.loc[month["sample"].eq(COMMON)]
        monthly.append(month.assign(setting=setting))
        for period, rows in scores.groupby("split"):
            eligible = rows.common_label
            evaluated = rows.common_evaluated
            samples.append(dict(setting=setting, period=period, common_issuer_months=int(eligible.sum()),
                                evaluated_issuer_months=int(evaluated.sum()), eligible_months=rows.loc[evaluated, "dt"].nunique(),
                                calendar_months=len(PERIOD_YEARS[period])*12))
        summary = month.groupby(["split", "model"])[list(models.METRICS)].mean()
        summary = summary.stack().rename("estimate").rename_axis(["period", "comparison", "metric"]).reset_index()
        metrics.append(summary.assign(setting=setting, ci_low=np.nan, ci_high=np.nan))
        original = models.CONTRASTS if names == models.MODELS else (("B", "A"), ("C", "B"))
        paired = models.inference(month, panel, periods=PERIODS, model_names=names, contrasts=original)
        # Draw the new contrast separately to preserve the frozen STEP28 RNG sequence for C-B.
        extra = models.inference(month, panel, periods=PERIODS, model_names=names, contrasts=(EXTRA,))
        combined = pd.concat([paired, extra], ignore_index=True)
        kept = combined.loc[combined["sample"].eq(COMMON) & combined.comparison.isin(["C-B", "C-A"])]
        metrics.append(kept.rename(columns={"split": "period"}).assign(setting=setting))
    result = pd.concat(metrics, ignore_index=True)[
        ["setting", "period", "comparison", "metric", "estimate", "ci_low", "ci_high"]]
    return pd.DataFrame(samples), result, pd.concat(monthly, ignore_index=True)


def score_with_labels(scores, labels):
    return scores.merge(labels[[*data.SIGNAL_KEY, data.LABEL]], on=data.SIGNAL_KEY,
                        how="left", validate="one_to_one")


def reconcile(root, metrics, counts, setting="S0"):
    reference = STEP28 / "tables"
    old = pd.read_csv(root / reference / "performance.csv", nrows=len(PERIODS) * len(models.MODELS))
    if not (old["sample"].eq(COMMON) & old["split"].isin(PERIODS)).all():
        raise ValueError("Unexpected STEP 28 performance reference order")
    measures = [*models.METRICS, "issuer_months", "months"]
    old = old.set_index(["split", "model"])[measures].stack().rename("step28").reset_index()
    old.columns = ["period", "comparison", "metric", "step28"]
    new = metrics.loc[metrics.setting.eq(setting) & metrics.comparison.isin(models.MODELS)].copy()
    for period, row in counts.set_index("period").iterrows():
        for name in models.MODELS:
            extra = pd.DataFrame({"period": period, "comparison": name, "metric": ["issuer_months", "months"],
                                  "estimate": [row.evaluated_issuer_months, row.eligible_months]})
            new = pd.concat([new, extra], ignore_index=True)
    nrows = len(PERIODS) * len(models.CONTRASTS) * len(models.METRICS)
    paired = pd.read_csv(root / reference / "paired_inference.csv", nrows=nrows)
    if not (paired["sample"].eq(COMMON) & paired["split"].isin(PERIODS)).all():
        raise ValueError("Unexpected STEP 28 inference reference order")
    paired = paired.loc[paired.comparison.eq("C-B")]
    for field in ("estimate", "ci_low", "ci_high"):
        old_ci = paired[["split", "comparison", "metric", field]].rename(columns={"split": "period", field: "step28"})
        old_ci["metric"] += "_" + field
        old = pd.concat([old, old_ci], ignore_index=True)
        found = metrics.loc[metrics.setting.eq(setting) & metrics.comparison.eq("C-B"), ["period", "comparison", "metric", field]]
        found = found.rename(columns={field: "estimate"}).assign(metric=lambda frame: frame.metric + "_" + field)
        new = pd.concat([new, found], ignore_index=True)
    keys = ["period", "comparison", "metric"]
    comparison = old.merge(new[[*keys, "estimate"]], on=keys, validate="one_to_one", how="left")
    comparison["matches"] = np.isclose(comparison.step28, comparison.estimate, atol=1e-10, rtol=1e-8, equal_nan=False)
    return comparison


def figure(metrics, dest):
    colors = {"A": "#526677", "B": "#327ABD", "C": "#008573"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for axis, period in zip(axes, PERIODS):
        rows = metrics.loc[metrics.period.eq(period) & metrics.metric.eq("rank_ic") & metrics.comparison.isin(ABC)]
        wide = rows.pivot(index="setting", columns="comparison", values="estimate").reindex(SETTINGS)
        wide.plot.bar(ax=axis, color=[colors[name] for name in ABC], rot=0, legend=False)
        axis.set_title("Development 2014–2021" if period == "development" else "Internal validation 2022–2023")
        axis.set_xlabel("")
        axis.axhline(0, color="#555555", linewidth=0.8)
    axes[0].set_ylabel("Monthly mean Rank IC")
    axes[1].legend(title="Model", frameon=False)
    fig.suptitle("Pre-augmentation baseline · 60 trading sessions")
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


def run(root, output, *, history_path=None, step25_path=None):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    manifest = json.loads((root / STEP28 / "run_manifest.json").read_text(encoding="utf-8"))
    expected = {entry["source"]: entry["sha256"] for entry in manifest["inputs"] if entry["source"] in {"STEP19", "STEP25"}}
    common_dir = Path(subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    ).strip())
    resolver = Inputs([common_dir / "lfs/objects"])
    panel, history, calendar = panel_and_history(root, history_path, expected, resolver)
    print("Historical inputs verified; calculating 60-session labels.", flush=True)
    labels = frozen_labels(root, panel, calendar, resolver)
    krx_dir = root / "data/processed/krx_bps_pbr_yearly"
    krx_paths = {year: krx_dir / f"krx_bps_pbr_{year}.parquet" for year in YEARS}
    krx_hashes = {path.name: digest(path) for path in krx_paths.values()}
    expected_krx = json.loads((root / "outputs/pbr_scenario_sample_coverage/run_manifest.json").read_text(encoding="utf-8"))["krx_files_sha256"]
    if any(expected_krx.get(name) != sha for name, sha in krx_hashes.items()):
        raise ValueError("KRX PBR input differs from PR #100")
    _, _, pbr = krx_fill(panel, krx_dir, years=YEARS, return_pbr=True)
    krx = panel.assign(pbr_verified=pbr, bps_verified_krw=panel.close.div(pbr),
                       a_eligible=panel.eligible_key & panel.finance_pit & pbr.notna())
    fits = models.fit_financials(panel)
    empty_history = history.iloc[:0]
    verified, _ = models.values(panel, history, empty_history, fits)
    print("Restored PBR signals ready; calculating KRX-only signals.", flush=True)
    # The shared scorer expects a D audit frame. KRX only evaluates A/B/C.
    krx_scores, _ = models.values(krx, history, empty_history, fits.assign(beta_roe=np.nan, beta_debt=np.nan))
    counts, metrics, month = compare(panel, score_with_labels(verified, labels), score_with_labels(krx_scores, labels))
    check = reconcile(root, metrics, counts.loc[counts.setting.eq("S0")])
    check["run"] = "common_STEP77_label"
    if history_path is not None and step25_path is not None:
        old_labels = data.existing_labels(step25_path, panel.loc[panel.eligible_key], calendar, resolver, expected["STEP25"])
        original_scores = score_with_labels(verified, old_labels)
        exact_counts, exact_metrics, _ = compare(panel, original_scores, score_with_labels(krx_scores, labels))
        exact = reconcile(root, exact_metrics, exact_counts.loc[exact_counts.setting.eq("S0")])
        check = pd.concat([check, exact.assign(run="original_STEP25_label")], ignore_index=True)
    print(counts.to_string(index=False), flush=True)
    print(check.groupby("run").matches.agg(["sum", "size"]).to_string(), flush=True)
    (output / "tables").mkdir(parents=True)
    (output / "figures").mkdir()
    tables = {"sample": counts, "metrics": metrics, "step28_reproduction": check,
              "monthly": month[["setting", "split", "dt", "model", "issuer_months", *models.METRICS]]}
    for name, table in tables.items():
        table.to_csv(output / f"tables/{name}.csv", index=False)
    figure(metrics, output / "figures/01_rank_ic.png")
    record = {"stage": STAGE, "input_commit": subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip(), "analysis_years": list(YEARS), "software": software_versions(),
              "history": "STEP19 frozen receipts" if history_path is not None else "STEP26 frozen development receipts",
              "label": "STEP77 recomputed 60-session label; purged at 2022-01-01 and 2024-01-01",
              "rules": models.RULES, "checked_files": resolver.rows, "krx_sha256": krx_hashes}
    sources = [Path(__file__), Path(__file__).with_name("pbr_scenario_sample_coverage.py"),
               *sorted(Path(__file__).with_name("valuation_core").glob("*.py"))]
    source_root = Path(__file__).resolve().parents[2]
    record["code_sha256"] = {path.relative_to(source_root).as_posix(): digest(path) for path in sources}
    (output / "run_manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def software_versions():
    packages = ("pandas", "numpy", "pyarrow", "scipy", "duckdb", "matplotlib")
    return {"python": platform.python_version(), **{package: version(package) for package in packages}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history", type=Path, help="Original STEP19 receipt file, if available")
    parser.add_argument("--step25", type=Path, help="Original STEP25 labels for independent S0 reconciliation")
    args = parser.parse_args()
    if args.step25 and not args.history:
        parser.error("--step25 requires the matching --history")
    root = args.root.resolve()
    run(root, args.output or root / "outputs" / STAGE, history_path=args.history, step25_path=args.step25)


if __name__ == "__main__":
    main()
