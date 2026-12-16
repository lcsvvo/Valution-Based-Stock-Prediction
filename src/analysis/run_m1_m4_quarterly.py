"""Run PR #88 after the STEP 26 development Parquets are available.

From the repository root, run python -m src.analysis.run_m1_m4_quarterly.
Use --help for input locations and bootstrap settings.
"""

import argparse
import json
import platform
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.backtest_support.delisting import OUTCOMES, load_outcomes
from src.preprocessing.valuation_research_inputs import Inputs, digest

from .m1_m4_quarterly import (
    DAILY_COLUMNS, FIRST_YEAR, LAST_YEAR, MARKET_COLUMNS, MARKETS, MODELS, PAIR_COLUMNS,
    PANEL_COLUMNS, POOLS, SCORE_COLUMNS, SECURITY_KEY, SIGNALS, as_mask, build_sample,
    check_unique, link_outcome, market_calendar, pair_counts, paired_comparisons,
    quarter_anchors, quarter_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
STEP26 = "26_valuation_research_preprocessing"
STAGE = "27_m1_m4_quarterly_analysis"
ARTIFACTS = {
    "valuation_pit_panel": PANEL_COLUMNS,
    "peer_scores": SCORE_COLUMNS,
    "peer_candidates": PAIR_COLUMNS,
    "market_features": MARKET_COLUMNS,
    "security_trading_eligibility": DAILY_COLUMNS,
    "financial_history_pit": None,
}
VALID_OUTCOMES = ("complete", "verified_liquidation_sale")


def verified_inputs(root, manifest, inventory):
    declared = {row["path"]: row for row in manifest["files"]}
    if manifest["stage"] != STEP26 or manifest["config"]["development"] != [FIRST_YEAR, LAST_YEAR]:
        raise ValueError("Expected the STEP 26 manifest for development years 2014–2023")
    paths = {}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        paths[year] = {}
        for artifact, columns in ARTIFACTS.items():
            name = f"development/year={year}/{artifact}.parquet"
            entry = declared.get(name)
            if not entry or not entry.get("sha256"):
                raise ValueError(f"Missing STEP 26 manifest checksum for {name}")
            path = inventory.get("STEP26", root / name, name, expected=entry["sha256"], used=columns is not None)
            if inventory.rows[-1]["rows"] != entry["rows"]:
                raise ValueError(f"STEP 26 manifest row count mismatch for {name}")
            missing = set(columns or ()).difference(pq.ParquetFile(path).schema_arrow.names)
            if missing:
                raise ValueError(f"Missing columns in {name}: {', '.join(sorted(missing))}")
            paths[year][artifact] = path
    return paths


def read_rows(path, columns, year, *, days=None, window=None, codes=None):
    """Project only the needed columns and use Parquet predicate pushdown on daily data."""
    date_type = pq.ParquetFile(path).schema_arrow.field("dt").type

    def date_key(day):
        return day.date() if pa.types.is_date(date_type) else day.to_pydatetime()

    filters = []
    if days is not None:
        filters.append(("dt", "in", [date_key(day) for day in days]))
    if window is not None:
        filters.extend([("dt", ">=", date_key(window[0])), ("dt", "<=", date_key(window[1]))])
    if codes is not None:
        filters.append(("code", "in", codes))
    frame = pd.read_parquet(path, columns=columns, filters=filters or None)
    frame["dt"] = pd.to_datetime(frame.dt).astype("datetime64[ns]")
    if frame.dt.isna().any() or not frame.dt.dt.year.eq(year).all():
        raise ValueError(f"Dates outside partition year {year} in {path.name}")
    if "listing_date" in frame:
        frame["listing_date"] = pd.to_datetime(frame.listing_date).astype("datetime64[ns]")
    return frame


def load_signals(paths):
    panels, scores, counts, markets = [], [], [], []
    for year, files in paths.items():
        panel = read_rows(files["valuation_pit_panel"], PANEL_COLUMNS, year)
        quarter_rows = panel.loc[as_mask(panel.quarter_end_anchor)]
        if quarter_rows.dt.dt.to_period("Q").nunique() != 4:
            raise ValueError(f"Expected four STEP 26 quarter-end anchors in {year}")
        days = pd.DatetimeIndex(quarter_rows.dt.unique())
        panels.append(quarter_rows)
        scores.append(read_rows(files["peer_scores"], SCORE_COLUMNS, year, days=days))
        counts.append(pair_counts(read_rows(files["peer_candidates"], PAIR_COLUMNS, year, days=days)))
        markets.append(read_rows(files["market_features"], MARKET_COLUMNS, year))
    panel = pd.concat(panels, ignore_index=True)
    calendars = market_calendar(pd.concat(markets, ignore_index=True))
    anchors = quarter_anchors(panel, calendars)
    return build_sample(panel, pd.concat(scores, ignore_index=True), pd.concat(counts)), calendars, anchors


def load_paths(paths, target, day, end, official_paths):
    daily_frames = []
    for year in range(day.year, end.year + 1):
        keys = target[SECURITY_KEY[1:]].drop_duplicates()
        options = dict(window=(day, end), codes=target.code.unique().tolist())
        daily = read_rows(paths[year]["security_trading_eligibility"], DAILY_COLUMNS, year, **options)
        daily = daily.merge(keys, on=SECURITY_KEY[1:], validate="many_to_one")
        if official_paths:
            columns = [*SECURITY_KEY, "official_base_krw"]
            official = read_rows(official_paths[year], columns, year, **options)
            daily = daily.merge(official, on=SECURITY_KEY, how="left", validate="one_to_one")
        daily_frames.append(daily)
    daily = pd.concat(daily_frames, ignore_index=True)
    check_unique(daily, SECURITY_KEY, "security price session")
    return daily.groupby(SECURITY_KEY[1:], sort=False)


def label_quarters(samples, paths, calendars, anchors, exits, official_paths=None):
    base = samples["native"]
    targets = base.loc[pd.concat([x.signal_status.eq("ready") for x in samples.values()], axis=1).any(axis=1)]
    episodes = dict(tuple(exits.groupby(["market", "stock_code"], sort=False)))
    labels = []
    next_anchors = anchors.shift(-1)
    for quarter, group in targets.groupby(targets.dt.dt.to_period("Q"), sort=True):
        day, end = anchors[quarter], next_anchors[quarter]
        paths_by_security = load_paths(paths, group, day, end, official_paths) if pd.notna(end) else {}
        empty = pd.DataFrame(columns=DAILY_COLUMNS).astype(
            {"dt": "datetime64[ns]", "close": float, "pos": float,
             "volume": float, "adjusted_price_return_1d": float})
        for row in group.itertuples():
            key = tuple(getattr(row, field) for field in SECURITY_KEY[1:])
            try:
                price = paths_by_security.get_group(key)
            except (AttributeError, KeyError):
                price = empty
            outcome = link_outcome(row, price, calendars[row.market], end,
                                   episodes.get((row.market, row.code), exits.iloc[:0]))
            labels.append(dict(row_index=row.Index, **outcome))
    columns = ["row_index", "label_end", "stock_return", "market_return", "market_adjusted_return",
               "failure_date", "outcome_detail", "verified_action_days", "outcome_status"]
    return pd.DataFrame(labels, columns=columns).set_index("row_index")


def report_tables(samples, labels, anchors, bootstrap):
    quarterly, coverage, attrition = [], [], []
    for name, rows in samples.items():
        rows = rows.join(labels, validate="one_to_one")
        ready = rows.signal_status.eq("ready")
        linked = ready & rows.outcome_status.isin(VALID_OUTCOMES)
        rows["usable"] = linked
        if not np.isfinite(rows.loc[linked, "market_adjusted_return"].to_numpy(float)).all():
            raise ValueError("Nonfinite outcome reached the common sample")
        for quarter, day in anchors.items():
            group = rows.loc[rows.dt.eq(day)]
            metrics = quarter_metrics(group.loc[group.usable])
            quarterly.append(metrics.assign(sample=name, quarter=quarter, dt=day, year=day.year))
        rows["signal_ready"] = ready
        rows["official_industry_date"] = linked & as_mask(rows.industry_publication_verified)
        rows["lagged_industry_anchor"] = linked & as_mask(rows.industry_lag_eligible)
        rows["verified_action"] = linked & rows.verified_action_days.gt(0)
        rows["verified_liquidation"] = linked & rows.outcome_status.eq("verified_liquidation_sale")
        labeled = rows.groupby(["year", "market", "size_band"], dropna=False).agg(
            n_anchors=("dt", "size"), valuation_ready=("signal_ready", "sum"), usable=("usable", "sum"),
            official_industry_date=("official_industry_date", "sum"), lagged_industry_anchor=("lagged_industry_anchor", "sum"),
            verified_action=("verified_action", "sum"), verified_liquidation=("verified_liquidation", "sum"))
        coverage.append(labeled.reset_index().assign(sample=name))

        stage = pd.Series(np.where(ready, "outcome", "signal"), index=rows.index)
        reason = rows.signal_status.where(~ready, rows.outcome_status)
        detail = rows.peer_eligibility_reason.where(reason.eq("ineligible_anchor"), rows.outcome_detail)
        dropped = rows.loc[~linked, ["year", "market"]].assign(
            stage=stage, reason=reason, detail=detail.fillna(""), model="")
        details = [dropped]
        for model in MODELS:
            miss = rows.signal_status.eq("incomplete_model_valuation") & rows[f"{model}_score_status"].ne("ready")
            details.append(rows.loc[miss, ["year", "market"]].assign(
                stage="model_detail", reason=rows[f"{model}_score_status"], model=model, detail=""))
        attrition.append(pd.concat(details).groupby(
            ["year", "market", "stage", "model", "reason", "detail"], dropna=False).size()
            .rename("n_observations").reset_index().assign(sample=name))

    quarterly = pd.concat(quarterly, ignore_index=True)
    aggregates = dict(n_issuer_quarters=("n_firms", "sum"), n_rank_ic_quarters=("rank_ic", "count"),
                      mean_rank_ic=("rank_ic", "mean"), n_spread_quarters=("top_minus_bottom", "count"),
                      n_top_quarters=("top_excess", "count"), mean_top_excess=("top_excess", "mean"),
                      n_bottom_quarters=("bottom_excess", "count"), mean_bottom_excess=("bottom_excess", "mean"),
                      mean_top_minus_bottom=("top_minus_bottom", "mean"))
    summary = quarterly.groupby(["sample", "model"], sort=False).agg(**aggregates).reset_index()
    yearly = quarterly.groupby(["sample", "model", "year"], sort=False).agg(**aggregates).reset_index()
    reconciliation = pd.DataFrame([
        {"sample": name, "valuation_ready_quarterly_observations": int(rows.signal_status.eq("ready").sum()),
         "pr88_common_candidate_reference": 6212 if name == "m1_m4_common" else np.nan}
        for name, rows in samples.items()
    ])
    reconciliation["difference_from_pr88_reference"] = (reconciliation.valuation_ready_quarterly_observations
                                                         - reconciliation.pr88_common_candidate_reference)
    return {
        "quarterly_metrics": quarterly, "overall_metrics": summary, "annual_metrics": yearly,
        "paired_comparisons": paired_comparisons(quarterly, anchors.index, **bootstrap),
        "sample_coverage": pd.concat(coverage, ignore_index=True),
        "sample_attrition": pd.concat(attrition, ignore_index=True),
        "step26_reconciliation": reconciliation,
    }


def write_figures(tables, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from .relative_valuation_figures import _save

    primary = tables["quarterly_metrics"].loc[lambda x: x["sample"].eq("native")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, column, label in zip(axes, ["rank_ic", "top_minus_bottom"], ["Spearman Rank IC", "Top − bottom excess return"]):
        for model, group in primary.groupby("model", sort=False):
            ax.plot(group.dt, group[column], label=model)
        ax.axhline(0, color="0.45", linewidth=0.8)
        ax.set_ylabel(label)
    axes[0].legend(ncols=len(SIGNALS), loc="best")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].set_xlabel("Signal quarter")
    _save(fig, destination, "quarterly_prediction")

    comparisons = tables["paired_comparisons"].loc[lambda x: x["sample"].eq("native")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (metric, part) in zip(axes, comparisons.groupby("metric", sort=False)):
        y = np.arange(len(part))
        ax.scatter(part.estimate, y, color="#174b68")
        ax.hlines(y, part.ci_low, part.ci_high, color="#174b68")
        ax.axvline(0, color="0.45", linewidth=0.8)
        ax.set_yticks(y, part.model + " − " + part.comparator)
        ax.set_xlabel("Rank IC difference" if metric == "rank_ic" else "Top − bottom return difference")
        if metric == "top_minus_bottom":
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    _save(fig, destination, "paired_model_differences_95ci")


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a new result directory: {output}")
    for root in (args.input, ROOT / "data"):
        if output.is_relative_to(root.resolve()):
            raise ValueError("Analysis output must be outside the input data tree")
    inventory = Inputs(args.lfs_objects)
    manifest_file = inventory.get("STEP26", args.manifest)
    paths = verified_inputs(args.input, json.loads(manifest_file.read_text(encoding="utf8")), inventory)
    exits_file = inventory.get("delisting", args.delisting)
    exits = load_outcomes(exits_file)
    settlement_year = exits.settlement_date.dt.year
    exit_in_development = (exits.delist_date.dt.year.between(FIRST_YEAR, LAST_YEAR)
                           | settlement_year.between(FIRST_YEAR, LAST_YEAR))
    exits = exits.loc[exits.market.isin(MARKETS) & exit_in_development]
    official_paths = None
    if args.step77_root:
        official_paths = {year: inventory.get("STEP77", args.step77_root / "development" / "daily" / f"{year}.parquet",
                                             f"development/daily/{year}.parquet") for year in paths}
    samples, calendars, anchors = load_signals(paths)
    labels = label_quarters(samples, paths, calendars, anchors, exits, official_paths)
    bootstrap = dict(block=args.block_quarters, reps=args.bootstrap_reps, seed=args.seed,
                     minimum=max(8, 2 * args.block_quarters))
    tables = report_tables(samples, labels, anchors, bootstrap)
    if inventory.verify_unchanged():
        raise ValueError("An input changed while the analysis was running")
    metadata = {
        "stage": STAGE, "development_years": [FIRST_YEAR, LAST_YEAR], "primary_pool": POOLS[0],
        "tail_fraction": 0.20, "bootstrap": bootstrap, "confidence_level": 0.95,
        "code_base_commit": subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            cwd=ROOT, text=True, capture_output=True, check=False,
        ).stdout.strip() or None,
        "code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("m1_m4_quarterly.py"))},
        "software": dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                         pyarrow=pa.__version__),
        "inputs": [{key: row[key] for key in ("source", "path", "sha256", "rows", "used")} for row in inventory.rows],
        "method_notes": [
            "Price returns and price-index benchmark, with equal quarter weighting and equal stock weights in each tail.",
            "Fixed tails use the outer 20% of each cross-section. Ties crossing cutoffs are omitted.",
            "Pointwise paired circular-block intervals. Holm adjusts each metric and sample over its planned contrasts.",
            "The common-pool peer-count check compares M2–M4 where their actual counts match. M1 uses the full pool.",
            "Dated industry snapshots carry exploratory PIT status when official publication dates are unverified.",
            "Unresolved settlement, transfer, corporate-action and trading gaps may introduce survivorship bias.",
            "No dividend or assumed settlement proceeds enter realized stock returns.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m1-m4-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        (stage / "tables").mkdir(parents=True)
        for name, table in tables.items():
            table.to_csv(stage / "tables" / f"{name}.csv", index=False)
        write_figures(tables, stage / "figures")
        (stage / "run_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
        stage.rename(output)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "processed" / STEP26)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs" / STEP26 / "run_manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / STAGE)
    parser.add_argument("--delisting", type=Path, default=OUTCOMES, help="Existing dated delisting outcomes CSV")
    parser.add_argument("--step77-root", type=Path, help="Optional STEP 77 root with development/daily official bases")
    parser.add_argument("--lfs-objects", type=Path, action="append", default=[ROOT / ".git" / "lfs" / "objects"],
                        help="Local LFS objects directory. May be repeated.")
    parser.add_argument("--block-quarters", type=int, default=4)
    parser.add_argument("--bootstrap-reps", type=int, default=4999)
    parser.add_argument("--seed", type=int, default=88)
    args = parser.parse_args()
    if not 2 <= args.block_quarters <= 19 or args.bootstrap_reps < 999 or args.seed < 0:
        parser.error("Use 2–19 quarters per block, at least 999 bootstrap draws and a nonnegative seed.")
    run(args)


if __name__ == "__main__":
    main()
