"""Evaluate the frozen KRX-only A/B/C scores over 20, 60 and 120 sessions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .pbr_scenario_sample_coverage import data_path, krx_fill
from .pre_augmentation_abc_baseline import ABC, software_versions
from .valuation_core import inputs as data, models

HORIZONS = {20: (2, 12), 60: (4, 12), 120: (8, 24)}
MATCHED = ("B", "B_matched", "C")
LABEL = "market_adjusted_return"
START = pd.Timestamp(data.YEARS.start, 1, 1)
SCORE_STATUSES = (
    "signal_not_eligible", "financial_pit_unverified", "no_krx_pbr", "no_dated_industry",
    "b_peers_under_5", "quarterly_history_under_12", "no_defined_synchrony",
    "c_positive_peers_under_5", "score_unverified",
)
HISTORY_EXTRA = ("rcept_no", "recovery_only", "is_comparative", "invalid_from", "phase2_gap_fill",
                 "revenue_recovery_only", "revenue_invalid_from", "history_source", "operating_income_method",
                 "revenue_method", "prior_rcept_no")
LABEL_STATUSES = ("split_boundary", "end_beyond_data", "entry_unverified", "official_halt",
                  "confirmed_delisting", "path_unverified")


def history_columns(path):
    """Version columns plus the optional STEP 38 recovery and invalidation fields present in the file."""
    names = set(pq.read_schema(path).names)
    return [*data.VERSION_COLUMNS, *(column for column in HISTORY_EXTRA if column in names)]


def completed_month_ends(calendar, observed_through):
    """Use the market's last session only after that calendar month has ended."""
    dates = calendar.loc[calendar.dt.ge(START) & calendar.dt.lt(data.SPLIT_END["final_oos"]), "dt"]
    days = dates.groupby(dates.dt.to_period("M")).max()
    months = pd.period_range(START, min(observed_through, data.SPLIT_END["final_oos"]), freq="M")
    months = months[(months.to_timestamp(how="end").normalize() <= observed_through)
                    & (months < data.SPLIT_END["final_oos"].to_period("M"))]
    days = days.reindex(months)
    if days.isna().any():
        raise ValueError("A completed evaluation month is missing from the market calendar")
    result = days.reset_index(drop=True).to_frame("dt")
    return result.assign(split=data.split(result.dt))


def krx_panel(panel, krx_dir):
    _, _, pbr = krx_fill(panel, krx_dir, years=sorted(panel.dt.dt.year.unique()), return_pbr=True)
    return panel.assign(pbr_verified=pbr, bps_verified_krw=panel.close.div(pbr),
                        a_eligible=panel.eligible_key & panel.finance_pit & pbr.notna())


def score_krx_panel(panel, history, *, include_matched, peer_diagnostics=False, output_panel=None):
    scores, peers = models.values(panel, history, include_matched=include_matched,
                                  peer_diagnostics=peer_diagnostics)
    score_fields = ["B_matched", "B_peer_count", "sync_defined_peers", "sync_positive_peers", "history_ready"]
    if peer_diagnostics:
        score_fields.extend(["C_peer_count", "B_pbr", "C_pbr"])
    pbr = panel.pbr_verified
    if output_panel is not None:
        panel = output_panel
    rows = panel.merge(scores[[*data.SIGNAL_KEY, *ABC, *score_fields]], on=data.SIGNAL_KEY, how="left",
                       validate="one_to_one")
    rows["score_status"] = np.select([
        ~panel.eligible_key.to_numpy(bool), ~panel.finance_pit.to_numpy(bool), pbr.isna(),
        ~panel.sector_dated.to_numpy(bool), rows.B_peer_count.lt(models.RULES["min_peers"]),
        rows.history_ready.eq(False).fillna(False).to_numpy(bool), rows.sync_defined_peers.eq(0),
        rows.sync_positive_peers.lt(models.RULES["min_peers"]),
        rows[list(ABC)].isna().any(axis=1),
    ], SCORE_STATUSES, default="score_ready")
    return rows, peers


def krx_scores(panel, history, krx_dir, *, include_matched):
    krx = krx_panel(panel, krx_dir)
    rows, _ = score_krx_panel(krx, history, include_matched=include_matched, output_panel=panel)
    return rows


def annotate_delistings(labels, sources):
    """Use only dated KRX exit evidence for the matching security and listing date."""
    identity = ["market", "code", "isin", "listing_date"]
    events = data._dates(pd.concat([
        pd.read_parquet(path, columns=["market", "stock_code", "isin", "listing_date", "delisting_date"])
        .rename(columns={"stock_code": "code"}) for path in sources
    ], ignore_index=True))
    events["delisting_date"] = pd.to_datetime(events.delisting_date)
    keys = events.dropna().drop_duplicates()
    unique = keys.loc[~keys.duplicated(identity, keep=False)]
    labels = labels.merge(unique, on=identity, how="left", validate="many_to_one")
    at_entry = labels.label_status.eq("entry_unverified") & labels.delisting_date.le(labels.entry_date)
    during_path = labels.label_status.eq("path_unverified") & labels.delisting_date.le(labels.label_end)
    confirmed = labels.delisting_date.gt(labels.dt) & (at_entry | during_path)
    labels.loc[confirmed, "label_status"] = "confirmed_delisting"
    return labels.drop(columns="delisting_date")


def sample_coverage(rows, months, sample, names):
    flag = "matched_label" if sample == "matched_count" else "common_label"
    at_signal = rows[list(names)].notna().all(axis=1)
    coverage = rows.assign(source_rows=1, common_score_issuer_months=at_signal,
                           entry_verified_issuer_months=at_signal & rows.entry_status.eq("verified"),
                           entry_unverified_issuer_months=at_signal & rows.entry_status.eq("entry_unverified"),
                           entry_not_yet_observed_issuer_months=at_signal & rows.entry_status.eq("entry_not_yet_observed"),
                           common_issuer_months=rows[flag],
                           evaluated_issuer_months=rows[sample + "_evaluated"])
    counts = coverage.groupby("dt")[[
        "source_rows", "common_score_issuer_months", "entry_verified_issuer_months",
        "entry_unverified_issuer_months", "entry_not_yet_observed_issuer_months",
        "common_issuer_months", "evaluated_issuer_months",
    ]].sum()
    result = months.join(counts, on="dt")
    result[counts.columns] = result[counts.columns].fillna(0).astype(int)
    return result.assign(sample=sample, meets_minimum=result.common_issuer_months.ge(
        models.RULES["minimum_monthly_issuers"]))


def exclusion_counts(rows, months, horizon):
    """Attribute one first blocker per source row and horizon."""
    reason = rows.score_status.where(rows.score_status.ne("score_ready"), rows.label_status)
    result = pd.crosstab(rows.dt, reason).reindex(index=months.dt,
                                                 columns=[*SCORE_STATUSES, *LABEL_STATUSES, "observed"])
    result = result.fillna(0).astype(int).reset_index()
    return result.melt(id_vars="dt", var_name="status", value_name="source_rows").merge(
        months, on="dt", validate="many_to_one").assign(horizon=horizon)


def inference(monthly, months, horizon, *, include_matched, periods=data.SPLITS):
    block, minimum = HORIZONS[horizon]
    kwargs = dict(block_months=block, minimum_months=minimum, periods=periods)
    # Retain the S2 draw sequence for C−B and the independent sequence for C−A.
    cb = models.inference(monthly, months, samples=("common",), model_names=ABC,
                          contrasts=(("B", "A"), ("C", "B")), **kwargs)
    ca = models.inference(monthly, months, samples=("common",), model_names=ABC,
                          contrasts=(("C", "A"),), **kwargs)
    pieces = [cb.loc[cb.comparison.eq("C-B")], ca]
    if include_matched:
        pieces.append(models.inference(monthly, months, samples=("matched_count",), model_names=MATCHED,
                                      metrics=("rank_ic",), contrasts=(("C", "B"), ("C", "B_matched")), **kwargs))
    return pd.concat(pieces, ignore_index=True).rename(columns={"months": "paired_months"}).assign(
        minimum_paired_months=minimum)


def evaluate(rows, labels, months, *, include_matched, periods=data.SPLITS):
    monthly, metrics, samples, exclusions = [], [], [], []
    for horizon in HORIZONS:
        matched = horizon == 60 and include_matched
        designs = {"common": ABC}
        if matched:
            designs["matched_count"] = MATCHED
        subset = labels.loc[labels.horizon.eq(horizon), [*data.SIGNAL_KEY, "entry_status", "label_status", LABEL]]
        cohort = rows.merge(subset, on=data.SIGNAL_KEY, how="left", validate="one_to_one")
        month, _ = models.evaluate(cohort, sample_models=designs, label=LABEL, rank_only=("matched_count",))
        month = month[["sample", "split", "dt", "model", "issuer_months", *models.METRICS]]
        month = month.astype({metric: float for metric in models.METRICS})
        monthly.append(month.assign(horizon=horizon))
        paired = inference(month, months, horizon, include_matched=matched, periods=periods)
        paired = paired.loc[paired.split.isin(periods), ["sample", "split", "comparison", "metric", "estimate", "ci_low", "ci_high",
                         "paired_months", "block_months", "minimum_paired_months"]]
        paired = paired.assign(role=np.where(
            (horizon == 60) & paired["sample"].eq("common") & paired.comparison.eq("C-B")
            & paired.metric.eq("rank_ic"), "primary", "supporting"))
        keys = ["sample", "split", "comparison", "metric"]
        index = pd.MultiIndex.from_tuples([
            (sample, split, model, metric) for sample, names in designs.items()
            for split in periods for model in names
            for metric in (models.METRICS if sample == "common" else ("rank_ic",))
        ], names=keys)
        long = month.rename(columns={"model": "comparison"}).melt(
            id_vars=keys[:-1], value_vars=models.METRICS, var_name="metric", value_name="value")
        levels = long.groupby(keys).value.agg(estimate="mean", metric_months="count").reindex(index).reset_index()
        levels["metric_months"] = levels.metric_months.fillna(0).astype(int)
        point_and_paired = pd.concat([levels, paired], ignore_index=True)
        metrics.append(point_and_paired.astype({"estimate": float, "ci_low": float, "ci_high": float})
                       .assign(horizon=horizon))
        for sample, names in designs.items():
            samples.append(sample_coverage(cohort, months, sample, names).assign(horizon=horizon))
        exclusions.append(exclusion_counts(cohort, months, horizon))

    month_sample = pd.concat(samples, ignore_index=True)
    group_keys = ["horizon", "sample", "split"]
    period_sample = month_sample.groupby(group_keys).agg(
        completed_months=("dt", "size"), source_rows=("source_rows", "sum"),
        common_score_issuer_months=("common_score_issuer_months", "sum"),
        entry_verified_issuer_months=("entry_verified_issuer_months", "sum"),
        entry_unverified_issuer_months=("entry_unverified_issuer_months", "sum"),
        entry_not_yet_observed_issuer_months=("entry_not_yet_observed_issuer_months", "sum"),
        common_issuer_months=("common_issuer_months", "sum"),
        common_months=("common_issuer_months", lambda n: n.gt(0).sum()),
        evaluated_issuer_months=("evaluated_issuer_months", "sum"),
        evaluated_months=("meets_minimum", "sum"),
    )
    index = pd.MultiIndex.from_tuples([
        (h, sample, split) for h in HORIZONS
        for sample in (("common", "matched_count") if h == 60 and include_matched else ("common",))
        for split in periods
    ], names=group_keys)
    period_sample = period_sample.reindex(index, fill_value=0).reset_index()
    comparison = pd.concat(metrics, ignore_index=True).merge(period_sample, on=group_keys, validate="many_to_one")
    for field in ("metric_months", "paired_months", "block_months", "minimum_paired_months"):
        comparison[field] = comparison[field].astype("Int64")
    return dict(monthly=pd.concat(monthly, ignore_index=True), comparison=comparison,
                monthly_sample=month_sample, period_sample=period_sample,
                exclusions=pd.concat(exclusions, ignore_index=True))


def figure(comparison, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 8), layout="constrained")
    FigureCanvasAgg(fig)
    rows = comparison.loc[comparison["sample"].eq("common") & comparison.comparison.isin(["C-B", "C-A"])]
    ticks = [(split, h) for split in data.SPLITS for h in HORIZONS]
    titles = {"rank_ic": "Rank IC", "top_20": "Top 20% market-adjusted return",
              "spread": "Top minus bottom 20% market-adjusted return"}
    for metric, ax in zip(models.METRICS, fig.subplots(3, 1, sharex=True)):
        ax.axhline(0, color="0.55", linewidth=0.8)
        metric_rows = rows.loc[rows.metric.eq(metric)].set_index(["split", "horizon", "comparison"])
        for comparator, offset, color in (("C-B", -0.13, "#246195"), ("C-A", 0.13, "#a64d35")):
            x = np.arange(len(ticks)) + offset
            points = metric_rows.xs(comparator, level="comparison").reindex(ticks)
            scale = 1 if metric == "rank_ic" else 100
            ax.scatter(x, points.estimate * scale, color=color, label=comparator, zorder=3)
            ci = points.ci_low.notna() & points.ci_high.notna()
            ax.vlines(x[ci], points.ci_low[ci] * scale, points.ci_high[ci] * scale, color=color)
        ax.set_ylabel("IC difference" if metric == "rank_ic" else "Percentage points")
        ax.set_title(titles[metric], loc="left")
    fig.axes[0].legend(loc="upper left")
    fig.axes[-1].set_xticks(range(len(ticks)), [
        f"{short}\n{h} sessions" for short in ("Dev.", "Internal", "Final") for h in HORIZONS
    ])
    fig.savefig(path, dpi=180)


def run(config_path, output, *, include_matched=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cutoff = pd.Timestamp(config["observed_through"])
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize() or cutoff < START:
        raise ValueError("observed_through must be a calendar date on or after 2014-01-01")
    if not config["input_version"] or not config["history"] or not config["daily"]:
        raise ValueError("An input version and nonempty history and daily file lists are required")
    base = config_path.parent

    years = [year for year in data.YEARS if year <= cutoff.year]
    paths = {(year, name): data_path(base / config["step26"], year, name) for year in years
             for name in ("valuation_pit_panel", "market_features")}
    calendar = data.market_calendar(paths, years=years)
    months = completed_month_ends(calendar, cutoff)
    panel = data.load_panel(paths, years=years)
    panel = panel.loc[panel.dt.isin(months.dt)].reset_index(drop=True)
    history = data._dates(pd.concat([
        pd.read_parquet(base / path, columns=history_columns(base / path)) for path in config["history"]
    ], ignore_index=True).drop_duplicates())
    for frame in (panel, calendar):
        frame["dt"] = frame.dt.astype("datetime64[ns]")
    if panel.empty:
        # Keep the score schema when a completed calendar month has no panel rows.
        rows = panel.assign(**{field: np.nan for field in (*ABC, "B_matched")}, score_status="")
    else:
        rows = krx_scores(panel, history, base / config["krx_dir"], include_matched=include_matched)
    labels = data.forward_labels(rows.dropna(subset=["B", "C"]), calendar,
                                 [base / path for path in config["daily"]], horizons=HORIZONS,
                                 start=START, observed_through=cutoff, purge_splits=True, diagnose_halts=True)
    if config.get("delisted_price_supplement") and not labels.empty:
        labels = annotate_delistings(labels, [base / path for path in config["delisted_price_supplement"]])
    tables = evaluate(rows, labels, months, include_matched=include_matched)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (output / "tables").mkdir(parents=True)
    (output / "figures").mkdir()
    for name, table in tables.items():
        table.to_csv(output / "tables" / f"{name}.csv", index=False)
    figure(tables["comparison"], output / "figures/01_horizon_comparison.png")
    manifest = dict(commit=commit, software=software_versions(), input_config=config,
                    pbr_source="KRX", split_end_exclusive={k: str(v.date()) for k, v in data.SPLIT_END.items()},
                    rules={k: v for k, v in models.RULES.items() if "training" not in k
                           and k not in {"bootstrap_block_months", "bootstrap_minimum_months"}},
                    horizons={h: dict(block_months=b, minimum_paired_months=m) for h, (b, m) in HORIZONS.items()},
                    primary={"horizon": 60, "comparison": "C-B", "metric": "rank_ic"}, include_matched=include_matched)
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-matched", action="store_true", help="Evaluate the 60-session B_matched comparison")
    args = parser.parse_args()
    run(args.config, args.output, include_matched=args.include_matched)


if __name__ == "__main__":
    main()
