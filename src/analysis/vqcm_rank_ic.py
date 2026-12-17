"""Evaluate the M1–M4 signals against the recorded STEP 34 forward outcomes."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.relative_rim_validation.report import MIN_FIRMS, _nw_t
from src.preprocessing.vqcm_panel import KEY, Inputs, sha256


SPLITS = {"development": ("2014-01-01", "2022-01-01"),
          "internal_validation": ("2022-01-01", "2024-01-01")}
HORIZON_LAGS = {20: 0, 60: 2, 120: 5}
METHODS = {"M1": "ind", "M2": "fin", "M3": "sync", "M4": "comb"}
BASES = ("krx", "pit")
SIGNALS = {f"{method}_{basis}": f"v_peer_{suffix}_{basis}"
           for method, suffix in METHODS.items() for basis in BASES}
SCENARIOS = ("actual", "recovery_0pct", "recovery_25pct", "recovery_50pct")
GROUPS = ["split", "horizon", "outcome", "sample", "method", "basis"]


def required_columns(horizons=HORIZON_LAGS):
    columns = [*KEY, *SIGNALS.values()]
    for horizon in horizons:
        label = f"label_h{horizon}"
        columns.extend([f"{label}_split", f"{label}_entry_date", f"{label}_label_end",
                        f"{label}_market_adjusted_return"])
        columns.extend(f"{label}_market_adjusted_return_assumed_{rate}pct" for rate in (0, 25, 50))
    return columns


def corr(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return float(x.corr(y))


def horizon_sample(panel, split, horizon):
    start, stop = (pd.Timestamp(day) for day in SPLITS[split])
    label = f"label_h{horizon}"
    entry, end = panel[f"{label}_entry_date"], panel[f"{label}_label_end"]
    eligible = (
        panel[f"{label}_split"].eq(split) & panel.dt.ge(start) & panel.dt.lt(stop)
        & entry.gt(panel.dt) & entry.lt(stop) & end.ge(entry) & end.lt(stop)
    )
    actual = f"{label}_market_adjusted_return"
    selected = panel.loc[eligible, ["dt", *SIGNALS.values(), actual]].rename(columns={actual: "actual"})
    for rate in (0, 25, 50):
        fallback = panel.loc[eligible, f"{actual}_assumed_{rate}pct"]
        selected[f"recovery_{rate}pct"] = selected.actual.where(np.isfinite(selected.actual), fallback)
    return selected


def monthly_metrics(panel, *, horizons=HORIZON_LAGS, outcomes=SCENARIOS, rank_only=False):
    rows = []
    for split in SPLITS:
        for horizon in horizons:
            selected = horizon_sample(panel, split, horizon)
            for dt, month in selected.groupby("dt", sort=True):
                for method in METHODS:
                    fields = [SIGNALS[f"{method}_{basis}"] for basis in BASES]
                    common = np.isfinite(month[fields]).all(axis=1)
                    for sample, eligible in (("native", month), ("basis_common", month.loc[common])):
                        for basis, field in zip(BASES, fields, strict=True):
                            available = eligible.loc[np.isfinite(eligible[field])]
                            for outcome in outcomes:
                                pairs = available.loc[np.isfinite(available[outcome])]
                                x, y = pairs[field], pairs[outcome]
                                n = len(pairs)
                                rank_ic = pearson = spread = np.nan
                                if n >= MIN_FIRMS:
                                    rank_ic = corr(x.rank(), y.rank())
                                    if not rank_only:
                                        pearson = corr(x, y)
                                        k = n // 5
                                        ordered = pairs.sort_values(field, kind="stable")[outcome]
                                        spread = float(ordered.iloc[-k:].mean() - ordered.iloc[:k].mean())
                                rows.append(dict(zip(GROUPS, (split, horizon, outcome, sample, method, basis),
                                                     strict=True), dt=dt, firms=n, rank_ic=rank_ic,
                                                 pearson=pearson, top_minus_bottom_20=spread,
                                                 assumed_outcome_rows=int((~np.isfinite(pairs.actual)).sum())))
    return pd.DataFrame(rows)


def summarize(monthly):
    rows = []
    for keys, g in monthly.groupby(GROUPS, sort=True):
        ic = g.rank_ic.dropna()
        measured = g.loc[g.firms.ge(MIN_FIRMS)]
        rows.append(dict(zip(GROUPS, keys, strict=True), months=len(ic), eligible_months=len(measured),
                         firm_months=int(measured.firms.sum()), firms_per_month_mean=measured.firms.mean(),
                         assumed_outcome_rows=int(measured.assumed_outcome_rows.sum()),
                         mean_rank_ic=ic.mean(), newey_west_t=_nw_t(ic, lags=HORIZON_LAGS[keys[1]]),
                         share_positive_ic=(ic.gt(0).mean() if len(ic) else np.nan),
                         mean_pearson=g.pearson.mean(), top_minus_bottom_20=g.top_minus_bottom_20.mean()))
    return pd.DataFrame(rows)


def signal_correlations(panel):
    rows = []
    for split, (start, stop) in SPLITS.items():
        selected = panel.loc[panel.dt.ge(start) & panel.dt.lt(stop)]
        common = selected.loc[np.isfinite(selected[list(SIGNALS.values())]).all(axis=1)]
        values = {}
        for _, month in common.groupby("dt", sort=True):
            if len(month) < MIN_FIRMS:
                continue
            rank = month[list(SIGNALS.values())].rank()
            k = len(month) // 5
            top = {signal: set(month.sort_values(field, kind="stable").tail(k).index)
                   for signal, field in SIGNALS.items()}
            for a, b in combinations(SIGNALS, 2):
                rs = corr(rank[SIGNALS[a]], rank[SIGNALS[b]])
                jac = len(top[a] & top[b]) / len(top[a] | top[b])
                values.setdefault((a, b), []).append((rs, jac, len(month)))
        for (a, b), observed in values.items():
            z = pd.DataFrame(observed, columns=["spearman", "jaccard", "firms"])
            rows.append(dict(split=split, signal_a=a, signal_b=b, months=int(z.spearman.count()),
                             common_rows=int(z.firms.sum()), monthly_spearman_mean=z.spearman.mean(),
                             top20_jaccard_mean=z.jaccard.mean()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = Inputs(Path.cwd())
    panel_path = inputs.find(args.panel.as_posix())
    if panel_path is None:
        raise FileNotFoundError(args.panel)
    panel = pd.read_parquet(panel_path, columns=required_columns()).sort_values(KEY, ignore_index=True)
    if panel.duplicated(KEY).any():
        raise ValueError("The STEP 39 security-month key is not unique")
    monthly = monthly_metrics(panel)
    summary = summarize(monthly)
    signals = signal_correlations(panel)
    args.output.mkdir(parents=True, exist_ok=False)
    outputs = {
        "rank_ic_monthly.csv": monthly,
        "rank_ic_summary.csv": summary,
        "signal_correlation.csv": signals,
    }
    for name, frame in outputs.items():
        frame.to_csv(args.output / name, index=False, lineterminator="\n")
    code = Path(__file__).resolve()
    prior = code.parent / "relative_rim_validation" / "report.py"
    manifest = {
        "stage": "39_vqcm_panel",
        "commit": inputs.head,
        "inputs": [record for _, record in inputs.records.values()],
        "code_sha256": {p.relative_to(Path.cwd()).as_posix(): sha256(p) for p in (code, prior)},
        "panel_rows": len(panel),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "settings": {
            "splits": SPLITS, "horizon_newey_west_lags": HORIZON_LAGS, "min_firms": MIN_FIRMS,
            "return": "STEP 34 market_adjusted_return", "label_status_filter": False,
            "scenarios": "retain actual returns and use stored distress recovery only when actual is missing",
            "basis_common": "both KRX and PIT signal values finite for the same method",
            "signal_common": "all eight M1–M4 KRX/PIT signals finite",
            "dates": "signal, entry and label end inside the same split; entry strictly follows signal",
            "top20_spread": "average realized label return of top fifth minus bottom fifth by signal within each month",
            "time_aggregation": "equal weight per calendar month with finite estimate",
        },
        "outputs": {name: sha256(args.output / name) for name in outputs},
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
