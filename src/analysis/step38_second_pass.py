"""Compare additional operating-income evidence against the frozen STEP 38 valuation."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis import earnings_synchrony_recovery as first
from src.analysis.step38_financial_features import apply_additions


LOCAL = Path("private/step38_second_pass")
FROZEN = Path("private/38_earnings_synchrony_recovery/verified_analysis")
REPORT = Path("outputs/38_earnings_synchrony_recovery")
HISTORICAL = Path("private/step38_historical/historical_versions.parquet")


def prepare(root, frozen, historical, local):
    original, sample, panel, _ = first.fixed_sample(root, root / first.BASELINE)
    fixed, expanded, quarters, spells, *_ = first.step36_inputs(root, sample, panel)
    links = pd.read_parquet(frozen / "issuer_link_evidence.parquet", columns=[*first.KEYS, "corp_code"])
    expanded = expanded.merge(links, on=first.KEYS, how="left", validate="one_to_one", suffixes=("", "_linked"))
    expanded["corp_code"] = expanded.corp_code.fillna(expanded.pop("corp_code_linked"))
    features = pd.read_parquet(frozen / "financial_feature_evidence.parquet")
    expanded, _ = apply_additions(expanded, dict(tuple(features.groupby("feature"))))
    history = pd.read_parquet(frozen / "pre_collection_history.parquet")
    history = first.inputs.add_scoped_versions(history, pd.read_parquet(historical), "historical_dart")
    history = first.inputs.add_scoped_versions(history, quarters, "STEP36_delisted")
    if not expanded.iloc[:len(fixed)][first.KEYS].equals(original[first.KEYS]):
        raise ValueError("Frozen STEP 38 fixed keys differ")
    local.mkdir(parents=True, exist_ok=True)
    expanded.to_parquet(local / "phase1_universe.parquet", index=False)
    history.to_parquet(local / "phase1_history.parquet", index=False)
    spells[first.KEYS + ["isin", "listing_date"]].to_parquet(local / "phase1_spells.parquet", index=False)


def evaluate(local, frozen, stages, workers, report):
    settings = json.loads(first.CONFIG.read_text(encoding="utf8"))
    universe = pd.read_parquet(local / "phase1_universe.parquet")
    fixed = universe.iloc[:first.FIXED_ROWS].copy()
    spells = pd.read_parquet(local / "phase1_spells.parquet")
    history = pd.read_parquet(local / "phase1_history.parquet")
    baseline = pd.read_parquet(frozen / "company_month_diagnostics.parquet")
    baseline = fixed[first.KEYS].merge(baseline, on=first.KEYS, validate="one_to_one")
    anchors = baseline[["dt", "corp_code", "operating_history_end"]].dropna().drop_duplicates()
    settings = {**settings, "window_quarters": 16}
    fixed_stages = [("phase1", baseline)]
    sources = []
    expanded = None
    inputs = []
    for index, path in enumerate(stages, start=1):
        rows = pd.read_parquet(path).assign(phase2_gap_fill=True, revenue_q=float("nan"))
        if "interval_evidence" in rows:
            derived = rows.interval_evidence.notna()
            rows.loc[derived, "is_comparative"] = rows.loc[derived, "interval_evidence"].map(
                lambda evidence: json.loads(evidence)["filing_lag"] > 0)
        inputs.append((f"phase2_{index:02}_{path.stem}", rows))
    patches, conflicts = first.resolve_supplement_conflicts(inputs)
    for name, patch in patches:
        patch = patch.loc[patch.operating_income_q.notna()]
        updated = first.inputs.add_scoped_versions(history, patch, name)
        new = updated.iloc[len(history):]
        source_counts = first.added_history(history, updated, name)
        for row in source_counts:
            row["period_span"] = "all"
        sources.extend(source_counts)
        for span, dates in (("before_2014", new.period_end.dt.year.lt(2014)),
                            ("2014_onward", new.period_end.dt.year.ge(2014))):
            partition = first.added_history(history, pd.concat([history, new.loc[dates]], ignore_index=True), name)
            sources.extend(dict(row, period_span=span) for row in partition if row["source"] == "all")
        if not new.empty:
            arrivals = anchors.merge(new[["corp_code", "period_end", "available_on"]].drop_duplicates(), on="corp_code")
            end = arrivals.operating_history_end
            period = arrivals.period_end
            quarter_age = (end.dt.year - period.dt.year) * 4 + end.dt.quarter - period.dt.quarter
            impacted = arrivals.loc[quarter_age.between(0, 15) & arrivals.available_on.le(arrivals.dt), "dt"].unique()
            dates = fixed.dt.isin(impacted)
            if dates.any():
                fresh = first.monthly(fixed.loc[dates], updated, settings, True, workers)
                prev = fixed_stages[-1][1]
                previous = prev.loc[~prev.dt.isin(impacted), fresh.columns]
                result = pd.concat([previous, fresh], ignore_index=True)
            else:
                result = fixed_stages[-1][1]
        else:
            result = fixed_stages[-1][1]
        print(name, len(new), result[list(first.SIGNALS.values())].count().to_dict(), flush=True)
        old = fixed_stages[-1][1]
        ready = old[first.KEYS + ["operating_yoy_observations"]].merge(
            result[first.KEYS + ["operating_yoy_observations"]], on=first.KEYS, validate="one_to_one",
            suffixes=("_before", "_after"))
        source_counts[0]["new_complete_fixed_rows"] = int((ready.operating_yoy_observations_before.lt(12)
                                                           & ready.operating_yoy_observations_after.eq(12)).sum())
        fixed_stages.append((name, result))
        history = updated
    if len(history) and stages:
        after = first.monthly(universe, history, settings, True, workers)
        expanded = first.expanded_coverage(after, after, fixed, spells, first.EXIT_TARGETS)
        expanded = expanded.loc[~expanded.stage.str.contains("before")].copy()
        expanded["stage"] = "phase2_" + expanded.stage
    final = fixed_stages[-1][1]
    for model in ("synchrony", "combined"):
        active = final[first.SIGNALS[model]].notna()
        if not final.loc[active, "operating_valid_quarters"].eq(16).all():
            raise ValueError("Missing a quarter in a calculated signal")
        if not final.loc[active, "operating_yoy_observations"].eq(12).all():
            raise ValueError("Under 12 common YoY observations")
    frozen_features = [first.SIGNALS[model] for model in ("industry", "financial")]
    pd.testing.assert_frame_equal(baseline.set_index(first.KEYS)[frozen_features].sort_index(),
                                  final.set_index(first.KEYS)[frozen_features].sort_index(), check_exact=True)
    report.mkdir(parents=True, exist_ok=True)
    layout = first.coverage(fixed_stages)
    if expanded is not None:
        previous = pd.read_csv(REPORT / "tables/expanded_coverage.csv", dtype={"year": str})
        previous = previous.loc[~previous.stage.str.contains("before")].copy()
        previous["stage"] = "phase1_" + previous.stage
        layout = pd.concat([layout, previous, expanded], ignore_index=True)
    layout.to_csv(report / "second_pass_coverage.csv", index=False)
    pd.DataFrame(sources).to_csv(report / "second_pass_recovered_quarters.csv", index=False)
    result = first.changes(baseline[list(first.KEYS) + list(first.SIGNALS.values())],
                           final[list(first.KEYS) + list(first.SIGNALS.values())])
    result.to_csv(local / "signal_changes.csv", index=False)
    final.to_parquet(local / "company_month_diagnostics.parquet", index=False)
    code = [Path(__file__), Path(first.__file__), Path(first.comparability_synchrony.__file__), Path(first.peers.__file__)]
    manifest = dict(commit=first.git_head(), settings=settings, supplemental_receipt_conflicts=conflicts,
                    code_sha256={path.relative_to(Path.cwd()).as_posix(): first.inputs.sha256(path) for path in code},
                    inputs_sha256={p.as_posix(): first.inputs.sha256(p) for p in [
                        local / "phase1_universe.parquet", local / "phase1_history.parquet",
                        frozen / "company_month_diagnostics.parquet", *stages]})
    (local / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("private/step38_inputs"))
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--historical", type=Path, default=HISTORICAL)
    parser.add_argument("--local", type=Path, default=LOCAL)
    parser.add_argument("--report-dir", type=Path, default=REPORT / "tables")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evidence", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.inputs, args.frozen, args.historical, args.local)
    else:
        if not args.evidence:
            parser.error("at least one --evidence is required")
        evaluate(args.local, args.frozen, args.evidence, args.workers, args.report_dir)


if __name__ == "__main__":
    main()
