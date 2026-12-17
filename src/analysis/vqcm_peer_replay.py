"""Resolve the frozen Stage 38 inputs before the Stage 39 peer calculations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.analysis import step38_full_local_recovery as recovery
from src.analysis.comparability_synchrony import PROVENANCE_COLUMNS, VERSION_COLUMNS
from src.analysis.relative_rim_validation import peers
from src.analysis.step38_financial_features import apply_additions
from src.preprocessing.vqcm_panel import Inputs, sha256

KEY = ["dt", "market", "code"]
PRIVATE = Path("private")
AUDIT = PRIVATE / "step38_recovery_verified_final/run_audit.json"
COLLECTION = PRIVATE / "step38_recovery_r1"
FEATURES = PRIVATE / "step38_feature_scoped_verified"
FINAL_ROE = PRIVATE / "step38_2014_roe_exact_verified/roe_increment.parquet"
HISTORY = Path("data/processed/38_earnings_synchrony_recovery/step38_quarterly_pit_2009_2023.parquet")
PUBLISHED = Path("data/processed/38_earnings_synchrony_recovery/final_monthly_signals.parquet")
SIGNALS = [f"relval_{model}_undervaluation" for model in peers.MODELS]
_HISTORY = _SETTINGS = None


class InputsCaptured(Exception):
    pass


def capture(output, workers):
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))

    def freeze(sample, history, settings, *_args, version_policy):
        final_roe = pd.read_parquet(FINAL_ROE)
        sample, _ = apply_additions(sample, {"roe": final_roe})
        public = pd.read_parquet(HISTORY)
        early = history.period_end.dt.year.lt(2009)
        late = history.period_end.dt.year.ge(2024)
        history = pd.concat([history.loc[early], public, history.loc[late]], ignore_index=True)
        sample.to_parquet(output / "fixed_sample.parquet", index=False)
        history.to_parquet(output / "history.parquet", index=False)
        (output / "settings.json").write_text(json.dumps({**settings, "version_policy": version_policy}),
                                               encoding="utf-8")
        raise InputsCaptured

    with patch.object(recovery.bulk.first, "monthly", side_effect=freeze):
        try:
            recovery.completed_evaluation(
                output, workers, COLLECTION / "full", extra_dirs=audit["extra_sources"],
                feature_dir=FEATURES, version_policy=audit["version_policy"], collection_dir=COLLECTION)
        except InputsCaptured:
            return
    raise RuntimeError("STEP 38 stopped before the monthly peer calculation")


def capture_cached(output, *, recover_late=False):
    phase = PRIVATE / "step38_second_pass"
    inputs = Inputs(Path.cwd())

    def read(path):
        local = inputs.find(path.as_posix())
        if local is None:
            raise FileNotFoundError(path)
        return pd.read_parquet(local)

    settings_path = inputs.find((phase / "run_manifest.json").as_posix())
    settings = json.loads(settings_path.read_text(encoding="utf-8"))["settings"]
    sample = read(phase / "phase1_universe.parquet").iloc[:301764].copy()
    previous = recovery.bulk.EARLY_RUN / "m4"
    for folder, names in (
        (previous, ("debt", "revenue", "roe")),
        (recovery.SCOPE_RUN, ("bulk_revenue_yoy",)),
        (recovery.OUTPUT, ("revenue",)),
        (AUDIT.parent, ("revenue", "roe")),
        (FEATURES, ("roe", "debt", "revenue")),
    ):
        for name in names:
            path = folder / f"{name}_evidence.parquet"
            if path.exists():
                field = {"debt": "debt_to_equity", "revenue": "revenue_yoy",
                         "bulk_revenue_yoy": "revenue_yoy", "roe": "roe"}[name]
                sample, _ = apply_additions(sample, {field: read(path)})
    sample, _ = apply_additions(sample, {"roe": read(FINAL_ROE)})
    published_history = read(HISTORY)
    phase_history = read(phase / "phase1_history.parquet")
    retained = phase_history.period_end.dt.year.lt(2009) | phase_history.period_end.dt.year.ge(2024)
    edge_history = phase_history.loc[retained].copy()
    if recover_late:
        sources = [(name, read(recovery.SCOPE_RUN / f"{name}.parquet"))
                   for name in ("pl_quarter_versions", "pl_interval_versions")]
        sources = [(name, data.loc[data.period_end.dt.year.ge(2024)].assign(phase2_gap_fill=True))
                   for name, data in sources]
        patches, _ = recovery.bulk.first.resolve_supplement_conflicts(sources)
        for name, evidence in patches:
            edge_history = recovery.bulk.first.inputs.add_scoped_versions(edge_history, evidence, name)
    history = pd.concat([edge_history, published_history], ignore_index=True)
    sample.to_parquet(output / "fixed_sample.parquet", index=False)
    history.to_parquet(output / "history.parquet", index=False)
    (output / "settings.json").write_text(json.dumps({**settings, "version_policy": "latest_printed"}),
                                           encoding="utf-8")
    paths = [output / name for name in ("fixed_sample.parquet", "history.parquet", "settings.json")]
    manifest = dict(stage="39_vqcm_panel", step="S38 cached input replay", git_commit=inputs.head,
                    recover_late=recover_late, settings=settings,
                    inputs=[record for _, record in inputs.records.values()],
                    outputs={p.name: sha256(p) for p in paths})
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def initialize(history_path, settings):
    global _HISTORY, _SETTINGS
    _SETTINGS = settings
    source = pd.read_parquet(history_path)
    extra = ["rcept_no", "recovery_only", "invalid_from", "is_comparative", "phase2_gap_fill",
             *PROVENANCE_COLUMNS]
    _HISTORY = source[[*VERSION_COLUMNS, *(col for col in extra if col in source)]]


def check_month(payload):
    sample, saved = payload
    args = dict(window_quarters=16, scoped_history=True, history_diagnostics=True,
                version_policy=_SETTINGS["version_policy"], collect_peers=False)
    vector, _ = peers.value_month(sample, _HISTORY, _SETTINGS, keep_peers=False, **args)
    recorded, _ = peers.value_month(sample, _HISTORY, _SETTINGS, keep_peers=True, **args)
    same = vector.eq(recorded) | (vector.isna() & recorded.isna())
    replay = vector[KEY + SIGNALS].merge(saved, on=KEY, validate="one_to_one", suffixes=("", "_saved"))
    if len(replay) != len(vector) or len(replay) != len(saved):
        raise ValueError("STEP 38 published and replayed monthly keys differ")
    rows = []
    for field in SIGNALS:
        old = replay[f"{field}_saved"]
        new = replay[field]
        rows.append(dict(dt=sample.dt.iat[0], variable=field, rows=len(sample), published=old.count(),
                         replayed=new.count(), vector_peer_mismatches=int((~same[field]).sum()),
                         published_mismatches=int((~(old.eq(new) | (old.isna() & new.isna()))).sum()),
                         availability_changes=int(old.isna().ne(new.isna()).sum()),
                         published_max_abs_difference=(old-new).abs().max()))
    other = same.drop(columns=SIGNALS)
    return rows, int((~other).to_numpy().sum())


def check(frozen, report, workers):
    inputs = Inputs(Path.cwd())
    sample_path = frozen / "fixed_sample.parquet"
    history_path = frozen / "history.parquet"
    settings_path = frozen / "settings.json"
    for path in (sample_path, history_path, settings_path, AUDIT, PUBLISHED, FINAL_ROE, HISTORY):
        if inputs.find(path.as_posix()) is None:
            raise FileNotFoundError(path)
    settings = json.loads(inputs.find(settings_path.as_posix()).read_text(encoding="utf-8"))
    sample = pd.read_parquet(inputs.find(sample_path.as_posix()))
    saved = pd.read_parquet(inputs.find(PUBLISHED.as_posix()), columns=[*KEY, *SIGNALS])
    if len(sample) != 301_764 or len(saved) != 301_764 or sample.duplicated(KEY).any():
        raise ValueError("STEP 38 parity requires 301,764 unique rows")
    by_date = {date: group for date, group in saved.groupby("dt", sort=False)}
    tasks = [(group, by_date[date]) for date, group in sample.groupby("dt", sort=True)]
    rows, other_mismatches = [], 0
    with ProcessPoolExecutor(workers, initializer=initialize,
                             initargs=(inputs.find(history_path.as_posix()), settings)) as pool:
        for i, (monthly, other) in enumerate(pool.map(check_month, tasks), start=1):
            rows.extend(monthly)
            other_mismatches += other
            if i % 24 == 0:
                print(f"STEP 38 parity: {i}/{len(tasks)} months", flush=True)
    result = pd.DataFrame(rows)
    table = report / "baseline_parity.csv"
    result.to_csv(table, index=False)
    summary = result.groupby("variable")[["vector_peer_mismatches", "published_mismatches",
                                          "availability_changes"]].sum().to_dict("index")
    passed = not other_mismatches and not result.vector_peer_mismatches.any()
    published_exact = not result.published_mismatches.any()
    code = [Path(__file__), Path(peers.__file__)]
    manifest = dict(stage="39_vqcm_panel", step="S38 parity", git_commit=inputs.head,
                    inputs=[record for _, record in inputs.records.values()], settings=settings,
                    rows=len(sample), other_vector_peer_mismatches=other_mismatches, gate_passed=passed,
                    published_exact=published_exact,
                    metrics=summary, code_sha256={p.name: sha256(p) for p in code},
                    outputs={table.name: sha256(table)})
    (report / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["metrics"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check", type=Path, help="Check a prepared replay and write the parity report here")
    parser.add_argument("--cached", action="store_true", help="Use saved financial evidence to prepare a replay")
    parser.add_argument("--recover-late", action="store_true", help="Replay 2024 onward local PL supplements")
    args = parser.parse_args()
    if args.check is None:
        args.output.mkdir(parents=True, exist_ok=False)
        if args.cached:
            capture_cached(args.output, recover_late=args.recover_late)
        else:
            capture(args.output, args.workers)
    else:
        args.check.mkdir(parents=True, exist_ok=False)
        check(args.output, args.check, args.workers)


if __name__ == "__main__":
    main()
