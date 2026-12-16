"""Measure 2017 recovery from the historical collection without issuing DART requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis.step38_financial_features import apply_additions
from src.analysis.step38_second_pass import LOCAL, first
from src.analysis.step38_second_pass_targets import plan_month
from src.preprocessing import earnings_history_historical as historical
from src.preprocessing.earnings_history_archive_repair import local_documents
from src.preprocessing.earnings_history_interval_recovery import interval_versions
from src.preprocessing.step38_full_historical_collection import CALENDAR, LISTS, download
from src.quality.filing_archive import FilingArchives, atomic_bytes

RUN = Path("private/step38_2017_recovery")
COLLECTION = Path("private/step38_full_historical")
REVIEW = Path("private/step38_2017_2020_review")


def phase_two_history():
    history = pd.read_parquet(LOCAL / "phase1_history.parquet")
    manifest = json.loads((LOCAL / "run_manifest.json").read_text(encoding="utf8"))
    excluded = {"phase1_universe.parquet", "phase1_history.parquet", "company_month_diagnostics.parquet"}
    inputs = []
    for i, path in enumerate((Path(p) for p in manifest["inputs_sha256"] if Path(p).name not in excluded), 1):
        data = pd.read_parquet(path).assign(phase2_gap_fill=True, revenue_q=float("nan"))
        if "interval_evidence" in data:
            derived = data.interval_evidence.notna()
            data.loc[derived, "is_comparative"] = data.loc[derived, "interval_evidence"].map(
                lambda value: json.loads(value)["filing_lag"] > 0)
        inputs.append((f"phase2_{i:02}_{path.stem}", data))
    patches, _ = first.resolve_supplement_conflicts(inputs)
    for name, data in patches:
        history = first.inputs.add_scoped_versions(history, data.loc[data.operating_income_q.notna()], name)
    path = REVIEW / "archive_versions.parquet"
    if path.is_file():
        data = pd.read_parquet(path).assign(phase2_gap_fill=True, revenue_q=float("nan"))
        history = first.inputs.add_scoped_versions(history, data.loc[data.operating_income_q.notna()], "modern_one_gap_local")
    return history, manifest["settings"]


def signal_inputs():
    keys = first.KEYS
    sample = pd.read_parquet(LOCAL / "phase1_universe.parquet").iloc[:first.FIXED_ROWS]
    sample = sample.loc[sample.dt.dt.year.eq(2017)].copy()
    baseline = pd.read_parquet(LOCAL / "company_month_diagnostics.parquet")
    baseline = sample[keys].merge(baseline, on=keys, validate="one_to_one")
    need = baseline.loc[baseline.relval_synchrony_reason.eq("target_history_insufficient"), keys]
    need = sample.merge(need, on=keys, validate="one_to_one").dropna(subset=["corp_code"])
    return sample, baseline, need


def requirements(history, need):
    days = []
    for _, group in need.groupby("dt", sort=True):
        missing, _, _ = plan_month(history, group)
        if not missing.empty:
            days.append(missing)
    return pd.concat(days, ignore_index=True)


def collection_receipts(sample, cache):
    receipts = pd.read_parquet(cache / "receipts.parquet")
    receipts = receipts.loc[receipts.corp_code.isin(sample.corp_code)
                            & receipts.available_on.le(sample.dt.max())].copy()
    # Use the observed annual closing month only when all listed annuals agree.
    # Ambiguous cases use a calendar candidate subject to the original-cover checks.
    annuals = receipts.loc[receipts.kind.eq("annual"), ["corp_code", "period_end"]].drop_duplicates()
    annual_months = annuals.assign(month=annuals.period_end.dt.month).groupby("corp_code").month.agg(["first", "nunique"])
    close_month = receipts.corp_code.map(annual_months.loc[annual_months["nunique"].eq(1), "first"])
    offset = (receipts.period_end.dt.month - close_month.fillna(12)) % 12
    quarter = offset.map({3: 1, 6: 2, 9: 3, 0: 4})
    quarter = quarter.where(receipts.kind.eq("quarter"), receipts.kind.map({"half": 2, "annual": 4}))
    receipts["report_code"] = quarter.map(historical.REPORT_CODES)
    return receipts


def replay(cache, receipts, workers, extra_archive, replay_ids=None):
    usable = receipts.loc[receipts.report_code.notna()].copy()
    listed = receipts.drop(columns=["state", "archive", "report_code"]).set_index("rcept_no", drop=False).to_dict("index")
    amendments = historical.amendment_dates(listed)
    if replay_ids is not None:
        usable = usable.loc[usable.rcept_no.isin(replay_ids)].copy()
    archives = {row.rcept_no: Path(row.archive) for row in usable.dropna(subset=["archive"]).itertuples()
                if Path(row.archive).is_file()}
    fresh = historical.archive_index((cache / "archives/document", extra_archive), set(usable.rcept_no) - set(archives),
                                    require_document_member=True)
    archives.update(fresh)
    portable = ["corp_code", "rcept_no", "period_end", "receipt_date", "available_on", "kind", "corrected", "report_code"]
    direct = usable.loc[usable.rcept_no.isin(archives), portable].to_dict("records")
    print(f"Replaying {len(direct):,} original filings available by the last 2017 signal.", flush=True)
    observations, audit = historical.replay_documents(
        direct, archives, {}, workers, use_scoped_basis_declarations=True)
    quarters, conversion = historical.quarter_versions(observations, amendments=amendments)
    intervals, algebra = interval_versions(observations, amendments=amendments)
    return quarters, intervals, [dict(audit), dict(conversion), dict(algebra)]


def priority_filings(missing, cache, output, budget, workers, early=False):
    keys = ["corp_code", "scope", "period_end", "fiscal_quarter"]
    targets = (missing.loc[missing.period_end.dt.year.lt(2014).eq(early)].groupby(keys, as_index=False)
               .agg(first_needed_on=("dt", "min"), last_needed_on=("dt", "max"),
                    signal_months=("dt", "size"), nearest_missing_quarters=("missing", "min"))
               .sort_values(["nearest_missing_quarters", "signal_months"], ascending=[True, False]))
    listed = historical.cached_disclosures(
        LISTS.glob("*_ALL.json"), historical.sessions(CALENDAR), set(targets.corp_code),
        last_signal=targets.last_needed_on.max(), latest_report=(2017, 12))
    if early:
        earlier = pd.read_parquet(cache / "receipts.parquet")
        fields = ["corp_code", "rcept_no", "period_end", "receipt_date", "available_on", "kind", "corrected"]
        relevant = earlier.loc[earlier.corp_code.isin(targets.corp_code)
                               & earlier.available_on.le(targets.last_needed_on.max()), fields]
        for row in relevant.to_dict("records"):
            listed.setdefault(row["rcept_no"], row)
    candidates = historical.candidate_receipts(targets, listed)
    root = Path(".").resolve()
    archives, _, _, unavailable = local_documents(root, {row["rcept_no"] for row in candidates})
    client = FilingArchives(output / "archives")
    client.max_calls = budget
    if budget:
        client.key = historical.signed_key(Path(".env"))
    paths = download([row for row in candidates
                      if row["rcept_no"] in archives or row["rcept_no"] not in unavailable], client, archives, workers)
    frame = pd.DataFrame(candidates).set_index("rcept_no")
    frame["state"] = pd.Series({k: v[0] for k, v in paths.items()}).fillna("prior_terminal")
    frame["archive"] = pd.Series({k: v[1] for k, v in paths.items()})
    frame["archive"] = frame["archive"].map(lambda p: str(Path(p).resolve().relative_to(root)) if pd.notna(p) else None)
    frame = frame.reset_index()
    filename = "early_priority_receipts.parquet" if early else "priority_receipts.parquet"
    historical.atomic_parquet(output / filename, frame)
    print(f"2017 priority API requests: {client.calls}; {frame.state.value_counts().to_dict()}; {client.stopped}",
          flush=True)


def remaining_priority_filings(output, budget, workers, tail=False):
    early = pd.read_parquet(output / "early_priority_receipts.parquet")
    modern = pd.read_parquet(output / "priority_receipts.parquet")
    fy2016 = modern.period_end.isin(pd.to_datetime(["2016-09-30", "2016-12-31"]))
    pending = pd.concat([early.loc[early.state.str.startswith("pending")],
                         modern.loc[fy2016 & modern.state.str.startswith("pending")]])
    if tail:
        audited = pd.concat([early, modern, pd.read_parquet(output / "followup_receipts.parquet")])
        known = audited.loc[~audited.state.str.startswith("pending"), "rcept_no"]
        pending = audited.loc[~audited.rcept_no.isin(known)]
    pending = pending.drop_duplicates("rcept_no").reset_index(drop=True)
    root = Path(".").resolve()
    archives, _, _, unavailable = local_documents(root, set(pending.rcept_no))
    prior = output / ("tail_receipts.parquet" if tail else "followup_receipts.parquet")
    client = FilingArchives(output / "archives")
    client.max_calls = budget
    if budget:
        client.key = historical.signed_key(Path(".env"))
    candidates = pending.loc[pending.rcept_no.isin(archives) | ~pending.rcept_no.isin(unavailable)]
    paths = download(candidates.to_dict("records"), client, archives, workers)
    pending["state"] = pending.rcept_no.map({k: v[0] for k, v in paths.items()}).fillna("prior_terminal")
    pending["archive"] = pending.rcept_no.map({k: v[1] for k, v in paths.items()}).map(
        lambda path: str(Path(path).resolve().relative_to(root)) if pd.notna(path) else None)
    historical.atomic_parquet(prior, pending)
    print(f"2017 follow-up API requests: {client.calls}; {pending.state.value_counts().to_dict()}; {client.stopped}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=COLLECTION)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--early", action="store_true", help="Prioritize pre-2014 gaps in collect-only mode")
    parser.add_argument("--extend", action="store_true", help="Reuse the original replay and parse priority filings")
    parser.add_argument("--followup", action="store_true", help="Collect or apply the remaining priority filings")
    parser.add_argument("--tail", action="store_true", help="Include all unresolved receipts in the priority ledgers")
    parser.add_argument("--financial-evidence", action="store_true", help="Apply verified local M4 feature evidence")
    parser.add_argument("--api-budget", type=int, default=0)
    args = parser.parse_args()
    if args.api_budget < 0 or (args.api_budget and not args.collect_only):
        parser.error("Use a nonnegative API budget with --collect-only")
    if args.tail and not args.followup:
        parser.error("--tail requires --followup")
    if args.collect_only:
        if args.followup:
            remaining_priority_filings(args.output, args.api_budget, args.workers, args.tail)
            return
        missing = pd.read_parquet(args.output / "required_quarters.parquet")
        priority_filings(missing, args.cache, args.output, args.api_budget, args.workers, args.early)
        return
    history, settings = phase_two_history()
    sample, baseline, need = signal_inputs()
    missing = requirements(history, need)
    args.output.mkdir(parents=True, exist_ok=True)
    historical.atomic_parquet(args.output / "required_quarters.parquet", missing)
    print("2017 missing issuer-scope slots:", len(missing[["corp_code", "scope", "period_end"]].drop_duplicates()),
          flush=True)
    receipts = collection_receipts(sample, args.cache)
    earliest = baseline.operating_history_end.min() - pd.offsets.MonthEnd(45)
    if pd.notna(earliest):
        receipts = receipts.loc[receipts.period_end.ge(earliest.replace(month=1, day=1))]
    priorities = [args.output / name for name in ("priority_receipts.parquet", "early_priority_receipts.parquet")]
    if args.followup:
        if not args.extend:
            parser.error("Use --followup evaluation with --extend")
        priorities.append(args.output / "followup_receipts.parquet")
    if args.tail:
        priorities.append(args.output / "tail_receipts.parquet")
    priorities = [path for path in priorities if path.is_file()]
    priority_digests = {path.name: first.inputs.sha256(path) for path in priorities}
    replay_ids = None
    prior_sources = []
    if args.extend:
        if not priorities:
            parser.error("--extend needs a completed priority receipt ledger")
        for kind in ("quarters", "intervals"):
            rows = pd.read_parquet(args.output / f"document_{kind}.parquet")
            prior_sources.append((f"initial_{kind}", rows))
            if args.followup:
                prior = pd.read_parquet(args.output / f"priority_{kind}.parquet")
                prior_sources.append((f"priority_{kind}", prior))
            if args.tail:
                prior = pd.read_parquet(args.output / f"followup_{kind}.parquet")
                prior_sources.append((f"followup_{kind}", prior))
    if priorities:
        extra = pd.concat([pd.read_parquet(path) for path in priorities], ignore_index=True)
        duplicate_clocks = extra.drop_duplicates(
            ["rcept_no", "corp_code", "receipt_date", "period_end", "available_on"]).rcept_no.duplicated()
        if duplicate_clocks.any():
            raise ValueError("Conflicting metadata between 2017 receipt ledgers")
        extra = extra.sort_values("archive", na_position="last", kind="stable").drop_duplicates("rcept_no")
        clocks = receipts[["rcept_no", "corp_code", "receipt_date", "period_end", "available_on"]]
        shared = extra.merge(clocks, on=list(clocks), validate="one_to_one")
        if len(shared) != extra.rcept_no.isin(receipts.rcept_no).sum():
            raise ValueError("Conflicting metadata for a collected receipt")
        receipts = pd.concat([extra, receipts], ignore_index=True).drop_duplicates("rcept_no")
        if args.extend:
            replay_extra = pd.read_parquet(priorities[-1]) if args.followup else extra
            affected = replay_extra.loc[replay_extra.archive.notna(), ["corp_code", "period_end"]].drop_duplicates()
            affected["year"] = affected.period_end.dt.year
            companions = receipts.assign(year=receipts.period_end.dt.year).merge(
                affected[["corp_code", "year"]].drop_duplicates(), on=["corp_code", "year"], validate="many_to_one")
            replay_ids = set(companions.rcept_no) | set(replay_extra.rcept_no)
    quarters, intervals, audit = replay(args.cache, receipts, args.workers, args.output / "archives/document", replay_ids)
    stem = "tail" if args.tail else "followup" if args.followup else "priority" if args.extend else "document"
    historical.atomic_parquet(args.output / f"{stem}_quarters.parquet", quarters)
    historical.atomic_parquet(args.output / f"{stem}_intervals.parquet", intervals)
    sources = [(name, rows.assign(phase2_gap_fill=True, revenue_q=float("nan"))) for name, rows in [
        *prior_sources, ("full_historical_document", quarters), ("full_historical_intervals", intervals)]]
    patches, conflicts = first.resolve_supplement_conflicts(sources)
    for name, data in patches:
        history = first.inputs.add_scoped_versions(history, data.loc[data.operating_income_q.notna()], name)
    result = first.monthly(sample, history, settings, True, args.workers)
    changes = first.changes(baseline, result)
    if changes.loc[changes.model.isin(["industry", "financial"]), ["gained", "lost", "changed"]].to_numpy().any():
        raise ValueError("2017 earnings-only update changed M1 or M2")
    if args.financial_evidence:
        evidence = {}
        for feature, filename in (("debt_to_equity", "debt_evidence.parquet"),
                                  ("revenue_yoy", "revenue_evidence.parquet"), ("roe", "roe_evidence.parquet")):
            path = args.output / "m4" / filename
            if path.is_file():
                rows = pd.read_parquet(path)
                evidence[feature] = rows.loc[rows.dt.dt.year.eq(2017)]
        if evidence:
            patched, feature_audit = apply_additions(sample, evidence)
            updated = first.monthly(patched, history, settings, True, args.workers)
            unaffected = [first.SIGNALS[model] for model in ("industry", "synchrony")]
            pd.testing.assert_frame_equal(result.set_index(first.KEYS)[unaffected].sort_index(),
                                          updated.set_index(first.KEYS)[unaffected].sort_index(), check_exact=True)
            result = updated
            print(feature_audit.to_string(index=False), flush=True)
            changes = first.changes(baseline, result)
    active = result.relval_synchrony_undervaluation.notna() | result.relval_combined_undervaluation.notna()
    if not (result.loc[active, "operating_valid_quarters"].eq(16).all()
            and result.loc[active, "operating_yoy_observations"].eq(12).all()):
        raise ValueError("2017 calculation violates the fixed history window")
    prefix = f"{stem}_" if args.followup else ""
    historical.atomic_parquet(args.output / f"{prefix}monthly_diagnostics.parquet", result)
    historical.atomic_parquet(args.output / f"{prefix}changes.parquet", changes)
    manifest = {"commit": first.git_head(), "source_checks": audit, "receipt_conflicts": conflicts,
                "settings": settings, "collection_receipts_sha256": first.inputs.sha256(args.cache / "receipts.parquet"),
                "priority_receipts_sha256": priority_digests}
    atomic_bytes(args.output / f"{prefix}run_manifest.json", json.dumps(manifest, indent=2).encode())
    print(changes.to_string(index=False), flush=True)
    print(json.dumps({"source_checks": audit, "receipt_conflicts": conflicts}), flush=True)


if __name__ == "__main__":
    main()
