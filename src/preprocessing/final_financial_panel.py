"""Reconcile frozen initial CFS gaps and write separate final PIT research outputs."""

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

import pandas as pd

from src.preprocessing import cfs_preparation as cp
from src.preprocessing import final_missing as prior
from src.preprocessing import ofs_source
from src.preprocessing.collect_filing_financials import read_sessions
from src.preprocessing.filing_facts import METRICS
from src.preprocessing.filing_repair_coverage import current_coverage
from src.preprocessing.ofs_financial_panel import fingerprints
from src.preprocessing import final_cfs_recovery, final_financial_collection, final_research_panel

ROOT = prior.ROOT
STAGE = "16_final_financial_panel"
DATA = prior.STEP10.parent
OUTPUT = DATA / STAGE
TABLES = ROOT / "outputs" / STAGE / "tables"
PRIVATE = ROOT / "private" / STAGE
SUPPLEMENT = DATA / "17_residual_financial_recovery"
DAILY = ROOT / "data/raw/daily.parquet"
FROZEN = prior.PANEL_DIR / "issuer_quarter_panel.parquet"
OFS = DATA / "15_ofs_financial_panel/full"
SNAPSHOT_FACTS = prior.SNAPSHOT / "repaired_filing_facts.parquet"
BASE_FACTS = prior.STEP10 / "filing_facts_full.parquet"
BASE_RECEIPTS = prior.STEP10 / "filing_receipts_full.parquet"
NEW_LEDGER = PRIVATE / "collection.sqlite3"
NEW_ARCHIVES = PRIVATE / "archives"
INVESTIGATION = cp.TABLES / "cfs_statement_investigation.csv"
KEY = ["rcept_no", "metric"]
META = ["corp_code", "ticker", "report_period_end", "report_code", "receipt_date", "available_date"]
RECOVERY_FIELDS = KEY + ["amount", "currency", "start", "end", "unit_multiplier", "evidence_location",
                         "source_type", "validation", "source_rcept_no", "source_available_date", "fs_div", "period_role",
                         "recovery_stage"]
CATEGORIES = ("existing_cfs_direct", "new_cfs_direct", "confirmed_absence_verified_ofs",
              "confirmed_absence_ofs_insufficient", "officially_irrecoverable",
              "needs_source_collection", "held_other")
SAVED_SCOPE = {"confirmed_cfs_exists": cp.CONFIRMED_PRESENT, "confirmed_ofs_only": cp.CONFIRMED_ABSENT,
               "confirmed_cfs_absent_ofs_unverified": cp.CONFIRMED_ABSENT}
RECONCILE_GAP_COLUMNS = KEY + ["in_step10", "step08_recovered", "cause", "state", "post_hoc_any"]


def require_unique(frame, columns, label):
    if frame[columns].isna().any(axis=None) or frame.duplicated(columns).any():
        raise ValueError(f"Missing or duplicated {label} keys")


def read_receipt_table(path):
    table = pd.read_parquet(path, columns=["rcept_no", *META, "correction_tag"])
    require_unique(table, ["rcept_no"], "receipt")
    for column in ("report_period_end", "receipt_date", "available_date"):
        table[column] = pd.to_datetime(table[column], errors="raise")
    return table


def current_keys(path, keep=None):
    filters = [("fs_div", "=", "CFS"), ("period_role", "=", "current"), ("metric", "in", list(METRICS))]
    if keep is not None:
        filters += [("rcept_no", "in", sorted(keep))]
    columns = KEY + ["fs_div", "report_period_end", "end", "amount"]
    facts = pd.read_parquet(path, columns=columns, filters=filters)
    same_period = pd.to_datetime(facts.end).eq(pd.to_datetime(facts.report_period_end))
    return current_coverage(facts[same_period & facts.amount.fillna("").ne("")])


def origin_grid(receipts, fixed_receipts, baseline, repaired):
    if not set(fixed_receipts) <= set(receipts.rcept_no):
        raise ValueError("Repaired receipt ledger omits original STEP 10 receipts")
    grid = receipts[["rcept_no", *META]].merge(pd.DataFrame({"metric": METRICS}), how="cross")
    grid["in_step10"] = grid.rcept_no.isin(fixed_receipts)
    for column, values in (("original_present", baseline), ("integrated_present", repaired)):
        grid = grid.merge(values[KEY].assign(**{column: True}), on=KEY, how="left", validate="one_to_one")
        grid[column] = grid[column].eq(True)
    return grid


def effective_scope(receipts, original, preparation, updates):
    """Keep established status and admit changes only from same-receipt direct proof."""
    scope = receipts[["rcept_no", "receipt_date", "available_date"]].merge(
        original[["rcept_no", "status"]], on="rcept_no", how="left", validate="one_to_one",
    )
    scope["status"] = scope.status.map(SAVED_SCOPE).fillna(cp.UNCONFIRMED)
    scope["proof"] = scope.status.map({cp.CONFIRMED_PRESENT: "step11_scope_evidence",
                                       cp.CONFIRMED_ABSENT: "step11_scope_evidence"}).fillna("")
    scope["publication_date"] = scope.receipt_date.where(scope.proof.ne(""))
    scope = scope.set_index("rcept_no")
    saved = preparation.set_index("rcept_no")
    admissible_saved = saved.index.intersection(scope.index)
    undecided = scope.loc[admissible_saved, "status"].eq(cp.UNCONFIRMED)
    dates = pd.to_datetime(saved.loc[admissible_saved, "available_date"])
    same_date = dates.eq(scope.loc[admissible_saved, "available_date"])
    accepted = admissible_saved[undecided & same_date]
    scope.loc[accepted, "status"] = saved.loc[accepted, "status"]
    scope.loc[accepted, "proof"] = saved.loc[accepted, "decisive_evidence_types"].fillna("")
    scope.loc[accepted, "publication_date"] = scope.loc[accepted, "receipt_date"].where(
        saved.loc[accepted, "status"].isin([cp.CONFIRMED_PRESENT, cp.CONFIRMED_ABSENT])
    )
    if not updates.empty:
        require_unique(updates, ["rcept_no"], "incremental scope")
        update = updates.set_index("rcept_no")
        shared = update.index.intersection(scope.index)
        observed = update.loc[shared]
        current = scope.loc[shared, "status"]
        pending = current.isin([cp.UNCONFIRMED, cp.SCOPE_CHANGED])
        eligible = ((pending | current.eq(observed.status))
                    & observed.status.isin([cp.CONFIRMED_PRESENT, cp.CONFIRMED_ABSENT])
                    & observed.proof.fillna("").ne("")
                    & observed.source_rcept_no.eq(observed.index.to_series())
                    & pd.to_datetime(observed.source_available_date).eq(scope.loc[shared, "available_date"])
                    & pd.to_datetime(observed.publication_date).eq(scope.loc[shared, "receipt_date"]))
        if not eligible.all() or len(shared) != len(updates):
            raise ValueError("Incremental scope status lacks same-receipt evidence or contradicts an established status")
        changed = shared[pending]
        scope.loc[changed, "status"] = observed.loc[changed, "status"]
        scope.loc[changed, "proof"] = observed.loc[changed, "proof"]
        scope.loc[changed, "publication_date"] = pd.to_datetime(observed.loc[changed, "publication_date"])
    return scope.drop(columns=["available_date", "receipt_date"]).reset_index()


def prior_recoveries(candidates, receipts):
    accepted = candidates[candidates.adopted].copy()
    accepted["amount"] = accepted.value.map(lambda value: str(Decimal(str(value))))
    accepted = accepted.merge(receipts[["rcept_no", "available_date"]], on="rcept_no", validate="many_to_one")
    return accepted.assign(source_rcept_no=accepted.rcept_no, source_available_date=accepted.available_date,
                           fs_div="CFS", period_role="current", recovery_stage="step14")[RECOVERY_FIELDS]


def verified_ofs_keys(observations, prior_audit):
    """Use the frozen exact replay outcome for all original current contexts of each pair."""
    reverse_metrics = {target: metric for metric, target in ofs_source.LEGACY_OFS_METRIC.items()}
    active = observations[observations.period_role.eq("current")].copy()
    active["metric"] = active.metric.map(reverse_metrics)
    active = active.dropna(subset=["metric"])
    exact = active.groupby(KEY, as_index=False).verification_complete.all()
    cohort = prior_audit.assign(metric=prior_audit.ofs_metric.map(reverse_metrics))
    overlap = exact.merge(cohort[KEY + ["verification_complete"]], on=KEY, suffixes=("", "_step15"))
    if overlap.verification_complete.ne(overlap.verification_complete_step15).any():
        raise ValueError("Frozen OFS raw and candidate verification ledgers disagree")
    combined = pd.concat([exact[exact.verification_complete][KEY], cohort[cohort.verification_complete][KEY]])
    return combined.drop_duplicates()


def validate_recoveries(records, grid, scope, applied08):
    require_unique(records, KEY, "CFS recovery")
    parsed = records[RECOVERY_FIELDS[:-1]].merge(
        grid[KEY + ["report_code", "report_period_end", "available_date", "integrated_present"]],
                           on=KEY, how="left", validate="one_to_one")
    parsed = parsed.merge(scope[["rcept_no", "status"]], on="rcept_no", how="left", validate="many_to_one")
    dates, end = pd.to_datetime(parsed.source_available_date), pd.to_datetime(parsed.end)
    start = pd.to_datetime(parsed.start)
    standard = pd.Series([prior.standard_duration(code, metric, first, last) if pd.notna(last) else False
                          for code, metric, first, last in zip(parsed.report_code, parsed.metric, start, end)],
                         index=parsed.index, dtype=bool)

    def valid_decimal(value):
        try:
            return Decimal(str(value)).is_finite()
        except InvalidOperation:
            return False

    flags = {
        "recovery_outside_initial_gap_or_already_present": parsed.integrated_present.isna() | parsed.integrated_present.eq(True),
        "recovery_overlaps_step08": pd.MultiIndex.from_frame(parsed[KEY]).isin(pd.MultiIndex.from_frame(applied08[KEY])),
        "recovery_scope_conflict": parsed.status.ne(cp.CONFIRMED_PRESENT) | parsed.fs_div.ne("CFS"),
        "recovery_wrong_source_or_pit": parsed.rcept_no.ne(parsed.source_rcept_no) | ~dates.eq(parsed.available_date),
        "recovery_wrong_period": ~end.eq(parsed.report_period_end) | ~standard | parsed.period_role.ne("current"),
        "recovery_lacks_verified_original": ~parsed.amount.map(valid_decimal) | parsed.evidence_location.fillna("").eq("")
        | ~parsed.validation.isin(cp.VALIDATED) | ~pd.to_numeric(parsed.unit_multiplier, errors="coerce").gt(0)
        | ~parsed.currency.str.fullmatch("[A-Z]{3}").fillna(False),
    }
    return {name: int(mask.sum()) for name, mask in flags.items()}


def reconcile(grid, residual, scope, existing, recovered, ofs_pairs, collection_receipts, *, collection_pairs=()):
    """Account for each initial gap once, with filed OFS and post-hoc data kept distinct."""
    require_unique(grid, KEY, "denominator")
    require_unique(residual, KEY, "saved remaining gap")
    require_unique(scope, ["rcept_no"], "scope decision")
    initial = grid[~grid.original_present].copy()
    initial = initial.merge(residual.drop(columns="in_step10"), on=KEY, how="left", validate="one_to_one")
    initial = initial.merge(scope[["rcept_no", "status", "proof"]], on="rcept_no", how="left", validate="many_to_one")
    for name, frame in (("step14", existing), ("new_recovered", recovered), ("ofs_verified", ofs_pairs)):
        initial = initial.merge(frame[KEY].assign(**{name: True}), on=KEY, how="left", validate="one_to_one")
        initial[name] = initial[name].eq(True)
    initial["step08_recovered"] = initial.step08_recovered.eq(True)
    initial["post_hoc_any"] = initial.post_hoc_any.eq(True)
    initial["existing_recovery"] = initial[["integrated_present", "step08_recovered", "step14"]].any(axis=1)
    absent = initial.status.eq(cp.CONFIRMED_ABSENT)
    active = ~(initial.existing_recovery | initial.new_recovered | absent)
    official = active & initial.state.eq("not_recoverable_official") & ~initial.cause.str.startswith(
        "cfs_absent", na=False,
    )
    needs = active & ~official & (
        initial.rcept_no.isin(collection_receipts) | pd.MultiIndex.from_frame(initial[KEY]).isin(collection_pairs)
    )
    masks = [initial.existing_recovery, initial.new_recovered, absent & initial.ofs_verified,
             absent & ~initial.ofs_verified, official, needs, active & ~official & ~needs]
    counts = sum(mask.astype(int) for mask in masks)
    if not counts.eq(1).all():
        raise ValueError("Fixed-denominator accounting categories are not exclusive and complete")
    initial["final_gap_category"] = pd.Series(pd.NA, index=initial.index, dtype="string")
    for category, mask in zip(CATEGORIES, masks):
        initial.loc[mask, "final_gap_category"] = category
    rows = []
    for name, membership in (("step10_fixed", initial.in_step10),
                             ("additional_receipts", ~initial.in_step10),
                             ("extended_total", pd.Series(True, index=initial.index))):
        g = initial[membership]
        grid_n = int(grid.in_step10.sum()) if name == "step10_fixed" else (
            int((~grid.in_step10).sum()) if name == "additional_receipts" else len(grid))
        outcomes = [("denominator", "all_pairs", grid_n), ("denominator", "initial_missing", len(g))]
        outcomes += [("exclusive", status, int(g.final_gap_category.eq(status).sum())) for status in CATEGORIES]
        outcomes += [("detail", part, int(g[part].sum()))
                     for part in ("integrated_present", "step08_recovered", "step14", "post_hoc_any")]
        rows += [{"denominator": name, "section": section, "item": item, "pairs": n,
                  "share_of_initial": n / len(g) if len(g) and item != "all_pairs" else None}
                 for section, item, n in outcomes]
    summary = pd.DataFrame(rows)
    checks = {
        "original_cfs_values_lost_from_integrated_snapshot": int((grid.original_present & ~grid.integrated_present).sum()),
        "fixed_gap_reconciliation_difference": int((counts[initial.in_step10] - 1).abs().sum()),
        "saved_residual_key_difference": len(
            set(initial.loc[~initial.integrated_present, KEY].itertuples(index=False, name=None))
            ^ set(residual[KEY].itertuples(index=False, name=None))),
        "existing_cfs_direct_pairs_overlap": int(initial[["integrated_present", "step08_recovered", "step14"]].sum(axis=1).gt(1).sum()),
        "recovered_cfs_while_confirmed_absent": int(((initial.existing_recovery | initial.new_recovered) & absent).sum()),
    }
    return initial, summary, checks


def check_rows(counts):
    return pd.DataFrame({"check": list(counts), "count": [int(value) for value in counts.values()], "expected": 0})


def choose_smoke_receipts(receipts, investigation, preparation, size):
    found = investigation[investigation.probe_status.isin(cp.VALIDATED)]
    sampled = []
    for group in (found, preparation[preparation.status.eq(cp.CONFIRMED_ABSENT)],
                  preparation[preparation.status.eq(cp.UNCONFIRMED)], preparation):
        sampled.extend(group.loc[~group.rcept_no.isin(sampled), "rcept_no"].drop_duplicates().head(
            max(1, size // 3),
        ))
    sampled += receipts.loc[~receipts.rcept_no.isin(sampled), "rcept_no"].head(size).tolist()
    return sampled[:size]


def input_files():
    return {
        "baseline_receipts": BASE_RECEIPTS, "baseline_facts": BASE_FACTS,
        "receipts": cp.RECEIPTS, "snapshot_facts": SNAPSHOT_FACTS, "initial_scope": cp.SCOPE,
        "frozen_panel": FROZEN, "step08": cp.OVERLAY, "daily": DAILY, "saved_gap_classification": cp.CLASSIFICATION,
        "saved_cfs_status": cp.OUTPUT / "cfs_preparation_audit.parquet",
        "saved_cfs_candidates": cp.OUTPUT / "cfs_parser_recovery_candidates.parquet",
        "saved_cfs_issue_pairs": cp.OUTPUT / "cfs_preparation_pairs.parquet",
        "saved_cfs_queue": cp.OUTPUT / "cfs_preparation_queue.parquet",
        "saved_cfs_evidence": cp.OUTPUT / "cfs_preparation_evidence.parquet",
        "saved_cfs_investigation": INVESTIGATION,
        "step11_collection_targets": prior.OUTPUT / "collection_targets.parquet",
        "step14_collection_targets": cp.OUTPUT / "cfs_additional_collection_targets.parquet",
        "ofs_candidate_audit": OFS / "ofs_candidate_verification.parquet",
        "ofs_source_audit": OFS / "ofs_source_extraction_audit.parquet",
        "ofs_source_values": OFS / "ofs_source_values.parquet",
        "ofs_panel": OFS / "ofs_company_quarter_panel.parquet",
        "ofs_ttm": OFS / "ofs_ttm_growth.parquet",
        "ofs_valuations": OFS / "ofs_valuations.parquet",
        "ofs_lineage": OFS / "ofs_calculation_lineage.parquet",
    }


def read_collection(roots, receipts, classification, paths):
    return final_financial_collection.build_collection_plan(
        pd.read_parquet(paths["step11_collection_targets"]), pd.read_parquet(paths["step14_collection_targets"]),
        classification, receipts, roots, private_cache=NEW_ARCHIVES,
    )


def select_sample_issuers(recoveries, audit, preparation, scope, frozen, sample, supplemental_receipts=()):
    evidence = [*supplemental_receipts, *recoveries.rcept_no, *audit.rcept_no, *preparation.loc[
        preparation.status.eq(cp.CONFIRMED_ABSENT), "rcept_no",
    ].head(15), *preparation.loc[preparation.status.eq(cp.UNCONFIRMED), "rcept_no"].head(15)]
    mapped = scope.set_index("rcept_no").corp_code
    anchors = set(frozen.corp_code)
    selected = list(dict.fromkeys(mapped[number] for number in evidence if number in mapped.index
                                  and mapped[number] in anchors))
    return set((selected + sorted(anchors - set(selected)))[:sample])


def verified_ofs_for_receipts(paths, keep):
    filters = [("period_role", "=", "current")]
    if keep is not None:
        filters += [("rcept_no", "in", sorted(keep))]
    source = pd.read_parquet(paths["ofs_source_audit"],
                             columns=KEY + ["period_role", "verification_complete"], filters=filters)
    cohort = pd.read_parquet(paths["ofs_candidate_audit"], columns=["rcept_no", "ofs_metric", "verification_complete"],
                             filters=[("rcept_no", "in", sorted(keep))] if keep is not None else None)
    return verified_ofs_keys(source, cohort)


def supplemental_files(directory):
    if directory is None:
        return {}
    returns = {
        "supplement_scope": directory / "original_scope_reassessments.parquet",
        "supplement_cfs": directory / "additional_cfs_overlay.parquet",
        "supplement_ofs": directory / "additional_ofs_overlay.parquet",
    }
    return returns


def combine_scope_updates(initial, extra):
    """Allow two processing routes to establish the same state with independent own-receipt proof."""
    if extra.empty:
        return initial
    require_unique(extra, ["rcept_no"], "STEP 17 scope")
    keys = initial.merge(extra, on="rcept_no", how="inner", suffixes=("_16", "_17"), validate="one_to_one")
    for column in ("status", "source_rcept_no"):
        if keys[f"{column}_16"].ne(keys[f"{column}_17"]).any():
            raise ValueError(f"Conflicting same-receipt scope updates: {column}")
    for column in ("publication_date", "source_available_date"):
        if not pd.to_datetime(keys[f"{column}_16"]).eq(pd.to_datetime(keys[f"{column}_17"])).all():
            raise ValueError(f"Conflicting same-receipt scope dates: {column}")
    return pd.concat([initial, extra[~extra.rcept_no.isin(initial.rcept_no)]], ignore_index=True)


def combine_direct_cfs(initial, extra):
    if extra.empty:
        return initial
    require_unique(extra, KEY, "STEP 17 CFS recovery")
    overlaps = initial.merge(extra, on=KEY, suffixes=("_16", "_17"), validate="one_to_one")
    for column in ("currency", "source_rcept_no", "fs_div"):
        if overlaps[f"{column}_16"].ne(overlaps[f"{column}_17"]).any():
            raise ValueError(f"STEP 16 and STEP 17 source values disagree: {column}")
    for column in ("start", "end", "source_available_date"):
        old, new = pd.to_datetime(overlaps[f"{column}_16"]), pd.to_datetime(overlaps[f"{column}_17"])
        if not (old.eq(new) | (old.isna() & new.isna())).all():
            raise ValueError(f"STEP 16 and STEP 17 source periods disagree: {column}")
    if not overlaps.amount_16.map(Decimal).eq(overlaps.amount_17.map(Decimal)).all():
        raise ValueError("STEP 16 and STEP 17 CFS amounts disagree")
    fresh = extra.merge(initial[KEY].assign(already_admitted=True), on=KEY, how="left", validate="one_to_one")
    return pd.concat([initial, fresh.loc[~fresh.already_admitted.eq(True)].drop(columns="already_admitted").assign(
        recovery_stage="step17",
    )], ignore_index=True)


def supplemental_ofs_keys(ofs, grid, scope):
    """Reconcile additional independently proved OFS only on gaps of confirmed absent receipts."""
    if ofs.empty:
        return pd.DataFrame(columns=KEY)
    require_unique(ofs, KEY, "STEP 17 OFS recovery")
    check = ofs.merge(grid[KEY + ["corp_code", "report_period_end", "available_date", "original_present"]],
                      on=KEY, how="left", validate="one_to_one", suffixes=("", "_ledger"))
    status = check.rcept_no.map(scope.set_index("rcept_no").status)
    eligible = (check.fs_div.eq("OFS") & check.period_role.eq("current")
                & check.metric.map(ofs_source.LEGACY_OFS_METRIC).eq(check.ofs_metric)
                & status.eq(cp.CONFIRMED_ABSENT) & check.original_present.eq(False)
                & check.rcept_no.eq(check.source_rcept_no) & check.corp_code.eq(check.corp_code_ledger)
                & pd.to_datetime(check.end).eq(check.report_period_end_ledger)
                & pd.to_datetime(check.source_available_date).eq(check.available_date))
    if not eligible.fillna(False).all():
        raise ValueError("STEP 17 OFS is outside a timed verified standalone original gap")
    return ofs[KEY]


def saved_integration_files():
    return {
        "baseline_final_panel": OUTPUT / "issuer_quarter_final_panel.parquet",
        "baseline_final_checks": TABLES / "final_quality_checks.csv",
        "baseline_recoveries": OUTPUT / "new_cfs_recoveries.parquet",
        "baseline_scope_updates": OUTPUT / "scope_reassessments.parquet",
        "baseline_recovery_evidence": OUTPUT / "recovery_evidence_audit.parquet",
        "step17_requests": SUPPLEMENT / "additional_original_requests.parquet",
        "independent_requests": DATA / "cfs_original_evidence" / "original_collection_plan.parquet",
    }


def saved_integration_recovery(paths):
    quality = pd.read_csv(paths["baseline_final_checks"])
    if quality.empty or not quality["count"].eq(quality.expected).all():
        raise ValueError("The saved STEP 16 baseline must have passed all checks")
    recoveries = pd.read_parquet(paths["baseline_recoveries"])
    if not recoveries.recovery_stage.eq("step16").all():
        raise ValueError("The baseline must contain the original STEP 16 recoveries only")
    return (recoveries, pd.read_parquet(paths["baseline_scope_updates"]),
            pd.read_parquet(paths["baseline_recovery_evidence"]))


def supplemental_collection_pairs(paths):
    step17 = pd.read_parquet(paths["step17_requests"], columns=["rcept_no", "metrics", "status"])
    independent = pd.read_parquet(paths["independent_requests"], columns=["rcept_no", "metrics", "action"])
    open_requests = pd.concat([
        step17.loc[step17.status.isin(["needs_request", "covered_by_step16_plan"]), ["rcept_no", "metrics"]],
        independent.loc[independent.action.isin(["new_opendart_request", "existing_api_pending",
                                                  "alternate_official_source"]), ["rcept_no", "metrics"]],
    ], ignore_index=True)
    return {(row.rcept_no, metric) for row in open_requests.itertuples(index=False)
            for metric in row.metrics.split("|") if metric in METRICS}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Run the final recovery and panel build locally")
    modes.add_argument("--sample", type=int, default=8, help="Maximum issuers in the offline smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Check the saved local inputs")
    parser.add_argument("--archive-root", type=Path, action="append", default=[])
    parser.add_argument("--supplement", type=Path, help="Use verified STEP 17 output directory")
    parser.add_argument("--integrated", action="store_true",
                        help="Reuse the verified STEP 16 baseline and write a separate integrated full panel")
    args = parser.parse_args(argv)
    if args.sample < 3:
        parser.error("--sample must be at least 3")
    if args.integrated and args.supplement is None:
        parser.error("--integrated requires the verified merged --supplement directory")
    if args.integrated and not (args.full or args.dry_run):
        parser.error("--integrated requires --full or --dry-run")
    paths = input_files()
    supplement = args.supplement.resolve() if args.supplement else None
    if supplement is None and args.full and (SUPPLEMENT / "original_scope_reassessments.parquet").is_file():
        supplement = SUPPLEMENT
    paths.update(supplemental_files(supplement))
    if args.integrated:
        paths.update(saved_integration_files())
    missing = [str(path) for path in [*paths.values(), *args.archive_root] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing local inputs: " + ", ".join(missing))
    if args.dry_run:
        for name, path in paths.items():
            print(f"{name}: {path.relative_to(ROOT)}")
        return 0

    before = fingerprints(paths.values())
    roots = list(dict.fromkeys([*args.archive_root, *prior.known_archive_roots()]))
    saved_receipts = read_receipt_table(cp.RECEIPTS)
    classification = pd.read_parquet(cp.CLASSIFICATION)
    collection = read_collection(roots, saved_receipts, classification, paths)
    sessions = read_sessions(DAILY)
    step08 = pd.read_parquet(cp.OVERLAY)
    excluded08 = step08[step08.fs_div.eq("CFS")][KEY].drop_duplicates()
    if args.integrated:
        print("Using validated STEP 16 recoveries and the combined supplements", flush=True)
        recoveries, scope_updates, recovery_audit = saved_integration_recovery(paths)
    else:
        acquired = final_financial_collection.new_source_manifest(NEW_LEDGER, NEW_ARCHIVES)
        newly_cached = collection.loc[collection.new_original, ["rcept_no", "endpoint", "source_kind", "archive_path", "sha256"]]
        new_sources = pd.concat([acquired, newly_cached], ignore_index=True).drop_duplicates(["rcept_no", "source_kind"])
        print("Targeted CFS replay", flush=True)
        recoveries, scope_updates, recovery_audit = final_cfs_recovery.run_recovery(
            cp.OUTPUT, cp.RECEIPTS, INVESTIGATION, roots, new_sources=new_sources,
            checkpoint_dir=PRIVATE / "targeted_replay" if args.full else None,
            sample=None if args.full else args.sample, excluded=set(excluded08.itertuples(index=False, name=None)),
            classification_file=cp.CLASSIFICATION, sessions=sessions,
        )
    supplement_scope = pd.read_parquet(paths["supplement_scope"]) if supplement else pd.DataFrame()
    supplement_cfs = pd.read_parquet(paths["supplement_cfs"]) if supplement else pd.DataFrame()
    supplement_ofs = pd.read_parquet(paths["supplement_ofs"]) if supplement else pd.DataFrame()
    frozen = pd.read_parquet(FROZEN)
    preparation = pd.read_parquet(paths["saved_cfs_status"])
    keep = None
    if not args.full:
        priorities = [
            *(supplement_scope.rcept_no.drop_duplicates().head(2) if not supplement_scope.empty else ()),
            *(supplement_cfs.rcept_no.drop_duplicates().head(2) if not supplement_cfs.empty else ()),
        ]
        issuers = select_sample_issuers(recoveries, recovery_audit, preparation, saved_receipts, frozen,
                                        args.sample, supplemental_receipts=priorities)
        frozen = frozen[frozen.corp_code.isin(issuers)].copy()
        saved_receipts = saved_receipts[saved_receipts.corp_code.isin(issuers)].copy()
        keep = set(saved_receipts.rcept_no)
        recoveries = recoveries[recoveries.rcept_no.isin(keep)]
        scope_updates = scope_updates[scope_updates.rcept_no.isin(keep)]
        recovery_audit = recovery_audit[recovery_audit.rcept_no.isin(keep)]
        supplement_scope, supplement_cfs, supplement_ofs = [
            frame[frame.rcept_no.isin(keep)] if not frame.empty else frame
            for frame in (supplement_scope, supplement_cfs, supplement_ofs)
        ]
    scope_updates = combine_scope_updates(scope_updates, supplement_scope)
    for column in ("publication_date", "source_available_date"):
        scope_updates[column] = pd.to_datetime(scope_updates[column], format="mixed")
    all_keys = set(saved_receipts.rcept_no)
    frozen_step10 = read_receipt_table(BASE_RECEIPTS)
    fixed = set(frozen_step10.rcept_no)
    if keep is not None:
        fixed &= keep
    grid = origin_grid(saved_receipts, fixed, current_keys(BASE_FACTS, keep), current_keys(SNAPSHOT_FACTS, keep))
    scope = effective_scope(saved_receipts, pd.read_parquet(cp.SCOPE), preparation, scope_updates)
    earlier = pd.read_parquet(paths["saved_cfs_candidates"])
    existing = prior_recoveries(earlier[earlier.rcept_no.isin(all_keys)], saved_receipts)
    found = combine_direct_cfs(recoveries.assign(recovery_stage="step16"), supplement_cfs)
    for column in ("report_period_end", "start", "end", "publication_date", "source_available_date",
                   "scope_publication_date"):
        if column in found:
            found[column] = pd.to_datetime(found[column], format="mixed")
    all_recoveries = pd.concat([existing, found if len(found) else existing.iloc[:0]], ignore_index=True)
    if not len(all_recoveries):
        all_recoveries = existing.copy()
    verified_ofs = pd.concat([verified_ofs_for_receipts(paths, keep),
                              supplemental_ofs_keys(supplement_ofs, grid, scope)]).drop_duplicates()
    reconciliation, gap_summary, checks = reconcile(
        grid, classification.loc[classification.rcept_no.isin(all_keys), RECONCILE_GAP_COLUMNS],
        scope, existing, found, verified_ofs,
        set(collection.loc[collection.api_needed, "rcept_no"]),
        collection_pairs=supplemental_collection_pairs(paths) if args.integrated else (),
    )
    checks.update(validate_recoveries(all_recoveries, grid, scope, excluded08))
    if args.full:
        fixed_initial = reconciliation[reconciliation.in_step10]
        checks.update({
            "fixed_pairs_minus_468956": abs(int(grid.in_step10.sum()) - 468_956),
            "fixed_initial_gaps_minus_109309": abs(len(fixed_initial) - 109_309),
            "fixed_step11_recovered_minus_9050": abs(int(fixed_initial.integrated_present.sum()) - 9_050),
            "fixed_step08_recovered_minus_64": abs(int(fixed_initial.step08_recovered.sum()) - 64),
            "fixed_step14_recovered_minus_106": abs(len(existing) - 106),
            "extended_extra_receipts_minus_6": abs(saved_receipts.rcept_no.nunique() - len(fixed) - 6),
        })
    data_out = OUTPUT if args.full else OUTPUT / "smoke"
    table_out = TABLES if args.full else TABLES / "smoke"
    if args.integrated:
        data_out /= "integrated"
        table_out /= "integrated"
    if any(checks.values()):
        prior.write(check_rows(checks), table_out / "final_quality_checks.csv")
        raise ValueError(f"Final recovery and denominator checks failed: {checks}")

    print("Independent final PIT panel", flush=True)
    panel, coverage, panel_checks, lineage = final_research_panel.build_final_panel(
        frozen, saved_receipts, SNAPSHOT_FACTS, cp.OVERLAY, OFS, all_recoveries, scope,
        sessions=sessions, additional_ofs=supplement_ofs if not supplement_ofs.empty else None,
    )
    after = fingerprints(paths.values())
    checks["protected_input_files_changed"] = sum(before.get(p) != after.get(p) for p in before.keys() | after.keys())
    quality = pd.concat([check_rows(checks), panel_checks], ignore_index=True)
    if quality["count"].ne(quality.expected).any():
        prior.write(quality, table_out / "final_quality_checks.csv")
        raise ValueError(quality.loc[quality["count"].ne(quality.expected)].to_string(index=False))

    details = {
        "new_cfs_recoveries.parquet": found, "scope_reassessments.parquet": scope_updates,
        "recovery_evidence_audit.parquet": recovery_audit, "final_missing_reconciliation.parquet": reconciliation,
        "issuer_quarter_final_panel.parquet": panel, "final_panel_lineage.parquet": lineage,
    }
    for name, frame in details.items():
        prior.write(frame, data_out / name)
    prior.write(gap_summary, table_out / "final_gap_summary.csv")
    prior.write(coverage, table_out / "panel_coverage_comparison.csv")
    prior.write(quality, table_out / "final_quality_checks.csv")
    print(gap_summary[gap_summary.denominator.eq("step10_fixed")].to_string(index=False), flush=True)
    print(f"{'full' if args.full else 'smoke'} panel_rows={len(panel):,} new_recoveries={len(found):,} "
          f"scope_updates={len(scope_updates):,} pending_requests={int(collection.api_needed.sum()):,} "
          f"checks={len(quality)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
