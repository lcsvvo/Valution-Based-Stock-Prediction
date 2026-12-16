"""Recover STEP 38 earnings from local OpenDART PL exports and compare signal coverage."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd

from src.analysis.step38_2017_recovery import COLLECTION, LOCAL, RUN as EARLY_RUN, collection_receipts, first, phase_two_history
from src.analysis.step38_financial_features import apply_additions, revenue_additions
from src.preprocessing.earnings_history_historical import amendment_dates, atomic_parquet, replay_documents
from src.preprocessing.earnings_history_interval_recovery import interval_versions
from src.preprocessing.earnings_history_recovery import Filing, _bulk_observations, quarter_versions
from src.preprocessing.financial_metric_bulk import normalize_bulk
from src.quality.filing_archive import atomic_bytes

ROOTS = (Path("data/raw/additional"), Path("data/raw/financial_metrics_three_month/bulk"))
LOCAL_ARCHIVES = Path("private/pr103_opendart_archives")
LEDGER = Path("data/processed/financial_disclosure_dates.parquet")
OUTPUT = Path("private/step38_bulk_recovery")
RECENT_LIST = Path("data/raw/dart_disclosure/list/20261001_20261205_ALL.json")
LIST_CHECKPOINT = Path("private/step38_full_historical/progress.sqlite3")


def files():
    for root in ROOTS:
        for path in sorted(root.glob("*_PL_*.zip")):
            if is_zipfile(path):
                yield path, path, first.inputs.sha256(path)
                continue
            pointer = path.read_bytes() if path.stat().st_size < 300 else b""
            digest = re.search(rb"^oid sha256:([0-9a-f]{64})$", pointer.replace(b"\r", b""), re.MULTILINE)
            if digest is None:
                raise ValueError(f"Unreadable archive: {path}")
            checksum = digest[1].decode()
            cached = LOCAL_ARCHIVES / path.name
            if not cached.is_file() or first.inputs.sha256(cached) != checksum:
                raise FileNotFoundError(f"Verified local ZIP missing for {path}")
            yield path, cached, checksum


def official_clock():
    fields = ["corp_code", "rcept_no", "reprt_code", "rcept_dt", "available_date", "period_year", "period_month",
              "bsns_year", "fye_assumed", "rcept_dt_source", "available_date_source", "amend_may_change_numbers"]
    rows = pd.read_parquet(LEDGER, columns=fields)
    rows = rows.loc[
        rows.rcept_dt_source.eq("actual") & rows.fye_assumed.eq(False) & rows.reprt_code.isin(["11011", "11012", "11013", "11014"])
        & rows.period_year.notna() & rows.period_month.notna() & rows.available_date_source.eq("next_trading_day")
        & rows.available_date.notna() & rows.rcept_dt.notna() & rows.bsns_year.notna()
    ].drop_duplicates("rcept_no", keep=False)
    periods = pd.to_datetime({"year": rows.period_year, "month": rows.period_month, "day": 1})
    rows["period_end"] = (periods + pd.offsets.MonthEnd(0)).dt.date
    filings, amendments = {}, defaultdict(set)
    for row in rows.itertuples(index=False):
        entry = Filing(row.corp_code, row.rcept_no, row.reprt_code, row.rcept_dt.date(),
                       row.available_date.date(), row.period_end, int(row.bsns_year))
        if entry.verified():
            filings[entry.rcept_no] = entry
            if row.amend_may_change_numbers:
                amendments[entry.corp_code, entry.period_end].add(entry.available_on)
    return filings, {key: sorted(days) for key, days in amendments.items()}


def recent_coverage():
    """Use complete official list checkpoints to close the late-2026 export clock."""
    if not RECENT_LIST.is_file():
        return None
    start = pd.read_parquet(LEDGER, columns=["rcept_dt"]).rcept_dt.max()
    covered = pd.Timestamp("2026-12-05")
    if covered - start != pd.Timedelta(days=1):
        return None
    raw = json.loads(RECENT_LIST.read_bytes())
    if LIST_CHECKPOINT.is_file():
        matched = {}
        with closing(sqlite3.connect(LIST_CHECKPOINT.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            for query, data in connection.execute("SELECT query, data FROM pages"):
                args = json.loads(query)
                if (args.get("bgn_de"), args.get("end_de"), args.get("pblntf_ty"), args.get("last_reprt_at")) == (
                        "20261206", "20261212", "A", "N") and not ({"corp_code", "corp_cls"} & args.keys()):
                    matched[args["page_no"]] = json.loads(data)
        totals = {int(page["total_page"]) for page in matched.values()}
        if len(totals) == 1 and set(matched) == set(range(1, max(1, next(iter(totals))) + 1)):
            raw.extend(entry for page in matched.values() for entry in page["list"])
            covered = pd.Timestamp("2026-12-12")
    blocked = {}
    for row in raw:
        received = pd.to_datetime(row["rcept_dt"], format="%Y%m%d", errors="raise")
        if start < received <= covered:
            corp = row["corp_code"]
            blocked[corp] = min(blocked.get(corp, received), received)
    return covered, blocked


def extract(output, history, *, refresh_late=False, independent_scope=False):
    output.mkdir(parents=True, exist_ok=True)
    accounts = output / "pl_receipt_accounts.parquet"
    pending = output / "pl_receipt_accounts.pending"
    source_files = list(files())
    extension = recent_coverage()
    audit_path = output / "pl_archive_audit.parquet"
    if refresh_late:
        previous_audit = pd.read_parquet(audit_path)
        late = set(previous_audit.loc[previous_audit.status.eq("ledger_does_not_cover_export"), "archive"])
        if not late:
            return
        if extension is None:
            raise ValueError("Late export replay needs matching OpenDART list checkpoints")
        selected = [triple for triple in source_files if triple[0].name in late]
    else:
        selected = source_files
    try:
        archive_audit = normalize_bulk(
            selected, LEDGER, LEDGER.with_name("financial_disclosure_dates_validation.json"),
            history, pending, include_pl_comparatives=True, coverage_extension=extension,
            independent_scope=independent_scope)
        if refresh_late:
            import pyarrow as pa
            import pyarrow.parquet as pq

            existing = pq.read_table(accounts)
            added = pq.read_table(pending)
            pq.write_table(pa.concat_tables([existing, added]), pending, compression="zstd")
            archive_audit = pd.concat([previous_audit.loc[~previous_audit.archive.isin(late)], archive_audit],
                                      ignore_index=True).fillna({col: 0 for col in archive_audit
                                                                 if col not in {"archive", "sha256", "status"}})
        pending.replace(accounts)
    finally:
        pending.unlink(missing_ok=True)
    atomic_parquet(audit_path, archive_audit)
    manifest = {str(src): {"local_path": str(path), "sha256": checksum}
                for src, path, checksum in source_files}
    atomic_bytes(output / "pl_zip_manifest.json", json.dumps(dict(
        archives=manifest, list_coverage_end=extension[0].date().isoformat() if extension else None,
        later_periodic_issuers=len(extension[1]) if extension else 0,
        independent_scope=independent_scope,
    ), indent=2).encode())


def working_inputs():
    history, settings = phase_two_history()
    sources = []
    for stage in ("document", "priority", "followup", "tail"):
        for kind in ("quarters", "intervals"):
            path = EARLY_RUN / f"{stage}_{kind}.parquet"
            if path.is_file():
                source = pd.read_parquet(path).assign(revenue_q=float("nan"), phase2_gap_fill=True)
                sources.append((f"step38_2017_{stage}_{kind}", source))
    patches, _ = first.resolve_supplement_conflicts(sources)
    for name, data in patches:
        history = first.inputs.add_scoped_versions(history, data.loc[data.operating_income_q.notna()], name)
    sample = pd.read_parquet(LOCAL / "phase1_universe.parquet").iloc[:first.FIXED_ROWS]
    evidence = {}
    for name, feature in (("debt", "debt_to_equity"), ("revenue", "revenue_yoy"), ("roe", "roe")):
        path = EARLY_RUN / "m4" / f"{name}_evidence.parquet"
        if path.is_file():
            evidence[feature] = pd.read_parquet(path)
    if evidence:
        sample, _ = apply_additions(sample, evidence)
    return history, settings, sample


def annual_companions(sample, workers, *, target_year=None):
    """Link Q4 inputs to verified local documents for the remaining 2017 one-quarter gaps."""
    keys = ["corp_code", "scope", "period_end"]
    need = pd.read_parquet(EARLY_RUN / "required_quarters.parquet")
    diagnostic = pd.read_parquet(EARLY_RUN / "tail_monthly_diagnostics.parquet")
    eligible = diagnostic.loc[diagnostic.relval_synchrony_reason.eq("target_history_insufficient"), first.KEYS]
    eligible = eligible.merge(sample[first.KEYS + ["corp_code"]], on=first.KEYS, validate="one_to_one")
    need = need.loc[need.missing.eq(1) & need.fiscal_quarter.eq(4)].merge(
        eligible[["corp_code", "dt"]].drop_duplicates(), on=["corp_code", "dt"], validate="many_to_one")
    if target_year is not None:
        need = need.loc[need.period_end.dt.year.eq(target_year)]
    targets = need[keys].drop_duplicates()
    reports = []
    for lag in (0, 12, 24):
        for prior in (0, 3, 6, 9):
            reports.append(need[["corp_code", "period_end"]].assign(
                period_end=need.period_end + pd.offsets.MonthEnd(lag - prior)))
    reports = pd.concat(reports, ignore_index=True).drop_duplicates()
    receipts = collection_receipts(sample.loc[sample.dt.dt.year.eq(2017)], COLLECTION)
    for name in ("priority", "early_priority", "followup", "tail"):
        path = EARLY_RUN / f"{name}_receipts.parquet"
        if path.is_file():
            receipts = pd.concat([pd.read_parquet(path), receipts], ignore_index=True)
    clocks = ["rcept_no", "corp_code", "period_end", "receipt_date", "available_on", "report_code"]
    disputed = receipts[clocks[:-1]].drop_duplicates().rcept_no.value_counts().loc[lambda counts: counts.gt(1)].index
    receipts = receipts.loc[~receipts.rcept_no.isin(disputed)]
    corrections = amendment_dates(receipts.drop_duplicates("rcept_no").set_index("rcept_no").to_dict("index"))
    disputed_codes = receipts[clocks].dropna(subset=["report_code"]).drop_duplicates().rcept_no.value_counts()
    receipts = receipts.loc[~receipts.rcept_no.isin(disputed_codes.loc[disputed_codes.gt(1)].index)]
    receipts = receipts.dropna(subset=["archive", "report_code"]).drop_duplicates("rcept_no").merge(
        reports, on=["corp_code", "period_end"], validate="many_to_one")
    archives = {row.rcept_no: Path(row.archive) for row in receipts.itertuples(index=False)
                if Path(row.archive).is_file()}
    records = receipts.loc[receipts.rcept_no.isin(archives), [*clocks, "kind", "corrected"]].to_dict("records")
    print(f"2017 Q4 priority: {len(targets):,} issuer/scope gaps; {len(records):,} local companion originals.", flush=True)
    observations, audit = replay_documents(records, archives, {}, workers, use_scoped_basis_declarations=True)
    return targets, observations, audit, corrections


def mixed_quarters(bulk, documents, targets, amendments):
    corps = set(targets.corp_code)
    observations = [*documents, *(obs for obs in bulk if obs.filing.corp_code in corps)]
    quarters, audit = quarter_versions(observations, amendments=amendments)
    quarters = quarters.loc[
        (quarters.source_ref.str.startswith("DART/", na=False)
         != quarters.prior_source_ref.str.startswith("DART/", na=False)) & quarters.prior_source_ref.notna()]
    intervals, interval_audit = interval_versions(observations, amendments=amendments)
    mixed = intervals.interval_evidence.map(lambda text: len({
        item["reference"].startswith("DART/") for item in json.loads(text)["operands"]}) == 2).astype(bool)
    intervals = intervals.loc[mixed]
    keys = ["corp_code", "scope", "period_end"]
    return (quarters.merge(targets, on=keys, validate="many_to_one"),
            intervals.merge(targets, on=keys, validate="many_to_one"), audit, interval_audit)


def companion_versions(output, sample, workers, observations, amendments):
    targets, originals, original_audit, corrections = annual_companions(sample, workers)
    combined = {key: sorted(set(amendments.get(key, ())) | set(corrections.get(key, ())))
                for key in amendments.keys() | corrections.keys()}
    direct, algebra, conversion, cross_intervals = mixed_quarters(observations, originals, targets, combined)
    atomic_parquet(output / "pl_mixed_2017_quarters.parquet", direct)
    atomic_parquet(output / "pl_mixed_2017_intervals.parquet", algebra)
    audit = dict(originals=original_audit, conversion=conversion, intervals=cross_intervals,
                 exact_needed_versions=len(direct), interval_needed_versions=len(algebra),
                 accounts_sha256=first.inputs.sha256(output / "pl_receipt_accounts.parquet"))
    atomic_bytes(output / "companion_manifest.json", json.dumps(audit, indent=2).encode())
    print(json.dumps(audit), flush=True)
    return direct, algebra, audit


def evaluate(output, history, settings, sample, workers):
    filings, amendments = official_clock()
    audit = Counter()
    observations = list(_bulk_observations(output / "pl_receipt_accounts.parquet", filings, audit))
    regular, regular_audit = quarter_versions(observations, amendments=amendments)
    intervals, interval_audit = interval_versions(observations, amendments=amendments)
    atomic_parquet(output / "pl_quarter_versions.parquet", regular)
    atomic_parquet(output / "pl_interval_versions.parquet", intervals)
    sources = [(name, rows.assign(phase2_gap_fill=True)) for name, rows in
               [("pr103_bulk_pl", regular), ("pr103_bulk_pl_intervals", intervals)]]
    patches, conflicts = first.resolve_supplement_conflicts(sources)
    before = history
    for name, rows in patches:
        history = first.inputs.add_scoped_versions(history, rows, name)
    new = history.iloc[len(before):]
    summary = first.added_history(before, history, "pr103_bulk_pl")
    model_issuers = set(sample.corp_code.dropna())
    in_model = first.added_history(before.loc[before.corp_code.isin(model_issuers)],
                                   history.loc[history.corp_code.isin(model_issuers)], "pr103_bulk_pl")
    revenue_key = ["corp_code", "scope", "period_end"]
    known_revenue = before.loc[
        before.revenue_q.notna() & first.verified_period_versions(before)
        & before.max_input_available_date.le(before.available_on) & before.currency.eq("KRW"), revenue_key
    ].drop_duplicates()
    revenue = new.loc[new.revenue_q.notna(), revenue_key].drop_duplicates()
    revenue = revenue.merge(known_revenue.assign(previous=True), on=revenue_key, how="left")
    new_revenue = revenue.loc[revenue.previous.isna()]
    print(json.dumps({"bulk": audit, "quarters": regular_audit, "intervals": interval_audit,
                      "appended_vintages": len(new), "conflicts": conflicts, "recovered": summary,
                      "new_revenue_quarter_scopes": len(new_revenue)}), flush=True)
    baseline = first.monthly(sample, before, settings, True, workers)
    result = first.monthly(sample, history, settings, True, workers) if len(new) else baseline
    active = result.relval_synchrony_undervaluation.notna() | result.relval_combined_undervaluation.notna()
    if not (result.loc[active, "operating_valid_quarters"].eq(16).all()
            and result.loc[active, "operating_yoy_observations"].eq(12).all()):
        raise ValueError("Recovered valuation does not meet the fixed 16-quarter/12-YoY criteria")
    changes = first.changes(baseline, result)
    if changes.loc[changes.model.isin(["industry", "financial"]), ["gained", "lost", "changed"]].to_numpy().any():
        raise ValueError("An earnings-history-only update changed M1 or M2")
    atomic_parquet(output / "coverage.parquet", first.coverage([("before_bulk", baseline), ("after_bulk", result)]))
    atomic_parquet(output / "changes.parquet", changes)
    atomic_parquet(output / "monthly_diagnostics.parquet", result)
    atomic_bytes(output / "analysis_manifest.json", json.dumps(dict(
        commit=first.git_head(), settings=settings, bulk=dict(audit), conversion=dict(regular_audit),
        intervals=dict(interval_audit), conflicts=conflicts, recovered=summary,
        recovered_model_issuers=in_model,
        new_revenue_quarter_scopes=len(new_revenue),
        new_revenue_company_quarters=len(new_revenue[["corp_code", "period_end"]].drop_duplicates()),
        ledger_sha256=first.inputs.sha256(LEDGER),
        accounts_sha256=first.inputs.sha256(output / "pl_receipt_accounts.parquet"),
    ), indent=2).encode())
    print(changes.to_string(index=False), flush=True)


def apply_focused_supplements(output, history, settings, sample, workers, *, companion_source=None):
    """Measure the 2017 Q4 companion evidence and 2017–2020 verified revenue features."""
    companion_source = companion_source or output
    companion = json.loads((companion_source / "companion_manifest.json").read_bytes())
    bulk_run = json.loads((output / "analysis_manifest.json").read_bytes())
    if companion["accounts_sha256"] != bulk_run["accounts_sha256"]:
        import duckdb

        old_accounts = companion_source / "pl_receipt_accounts.parquet"
        if first.inputs.sha256(old_accounts) != companion["accounts_sha256"]:
            raise ValueError("The original companion inputs changed")
        with duckdb.connect() as con:
            missing = con.execute("""SELECT EXISTS (
                SELECT * FROM read_parquet(?) EXCEPT SELECT * FROM read_parquet(?))""",
                                  [str(old_accounts), str(output / "pl_receipt_accounts.parquet")]).fetchone()[0]
        if missing:
            raise ValueError("The expanded PL ledger is missing original source cells used for companions")
    prior = pd.read_parquet(output / "monthly_diagnostics.parquet")
    sample = sample.loc[sample.dt.dt.year.between(2017, 2020)].copy()
    main_names = ("pl_quarter_versions", "pl_interval_versions")
    extra_names = ["pl_mixed_2017_quarters", "pl_mixed_2017_intervals"]
    extra_names.extend(name for name in ("additional_2012_quarters", "additional_2012_intervals")
                       if (companion_source / f"{name}.parquet").is_file())
    sources = {name: pd.read_parquet((output if name in main_names else companion_source) / f"{name}.parquet")
               .assign(phase2_gap_fill=True) for name in (*main_names, *extra_names)}
    patches, _ = first.resolve_supplement_conflicts([(name, sources[name]) for name in main_names])
    with_bulk = history
    for name, rows in patches:
        with_bulk = first.inputs.add_scoped_versions(with_bulk, rows, name)
    root = Path("private/step38_inputs")
    period_panel = pd.concat([pd.read_parquet(path, columns=[*first.KEYS, "period_end"])
                              for year in range(2017, 2021)
                              for path in root.glob(first.inputs.PANEL_GLOB.replace("year=*", f"year={year}"))],
                             ignore_index=True)
    target = sample.loc[sample.revenue_yoy.isna() & sample.corp_code.isin(
        sources["pl_quarter_versions"].loc[sources["pl_quarter_versions"].revenue_q.notna(), "corp_code"])]
    previous = revenue_additions(target, history, period_panel)
    evidence = revenue_additions(target, with_bulk, period_panel).merge(
        previous[first.KEYS].assign(previous=True), on=first.KEYS, how="left", validate="one_to_one")
    evidence = evidence.loc[evidence.previous.isna()].drop(columns="previous")
    atomic_parquet(output / "bulk_revenue_yoy_evidence.parquet", evidence)
    print(f"New verified revenue YoY target rows: {len(evidence):,}", flush=True)
    patched, _ = apply_additions(sample, {"revenue_yoy": evidence})
    patches, conflicts = first.resolve_supplement_conflicts(list(sources.items()))
    for name, rows in patches:
        history = first.inputs.add_scoped_versions(history, rows, name)
    focus = patched.dt.dt.year.eq(2017)
    result_parts = [first.monthly(patched.loc[focus], history, settings, True, workers)]
    later = patched.loc[~focus & patched.dt.isin(evidence.dt)]
    if not later.empty:
        result_parts.append(first.monthly(later, with_bulk, settings, True, workers))
    changed = pd.concat(result_parts, ignore_index=True)
    baseline = prior.loc[prior.dt.dt.year.between(2017, 2020)].copy()
    result = pd.concat([changed, baseline.loc[~baseline.dt.isin(changed.dt)]], ignore_index=True)
    active = result.relval_synchrony_undervaluation.notna() | result.relval_combined_undervaluation.notna()
    if not (result.loc[active, "operating_valid_quarters"].eq(16).all()
            and result.loc[active, "operating_yoy_observations"].eq(12).all()):
        raise ValueError("Mixed-source valuation changed the fixed history requirement")
    changes = first.changes(baseline, result)
    if changes.loc[changes.model.eq("industry"), ["gained", "lost", "changed"]].to_numpy().any():
        raise ValueError("The mixed-source evidence changed M1")
    atomic_parquet(output / "mixed_2017_changes.parquet", changes)
    atomic_parquet(output / "mixed_2017_diagnostics.parquet", result)
    print(json.dumps({"mixed_source_conflicts": conflicts}), flush=True)
    print(changes.to_string(index=False), flush=True)


def audit_losses(output, history, settings, sample, workers):
    result = pd.read_parquet(output / "monthly_diagnostics.parquet")
    baseline = first.monthly(sample, history, settings, True, workers)
    fields = [*first.KEYS, first.SIGNALS["synchrony"], first.SIGNALS["combined"]]
    before = baseline[fields].rename(columns={first.SIGNALS[model]: model for model in ("synchrony", "combined")})
    joined = result.merge(before, on=first.KEYS, validate="one_to_one")
    losses = []
    for model in ("synchrony", "combined"):
        missing = joined[model].notna() & joined[first.SIGNALS[model]].isna()
        detail = joined.loc[missing, [*first.KEYS, first.REASONS[model], "operating_valid_quarters",
                                     "operating_yoy_observations"]].rename(columns={first.REASONS[model]: "reason"})
        losses.append(detail.assign(model=model))
    records = pd.concat(losses, ignore_index=True)
    atomic_parquet(output / "signal_losses.parquet", records)
    print(records.value_counts(["model", "reason", "operating_valid_quarters", "operating_yoy_observations"]).to_string(),
          flush=True)


def recover_2012_originals(output, history, settings, sample, workers):
    sample = sample.loc[sample.dt.dt.year.eq(2017)].copy()
    targets, observations, original_audit, corrections = annual_companions(sample, workers, target_year=2012)
    _, amendments = official_clock()
    corrected = {key: sorted(set(amendments.get(key, ())) | set(corrections.get(key, ())))
                 for key in amendments.keys() | corrections.keys()}
    direct, audit = quarter_versions(observations, amendments=corrected)
    algebra, interval_audit = interval_versions(observations, amendments=corrected)
    keys = ["corp_code", "scope", "period_end"]
    direct = direct.merge(targets, on=keys, validate="many_to_one")
    algebra = algebra.merge(targets, on=keys, validate="many_to_one")
    atomic_parquet(output / "additional_2012_quarters.parquet", direct)
    atomic_parquet(output / "additional_2012_intervals.parquet", algebra)
    names = ("pl_quarter_versions", "pl_interval_versions", "pl_mixed_2017_quarters", "pl_mixed_2017_intervals",
             "additional_2012_quarters", "additional_2012_intervals")
    sources = [(name, pd.read_parquet(output / f"{name}.parquet").assign(phase2_gap_fill=True)) for name in names]
    patches, conflicts = first.resolve_supplement_conflicts(sources)
    for name, rows in patches:
        history = first.inputs.add_scoped_versions(history, rows, name)
    evidence = pd.read_parquet(output / "bulk_revenue_yoy_evidence.parquet")
    sample, _ = apply_additions(sample, {"revenue_yoy": evidence.loc[evidence.dt.dt.year.eq(2017)]})
    baseline = pd.read_parquet(output / "mixed_2017_diagnostics.parquet")
    baseline = baseline.loc[baseline.dt.dt.year.eq(2017)]
    result = first.monthly(sample, history, settings, True, workers)
    active = result.relval_synchrony_undervaluation.notna() | result.relval_combined_undervaluation.notna()
    if not (result.loc[active, "operating_valid_quarters"].eq(16).all()
            and result.loc[active, "operating_yoy_observations"].eq(12).all()):
        raise ValueError("Additional 2012 original evidence changed the fixed history requirement")
    changes = first.changes(baseline, result)
    atomic_parquet(output / "additional_2012_changes.parquet", changes)
    atomic_parquet(output / "additional_2012_diagnostics.parquet", result)
    print(json.dumps(dict(originals=original_audit, quarters=audit, intervals=interval_audit,
                          conflicts=conflicts, targeted_quarters=len(direct), targeted_intervals=len(algebra))),
          flush=True)
    print(changes.to_string(index=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--reuse-accounts", action="store_true")
    cli.add_argument("--refresh-late", action="store_true", help="Recheck previously unlinked late export dates")
    cli.add_argument("--independent-scope", action="store_true",
                     help="Verify missing scope links from the original ZIP caption and exact official issuer name")
    cli.add_argument("--extract-only", action="store_true")
    cli.add_argument("--companions-only", action="store_true", help="Check mixed 2017 Q4 evidence without valuation")
    cli.add_argument("--apply-focused-supplements", action="store_true",
                     help="Measure mixed 2017 quarters and additional 2017–2020 revenue growth")
    cli.add_argument("--companion-source", type=Path,
                     help="Reuse verified companion evidence from an exact subset of the expanded raw cells")
    cli.add_argument("--audit-losses", action="store_true", help="Recompute the baseline and verify signals that dropped")
    cli.add_argument("--recover-2012-originals", action="store_true", help="Check new local 2012 originals for 2017")
    args = cli.parse_args()
    if args.companions_only:
        filings, amendments = official_clock()
        observations = list(_bulk_observations(args.output / "pl_receipt_accounts.parquet", filings, Counter()))
        sample = pd.read_parquet(LOCAL / "phase1_universe.parquet").iloc[:first.FIXED_ROWS]
        companion_versions(args.output, sample, args.workers, observations, amendments)
        return
    history, settings, sample = working_inputs()
    if args.recover_2012_originals:
        recover_2012_originals(args.output, history, settings, sample, args.workers)
        return
    if args.audit_losses:
        audit_losses(args.output, history, settings, sample, args.workers)
        return
    if args.apply_focused_supplements:
        apply_focused_supplements(args.output, history, settings, sample, args.workers,
                                  companion_source=args.companion_source)
        return
    if not args.reuse_accounts:
        extract(args.output, history, refresh_late=args.refresh_late, independent_scope=args.independent_scope)
    if not args.extract_only:
        evaluate(args.output, history, settings, sample, args.workers)


if __name__ == "__main__":
    main()
