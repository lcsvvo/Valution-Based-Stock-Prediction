"""Extend STEP 38 PIT recovery across all years using existing PL and original files."""

from __future__ import annotations

from src.private_evidence import read_evidence

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from src.analysis import step38_bulk_recovery as bulk
from src.analysis.earnings_synchrony_recovery import KEYS, SIGNALS, verified_period_versions
from src.analysis.step38_second_pass_targets import plan_month
from src.analysis.step38_financial_features import apply_additions, revenue_additions
from src.analysis.step38_recovery_diagnostics import quarterly_pit_coverage
from src.preprocessing.earnings_history_archive_repair import _pointer, local_documents
from src.preprocessing.earnings_history_historical import ARCHIVE_ROOTS, archive_index, atomic_parquet, sessions
from src.preprocessing.earnings_history_interval_recovery import interval_versions
from src.preprocessing.earnings_history_recovery import (
    _bulk_observations, document_observations, original_unit_review_required, quarter_versions,
)
from src.preprocessing.quarterly_history_additions import version_rows
from src.preprocessing.step38_full_historical_collection import CALENDAR
from src.quality.filing_archive import atomic_bytes

SCOPE_RUN = Path("private/step38_bulk_scope_recovery")
OUTPUT = Path("private/step38_full_local_recovery")
PR94 = Path("data/raw/24_dart_additional_collection/archives")
PORTABLE = ["corp_code", "rcept_no", "report_code", "receipt_date", "available_on", "period_end"]
ACCOUNTS = ["operating_income_q", "revenue_q"]
VINTAGE = ["corp_code", "period_end", "scope", "rcept_no", "available_on"]
DOCUMENT_VERSIONS = ("original_quarters", "original_intervals", "mixed_quarters", "mixed_intervals")
STATEMENT_REF = r"^(?:DART/)?(\d{14})(?:@[^#]*)?#([^:]+:[^:]+:\d+):"
# The 2011 original independently agrees with the corrected comparative cells.
# Exact cells that repeat the preceding quarter, verified by an official correction
# and the corresponding XBRL cumulative and standalone contexts.


@lru_cache(maxsize=4)
def bundle(path):
    return ZipFile(path)


def original_job(job):
    source, member, digest, row = job
    if member:
        try:
            body = bundle(source).read(member)
        except (BadZipFile, KeyError, OSError):
            return [], Counter(pr94_archive_member_unavailable=1)
        if hashlib.sha256(body).hexdigest() != digest:
            return [], Counter(pr94_archive_checksum_mismatch=1)
        label = f"DART/{row['rcept_no']}@{source.name}!{member}"
    else:
        body = source
        label = f"DART/{row['rcept_no']}@{source.parent.parent.name}/{source.name}"
    facts, audit = document_observations(body, **row, source_ref=label, use_scoped_basis_declarations=True)
    return facts, audit


def document_jobs(sample, filings):
    listing = bulk.collection_receipts(sample, bulk.COLLECTION)
    fields = [*PORTABLE, "corrected"]
    listing_dates = listing.set_index("rcept_no", drop=False)
    eligible = set(sample.corp_code.dropna())
    last_signal = sample.dt.max().date()
    jobs = {}
    amendments = defaultdict(set)
    # Atomically written ZIPs are usable even if the download batch has not yet published its final ledger.
    roots = (bulk.COLLECTION / "archives/document",)
    for root in roots:
        for path in root.glob("*.zip"):
            receipt = path.stem
            if receipt in listing_dates.index:
                row = listing_dates.loc[receipt]
                if pd.notna(row.report_code):
                    jobs[receipt] = (path, None, None, row[PORTABLE].to_dict())
    for row in listing[fields].itertuples(index=False):
        if row.corrected:
            amendments[row.corp_code, row.period_end.date()].add(row.available_on.date())
    manifest = pd.read_csv(PR94 / "files.csv", dtype=str)
    for row in manifest.loc[manifest.location.eq("git_lfs")].itertuples(index=False):
        filing = filings.get(row.rcept_no)
        if (row.rcept_no in jobs or filing is None or filing.corp_code not in eligible
                or filing.available_on > last_signal):
            continue
        path = PR94 / row.archive
        if path.is_file() and path.stat().st_size > 300:
            jobs[row.rcept_no] = (path, row.member, row.sha256,
                                  {field: getattr(filing, field) for field in PORTABLE})
    return jobs, amendments


def extract_documents(sample, workers):
    filings, amendments = bulk.official_clock()
    jobs, corrections = document_jobs(sample, filings)
    for key, values in amendments.items():
        corrections[key].update(values)
    amendments = {key: sorted(values) for key, values in corrections.items()}
    audit = Counter(standalone=sum(job[1] is None for job in jobs.values()),
                    pr94_nested=sum(job[1] is not None for job in jobs.values()))
    print(f"Local documents selected: {dict(audit)}", flush=True)
    observations = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, (facts, reasons) in enumerate(pool.map(original_job, jobs.values(), chunksize=12), 1):
            observations.extend(facts)
            audit.update(reasons)
            if count % 2000 == 0:
                print(f"Verified original receipt bodies {count:,}/{len(jobs):,}", flush=True)
    return observations, filings, amendments, audit


def convert_documents(output, originals, filings, amendments, audit, prefix="", *, new_receipts=None):
    bulk_audit = Counter()
    corp_codes = {ob.filing.corp_code for ob in originals}
    receipts = {r for r, f in filings.items() if f.corp_code in corp_codes}
    pl = list(_bulk_observations(SCOPE_RUN / "pl_receipt_accounts.parquet", filings, bulk_audit, receipt_subset=receipts))
    base, base_audit = quarter_versions(originals, amendments=amendments)
    intervals, interval_audit = interval_versions(originals, amendments=amendments)
    union = [*originals, *pl]
    combined, mixed_audit = quarter_versions(union, amendments=amendments)
    left = combined.source_ref.str.startswith("DART/", na=False)
    right = combined.prior_source_ref.str.startswith("DART/", na=False)
    rev_left = combined.revenue_source_ref.str.startswith("DART/", na=False)
    rev_right = combined.revenue_prior_source_ref.str.startswith("DART/", na=False)
    mixed = combined[(left.ne(right) & combined.prior_source_ref.notna())
                     | (rev_left.ne(rev_right) & combined.revenue_prior_source_ref.notna())]
    combined_intervals, cross_audit = interval_versions(union, amendments=amendments)
    cross = combined_intervals.interval_evidence.map(lambda value: len({
        operand["reference"].startswith("DART/") for operand in json.loads(value)["operands"]}) == 2).astype(bool)
    cross = combined_intervals.loc[cross]
    results = (base, intervals, mixed, cross)
    if new_receipts is not None:
        results = tuple(uses_receipts(rows, new_receipts) for rows in results)
    for name, rows in zip(DOCUMENT_VERSIONS, results, strict=True):
        atomic_parquet(output / f"{prefix}{name}.parquet", rows)
    checks = dict(originals=audit, pl=bulk_audit, direct=base_audit, original_intervals=interval_audit,
                  mixed=mixed_audit, mixed_intervals=cross_audit,
                  mixed_quarter_versions=len(mixed), mixed_interval_versions=len(cross))
    atomic_bytes(output / f"{prefix}source_audit.json", json.dumps(checks, indent=2).encode())
    print(json.dumps(checks), flush=True)


def uses_receipts(rows, receipts):
    selected = rows.rcept_no.isin(receipts)
    for column in ("prior_rcept_no", "revenue_prior_rcept_no"):
        if column in rows:
            selected |= rows[column].isin(receipts)
    if "interval_evidence" in rows:
        selected |= rows.interval_evidence.map(
            lambda value: isinstance(value, str)
            and any(item["receipt"] in receipts for item in interval_proof_inputs(value))).astype(bool)
    return rows.loc[selected]


def interval_proof_inputs(value):
    proof = json.loads(value)
    return [*proof["operands"], *proof.get("corroborating_operands", [])]


def discordant_printed_scale(amounts, known, field):
    abnormal = np.zeros(len(amounts), dtype=bool)
    for scale in (1_000, 1_000_000, 100_000_000):
        divided = amounts.assign(**{field: amounts[field] / scale})
        abnormal |= divided[field].abs().gt(0) & pd.MultiIndex.from_frame(divided).isin(known)
    return abnormal & ~pd.MultiIndex.from_frame(amounts).isin(known)


def reject_incumbent_unit_conflicts(history, corroboration):
    keys = ["corp_code", "scope", "period_end"]
    audited = history.rcept_no.isin(set(read_evidence("unit_conflict_receipts")))
    count = 0
    for field in ACCOUNTS:
        amounts = history.loc[audited & history[field].notna(), keys + [field]].copy()
        amounts["period_end"] = pd.to_datetime(amounts.period_end).astype("datetime64[ns]")
        known = pd.MultiIndex.from_frame(corroboration[keys + [field]].dropna().drop_duplicates())
        bad = discordant_printed_scale(amounts, known, field)
        history.loc[amounts.index[bad], field] = np.nan
        count += int(bad.sum())
    return count


def review_saved_original_units(sources, corroboration):
    """Quarantine a cached statement when its scale disagrees with linked PL amounts."""
    keys = ["corp_code", "scope", "period_end"]
    refs = ["source_ref", "prior_source_ref", "revenue_source_ref", "revenue_prior_source_ref"]
    lookup = dict(zip(ACCOUNTS, (refs[:2], refs[2:]), strict=True))
    suspect = set(read_evidence("unit_conflict_statements")).copy()

    def statement(values):
        extracted = values.astype("string").str.extract(STATEMENT_REF)
        return extracted[0].str.cat(extracted[1], sep="#")

    for _, rows in sources:
        for field in ACCOUNTS:
            ref = lookup[field][0]
            if ref not in rows:
                continue
            printed = rows[field].notna() & statement(rows[ref]).notna()
            proven = corroboration[keys + [field]].dropna().drop_duplicates()
            known = pd.MultiIndex.from_frame(proven)
            amounts = rows.loc[printed, keys + [field]].copy()
            amounts["period_end"] = pd.to_datetime(amounts.period_end).astype("datetime64[ns]")
            extreme = amounts[field].map(lambda amount: original_unit_review_required(field.removesuffix("_q"), amount))
            bad_scale = discordant_printed_scale(amounts, known, field)
            agreeing = pd.MultiIndex.from_frame(amounts).isin(known)
            suspect.update(statement(rows.loc[amounts.index[~agreeing & (extreme | bad_scale)], ref]).dropna())

    cleaned, audit = [], Counter(statements=len(suspect))
    for label, rows in sources:
        rows = rows.copy()
        audit.setdefault(label, 0)
        for field, columns in lookup.items():
            invalid = pd.Series(False, index=rows.index)
            for ref in columns:
                if ref in rows:
                    invalid |= statement(rows[ref]).isin(suspect)
            if field == "operating_income_q" and "interval_evidence" in rows:
                interval = rows.interval_evidence.dropna().map(lambda value: any(
                    ("amount_krw" in item and original_unit_review_required("operating_income", float(item["amount_krw"])))
                    or any(f"{match[0]}#{match[1]}" in suspect for match in re.findall(
                        STATEMENT_REF, item["reference"])) for item in interval_proof_inputs(value)))
                invalid.loc[interval.index] |= interval
            audit[label] += int((invalid & rows[field].notna()).sum())
            rows.loc[invalid, field] = np.nan
        cleaned.append((label, rows.loc[rows[ACCOUNTS].notna().any(axis=1)]))
    return cleaned, dict(audit), {key.split("#", 1)[0] for key in suspect}


def reject_copied_quarter_values(rows):
    """Remove proven bad cells and saved interval results that depend on those cells."""
    output = rows.copy()
    count = 0
    for issuer, filing_scope, receipt, period, amount, revenue in tuple(read_evidence("copied_quarter_cells")):
        scope = rows.corp_code.eq(issuer) & rows.scope.eq(filing_scope)
        target = scope & rows.period_end.eq(pd.Timestamp(period))
        rejected = target & rows.rcept_no.eq(receipt) & rows.operating_income_q.eq(amount)
        if "interval_evidence" in rows:
            proven = rows.loc[scope, "interval_evidence"].dropna()
            start = (pd.Timestamp(period) - pd.offsets.MonthEnd(3) + pd.Timedelta(days=1)).date().isoformat()
            copied = proven.map(lambda proof: any(
                item["receipt"] == receipt and item.get("end") == period
                and item.get("start") == start and float(item["amount_krw"]) == amount
                for item in interval_proof_inputs(proof)))
            rejected.loc[copied.index] |= copied
        output.loc[rejected, "operating_income_q"] = np.nan
        revenue_receipt = rows.rcept_no
        if "revenue_source_ref" in rows:
            original_receipt = rows.revenue_source_ref.astype("string").str.extract(STATEMENT_REF)[0]
            revenue_receipt = original_receipt.combine_first(revenue_receipt)
        rejected_revenue = target & revenue_receipt.eq(receipt) & rows.revenue_q.eq(revenue)
        output.loc[rejected_revenue, "revenue_q"] = np.nan
        count += int(rejected.sum() + rejected_revenue.sum())
    for issuer, filing_scope, receipt, start, end, amount in tuple(read_evidence("copied_cumulative_cells")):
        scope = rows.corp_code.eq(issuer) & rows.scope.eq(filing_scope)
        period = pd.Timestamp(end)
        if "interval_evidence" in rows:
            proven = rows.loc[scope, "interval_evidence"].dropna()
            copied = proven.map(lambda proof: any(
                item["receipt"] == receipt and item.get("end") == end
                and item.get("start") == start and float(item["amount_krw"]) == amount
                for item in interval_proof_inputs(proof)))
            count += int(output.loc[copied.index[copied], "operating_income_q"].notna().sum())
            output.loc[copied.index[copied], "operating_income_q"] = np.nan
        for field, method, prior in (
            ("operating_income_q", "operating_income_method", "prior_rcept_no"),
            ("revenue_q", "revenue_method", "revenue_prior_rcept_no"),
        ):
            if method in rows and prior in rows:
                derived = rows[method].astype("string").str.endswith("cumulative_difference", na=False)
                copied = scope & derived & (
                    (rows.rcept_no.eq(receipt) & rows.period_end.eq(period))
                    | (rows[prior].eq(receipt) & rows.period_end.eq(period + pd.offsets.MonthEnd(3))))
                count += int(output.loc[copied, field].notna().sum())
                output.loc[copied, field] = np.nan
    return output, count


def collection_delta(output, cutoff, workers):
    """Replay newly arrived ZIPs and their fiscal-year operands without touching the previous run."""
    sample = pd.read_parquet(bulk.LOCAL / "phase1_universe.parquet", columns=["corp_code", "dt"])
    filings, amendments = bulk.official_clock()
    ledger = bulk.collection_receipts(sample, bulk.COLLECTION)
    own = bulk.COLLECTION / "archives/document"
    if cutoff is None:
        # Replay every collected receipt under the current rules, not only the latest arrivals.
        fresh = set(ledger.rcept_no)
    else:
        fresh = {path.stem for path in own.glob("*.zip") if path.stat().st_mtime >= cutoff.timestamp()}
        fresh |= set(ledger.loc[ledger.state.eq("downloaded"), "rcept_no"])
    new = ledger.loc[ledger.rcept_no.isin(fresh) & ledger.report_code.notna()].copy()
    if new.empty:
        raise ValueError("No receipt-verified ZIPs appeared in the selected collection")
    fresh = set(new.rcept_no)
    quarter = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
    end = (new.period_end.dt.to_period("M") + (4 - new.report_code.map(quarter)) * 3)
    related = pd.concat([new[["corp_code"]].assign(fy_end=end + 12 * lag) for lag in (-2, -1, 0, 1, 2)])
    ledger["fy_end"] = ledger.period_end.dt.to_period("M") + (4 - ledger.report_code.map(quarter).fillna(4)).astype(int) * 3
    selected = ledger.merge(related.drop_duplicates(), on=["corp_code", "fy_end"], validate="many_to_one")
    selected = selected.sort_values(["available_on", "rcept_no"], kind="stable")
    for row in ledger.itertuples(index=False):
        if row.corrected:
            key = row.corp_code, row.period_end.date()
            amendments[key] = sorted(set(amendments.get(key, ())) | {row.available_on.date()})
    jobs = []
    for row in selected.dropna(subset="report_code").itertuples(index=False):
        path = Path(row.archive) if pd.notna(row.archive) else own / f"{row.rcept_no}.zip"
        if path.is_file():
            jobs.append((path, None, None, {field: getattr(row, field) for field in PORTABLE}))
    print(f"Completed collection: {len(fresh):,} new receipt candidates, {len(jobs):,} validated paths with operands.",
          flush=True)
    originals = []
    audit = Counter(new_receipt_candidates=len(fresh), final_batch_receipts=int(new.state.eq("downloaded").sum()),
                    standalone=len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (facts, counters) in enumerate(pool.map(original_job, jobs, chunksize=12), 1):
            originals.extend(facts)
            audit.update(counters)
            if i % 2000 == 0:
                print(f"Checked {i:,}/{len(jobs):,} collection ZIPs.", flush=True)
    # The bulk reader also needs the independent prior-period ledger to verify comparative periods.
    convert_documents(output, originals, filings, amendments, audit, new_receipts=None if cutoff is None else fresh)


def early_receipt_clock(filings, amendments, ledger):
    """Resolve matching early receipts against a KRX calendar that starts before the sample."""
    days = sessions(CALENDAR)
    updated = {}
    for receipt, filing in filings.items():
        if filing.receipt_date.year >= 2014:
            continue
        received = pd.Timestamp(filing.receipt_date)
        position = days.searchsorted(received, side="right")
        if days[0] <= received and position < len(days):
            updated[receipt] = replace(filing, available_on=days[position].date())
    if not updated:
        return amendments
    # Avoid assigning an early correction when several receipts shared the
    # artificial first-day clock in the old official ledger.
    explicit = pd.read_parquet(bulk.LEDGER, columns=["rcept_no", "amend_may_change_numbers"])
    records = explicit.loc[explicit.amend_may_change_numbers.eq(True), "rcept_no"]
    changed = defaultdict(set)
    for receipt in records:
        if receipt in filings:
            f = updated.get(receipt, filings[receipt])
            changed[f.corp_code, f.period_end].add(f.available_on)
    amendments = {key: set(values) for key, values in changed.items()}
    for row in ledger.itertuples(index=False):
        if row.corrected:
            amendments.setdefault((row.corp_code, row.period_end.date()), set()).add(row.available_on.date())
    filings.update(updated)
    return {key: sorted(values) for key, values in amendments.items()}


def annual_receipt_dates(filings, ledger, corp_codes):
    """Find the first listed receipt for each evidenced annual period."""
    annual = defaultdict(dict)
    official = ((f.corp_code, f.period_end, f.receipt_date) for f in filings.values()
                if f.report_code == "11011" and f.corp_code in corp_codes)
    collected = ((row.corp_code, row.period_end.date(), row.receipt_date.date())
                 for row in ledger.loc[ledger.kind.eq("annual") & ledger.corp_code.isin(corp_codes)].itertuples(index=False))
    for group in (official, collected):
        for corp, end, received in group:
            annual[corp][end] = min(received, annual[corp].get(end, received))
    return annual


def focused_q4(output, workers, *, pooled=False):
    """Check 2012 and 2013 Q4 with dated comparisons and exact account evidence."""
    targets = pd.read_parquet(OUTPUT / "remaining_quarter_targets.parquet")
    targets = targets.loc[targets.first_needed_on.lt("2018-01-01")]
    if not pooled:
        targets = targets.loc[targets.fiscal_quarter.eq(4) & targets.period_end.dt.year.isin([2012, 2013])]
    keys = ["corp_code", "period_end", "scope"]
    needed = targets[keys].drop_duplicates()
    sample = pd.read_parquet(bulk.LOCAL / "phase1_universe.parquet", columns=["corp_code", "dt"])
    filings, amendments = bulk.official_clock()
    ledger = bulk.collection_receipts(sample.loc[sample.dt.dt.year.between(2014, 2017)], bulk.COLLECTION)
    ledger = ledger.loc[ledger.corp_code.isin(needed.corp_code)].copy()
    amendments = early_receipt_clock(filings, amendments, ledger)
    official_matches = {row.rcept_no: f.report_code for row in ledger.itertuples(index=False)
                        if (f := filings.get(row.rcept_no)) is not None
                        and (f.corp_code, f.period_end, f.receipt_date) ==
                        (row.corp_code, row.period_end.date(), row.receipt_date.date())}
    verified = ledger.rcept_no.map(official_matches)
    ledger["report_code"] = verified.combine_first(ledger.report_code)
    pairs = []
    for lag in (0, 12, 24):
        for position in range(1, 5):
            month = targets.period_end.dt.to_period("M") + lag + 3 * (position - targets.fiscal_quarter)
            pairs.append(targets[["corp_code"]].assign(period_end=month.dt.to_timestamp(how="end").dt.normalize()))
    matches = pd.concat(pairs, ignore_index=True).drop_duplicates()
    available = ledger.merge(matches, on=["corp_code", "period_end"], validate="many_to_one")
    local = {row.rcept_no: Path(row.archive) for row in available.dropna(subset=["archive", "report_code"])
             .itertuples(index=False) if Path(row.archive).is_file()}
    roster = [(f.rcept_no, f.corp_code, pd.Timestamp(f.period_end), f.available_on) for f in filings.values()
              if f.available_on.year <= 2017]
    related = pd.DataFrame(roster, columns=["rcept_no", "corp_code", "period_end", "available_on"]).merge(
        matches, on=["corp_code", "period_end"], validate="many_to_one")
    local.update(archive_index((Path(p) for p in ARCHIVE_ROOTS), set(related.rcept_no) - set(local),
                               require_document_member=True))
    nested = []
    if pooled:
        remaining = set(related.rcept_no) | set(available.rcept_no)
        materialized, _, _, _ = local_documents(Path.cwd(), remaining - set(local))
        local.update(materialized)
        manifest = pd.read_csv(PR94 / "files.csv", dtype=str)
        for row in manifest.loc[manifest.location.eq("git_lfs") & manifest.rcept_no.isin(remaining - set(local))
                                ].itertuples(index=False):
            path = PR94 / row.archive
            if path.is_file() and path.stat().st_size > 300:
                nested.append((row.rcept_no, path, row.member, row.sha256))
    jobs = []
    listed = available.set_index("rcept_no")
    annual = annual_receipt_dates(filings, ledger, set(needed.corp_code))
    candidates = [(receipt, path, None, None) for receipt, path in local.items()] + nested
    for receipt, path, member, digest in candidates:
        filing = filings.get(receipt)
        row = (listed.loc[receipt].to_dict() | {"rcept_no": receipt} if receipt in listed.index else
               {field: getattr(filing, field) for field in PORTABLE})
        payload = {field: row[field] for field in PORTABLE}
        received = pd.Timestamp(row["receipt_date"]).date()
        payload["earlier_annual_ends"] = tuple(end for end, filed in annual[row["corp_code"]].items()
                                               if filed < received)
        jobs.append((path, member, digest, payload))
    label = "pooled_cache_quarters" if pooled else "early_q4_interim"
    print(f"{label}: {len(needed):,} issuer-period scopes; {len(jobs):,} local filings for reconciliation.",
          flush=True)
    obs = []
    document_audit = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (facts, counters) in enumerate(pool.map(original_job, jobs, chunksize=12), 1):
            obs.extend(facts)
            document_audit.update(counters)
            if i % 3000 == 0:
                print(f"Checked {i:,}/{len(jobs):,} early fiscal-year ZIPs.", flush=True)
    obs.extend(_bulk_observations(SCOPE_RUN / "pl_receipt_accounts.parquet", filings, Counter(),
                                  receipt_subset=set(related.rcept_no)))
    intervals, audit = interval_versions(obs, amendments=amendments, allow_late_q4=True)
    direct, conversion = quarter_versions(obs, amendments=amendments)
    audit.update({f"standard_{name}": value for name, value in conversion.items()})
    quarters = pd.concat([direct, intervals], ignore_index=True)
    quarters = quarters.merge(needed, on=keys, validate="many_to_one")
    expanded_refs = {ob.reference for ob in obs if ob.target_quarter == 4 and ob.source != "bulk"
                     and ob.filing.quarter < 4}
    included = quarters.source_ref.isin(expanded_refs) | quarters.prior_source_ref.isin(expanded_refs)
    derivation = quarters.interval_evidence.dropna().map(
        lambda value: any(item["reference"] in expanded_refs for item in interval_proof_inputs(value)))
    included.loc[derivation.index] |= derivation
    quarters["uses_interim_annual_comparison"] = included
    atomic_parquet(output / f"{label}.parquet", quarters)
    report = dict(audit, documents=dict(document_audit), accepted_target_versions=len(quarters),
                  used_interim_annual_comparison=int(included.sum()))
    atomic_bytes(output / f"{label}.json", json.dumps(report).encode())
    print(json.dumps(report), flush=True)


def external_originals(output, workers):
    """Recheck every ledger body stored outside the collector's main cache."""
    sample = pd.read_parquet(bulk.LOCAL / "phase1_universe.parquet", columns=["corp_code", "dt"])
    ledger = bulk.collection_receipts(sample, bulk.COLLECTION)
    filings, amendments = bulk.official_clock()
    amendments = early_receipt_clock(filings, amendments, ledger)
    own = (bulk.COLLECTION / "archives/document").resolve()
    jobs = []
    for row in ledger.dropna(subset="archive").itertuples(index=False):
        path = Path(row.archive).resolve()
        if path.is_relative_to(own) or not path.is_file():
            continue
        filing = filings.get(row.rcept_no)
        payload = {field: getattr(row, field) for field in PORTABLE}
        if filing and (filing.corp_code, filing.receipt_date, filing.period_end) == (
                row.corp_code, row.receipt_date.date(), row.period_end.date()):
            payload["report_code"] = filing.report_code
        if pd.notna(payload["report_code"]):
            jobs.append((path, None, None, payload))
    print(f"External archives: {len(jobs):,} available receipt bodies.", flush=True)
    obs, audit = [], Counter(standalone=len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (facts, counters) in enumerate(pool.map(original_job, jobs, chunksize=12), 1):
            obs.extend(facts)
            audit.update(counters)
            if i % 2000 == 0:
                print(f"Checked {i:,}/{len(jobs):,} external ZIPs.", flush=True)
    convert_documents(output, obs, filings, amendments, audit, prefix="external_")


def extend_history(history, sources):
    """Keep exact incumbent values and admit only evidence that adds a new value or availability."""
    if not sources:
        return history, {}, {}
    append = []
    incumbent = history.loc[verified_period_versions(history) & history.currency.eq("KRW")
                            & history.scope.isin(["CFS", "OFS"])
                            & history.max_input_available_date.le(history.available_on)]
    keys = VINTAGE[:-1]
    invalidation = {"operating_income_q": "invalid_from", "revenue_q": "revenue_invalid_from"}
    blocked = Counter()
    for label, rows in sources:
        rows = rows.copy()
        for field in ACCOUNTS:
            values = rows.loc[rows[field].notna(), [*VINTAGE, field]]
            old = incumbent.loc[incumbent[field].notna(), [*VINTAGE, field]].drop_duplicates()
            repeated = pd.MultiIndex.from_frame(values).isin(pd.MultiIndex.from_frame(old))
            conflict = pd.Series(False, index=values.index)
            if len(values):
                stop = invalidation[field]
                columns = [*keys, "available_on", field] + ([stop] if stop in incumbent else [])
                known = incumbent.loc[incumbent[field].notna(), columns].rename(
                    columns={"available_on": "known_on", field: "known_value", stop: "known_until"})
                if "known_until" not in known:
                    known["known_until"] = pd.NaT
                pairs = values.rename_axis("row").reset_index().merge(known, on=keys, how="inner")
                # Only versions in force on the candidate's availability date can contradict it. A later
                # correction legitimately replaces an older value once the older vintage is invalidated.
                in_force = pairs.known_on.le(pairs.available_on) & (
                    pairs.known_until.isna() | pairs.known_until.gt(pairs.available_on))
                differs = ~np.isclose(pairs.known_value.astype(float), pairs[field].astype(float), rtol=1e-9, atol=1)
                conflict.loc[pairs.loc[in_force & differs, "row"].unique()] = True
            blocked[f"incumbent_disagreement_{field}"] += int(conflict.sum())
            rows.loc[values.index[repeated | conflict.to_numpy()], field] = float("nan")
        append.append((label, rows.loc[rows[ACCOUNTS].notna().any(axis=1)].assign(phase2_gap_fill=True)))
    patches, conflicts = bulk.first.resolve_supplement_conflicts(append)
    counts = {}
    for label, rows in patches:
        updated = bulk.first.inputs.add_scoped_versions(history, rows, label)
        counts[label] = bulk.first.added_history(history, updated, label)[0]
        history = updated
    return history, counts, conflicts | blocked


def first_bulk_history(history):
    names = ("pl_quarter_versions", "pl_interval_versions", "pl_mixed_2017_quarters",
             "pl_mixed_2017_intervals", "additional_2012_quarters", "additional_2012_intervals")
    sources = [(name, pd.read_parquet((SCOPE_RUN if i < 2 else bulk.OUTPUT) / f"{name}.parquet")
                .assign(phase2_gap_fill=True)) for i, name in enumerate(names)]
    patches, _ = bulk.first.resolve_supplement_conflicts(sources)
    for label, rows in patches:
        history = bulk.first.inputs.add_scoped_versions(history, rows, label)
    return history


def official_metadata(rows, filings):
    clocks = pd.DataFrame([vars(entry) | {"fiscal_quarter_official": entry.quarter} for entry in filings.values()])
    clocks = clocks[["corp_code", "rcept_no", "report_code", "period_end", "receipt_date", "available_on",
                     "fiscal_quarter_official"]].rename(columns={"available_on": "official_available"})
    exact = ["corp_code", "rcept_no", "report_code", "period_end", "receipt_date"]
    for col in ("period_end", "receipt_date", "official_available"):
        clocks[col] = pd.to_datetime(clocks[col])
    rows = rows.merge(clocks, on=exact, validate="many_to_one")
    rows["available_on"] = rows[["available_on", "official_available"]].max(axis=1)
    return rows.assign(fiscal_quarter=rows.fiscal_quarter_official, ordering_end=rows.period_end, currency="KRW",
                       version_verified=True)


def baseline_team_sources(history, filings):
    first = bulk.first
    early = pd.read_parquet(first.inputs.PRE2014)
    clock = history.loc[verified_period_versions(history), ["corp_code", "rcept_no", "receipt_date", "fiscal_quarter"]]
    clock = clock.drop_duplicates().drop_duplicates(["corp_code", "rcept_no", "receipt_date"], keep=False)
    # PR #53 introduced the original archive method. PR #63 published its verified account deliverable.
    pr63 = first.inputs.pre2014_versions(early, verify_quarter=True, report_quarters=clock)
    team_path = bulk.LOCAL.parent / "step38_inputs" / first.TEAM_HISTORY
    pr114 = version_rows(team_path if team_path.is_file() else first.TEAM_HISTORY, scoped_history=True)
    pr94_root = Path("data/processed/24_dart_additional_collection/integration")
    pr94 = pd.read_parquet(pr94_root / "step19_receipt_version_supplement.parquet")
    proof = pd.read_parquet(pr94_root / "recovery_evidence.parquet")
    proof = proof.loc[proof.variable.isin(ACCOUNTS)].copy()
    proof["source_available_on"] = pd.to_datetime(proof.source_available_on, errors="coerce")
    proof["proven"] = (proof.currency.eq("KRW") & proof.scope.eq(proof.source_scope)
                       & proof.source_available_on.le(proof.financial_available_on)
                       & proof.source_receipt.str.fullmatch(r"\d{14}", na=False))
    proof = proof.groupby(["corp_code", "receipt", "scope", "period_end", "variable"], as_index=False).proven.all()
    proof = proof.rename(columns={"receipt": "rcept_no"})
    join = ["corp_code", "rcept_no", "scope", "period_end"]
    for field in ACCOUNTS:
        approved = proof.loc[proof.variable.eq(field) & proof.proven, join]
        pr94[field] = pr94[field].where(pd.MultiIndex.from_frame(pr94[join]).isin(pd.MultiIndex.from_frame(approved)))
    pr94 = official_metadata(pr94.loc[pr94[ACCOUNTS].notna().any(axis=1)], filings)
    pr94["max_input_available_date"] = pr94.max_recovery_input_available_on
    results = [("PR53_63", pr63), ("PR114", pr114), ("PR94_receipt_evidence", pr94)]
    for stage in ("35_delisted_dart_financial_recovery", "36_delisted_dart_api_recovery"):
        path = Path("data/processed") / stage / "financial_quarters.parquet"
        if pointer := _pointer(path):
            digest, size = pointer
            local = Path("private/step38_inputs") / path
            obj = Path(".git/lfs/objects") / digest[:2] / digest[2:4] / digest
            path = next((p for p in (local, obj) if p.is_file() and p.stat().st_size == size
                         and first.inputs.sha256(p) == digest), None)
        if path is None or not path.is_file():
            print(f"PR #115 source unavailable: {stage}", flush=True)
            continue
        rows = pd.read_parquet(path)
        for field in ACCOUNTS:
            rows[field] = rows[field].where(rows[f"source_{field}"].notna())
        rows = official_metadata(rows.loc[rows[ACCOUNTS].notna().any(axis=1)], filings)
        rows["max_input_available_date"] = rows.available_on
        results.append((f"PR115_{stage[:2]}", rows))
    return results


def previous_results():
    sample_history, settings, sample = bulk.working_inputs()
    revenues = pd.read_parquet(SCOPE_RUN / "bulk_revenue_yoy_evidence.parquet")
    sample, _ = apply_additions(sample, {"revenue_yoy": revenues})
    prior = pd.read_parquet(SCOPE_RUN / "monthly_diagnostics.parquet")
    focus = pd.read_parquet(SCOPE_RUN / "mixed_2017_diagnostics.parquet")
    prior = pd.concat([prior.loc[~prior.dt.dt.year.between(2017, 2020)], focus], ignore_index=True)
    return first_bulk_history(sample_history), settings, sample, prior


def local_companions(output, workers):
    """Include original filings around remaining near-complete fiscal windows in every year."""
    history, _, sample, prior = previous_results()
    filings, amendments = bulk.official_clock()
    near = prior.loc[prior.operating_valid_quarters.between(13, 15), KEYS]
    candidate = near.merge(sample[KEYS + ["corp_code"]], on=KEYS, validate="one_to_one").dropna(subset="corp_code")
    matches = []
    for _, month in candidate.groupby("dt", sort=True):
        missing, _, _ = plan_month(history, month, min_known=13)
        matches.append(missing)
    needs = pd.concat(matches, ignore_index=True)
    keys = ["corp_code", "period_end", "fiscal_quarter"]
    needs = needs.groupby(keys, as_index=False).dt.max()
    reports = []
    for lag in (0, 12, 24):
        for quarter in range(1, 5):
            shift = (quarter - needs.fiscal_quarter) * 3 + lag
            report_period = (needs.period_end.dt.to_period("M") + shift).dt.to_timestamp(how="end").dt.normalize()
            reports.append(needs[["corp_code", "dt"]].assign(period_end=report_period, quarter=quarter))
    reports = pd.concat(reports, ignore_index=True).groupby(["corp_code", "period_end", "quarter"], as_index=False).dt.max()
    candidates = pd.DataFrame(
        [(f.rcept_no, f.corp_code, f.period_end, f.quarter, f.available_on) for f in filings.values()],
        columns=["rcept_no", "corp_code", "period_end", "quarter", "available_on"])
    candidates["period_end"] = pd.to_datetime(candidates.period_end)
    candidates["available_on"] = pd.to_datetime(candidates.available_on)
    matches = candidates.merge(reports, on=["corp_code", "period_end", "quarter"], validate="many_to_one")
    candidates = set(matches.loc[matches.available_on.le(matches.dt), "rcept_no"])
    existing = set(path.stem for path in (bulk.COLLECTION / "archives/document").glob("*.zip"))
    team = pd.read_csv(PR94 / "files.csv", dtype=str)
    existing.update(team.loc[team.location.eq("git_lfs"), "rcept_no"])
    roots = tuple(Path(p) for p in ARCHIVE_ROOTS) + (Path("private/pr103_finance_key2_documents"),)
    available = archive_index(roots, candidates - existing, require_document_member=True)
    print(f"Additional local companion candidates: {len(candidates - existing):,}; verified archive members: "
          f"{len(available):,}", flush=True)
    jobs = [(path, None, None, {field: getattr(filings[receipt], field) for field in PORTABLE})
            for receipt, path in available.items()]
    observations = []
    audit = Counter(standalone=len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for facts, counters in pool.map(original_job, jobs, chunksize=12):
            observations.extend(facts)
            audit.update(counters)
    convert_documents(output, observations, filings, amendments, audit, prefix="companion_")


def revenue_evidence(history, proposed, sample, *, issuers=None, recheck=None):
    root = Path("private/step38_inputs")
    locations = sorted(root.glob(bulk.first.inputs.PANEL_GLOB))
    periods = pd.concat([pd.read_parquet(path, columns=[*KEYS, "period_end"]) for path in locations], ignore_index=True)
    target = sample.loc[sample.revenue_yoy.isna() & sample.corp_code.notna()]
    if issuers is not None:
        target = target.loc[target.corp_code.isin(issuers)]
    previous = revenue_additions(target, history, periods)
    if recheck is not None:
        previous = previous.loc[~pd.MultiIndex.from_frame(previous[KEYS]).isin(recheck)]
    additions = revenue_additions(target, proposed, periods)
    return additions.merge(previous[KEYS], how="left", indicator=True, on=KEYS, validate="one_to_one").loc[
        lambda rows: rows._merge.eq("left_only")].drop(columns="_merge")


def year_metrics(diagnostics, sample, stage):
    rows = diagnostics.merge(sample[KEYS + ["revenue_yoy"]], on=KEYS, validate="one_to_one")
    values = dict(
        operating_raw_missing_rate=1 - rows.operating_union_valid_quarters.fillna(0) / 16,
        operating_16_quarters_rate=rows.operating_valid_quarters.eq(16) & rows.operating_yoy_observations.eq(12),
        revenue_yoy_missing_rate=rows.revenue_yoy.isna(),
        m3_missing_rate=rows[SIGNALS["synchrony"]].isna(),
        m4_missing_rate=rows[SIGNALS["combined"]].isna(),
    )
    report = rows.assign(**values).groupby(rows.dt.dt.year)[list(values)].mean()
    report.loc["all"] = pd.DataFrame(values).mean()
    for label, field in (("m3", "synchrony"), ("m4", "combined")):
        count = rows[SIGNALS[field]].isna().groupby(rows.dt.dt.year).sum()
        count.loc["all"] = count.sum()
        report[f"{label}_missing_rows"] = count
    return report.rename_axis("year").reset_index().assign(stage=stage, year=lambda rows: rows.year.astype(str))


def pl_coverage(sample, baseline):
    """Compare the PL financial-period footprint to quarters required by the frozen anchors."""
    cells = pd.read_parquet(SCOPE_RUN / "pl_receipt_accounts.parquet",
                            columns=["corp_code", "period_end", "fs_div", "normalized_account", "value_role"])
    actual = cells.loc[cells.corp_code.isin(sample.corp_code)].copy()
    actual["year"] = pd.to_datetime(actual.period_end).dt.year
    actual["period_end"] = pd.to_datetime(actual.period_end)
    actual = actual.rename(columns={"normalized_account": "metric"})
    anchors = baseline[KEYS + ["operating_history_end"]].merge(sample[KEYS + ["corp_code"]], on=KEYS,
                                                              validate="one_to_one")
    anchors = anchors[["corp_code", "operating_history_end"]].dropna().drop_duplicates()
    anchors = anchors.loc[anchors.operating_history_end.dt.is_quarter_end]
    required = pd.concat([anchors.assign(period_end=anchors.operating_history_end - pd.offsets.QuarterEnd(i))
                          for i in range(16)], ignore_index=True)[["corp_code", "period_end"]].drop_duplicates()
    required["year"] = required.period_end.dt.year
    amounts = actual[["corp_code", "period_end", "year", "metric"]].drop_duplicates()
    count = amounts.groupby(["year", "metric"]).size().rename("corp_quarters_in_pl")
    overlap = amounts.merge(required, on=["corp_code", "period_end", "year"], validate="many_to_one")
    on_sample = overlap.groupby(["year", "metric"]).size().rename("required_corp_quarters_in_pl")
    current = actual.loc[actual.value_role.eq("current"), ["corp_code", "period_end", "year", "metric"]].drop_duplicates()
    current = current.groupby(["year", "metric"]).size().rename("current_corp_quarters_in_pl")
    total = required.groupby("year").size().rename("required_corp_quarters")
    return (pd.concat([count, current, on_sample], axis=1).reset_index().merge(total, on="year", how="outer")
            .fillna({"corp_quarters_in_pl": 0, "current_corp_quarters_in_pl": 0, "required_corp_quarters_in_pl": 0}))


def residual_quarters(history, sample, diagnostics, filings, *, version_policy="direct_first"):
    minimum = diagnostics.loc[diagnostics.operating_valid_quarters.between(1, 15), KEYS]
    candidates = minimum.merge(sample[KEYS + ["corp_code"]], on=KEYS, validate="one_to_one").dropna(subset="corp_code")
    groups = []
    for _, month in candidates.groupby("dt", sort=True):
        missing, _, _ = plan_month(history, month, min_known=1, earliest=None, version_policy=version_policy)
        if not missing.empty:
            groups.append(missing)
    fields = ["corp_code", "scope", "period_end", "fiscal_quarter"]
    if not groups:
        return pd.DataFrame(columns=[*fields, "first_needed_on", "last_needed_on", "signal_months",
                                     "fewest_missing", "exact_receipts", "local_exact_originals",
                                     "document_unavailable", "candidate_receipt", "collection_status"])
    wanted = pd.concat(groups, ignore_index=True).groupby(fields, as_index=False).agg(
        first_needed_on=("dt", "min"), last_needed_on=("dt", "max"),
        signal_months=("dt", "nunique"), fewest_missing=("missing", "min"))
    listing = bulk.collection_receipts(sample, bulk.COLLECTION)
    paths = set(Path(bulk.COLLECTION / "archives/document").glob("*.zip"))
    local = set(path.stem for path in paths) | {row.rcept_no for row in listing.dropna(subset="archive")
                                               .itertuples(index=False) if Path(row.archive).is_file()}
    unavailable = set(listing.loc[listing.state.str.startswith("document_status_"), "rcept_no"])
    roster = pd.DataFrame(
        [(f.corp_code, f.period_end, f.quarter, f.rcept_no, f.available_on) for f in filings.values()],
        columns=["corp_code", "period_end", "fiscal_quarter", "rcept_no", "available_on"])
    roster.period_end = pd.to_datetime(roster.period_end)
    roster.available_on = pd.to_datetime(roster.available_on)
    rows = listing.dropna(subset="report_code").copy()
    rows["fiscal_quarter"] = rows.report_code.map({"11013": 1, "11012": 2, "11014": 3, "11011": 4})
    identity = ["rcept_no", "corp_code", "period_end", "fiscal_quarter"]
    roster = pd.concat([roster, rows[roster.columns]], ignore_index=True).drop_duplicates(identity, keep="last")
    roster = roster.loc[~roster.rcept_no.duplicated(keep=False)]
    seen = wanted[fields + ["last_needed_on"]].merge(roster, on=["corp_code", "period_end", "fiscal_quarter"])
    seen = seen.loc[seen.available_on.le(seen.last_needed_on)].copy()
    team = pd.read_csv(PR94 / "files.csv", dtype=str)
    eligible_team = team.loc[team.location.eq("git_lfs") & team.rcept_no.isin(seen.rcept_no)]
    for archive, parts in eligible_team.groupby("archive"):
        path = PR94 / archive
        if path.is_file() and _pointer(path) is None:
            try:
                names = set(bundle(path).namelist())
            except (BadZipFile, OSError):
                continue
            local.update(parts.loc[parts.member.isin(names), "rcept_no"])
    roots = tuple(Path(p) for p in ARCHIVE_ROOTS) + (Path("private/pr103_finance_key2_documents"),)
    local.update(archive_index(roots, set(seen.rcept_no) - local, require_document_member=True))
    seen["local"] = seen.rcept_no.isin(local)
    seen["unavailable"] = ~seen.local & seen.rcept_no.isin(unavailable)
    seen["candidate_receipt"] = seen.rcept_no.where(~seen.local & ~seen.unavailable)
    matched = seen.groupby(fields, as_index=False).agg(
        exact_receipts=("rcept_no", "nunique"), local_exact_originals=("local", "sum"),
        document_unavailable=("unavailable", "sum"), candidate_receipt=("candidate_receipt", "min"))
    wanted = wanted.merge(matched, how="left", on=fields, validate="one_to_one")
    counts = ["exact_receipts", "local_exact_originals", "document_unavailable"]
    wanted[counts] = wanted[counts].fillna(0).astype(int)
    wanted["collection_status"] = "exact_receipt_not_mapped"
    wanted.loc[wanted.document_unavailable.gt(0), "collection_status"] = "document_unavailable"
    wanted.loc[wanted.candidate_receipt.notna(), "collection_status"] = "exact_original_not_in_collection_cache"
    wanted.loc[wanted.local_exact_originals.gt(0), "collection_status"] = "local_original_needs_account_or_operand_review"
    return wanted.sort_values(["fewest_missing", "signal_months", "period_end"], ascending=[True, False, True])


LOSS_LABEL = r":[^:#]*영업손실(?:\((?:영업)?이익\))?$"


def correct_loss_label_signs(rows):
    """Restore the sign of operating amounts read from loss-first labels before the parser fix.

    A direct cell under a pure '영업손실' label printed as a positive amount is a loss. Values
    derived from such a cell are dropped instead of re-derived, so no difference is guessed.
    """
    if "operating_income_q" not in rows or "source_ref" not in rows:
        return rows, 0
    rows = rows.copy()
    current = rows.source_ref.astype("string").str.contains(LOSS_LABEL, regex=True, na=False)
    prior = rows.get("prior_source_ref", pd.Series(pd.NA, index=rows.index)).astype("string")
    prior = prior.str.contains(LOSS_LABEL, regex=True, na=False)
    derived = rows.get("prior_rcept_no", pd.Series(pd.NA, index=rows.index)).notna() | prior
    flip = current & ~derived & rows.operating_income_q.gt(0)
    drop = (current | prior) & derived
    rows.loc[flip, "operating_income_q"] = -rows.loc[flip, "operating_income_q"]
    rows.loc[drop, "operating_income_q"] = np.nan
    return rows, int(flip.sum() + drop.sum())


def saved_document_sources(output):
    return [(prefix + name, pd.read_parquet(output / f"{prefix}{name}.parquet"))
            for name in DOCUMENT_VERSIONS for prefix in ("", "companion_")
            if (output / f"{prefix}{name}.parquet").is_file()]


def hold_expired_2012_annual_operands(sources, filings, amendments):
    """Recheck older cached 2012 Q4 derivations against the actual annual receipt clock."""
    methods = {"cumulative_difference_restated_9m", "cumulative_difference_definition_invariant"}
    count = 0
    for _, rows in sources:
        if "operating_income_method" not in rows:
            continue
        affected = rows.operating_income_method.isin(methods) & rows.operating_income_q.notna()
        for row in rows.loc[affected, ["corp_code", "rcept_no", "period_end", "available_on"]].itertuples():
            filing = filings.get(row.rcept_no)
            end = row.period_end.date()
            if filing is None or (filing.corp_code, filing.period_end) != (row.corp_code, end):
                continue
            days = amendments.get((row.corp_code, end), ())
            index = bisect_right(days, filing.available_on)
            if index < len(days) and days[index] <= row.available_on.date():
                rows.loc[row.Index, "operating_income_q"] = np.nan
                count += 1
    return count


def gap_cohorts(before, after):
    columns = [*KEYS, "operating_valid_quarters", "operating_yoy_observations",
               SIGNALS["synchrony"], SIGNALS["combined"]]
    paired = before[columns].merge(after[columns], on=KEYS, how="outer", indicator=True,
                                   suffixes=("_before", "_after"), validate="one_to_one")
    if not paired._merge.eq("both").all():
        raise ValueError("Completion delta changed the fixed sample")
    for stage in ("before", "after"):
        missing = 16 - paired[f"operating_valid_quarters_{stage}"].fillna(0).astype(int)
        paired[f"gaps_{stage}"] = missing.clip(upper=4).astype(str).replace("4", "4+")
    paired["new_16_with_yoy"] = (paired.operating_valid_quarters_after.eq(16)
                                  & paired.operating_yoy_observations_after.eq(12)
                                  & ~(paired.operating_valid_quarters_before.eq(16)
                                      & paired.operating_yoy_observations_before.eq(12)))
    return (paired.assign(year=paired.dt.dt.year).groupby(["year", "gaps_before", "gaps_after"], as_index=False)
            .agg(rows=("dt", "size"), new_16_with_yoy=("new_16_with_yoy", "sum")))


def revalidate_2012_derivations(sources, sample, workers):
    """Replay only the operands that need exact per-cell 2012 definition proof."""
    keys = ["corp_code", "period_end", "scope"]
    suspect = []
    receipts = set()
    for _, rows in sources:
        derived = rows.period_end.dt.year.eq(2012) & rows.operating_income_method.notna() & ~rows[
            "operating_income_method"].isin(["direct", "comparative_direct"])
        selected = rows.loc[derived & rows.operating_income_q.notna()]
        suspect.append(selected[keys])
        receipts.update(selected.rcept_no.dropna())
        if "prior_rcept_no" in selected:
            receipts.update(selected.prior_rcept_no.dropna())
        if "interval_evidence" in selected:
            receipts.update(item["receipt"] for value in selected.interval_evidence.dropna()
                            for item in interval_proof_inputs(value))
        rows.loc[derived, "operating_income_q"] = float("nan")
    if not receipts:
        return []
    targets = pd.concat(suspect, ignore_index=True).drop_duplicates()
    filings, amendments = bulk.official_clock()
    ledger = bulk.collection_receipts(sample, bulk.COLLECTION)
    amendments = early_receipt_clock(filings, amendments, ledger)
    annual = annual_receipt_dates(filings, ledger, set(targets.corp_code))
    local = {row.rcept_no: Path(row.archive) for row in ledger.dropna(subset="archive").itertuples(index=False)
             if row.rcept_no in receipts and Path(row.archive).is_file()}
    paths = tuple(Path(p) for p in ARCHIVE_ROOTS)
    local.update(archive_index(paths, receipts - set(local), require_document_member=True))
    listed = ledger.set_index("rcept_no")
    jobs = []
    for receipt, path in local.items():
        if receipt in listed.index:
            row = listed.loc[receipt].to_dict() | {"rcept_no": receipt}
        elif filing := filings.get(receipt):
            row = {field: getattr(filing, field) for field in PORTABLE}
        else:
            continue
        if pd.notna(row["report_code"]):
            payload = {field: row[field] for field in PORTABLE}
            received = pd.Timestamp(row["receipt_date"]).date()
            payload["earlier_annual_ends"] = tuple(end for end, filed in annual[row["corp_code"]].items()
                                                   if filed < received)
            jobs.append((path, None, None, payload))
    observations = list(_bulk_observations(SCOPE_RUN / "pl_receipt_accounts.parquet", filings, Counter(),
                                          receipt_subset=receipts))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for facts, _ in pool.map(original_job, jobs, chunksize=8):
            observations.extend(facts)
    direct, _ = quarter_versions(observations, amendments=amendments)
    intervals, _ = interval_versions(observations, amendments=amendments)
    print(f"Exact 2012 definition recheck: {len(jobs):,} originals for {len(targets):,} derived quarter scopes.",
          flush=True)
    return [(label, rows.merge(targets, on=keys, validate="many_to_one"))
            for label, rows in (("verified_2012_quarters", direct), ("verified_2012_intervals", intervals))]


def strict_roe_complements(sample, filings):
    root = Path("data/processed/32_metric_gap_recovery/roe")
    fields = [*KEYS, "roe_verified_ratio_recovered", "issuer_timing_ok", "roe_tier", "roe_definition",
              "scope_used", "rcept_no", "period_end", "available_on"]
    rows = pd.read_parquet(root / "roe_panel.parquet", columns=fields)
    rows = rows.loc[rows.roe_tier.eq("T1_strict") & rows.roe_definition.eq("avg_12m")
                    & rows.issuer_timing_ok.eq(True) & rows.roe_verified_ratio_recovered.notna()]
    target = sample.loc[sample.dt.dt.year.between(2014, 2017) & sample.roe.isna(),
                        [*KEYS, "corp_code", "scope"]]
    rows = rows.merge(target, on=KEYS, validate="one_to_one")
    rows = rows.loc[rows.corp_code.notna() & rows.scope.eq(rows.scope_used) & rows.available_on.le(rows.dt)].copy()
    proofs = pd.read_parquet(root / "roe_filing_points.parquet", columns=[
        "corp_code", "rcept_no", "scope", "period", "asof", "roe_definition", "ttm_conflict",
        "ni_ttm", "eq_open_12m", "eq_close", "roe"])
    proofs = proofs.loc[proofs.roe_definition.eq("avg_12m") & proofs.ttm_conflict.eq(False)
                        & proofs.eq_open_12m.gt(0) & proofs.eq_close.gt(0)].copy()
    proofs = proofs.rename(columns={"period": "period_end", "asof": "available_on"})
    receipt_keys = ["corp_code", "rcept_no", "scope", "period_end", "available_on"]
    proofs = proofs.drop_duplicates().drop_duplicates(receipt_keys, keep=False)
    rows = rows.merge(proofs, on=receipt_keys, validate="many_to_one")
    valid = [((f := filings.get(row.rcept_no)) is not None
              and (f.corp_code, f.period_end, f.available_on) ==
              (row.corp_code, row.period_end.date(), row.available_on.date()))
             for row in rows.itertuples(index=False)]
    recomputed = rows.ni_ttm / ((rows.eq_open_12m + rows.eq_close) / 2)
    valid = np.asarray(valid, dtype=bool) & np.isclose(rows.roe_verified_ratio_recovered, recomputed, atol=1e-12)
    return rows.loc[valid, [*KEYS, *receipt_keys, "roe"]].rename(columns={"scope": "source_scope", "roe": "value"})


def completed_evaluation(output, workers, full_dir=OUTPUT, *, extra_dirs=(), feature_dir=None,
                         version_policy="direct_first", collection_dir=None, signal_year=None):
    collection_dir = collection_dir if collection_dir is not None else output
    history, settings, sample, _ = previous_results()
    before = pd.read_parquet(OUTPUT / "monthly_diagnostics.parquet")
    filings, amendments = bulk.official_clock()
    ledger = bulk.collection_receipts(sample, bulk.COLLECTION)
    amendments = early_receipt_clock(filings, amendments, ledger)
    earlier = baseline_team_sources(history, filings) + saved_document_sources(full_dir)
    sources = saved_document_sources(collection_dir)
    for extra in extra_dirs:
        sources.extend((f"{Path(extra).name}_{label}", rows) for label, rows in saved_document_sources(Path(extra)))
    sources.extend((f"external_{name}", pd.read_parquet(collection_dir / f"external_{name}.parquet"))
                   for name in DOCUMENT_VERSIONS if (collection_dir / f"external_{name}.parquet").is_file())
    sources.extend(revalidate_2012_derivations(sources, sample, workers))
    for label in ("early_q4_interim", "pooled_cache_quarters"):
        verified = collection_dir / f"{label}.parquet"
        if verified.is_file():
            sources.append((label, pd.read_parquet(verified)))
    expired_annual_operands = hold_expired_2012_annual_operands([*earlier, *sources], filings, amendments)
    pl = pd.read_parquet(SCOPE_RUN / "pl_quarter_versions.parquet", columns=["corp_code", "scope", "period_end", *ACCOUNTS])
    sign_audit = {}
    signed = []
    for label, rows in [*earlier, *sources]:
        rows, sign_audit[label] = correct_loss_label_signs(rows)
        signed.append((label, rows))
    earlier, sources = signed[:len(earlier)], signed[len(earlier):]
    history, sign_audit["baseline_history"] = correct_loss_label_signs(history)
    checked, unit_audit, held_receipts = review_saved_original_units([*earlier, *sources], pl)
    unit_audit["incumbent_accounts"] = reject_incumbent_unit_conflicts(history, pl)
    held_receipts.update(set(read_evidence("unit_conflict_receipts")))
    history, held_baseline = reject_copied_quarter_values(history)
    checked = [(label, *reject_copied_quarter_values(rows)) for label, rows in checked]
    copy_audit = {"baseline": held_baseline, "supplements": sum(count for _, _, count in checked)}
    checked = [(label, rows) for label, rows, _ in checked]
    earlier, sources = checked[:len(earlier)], checked[len(earlier):]
    history, _, _ = extend_history(history, earlier)
    previous_revenue = pd.read_parquet(OUTPUT / "revenue_evidence.parquet")
    baseline_sample, _ = apply_additions(sample, {"revenue_yoy": previous_revenue})
    held_revenue = previous_revenue.rcept_no.isin(held_receipts) | previous_revenue.prior_rcept_no.isin(held_receipts)
    for issuer, scope, receipt, end, _, _ in tuple(read_evidence("copied_quarter_cells")):
        period = pd.Timestamp(end)
        held_revenue |= previous_revenue.corp_code.eq(issuer) & previous_revenue.source_scope.eq(scope) & (
            (previous_revenue.rcept_no.eq(receipt) & previous_revenue.period_end.eq(period))
            | (previous_revenue.prior_rcept_no.eq(receipt)
               & previous_revenue.period_end.eq(period + pd.offsets.MonthEnd(12))))
    retry_revenue = previous_revenue.loc[held_revenue]
    previous_revenue = previous_revenue.loc[~held_revenue]
    sample, _ = apply_additions(sample, {"revenue_yoy": previous_revenue})
    updated, source_audit, conflicts = extend_history(history, sources)
    admitted = updated.iloc[len(history):]
    issuers = set(admitted.loc[admitted.revenue_q.notna(), "corp_code"]) | set(retry_revenue.corp_code)
    retry_keys = pd.MultiIndex.from_frame(retry_revenue[KEYS])
    evidence = revenue_evidence(history, updated, sample, issuers=issuers, recheck=retry_keys)
    roe_evidence = strict_roe_complements(sample, filings)
    patched, _ = apply_additions(sample, {"revenue_yoy": evidence, "roe": roe_evidence})
    feature_audit = {}
    if feature_dir is not None:
        # Statement-cell features only fill values still empty after the earlier evidence.
        for field, name in (("roe", "roe"), ("debt_to_equity", "debt"), ("revenue_yoy", "revenue")):
            path = Path(feature_dir) / f"{name}_evidence.parquet"
            if path.is_file():
                filled = patched[field].notna().sum()
                patched, _ = apply_additions(patched, {field: pd.read_parquet(path)})
                feature_audit[field] = int(patched[field].notna().sum() - filled)
    print(f"Completion delta: {len(admitted):,} new verified vintages; {len(evidence):,} revenue YoY fills; "
          f"{len(roe_evidence):,} strict ROE fills; features {feature_audit}; policy {version_policy}.", flush=True)
    if signal_year is not None:
        before = before.loc[before.dt.dt.year.eq(signal_year)]
        baseline_sample = baseline_sample.loc[baseline_sample.dt.dt.year.eq(signal_year)]
        patched = patched.loc[patched.dt.dt.year.eq(signal_year)]
    result = bulk.first.monthly(patched, updated, settings, True, workers, version_policy=version_policy)
    valid = result[SIGNALS["synchrony"]].notna() | result[SIGNALS["combined"]].notna()
    if not (result.loc[valid, "operating_valid_quarters"].eq(16).all()
            and result.loc[valid, "operating_yoy_observations"].eq(12).all()
            and result.loc[valid, "operating_history_end"].lt(result.loc[valid, "dt"]).all()):
        raise ValueError("Recovered signals violate the frozen PIT window")
    changes = bulk.first.changes(before, result)
    if changes.loc[changes.model.eq("industry"), ["gained", "lost", "changed"]].to_numpy().any():
        raise ValueError("Completion delta changed M1")
    metrics = pd.concat([year_metrics(before, baseline_sample, "before"), year_metrics(result, patched, "after")])
    atomic_parquet(output / "annual_availability.parquet", metrics)
    cohorts = gap_cohorts(before, result)
    atomic_parquet(output / "missing_quarter_cohorts.parquet", cohorts)
    quarter_coverage = quarterly_pit_coverage(updated, patched, version_policy=version_policy)
    atomic_bytes(output / "quarterly_pit_coverage.csv", quarter_coverage.to_csv(index=False).encode("utf-8"))
    atomic_parquet(output / "monthly_diagnostics.parquet", result)
    atomic_parquet(output / "revenue_evidence.parquet", evidence)
    if not roe_evidence.empty:
        atomic_parquet(output / "roe_evidence.parquet", roe_evidence)
    print(changes.to_string(index=False), flush=True)
    focus_metrics = metrics.loc[metrics.year.isin(["2014", "2015", "2016", "2017"])]
    print(focus_metrics.to_string(index=False), flush=True)
    focus_cohorts = cohorts.loc[cohorts.year.between(2014, 2017)]
    print(focus_cohorts.groupby(["year", "gaps_before"]).new_16_with_yoy.sum().unstack().to_string(), flush=True)
    residual = residual_quarters(updated, patched, result, filings, version_policy=version_policy)
    atomic_parquet(output / "remaining_quarter_targets.parquet", residual)
    focus = result.loc[result.dt.dt.year.between(2014, 2017)].copy()
    focus_years = focus.dt.dt.year
    sample_rows = focus.groupby(focus_years).size()
    computed = {metric: focus[SIGNALS[model]].notna().groupby(focus_years).sum()
                for metric, model in (("M3", "synchrony"), ("M4", "combined"))}
    needed = {percent: {metric: (sample_rows * (100 - percent) // 100 + 1 - rows).clip(lower=0).to_dict()
                        for metric, rows in computed.items()} for percent in (40, 60)}
    evidence_dirs = [full_dir, collection_dir, *extra_dirs, *([feature_dir] if feature_dir is not None else [])]
    evidence_names = {f"{prefix}{name}.parquet" for prefix in ("", "external_", "companion_")
                      for name in DOCUMENT_VERSIONS}
    evidence_names.update({"early_q4_interim.parquet", "pooled_cache_quarters.parquet", "debt_evidence.parquet",
                           "roe_evidence.parquet", "revenue_evidence.parquet"})
    inputs = {str(path): bulk.first.inputs.sha256(path) for folder in dict.fromkeys(evidence_dirs)
              for name in sorted(evidence_names) if (path := Path(folder) / name).is_file()}
    code_files = [Path(__file__), *(Path(__file__).with_name(f"{name}.py") for name in (
        "comparability_synchrony", "step38_recovery_diagnostics", "step38_second_pass_targets")),
        *(Path("src/preprocessing") / f"{name}.py" for name in (
            "earnings_history_recovery", "earnings_history_interval_recovery", "filing_facts", "filing_history_originals"))]
    audit = dict(commit=bulk.first.git_head(), signal_year=signal_year, sources=source_audit,
                 conflicts=conflicts, original_unit_review=unit_audit,
                 code_sha256={str(path.relative_to(Path.cwd()) if path.is_absolute() else path):
                              bulk.first.inputs.sha256(path) for path in code_files}, input_evidence_sha256=inputs,
                 copied_quarter_review=copy_audit, loss_label_sign_review=sign_audit,
                 feature_fills=feature_audit, version_policy=version_policy,
                 expired_2012_annual_operands=expired_annual_operands,
                 extra_sources=[str(path) for path in extra_dirs],
                 revenue_yoy=len(evidence), revenue_yoy_held=int(held_revenue.sum()),
                 revenue_yoy_reverified=int(pd.MultiIndex.from_frame(evidence[KEYS]).isin(retry_keys).sum()),
                 strict_roe=len(roe_evidence),
                 signal_changes=changes[["model", "gained", "lost"]].to_dict("records"),
                 additional_rows_for_below_40_percent=needed[40], additional_rows_for_below_60_percent=needed[60],
                 collection_sha256=bulk.first.inputs.sha256(bulk.COLLECTION / "receipts.parquet"),
                 previous_diagnostics_sha256=bulk.first.inputs.sha256(OUTPUT / "monthly_diagnostics.parquet"),
                 source_audit_sha256=bulk.first.inputs.sha256(collection_dir / "source_audit.json"),
                 residual=residual.collection_status.value_counts().to_dict())
    atomic_bytes(output / "run_audit.json", json.dumps(audit, indent=2).encode())
    print(json.dumps(audit), flush=True)


def evaluate(output, workers, *, revenue_only=False):
    history, settings, sample, before = previous_results()
    filings, _ = bulk.official_clock()
    sources = []
    if not revenue_only:
        sources = baseline_team_sources(history, filings)
        sources.extend(saved_document_sources(output))
    proposed, source_audit, conflicts = extend_history(history, sources)
    introduced = proposed.iloc[len(history):]
    team_original = introduced.source_ref.str.contains("step24-dart-document-", regex=False, na=False)
    if "prior_source_ref" in introduced:
        team_original |= introduced.prior_source_ref.str.contains("step24-dart-document-", regex=False, na=False)
    pr94_original = introduced.loc[team_original & introduced.operating_income_q.notna()]
    pl_evidence_path = output / "pl_revenue_evidence.parquet"
    if not revenue_only and pl_evidence_path.is_file():
        pl_evidence = pd.read_parquet(pl_evidence_path)
        if not pl_evidence.available_on.le(pl_evidence.dt).all():
            raise ValueError("Cached PL revenue evidence contains future inputs")
    else:
        prior_to_pl, _, _ = bulk.working_inputs()
        pl_evidence = revenue_evidence(prior_to_pl, history, sample)
    expanded, _ = apply_additions(sample, {"revenue_yoy": pl_evidence})
    if revenue_only:
        atomic_parquet(pl_evidence_path, pl_evidence)
        print(f"Full-period PL revenue YoY fills: {len(pl_evidence):,}", flush=True)
        return
    extra_revenue = revenue_evidence(history, proposed, expanded)
    patched, _ = apply_additions(expanded, {"revenue_yoy": extra_revenue})
    result = bulk.first.monthly(patched, proposed, settings, True, workers)
    valid = result[SIGNALS["synchrony"]].notna() | result[SIGNALS["combined"]].notna()
    if not (result.loc[valid, "operating_valid_quarters"].eq(16).all()
            and result.loc[valid, "operating_yoy_observations"].eq(12).all()
            and result.loc[valid, "operating_history_end"].lt(result.loc[valid, "dt"]).all()):
        raise ValueError("Required 16-quarter operating history or the common 12-YoY PIT constraint failed")
    changes = bulk.first.changes(before, result)
    if changes.loc[changes.model.eq("industry"), ["gained", "lost", "changed"]].to_numpy().any():
        raise ValueError("Earnings and revenue recovery changed M1")
    metrics = pd.concat([year_metrics(before, sample, "before"), year_metrics(result, patched, "after")])
    atomic_parquet(output / "annual_availability.parquet", metrics)
    atomic_parquet(output / "monthly_diagnostics.parquet", result)
    atomic_parquet(output / "pl_coverage.parquet", pl_coverage(sample, before))
    atomic_parquet(output / "revenue_evidence.parquet", pd.concat([
        pl_evidence.assign(source="PL"), extra_revenue.assign(source="additional_original_and_team")]))
    print(changes.to_string(index=False), flush=True)
    residual = residual_quarters(proposed, patched, result, filings)
    atomic_parquet(output / "remaining_quarter_targets.parquet", residual)
    audit = dict(commit=bulk.first.git_head(), sources=source_audit, conflicts=conflicts,
                 pl_revenue=len(pl_evidence), other_revenue=len(extra_revenue),
                 pr94_original_op_vintages=len(pr94_original),
                 pr94_original_op_company_quarters=len(pr94_original[["corp_code", "period_end"]].drop_duplicates()),
                 signal_changes=changes[["model", "gained", "lost"]].to_dict("records"),
                 residual=residual.collection_status.value_counts().to_dict(),
                 source_audit_sha256=bulk.first.inputs.sha256(output / "source_audit.json"),
                 pl_ledger_sha256=bulk.first.inputs.sha256(SCOPE_RUN / "pl_receipt_accounts.parquet"))
    atomic_bytes(output / "run_audit.json", json.dumps(audit, indent=2).encode())
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--workers", default=7, type=int)
    parser.add_argument("--full-dir", default=OUTPUT, type=Path,
                        help="Full-history document replay read as earlier evidence by --evaluate-completed")
    parser.add_argument("--collection-dir", type=Path, help="Read completed archive evidence from this directory")
    parser.add_argument("--signal-year", type=int, choices=range(2014, 2018),
                        help="For completed evaluation, calculate only the selected signal year")
    parser.add_argument("--extra-source", action="append", default=[], type=Path,
                        help="Additional saved document evidence directory for --evaluate-completed")
    parser.add_argument("--feature-dir", type=Path, help="Statement-cell ROE, debt and revenue evidence")
    parser.add_argument("--version-policy", default="direct_first", choices=["direct_first", "latest_printed"])
    parser.add_argument("--replay-collection", action="store_true",
                        help="Replay every collected receipt and its fiscal-year operands under the current rules")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--revenue-only", action="store_true")
    parser.add_argument("--local-companions", action="store_true")
    parser.add_argument("--new-since", type=pd.Timestamp, help="Replay local ZIPs first available after an ISO timestamp")
    parser.add_argument("--evaluate-completed", action="store_true", help="Compare completed collection to the previous full run")
    parser.add_argument("--focus-q4-interim", action="store_true", help="Verify dated annual comparisons printed in interim originals")
    parser.add_argument("--pool-local-caches", action="store_true", help="Reconcile remaining early-period targets across local caches")
    parser.add_argument("--external-originals", action="store_true", help="Check ledger-linked ZIPs held in the other local caches")
    args = parser.parse_args()
    completed_stage = (args.new_since is not None or args.replay_collection or args.evaluate_completed or args.external_originals
                       or args.focus_q4_interim or args.pool_local_caches)
    if completed_stage and args.output.resolve() == OUTPUT.resolve():
        parser.error("Set --output to a separate directory for the completed collection")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.new_since is not None:
        if args.new_since.tzinfo is None:
            parser.error("--new-since requires a timezone")
        collection_delta(args.output, args.new_since, args.workers)
    elif args.replay_collection:
        collection_delta(args.output, None, args.workers)
    elif args.external_originals:
        external_originals(args.output, args.workers)
    elif args.focus_q4_interim or args.pool_local_caches:
        focused_q4(args.output, args.workers, pooled=args.pool_local_caches)
    elif args.evaluate_completed:
        completed_evaluation(args.output, args.workers, args.full_dir, extra_dirs=args.extra_source,
                             feature_dir=args.feature_dir, version_policy=args.version_policy,
                             collection_dir=args.collection_dir, signal_year=args.signal_year)
    elif args.local_companions:
        local_companions(args.output, args.workers)
    elif args.evaluate or args.revenue_only:
        evaluate(args.output, args.workers, revenue_only=args.revenue_only)
    else:
        sample = pd.read_parquet(bulk.LOCAL / "phase1_universe.parquet")
        originals, filings, amendments, audit = extract_documents(sample, args.workers)
        convert_documents(args.output, originals, filings, amendments, audit)


if __name__ == "__main__":
    main()
