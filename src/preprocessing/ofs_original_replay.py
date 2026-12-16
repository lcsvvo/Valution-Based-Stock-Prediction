"""Reopen cached original filings and compare exact STEP 15 OFS source observations."""

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from decimal import Decimal
from hashlib import file_digest
from os import scandir
from pathlib import Path
import re
from zipfile import BadZipFile

from lxml import etree
import pandas as pd

from src.preprocessing import filing_facts as ff
from src.preprocessing.ofs_source import OFS_METRIC, SOURCE_KEY

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("xbrl", "document")
EXACT_STATUSES = {"exact_reference_and_value", "exact_context_and_value", "exact_alternate_source_value"}
ARCHIVE_ERRORS = (BadZipFile, OSError, ValueError, etree.LxmlError)
RECEIPT_ZIP = re.compile(r"(\d{14})\.zip", re.IGNORECASE)
RAW_COLUMNS = SOURCE_KEY + ["corp_code", "report_period_end", "period_role", "source_metric", "source_type",
                            "source_reference", "archive_sha256", "amount"]
OBSERVATION_COLUMNS = SOURCE_KEY + [
    "corp_code", "report_period_end", "period_role", "source_type", "source_reference", "document_present",
    "xbrl_present", "archive_available", "extract_success", "verification_complete", "replay_status",
    "archive_amount", "archive_source_reference", "archive_source_type", "archive_path",
]
CANDIDATE_COLUMNS = ["rcept_no", "corp_code", "report_period_end", "ofs_metric", "document_present", "xbrl_present",
                     "archive_available", "extract_success", "verification_complete", "any_value_verified",
                     "current_fact_count", "verified_fact_count", "candidate_replay_status"]


@dataclass(frozen=True)
class ArchivedFact:
    fact: ff.Fact
    path: Path
    kind: str
    digest: str


def index_archives(roots, receipt_numbers):
    """List each cache folder once and preserve distinct copies for the same original receipt."""
    needed = set(receipt_numbers)
    index = defaultdict(lambda: defaultdict(list))
    for root in dict.fromkeys(Path(root) for root in roots):
        for kind in KINDS:
            folder = root / kind
            if not folder.is_dir():
                continue
            with scandir(folder) as entries:
                for entry in entries:
                    match = RECEIPT_ZIP.fullmatch(entry.name)
                    if match and match[1] in needed and entry.is_file():
                        index[match[1]][kind].append(Path(entry.path))
    return {receipt: {kind: tuple(paths) for kind, paths in group.items()} for receipt, group in index.items()}


def _present(copies):
    doc, xbrl = bool(copies.get("document")), bool(copies.get("xbrl"))
    return doc, xbrl, doc or xbrl


def _path_name(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def _loss_only_document(fact):
    name = ff.compact(fact.account_name or "")
    return fact.source == "document" and fact.amount > 0 and "손실" in name and "이익" not in name


class ReceiptArchives:
    """Parse each cited original once, lazily loading the alternate source only where useful."""

    def __init__(self, rcept_no, corporation, report_end, copies):
        self.rcept_no = rcept_no
        self.corporation = corporation
        self.report_end = report_end
        self.copies = copies
        self.parsed = {}
        self.failed = set()

    def facts(self, kind):
        if kind not in self.parsed:
            indexed = defaultdict(list)
            digests = set()
            for path in self.copies.get(kind, ()):
                try:
                    with path.open("rb") as archive:
                        digest = file_digest(archive, "sha256").hexdigest()
                        if digest in digests:
                            continue
                    digests.add(digest)
                    if kind == "xbrl":
                        parsed = ff.xbrl_facts(path, self.corporation, self.report_end)
                    else:
                        parsed = ff.document_facts(path, self.rcept_no, self.report_end)
                except ARCHIVE_ERRORS:
                    self.failed.add(kind)
                    continue
                for fact in parsed:
                    if fact.fs_div == "OFS" and fact.metric in OFS_METRIC and not _loss_only_document(fact):
                        indexed[fact.key].append(ArchivedFact(fact, path, kind, digest))
            self.parsed[kind] = indexed
        return self.parsed[kind]


def _compare_amount(matches, snapshot_amount, equal_status, different_status):
    amounts = {match.fact.amount for match in matches}
    if not amounts:
        return None
    if len(amounts) > 1:
        return "ambiguous_archive_context", None
    match = matches[0]
    return (equal_status if match.fact.amount == snapshot_amount else different_status), match


def _observation(row, cache):
    start = row.start.date() if pd.notna(row.start) else None
    source_key = ("OFS", row.source_metric, start, row.end.date(), row.currency)
    preferred = row.source_type
    matching_contexts = cache.facts(preferred).get(source_key, [])
    matching_sha = [match for match in matching_contexts if match.digest == row.archive_sha256]
    comparable = matching_sha or matching_contexts
    referenced = [match for match in comparable if match.fact.reference == row.source_reference]
    amount = Decimal(row.amount)
    result = (
        _compare_amount(referenced, amount, "exact_reference_and_value", "source_value_differs")
        or _compare_amount(comparable, amount, "exact_context_and_value", "source_value_differs")
    )
    if result is not None:
        return result
    alternate = "document" if preferred == "xbrl" else "xbrl"
    result = _compare_amount(cache.facts(alternate).get(source_key, []), amount,
                             "exact_alternate_source_value", "alternate_source_value_differs")
    if result is not None:
        return result
    if not any(cache.copies.values()):
        return "archive_not_cached", None
    if cache.failed:
        return "archive_replay_failed", None
    return "exact_context_not_reparsed", None


def _candidate_outcome(context_results, candidate, cache):
    """Distinguish successful extraction from exact verification of each retained current fact."""
    if context_results:
        statuses = [status for status, _ in context_results]
        exact = sum(status in EXACT_STATUSES for status in statuses)
        count = len(statuses)
        extracted = any(match is not None for _, match in context_results)
        if exact == count:
            status = "all_current_facts_verified"
        elif {"source_value_differs", "alternate_source_value_differs", "ambiguous_archive_context"}.intersection(statuses):
            status = "archive_value_disagreement_or_conflict"
        elif exact:
            status = "partially_verified_current_facts"
        else:
            status = next(s for s in ("archive_replay_failed", "exact_context_not_reparsed", "archive_not_cached")
                          if s in statuses)
        return extracted, exact == count, bool(exact), count, exact, status

    # A cached receipt can contain an explicit value even if no snapshot fact passed intake.
    # Such an extract is reported without verification or adoption.
    metric = candidate.ofs_metric
    amounts = defaultdict(set)
    for kind in KINDS:
        for source_key, records in cache.facts(kind).items():
            if OFS_METRIC[source_key[1]] != metric or source_key[3] != cache.report_end:
                continue
            for record in records:
                amounts[source_key].add(record.fact.amount)
    if any(len(values) > 1 for values in amounts.values()):
        status = "archive_context_conflicts_without_qualified_snapshot"
    elif amounts:
        status = "archive_value_without_qualified_snapshot"
    elif not any(cache.copies.values()):
        status = "archive_not_cached"
    elif cache.failed:
        status = "archive_replay_failed"
    else:
        status = "exact_context_not_reparsed"
    return any(len(values) == 1 for values in amounts.values()), False, False, 0, 0, status


def _replay_receipt(records, candidates, copies):
    meta = records[0] if records else candidates[0]
    receipt, corporation, period_end = meta.rcept_no, meta.corp_code, meta.report_period_end
    archives = ReceiptArchives(receipt, corporation, period_end.date(), copies)
    presence = _present(copies)
    current = defaultdict(list)
    observations = []
    for fact in records:
        status, match = _observation(fact, archives)
        if fact.period_role == "current" and fact.report_period_end == period_end:
            current[fact.metric].append((status, match))
        observations.append((fact.rcept_no, fact.metric, fact.currency, fact.start, fact.end, fact.corp_code,
                             fact.report_period_end, fact.period_role, fact.source_type, fact.source_reference,
                             *presence, match is not None, status in EXACT_STATUSES, status,
                             str(match.fact.amount) if match else None, match.fact.reference if match else None,
                             match.kind if match else None, _path_name(match.path) if match else None))
    candidate_results = []
    for candidate in candidates:
        outcomes = _candidate_outcome(current[candidate.ofs_metric], candidate, archives)
        candidate_results.append((candidate.rcept_no, candidate.corp_code, candidate.report_period_end,
                                  candidate.ofs_metric, *presence, *outcomes))
    return observations, candidate_results


def _run_bounded(jobs, max_workers):
    """Keep only a bounded number of parsed receipt ZIP workers and pending jobs in memory."""
    if max_workers == 1:
        for job in jobs:
            yield _replay_receipt(*job)
        return
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending = set()
        for job in jobs:
            pending.add(executor.submit(_replay_receipt, *job))
            if len(pending) >= 2 * max_workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    yield future.result()
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield future.result()


def replay_originals(raw, candidate_detail, roots, *, max_workers=4, progress=None):
    """Audit every raw context and every confirmed candidate, including those absent from the intake.

    The two result frames are keyed by SOURCE_KEY and by receipt, issuer, period and OFS metric, respectively.
    This stage reports but does not change source amounts. Supply progress(done, total) for long runs.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    cohort = candidate_detail.loc[candidate_detail.in_confirmed_cfs_absent,
                                  ["rcept_no", "corp_code", "report_period_end", "ofs_metric"]]
    if cohort.duplicated().any() or raw.duplicated(SOURCE_KEY).any():
        raise ValueError("Duplicate keys in OFS replay population")
    if not raw.source_type.isin(KINDS).all():
        raise ValueError("Original replay expects cited XBRL or document source rows")
    source_receipts = raw[["rcept_no", "corp_code", "report_period_end"]].drop_duplicates()
    all_receipts = pd.concat([source_receipts, cohort[source_receipts.columns]], ignore_index=True).drop_duplicates()
    if all_receipts.rcept_no.duplicated().any():
        raise ValueError("Conflicting issuer or reporting periods for an original receipt")
    index = index_archives(roots, all_receipts.rcept_no)
    cached_raw = raw.loc[raw.rcept_no.isin(index), RAW_COLUMNS]
    cached_cohort = cohort.loc[cohort.rcept_no.isin(index)]
    raw_groups = cached_raw.groupby("rcept_no", sort=False).indices
    cohort_groups = cached_cohort.groupby("rcept_no", sort=False).indices

    def jobs():
        for receipt in sorted(index):
            source_indices = raw_groups.get(receipt)
            candidate_indices = cohort_groups.get(receipt)
            records = list(cached_raw.iloc[source_indices].itertuples(index=False)) if source_indices is not None else []
            candidates = list(cached_cohort.iloc[candidate_indices].itertuples(index=False)) if candidate_indices is not None else []
            yield records, candidates, index[receipt]

    observations, candidates = [], []
    total = len(all_receipts)
    missing_receipts = total - len(index)
    if progress is not None:
        progress(missing_receipts, total)
    for checked, (observed, evaluated) in enumerate(_run_bounded(jobs(), max_workers), start=1):
        observations.extend(observed)
        candidates.extend(evaluated)
        if progress is not None and (checked % 500 == 0 or checked == len(index)):
            progress(missing_receipts + checked, total)

    audit = pd.DataFrame.from_records(observations, columns=OBSERVATION_COLUMNS)
    missing_raw = raw.loc[~raw.rcept_no.isin(index),
                          SOURCE_KEY + ["corp_code", "report_period_end", "period_role", "source_type", "source_reference"]]
    absent_observations = missing_raw.assign(
        document_present=False, xbrl_present=False, archive_available=False, extract_success=False,
        verification_complete=False, replay_status="archive_not_cached", archive_amount=None,
        archive_source_reference=None, archive_source_type=None, archive_path=None,
    )
    audit = pd.concat([audit, absent_observations], ignore_index=True).sort_values(SOURCE_KEY).reset_index(drop=True)
    cohort_audit = pd.DataFrame.from_records(candidates, columns=CANDIDATE_COLUMNS)
    key = ["rcept_no", "corp_code", "report_period_end", "ofs_metric"]
    absent_candidates = cohort.loc[~cohort.rcept_no.isin(index)].copy()
    missing_counts = (missing_raw.loc[missing_raw.period_role.eq("current")]
                      .rename(columns={"metric": "ofs_metric"}).groupby(key).size().rename("current_fact_count"))
    absent_candidates = absent_candidates.join(missing_counts, on=key).assign(
        document_present=False, xbrl_present=False, archive_available=False, extract_success=False,
        verification_complete=False, any_value_verified=False, verified_fact_count=0,
        candidate_replay_status="archive_not_cached",
    )
    absent_candidates["current_fact_count"] = absent_candidates.current_fact_count.fillna(0).astype(int)
    cohort_audit = pd.concat([cohort_audit, absent_candidates], ignore_index=True)
    cohort_audit = cohort_audit.sort_values(key).reset_index(drop=True)
    return audit, cohort_audit
