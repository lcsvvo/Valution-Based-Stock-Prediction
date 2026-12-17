"""Prioritize and collect historical DART documents for 16-quarter PIT histories."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path
from zipfile import BadZipFile, ZipFile, is_zipfile

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import _quarter_matrix, scoped_calendar_versions, verified_period_versions
from src.analysis.relative_rim_validation import inputs
from src.preprocessing.collect_filing_history import PERIOD, checkpoint, pages
from src.preprocessing.earnings_history_recovery import document_observations, quarter_versions
from src.preprocessing.quarterly_history_additions import version_rows
from src.quality.collect_disclosure_dates import classify
from src.quality.filing_archive import FilingArchives, StopFetch, atomic_bytes

FIRST = pd.Timestamp("2009-12-31")
LAST = pd.Timestamp("2013-12-31")
KEY_NAME = "DART_API_KEY_2"
REPORT_CODES = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
EARLIEST_REPORT = (2009, 9)
LATEST_REPORT = (2015, 12)
ARCHIVE_ROOTS = (
    "data/raw/dart/_raw",
    "data/raw/30_integrated_financial_features/receipts/original_zip",
    "data/raw/32_metric_gap_recovery",
    "data/raw/31_rim_inputs/opendart_q3_2013",
    "data/raw/additional",
    "private/local-work/data/raw",
    "private/local-work-pr103/data/raw",
    "private/financial_gap_collection/original_zip",
    "private/pr103_finance_key2_documents/original_zip",
    "private/step38_handoff_replay",
    "private/10_filing_financials/archives",
    "private/10_filing_financials_history/archives",
)
VERSION_COLUMNS = [
    "corp_code", "scope", "rcept_no", "period_end", "ordering_end", "receipt_date", "available_on", "max_input_available_date",
    "fiscal_quarter", "currency", "version_verified", "operating_income_q",
]
TARGET_COLUMNS = [
    "corp_code", "scope", "period_end", "fiscal_quarter", "first_needed_on", "last_needed_on",
    "signal_months", "security_months", "nearest_missing_quarters",
]


def month_offset(day, months):
    return day + pd.offsets.MonthEnd(months)


def select_target_gaps(sample, history, *, min_known=13):
    """Return historical gaps that could complete an otherwise near-complete series."""
    if not 1 <= min_known < 16:
        raise ValueError("min_known must be between 1 and 15")
    priced = sample.target_pbr.gt(0) if "target_pbr" in sample else sample.close.gt(0) & sample.bps_krw.gt(0)
    timing = sample.industry_timing_ok.eq(True) if "industry_timing_ok" in sample else True
    active = sample.loc[sample.dt.ge("2014-01-01") & priced & timing
                        & sample.industry_raw.notna() & sample.taxonomy_version.notna()].copy()
    active["corp_code"] = active.corp_code.astype("string")
    active = active[active.corp_code.str.fullmatch(r"\d{8}", na=False)]
    groups = ["dt", "market", "industry_raw", "taxonomy_version"]
    active = active[active.groupby(groups, observed=True).corp_code.transform("nunique").ge(6)]
    active = active.groupby(["corp_code", "dt"], observed=True).size().rename("securities").reset_index()

    optional = [column for column in ["recovery_only", "is_comparative", "invalid_from"] if column in history]
    valid = history.loc[history.corp_code.isin(active.corp_code), VERSION_COLUMNS + optional].copy()
    for col in ["period_end", "ordering_end", "receipt_date", "available_on", "max_input_available_date"]:
        valid[col] = pd.to_datetime(valid[col])
    if "invalid_from" in valid:
        valid["invalid_from"] = pd.to_datetime(valid["invalid_from"])
    valid["corp_code"] = valid.corp_code.astype("string")
    latest_relevant_anchor = month_offset(LAST, 45)
    recovery = valid.get("recovery_only", pd.Series(False, index=valid.index)).eq(True).fillna(False)
    comparative = valid.get("is_comparative", recovery)
    comparative = comparative.where(comparative.notna(), recovery)
    later = valid.loc[valid.period_end.gt(latest_relevant_anchor) & comparative.eq(False)
                      & verified_period_versions(valid)].copy()
    first_completed = (later.period_end.dt.to_period("Q-DEC") + 1).dt.start_time
    later["active_on"] = later.available_on.where(later.available_on.ge(first_completed), first_completed)
    cutoff = active.corp_code.map(later.groupby("corp_code", observed=True).active_on.min())
    active = active.loc[cutoff.isna() | active.dt.lt(cutoff)]
    valid = valid.loc[valid.corp_code.isin(active.corp_code) & valid.available_on.le(active.dt.max())]
    targets = []
    for day, rows in active.groupby("dt", sort=True):
        issuers = pd.Index(rows.corp_code)
        last_completed = day.to_period("Q-DEC") - 1
        selected, anchors = scoped_calendar_versions(valid, issuers, day, last_completed, "operating_income_q")
        aligned = anchors.where(anchors.dt.is_quarter_end & anchors.le(latest_relevant_anchor)).dt.to_period("Q-DEC")
        if aligned.isna().all():
            continue
        quarters = pd.period_range(start=aligned.min() - 15, end=aligned.max(), freq="Q-DEC")
        endpoints = quarters.get_indexer(aligned)
        positions = np.maximum(endpoints[:, None] - np.arange(15, -1, -1), 0)
        calendar_quarters = quarters.quarter.to_numpy()[positions]
        period_ends = quarters.to_timestamp(how="end").normalize().to_numpy()[positions]
        counts = rows.securities.to_numpy()
        complete = np.zeros(len(issuers), dtype=bool)
        near = []
        for scope in ("CFS", "OFS"):
            scoped = selected.loc[selected.scope.eq(scope)]
            fiscal = _quarter_matrix(scoped, "fiscal_quarter", issuers, quarters).to_numpy(float, na_value=np.nan)
            fiscal = np.take_along_axis(fiscal, positions, axis=1)
            present = np.isfinite(fiscal)
            phase = (fiscal - calendar_quarters) % 4
            low = np.min(phase, axis=1, where=present, initial=np.inf)
            high = np.max(phase, axis=1, where=present, initial=-np.inf)
            valid_phase = (endpoints >= 0) & (low == high)
            amounts = present.sum(axis=1)
            complete |= valid_phase & (amounts == 16)
            historical = (period_ends >= FIRST.to_datetime64()) & (period_ends <= LAST.to_datetime64())
            only_historical_gaps = (present | historical).all(axis=1)
            promising = valid_phase & (amounts >= min_known) & (amounts < 16) & only_historical_gaps
            for issuer, quarter in zip(*np.nonzero(promising[:, None] & ~present)):
                fiscal_quarter = (int(calendar_quarters[issuer, quarter] + low[issuer]) - 1) % 4 + 1
                near.append((issuer, scope, pd.Timestamp(period_ends[issuer, quarter]), fiscal_quarter,
                             day, counts[issuer], 16 - amounts[issuer]))
        targets.extend((issuers[issuer], *details) for issuer, *details in near if not complete[issuer])
    raw = pd.DataFrame(targets, columns=[*TARGET_COLUMNS[:4], "dt", "securities", "missing"])
    return raw.groupby(TARGET_COLUMNS[:4], as_index=False, observed=True).agg(
        first_needed_on=("dt", "min"), last_needed_on=("dt", "max"), signal_months=("dt", "size"),
        security_months=("securities", "sum"), nearest_missing_quarters=("missing", "min"),
    ).sort_values(["nearest_missing_quarters", "security_months", "first_needed_on"],
                  ascending=[True, False, True], kind="stable").reset_index(drop=True)


def signed_key(path):
    pattern = rf"(?m)^\s*(?:export\s+)?{KEY_NAME}\s*=\s*['\"]?([a-fA-F0-9]{{40}})['\"]?\s*(?:#.*)?$"
    matches = re.findall(pattern, path.read_text(encoding="utf-8-sig")) if path.is_file() else []
    if len(matches) != 1:
        raise StopFetch(f"{KEY_NAME} is unavailable or has an unsupported format")
    return matches[0]


def sessions(calendar):
    days = pd.read_parquet(calendar, columns=["date", "is_session"])
    return pd.DatetimeIndex(pd.to_datetime(days.loc[days.is_session, "date"])).sort_values().unique()


def disclosure(row, days, corps, *, latest_report=LATEST_REPORT, earliest_report=EARLIEST_REPORT,
               require_session=True):
    """Validate the list receipt and attach the first following KRX session."""
    corp = row.get("corp_code", "")
    if corp not in corps:
        return None
    title = row.get("report_nm", "")
    kind, match = classify(title), PERIOD.search(title)
    if not kind or not match or "첨부추가" in title or "첨부정정" in title:
        return None
    receipt = row.get("rcept_no", "")
    if not re.fullmatch(r"\d{14}", receipt) or receipt[:8] != row.get("rcept_dt"):
        return None
    year, month = int(match[1]), int(match[2])
    if not earliest_report <= (year, month) <= latest_report or not 1 <= month <= 12:
        return None
    end = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    try:
        received = pd.Timestamp(date.fromisoformat(receipt[:8]))
    except ValueError:
        return None
    if end >= received:
        return None
    pos = days.searchsorted(received, side="right")
    if pos == len(days) and require_session:
        return None
    return dict(corp_code=corp, rcept_no=receipt, period_end=end, receipt_date=received,
                available_on=days[pos] if pos < len(days) else pd.NaT, kind=kind, corrected="정정" in title)


def add_list_rows(index, raw_rows, days, corps, *, latest_report=LATEST_REPORT, earliest_report=EARLIEST_REPORT,
                  require_session=True):
    for raw in raw_rows:
        if (row := disclosure(raw, days, corps, latest_report=latest_report, earliest_report=earliest_report,
                              require_session=require_session)) is None:
            continue
        receipt = row["rcept_no"]
        stable = ("corp_code", "period_end", "receipt_date")
        if receipt in index and any(index[receipt][key] != row[key] for key in stable):
            raise ValueError(f"Conflicting DART listing metadata for {receipt}")
        index[receipt] = row


def cached_disclosures(paths, days, corp_codes, *, last_signal, latest_report=LATEST_REPORT):
    index = {}
    for path in sorted(paths):
        if path.name[:4].isdigit() and int(path.name[:4]) <= last_signal.year:
            add_list_rows(index, json.loads(path.read_bytes()), days, corp_codes, latest_report=latest_report)
    return index


def checkpoint_disclosures(db, index, days, corp_codes):
    """Replay stored receipt metadata, including pages from searches interrupted midway."""
    covered, windows = {}, defaultdict(dict)
    for query, data in db.execute("SELECT query, data FROM pages"):
        params, result = json.loads(query), json.loads(data)
        corp = params.get("corp_code")
        if corp not in corp_codes or params.get("end_de") != "20121231" or params.get("pblntf_ty") != "A":
            continue
        add_list_rows(index, result["list"], days, corp_codes)
        windows[corp, params["bgn_de"]][params["page_no"]] = int(result["total_page"])
    for (corp, start), pages_by_number in windows.items():
        totals = set(pages_by_number.values())
        if len(totals) != 1 or len(pages_by_number) != max(1, next(iter(totals))):
            continue
        start = pd.to_datetime(start, format="%Y%m%d")
        covered[corp] = min(start, covered.get(corp, start))
    return covered


def archive_index(roots, receipts, *, require_document_member=False):
    hits = {}
    for root in roots:
        for path in root.rglob("*.zip"):
            if path.stem not in receipts or path.stem in hits or not is_zipfile(path):
                continue
            if require_document_member:
                try:
                    with ZipFile(path) as archive:
                        names = [name for name in archive.namelist()
                                 if name.rsplit("/", 1)[-1] == f"{path.stem}.xml"]
                    if len(names) != 1:
                        continue
                except (BadZipFile, OSError):
                    continue
            hits[path.stem] = path
    return hits


def earlier_searches(targets, listed, no_report=frozenset()):
    known = defaultdict(list)
    for row in listed.values():
        known[row["corp_code"], row["period_end"]].append(row["available_on"])
    needed = {}
    for row in targets.itertuples(index=False):
        periods = [row.period_end]
        if row.fiscal_quarter > 1:
            periods.append(month_offset(row.period_end, -3))
        for period in periods:
            if period < pd.Timestamp("2012-12-31") and (row.corp_code, period) not in no_report and not any(
                day <= row.first_needed_on for day in known[row.corp_code, period]
            ):
                needed[row.corp_code] = min(needed.get(row.corp_code, period), period)
    return needed


def matching_receipts(target, by_period):
    quarter = int(target.fiscal_quarter)
    for lag in (0, 12, 24) if quarter == 4 else (0, 12):
        # Annual and interim cumulative amounts can require the preceding report.
        for offset in (0, -3) if quarter > 1 else (0,):
            report_end = month_offset(target.period_end, lag + offset)
            report_quarter = quarter + offset // 3
            kind = {1: "quarter", 2: "half", 3: "quarter", 4: "annual"}[report_quarter]
            for row in by_period[target.corp_code, report_end]:
                if row["kind"] in (None, kind) and row["available_on"] <= target.last_needed_on:
                    order = (lag, offset < 0, row["available_on"], row["rcept_no"])
                    yield order, row | {"report_code": REPORT_CODES[report_quarter]}


def candidate_receipts(targets, listed):
    by_period = _filing_periods(listed)
    candidates = {}
    for priority, target in enumerate(targets.itertuples(index=False)):
        for order, row in matching_receipts(target, by_period):
            receipt = row["rcept_no"]
            value = ((priority, *order), row)
            if receipt not in candidates or value[0] < candidates[receipt][0]:
                candidates[receipt] = value
    return [row for _, row in sorted(candidates.values(), key=lambda entry: entry[0])]


def previous_collection(path, days, corp_codes, listed):
    """Reuse PR 114's receipt evidence and terminal document request statuses."""
    if not path.is_file():
        return set(), set(), Counter()
    fields = ["kind", "endpoint", "state", "request_id", "corp_code", "rcept_no", "period_end"]
    requests = pd.read_csv(path, usecols=fields, dtype=str)
    done = requests.loc[requests.kind.eq("api_request") & requests.endpoint.eq("document.xml")
                        & requests.state.isin(["000", "013", "014"])]
    early = requests.loc[requests.corp_code.isin(corp_codes) & requests.period_end.notna()].copy()
    early["period_end"] = pd.to_datetime(early.period_end, errors="coerce")
    early = early.loc[early.period_end.between(month_offset(FIRST, -3), month_offset(LAST, 24))]
    no_report = early.loc[early.kind.eq("issuer_quarter") & early.state.eq("no_matching_periodic_report")]
    no_report = set(no_report[["corp_code", "period_end"]].itertuples(index=False, name=None))
    receipt_rows = early.loc[early.kind.eq("receipt_scope") & early.rcept_no.str.fullmatch(r"\d{14}", na=False)]
    receipt_rows = receipt_rows[["corp_code", "rcept_no", "period_end"]].drop_duplicates()
    receipt_rows = receipt_rows.drop_duplicates("rcept_no", keep=False)
    earliest = {key: min(day["receipt_date"] for day in group) for key, group in _filing_periods(listed).items()}
    before = len(listed)
    for row in receipt_rows.sort_values("rcept_no").itertuples(index=False):
        if row.rcept_no in listed:
            continue
        try:
            received = pd.Timestamp(date.fromisoformat(row.rcept_no[:8]))
        except ValueError:
            continue
        if row.period_end >= received:
            continue
        index = days.searchsorted(received, side="right")
        if index == len(days):
            continue
        period_key = (row.corp_code, row.period_end)
        first = earliest.setdefault(period_key, received)
        # When only the verified receipt ledger survives, treat any later event as a potential amendment.
        listed[row.rcept_no] = dict(corp_code=row.corp_code, rcept_no=row.rcept_no, period_end=row.period_end,
                                   receipt_date=received, available_on=days[index], kind=None,
                                   corrected=received > first)
        earliest[period_key] = min(first, received)
    return set(done.request_id.dropna()), no_report, Counter(
        prior_verified_receipt_rows=len(listed) - before, prior_no_report_company_quarters=len(no_report))


def _filing_periods(listed):
    by_period = defaultdict(list)
    for row in listed.values():
        by_period[row["corp_code"], row["period_end"]].append(row)
    return by_period


def unexplained_gaps(targets, versions):
    keys = TARGET_COLUMNS[:4]
    valid = versions.loc[versions.operating_income_q.notna(), keys + ["available_on", "invalid_from"]]
    relevant = targets.merge(valid, on=keys, how="left")
    ready = relevant.available_on.le(relevant.first_needed_on)
    ready &= relevant.invalid_from.isna() | relevant.invalid_from.gt(relevant.last_needed_on)
    return targets.merge(relevant.loc[ready, keys].drop_duplicates(), on=keys, how="left",
                         indicator=True).loc[lambda x: x._merge.eq("left_only")].drop(columns="_merge")


def amendment_dates(listed):
    result = defaultdict(set)
    for row in listed.values():
        if row["corrected"]:
            result[row["corp_code"], row["period_end"].date()].add(row["available_on"].date())
    return {key: sorted(days) for key, days in result.items()}


def parse_document(item, *, use_scoped_basis_declarations=False):
    path, row = item
    fields = {key: value for key, value in row.items() if key not in {"kind", "corrected"}}
    receipt = fields["rcept_no"]
    facts, audit = document_observations(path, **fields, source_ref=f"DART/{receipt}",
                                        use_scoped_basis_declarations=use_scoped_basis_declarations)
    audit["documents_with_verified_facts"] += bool(facts)
    audit["documents_with_verified_operating_income"] += any(fact.metric == "operating_income" for fact in facts)
    if audit["account_not_disclosed"]:
        status = "account_not_disclosed"
    elif facts:
        status = "parsed"
    else:
        status = "verification_incomplete"
    return receipt, facts, audit, status


def replay_documents(candidates, archives, receipt_statuses, workers, *, use_scoped_basis_declarations=False):
    observations, audit = [], Counter(reused_document_zip=len(candidates))
    inputs = [(archives[row["rcept_no"]], row) for row in candidates]
    parse = partial(parse_document, use_scoped_basis_declarations=use_scoped_basis_declarations)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for receipt, facts, parsed, status in pool.map(parse, inputs, chunksize=4):
            observations.extend(facts)
            audit.update(parsed)
            receipt_statuses[receipt] = status
    return observations, audit


def collect_documents(candidates, client, attempted, receipt_statuses, *, offline, workers, progress=None):
    def fetch(row):
        receipt = row["rcept_no"]
        archive = client.cache / "document" / f"{receipt}.zip"
        existing = archive.is_file()
        negative = archive.with_suffix(".json").is_file()
        if not existing and not negative:
            if receipt in attempted:
                return receipt, None, "prior_attempt_without_local_archive", None
            if offline or client.calls >= client.max_calls or client.stopped:
                return receipt, None, "deferred_uncached_document", None
        try:
            path, status = client.get(receipt)
        except StopFetch as error:
            reason = str(error)
            if reason == "configured API request budget reached":
                return receipt, None, "deferred_uncached_document", None
            with client.lock:
                client.stopped = client.stopped or reason
            return receipt, None, "document_collection_stopped", reason
        if path is None:
            return receipt, None, f"document_status_{status}", None
        outcome = "reused_late_local_zip" if existing else "new_document_zip"
        return receipt, parse_document((path, row)), outcome, None

    audit, observations = Counter(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for receipt, result, outcome, stop_reason in pool.map(fetch, candidates):
            audit[outcome] += 1
            if outcome == "document_collection_stopped" and audit[outcome] == 1:
                print(stop_reason, flush=True)
            if outcome == "prior_attempt_without_local_archive" or outcome.startswith("document_status_"):
                receipt_statuses[receipt] = "document_missing"
            if result is None:
                continue
            _, facts, parsed, status = result
            observations.extend(facts)
            audit.update(parsed)
            receipt_statuses[receipt] = status
            if outcome == "new_document_zip" and audit[outcome] % 100 == 0:
                print(f"Saved {audit[outcome]} new document ZIPs.", flush=True)
            if progress is not None and outcome == "new_document_zip" and audit[outcome] % 250 == 0:
                progress(observations)
    return observations, audit


def window_covered(start, end, windows):
    for first, last in windows:
        if first > start:
            return False
        start = max(start, last + pd.Timedelta(days=1))
        if start > end:
            return True
    return start > end


def residual_audit(remaining, listed, receipt_statuses, observations, versions, covered, list_paths, no_report):
    by_period = _filing_periods(listed)
    facts = defaultdict(set)
    for observation in observations:
        if observation.metric == "operating_income":
            facts[observation.filing.corp_code, pd.Timestamp(observation.end)].add(observation.scope)
    versioned = set(versions.loc[versions.operating_income_q.notna(), ["corp_code", "period_end", "scope"]]
                    .itertuples(index=False, name=None))
    global_windows = sorted(tuple(pd.to_datetime(day, format="%Y%m%d") for day in path.name.split("_")[:2])
                            for path in list_paths if re.fullmatch(r"\d{8}_\d{8}_ALL\.json", path.name))
    audit = Counter()
    for target in remaining.itertuples(index=False):
        key = (target.corp_code, target.period_end)
        receipts = [row["rcept_no"] for _, row in matching_receipts(target, by_period)]
        states = {receipt_statuses.get(receipt, "pending") for receipt in receipts}
        windows = global_windows
        if target.corp_code in covered:
            windows = [(covered[target.corp_code], pd.Timestamp("2012-12-31")), *windows]
        searched = window_covered(target.period_end + pd.Timedelta(days=1),
                                  target.last_needed_on - pd.Timedelta(days=1), windows)
        if (*key, target.scope) in versioned:
            reason = "availability_or_amendment_gap"
        elif target.scope in facts[key]:
            reason = "quarter_conversion_unverified"
        elif "pending" in states:
            reason = "document_collection_pending"
        elif "verification_incomplete" in states:
            reason = "statement_or_period_unverified"
        elif facts[key]:
            reason = "operating_income_other_scope"
        elif "document_missing" in states:
            reason = "document_unavailable"
        elif states == {"account_not_disclosed"}:
            reason = "identified_statements_no_account"
        elif states:
            reason = "operating_income_period_or_definition_unverified"
        elif searched:
            reason = "no_periodic_report_found_before_signal"
        elif key in no_report:
            reason = "prior_no_exact_report_comparative_search_pending"
        else:
            reason = "receipt_search_incomplete"
        period = "2009_q4" if target.period_end == FIRST else "2010_2013"
        audit[f"residual_{period}_{reason}"] += 1
    return audit


def atomic_parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as file:
        temporary = Path(file.name)
    try:
        rows.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def only_target_versions(versions, targets):
    keys = TARGET_COLUMNS[:4]
    versions = versions.merge(targets[keys + ["last_needed_on"]], on=keys, how="inner")
    return versions.loc[versions.available_on.le(versions.last_needed_on)].drop(columns="last_needed_on")


def handoff_receipts(root):
    manifest = root / "private/step38_handoff_replay/range_manifest.json"
    return set(json.loads(manifest.read_bytes())) if manifest.is_file() else set()


def api_document_receipts(cache, root):
    return {path.stem for path in (cache / "archives/document").glob("*.zip")} - handoff_receipts(root)


def snapshot_versions(versions, targets, receipts):
    versions = only_target_versions(versions, targets)
    return versions.loc[versions.rcept_no.isin(receipts) | versions.prior_rcept_no.isin(receipts)]


def cached_snapshot(targets, *, root, cache, calendar, manifest, workers):
    """Write an offline snapshot of the targeted evidence supported by currently cached API documents."""
    days = sessions(calendar)
    corps = set(targets.corp_code)
    paths = (root / "data/raw/dart_disclosure/list").glob("*_ALL.json")
    listed = cached_disclosures(paths, days, corps, last_signal=targets.last_needed_on.max())
    previous_collection(manifest, days, corps, listed)
    with checkpoint(cache) as db:
        checkpoint_disclosures(db, listed, days, corps)
    document_cache = cache / "archives/document"
    api_receipts = api_document_receipts(cache, root)
    by_period = _filing_periods(listed)
    relevant = targets.loc[[any(row["rcept_no"] in api_receipts for _, row in matching_receipts(target, by_period))
                            for target in targets.itertuples(index=False)]]
    candidates = candidate_receipts(relevant, listed)
    roots = [document_cache, *(root / path for path in ARCHIVE_ROOTS)]
    archives = archive_index(roots, {row["rcept_no"] for row in candidates})
    cached = [row for row in candidates if row["rcept_no"] in archives]
    observations, audit = replay_documents(cached, archives, {}, workers)
    versions, _ = quarter_versions(observations, amendments=amendment_dates(listed))
    versions = snapshot_versions(versions, relevant, api_receipts)
    output = cache / "historical_versions_partial.parquet"
    atomic_parquet(output, versions)
    return dict(partial_api_zips=len(api_receipts), partial_scope_gaps=len(relevant), partial_versions=len(versions),
                partial_operating_income_versions=int(versions.operating_income_q.notna().sum()),
                partial_document_replay=audit["reused_document_zip"], output=str(output))


def collect(targets, *, root, cache, calendar, manifest, list_budget, api_budget, key_file, workers):
    if targets.empty:
        versions, _ = quarter_versions([])
        return versions, Counter(target_quarters=0, target_companies=0, document_api_calls=0, list_api_calls=0)
    days = sessions(calendar)
    corp_codes = set(targets.corp_code)
    list_paths = tuple((root / "data/raw/dart_disclosure/list").glob("*_ALL.json"))
    listed = cached_disclosures(list_paths, days, corp_codes, last_signal=targets.last_needed_on.max())
    audit = Counter(cached_list_receipts=len(listed), target_quarters=len(targets),
                    target_companies=len(corp_codes))
    attempted, no_report, prior_audit = previous_collection(manifest, days, corp_codes, listed)
    audit.update(prior_audit)
    with checkpoint(cache) as db:
        covered = checkpoint_disclosures(db, listed, days, corp_codes)
    audit["early_list_searches_in_checkpoint"] = len(covered)
    client = FilingArchives(cache / "archives")
    client.max_calls = api_budget
    archive_roots = [client.cache / "document", *(root / path for path in ARCHIVE_ROOTS)]
    candidates = candidate_receipts(targets, listed)
    archives = archive_index(archive_roots, {row["rcept_no"] for row in candidates})
    if api_budget:
        client.key = signed_key(key_file)
    receipts_before = set(listed)
    search_starts = earlier_searches(targets, listed, no_report)
    search_starts = {corp: period for corp, period in search_starts.items()
                     if corp not in covered or period < covered[corp]}
    audit["target_issuers_needing_earlier_list"] = len(search_starts)
    print(f"Matched {len(archives)} local documents and identified {len(search_starts)} earlier issuer-list searches.",
          flush=True)
    completed_searches = 0
    with checkpoint(cache) as db:
        for corp, period in search_starts.items():
            client.max_calls = min(list_budget, api_budget)
            try:
                rows = pages(db, client, {"corp_code": corp, "bgn_de": period.strftime("%Y%m%d"),
                                         "end_de": "20121231"}, offline=not list_budget)
                add_list_rows(listed, rows, days, corp_codes)
                completed_searches += 1
                covered[corp] = period
                if completed_searches % 100 == 0:
                    print(f"Completed {completed_searches} earlier disclosure searches ({client.calls} API calls).",
                          flush=True)
            except StopFetch as error:
                if str(error).startswith(("configured API", "Uncached list page")):
                    continue
                audit["disclosure_search_stopped"] += 1
                client.stopped = str(error)
                print(str(error), flush=True)
                break
    audit["earlier_list_searches_completed"] = completed_searches
    audit["list_api_calls"] = client.calls
    client.max_calls = api_budget
    candidates = candidate_receipts(targets, listed)
    newly_listed = {row["rcept_no"] for row in candidates} - receipts_before
    if newly_listed:
        archives.update(archive_index(archive_roots, newly_listed))
    cached = [row for row in candidates if row["rcept_no"] in archives]
    print(f"Replaying {len(cached)} existing document ZIPs for {len(targets)} prioritized scope gaps.", flush=True)
    receipt_statuses = {}
    observations, audit_cached = replay_documents(cached, archives, receipt_statuses, workers)
    audit.update(audit_cached)
    amendments = amendment_dates(listed)
    cached_versions, _ = quarter_versions(observations, amendments=amendments)
    remaining = unexplained_gaps(targets, cached_versions)
    audit["scope_gaps_after_local_zip_replay"] = len(remaining)
    candidates = candidate_receipts(remaining, listed)
    audit["candidate_receipts"] = len(candidates)
    audit["list_verified_receipts"] = len(listed)
    uncached = [row for row in candidates if row["rcept_no"] not in archives]
    print(json.dumps({"scope_gaps": len(targets), "scope_gaps_after_local_zip_replay": len(remaining),
                      "candidate_receipts": len(candidates), "uncached_receipts": len(uncached),
                      "list_api_calls": audit["list_api_calls"]}, sort_keys=True), flush=True)

    def publish_partial(fresh):
        partial, _ = quarter_versions([*observations, *fresh], amendments=amendments)
        partial = snapshot_versions(partial, targets, api_document_receipts(cache, root))
        atomic_parquet(cache / "historical_versions_partial.parquet", partial)

    fresh, audit_live = collect_documents(uncached, client, attempted, receipt_statuses,
                                         offline=not api_budget, workers=workers, progress=publish_partial)
    observations.extend(fresh)
    versions, conversions = quarter_versions(observations, amendments=amendments)
    audit.update(audit_live)
    audit.update(conversions)
    audit["document_api_calls"] = client.calls - audit["list_api_calls"]
    audit["target_company_quarters"] = len(targets[["corp_code", "period_end"]].drop_duplicates())
    audit["target_versions"] = len(versions)
    keys = TARGET_COLUMNS[:3]
    versions = only_target_versions(versions, targets)
    recovered = versions.loc[versions.operating_income_q.notna(), keys]
    audit["recovered_company_quarter_scopes"] = len(recovered.drop_duplicates())
    audit["recovered_company_quarters"] = len(recovered.drop(columns="scope").drop_duplicates())
    audit["recovered_companies"] = recovered.corp_code.nunique()
    new_receipts = api_document_receipts(cache, root)
    audit["new_document_zips_in_cache"] = len(new_receipts)
    new_versions = versions.loc[versions.operating_income_q.notna()
                                & (versions.rcept_no.isin(new_receipts) | versions.prior_rcept_no.isin(new_receipts))]
    audit["recovered_company_quarters_from_new_documents"] = len(new_versions[["corp_code", "period_end"]].drop_duplicates())
    audit["recovered_companies_from_new_documents"] = new_versions.corp_code.nunique()
    unresolved = unexplained_gaps(targets, versions)
    audit["scope_gaps_remaining_after_collection"] = len(unresolved)
    audit.update(residual_audit(unresolved, listed, receipt_statuses, observations, versions, covered, list_paths, no_report))
    for name, is_2009 in (("2009_q4", True), ("2010_2013", False)):
        for label, rows in (("target", targets), ("recovered", recovered), ("recovered_from_new_documents", new_versions)):
            period_rows = rows.loc[rows.period_end.eq(FIRST).eq(is_2009), keys].drop_duplicates()
            audit[f"{label}_{name}_scope_gaps"] = len(period_rows)
            audit[f"{label}_{name}_company_quarters"] = len(period_rows.drop(columns="scope").drop_duplicates())
    if client.stopped:
        status = re.search(r"\b(?:status|HTTP) (\d{3})\b", client.stopped)
        audit[f"collection_stop_{status[1] if status else 'network_or_protocol'}"] += 1
    return versions, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--inputs", type=Path, default=Path("private/step38_inputs"))
    parser.add_argument("--cache", type=Path, default=Path("private/step38_historical"))
    parser.add_argument("--sample", type=Path, help="PIT signal universe, defaults to the STEP 37 fixed sample")
    parser.add_argument("--history", type=Path, action="append", default=[])
    parser.add_argument("--min-known", type=int, default=13)
    parser.add_argument("--api-budget", type=int, default=0)
    parser.add_argument("--list-budget", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="Workers for archive replay and document retrieval")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--snapshot-cached", action="store_true", help="Write a partial result without API calls")
    parser.add_argument("--calendar", type=Path, default=Path(
        "data/processed/05_data_collection/run_20261204_190320_742594/prior/calendar.parquet"))
    args = parser.parse_args()
    if not 0 <= args.list_budget <= args.api_budget:
        parser.error("list budget must be between zero and the total API budget")
    if args.workers < 1:
        parser.error("workers must be positive")
    supplement = args.inputs / "outputs/quarterly_financial_supplement"
    manifest = supplement / "collection_manifest.csv"
    if args.snapshot_cached:
        if args.api_budget or args.list_budget or args.plan_only:
            parser.error("cached snapshots do not select new targets or make API calls")
        targets = pd.read_parquet(args.cache / "target_gaps.parquet")
        summary = cached_snapshot(targets, root=args.root, cache=args.cache, calendar=args.calendar,
                                  manifest=manifest, workers=args.workers)
        print(json.dumps(summary, sort_keys=True))
        return
    columns = ["dt", "corp_code", "market", "taxonomy_version", "industry_raw"]
    if args.sample:
        sample = pd.read_parquet(args.sample, columns=columns + ["close", "bps_krw", "industry_timing_ok"])
    else:
        sample = pd.read_parquet(args.inputs / "data/processed/37_relative_valuation_rim_validation/"
                                 "relative_undervaluation_monthly.parquet", columns=columns + ["target_pbr"])
    if args.history:
        history = pd.concat([pd.read_parquet(path) for path in args.history], ignore_index=True)
    else:
        history = pd.concat([
            inputs.load_history(args.inputs),
            inputs.pre2014_versions(pd.read_parquet(args.inputs / inputs.PRE2014)),
            version_rows(supplement / "financial_history_supplement.parquet", scoped_history=True),
        ], ignore_index=True)
    targets = select_target_gaps(sample, history, min_known=args.min_known)
    args.cache.mkdir(parents=True, exist_ok=True)
    atomic_parquet(args.cache / "target_gaps.parquet", targets)
    if args.plan_only:
        print(f"Selected {len(targets):,} company-quarter-scope gaps across {targets.corp_code.nunique():,} issuers.")
        return
    versions, audit = collect(targets, root=args.root, cache=args.cache, calendar=args.calendar,
                              manifest=manifest, list_budget=args.list_budget,
                              api_budget=args.api_budget, key_file=args.root / ".env", workers=args.workers)
    atomic_parquet(args.cache / "historical_versions.parquet", versions)
    atomic_bytes(args.cache / "collection_audit.json", json.dumps(dict(audit), indent=2, sort_keys=True).encode())
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
