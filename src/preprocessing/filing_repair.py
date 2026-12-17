"""Audit and repair STEP 10 using receipt-versioned evidence and a separate checkpoint."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from decimal import Decimal
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import sqlite3
import zipfile

from lxml import etree
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.preprocessing.collect_filing_financials import read_sessions, write_csv
from src.preprocessing.filing_facts import METRICS, QUARTER, ParserDiagnostics, document_facts, xbrl_facts
from src.preprocessing.filing_repair_coverage import write_coverage_reports
from src.preprocessing.filing_repair_integrate import merge_recoveries, method_execution
from src.preprocessing.filing_repair_scope import collect_scope_evidence, scope_summary
from src.preprocessing.filing_repair_rules import (
    OFS_METRIC, VERSION, as_date, derive_quarters, fiscal_starts, identity, quarter_duration,
    reconcile, recovery_record, status_for, valid_date,
)
from src.preprocessing.filing_repair_sources import (
    RepairArchives, api_facts, iter_bulk_candidates, list_filing_candidates, viewer_fallback,
)
from src.quality.filing_archive import ROOT, StopFetch

STAGE = "11_filing_financial_repair"
STEP10 = "10_filing_financials"
PROCESSED = Path("data/processed/filing_and_valuation")
UNMAPPED = Path("outputs") / STEP10 / "tables/unmapped_requests.csv"
FACT_EXTRAS = ("account_id", "account_name", "unit", "period_start", "period_end", "source_type",
               "source_reference", "recovery_method", "verification_status", "parser_version",
               "calculation_formula", "component_evidence", "archive_sha256")
REPORT_TITLE = re.compile(r"^(?:\s*\[[^]]+\]\s*)*(사업|반기|분기)\s*보고서\s*\((\d{4})\.(\d{1,2})\)")


def text(value):
    return "" if value is None or pd.isna(value) else str(value)[:10] if isinstance(value, (date, pd.Timestamp)) else str(value)


def open_checkpoint(path, baseline):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = sqlite3.connect(path)
    state.execute("PRAGMA journal_mode=WAL")
    with state:
        state.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT)")
        state.execute("""CREATE TABLE IF NOT EXISTS result (
            receipt TEXT NOT NULL, pass TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(receipt, pass)
        )""")
        with baseline.open("rb") as stream:
            signature = hashlib.file_digest(stream, "sha256").hexdigest()
        state.execute("INSERT OR IGNORE INTO config VALUES ('baseline', ?)", (signature,))
    if state.execute("SELECT value FROM config WHERE key='baseline'").fetchone() != (signature,):
        state.close()
        raise ValueError("checkpoint does not match the receipt snapshot")
    return state


def load_relevant_facts(path, receipts):
    result = defaultdict(list)
    columns = ("rcept_no", "corp_code", "ticker", "fs_div", "metric", "start", "end", "currency",
               "amount", "precision_unit", "fiscal_start", "reference", "duration", "period_role",
               "receipt_date", "available_date", "report_period_end")
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=100_000, columns=list(columns)):
        frame = batch.to_pandas()
        current = frame.period_role.eq("current") & frame.end.eq(frame.report_period_end)
        relevant = frame.rcept_no.isin(receipts) & current & frame.metric.isin(set(METRICS) | set(OFS_METRIC.values()))
        for row in frame.loc[relevant].to_dict("records"):
            result[row["rcept_no"]].append(row)
    return result


def metadata_candidates(raw, metadata, sessions, baseline, unmapped, pr33_receipts=()):
    """Link official metadata to the exact issuer, named period and report kind."""
    filings = pd.read_parquet(raw / "dart/filings.parquet")
    headers = filings.drop_duplicates("rcept_no", keep=False).set_index("rcept_no")
    meta = pd.read_parquet(metadata)
    meta = meta[meta.rcept_dt_source.eq("actual")].copy()
    unknown_numbers = {row["rcept_no"] for row in baseline if row["report_code"] not in QUARTER}
    meta = meta[meta.reprt_code.isin(QUARTER) | meta.rcept_no.isin(unknown_numbers)].copy()
    meta["report_period_end"] = pd.to_datetime(
        {"year": meta.period_year, "month": meta.period_month, "day": 1}, errors="coerce"
    ) + pd.offsets.MonthEnd(0)
    meta = meta.dropna(subset=["report_period_end", "rcept_dt"])
    years = meta.dropna(subset=["bsns_year"]).drop_duplicates("rcept_no", keep=False)
    year_by_receipt = dict(zip(years.rcept_no, years.bsns_year.astype(int)))
    unknown_corporations = {row["corp_code"] for row in baseline if row["rcept_no"] in unknown_numbers}
    annual_by_issuer = defaultdict(list)
    for row in meta.loc[meta.corp_code.isin(unknown_corporations) & meta.reprt_code.eq("11011")].itertuples(index=False):
        if (name := REPORT_TITLE.match(text(row.report_nm))) and name[1] == "사업":
            annual_by_issuer[(row.corp_code, row.stock_code)].append((row.report_period_end, row.rcept_dt))
    meta = meta.loc[meta.corp_code.isin(unmapped.corp_code) | meta.rcept_no.isin(pr33_receipts) |
                    meta.rcept_no.isin(unknown_numbers)]
    original = {row["rcept_no"]: row for row in baseline}
    by_period = defaultdict(list)
    by_receipt = {}
    for row in meta.itertuples(index=False):
        if not re.fullmatch(r"[A-Z0-9]{6}", text(row.stock_code)) or not re.fullmatch(r"\d{8}", text(row.corp_code)):
            continue
        title = REPORT_TITLE.match(text(row.report_nm))
        if not title:
            continue
        end = row.report_period_end.date()
        if (int(title[2]), int(title[3])) != (end.year, end.month):
            continue
        code = text(row.reprt_code)
        if code not in QUARTER and title[1] == "분기":
            anchors = [period for period, received in annual_by_issuer[(row.corp_code, row.stock_code)]
                       if period < row.report_period_end and received < row.rcept_dt]
            if anchors:
                latest = max(anchors)
                elapsed = (end.year - latest.year) * 12 + end.month - latest.month
                code = {3: "11013", 9: "11014"}.get(elapsed, "")
        label = {"11011": "사업", "11012": "반기", "11013": "분기", "11014": "분기"}.get(code)
        if title[1] != label:
            continue
        index = sessions.searchsorted(row.rcept_dt, side="right")
        if index == len(sessions):
            continue
        receipt = str(row.rcept_no)
        item = {
            "ticker": row.stock_code, "corp_code": row.corp_code, "rcept_no": receipt,
            "receipt_date": text(row.rcept_dt), "available_date": text(sessions[index]),
            "correction_tag": text(row.amend_tag), "report_code": code,
            "report_period_end": str(end), "task": "receipt_mapping_repair", "cached_current_accounts": 0,
            "xbrl_status": "", "document_status": "", "collection_status": "newly_mapped",
            "missing_accounts": "|".join(METRICS), "verification_issues": "", "ambiguous_keys": 0, "fact_count": 0,
        }
        if not valid_date(item, sessions):
            continue
        if receipt in headers.index:
            header = headers.loc[receipt]
            if header.corp_code != item["corp_code"] or header.stock_code != item["ticker"]:
                continue
        if receipt in original:
            baseline_row = original[receipt]
            if any(baseline_row[key] != item[key] for key in ("ticker", "corp_code", "report_period_end", "receipt_date")):
                continue
        if receipt in unknown_numbers and code in QUARTER:
            year_by_receipt[receipt] = end.year
        elif not pd.isna(row.bsns_year):
            year_by_receipt[receipt] = int(row.bsns_year)
        by_period[(item["ticker"], item["corp_code"])].append((item, row.fye_month, bool(row.fye_assumed)))
        by_receipt[receipt] = item

    mapping_issues = []
    expanded = {receipt: by_receipt[receipt] for receipt in pr33_receipts
                if receipt in by_receipt and receipt not in original}
    for request in unmapped.to_dict("records"):
        receipt = request["rcept_no"]
        eligible = by_period[(request["ticker"], request["corp_code"])]
        search_end, search_code, min_date = None, "", None
        if request["reason"] == "filing_deadline_extension" and receipt in headers.index:
            notice = headers.loc[receipt]
            match = re.search(r"(사업|반기|분기)보고서\s*제출기한\s*연장신고서\s*\((\d{4})\.(\d{1,2})\)", text(notice.report_nm))
            report_codes = {"사업": {"11011"}, "반기": {"11012"}, "분기": {"11013", "11014"}}
            if match and len(report_codes[match[1]]) == 1:
                search_end = (pd.Timestamp(int(match[2]), int(match[3]), 1) + pd.offsets.MonthEnd(0)).date()
                search_code = next(iter(report_codes[match[1]]))
                min_date = date(int(receipt[:4]), int(receipt[4:6]), int(receipt[6:8]))
            matches = [item for item, _, _ in eligible
                       if match and item["report_period_end"][:7] == f"{int(match[2]):04d}-{int(match[3]):02d}"
                       and item["report_code"] in report_codes[match[1]]
                       and item["receipt_date"].replace("-", "") > receipt[:8]]
        elif request["reason"] == "receipt_list_gap":
            q = int(request["fiscal_quarter"])
            y = int(request["fiscal_year"])
            ends = {int(fye) for item, fye, assumed in eligible if not assumed and not pd.isna(fye)
                    and abs(as_date(item["report_period_end"]).year - y) <= 1}
            if len(ends) == 1:
                fye = next(iter(ends))
                month = (fye + q * 3 - 1) % 12 + 1
                search_end = (pd.Timestamp(y - int(month > fye), month, 1) + pd.offsets.MonthEnd(0)).date()
                search_code = {quarter: code for code, quarter in QUARTER.items()}[q]
            # An inferred fiscal end is held for review. Never substitute a calendar quarter.
            matches = [item for item, fye, assumed in eligible
                       if not assumed and not pd.isna(fye) and QUARTER[item["report_code"]] == q
                       and (end := as_date(item["report_period_end"])).month == ((int(fye) + q * 3 - 1) % 12 + 1)
                       and end.year + int(end.month > int(fye)) == y]
        else:
            matches = []
        for item in matches:
            if item["rcept_no"] not in original:
                expanded[item["rcept_no"]] = item
        mapping_issues.append(request | {
            "candidate_receipts": "|".join(sorted(item["rcept_no"] for item in matches)),
            "search_status": "period_metadata_match" if matches else "official_list_query_needed",
            "next_source": "" if matches else "OpenDART:list.json:pblntf_ty=A",
            "target_end": str(search_end or ""), "report_code": search_code, "minimum_receipt_date": str(min_date or ""),
        })
    overrides = {}
    for receipt, item in by_receipt.items():
        if receipt in original and original[receipt]["report_code"] not in QUARTER:
            overrides[receipt] = item["report_code"]
    return expanded, overrides, year_by_receipt, mapping_issues


def search_unmapped(mappings, expanded, baseline_index, archives, sessions, limit=None):
    queries = 0
    for mapping in mappings:
        if (mapping["candidate_receipts"] or not mapping["target_end"]
                or (not archives.cache_only and mapping["search_status"] in {"official_list_000", "official_list_013"})):
            continue
        if limit is not None and queries >= limit:
            break
        queries += 1
        matches, status = list_filing_candidates(
            archives, mapping, as_date(mapping["target_end"]), mapping["report_code"], sessions,
            min_received=as_date(mapping["minimum_receipt_date"]),
        )
        if status != "cache_miss":
            mapping["search_status"] = f"official_list_{status}"
        mapping["candidate_receipts"] = "|".join(item["rcept_no"] for item in matches)
        for item in matches:
            number = item["rcept_no"]
            if number not in baseline_index:
                expanded.setdefault(number, item)


def parse_source(parser, path, identifier, end):
    diagnostics = ParserDiagnostics()
    if path is None:
        return [], diagnostics
    try:
        return parser(path, identifier, end, diagnostics=diagnostics, include_components=True), diagnostics
    except (ValueError, etree.XMLSyntaxError, zipfile.BadZipFile, OSError):
        reason = "parser_xbrl_error" if parser is xbrl_facts else "parser_document_error"
        diagnostics.reasons[reason] += 1
        return [], diagnostics


def repair_one(row, baseline, archives, sessions, fiscal_year, max_viewer_calls=0):
    receipt = row["rcept_no"]
    end = as_date(row["report_period_end"])
    code = row["report_code"]
    reasons, mapping = Counter(), Counter()
    if code not in QUARTER:
        reasons["unknown_report_code"] += 1
    if not valid_date(row, sessions):
        reasons["receipt_or_availability_unverified"] += 1
    if reasons:
        return {"additions": [], "inputs": [], "conflicts": [], "reasons": dict(reasons), "mapping": [],
                "archive": {}, "cfs_seen": False, "ofs_only": False}
    x_archive, x_status = archives.get(receipt, code)
    d_archive, d_status = archives.get(receipt)
    x, xd = parse_source(xbrl_facts, x_archive, row["corp_code"], end)
    d, dd = parse_source(document_facts, d_archive, receipt, end)
    viewer_status = ""
    if d_archive is None and (max_viewer_calls or (archives.cache / "viewer" / receipt / "main.html").is_file()):
        viewed, evidence, viewer_status = viewer_fallback(archives, receipt, end, max_viewer_calls)
        d.extend(viewed)
        dd.reasons.update(evidence.reasons)
        dd.account_mapping.update(evidence.account_mapping)
        dd.scopes.update(evidence.scopes)
        dd.cfs_absence_evidence.update(evidence.cfs_absence_evidence)
        for key, currencies in evidence.statement_currencies.items():
            dd.statement_currencies[key].update(currencies)
    reasons.update(xd.reasons)
    reasons.update(dd.reasons)
    mapping.update(xd.account_mapping)
    mapping.update(dd.account_mapping)
    if x_archive is None and d_archive is None and not d:
        reasons["archive_not_available"] += 1
    scopes = xd.scopes | dd.scopes
    baseline_scopes = {entry["fs_div"] for entry in baseline}
    ofs_only = dd.ofs_only_confirmed and "CFS" not in scopes | baseline_scopes
    if ofs_only:
        reasons["no_consolidated_statements_confirmed"] += 1
    elif "OFS" in scopes | baseline_scopes and "CFS" not in scopes | baseline_scopes:
        reasons["separate_statements_cfs_unconfirmed"] += 1
    quarter = QUARTER[code]
    raw = [f for f in chain(x, d) if f.end == end]
    starts = fiscal_starts(raw, end, quarter)
    for previous in baseline:
        if previous["fiscal_start"]:
            starts.setdefault(previous["fs_div"], as_date(previous["fiscal_start"]))
    accepted, conflicts = reconcile(raw, dd.statement_currencies, end)
    blocked = {key for key, _, _ in conflicts}
    current_cfs = {f.metric for f in accepted.values() if f.fs_div == "CFS" and quarter_duration(f, quarter, starts.get("CFS"))}
    current_cfs |= {entry["metric"] for entry in baseline if entry["fs_div"] == "CFS"}
    api_status = ""
    if set(METRICS) - current_cfs and fiscal_year is not None:
        scope = "OFS" if ofs_only else "CFS"
        known_period = scope in xd.scopes or any(key[0] == scope for key in dd.statement_currencies) or scope in baseline_scopes
        if known_period and fiscal_year >= 2015:
            payload = archives.full_accounts(row, scope, fiscal_year)
            from_api, api_status = api_facts(payload, row, scope, starts.get(scope), fiscal_year, period_confirmed=True)
            if from_api:
                raw.extend(from_api)
                accepted, conflicts = reconcile(raw, dd.statement_currencies, end)
                blocked = {key for key, _, _ in conflicts}
        else:
            api_status = "api_unsupported_period" if fiscal_year < 2015 else "api_period_unverified"
    if api_status and api_status != "000":
        reasons.update(f"full_accounts_{status}" for status in api_status.split("|"))
    identities = identity(accepted, blocked, raw)
    output, quarter_inputs = [], []
    target_metrics = set(METRICS) | (set(OFS_METRIC.values()) if ofs_only else set())
    by_base = defaultdict(list)
    for original in baseline:
        by_base[(original["fs_div"], original["metric"])].append(original)
    hash_cache = {}
    for fact, formula, components in chain(((f, "", ()) for f in accepted.values()), identities):
        if fact.metric not in target_metrics or (fact.fs_div != "CFS" and not ofs_only):
            continue
        classified = quarter_duration(fact, quarter, starts.get(fact.fs_div))
        if not classified:
            reasons["period_or_duration_unverified"] += 1
            continue
        if classified == "ytd" and quarter == 1:
            classified = "quarter_and_ytd"
        existing = by_base[(fact.fs_div, fact.metric)]
        if any(a["currency"] != fact.currency for a in existing):
            reasons["baseline_currency_disagreement"] += 1
            category = "BS" if fact.start is None else "IS"
            if fact.source not in {"document", "official_document"} or dd.statement_currencies.get((fact.fs_div, category)) != {fact.currency}:
                continue
        matching = [a for a in existing if a["start"] == str(fact.start or "") and a["currency"] == fact.currency]
        if any(abs(Decimal(a["amount"]) - fact.amount) >
               (Decimal(a["precision_unit"]) + fact.precision_unit) / 2 for a in matching):
            conflicts.append((fact.key, "baseline_amount_disagreement", [fact]))
            continue
        recovery = recovery_record(row, fact, classified, formula=formula, components=components)
        recovery["fiscal_start"] = str(starts.get(fact.fs_div) or "")
        source_path = x_archive if fact.source == "xbrl" else d_archive if fact.source == "document" else None
        if source_path:
            if source_path not in hash_cache:
                with source_path.open("rb") as stream:
                    hash_cache[source_path] = hashlib.file_digest(stream, "sha256").hexdigest()
            recovery["archive_sha256"] = hash_cache[source_path]
        if classified in {"annual", "ytd", "quarter_and_ytd", "quarter"} and fact.metric in METRICS[:2]:
            quarter_inputs.append(recovery)
        if not matching:
            output.append(recovery)
    if conflicts or row.get("verification_issues"):
        reasons["conflict_requires_review"] += len(conflicts) or 1
    if mapping and any(key[-1] == "unmapped" for key in mapping):
        reasons["unrecognized_accounts_observed"] += 1
    if not reasons:
        reasons["no_confirmed_target_value"] += 1
    conflict_rows = [
        {"rcept_no": receipt, "fs_div": key[0], "metric": key[1], "period_start": str(key[2] or ""),
         "period_end": str(key[3]), "currency": key[4], "issue": issue,
         "evidence": json.dumps([{"source": f.source, "reference": f.reference, "amount": str(f.amount)}
                                  for f in versions], ensure_ascii=False)}
        for key, issue, versions in conflicts
    ]
    return {"additions": output, "inputs": quarter_inputs, "conflicts": conflict_rows, "reasons": dict(reasons),
            "mapping": [list(key) + [count] for key, count in mapping.items()],
            "archive": {"xbrl": x_status, "document": d_status, "full_accounts": api_status, "viewer": viewer_status},
            "cfs_seen": "CFS" in scopes, "ofs_only": ofs_only,
            "cfs_absence_evidence": sorted(dd.cfs_absence_evidence)}


def process(state, rows, current, archives, sessions, years, args):
    pass_name = f"{VERSION}-{'cache' if archives.cache_only else 'live'}"
    completed = set() if args.recheck else {
        number for number, in state.execute("SELECT receipt FROM result WHERE pass=?", (pass_name,))
    }
    pending = [row for row in rows if row["rcept_no"] not in completed][:args.max_new]
    if args.dry_run:
        plan = Counter()
        for row in pending:
            receipt, code = row["rcept_no"], row["report_code"]
            if code in QUARTER and valid_date(row, sessions):
                plan["document", archives.archive_plan(receipt)] += 1
                plan["xbrl", archives.archive_plan(receipt, code)] += 1
        print(f"targets={len(rows)} pending={len(pending)} endpoint_plan={dict(plan)} "
              f"additional_full_api_queries_at_most={0 if archives.cache_only else len(pending)}", flush=True)
        return
    for index, row in enumerate(pending, 1):
        if args.max_api_calls is not None and archives.api_calls >= args.max_api_calls:
            print(f"API budget reached after {index - 1} receipts", flush=True)
            break
        receipt = row["rcept_no"]
        try:
            result = repair_one(row, current.get(receipt, []), archives, sessions, years.get(receipt), args.max_viewer_calls)
        except StopFetch as error:
            print(f"Stopped at {receipt}: {error}", flush=True)
            return False
        result["resolved_report_code"] = row["report_code"]
        with state:
            state.execute(
                "INSERT INTO result VALUES (?, ?, ?) ON CONFLICT(receipt, pass) DO UPDATE SET payload=excluded.payload",
                          (receipt, pass_name, json.dumps(result, ensure_ascii=False)))
        if index % 1000 == 0:
            print(f"processed_this_run={index}/{len(pending)} api_calls={archives.api_calls}", flush=True)
    print(f"checkpoint={state.execute('SELECT COUNT(DISTINCT receipt) FROM result').fetchone()[0]} "
          f"api_calls={archives.api_calls} viewer_calls={archives.viewer_calls}", flush=True)
    return True


def outputs(state, rows, current, baseline_facts, destination, tables, bulk_paths, mappings, archives, args):
    destination.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    results = {}
    for receipt, phase, data in state.execute("SELECT receipt, pass, payload FROM result ORDER BY receipt, pass"):
        if phase.startswith(f"{VERSION}-"):
            results[receipt] = json.loads(data)
    if args.parser_checkpoint:
        parser_uri = args.parser_checkpoint.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(parser_uri, uri=True)) as cache_state:
            for receipt, data in cache_state.execute("SELECT receipt, payload FROM result ORDER BY receipt, pass"):
                replay = json.loads(data)
                observed = results.get(receipt, {})
                if replay.get("mapping"):
                    observed["mapping"] = replay["mapping"]
                if replay.get("cfs_seen"):
                    observed["cfs_seen"] = True
                if replay.get("ofs_only"):
                    observed["ofs_only"] = True
                for name, status in replay.get("archive", {}).items():
                    if status == "000":
                        observed.setdefault("archive", {})[name] = status
                combined_reasons = Counter(observed.get("reasons", {}))
                combined_reasons |= Counter(replay.get("reasons", {}))
                observed["reasons"] = dict(combined_reasons)
                observed.setdefault("inputs", [])
                observed.setdefault("additions", [])
                observed.setdefault("conflicts", [])
                results[receipt] = observed
    scope = collect_scope_evidence(rows, current, results, archives, args.major_scope)
    scope_by_receipt = {row["rcept_no"]: row for row in scope}
    bulk_pairs = set()
    if args.bulk_candidates and args.bulk_candidates.is_file():
        bulk = pd.read_parquet(args.bulk_candidates, columns=["rcept_no", "fs_div", "metric"])
        bulk_pairs.update(bulk.loc[bulk.fs_div.eq("CFS"), ["rcept_no", "metric"]]
                          .drop_duplicates().itertuples(index=False, name=None))
    ofs_only_receipts = {row["rcept_no"] for row in scope if row["status"] == "confirmed_ofs_only"}
    prior = [fact for result in results.values() for fact in result["inputs"]]
    conflicts = [fact for result in results.values() for fact in result["conflicts"]]
    conflicts_by_receipt = defaultdict(list)
    for issue in conflicts:
        conflicts_by_receipt[issue["rcept_no"]].append(issue)
    blocked = {
        (issue["rcept_no"], issue["fs_div"], issue["metric"], issue["currency"])
        for issue in conflicts if issue["period_start"]
    }
    additions = [fact for result in results.values() for fact in result["additions"]]
    history = list(chain.from_iterable(current.values())) + prior
    additions.extend(derive_quarters(prior, history, blocked))
    base = {(receipt, fact["fs_div"], fact["metric"]) for receipt, values in current.items() for fact in values}
    additions, merged_conflicts, exclusions = merge_recoveries(rows, current, additions, args.verified_input,
                                                               ofs_only_receipts)
    conflicts.extend(merged_conflicts)
    for issue in merged_conflicts:
        conflicts_by_receipt[issue["rcept_no"]].append(issue)
    by_receipt = defaultdict(list)
    for fact in additions:
        by_receipt[fact["rcept_no"]].append(fact)
    unresolved, repaired = [], []
    account_audit = Counter()
    for original in rows:
        row = dict(original)
        receipt = row["rcept_no"]
        result = results.get(receipt, {})
        if result.get("resolved_report_code") and row["report_code"] != result["resolved_report_code"]:
            row["baseline_report_code"] = row["report_code"]
            row["report_code"] = result["resolved_report_code"]
        for *key, count in result.get("mapping", []):
            account_audit[tuple(key)] += count
        items = current.get(receipt, []) + by_receipt[receipt]
        cfs = {f["metric"] for f in items if f["fs_div"] == "CFS"} & set(METRICS)
        ofs = {f["metric"] for f in items if f["fs_div"] == "OFS"} & set(OFS_METRIC.values())
        original_scope = scope_by_receipt[receipt]
        ofs_only = (receipt in ofs_only_receipts or result.get("ofs_only", False)) and not cfs
        state_name = status_for(row, cfs, ofs, ofs_only=ofs_only, cfs_seen=original_scope["status"] == "confirmed_cfs_exists" or result.get("cfs_seen", False))
        missing = sorted(set(METRICS) - cfs)
        row.update(repair_status=state_name, repaired_missing_accounts="|".join(missing),
                   verified_ofs_only=ofs_only, repair_attempted=bool(result),
                   repair_archive_evidence=json.dumps(result.get("archive", {})),
                   repair_fact_count=len(by_receipt[receipt]))
        repaired.append(row)
        reasons = result.get("reasons", {})
        if not reasons and missing:
            reasons = {"not_processed": 1}
        for metric in missing:
            specific = [issue["issue"] for issue in conflicts_by_receipt[receipt]
                        if issue["metric"] == metric and issue["fs_div"] == "CFS"]
            if code_missing := row["report_code"] not in QUARTER:
                reason = "unknown_report_code"
            elif "receipt_or_availability_unverified" in reasons:
                reason = "receipt_or_availability_unverified"
            elif ofs_only:
                reason = "no_consolidated_statements_confirmed"
            elif specific:
                reason = "unresolved_value_conflict"
            elif (receipt, metric) in bulk_pairs:
                reason = "bulk_candidate_version_unverified"
            elif original_scope["status"] == "ofs_observed_cfs_unverified":
                reason = "ofs_observed_cfs_unverified"
            elif "archive_not_available" in reasons:
                if original_scope.get("major_api_outcome") == "different_receipt_version":
                    reason = "api_other_receipt_version_archive_gap"
                elif "full_accounts_api_unsupported_period" in reasons:
                    reason = "api_unsupported_period_archive_gap"
                else:
                    reason = "archive_access_or_cache_gap"
            else:
                reason = "unresolved" if result else "not_processed"
            unresolved.append({k: row[k] for k in ("ticker", "corp_code", "rcept_no", "report_period_end", "report_code",
                                                   "receipt_date", "available_date", "repair_status")} | {
                "metric": metric, "reason": reason,
                "observed_evidence": json.dumps(reasons, ensure_ascii=False),
                "major_api_outcome": original_scope.get("major_api_outcome", ""),
                "next_source": ("OpenDART:list.json" if code_missing else
                                "compare_receipt_archives" if specific else
                                "OpenDART archives and full accounts; DART viewer; KIND or issuer IR"),
            })
    schema = pq.ParquetFile(baseline_facts).schema_arrow.remove_metadata()
    schema = schema.append(pa.field("archive_sha256", pa.string())) if "archive_sha256" not in schema.names else schema
    for field in FACT_EXTRAS:
        if field not in schema.names:
            schema = schema.append(pa.field(field, pa.string()))
    add_table = pa.Table.from_pylist(additions, schema=schema)
    pq.write_table(add_table, destination / "recovery_provenance.parquet")
    pd.DataFrame(repaired).to_parquet(destination / "repaired_filing_receipts.parquet", index=False)
    pd.DataFrame(unresolved).to_parquet(destination / "unresolved_facts.parquet", index=False)
    combined = destination / "repaired_filing_facts.parquet"
    temporary = combined.with_suffix(".part")
    with pq.ParquetWriter(temporary, schema) as writer:
        for batch in pq.ParquetFile(baseline_facts).iter_batches(batch_size=100_000):
            table = pa.Table.from_batches([batch]).replace_schema_metadata(None)
            for field in FACT_EXTRAS:
                if field not in table.column_names:
                    table = table.append_column(field, pa.nulls(len(table), type=pa.string()))
            writer.write_table(table.select(schema.names))
        writer.write_table(add_table)
    temporary.replace(combined)
    reason_totals = Counter((item["reason"], item["metric"]) for item in unresolved)
    write_csv(tables / "missing_reason_audit.csv",
              ({"reason": reason, "metric": metric, "missing": count}
               for (reason, metric), count in sorted(reason_totals.items())), ["reason", "metric", "missing"])
    write_csv(tables / "account_mapping_audit.csv",
              (dict(zip(["source", "scope", "statement", "account_id", "account_name", "metric", "count"],
                        [*key, count])) for key, count in account_audit.most_common()),
              ["source", "scope", "statement", "account_id", "account_name", "metric", "count"])
    write_csv(tables / "source_conflicts.csv", conflicts,
              ["rcept_no", "fs_div", "metric", "period_start", "period_end", "currency", "issue", "evidence"])
    write_csv(tables / "unmapped_receipt_audit.csv", mappings,
              ["reason", "rcept_no", "ticker", "corp_code", "fiscal_year", "fiscal_quarter",
               "candidate_receipts", "search_status", "next_source",
               "target_end", "report_code", "minimum_receipt_date"])
    if bulk_paths:
        candidates = list(iter_bulk_candidates(bulk_paths, unresolved))
        if candidates:
            pd.DataFrame(candidates).to_parquet(destination / "bulk_candidates.parquet", index=False)
    pd.DataFrame(scope).to_parquet(destination / "scope_evidence.parquet", index=False)
    scope_summary(tables / "scope_coverage.csv", scope, repaired)
    method_execution(tables / "method_execution.csv", repaired, results, scope, mappings, base, additions,
                     args.verified_input, args.bulk_candidates, args.bulk_summary, exclusions)
    print(f"published_receipts={len(repaired)} added_fact_rows={len(additions)} unresolved_cfs_pairs={len(unresolved)}",
          flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("audit", "repair", "report"))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/processed/financial_disclosure_dates.parquet")
    parser.add_argument("--baseline", type=Path, default=ROOT / PROCESSED / STEP10)
    parser.add_argument("--baseline-db", type=Path, default=ROOT / "data/raw/collection.sqlite3")
    parser.add_argument("--pr33", type=Path)
    parser.add_argument("--archive-overflow", type=Path, action="append", default=[])
    parser.add_argument("--legacy-xbrl", type=Path, action="append", default=[])
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--retry-missing", action="store_true")
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--max-api-calls", type=int)
    parser.add_argument("--max-viewer-calls", type=int, default=0)
    parser.add_argument("--search-unmapped", type=int, default=0, metavar="LIMIT",
                        help="search up to LIMIT gap requests against the official list or its cache")
    parser.add_argument("--status", action="append")
    parser.add_argument("--metric", choices=METRICS, action="append")
    parser.add_argument("--bulk", type=Path, action="append", default=[])
    parser.add_argument("--bulk-candidates", type=Path)
    parser.add_argument("--bulk-summary", type=Path)
    parser.add_argument("--major-scope", type=Path)
    parser.add_argument("--parser-checkpoint", type=Path)
    parser.add_argument("--verified-input", type=Path, action="append", default=[])
    parser.add_argument("--receipt", action="append", default=[])
    parser.add_argument("--recheck", action="store_true", help="replay explicitly selected receipt IDs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--private-dir", type=Path, default=ROOT / "private" / STAGE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / PROCESSED / STAGE)
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "outputs" / STAGE / "tables")
    parser.add_argument("--skip-coverage", action="store_true", help="defer coverage summaries until report mode")
    parser.add_argument("--skip-publish", action="store_true", help="update only the checkpoint and archives")
    args = parser.parse_args(argv)
    if any(n is not None and n < 0 for n in (args.max_new, args.max_api_calls, args.max_viewer_calls, args.search_unmapped)):
        parser.error("processing limits must be nonnegative")
    if args.recheck and not args.receipt:
        parser.error("--recheck requires one or more --receipt options")
    base_receipts = args.baseline / "filing_receipts_full.parquet"
    base_facts = args.baseline / "filing_facts_full.parquet"
    baseline_table = pd.read_parquet(base_receipts)
    string_columns = list(baseline_table.select_dtypes(include=["string", "object"]).columns)
    baseline_table[string_columns] = baseline_table[string_columns].fillna("")
    originals = baseline_table.to_dict("records")
    sessions = read_sessions(args.raw_dir / "daily.parquet")
    unmapped = pd.read_csv(ROOT / UNMAPPED, dtype=str, keep_default_na=False)
    pr33_receipts = set(pd.read_parquet(args.pr33, columns=["rcept_no"]).rcept_no) if args.pr33 else set()
    expanded, overrides, years, mappings = metadata_candidates(
        args.raw_dir, args.metadata, sessions, originals, unmapped, pr33_receipts,
    )
    baseline_index = {row["rcept_no"]: row for row in originals}
    archive_roots = (args.raw_dir.parent.parent / "private/10_filing_financials/archives", *args.archive_overflow)
    archives = RepairArchives(overflow=archive_roots, cache=args.private_dir / "archives",
                              cache_only=args.cache_only or args.mode != "repair", retry_missing=args.retry_missing,
                              legacy_documents=(args.raw_dir / "dart_documents_periods",),
                              legacy_xbrl=(args.raw_dir / "dart/_raw/pit", *args.legacy_xbrl),
                              json_caches=(args.raw_dir / "dart/_raw",), key_file=args.key_file)
    archives.transport.max_calls = args.max_api_calls
    original_mode = archives.cache_only
    archives.cache_only = True
    search_unmapped(mappings, expanded, baseline_index, archives, sessions)
    archives.cache_only = original_mode
    if args.search_unmapped and not args.dry_run and not archives.cache_only:
        try:
            search_unmapped(mappings, expanded, baseline_index, archives, sessions, args.search_unmapped)
        except StopFetch as error:
            print(f"Official list search paused: {error}", flush=True)
    rows = [row | {"report_code_candidate": overrides.get(row["rcept_no"], "")} for row in originals] + list(expanded.values())
    processing = []
    for row in rows:
        receipt = row["rcept_no"]
        selected = (row["collection_status"] != "complete" or receipt in args.receipt
                    or row.get("verification_issues"))
        if not selected or (args.receipt and receipt not in args.receipt):
            continue
        if args.status and row["collection_status"] not in args.status:
            continue
        if args.metric and not set(args.metric).intersection(row["missing_accounts"].split("|")):
            if row["collection_status"] != "unknown_report_code":
                continue
        processing.append(row | {"report_code": overrides.get(receipt, row["report_code"])})
    # Parse locally available originals first, then prioritize known unavailability.
    if not archives.cache_only:
        priorities = {"xbrl_and_document_unavailable": 0, "no_recognized_financial_statements": 1, "newly_mapped": 2}
        processing.sort(key=lambda row: (priorities.get(row["collection_status"], 3), row["rcept_no"]))
    checkpoint = args.private_dir / "repair.sqlite3"
    if args.dry_run:
        uri = checkpoint.resolve().as_uri() + "?mode=ro" if checkpoint.is_file() else ":memory:"
        with closing(sqlite3.connect(uri, uri=True)) as state:
            if uri == ":memory:":
                state.execute("CREATE TABLE result (receipt TEXT, pass TEXT, payload TEXT)")
            process(state, processing, {}, archives, sessions, years, args)
        return 0
    if args.mode == "report" and not checkpoint.is_file():
        parser.error("report requires a checkpoint created by audit or repair")
    current = load_relevant_facts(base_facts, baseline_index)
    result = True
    with closing(open_checkpoint(checkpoint, base_receipts)) as state:
        if args.mode != "report":
            result = process(state, processing, current, archives, sessions, years, args)
        if args.skip_publish:
            return int(result is False)
        outputs(state, rows, current, base_facts, args.output_dir, args.tables_dir, args.bulk, mappings, archives, args)
    if not args.skip_coverage:
        write_coverage_reports(args.tables_dir, base_receipts, base_facts,
                               args.output_dir / "repaired_filing_receipts.parquet",
                               args.output_dir / "repaired_filing_facts.parquet",
                               provenance=args.output_dir / "recovery_provenance.parquet", pr33=args.pr33,
                               baseline_db=args.baseline_db, raw_dir=args.raw_dir,
                               archive_paths=(args.raw_dir / "dart_documents_periods",
                                              args.raw_dir / "dart/_raw/pit", *args.archive_overflow))
    return int(result is False)


if __name__ == "__main__":
    raise SystemExit(cli())
