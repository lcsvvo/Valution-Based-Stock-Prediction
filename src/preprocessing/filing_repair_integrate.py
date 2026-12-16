"""Merge source-specific repair outputs without changing any STEP 10 fact."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from src.preprocessing.collect_filing_financials import write_csv
from src.preprocessing.filing_facts import METRICS, QUARTER
from src.preprocessing.filing_repair_rules import OFS_METRIC, as_date

KEY_FIELDS = ("rcept_no", "fs_div", "metric", "currency", "start", "end")
PRIORITY = {
    "direct_xbrl": 0, "direct_document": 1, "alternative_official_source": 2,
    "financial_statement_api": 3, "major_accounts_api": 4, "accounting_identity": 5,
}


def fact_key(row):
    return tuple(row.get(column, "") for column in KEY_FIELDS)


def compatible(left, right):
    try:
        return (abs(Decimal(str(left["amount"])) - Decimal(str(right["amount"])))
                <= (Decimal(str(left["precision_unit"])) + Decimal(str(right["precision_unit"]))) / 2)
    except (KeyError, InvalidOperation, ValueError):
        return False


def valid_external(row, receipt, ofs_only):
    if receipt is None or row.get("verification_status") != "verified_original_currency":
        return False
    for column in ("ticker", "corp_code", "rcept_no", "receipt_date", "available_date", "report_period_end"):
        if str(row.get(column, "")) != str(receipt.get(column, "")):
            return False
    resolved_code = receipt.get("report_code_candidate") or receipt["report_code"]
    if row.get("report_code") != resolved_code or resolved_code not in QUARTER:
        return False
    if not (as_date(row["end"]) == as_date(receipt["report_period_end"])
            and as_date(row["end"]) < as_date(row["receipt_date"]) < as_date(row["available_date"])):
        return False
    scope = row.get("fs_div")
    return ((scope == "CFS" and row.get("metric") in METRICS) or
            (scope == "OFS" and row["rcept_no"] in ofs_only and row.get("metric") in OFS_METRIC.values()))


def merge_recoveries(receipts, current, internal, paths, ofs_only):
    """Require equal source-key values within their explicit rounding intervals."""
    metadata = {row["rcept_no"]: row for row in receipts}
    original_pairs = {(row["rcept_no"], row["fs_div"], row["metric"])
                      for source in current.values() for row in source}
    groups = defaultdict(list)
    for fact in internal:
        groups[fact_key(fact)].append(fact)
    excluded = Counter()
    for path in paths:
        if not Path(path).is_file():
            continue
        frame = pd.read_parquet(path)
        if "rcept_no" not in frame:
            continue
        for fact in frame.fillna("").to_dict("records"):
            receipt = metadata.get(fact["rcept_no"])
            if not valid_external(fact, receipt, ofs_only):
                excluded["unverified_receipt_metadata"] += 1
                continue
            pair = fact["rcept_no"], fact["fs_div"], fact["metric"]
            if pair in original_pairs and fact.get("recovery_method") != "accounting_identity":
                excluded["baseline_pair_present"] += 1
                continue
            if any(original["metric"] == fact["metric"] and original["fs_div"] == fact["fs_div"]
                   and original["start"] == fact["start"] and original["end"] == fact["end"]
                   for original in current.get(fact["rcept_no"], ())):
                excluded["baseline_exact_period_present"] += 1
                continue
            groups[fact_key(fact)].append(fact)
    currencies = defaultdict(set)
    for receipt, scope, metric, currency, start, end in groups:
        currencies[(receipt, scope, metric, start, end)].add(currency)
    accepted = []
    conflicts = []
    for key, facts in groups.items():
        currency_ambiguous = len(currencies[(*key[:3], *key[4:])]) > 1
        if currency_ambiguous or any(not compatible(left, right) for i, left in enumerate(facts) for right in facts[i+1:]):
            conflicts.append(dict(zip(KEY_FIELDS, key)) | {
                "period_start": key[4], "period_end": key[5],
                "issue": "integrated_currency_disagreement" if currency_ambiguous else "integrated_value_disagreement",
                "evidence": "|".join(f"{entry['recovery_method']}:{entry['source_reference']}:{entry['amount']}"
                                     for entry in facts),
            })
            continue
        accepted.append(min(facts, key=lambda fact: (
            PRIORITY.get(fact["recovery_method"], 99), Decimal(str(fact["precision_unit"])), fact["source_reference"],
        )))
    return accepted, conflicts, excluded


def provenance_method_totals(base, additions):
    priority = defaultdict(list)
    for fact in additions:
        key = fact["rcept_no"], fact["fs_div"], fact["metric"]
        if key not in base and fact["fs_div"] == "CFS" and fact["metric"] in METRICS:
            priority[key].append(fact)
    result = Counter()
    for versions in priority.values():
        primary = min(versions, key=lambda value: (PRIORITY.get(value["recovery_method"], 99), value["reference"]))
        result[primary["recovery_method"]] += 1
    return result


def bulk_corroboration(path, additions):
    if path is None or not Path(path).is_file():
        return Counter()
    columns = ["rcept_no", "fs_div", "metric", "currency", "report_period_end", "duration", "amount"]
    bulk = pd.read_parquet(path, columns=columns)
    observed = defaultdict(set)
    for row in bulk.loc[bulk.fs_div.eq("CFS")].itertuples(index=False):
        key = tuple(getattr(row, name) for name in columns[:5])
        observed[key].add((row.duration, Decimal(str(row.amount))))
    agreed = set()
    disagreed = set()
    for value in additions:
        key = tuple(value[name] for name in columns[:5])
        candidate = observed.get(key, set())
        labels = {value["duration"]}
        if "annual" in labels:
            labels.add("year")
        elif "quarter_and_ytd" in labels:
            labels.update(("quarter", "ytd"))
        comparable = [amount for duration, amount in candidate if duration in labels]
        if comparable:
            result = agreed if any(
                abs(Decimal(value["amount"]) - amount) <= Decimal(value["precision_unit"]) / 2
                for amount in comparable
            ) else disagreed
            result.add(key[:3])
    return Counter({"bulk_amount_corroborated_by_verified_receipt": len(agreed),
                    "bulk_amount_disagrees_with_verified_receipt": len(disagreed - agreed)})


def method_execution(path, rows, checkpoint, scope, mappings, base, additions, paths,
                     bulk_file=None, bulk_summary=None, exclusions=None):
    """Show the collection denominator separately from applied and recovered counts."""
    fixed = {r["rcept_no"] for r in rows if r["collection_status"] not in {"complete", "newly_mapped"}}
    pool = {number: info for number, info in checkpoint.items() if number in fixed}
    new_by_method = provenance_method_totals(base, additions)
    reports = []

    def add(method, unit, total, applied, matched, recovered, cause):
        reports.append({"method": method, "unit": unit, "target": total, "applied": applied,
                        "matched_or_eligible": matched, "failed_or_no_match": applied - matched,
                        "not_applied": total - applied, "recovered_unique_cfs_pairs": recovered, "reason_or_basis": cause})

    archive = {r for r, x in pool.items()
               if "000" in {x.get("archive", {}).get("xbrl"), x.get("archive", {}).get("document")}}
    parse_usable = {r for r in archive if pool[r].get("cfs_seen") or pool[r].get("mapping")}
    mapped = {r for r in archive if any(item[-2] != "unmapped" for item in pool[r].get("mapping", []))}
    add("existing_zip_reparse", "fixed_incomplete_receipt", len(fixed), len(archive), len(parse_usable),
        new_by_method["direct_xbrl"] + new_by_method["direct_document"],
        "unapplied: receipt-specific ZIP absent; applied: local or newly cached official ZIP")
    add("account_mapping", "fixed_incomplete_receipt", len(fixed), len(archive), len(mapped), "",
        "account recognized in parsed data; mapping and parser attribution overlap")
    add("xbrl_xml_parser", "fixed_incomplete_receipt", len(fixed), len(archive), len(parse_usable), "",
        "same execution as ZIP reparse; parsing, period, unit and mapping effects cannot be isolated")
    applicable = {item["rcept_no"] for item in scope if item["status"] != "confirmed_cfs_exists"} & fixed
    seen = {item["rcept_no"] for item in scope if item["status"] == "confirmed_ofs_only"} & fixed
    inspected = {item["rcept_no"] for item in scope if item["document_available"]} & fixed
    add("ofs_only_confirmation", "fixed_incomplete_receipt_without_confirmed_cfs",
        len(applicable), len(inspected), len(seen), 0,
        "positive evidence required; major API OFS-only response alone is insufficient")
    fx = {fact["rcept_no"] for fact in additions if fact["currency"] != "KRW"}
    add("foreign_currency", "fixed_incomplete_receipt", len(fixed), len(archive), len(fx & archive), "",
        "observed verified additions in non-KRW currency; valuation conversion pending definition")
    for group in ("receipt_list_gap", "filing_deadline_extension"):
        gap = [row for row in mappings if row["reason"] == group]
        searched = sum(row["search_status"] in {"official_list_000", "official_list_013", "period_metadata_match"}
                       for row in gap)
        found = sum(row["candidate_receipts"] != "" for row in gap)
        add(group, "mapping_request", len(gap), searched, found, "",
            "prior official metadata and exact-period list responses; earlier scoped versions retained")
    unknown = [r for r in rows if r["collection_status"] == "unknown_report_code"]
    confirmed = sum(r["report_code"] in QUARTER for r in unknown)
    archive_gap = [row for row in rows if row["collection_status"] == "xbrl_and_document_unavailable"]
    repaired = {fact["rcept_no"] for fact in additions if fact["recovery_method"] == "alternative_official_source"}
    seen = sum(bool(pool.get(row["rcept_no"], {}).get("archive", {}).get("viewer")) for row in archive_gap)
    add("originally_unavailable_viewer", "baseline_receipt", len(archive_gap), seen,
        len({row["rcept_no"] for row in archive_gap} & repaired), new_by_method["alternative_official_source"],
        "DART covers and statement nodes verified against exact receipt; KIND and issuer IR still open")
    changed_pairs = {(fact["rcept_no"], fact["metric"]) for fact in additions if fact["fs_div"] == "CFS"
                     and fact["rcept_no"] in {row["rcept_no"] for row in unknown}}
    add("report_code_remapping", "baseline_receipt", len(unknown), len(unknown), confirmed, len(changed_pairs),
        "exact report title and prior annual period anchor; facts separately validated")
    scope_paths = {"major_accounts_api": "receipt_audit.parquet", "full_statement_account_api": "receipt_audit.parquet"}
    for tag, filename in scope_paths.items():
        candidates = next((Path(path) for path in paths
                           if Path(path).parent.name == ("major_accounts" if tag == "major_accounts_api" else "full_accounts")), None)
        if candidates and candidates.with_name(filename).is_file():
            audit = pd.read_parquet(candidates.with_name(filename))
            if tag == "major_accounts_api":
                applied = audit.api_outcome.str.fullmatch("receipt_availability_unverified|api_unsupported_period_or_report|cache_miss|not_attempted").eq(False)
                matched = audit.exact_scopes.str.contains("CFS", na=False)
                add(tag, "receipt", len(audit), int(applied.sum()), int(matched.sum()), new_by_method[tag],
                    "exact issuer, scope, period and receipt number; latest different versions excluded")
            else:
                verified = int(audit.matched_receipt_account_count.gt(0).sum())
                add(tag, "receipt_with_confirmed_cfs", len(audit), len(audit), verified,
                    new_by_method["financial_statement_api"], "matched at least one missing account in exact full-statement response")
    if bulk_file and Path(bulk_file).is_file():
        data = pd.read_parquet(bulk_file, columns=["rcept_no", "metric", "fs_div"])
        pairs = data.loc[data.fs_div.eq("CFS"), ["rcept_no", "metric"]].drop_duplicates().shape[0]
        if bulk_summary is not None and Path(bulk_summary).is_file():
            summary = pd.read_csv(bulk_summary).query("scope == 'all'").iloc[0]
            total = int(summary.unresolved_receipt_accounts)
            eligible = int(summary.observed_bulk_period_eligible)
            reports.extend({"method": key, "unit": "receipt_metric", "matched_or_eligible": value,
                            "reason_or_basis": "exact-version independent evidence"} for key, value in bulk_corroboration(bulk_file, additions).items())
            add("official_bulk_download", "receipt_metric", total, eligible, pairs, 0,
                "all eligible official package periods scanned; snapshots lack exact receipt/version")
    accounting = next((Path(path).with_name("accounting_attempts.parquet") for path in paths
                       if Path(path).name == "accounting_additions.parquet"), None)
    if accounting and accounting.is_file():
        audit = pd.read_parquet(accounting, columns=["rule", "attempted_calculation", "assessment"])
        for rule, frame in audit.groupby("rule"):
            attempted = int(frame.attempted_calculation.sum())
            completed = int(frame.assessment.isin({"verified_identity", "verified_quarter"}).sum())
            expected_formula = {"total_equity_minus_nci": "consolidated_equity - noncontrolling_equity",
                                "total_net_income_minus_nci": "consolidated_net_income - noncontrolling_net_income",
                                "current_minus_prior_cumulative": "current_ytd - previous_ytd"}[rule]
            earned = {(fact["rcept_no"], fact["metric"]) for fact in additions
                      if fact.get("calculation_formula") == expected_formula and fact["fs_div"] == "CFS"
                      and (fact["rcept_no"], "CFS", fact["metric"]) not in base}
            add(rule, "accounting_rule_target", len(frame), len(frame), completed, len(earned),
                f"all screened; arithmetic attempted on {attempted}; requires exact components or prior period")
    if exclusions:
        reports.extend({"method": "source_merge", "unit": "fact_row", "matched_or_eligible": count,
                        "reason_or_basis": exclusion} for exclusion, count in sorted(exclusions.items()))
    write_csv(path, reports, ["method", "unit", "target", "applied", "matched_or_eligible", "failed_or_no_match",
                              "not_applied", "recovered_unique_cfs_pairs", "reason_or_basis"])
