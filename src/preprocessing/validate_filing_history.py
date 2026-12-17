"""Publish audited historical filing versions and count STEP 13's complete 20-quarter windows."""

from src.private_evidence import read_evidence

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from src.preprocessing.collect_filing_history import (
    PRIVATE, SEARCH_END, STAGE, checkpoint, ledger, universe,
)
from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_history_originals import METRICS, PR34, SCOPES, load_pr34
from src.quality.filing_archive import atomic_bytes

DATA = Path("data/processed") / STAGE
TABLES = Path("outputs") / STAGE / "tables"
MAP_END = pd.Timestamp("2018-12-28")
QUARTERS = pd.period_range("2009Q1", "2013Q4", freq="Q-DEC")
QUARTER_CODES = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}


def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_table(frame, name):
    atomic_bytes(TABLES / (name + ".csv"), frame.to_csv(index=False).encode("utf-8-sig"))


@lru_cache(maxsize=2048)
def period_start(end, months):
    return (pd.Timestamp(end) - pd.offsets.MonthBegin(months)).date()


def annotate_receipts(rows, parsed, sessions):
    frame = pd.DataFrame(rows).rename(columns={"corp_name": "company_name"})
    frame["ordering_end"] = pd.to_datetime(frame.period_end)
    frame["reported_period_month"] = frame.ordering_end.dt.to_period("M").dt.start_time
    frame["receipt_date"] = pd.to_datetime(frame.receipt_date)
    frame["dart_url"] = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + frame.rcept_no
    frame["receipt_identifier_date"] = pd.to_datetime(frame.rcept_no.str[:8], format="%Y%m%d", errors="coerce")
    observed = frame[["receipt_date", "receipt_identifier_date"]].max(axis=1)
    frame["available_on"] = next_session(observed, sessions)
    frame["receipt_version"] = np.select(
        [frame.correction_tag.isna(), frame.correction_tag.eq("기재정정"),
         frame.correction_tag.fillna("").str.startswith("첨부")],
        ["original", "amendment", "attachment"], default="other_correction")
    keys = ["corp_code", "ordering_end", "doc_type"]
    frame = frame.sort_values([*keys, "receipt_date", "rcept_no"])
    orig = frame[frame.receipt_version.eq("original")].drop_duplicates(keys).set_index(keys)
    frame = frame.join(orig.rcept_no.rename("original_receipt"), on=keys)
    frame = frame.join(orig.receipt_date.rename("original_receipt_date"), on=keys)
    frame["collection_status"] = [parsed.get(r, ("original_pending", {}))[0] for r in frame.rcept_no]
    evidence = [parsed.get(r, ("original_pending", {}))[1] for r in frame.rcept_no]
    for col in ("cover_start", "cover_end", "sha256", "document_report_code", "dart_status"):
        frame[col] = [result.get(col) for result in evidence]
    frame["original_acquired"] = [result.get("archive_valid", bool(result.get("sha256"))) for result in evidence]
    frame["original_rechecked"] = [bool(result.get("rechecked_original")) for result in evidence]
    frame["fiscal_quarter"] = [
        fiscal_quarter(start, end, kind) for start, end, kind in
        zip(frame.cover_start, frame.ordering_end.dt.date, frame.doc_type)
    ]
    frame["fiscal_quarter"] = frame.fiscal_quarter.astype("Int64")
    frame["report_code"] = frame.fiscal_quarter.map(QUARTER_CODES)
    frame["period_end"] = pd.to_datetime(frame.cover_end)
    frame["version_verified"] = (
        frame.receipt_date_verified & frame.period_end.eq(frame.ordering_end)
        & frame.original_receipt_date.le(frame.receipt_date)
        & frame.receipt_version.isin(["original", "amendment"])
        & frame.available_on.gt(frame.receipt_date) & frame.report_code.notna()
    )
    frame["parser_diagnostics"] = [json.dumps(e.get("diagnostics", {}), ensure_ascii=False) for e in evidence]
    frame["statement_scopes"] = ["|".join(e.get("scopes", [])) for e in evidence]
    frame["cfs_absence_evidence"] = ["|".join(e.get("cfs_absence", [])) for e in evidence]
    frame["accounting_basis_evidence"] = [json.dumps(e.get("basis_claims", []), ensure_ascii=False) for e in evidence]
    frame["declared_accounting_basis"] = [json.dumps(e.get("declared_basis", []), ensure_ascii=False) for e in evidence]
    if frame.rcept_no.duplicated().any():
        raise ValueError("Duplicate receipt versions")
    return frame


def fiscal_quarter(start, end, kind):
    for quarter in {"annual": (4,), "half": (2,), "quarter": (1, 3)}[kind]:
        if start == period_start(end, 3 * quarter).isoformat():
            return quarter
    return None


def accounting_basis(scopes, claims, declarations):
    # The first present-tense basis in the financial section typically precedes
    # the transition note describing previous or alternative accounting standards.
    general = next(((basis, line) for scope, basis, line in claims if scope is None), (None, None))
    result = {}
    for scope in scopes:
        strong = [(basis, reference, strength) for mark, basis, reference, strength in declarations
                  if mark is None or mark == scope]
        if strong:
            top = max(item[2] for item in strong)
            choices = [(basis, reference) for basis, reference, strength in strong if strength == top]
            result[scope] = choices[0] if len({basis for basis, _ in choices}) == 1 else (None, None)
            continue
        explicit = next(((basis, line) for mark, basis, line in claims if mark == scope), (None, None))
        if explicit[0] and (general[0] is None or explicit[1] < general[1]):
            result[scope] = explicit
        else:
            result[scope] = general
    return result


def original_facts(receipts, parsed):
    rules = load_pr34("filing_repair_rules")
    parser = load_pr34()
    results, by_key, conflicts = [], {}, set()
    for row in receipts.itertuples(index=False):
        _, evidence = parsed.get(row.rcept_no, ("original_pending", {}))
        basis = accounting_basis(evidence.get("scopes", []), evidence.get("basis_claims", []),
                                 evidence.get("declared_basis", []))
        for source in evidence.get("facts", []):
            fact = source.copy()
            scope, account = fact["fs_div"], fact["metric"]
            definition = rules.canonical_definition(fact)
            printed_amount = Decimal(fact["amount"])
            label = parser.normalized_label(fact.get("account_name", ""))
            if label == "영업손실" and printed_amount > 0:
                fact["amount"] = str(-printed_amount)
            item = {
                "corp_code": row.corp_code, "company_name": row.company_name, "stock_code": row.stock_code,
                "rcept_no": row.rcept_no, "receipt_date": row.receipt_date, "available_on": row.available_on,
                "receipt_version": row.receipt_version, "period_role": "current",
                "archive_sha256": row.sha256, "fiscal_start": row.cover_start,
                "fiscal_quarter": row.fiscal_quarter, "account_definition": definition,
                "accounting_basis": basis.get(scope, (None, None))[0],
                "accounting_basis_reference": str(basis.get(scope, (None, None))[1])
                if basis.get(scope, (None, None))[1] is not None else None,
                "amount_as_printed_in_currency_units": str(printed_amount),
                **fact,
            }
            results.append(item)
            key = (row.rcept_no, scope, account, fact["start"])
            if fact["verification_status"] == "conflicting_original_values":
                conflicts.add(key)
            elif fact["verification_status"] == "verified":
                existing = by_key.get(key)
                if existing:
                    conflicts.add(key)  # multiple currencies in the same period
                by_key[key] = item
    return pd.DataFrame(results), by_key, conflicts


def subtract(current, prior):
    if current["currency"] != prior["currency"]:
        return None, "currency_mismatch"
    left_basis, right_basis = current["accounting_basis"], prior["accounting_basis"]
    if left_basis is None or right_basis is None:
        return None, "accounting_basis_unverified"
    if left_basis != right_basis:
        return None, "accounting_basis_mismatch"
    left_definition, right_definition = (x["account_definition"] for x in (current, prior))
    equivalent = (
        {"document:" + name for name in ("매출액", "매출", "수익(매출액)", "수익(매출)")}
        if current["metric"] == "revenue" else
        {"document:" + name for name in ("영업이익", "영업이익(손실)", "영업손익", "영업손실",
                                         "영업이익(영업손실)", "영업이익(손익)")}
    )
    if not left_definition or (left_definition != right_definition
                               and {left_definition, right_definition} - equivalent):
        return None, "account_definition_mismatch"
    if (current["metric"] == "operating_income" and left_basis == "K-IFRS"
            and current["fiscal_quarter"] == 4 and current["end"].startswith("2012")
            and not (current.get("operating_definition_proof") and prior.get("operating_definition_proof"))):
        return None, "operating_income_policy_review_2012"
    return Decimal(current["amount"]) - Decimal(prior["amount"]), "verified_subtraction"


def quarterly_accounts(receipts, by_key, conflicts):
    versions = defaultdict(list)
    for row in receipts.itertuples(index=False):
        if pd.notna(row.available_on):
            versions[row.corp_code, row.ordering_end].append(row)
    outcomes = []
    for row in receipts.itertuples(index=False):
        end = row.ordering_end.date()
        start = period_start(end, 3)
        previous_end = pd.Timestamp(start) - pd.Timedelta(days=1)
        candidates = [r for r in versions[row.corp_code, previous_end] if r.available_on <= row.available_on
                      and r.receipt_date < row.receipt_date]
        latest = max((r.available_on for r in candidates), default=None)
        prior_versions = [r for r in candidates if r.available_on == latest]
        for scope in SCOPES:
            for metric in METRICS:
                key = (row.rcept_no, scope, metric)
                direct = by_key.get((*key, str(start)))
                current = by_key.get((*key, row.cover_start))
                prev = None
                prior_row = None
                amount = None
                if not row.version_verified and row.collection_status == "parsed":
                    status = "receipt_or_period_unverified"
                elif row.collection_status != "parsed":
                    status = row.collection_status
                elif (*key, str(start)) in conflicts or not direct and (*key, row.cover_start) in conflicts:
                    status = "source_conflict"
                elif direct is not None:
                    amount, current, status = Decimal(direct["amount"]), direct, "verified_direct"
                elif scope not in row.statement_scopes.split("|"):
                    status = "scope_not_reported" if scope == "CFS" and row.cfs_absence_evidence else "scope_unverified"
                elif current is None:
                    problems = json.loads(row.parser_diagnostics)
                    status = ("account_or_period_parse_failed" if any(problems.get(k) for k in (
                        "period_mismatch", "quarter_ytd_header_unrecognized", "currency_or_unit_unrecognized",
                    )) else "account_not_disclosed")
                elif len(prior_versions) != 1:
                    status = "prior_version_conflict" if prior_versions else "prior_receipt_unavailable"
                else:
                    prior_row = prior_versions[0]
                    prior_key = (prior_row.rcept_no, scope, metric, row.cover_start)
                    prev = by_key.get(prior_key)
                    if not prior_row.version_verified or prior_row.fiscal_quarter != row.fiscal_quarter - 1:
                        status = "prior_receipt_unverified"
                    elif prior_key in conflicts:
                        status = "prior_source_conflict"
                    elif prev is None:
                        status = "prior_current_period_amount_unavailable"
                    else:
                        amount, status = subtract(current, prev)
                formula = "current_cumulative - prior_cumulative" if status == "verified_subtraction" else (
                    "original_3_month_amount" if status == "verified_direct" else None)
                outcomes.append({
                    "corp_code": row.corp_code, "company_name": row.company_name, "stock_code": row.stock_code,
                    "rcept_no": row.rcept_no, "receipt_date": row.receipt_date, "available_on": row.available_on,
                    "receipt_version": row.receipt_version, "fs_div": scope, "metric": metric,
                    "quarter_start": pd.Timestamp(start), "quarter_end": row.ordering_end,
                    "currency": current["currency"] if current else None,
                    "amount": str(amount) if amount is not None else None, "verification_status": status,
                    "calculation_formula": formula, "accounting_basis": current["accounting_basis"] if current else None,
                    "current_amount": current["amount"] if current else None,
                    "current_context_start": current["start"] if current else None,
                    "current_unit": current["source_unit"] if current else None,
                    "current_reference": current["reference"] if current else None,
                    "current_account_definition": current["account_definition"] if current else None,
                    "current_operating_definition_proof": current.get("operating_definition_proof") if current else None,
                    "prior_rcept_no": prior_row.rcept_no if prior_row else None,
                    "prior_receipt_date": prior_row.receipt_date if prior_row else pd.NaT,
                    "prior_available_on": prior_row.available_on if prior_row else pd.NaT,
                    "prior_amount": prev["amount"] if prev else None,
                    "prior_context_start": prev["start"] if prev else None,
                    "prior_unit": prev["source_unit"] if prev else None,
                    "prior_reference": prev["reference"] if prev else None,
                    "prior_account_definition": prev["account_definition"] if prev else None,
                    "prior_operating_definition_proof": prev.get("operating_definition_proof") if prev else None,
                })
    return pd.DataFrame(outcomes)


def compatible_versions(base, receipts, accounts, preferred_scope=None):
    eligible = accounts[accounts.amount.notna() & accounts.currency.eq("KRW")].copy()
    eligible["amount"] = eligible.amount.map(float)
    idx = ["rcept_no", "fs_div"]
    values = eligible.pivot(index=idx, columns="metric", values="amount").reindex(columns=METRICS)
    formulas = eligible.pivot(index=idx, columns="metric", values="verification_status").reindex(columns=METRICS)
    versions = receipts.reindex(columns=base.columns).copy()
    # Keep one event per receipt for the native STEP 13 input. The research table
    # also keeps both statement scopes for independent coverage diagnostics.
    scope = receipts.statement_scopes
    order = (preferred_scope, *[s for s in SCOPES if s != preferred_scope]) if preferred_scope else SCOPES
    versions["scope"] = np.select([scope.str.contains(s) for s in order], order, default=None)
    key = pd.MultiIndex.from_arrays([versions.rcept_no, versions.scope])
    for name in METRICS:
        versions[name + "_q"] = values[name].reindex(key).to_numpy()
        versions[name + "_q_source"] = formulas[name].reindex(key).to_numpy()
    years = [name + "_q" for name in METRICS]
    versions["value_verified"] = versions[years].notna().any(axis=1)
    versions["new_document_value"] = versions["value_verified"]
    versions["currency"] = "KRW"
    versions["currency"] = versions.currency.where(versions.value_verified)
    versions["max_input_available_date"] = versions.available_on.where(versions.value_verified)
    versions = versions.astype(base.dtypes.to_dict())
    combined = pd.concat([versions, base], ignore_index=True)
    if combined.rcept_no.duplicated().any() or (versions.value_verified & ~versions.version_verified).any():
        raise ValueError("Receipt collision or unverified number in combined input")
    return combined


def latest_quarters(versions, codes, cutoff, periods):
    candidates = versions[versions.corp_code.isin(codes) & versions.available_on.le(cutoff)]
    unknown = candidates.loc[candidates.ordering_end.isna(), "corp_code"]
    candidates = candidates[candidates.ordering_end.isin(periods) & ~candidates.corp_code.isin(unknown)]
    keys = ["corp_code", "ordering_end"]
    latest_day = candidates.groupby(keys).available_on.transform("max")
    latest = candidates[candidates.available_on.eq(latest_day)].copy()
    ok = (~latest.duplicated(keys, keep=False) & latest.version_verified
          & latest.period_end.eq(latest.ordering_end) & latest.period_end.dt.is_quarter_end
          & latest.fiscal_quarter.eq(latest.period_end.dt.quarter)
          & latest.period_end.lt(latest.receipt_date) & latest.receipt_date.lt(latest.available_on)
          & latest.max_input_available_date.le(latest.available_on) & latest.currency.eq("KRW"))
    return latest[ok]


def eligibility(nodes, base, combined, ofs_first):
    results = []
    for cutoff, rows in nodes.groupby("as_of"):
        prior = cutoff.to_period("Q-DEC") - 1
        periods = pd.period_range(end=prior, periods=20, freq="Q-DEC").to_timestamp(how="end").normalize()
        for label, versions in (("step18", base), ("combined", combined), ("combined_ofs_available", ofs_first)):
            latest = latest_quarters(versions, rows.corp_code, cutoff, periods)
            events = versions[versions.corp_code.isin(rows.corp_code) & versions.ordering_end.isin(periods)]
            by_as_of = events.groupby(["corp_code", "ordering_end"]).available_on.min()
            after = int(by_as_of.gt(cutoff).sum())
            for scope in SCOPES if label != "combined_ofs_available" else ("OFS",):
                selected = latest.loc[latest.scope.eq(scope)].copy()
                selected["both"] = selected.revenue_q.notna() & selected.operating_income_q.notna()
                group = selected.groupby("corp_code")
                results.append({
                    "as_of": cutoff, "window_start": periods[0].to_period("Q-DEC"),
                    "window_end": prior, "input": label, "scope": scope, "issuers": len(rows),
                    "revenue_20_quarters": int(group.revenue_q.count().eq(20).sum()),
                    "operating_income_20_quarters": int(group.operating_income_q.count().eq(20).sum()),
                    "both_20_quarters": int(group.both.sum().eq(20).sum()),
                    "post_cutoff_inputs_selected": int(selected.available_on.gt(cutoff).sum()),
                    "first_filing_after_cutoff": after,
                })
    return pd.DataFrame(results)


def coverage(nodes, receipts, accounts):
    frame = receipts[receipts.ordering_end.dt.is_quarter_end].copy()
    frame["quarter"] = frame.ordering_end.dt.to_period("Q-DEC").astype(str)
    account = accounts[accounts.quarter_end.dt.is_quarter_end & accounts.amount.notna()].copy()
    account["quarter"] = account.quarter_end.dt.to_period("Q-DEC").astype(str)
    both = account.groupby(["quarter", "fs_div", "corp_code", "rcept_no", "currency"]).metric.nunique().eq(2)
    results = []
    total = nodes.corp_code.nunique()
    for quarter in map(str, QUARTERS):
        found = frame[frame.quarter.eq(quarter)]
        usable = found[found.original_acquired]
        for scope in SCOPES:
            paired = both.loc[(both.index.get_level_values("quarter") == quarter)
                              & (both.index.get_level_values("fs_div") == scope)]
            count = paired.loc[paired].index.get_level_values("corp_code").nunique()
            results.append({
                "quarter": quarter, "scope": scope, "target_issuers": total,
                "issuers_with_filing": found.corp_code.nunique(), "issuers_with_original": usable.corp_code.nunique(),
                "receipts_found": len(found), "originals_acquired": len(usable),
                "document_pct_of_receipts": len(usable) / len(found) if len(found) else np.nan,
                "document_pct_of_target_issuers": usable.corp_code.nunique() / total,
                "issuers_with_both_accounts": count, "both_pct_of_target_issuers": count / total,
                "both_pct_of_issuers_with_original": count / usable.corp_code.nunique() if len(usable) else np.nan,
            })
    return pd.DataFrame(results)


def missing_summary(nodes, receipts, accounts):
    orig = receipts[["corp_code", "ordering_end", "available_on", "original_acquired"]].copy()
    orig = orig[orig.ordering_end.dt.is_quarter_end].rename(columns={"ordering_end": "quarter_end"})
    full = pd.MultiIndex.from_product([sorted(nodes.corp_code.unique()), QUARTERS.to_timestamp(how="end").normalize()],
                                      names=["corp_code", "quarter_end"]).to_frame(index=False)
    keys = ["corp_code", "quarter_end"]
    found = orig.groupby(keys).size().rename("known_receipts")
    upto = orig[orig.available_on.le(MAP_END)].groupby(keys).size().rename("receipts_by_final_anchor")
    dated = orig[orig.available_on.notna()].groupby(keys).size().rename("dated_receipts")
    gaps = full.join(found, on=keys).join(upto, on=keys).join(dated, on=keys)
    count_fields = ["known_receipts", "receipts_by_final_anchor", "dated_receipts"]
    gaps[count_fields] = gaps[count_fields].fillna(0).astype("int64")
    gaps["filing_status"] = np.select(
        [gaps.known_receipts.eq(0), gaps.dated_receipts.eq(0), gaps.receipts_by_final_anchor.eq(0)],
        ["filing_not_found", "availability_unverified", "filed_after_last_map_cutoff"], default="filing_found")
    counts = (accounts.groupby(["quarter_end", "fs_div", "metric", "verification_status"], dropna=False)
              .size().rename("rows").reset_index())
    grouped = (gaps.groupby(["quarter_end", "filing_status"]).size().rename("rows").reset_index()
               .rename(columns={"filing_status": "verification_status"}))
    return gaps, pd.concat([counts, grouped.assign(fs_div="all", metric="receipt")], ignore_index=True)


def pilot_audit(accounts, receipts, combined):
    expected = read_evidence("historical_filing_pilot")["statement_values"]
    manually_read = pd.DataFrame(expected, columns=[
        "rcept_no", "fs_div", "metric", "expected_current_amount", "expected_3month_amount",
        "expected_available_on",
    ])
    fields = ["rcept_no", "fs_div", "metric", "company_name", "amount", "current_amount",
              "current_reference", "current_unit", "prior_rcept_no", "prior_amount", "prior_reference",
              "available_on", "receipt_version"]
    joined = manually_read.merge(accounts[fields], on=["rcept_no", "fs_div", "metric"],
                                 how="left", validate="1:1")
    joined["passes"] = (
        joined.expected_current_amount.eq(joined.current_amount)
        & joined.expected_3month_amount.eq(joined.amount)
        & pd.to_datetime(joined.expected_available_on).eq(joined.available_on)
    )
    evidence = read_evidence("historical_filing_pilot")
    end = pd.DatetimeIndex(["2013-12-31"])
    target = evidence["target_corporations"]
    initial = latest_quarters(combined, target, pd.Timestamp("2014-03-31"), end)
    tie = latest_quarters(combined, [evidence["tie_corporation"]], pd.Timestamp("2014-05-13"), end)
    # Audit only once the independent sample receipts have been processed.
    if receipts.loc[receipts.rcept_no.isin(manually_read.rcept_no), "original_acquired"].all():
        if not joined.passes.all() or sorted(initial.rcept_no) != [evidence["expected_initial_receipt"]] or not tie.empty:
            raise ValueError("Historical originals failed the manual source or availability cross-check")
    return joined


def validate_lineage(accounts, receipts, map_counts):
    verified = accounts[accounts.amount.notna()]
    derived = verified[verified.verification_status.eq("verified_subtraction")]
    events = receipts.set_index("rcept_no")
    exact = accounts[accounts.verification_status.eq("verified_direct")]
    timing = verified.rcept_no.map(events.version_verified).all() and (
        verified.receipt_date < verified.available_on).all()
    current_period = exact.current_context_start.eq(exact.quarter_start.dt.strftime("%Y-%m-%d")).all()
    prior_timing = (
        derived.prior_available_on.le(derived.available_on)
        & derived.prior_receipt_date.lt(derived.receipt_date)
        & derived.prior_rcept_no.map(events.corp_code).eq(derived.corp_code)
        & derived.prior_available_on.eq(derived.prior_rcept_no.map(events.available_on))
    ).all()
    calculation = (
        derived.current_context_start.eq(derived.prior_context_start).all()
        and all(Decimal(a) - Decimal(b) == Decimal(value)
                for a, b, value in derived[["current_amount", "prior_amount", "amount"]].itertuples(index=False))
    )
    if not (timing and current_period and prior_timing and calculation
            and map_counts.post_cutoff_inputs_selected.eq(0).all()):
        raise ValueError("Timing, current period, or quarter-subtraction lineage check failed")
    return len(derived)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nodes", type=Path, required=True)
    cli.add_argument("--lists", type=Path, required=True)
    cli.add_argument("--calendar", type=Path, required=True)
    cli.add_argument("--step18", type=Path, required=True)
    args = cli.parse_args()
    nodes = universe(args.nodes)
    cal = pd.read_parquet(args.calendar, columns=["date", "is_session"])
    sessions = pd.DatetimeIndex(cal.loc[cal.is_session, "date"]).sort_values().unique()
    with checkpoint(PRIVATE) as db:
        rows = ledger(db, None, args.nodes, args.lists, True)
        parsed = {receipt: (status, json.loads(evidence))
                  for receipt, status, evidence in db.execute("SELECT * FROM parsed")}
    receipts = annotate_receipts(rows, parsed, sessions)
    facts, by_key, conflicts = original_facts(receipts, parsed)
    accounts = quarterly_accounts(receipts, by_key, conflicts)
    base = pd.read_parquet(args.step18)
    combined = compatible_versions(base, receipts, accounts)
    ofs_first = compatible_versions(base, receipts, accounts, preferred_scope="OFS")
    map_counts = eligibility(nodes, base, combined, ofs_first)
    pd.testing.assert_frame_equal(combined.iloc[len(receipts):].reset_index(drop=True), base)
    gaps, reasons = missing_summary(nodes, receipts, accounts)
    rates = coverage(nodes, receipts, accounts)
    source_sample = pilot_audit(accounts, receipts, combined)
    derived_values = validate_lineage(accounts, receipts, map_counts)
    for name, data in (
        ("target_universe", nodes), ("filing_receipts", receipts), ("filing_facts", facts),
        ("quarterly_accounts", accounts), ("historical_quarter_status", gaps),
        ("issuer_quarter_versions_combined", combined),
    ):
        write_parquet(data, DATA / (name + ".parquet"))
    write_table(rates, "quarterly_coverage")
    write_table(map_counts, "map_20_quarter_eligibility")
    write_table(reasons, "status_counts")
    write_table(source_sample, "pilot_source_checks")
    manifest = {
        "pr34_parser": PR34, "search_end": SEARCH_END, "filing_rows": len(receipts),
        "target_issuers": int(nodes.corp_code.nunique()), "originals_acquired": int(receipts.original_acquired.sum()),
        "parsed_receipts": int(receipts.collection_status.eq("parsed").sum()),
        "receipt_status_counts": receipts.collection_status.value_counts().to_dict(),
        "quarter_values": int(accounts.amount.notna().sum()), "derived_values": derived_values,
        "post_cutoff_inputs_selected": int(map_counts.post_cutoff_inputs_selected.sum()),
        "pilot_checks_passed": int(source_sample.passes.sum()),
        "receipts_pending": int(receipts.collection_status.eq("original_pending").sum()),
        "originals_rechecked": int(receipts.original_rechecked.sum()),
        "receipt_dates_disagree": int((~receipts.receipt_date_verified).sum()),
        "pyarrow_version": __import__("pyarrow").__version__, "pandas_version": pd.__version__,
    }
    for key, path in (("step18_sha256", args.step18), ("krx_calendar_sha256", args.calendar)):
        with path.open("rb") as handle:
            manifest[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    interruption = PRIVATE / "last_interruption.txt"
    if manifest["receipts_pending"] and interruption.is_file():
        manifest["last_interruption"] = interruption.read_text(encoding="utf-8").strip()
    atomic_bytes(DATA / "manifest.json", json.dumps(manifest, indent=2).encode())
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
