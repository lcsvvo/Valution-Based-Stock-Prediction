"""Recover missing operating-income quarters from verified accounting intervals."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .earnings_history_recovery import (
    UNLABELED, VERSION_FIELDS, _amendment_cutoff, _month_end, _month_start, _new_definition_only, _provenance,
    parser, read_local_observations, resolve_empty_bases,
)
from .earnings_history_historical import atomic_parquet


def _fiscal_interval(obs):
    """Identify consecutive quarter boundaries in an evidenced fiscal year."""
    filing = obs.filing
    if (obs.metric != parser.OPERATING or obs.currency != "KRW" or obs.scope not in {"CFS", "OFS"}
            or not obs.definition or not obs.accounting_basis or not filing.verified()
            or not obs.amount.is_finite() or not obs.precision.is_finite() or obs.precision <= 0):
        return None
    lag = obs.comparison_lag if obs.comparison_lag is not None else filing.period_end.year - obs.end.year
    expected = _month_end(filing.period_end, 3 * (obs.quarter - filing.quarter) - 12 * lag)
    fiscal_start = _month_start(expected, 3 * obs.quarter)
    boundaries = [_month_end(fiscal_start, 3 * quarter - 1) for quarter in range(5)]
    starts = [_month_start(end, 3) for end in boundaries[1:]]
    if not 0 <= lag <= 2 or obs.start not in starts or obs.end not in boundaries[1:]:
        return None
    left, right = starts.index(obs.start), boundaries.index(obs.end)
    if left >= right or right > obs.quarter:
        return None
    if obs.end != expected:
        return None
    return (filing.corp_code, obs.scope, obs.currency, obs.definition, obs.accounting_basis,
            fiscal_start, lag), (left, right)


def _paths(edges, start, end, seen):
    if start == end:
        yield ()
        return
    for neighbor, obs, sign in edges[start]:
        if neighbor not in seen:
            for rest in _paths(edges, neighbor, end, seen | {neighbor}):
                yield ((obs, sign), *rest)


def _method(path):
    if len(path) == 2:
        first, second = (operand for operand, _ in path)
        if first.start == second.start:
            return "standard_cumulative_difference"
        return "reverse_difference"
    if (len(path) == 4
            and sum(sign == 1 and obs.start == _month_start(obs.end, 12) for obs, sign in path) == 1
            and sum(sign == -1 and obs.start == _month_start(obs.end, 3) for obs, sign in path) == 3):
        return "annual_minus_three_quarters"
    return "multi_interval_difference"


def _solution(edges, position, audit, *, allow_late_q4=False):
    paths = list(_paths(edges, position - 1, position, {position - 1}))
    if not paths or any(len(path) == 1 for path in paths):
        return None
    amounts = {sum(obs.amount * sign for obs, sign in path) for path in paths}
    if len(amounts) != 1:
        audit["inconsistent_interval_paths"] += 1
        return None
    path = min(paths, key=lambda p: (len(p), sum(obs.precision for obs, _ in p),
                                    tuple(obs.reference for obs, _ in p)))
    method = _method(path)
    corroborating = ()
    if method == "standard_cumulative_difference":
        if not allow_late_q4 or position != 4:
            return None
        positive = next(obs for obs, sign in path if sign == 1)
        negative = next(obs for obs, sign in path if sign == -1)
        if negative.filing.available_on <= positive.filing.available_on:
            return None
        # A revised YTD must also agree with a path that does not use that
        # revision. A fiscal-year wall alone cannot prove an unchanged total.
        alternative = [candidate for candidate in paths if all(obs != negative for obs, _ in candidate)]
        if not alternative:
            audit["late_q3_uncorroborated"] += 1
            return None
        corroborating = min(alternative, key=lambda p: (len(p), sum(obs.precision for obs, _ in p),
                                                        tuple(obs.reference for obs, _ in p)))
        method = "late_q3_cumulative_difference"
    return path, next(iter(amounts)), method, corroborating


def _select_interval(rows, cutoff, expirations, audit):
    eligible = [obs for obs in rows if obs.filing.available_on <= cutoff
                and (expirations[obs] is None or expirations[obs] > cutoff)]
    if not eligible:
        return None
    latest = max(obs.filing.available_on for obs in eligible)
    selected = [obs for obs in eligible if obs.filing.available_on == latest]
    if len({obs.amount for obs in selected}) > 1:
        audit["conflicting_interval_amounts"] += 1
        return None
    return min(selected, key=lambda obs: (obs.precision, not obs.definition_verified, obs.reference))


def _group_versions(key, by_interval, amendments, audit, allow_late_q4):
    corp, scope, currency, _, basis, fiscal_start, lag = key
    expirations = {}
    for items in by_interval.values():
        for obs in items:
            affected = {obs.end, obs.filing.period_end}
            cutoffs = [_amendment_cutoff(corp, end, obs.filing.available_on, amendments) for end in affected]
            expirations[obs] = min((day for day in cutoffs if day is not None), default=None)
    dates = sorted({obs.filing.available_on for obs in expirations}
                   | {date for date in expirations.values() if date is not None})
    active = {}
    for cutoff in dates:
        edges = defaultdict(list)
        for (left, right), rows in by_interval.items():
            obs = _select_interval(rows, cutoff, expirations, audit)
            if obs is not None:
                edges[left].append((right, obs, 1))
                edges[right].append((left, obs, -1))
        for position in range(1, 5):
            solution = _solution(edges, position, audit, allow_late_q4=allow_late_q4)
            end = _month_end(fiscal_start, position * 3 - 1)
            if solution:
                operands, amount, method, corroborating = solution
                used = [obs for obs, _ in (*operands, *corroborating)]
                if (basis in ("K-IFRS", UNLABELED) and end.year == 2012
                        and not all(obs.definition_verified for obs in used)
                        and not _new_definition_only(*used)):
                    audit["historical_definition_unverified"] += 1
                    solution = None
            old = active.get(position)
            if old and old[0] == solution:
                continue
            if old:
                row = old[1]
                row["invalid_from"] = cutoff
                yield row
                del active[position]
            if solution is None:
                continue
            chosen = max((obs for obs, _ in operands), key=lambda obs: (obs.filing.available_on, obs.filing.rcept_no))
            if chosen.filing.receipt_date <= end:
                continue
            def references(items):
                return [{"receipt": obs.filing.rcept_no, "reference": obs.reference, "sign": sign,
                         "start": obs.start.isoformat(), "end": obs.end.isoformat(),
                         "available_on": obs.filing.available_on.isoformat(), "amount_krw": str(obs.amount)}
                        for obs, sign in items]

            provenance = _provenance(*(obs for obs, _ in (*operands, *corroborating)))
            proof = dict(fiscal_start=fiscal_start.isoformat(), definition=chosen.definition, accounting_basis=basis,
                         basis_provenance=provenance, filing_lag=lag, operands=references(operands))
            if corroborating:
                proof["corroborating_operands"] = references(corroborating)
            available = max(obs.filing.available_on for obs, _ in (*operands, *corroborating))
            active[position] = (solution, dict(
                corp_code=corp, rcept_no=chosen.filing.rcept_no, scope=scope, period_end=end, ordering_end=end,
                fiscal_quarter=position, receipt_date=chosen.filing.receipt_date, available_on=cutoff,
                max_input_available_date=available, version_verified=True, currency=currency,
                operating_income_q=float(amount), history_source=f"interval_{method}",
                source_ref=chosen.reference, source_period_end=chosen.filing.period_end,
                recovery_only=True, is_comparative=lag > 0, invalid_from=None, operating_income_method=method,
                interval_evidence=json.dumps(proof, ensure_ascii=False), basis_provenance=provenance,
            ))
    for _, row in active.values():
        yield row


def interval_versions(observations, *, amendments=None, allow_late_q4=False):
    """Derive a quarter only where every available verified interval path agrees."""
    audit = Counter()
    observations = resolve_empty_bases(observations, audit)
    grouped = defaultdict(lambda: defaultdict(list))
    for obs in observations:
        item = _fiscal_interval(obs)
        if item is None:
            audit["unverified_interval"] += 1
            continue
        key, interval = item
        grouped[key][interval].append(obs)
    records = []
    for key, intervals in grouped.items():
        if len(intervals) >= 2 and any(right - left > 1 for left, right in intervals):
            records.extend(_group_versions(key, intervals, amendments or {}, audit, allow_late_q4))
    versions = pd.DataFrame(records, columns=[*VERSION_FIELDS, "interval_evidence"])
    for field in ("period_end", "ordering_end", "receipt_date", "available_on", "max_input_available_date",
                  "source_period_end", "invalid_from"):
        versions[field] = pd.to_datetime(versions[field]).astype("datetime64[ns]")
    audit.update(versions.operating_income_method.value_counts().to_dict())
    audit["fiscal_scope_groups"] = len(grouped)
    return versions, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("api-run", "api-accounts", "api-json-cache", "linked-bulk", "archive-root", "receipt-targets"):
        cli.add_argument(f"--{flag}", type=Path, action="append", default=[])
    cli.add_argument("--corp-file", type=Path)
    cli.add_argument("--archive-receipt-from")
    cli.add_argument("--archive-receipt-before")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    corps = None if args.corp_file is None else set(pd.read_parquet(args.corp_file, columns=["corp_code"]).corp_code)
    observations, amendments, audit = read_local_observations(
        Path("."), corp_codes=corps, api_runs=args.api_run, api_accounts=args.api_accounts,
        api_json_caches=args.api_json_cache, linked_bulk=args.linked_bulk, archive_roots=args.archive_root,
        receipt_targets=args.receipt_targets, archive_receipt_from=args.archive_receipt_from,
        archive_receipt_before=args.archive_receipt_before,
    )
    print(f"{len(observations):,} raw intervals verified for algebra", flush=True)
    rows, audit["algebra"] = interval_versions(observations, amendments=amendments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_parquet(args.output, rows)
    args.output.with_suffix(".json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(rows):,} income interval vintages", flush=True)


if __name__ == "__main__":
    main()
