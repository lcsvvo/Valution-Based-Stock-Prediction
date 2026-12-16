"""Build independent OFS financial data from read-only STEP 11 inputs."""

import argparse
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.preprocessing import ofs_full_validation, ofs_original_replay, ofs_periods, ofs_source, ofs_valuation
from src.preprocessing.collect_filing_financials import read_sessions
from src.preprocessing.final_missing import known_archive_roots

ROOT = Path(__file__).resolve().parents[2]
STAGE = "15_ofs_financial_panel"
DATA = ROOT / "data/processed/filing_and_valuation"
STEP11 = DATA / "11_filing_financial_repair"
SNAPSHOT = STEP11 / "parser_v2/snapshot"
CFS_PANEL = STEP11 / "research_panel/issuer_quarter_panel.parquet"
CLASSIFICATION = STEP11 / "final_missing/final_missing_classification.parquet"
SUBSTITUTES = STEP11 / "final_missing/ofs_substitutes.parquet"
DAILY = ROOT / "data/raw/daily.parquet"
DATA_OUT = DATA / STAGE
TABLE_OUT = ROOT / "outputs" / STAGE / "tables"
ANCHOR_COLUMNS = ["corp_code", "ticker", "report_period_end", "rcept_no", "receipt_date", "available_date",
                  "timing_verified"]
FIRM_QUARTER = ["corp_code", "report_period_end"]
SOURCE_COLUMNS = ["rcept_no", "corp_code", "report_period_end", "metric"]
CURRENT_COLUMNS = {
    "separate_revenue": "separate_revenue_q",
    "separate_operating_income": "separate_operating_income_q",
    "separate_net_income": "separate_net_income_q",
    "separate_equity": "separate_equity",
}
CFS_FIELDS = ["revenue_q", "operating_income_q", "net_income_q", "equity", "revenue_ttm",
              "operating_income_ttm", "net_income_ttm", "opening_equity", "revenue_yoy", "operating_income_yoy",
              "net_income_yoy", "currency", "per", "psr", "pbr", "roe"]
CONFIRMED_COHORT_PAIRS = 55_469
SEED = 151
COMPANY_SAMPLE_SIZE = 25


def select_issuers(panel, candidate_keys, sample_size=COMPANY_SAMPLE_SIZE):
    """Select a deterministic smoke cohort across the two inventory groups and other issuers."""
    rng = random.Random(SEED)
    issuers = set(panel.corp_code)
    candidates = set(candidate_keys.loc[candidate_keys.in_confirmed_cfs_absent, "corp_code"]) & issuers
    timing_holds = set(candidate_keys.loc[~candidate_keys.in_confirmed_cfs_absent
                                          & candidate_keys.in_ofs_substitutes, "corp_code"]) & issuers
    selected = set()
    for group, quota in ((timing_holds, 3), (candidates - timing_holds, 14), (issuers - candidates - timing_holds, 8)):
        selected.update(rng.sample(sorted(group), min(quota, len(group), sample_size - len(selected))))
    selected.update(rng.sample(sorted(issuers - selected), min(sample_size - len(selected), len(issuers - selected))))
    return sorted(selected)


def protected_files():
    return sorted([
        CLASSIFICATION, SUBSTITUTES, DAILY, *SNAPSHOT.glob("*.parquet"),
        *(STEP11 / "research_panel").glob("*.parquet"), *(STEP11 / "research_panel").glob("*.json"),
        *(STEP11 / "cfs_preparation").glob("*.parquet"),
    ])


def fingerprints(paths):
    hashes = {}
    for path in paths:
        with path.open("rb") as data:
            hashes[path.relative_to(ROOT).as_posix()] = file_digest(data, "sha256").hexdigest()
    return hashes


def cfs_only_view(frozen):
    usable = frozen.scope.eq("CFS") & frozen.timing_verified
    result = frozen[ANCHOR_COLUMNS].assign(financial_statement_scope="CFS", cfs_source_row_in_scope=usable)
    return result.join(frozen[CFS_FIELDS].where(usable))


def candidate_values(candidate_keys, raw, issuers):
    """Evaluate the confirmed candidate cohort against validated original current-period OFS facts."""
    cohort = candidate_keys[candidate_keys.in_confirmed_cfs_absent & candidate_keys.corp_code.isin(issuers)].copy()
    current = raw.loc[raw.period_role.eq("current"), SOURCE_COLUMNS + ["original_source_replayed_in_step15"]]
    match = current.groupby(SOURCE_COLUMNS, as_index=False, dropna=False).original_source_replayed_in_step15.any()
    match = match.rename(columns={"metric": "ofs_metric", "original_source_replayed_in_step15": "archive_replayed_exact"})
    key = [*SOURCE_COLUMNS[:-1], "ofs_metric"]
    result = cohort.merge(match.assign(verified_original=True), on=key, how="left", validate="one_to_one")
    result["verified_original"] = result.verified_original.eq(True)
    result["archive_replayed_exact"] = result.archive_replayed_exact.eq(True)
    return result


def candidate_summary(candidates):
    by_metric = candidates.groupby("ofs_metric").agg(
        pairs=("verified_original", "size"), verified_pairs=("verified_original", "sum"),
        archive_replayed_exact_pairs=("archive_replayed_exact", "sum"),
    )
    by_metric.loc["all"] = [len(candidates), int(candidates.verified_original.sum()),
                            int(candidates.archive_replayed_exact.sum())]
    return by_metric.assign(coverage=by_metric.verified_pairs / by_metric.pairs.replace(0, np.nan)).reset_index()


def missing_reasons(ofs):
    results = []
    for metric, value in CURRENT_COLUMNS.items():
        subset = ofs[ofs[value].isna()]
        results.append(subset[ANCHOR_COLUMNS + ["financial_statement_scope"]].assign(
            metric=metric, reason=subset[f"{value}_reason"],
        ))
    return pd.concat(results, ignore_index=True).sort_values(FIRM_QUARTER + ["metric"])


def lineage_checks(lineage, raw):
    source_columns = {
        "rcept_no": "source_rcept_no", "metric": "source_metric", "currency": "source_currency",
        "start": "source_start", "end": "source_end", "amount": "source_amount", "period_role": "source_period_role",
        "available_date": "source_available_date", "source_reference": "source_reference",
    }
    source = raw[list(source_columns)].rename(columns=source_columns).drop_duplicates()
    used = lineage[list(source_columns.values())].drop_duplicates().copy()
    for frame in (source, used):
        for column in ("source_start", "source_end", "source_available_date"):
            frame[column] = pd.to_datetime(frame[column])
        frame["source_amount"] = frame.source_amount.map(Decimal)
    joined = used.merge(source, how="left", indicator=True, validate="one_to_one")
    return {
        "future_ofs_components": (~pd.to_datetime(lineage.source_available_date).le(
            pd.to_datetime(lineage.available_date))).sum(),
        "mixed_scope_components": (~lineage.financial_statement_scope.eq("OFS")).sum(),
        "components_without_exact_source": joined._merge.ne("both").sum(),
    }



def audit_panel(frozen, cfs, ofs, raw, lineage, valuations, unavailable):
    period = pd.to_datetime(raw.report_period_end)
    end = pd.to_datetime(raw.end)
    start = pd.to_datetime(raw.start)
    receipt_available = pd.to_datetime(raw.available_date)
    current = raw.period_role.eq("current")
    balance = raw.metric.eq("separate_equity")
    preserved = cfs[CFS_FIELDS].equals(frozen[CFS_FIELDS].where(frozen.scope.eq("CFS") & frozen.timing_verified))
    aligned_keys = frozen[FIRM_QUARTER].merge(ofs[FIRM_QUARTER], on=FIRM_QUARTER, how="outer", indicator=True)
    checks = {
        "duplicate_anchor_keys": frozen.duplicated(FIRM_QUARTER).sum(),
        "duplicate_ofs_panel_keys": ofs.duplicated(FIRM_QUARTER).sum(),
        "duplicate_cfs_panel_keys": cfs.duplicated(FIRM_QUARTER).sum(),
        "ofs_panel_missing_or_extra_keys": aligned_keys._merge.ne("both").sum(),
        "duplicate_ofs_source_period_keys": raw.duplicated(ofs_source.SOURCE_KEY).sum(),
        "mixed_scope_ofs_data": (~raw.financial_statement_scope.eq("OFS")).sum() + (
            ~ofs.financial_statement_scope.eq("OFS")).sum(),
        "mixed_scope_cfs_data": (~cfs.financial_statement_scope.eq("CFS")).sum()
            + cfs.loc[~cfs.cfs_source_row_in_scope, CFS_FIELDS].notna().any(axis=1).sum(),
        "invalid_source_currency_or_unit": (~raw.currency.fillna("").str.fullmatch("[A-Z]{3}")
                                            | ~raw.unit_multiplier.eq(1)).sum(),
        "invalid_source_fiscal_period": (end.isna() | end.gt(period) | (current & end.ne(period))
                                         | (balance & start.notna()) | (~balance & (start.isna() | start.gt(end)))).sum(),
        "missing_direct_source_provenance": (raw.source_reference.fillna("").eq("")
                                             | raw.original_match.fillna("").eq("")).sum(),
        "invalid_source_availability": (~receipt_available.ge(pd.to_datetime(raw.receipt_date))
                                        | ~receipt_available.ge(period)).sum(),
        "missing_ofs_loss_reason": unavailable.reason.fillna("").eq("").sum(),
        "existing_cfs_values_differ": int(not preserved),
        **lineage_checks(lineage, raw),
        **ofs_full_validation.ttm_checks(ofs, lineage),
    }
    outcome = pd.DataFrame({"check": list(checks), "count": [int(value) for value in checks.values()], "expected": 0})
    return pd.concat([outcome, ofs_valuation.valuation_checks(ofs, frozen, valuations)], ignore_index=True)


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".csv":
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(temporary, index=False)
    temporary.replace(path)



def add_archive_gap_reasons(unavailable, raw):
    keys = ["rcept_no", "metric"]
    current = raw[raw.period_role.eq("current")]
    available = current.groupby(keys).verification_complete.any()
    held = current[~current.verification_complete].groupby(keys).replay_status.agg(
        lambda values: "|".join(sorted(set(values))),
    )
    held = held[~available.reindex(held.index, fill_value=False)].rename("archive_hold_reason").reset_index()
    result = unavailable.merge(held, on=keys, how="left", validate="many_to_one")
    result["archive_hold_reason"] = result.archive_hold_reason.fillna("")
    return result


def original_roots(extra):
    paths = [*extra, *known_archive_roots()]
    return list(dict.fromkeys(path.resolve() for path in paths if path.is_dir()))


def full_candidate_summary(cohort):
    columns = ["archive_available", "extract_success", "verification_complete"]
    grouped = cohort.groupby("ofs_metric").agg(pairs=("rcept_no", "size"), **{
        column: (column, "sum") for column in columns
    })
    grouped.loc["all"] = [len(cohort), *(int(cohort[column].sum()) for column in columns)]
    grouped["verification_rate"] = grouped.verification_complete / grouped.pairs.replace(0, np.nan)
    return grouped.reset_index()


def document_full_run(path, manifest, cohort_summary, coverage, unavailable, checks):
    """Update the managed full-run section after integrated outputs were verified."""
    begin = "<!-- BEGIN STEP15 FULL RESULT -->"
    end = "<!-- END STEP15 FULL RESULT -->"
    body = path.read_text(encoding="utf-8")
    if (begin in body) != (end in body):
        raise ValueError("STEP 15 README full-run markers are incomplete")
    lines = [
        begin, "", "## 전체 구축 결과", "",
        f"- {manifest['issuers']:,}개 기업, {manifest['anchors']:,}개 기업-분기 공통 분모",
        f"- 원문 대조 검증을 통과한 OFS 원본 관측치 {manifest['verified_source_rows']:,}개",
        f"- 자동 검증 {len(checks)}항목 통과. 입력 {len(manifest['input_sha256'])}개 파일의 SHA-256 일치.",
        "", "| 계정 | 고정 후보 | 원문 확보 | 추출 성공 | 검증 완료 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    account_labels = {"separate_revenue": "매출액", "separate_operating_income": "영업이익",
                      "separate_net_income": "당기순이익", "separate_equity": "자본총계", "all": "합계"}
    for row in cohort_summary.itertuples(index=False):
        lines.append(f"| {account_labels[row.ofs_metric]} | {row.pairs:,} | {row.archive_available:,} | "
                     f"{row.extract_success:,} | {row.verification_complete:,} |")
    overall = coverage[coverage.year.eq("all")]
    lines.extend(["", "| 기업-분기 확보 기준 | CFS만 | OFS만 | 양쪽 | 양쪽 미확보 | 어느 한쪽 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for metric, label in (("any_account", "1개 이상"), ("all_four_accounts", "4개 모두")):
        counts = overall[overall.metric.eq(metric)].set_index("statistic").firm_quarters
        lines.append(f"| {label} | " + " | ".join(
            f"{counts[name]:,}" for name in ("cfs_only", "ofs_only", "both", "neither", "either")
        ) + " |")
    lines.extend(["", "| 계산 항목 | 기업-분기 |", "| --- | ---: |"])
    indicators = overall[overall.section.isin(["ofs_ttm", "ofs_valuation"])]
    for row in indicators.itertuples(index=False):
        label = f"TTM {row.metric}" if row.section == "ofs_ttm" else row.metric
        lines.append(f"| {label} | {row.firm_quarters:,} |")
    lines.append("")
    reasons = unavailable.archive_hold_reason.where(unavailable.archive_hold_reason.ne(""), unavailable.reason)
    causes = reasons.value_counts().head(5)
    lines.extend(f"- OFS 패널 미확보 사유 `{reason}` {count:,}쌍" for reason, count in causes.items())
    lines.extend(["", end])
    block = "\n".join(lines)
    if begin in body:
        start = body.index(begin)
        finish = body.index(end, start) + len(end)
        body = body[:start] + block + body[finish:]
    else:
        body = body.rstrip() + "\n\n" + block + "\n"
    temporary = path.with_suffix(".md.part")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Build all frozen corporate-quarter anchors")
    modes.add_argument("--sample", type=int, default=COMPANY_SAMPLE_SIZE, help="Number of smoke-test companies")
    parser.add_argument("--dry-run", action="store_true", help="Check local input paths without building any data")
    parser.add_argument("--strict-sample", action="store_true", help="Exercise complete archive verification for sampled companies")
    parser.add_argument("--archive-root", type=Path, action="append", default=[],
                        help="Additional local archive directory with document/ and xbrl/ subdirectories")
    parser.add_argument("--replay-workers", type=int, default=4, help="Local original replay workers (1–16)")
    args = parser.parse_args(argv)
    if args.sample < 1:
        parser.error("--sample must be positive")
    if not 1 <= args.replay_workers <= 16:
        parser.error("--replay-workers must be between 1 and 16")
    if args.full and args.strict_sample:
        parser.error("--strict-sample is a sample mode")
    strict_archive = args.full or args.strict_sample
    missing_roots = [path for path in args.archive_root if not path.is_dir()]
    if missing_roots:
        parser.error(f"missing local archive directories: {missing_roots}")
    roots = original_roots(args.archive_root)
    receipts_path = SNAPSHOT / "repaired_filing_receipts.parquet"
    required = [CFS_PANEL, CLASSIFICATION, SUBSTITUTES, receipts_path, DAILY,
                SNAPSHOT / "repaired_filing_facts.parquet"]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local inputs: {missing}")
    if args.dry_run:
        for path in required:
            print(path.relative_to(ROOT))
        for path in roots:
            print(f"archive root {path}")
        print(f"Mode: {'full archive verification' if args.full else f'smoke ({args.sample} issuers)'}; no files written")
        return 0

    started = perf_counter()
    before = fingerprints(protected_files())
    frozen = pd.read_parquet(CFS_PANEL)
    candidate_keys, reconciliation = ofs_source.read_candidate_reconciliation(CLASSIFICATION.parent)
    confirmed = candidate_keys[candidate_keys.in_confirmed_cfs_absent]
    if len(confirmed) != CONFIRMED_COHORT_PAIRS:
        raise ValueError(f"Expected {CONFIRMED_COHORT_PAIRS:,} candidate pairs, found {len(confirmed):,}")
    issuers = sorted(frozen.corp_code.unique()) if args.full else select_issuers(frozen, candidate_keys, args.sample)
    anchors = frozen[frozen.corp_code.isin(issuers)].sort_values(FIRM_QUARTER).reset_index(drop=True)
    cohort_keys = confirmed if args.full else confirmed[confirmed.corp_code.isin(issuers)]
    source_issuers = sorted(set(issuers) | set(cohort_keys.corp_code))
    sessions = read_sessions(DAILY)
    raw, source_quality = ofs_source.read_sources(SNAPSHOT, source_issuers, sessions=sessions)
    receipts = pd.read_parquet(receipts_path, filters=[("corp_code", "in", issuers)])
    source_done = perf_counter()
    print(f"Snapshot OFS observations={len(raw):,} candidate_pairs={len(cohort_keys):,} "
          f"panel_anchors={len(anchors):,}", flush=True)

    if strict_archive:
        replay, cohort = ofs_original_replay.replay_originals(
            raw, cohort_keys, roots, max_workers=args.replay_workers,
            progress=lambda done, total: print(f"Original replay {done:,}/{total:,} receipts", flush=True),
        )
        replay_key = ofs_source.SOURCE_KEY
        replay_fields = replay_key + [column for column in replay if column not in raw]
        raw = raw.merge(replay[replay_fields], on=replay_key, how="left", validate="one_to_one")
        if raw.replay_status.isna().any():
            raise ValueError("Archive replay did not return a result for every source row")
        raw["verification_complete"] = raw.verification_complete.eq(True)
        raw["original_source_replayed_in_step15"] = raw.verification_complete
        accepted = raw[raw.verification_complete].copy()
        candidate_key = ["corp_code", "rcept_no", "report_period_end", "ofs_metric"]
        expected_candidates = pd.MultiIndex.from_frame(cohort_keys[candidate_key])
        actual_candidates = pd.MultiIndex.from_frame(cohort[candidate_key])
        if len(actual_candidates) != len(expected_candidates) or not expected_candidates.isin(actual_candidates).all():
            raise ValueError("Archive candidate audit did not cover every fixed candidate pair")
        print(f"Archive-verified source observations={len(accepted):,}. Building scope-specific data.", flush=True)
        cohort_summary = full_candidate_summary(cohort)
    else:
        replay = ofs_source.replay_original_sample(raw, roots, maximum_receipts=25)
        replay_key = ["rcept_no", "corp_code", "metric", "start", "end", "currency", "source_reference"]
        if replay.empty:
            raw["archive_replay_status"] = "not_sampled"
        else:
            raw = raw.merge(replay.rename(columns={"status": "archive_replay_status"}), on=replay_key,
                            how="left", validate="many_to_one")
            raw["archive_replay_status"] = raw.archive_replay_status.fillna("not_sampled")
        raw["original_source_replayed_in_step15"] = raw.archive_replay_status.isin(
            ["exact_reference_and_value", "exact_context_and_value"],
        )
        accepted = raw
        cohort = candidate_values(candidate_keys, raw, issuers)
        cohort_summary = candidate_summary(cohort)

    panel, lineage = ofs_periods.build_ofs_panel(anchors[ANCHOR_COLUMNS], accepted, receipts=receipts)
    panel = panel.sort_values(FIRM_QUARTER).reset_index(drop=True)
    valuation = ofs_valuation.add_ofs_valuations(panel, anchors)
    coverage = ofs_valuation.coverage_table(anchors, panel, valuation)
    cfs = cfs_only_view(anchors)
    unavailable = missing_reasons(panel)
    if strict_archive:
        unavailable = add_archive_gap_reasons(unavailable, raw)
    checks = audit_panel(anchors, cfs, panel, accepted, lineage, valuation, unavailable)
    if strict_archive:
        checks.loc[len(checks)] = ("archive_unverified_values_in_accepted_sources", int(
            (~accepted.verification_complete | accepted.archive_source_reference.fillna("").eq("")
             | accepted.archive_path.fillna("").eq("")).sum()), 0)
        checks.loc[len(checks)] = ("archive_verified_values_differ", int(
            accepted.archive_amount.map(Decimal).ne(accepted.amount.map(Decimal)).sum()), 0)
        checks.loc[len(checks)] = ("archive_verified_candidates_without_extraction", int(
            (cohort.verification_complete & (~cohort.archive_available | ~cohort.extract_success)).sum()), 0)
        checks.loc[len(checks)] = ("duplicate_candidate_audit_keys", int(cohort.duplicated(
            ["corp_code", "rcept_no", "report_period_end", "ofs_metric"]).sum()), 0)
    else:
        checks.loc[len(checks)] = ("sampled_original_values_disagree", int(replay.status.eq("source_value_differs").sum()), 0)
    after = fingerprints(protected_files())
    checks.loc[len(checks)] = ("protected_input_files_changed", sum(
        before.get(path) != after.get(path) for path in before.keys() | after.keys()), 0)
    mode = "full" if args.full else "archive_smoke" if args.strict_sample else "smoke"
    data_out, table_out = DATA_OUT / mode, TABLE_OUT / mode
    write(checks, table_out / "ofs_quality_checks.csv")
    if checks["count"].ne(checks.expected).any():
        print(checks[checks["count"].ne(checks.expected)].to_string(index=False))
        return 1
    ttm_fields = [col for col in panel if "_ttm" in col or "_yoy" in col]
    frames = {
        "cfs_company_quarter_panel.parquet": cfs,
        "ofs_source_values.parquet": accepted,
        "ofs_company_quarter_panel.parquet": panel.drop(columns=ttm_fields),
        "ofs_ttm_growth.parquet": panel[ANCHOR_COLUMNS + ["financial_statement_scope"] + ttm_fields],
        "ofs_calculation_lineage.parquet": lineage,
        "ofs_valuations.parquet": valuation,
        "ofs_unavailable_accounts.parquet": unavailable,
        "ofs_candidate_verification.parquet": cohort,
        "ofs_original_archive_replay.parquet": replay,
    }
    if strict_archive:
        frames["ofs_source_extraction_audit.parquet"] = raw
    for name, frame in frames.items():
        write(frame, data_out / name)
    for name, frame in {
        "ofs_candidate_reconciliation.csv": reconciliation,
        "ofs_candidate_verification.csv": cohort_summary,
        "cfs_ofs_coverage.csv": coverage,
        **({"ofs_candidate_replay_status.csv": cohort.groupby(
            ["ofs_metric", "candidate_replay_status"], as_index=False,
        ).agg(pairs=("rcept_no", "size"), receipts=("rcept_no", "nunique"))} if strict_archive else {}),
        "ofs_unavailable_summary.csv": unavailable.groupby(
            ["metric", "reason"] + (["archive_hold_reason"] if strict_archive else []), as_index=False,
        ).agg(firm_quarters=("rcept_no", "size"), issuers=("corp_code", "nunique")),
        "ofs_source_quality.csv": source_quality.groupby(["metric", "source_quality_reason"], dropna=False,
                                                          as_index=False).agg(
            source_rows=("rcept_no", "size"), receipts=("rcept_no", "nunique"), issuers=("corp_code", "nunique"),
        ),
    }.items():
        write(frame, table_out / name)
    manifest = {
        "mode": mode, "sample_seed": None if args.full else SEED,
        "issuers": len(issuers), "frozen_issuer_population": frozen.corp_code.nunique(),
        "anchors": len(anchors), "frozen_anchor_population": len(frozen),
        "source_rows": len(raw), "verified_source_rows": int(raw.original_source_replayed_in_step15.sum()),
        "candidate_pairs": len(cohort), "verified_candidate_pairs": int(
            cohort.verification_complete.sum() if strict_archive else cohort.verified_original.sum()),
        "original_archive_replay": {name: int(count) for name, count in replay[
            "replay_status" if strict_archive else "status"].value_counts().items()},
        "sources_seconds": round(source_done - started, 2), "runtime_seconds": round(perf_counter() - started, 2),
        "input_sha256": before, "rows_written": {name: len(frame) for name, frame in frames.items()},
    }
    if args.full:
        document_full_run(ROOT / "outputs" / STAGE / "README.md", manifest, cohort_summary, coverage, unavailable, checks)
    manifest_path = table_out / "ofs_run_manifest.json"
    temporary = manifest_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    if strict_archive:
        print(cohort_summary.to_string(index=False), flush=True)
    print(f"{manifest['mode']} issuers={len(issuers)} anchors={len(anchors)} source_rows={len(raw)} "
          f"verified_candidates={manifest['verified_candidate_pairs']}/{len(cohort)} "
          f"runtime_seconds={manifest['runtime_seconds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
