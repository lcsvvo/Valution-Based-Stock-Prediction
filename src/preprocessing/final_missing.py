"""STEP 11 final accounting of the CFS account gaps on the fixed STEP 10 denominator.

Unit: STEP 10 receipt x core CFS account (revenue, operating income, parent net income, parent equity),
4 x 117,239 = 468,956 pairs. A pair is present when the receipt has a current-period CFS fact.

Stages (each reads existing files only and can be rerun; outputs are replaced atomically):
- ``classify``: initial gaps, STEP 11 recoveries and, for each of the STEP 11 residual pairs (100,259 on the fixed
  denominator), one representative cause, all cause flags, auxiliary flags (post-hoc value, later CFS on a
  CFS-absent receipt, OFS substitute) and one of four recoverability states.
- ``recover``: the only values actually adopted are the 08 re-parse values of the original receipt that land on a
  remaining gap (already in the PIT panel overlay). Same-period CFS values first disclosed by a later receipt of
  the issuer (correction or next-year comparative) are post-hoc values: kept in a separate file, never counted as
  recovery and never applied to the PIT panel. OFS values on CFS-absent receipts are listed as substitutes, not as
  CFS recovery. Nothing is estimated.
- ``plan`` / ``collect``: receipts whose original archives are missing; ``collect`` downloads them only with
  ``--execute`` through the existing cached OpenDART client, resumable and capped by ``--max-requests``.
- ``verify``: the final table and checks.
"""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.preprocessing.filing_facts import EQUITY, INCOME, METRICS, OF_EQUITY, OF_INCOME, OPERATING, REVENUE
from src.preprocessing.filing_repair_coverage import current_coverage, read_current, read_receipts

ROOT = Path(__file__).resolve().parents[2]
STAGE = "11_filing_financial_repair"
STEP10 = ROOT / "data/processed/filing_and_valuation/10_filing_financials"
PARSER = ROOT / "data/processed/filing_and_valuation" / STAGE / "parser_v2"
SNAPSHOT = PARSER / "snapshot"
PANEL_DIR = ROOT / "data/processed/filing_and_valuation" / STAGE / "research_panel"
OUTPUT = ROOT / "data/processed/filing_and_valuation" / STAGE / "final_missing"
TABLES = ROOT / "outputs" / STAGE / "tables/final_missing"
ARCHIVE_CACHE = ROOT / "private" / STAGE / "final_missing/archives"
KEY = ["rcept_no", "metric"]
OFS_EQUIVALENT = {REVENUE: REVENUE, OPERATING: OPERATING, INCOME: OF_INCOME, EQUITY: OF_EQUITY}

# Representative cause, in priority order. Every remaining gap gets exactly one; all apply as flags.
CAUSES = [
    ("pit_unverified", "공시 이용 가능일 미확인"),
    ("source_value_conflict", "출처 간 값 충돌"),
    ("cfs_absent_ofs_available", "CFS 미작성 확인, OFS 확보"),
    ("cfs_absent_ofs_insufficient", "CFS 미작성 확인, OFS 불충분"),
    ("official_source_missing", "공식 원본 미확보"),
    ("period_or_version_mismatch", "회계기간 또는 공시 버전 불일치"),
    ("definition_mismatch", "계정 정의 불일치"),
    ("parser_mapping_error", "파싱 및 계정 매핑 오류"),
    ("account_not_in_original", "원문에서 계정 미발견"),
    ("cfs_exists_account_missing", "CFS 작성 확인, 계정 누락"),
    ("cfs_preparation_unconfirmed", "CFS 작성 여부 미확정"),
]
STATES = {
    "recoverable_existing_data": "기존 수집 원문으로 복구(08 채택, 실제 처리)",
    "needs_official_collection": "공식 자료 추가 수집 후 복구 가능성 있음",
    "not_recoverable_official": "공식 근거상 복구 불가",
    "held_insufficient_evidence": "근거 부족으로 판단 보류",
}
ARCHIVE_GAPS = {"archive_access_or_cache_gap", "api_other_receipt_version_archive_gap", "api_unsupported_period_archive_gap"}


# Stage 1: counts and classification ---------------------------------------------------------------------

def pair_grid(receipts, base_pairs, repaired_pairs):
    grid = receipts[["rcept_no", "corp_code", "ticker", "report_period_end", "report_code", "available_date"]].merge(
        pd.DataFrame({"metric": list(METRICS)}), how="cross")
    for column, pairs in (("baseline_present", base_pairs), ("repaired_present", repaired_pairs)):
        grid = grid.merge(pairs[KEY].drop_duplicates().assign(**{column: True}), on=KEY, how="left", validate="one_to_one")
        grid[column] = grid[column].eq(True)
    return grid


def overlay_pairs(overlay):
    """08 values counted once per CFS pair."""
    if overlay is None or overlay.empty:
        return pd.DataFrame(columns=KEY)
    return overlay.loc[overlay.fs_div.eq("CFS"), KEY].drop_duplicates()


def account_status(grid, overlay):
    """initial_missing, step11_recovered, step08_recovered, final_missing; 08 must target a remaining gap."""
    grid = grid.copy()
    grid["initial_missing"] = ~grid.baseline_present
    grid["step11_recovered"] = grid.initial_missing & grid.repaired_present
    o = overlay_pairs(overlay).assign(step08=True)
    grid = grid.merge(o, on=KEY, how="left")
    grid["step08"] = grid.step08.eq(True)
    grid["step08_recovered"] = grid.step08 & grid.initial_missing & ~grid.repaired_present
    grid["step08_not_a_gap"] = grid.step08 & ~(grid.initial_missing & ~grid.repaired_present)
    grid["residual_after_step11"] = grid.initial_missing & ~grid.repaired_present
    grid["final_missing"] = grid.residual_after_step11 & ~grid.step08_recovered
    grid["lost_after_step11"] = grid.baseline_present & ~grid.repaired_present
    return grid.drop(columns=["step08"])


def cause_flags(frame):
    """Boolean flag per cause from the integrated diagnostics joined onto each remaining gap."""
    f = frame
    cfs_absent = (f.scope_status.isin(["confirmed_ofs_only", "confirmed_cfs_absent_ofs_unverified"])
                  | f.unresolved_reason.eq("no_consolidated_statements_confirmed")
                  | f.pair_category.eq("structural_missing"))
    hold = f.step08_hold.fillna("")
    flags = pd.DataFrame(index=f.index)
    flags["pit_unverified"] = (f.unresolved_reason.eq("receipt_or_availability_unverified")
                               | f.pair_reason.eq("receipt_or_availability_unverified"))
    flags["source_value_conflict"] = f.pair_category.eq("conflict") | f.unresolved_reason.eq("unresolved_value_conflict")
    flags["cfs_absent_ofs_available"] = cfs_absent & f.ofs_present
    flags["cfs_absent_ofs_insufficient"] = cfs_absent & ~f.ofs_present
    flags["official_source_missing"] = f.pair_category.eq("source_missing") | f.unresolved_reason.isin(ARCHIVE_GAPS)
    flags["period_or_version_mismatch"] = (f.pair_reason.eq("period_or_duration_unrecognized")
                                           | hold.isin(["short_fiscal_year_transition", "period_not_confirmed"])
                                           | f.unresolved_reason.eq("bulk_candidate_version_unverified"))
    flags["definition_mismatch"] = (f.pair_category.eq("definition_difference")
                                    | f.pair_reason.eq("owner_attribution_not_presented")
                                    | hold.eq("only_total_reported_nci_not_presented"))
    flags["parser_mapping_error"] = (f.pair_category.isin(["parser_error", "new_rule_candidate"])
                                     | hold.isin(["no_statement_anchor", "identity_components_missing"]))
    flags["account_not_in_original"] = f.pair_reason.eq("target_account_not_found") | hold.eq("no_value_in_original")
    flags["cfs_exists_account_missing"] = f.scope_status.eq("confirmed_cfs_exists") & ~cfs_absent
    flags["cfs_preparation_unconfirmed"] = ~cfs_absent & ~f.scope_status.eq("confirmed_cfs_exists")
    return flags


def representative(flags):
    names = [name for name, _ in CAUSES]
    chosen = np.select([flags[name].values for name in names], names, default="cfs_preparation_unconfirmed")
    return pd.Series(chosen, index=flags.index)


def recoverability(frame):
    """Four states on the STEP 11 residual. Post-hoc values never make a pair recoverable."""
    cause = frame.cause
    structural = cause.isin(["cfs_absent_ofs_available", "cfs_absent_ofs_insufficient"])
    official_no = cause.eq("definition_mismatch") & (
        frame.pair_reason.eq("owner_attribution_not_presented")
        | frame.step08_hold.fillna("").eq("only_total_reported_nci_not_presented"))
    return pd.Series(np.select(
        [frame.step08_recovered, structural | official_no, cause.eq("official_source_missing")],
        ["recoverable_existing_data", "not_recoverable_official", "needs_official_collection"],
        default="held_insufficient_evidence"), index=frame.index)


def absence_review(gaps):
    """CFS-absent gaps that a later receipt reports with a same-period CFS value: evidence and likely reason.

    The original receipt stays a structural gap (no CFS recovery). The reason is descriptive and unverified:
    a later comparative suggests consolidation started later or prior figures were restated; a later current
    value (correction or other receipt) contradicts the absence and is flagged for manual review."""
    g = gaps[gaps.structural_with_later_cfs].copy()
    evidence = pd.DataFrame({
        "scope_confirmed_ofs_only": g.scope_status.isin(["confirmed_ofs_only", "confirmed_cfs_absent_ofs_unverified"]),
        "api_no_consolidated": g.unresolved_reason.eq("no_consolidated_statements_confirmed"),
        "pair_structural": g.pair_category.eq("structural_missing")})
    g["absence_evidence"] = evidence.apply(lambda r: "|".join(k for k, v in r.items() if v), axis=1)
    g["absence_evidence_count"] = evidence.sum(axis=1)
    g["later_cfs_reason"] = np.where(
        g.post_hoc_roles.fillna("").str.contains("current"), "same_period_cfs_in_other_receipt_review",
        "cfs_comparative_in_later_report_unverified")
    g["ofs_substitute_usable"] = g.ofs_present
    return g[KEY + ["ticker", "corp_code", "report_period_end", "available_date", "cause", "scope_status",
                    "unresolved_reason", "pair_category", "absence_evidence", "absence_evidence_count",
                    "post_hoc_roles", "post_hoc_first_available", "later_cfs_reason", "ofs_substitute_usable"]]


def later_values(gaps, facts):
    """Same-period CFS facts of the same issuer and account reported by another, later receipt."""
    columns = ["rcept_no", "corp_code", "metric", "currency", "start", "end", "amount", "precision_unit",
               "period_role", "duration", "available_date", "correction_tag"]
    facts = facts[[c for c in columns if c in facts]].rename(columns={"rcept_no": "source_rcept_no",
                                                                       "available_date": "source_available_date"})
    found = gaps[["rcept_no", "corp_code", "metric", "report_period_end", "report_code", "available_date"]].merge(
        facts, left_on=["corp_code", "metric", "report_period_end"], right_on=["corp_code", "metric", "end"])
    found = found[found.source_rcept_no.ne(found.rcept_no) & found.source_available_date.gt(found.available_date)]
    return found


def standard_duration(report_code, metric, start, end):
    """The duration the original receipt would report: instant for equity, fiscal YTD/annual for flows."""
    if metric == EQUITY:
        return pd.isna(start)
    if pd.isna(start):
        return False
    months = {"11013": 3, "11012": 6, "11014": 9, "11011": 12}.get(str(report_code))
    if months is None:
        return False
    expected = (pd.Timestamp(end) + timedelta(days=1)) - pd.DateOffset(months=months)
    return pd.Timestamp(start) == expected


def choose_later(found):
    """Earliest later receipt with one unambiguous standard-duration amount; else the reason it is held."""
    if found.empty:
        return pd.DataFrame(), pd.DataFrame()
    found = found.copy()
    found["standard"] = [standard_duration(c, m, s, e) for c, m, s, e in
                         zip(found.report_code, found.metric, found.start, found.end)]
    found["amount_num"] = pd.to_numeric(found.amount, errors="coerce")
    usable = found[found.standard & found.amount_num.notna()]
    picked, held = [], []
    for key, group in usable.sort_values(["source_available_date", "source_rcept_no"]).groupby(KEY, sort=False):
        first = group[group.source_available_date.eq(group.source_available_date.iloc[0])]
        if first.currency.nunique() != 1 or first.amount_num.nunique() != 1:
            held.append({"rcept_no": key[0], "metric": key[1], "hold_reason": "later_values_disagree"})
            continue
        row = first.iloc[0]
        others = group[group.source_available_date.gt(row.source_available_date)]
        restated = bool(len(others) and (others.amount_num.ne(row.amount_num).any()))
        picked.append({"rcept_no": key[0], "metric": key[1], "fs_div": "CFS", "currency": row.currency,
                       "start": row.start, "end": row.end, "amount": row.amount, "precision_unit": row.precision_unit,
                       "source_rcept_no": row.source_rcept_no, "source_period_role": row.period_role,
                       "source_correction_tag": row.get("correction_tag", ""),
                       "original_available_date": row.available_date,
                       "value_available_date": row.source_available_date,
                       "later_versions_differ": restated, "recovery_method": "post_hoc_later_receipt_same_period"})
    seen = {tuple(x) for x in usable[KEY].drop_duplicates().itertuples(index=False, name=None)}
    for key in found[KEY].drop_duplicates().itertuples(index=False, name=None):
        if key not in seen:
            held.append({"rcept_no": key[0], "metric": key[1], "hold_reason": "later_value_nonstandard_duration"})
    return pd.DataFrame(picked), pd.DataFrame(held)


def classify(grid, unresolved, pairs, scope, ofs_pairs, review, post_hoc):
    """Every STEP 11 residual pair (08 recoveries included, with their own state)."""
    gaps = grid[grid.residual_after_step11].copy()
    gaps = gaps.merge(unresolved[KEY + ["reason", "repair_status", "major_api_outcome"]].drop_duplicates(KEY).rename(
        columns={"reason": "unresolved_reason"}), on=KEY, how="left", validate="one_to_one")
    gaps = gaps.merge(pairs[KEY + ["category", "reason", "source_available"]].drop_duplicates(KEY).rename(
        columns={"category": "pair_category", "reason": "pair_reason"}), on=KEY, how="left", validate="one_to_one")
    gaps = gaps.merge(scope[["rcept_no", "status"]].drop_duplicates("rcept_no").rename(columns={"status": "scope_status"}), on="rcept_no", how="left", validate="many_to_one")
    hold = (review.loc[review.status.eq("held"), KEY + ["hold_reason"]].drop_duplicates(KEY)
            if review is not None and len(review) else pd.DataFrame(columns=KEY + ["hold_reason"]))
    gaps = gaps.merge(hold.rename(columns={"hold_reason": "step08_hold"}), on=KEY, how="left")
    gaps["ofs_present"] = [pair in ofs_pairs for pair in zip(gaps.rcept_no, gaps.metric.map(OFS_EQUIVALENT))]
    gaps = gaps.merge(post_hoc, on=KEY, how="left", validate="one_to_one")
    for column in ("post_hoc_any", "post_hoc_standard"):
        gaps[column] = gaps[column].eq(True)
    flags = cause_flags(gaps)
    gaps["cause"] = representative(flags)
    gaps["cause_label"] = gaps.cause.map(dict(CAUSES))
    gaps["cause_flags"] = flags.apply(lambda row: "|".join(name for name, on in row.items() if on), axis=1)
    gaps["cause_count"] = flags.sum(axis=1)
    gaps["cfs_absent"] = flags.cfs_absent_ofs_available | flags.cfs_absent_ofs_insufficient
    gaps.loc[gaps.step08_recovered, ["post_hoc_any", "post_hoc_standard"]] = False
    gaps["structural_with_later_cfs"] = gaps.cfs_absent & gaps.post_hoc_any
    gaps["ofs_substitute"] = gaps.cfs_absent & gaps.ofs_present & ~gaps.step08_recovered
    gaps["state"] = recoverability(gaps)
    gaps["state_label"] = gaps.state.map(STATES)
    gaps["year"] = pd.to_datetime(gaps.report_period_end).dt.year
    return gaps


def summary_tables(gaps):
    rows = []
    for by in (["cause"], ["state"], ["cause", "state"], ["metric", "cause"], ["year", "cause"], ["metric", "state"]):
        for key, n in gaps.groupby(by).size().items():
            key = key if isinstance(key, tuple) else (key,)
            rows.append({"group_by": "+".join(by), **dict(zip(by, key)), "pairs": int(n)})
    return pd.DataFrame(rows)


def mark_adopted(post_hoc_values, gaps):
    """Post-hoc rows of pairs whose original-receipt value was adopted stay for audit but are not counted."""
    if post_hoc_values.empty:
        return post_hoc_values.assign(adopted_original_value=pd.Series(dtype=bool),
                                      post_hoc_counted=pd.Series(dtype=bool))
    adopted = set(gaps.loc[gaps.step08_recovered, KEY].itertuples(index=False, name=None))
    marked = [pair in adopted for pair in zip(post_hoc_values.rcept_no, post_hoc_values.metric)]
    return post_hoc_values.assign(adopted_original_value=marked, post_hoc_counted=[not m for m in marked])


def adopted_post_hoc_audit(post_hoc_values, overlay, gaps):
    """One row per pair with both an adopted original value and a later same-period value.

    The adopted value is the overlay row with the post-hoc row's start/end. Equal values keep the adoption;
    a difference keeps it too (the original disclosure is the PIT value) but is listed for review."""
    columns = ["rcept_no", "metric", "ticker", "corp_code", "report_period_end", "original_available_date",
               "adopted_fs_div", "adopted_currency", "adopted_start", "adopted_end", "adopted_amount",
               "adopted_source_reference", "adopted_recovery_method", "adopted_account_name",
               "post_hoc_fs_div", "post_hoc_rcept_no", "post_hoc_available_date", "post_hoc_period_role",
               "post_hoc_correction_tag", "post_hoc_currency", "post_hoc_start", "post_hoc_end", "post_hoc_amount",
               "later_versions_differ", "difference", "relative_difference", "audit_status"]
    if post_hoc_values.empty or overlay is None or overlay.empty:
        return pd.DataFrame(columns=columns)
    ph = post_hoc_values[post_hoc_values.adopted_original_value]
    if ph.empty:
        return pd.DataFrame(columns=columns)
    ov = overlay[overlay.fs_div.eq("CFS")].copy()
    for frame in (ov, ph):
        frame["_start"] = pd.to_datetime(frame.start, errors="coerce")
        frame["_end"] = pd.to_datetime(frame.end, errors="coerce")
    ov = ov.rename(columns={c: f"adopted_{c}" for c in ["fs_div", "currency", "start", "end", "amount",
                                                         "source_reference", "recovery_method", "account_name"]})
    ph = ph.rename(columns={"fs_div": "post_hoc_fs_div", "source_rcept_no": "post_hoc_rcept_no",
                            "value_available_date": "post_hoc_available_date",
                            "source_period_role": "post_hoc_period_role",
                            "source_correction_tag": "post_hoc_correction_tag", "currency": "post_hoc_currency",
                            "start": "post_hoc_start", "end": "post_hoc_end", "amount": "post_hoc_amount"})
    audit = ph.merge(ov.drop(columns=["report_period_end"], errors="ignore"), on=KEY + ["_start", "_end"], how="left")
    audit = audit.merge(gaps[KEY + ["ticker", "corp_code", "report_period_end"]], on=KEY, how="left")
    adopted = pd.to_numeric(audit.adopted_amount, errors="coerce")
    later = pd.to_numeric(audit.post_hoc_amount, errors="coerce")
    audit["difference"] = later - adopted
    audit["relative_difference"] = (audit.difference / adopted.abs()).where(adopted.ne(0))
    same = audit.adopted_amount.notna() & audit.difference.eq(0) & audit.adopted_currency.eq(audit.post_hoc_currency)
    audit["audit_status"] = np.select(
        [audit.adopted_amount.isna(), same],
        ["adopted_duration_not_matched_review", "same_value_keep_adopted"],
        default="value_differs_keep_adopted_review")
    if audit.duplicated(KEY).any():
        raise ValueError("adopted overlay has more than one value for a post-hoc period")
    return audit[columns]


# Stage 3: collection plan -------------------------------------------------------------------------------

def collection_plan(gaps, cache_roots):
    targets = gaps[gaps.state.eq("needs_official_collection")]
    receipts = targets.drop_duplicates("rcept_no")[["rcept_no", "corp_code", "report_code", "report_period_end"]]
    rows = []
    for row in receipts.itertuples(index=False):
        for endpoint, folder in (("document.xml", "document"), ("fnlttXbrl.xml", "xbrl")):
            cached = any((Path(root) / folder / f"{row.rcept_no}.zip").is_file() for root in cache_roots)
            rows.append({"rcept_no": row.rcept_no, "corp_code": row.corp_code, "report_code": row.report_code,
                         "report_period_end": row.report_period_end, "endpoint": endpoint,
                         "already_cached": cached, "pairs": int(targets.rcept_no.eq(row.rcept_no).sum())})
    return pd.DataFrame(rows, columns=["rcept_no", "corp_code", "report_code", "report_period_end", "endpoint",
                                       "already_cached", "pairs"])


# Stage 4: verify ----------------------------------------------------------------------------------------

def final_table(grid, gaps, post_hoc_values):
    """Mutually exclusive rows that add up to the STEP 11 residual, then overlay rows that are not additive."""
    fixed = grid[grid.in_step10]
    initial = int(fixed.initial_missing.sum())
    g = gaps[gaps.in_step10]
    state = g.state.value_counts()
    ph = (post_hoc_values[post_hoc_values.post_hoc_counted].merge(g.loc[~g.step08_recovered, KEY], on=KEY)
          if len(post_hoc_values) else post_hoc_values)

    def row(section, label, count, note=""):
        return {"section": section, "item": label, "pairs": int(count),
                "share_of_initial": round(count / initial, 6) if initial else None, "note": note}

    structural = g.cause.str.startswith("cfs_absent") & g.state.eq("not_recoverable_official")  # 08 recoveries excluded
    official_other = g.state.eq("not_recoverable_official") & ~structural
    return pd.DataFrame([
        row("denominator", "고정 분모", len(fixed), "STEP 10 공시 x 핵심 CFS 4계정"),
        row("denominator", "최초 결측", initial, "CFS 당기값 없음"),
        row("recovered", "기존 직접 복구(STEP 11 통합)", fixed.step11_recovered.sum(), "원 공시 값, PIT 유지"),
        row("residual", "STEP 11 잔여 결측", len(g), "아래 배타 항목 합계와 일치"),
        row("exclusive", "신규 직접 복구(08 원문 재파싱, 실제 처리)", state.get("recoverable_existing_data", 0),
            "원 공시 값, 연구 패널 반영"),
        row("exclusive", "구조적 결측: CFS 미작성, OFS 활용 가능", (structural & g.ofs_present).sum(),
            "CFS 복구 아님, OFS 대체 활용은 별도 기준"),
        row("exclusive", "구조적 결측: CFS 미작성, OFS 불충분", (structural & ~g.ofs_present).sum()),
        row("exclusive", "공식 근거상 복구 불가(비지배지분 미표시 등)", official_other.sum(),
            "비지배지분 0 가정 금지"),
        row("exclusive", "추가 수집 필요(공식 원본 미확보)", state.get("needs_official_collection", 0)),
        row("exclusive", "판단 보류", state.get("held_insufficient_evidence", 0)),
        row("auxiliary", "사후 확인 가능(이후 공시의 같은 기간 CFS 값 존재)", g.post_hoc_any.sum(),
            "복구 건수 아님, PIT 패널 미반영"),
        row("auxiliary", "  그중 표준 기간 단일 값 확보", len(ph), "post_hoc_values.parquet"),
        row("auxiliary", "  그중 구조적 결측(CFS 미작성 확인)", g.structural_with_later_cfs.sum(),
            "structural_later_cfs_review.parquet"),
        row("auxiliary", "OFS 대체 활용 가능", g.ofs_substitute.sum(),
            "같은 공시의 OFS 동일 계정; 순이익, 자본은 별도 기준(지배, 총계 구분 없음); CFS와 혼용 금지"),
    ])


EXPECTED_FULL = {"fixed_denominator_pairs": 468956, "initial_missing": 109309, "step11_recovered": 9050,
                 "step11_residual": 100259}


def checks(grid, gaps, post_hoc_values, sample=False, overlay=None):
    fixed = grid[grid.in_step10]
    g = gaps[gaps.in_step10]
    counted = fixed[["step11_recovered", "step08_recovered", "final_missing"]].sum(axis=1)
    exclusive = final_table(grid, gaps, post_hoc_values)
    exclusive_sum = int(exclusive.loc[exclusive.section.eq("exclusive"), "pairs"].sum())
    rows = []
    if not sample:
        actual = {"fixed_denominator_pairs": len(fixed), "initial_missing": int(fixed.initial_missing.sum()),
                  "step11_recovered": int(fixed.step11_recovered.sum()),
                  "step11_residual": int(fixed.residual_after_step11.sum())}
        rows += [{"check": f"{k}_matches_step11", "count": actual[k] - v, "expected": 0} for k, v in EXPECTED_FULL.items()]
    rows += [
        {"check": "existing_values_lost", "count": int(fixed.lost_after_step11.sum()), "expected": 0},
        {"check": "initial_gap_not_counted", "count": int((counted[fixed.initial_missing] == 0).sum()), "expected": 0},
        {"check": "step08_values_not_on_a_residual_gap", "count": int(grid.step08_not_a_gap.sum()), "expected": 0},
        {"check": "classified_minus_residual", "count": len(g) - int(fixed.residual_after_step11.sum()), "expected": 0},
        {"check": "exclusive_rows_minus_residual", "count": exclusive_sum - len(g), "expected": 0},
        {"check": "step08_recovered_minus_overlay_cfs_pairs_in_grid",
         "count": int(grid.step08_recovered.sum()) - len(overlay_pairs(overlay).merge(grid[KEY], on=KEY)), "expected": 0},
        {"check": "cfs_absent_pairs_adopted_by_08", "count": int((g.cfs_absent & g.step08_recovered).sum()),
         "expected": 0},
        {"check": "cfs_absent_with_later_cfs_not_in_review", "count": int(
            (g.cfs_absent & g.post_hoc_any).sum()) - len(absence_review(gaps[gaps.in_step10])), "expected": 0},
    ]
    if overlay is not None and len(post_hoc_values):
        audit = adopted_post_hoc_audit(post_hoc_values, overlay, g)
        rows.append({"check": "adopted_post_hoc_audit_rows_minus_overlap",
                     "count": len(audit) - int(post_hoc_values.adopted_original_value.sum()), "expected": 0})
    if not sample and overlay is not None:  # a sample grid does not hold every overlay receipt
        outside = len(overlay_pairs(overlay)) - len(overlay_pairs(overlay).merge(grid[KEY], on=KEY))
        rows.append({"check": "overlay_cfs_pairs_outside_grid", "count": outside, "expected": 0})
    if len(post_hoc_values):
        rows += [
            {"check": "post_hoc_values_not_cfs", "count": int(post_hoc_values.fs_div.ne("CFS").sum()), "expected": 0},
            {"check": "post_hoc_duplicate_pairs", "count": int(post_hoc_values.duplicated(KEY).sum()), "expected": 0},
            {"check": "post_hoc_pairs_also_adopted", "count": len(post_hoc_values[post_hoc_values.post_hoc_counted].merge(
                g.loc[g.step08_recovered, KEY], on=KEY)), "expected": 0},
            {"check": "adopted_post_hoc_rows_not_marked", "count": int(
                (post_hoc_values.adopted_original_value == post_hoc_values.post_hoc_counted).sum()), "expected": 0},
        ]
    return pd.DataFrame(rows)


# IO -----------------------------------------------------------------------------------------------------

def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig") if path.suffix == ".csv" else frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def read_optional(path, columns=None):
    return pd.read_parquet(path, columns=columns) if Path(path).is_file() else None


def post_hoc_summary(found, picked):
    """Per residual pair: any later same-period CFS value, its roles and first availability, standard pick."""
    if found.empty:
        return pd.DataFrame(columns=KEY + ["post_hoc_any", "post_hoc_roles", "post_hoc_first_available",
                                           "post_hoc_standard"])
    summary = found.groupby(KEY).agg(
        post_hoc_roles=("period_role", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
        post_hoc_first_available=("source_available_date", "min")).reset_index().assign(post_hoc_any=True)
    standard = picked[KEY].assign(post_hoc_standard=True) if len(picked) else pd.DataFrame(columns=KEY + ["post_hoc_standard"])
    return summary.merge(standard, on=KEY, how="left")


def build(args):
    """Inputs to the classified STEP 11 residual (shared by every stage)."""
    step10 = read_receipts(args.step10 / "filing_receipts_full.parquet")
    repaired = read_receipts(args.snapshot / "repaired_filing_receipts.parquet")
    keep = None
    if args.sample:
        keep = set(step10.rcept_no.sort_values().iloc[:: max(1, len(step10) // args.sample)])
        step10, repaired = step10[step10.rcept_no.isin(keep)], repaired[repaired.rcept_no.isin(keep)]
    codes = pd.read_parquet(args.snapshot / "repaired_filing_receipts.parquet", columns=["rcept_no", "report_code"])
    receipts = repaired.drop(columns=["report_code"], errors="ignore").merge(
        codes.assign(report_code=codes.report_code.astype("string")), on="rcept_no", how="left", validate="one_to_one")
    receipts["in_step10"] = receipts.rcept_no.isin(set(step10.rcept_no))
    base_facts = read_current(args.step10 / "filing_facts_full.parquet")
    after = read_current(args.snapshot / "repaired_filing_facts.parquet")
    if keep is not None:
        base_facts, after = base_facts[base_facts.rcept_no.isin(keep)], after[after.rcept_no.isin(keep)]
    grid = pair_grid(receipts, current_coverage(base_facts), current_coverage(after))
    grid = grid.merge(receipts[["rcept_no", "in_step10"]], on="rcept_no", validate="many_to_one")
    grid = account_status(grid, read_optional(args.overlay))
    ofs = after.loc[after.fs_div.eq("OFS"), ["rcept_no", "metric"]].drop_duplicates()
    ofs_pairs = set(ofs.itertuples(index=False, name=None))
    residual = grid[grid.residual_after_step11]
    residual = residual.assign(report_period_end=pd.to_datetime(residual.report_period_end),
                               available_date=pd.to_datetime(residual.available_date))
    cfs = pd.read_parquet(args.snapshot / "repaired_filing_facts.parquet", filters=[("fs_div", "=", "CFS")],
                          columns=["rcept_no", "corp_code", "metric", "currency", "start", "end", "amount",
                                   "precision_unit", "period_role", "duration", "available_date", "correction_tag"])
    cfs = cfs[cfs.metric.isin(METRICS) & cfs.corp_code.isin(set(residual.corp_code))]
    for column in ("start", "end", "available_date"):
        cfs[column] = pd.to_datetime(cfs[column], errors="coerce")
    found = later_values(residual, cfs)
    picked, held = choose_later(found)
    if len(picked):
        picked["pit_panel_use"] = False
    unresolved = pd.read_parquet(args.snapshot / "unresolved_facts.parquet")
    pairs = pd.read_parquet(args.pairs)
    scope = pd.read_parquet(args.snapshot / "scope_evidence.parquet", columns=["rcept_no", "status"])
    review = read_optional(args.review)
    gaps = classify(grid, unresolved, pairs, scope, ofs_pairs, review, post_hoc_summary(found, picked))
    return grid, gaps, mark_adopted(picked, gaps), held


def known_archive_roots():
    """Every existing archive cache of STEP 10 and 11 (document/ and xbrl/ zip folders)."""
    roots = sorted({p.parent for p in (ROOT / "private").glob("1[01]_*/**/archives/document")}
                   | {p.parent for p in (ROOT / "private").glob("1[01]_*/**/archives/xbrl")})
    return roots + [ARCHIVE_CACHE]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["classify", "recover", "plan", "collect", "verify"])
    parser.add_argument("--step10", type=Path, default=STEP10)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--pairs", type=Path, default=PARSER / "pair_diagnostics.parquet")
    parser.add_argument("--overlay", type=Path, default=PANEL_DIR / "residual_parser_overlay.parquet")
    parser.add_argument("--review", type=Path, default=PANEL_DIR / "residual_parser_review.parquet")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--archive-cache", type=Path, default=ARCHIVE_CACHE)
    parser.add_argument("--known-archives", type=Path, nargs="*", default=known_archive_roots())
    parser.add_argument("--sample", type=int, default=0, help="smoke test on about N STEP 10 receipts")
    parser.add_argument("--execute", action="store_true", help="collect: actually call OpenDART")
    parser.add_argument("--max-requests", type=int, default=0, help="collect: stop after N new requests")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.sample:  # smoke tests never overwrite the full-run outputs
        sample_root = ROOT / "private" / STAGE / "final_missing/sample"
        args.output = sample_root if args.output == OUTPUT else args.output
        args.tables = sample_root / "tables" if args.tables == TABLES else args.tables
    required = [args.step10 / "filing_receipts_full.parquet", args.step10 / "filing_facts_full.parquet",
                args.snapshot / "repaired_filing_facts.parquet", args.snapshot / "unresolved_facts.parquet",
                args.snapshot / "scope_evidence.parquet", args.pairs]
    for path in required + [args.overlay, args.review]:
        print(f"{'ok' if path.is_file() else 'MISSING'} {path}", flush=True)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    if args.dry_run:
        print(f"dry run: stage {args.stage} would write {args.output} and {args.tables}")
        return 0
    if args.stage == "collect":
        return collect(args)
    grid, gaps, post_hoc_values, post_hoc_held = build(args)
    if args.stage == "classify":
        write(gaps, args.output / "final_missing_classification.parquet")
        write(summary_tables(gaps), args.tables / "final_missing_summary.csv")
        review = absence_review(gaps)
        write(review, args.output / "structural_later_cfs_review.parquet")
        write(review.groupby(["absence_evidence", "later_cfs_reason", "ofs_substitute_usable"]).size()
              .rename("pairs").reset_index(), args.tables / "structural_later_cfs_summary.csv")
        print(gaps.groupby(["state", "cause"]).size().to_string(), flush=True)
    elif args.stage == "recover":
        adopted = read_optional(args.overlay)
        adopted = (adopted.loc[adopted.fs_div.eq("CFS")].merge(gaps.loc[gaps.step08_recovered, KEY], on=KEY)
                   if adopted is not None
                   else pd.DataFrame(columns=KEY))
        write(adopted, args.output / "adopted_recoveries.parquet")
        write(post_hoc_values, args.output / "post_hoc_values.parquet")
        audit = adopted_post_hoc_audit(post_hoc_values, read_optional(args.overlay), gaps)
        write(audit, args.output / "adopted_post_hoc_audit.parquet")
        write(audit, args.tables / "adopted_post_hoc_audit.csv")
        print(f"adopted vs post-hoc audit: {audit.audit_status.value_counts().to_dict()}", flush=True)
        write(post_hoc_held, args.output / "post_hoc_held.parquet")
        write(gaps.loc[gaps.ofs_substitute, KEY + ["ticker", "corp_code", "report_period_end", "available_date"]],
              args.output / "ofs_substitutes.parquet")
        print(f"adopted (original receipt)={adopted[KEY].drop_duplicates().shape[0]} "
              f"post-hoc counted={int(post_hoc_values.post_hoc_counted.sum()) if len(post_hoc_values) else 0} "
              f"post-hoc audit only={int(post_hoc_values.adopted_original_value.sum()) if len(post_hoc_values) else 0} "
              f"post-hoc held={len(post_hoc_held)} "
              f"ofs substitutes={int(gaps.ofs_substitute.sum())}", flush=True)
    elif args.stage == "plan":
        plan = collection_plan(gaps, args.known_archives)
        write(plan, args.output / "collection_targets.parquet")
        need = plan[~plan.already_cached] if len(plan) else plan
        estimate = pd.DataFrame([{"endpoint": e, "receipts": int(n)} for e, n in need.groupby("endpoint").size().items()]
                                if len(need) else [], columns=["endpoint", "receipts"])
        write(estimate, args.tables / "collection_request_estimate.csv")
        print(f"collection receipts={plan.rcept_no.nunique() if len(plan) else 0} new requests={len(need)}", flush=True)
    elif args.stage == "verify":
        table = final_table(grid, gaps, post_hoc_values)
        check = checks(grid, gaps, post_hoc_values, sample=bool(args.sample), overlay=read_optional(args.overlay))
        write(table, args.tables / "final_missing_result.csv")
        write(check, args.tables / "final_missing_checks.csv")
        print(table.to_string(index=False), flush=True)
        print(check.to_string(index=False), flush=True)
        if (check["count"] != check["expected"]).any():
            return 1
    return 0


def collect(args):
    """Resumable download of missing original archives; plan only unless --execute."""
    plan_path = args.output / "collection_targets.parquet"
    if not plan_path.is_file():
        raise SystemExit("run the plan stage first")
    plan = pd.read_parquet(plan_path)
    todo = plan[~plan.already_cached]
    print(f"targets={len(todo)} (receipt x endpoint)", flush=True)
    if not args.execute:
        print("plan only: add --execute (and optionally --max-requests N) to call OpenDART", flush=True)
        return 0
    from src.quality.dart_protocol import StopFetch
    from src.quality.filing_archive import FilingArchives  # existing cached client; key from the root .env
    client = FilingArchives(args.archive_cache)
    client.max_calls = args.max_requests or None  # counts real API calls only; cache hits are free
    previous = read_optional(args.output / "collection_log.parquet")
    finished = set() if previous is None else set(
        previous.loc[previous.status.ne("stopped"), ["rcept_no", "endpoint"]].itertuples(index=False, name=None))
    log, stop = [], ""
    try:
        for row in todo.itertuples(index=False):
            if (row.rcept_no, row.endpoint) in finished:
                continue
            code = str(row.report_code) if row.endpoint == "fnlttXbrl.xml" else None
            if code is not None and code not in {"11011", "11012", "11013", "11014"}:
                log.append({"rcept_no": row.rcept_no, "endpoint": row.endpoint, "status": "invalid_report_code", "path": ""})
                continue
            archive, status = client.get(row.rcept_no, code)
            log.append({"rcept_no": row.rcept_no, "endpoint": row.endpoint, "status": status, "path": str(archive or "")})
    except StopFetch as error:
        stop = str(error)
    finally:
        frame = pd.DataFrame(log, columns=["rcept_no", "endpoint", "status", "path"])
        frame = pd.concat([previous, frame]) if previous is not None else frame
        write(frame.drop_duplicates(["rcept_no", "endpoint"], keep="last"), args.output / "collection_log.parquet")
    print(f"api calls={client.calls} logged={len(log)} stop={stop or 'none'}; rerun to continue", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
