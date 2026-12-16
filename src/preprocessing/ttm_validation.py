"""STEP 04. Audit quarterly values and TTM without producing research inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.company_classification_validation import company_classification_validation
from src.preprocessing.financial_preprocessing import (
    KEY,
    ROOT,
    missing_consecutive_rows,
    ordinal,
    prepare_quarterly,
    split_label,
    ttm_features,
)
from src.preprocessing.negative_sales_validation import negative_sales_validation
from src.preprocessing.non_december_validation import non_december_validation
from src.quality.data_quality import _metric

STAGE = "04_ttm_validation"
STEP03_SNAPSHOT = ROOT / "data/processed/03_financial_preprocessing/quarterly_validity.parquet"
TABLE_NAMES = (
    "quarterly_value_validation", "ttm_coverage", "ttm_consistency", "ttm_mismatch_cases",
    "ttm_usage_rules", "non_december_validation", "negative_sales_validation",
    "company_classification_validation",
)
METRICS = ("operating_income", "ebitda")
REPORT_QUARTER = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
MONTH_DAY = {1: "03.31", 2: "06.30", 3: "09.30", 4: "12.31"}
AMOUNT_COLUMNS = ["thstrm_amount", "thstrm_add_amount", "frmtrm_amount"]
MONEY_UNIT = "KRW thousand"
NEAR_ZERO_K = 1000.0
TOLERANCES = {
    "exact": (0, 0, "provided"),
    "rounding_bound_diagnostic": (2.5, 0, "provided"),
    "step01_E08_E09": (1, 0.001, "direct"),
    "step03_baseline": (1000, 0.001, "provided"),
    "step01_E08_E09_loose": (10, 0.01, "direct"),
    "sensitivity_1pct": (1000, 0.01, "provided"),
}
WINDOW_REASONS = ["insufficient_key_history", "internal_quarter_key_gap", "missing_quarter_amount"]
QUARTER_REASONS = (
    "source_value_missing", "ebitda_equivalent_unavailable", "non_december_period_unverified",
    "dart_account_or_report_absent", "dart_currency_not_krw", "dart_period_not_aligned",
    "dart_identity_or_account_ambiguous", "dart_amount_unavailable",
)


def matches(value, reference, anchor, absolute=1000, relative=0.001):
    """Absolute floor and relative tolerance, both in the stated money unit."""
    difference = (value - reference).abs()
    return difference.le(np.maximum(absolute, relative * anchor.abs())).fillna(False)


def compare_dart(value, reference):
    return matches(value, reference, value)


def independent_windows(frame, metric):
    """On unique sorted labels, four rows span three quarters iff all are adjacent."""
    grouped = frame.groupby("ticker", sort=False)
    position = pd.Series(ordinal(frame), index=frame.index)
    previous = position.groupby(frame["ticker"], sort=False).shift(3)
    adjacent = position.sub(previous).eq(3)
    values = frame[metric]
    summed = grouped[metric].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
    summed = summed.reindex(frame.index).where(adjacent)
    return previous.notna(), adjacent, summed


def window_evidence(frame):
    legacy = ttm_features(frame)
    grouped = frame.groupby("ticker", sort=False)
    fye = frame["closing_month"]
    changes = grouped["closing_month"].transform("nunique").gt(1)
    month_known = fye.between(1, 12).fillna(False)
    december = fye.eq(12).fillna(False)
    december_stable = december.copy()
    for lag in (1, 2, 3):
        december_stable &= grouped["closing_month"].shift(lag).eq(12).fillna(False)
    evidence = frame[KEY + ["closing_month"]].assign(
        split=split_label(frame),
        closing_scope=np.select([december, month_known], ["december", "non_december"], "unknown"),
        closing_month_multiple_labels=changes,
        internal_key_gap=missing_consecutive_rows(frame),
        december_window_labels=december_stable,
    )
    for metric in METRICS:
        provided = frame[f"{metric}_ttm"]
        quarter = frame[metric]
        if np.isinf(quarter).any() or np.isinf(provided).any():
            raise ValueError(f"Infinite source amounts in {metric}; audit source before using STEP 03.")
        enough, adjacent, independent = independent_windows(frame, metric)
        direct = legacy[f"{metric}_ttm_sum4"]
        np.testing.assert_allclose(independent, direct, rtol=1e-12, atol=1e-6, equal_nan=True)
        evidence[f"{metric}_quarter"] = quarter
        evidence[f"{metric}_provided"] = provided
        evidence[f"{metric}_direct"] = direct
        evidence[f"{metric}_window_reason"] = np.select(
            [evidence["internal_key_gap"], ~enough, ~adjacent, direct.isna()],
            ["internal_quarter_key_gap", "insufficient_key_history", "internal_quarter_key_gap",
             "missing_quarter_amount"],
            "complete",
        )
        check = legacy[f"{metric}_ttm_check"].eq("match")
        np.testing.assert_array_equal(check, matches(provided, direct, provided))
    return evidence, legacy


def dart_reports(dart_dir):
    """Read the existing cache, preserving receipt number, financial scope and currency."""
    source = pd.read_parquet(dart_dir / "fin_multi.parquet")
    filings = pd.read_parquet(dart_dir / "filings.parquet")
    filings = filings[["rcept_no", "stock_code", "corp_code", "rcept_dt", "is_correction"]]
    filings = filings.drop_duplicates()
    # Some securities can share a filing. Require unambiguous identity for the exact key.
    filing_keys = ["rcept_no", "stock_code", "corp_code"]
    filings = filings.drop_duplicates(filing_keys, keep=False).set_index(filing_keys)
    op = np.array([
        _metric(name, statement)[0] == "op"
        for name, statement in zip(source["account_nm"], source["sj_div"])
    ], dtype=bool)
    reports = source.loc[op & source["fs_div"].isin(["CFS", "OFS"])].copy()
    reports["fiscal_quarter"] = reports["reprt_code"].map(REPORT_QUARTER)
    if reports["fiscal_quarter"].isna().any():
        raise ValueError("Unknown OpenDART report code")
    reports = reports.rename(columns={"stock_code": "ticker", "bsns_year": "fiscal_year"})
    reports = reports[KEY + ["fs_div", "corp_code", "currency", "rcept_no", "thstrm_dt"]
                      + AMOUNT_COLUMNS].drop_duplicates()
    report_keys = KEY + ["fs_div"]
    ambiguous = reports.duplicated(report_keys, keep=False)
    reports["_ambiguous"] = ambiguous
    reports = reports.sort_values("rcept_no", kind="stable").drop_duplicates(report_keys)
    year = reports["fiscal_year"].astype(str)
    start = year + ".01.01"
    end = year + "." + reports["fiscal_quarter"].map(MONTH_DAY)
    dates = reports["thstrm_dt"].str.findall(r"\d{4}\.\d{2}\.\d{2}")
    reports["status"] = np.select(
        [reports["_ambiguous"], ~reports["currency"].eq("KRW"), ~(
            dates.str.len().eq(2) & dates.str[0].eq(start) & dates.str[1].eq(end)
        )],
        ["dart_identity_or_account_ambiguous", "dart_currency_not_krw", "dart_period_not_aligned"],
        "ok",
    )
    for amount in AMOUNT_COLUMNS:
        reports[amount] = reports[amount].where(
            reports["status"].eq("ok") & np.isfinite(reports[amount])
        ).div(1000)
    reports["status"] = reports["status"].mask(
        reports["status"].eq("ok") & reports[AMOUNT_COLUMNS[:2]].isna().all(axis=1),
        "dart_amount_unavailable",
    )
    report_filing_keys = pd.MultiIndex.from_frame(
        reports[["rcept_no", "ticker", "corp_code"]].rename(columns={"ticker": "stock_code"})
    )
    for col in ("rcept_dt", "is_correction"):
        reports[col] = filings[col].reindex(report_filing_keys).to_numpy()
    return reports.set_index(report_keys)


def report_at(frame, reports, scope, quarter, year_offset=0):
    key = pd.MultiIndex.from_arrays(
        [frame["ticker"], frame["fiscal_year"] + year_offset, quarter, np.repeat(scope, len(frame))]
    )
    return reports.reindex(key).set_axis(frame.index)


def same_corporation(first, second):
    return first["corp_code"].notna() & first["corp_code"].eq(second["corp_code"])


def dart_references(frame, reports):
    """Build CFS and OFS references independently. This is an audit comparison only."""
    quarterly = frame["fiscal_quarter"]
    annual = quarterly.eq(4)
    december = frame["closing_scope"].eq("december")
    refs = pd.DataFrame(index=frame.index)
    for scope in ("CFS", "OFS"):
        current = report_at(frame, reports, scope, quarterly)
        q3 = report_at(frame, reports, scope, np.repeat(3, len(frame)))
        identity = same_corporation(current, q3)
        current_amount = current["thstrm_amount"]
        current_ytd = current["thstrm_add_amount"].where(quarterly.isin([2, 3]), current_amount)
        current_net = current_amount.where(
            ~annual, (current_amount - q3["thstrm_add_amount"]).where(identity)
        )
        status = current["status"].fillna("dart_account_or_report_absent")
        needs_q3 = annual & status.eq("ok") & current_amount.notna() & current_net.isna()
        q3_status = q3["status"].fillna("dart_account_or_report_absent")
        q3_status = q3_status.mask(q3_status.eq("ok") & ~identity, "dart_identity_or_account_ambiguous")
        q3_status = q3_status.mask(q3_status.eq("ok"), "dart_amount_unavailable")
        refs[f"{scope}_standalone_reason"] = status.mask(needs_q3, q3_status).mask(
            status.eq("ok") & current_amount.isna(), "dart_amount_unavailable"
        )
        refs[f"{scope}_cumulative_reason"] = status.mask(
            status.eq("ok") & current_ytd.isna(), "dart_amount_unavailable"
        )
        refs[f"{scope}_standalone_k"] = current_net.where(december)
        refs[f"{scope}_cumulative_k"] = current_ytd.where(december)

        prev_same = report_at(frame, reports, scope, quarterly, -1)
        prev_annual = report_at(frame, reports, scope, np.repeat(4, len(frame)), -1)
        same_identity = same_corporation(current, prev_same) & same_corporation(current, prev_annual)
        prev_ytd = prev_same["thstrm_add_amount"].where(quarterly.ne(1), prev_same["thstrm_amount"])
        direct_ttm = prev_annual["thstrm_amount"] - prev_ytd + current_ytd
        refs[f"{scope}_ttm_k"] = direct_ttm.where(same_identity).where(~annual, current_amount).where(december)
        refs[f"{scope}_receipt"] = current["rcept_no"].where(december)
        refs[f"{scope}_q3_receipt"] = q3["rcept_no"].where(december & annual)
        refs[f"{scope}_prior_year_receipt"] = prev_annual["rcept_no"].where(december & ~annual)
        refs[f"{scope}_prior_ytd_receipt"] = prev_same["rcept_no"].where(december & ~annual)
        refs[f"{scope}_current_receipt_corrected"] = current["is_correction"].where(december)
        refs[f"{scope}_current_receipt_date"] = current["rcept_dt"].where(december)

    later = report_at(frame, reports, "CFS", np.repeat(4, len(frame)), 1)
    current = report_at(frame, reports, "CFS", quarterly)
    prior_comparative = later["frmtrm_amount"].where(
        december & annual & same_corporation(later, current)
        & later["rcept_dt"].gt(current["rcept_dt"])
    )
    refs["later_cfs_prior_annual_comparative_k"] = prior_comparative
    refs["later_cfs_receipt"] = later["rcept_no"].where(prior_comparative.notna())
    has_cfs = refs["CFS_standalone_k"].notna() | refs["CFS_cumulative_k"].notna()
    has_ofs = refs["OFS_standalone_k"].notna() | refs["OFS_cumulative_k"].notna()
    refs["dart_scope_evidence"] = np.select(
        [has_cfs & has_ofs, has_cfs, has_ofs],
        ["CFS_and_OFS_cached", "CFS_cached", "OFS_cached"],
        "no_comparable_dart_scope",
    )
    return refs


def quarterly_validation(evidence, refs):
    """Compare hypotheses on common denominators and retain a reason for every excluded row."""
    results = []
    for metric in METRICS:
        source = evidence[f"{metric}_quarter"]
        for scope in ("CFS", "OFS"):
            standalone = refs[f"{scope}_standalone_k"]
            cumulative = refs[f"{scope}_cumulative_k"]
            hypotheses = {
                "standalone": (standalone, standalone.notna()),
                "cumulative": (cumulative, cumulative.notna()),
                "paired_standalone": (standalone, standalone.notna() & cumulative.notna()),
                "paired_cumulative": (cumulative, standalone.notna() & cumulative.notna()),
            }
            for variant, (reference, present) in hypotheses.items():
                reason = refs[f"{scope}_{variant.removeprefix('paired_')}_reason"].copy()
                if variant.startswith("paired_"):
                    other = "cumulative" if variant.endswith("standalone") else "standalone"
                    reason = reason.mask(reason.eq("ok") & ~present, refs[f"{scope}_{other}_reason"])
                reason = reason.mask(~present & reason.eq("ok"), "dart_amount_unavailable")
                reason = reason.mask(evidence["closing_scope"].ne("december"), "non_december_period_unverified")
                if metric == "ebitda":
                    reason[:] = "ebitda_equivalent_unavailable"
                reason = reason.mask(source.isna(), "source_value_missing")
                available = reason.eq("ok") & present
                row_data = evidence[["split", "fiscal_quarter"]].assign(
                    usable=available, match=available & compare_dart(source, reference),
                    both_match=available & compare_dart(source, standalone) & compare_dart(source, cumulative),
                    cumulative_only=available & ~compare_dart(source, standalone) & compare_dart(source, cumulative),
                    reason=reason, source_observed=source.notna(),
                )
                for split in ("all", "development", "holdout"):
                    by_split = row_data if split == "all" else row_data.loc[row_data["split"].eq(split)]
                    for quarter, group in by_split.groupby("fiscal_quarter", sort=True):
                        n = int(group["usable"].sum())
                        hit = int(group["match"].sum())
                        exclusions = group.loc[~group["usable"], "reason"].value_counts()
                        assert exclusions.reindex(QUARTER_REASONS, fill_value=0).sum() == len(group) - n
                        results.append({
                            "metric": metric, "split": split, "fiscal_quarter": quarter,
                            "dart_scope": scope, "hypothesis": variant,
                            "unit": MONEY_UNIT, "n_total": len(group),
                            "n_source_observed": int(group["source_observed"].sum()),
                            "n_verifiable": n, "match_denominator": n, "n_match": hit,
                            "match_rate": hit / n if n else np.nan,
                            "n_both_hypotheses_match": int(group["both_match"].sum()) if variant.startswith("paired_") else np.nan,
                            "n_cumulative_only_match": int(group["cumulative_only"].sum()) if variant.startswith("paired_") else np.nan,
                            **{f"n_unverifiable_{r}": int(exclusions.get(r, 0)) for r in QUARTER_REASONS},
                        })
    return pd.DataFrame(results)


def grouped_audit(frame, dimensions, flags, amounts=()):
    """Aggregate boolean counts and numeric diagnostics from a single comparison population."""
    tables = []
    for dimension in dimensions:
        groups = frame.groupby(dimension, dropna=False, sort=True, observed=True)
        totals = groups.size().rename("n_total").to_frame()
        counts = groups[list(flags)].sum().astype(int)
        stats = [totals, counts]
        if amounts:
            medians = groups[list(amounts)].median().add_suffix("_median")
            stats.append(medians)
        table = pd.concat(stats, axis=1)
        table.index.name = "group"
        tables.append(table.reset_index().assign(dimension=dimension))
    return pd.concat(tables, ignore_index=True)


def sign_label(value):
    return np.select(
        [value.lt(0), value.gt(0), value.eq(0)], ["negative", "positive", "zero"], "unobserved"
    )


def ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0)))


def coverage_table(evidence):
    rows = []
    for metric in METRICS:
        p = evidence[f"{metric}_provided"]
        d = evidence[f"{metric}_direct"]
        reason = evidence[f"{metric}_window_reason"]
        row_data = evidence.assign(
            all_rows="all", n_quarter_observed=evidence[f"{metric}_quarter"].notna(),
            n_provided=p.notna(), n_direct=d.notna(), n_both=p.notna() & d.notna(),
            n_provided_only=p.notna() & d.isna(), n_direct_only=p.isna() & d.notna(),
            n_neither=p.isna() & d.isna(), n_december_candidate=d.notna() & evidence["december_window_labels"],
            n_complete_non_december_or_unstable=d.notna() & ~evidence["december_window_labels"],
            n_internal_key_gap=evidence["internal_key_gap"],
            n_rows_with_multiple_closing_labels=evidence["closing_month_multiple_labels"],
            **{f"n_{r}": reason.eq(r) for r in WINDOW_REASONS},
        )
        dims = ["all_rows", "split", "fiscal_year", "fiscal_quarter", "closing_scope", "closing_month"]
        flags = [c for c in row_data if c.startswith("n_")]
        table = grouped_audit(row_data, dims, flags)
        table["n_verifiable"] = table["n_both"]
        table["match_denominator"] = table["n_both"]
        table["n_unverifiable"] = table["n_provided_only"] + table["n_direct_only"] + table["n_neither"]
        assert table[["n_direct", *(f"n_{r}" for r in WINDOW_REASONS)]].sum(axis=1).eq(table["n_total"]).all()
        for column in ("provided", "direct", "december_candidate"):
            table[f"{column}_coverage"] = ratio(table[f"n_{column}"], table["n_total"])
        for split in ("all", "development", "holdout"):
            mask = table["dimension"].eq("all_rows" if split == "all" else "split") & table["group"].eq(split)
            subset = row_data if split == "all" else row_data.loc[row_data["split"].eq(split)]
            table.loc[mask, "n_tickers"] = subset["ticker"].nunique()
            table.loc[mask, "n_provided_tickers"] = subset.loc[subset["n_provided"], "ticker"].nunique()
            table.loc[mask, "n_direct_tickers"] = subset.loc[subset["n_direct"], "ticker"].nunique()
            for column in ("provided", "direct", "december_candidate"):
                years = subset.loc[subset[f"n_{column}"], "fiscal_year"]
                table.loc[mask, f"{column}_first_year"] = years.min()
                table.loc[mask, f"{column}_last_year"] = years.max()
        rows.append(table.assign(metric=metric, unit=MONEY_UNIT))
    return pd.concat(rows, ignore_index=True)


def comparison_rows(evidence, metric):
    provided = evidence[f"{metric}_provided"]
    direct = evidence[f"{metric}_direct"]
    comparable = provided.notna() & direct.notna()
    gap = (provided - direct).abs()
    return evidence[KEY + ["split", "closing_scope", "closing_month"]].assign(
        provided_k=provided, direct_k=direct,
        all_rows="all",
        year_quarter=evidence["fiscal_year"].astype(str) + "Q" + evidence["fiscal_quarter"].astype(str),
        provided_sign=sign_label(provided), direct_sign=sign_label(direct),
        n_verifiable=comparable,
        n_provided_only=provided.notna() & direct.isna(),
        n_direct_only=provided.isna() & direct.notna(),
        n_neither=provided.isna() & direct.isna(),
        n_sign_disagreement=comparable & np.sign(provided).ne(np.sign(direct)),
        n_opposite_sign=comparable & provided.mul(direct).lt(0),
        n_provided_zero=comparable & provided.eq(0),
        n_direct_zero=comparable & direct.eq(0),
        n_provided_near_zero=comparable & provided.abs().le(NEAR_ZERO_K),
        absolute_gap_k=gap,
    )


def consistency_table(evidence, refs):
    results = []
    for metric in METRICS:
        comparison = comparison_rows(evidence, metric)
        comparison["dart_scope_evidence"] = refs["dart_scope_evidence"] if metric == "operating_income" else "ebitda_equivalent_unavailable"
        provided = comparison["provided_k"]
        direct = comparison["direct_k"]
        for label, (absolute, relative, basis) in TOLERANCES.items():
            anchor = comparison[f"{basis}_k"]
            verifiable = comparison["n_verifiable"]
            matched = verifiable & matches(provided, direct, anchor, absolute, relative)
            mismatch = verifiable & ~matched
            gap = comparison["absolute_gap_k"]
            far_from_zero = provided.abs().gt(NEAR_ZERO_K)
            relative_gap = gap.div(provided.abs().where(far_from_zero))
            gap_legacy = gap.div(provided.abs().where(provided.ne(0)))
            row_data = comparison.assign(
                n_match=matched, n_mismatch=mismatch, n_relative=verifiable & far_from_zero,
                n_mismatch_relative=mismatch & far_from_zero,
                n_mismatch_relative_nonzero=mismatch & provided.ne(0),
                n_mismatch_provided_near_zero=mismatch & provided.abs().le(NEAR_ZERO_K),
                mismatch_absolute_gap_k=gap.where(mismatch),
                relative_gap=relative_gap, mismatch_relative_gap=relative_gap.where(mismatch),
                mismatch_relative_gap_nonzero=gap_legacy.where(mismatch),
            )
            dims = ["all_rows", "split"]
            if label == "step03_baseline":
                dims.extend(["fiscal_year", "fiscal_quarter", "year_quarter", "ticker", "closing_scope",
                             "closing_month", "provided_sign", "direct_sign", "dart_scope_evidence"])
            counts = [c for c in row_data if c.startswith("n_")]
            amounts = [
                "absolute_gap_k", "mismatch_absolute_gap_k", "relative_gap",
                "mismatch_relative_gap", "mismatch_relative_gap_nonzero",
            ]
            table = grouped_audit(row_data, dims, counts, amounts)
            table["match_denominator"] = table["n_verifiable"]
            table["match_rate"] = ratio(table["n_match"], table["match_denominator"])
            table["sign_disagreement_rate"] = ratio(table["n_sign_disagreement"], table["n_verifiable"])
            table["n_unverifiable"] = table["n_provided_only"] + table["n_direct_only"] + table["n_neither"]
            total_mismatch = int(mismatch.sum())
            table["share_of_metric_mismatches"] = table["n_mismatch"] / total_mismatch if total_mismatch else np.nan
            if label == "step03_baseline":
                ticker_counts = table.loc[table["dimension"].eq("ticker"), "n_mismatch"].sort_values(ascending=False)
                overall = table["dimension"].eq("all_rows")
                for count in (1, 10, 50):
                    top = int(ticker_counts.head(count).sum())
                    table.loc[overall, f"top_{count}_ticker_mismatches"] = top
                    table.loc[overall, f"top_{count}_ticker_mismatch_share"] = top / total_mismatch if total_mismatch else np.nan
            results.append(table.assign(
                metric=metric, tolerance=label, absolute_tolerance_k=absolute,
                relative_tolerance=relative, tolerance_anchor=basis, unit=MONEY_UNIT,
            ))
    return pd.concat(results, ignore_index=True)


def case_patterns(evidence, refs, metric):
    rows = comparison_rows(evidence, metric)
    p, d = rows["provided_k"], rows["direct_k"]
    q = evidence[f"{metric}_quarter"]
    baseline_mismatch = rows["n_verifiable"] & ~matches(p, d, p)
    previous = d.groupby(evidence["ticker"], sort=False).shift()
    adjacent = pd.Series(ordinal(evidence), index=evidence.index).groupby(evidence["ticker"]).diff().eq(1)
    scope = evidence["closing_scope"]
    strong_signal = p.abs().gt(NEAR_ZERO_K) & d.abs().gt(NEAR_ZERO_K)
    both = rows["n_verifiable"]
    patterns = [
        ("unit_scale_test", strong_signal, matches(p, d * 1000, p) | matches(p, d / 1000, p),
         "numeric_pattern_only", "exact_unit_lineage_and_export_precision_missing"),
        ("prior_quarter_ttm_test", adjacent & previous.notna(), matches(p, previous, p),
         "numeric_pattern_only", "provider_period_labels_and_snapshot_unverified"),
        ("integer_rounding_test", both, rows["absolute_gap_k"].le(2.5),
         "numeric_pattern_only", "hypothetical_integer_thousand_rounding_bound_for_five_values"),
        ("non_december_period", both, scope.ne("december"),
         "unresolved", "fiscal_period_history_or_labels_unavailable"),
        ("near_zero_or_sign", both, rows["n_provided_near_zero"] | rows["n_opposite_sign"],
         "numeric_pattern_only", "near_zero_or_sign_describes_the_gap_not_its_cause"),
    ]
    annual = evidence["fiscal_quarter"].eq(4)
    cfs, ofs = refs["CFS_ttm_k"], refs["OFS_ttm_k"]
    q_net, q_ytd = refs["CFS_standalone_k"], refs["CFS_cumulative_k"]
    if metric == "operating_income":
        d_cfs, p_cfs = matches(d, cfs, cfs), matches(p, cfs, cfs)
        d_ofs, p_ofs = matches(d, ofs, ofs), matches(p, ofs, ofs)
        split_basis = cfs.notna() & ofs.notna() & (
            (d_cfs & ~d_ofs & p_ofs & ~p_cfs) | (p_cfs & ~p_ofs & d_ofs & ~d_cfs)
        )
        later = refs["later_cfs_prior_annual_comparative_k"]
        d_later, p_later = matches(d, later, later), matches(p, later, later)
        different_vintages = cfs.notna() & later.notna() & (
            (d_cfs & ~d_later & p_later & ~p_cfs) | (p_cfs & ~p_later & d_later & ~d_cfs)
        )
        replaced = d - q + q_net
        cumulative_only = q_net.notna() & q_ytd.notna() & compare_dart(q, q_ytd) & ~compare_dart(q, q_net)
        patterns = [
            ("quarter_cumulative_only", q_net.notna() & q_ytd.notna(), cumulative_only, "source_quarter_basis_evidence",
             "source_matches_only_dart_cumulative_ttm_discrepancy_still_unattributed"),
            ("cfs_ofs_crossover", cfs.notna() & ofs.notna(), split_basis, "dart_scope_pattern",
             "provider_ttm_statement_scope_unverified"),
            ("annual_comparative_crossover", cfs.notna() & later.notna(), different_vintages, "dart_amount_revision_pattern",
             "supplier_snapshot_and_first_vs_corrected_amounts_not_traced"),
            ("direct_only_matches_dart_ttm", cfs.notna(), d_cfs & ~p_cfs, "dart_reference_match",
             "direct_sum_supported_for_cached_statement_provider_cause_unverified"),
            ("provided_only_matches_dart_ttm", cfs.notna(), p_cfs & ~d_cfs, "dart_reference_match",
             "provided_supported_for_cached_statement_provider_cause_unverified"),
            ("both_differ_from_dart_ttm", cfs.notna(), ~d_cfs & ~p_cfs, "dart_reference_mismatch",
             "scope_aligned_dart_amount_disagrees_supplier_cause_unverified"),
            *patterns,
        ]
        rows["direct_if_current_quarter_dart_net_k"] = replaced.where(q_net.notna())
        rows["matches_provided_after_q4_net_substitution"] = annual & cumulative_only & matches(p, replaced, p)
    else:
        patterns.insert(0, ("ebitda_definition_unverified", both, both,
                            "unresolved", "no_definition_equivalent_dart_ebitda_amount"))
    patterns.append(("no_independent_ttm_reference", both, cfs.isna() if metric == "operating_income" else both, "unresolved",
                     "missing_provider_lineage_or_comparable_full_window"))
    return rows, baseline_mismatch, patterns


def mismatch_cases(evidence, refs):
    """Select an auditable small set, keeping absence of evidence visible."""
    results = []
    for metric in METRICS:
        rows, mismatch, patterns = case_patterns(evidence, refs, metric)
        rows["quarter_value_k"] = evidence[f"{metric}_quarter"]
        rows["closing_scope"] = evidence["closing_scope"]
        refs_for_metric = refs if metric == "operating_income" else refs.iloc[:, :0]
        rows = pd.concat([rows, refs_for_metric], axis=1)
        rows["n_dart_ttm_references"] = refs[["CFS_ttm_k", "OFS_ttm_k"]].notna().sum(axis=1) if metric == "operating_income" else 0
        rows["n_dart_quarter_references"] = refs[["CFS_standalone_k", "OFS_standalone_k"]].notna().sum(axis=1) if metric == "operating_income" else 0
        rows["n_dart_reference_verifiable"] = rows[["n_dart_ttm_references", "n_dart_quarter_references"]].gt(0).any(axis=1).astype(int)
        rows["relative_gap"] = rows["absolute_gap_k"].div(rows["provided_k"].abs().where(rows["provided_k"].abs().gt(NEAR_ZERO_K)))
        for label, evaluable, condition, status, reason in patterns:
            pattern_denominator = int((mismatch & evaluable).sum())
            selected = rows.loc[mismatch & evaluable & condition]
            ranked = selected.sort_values(
                ["absolute_gap_k", *KEY], ascending=[False, True, True, True], kind="stable"
            )
            case = ranked.groupby("split", sort=True).head(1).copy()
            if case.empty:
                # A tested pattern with no hits is different from a missing validation reference.
                case = pd.DataFrame({"split": ["all"], "n_dart_reference_verifiable": [0]})
            case["case_type"] = label
            case["evidence_status"] = status if len(selected) else "no_observed_case"
            case["ttm_root_cause_status"] = "unconfirmed"
            case["interpretation_or_missing_evidence"] = reason
            case["dart_unverifiable_reason"] = np.where(
                case["n_dart_reference_verifiable"].eq(0),
                "ebitda_equivalent_unavailable" if metric == "ebitda" else "no_same_scope_period_currency_reference",
                "",
            )
            if case["evidence_status"].eq("no_observed_case").all():
                case["dart_unverifiable_reason"] = "no_selected_case"
            case["n_total"] = len(rows)
            case["n_mismatch"] = int(mismatch.sum())
            case["n_verifiable"] = int(rows["n_verifiable"].sum())
            case["match_denominator"] = case["n_verifiable"]
            case["population_match_rate"] = 1 - mismatch.sum() / case["n_verifiable"] if case["n_verifiable"].iloc[0] else np.nan
            case["n_pattern_verifiable"] = pattern_denominator
            case["n_pattern_unverifiable"] = int(mismatch.sum()) - pattern_denominator
            case["n_pattern_matches"] = len(selected)
            case["n_pattern_development"] = int(selected["split"].eq("development").sum())
            case["n_pattern_holdout"] = int(selected["split"].eq("holdout").sum())
            results.append(case.assign(metric=metric, unit=MONEY_UNIT))
    result = pd.concat(results, ignore_index=True)
    front = ["metric", "case_type", "split", *KEY, "evidence_status", "ttm_root_cause_status",
             "interpretation_or_missing_evidence", "dart_unverifiable_reason", "n_total",
             "n_verifiable", "match_denominator", "population_match_rate", "n_mismatch", "n_pattern_matches",
             "n_pattern_development", "n_pattern_holdout", "n_pattern_verifiable",
             "n_pattern_unverifiable", "n_dart_reference_verifiable"]
    for field in ("fiscal_year", "fiscal_quarter", "closing_month"):
        result[field] = result[field].astype("Int64")
    for field in (c for c in result if c == "ticker" or c.endswith("_receipt")):
        result[field] = result[field].astype("string")
    return result[front + [c for c in result if c not in front]]


def independent_ttm_comparisons(evidence, refs):
    """Published-DART amount checks, including a common-denominator source comparison."""
    results = []
    for metric in METRICS:
        p = evidence[f"{metric}_provided"]
        d = evidence[f"{metric}_direct"]
        for scope in ("CFS", "OFS"):
            ref = refs[f"{scope}_ttm_k"] if metric == "operating_income" else pd.Series(np.nan, index=evidence.index)
            for spec, source, additional in (
                ("direct", d, pd.Series(True, index=evidence.index)),
                ("provided", p, pd.Series(True, index=evidence.index)),
                ("direct_paired", d, p.notna()),
                ("provided_paired", p, d.notna()),
            ):
                source_observed = source.notna() & additional
                n_check = source_observed & ref.notna()
                n_match = n_check & matches(source, ref, ref)
                frame = evidence[["split", "fiscal_quarter"]].assign(
                    all_rows="all", n_verifiable=n_check, n_match=n_match, n_mismatch=n_check & ~n_match,
                    n_source_values_missing=~source_observed,
                    n_dart_reference_unavailable=source_observed & ref.isna(),
                    absolute_gap_k=(source - ref).abs().where(n_check),
                )
                counts = [c for c in frame if c.startswith("n_")]
                summary = grouped_audit(frame, ["all_rows", "split", "fiscal_quarter"], counts, ["absolute_gap_k"])
                summary["match_denominator"] = summary["n_verifiable"]
                summary["match_rate"] = ratio(summary["n_match"], summary["match_denominator"])
                summary["n_unverifiable"] = summary["n_source_values_missing"] + summary["n_dart_reference_unavailable"]
                results.append(summary.assign(
                    metric=metric, tolerance="dart_ttm_reference", absolute_tolerance_k=1000,
                    relative_tolerance=0.001, tolerance_anchor="dart", unit=MONEY_UNIT,
                    dart_scope=scope, compared_source=spec,
                    dart_unverifiable_reason=(
                        "ebitda_equivalent_unavailable" if metric == "ebitda"
                        else "cached_scope_currency_period_or_amount_unavailable"
                    ),
                ))
    return pd.concat(results, ignore_index=True)


def usage_rules(evidence):
    """Rules are fixed by metric and structural eligibility, independent of holdout agreement."""
    policies = [
        ("A", "provided_only", "not_selected",
         "Use the provided TTM on December-labeled rows",
         "Sparse development coverage and export options or input vintage untraced"),
        ("B", "direct_sum_only", "not_selected_as_sole_source",
         "Use four finite adjacent fiscal-quarter amounts with four December labels",
         "Direct lineage is transparent but historical scope/calendar and availability remain unverified"),
        ("C", "direct_candidate_and_provided_audit", "recommended_for_research_preparation",
         "Use B as the candidate and retain A separately for audit; never fill across sources",
         "Same candidate formula across periods; EBITDA remains technical pending definition"),
        ("D", "defer_ttm", "required_for_prediction_currently",
         "Defer both TTM sources as prediction inputs pending point-in-time validation",
         "No TTM feature available for prediction yet"),
    ]
    rows = []
    for metric in METRICS:
        for split in ("development", "holdout"):
            data = evidence.loc[evidence["split"].eq(split)]
            provided = data[f"{metric}_provided"]
            direct = data[f"{metric}_direct"]
            a = provided.notna() & data["closing_scope"].eq("december")
            b = direct.notna() & data["december_window_labels"]
            n_compare = int((provided.notna() & direct.notna()).sum())
            n_match = int(matches(provided, direct, provided).sum())
            candidates = {"A": int(a.sum()), "B": int(b.sum()), "C": int(b.sum()), "D": 0}
            for alt, name, decision, rule, limitation in policies:
                rows.append({
                    "metric": metric, "split": split, "alternative": alt, "policy": name,
                    "decision": decision, "fixed_rule": rule, "limitation": limitation,
                    "n_total": len(data), "n_verifiable": n_compare, "match_denominator": n_compare,
                    "match_rate": n_match / n_compare if n_compare else np.nan,
                    "n_provided_raw": int(provided.notna().sum()), "n_direct_raw": int(direct.notna().sum()),
                    "n_structural_candidates": candidates[alt],
                    "n_separate_provided_audit": int(provided.notna().sum()) if alt == "C" else 0,
                    "candidate_coverage": candidates[alt] / len(data) if len(data) else np.nan,
                    "n_source_only_or_neither": len(data) - n_compare,
                    "agreement_unverifiable_reason": "one_or_both_ttm_amounts_missing",
                    "research_candidate_status": "definition_unverified" if metric == "ebitda" else "conditional",
                    "n_prediction_eligible": 0,
                    "prediction_blocker": "availability_of_exact_filing_versions_and_provider_updates_unverified",
                    "rule_basis": "development_fiscal_years_2014_2023_only",
                })
    return pd.DataFrame(rows)


def check_step03_snapshot(evidence, legacy, snapshot_path):
    snapshot = pd.read_parquet(snapshot_path)
    columns = [c for c in legacy if c != "ttm_period_unverified"]
    expected = evidence[KEY].join(legacy[columns + ["ttm_period_unverified"]])
    actual = snapshot[expected.columns].sort_values(KEY, ignore_index=True)
    for column in columns + ["ttm_period_unverified"]:
        pd.testing.assert_series_equal(
            expected[column], actual[column],
            check_dtype=False, check_categorical=False, rtol=1e-12, atol=1e-6,
        )
    pd.testing.assert_frame_equal(expected[KEY], actual[KEY], check_dtype=False)


def run(quarterly_path, dart_dir, output_dir, step03_snapshot=None):
    frame = prepare_quarterly(pd.read_parquet(quarterly_path))
    evidence, legacy = window_evidence(frame)
    if step03_snapshot is not None:
        check_step03_snapshot(evidence, legacy, step03_snapshot)
    refs = dart_references(evidence, dart_reports(dart_dir))
    tables = {
        "quarterly_value_validation": quarterly_validation(evidence, refs),
        "ttm_coverage": coverage_table(evidence),
        "ttm_consistency": pd.concat(
            [consistency_table(evidence, refs), independent_ttm_comparisons(evidence, refs)],
            ignore_index=True,
        ),
        "ttm_mismatch_cases": mismatch_cases(evidence, refs),
        "ttm_usage_rules": usage_rules(evidence),
    }
    if step03_snapshot is not None:
        tables.update(
            non_december_validation=non_december_validation(frame, evidence, dart_dir),
            negative_sales_validation=negative_sales_validation(frame, step03_snapshot, dart_dir),
            company_classification_validation=company_classification_validation(
                step03_snapshot.with_name("ticker_eligibility.parquet"), dart_dir
            ),
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarterly", type=Path, default=ROOT / "data/raw/quarterly.parquet")
    parser.add_argument("--dart-dir", type=Path, default=ROOT / "data/raw/dart")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / STAGE / "tables")
    parser.add_argument("--step03-snapshot", type=Path, default=STEP03_SNAPSHOT)
    args = parser.parse_args()
    tables = run(args.quarterly, args.dart_dir, args.output_dir, args.step03_snapshot)
    print(" | ".join(f"{name}: {len(table):,}" for name, table in tables.items()))


if __name__ == "__main__":
    main()
