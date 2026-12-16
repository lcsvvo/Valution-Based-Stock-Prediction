"""Recheck unresolved STEP 03 negative sales against cached, period-aligned DART amounts."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.financial_preprocessing import KEY, tol_k
from src.quality.data_quality import _metric

REVIEW_FLAGS = {"dart_mismatch", "dart_unavailable"}
REPORTS = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
SCOPES = ("CFS", "OFS")
FIN_COLUMNS = [
    "stock_code", "corp_code", "bsns_year", "reprt_code", "fs_div", "sj_div",
    "account_nm", "thstrm_dt", "thstrm_amount", "thstrm_add_amount", "currency", "rcept_no",
]
DATE_PATTERN = r"(\d{4}\.\d{2}\.\d{2})\s*[~～–-]\s*(\d{4}\.\d{2}\.\d{2})"


def _finance_cache(dart_dir, tickers):
    rows = pd.read_parquet(dart_dir / "fin_multi.parquet", columns=FIN_COLUMNS)
    rows = rows.loc[rows["stock_code"].isin(tickers)].copy()
    period = rows["thstrm_dt"].str.extract(DATE_PATTERN)
    rows["start"] = pd.to_datetime(period[0], format="%Y.%m.%d", errors="coerce")
    rows["end"] = pd.to_datetime(period[1], format="%Y.%m.%d", errors="coerce")
    report_coverage = rows[["stock_code", "reprt_code", "end"]].drop_duplicates()
    accounts = [_metric(name, statement) for name, statement in zip(rows["account_nm"], rows["sj_div"])]
    rows["is_sales"] = [account == "revenue" for account, _ in accounts]
    rows["account_rank"] = [rank for _, rank in accounts]
    rows = rows.loc[rows["is_sales"]].copy()
    filings = pd.read_parquet(
        dart_dir / "filings.parquet",
        columns=["stock_code", "corp_code", "rcept_no", "rcept_dt", "is_correction", "period", "report_type"],
    )
    filings = filings.loc[filings["stock_code"].isin(tickers)].copy()
    filing_keys = ["stock_code", "corp_code", "rcept_no"]
    versions = filings.drop_duplicates().drop_duplicates(filing_keys, keep=False)
    rows = rows.merge(
        versions[filing_keys + ["rcept_dt", "is_correction"]],
        on=filing_keys, how="left", validate="many_to_one",
    )
    return rows, report_coverage, filings


def _pick_account(rows, report, end, starts):
    """Select the highest-priority recognized account and flag conflicting cached records."""
    sample = rows.loc[rows["reprt_code"].eq(report) & rows["end"].eq(end)]
    aligned = sample.loc[sample["start"].isin(starts)]
    basis = "dart_account_or_report_not_cached" if sample.empty else "dart_period_not_aligned"
    if aligned.empty:
        return None, basis
    best = aligned.loc[aligned["account_rank"].eq(aligned["account_rank"].min())]
    identity = ["corp_code", "currency", "thstrm_amount", "thstrm_add_amount", "rcept_no"]
    best = best.drop_duplicates(identity)
    if len(best) != 1:
        return None, "dart_account_or_filing_ambiguous"
    return best.iloc[0], ""


def _periods(fiscal_end_year, closing_month, quarter):
    annual_end = pd.Timestamp(fiscal_end_year, closing_month, 1) + pd.offsets.MonthEnd(0)
    annual_start = annual_end - pd.offsets.MonthEnd(12) + pd.Timedelta(days=1)
    quarter_end = annual_end - pd.offsets.MonthEnd((4 - quarter) * 3) if quarter < 4 else annual_end
    quarter_start = quarter_end - pd.offsets.MonthEnd(3) + pd.Timedelta(days=1)
    return annual_start, quarter_start, quarter_end


def _number(amount):
    return float(amount) if pd.notna(amount) else np.nan


def _strings(values):
    return "|".join(sorted({str(value) for value in values if pd.notna(value) and str(value)}))


def _reference(rows, coverage, filings, annual_start, quarter_start, quarter_end, quarter, scope):
    source = rows.loc[rows["fs_div"].eq(scope)]
    starts = [annual_start] if quarter == 4 else [annual_start, quarter_start]
    main, reason = _pick_account(source, REPORTS[quarter], quarter_end, starts)
    q3 = None
    wrong_q3_date = False
    quarterly = cumulative = np.nan
    if main is not None:
        quarterly = _number(main["thstrm_amount"])
        cumulative = _number(main["thstrm_add_amount"]) if quarter in (2, 3) else quarterly
        if quarter == 4:
            q3_end = quarter_end - pd.offsets.MonthEnd(3)
            q3, q3_reason = _pick_account(source, REPORTS[3], q3_end, [annual_start])
            wrong_q3_date = bool((
                source["reprt_code"].eq(REPORTS[3]) & source["bsns_year"].eq(main["bsns_year"])
                & source["end"].notna() & source["end"].ne(q3_end)
            ).any())
            if q3 is None:
                quarterly = np.nan
                reason = "dart_9m_" + q3_reason.removeprefix("dart_")
            elif (
                pd.isna(main["corp_code"]) or pd.isna(q3["corp_code"])
                or main["corp_code"] != q3["corp_code"]
            ):
                quarterly, reason = np.nan, "dart_annual_and_9m_corporation_conflict"
            elif pd.isna(main["currency"]) or pd.isna(q3["currency"]):
                quarterly, reason = np.nan, "dart_currency_missing"
            elif main["currency"] != q3["currency"]:
                quarterly, reason = np.nan, "dart_annual_and_9m_currency_conflict"
            else:
                quarterly -= _number(q3["thstrm_add_amount"])
        if not reason:
            if not np.isfinite(quarterly):
                reason = "dart_quarter_amount_missing"
            elif pd.isna(main["currency"]):
                reason = "dart_currency_missing"
            elif main["currency"] != "KRW":
                reason = "dart_currency_not_krw"

    exact_report = (
        coverage["reprt_code"].eq(REPORTS[quarter]) & coverage["end"].eq(quarter_end)
    ).any()
    if main is None and reason == "dart_account_or_report_not_cached" and exact_report:
        reason = "dart_no_scope_revenue_account_in_cached_report"
    filing_type = {1: "분기", 2: "반기", 3: "분기", 4: "사업"}[quarter]
    filing_refs = filings.loc[
        filings["period"].eq(quarter_end.strftime("%Y.%m")) & filings["report_type"].eq(filing_type),
        "rcept_no",
    ]

    def field(row, column):
        return row[column] if row is not None else None

    return {
        "status": reason or "comparable_krw",
        "present": main is not None,
        "period_end_filing_receipts": _strings(filing_refs),
        "native_quarter_amount": quarterly,
        "native_cumulative_amount": cumulative,
        "native_currency": field(main, "currency"),
        "account_name": field(main, "account_nm"),
        "receipt": field(main, "rcept_no"),
        "receipt_date": field(main, "rcept_dt"),
        "receipt_is_correction": field(main, "is_correction"),
        "nine_month_amount_native": field(q3, "thstrm_add_amount"),
        "nine_month_receipt": field(q3, "rcept_no"),
        "nine_month_receipt_date": field(q3, "rcept_dt"),
        "nine_month_receipt_is_correction": field(q3, "is_correction"),
        "nine_month_bsns_year": field(q3, "bsns_year"),
        "report_bsns_year": field(main, "bsns_year"),
        "cached_same_bsns_year_q3_has_different_period_end": wrong_q3_date,
    }


def _audit_row(row, accounts, coverage, filings):
    candidates = [("calendar_year_end", int(row.fiscal_year))]
    december = row.closing_month == 12
    if not december:
        candidates.append(("fiscal_year_start_label", row.fiscal_year + 1))

    audit = {
        "ticker": row.ticker, "name": row.name, "fiscal_year": row.fiscal_year,
        "fiscal_quarter": row.fiscal_quarter, "closing_month": row.closing_month,
        "stage03_status": row.sales_negative_review, "source_sales_k": row.sales,
        "source_unit": "KRW thousand", "tolerance_k": float(tol_k(row.sales)),
    }
    scope_results = []
    for label, closing_year in candidates:
        annual_start, quarter_start, quarter_end = _periods(closing_year, row.closing_month, row.fiscal_quarter)
        audit[f"{label}_period_end"] = quarter_end.strftime("%Y-%m-%d")
        for scope in SCOPES:
            ref = _reference(accounts, coverage, filings, annual_start, quarter_start, quarter_end, row.fiscal_quarter, scope)
            prefix = f"{label}_{scope}"
            audit.update({f"{prefix}_{field}": val for field, val in ref.items()})
            if ref["status"] == "comparable_krw":
                amount = ref["native_quarter_amount"] / 1000
                match = abs(row.sales - amount) <= tol_k(row.sales)
                audit[f"{prefix}_quarter_amount_k"] = amount
                audit[f"{prefix}_quarter_match"] = bool(match)
            else:
                match = False
            cumulative = ref["native_cumulative_amount"]
            if pd.notna(ref["native_currency"]) and ref["native_currency"] == "KRW" and np.isfinite(cumulative):
                audit[f"{prefix}_cumulative_amount_k"] = cumulative / 1000
                audit[f"{prefix}_cumulative_match_only"] = (
                    row.fiscal_quarter != 1 and not match
                    and abs(row.sales - cumulative / 1000) <= tol_k(row.sales)
                )
            scope_results.append((scope, ref, match))

    cfs_comparable = any(scope == "CFS" and ref["status"] == "comparable_krw" for scope, ref, _ in scope_results)
    ofs_comparable = any(scope == "OFS" and ref["status"] == "comparable_krw" for scope, ref, _ in scope_results)
    cfs_match = any(scope == "CFS" and match for scope, _, match in scope_results)
    ofs_match = any(scope == "OFS" and match for scope, _, match in scope_results)
    reference_reasons = [ref["status"] for _, ref, _ in scope_results if ref["status"] != "comparable_krw"]
    is_confirmed = december and cfs_comparable
    if is_confirmed:
        outcome = "cfs_quarter_match" if cfs_match else "cfs_quarter_mismatch"
    elif cfs_comparable:
        outcome = "non_december_period_hypothesis_unverified"
    elif ofs_comparable:
        outcome = "ofs_only_separate_scope"
    elif any(ref["status"] == "dart_currency_not_krw" for _, ref, _ in scope_results):
        outcome = "dart_currency_not_krw"
    else:
        outcome = "no_compatible_dart_quarter_amount"

    return audit | {
        "independent_outcome": outcome,
        "n_verifiable": int(is_confirmed),
        "match_denominator": int(is_confirmed),
        "n_match": int(is_confirmed and cfs_match),
        "match_rate": float(cfs_match) if is_confirmed else np.nan,
        "unverifiable_reason": "" if is_confirmed else _strings([outcome, *reference_reasons]),
        "any_period_hypothesis_cfs_krw_comparable": cfs_comparable,
        "any_period_hypothesis_ofs_krw_comparable": ofs_comparable,
        "any_period_hypothesis_cfs_krw_match": cfs_match,
        "any_period_hypothesis_ofs_krw_match": ofs_match,
        "any_cumulative_only_krw_match": any(
            val for key, val in audit.items() if key.endswith("_cumulative_match_only")
        ),
        "any_same_label_q3_period_conflict": any(
            ref["cached_same_bsns_year_q3_has_different_period_end"] for _, ref, _ in scope_results
        ),
        "root_cause_status": "unconfirmed",
    }


def negative_sales_validation(frame, validity_path, dart_dir):
    """Return one audit row per unresolved negative-sales flag and explicit comparison evidence."""
    flags = pd.read_parquet(validity_path, columns=KEY + ["sales_negative_review"])
    unresolved = flags.loc[flags["sales_negative_review"].isin(REVIEW_FLAGS)]
    sample = frame[KEY + ["name", "closing_month", "sales"]].merge(
        unresolved, on=KEY, how="inner", validate="one_to_one",
    )
    if len(sample) != len(unresolved) or not sample["sales"].lt(0).all():
        raise ValueError("STEP 03 unresolved flags do not reconcile to the source negative sales rows")
    if sample.empty:
        return pd.DataFrame(columns=KEY + ["stage03_status", "independent_outcome", "n_total",
                                           "n_verifiable", "match_denominator", "n_match", "match_rate",
                                           "unverifiable_reason"])

    accounts, coverage, filings = _finance_cache(Path(dart_dir), set(sample["ticker"]))
    result = pd.DataFrame([
        _audit_row(
            row,
            accounts.loc[accounts["stock_code"].eq(row.ticker)],
            coverage.loc[coverage["stock_code"].eq(row.ticker)],
            filings.loc[filings["stock_code"].eq(row.ticker)],
        )
        for row in sample.sort_values(KEY).itertuples(index=False)
    ])
    result["n_total"] = 1
    result["audit_population_n"] = len(sample)
    result["stage03_negative_sales_population_n"] = int(frame["sales"].lt(0).sum())
    first = KEY + [
        "name", "closing_month", "stage03_status", "independent_outcome", "n_total",
        "n_verifiable", "match_denominator", "n_match", "match_rate", "unverifiable_reason",
        "audit_population_n", "stage03_negative_sales_population_n", "root_cause_status",
    ]
    return result[first + [column for column in result if column not in first]]
