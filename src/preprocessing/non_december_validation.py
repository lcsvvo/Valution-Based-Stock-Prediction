"""Audit fiscal labels against the existing DART cache for non-December closings."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.financial_preprocessing import DEV_LAST_FISCAL_YEAR, KEY, lagged_values, tol_k
from src.quality.data_quality import _metric

REPORT_CODE = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
REPORT_TYPE = {1: "분기", 2: "반기", 3: "분기", 4: "사업"}
HYPOTHESES = {"end_year": 0, "start_year": 1}
FILE_KEYS = ["ticker", "corp_code", "rcept_no"]


def fiscal_quarter_bounds(year, quarter, month, year_offset=0):
    """Return fiscal start, 3-month start and end for a regular 12-month year."""
    annual_end = pd.Period(year=int(year) + year_offset, month=int(month), freq="M")
    quarter_end = annual_end - 3 * (4 - int(quarter))
    return (
        (annual_end - 11).start_time.normalize(),
        (quarter_end - 2).start_time.normalize(),
        quarter_end.end_time.normalize(),
    )


def _read_cache(dart_dir, tickers):
    dart_dir = Path(dart_dir)
    companies = pd.read_parquet(dart_dir / "company.parquet", columns=["stock_code", "corp_code", "acc_mt"])
    companies = companies.rename(columns={"stock_code": "ticker"}).drop_duplicates()
    companies = companies.loc[companies["ticker"].isin(tickers)].drop_duplicates("ticker", keep=False)
    months = pd.to_numeric(companies.set_index("ticker")["acc_mt"], errors="coerce")
    months = months.where(months.between(1, 12))

    filings = pd.read_parquet(
        dart_dir / "filings.parquet",
        columns=["stock_code", "corp_code", "rcept_no", "report_type", "period", "is_correction", "correction_tag"],
    ).rename(columns={"stock_code": "ticker"})
    filings = filings.loc[filings["ticker"].isin(tickers)].copy()
    filings = filings.merge(companies[["ticker", "corp_code"]], on=["ticker", "corp_code"], how="inner")
    filings["report_month"] = pd.to_datetime(filings["period"], format="%Y.%m", errors="coerce").dt.to_period("M")

    original = filings.loc[
        filings["is_correction"].eq(False) & filings["correction_tag"].isna() & filings["report_month"].notna()
    ]
    original_keys = set(original[["ticker", "report_type", "report_month"]].itertuples(index=False, name=None))
    annual = original.loc[original["report_type"].eq("사업"), ["ticker", "report_month"]].drop_duplicates()

    cols = [
        "stock_code", "corp_code", "rcept_no", "reprt_code", "fs_div", "sj_div", "account_nm",
        "thstrm_dt", "thstrm_amount", "thstrm_add_amount", "currency",
    ]
    accounts = pd.read_parquet(dart_dir / "fin_multi.parquet", columns=cols).rename(columns={"stock_code": "ticker"})
    accounts = accounts.loc[accounts["ticker"].isin(tickers) & accounts["fs_div"].isin(["CFS", "OFS"])].copy()
    accounts["metric"] = [
        _metric(account, statement)[0] for account, statement in zip(accounts["account_nm"], accounts["sj_div"])
    ]
    accounts = accounts.loc[
        accounts["metric"].eq("op") | (accounts["metric"].eq("assets") & accounts["reprt_code"].eq("11011"))
    ].copy()
    dates = accounts["thstrm_dt"].astype("string").str.extract(
        r"^\s*(\d{4}\.\d{2}\.\d{2})(?:\s*~\s*(\d{4}\.\d{2}\.\d{2}))?\s*(?:현재)?\s*$"
    )
    accounts["start"] = pd.to_datetime(dates[0].where(dates[1].notna()), format="%Y.%m.%d", errors="coerce")
    accounts["end"] = pd.to_datetime(dates[1].fillna(dates[0]), format="%Y.%m.%d", errors="coerce")
    receipt_context = filings[FILE_KEYS + ["report_month", "report_type"]].drop_duplicates()
    receipt_context = receipt_context.loc[~receipt_context.duplicated(FILE_KEYS, keep=False)]
    accounts = accounts.merge(receipt_context, on=FILE_KEYS, how="inner")
    report_types = {REPORT_CODE[q]: REPORT_TYPE[q] for q in REPORT_CODE}
    accounts = accounts.loc[
        accounts["report_month"].eq(accounts["end"].dt.to_period("M"))
        & accounts["reprt_code"].map(report_types).eq(accounts["report_type"])
    ]
    return months, annual, original_keys, accounts


def _annual_amount_periods(accounts):
    annual = accounts.loc[
        accounts["metric"].eq("op") & accounts["reprt_code"].eq("11011")
        & accounts["start"].notna() & accounts["end"].ge(accounts["start"]),
        ["ticker", "start", "end", "rcept_no"],
    ].sort_values(["start", "end", "rcept_no"])
    annual = annual.drop_duplicates(["ticker", "start", "end"]).copy()
    annual["full_months"] = (annual["end"].dt.year - annual["start"].dt.year) * 12 + (
        annual["end"].dt.month - annual["start"].dt.month + 1
    )
    annual["whole_month_boundaries"] = annual["start"].dt.is_month_start & annual["end"].dt.is_month_end
    annual["actual_exclusive_end"] = annual["end"] + pd.Timedelta(days=1)
    annual["regular_exclusive_end"] = annual["start"] + pd.DateOffset(months=12)
    return dict(tuple(annual.groupby("ticker", sort=False)))


def _reference_lookup(accounts):
    """Resolve only same-currency exact-date candidates, avoiding arbitrary conflicting versions."""
    lookup = defaultdict(list)
    usable = accounts.loc[accounts["currency"].eq("KRW")]
    for row in usable.itertuples(index=False):
        lookup[(row.ticker, row.fs_div, row.reprt_code, row.metric, row.end)].append(row)
    return lookup


def _reference(lookup, ticker, scope, quarter, metric, bounds, accumulated=False):
    fiscal_start, quarter_start, end = bounds
    entries = lookup.get((ticker, scope, REPORT_CODE[quarter], metric, end), [])
    valid_starts = {fiscal_start} if accumulated or quarter == 4 else {fiscal_start, quarter_start}
    field = "thstrm_add_amount" if accumulated else "thstrm_amount"
    candidates = [
        row for row in entries
        if (
            (metric == "assets" and pd.isna(row.start))
            or (metric == "op" and row.start in valid_starts)
        )
        and np.isfinite(getattr(row, field))
        and (metric != "op" or quarter not in (2, 3) or row.start == quarter_start
             or np.isfinite(row.thstrm_add_amount))
    ]
    distinct = {(row.corp_code, getattr(row, field)) for row in candidates}
    if len(distinct) != 1:
        return None
    picked = min(candidates, key=lambda row: row.rcept_no)
    return getattr(picked, field), picked.corp_code, picked.rcept_no


def _operating_reference(lookup, row, scope, offset, bounds):
    quarter = row.fiscal_quarter
    candidate = _reference(lookup, row.ticker, scope, quarter, "op", bounds)
    if candidate is None or quarter != 4:
        return candidate
    q3_bounds = fiscal_quarter_bounds(row.fiscal_year, 3, row.closing_month, offset)
    q3 = _reference(lookup, row.ticker, scope, 3, "op", q3_bounds, accumulated=True)
    if q3 is None or q3[1] != candidate[1]:
        return None
    return candidate[0] - q3[0], candidate[1], f"{candidate[2]} / {q3[2]}"


def _matches(source, ref):
    if np.isfinite(source) and ref is not None:
        return bool(abs(source - ref[0] / 1000) <= tol_k(source))
    return None


def _profile_ticker(group, annual, annual_periods, months, index, original_keys):
    ticker = group["ticker"].iat[0]
    source_months = sorted(int(m) for m in group["closing_month"].dropna().unique())
    closing_month = months.get(ticker, np.nan)
    annual_months = sorted({period.month for period in annual})
    output = {
        "ticker": ticker,
        "name": group["name"].iat[0],
        "provider_months": " / ".join(f"{m:02}" for m in source_months),
        "dart_company_current_month": closing_month,
        "current_month_verifiable": bool(pd.notna(closing_month)),
        "current_month_match": bool(pd.notna(closing_month) and source_months == [int(closing_month)]),
        "n_original_annual_filing_periods": len(annual),
        "annual_filing_months": " / ".join(f"{m:02}" for m in annual_months),
        "provider_month_seen_in_original_annual_filings": bool(set(source_months).issubset(annual_months)),
        "n_years_with_multiple_annual_filing_months": int(annual.year.value_counts().gt(1).sum()),
        "n_annual_operating_income_periods": 0,
        "annual_period_month_lengths": "",
        "n_annual_account_periods_shorter_than_12_months": 0,
        "n_annual_account_periods_longer_than_12_months": 0,
        "shorter_period_example": "",
        "longer_period_example": "",
        "policy_ttm_yoy": "hold_pending_historical_period_and_provider_fiscal_labels",
        "n_ttm_or_yoy_approved": 0,
    }
    if annual_periods is not None:
        short = annual_periods.loc[annual_periods["actual_exclusive_end"].lt(annual_periods["regular_exclusive_end"])]
        long = annual_periods.loc[annual_periods["actual_exclusive_end"].gt(annual_periods["regular_exclusive_end"])]
        output.update(
            n_annual_operating_income_periods=len(annual_periods),
            annual_period_month_lengths=" / ".join(
                str(n) for n in sorted(annual_periods.loc[annual_periods["whole_month_boundaries"], "full_months"].unique())
            ),
            n_annual_account_periods_shorter_than_12_months=len(short),
            n_annual_account_periods_longer_than_12_months=len(long),
        )
        for sample, field in ((short, "shorter_period_example"), (long, "longer_period_example")):
            if not sample.empty:
                row = sample.iloc[0]
                output[field] = f"{row.start:%Y-%m-%d} — {row.end:%Y-%m-%d} ({row.rcept_no})"

    rows = []
    for row in group.itertuples(index=False):
        evidence = {
            "fiscal_year": row.fiscal_year,
            "fiscal_quarter": row.fiscal_quarter,
            "has_source_value": any(np.isfinite(value) for value in (row.operating_income, row.ebitda, row.assets)),
            "has_comparable_source": np.isfinite(row.operating_income)
            or (row.fiscal_quarter == 4 and np.isfinite(row.assets)),
        }
        for label, offset in HYPOTHESES.items():
            bounds = fiscal_quarter_bounds(row.fiscal_year, row.fiscal_quarter, row.closing_month, offset)
            evidence[f"{label}_filing"] = (
                row.ticker, REPORT_TYPE[row.fiscal_quarter], bounds[2].to_period("M")
            ) in original_keys
            for scope in ("CFS", "OFS"):
                op = _operating_reference(index, row, scope, offset, bounds)
                assets = (
                    _reference(index, row.ticker, scope, 4, "assets", bounds)
                    if row.fiscal_quarter == 4 else None
                )
                evidence[f"{label}_{scope}_op"] = _matches(row.operating_income, op)
                evidence[f"{label}_{scope}_assets"] = _matches(row.assets, assets)
                hits = [ref[2] for hit, ref in (
                    (evidence[f"{label}_{scope}_op"], op),
                    (evidence[f"{label}_{scope}_assets"], assets),
                ) if hit is True]
                evidence[f"{label}_{scope}_hit_receipt"] = " / ".join(dict.fromkeys(hits))
        rows.append(evidence)

    cases = pd.DataFrame(rows)
    summaries = {}
    for label in HYPOTHESES:
        output[f"n_{label}_original_filing_hits_with_source"] = int(
            (cases[f"{label}_filing"] & cases["has_source_value"]).sum()
        )
        for scope in ("CFS", "OFS"):
            columns = [f"{label}_{scope}_{metric}" for metric in ("op", "assets")]
            flags = cases[columns]
            for metric, column in zip(("op", "assets"), columns):
                output[f"n_{label}_{scope}_{metric}_verifiable"] = int(cases[column].notna().sum())
                output[f"n_{label}_{scope}_{metric}_match"] = int(cases[column].eq(True).sum())
            comparable = flags.notna().any(axis=1)
            match = comparable & ~flags.eq(False).any(axis=1)
            output[f"n_{label}_{scope}_verifiable"] = int(comparable.sum())
            output[f"n_{label}_{scope}_match"] = int(match.sum())
            output[f"n_{label}_{scope}_match_development"] = int((match & cases["fiscal_year"].le(DEV_LAST_FISCAL_YEAR)).sum())
            if scope == "CFS":
                summaries[label] = (comparable, match)
                hit_rows = cases.loc[match]
                output[f"{label}_CFS_example"] = ""
                if not hit_rows.empty:
                    first = hit_rows.iloc[0]
                    output[f"{label}_CFS_example"] = (
                        f"{int(first.fiscal_year)}Q{int(first.fiscal_quarter)} "
                        f"({first[f'{label}_CFS_hit_receipt']})"
                    )

    end_compare, end_hit = summaries["end_year"]
    start_compare, start_hit = summaries["start_year"]
    comparable = end_compare | start_compare
    confirmed = end_hit | start_hit
    paired = end_compare & start_compare
    output.update(
        n_total=len(cases),
        n_source_rows=int(cases["has_source_value"].sum()),
        n_verifiable=int(comparable.sum()),
        match_denominator=int(comparable.sum()),
        n_matching_amount_rows=int(confirmed.sum()),
        match_rate=float(confirmed.sum() / comparable.sum()) if comparable.any() else np.nan,
        n_comparable_source_rows=int(cases["has_comparable_source"].sum()),
        n_unverifiable_no_relevant_source_amount=int((~cases["has_comparable_source"]).sum()),
        n_unverifiable_no_aligned_cfs_krw_reference=int((cases["has_comparable_source"] & ~comparable).sum()),
        n_paired_candidate_rows=int(paired.sum()),
        n_paired_end_year_only_match=int((paired & end_hit & ~start_hit).sum()),
        n_paired_start_year_only_match=int((paired & start_hit & ~end_hit).sum()),
        n_paired_both_match=int((paired & end_hit & start_hit).sum()),
        n_paired_both_mismatch=int((paired & ~end_hit & ~start_hit).sum()),
        n_end_year_only_reference_and_match=int((end_hit & ~start_compare).sum()),
        n_start_year_only_reference_and_match=int((start_hit & ~end_compare).sum()),
        n_op_ttm_four_label_sum=int(group["operating_income_direct"].notna().sum()),
        n_ebitda_ttm_four_label_sum=int(group["ebitda_direct"].notna().sum()),
        n_same_label_yoy_sales_pairs=int(group["sales_label_yoy_pair"].sum()),
        n_same_label_yoy_op_pairs=int(group["op_label_yoy_pair"].sum()),
    )
    return output


def non_december_validation(frame, evidence, dart_dir):
    """Check each non-December ticker without approving temporal alignment for TTM or YoY."""
    eligible = frame["closing_month"].between(1, 11)
    values = frame.loc[eligible, KEY + ["closing_month", "name", "operating_income", "ebitda", "assets", "sales"]].copy()
    rows = evidence.set_index(KEY)[["operating_income_direct", "ebitda_direct"]]
    values = values.join(rows, on=KEY, validate="one_to_one")
    prior = lagged_values(values, ["sales", "operating_income"], 4)
    for field, dest in (("sales", "sales_label_yoy_pair"), ("operating_income", "op_label_yoy_pair")):
        values[dest] = np.isfinite(values[field]) & np.isfinite(prior[field])
    months, annual, original_keys, accounts = _read_cache(dart_dir, values["ticker"].unique())
    annual_by_ticker = {
        ticker: pd.PeriodIndex(group["report_month"], freq="M") for ticker, group in annual.groupby("ticker", sort=False)
    }
    annual_amounts_by_ticker = _annual_amount_periods(accounts)
    lookup = _reference_lookup(accounts)
    return pd.DataFrame(
        _profile_ticker(group, annual_by_ticker.get(ticker, pd.PeriodIndex([], freq="M")),
                        annual_amounts_by_ticker.get(ticker), months, lookup, original_keys)
        for ticker, group in values.groupby("ticker", sort=True)
    )
