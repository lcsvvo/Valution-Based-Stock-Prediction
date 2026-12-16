"""STEP 03: flag quarterly financial validity and ticker eligibility without changing source values.

Outputs are keys, status flags and a few derived candidates. Source values are never copied, replaced or dropped.
"""

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.build_research_inputs import QUARTERLY, SPLIT_CUTOFF, quarterly_features, validate_keys  # noqa: E402

STAGE = "03_financial_preprocessing"
KEY = ["ticker", "fiscal_year", "fiscal_quarter"]
DEV_LAST_FISCAL_YEAR = SPLIT_CUTOFF.year - 1
EXTRA = {
    "종목명": "name", "시장": "market", "PER(배)": "per", "PBR(배)": "pbr", "PSR(배)": "psr",
    "EPS(원)": "eps", "SPS(원)": "sps", "당기순이익(천원)": "net_income", "총부채(천원)": "debt",
    "EBITDA(천원)": "ebitda", "EBITDAPS(원)": "ebitdaps", "EBITDA(TTM)(천원)": "ebitda_ttm",
    "영업이익(TTM)(천원)": "operating_income_ttm",
}
RENAME = {**QUARTERLY, **EXTRA}
REVERSE = {value: key for key, value in RENAME.items()}
LEVELS = ["sales", "operating_income", "net_income", "assets", "debt", "equity"]
MULTIPLES = {"per": ("per", "eps"), "pbr": ("pbr", "bps"), "psr": ("psr", "sps")}
NON_VALUE = {"ticker", "name", "market", "fiscal_year", "fiscal_quarter", "closing_month"}
THRESHOLD_QUANTILE = 0.99
TICKER_PATTERN = re.compile(r"^[0-9A-Z]{6}$")
SPAC_PATTERN = "호스팩|스팩[0-9]|기업인수목적"  # SPAC naming: '...N호스팩', '...스팩N호', '...기업인수목적'; bare '스팩' inside a word is not matched
REIT_PATTERN, REIT_EXCLUDE = "리츠", "메리츠|블리츠"
REVENUE_CODES = {1: "11013", 2: "11012", 3: "11014"}

STATUS_DEFS = {
    "fin_window": {
        "no_financials": "종목 전체에서 수준 재무 6개 모두 없음",
        "before_first": "수준 재무가 처음 나타나는 분기 이전(구조적 결측, 상장 또는 수집 전 추정)",
        "within": "수준 재무 첫 분기와 마지막 분기 사이",
        "after_last": "수준 재무가 마지막으로 나타난 분기 이후(미공시 또는 종료)",
    },
    "multiple": {
        "missing": "배수가 NaN",
        "zero_before_first_price": "배수 0, 분모 양수, 12월 결산, 분기말일이 종목의 첫 양수 종가일보다 이전(가격 부재 자리표시 추정)",
        "zero_non_december_unverified": "배수 0, 분모 양수, 비12월 결산(분기말일 정렬 미검증)",
        "zero_within_price_period": "배수 0, 분모 양수, 12월 결산이며 분기말일이 첫 양수 종가일 이후(가격 관측기간 내부, 원인 미확인)",
        "zero_denominator": "분모 0(반올림된 극소 분모 가능성은 가설)",
        "negative_denominator": "분모 음수(PER 순손실, PBR 자본잠식, PSR 음수 매출)",
        "denominator_missing": "배수는 있으나 분모 NaN",
        "negative_multiple": "분모 양수인데 배수 음수(부호 불일치)",
        "valid": "위 조건에 해당하지 않음(분모 양수, 배수 양수). 극단값은 별도 플래그",
    },
    "roe_status": {
        "missing": "ROE가 NaN",
        "denominator_unverified": "당기말 또는 1년 전 총자본 NaN",
        "equity_nonpositive": "당기말 또는 1년 전 총자본 0 이하",
        "valid": "ROE 있고 두 시점 총자본 양수",
    },
    "roa_status": {
        "missing": "ROA가 NaN",
        "denominator_unverified": "당기말 또는 1년 전 총자산 NaN",
        "assets_nonpositive": "당기말 또는 1년 전 총자산 0 이하",
        "valid": "ROA 있고 두 시점 총자산 양수",
    },
    "sales_negative_review": {
        "dart_match": "음수 매출이 OpenDART 매출과 일치",
        "dart_mismatch": "OpenDART 매출이 있으나 불일치",
        "dart_unavailable": "OpenDART 매출 없음",
        "not_checked": "OpenDART 자료 없어 대조하지 않음",
    },
    "ttm_check": {
        "match": "제공 TTM과 직접 연속 4분기 합이 허용오차 내 일치",
        "mismatch": "둘 다 있으나 허용오차 초과",
        "provided_only": "제공 TTM만 있음",
        "sum_only": "직접 4분기 합만 있음",
        "neither": "둘 다 없음",
    },
}
STATUS_COLUMNS = {
    "fin_window": "fin_window", "per_status": "multiple", "pbr_status": "multiple", "psr_status": "multiple",
    "roe_status": "roe_status", "roa_status": "roa_status", "sales_negative_review": "sales_negative_review",
    "operating_income_ttm_check": "ttm_check", "ebitda_ttm_check": "ttm_check",
}


def tol_k(value):
    """Tolerance in KRW thousand, identical to the formula in quality check G05/neg-revenue comparison."""
    return np.maximum(1000.0, 1e-3 * np.abs(value))


def ordinal(frame):
    return frame["fiscal_year"].to_numpy(np.int64) * 4 + frame["fiscal_quarter"].to_numpy(np.int64) - 1


def prepare_quarterly(raw):
    """Rename mapped columns, validate keys and sort. The input frame is not modified."""
    missing = [name for name in RENAME if name not in raw.columns]
    if missing:
        raise KeyError(f"Missing quarterly columns: {missing}")
    frame = raw.rename(columns=RENAME)
    validate_keys(frame, KEY)
    if not frame["fiscal_quarter"].between(1, 4).all():
        raise ValueError("Fiscal quarter must be between 1 and 4")
    return frame.sort_values(KEY, ignore_index=True)


def lagged_values(frame, columns, lag):
    """Values of the same ticker `lag` quarters earlier, matched by (ticker, quarter ordinal), not by row position."""
    position = ordinal(frame)
    source = pd.MultiIndex.from_arrays([frame["ticker"], position])
    target = pd.MultiIndex.from_arrays([frame["ticker"], position - lag])
    return {col: pd.Series(frame[col].to_numpy(float), index=source).reindex(target).to_numpy() for col in columns}


def split_label(frame):
    return pd.Series(np.where(frame["fiscal_year"].le(DEV_LAST_FISCAL_YEAR), "development", "holdout"), index=frame.index)


def fin_window(frame):
    position = pd.Series(ordinal(frame), index=frame.index)
    has_level = frame[LEVELS].notna().any(axis=1)
    by_ticker = frame["ticker"]
    first = position.where(has_level).groupby(by_ticker).transform("min")
    last = position.where(has_level).groupby(by_ticker).transform("max")
    status = np.select([first.isna(), position < first, position > last], ["no_financials", "before_first", "after_last"], "within")
    return pd.Series(status, index=frame.index)


def dev_threshold(multiple, denominator, split, quantile=THRESHOLD_QUANTILE):
    """Quantile of positive multiples with positive denominators, estimated on development rows only."""
    m, d = multiple.to_numpy(float), denominator.to_numpy(float)
    mask = split.eq("development").to_numpy() & (d > 0) & (m > 0)
    return float(np.quantile(m[mask], quantile)) if mask.any() else float("nan")


def quarter_end(frame):
    """Calendar quarter end (fiscal_quarter*3 month end of fiscal_year). Meaningful only for December closing."""
    start = pd.to_datetime(pd.DataFrame({"year": frame["fiscal_year"].astype(int), "month": frame["fiscal_quarter"].astype(int) * 3, "day": 1}))
    return start + pd.offsets.MonthEnd(0)


def multiple_status(multiple, denominator, closing_month, period_end, first_price):
    """Status by priority: multiple NaN, denominator state, then zero-multiple causes (denominator > 0), then sign. Extreme values are flagged separately."""
    m, d = multiple.to_numpy(float), denominator.to_numpy(float)
    december = np.asarray(closing_month) == 12
    before_price = np.asarray(period_end < first_price)
    with np.errstate(invalid="ignore"):
        zero = m == 0
        conditions = [
            np.isnan(m), np.isnan(d), d == 0, d < 0,
            zero & december & before_price, zero & ~december, zero, m < 0,
        ]
    names = ["missing", "denominator_missing", "zero_denominator", "negative_denominator",
             "zero_before_first_price", "zero_non_december_unverified", "zero_within_price_period", "negative_multiple"]
    return pd.Series(np.select(conditions, names, "valid"), index=multiple.index)


def extreme_flag(multiple, threshold):
    m = multiple.to_numpy(float)
    with np.errstate(invalid="ignore"):
        return pd.Series(~np.isnan(m) & (np.abs(m) > threshold), index=multiple.index)


def ratio_status(frame, ratio, base, nonpositive):
    now = frame[base].to_numpy(float)
    before = lagged_values(frame, [base], 4)[base]
    value = frame[ratio].to_numpy(float)
    conditions = [np.isnan(value), np.isnan(now) | np.isnan(before), (now <= 0) | (before <= 0)]
    return pd.Series(np.select(conditions, ["missing", "denominator_unverified", nonpositive], "valid"), index=frame.index)


def revenue_lookup(fin):
    """(ticker, bsns_year, reprt_code, fs_div) -> (thstrm, add) from the DART frame produced by `dart_fin`."""
    revenue = fin[fin["metric"].eq("revenue")]
    return {
        (str(c), int(y), str(r), str(f)): (float(t), float(a))
        for c, y, r, f, t, a in zip(revenue["stock_code"], revenue["bsns_year"], revenue["reprt_code"],
                                    revenue["fs_div"], revenue["thstrm"], revenue["add"])
    }


def dart_revenue(lookup, ticker, year, quarter):
    nan = (np.nan, np.nan)
    for fs_div in ("CFS", "OFS"):
        if quarter < 4:
            value = lookup.get((ticker, year, REVENUE_CODES[quarter], fs_div), nan)[0]
        else:
            value = lookup.get((ticker, year, "11011", fs_div), nan)[0] - lookup.get((ticker, year, "11014", fs_div), nan)[1]
        if np.isfinite(value):
            return value / 1000
    return np.nan


def negative_sales_review(frame, lookup):
    """Row-level version of the quality-check loop: Q1-Q3 use the quarter value, Q4 uses annual minus 9M cumulative."""
    status = np.full(len(frame), None, dtype=object)
    negative = np.flatnonzero(frame["sales"].to_numpy(float) < 0)
    for i in negative:
        if lookup is None:
            status[i] = "not_checked"
            continue
        row = frame.iloc[i]
        ticker, year, quarter, sales = str(row["ticker"]), int(row["fiscal_year"]), int(row["fiscal_quarter"]), float(row["sales"])
        first = hit = False
        for offset in ((0,) if row["closing_month"] == 12 else (0, -1)):
            value = dart_revenue(lookup, ticker, year + offset, quarter)
            if not np.isfinite(value):
                continue
            first = True
            if abs(sales - value) <= tol_k(sales):
                hit = True
                break
        status[i] = "dart_match" if hit else "dart_mismatch" if first else "dart_unavailable"
    return pd.Series(status, index=frame.index, dtype="str")


def ttm_check(provided, summed):
    p, s = provided.to_numpy(float), summed.to_numpy(float)
    both = ~np.isnan(p) & ~np.isnan(s)
    with np.errstate(invalid="ignore"):
        close = both & (np.abs(p - s) <= tol_k(p))
    conditions = [close, both, ~np.isnan(p), ~np.isnan(s)]
    return pd.Series(np.select(conditions, ["match", "mismatch", "provided_only", "sum_only"], "neither"), index=provided.index)


def missing_consecutive_rows(frame):
    """Rows whose t-1..t-3 quarter keys are absent although the ticker's own span covers them."""
    position = pd.Series(ordinal(frame), index=frame.index)
    first = position.groupby(frame["ticker"]).transform("min").to_numpy()
    probe = frame[["ticker", "fiscal_year", "fiscal_quarter"]].assign(present=1.0)
    absent = np.zeros(len(frame), bool)
    for k in (1, 2, 3):
        absent |= np.isnan(lagged_values(probe, ["present"], k)["present"]) & (position.to_numpy() - k >= first)
    return absent


def ttm_features(frame):
    """Consecutive-4-quarter sums as candidates. Provided TTM values are only compared, never replaced."""
    out = pd.DataFrame(index=frame.index)
    for column, sum_name, flag in (("operating_income", "operating_income_ttm_sum4", "operating_income_4q_complete"),
                                   ("ebitda", "ebitda_ttm_sum4", "ebitda_4q_complete")):
        stack = np.vstack([frame[column].to_numpy(float)] + [lagged_values(frame, [column], k)[column] for k in (1, 2, 3)])
        complete = ~np.isnan(stack).any(axis=0)
        out[sum_name] = np.where(complete, stack.sum(axis=0), np.nan)
        out[flag] = complete
    out["ttm_period_unverified"] = frame["closing_month"].ne(12).to_numpy()
    out["operating_income_ttm_check"] = ttm_check(frame["operating_income_ttm"], out["operating_income_ttm_sum4"])
    out["ebitda_ttm_check"] = ttm_check(frame["ebitda_ttm"], out["ebitda_ttm_sum4"])
    return out


def ttm_validation(frame, validity):
    """Summary checks of provided TTM vs direct sums: coverage periods, match rate, relative gap, consecutive-quarter gaps."""
    out = {"ttm_validation:missing_consecutive_quarter_rows": (int(missing_consecutive_rows(frame).sum()), "rows"),
           "ttm_validation:closing_month_single_value_tickers": (int((frame.groupby("ticker")["closing_month"].nunique() == 1).sum()), "tickers"),
           "ttm_validation:non_december_rows_period_unverified": (int(validity["ttm_period_unverified"].sum()), "rows")}
    dev = validity["split"].eq("development").to_numpy()
    for label, provided, summed, check in (("operating_income", "operating_income_ttm", "operating_income_ttm_sum4", "operating_income_ttm_check"),
                                           ("ebitda", "ebitda_ttm", "ebitda_ttm_sum4", "ebitda_ttm_check")):
        out[f"ttm_validation:{label}_non_december_complete_rows"] = (int((validity[f"{label}_4q_complete"] & validity["ttm_period_unverified"]).sum()), "rows")
        status = validity[check].astype(str)
        for suffix, mask in (("", np.ones(len(frame), bool)), ("_december_only", ~validity["ttm_period_unverified"].to_numpy())):
            both = status.isin(["match", "mismatch"]).to_numpy() & mask
            out[f"ttm_validation:{label}_match_rate{suffix}"] = (float((status.eq("match").to_numpy() & mask).sum() / both.sum()) if both.any() else float("nan"), "ratio")
        gap = status.eq("mismatch").to_numpy()
        p, s_ = frame[provided].to_numpy(float), validity[summed].to_numpy(float)
        out[f"ttm_validation:{label}_mismatch_relative_diff_median"] = (float(np.median(np.abs(p[gap] - s_[gap]) / np.abs(p[gap]))) if gap.any() else float("nan"), "ratio")
        for source, values in (("provided", p), ("direct_sum", s_)):
            seen = ~np.isnan(values)
            years = frame.loc[seen, "fiscal_year"]
            out[f"ttm_validation:{label}_{source}_first_fiscal_year"] = (int(years.min()) if seen.any() else -1, "value")
            out[f"ttm_validation:{label}_{source}_last_fiscal_year"] = (int(years.max()) if seen.any() else -1, "value")
            out[f"ttm_validation:{label}_{source}_rows_development"] = (int((seen & dev).sum()), "rows")
            out[f"ttm_validation:{label}_{source}_rows_holdout"] = (int((seen & ~dev).sum()), "rows")
    return out


def first_price_dates(frame, first_price):
    """Per-row first positive-close date of the ticker (NaT without `first_price`)."""
    if first_price is None:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    return pd.to_datetime(frame["ticker"].map(first_price.set_index("ticker")["first_price_date"]))


def build_validity(frame, lookup=None, first_price=None):
    """Row-level validity flags for a prepared quarterly frame. Returns (validity, thresholds).

    `first_price` is a DataFrame(ticker, first_price_date); without it zero multiples cannot be dated against the first price.
    """
    validity = frame[KEY].copy()
    validity["split"] = split_label(frame)
    validity["fin_window"] = fin_window(frame)
    first_date = first_price_dates(frame, first_price)
    period_end = quarter_end(frame)
    thresholds = {}
    for name, (multiple, denominator) in MULTIPLES.items():
        thresholds[name] = dev_threshold(frame[multiple], frame[denominator], validity["split"])
        validity[f"{name}_status"] = multiple_status(frame[multiple], frame[denominator], frame["closing_month"], period_end, first_date)
        validity[f"{name}_extreme_review"] = extreme_flag(frame[multiple], thresholds[name])
    validity["roe_status"] = ratio_status(frame, "roe_pct", "equity", "equity_nonpositive")
    validity["roa_status"] = ratio_status(frame, "roa_pct", "assets", "assets_nonpositive")
    validity["sales_negative_review"] = negative_sales_review(frame, lookup)
    validity = validity.join(ttm_features(frame))
    for column in ["split", "fin_window", "per_status", "pbr_status", "psr_status", "roe_status", "roa_status",
                   "sales_negative_review", "operating_income_ttm_check", "ebitda_ttm_check"]:
        validity[column] = validity[column].astype("category")
    validity["fiscal_year"] = validity["fiscal_year"].astype("int16")
    validity["fiscal_quarter"] = validity["fiscal_quarter"].astype("int8")
    return validity, thresholds


def daily_first_price(daily_path):
    """First trading date with a positive close per ticker, reading only three columns."""
    table = pq.read_table(daily_path, columns=["종목코드", "거래일", "종가(원)"])
    frame = table.to_pandas()
    positive = frame[frame["종가(원)"].gt(0)]
    first = positive.groupby("종목코드")["거래일"].min()
    all_tickers = pd.Index(sorted(frame["종목코드"].unique()), name="ticker")
    return pd.to_datetime(first.reindex(all_tickers)).rename("first_price_date").reset_index()


def quarter_counts(daily):
    """Per (ticker, calendar quarter) day counts from a frame(ticker, fiscal_year, fiscal_quarter, close, volume).

    price_days = close>0 days, traded_days = close>0 & volume>0 days. Used in memory for counting only, never saved.
    """
    close, volume = daily["close"].to_numpy(float), daily["volume"].to_numpy(float)
    price = close > 0
    keys = ["ticker", "fiscal_year", "fiscal_quarter"]
    counted = daily[keys].assign(price_days=price.astype(int), traded_days=(price & (volume > 0)).astype(int))
    return counted.groupby(keys, as_index=False).sum()


def daily_quarter_counts(daily_path):
    """Read four daily columns and count price/traded days per ticker and calendar quarter."""
    table = pq.read_table(daily_path, columns=["거래일", "종목코드", "종가(원)", "거래량(주)"])
    date = table["거래일"]
    daily = pd.DataFrame({
        "ticker": table["종목코드"].to_pandas(), "fiscal_year": pc.year(date).to_numpy(), "fiscal_quarter": pc.quarter(date).to_numpy(),
        "close": table["종가(원)"].to_numpy(zero_copy_only=False), "volume": table["거래량(주)"].to_numpy(zero_copy_only=False)})
    return quarter_counts(daily)


def dart_fs_sets(dart_dir):
    """Set of fs_div values per ticker in fin_multi, reading two columns."""
    table = pq.read_table(Path(dart_dir) / "fin_multi.parquet", columns=["stock_code", "fs_div"])
    pairs = table.to_pandas().drop_duplicates()
    return {str(code): set(group) for code, group in pairs.groupby("stock_code")["fs_div"]}


def mode_by_ticker(frame, column):
    return frame.groupby("ticker")[column].agg(lambda s: s.mode().iloc[0])


def build_eligibility(frame, first_price=None, fs_sets=None):
    tickers = pd.DataFrame({"ticker": sorted(frame["ticker"].unique())})
    names = mode_by_ticker(frame, "name")
    elig = tickers.assign(
        name=tickers["ticker"].map(names),
        market_at_collection=tickers["ticker"].map(mode_by_ticker(frame, "market")),
        closing_month=tickers["ticker"].map(mode_by_ticker(frame, "closing_month")).astype("int8"),
    )
    first_date = pd.Series(pd.NaT, index=elig["ticker"], dtype="datetime64[ns]")
    if first_price is not None:
        first_date = first_price.set_index("ticker")["first_price_date"].reindex(elig["ticker"])
    elig["has_daily_price"] = first_date.notna().to_numpy()
    has_core = frame[LEVELS].notna().any(axis=1).groupby(frame["ticker"]).any()
    elig["has_core_financials"] = elig["ticker"].map(has_core).to_numpy()
    value_columns = [c for c in frame.columns if c not in NON_VALUE]
    has_any = frame[value_columns].notna().any(axis=1).groupby(frame["ticker"]).any()
    elig["has_any_quarterly_value"] = elig["ticker"].map(has_any).to_numpy()
    ebitda_only = ~elig["has_core_financials"] & elig["has_any_quarterly_value"]
    ofs_only = np.array([
        (not has) and bool(fs_sets) and fs_sets.get(t) == {"OFS"} for t, has in zip(elig["ticker"], elig["has_core_financials"])
    ], dtype=bool)
    elig["spac_candidate"] = elig["name"].str.contains(SPAC_PATTERN, regex=True).to_numpy()
    elig["reit_candidate"] = (elig["name"].str.contains(REIT_PATTERN) & ~elig["name"].str.contains(REIT_EXCLUDE, regex=True)).to_numpy()
    elig["non_december_fye"] = elig["closing_month"].ne(12).to_numpy()
    after_2023 = (first_date > pd.Timestamp(f"{DEV_LAST_FISCAL_YEAR}-12-31")).to_numpy()
    elig["financial_gap_reason"] = np.select(
        [elig["has_core_financials"], ofs_only, elig["spac_candidate"], after_2023, ebitda_only],
        ["has_core_financials", "ofs_only_in_dart", "spac_name", "first_price_after_2023", "ebitda_only"], "unexplained")
    elig["needs_separate_fs"] = ofs_only
    elig["financial_sector_status"] = "unclassified"
    elig["eligibility_market_data"] = np.where(elig["has_daily_price"], "eligible", "ineligible_no_daily_price")
    elig["eligibility_financial"] = np.select(
        [~elig["has_core_financials"], elig["spac_candidate"] | elig["reit_candidate"], elig["non_december_fye"]],
        ["ineligible_no_financials", "exclude_candidate_spac_reit", "conditional_non_december"], "eligible")
    columns = ["ticker", "name", "market_at_collection", "has_daily_price", "has_any_quarterly_value", "has_core_financials", "financial_gap_reason",
               "needs_separate_fs", "spac_candidate", "reit_candidate", "non_december_fye", "closing_month",
               "financial_sector_status", "eligibility_market_data", "eligibility_financial"]
    return elig[columns]


def all_null_columns(frame):
    return [c for c in frame.columns if c not in NON_VALUE and frame[c].isna().all()]


def missing_causes(frame, validity):
    """Decompose NaN cells of every value column: all-period null, then fin_window cause."""
    rows = []
    split = validity["split"]
    window = validity["fin_window"].astype(str)
    null_columns = set(all_null_columns(frame))
    for column in [c for c in frame.columns if c not in NON_VALUE]:
        nan = frame[column].isna()
        name = REVERSE.get(column, column)
        for scope in ("all", "development", "holdout"):
            in_scope = np.ones(len(frame), bool) if scope == "all" else split.eq(scope).to_numpy()
            if column in null_columns:
                rows.append((name, "all_period_null", scope, int((nan & in_scope).sum())))
                continue
            for cause in ("no_financials", "before_first", "after_last", "within"):
                rows.append((name, cause, scope, int((nan & in_scope & window.eq(cause)).sum())))
    return pd.DataFrame(rows, columns=["variable", "cause", "scope", "value"])


def row_sets(frame, validity, first_price, counts=None):
    """Boolean row sets for the coverage tables.

    `after_price` is the proxy 'December closing and quarter end >= first positive close'. `price_observed`/`traded` use
    calendar-quarter day counts for December-closing rows (fiscal quarter = calendar quarter); without `counts` they fall back to the proxy.
    """
    core = frame[LEVELS].notna().any(axis=1).to_numpy()
    december = frame["closing_month"].eq(12).to_numpy()
    after = december & np.asarray(quarter_end(frame) >= first_price_dates(frame, first_price))
    n_valid = sum(validity[f"{name}_status"].eq("valid").to_numpy().astype(int) for name in MULTIPLES)
    if counts is None:
        observed, traded = after, after
    else:
        merged = frame[KEY].merge(counts, how="left", on=KEY)
        observed = december & (merged["price_days"].fillna(0).to_numpy() >= 1)
        traded = december & (merged["traded_days"].fillna(0).to_numpy() >= 1)
    return {"core": core, "december": december, "after_price": after, "before_price": december & ~after,
            "price_observed": observed, "traded": traded, "n_valid": n_valid}


def exclusive_partition(sets):
    core, nv = sets["core"], sets["n_valid"]
    parts = {
        "all_three_valid": nv == 3,
        "partial_multiple_valid": (nv >= 1) & (nv < 3),
        "no_multiple_valid_core_present": (nv == 0) & core,
        "market_only": (nv == 0) & ~core & sets["december"] & sets["price_observed"],
        "no_market_no_core": (nv == 0) & ~core & sets["december"] & ~sets["price_observed"],
        "non_december_no_core": (nv == 0) & ~core & ~sets["december"],
    }
    if not (np.vstack(list(parts.values())).sum(axis=0) == 1).all():
        raise AssertionError("Exclusive row partition does not cover every row exactly once")
    return parts


def sample_coverage(frame, validity, first_price, counts=None):
    """Coverage sections as (section, metric, scope, value, unit, note) tuples. Existing flags are reused; nothing is dropped."""
    sets = row_sets(frame, validity, first_price, counts)
    core, nv, december, after = sets["core"], sets["n_valid"], sets["december"], sets["after_price"]
    observed, traded = sets["price_observed"], sets["traded"]
    split = validity["split"].to_numpy()
    scopes = {"all": np.ones(len(frame), bool), "development": split == "development", "holdout": split == "holdout"}
    ticker = frame["ticker"].to_numpy()
    rows = []
    grid = "분모=해당 구간 전체 격자 행"
    overlap = "상호배타 분해와 별개이며 다른 metric과 행이 겹칠 수 있음"
    defs = {
        "any_multiple_valid": (nv >= 1, "PER, PBR, PSR 중 하나 이상 valid. " + overlap),
        "all_three_valid": (nv == 3, "세 배수 모두 valid. " + overlap),
        "core_any_present": (core, "핵심 재무 6개 중 하나 이상 값 있음. " + overlap),
        "no_multiple_valid_but_core_present": ((nv == 0) & core, "세 배수 모두 valid 아님 & 핵심 재무 있음. " + overlap),
        "market_only": (~core & december & observed, "핵심 재무 없음 & 12월 결산 & 해당 달력 분기에 종가>0 일수>=1(price_observed). 실제 상장기간 아님. " + overlap),
        "market_only_traded": (~core & december & traded, "market_only 중 해당 분기에 종가>0 & 거래량>0 일수>=1. 거래 가능 여부는 거래량>0 대리 기준이며 거래정지 자료 없음. " + overlap),
        "market_only_price_without_volume": (~core & december & observed & ~traded, "market_only 중 거래량>0 일수 0(거래정지 중 직전 종가 유지로 추정, 확인 불가). " + overlap),
        "market_only_non_december_unverified": (~core & ~december, "핵심 재무 없음 & 비12월 결산(분기말 정렬 미검증). " + overlap),
        "no_market_no_core": (~core & december & ~observed, "핵심 재무 없음 & 12월 결산 & 해당 분기 가격 미관측. 실제 상장기간 아님. " + overlap),
        "ref_first_price|market_only": (~core & after, "대리 기준: 핵심 재무 없음 & 12월 결산 & 분기말>=종목 첫 양수 종가일. " + overlap),
        "ref_first_price|no_market_no_core": (~core & december & ~after, "대리 기준: 핵심 재무 없음 & 12월 결산 & 분기말<첫 양수 종가일. " + overlap),
        "ref_difference|after_first_price_but_not_price_observed": (~core & after & ~observed, "두 기준의 차이: 핵심 재무 없음, 첫 종가일 이후이나 해당 분기 가격 미관측(상장폐지, 거래정지, 종료 가능성은 추정, 자료 없음). " + overlap),
    }
    exclusive = {name: (mask, "상호배타 분해(합=전체 행, 우선순위 all_three_valid > partial > core_present > market_only > no_market_no_core > non_december_no_core)")
                 for name, mask in exclusive_partition(sets).items()}
    for prefix, group in (("", defs), ("exclusive|", exclusive)):
        for name, (mask, note) in group.items():
            for scope, in_scope in scopes.items():
                hit = mask & in_scope
                rows.append(("sample_coverage", f"{prefix}{name}_rows", scope, int(hit.sum()), "rows", note))
                rows.append(("sample_coverage", f"{prefix}{name}_tickers", scope, int(pd.Series(ticker[hit]).nunique()), "tickers", note))
                rows.append(("sample_coverage", f"{prefix}{name}_row_share", scope, float(hit.sum() / in_scope.sum()), "ratio", f"{grid}. {note}"))
    year = frame["fiscal_year"].to_numpy()
    for fy in sorted(set(year)):
        in_year = year == fy
        grid_rows, price_rows = int(in_year.sum()), int((in_year & after).sum())
        core_rows, core_after = int((in_year & core).sum()), int((in_year & core & after).sum())
        obs_rows, core_obs = int((in_year & observed).sum()), int((in_year & core & observed).sum())
        note_a = "분모=전체 격자 행(종목 x 4분기)"
        note_b = "분모=12월 결산 & 분기말>=첫 양수 종가일 행(대리 기준, 실제 상장기간 아님: 상장일, 상장폐지, 거래정지 자료 없음)"
        note_c = "분모=12월 결산 & 해당 분기 가격 관측 행(price_observed, 실제 상장기간 아님: 상장일, 상장폐지, 거래정지 자료 없음)"
        for metric, value, unit, note in (
            ("core_any_present_rows", core_rows, "rows", note_a), ("grid_rows", grid_rows, "rows", note_a),
            ("core_any_present_share_of_grid", core_rows / grid_rows, "ratio", note_a),
            ("after_price_rows", price_rows, "rows", note_b), ("core_any_present_in_after_price_rows", core_after, "rows", note_b),
            ("core_any_present_share_of_after_price", core_after / price_rows if price_rows else float("nan"), "ratio", note_b),
            ("price_observed_rows", obs_rows, "rows", note_c), ("core_any_present_in_price_observed_rows", core_obs, "rows", note_c),
            ("core_any_present_share_of_price_observed", core_obs / obs_rows if obs_rows else float("nan"), "ratio", note_c)):
            rows.append(("coverage_by_year", f"fy{fy}_{metric}", "all", value, unit, note))
    for label, basis, note_basis in (("", after, "가격 관측 이후(첫 양수 종가일 이후, 대리 기준)"), ("price_observed_", observed, "해당 분기 가격 관측(price_observed)")):
        per_ticker = pd.DataFrame({"ticker": ticker, "after": basis, "core_after": core & basis}).groupby("ticker").sum()
        per_ticker = per_ticker[per_ticker["after"] > 0]
        rate = per_ticker["core_after"] / per_ticker["after"]
        note = (f"대상=12월 결산 & {note_basis} 행이 1개 이상인 종목. 관측률=핵심 재무 있는 행 / 해당 행. "
                "실제 상장기간 아님(상장일, 상장폐지, 거래정지 자료 없음)")
        rows.append(("ticker_coverage_distribution", f"{label}tickers", "all", int(len(rate)), "tickers", note))
        for name, q in (("min", 0), ("p10", .1), ("p25", .25), ("median", .5), ("p75", .75), ("p90", .9), ("max", 1)):
            rows.append(("ticker_coverage_distribution", f"{label}observation_rate_{name}", "all", float(np.quantile(rate, q)), "ratio", note))
        rows.append(("ticker_coverage_distribution", f"{label}tickers_rate_0", "all", int((rate == 0).sum()), "tickers", note))
        rows.append(("ticker_coverage_distribution", f"{label}tickers_rate_100pct", "all", int((rate == 1).sum()), "tickers", note))
    rows += valid_vs_invalid_profile(frame, validity, sets)
    return rows


def valid_vs_invalid_profile(frame, validity, sets):
    """Development-period descriptive profile of rows with all three multiples valid vs the rest (core financials present only)."""
    base = validity["split"].eq("development").to_numpy() & sets["core"]
    all_valid = sets["n_valid"] == 3
    groups = {"all_three_valid": base & all_valid, "not_all_three_valid": base & ~all_valid}
    out = []
    note0 = "개발기간(회계연도 2023 이하) & 핵심 재무 있는 행만. 선택편향 가능성을 보여주는 기술통계이며 편향의 발생이나 크기를 확정하지 않음. 검정 아님"
    for name, mask in groups.items():
        sub = frame[mask]
        stats = (
            ("rows", len(sub), "rows", ""), ("tickers", sub["ticker"].nunique(), "tickers", ""),
            ("assets_median", sub["assets"].median(), "KRW thousand", "분모 없음, 총자산 있는 행 기준 중앙값"),
            ("sales_median", sub["sales"].median(), "KRW thousand", "매출액 있는 행 기준 중앙값"),
            ("net_income_negative_share", (sub["net_income"] < 0).sum() / max(sub["net_income"].notna().sum(), 1), "ratio", "분모=당기순이익 있는 행"),
            ("operating_income_negative_share", (sub["operating_income"] < 0).sum() / max(sub["operating_income"].notna().sum(), 1), "ratio", "분모=영업이익 있는 행"),
            ("equity_nonpositive_share", (sub["equity"] <= 0).sum() / max(sub["equity"].notna().sum(), 1), "ratio", "분모=총자본 있는 행"),
            ("debt_ratio_median", sub["debt_ratio_pct"].median(), "%", "부채비율 있는 행 기준 중앙값"),
            ("negative_sales_share", (sub["sales"] < 0).sum() / max(sub["sales"].notna().sum(), 1), "ratio", "분모=매출액 있는 행"),
        )
        for metric, value, unit, note in stats:
            out.append(("valid_vs_invalid_profile", f"{name}|{metric}", "development", float(value) if unit not in ("rows", "tickers") else int(value), unit, f"{note}. {note0}".strip(". ")))
    invalid = groups["not_all_three_valid"]
    note = "not_all_three_valid 행 중 배수별 상태 해당 행 수. 한 행이 여러 사유에 중복 포함될 수 있음. " + note0
    causes = {"missing": ["missing"], "negative_denominator": ["negative_denominator"], "zero_denominator": ["zero_denominator"],
              "zero_value_causes": ["zero_before_first_price", "zero_non_december_unverified", "zero_within_price_period"],
              "denominator_missing": ["denominator_missing"], "negative_multiple": ["negative_multiple"]}
    for name in MULTIPLES:
        status = validity[f"{name}_status"].astype(str)
        for cause, values in causes.items():
            out.append(("valid_vs_invalid_profile", f"not_all_three_valid|{name}_{cause}", "development", int((invalid & status.isin(values).to_numpy()).sum()), "rows", note))
    return out


def extreme_breakdown(frame, validity, thresholds):
    """Extreme flags split by multiple sign and by status. Flag logic: |multiple| > development p99 of positive multiples; no lower tail."""
    split = validity["split"].to_numpy()
    note = ("플래그=|배수|>임계값(개발기간 분모>0 & 배수>0 행의 99분위수, 절댓값 기준이라 음수 배수도 표시). "
            "하측(0에 가까운 양수)은 탐지하지 않음. 한 행은 부호별과 상태별 중 각각 하나에만 속함")
    rows = []
    for name, (multiple, _) in MULTIPLES.items():
        flag = validity[f"{name}_extreme_review"].to_numpy()
        value = frame[multiple].to_numpy(float)
        status = validity[f"{name}_status"].astype(str).to_numpy()
        for scope, in_scope in (("all", np.ones(len(frame), bool)), ("development", split == "development"), ("holdout", split == "holdout")):
            with np.errstate(invalid="ignore"):
                rows.append(("extreme_flags_breakdown", f"{name}_extreme_positive", scope, int((flag & in_scope & (value > 0)).sum()), "rows", note))
                rows.append(("extreme_flags_breakdown", f"{name}_extreme_negative", scope, int((flag & in_scope & (value < 0)).sum()), "rows", note))
            for state in STATUS_DEFS["multiple"]:
                rows.append(("extreme_flags_breakdown", f"{name}_extreme|status={state}", scope, int((flag & in_scope & (status == state)).sum()), "rows", note))
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def readme_hashes(readme_path):
    text = Path(readme_path).read_text(encoding="utf-8")
    return {name: digest for name, digest in re.findall(r"`(daily|quarterly)\.parquet`.*?`([0-9a-f]{64})`", text)}


def regression_02(quarterly_path, summary_path):
    frame = pd.read_parquet(quarterly_path, columns=list(QUARTERLY))
    features = quarterly_features(frame)
    now = {
        "quarterly_rows": len(features),
        "sales_yoy_present": int(features["sales_yoy"].count()),
        "op_income_change_present": int(features["op_income_yoy_over_prior_assets"].count()),
        "both_changes_present": int(features[["sales_yoy", "op_income_yoy_over_prior_assets"]].notna().all(axis=1).sum()),
    }
    saved = pd.read_csv(summary_path).set_index("metric")["count"]
    return now, {k: int(saved[k]) for k in now}


def _count_rows(section, metric, series, mask_by_scope, categories=None):
    rows = []
    for scope, mask in mask_by_scope.items():
        counts = series[mask].value_counts()
        for value in (categories if categories is not None else counts.index):
            rows.append((section, f"{metric}={value}", scope, int(counts.get(value, 0)), "rows"))
    return rows


def build_summary(frame, validity, elig, thresholds, checks):
    """Long-format summary. `checks` carries values measured outside the frame (daily, DART, hashes, 02 regression)."""
    masks = {"all": pd.Series(True, index=validity.index), "development": validity["split"].eq("development"),
             "holdout": validity["split"].eq("holdout")}
    rows = []
    for scope, mask in masks.items():
        rows.append(("overview", "quarterly_rows", scope, int(mask.sum()), "rows"))
        rows.append(("overview", "tickers", scope, int(validity.loc[mask, "ticker"].nunique()), "tickers"))
    for column, kind in STATUS_COLUMNS.items():
        series = validity[column].astype(str).where(validity[column].notna())
        rows += _count_rows(column, column, series, masks, list(STATUS_DEFS[kind]))
    valid_flags = {
        "per_valid": validity["per_status"].eq("valid"), "pbr_valid": validity["pbr_status"].eq("valid"),
        "psr_valid": validity["psr_status"].eq("valid"), "roe_valid": validity["roe_status"].eq("valid"),
        "roa_valid": validity["roa_status"].eq("valid"),
    }
    valid_flags["per_pbr_psr_all_valid"] = valid_flags["per_valid"] & valid_flags["pbr_valid"] & valid_flags["psr_valid"]
    for name in MULTIPLES:
        valid_flags[f"{name}_valid_not_extreme"] = valid_flags[f"{name}_valid"] & ~validity[f"{name}_extreme_review"]
    valid_flags["operating_income_4q_complete"] = validity["operating_income_4q_complete"].astype(bool)
    valid_flags["ebitda_4q_complete"] = validity["ebitda_4q_complete"].astype(bool)
    for metric, flag in valid_flags.items():
        for scope, mask in masks.items():
            rows.append(("valid_rows", metric, scope, int((flag & mask).sum()), "rows"))
            rows.append(("valid_tickers", metric, scope, int(validity.loc[flag & mask, "ticker"].nunique()), "tickers"))
    for name in MULTIPLES:
        for scope, mask in masks.items():
            rows.append(("extreme_flags", f"{name}_extreme_review", scope, int((validity[f"{name}_extreme_review"] & mask).sum()), "rows"))
    for name, value in thresholds.items():
        rows.append(("threshold", f"{name}_development_p{int(THRESHOLD_QUANTILE * 100)}", "development", float(value), "value"))
    for column in ["financial_gap_reason", "eligibility_financial", "eligibility_market_data", "financial_sector_status"]:
        for value, count in elig[column].value_counts().items():
            rows.append(("eligibility", f"{column}={value}", "all", int(count), "tickers"))
    for column in ["has_daily_price", "has_any_quarterly_value", "has_core_financials", "needs_separate_fs", "spac_candidate", "reit_candidate", "non_december_fye"]:
        rows.append(("eligibility", f"{column}=True", "all", int(elig[column].sum()), "tickers"))
    for record in missing_causes(frame, validity).itertuples():
        rows.append(("missing_cause", f"{record.variable}|{record.cause}", record.scope, record.value, "rows"))
    for metric, (value, unit) in checks.items():
        section = metric.split(":", 1)[0]
        rows.append((section, metric.split(":", 1)[1], "all", value, unit))
    return pd.DataFrame(rows, columns=["section", "metric", "scope", "value", "unit"])


def key_checks(frame):
    letters = frame["ticker"].drop_duplicates()
    periods = frame[["fiscal_year", "fiscal_quarter"]].drop_duplicates()
    per_ticker = frame.groupby("ticker")
    return {
        "key_validation:quarterly_key_missing": (int(frame[KEY].isna().sum().sum()), "rows"),
        "key_validation:quarterly_key_duplicates": (int(frame.duplicated(KEY).sum()), "rows"),
        "key_validation:quarterly_ticker_pattern_violations": (int((~letters.str.match(TICKER_PATTERN)).sum()), "tickers"),
        "key_validation:quarterly_tickers_with_letters": (int(letters.str.contains("[A-Z]", regex=True).sum()), "tickers"),
        "key_validation:quarterly_balanced_grid": (int(len(frame) == letters.size * len(periods)), "flag"),
        "key_validation:quarterly_periods": (len(periods), "value"),
        "key_validation:closing_month_changes_within_ticker": (int((per_ticker["closing_month"].nunique() > 1).sum()), "tickers"),
        "key_validation:name_changes_within_ticker": (int((per_ticker["name"].nunique() > 1).sum()), "tickers"),
    }


def daily_checks(daily_path, quarterly_tickers):
    schema = pq.read_schema(daily_path)
    table = pq.read_table(daily_path, columns=["종목코드"])
    tickers = pd.Series(table["종목코드"].unique().to_pylist())
    is_date = str(schema.field("거래일").type).startswith(("date", "timestamp"))
    return {
        "key_validation:daily_rows": (pq.ParquetFile(daily_path).metadata.num_rows, "rows"),
        "key_validation:daily_tickers": (int(tickers.size), "tickers"),
        "key_validation:daily_date_is_date_type": (int(is_date), "flag"),
        "key_validation:daily_ticker_pattern_violations": (int((~tickers.str.match(TICKER_PATTERN)).sum()), "tickers"),
        "key_validation:daily_quarterly_ticker_sets_equal": (int(set(tickers) == set(quarterly_tickers)), "flag"),
    }


def column_stats(path):
    """(name, arrow type, rows, non-null rows) per column without loading the whole file."""
    parquet = pq.ParquetFile(path)
    stats = {}
    for name in parquet.schema_arrow.names:
        column = pq.read_table(path, columns=[name])[name]
        nan = pc.sum(pc.is_nan(column)).as_py() or 0 if str(column.type) == "double" else 0
        stats[name] = (len(column) - column.null_count - nan, len(column))
    return stats


# ---- reference tables -------------------------------------------------------------------------------------------
QUARTERLY_META = {
    # source_name: (english_name, unit, value_type, usability, reason, status_column)
    "종목코드": ("ticker", "string", "key", "use", "6자리 문자열 유지(영문 포함 종목 있음), 숫자 변환 금지", ""),
    "종목명": ("name", "string", "key", "use", "종목별 1개, 식별용", ""),
    "시장": ("market", "string", "key", "conditional", "수집 시점 스냅샷이라 시점별 시장 분류 아님(Q06)", ""),
    "회계연도": ("fiscal_year", "year", "key", "use", "분기 키", ""),
    "회계분기": ("fiscal_quarter", "quarter", "key", "use", "분기 키, 1–4", ""),
    "결산월": ("closing_month", "month", "key", "conditional", "수집 시점 스냅샷이라 결산월 변경 이력 탐지 불가", ""),
    "PBR(배)": ("pbr", "x", "multiple_x", "conditional", "0은 가격 부재 자리표시 가능, 분모 BPS 부호 확인 필요", "pbr_status"),
    "PCR(배)": ("pcr", "x", "multiple_x", "needs_external_data", "전 기간 null, 대체 산출 또는 재수집 필요", ""),
    "PER(배)": ("per", "x", "multiple_x", "conditional", "분모 EPS 0 또는 음수 행은 해석 불가", "per_status"),
    "PSR(배)": ("psr", "x", "multiple_x", "conditional", "0은 가격 부재 자리표시 가능, 분모 SPS 부호 확인 필요", "psr_status"),
    "시가총액/EBITDA(직전4분기)(배)": ("mktcap_ebitda_4q", "x", "multiple_x", "conditional", "분모 EBITDA 부호와 정의 미검증, 상태 열 미제공", ""),
    "시가총액/영업이익(직전4분기)(배)": ("mktcap_op_income_4q", "x", "multiple_x", "conditional", "분모 영업이익 부호 미검증, 상태 열 미제공", ""),
    "EV/EBITDA(배)": ("ev_ebitda", "x", "multiple_x", "conditional", "EV 정의와 분모 부호 미검증, 상태 열 미제공", ""),
    "EPS(원)": ("eps", "KRW", "per_share_krw", "conditional", "반올림된 0 또는 극소 분모 행 존재", "per_status"),
    "BPS(원)": ("bps", "KRW", "per_share_krw", "conditional", "자본잠식 음수 행 존재", "pbr_status"),
    "SPS(원)": ("sps", "KRW", "per_share_krw", "conditional", "음수 매출 행 존재", "psr_status"),
    "CFPS(원)": ("cfps", "KRW", "per_share_krw", "needs_external_data", "전 기간 null, 대체 산출 또는 재수집 필요", ""),
    "EBITDAPS(원)": ("ebitdaps", "KRW", "per_share_krw", "conditional", "EBITDA 정의 미확인", ""),
    "EBITDA(천원)": ("ebitda", "KRW thousand", "level_krw_thousand", "conditional", "EBITDA만 있는 종목 존재, 정의 미확인", ""),
    "당기순이익률(%)": ("net_margin_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로(비율 아님), 매출 0 이하 행은 해석 불가", ""),
    "영업이익률(%)": ("operating_margin_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로(비율 아님), 매출 0 이하 행은 해석 불가", ""),
    "매출총이익률(%)": ("gross_margin_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로(비율 아님), 매출 0 이하 행은 해석 불가", ""),
    "ROA(영업이익)(%)": ("roa_pct", "%", "ratio_pct", "conditional", "직전 4분기 영업이익 기준, 총자산 t와 t-4 확인", "roa_status"),
    "ROE(당기순이익)(%)": ("roe_pct", "%", "ratio_pct", "conditional", "직전 4분기 순이익 기준, 음수 자본에 손실이 겹치면 양수 ROE", "roe_status"),
    "자본금영업이익률(%)": ("op_income_to_capital_pct", "%", "ratio_pct", "needs_external_data", "전 기간 null", ""),
    "타인자본비율(%)": ("other_capital_ratio_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로, 자본 0 이하 행은 해석 불가", ""),
    "자기자본비율(%)": ("equity_ratio_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로, 자본 0 이하 행은 해석 불가", ""),
    "차입금의존도(%)": ("borrowing_dependence_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로, 차입금 정의 미확인", ""),
    "부채비율(%)": ("debt_ratio_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로, 자본 0 이하 행은 해석 불가", ""),
    "총자산/총자본(%)": ("assets_to_equity_pct", "%", "ratio_pct", "conditional", "퍼센트 값 그대로, 자본 0 이하 행은 해석 불가", ""),
    "매출액(천원)": ("sales", "KRW thousand", "level_krw_thousand", "conditional", "음수 매출 행은 OpenDART 대조 상태 확인", "sales_negative_review"),
    "영업이익(천원)": ("operating_income", "KRW thousand", "level_krw_thousand", "use", "수준 재무, 공시 이용 가능일 결합 전", ""),
    "당기순이익(천원)": ("net_income", "KRW thousand", "level_krw_thousand", "use", "수준 재무, 공시 이용 가능일 결합 전", ""),
    "총자산(천원)": ("assets", "KRW thousand", "level_krw_thousand", "use", "수준 재무, 공시 이용 가능일 결합 전", ""),
    "총부채(천원)": ("debt", "KRW thousand", "level_krw_thousand", "use", "수준 재무, 공시 이용 가능일 결합 전", ""),
    "총자본(천원)": ("equity", "KRW thousand", "level_krw_thousand", "conditional", "음수 자본 행 존재, ROE와 PBR 해석 주의", "roe_status"),
    "CEPS(원·공급자 원항목)": ("ceps", "KRW", "per_share_krw", "conditional", "공급자 원항목, 정의 미확인", ""),
    "P/CE(배·공급자 원항목)": ("p_ce", "x", "multiple_x", "conditional", "공급자 원항목, 정의 미확인", ""),
    "자본금(천원)": ("capital_stock", "KRW thousand", "level_krw_thousand", "conditional", "보통주 자본금 여부 등 정의 미확인", ""),
    "EBITDA(TTM)(천원)": ("ebitda_ttm", "KRW thousand", "level_krw_thousand", "conditional", "원본 그대로 보존. 제공값 관측 회계연도 영업이익 2023–2026, EBITDA 2021–2026으로 개발기간 비교 가능 행이 적음. 공시 시점 검증 전 예측 입력 사용 금지, 제공값과 직접 합 중 최종 선택은 이번 단계에서 미확정", "ebitda_ttm_check"),
    "영업이익(TTM)(천원)": ("operating_income_ttm", "KRW thousand", "level_krw_thousand", "conditional", "원본 그대로 보존. 제공값 관측 회계연도 영업이익 2023–2026, EBITDA 2021–2026으로 개발기간 비교 가능 행이 적음. 공시 시점 검증 전 예측 입력 사용 금지, 제공값과 직접 합 중 최종 선택은 이번 단계에서 미확정", "operating_income_ttm_check"),
}
DAILY_META = {
    "거래일": ("date", "date", "key", "use", "일별 키", ""),
    "종목코드": ("ticker", "string", "key", "use", "6자리 문자열 유지", ""),
    "종목명": ("name", "string", "key", "use", "식별용", ""),
    "시장": ("market", "string", "key", "conditional", "수집 시점 스냅샷", ""),
    "PBR(배)": ("pbr", "x", "multiple_x", "conditional", "0은 가격 부재 자리표시 가능, 일별 상태 열은 이번 단계 범위 밖", ""),
    "PCR(배)": ("pcr", "x", "multiple_x", "conditional", "일별 상태 열은 이번 단계 범위 밖", ""),
    "PER(배)": ("per", "x", "multiple_x", "conditional", "일별 상태 열은 이번 단계 범위 밖", ""),
    "PSR(배)": ("psr", "x", "multiple_x", "conditional", "일별 상태 열은 이번 단계 범위 밖", ""),
    "시가총액/EBITDA(직전4분기)(배)": ("mktcap_ebitda_4q", "x", "multiple_x", "needs_external_data", "전 기간 null(분기 파일의 같은 이름 열과 다름)", ""),
    "시가총액/영업이익(직전4분기)(배)": ("mktcap_op_income_4q", "x", "multiple_x", "needs_external_data", "전 기간 null(분기 파일의 같은 이름 열과 다름)", ""),
    "EV/EBITDA(배)": ("ev_ebitda", "x", "multiple_x", "needs_external_data", "전 기간 null(분기 파일의 같은 이름 열과 다름)", ""),
    "기준가(원)": ("base_price", "KRW", "price_krw", "conditional", "수정주가와 기업행위 처리 미확인(Q09)", ""),
    "시가(원)": ("open", "KRW", "price_krw", "conditional", "수정주가와 기업행위 처리 미확인(Q09)", ""),
    "종가(원)": ("close", "KRW", "price_krw", "conditional", "수정주가와 기업행위 처리 미확인(Q09)", ""),
    "거래량(주)": ("volume", "shares", "volume_shares", "conditional", "거래정지와 0 거래량 구분 필요", ""),
    "시가총액(상장예정주식수 포함)(백만원)": ("market_cap_million", "KRW million", "market_cap_krw_million", "conditional", "상장예정주식수 포함 정의", ""),
}


LOOK = "전체 기간 관측을 사용하는 QC 전용 열이라 모델 입력과 과거 투자 시점의 표본 선정(유니버스 구성)에 사용 금지"
VALIDITY_META = {
    "ticker": ("key", "use", "키"), "fiscal_year": ("key", "use", "키"), "fiscal_quarter": ("key", "use", "키"),
    "split": ("key", "use", "회계연도 규칙으로만 결정"),
    "fin_window": ("status_category", "qc_only_lookahead", f"종목별 첫, 마지막 관측 분기를 사용. {LOOK}"),
    "per_status": ("status_category", "qc_only_lookahead", f"0값 원인 판정이 미래 첫 양수 종가일을 사용. {LOOK}"),
    "pbr_status": ("status_category", "qc_only_lookahead", f"0값 원인 판정이 미래 첫 양수 종가일을 사용. {LOOK}"),
    "psr_status": ("status_category", "qc_only_lookahead", f"0값 원인 판정이 미래 첫 양수 종가일을 사용. {LOOK}"),
    "per_extreme_review": ("flag_bool", "qc_only_lookahead", f"임계값이 개발기간 전체 분위수라 개발기간 내부 시점에도 이후 정보 포함. {LOOK}"),
    "pbr_extreme_review": ("flag_bool", "qc_only_lookahead", f"임계값이 개발기간 전체 분위수라 개발기간 내부 시점에도 이후 정보 포함. {LOOK}"),
    "psr_extreme_review": ("flag_bool", "qc_only_lookahead", f"임계값이 개발기간 전체 분위수라 개발기간 내부 시점에도 이후 정보 포함. {LOOK}"),
    "roe_status": ("status_category", "conditional", "t와 t-4 총자본만 사용하나 공시 시점 미결합"),
    "roa_status": ("status_category", "conditional", "t와 t-4 총자산만 사용하나 공시 시점 미결합"),
    "sales_negative_review": ("status_category", "qc_only_lookahead", f"2026년 수집 OpenDART 대조(정정 공시 포함 가능). {LOOK}"),
    "operating_income_4q_complete": ("flag_bool", "conditional", "t-3~t 분기만 사용하나 공시 시점 미결합"),
    "ebitda_4q_complete": ("flag_bool", "conditional", "t-3~t 분기만 사용하나 공시 시점 미결합"),
    "ttm_period_unverified": ("flag_bool", "conditional", "종목별 결산월(수집 시점 스냅샷) 기준"),
    "operating_income_ttm_check": ("status_category", "conditional", "제공 TTM과 직접 합 비교, 공시 시점 검증 전 모델 입력 금지"),
    "ebitda_ttm_check": ("status_category", "conditional", "제공 TTM과 직접 합 비교, 공시 시점 검증 전 모델 입력 금지"),
}
ELIGIBILITY_META = {
    "ticker": ("key", "use", "키"),
    "name": ("key", "conditional", "수집 시점 종목명 스냅샷, 식별용"),
    "market_at_collection": ("key", "conditional", "수집 시점 시장 스냅샷, 시점별 시장 분류 아님"),
    "has_daily_price": ("flag_bool", "qc_only_lookahead", f"전체 기간 일별 종가를 사용. {LOOK}"),
    "has_any_quarterly_value": ("flag_bool", "qc_only_lookahead", f"전체 기간 분기 값을 사용. {LOOK}"),
    "has_core_financials": ("flag_bool", "qc_only_lookahead", f"전체 기간 분기 값을 사용. {LOOK}"),
    "financial_gap_reason": ("status_category", "qc_only_lookahead", f"전체 기간 관측과 2026년 수집 DART를 사용. {LOOK}"),
    "needs_separate_fs": ("flag_bool", "qc_only_lookahead", f"전체 기간 관측과 2026년 수집 DART를 사용. {LOOK}"),
    "spac_candidate": ("flag_bool", "conditional", "수집 시점 종목명 스냅샷 기반 후보 플래그, 상장 당시 명칭과 다를 수 있음"),
    "reit_candidate": ("flag_bool", "conditional", "수집 시점 종목명 스냅샷 기반 후보 플래그, 상장 당시 명칭과 다를 수 있음"),
    "non_december_fye": ("flag_bool", "conditional", "수집 시점 결산월 스냅샷 기준"),
    "closing_month": ("key", "conditional", "수집 시점 결산월 스냅샷, 변경 이력 탐지 불가"),
    "financial_sector_status": ("status_category", "needs_external_data", "전 종목 unclassified, 공식 업종 분류 필요"),
    "eligibility_market_data": ("status_category", "qc_only_lookahead", f"전체 기간 일별 종가를 사용. {LOOK}"),
    "eligibility_financial": ("status_category", "qc_only_lookahead", f"전체 기간 관측을 사용. {LOOK}"),
}


def variable_usability(quarterly_stats, daily_stats, validity=None, elig=None):
    rows = []
    for dataset, stats, meta in (("quarterly", quarterly_stats, QUARTERLY_META), ("daily", daily_stats, DAILY_META)):
        for source, (nonnull, total) in stats.items():
            english, unit, value_type, usability, reason, status = meta[source]
            all_null = nonnull == 0
            if all_null and usability != "needs_external_data":
                usability, reason = "needs_external_data", f"전 기간 null. {reason}"
            rows.append((dataset, source, english, unit, value_type, nonnull, all_null, usability, reason, status))
    reason = "공시 시점(available_on) 검증 전 예측 입력 사용 금지, 제공값과 직접 합 중 최종 선택은 이번 단계에서 미확정"
    if validity is not None:
        for column, provided in (("operating_income_ttm_sum4", "operating_income_ttm_check"), ("ebitda_ttm_sum4", "ebitda_ttm_check")):
            nonnull = int(validity[column].notna().sum())
            rows.append(("quarterly_validity", column, column, "KRW thousand", "level_krw_thousand", nonnull, nonnull == 0,
                         "conditional", reason, provided))
        for dataset, table, meta in (("quarterly_validity", validity, VALIDITY_META), ("ticker_eligibility", elig, ELIGIBILITY_META)):
            if table is None:
                continue
            for column, (value_type, usability, why) in meta.items():
                nonnull = int(table[column].notna().sum())
                rows.append((dataset, column, column, "flag" if value_type == "flag_bool" else "category" if value_type != "key" else "key",
                             value_type, nonnull, nonnull == 0, usability, why, ""))
    return pd.DataFrame(rows, columns=["dataset", "source_name", "english_name", "unit", "value_type", "nonnull_rows",
                                       "all_period_null", "usability", "reason", "status_column"])


def preprocessing_rules(thresholds, lookup):
    def threshold(name):
        return thresholds.get(name, float("nan"))

    def multiple_rule(rule_id, name, label, denominator, problem, hypothesis):
        return (rule_id, f"{label} 상태와 극단값 플래그", problem,
                f"배수와 분모({denominator})로 {name}_status 부여. 배수 0은 원인별로 구분. 극단값은 상태와 별도의 {name}_extreme_review 플래그. 원본 값은 저장, 수정하지 않음",
                f"0 또는 음수 분모 행에서 배수를 해석하면 의미가 바뀜. 임계값은 개발기간에서만 추정, 양의 분포 상측(99분위수)에서 산출. 하측(0에 가까운 양수 배수)은 탐지하지 않음: 작은 양수 배수는 저평가 등 경제적 의미가 있고 극소 분모 문제는 큰 배수로 나타나며 하측 자료오류를 판단할 근거가 없음. 음수 배수는 분모 음수 상태로 이미 구분. 추정 원인: {hypothesis}",
                f"우선순위 missing: 배수 NaN > denominator_missing: 분모 NaN > zero_denominator: 분모=0 > negative_denominator: 분모<0 > "
                f"[분모>0 & 배수=0] zero_before_first_price: 12월 결산 & 분기말일<종목 첫 양수 종가일, zero_non_december_unverified: 비12월 결산, zero_within_price_period: 그 외 > "
                f"negative_multiple: 분모>0 & 배수<0 > valid: 나머지. {name}_extreme_review: 배수 notna & |배수|>임계값(개발기간 분모>0 & 배수>0 행의 99분위수, 절댓값 기준이라 음수 배수도 표시)",
                f"preprocessing_summary.csv section={name}_status, extreme_flags",
                "순위변환, winsorize, 로그 변환은 연구 목적 확정 후 결정. 0값 원인은 추정이며 확정 아님. 하측 극단값 미탐지, 음수 배수는 절댓값 기준으로 상측 임계값에 표시됨", threshold(name), "임계값은 개발기간 산출, 상태와 플래그는 전체 적용")

    return pd.DataFrame([
        ("R01", "식별키와 종목코드", "종목코드 앞자리 0과 영문 포함 코드가 숫자 변환으로 훼손될 수 있음",
         "종목코드를 문자열로 유지하고 키 결측, 중복, 6자리 패턴을 검증", "코드 훼손은 결합 오류로 이어짐",
         "ticker 키 결측 0, 중복 0, 패턴 [0-9A-Z]{6}", "preprocessing_summary.csv section=key_validation",
         "시점별 상장 종목 집합은 확인 불가", np.nan, "전체 적용"),
        ("R02", "원본 보존", "행 삭제나 대체는 표본 구성과 미래정보 위험을 만듦",
         "행을 삭제하지 않고 키와 상태 열만 저장, 평균, 중앙값, ffill, 0 대체 금지", "원인과 금융적 의미 확인 전 일괄 처리를 피함",
         "출력 행 수 = 입력 행 수, 입력 frame 불변", "quarterly_validity.parquet", "원본 열은 키로 조인해 사용", np.nan, "전체 적용"),
        ("R03", "개발·보류 분리", "전체 기간으로 임계값을 정하면 보류기간 정보가 개발에 새어 들어감",
         "split=development(회계연도 2023 이하), holdout(2024 이후), 임계값은 development 행에서만 산출", "변환 규칙은 학습 구간에서만 추정",
         f"fiscal_year<={DEV_LAST_FISCAL_YEAR}", "quarterly_validity.parquet 열 split", "공시 이용 가능일 미결합이라 실제 이용 시점과 다를 수 있음", np.nan, "전체 적용"),
        ("R04", "재무 구간(fin_window)", "재무가 없는 구간의 NaN은 구조적 결측과 내부 결측이 섞여 있음",
         "종목별 핵심 재무(수준 재무 6개: 매출액, 영업이익, 당기순이익, 총자산, 총부채, 총자본) 중 하나라도 있는 첫·마지막 분기로 구간 구분. 종목 열은 has_any_quarterly_value(어떤 분기 값이라도 있음, 품질 점검 C02b의 346 정의)와 has_core_financials(핵심 재무 있음, 미보유 349)로 분리. 차이가 있는 관측은 EBITDA와 EBITDAPS 항목에서 확인했다. 품질 점검 346은 정의가 달라 다를 뿐 오류가 아님", "결측 원인을 분리해야 제외와 보완 대상을 구분함",
         "no_financials, before_first, within, after_last", "preprocessing_summary.csv section=fin_window",
         "before_first, after_last의 실제 원인(상장 전, 미공시, 폐지)은 외부 정보 필요", np.nan, "전체 적용"),
        multiple_rule("R05", "per", "PER", "EPS", "분모 EPS가 0이거나 음수인 행의 PER은 해석 불가", "EPS 0은 반올림된 극소 EPS일 가능성(가설, 미확인)"),
        multiple_rule("R06", "pbr", "PBR", "BPS", "배수 0과 자본잠식 행의 PBR은 해석 불가", "배수 0은 가격 부재 자리표시일 가능성"),
        multiple_rule("R07", "psr", "PSR", "SPS", "배수 0과 음수 매출 행의 PSR은 해석 불가", "배수 0은 가격 부재 자리표시일 가능성"),
        ("R08", "ROE 상태", "제공 ROE는 직전 4분기 순이익 / ((당기말+1년 전 총자본)/2)이며 음수 자본에서 해석이 바뀜",
         "총자본 t와 t-4(같은 종목 전년 동기 키 병합)로 roe_status 부여", "음수 자본에 손실이 겹치면 양수 ROE가 나옴",
         "missing / denominator_unverified: 총자본 t 또는 t-4 NaN / equity_nonpositive: 둘 중 하나 ≤0 / valid",
         "preprocessing_summary.csv section=roe_status", "ROE 재계산은 하지 않음", np.nan, "전체 적용"),
        ("R09", "ROA 상태", "ROA 분모 총자산의 시점별 존재 확인 필요", "총자산 t와 t-4로 roa_status 부여", "분모 미확인 행을 분리",
         "missing / denominator_unverified / assets_nonpositive / valid", "preprocessing_summary.csv section=roa_status",
         "실제 데이터에서 총자산 음수 행은 없어 assets_nonpositive는 테스트로만 보장", np.nan, "전체 적용"),
        ("R10", "음수 매출 DART 대조", "음수 매출이 입력 오류인지 원공시 값인지 모름",
         "매출액<0 행만 OpenDART 매출과 대조(결산월 12는 offset 0, 그 외 0과 -1, CFS 후 OFS, Q1–Q3은 분기 thstrm, Q4는 연간 thstrm − 3분기 누적 add, 단위 /1000)",
         "원공시 값과 일치하면 입력 오류가 아님", "|제공−DART| ≤ max(1000, 0.001×|제공|)", "preprocessing_summary.csv section=sales_negative_review",
         "일치하지 않거나 DART가 없는 행은 원공시 확인 필요. 공통 함수화는 data_quality 수정이 필요해 이번에는 하지 않음", np.nan, "전체 적용"),
        ("R11", "TTM 검증", "제공 TTM은 관측 회계연도가 영업이익 2023–2026, EBITDA 2021–2026뿐이고 정의가 불명확함",
         "같은 종목 키 순서상 연속 4개 회계분기 단독값이 모두 있을 때만 영업이익, EBITDA 각각 직접 합 후보 생성(4분기 완전성 체크도 각각), 제공값은 저장, 수정하지 않음. 비12월 결산 종목은 ttm_period_unverified 플래그", "제공값 보존, 직접 합은 별도 후보, 최종 선택 미확정",
         "|제공−합| ≤ max(1000, 0.001×|제공|)", "preprocessing_summary.csv section=operating_income_ttm_check, ebitda_ttm_check",
         "제공 TTM 관측 기간이 짧아(영업이익 2023–2026, EBITDA 2021–2026) 개발기간 비교 가능 행이 적음. 결산월이 종목별 단일값이라 결산월 변경은 탐지 불가. 공시 시점 검증 전 예측 입력 사용 금지, 최종 선택 미확정", np.nan, "전체 적용"),
        ("R12", "종목 적격성", "재무 없는 종목, 스팩, 리츠, 비12월 결산은 가치평가 기준이 다르거나 정렬 미검증",
         "종목 단위 플래그와 eligibility 분류만 부여하고 제외하지 않음", "행 삭제 없이 후속 분석에서 조건부 제외",
         "우선순위: no_core_financials > spac/reit > non_december > eligible. 스팩 `호스팩|스팩[0-9]|기업인수목적`(명칭 규칙, 단순 `스팩` 포함 매칭의 오탐 1건 아인스팩씨엔에스 제거), 리츠 `리츠`에서 `메리츠|블리츠` 제외(오탐 메리츠금융지주, 블리츠웨이엔터테인먼트, 메리츠제1호스팩, 메리츠제2호스팩 제거, 앞의 둘은 리츠 오탐이고 뒤의 둘은 스팩으로 분류). 종목코드 목록이 아닌 규칙으로 제거. 종목명 전체 목록을 직접 검토. 모두 후보 플래그",
         "ticker_eligibility.parquet", "금융업은 DART 업종코드가 일부 종목에만 있어 unclassified. 후보 플래그는 명칭 기반", np.nan, "전체 적용"),
        ("R13", "재무 공백 사유", "재무 없는 종목의 원인이 섞여 있음",
         "우선순위: has_core_financials > ofs_only_in_dart > spac_name > first_price_after_2023 > ebitda_only > unexplained",
         "추가 확보 대상과 구조적 부재를 구분", "OFS만 있는 종목은 별도재무 확보 대상", "preprocessing_summary.csv section=eligibility",
         "unexplained 종목은 원인 미상", np.nan, "전체 적용"),
    ], columns=["rule_id", "item", "existing_problem", "method", "rationale", "condition", "result_ref", "remaining_issue",
                "threshold_value", "applies_to"])


def pending_tasks():
    columns = ["task_id", "item", "blocked_by", "current_handling", "owner_hint", "related_check_id", "priority",
               "priority_reason", "required_data", "verification_method", "decision_status"]
    rows = [
        ("T03", "공시 접수일 결합", "OpenDART 접수일(rcept_dt)과 정정 공시 시점 결합", "available_on 비어 있음", "전처리 담당", "Q02", 1,
         "예측 입력의 미래정보 누출 방지에 필요한 선행 조건. 분기 재무, TTM, 배수 해석이 모두 이 결합에 의존",
         "OpenDART 공시 목록(rcept_no, rcept_dt, report_nm), 정정 공시와 정정 전후 값(기존 filings.parquet 범위 확인)",
         "분기별 최초 공시 접수일을 연결하고 분기말~접수일 지연 분포와 정정 건수를 확인. 접수일 이전 거래일에 쓰이는 값이 없는지 점검", "미해결"),
        ("T05", "수정주가(기업행위 조정)", "수정계수와 기업행위 일자", "일별 가격 수정 여부 미확인", "공급자 문의", "Q09", 2,
         "가격 연속성과 수익률, 주당 지표 해석에 영향. 가격 기준 배수의 시점 일관성 확인 전제",
         "공급자 수정주가 여부 회신, 수정계수 또는 기업행위 일자(KRX 또는 DataGuide)",
         "기준가-전일종가 불일치일과 기업행위 일자 대조, 수정 전후 종가 비교", "검토 중"),
        ("T12", "합병", "합병 일자와 존속, 소멸 법인 정보", "미반영. 주당 지표와 재무 연속성 영향 미확인", "데이터 수집 담당", "G04", 2,
         "재무 연속성과 종목 단절에 영향", "합병 공시 목록(OpenDART 주요사항보고서), 합병 기일과 존속 법인",
         "종목별 재무 급변 분기와 합병 일자 대조", "미해결"),
        ("T13", "유상증자", "증자 일자와 신주 수", "미반영. EPS, BPS, SPS 희석 영향 미확인", "데이터 수집 담당", "G04", 2,
         "주당 지표(EPS, BPS, SPS)와 가격 연속성에 영향", "유상증자 결정 공시, 신주 상장일과 발행 주식 수",
         "증자 전후 주당 지표 변화와 총자본 변화 비교", "미해결"),
        ("T14", "감자", "감자 일자와 비율", "미반영. 주당 지표와 가격 연속성 영향 미확인", "데이터 수집 담당", "G04", 2,
         "주당 지표와 가격 연속성에 영향", "감자 결정 공시, 감자 기준일과 비율, 거래정지 기간",
         "감자 전후 가격, 주당 지표 단절 여부 확인", "미해결"),
        ("T06", "상장폐지 종목", "같은 기간 상장폐지 종목 데이터와 폐지 일자", "현재 상장 종목 표본으로 한계 명시", "데이터 수집 담당", "Q01", 3,
         "생존편향이 수익률 결론에 직접 영향", "상장폐지 종목 목록, 폐지일, 폐지 사유, 같은 기간 재무와 시세(KRX 상장 이력)",
         "현재 종목 표본과 전체 상장 이력의 종목 수 비교, 폐지 종목 유무에 따른 결과 차이 확인", "미해결"),
        ("T10", "시점별 시장 분류", "시점별 시장 소속 이력", "수집 시점 시장만 사용", "공급자 문의", "Q06", 3,
         "코스피, 코스닥 이동에 따른 시점별 투자 가능 집합 정의에 필요", "종목별 시장 이전 상장 이력(KRX)",
         "수집 시점 시장과 이력의 불일치 종목 수 확인", "미해결"),
        ("T02", "금융업 공식 업종 분류", "전 종목 업종코드(KRX 또는 DART induty_code)", "전 종목 unclassified", "데이터 수집 담당", "Q07", 4,
         "금융업은 부채, 매출 정의가 달라 가치평가 기준 분리 필요", "KRX 업종 분류 또는 OpenDART company induty_code 전 종목(현재 250종목만 보유)",
         "금융업 코드 종목의 부채비율, 매출 정의 확인 후 제외 또는 별도 처리 검토", "미해결"),
        ("T08", "TTM 제공값 정의", "공급자 TTM 산식과 기간 확인", "제공값은 보존, 직접 합은 별도 후보, 최종 선택 미확정", "공급자 문의", "Q04", 5,
         "제공값 관측 기간이 영업이익 2023–2026, EBITDA 2021–2026으로 짧아 개발기간 비교가 제한됨", "공급자 TTM 산식 문서, 분기 단독값 여부 확인(01 E18 대표 표본 96.5%, 전수 아님)",
         "직접 합과 제공값의 불일치 행 원인 분류, 분기 단독값 전수 확인", "검토 중"),
        ("T04", "비12월 회계기간 정의", "공급자 회계연도 규칙 확인", "conditional_non_december로 표시", "공급자 문의", "Q08", 5,
         "비12월 결산 55종목의 분기 정렬과 TTM 합산 기간 정의에 필요", "공급자 회계연도 라벨 규칙, 종목별 결산월 변경 이력",
         "DART 회계기간과 회계연도 라벨 일치율 확인(01 G06 35/69)", "미해결"),
        ("T01", "별도재무(OFS) 확보", "OpenDART 별도 재무 수집", "ofs_only_in_dart 종목은 재무 없음으로 유지", "데이터 수집 담당", "C06", 6,
         "220종목이 연결재무제표 부재로 수집에서 빠져 있음. 확보해도 연결과 별도의 비교 가능성 확인 필요", "OpenDART 별도 재무제표(fs_div=OFS) 분기별 값과 연결 대비 정의 차이",
         "별도 재무로 분기 항등식, ROE 재현 확인", "검토 중"),
        ("T07", "음수 매출 불일치와 대조 불가 행", "원공시 확인", "dart_mismatch, dart_unavailable 상태로 표시", "전처리 담당", "D_q_매출액<0", 6,
         "해당 행 수가 적어 영향 제한적", "원공시 매출액(사업보고서, 분기보고서 원문)", "불일치 8행, 대조 불가 26행의 원문 수치 대조", "미해결"),
        ("T09", "daily 전 기간 null 3열", "재수집 또는 분기 재무로 대체 산출", "needs_external_data로 분류", "공급자 문의", "Q11", 6,
         "분기 파일에 같은 이름 열이 있어 대체 경로가 있음", "공급자 재수집, 또는 시가총액과 분기 재무 결합(공시 접수일 결합 후)",
         "분기 파일 값과 재산출 값 비교", "보류"),
        ("T11", "극단값 변환 방식", "연구 목적과 모델 확정", "{per,pbr,psr}_extreme_review 플래그만 부여, 변환 없음", "분석 담당", "", 6,
         "연구 목적과 모델 확정 전에는 결정 불가", "연구 목적, 모델 종류", "개발기간 분포에서 변환별 민감도 비교", "보류"),
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(["priority", "task_id"], ignore_index=True)


def scope_view(summary, section):
    """Pivot one summary section to metric x scope for display."""
    part = summary[summary["section"].eq(section)]
    return part.pivot_table(index="metric", columns="scope", values="value", sort=False)[
        [c for c in ("all", "development", "holdout") if c in part["scope"].unique()]]


def run(raw_dir=ROOT / "data/raw", processed_dir=ROOT / "data/processed" / STAGE, tables_dir=ROOT / "outputs" / STAGE / "tables",
        stage02_dir=ROOT / "outputs/02_preprocessing"):
    started = time.time()
    raw_dir, processed_dir, tables_dir = Path(raw_dir), Path(processed_dir), Path(tables_dir)
    quarterly_path, daily_path, dart_dir = raw_dir / "quarterly.parquet", raw_dir / "daily.parquet", raw_dir / "dart"
    hashes_before = {"quarterly": sha256(quarterly_path), "daily": sha256(daily_path)}

    frame = prepare_quarterly(pd.read_parquet(quarterly_path))
    lookup, fs_sets = None, None
    if (dart_dir / "fin_multi.parquet").is_file():
        from src.quality.data_quality import dart_fin

        lookup = revenue_lookup(dart_fin(dart_dir))
        fs_sets = dart_fs_sets(dart_dir)
    else:
        print("WARNING: data/raw/dart/fin_multi.parquet not found; negative sales marked not_checked", file=sys.stderr)

    first_price = daily_first_price(daily_path)
    validity, thresholds = build_validity(frame, lookup, first_price)
    elig = build_eligibility(frame, first_price, fs_sets)

    checks = {**key_checks(frame), **daily_checks(daily_path, elig["ticker"]), **ttm_validation(frame, validity)}
    now, saved = regression_02(quarterly_path, Path(stage02_dir) / "tables/summary.csv")
    for name in now:
        checks[f"regression_02:{name}_recomputed"] = (now[name], "rows")
        checks[f"regression_02:{name}_02_summary"] = (saved[name], "rows")
        checks[f"regression_02:{name}_equal"] = (int(now[name] == saved[name]), "flag")
    hashes_after = {"quarterly": sha256(quarterly_path), "daily": sha256(daily_path)}
    readme = readme_hashes(Path(stage02_dir) / "README.md")
    for name in hashes_before:
        checks[f"regression_02:{name}_sha256_unchanged"] = (int(hashes_before[name] == hashes_after[name]), "flag")
        checks[f"regression_02:{name}_sha256_matches_02_readme"] = (int(hashes_after[name] == readme.get(name)), "flag")
    summary = build_summary(frame, validity, elig, thresholds, checks).assign(note="")
    counts = daily_quarter_counts(daily_path)
    extra = pd.DataFrame(sample_coverage(frame, validity, first_price, counts) + extreme_breakdown(frame, validity, thresholds),
                         columns=["section", "metric", "scope", "value", "unit", "note"])
    summary = pd.concat([summary, extra], ignore_index=True)
    usability = variable_usability(column_stats(quarterly_path), column_stats(daily_path), validity, elig)

    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    validity.to_parquet(processed_dir / "quarterly_validity.parquet", index=False)
    elig.to_parquet(processed_dir / "ticker_eligibility.parquet", index=False)
    for name, table in {"preprocessing_rules": preprocessing_rules(thresholds, lookup), "preprocessing_summary": summary,
                        "variable_usability": usability, "pending_tasks": pending_tasks()}.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"done in {time.time() - started:.0f}s: validity {len(validity)} rows, eligibility {len(elig)} tickers")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed" / STAGE)
    parser.add_argument("--tables", type=Path, default=ROOT / "outputs" / STAGE / "tables")
    args = parser.parse_args()
    run(args.raw, args.processed, args.tables)
