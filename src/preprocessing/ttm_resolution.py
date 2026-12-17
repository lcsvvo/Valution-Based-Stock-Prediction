"""Apply STEP 04 decisions to saved evidence and prepare data requests."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.build_research_inputs import validate_keys
from src.preprocessing.financial_preprocessing import KEY, ROOT, ordinal
from src.preprocessing.non_december_validation import REPORT_TYPE, fiscal_quarter_bounds
from src.preprocessing.ttm_validation import MONTH_DAY, REPORT_QUARTER, STAGE, STEP03_SNAPSHOT
from src.quality.data_quality import _metric

TABLES = ROOT / "outputs" / STAGE / "tables"
DART_DIR = ROOT / "data/raw/dart"
RECEIPT_KEY = ["ticker", "corp_code", "rcept_no"]
PERIOD_KEY = KEY + ["corp_code"]
REPORT_CODE = {q: c for c, q in REPORT_QUARTER.items()}

REQUEST_COLUMNS = [
    "task", "ticker", "corp_code", "fiscal_year", "fiscal_quarter", "period_start", "period_end",
    "rcept_no", "ytd_rcept_no", "cached_receipts", "fs_div", "required_account", "missing_reason", "existing_plan",
]


def read_audit(path, string_columns):
    return pd.read_csv(path, dtype={column: "string" for column in string_columns}, keep_default_na=False)


def quarterly_resolution(validity, negative):
    """Classify rows for research preparation without changing STEP 03 values."""
    validate_keys(validity, KEY)
    validate_keys(negative, KEY)
    quarterly = validity.sort_values(KEY, ignore_index=True)
    position = pd.Series(ordinal(quarterly), index=quarterly.index)
    first_of_four = position.groupby(quarterly["ticker"], sort=False).shift(3)
    adjacent = position.sub(first_of_four).eq(3)
    non_december = quarterly["ttm_period_unverified"].fillna(True)
    december_count = (~non_december).astype(int).groupby(quarterly["ticker"], sort=False).rolling(4).sum()
    four_december_labels = december_count.droplevel(0).reindex(quarterly.index).eq(4)

    result = quarterly[KEY + ["split", "sales_negative_review", "operating_income_ttm_check", "ebitda_ttm_check"]].copy()
    for metric, usable_status in (("operating_income", "research_candidate"), ("ebitda", "diagnostic_only")):
        complete = quarterly[f"{metric}_4q_complete"].fillna(False)
        value = quarterly[f"{metric}_ttm_sum4"]
        finite = complete & np.isfinite(value)
        result[f"{metric}_ttm_preparation"] = np.select(
            [non_december, first_of_four.isna(), ~adjacent, ~four_december_labels, ~finite],
            ["period_unverified", "insufficient_history", "quarter_gap", "period_unverified", "amount_unavailable"],
            default=usable_status,
        )
    result["operating_income_ttm_research_k"] = quarterly["operating_income_ttm_sum4"].where(
        result["operating_income_ttm_preparation"].eq("research_candidate")
    )
    result["ebitda_ttm_diagnostic_k"] = quarterly["ebitda_ttm_sum4"].where(
        result["ebitda_ttm_preparation"].eq("diagnostic_only")
    )
    result["ttm_prediction_usable"] = False

    audit_state = negative[KEY + ["stage03_status"]].merge(
        result[KEY + ["sales_negative_review"]], on=KEY, how="left", validate="one_to_one",
    )
    if not audit_state["stage03_status"].eq(audit_state["sales_negative_review"]).fillna(False).all():
        raise ValueError("Negative sales audit does not match the STEP 03 snapshot")
    result = result.merge(
        negative[KEY + ["independent_outcome", "any_period_hypothesis_cfs_krw_match"]],
        on=KEY, how="left", validate="one_to_one",
    )
    prior = result["sales_negative_review"].astype("string").fillna("")
    independent = result["independent_outcome"].astype("string").fillna("")
    has_independent_match = result["any_period_hypothesis_cfs_krw_match"].astype("string").str.lower().eq("true").fillna(False)
    result["negative_sales_handling"] = np.select(
        [
            independent.eq("cfs_quarter_mismatch").to_numpy(dtype=bool),
            has_independent_match.to_numpy(dtype=bool) & ~non_december.to_numpy(dtype=bool),
            independent.ne("").to_numpy(dtype=bool),
            prior.eq("dart_match").to_numpy(dtype=bool) & ~non_december.to_numpy(dtype=bool),
            prior.ne("").to_numpy(dtype=bool),
        ],
        ["hold_conflicting_cfs", "confirmed_independent_match", "hold_unverified",
         "prior_dart_match", "hold_unverified"],
        default="no_negative_sales_flag",
    )
    result["negative_sales_hold_yoy_psr"] = result["negative_sales_handling"].str.startswith("hold_")
    return result


def ticker_resolution(eligibility, classification):
    validate_keys(eligibility, ["ticker"])
    detail = classification.loc[classification["row_type"].eq("detail")]
    validate_keys(detail, ["ticker"])
    if set(detail["ticker"]) != set(eligibility["ticker"]):
        raise ValueError("STEP 03 and STEP 04 ticker populations differ")
    fields = [
        "ticker", "finance_status", "dart_industry_code", "spac_status", "spac_evidence_date",
        "spac_evidence_url", "reit_status", "reit_evidence_date", "reit_evidence_url",
    ]
    result = eligibility.merge(detail[fields], on="ticker", validate="one_to_one")
    result["has_observed_price_history"] = result["has_daily_price"]
    result["financial_scope"] = np.select(
        [result["has_core_financials"], result["needs_separate_fs"], result["has_any_quarterly_value"]],
        ["core_present_snapshot", "ofs_needed", "partial_only"],
        default="no_values_unknown_scope",
    )
    return result


def dart_cache(dart_dir):
    registry = pd.read_parquet(dart_dir / "corp_map.parquet").rename(columns={"stock_code": "ticker"})
    registry = registry.loc[registry["n_candidates"].eq(1), ["ticker", "corp_code"]].drop_duplicates()
    validate_keys(registry, ["ticker"])

    filings = pd.read_parquet(dart_dir / "filings.parquet").rename(columns={"stock_code": "ticker"})
    filings = filings.merge(registry, on=["ticker", "corp_code"], validate="many_to_one")
    filings = filings.loc[filings["rcept_no"].astype("string").str.fullmatch(r"[0-9]{14}", na=False)].copy()
    filings["report_end"] = pd.to_datetime(filings["period"], format="%Y.%m", errors="coerce") + pd.offsets.MonthEnd(0)
    filings = filings.drop_duplicates().drop_duplicates(RECEIPT_KEY, keep=False)

    amounts = pd.read_parquet(dart_dir / "fin_multi.parquet").rename(columns={"stock_code": "ticker"})
    amounts = amounts.merge(
        filings[RECEIPT_KEY + ["report_end"]], on=RECEIPT_KEY, how="inner", validate="many_to_one"
    )
    dates = amounts["thstrm_dt"].astype("string").str.extract(
        r"^\s*(\d{4}\.\d{2}\.\d{2})\s*~\s*(\d{4}\.\d{2}\.\d{2})\s*$"
    )
    amounts["actual_start"] = pd.to_datetime(dates[0], format="%Y.%m.%d", errors="coerce")
    amounts["actual_end"] = pd.to_datetime(dates[1], format="%Y.%m.%d", errors="coerce")
    return registry, filings, amounts


def earliest_input_quarters(resolved):
    """Keys used by at least one currently admissible four-quarter operating-income sum."""
    accepted = resolved["operating_income_ttm_preparation"].eq("research_candidate")
    by_ticker = accepted.groupby(resolved["ticker"], sort=False)
    needed = accepted.copy()
    for offset in range(1, 4):
        needed |= by_ticker.shift(-offset, fill_value=False)
    return resolved.loc[needed, KEY].copy()


def _period_targets(quarters, registry):
    targets = quarters.merge(registry, on="ticker", how="left", validate="many_to_one")
    targets["fiscal_start"] = pd.to_datetime(targets["fiscal_year"].astype(str) + "-01-01")
    targets["period_end"] = pd.to_datetime(
        targets["fiscal_year"].astype(str) + "." + targets["fiscal_quarter"].map(MONTH_DAY),
        format="%Y.%m.%d",
    )
    targets["period_start"] = targets["period_end"] - pd.offsets.MonthBegin(3)
    targets["report_type"] = targets["fiscal_quarter"].map(REPORT_TYPE)
    return targets


def _operating_receipts(amounts):
    """Identify unambiguous CFS KRW amounts for each cached December report."""
    op = np.array([_metric(a, s)[0] == "op" for a, s in zip(amounts["account_nm"], amounts["sj_div"])], dtype=bool)
    selected = amounts.loc[op & amounts["fs_div"].eq("CFS") & amounts["currency"].eq("KRW")].copy()
    selected["quarter"] = selected["reprt_code"].map(REPORT_QUARTER)
    selected["fiscal_start"] = pd.to_datetime(selected["bsns_year"].astype(str) + "-01-01")
    selected["expected_end"] = pd.to_datetime(
        selected["bsns_year"].astype(str) + "." + selected["quarter"].map(MONTH_DAY),
        format="%Y.%m.%d", errors="coerce",
    )
    aligned = selected["actual_end"].eq(selected["expected_end"]) & selected["actual_end"].eq(selected["report_end"])
    act_quarter_start = selected["expected_end"] - pd.offsets.MonthBegin(3)
    cumulative_period = selected["actual_start"].eq(selected["fiscal_start"])
    is_middle = selected["quarter"].isin([2, 3])
    standalone_context = (
        (is_middle & selected["actual_start"].eq(act_quarter_start))
        | (is_middle & cumulative_period & np.isfinite(selected["thstrm_add_amount"]))
        | (~is_middle & cumulative_period)
    )
    current = selected.loc[aligned & standalone_context & np.isfinite(selected["thstrm_amount"]),
                           RECEIPT_KEY + ["quarter", "thstrm_amount"]].drop_duplicates()
    current = current.loc[~current.duplicated(RECEIPT_KEY, keep=False)]
    # Q4 needs a separate, same-issuer 9M amount. Request a missing Q3 component
    # independently, so an already cached annual amount is not collected twice.
    nine_month = selected.loc[aligned & cumulative_period & selected["quarter"].eq(3)
                              & np.isfinite(selected["thstrm_add_amount"]),
                              RECEIPT_KEY + ["thstrm_add_amount"]].drop_duplicates()
    nine_month = nine_month.loc[~nine_month.duplicated(RECEIPT_KEY, keep=False)]
    current = current[RECEIPT_KEY + ["thstrm_amount"]].rename(
        columns={"thstrm_amount": "report_operating_income_krw"}
    )
    nine_month = nine_month.rename(columns={"thstrm_add_amount": "nine_month_operating_income_krw"})
    return current.assign(amount_cached=True), nine_month.assign(ytd_cached=True)


def _joined_unique(values):
    return "|".join(sorted({str(value) for value in values.dropna() if value}))


def operating_income_versions(resolved, registry, filings, amounts):
    """Keep every cached receipt separate and expose the amounts tied to its number."""
    targets = _period_targets(earliest_input_quarters(resolved), registry)
    annual = resolved.loc[resolved["fiscal_quarter"].eq(4)
                          & resolved["operating_income_ttm_preparation"].eq("research_candidate"),
                          ["ticker", "fiscal_year"]].assign(needs_nine_month=True)
    targets = targets.merge(annual, on=["ticker", "fiscal_year"], how="left", validate="many_to_one")
    targets["needs_nine_month"] = targets["fiscal_quarter"].eq(3) & targets["needs_nine_month"].eq(True)
    cached, nine_month = _operating_receipts(amounts)
    # Use the receipt list already held. A receipt plus a same-scope, exact-period
    # amount is evidence of that version only, and is never a timestamp approval.
    receipt_fields = RECEIPT_KEY + ["report_end", "report_type", "rcept_dt", "correction_tag"]
    versions = targets.merge(
        filings.reindex(columns=receipt_fields),
        left_on=["ticker", "corp_code", "period_end", "report_type"],
        right_on=["ticker", "corp_code", "report_end", "report_type"],
        how="left", validate="one_to_many",
    )
    versions = versions.merge(cached, on=RECEIPT_KEY, how="left", validate="many_to_one")
    return versions.merge(nine_month, on=RECEIPT_KEY, how="left", validate="many_to_one")


def operating_income_requests(resolved, registry, filings, amounts):
    versions = operating_income_versions(resolved, registry, filings, amounts)
    missing = versions["amount_cached"].ne(True)
    need_ytd = versions["needs_nine_month"] & versions["ytd_cached"].ne(True)
    versions["requested_receipt"] = versions["rcept_no"].where(missing)
    versions["requested_ytd_receipt"] = versions["rcept_no"].where(need_ytd)
    group = versions.groupby(PERIOD_KEY, dropna=False, sort=True)
    requests = group.agg(
        receipt_count=("rcept_no", "count"),
        rcept_no=("requested_receipt", _joined_unique),
        ytd_rcept_no=("requested_ytd_receipt", _joined_unique),
        need_ytd=("needs_nine_month", "any"),
    ).reset_index()
    requests = requests.loc[requests["rcept_no"].ne("") | requests["ytd_rcept_no"].ne("")
                            | requests["receipt_count"].eq(0)].copy()
    requests["required_account"] = np.select(
        [requests["fiscal_quarter"].eq(4), requests["rcept_no"].eq("") & requests["ytd_rcept_no"].ne(""),
         requests["ytd_rcept_no"].ne("") | (requests["receipt_count"].eq(0) & requests["need_ytd"])],
        ["op_annual", "op_9m", "op_q|op_9m"],
        default="op_q",
    )
    requests["missing_reason"] = np.select(
        [requests["corp_code"].isna(), requests["receipt_count"].eq(0)],
        ["issuer_mapping_ambiguous", "receipt_list_gap"],
        default="amount_gap",
    )
    return requests.assign(task="operating_income_ttm", fs_div="CFS", existing_plan="T03")


def fiscal_period_candidates(audit, filings, amounts):
    """Recover representative period mappings already corroborated by STEP 04 CFS evidence."""
    rows = []
    for label, offset in (("end_year", 0), ("start_year", 1)):
        for ticker, month, example in audit[["ticker", "provider_months", f"{label}_CFS_example"]].itertuples(index=False, name=None):
            match = re.fullmatch(r"(\d{4})Q([1-4]) \(([\d /]+)\)", example)
            if match is None or re.fullmatch(r"\d{1,2}", str(month)) is None:
                continue
            year, quarter = int(match[1]), int(match[2])
            receipts = set(re.findall(r"\d{14}", match[3]))
            fiscal_start, start, end = fiscal_quarter_bounds(year, quarter, int(month), offset)
            doc = filings.loc[
                filings["ticker"].eq(ticker) & filings["rcept_no"].isin(receipts)
                & filings["report_end"].eq(end) & filings["report_type"].eq(REPORT_TYPE[quarter])
            ]
            aligned = amounts.loc[
                amounts["ticker"].eq(ticker) & amounts["rcept_no"].isin(doc["rcept_no"])
                & amounts["fs_div"].eq("CFS") & amounts["currency"].eq("KRW")
                & amounts["actual_end"].eq(end) & amounts["actual_start"].isin([start, fiscal_start])
                & amounts["reprt_code"].eq(REPORT_CODE[quarter])
            ]
            if doc["corp_code"].nunique() != 1 or aligned.empty:
                continue
            if quarter == 4:
                q3 = amounts.loc[
                    amounts["ticker"].eq(ticker) & amounts["rcept_no"].isin(receipts)
                    & amounts["fs_div"].eq("CFS") & amounts["currency"].eq("KRW")
                    & amounts["reprt_code"].eq(REPORT_CODE[3]) & amounts["actual_start"].eq(fiscal_start)
                    & (amounts["actual_end"] + pd.Timedelta(days=1)).eq(start)
                    & np.isfinite(amounts["thstrm_add_amount"])
                ]
                if q3.empty:
                    continue
            rows.append({
                "ticker": ticker, "fiscal_year": year, "fiscal_quarter": quarter,
                "corp_code": doc["corp_code"].iloc[0], "period_start": start, "period_end": end,
                "rcept_no": "|".join(sorted(receipts)), "label_basis": label,
            })
    result = pd.DataFrame(rows, columns=PERIOD_KEY + ["period_start", "period_end", "rcept_no", "label_basis"])
    return result.drop_duplicates(KEY, keep=False).sort_values(KEY, ignore_index=True)


def negative_requests(negative, registry, filings):
    targets = negative.merge(registry, on="ticker", how="left", validate="many_to_one")
    ref_columns = [name for name in negative if "receipt" in name and "date" not in name and "correction" not in name]
    known = filings.groupby(["ticker", "corp_code"])["rcept_no"].agg(set)
    rows = []
    for row in targets.to_dict("records"):
        references = {num for name in ref_columns for num in re.findall(r"\d{14}", str(row[name]))}
        verified = references & known.get((row["ticker"], row["corp_code"]), set())
        period_end = row["calendar_year_end_period_end"] if int(row["closing_month"]) == 12 else ""
        rows.append({
            **{k: row[k] for k in PERIOD_KEY},
            "task": "negative_sales", "period_end": period_end,
            "rcept_no": "", "cached_receipts": "|".join(sorted(verified)), "fs_div": "CFS|OFS",
            "required_account": "original_and_amended_sales|annual_minus_9m_if_q4",
            "missing_reason": row["independent_outcome"],
            "existing_plan": "T07",
        })
    return pd.DataFrame(rows)


def source_requests(resolved, tickers, negative, fiscal, maps, registry, filings, amounts):
    operating = operating_income_requests(resolved, registry, filings, amounts)
    ofsonly = tickers.loc[tickers["needs_separate_fs"], ["ticker"]].merge(registry, on="ticker", how="left")
    ofs_scope = amounts.loc[amounts["fs_div"].eq("OFS") & np.isfinite(amounts["thstrm_amount"])]
    cached = ofs_scope.groupby(["ticker", "corp_code"])["rcept_no"].agg(_joined_unique)
    ofsonly = ofsonly.join(cached.rename("cached_receipts"), on=["ticker", "corp_code"])
    ofsonly = ofsonly.assign(
        task="separate_statements", fs_div="OFS", required_account="historical_balance_income_cashflow",
        missing_reason="statement_and_period_gaps_only_skip_cached_accounts", existing_plan="T01",
    )

    industries = tickers.loc[tickers["finance_status"].eq("unknown"), ["ticker"]].merge(registry, on="ticker", how="left")
    industries = industries.assign(
        task="industry_codes", required_account="company.induty_code", missing_reason="industry_code_unverified",
        existing_plan="T02",
    )
    historic = fiscal[["ticker"]].merge(registry, on="ticker", how="left")
    historic = historic.assign(
        task="non_december_history", fs_div="CFS|OFS",
        required_account="filing_period_start_end_and_fiscal_year_changes",
        missing_reason="provider_labels_or_actual_history_incomplete", existing_plan="T04",
    )
    examples = maps.assign(
        task="non_december_confirmed_example", fs_div="CFS",
        required_account="none_for_listed_example",
        missing_reason="evidence_only_no_fetch_no_ttm_or_yoy_approval", existing_plan="T04",
        cached_receipts=maps["rcept_no"], rcept_no="",
    )

    ebitda = resolved.loc[resolved["ebitda_ttm_preparation"].eq("diagnostic_only"), ["ticker"]].drop_duplicates()
    ebitda = ebitda.merge(registry, on="ticker", how="left").assign(
        task="ebitda_components_after_definition", fs_div="CFS",
        required_account="adjusted_ebit_inputs|cash_flow_depreciation_accounts_pending_mapping",
        missing_reason="basic_formula_confirmed_item_codes_and_account_scope_pending",
        existing_plan="T08",
    )

    requests = pd.concat([operating, ebitda, historic, examples,
                          negative_requests(negative, registry, filings), ofsonly, industries], ignore_index=True)
    for key in ("fiscal_year", "fiscal_quarter"):
        requests[key] = requests[key].astype("Int64")
    for key in ("period_start", "period_end"):
        requests[key] = pd.to_datetime(requests[key], errors="raise").dt.strftime("%Y-%m-%d")
    return requests.reindex(columns=REQUEST_COLUMNS).sort_values(
        ["task", "ticker", "fiscal_year", "fiscal_quarter"], ignore_index=True
    )


def resolution_rules():
    rows = [
        ("R04-01", "영업이익 TTM", "약 10% 불일치 및 개발 관측 부족",
         "03 합계·완료 플래그 재사용. 연속 4개 12월 라벨 및 유한 금액에만 연구 준비용 값 노출",
         "완료 플래그·원 합계·대조 상태 보존. 제공값으로 결측을 채우지 않음",
         "당시 공개된 4분기 원·정정값 및 이용 시점", "DART 및 거래일 이력"),
        ("R04-02", "EBITDA TTM", "Company Guide 기본 산식 확인 완료·독립 검증값 미확보",
         "직접 합을 동일 4분기 요건에서 기술 검증용으로 분류. 제공값은 비교용",
         "EBIT는 조정영업이익. 공시 영업이익은 제공 항목과의 대응이 확인된 경우에만 사용",
         "DataGuide·Navigator 아이템 코드·조회 옵션·조정 EBIT·현금흐름표상 상각 계정 범위 확인 후 DART 대조",
         "FnGuide 및 DART"),
        ("R04-03", "비12월 결산", "실제 회계기간과 공급자 라벨 불일치 가능",
         "04 금액 근거가 있는 대표행의 실제 기간 후보와 공시번호를 별도 기록",
         "종목 보존. 기간 확인 전 비12월 TTM·YoY 보류",
         "실제 기간의 연속성 및 공급자 라벨, 단축 사업연도", "DART 및 FnGuide"),
        ("R04-04", "음수 매출", "03 미해결 34행",
         "03·04 상태를 나란히 유지. 04 불일치·미확인 건의 매출 YoY·PSR 이용 보류",
         "음수 원값과 기업을 보존. 검증된 값은 음수라는 이유로 일괄 배제하지 않음",
         "원·정정값/기간/통화/재무제표와 누적→분기 변환", "DART"),
        ("R04-05", "금융·스팩·리츠", "공식 근거와 이름 후보 혼재",
         "3개 상태를 독립 저장하고 미확인 및 확인 기준일 보존",
         "현재 스냅샷은 과거 소급 또는 자동 제외 규칙에 사용하지 않음",
         "업종/스팩 합병·종류/리츠 등록의 유효일", "DART·KRX·국토교통부"),
        ("R04-06", "재무 미보유", "재무 전체 346종목, 핵심 349종목 미보유",
         "가격 관측과 재무 가용 상태 분리. OFS 필요·부분 보유·원인 미확인을 구분",
         "OFS를 CFS 대신 넣거나 종목·값을 일괄 제거하지 않음",
         "OFS 부족 계정과 기간 확인. 연결 공백은 계속 표시", "DART"),
    ]
    return pd.DataFrame(rows, columns=[
        "rule_id", "issue", "prior_state", "implemented", "rule_boundary", "remaining", "required_source",
    ])


def external_requirements():
    rows = [
        ("T08", "FnGuide",
         "DataGuide·Navigator EBITDA·조정 EBIT 아이템 코드, 조회 옵션, 현금흐름표상 상각 계정 매핑, 재무제표 기준",
         "Company Guide 기본 산식과 제공 항목의 동일 정의 확인 후 DART 대조"),
        ("T03/T08", "FnGuide", "실제 공급자 반영·정정·갱신 이력",
         "제공 TTM과 분기원값이 당시 이용 가능했는지 검증"),
        ("T04", "FnGuide", "회계연도 시작·종료 라벨 규칙 및 결산월 변경 반영 방식",
         "비12월 실제 기간 확정과 YoY/TTM 허용 범위 결정"),
        ("T02/T10", "KRX", "시점별 업종·시장 분류와 적용일",
         "수집 시점 코드의 과거 소급 방지"),
        ("T12", "KRX/KIND", "스팩 상장·합병·종류 변경의 시작·종료일",
         "공식 근거가 확인된 시점부터 종목 유형 구분"),
        ("reit_history", "국토교통부", "리츠 등록·변경 및 시점별 적용 기간",
         "최신 목록과 과거 발효 이력 구분"),
        ("T03", "KRX", "공식 거래일 달력 및 공시 시각과 연결할 거래일 기준",
         "최초·정정 재무 공개 후 보수적 이용 가능일 산정"),
    ]
    return pd.DataFrame(rows, columns=["existing_plan", "provider", "required_data", "purpose"])


def remaining_tasks(resolved, tickers, negative, fiscal, mapping, requests):
    def count(mask):
        return int(mask.sum())

    op = resolved["operating_income_ttm_preparation"].eq("research_candidate")
    request_counts = requests["task"].value_counts()
    n_dart_ttm = int(request_counts.get("operating_income_ttm", 0))
    rows = [
        ("R04-01", "implemented_research_candidate_prediction_blocked",
         f"직접 합계 개발 {count(op & resolved['split'].eq('development'))}, 보류 {count(op & resolved['split'].eq('holdout'))}행",
         f"거래일 기준 승인 0행. 현재 캐시 기준 요청 {n_dart_ttm}행", "T03"),
        ("R04-02", "diagnostic_only",
         f"기본 산식 확인 완료. 기술 검증용 {count(resolved['ebitda_ttm_preparation'].eq('diagnostic_only'))}행",
         "제공 아이템 코드·조회 옵션, 조정 EBIT와 상각 계정 범위 확인 후 동일 연결·기간·단위로 DART 재계산", "T08"),
        ("R04-03", "partial_mapping_ttm_and_yoy_blocked",
         f"비12월 {len(fiscal)}종목 중 검토용 기간 근거 {len(mapping)}행",
         "근거 행도 전체 회계기간 및 라벨 확정 전 TTM·YoY 보류", "T04"),
        ("R04-04", "implemented_variable_level_hold",
         f"미해결 {len(negative)}행. 대조 불일치 {count(negative['independent_outcome'].eq('cfs_quarter_mismatch'))}행",
         "원본 오류 미확정. 최초/정정 원문 금액 수집 후 비교", "T07"),
        ("R04-05", "snapshot_evidence_only",
         f"금융 {count(tickers['finance_status'].eq('dart_code_maps_to_ksic_k'))} / "
         f"KIND 스팩 {count(tickers['spac_status'].eq('kind_document_confirmed'))} / "
         f"국토부 리츠 {count(tickers['reit_status'].eq('molit_snapshot_confirmed'))}종목",
         f"업종코드 미확인 {count(tickers['finance_status'].eq('unknown'))}종목 및 시점별 유형 이력", "T02/T10/T12"),
        ("R04-06", "implemented_separate_price_and_financial_flags",
         f"전체 미보유 {count(~tickers['has_any_quarterly_value'])}, "
         f"핵심 미보유 {count(~tickers['has_core_financials'])}, OFS 필요 {count(tickers['needs_separate_fs'])}종목",
         "현재 OFS 캐시 재사용 후 누락분만 수집, CFS 대체 없음", "T01"),
    ]
    return pd.DataFrame(rows, columns=["rule_id", "status", "observed_result", "remaining_condition", "existing_plan"])


def run(step03_snapshot=STEP03_SNAPSHOT, dart_dir=DART_DIR, audit_dir=TABLES, output_dir=TABLES):
    validity = pd.read_parquet(step03_snapshot)
    eligibility = pd.read_parquet(step03_snapshot.with_name("ticker_eligibility.parquet"))
    negative = read_audit(audit_dir / "negative_sales_validation.csv", ["ticker"])
    fiscal = read_audit(audit_dir / "non_december_validation.csv", ["ticker", "provider_months"])
    classes = read_audit(audit_dir / "company_classification_validation.csv", ["ticker", "dart_industry_code"])
    q = quarterly_resolution(validity, negative)
    tickers = ticker_resolution(eligibility, classes)
    registry, filings, amounts = dart_cache(dart_dir)
    candidates = fiscal_period_candidates(fiscal, filings, amounts)
    requests = source_requests(q, tickers, negative, fiscal, candidates, registry, filings, amounts)
    tables = {
        "resolution_rules": resolution_rules(),
        "dart_collection_requests": requests,
        "external_data_requirements": external_requirements(),
        "remaining_tasks": remaining_tasks(q, tickers, negative, fiscal, candidates, requests),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step03-snapshot", type=Path, default=STEP03_SNAPSHOT)
    parser.add_argument("--dart-dir", type=Path, default=DART_DIR)
    parser.add_argument("--audit-dir", type=Path, default=TABLES)
    parser.add_argument("--output-dir", type=Path, default=TABLES)
    args = parser.parse_args()
    result = run(args.step03_snapshot, args.dart_dir, args.audit_dir, args.output_dir)
    print(" | ".join(f"{name}: {len(frame):,}" for name, frame in result.items()))


if __name__ == "__main__":
    main()
