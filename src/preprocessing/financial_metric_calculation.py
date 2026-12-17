"""Calculate verified STEP 26/30 financial metrics from local PIT accounts."""

import numpy as np
import pandas as pd
from financetoolkit.ratios import efficiency_model, liquidity_model, profitability_model, solvency_model, valuation_model

from .financial_metric_accounts import INTEREST_DEBT, fiscal_snapshot
from .financial_metric_comparatives import LINEAGE as OCF_COMPARATIVE_LINEAGE, RECEIPT_COMPARATIVE_FIELDS
from .financial_metric_ttm import TTM_LINEAGE
from .filing_facts import TOTAL_INCOME
from .valuation_research_inputs import FILING
from .valuation_research_market import KEY


METRICS = {
    "ocf_yield": ("V", "OCF TTM / 시가총액", "양수 시가총액"),
    "fcf_yield": ("V", "FCF TTM / 시가총액", "양수 시가총액"),
    "roe_verified_ratio": ("Q", "귀속 순이익 TTM / 평균 귀속 자기자본", "기초·기말 자기자본 양수"),
    "roa": ("Q", "영업이익 TTM / 평균 총자산", "당기·전년 동기 총자산 양수"),
    "operating_margin_q": ("Q", "분기 단독 영업이익 / 분기 단독 매출", "양수 분기 매출"),
    "net_margin_q": ("Q", "분기 단독 순이익 / 분기 단독 매출", "양수 분기 매출"),
    "gross_margin_q": ("Q", "분기 단독 매출총이익 / 분기 단독 매출", "양수 분기 매출"),
    "asset_turnover": ("Q", "매출 TTM / 평균 총자산", "당기·전년 총자산 양수"),
    "debt_to_equity": ("S", "총부채 / 총자본", "같은 공시·기간·범위의 총부채와 양수 총자본"),
    "current_ratio": ("S", "유동자산 / 유동부채", "양수 유동부채"),
    "equity_ratio": ("S", "(총자산 − 총부채) / 총자산", "양수 총자산"),
    "revenue_yoy": ("G", "분기 매출 / 전년 동분기 매출 − 1", "양수 비교 분기 금액"),
    "operating_income_yoy": ("G", "분기 영업이익 / 전년 동분기 영업이익 − 1", "양수 비교 분기 금액"),
    "net_income_yoy": ("G", "분기 순이익 / 전년 동분기 순이익 − 1", "양수 비교 분기 금액"),
    "ocf_ttm_symmetric_yoy": ("G", "OCF TTM 차이 / 두 기간 절댓값 평균", "동일 회계 범위 및 전년 동분기"),
    "operating_cash_flow_ttm": ("CF", "영업현금흐름 최근 연속 4분기 합계", "누적액은 동일 회계연도에서 차분"),
    "capex_ttm": ("CF", "유형·무형자산 취득액 TTM 합계", "두 계정 모두 확인 및 분기별 현금 유출 검증"),
    "ocf_based_fcf_ttm": ("CF", "OCF TTM − CAPEX TTM", "같은 기간 양쪽 계정 확인"),
}
LEGACY = {
    "roe_total_equity": ("Q", "당기순이익 TTM / 평균 총자본", "당기·전년 동기 동일 회계 범위 및 평균 총자본 비영"),
    "roa_net_income_ttm": ("Q", "순이익 TTM / 평균 총자산", "당기·전년 동기 총자산 양수"),
    "operating_margin_ttm": ("Q", "영업이익 TTM / 매출 TTM", "양수 매출 TTM"),
    "net_margin_ttm": ("Q", "순이익 TTM / 매출 TTM", "양수 매출 TTM"),
    "gross_margin_ttm": ("Q", "매출총이익 TTM / 매출 TTM", "양수 매출 TTM"),
}
REQUIRED_AND_LEGACY = METRICS | LEGACY
OLD_DEFINITION = {"roa": "roa", "operating_margin_q": "operating_margin_ttm",
                  "net_margin_q": "net_margin_ttm", "gross_margin_q": "gross_margin_ttm"}
RECOVERED_FIELDS = {
    **{name: name for name in METRICS if name not in OLD_DEFINITION},
    **{name: name for name in LEGACY if name not in {"roa_net_income_ttm", "roe_total_equity"}},
    "roa_net_income_ttm": "roa",
}
QUARTERLY_CASH_METRICS = ("operating_cash_flow_q", "capex_q")
OPTIONAL = {
    "operating_cash_flow_q": ("CF", "분기 단독 영업현금흐름", "같은 회계연도 누적액 차분 또는 직접 보고값"),
    "capex_q": ("CF", "분기 단독 유형·무형자산 취득액 합계", "두 취득계정 모두 확인 및 현금 유출 검증"),
    "cash_conversion_ratio": ("Q", "OCF TTM / 순이익 TTM", "양수 순이익 TTM"),
    "interest_coverage_ratio": ("S", "영업이익 TTM / 이자비용 TTM", "양수 이자비용 TTM"),
    "accruals_ratio": ("Q", "(순이익 TTM − OCF TTM) / 평균 총자산", "당기·전년 총자산 양수"),
    "ocf_to_assets": ("Q", "OCF TTM / 기말 총자산", "양수 기말 총자산"),
    "fcf_margin": ("Q", "FCF TTM / 매출 TTM", "양수 매출 TTM"),
    "roic": ("Q", "세후영업이익 / 평균 투자자본", "이자부 금융부채 전체 및 적용 세율 검증"),
}
INPUT_COLUMNS = {
    "ocf_yield": ("operating_cash_flow_ttm", "market_cap_krw"),
    "fcf_yield": ("ocf_based_fcf_ttm", "market_cap_krw"),
    "roe_verified_ratio": ("net_income_ttm", "opening_equity", "roe_closing_equity"),
    "roe_total_equity": (f"{TOTAL_INCOME}_ttm", "net_income_ttm", "assets", "liabilities",
                         "prior_verified_assets", "prior_verified_liabilities", "reported_prior_total_equity"),
    "roa": ("operating_income_ttm", "assets", "prior_year_verified_assets"),
    "roa_net_income_ttm": ("net_income_ttm", "assets", "prior_year_verified_assets"),
    "operating_margin_q": ("operating_income_q", "revenue_q"),
    "net_margin_q": ("net_income_q", "revenue_q"),
    "gross_margin_q": ("gross_profit_q", "revenue_q", "cost_of_sales_q"),
    "operating_margin_ttm": ("operating_income_ttm", "revenue_ttm"),
    "net_margin_ttm": ("net_income_ttm", "revenue_ttm"),
    "gross_margin_ttm": ("gross_profit_ttm", "revenue_ttm", "cost_of_sales_ttm"),
    "asset_turnover": ("revenue_ttm", "assets", "prior_year_verified_assets"),
    "debt_to_equity": ("liabilities", "total_equity", "assets"),
    "current_ratio": ("current_assets", "current_liabilities"),
    "equity_ratio": ("assets", "liabilities"),
    "revenue_yoy": ("revenue_q", "prior_revenue_q"),
    "operating_income_yoy": ("operating_income_q", "prior_operating_income_q"),
    "net_income_yoy": ("net_income_q", "prior_net_income_q"),
    "ocf_ttm_symmetric_yoy": ("operating_cash_flow_ttm", "prior_operating_cash_flow_ttm"),
    "operating_cash_flow_ttm": ("operating_cash_flow",),
    "operating_cash_flow_q": ("operating_cash_flow_q",),
    "capex_q": ("ppe_purchases_q", "intangible_purchases_q"),
    "capex_ttm": ("ppe_purchases", "intangible_purchases"),
    "ocf_based_fcf_ttm": ("operating_cash_flow_ttm", "capex_ttm"),
    "cash_conversion_ratio": ("operating_cash_flow_ttm", "net_income_ttm"),
    "interest_coverage_ratio": ("operating_income_ttm", "interest_expense_ttm"),
    "accruals_ratio": ("net_income_ttm", "operating_cash_flow_ttm", "assets", "prior_year_verified_assets"),
    "ocf_to_assets": ("operating_cash_flow_ttm", "assets"),
    "fcf_margin": ("ocf_based_fcf_ttm", "revenue_ttm"),
    "roic": ("operating_income_ttm", "income_tax_expense_ttm", "profit_before_tax_ttm",
             "assets", "liabilities", "prior_verified_assets", "prior_verified_liabilities",
             "total_interest_bearing_debt", "prior_total_interest_bearing_debt"),
}
AMOUNTS = {
    "assets": "verified_assets", "liabilities": "verified_liabilities",
    "prior_year_verified_assets": "prior_verified_assets",
    "equity": "direct_owner_equity", "opening_equity": "prior_direct_owner_equity",
    "current_assets": "current_assets", "current_liabilities": "current_liabilities",
    "revenue_q": "revenue_q", "operating_income_q": "operating_income_q", "net_income_q": "net_income_q",
    "gross_profit_q": "gross_profit_q", "cost_of_sales_q": "cost_of_sales_q",
    "revenue_ttm": "revenue_ttm", "operating_income_ttm": "operating_income_ttm", "net_income_ttm": "net_income_ttm",
    f"{TOTAL_INCOME}_ttm": f"{TOTAL_INCOME}_ttm",
    "gross_profit_ttm": "gross_profit_ttm", "cost_of_sales_ttm": "cost_of_sales_ttm",
    "operating_cash_flow_q": "operating_cash_flow_q", "operating_cash_flow_ttm": "operating_cash_flow_ttm",
    "ppe_purchases_q": "ppe_purchases_q", "intangible_purchases_q": "intangible_purchases_q",
    "ppe_purchases_ttm": "ppe_purchases_ttm", "intangible_purchases_ttm": "intangible_purchases_ttm",
    "interest_expense_ttm": "interest_expense_ttm",
    "income_tax_expense_ttm": "income_tax_expense_ttm", "profit_before_tax_ttm": "profit_before_tax_ttm",
}
BASE_COLUMNS = set(KEY + FILING + ["observed_eligible", "issuer_timing_ok", "financial_timing_ok",
                                    "currency", "market_cap_krw", "roe_numerator", "roe_closing_equity",
                                    "ebit_ttm", "equity_definition", "roe_numerator_currency",
                                    "opening_equity_currency", "equity_currency"]) | set(AMOUNTS) | set(REQUIRED_AND_LEGACY) | set(OPTIONAL)
LINEAGE = ["calculation_receipt", "calculation_available_on", "prior_comparison_receipt",
           "prior_comparison_available_on", *OCF_COMPARATIVE_LINEAGE, *TTM_LINEAGE, "reported_comparative_metrics"]


def finite(values):
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(np.isfinite(numeric))


def positive(values):
    return values.where(values.gt(0))


def before_metrics(panel):
    before = panel.reindex(columns=REQUIRED_AND_LEGACY).apply(finite)
    before["roa_net_income_ttm"] = before.roa_net_income_ttm.combine_first(before.roa)
    before["roa"] = np.nan
    # STEP 30 already derives these two margins from the baseline TTM columns.
    sales = positive(finite(panel.revenue_ttm))
    for field, numerator, function in (
        ("operating_margin_ttm", "operating_income_ttm", profitability_model.get_operating_margin),
        ("net_margin_ttm", "net_income_ttm", profitability_model.get_net_profit_margin),
    ):
        before[field] = before[field].combine_first(
            finite(function(finite(panel[numerator]), sales)).where(panel.financial_timing_ok))
    return before


def yield_from_multiple(amount, capital, multiple):
    """Use FinanceToolkit's reciprocal multiple and preserve documented zero cash flow."""
    price = multiple(capital, amount.where(amount.ne(0)))
    rate = 1 / price
    return rate.where(~amount.eq(0), amount / capital)


def attach_recovered_filings(panel, filing):
    """Use the recovered filing only on an unresolved monthly security key."""
    fields = [*FILING, "filing_recovered"]
    matched = filing.set_index(KEY)[fields].reindex(pd.MultiIndex.from_frame(panel[KEY]))
    matched.index = panel.index
    verified = panel.issuer_timing_ok.eq(True) & panel.financial_timing_ok.eq(True)
    compatible = panel.corp_code.isna() | panel.corp_code.eq(matched.corp_code)
    use = matched.filing_recovered.eq(True) & ~verified & compatible & panel.observed_eligible.eq(True)
    updated = panel.copy()
    for field in FILING:
        updated[field] = panel[field].where(~use, matched[field])
    updated.loc[use, ["issuer_timing_ok", "financial_timing_ok"]] = True
    updated["currency"] = panel.currency.where(~use, "KRW")
    updated["filing_recovered"] = use
    return updated


def calculate_month(panel, history, day, comparatives=None, receipt_comp=None, recovered=None, prior_ytd=None):
    snapshot = fiscal_snapshot(history, day, comparatives, prior_ytd)
    desired = set(AMOUNTS.values()) | {"prior_revenue_q", "prior_operating_income_q", "prior_net_income_q",
                                      "prior_available_on", "prior_rcept_no", "ocf_ttm_symmetric_yoy",
                                      f"direct_{INTEREST_DEBT}", f"prior_direct_{INTEREST_DEBT}",
                                      "prior_verified_liabilities", "reported_debt_ratio", "reported_assets",
                                      "prior_reported_assets", *OCF_COMPARATIVE_LINEAGE}
    facts = snapshot.rename(columns={"rcept_no": "receipt", "available_on": "financial_available_on"})
    facts = facts.reindex(columns=[*FILING, *sorted(desired)])
    facts["prior_available_on"] = pd.to_datetime(facts.prior_available_on).astype("datetime64[ns]")
    facts[OCF_COMPARATIVE_LINEAGE[1]] = pd.to_datetime(facts[OCF_COMPARATIVE_LINEAGE[1]]).astype("datetime64[ns]")
    facts["calculation_receipt"] = facts.receipt
    facts["calculation_available_on"] = facts.financial_available_on
    facts = facts.rename(columns={name: f"acct_{name}" for name in desired})
    for name in TTM_LINEAGE:
        facts[name] = snapshot[name] if name in snapshot else pd.NA
    facts[TTM_LINEAGE[2]] = pd.to_datetime(facts[TTM_LINEAGE[2]]).astype("datetime64[ns]")
    if receipt_comp is not None and not receipt_comp.empty:
        reporting = receipt_comp.reported_prior_invalid_from
        eligible = receipt_comp.loc[receipt_comp.available_on.le(day) & (reporting.isna() | reporting.gt(day))].rename(
            columns={"rcept_no": "receipt", "available_on": "financial_available_on"})
        link = [key for key in FILING if key != "receipt_date"]
        facts = facts.merge(eligible[[*link, *RECEIPT_COMPARATIVE_FIELDS]], on=link,
                            how="left", validate="many_to_one")
    facts = facts.reindex(columns=[*facts, *(name for name in RECEIPT_COMPARATIVE_FIELDS if name not in facts)])
    rows = panel.merge(facts, on=FILING, how="left", validate="many_to_one")
    safe = (rows.issuer_timing_ok.eq(True) & rows.financial_timing_ok.eq(True)
            & rows.scope.isin(["CFS", "OFS"]) & rows.currency.eq("KRW") & rows.financial_available_on.le(day))
    if (rows.acct_prior_available_on.gt(day) | rows.calculation_available_on.gt(day) | rows[TTM_LINEAGE[2]].gt(day)
            | rows[f"acct_{OCF_COMPARATIVE_LINEAGE[1]}"].gt(day)).any():
        raise ValueError("Financial input after the decision date")
    before = before_metrics(rows)
    before["capex_ttm"] = before.capex_ttm.where(before.capex_ttm.ge(0))
    comparable_balance = pd.Series(True, index=rows.index)
    for name in ("assets", "liabilities"):
        old, new = finite(rows[name]), finite(rows[f"acct_{AMOUNTS[name]}"])
        comparable_balance &= old.isna() | old.eq(new)
    amounts = {}
    used_comparatives = {}
    for name, source in AMOUNTS.items():
        baseline = finite(rows[name])
        if name == "equity":
            # Preserve the project's parent-owner vs separate-equity convention.
            qualified = ((rows.scope.eq("CFS") & rows.equity_definition.eq("parent_attributable_equity"))
                         | (rows.scope.eq("OFS") & rows.equity_definition.eq("separate_total_equity")))
            baseline = finite(rows.roe_closing_equity).combine_first(baseline).where(
                qualified & rows.equity_currency.eq("KRW"))
        if name == "opening_equity":
            baseline = baseline.where(rows.opening_equity_currency.eq("KRW"))
        proposed = finite(rows[f"acct_{source}"])
        if name in {"assets", "liabilities"}:
            proposed = proposed.where(comparable_balance)
        fallback = {"prior_year_verified_assets": "reported_prior_assets",
                    "opening_equity": "reported_prior_owner_equity"}.get(name)
        if fallback:
            comparative = finite(rows[fallback])
            used_comparatives[name] = baseline.isna() & proposed.isna() & comparative.notna()
            proposed = proposed.combine_first(comparative)
        amounts[name] = baseline.combine_first(proposed).where(safe)
    a = amounts
    avg_assets = (positive(a["assets"]) + positive(a["prior_year_verified_assets"])) / 2
    roa_assets = positive(a["assets"].combine_first(finite(rows.acct_reported_assets)))
    roa_prior_assets = positive(a["prior_year_verified_assets"].combine_first(finite(rows.acct_prior_reported_assets)))
    roa_avg_assets = (roa_assets + roa_prior_assets) / 2
    avg_equity = (positive(a["equity"]) + positive(a["opening_equity"])) / 2
    total_equity = a["assets"] - a["liabilities"]
    prior_verified_assets = positive(finite(rows.acct_prior_verified_assets))
    prior_verified_liabilities = finite(rows.acct_prior_verified_liabilities)
    reported_prior_total_equity = finite(rows.reported_prior_total_equity)
    debt_ratio = (a["liabilities"].where(a["liabilities"].ge(0)) / positive(total_equity)).combine_first(
        finite(rows.acct_reported_debt_ratio).where(total_equity.isna()))
    verified_prior_total_equity = prior_verified_assets - prior_verified_liabilities.where(prior_verified_liabilities.ge(0))
    prior_total_for_roe = verified_prior_total_equity.combine_first(reported_prior_total_equity)
    average_total_for_roe = (total_equity.where(a["assets"].gt(0) & a["liabilities"].ge(0)) + prior_total_for_roe) / 2
    total_net_income = a[f"{TOTAL_INCOME}_ttm"].where(rows.scope.eq("CFS")).combine_first(
        a["net_income_ttm"].where(rows.scope.eq("OFS")))
    sales = positive(a["revenue_ttm"])
    market = positive(finite(rows.market_cap_krw))
    ocf = a["operating_cash_flow_ttm"]
    capex = before.capex_ttm.where(before.capex_ttm.ge(0)).combine_first(
        -(a["ppe_purchases_ttm"].where(a["ppe_purchases_ttm"].le(0))
          + a["intangible_purchases_ttm"].where(a["intangible_purchases_ttm"].le(0))))
    capex_q = -(a["ppe_purchases_q"].where(a["ppe_purchases_q"].le(0))
                + a["intangible_purchases_q"].where(a["intangible_purchases_q"].le(0)))
    fcf = before.ocf_based_fcf_ttm.combine_first(ocf - capex)
    gross = a["gross_profit_ttm"].combine_first(a["revenue_ttm"] - a["cost_of_sales_ttm"].where(
        a["cost_of_sales_ttm"].ge(0)))
    reconstructed = "|" + rows[TTM_LINEAGE[3]].astype("string").fillna("") + "|"
    cost_gross = a["revenue_ttm"] - a["cost_of_sales_ttm"].where(a["cost_of_sales_ttm"].ge(0))
    prefer_cost = (reconstructed.str.contains("|gross_profit|", regex=False)
                   & ~reconstructed.str.contains("|cost_of_sales|", regex=False)
                   & finite(rows.gross_profit_ttm).isna() & cost_gross.notna())
    gross = gross.where(~prefer_cost, cost_gross)
    quarterly_sales = positive(a["revenue_q"])
    quarterly_gross = a["gross_profit_q"].combine_first(
        a["revenue_q"] - a["cost_of_sales_q"].where(a["cost_of_sales_q"].ge(0)))
    ebit = a["operating_income_ttm"].combine_first(finite(rows.ebit_ttm).where(safe))
    roe_income = finite(rows.roe_numerator).where(safe & rows.roe_numerator_currency.eq("KRW")).combine_first(
        a["net_income_ttm"])
    ops = profitability_model.get_operating_margin
    debt = finite(rows[f"acct_direct_{INTEREST_DEBT}"])
    prior_debt = finite(rows[f"acct_prior_direct_{INTEREST_DEBT}"])
    avg_debt = (debt.where(debt.ge(0)) + prior_debt.where(prior_debt.ge(0))) / 2
    prior_total_equity = a["prior_year_verified_assets"] - finite(rows.acct_prior_verified_liabilities)
    avg_total_equity = (total_equity + prior_total_equity) / 2
    tax, pretax = a["income_tax_expense_ttm"], positive(a["profit_before_tax_ttm"])
    invested = (avg_total_equity + avg_debt).gt(0) & (tax / pretax).between(0, 1)
    candidates = {
        "ocf_yield": yield_from_multiple(ocf, market, valuation_model.get_price_to_cash_flow_ratio),
        "fcf_yield": yield_from_multiple(fcf, market, valuation_model.get_price_to_free_cash_flow_ratio),
        "roe_verified_ratio": profitability_model.get_return_on_equity(roe_income, avg_equity),
        "roe_total_equity": profitability_model.get_return_on_equity(
            total_net_income, average_total_for_roe.where(average_total_for_roe.ne(0))),
        "roa": profitability_model.get_return_on_assets(a["operating_income_ttm"], roa_avg_assets),
        "roa_net_income_ttm": profitability_model.get_return_on_assets(a["net_income_ttm"], avg_assets),
        "operating_margin_q": ops(a["operating_income_q"], quarterly_sales),
        "net_margin_q": profitability_model.get_net_profit_margin(a["net_income_q"], quarterly_sales),
        "gross_margin_q": profitability_model.get_gross_margin(quarterly_sales, quarterly_sales - quarterly_gross),
        "operating_margin_ttm": ops(a["operating_income_ttm"], sales),
        "net_margin_ttm": profitability_model.get_net_profit_margin(a["net_income_ttm"], sales),
        "gross_margin_ttm": profitability_model.get_gross_margin(sales, sales - gross),
        "asset_turnover": efficiency_model.get_asset_turnover_ratio(a["revenue_ttm"], avg_assets),
        "debt_to_equity": debt_ratio,
        "current_ratio": liquidity_model.get_current_ratio(
            a["current_assets"].where(a["current_assets"].ge(0)), positive(a["current_liabilities"])),
        "equity_ratio": total_equity / positive(a["assets"]),
        "ocf_ttm_symmetric_yoy": rows.acct_ocf_ttm_symmetric_yoy,
        "operating_cash_flow_ttm": ocf, "capex_ttm": capex, "ocf_based_fcf_ttm": fcf,
        "operating_cash_flow_q": a["operating_cash_flow_q"], "capex_q": capex_q,
        "cash_conversion_ratio": profitability_model.get_income_quality_ratio(ocf, positive(a["net_income_ttm"])),
        "interest_coverage_ratio": solvency_model.get_interest_coverage_ratio(ebit, positive(a["interest_expense_ttm"])),
        "accruals_ratio": (a["net_income_ttm"] - ocf) / avg_assets,
        "ocf_to_assets": profitability_model.get_cash_return_on_assets(ocf, positive(a["assets"])),
        "fcf_margin": profitability_model.get_net_profit_margin(fcf, sales),
        "roic": profitability_model.get_return_on_invested_capital(
            ebit.where(invested), tax, pretax, avg_total_equity.where(invested), avg_debt),
    }
    reasons = {}
    for name in ("revenue", "operating_income", "net_income"):
        current = a[f"{name}_q"]
        prior = finite(rows[f"acct_prior_{name}_q"])
        comparative = finite(rows[f"reported_prior_{name}_q"])
        used_comparatives[f"{name}_yoy"] = prior.isna() & comparative.notna()
        prior = prior.combine_first(comparative)
        candidates[f"{name}_yoy"] = current / positive(prior) - 1
        reasons[f"{name}_yoy"] = np.select(
            [prior.le(0), prior.isna(), current.isna()],
            ["nonpositive_prior_quarter", "missing_same_scope_prior_quarter", "missing_current_quarter"],
            default="unavailable_growth")
    reasons |= {
        "roe_verified_ratio": np.where(avg_equity.isna(), "missing_or_nonpositive_comparable_equity", "missing_income_ttm"),
        "roe_total_equity": np.where(average_total_for_roe.isna() | average_total_for_roe.eq(0),
                                     "missing_or_zero_average_total_equity", "missing_total_net_income_ttm"),
        "roa": np.select([roa_assets.isna(), roa_prior_assets.isna()],
                         ["missing_or_nonpositive_current_assets", "missing_or_nonpositive_prior_year_assets"],
                         default="missing_operating_income_ttm"),
        "roa_net_income_ttm": np.where(avg_assets.isna(), "missing_or_nonpositive_comparable_assets", "missing_income_ttm"),
        "operating_margin_q": np.where(quarterly_sales.isna(), "missing_or_nonpositive_revenue_quarter", "missing_operating_income_quarter"),
        "net_margin_q": np.where(quarterly_sales.isna(), "missing_or_nonpositive_revenue_quarter", "missing_net_income_quarter"),
        "gross_margin_q": np.where(quarterly_sales.isna(), "missing_or_nonpositive_revenue_quarter", "missing_gross_profit_or_cost_quarter"),
        "asset_turnover": np.where(avg_assets.isna(), "missing_or_nonpositive_comparable_assets", "missing_revenue_ttm"),
        "ocf_yield": np.where(market.isna(), "missing_or_nonpositive_market_cap", "missing_ocf_ttm"),
        "debt_to_equity": np.where(total_equity.le(0), "nonpositive_total_equity",
                                   "missing_or_conflicting_same_statement_liabilities_equity"),
        "fcf_yield": np.where(market.isna(), "missing_or_nonpositive_market_cap", "missing_fcf_ttm"),
        "gross_margin_ttm": np.where(sales.isna(), "missing_or_nonpositive_revenue_ttm", "missing_gross_profit_or_cost"),
        "operating_cash_flow_ttm": "missing_or_conflicting_contiguous_cash_flow_quarters",
        "operating_cash_flow_q": "missing_or_conflicting_cash_flow_quarter",
        "ocf_ttm_symmetric_yoy": np.where(ocf.isna(), "missing_current_ocf_ttm", "missing_prior_same_scope_ocf_ttm"),
        "capex_ttm": "missing_or_invalid_ppe_or_intangible_acquisition_quarters",
        "capex_q": "missing_or_invalid_ppe_or_intangible_acquisition_quarter",
        "ocf_based_fcf_ttm": np.where(ocf.isna(), "missing_ocf_ttm", "missing_capex_ttm"),
        "roic": np.where(avg_debt.isna(), "total_interest_bearing_debt_not_verified",
                         "missing_or_invalid_roic_capital_tax_or_operating_income"),
    }
    computed = pd.DataFrame(candidates, index=rows.index).apply(finite).where(safe, axis=0)
    if recovered is not None:
        if (recovered.filing_recovered & ~rows.calculation_receipt.eq(rows.receipt)).any():
            raise ValueError("A recovered filing is absent from the verified point-in-time history")
        saved = recovered[list(RECOVERED_FIELDS)].apply(finite).where(safe, axis=0)
        computed = computed.assign(**{name: saved[name].combine_first(computed[name]) for name in saved})
    after = before.combine_first(computed[list(REQUIRED_AND_LEGACY)])
    optional = rows.reindex(columns=OPTIONAL).apply(finite).combine_first(computed[list(OPTIONAL)])
    diagnostic = {}
    for metric, values in pd.concat([after, optional], axis=1).items():
        reason = np.where(~safe, "unverified_issuer_or_filing",
                          reasons.get(metric, "missing_or_nonpositive_required_accounts"))
        diagnostic[metric] = pd.Series(reason, index=rows.index).where(values.isna())
    metadata = rows[[*KEY, *FILING, "observed_eligible", "calculation_receipt", "calculation_available_on"]].copy()
    metadata["filing_recovered"] = rows.filing_recovered if "filing_recovered" in rows else False
    for name in TTM_LINEAGE:
        metadata[name] = rows[name]
    metadata["prior_comparison_receipt"] = rows.acct_prior_rcept_no
    metadata["prior_comparison_available_on"] = rows.acct_prior_available_on
    uses_comparative = before.ocf_ttm_symmetric_yoy.isna() & after.ocf_ttm_symmetric_yoy.notna()
    for col in OCF_COMPARATIVE_LINEAGE:
        metadata[col] = rows[f"acct_{col}"].where(uses_comparative)
        if recovered is not None:
            old_ocf = recovered["ocf_ttm_symmetric_yoy"].notna() & uses_comparative
            metadata[col] = metadata[col].where(~old_ocf, recovered[f"saved_{col}"])
    applied = pd.DataFrame({
        "roe_verified_ratio": used_comparatives["opening_equity"] & before.roe_verified_ratio.isna()
                              & after.roe_verified_ratio.notna(),
        "roe_total_equity": verified_prior_total_equity.isna() & reported_prior_total_equity.notna()
                            & before.roe_total_equity.isna() & after.roe_total_equity.notna(),
        **{name: used_comparatives["prior_year_verified_assets"] & before[name].isna() & after[name].notna()
           for name in ("roa", "roa_net_income_ttm", "asset_turnover")},
        **{name: used_comparatives[name] & before[name].isna() & after[name].notna()
           for name in ("revenue_yoy", "operating_income_yoy", "net_income_yoy")},
    })
    metadata["reported_comparative_metrics"] = ""
    for name in applied:
        row = applied[name]
        metadata.loc[row, "reported_comparative_metrics"] += name + "|"
    metadata["reported_comparative_metrics"] = metadata.reported_comparative_metrics.str.rstrip("|").replace("", pd.NA)
    return metadata, before, after, optional, pd.DataFrame(diagnostic), safe, amounts


def apply_metric_supplement(panel, supplement, *, revised_roa=False):
    """Apply the sidecar at an exact monthly security and filing key."""
    keys = [*KEY, *FILING]
    if revised_roa and "roa" in panel:
        retained = panel.get("roa_net_income_ttm", pd.Series(np.nan, index=panel.index))
        panel = panel.assign(roa_net_income_ttm=retained.combine_first(panel.roa)).drop(columns="roa")
    fields = [name for name in dict.fromkeys([*REQUIRED_AND_LEGACY, *AMOUNTS, *QUARTERLY_CASH_METRICS])
              if name in supplement]
    evidence = [name for name in (*OCF_COMPARATIVE_LINEAGE, "reported_comparative_metrics") if name in supplement]
    ttm_dates = [TTM_LINEAGE[2]] if TTM_LINEAGE[2] in supplement else []
    patch = supplement[keys + fields + evidence + ttm_dates].dropna(subset=keys)
    rows = panel.merge(patch.rename(columns={name: f"financial_metric_{name}" for name in fields + evidence + ttm_dates}),
                       on=keys, how="left", validate="one_to_one")
    timely = rows.financial_available_on.le(rows.dt)
    if ttm_dates:
        verified_on = pd.to_datetime(rows.pop(f"financial_metric_{TTM_LINEAGE[2]}"))
        timely &= verified_on.isna() | verified_on.le(rows.dt)
    for gate in ("issuer_timing_ok", "financial_timing_ok"):
        if gate in rows:
            timely &= rows[gate].fillna(False)
    applied, updates = {}, {}
    if all(name in evidence for name in OCF_COMPARATIVE_LINEAGE):
        comp_receipt = rows[f"financial_metric_{OCF_COMPARATIVE_LINEAGE[0]}"]
        comp_date = pd.to_datetime(rows[f"financial_metric_{OCF_COMPARATIVE_LINEAGE[1]}"])
        comparative_safe = (comp_receipt.isna() & comp_date.isna()
                            | comp_receipt.notna() & comp_date.le(rows.dt))
    else:
        comparative_safe = pd.Series(True, index=rows.index)
    for field in fields:
        gate = timely & comparative_safe if field == "ocf_ttm_symmetric_yoy" else timely
        incoming = finite(rows.pop(f"financial_metric_{field}")).where(gate)
        present = finite(rows[field]).notna() if field in rows else pd.Series(False, index=rows.index)
        applied[field] = incoming.notna() & ~present
        updates[field] = rows[field].where(present).combine_first(incoming) if field in rows else incoming
    for field in evidence:
        incoming = rows.pop(f"financial_metric_{field}")
        if field in OCF_COMPARATIVE_LINEAGE:
            incoming = incoming.where(applied.get("ocf_ttm_symmetric_yoy", pd.Series(False, index=rows.index)))
        else:
            retained = pd.Series("", index=rows.index, dtype="string")
            declared = incoming.astype("string").fillna("")
            for metric in ("roe_verified_ratio", "roe_total_equity", "roa", "roa_net_income_ttm", "asset_turnover",
                           "revenue_yoy", "operating_income_yoy", "net_income_yoy"):
                permitted = applied.get(metric, pd.Series(False, index=rows.index))
                selected = permitted & declared.str.split("|").map(lambda names: metric in names)
                retained.loc[selected] += metric + "|"
            incoming = retained.str.rstrip("|").replace("", pd.NA)
        updates[field] = rows[field].combine_first(incoming) if field in rows else incoming
    return pd.DataFrame(rows.to_dict("series") | updates, index=rows.index)
