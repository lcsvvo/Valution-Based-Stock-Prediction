"""Point-in-time financial history and exact-period feature joins."""

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import _latest_calendar_quarters, _symmetric_yoy
from src.analysis.earnings_synchrony_reliability import snapshot_growth

from .valuation_research_cashflow import FLOW, BALANCE, RECEIPT, ocf_growth, quarterize
from .valuation_research_inputs import FILING

SCOPES = ("CFS", "OFS")


def verified_rows(history, day):
    known = history.loc[history.available_on.le(day)].copy()
    unknown = known.loc[known.ordering_end.isna(), "corp_code"]
    known = known.loc[~known.corp_code.isin(unknown)]
    keys = ["corp_code", "ordering_end"]
    newest = known.groupby(keys, sort=False).available_on.transform("max")
    latest = known.loc[known.available_on.eq(newest)].copy()
    verified = (latest.version_verified.fillna(False) & ~latest.duplicated(keys, keep=False)
                & latest.period_end.eq(latest.ordering_end) & latest.period_end.lt(latest.receipt_date)
                & latest.receipt_date.lt(latest.available_on) & latest.max_input_available_date.le(latest.available_on)
                & latest.scope.isin(SCOPES) & latest.currency.eq("KRW")
                & latest.fiscal_quarter.isin([1, 2, 3, 4]) & latest.period_end.dt.is_month_end)
    return latest.loc[verified].copy()


def filed_yoy(calendar_rows):
    rows = calendar_rows.sort_values(["corp_code", "scope", "period_end"]).copy()
    prior = rows[["corp_code", "scope", "quarter", "operating_income_q", "rcept_no",
                  "available_on", "verified_assets"]].copy()
    prior = prior.rename(columns={"verified_assets": "prior_year_verified_assets"})
    prior["quarter"] += 4
    rows = rows.merge(prior, on=["corp_code", "scope", "quarter"], how="left",
                      suffixes=("", "_prior"), validate="one_to_one")
    rows["step19_operating_yoy_symmetric"] = _symmetric_yoy(
        np.column_stack([rows.operating_income_q_prior, np.full((len(rows), 3), np.nan), rows.operating_income_q]),
        np.ones((len(rows), 5), dtype=int)).ravel()
    recent = rows.groupby(["corp_code", "scope"], sort=False).period_end.shift(3)
    contiguous = recent.dt.to_period("Q-DEC").eq(rows.period_end.dt.to_period("Q-DEC") - 3)
    ttm = rows.groupby(["corp_code", "scope"], sort=False).operating_income_q.rolling(4).sum()
    rows["step19_ebit_ttm"] = ttm.droplevel([0, 1]).reindex(rows.index).where(contiguous)
    return rows


def prior_fiscal_assets(verified):
    """Find assets for the same scope and fiscal quarter twelve months earlier."""
    period = ["corp_code", "scope", "period_end", "fiscal_quarter"]
    fields = ["verified_assets", "rcept_no", "available_on"]
    prior = verified.loc[verified.verified_assets.gt(0), [*period, *fields]].copy()
    prior["period_end"] = (prior.period_end.dt.to_period("M") + 12).dt.to_timestamp(how="end").dt.normalize()
    prior = prior.rename(columns={"verified_assets": "fiscal_prior_assets", "rcept_no": "fiscal_prior_receipt",
                                  "available_on": "fiscal_prior_available"})
    match = verified[[*RECEIPT, "fiscal_quarter"]].merge(prior, on=period, how="left", validate="many_to_one")
    return match.drop(columns="fiscal_quarter").rename(
        columns={"rcept_no": "receipt", "available_on": "financial_available_on"})


def snapshot(panel, history, accounts, day, settings):
    """Replay only receipt versions known at this market-wide decision date."""
    end = day.to_period("Q-DEC") - 1
    op_window = pd.period_range(end=end, periods=settings["window_quarters"], freq="Q-DEC")
    long_window = pd.period_range(end=end, periods=settings["window_quarters"] + 3, freq="Q-DEC")
    issuers = pd.Index(panel.loc[panel.issuer_timing_ok, "corp_code"].dropna().unique())
    window = history.loc[history.corp_code.isin(issuers) & (
        history.ordering_end.isna() | history.ordering_end.ge(long_window[0].start_time))]
    extended = _latest_calendar_quarters(window, issuers, day, pd.period_range(
        end=day.to_period("Q-DEC"), start=long_window[0], freq="Q-DEC"))
    trajectory = {scope: {} for scope in SCOPES}
    for scope, metric, _, values in snapshot_growth(window, issuers, day, end):
        trajectory[scope]["op" if metric == "operating_income_symmetric_yoy" else "rev"] = pd.DataFrame(
            values, index=issuers, columns=op_window[4:])
    annual = verified_rows(window, day)
    cash = annual.merge(accounts, on=["corp_code", "rcept_no", "scope", "period_end", "receipt_date", "available_on"],
                        how="left", validate="one_to_one", suffixes=("", "_account"))
    cash["quarter"] = cash.period_end.dt.to_period("Q-DEC")
    end_month = cash.period_end.dt.to_period("M")
    cash["fiscal_start"] = (end_month - (cash.fiscal_quarter.astype(int)*3-1)).dt.start_time
    cash = quarterize(cash)
    for scope in SCOPES:
        trajectory[scope]["ocf"] = pd.DataFrame(ocf_growth(cash, issuers, scope, long_window),
            index=issuers, columns=long_window[4:]).reindex(columns=op_window[4:])
    yoy = filed_yoy(extended)
    additional = ["step19_operating_yoy_symmetric", "step19_ebit_ttm", "operating_income_q_prior",
                  "rcept_no_prior", "available_on_prior", "history_source", "prior_year_verified_assets"]
    yoy = yoy.rename(columns={"rcept_no": "receipt", "available_on": "financial_available_on"})
    panel = panel.merge(yoy[[*FILING, *additional]], on=FILING, how="left", validate="many_to_one")
    panel = panel.merge(prior_fiscal_assets(annual), on=FILING, how="left", validate="many_to_one")
    recovered_assets = panel.prior_year_verified_assets.isna() & panel.fiscal_prior_assets.notna()
    panel["prior_year_verified_assets"] = panel.prior_year_verified_assets.combine_first(panel.pop("fiscal_prior_assets"))
    prior_available = panel.prior_year_verified_assets.notna()
    panel["prior_assets_receipt"] = panel.rcept_no_prior.where(
        ~recovered_assets, panel.pop("fiscal_prior_receipt")).where(prior_available)
    panel["prior_assets_available_on"] = panel.available_on_prior.where(
        ~recovered_assets, panel.pop("fiscal_prior_available")).where(prior_available)
    additional += ["prior_assets_receipt", "prior_assets_available_on"]
    cash_fields = [*(f"{name}_ttm" for name in FLOW), *BALANCE, "ocf_quarter_method", "operating_cash_flow_q",
                   "ocf_ttm_symmetric_yoy", "ocf_current_cumulative", "ocf_previous_cumulative",
                   "ocf_previous_source_available_on",
                   "capex_ttm", "ocf_based_fcf_ttm", "da_ttm", "effective_tax_rate", "operating_nwc",
                   "change_in_operating_nwc", "borrowings_less_cash"]
    cash_match = cash.rename(columns={"rcept_no": "receipt", "available_on": "financial_available_on"})
    panel = panel.merge(cash_match[[*FILING, *cash_fields]], on=FILING, how="left", validate="many_to_one")
    safe = panel.issuer_timing_ok & panel.financial_timing_ok
    panel[additional + cash_fields] = panel[additional + cash_fields].where(safe, axis=0)
    for status, scope in enumerate(SCOPES):
        in_scope = panel.scope.eq(scope) & safe
        for name in ("op", "ocf"):
            rows = trajectory[scope][name]
            counts = panel.corp_code.map(rows.notna().sum(axis=1))
            column = f"{name}_yoy_observations"
            if status == 0:
                panel[column] = counts.where(in_scope)
            else:
                panel[column] = panel[column].combine_first(counts.where(in_scope))
    panel["operating_yoy_reason"] = np.select(
        [panel.operating_income_yoy.notna(), ~safe,
         panel.step19_operating_yoy_symmetric.notna(), panel.history_source.notna(),
         panel.financial_available_on.notna() & panel.scope.isin(SCOPES)],
        ["official_year_over_year", "issuer_or_available_date_unverified",
         "symmetric_only_comparison_basis_differs", "missing_prior_quarter_or_amount",
         "no_same_receipt_period_scope_match"], default="no_financial_receipt")
    panel["ebit_ttm"] = panel.operating_income_ttm.combine_first(panel.step19_ebit_ttm)
    return panel, cash, trajectory


def dcf_columns(panel):
    industry = panel.industry_raw.astype("string")
    finance = industry.str.contains("금융|은행|증권|보험|투자회사|신탁|캐피탈", regex=True, na=False)
    # Broad group labels can include holding companies. Keep ambiguous sectors out.
    classified = panel.strict_industry & industry.notna() & ~industry.str.contains("기타|지주", na=False)
    nonfinancial = classified & ~finance
    panel["finance_class"] = np.select(
        [panel.industry_timing_ok & finance, nonfinancial], ["financial", "verified_nonfinancial"],
        default="unverified")
    panel["fcff_inputs_ready"] = panel[["ebit_ttm", "effective_tax_rate", "da_ttm", "capex_ttm",
                                        "change_in_operating_nwc"]].notna().all(axis=1)
    panel["fcff_ttm"] = (panel.ebit_ttm * (1-panel.effective_tax_rate) + panel.da_ttm - panel.capex_ttm
                         - panel.change_in_operating_nwc).where(nonfinancial)
    market_cap = panel.market_cap_krw.where(panel.market_cap_krw.gt(0))
    for name, field in [("ocf_yield", "operating_cash_flow_ttm"), ("fcf_yield", "ocf_based_fcf_ttm")]:
        panel[name] = panel[field] / market_cap
    panel["net_debt"] = np.nan  # Borrowings-only coverage does not establish all interest-bearing debt.
    panel["current_ratio"] = panel.current_assets / panel.current_liabilities.where(panel.current_liabilities.gt(0))
    panel["equity_ratio"] = (panel.assets - panel.liabilities) / panel.assets.where(panel.assets.gt(0))
    avg_assets = ((panel.assets + panel.prior_year_verified_assets) / 2).where(
        panel.assets.gt(0) & panel.prior_year_verified_assets.gt(0))
    panel["roa"] = panel.net_income_ttm / avg_assets
    panel["asset_turnover"] = panel.revenue_ttm / avg_assets
    for name in ("risk_free_rate", "market_risk_premium", "cost_of_debt", "discount_rate", "growth_rate"):
        panel[name] = np.nan
    return panel
