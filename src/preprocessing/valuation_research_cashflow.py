"""Receipt-scoped cash-flow, quarterization, and DCF input derivation."""

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import _symmetric_yoy
from .dart_account_aliases import ACCOUNT_ALIASES, CAPEX_PURCHASES

FLOW = {
    "operating_cash_flow": ("CF",),
    "ppe_purchases": ("CF",),
    "intangible_purchases": ("CF",),
    "depreciation": ("CF",),
    "amortization": ("CF",),
    "depreciation_and_amortization": ("CF",),
    "income_tax_expense": ("IS", "CIS"),
    "profit_before_tax": ("IS", "CIS"),
    "interest_expense": ("IS", "CIS"),
}
BALANCE = {name: ("BS",) for name in ("current_assets", "current_liabilities", "trade_receivables",
                                      "inventories", "trade_payables", "short_term_debt",
                                      "long_term_debt", "cash_and_equivalents")}
RECEIPT = ["corp_code", "rcept_no", "scope", "period_end", "receipt_date", "available_on"]


def read_cash_accounts(db, paths, calendar, *, extra_accounts=None):
    db.read_parquet([str(p) for p in paths], union_by_name=True).create_view("dart_cells", replace=True)
    # Match exact normalized labels or exact taxonomy IDs, retaining statement context.
    cases = []
    for metric, (identifiers, labels, statements) in ACCOUNT_ALIASES.items():
        codes = ", ".join(repr(identifier.lower()) for identifier in identifiers)
        concepts = ", ".join(f"'{label}'" for label in labels)
        scopes = ", ".join(repr(statement) for statement in statements)
        cases.append(f"""
            when sj_div in ({scopes}) and (
                regexp_replace(lower(coalesce(account_id,'')), '^(ifrs([-_]?full)?|dart)[_:]', '') in ({codes})
                or regexp_replace(account_nm, '\\s+', '', 'g') in ({concepts})) then '{metric}'
        """)
    statements_by_account = FLOW | BALANCE | (extra_accounts or {})
    account_list = ", ".join(f"'{name}'" for name in statements_by_account)
    capex = ", ".join(repr(name) for name in sorted(CAPEX_PURCHASES))
    stmt = " or ".join(f"(metric='{name}' and sj_div in ({', '.join(repr(x) for x in statements)}))"
                       for name, statements in statements_by_account.items())
    source = db.sql(f"""
        with identified as (
            select corp_code,rcept_no,fs_div as scope,period_start,period_end,receipt_date,available_on,
                sj_div,period_type,value_role,validation_status,source_unit,currency,try_cast(normalized_amount as double) as amount,
                coalesce(nullif(normalized_account,''), case {' '.join(cases)} end) as metric
            from dart_cells
        )
        select * exclude(amount), case when metric in ({capex}) then -abs(amount) else amount end as amount
        from identified where metric in ({account_list}) and ({stmt})
    """).df()
    diagnostics = source.groupby(["metric", "validation_status", "value_role", "currency"],
                                  dropna=False).size().rename("rows").reset_index()
    valid = (source.validation_status.eq("parsed") & source.value_role.eq("current")
             & source.currency.eq("KRW") & source.scope.isin(["CFS", "OFS"])
             & source.source_unit.notna() & np.isfinite(source.amount)
             & source.period_end.lt(source.receipt_date) & source.receipt_date.lt(source.available_on))
    rows = source.loc[valid].copy()
    receipt_day = pd.to_datetime(rows.rcept_no.str[:8], format="%Y%m%d", errors="coerce")
    days = rows.receipt_date.where(rows.receipt_date.ge(receipt_day), receipt_day)
    next_idx = calendar.searchsorted(days, side="right")
    rows = rows.loc[(receipt_day.notna() & (next_idx < len(calendar))).to_numpy()].copy()
    rows = rows.loc[rows.available_on.eq(calendar[next_idx[(receipt_day.notna() & (next_idx < len(calendar))).to_numpy()]])]
    keys = [*RECEIPT, "metric", "period_start", "period_type"]
    groups = rows.groupby(keys, dropna=False, sort=False).amount.agg(["min", "max"]).reset_index()
    unique = groups.loc[groups["min"].eq(groups["max"])].rename(columns={"min": "amount"})
    return unique.drop(columns="max"), diagnostics, len(groups) - len(unique)


def account_panel(history, accounts, *, extra_flows=(), extra_balances=()):
    """Attach uniquely documented current-period facts to the exact selected receipt."""
    if history.empty:
        return pd.DataFrame()
    cols = [*RECEIPT, "quarter", "fiscal_quarter"]
    rows = history[cols].drop_duplicates(RECEIPT).copy()
    end = rows.period_end.dt.to_period("M")
    rows["q_start"] = (end - 2).dt.start_time
    rows["fiscal_start"] = (end - (rows.fiscal_quarter.astype(int)*3-1)).dt.start_time
    facts = rows.merge(accounts, on=RECEIPT, how="inner", validate="one_to_many")
    is_balance = facts.metric.isin([*BALANCE, *extra_balances]) & facts.period_type.eq("instant")
    valid_flow = facts.metric.isin([*FLOW, *extra_flows]) & facts.period_type.isin(["quarter", "cumulative", "year"])
    standalone = valid_flow & facts.period_start.eq(facts.q_start)
    cumulative = valid_flow & facts.period_start.eq(facts.fiscal_start)
    facts = pd.concat([facts.loc[is_balance | standalone].assign(basis="direct"),
                       facts.loc[cumulative].assign(basis="ytd")], ignore_index=True)
    groups = facts.groupby([*RECEIPT, "basis", "metric"], sort=False, dropna=False).amount.agg(["min", "max"])
    amounts = groups["min"].where(groups["min"].eq(groups["max"])).unstack(["basis", "metric"])
    amounts.columns = [f"{basis}_{metric}" for basis, metric in amounts.columns]
    return rows.join(amounts, on=RECEIPT, validate="one_to_one")


def quarterize(panel, *, extra_flows=(), trusted_flows=()):
    """Use only contiguous quarters within the same issuer, scope and fiscal calendar."""
    rows = panel.sort_values(["corp_code", "scope", "period_end"]).copy()
    issuer = rows.groupby(["corp_code", "scope"], sort=False)
    prev = issuer.period_end.shift()
    adjacent = (rows.period_end.dt.to_period("M") - 3).eq(prev.dt.to_period("M"))
    fiscal_adjacent = rows.fiscal_quarter.eq(issuer.fiscal_quarter.shift().mod(4) + 1)
    regular = adjacent & fiscal_adjacent
    same_year = regular & rows.fiscal_start.eq(issuer.fiscal_start.shift()) & rows.fiscal_quarter.gt(1)
    quarterly = {}
    flows = [*FLOW, *extra_flows]
    for metric in flows:
        direct = rows.get(f"direct_{metric}", pd.Series(np.nan, index=rows.index))
        ytd = rows.get(f"ytd_{metric}", pd.Series(np.nan, index=rows.index))
        prev_ytd = ytd.groupby([rows.corp_code, rows.scope], sort=False).shift()
        difference = (ytd - prev_ytd).where(same_year)
        consistent = direct.isna() | difference.isna() | np.isclose(direct, difference, rtol=0, atol=0)
        quarter_amount = direct.combine_first(difference).where(consistent)
        if metric in trusted_flows:
            # A bulk cumulative cell cannot invalidate an exact-receipt quarter.
            trusted_direct = rows[f"trusted_direct_{metric}"]
            trusted_ytd = rows[f"trusted_ytd_{metric}"]
            trusted_previous = trusted_ytd.groupby([rows.corp_code, rows.scope], sort=False).shift()
            trusted_difference = (trusted_ytd - trusted_previous).where(same_year)
            trusted_consistent = (trusted_direct.isna() | trusted_difference.isna()
                                  | trusted_direct.eq(trusted_difference))
            trusted_quarter = trusted_direct.combine_first(trusted_difference)
            quarter_amount = trusted_quarter.combine_first(quarter_amount).where(trusted_consistent)
            verified = rows.get(f"verified_direct_{metric}")
            if verified is not None:
                quarter_amount = verified.combine_first(quarter_amount)
        if metric in CAPEX_PURCHASES:
            quarter_amount = quarter_amount.where(quarter_amount.le(0))
        quarterly[f"{metric}_q"] = quarter_amount
        if metric == "operating_cash_flow":
            rows["ocf_quarter_method"] = np.select(
                [~consistent, direct.notna(), difference.notna(), ytd.notna()],
                ["conflicting_standalone_and_difference", "reported", "same_fiscal_year_difference",
                 "missing_comparable_previous_cumulative"], default="no_verified_current_account")
            rows["ocf_current_cumulative"], rows["ocf_previous_cumulative"] = ytd, prev_ytd.where(same_year)
            rows["ocf_previous_source_available_on"] = issuer.available_on.shift().where(same_year)
    rows = rows.assign(**quarterly)
    for name in BALANCE:
        rows[name] = rows.get(f"direct_{name}", np.nan)
    signature = regular.groupby([rows.corp_code, rows.scope], sort=False)
    complete = regular & signature.shift(1).eq(True) & signature.shift(2).eq(True)
    q_columns = [f"{name}_q" for name in flows]
    ttm = rows.groupby(["corp_code", "scope"], sort=False)[q_columns].rolling(4, min_periods=4).sum()
    ttm = ttm.droplevel([0, 1]).reindex(rows.index).where(complete, axis=0)
    rows[[f"{name}_ttm" for name in flows]] = ttm
    # Positive CAPEX denotes cash spent. A missing component leaves the total missing.
    ppe = rows.ppe_purchases_ttm.where(rows.ppe_purchases_ttm.le(0))
    intangible = rows.intangible_purchases_ttm.where(rows.intangible_purchases_ttm.le(0))
    rows["capex_ttm"] = -(ppe + intangible)
    rows["ocf_based_fcf_ttm"] = rows.operating_cash_flow_ttm - rows.capex_ttm
    rows["da_ttm"] = rows.depreciation_and_amortization_ttm.combine_first(
        rows.depreciation_ttm + rows.amortization_ttm)
    rate = rows.income_tax_expense_ttm / rows.profit_before_tax_ttm.where(rows.profit_before_tax_ttm.gt(0))
    rows["effective_tax_rate"] = rate.where(rate.between(0, 1))
    rows["operating_nwc"] = rows.trade_receivables + rows.inventories - rows.trade_payables
    grouped = rows.groupby(["corp_code", "scope"], sort=False)
    previous_year = grouped.period_end.shift(4)
    year_match = ((rows.period_end.dt.to_period("M") - 12).eq(previous_year.dt.to_period("M"))
                  & rows.fiscal_quarter.eq(grouped.fiscal_quarter.shift(4)))
    ocf_prior = grouped.operating_cash_flow_ttm.shift(4).where(year_match)
    rows["ocf_ttm_symmetric_yoy"] = _symmetric_yoy(np.column_stack([
        ocf_prior, np.full((len(rows), 3), np.nan), rows.operating_cash_flow_ttm]),
        np.ones((len(rows), 5), dtype=int)).ravel()
    rows["change_in_operating_nwc"] = (rows.operating_nwc - grouped.operating_nwc.shift(4)).where(year_match)
    rows["borrowings_less_cash"] = rows.short_term_debt + rows.long_term_debt - rows.cash_and_equivalents
    return rows


def ocf_growth(rows, issuers, scope, quarters):
    selected = rows.loc[rows.scope.eq(scope) & rows.period_end.dt.is_quarter_end
                        & rows.fiscal_quarter.eq(rows.period_end.dt.quarter)]
    ttm = selected.pivot(index="corp_code", columns="quarter", values="operating_cash_flow_ttm")
    values = ttm.reindex(index=issuers, columns=quarters).to_numpy(float)
    return _symmetric_yoy(values, np.isfinite(values).astype(int))
