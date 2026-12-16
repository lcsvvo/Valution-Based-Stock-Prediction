"""PIT-safe use of disclosed prior-year operating cash flow in annual filings."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis.comparability_synchrony import _symmetric_yoy

from .dart_additional_facts import valuation_account
from .dart_account_aliases import CAPEX_PURCHASES
from .dart_archive_repair_rules import decimal
from .filing_facts import ASSETS, LIABILITIES, OF_EQUITY, QUARTER, TOTAL_EQUITY
from .financial_metric_ttm import TTM_ACCOUNTS
from .valuation_research_cashflow import quarterize


PERIOD = ["corp_code", "scope", "period_end"]
OCF_INPUTS = ("direct_operating_cash_flow", "ytd_operating_cash_flow")
LINEAGE = ("ocf_comparative_receipt", "ocf_comparative_available_on")
RECEIPT_COMPARATIVE_FIELDS = ("reported_prior_revenue_q", "reported_prior_operating_income_q",
                             "reported_prior_net_income_q", "reported_prior_assets", "reported_prior_owner_equity",
                             "reported_prior_total_equity")
COMPARATIVE_COLUMNS = [*PERIOD, "source_receipt", "source_period_end", "source_available_on",
                       "invalid_from", "annual_ocf"]
RAW_FIELDS = ["corp_code", "rcept_no", "requested_scope", "fs_div", "bsns_year", "reprt_code",
              "receipt_status", "sj_div", "currency", "account_id", "account_nm", "frmtrm_nm", "frmtrm_amount"]
LEDGER_FIELDS = ["corp_code", "rcept_no", "available_date", "available_date_source", "period_year",
                 "period_month", "bsns_year", "reprt_code", "amend_may_change_numbers", "fye_assumed"]
YTD_COMPARATIVE_FIELDS = [f"reported_prior_ytd_{name}" for name in TTM_ACCOUNTS]
INTERIM_PERIOD_LABEL = {"11013": "1분기|첫분기", "11012": "반기|2분기누적|상반기", "11014": "3분기|9개월"}


def _source_ledger(path):
    ledger = pd.read_parquet(path, columns=LEDGER_FIELDS)
    valid = (ledger.reprt_code.isin(QUARTER) & ledger.fye_assumed.eq(False)
             & ledger.available_date_source.eq("next_trading_day"))
    ledger = ledger.loc[valid].dropna(subset=["period_year", "period_month", "bsns_year", "available_date"]).copy()
    ledger["available_date"] = pd.to_datetime(ledger.available_date).astype("datetime64[ns]")
    ledger["period_end"] = pd.to_datetime({"year": ledger.period_year, "month": ledger.period_month, "day": 1}
                                         ) + pd.offsets.MonthEnd(0)
    return ledger.drop_duplicates()


def _verified_comparison_period(filing, prior, current, row):
    if (filing.available_date != row.available_on or filing.period_end != row.period_end
            or filing.reprt_code != row.reprt_code or int(filing.bsns_year) != int(row.bsns_year)):
        return None, None
    prior = prior.loc[prior.bsns_year.eq(int(row.bsns_year) - 1) & prior.reprt_code.eq(row.reprt_code)]
    known = prior.loc[prior.available_date.lt(row.available_on)]
    if known.empty:
        return None, None
    amendments = pd.concat([prior, current], ignore_index=True)
    later = (amendments.reprt_code.eq(row.reprt_code) & amendments.available_date.gt(row.available_on)
             & amendments.amend_may_change_numbers.fillna(True))
    return known, amendments.loc[later, "available_date"].min()


def read_annual_ocf_comparatives(raw, ledger_path, history):
    """Read only exact matched, KRW annual CF comparatives with an official clock."""
    if not set(RAW_FIELDS).issubset(pq.ParquetFile(raw).schema_arrow.names):
        return pd.DataFrame(columns=COMPARATIVE_COLUMNS)
    rows = pd.read_parquet(raw, columns=RAW_FIELDS, filters=[
        ("receipt_status", "=", "listed_receipt_match"), ("reprt_code", "=", "11011"),
        ("sj_div", "=", "CF"), ("currency", "=", "KRW"),
    ])
    rows = rows.loc[rows.frmtrm_nm.notna() & rows.frmtrm_nm.ne("") & rows.frmtrm_amount.notna()
                    & rows.requested_scope.isin(["CFS", "OFS"])
                    & (rows.fs_div.isna() | rows.fs_div.eq("") | rows.fs_div.eq(rows.requested_scope))].copy()
    mask = [valuation_account(row.account_id or "", row.account_nm or "", row.requested_scope, "CF")
            == "operating_cash_flow" for row in rows.fillna("").itertuples(index=False)]
    rows = rows.loc[mask].copy()
    rows["annual_ocf"] = rows.frmtrm_amount.map(decimal)
    rows["bsns_year"] = pd.to_numeric(rows.bsns_year, errors="coerce")
    rows = rows.loc[rows.annual_ocf.map(lambda amount: amount is not None and amount.is_finite())]
    rows = rows.rename(columns={"requested_scope": "scope"})
    keys = ["corp_code", "scope", "rcept_no"]
    candidates = rows[[*keys, "bsns_year", "reprt_code", "annual_ocf"]].dropna().drop_duplicates()
    candidates = candidates.loc[~candidates.duplicated(keys, keep=False)]
    verified = history.loc[history.version_verified.fillna(False) & history.fiscal_quarter.eq(4)
                           & history.currency.eq("KRW"), [*keys, "period_end", "available_on"]].drop_duplicates()
    verified = verified.loc[~verified.duplicated(keys, keep=False)]
    candidates = candidates.merge(verified, on=keys, how="inner", validate="one_to_one")
    ledger = _source_ledger(ledger_path)
    by_receipt = ledger.groupby(["corp_code", "rcept_no"], sort=False)
    by_period = ledger.groupby(["corp_code", "period_end"], sort=False)
    output = []
    for row in candidates.itertuples(index=False):
        if (row.corp_code, row.rcept_no) not in by_receipt.groups:
            continue
        filing = by_receipt.get_group((row.corp_code, row.rcept_no))
        if len(filing) != 1:
            continue
        filing = filing.iloc[0]
        prior_end = (row.period_end.to_period("M") - 12).end_time.normalize()
        prior_key = (row.corp_code, prior_end)
        if prior_key not in by_period.groups:
            continue
        prior = by_period.get_group(prior_key)
        current = by_period.get_group((row.corp_code, row.period_end))
        proof, invalid_from = _verified_comparison_period(filing, prior, current, row)
        if proof is None:
            continue
        output.append((row.corp_code, row.scope, prior_end, row.rcept_no, row.period_end, row.available_on,
                       invalid_from, float(row.annual_ocf)))
    return pd.DataFrame(output, columns=COMPARATIVE_COLUMNS)


def read_receipt_comparatives(raw, ledger_path, history):
    """Extract prior quarter income and prior annual balances disclosed by the current receipt."""
    fields = [*RAW_FIELDS, "frmtrm_q_nm", "frmtrm_q_amount"]
    if not set(fields).issubset(pq.ParquetFile(raw).schema_arrow.names):
        return pd.DataFrame()
    rows = pd.read_parquet(raw, columns=fields, filters=[
        [("receipt_status", "=", "listed_receipt_match"), ("currency", "=", "KRW"),
         ("sj_div", "in", ["IS", "CIS"]), ("reprt_code", "in", ["11013", "11012", "11014"])],
        [("receipt_status", "=", "listed_receipt_match"), ("currency", "=", "KRW"),
         ("sj_div", "=", "BS"), ("reprt_code", "=", "11011")],
    ])
    rows = rows.loc[rows.requested_scope.isin(["CFS", "OFS"]) & (
        rows.fs_div.isna() | rows.fs_div.eq("") | rows.fs_div.eq(rows.requested_scope))].copy()
    if rows.empty:
        return pd.DataFrame()
    is_balance = rows.sj_div.eq("BS")
    reported = rows.frmtrm_amount.where(is_balance, rows.frmtrm_q_amount)
    label = rows.frmtrm_nm.where(is_balance, rows.frmtrm_q_nm)
    rows = rows.loc[reported.notna() & label.notna() & label.ne("")].copy()
    labels = rows[["account_id", "account_nm", "requested_scope", "sj_div"]].astype("string").fillna("")
    rows["metric"] = [valuation_account(row.account_id, row.account_nm, row.requested_scope, row.sj_div)
                      for row in labels.itertuples(index=False)]
    is_balance = rows.sj_div.eq("BS")
    cfs = rows.requested_scope.eq("CFS")
    profit = (cfs & rows.metric.eq("parent_net_income") | ~cfs & rows.metric.eq("separate_net_income"))
    fields = (is_balance & (rows.metric.isin([ASSETS, LIABILITIES])
                            | cfs & rows.metric.isin([TOTAL_EQUITY, "parent_equity"])
                            | ~cfs & rows.metric.eq(OF_EQUITY))
              | ~is_balance & (rows.metric.isin(["revenue", "operating_income"]) | profit))
    rows.loc[profit, "metric"] = "net_income"
    rows = rows.loc[fields].copy()
    rows["amount"] = reported.loc[rows.index].map(decimal)
    rows["bsns_year"] = pd.to_numeric(rows.bsns_year, errors="coerce")
    rows = rows.loc[rows.amount.map(lambda amount: amount is not None and amount.is_finite())]
    rows = rows.rename(columns={"requested_scope": "scope"})
    keys = ["corp_code", "scope", "rcept_no", "reprt_code", "bsns_year"]
    unique = rows[[*keys, "metric", "amount"]].dropna().drop_duplicates()
    unique = unique.loc[~unique.duplicated([*keys, "metric"], keep=False)]
    if unique.empty:
        return pd.DataFrame()
    wide = unique.pivot(index=keys, columns="metric", values="amount").reset_index()
    context = ["corp_code", "scope", "rcept_no"]
    known = history.loc[history.version_verified.fillna(False) & history.currency.eq("KRW"),
                        [*context, "period_end", "available_on", "fiscal_quarter"]].drop_duplicates()
    known = known.loc[~known.duplicated(context, keep=False)]
    wide = wide.merge(known, on=context, how="inner", validate="many_to_one")
    ledger = _source_ledger(ledger_path)
    by_receipt = ledger.groupby(["corp_code", "rcept_no"], sort=False)
    by_period = ledger.groupby(["corp_code", "period_end"], sort=False)
    output = []
    for row in wide.to_dict("records"):
        row = pd.Series(row)
        source, end = (row.corp_code, row.rcept_no), (row.corp_code, row.period_end)
        prior_key = (row.corp_code, (row.period_end.to_period("M") - 12).end_time.normalize())
        if (source not in by_receipt.groups or prior_key not in by_period.groups
                or end not in by_period.groups or row.fiscal_quarter != QUARTER[row.reprt_code]):
            continue
        filing = by_receipt.get_group(source)
        if len(filing) != 1:
            continue
        proof, invalid = _verified_comparison_period(filing.iloc[0], by_period.get_group(prior_key),
                                                      by_period.get_group(end), row)
        if proof is None:
            continue
        revenue = operating = income = assets = owner = total_equity = None
        if row.reprt_code == "11011":
            total = row.get(TOTAL_EQUITY if row.scope == "CFS" else OF_EQUITY)
            asset, liability = row.get(ASSETS), row.get(LIABILITIES)
            if pd.notna(asset) and pd.notna(liability) and pd.notna(total) and asset > 0 and liability >= 0 and asset == liability + total:
                assets = asset
                owner = row.get("parent_equity") if row.scope == "CFS" else total
                total_equity = total
        else:
            revenue, operating, income = (row.get(name) for name in ("revenue", "operating_income", "net_income"))
        values = [float(value) if pd.notna(value) else np.nan
                  for value in (revenue, operating, income, assets, owner, total_equity)]
        if any(np.isfinite(values)):
            output.append((row.corp_code, row.scope, row.rcept_no, row.period_end, row.available_on, invalid, *values))
    columns = ["corp_code", "scope", "rcept_no", "period_end", "available_on", "reported_prior_invalid_from",
               *RECEIPT_COMPARATIVE_FIELDS]
    result = pd.DataFrame(output, columns=columns)
    return result.loc[~result.duplicated(context, keep=False)]


def read_prior_ytd_comparatives(raw, ledger_path, history):
    """Use the current interim filing's explicit prior-year cumulative comparison."""
    fields = [*RAW_FIELDS, "frmtrm_q_nm", "frmtrm_add_amount"]
    if not set(fields).issubset(pq.ParquetFile(raw).schema_arrow.names):
        return pd.DataFrame()
    rows = pd.read_parquet(raw, columns=fields, filters=[
        ("receipt_status", "=", "listed_receipt_match"), ("currency", "=", "KRW"),
        ("reprt_code", "in", list(INTERIM_PERIOD_LABEL)), ("sj_div", "in", ["CF", "IS", "CIS"]),
    ])
    cash = rows.sj_div.eq("CF")
    amounts = rows.frmtrm_amount.where(cash, rows.frmtrm_add_amount)
    label = rows.frmtrm_nm.where(cash, rows.frmtrm_q_nm.combine_first(rows.frmtrm_nm))
    label = label.astype("string").str.replace(r"\s+", "", regex=True)
    stated = pd.Series(False, index=rows.index)
    for code, pattern in INTERIM_PERIOD_LABEL.items():
        stated |= rows.reprt_code.eq(code) & label.str.contains(pattern, na=False)
    eligible = stated & amounts.notna() & rows.requested_scope.isin(["CFS", "OFS"]) & (
        rows.fs_div.isna() | rows.fs_div.eq("") | rows.fs_div.eq(rows.requested_scope))
    rows = rows.loc[eligible].copy()
    if rows.empty:
        return pd.DataFrame()
    labels = rows[["account_id", "account_nm", "requested_scope", "sj_div"]].astype("string").fillna("")
    rows["metric"] = [valuation_account(r.account_id, r.account_nm, r.requested_scope, r.sj_div)
                      for r in labels.itertuples(index=False)]
    net = ((rows.requested_scope.eq("CFS") & rows.metric.eq("parent_net_income"))
           | (rows.requested_scope.eq("OFS") & rows.metric.eq("separate_net_income")))
    rows.loc[net, "metric"] = "net_income"
    rows = rows.loc[rows.metric.isin(TTM_ACCOUNTS)].rename(columns={"requested_scope": "scope"})
    rows["amount"] = amounts.loc[rows.index].map(decimal)
    rows = rows.loc[rows.amount.map(lambda value: value is not None and value.is_finite())].copy()
    acquisition = rows.metric.isin(CAPEX_PURCHASES)
    rows.loc[acquisition, "amount"] = rows.loc[acquisition, "amount"].map(lambda value: -abs(value))
    rows["bsns_year"] = pd.to_numeric(rows.bsns_year, errors="coerce")
    context = ["corp_code", "scope", "rcept_no"]
    keys = [*context, "reprt_code", "bsns_year"]
    unique = rows[[*keys, "metric", "amount"]].dropna().drop_duplicates()
    unique = unique.loc[~unique.duplicated([*keys, "metric"], keep=False)]
    if unique.empty:
        return pd.DataFrame()
    amount_fields = list(TTM_ACCOUNTS)
    wide = unique.pivot(index=keys, columns="metric", values="amount").reindex(columns=amount_fields).reset_index()
    known = history.loc[history.version_verified.fillna(False) & history.currency.eq("KRW"),
                        [*context, "period_end", "available_on", "fiscal_quarter"]].drop_duplicates()
    known = known.loc[~known.duplicated(context, keep=False)]
    wide = wide.merge(known, on=context, how="inner", validate="many_to_one")
    ledger = _source_ledger(ledger_path)
    by_receipt = ledger.groupby(["corp_code", "rcept_no"], sort=False)
    by_period = ledger.groupby(["corp_code", "period_end"], sort=False)
    output = []
    for row in wide.itertuples(index=False):
        prior_end = (row.period_end.to_period("M") - 12).end_time.normalize()
        receipt = (row.corp_code, row.rcept_no)
        prior, current = (row.corp_code, prior_end), (row.corp_code, row.period_end)
        if (receipt not in by_receipt.groups or prior not in by_period.groups or current not in by_period.groups
                or row.fiscal_quarter != QUARTER[row.reprt_code]):
            continue
        filing = by_receipt.get_group(receipt)
        if len(filing) != 1:
            continue
        proof, invalid = _verified_comparison_period(
            filing.iloc[0], by_period.get_group(prior), by_period.get_group(current), row)
        if proof is not None:
            values = [float(getattr(row, name)) if pd.notna(getattr(row, name)) else np.nan for name in amount_fields]
            output.append((row.corp_code, row.scope, row.rcept_no, row.period_end, row.available_on, invalid, *values))
    columns = [*context, "period_end", "available_on", "reported_prior_invalid_from", *YTD_COMPARATIVE_FIELDS]
    return pd.DataFrame(output, columns=columns)


def fill_ocf_growth(timeline, comparatives, asof):
    """Rebuild only missing prior OCF growth, never the original historical accounts."""
    timeline = timeline.assign(ocf_comparative_receipt=pd.NA, ocf_comparative_available_on=pd.NaT)
    if timeline.empty or comparatives is None or comparatives.empty:
        return timeline
    current = timeline.loc[timeline.ocf_ttm_symmetric_yoy.isna() & timeline.operating_cash_flow_ttm.notna()]
    if current.empty:
        return timeline
    allowed = comparatives.source_available_on.le(asof) & (
        comparatives.invalid_from.isna() | comparatives.invalid_from.gt(asof))
    references = timeline.loc[timeline.fiscal_quarter.eq(4),
                              ["corp_code", "scope", "rcept_no", "period_end", "available_on"]].rename(
        columns={"rcept_no": "source_receipt", "period_end": "source_period_end",
                 "available_on": "source_available_on"})
    inputs = comparatives.loc[allowed & comparatives.corp_code.isin(current.corp_code)]
    inputs = inputs.merge(references, on=list(references), how="inner", validate="many_to_one")
    inputs = inputs.drop_duplicates()
    inputs = inputs.loc[~inputs.duplicated(PERIOD, keep=False)]
    if inputs.empty:
        return timeline

    # Use a separate cash-flow timeline, with the accounting period and its
    # later source date tracked separately. Other metrics see the original rows.
    fields = [*PERIOD, "fiscal_quarter", "fiscal_start", "available_on", *OCF_INPUTS]
    cash = timeline.reindex(columns=fields).loc[timeline.corp_code.isin(inputs.corp_code)]
    cash = cash.merge(inputs[[*PERIOD, "source_receipt", "source_available_on", "annual_ocf"]],
                      on=PERIOD, how="outer", validate="one_to_one")
    missing_annual = (cash.fiscal_quarter.eq(4) & cash[list(OCF_INPUTS)].isna().all(axis=1)
                      | cash.fiscal_quarter.isna())
    use = cash.annual_ocf.notna() & missing_annual
    cash.loc[use, "ytd_operating_cash_flow"] = cash.loc[use, "annual_ocf"]
    cash.loc[use, "fiscal_quarter"] = 4
    cash.loc[use, "fiscal_start"] = (cash.loc[use, "period_end"].dt.to_period("M") - 11).dt.start_time
    cash.loc[use, "available_on"] = cash.loc[use, "source_available_on"]
    cash[LINEAGE[0]] = cash.source_receipt.where(use)
    cash[LINEAGE[1]] = cash.source_available_on.where(use)
    cash = quarterize(cash)
    for name in LINEAGE:
        windows = cash[name].groupby([cash.corp_code, cash.scope], sort=False)
        for lag in (1, 2, 3):
            cash[name] = cash[name].combine_first(windows.shift(lag))
    prior = cash.loc[cash.operating_cash_flow_ttm.notna() & cash[LINEAGE[0]].notna(),
                     [*PERIOD, "fiscal_quarter", "operating_cash_flow_ttm", *LINEAGE]].copy()
    prior["period_end"] = (prior.period_end.dt.to_period("M") + 12).dt.to_timestamp(how="end").dt.normalize()
    prior = prior.rename(columns={"operating_cash_flow_ttm": "comparative_prior_ocf"})
    match = current[["operating_cash_flow_ttm", *PERIOD, "fiscal_quarter"]].rename_axis(
        "current_row").reset_index().merge(
        prior, on=[*PERIOD, "fiscal_quarter"], how="inner", validate="one_to_one")
    if not match.empty:
        values = np.column_stack([match.comparative_prior_ocf, np.full((len(match), 3), np.nan),
                                  match.operating_cash_flow_ttm])
        growth = _symmetric_yoy(values, np.ones((len(match), 5), dtype=int)).ravel()
        idx = match.current_row.to_numpy()
        timeline.loc[idx, "ocf_ttm_symmetric_yoy"] = growth
        timeline.loc[idx, LINEAGE[0]] = match[LINEAGE[0]].to_numpy()
        timeline.loc[idx, LINEAGE[1]] = match[LINEAGE[1]].to_numpy()
    return timeline
