"""Reconstruct the same twelve-month period from verified cumulative statements."""

import numpy as np
import pandas as pd

from .dart_account_aliases import CAPEX_PURCHASES
from .filing_facts import TOTAL_INCOME


INCOME = ("revenue", "operating_income", "net_income", TOTAL_INCOME, "gross_profit", "cost_of_sales")
TTM_ACCOUNTS = ("operating_cash_flow", "ppe_purchases", "intangible_purchases", *INCOME)
TTM_LINEAGE = ("ttm_prior_annual_receipt", "ttm_prior_same_period_receipt",
               "ttm_inputs_available_on", "ttm_reconstructed_accounts",
               "ttm_agreeing_accounts", "ttm_disagreeing_accounts", "ttm_prior_comparative_receipt")


def fill_verified_ttm(timeline):
    """Prefer observed quarters, then use an equivalent 12-month reported amount."""
    out = timeline.assign(ttm_prior_annual_receipt=pd.NA, ttm_prior_same_period_receipt=pd.NA,
                          ttm_inputs_available_on=pd.NaT, ttm_reconstructed_accounts="",
                          ttm_agreeing_accounts="", ttm_disagreeing_accounts="",
                          ttm_prior_comparative_receipt=pd.NA)
    accounts = [name for name in TTM_ACCOUNTS if f"ytd_{name}" in out]
    if out.empty or not accounts:
        return out
    identity = ["corp_code", "scope"]
    ytd = [f"ytd_{name}" for name in accounts]
    fields = [*identity, "period_end", "fiscal_start", "fiscal_quarter", "rcept_no", "available_on", *ytd]
    comparative = out[fields].copy()
    year_start = (out.period_end.dt.to_period("M") - 11).dt.start_time
    annual = out.fiscal_quarter.eq(4) & out.fiscal_start.eq(year_start)
    fiscal_months = out.period_end.dt.to_period("M").astype("int64") - out.fiscal_start.dt.to_period("M").astype("int64") + 1
    regular_ytd = (out.period_end.dt.is_month_end & out.fiscal_start.dt.is_month_start
                   & fiscal_months.eq(out.fiscal_quarter * 3))
    # Account preparation already aligns each cumulative cell with the
    # fiscal start for its verified receipt and report quarter.
    comparative.loc[~regular_ytd, ytd] = np.nan
    lookups = out[identity].copy()
    # Match quarter/year boundaries using period months, including non-December fiscal years.
    lookups["prior_end"] = (out.period_end.dt.to_period("M") - 12).dt.end_time.dt.normalize()
    lookups["annual_end"] = out.fiscal_start - pd.Timedelta(days=1)
    lookups["prior_start"] = out.fiscal_start - pd.DateOffset(years=1)
    lookups["fiscal_quarter"] = out.fiscal_quarter
    prior = comparative.rename(columns={name: "prior_" + name for name in fields if name not in [*identity, "fiscal_quarter"]})
    prior = prior.rename(columns={"prior_period_end": "prior_end", "prior_fiscal_start": "prior_start"})
    annual_reports = comparative.loc[annual].drop(columns="fiscal_quarter")
    annual_reports = annual_reports.rename(columns={name: "annual_" + name for name in annual_reports if name not in identity})
    annual_reports = annual_reports.rename(columns={"annual_period_end": "annual_end", "annual_fiscal_start": "prior_start"})
    reference = lookups.merge(prior, on=[*identity, "prior_end", "prior_start", "fiscal_quarter"],
                              how="left", validate="many_to_one")
    reference = reference.merge(annual_reports, on=[*identity, "annual_end", "prior_start"],
                                how="left", validate="many_to_one")
    reference.index = out.index
    bridge_used = pd.Series(False, index=out.index)
    direct_prior_used = bridge_used.copy()
    reported_prior_used = bridge_used.copy()
    for account, amount in zip(accounts, ytd, strict=True):
        field = f"{account}_ttm"
        old = out[field]
        reported = comparative[amount]
        direct_prior = reference[f"prior_{amount}"]
        stated_prior = out.get(f"reported_prior_{amount}", pd.Series(np.nan, index=out.index))
        bridge = reference[f"annual_{amount}"] + reported - direct_prior.combine_first(stated_prior)
        bridge = bridge.where(regular_ytd & out.fiscal_quarter.isin([1, 2, 3]))
        fallback = reported.where(annual).combine_first(bridge)
        fallback = fallback.where(np.isfinite(fallback))
        if account in CAPEX_PURCHASES:
            fallback = fallback.where(fallback.le(0))
        if account == "cost_of_sales":
            fallback = fallback.where(fallback.ge(0))
        comparable = old.notna() & fallback.notna()
        # STEP 01 E08/E09 tolerance expressed in KRW, anchored to the four-quarter sum.
        agrees = (old - fallback).abs().le(np.maximum(1_000, 0.001 * old.abs()))
        out.loc[comparable & agrees, "ttm_agreeing_accounts"] += account + "|"
        out.loc[comparable & ~agrees, "ttm_disagreeing_accounts"] += account + "|"
        use = old.isna() & fallback.notna()
        out[field] = old.combine_first(fallback)
        out.loc[use, TTM_LINEAGE[3]] += account + "|"
        bridge_used |= use & ~annual
        direct_prior_used |= use & ~annual & direct_prior.notna()
        reported_prior_used |= use & ~annual & direct_prior.isna()
    out[TTM_LINEAGE[0]] = reference.annual_rcept_no.where(bridge_used)
    out[TTM_LINEAGE[1]] = reference.prior_rcept_no.where(direct_prior_used)
    out["ttm_prior_comparative_receipt"] = out.rcept_no.where(reported_prior_used)
    last = pd.concat([out.available_on, reference.prior_available_on, reference.annual_available_on], axis=1).max(axis=1)
    out[TTM_LINEAGE[2]] = out.available_on.where(~bridge_used, last).where(out[TTM_LINEAGE[3]].ne(""))
    for column in TTM_LINEAGE[3:6]:
        out[column] = out[column].str.rstrip("|").replace("", pd.NA)
    return out
