"""Reproduce STEP 31 carried earnings and recover the original filing dates."""

import numpy as np
import pandas as pd

from .rim import erp
from .rim.revalue_with_earnings_yield import SUPPLEMENT, attach_supplement

KEY = ["dt", "market", "code"]
IDENTITY = ["isin", "listing_date", "spell"]
LINEAGE_DATES = ["period_end", "financial_available_on", "source_input_available_on",
                 "per_linked_period_end", "per_linked_financial_available_on"]


def replay(inputs, financial_path, rim_root):
    paths, expected = inputs.partitions(erp.PANEL_GLOB)
    source_names = [
        erp.INDEX_PATH.relative_to(erp.ROOT).as_posix(),
        f"{rim_root}/earnings_history.parquet",
        f"{rim_root}/earnings_2013q3.parquet",
        SUPPLEMENT.as_posix(),
        financial_path,
        f"{rim_root}/ep_recovery/erp_monthly.parquet",
        erp.RF_PATH.relative_to(erp.ROOT).as_posix(),
    ]
    sources = [inputs.find(name) for name in source_names]
    if expected != 13 or len(paths) != expected or any(path is None for path in sources):
        raise FileNotFoundError("STEP 31 carry replay inputs are incomplete")
    index_path, hist_path, q3_path, supplement_path, primary_path, saved_path, rf_path = sources
    calendar = erp.load_indices(index_path).index
    history = erp.load_earnings_history(hist_path, calendar=calendar, q3_path=q3_path)
    supplement = pd.read_parquet(supplement_path)
    sample = attach_supplement(erp.load_panel(paths=paths), supplement)
    values = erp.add_carry_forward_earnings(sample, hist=history).sort_values(["code", "dt"])
    check_erp(values, pd.read_parquet(saved_path), erp.load_risk_free(rf_path))

    fresh = values.ey_source.eq("fresh") & values.market_cap_krw.gt(0)
    origin_index = pd.Series(values.index, index=values.index).where(fresh).groupby(values.code).ffill()
    carried = values.loc[values.ey_source.eq("carry"), [*KEY, "ey_used", "market_cap_krw"]].reset_index(drop=True)
    origins = origin_index.loc[values.ey_source.eq("carry")].astype("int64")
    basis = values.loc[origins.to_numpy(), [*KEY, "ey_used", "market_cap_krw", "step32_ep_used"]].reset_index(drop=True)
    income = basis.ey_used * basis.market_cap_krw
    if not (np.isclose(carried.ey_used, income / carried.market_cap_krw, rtol=1e-13, atol=0).all()
            and (carried.dt - basis.dt).dt.days.between(0, erp.CARRY_DAYS).all()):
        raise ValueError("Replayed E/P differs from the identified carried earnings")

    fields = [*KEY, *IDENTITY, *LINEAGE_DATES, "net_income_ttm", "per_recovery_income_ttm_krw",
              "per_linked_verified_statement_scope"]
    evidence = pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)
    primary = pd.read_parquet(primary_path, columns=[*KEY, "earnings_yield_ttm",
                                                    "earnings_yield_ttm_available_on",
                                                    "earnings_yield_ttm_period_end"])
    basis = basis.merge(evidence, on=KEY, validate="many_to_one", how="left")
    basis = basis.merge(primary, on=KEY, validate="many_to_one", how="left")
    supplement = supplement.rename(columns={"earnings_yield_ttm": "supplement_yield"})
    basis = basis.merge(supplement[[*KEY, "supplement_yield", "ep_available_on", "ep_period_end"]],
                        on=KEY, validate="many_to_one", how="left")
    available, period = filing_dates(basis, income)
    return carried[KEY].assign(
        carry_ep=carried.ey_used, carry_origin_dt=basis.dt, carry_net_income_krw=income,
        carry_available_on=available, carry_period_end=period,
        **{f"carry_origin_{field}": basis[field] for field in IDENTITY},
    )


def filing_dates(basis, income):
    fields = [*LINEAGE_DATES, "earnings_yield_ttm_available_on", "earnings_yield_ttm_period_end",
              "ep_available_on", "ep_period_end"]
    for field in fields:
        basis[field] = pd.to_datetime(basis[field]).astype("datetime64[ns]")
    direct = (np.isclose(income, basis.net_income_ttm, rtol=1e-12, atol=0)
              & basis.financial_available_on.notna() & basis.period_end.notna())
    linked = (np.isclose(income, basis.per_recovery_income_ttm_krw, rtol=1e-12, atol=0)
              & basis.per_linked_verified_statement_scope.eq(True)
              & basis.per_linked_financial_available_on.notna() & basis.per_linked_period_end.notna())
    conflict = direct & linked & (basis.period_end.ne(basis.per_linked_period_end)
                                 | basis.financial_available_on.ne(basis.per_linked_financial_available_on))
    direct_date = basis[["financial_available_on", "source_input_available_on"]].max(axis=1)
    available = basis.per_linked_financial_available_on.where(linked).where(~direct, direct_date).mask(conflict)
    period = basis.per_linked_period_end.where(linked).where(~direct, basis.period_end).mask(conflict)
    primary = basis.ey_used.eq(basis.earnings_yield_ttm)
    supplemented = basis.step32_ep_used & basis.ey_used.eq(basis.supplement_yield)
    available = available.where(~primary, basis.earnings_yield_ttm_available_on)
    period = period.where(~primary, basis.earnings_yield_ttm_period_end)
    return available.where(~supplemented, basis.ep_available_on), period.where(~supplemented, basis.ep_period_end)


def check_erp(values, saved, rf):
    implied = pd.concat([erp.implied_raw(values, scope).assign(market_scope=scope).reset_index()
                         for scope in erp.SCOPES])
    expected = saved.loc[saved.method.eq("implied_ey_lf")]
    checked = expected.merge(implied, on=["dt", "market_scope"], validate="many_to_one")
    signal_dates = pd.DatetimeIndex(implied.dt.unique())
    rates = erp.rf_at(rf, signal_dates).set_axis(signal_dates)
    risk_free = np.where(checked.rf_tenor.eq("10y"), checked.dt.map(rates["10y"]), checked.dt.map(rates["3y"]))
    calculated = (checked.ey_lf - risk_free).where(
        checked.n_ey.ge(erp.MIN_FIRMS) & checked.cov_ey.ge(erp.MIN_COVERAGE))
    if len(checked) != 930 or not np.allclose(checked.erp, calculated, rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("STEP 31 replay did not match the saved ERP series")
