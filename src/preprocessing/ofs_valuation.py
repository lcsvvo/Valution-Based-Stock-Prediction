"""OFS valuation and coverage on the frozen issuer-quarter denominator."""

import numpy as np
import pandas as pd


ENTITY_QUARTER = ["corp_code", "report_period_end"]
KEY = ["ticker", *ENTITY_QUARTER]
ANCHOR = [*KEY, "rcept_no", "receipt_date", "available_date", "timing_verified"]
SCOPE = "financial_statement_scope"
CAP = ["market_cap_krw", "market_cap_state"]
ACCOUNTS = {
    "revenue": ("revenue_q", "separate_revenue_q"),
    "operating_income": ("operating_income_q", "separate_operating_income_q"),
    "net_income": ("net_income_q", "separate_net_income_q"),
    "equity": ("equity", "separate_equity"),
}
MULTIPLES = {
    "PER_OFS": ("separate_net_income_ttm", "nonpositive_earnings"),
    "PBR_OFS": ("separate_equity", "nonpositive_equity"),
    "PSR_OFS": ("separate_revenue_ttm", "nonpositive_revenue"),
}
RATIOS = (*MULTIPLES, "ROE_OFS")
FLOWS = tuple(account for account in ACCOUNTS if account != "equity")


def _unique_quarters(frame, fields):
    result = frame[fields].set_index(ENTITY_QUARTER)
    if not result.index.is_unique:
        raise ValueError("Duplicate issuer-quarter key")
    if result.index.to_frame(index=False).isna().any().any() or result.ticker.fillna("").eq("").any():
        raise ValueError("Missing company, period or ticker in issuer-quarter denominator")
    return result


def _same_anchors(reference, other, fields):
    """Reorder another frame to the frozen issuer-quarter keys and verify published anchor identity."""
    columns = list(dict.fromkeys([*ANCHOR, *fields]))
    index = _unique_quarters(reference, ANCHOR)
    ordered = _unique_quarters(other, columns)
    if len(index) != len(ordered) or not index.index.isin(ordered.index).all():
        raise ValueError("CFS and OFS denominator keys differ")
    ordered = ordered.reindex(index.index)
    for col in ["ticker", "rcept_no", "receipt_date", "available_date", "timing_verified"]:
        if not index[col].eq(ordered[col]).fillna(False).all():
            raise ValueError(f"Issuer-quarter anchor differs in {col}")
    return ordered.reset_index()[columns]


def _numbers(frame, name):
    values = pd.to_numeric(frame[name], errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def _reasons(index, *checks):
    """Return the first applicable reason, in precedence order."""
    return pd.Series(np.select(
        [bad.fillna(True).to_numpy(dtype=bool) for bad, _ in checks],
        [reason for _, reason in checks],
        default="",
    ), index=index)


def _ratio(result, name, value, reasons):
    invalid = reasons.eq("") & ~np.isfinite(value)
    result[name] = value.where(reasons.eq("") & ~invalid)
    result[f"{name}_reason"] = reasons.mask(invalid, "nonfinite_calculation")


def add_ofs_valuations(ofs_panel, cfs_panel):
    """Use the frozen panel's verified same-ticker trading-date market cap in base KRW units.

    The trade date is the financial availability date. This cap is only available at the close
    of that day's session. ROE uses the window's opening equity and the closing equity.
    """
    if not ofs_panel[SCOPE].eq("OFS").fillna(False).all():
        raise ValueError("OFS ratios require an exclusively OFS financial panel")
    panel = ofs_panel.reset_index(drop=True)
    market = _same_anchors(panel, cfs_panel, CAP)
    issuer_per_session = market.groupby(["ticker", "available_date"]).corp_code.nunique()
    if issuer_per_session.gt(1).any():
        raise ValueError("Market-cap ticker and session map to multiple companies")
    result = panel[ANCHOR + [SCOPE]].copy()
    timing_bad = ~result.timing_verified.eq(True) | result.available_date.isna()
    cap = _numbers(market, "market_cap_krw")
    cap_valid = cap.gt(0) & market.market_cap_state.eq("valid").fillna(False) & ~timing_bad
    result["market_cap_krw"] = cap.where(cap_valid)
    result["market_cap_state"] = market.market_cap_state
    result["market_cap_currency"] = pd.Series("KRW", index=result.index).where(cap_valid)
    result["market_cap_available_date"] = result.available_date.where(cap_valid)
    for name, (account, nonpositive) in MULTIPLES.items():
        amount = _numbers(panel, account)
        currency = panel[f"{account}_currency"]
        reasons = _reasons(
            result.index,
            (timing_bad, "timing_unverified"),
            (amount.isna(), "financial_missing"),
            (~currency.eq("KRW").fillna(False), "currency_mismatch"),
            (amount.le(0), nonpositive),
            (~cap_valid & market.market_cap_state.eq("not_yet_traded").fillna(False), "not_yet_traded"),
            (~cap_valid, "market_cap_missing"),
        )
        _ratio(result, name, cap / amount.where(amount.gt(0)), reasons)

    income = _numbers(panel, "separate_net_income_ttm")
    closing = _numbers(panel, "separate_equity")
    opening = _numbers(panel, "opening_separate_equity")
    currency = panel.separate_net_income_ttm_currency
    same_currency = (currency.fillna("").ne("") & currency.eq(panel.separate_equity_currency).fillna(False)
                     & currency.eq(panel.opening_separate_equity_currency).fillna(False))
    average = closing / 2 + opening / 2
    reasons = _reasons(
        result.index,
        (timing_bad, "timing_unverified"),
        (income.isna(), "financial_missing"),
        (closing.isna(), "closing_equity_missing"),
        (opening.isna(), "opening_equity_missing"),
        (~same_currency, "currency_mismatch"),
        (average.eq(0), "zero_average_equity"),
    )
    result["average_equity_OFS"] = average.where(~timing_bad & same_currency)
    _ratio(result, "ROE_OFS", income / average.where(average.ne(0)), reasons)
    return result


def coverage_table(cfs_panel, ofs_panel, valuations):
    """Count finite standalone quarterly flows and current equity on the same frozen anchors."""
    cfs_columns = list(column[0] for column in ACCOUNTS.values())
    ofs_columns = list(column[1] for column in ACCOUNTS.values())
    ttm_columns = [f"separate_{account}_ttm" for account in FLOWS]
    panel = ofs_panel.reset_index(drop=True)
    cfs = _same_anchors(panel, cfs_panel, ["scope", *cfs_columns])
    values = _same_anchors(panel, valuations, [SCOPE, *RATIOS])
    known = panel.timing_verified.eq(True)
    cfs_present = pd.DataFrame({metric: _numbers(cfs, column).notna() & known
                               & cfs.scope.eq("CFS").fillna(False)
                               for metric, column in zip(ACCOUNTS, cfs_columns)})
    ofs_eligible = panel[SCOPE].eq("OFS").fillna(False) & known
    ofs_present = pd.DataFrame({metric: _numbers(panel, column).notna() & ofs_eligible
                               for metric, column in zip(ACCOUNTS, ofs_columns)})
    ttm = pd.DataFrame({metric: _numbers(panel, column).notna() & ofs_eligible
                        for metric, column in zip(FLOWS, ttm_columns)})
    val_eligible = values[SCOPE].eq("OFS").fillna(False) & ofs_eligible
    val = pd.DataFrame({name: _numbers(values, name).notna() & val_eligible for name in RATIOS})
    years = pd.to_datetime(panel.report_period_end).dt.year
    annual = [(str(year), years.eq(year)) for year in sorted(years.dropna().unique())]
    records = []

    for year, selected in [("all", pd.Series(True, index=panel.index)), *annual]:
        denominator = int(selected.sum())

        def collect(section, metric, flags):
            for statistic, flag in flags.items():
                count = int(flag.loc[selected].sum())
                records.append({"section": section, "year": year, "metric": metric, "statistic": statistic,
                                "firm_quarters": count, "denominator": denominator,
                                "rate": count / denominator if denominator else None})

        def comparison(section, metric, left, right):
            collect(section, metric, {
                "cfs_available": left, "ofs_available": right, "cfs_only": left & ~right,
                "ofs_only": right & ~left, "both": left & right, "neither": ~left & ~right,
                "either": left | right,
            })

        for metric in ACCOUNTS:
            comparison("account_coverage", metric, cfs_present[metric], ofs_present[metric])
        comparison("firm_quarter_coverage", "any_account", cfs_present.any(axis=1), ofs_present.any(axis=1))
        comparison("firm_quarter_coverage", "all_four_accounts", cfs_present.all(axis=1), ofs_present.all(axis=1))
        for metric in FLOWS:
            collect("ofs_ttm", metric, {"available": ttm[metric]})
        collect("ofs_ttm", "any_flow", {"available": ttm.any(axis=1)})
        collect("ofs_ttm", "all_three_flows", {"available": ttm.all(axis=1)})
        for name in RATIOS:
            collect("ofs_valuation", name, {"available": val[name]})
    return pd.DataFrame(records)


def valuation_checks(ofs_panel, cfs_panel, valuations):
    """Validate ratio availability, arithmetic, currencies and cap identity against the frozen anchors."""
    panel = ofs_panel.reset_index(drop=True)
    market = _same_anchors(panel, cfs_panel, CAP)
    valuation_fields = [SCOPE, *CAP, "market_cap_currency", "market_cap_available_date",
                        "average_equity_OFS", *RATIOS, *(f"{ratio}_reason" for ratio in RATIOS)]
    values = _same_anchors(panel, valuations, valuation_fields)
    valid_timing = panel.timing_verified.eq(True) & panel.available_date.notna()
    frozen_cap = _numbers(market, "market_cap_krw")
    expected_cap = frozen_cap.where(valid_timing & frozen_cap.gt(0) & market.market_cap_state.eq("valid"))
    recorded_cap = _numbers(values, "market_cap_krw")
    cap_inconsistent = ((expected_cap.notna() | recorded_cap.notna()) & expected_cap.ne(recorded_cap))
    expected_date = panel.available_date.where(expected_cap.notna())
    cap_wrong_date = ((values.market_cap_available_date.notna() | expected_date.notna())
                      & values.market_cap_available_date.ne(expected_date))
    cap_state_ok = (values.market_cap_state.eq(market.market_cap_state).fillna(False)
                    | (values.market_cap_state.isna() & market.market_cap_state.isna()))
    checks = {
        "ofs_valuation_scope_mismatch": (~values[SCOPE].eq("OFS").fillna(False)).sum(),
        "ofs_market_cap_value_mismatch": cap_inconsistent.sum(),
        "ofs_market_cap_date_mismatch": cap_wrong_date.sum(),
        "ofs_market_cap_state_mismatch": (~cap_state_ok).sum(),
        "ofs_market_cap_not_krw": (recorded_cap.notna() & ~values.market_cap_currency.eq("KRW").fillna(False)).sum(),
    }
    for name, (account, _) in MULTIPLES.items():
        denominator = _numbers(panel, account)
        eligible = (valid_timing & expected_cap.notna() & denominator.gt(0)
                    & panel[f"{account}_currency"].eq("KRW").fillna(False))
        expected = (expected_cap / denominator.where(denominator.gt(0))).where(eligible)
        _check_ratio(checks, values, name, expected)

    opening = _numbers(panel, "opening_separate_equity")
    closing = _numbers(panel, "separate_equity")
    income = _numbers(panel, "separate_net_income_ttm")
    currency = panel.separate_net_income_ttm_currency
    eligible = (valid_timing & currency.fillna("").ne("") & currency.eq(panel.separate_equity_currency).fillna(False)
                & currency.eq(panel.opening_separate_equity_currency).fillna(False))
    average = (opening / 2 + closing / 2).where(eligible)
    _check_ratio(checks, values, "ROE_OFS", income / average.where(average.ne(0)))
    checks["ofs_roe_average_equity_mismatch"] = (~np.isclose(
        _numbers(values, "average_equity_OFS"), average, rtol=1e-12, atol=0, equal_nan=True,
    )).sum()
    return pd.DataFrame([{"check": check, "count": int(count), "expected": 0} for check, count in checks.items()])


def _check_ratio(checks, values, name, expected):
    expected = expected.where(np.isfinite(expected))
    actual = _numbers(values, name)
    checks[f"{name}_value_mismatch"] = (~np.isclose(
        actual, expected, rtol=1e-12, atol=0, equal_nan=True,
    )).sum() + (values[name].notna() & actual.isna()).sum()
    checks[f"{name}_missing_reason_mismatch"] = (values[f"{name}_reason"].fillna("").eq("") != actual.notna()).sum()
