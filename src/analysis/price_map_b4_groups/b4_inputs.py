"""Verified B-4 valuation gates and leave-one-out peer median."""
import numpy as np
import pandas as pd
from src.analysis.investment_universe_eda import FIELDS, liquidity_filters

KEYS = ["dt", "market", "taxonomy_version", "industry_raw", "scope"]
VALUES = ["daily_pbr", "latest_report_bps_krw", "quarter_roe"]
PIT_FIELDS = [
    "corp_code", "issuer_available_on", "industry_date", "industry_available_date",
    "industry_publication_verified", "scope", "receipt_date", "rcept_no", "period_end",
    "available_on", "max_input_available_date", "version_verified", "ambiguous_version",
    "equity", "currency", *VALUES,
]

def true(frame, name):
    return frame[name].eq(True).fillna(False)

def finite(series):
    return np.isfinite(series).fillna(False)

def valuation_checks(f, year):
    if f[["dt", "code"]].isna().any().any() or not f.dt.dt.year.eq(year).all():
        raise ValueError(f"Missing or out-of-partition key in {year}")
    issuer = f.corp_code.astype("string").str.fullmatch(r"[0-9]{8}", na=False)
    linked = issuer & f.issuer_available_on.le(f.dt)
    financial = (true(f, "version_verified") & f.ambiguous_version.eq(False).fillna(False)
                 & f.rcept_no.notna() & f.receipt_date.lt(f.available_on)
                 & f.period_end.le(f.receipt_date) & f.available_on.le(f.dt)
                 & f.max_input_available_date.le(f.available_on))
    industry = (f.industry_date.lt(f.industry_available_date)
                & f.industry_available_date.le(f.dt) & f[KEYS].notna().all(axis=1))
    bps = f.latest_report_bps_krw
    usable_bps_or_missing = bps.isna() | (finite(bps) & bps.gt(0))
    eligible = (linked & financial & industry & usable_bps_or_missing & f.scope.isin(["CFS", "OFS"])
                & f.currency.eq("KRW").fillna(False) & finite(f.equity) & f.equity.gt(0)
                & finite(f.daily_pbr) & f.daily_pbr.gt(0))
    counts = {
        "duplicate_security_day": f.duplicated(["dt", "code"]).sum(),
        "issuer_date_in_future": f.issuer_available_on.gt(f.dt).sum(),
        "filing_available_in_future": f.available_on.gt(f.dt).sum(),
        "financial_input_after_availability": f.max_input_available_date.gt(f.available_on).sum(),
        "industry_available_in_future": f.industry_available_date.gt(f.dt).sum(),
        "in_universe_before_listing": (true(f, "in_universe") & f.dt.lt(f.listing_date)).sum(),
        "unverified_industry_publication_labeled": (f.industry_raw.notna() & ~true(f, "industry_publication_verified")).sum(),
        "negative_equity": f.equity.lt(0).sum(), "zero_equity": f.equity.eq(0).sum(),
        "negative_bps": f.latest_report_bps_krw.lt(0).sum(), "zero_bps": f.latest_report_bps_krw.eq(0).sum(),
        "nonpositive_pbr": f.daily_pbr.le(0).sum(), "negative_roe": f.quarter_roe.lt(0).sum(),
        "unverified_filing_with_pbr": (f.daily_pbr.notna() & ~financial).sum(),
    }
    for col in VALUES:
        counts[f"{col}_missing"] = f[col].isna().sum()
        counts[f"{col}_nonfinite"] = (f[col].notna() & ~finite(f[col])).sum()
    return linked, financial, industry, eligible, counts

def peer_median(frame, keys):
    """Exact sorted leave-one-out median, after restricting to unique issuers per date."""
    ranked = frame.loc[frame[keys].notna().all(axis=1)].sort_values([*keys, "daily_pbr"], kind="stable")
    groups = ranked.groupby(keys, sort=False, observed=True).daily_pbr
    order = groups.cumcount().to_numpy()
    size = groups.transform("size").to_numpy(dtype=int)
    start = np.arange(len(ranked)) - order
    lower, upper = np.maximum(size - 2, 0) // 2, (size - 1) // 2
    values = ranked.daily_pbr.to_numpy(float)
    left = values[start + lower + ((order <= lower) & (size > 1))]
    right = values[start + upper + ((order <= upper) & (size > 1))]
    return pd.DataFrame({"peers": size - 1, "median": np.where(size > 1, (left + right) / 2, np.nan)},
                        index=ranked.index).reindex(frame.index)
