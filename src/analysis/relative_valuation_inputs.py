"""Build developer and internal-validation month-end inputs from verified STEP 77 files."""

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import VERSION_COLUMNS
from src.preprocessing.financial_preprocessing import sha256

FEATURES = ["roe_verified_ratio", "operating_margin", "revenue_yoy", "debt_to_equity"]
STAGE = "24_synchrony_relative_valuation"
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / f"{STAGE}.json"


def development_files(directory, start, end, holdout_first_year=2024):
    """Resolve only explicitly allowed years and reject accidental holdout execution."""
    if not 2014 <= start <= end < min(holdout_first_year, 2024):
        raise ValueError("STEP 24 covers 2014–2023 only.")
    files = [directory / f"{year}.parquet" for year in range(start, end+1)]
    for path in files:
        with path.open("rb") as stream:
            if stream.read(4) != b"PAR1":
                raise ValueError(f"Missing Parquet body for {path.name}.")
    return files


def manifest(files):
    return [{"input": f"STEP77/{path.name}", "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in files]


def load_months(con, file):
    con.read_parquet(str(file)).create_view("step77_year", replace=True)
    return con.sql("""
        with sessions as (
            select year(dt) as year, month(dt) as month,max(dt) as dt from step77_year
            where price_observed and krx_price_agrees group by all
        )
        select p.dt,p.market,p.code,p.corp_code,p.isin,p.listing_date,p.spell,
            p.scope,p.taxonomy_version,p.industry_raw,p.industry_date,p.industry_available_on,p.industry_publication_verified,
            p.issuer_available_on,p.issuer_verified,p.receipt,p.receipt_date,p.receipt_version,
            p.financial_available_on,p.source_input_available_on,p.period_end,p.valid_financial,
            p.close,p.price_observed,p.observed_eligible,p.krx_price_agrees,p.trading_status,
            p.raw_return,p.adjusted_price_return,p.bps_verified_krw,p.bps_fnguide_proxy_krw,p.pbr_verified,
            p.roe_verified_ratio,p.revenue_q,p.operating_income_q,p.revenue_yoy,p.operating_income_yoy,
            p.net_income_q,p.net_income_ttm,p.assets,p.liabilities,p.equity
        from step77_year p join sessions s using(dt) order by p.dt,p.market,p.code
    """).df()


def load_history(path, stop):
    history = pd.read_parquet(path, columns=VERSION_COLUMNS, filters=[("available_on","<=",pd.Timestamp(stop))])
    for col in ["ordering_end","period_end","receipt_date","available_on","max_input_available_date"]:
        history[col] = pd.to_datetime(history[col])
    history["corp_code"] = history.corp_code.astype("string")
    if history.available_on.gt(stop).any() or history.corp_code.dropna().map(
        lambda key: re.fullmatch(r"[0-9]{8}", key) is None
    ).any():
        raise ValueError("Ineligible history date or corporate identifier.")
    return history


def positive_finite(values):
    return np.isfinite(values) & values.gt(0)


def _timing(rows):
    decision = rows.dt
    issuer = (rows.issuer_verified.eq(True) & rows.corp_code.astype("string").str.fullmatch(r"[0-9]{8}",na=False)
              & rows.issuer_available_on.le(decision) & rows.listing_date.le(decision)
              & rows["isin"].notna() & rows.spell.notna())
    financial = (rows.valid_financial.eq(True) & rows.scope.isin(["CFS","OFS"]) & rows.receipt.notna()
                 & rows.period_end.lt(rows.receipt_date) & rows.receipt_date.lt(rows.financial_available_on)
                 & rows.source_input_available_on.le(rows.financial_available_on)
                 & rows.financial_available_on.le(decision))
    sector = (rows.industry_raw.astype("string").str.strip().fillna("").ne("")
              & rows.taxonomy_version.astype("string").str.strip().fillna("").ne("")
              & rows.industry_date.lt(rows.industry_available_on) & rows.industry_available_on.le(decision))
    return issuer.fillna(False), financial.fillna(False), sector.fillna(False)


def prepare_month(rows, leverage_threshold):
    """Keep every source row for quality counts, with explicit eligibility and missing risk."""
    rows = rows.copy()
    if rows.empty or rows.dt.nunique() != 1 or rows.duplicated(["market","code"]).any():
        raise ValueError("Expected one monthly snapshot with unique market and security keys.")
    if rows.dt.iloc[0].year>=2024:
        raise ValueError("Holdout data is outside month-end analysis.")
    issuer, financial, sector = _timing(rows)
    ordinary_trade = rows.observed_eligible.eq(True) & rows.price_observed.eq(True) & rows.krx_price_agrees.eq(True)
    unambiguous = ~rows.loc[issuer & ordinary_trade,"corp_code"].duplicated(keep=False)
    identity = pd.Series(False,index=rows.index)
    identity.loc[unambiguous.index] = unambiguous
    bps = positive_finite(rows.bps_verified_krw)
    pbr = positive_finite(rows.pbr_verified)
    consistent = pd.Series(np.isclose(rows.pbr_verified, rows.close/rows.bps_verified_krw.where(bps),
                                      rtol=1e-9,atol=1e-9),index=rows.index)
    valid_price = ordinary_trade & positive_finite(rows.close)
    rows["operating_margin"] = (rows.operating_income_q / rows.revenue_q.where(positive_finite(rows.revenue_q))).where(financial)
    total_equity = rows.assets - rows.liabilities
    rows["debt_to_equity"] = (rows.liabilities / total_equity.where(positive_finite(total_equity))).where(
        financial & np.isfinite(rows.assets) & rows.liabilities.ge(0) & np.isfinite(rows.liabilities))
    rows[FEATURES] = rows[FEATURES].where(financial, axis=0).replace([np.inf,-np.inf],np.nan)
    rows["feature_complete"] = rows[FEATURES].notna().all(axis=1)
    rows["valuation_pre_sector"] = identity & valid_price & financial & bps & pbr & consistent
    rows["valuation_dated_snapshot"] = rows.valuation_pre_sector & sector
    published_sector = rows.industry_publication_verified.fillna(False).astype(bool)
    rows["valuation_verified_sector"] = rows.valuation_dated_snapshot & published_sector
    rows["peer_eligibility_reason"] = np.select(
        [~valid_price, ~issuer, ~identity, ~financial, ~bps, ~pbr | ~consistent, ~sector,
         ~published_sector],
        ["trade_or_krx_price_unverified","dated_issuer_unverified","ambiguous_issuer_security",
         "filing_timing_scope_unverified","strict_bps_missing_or_nonpositive","strict_pbr_missing_or_inconsistent",
         "dated_industry_missing","industry_publication_unverified"],
        default="verified_sector_eligible")
    flags = pd.DataFrame({
        "current_and_ttm_loss": rows.net_income_q.lt(0) & rows.net_income_ttm.lt(0),
        "nonpositive_roe": rows.roe_verified_ratio.le(0),
        "revenue_decline": rows.revenue_yoy.lt(0),
        "operating_income_decline": rows.operating_income_yoy.lt(0),
        "high_debt_to_equity": rows.debt_to_equity.gt(leverage_threshold),
        "nonpositive_equity": rows.equity.le(0),
    },index=rows.index).astype("boolean")
    flags = flags.where(pd.DataFrame({
        "current_and_ttm_loss": rows.net_income_q.notna() & rows.net_income_ttm.notna(),
        "nonpositive_roe": rows.roe_verified_ratio.notna(),
        "revenue_decline": rows.revenue_yoy.notna(),
        "operating_income_decline": rows.operating_income_yoy.notna(),
        "high_debt_to_equity": rows.debt_to_equity.notna(),
        "nonpositive_equity": rows.equity.notna(),
    },index=rows.index) & np.asarray(financial)[:,None])
    rows["risk_flags_observed"] = flags.notna().sum(axis=1)
    rows["risk_flags_hit"] = flags.fillna(False).sum(axis=1)
    rows["risk_class"] = np.select([rows.risk_flags_hit.gt(0).to_numpy(bool),flags.notna().all(axis=1).to_numpy(bool)],
                                   ["risk_flag","no_flag_full_evidence"],default="incomplete_evidence")
    return rows.join(flags)


def source_checks(rows):
    """Audit source timing independently before selection."""
    issuer, financial, sector = _timing(rows)
    verified_time_violation = ~(
        rows.issuer_available_on.le(rows.dt)
        & rows.listing_date.le(rows.dt)
    )
    filing_time_violation = ~(
        rows.receipt_date.lt(rows.financial_available_on)
        & rows.source_input_available_on.le(rows.financial_available_on)
        & rows.financial_available_on.le(rows.dt)
    )
    counts = {"industry_after_anchor": int((rows.industry_raw.notna() & rows.industry_available_on.gt(rows.dt)).sum()),
              "verified_issuer_date_violation": int((rows.issuer_verified.eq(True) & verified_time_violation).sum()),
              "verified_filing_date_violation": int((rows.valid_financial.eq(True) & filing_time_violation).sum()),
              "future_used_in_valuation": int((rows.valuation_dated_snapshot & ~(issuer & financial & sector)).sum())}
    if any(counts.values()):
        raise ValueError(f"Price/issuer/filing lookahead in STEP 77 source: {counts}")
    return counts
