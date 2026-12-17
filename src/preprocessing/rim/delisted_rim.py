"""STEP 31 RIM for delisted-history rows of the STEP 39 panel, with the team's own rules.

The STEP 31 inputs (beta, Ke, BPS) cover only the 301,764 STEP 30 rows, so delisted-history rows
added in STEP 39 have no RIM. This command applies the same rules to those rows only::

    python -m src.preprocessing.rim.delisted_rim

beta  : raw 252-day beta (= panel ``ctl_beta252``), winsorised at the same month and market 1%/99%
        bounds of the STEP 31 cross-section, Blume adjusted (0.67b + 0.33); missing beta takes the
        same-month industry median of STEP 31 measured betas (>= 5 peers), then the market median;
        KOSDAQ rows are scaled by ``beta_kosdaq_on_kospi`` of the month (beta.py).
Ke    : Rf + beta_kospi_scale x ERP with the month's primary Rf and ERP of the STEP 31 EP recovery,
        floored at Rf and capped at 30% (cost_of_equity.py).
BPS   : bps.py hierarchy with the inputs that exist for these rows: filing equity / KRX listed shares
        (``filing_listed``; listed shares = market cap / close) -> KRX published BPS of dt
        (``krx_published``). Equity is the STEP 10 filing equity (CFS parent / OFS separate; PR #132 unit-corrected v3
        for filings received before 2024, the original extract after), then the
        PR #114 equity for filings STEP 10 lacks, public on dt,
        period end within six months, same scope as the ROE when known; a filing BPS more than 100x off the KRX BPS
        (unit errors fix_unit cannot place, e.g. equity of 10^16 KRW) is not used; unit slips are fixed with
        ``bps.fix_unit`` against the KRX BPS.
ROE   : panel ``q_roe`` with the PR #134 unit corrections.
RIM   : ``rim.compute_rim`` no-growth and persistence. Constant growth needs the payout inputs, which
        STEP 31 does not have for these rows, so it stays empty.
Panel: the PR #131 panel with the PR #134 ROE corrections and the new RIM values (with evidence) filled
into empty ``v_rim_nogrowth`` / ``v_rim_persist`` cells. Every other value is left untouched; SPAC rows are
kept and marked by ``is_spac`` (excluded in the models).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import beta as beta_rules
from .bps import fix_unit
from .cost_of_equity import apply_guard
from .rim import DEFAULT_OMEGA, compute_rim

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "data/processed/39_vqcm_panel/20261213_delisted_financial_recovered/vqcm_panel.parquet"
ROE_FIX = ROOT / "data/processed/39_vqcm_panel/20261213_delisted_financial_roe_unit_corrected/vqcm_panel_development_roe_corrections.parquet"
S31 = ROOT / "data/processed/31_rim_inputs"
RIM_S31 = S31 / "ep_recovery/rim_valuation_monthly.parquet"
EQUITY = ROOT / "outputs/quarterly_financial_supplement/financial_history_supplement.parquet"
FACTS = ROOT / "data/processed/filing_and_valuation/10_filing_financials/filing_facts_full.parquet"
FACTS_V3 = ROOT / "data/processed/filing_and_valuation/10_filing_financials/filing_facts_development_unit_corrected_v3.parquet"
V3_BEFORE = "2024-01-01"  # PR #132 unit-corrected copy covers filings received before 2024
DEFINITION = {"parent_equity": "parent_attributable_equity", "separate_equity": "separate_total_equity"}
OUT = ROOT / "data/processed/39_vqcm_panel/20261214_delisted_rim"
KEY = ["dt", "market", "code"]
KE_CAP = 0.30
MAX_KRX_GAP = 100.0  # filing BPS more than 100x off the KRX BPS is a unit error left by fix_unit
LAG_MONTHS = 6
MIN_PEERS = 5


def ns(values):
    return pd.to_datetime(values).astype("datetime64[ns]")


def load_panel(path):
    cols = [*KEY, "corp_code", "close", "ctl_beta252", "ctl_mcap", "krx_bps", "industry_raw", "industry_available_on",
            "q_roe", "q_roe_scope", "q_roe_available_on", "q_roe_period_end", "v_rim_nogrowth", "is_spac"]
    panel = pd.read_parquet(path, columns=cols)
    for c in ("dt", "industry_available_on", "q_roe_available_on", "q_roe_period_end"):
        panel[c] = ns(panel[c])
    fix = pd.read_parquet(ROE_FIX, columns=[*KEY, "q_roe", "q_roe_scope"]).assign(dt=lambda d: ns(d.dt))
    panel = panel.merge(fix.rename(columns={"q_roe": "roe_fix", "q_roe_scope": "roe_fix_scope"}), on=KEY, how="left")
    panel["q_roe"] = panel.roe_fix.combine_first(panel.q_roe)
    panel["q_roe_scope"] = panel.roe_fix_scope.combine_first(panel.q_roe_scope)
    return panel.drop(columns=["roe_fix", "roe_fix_scope"])


def betas(rows, reference):
    """beta.prepare_beta on the target rows, with bounds and fill medians from the STEP 31 cross-section."""
    ref = reference.assign(dt=ns(reference.dt))
    bounds = ref.groupby(["dt", "market"]).beta_raw.quantile([.01, .99]).unstack()
    bounds.columns = ["lo", "hi"]
    out = rows[KEY].join(rows[["ctl_beta252"]].rename(columns={"ctl_beta252": "beta_raw"}))
    out = out.join(bounds, on=["dt", "market"])
    out["beta_winsorised"] = out.beta_raw.clip(lower=out.lo, upper=out.hi)
    out["beta_adj_measured"] = beta_rules.blume(out.beta_winsorised)
    industry = rows.industry_raw.where(rows.industry_available_on.le(rows.dt))
    measured = ref.dropna(subset=["beta_adj_measured"])
    ind = measured.groupby(["dt", "market", "industry_raw"]).beta_adj_measured.agg(["median", "count"])
    ind = ind[ind["count"] >= MIN_PEERS]["median"].rename("ind_med")
    mkt = measured.groupby(["dt", "market"]).beta_adj_measured.median().rename("mkt_med")
    out = out.assign(industry_raw=industry).join(ind, on=["dt", "market", "industry_raw"]).join(mkt, on=["dt", "market"])
    has = out.beta_adj_measured.notna()
    out["beta_own_index"] = out.beta_adj_measured.where(has, out.ind_med.where(out.ind_med.notna(), out.mkt_med))
    out["beta_source"] = np.select([has, out.ind_med.notna(), out.mkt_med.notna()],
                                   ["measured", "industry_median", "market_median"], "missing")
    scale = pd.read_parquet(S31 / "market_beta_monthly.parquet", columns=["dt", "beta_kosdaq_on_kospi"])
    out = out.join(scale.assign(dt=ns(scale.dt)).drop_duplicates("dt").set_index("dt"), on="dt")
    out["beta_kospi_scale"] = out.beta_own_index * np.where(out.market.eq("KOSDAQ"), out.beta_kosdaq_on_kospi, 1.0)
    return out[["beta_raw", "beta_own_index", "beta_source", "beta_kospi_scale"]]


def cost_of_equity(rows, beta):
    """Ke with the month's Rf and ERP used by the STEP 31 RIM (one value per month)."""
    rate = pd.read_parquet(RIM_S31, columns=["dt", "rf", "erp"]).assign(dt=lambda d: ns(d.dt))
    rate = rate.dropna().drop_duplicates("dt").set_index("dt")
    rf, erp = rows.dt.map(rate.rf), rows.dt.map(rate.erp)
    ke, floored, capped = apply_guard(rf + beta.beta_kospi_scale * erp, rf, 0.0, KE_CAP)
    return pd.DataFrame({"rf": rf, "erp": erp, "ke": ke, "ke_floored": floored, "ke_capped": capped})


def equity_facts():
    """Equity per filing: STEP 10 filing facts (PR #132 v3 before 2024, original after), then PR #114."""
    fields = ["corp_code", "rcept_no", "receipt_date", "available_date", "fs_div", "metric", "end", "amount",
              "currency", "period_role"]
    late = pd.read_parquet(FACTS, columns=fields)
    s10 = pd.concat([pd.read_parquet(FACTS_V3, columns=fields), late[late.receipt_date.ge(V3_BEFORE)]])
    s10 = s10[s10.metric.isin(DEFINITION) & s10.period_role.eq("current") & s10.currency.eq("KRW")
              & s10.amount.notna()]
    s10 = pd.DataFrame({"corp_code": s10.corp_code, "scope": s10.fs_div, "period_end": ns(s10.end),
                        "available_on": ns(s10.available_date), "rcept_no": s10.rcept_no,
                        "amount_krw": pd.to_numeric(s10.amount, errors="coerce"), "equity_definition": s10.metric.map(DEFINITION),
                        "equity_origin": "step10_filing_facts"})
    sup = pd.read_parquet(EQUITY, columns=["corp_code", "scope", "period_end", "available_on", "rcept_no",
                                           "metric", "amount_krw", "equity_definition"])
    sup = sup[sup.metric.eq("equity") & sup.amount_krw.notna()].drop(columns="metric").assign(
        period_end=lambda d: ns(d.period_end), available_on=lambda d: ns(d.available_on),
        equity_origin="pr114_supplement")
    eq = pd.concat([s10, sup], ignore_index=True).dropna(subset=["corp_code", "scope", "available_on", "period_end", "amount_krw"])
    eq = eq.drop_duplicates(["corp_code", "scope", "rcept_no", "period_end"], keep="first")
    # merge_asof keeps the last row per date, so the STEP 10 row wins a same-day tie
    eq["priority"] = eq.equity_origin.eq("step10_filing_facts").astype(int)
    return eq.sort_values(["available_on", "priority"]).drop(columns="priority")


def equity_asof(rows):
    """Latest equity public on dt, period end within six months, ROE scope first, then CFS, OFS."""
    eq = equity_facts()
    left = rows.reset_index()[["index", "dt", "corp_code", "q_roe_scope"]].dropna(subset=["corp_code"])
    picks = []
    for rank, scope in enumerate(("roe", "CFS", "OFS")):
        x = left.assign(scope=left.q_roe_scope if scope == "roe" else scope).dropna(subset=["scope"]).sort_values("dt")
        hit = pd.merge_asof(x, eq, left_on="dt", right_on="available_on", by=["corp_code", "scope"])
        months = hit.dt.dt.to_period("M").astype("int64") - hit.period_end.dt.to_period("M").astype("int64")
        picks.append(hit[hit.amount_krw.notna() & months.le(LAG_MONTHS)].assign(rank=rank))
    hit = pd.concat(picks).sort_values("rank").drop_duplicates("index").set_index("index")
    return hit[["amount_krw", "equity_definition", "equity_origin", "scope", "rcept_no", "period_end", "available_on"]].rename(
        columns={"amount_krw": "equity", "scope": "equity_scope", "rcept_no": "equity_receipt",
                 "period_end": "equity_period_end", "available_on": "equity_available_on"})


def bps(rows):
    eq = equity_asof(rows).reindex(rows.index)
    krx = rows.krx_bps.where(rows.krx_bps.gt(0))
    listed = (rows.ctl_mcap / rows.close).where(rows.close.gt(0) & rows.ctl_mcap.gt(0))
    gross, power = fix_unit((eq.equity / listed), krx)
    ratio = gross / krx
    implausible = (ratio.gt(MAX_KRX_GAP) | (ratio.gt(0) & ratio.lt(1 / MAX_KRX_GAP))).fillna(False).astype(bool)
    gross = gross.where(~implausible)
    validated = eq.equity_definition.notna()
    out = eq.assign(bps_filing_implausible=implausible, bps_filing_listed_krw=gross.where(validated), bps_krx_published_krw=krx,
                    bps_filing_unvalidated_krw=gross.where(~validated), unit_fix_power10=power.fillna(0).astype(int))
    out["bps_krw"], out["bps_source"] = np.nan, pd.Series(pd.NA, index=out.index, dtype="string")
    for column, label in (("bps_filing_listed_krw", "filing_listed"), ("bps_krx_published_krw", "krx_published"),
                          ("bps_filing_unvalidated_krw", "filing_unvalidated")):
        open_ = out.bps_krw.isna() & out[column].notna() & np.isfinite(out[column])
        out.loc[open_, "bps_krw"] = out.loc[open_, column]
        out.loc[open_, "bps_source"] = label
    return out


def build(panel):
    reference = pd.read_parquet(S31 / "beta_monthly.parquet",
                                columns=[*KEY, "beta_raw", "beta_adj_measured", "industry_raw"])
    s31 = pd.MultiIndex.from_frame(reference[KEY].assign(dt=ns(reference.dt)))
    target = ~pd.MultiIndex.from_frame(panel[KEY]).isin(s31) & panel.v_rim_nogrowth.isna()
    rows = panel.loc[target].copy()
    beta = betas(rows, reference)
    ke = cost_of_equity(rows, beta)
    book = bps(rows)
    frame = pd.concat([rows[[*KEY, "close", "q_roe", "q_roe_scope", "is_spac"]], beta, ke, book], axis=1)
    valued = compute_rim(frame.rename(columns={"q_roe": "roe"}), roe_col="roe", omega=DEFAULT_OMEGA)
    for name in ("nogrowth", "persist"):
        frame[f"v_rim_{name}"] = valued[f"undervaluation_{name}"]
        frame[f"fair_value_{name}"] = valued[f"fair_value_{name}"]
    return frame, reference


def check_reproduction(reference):
    """Same code on STEP 31 rows must give STEP 31 Ke and RIM back."""
    team = pd.read_parquet(RIM_S31, columns=[*KEY, "beta_raw", "beta_kospi_scale", "ke", "bps_krw", "roe", "close",
                                             "undervaluation_nogrowth"]).assign(dt=lambda d: ns(d.dt))
    team = team.merge(reference.assign(dt=ns(reference.dt))[[*KEY, "industry_raw"]], on=KEY, how="left")
    rows = team.rename(columns={"beta_raw": "ctl_beta252"}).assign(industry_available_on=team.dt)
    beta = betas(rows, reference)
    ke = cost_of_equity(rows, beta)
    measured = rows.ctl_beta252.notna()
    rim = compute_rim(team.assign(ke=ke.ke), roe_col="roe")
    ok = team.undervaluation_nogrowth.notna()
    return {"beta_kospi_scale_match_measured": float(np.isclose(beta.beta_kospi_scale[measured], team.beta_kospi_scale[measured],
                                                                rtol=1e-6, equal_nan=True).mean()),
            "ke_match_measured": float(np.isclose(ke.ke[measured], team.ke[measured], rtol=1e-6, equal_nan=True).mean()),
            "rim_nogrowth_match": float(np.isclose(rim.undervaluation_nogrowth[ok], team.undervaluation_nogrowth[ok],
                                                   rtol=1e-6).mean())}


ROE_FIELDS = ["q_roe", "q_roe_receipt", "q_roe_scope", "q_roe_period_end", "q_roe_src", "q_roe_corp_code",
              "q_roe_available_on"]
RIM_SRC = "S31_rules.delisted_rim"


def merged_panel(path, frame):
    """PR #131 panel + PR #134 ROE corrections + RIM filled where it was empty."""
    panel = pd.read_parquet(path)
    panel["dt"] = ns(panel.dt)
    rows, columns = panel.shape
    fix = pd.read_parquet(ROE_FIX, columns=[*KEY, *ROE_FIELDS]).assign(dt=lambda d: ns(d.dt))
    at = panel.reset_index().merge(fix, on=KEY, suffixes=("", "_fix"))["index"].to_numpy()
    fixed = fix.set_index(KEY).loc[pd.MultiIndex.from_frame(panel.loc[at, KEY])]
    for field in ROE_FIELDS:
        panel.loc[at, field] = fixed[field].to_numpy()
    new = frame.set_index(KEY)
    index = pd.MultiIndex.from_frame(panel[KEY])
    filing = new.bps_source.isin(["filing_listed", "filing_unvalidated"]).fillna(False).astype(bool)
    krx = new.bps_source.eq("krx_published").fillna(False).astype(bool)
    signal = pd.Series(new.index.get_level_values("dt"), index=new.index)
    # KRX BPS has no stored publication date: the signal date is its upper bound (as in the STEP 39 panel)
    bps_on = new.equity_available_on.where(filing, signal.where(krx))
    bps_end = new.equity_period_end.where(filing)
    roe_on = panel.set_index(KEY).q_roe_available_on.reindex(new.index)
    evidence = {
        "available_on": pd.concat([roe_on, bps_on], axis=1).max(axis=1),
        "period_end": panel.set_index(KEY).q_roe_period_end.reindex(new.index),
        "roe_available_on": roe_on,
        "bps_available_on": bps_on,
        "bps_period_end": bps_end,
        "roe_receipt": panel.set_index(KEY).q_roe_receipt.reindex(new.index),
        "roe_src": panel.set_index(KEY).q_roe_src.reindex(new.index),
    }
    for name in ("nogrowth", "persist"):
        column = f"v_rim_{name}"
        value = new[column].reindex(index)
        fill = panel[column].isna().to_numpy() & value.notna().to_numpy()
        panel.loc[fill, column] = value.to_numpy()[fill]
        panel.loc[fill, f"{column}_src"] = RIM_SRC
        for suffix, series in evidence.items():
            panel.loc[fill, f"{column}_{suffix}"] = series.reindex(index).to_numpy()[fill]
    assert panel.shape == (rows, columns) and not panel.duplicated(KEY).any()
    return panel, len(at)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    frame, reference = build(panel)
    print("reproduction on STEP 31 rows:", check_reproduction(reference))
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output / "delisted_rim_evidence.parquet", index=False)
    merged, fixed = merged_panel(args.panel, frame)
    merged.to_parquet(args.output / "vqcm_panel.parquet", index=False)
    print("panel", merged.shape, "| ROE corrections applied", fixed)
    print("rows", len(frame), "| beta", frame.beta_source.value_counts().to_dict(),
          "| bps", frame.bps_source.value_counts(dropna=False).to_dict(),
          "| rim nogrowth", int(frame.v_rim_nogrowth.notna().sum()))


if __name__ == "__main__":
    main()
