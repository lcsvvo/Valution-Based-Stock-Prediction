"""STEP 47: what valuation adds to QM in ranking, selection and the sealed STEP 45 ledger.

Post-hoc analysis of the already observed 2024-2026 OOS. Scores, quotas, execution and cash rules are the
fixed STEP 45 / PR #143 definitions; nothing here selects a model or a weight.
"""

from src.private_evidence import read_evidence

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import vqm_recovery_validation as R
from . import vqm_investment_validation as I
from .market_regime_comparison import classify
from .vqm_investment_metrics import paired_sharpe, statistics
from .vqm_recovery_statistics import confidence, paired_cells

P = R.previous
ROOT = P.ROOT
STAGE = "47_valuation_contribution"
OUTPUT = ROOT / "outputs" / STAGE
STEP46 = ROOT / "outputs/46_valuation_incremental_rank_ic/tables"
EDA = ROOT / "outputs/market_regime_eda/tables"
REGIMES = ROOT / "outputs/vqm_regime_analysis/tables/month_end_regimes.csv"
# Internal PR #143 score ids -> report labels / STEP 46 labels.
LABEL = {"M": "M", "VM": "VM", "QM": "QM", "C": "VQM", "C_no_m1": "QM + 저PBR", "C_no_low_pbr": "QM + M1",
         "F1_QM": "F1-QM", "F1_C": "F1-VQM", "IN_QM": "업종중립 QM", "IN_C": "업종중립 VQM",
         "INS_QM": "업종중립 QM(전 셀 강제)", "INS_C": "업종중립 VQM(전 셀 강제)",
         "XD_QM": "QM(검증 사례 제외)", "XD_C": "VQM(검증 사례 제외)",
         "XU_QM": "QM(상위5 합집합 제외)", "XU_C": "VQM(상위5 합집합 제외)"}
# Post-hoc (chosen after seeing STEP 47 diagnostics): with 1-5 slots a proportional industry split degenerates into
# forcing the largest industry, so the main industry-neutral variant keeps the score picks below 10 slots.
NEUTRAL_MIN_QUOTA = 10
# STEP 45 quotas are 1-5 per market until the 2024-05 signal; from the 2024-06 signal (first trade 2024-07-01)
# every market-month holds at least 16 names. Used only as a descriptive sub-period.
RAMPED_FROM = pd.Timestamp("2024-07-01")
STEP46_NAME = {"M": "M", "VM": "VM", "QM": "QM", "C": "VQM", "C_no_m1": "QM + low PBR", "C_no_low_pbr": "QM + M1"}
BASE = list(STEP46_NAME)
CONTRASTS = [  # (left, right, family, role)
    ("C", "QM", "B1_model", "primary"),
    ("VM", "M", "B1_model", "secondary"),
    ("C_no_m1", "QM", "B1_model", "secondary"),
    ("C_no_low_pbr", "QM", "B1_model", "secondary"),
    ("F1_QM", "QM", "B3_filter_score", "filter_effect"),
    ("F1_C", "F1_QM", "B3_filter_score", "score_within_discounted"),
    ("F1_C", "C", "B3_filter_score", "filter_on_top_of_score"),
    ("IN_C", "IN_QM", "B6_industry_neutral", "industry_neutral"),
    ("INS_C", "INS_QM", "B6_industry_neutral_strict", "industry_neutral_all_cells"),
]
SORT = ["code", "isin", "listing_date", "spell"]
PROFILE = ["krx_pbr", "m1", "operating_margin", "revenue_yoy", "turnover", "momentum_60d", "volatility"]


def ranked(section, model, quota):
    return section.sort_values([model, *SORT], ascending=[False, True, True, True, True]).head(quota)


def quotas_of(official):
    return official.loc[official.model.eq("C")].groupby(["market", "month"]).size()


def base_picks(selections, eligible, key):
    picks = selections.loc[selections["sample"].eq("S9") & selections.model.isin(BASE)].copy()
    return picks.merge(eligible[[*key, "close"]], on=key, validate="many_to_one")


def filtered_picks(s9, quotas, key):
    """F1: the PR #143 positive-M1 candidate rule inside the same S9, same quotas and tie order."""
    discount = s9.m1.gt(0) & s9.m1.lt(1) & s9.krx_pbr.gt(0) & s9.industry.notna()
    groups = dict(tuple(s9.loc[discount].groupby(["market", "month"])))
    frames, supply = [], []
    for cell, quota in quotas.items():
        section = groups.get(cell, s9.iloc[:0])
        supply.append(dict(market=cell[0], month=cell[1], quota=quota, candidates=len(section),
                           s9=int((s9.market.eq(cell[0]) & s9.month.eq(cell[1])).sum()),
                           shortfall=max(quota-len(section), 0)))
        for model in ("QM", "C"):
            order = ranked(section, model, quota)
            frames.append(order[[*key, "month", "security_id", "industry", "m1", "close"]].assign(
                model=f"F1_{model}", score=order[model], selection_rank=np.arange(1, len(order)+1)))
    supply = pd.DataFrame(supply)
    P.require(supply.shortfall.eq(0).all(), "F1 cannot honor a frozen quota; the cash rule would be needed")
    return pd.concat(frames, ignore_index=True), discount, supply


def neutral_picks(s9, quotas, key, base, minimum_quota=0, prefix="IN"):
    """Industry-neutral robustness: quota split by the signal-date S9 industry mix (largest remainder).

    Cells with fewer than `minimum_quota` slots keep the original score picks (`base`)."""
    work = s9.assign(sector=s9.industry.astype("string").fillna("미분류"))
    groups = dict(tuple(work.groupby(["market", "month"])))
    frames, plan = [], []
    for cell, quota in quotas.items():
        if quota < minimum_quota:
            kept = base.loc[base.market.eq(cell[0]) & base.month.eq(cell[1]) & base.model.isin(["QM", "C"])]
            frames.append(kept[[*key, "month", "security_id", "industry", "m1", "close", "score", "selection_rank",
                                "model"]].assign(model=prefix+"_"+kept.model))
            plan.append(dict(market=cell[0], month=cell[1], sector="(점수 선정 유지)", universe=len(groups[cell]),
                             slots=int(quota)))
            continue
        section = groups[cell]
        counts = section.sector.value_counts().sort_index()
        raw = counts/counts.sum()*quota
        alloc = np.floor(raw).astype(int)
        remainder = (raw-alloc).rename("r").to_frame().assign(n=counts).reset_index()
        remainder = remainder.sort_values(["r", "n", "sector"], ascending=[False, False, True])
        alloc.loc[remainder.sector.head(quota-int(alloc.sum()))] += 1
        P.require(alloc.sum() == quota and alloc.le(counts).all(), "Industry allocation failed")
        for sector, n in alloc.loc[alloc.gt(0)].items():
            plan.append(dict(market=cell[0], month=cell[1], sector=sector, universe=int(counts[sector]),
                             slots=int(n)))
        for model in ("QM", "C"):
            chosen = pd.concat([ranked(section.loc[section.sector.eq(s)], model, n)
                                for s, n in alloc.loc[alloc.gt(0)].items()])
            chosen = ranked(chosen, model, quota)
            frames.append(chosen[[*key, "month", "security_id", "industry", "m1", "close"]].assign(
                model=f"{prefix}_{model}", score=chosen[model], selection_rank=np.arange(1, quota+1)))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(plan).assign(variant=prefix)


def unresolved_counts(book):
    held = book["holdings"]
    state = held.loc[held.valuation_state.isin(["unresolved_action", "unresolved_delisting"])]
    return state.groupby(["model", "valuation_state"]).security_id.nunique().unstack(fill_value=0)


def exclusion_picks(picks, pnl):
    """Post-hoc sensitivity: drop the same codes from QM and VQM; the freed slot stays cash (PR #143 rule)."""
    base = picks.loc[picks.model.isin(["QM", "C"])]
    leaders = pnl.loc[pnl.model.isin(["QM", "C"]) & pnl.net_pnl_krw.gt(0)].groupby("model").head(5)
    scenarios = {"XD": [read_evidence("valuation_contribution_case_code")], "XU": sorted(set(leaders.code))}
    frames, spec = [], []
    for tag, codes in scenarios.items():
        for model, rows in base.groupby("model"):
            frame = rows.copy()
            removed = frame.code.isin(codes)
            frame.loc[removed, "security_id"] = "cash_slot:"+frame.loc[removed, "security_id"]
            frame.loc[removed, "close"] = 0
            frames.append(frame.assign(model=f"{tag}_{model}"))
            spec.append(dict(check="exclusion_scenario", scenario=f"{tag}_{model}", codes="|".join(codes),
                             excluded_selection_rows=int(removed.sum())))
    return pd.concat(frames, ignore_index=True), spec


def case_path(s9, quotas, base, code):
    """Signal-date path of one company in QM and VQM: scores, within-cell ranks and features."""
    rows = []
    for (market, month), cell in s9.loc[s9.code.eq(code)].groupby(["market", "month"]):
        section = s9.loc[s9.market.eq(market) & s9.month.eq(month)]
        row = cell.iloc[0]
        record = dict(check=f"case_{code}_signal", market=market, month=month.strftime("%Y-%m"),
                      quota=int(quotas.get((market, month), 0)), candidates=len(section))
        for model, name in (("QM", "QM"), ("C", "VQM")):
            order = section.sort_values([model, *SORT], ascending=[False, True, True, True, True])
            record[f"{name}_score"] = row[model]
            record[f"{name}_rank"] = int(np.flatnonzero(order.index == cell.index[0])[0])+1
            record[f"{name}_selected"] = bool(((base.model == model) & base.code.eq(code)
                                               & base.market.eq(market) & base.month.eq(month)).any())
        record.update({f: row[f] for f in PROFILE})
        rows.append(record)
    return rows


def performance(book, picks, settings, report):
    initial, annual = settings["execution"]["initial_krw"], settings["reporting"]["annual_sessions"]
    daily = book["daily"].sort_values(["model", "dt"], ignore_index=True).copy()
    daily["no_cost_nav_krw"] = daily.nav_krw+daily.groupby("model").cost_krw.cumsum()
    kospi = P.table("daily_portfolio_nav").query("model == 'KOSPI'").assign(dt=lambda f: pd.to_datetime(f.dt))
    calendar = pd.DatetimeIndex(kospi.dt)
    P.require(all(pd.DatetimeIndex(rows.dt).equals(calendar) for _, rows in daily.groupby("model")),
              "A strategy does not cover the STEP 45 session calendar")
    monthly, _ = report.period_returns(pd.concat([daily, kospi], ignore_index=True), initial)
    k = monthly.loc[monthly.model.eq("KOSPI")].set_index("period").net_return
    monthly["excess_vs_kospi"] = monthly.net_return-monthly.period.map(k)
    pnl = I.company_pnl(book, picks, settings)
    unresolved = unresolved_counts(book)
    rows = []
    for model, part in pd.concat([daily, kospi]).groupby("model"):
        stats = statistics(part, initial, annual, report)
        month = monthly.loc[monthly.model.eq(model)]
        extra = {}
        if model in pnl.model.values:
            company = pnl.loc[pnl.model.eq(model)]
            extra = {f"top{k}_net_share": company.head(k).net_share.sum() for k in (1, 3, 5)}
            extra.update({f"top{k}_gain_share": company.head(k).gain_share.sum() for k in (1, 3, 5)},
                         invested_codes=len(company), positive_company_share=company.net_pnl_krw.gt(0).mean())
        part = part.sort_values("dt")
        start = part.loc[part.dt.lt(RAMPED_FROM), "nav_krw"].iloc[-1]
        late = part.loc[part.dt.ge(RAMPED_FROM)]
        late_stats = statistics(late, start, annual, report)
        extra.update(ramped_net_return=late_stats["net_return"], ramped_sharpe=late_stats["sharpe_zero_rf"],
                     ramped_mdd=late_stats["mdd"], ramped_annual_volatility=late_stats["annual_volatility"])
        if "unresolved_mark_krw" in part and part.unresolved_mark_krw.notna().any():
            share = part.unresolved_mark_krw/part.nav_krw
            extra.update(final_unresolved_share=share.iloc[-1], max_unresolved_share=share.max(),
                         unresolved_action_codes=int(unresolved.get("unresolved_action", pd.Series()).get(model, 0)),
                         unresolved_delisting_codes=int(unresolved.get("unresolved_delisting", pd.Series()).get(model, 0)))
        rows.append(dict(model=model, label=LABEL.get(model, model), **stats,
                         excess_vs_kospi_monthly_mean=month.excess_vs_kospi.mean(), **extra))
    result = pd.DataFrame(rows)
    # zero_recovery_return deducts the final unresolved marks from the final NAV (no re-run with redeployed cash).
    result["zero_recovery_gap"] = result.net_return-result.zero_recovery_return
    return result, monthly, daily, pnl


def paired_returns(monthly, daily, settings):
    wide = monthly.pivot(index="period", columns="model", values="net_return")
    wide.index = pd.to_datetime(wide.index)
    nav = daily.pivot(index="dt", columns="model", values="nav_krw")
    returns = nav/nav.shift(fill_value=settings["execution"]["initial_krw"])-1
    rows = []
    for left, right, family, role in CONTRASTS:
        rows.append(dict(family=family, role=role, metric="monthly_net_return", left=left, right=right,
                         **confidence(wide[left]-wide[right], settings)))
        rows.append(dict(family=family, role=role, metric="sharpe", left=left, right=right,
                         **paired_sharpe(returns[[left, right]], settings)))
        if role == "primary":
            late = wide.index >= RAMPED_FROM
            rows.append(dict(family="B1_sensitivity_ramped_quota", role=role, metric="monthly_net_return_from_2024_07",
                             left=left, right=right, **confidence((wide[left]-wide[right]).loc[late], settings)))
        for state, dates in [("KOSPI_up_month_ex_post", wide.index[wide.KOSPI.gt(0)]),
                             ("KOSPI_non_up_month_ex_post", wide.index[wide.KOSPI.le(0)])]:
            if role in ("primary", "score_within_discounted"):
                rows.append(dict(family="B5_ex_post_market", role=role, metric=state, left=left, right=right,
                                 **confidence((wide[left]-wide[right]).loc[dates], settings)))
    return pd.DataFrame(rows)


def monthly_ic(meta, scores, minimum, data):
    return data.weights.monthly_metrics(meta, scores, minimum)


def rank_ic_tables(signals, labels, scores, common, discount, settings, data):
    minimum = settings["evaluation"]["min_securities"]
    fixed = scores.loc[common, BASE].set_axis(signals.index)
    meta = signals[["month"]].join(labels.market_adjusted_return.rename("actual_return"))
    f0 = monthly_ic(meta, fixed, minimum, data)
    old = pd.read_csv(STEP46/"monthly_rank_ic.csv", parse_dates=["month"]).query("period == 'independent_evaluation'")
    for model in BASE:
        mine = f0.loc[f0.model_id.eq(model)].set_index("month").rank_ic
        theirs = old.set_index("month")[STEP46_NAME[model]].reindex(mine.index)
        P.require(np.allclose(mine, theirs, rtol=0, atol=1e-12, equal_nan=True),
                  f"STEP 46 monthly Rank IC differs for {model}")
    inside = discount.loc[common].to_numpy()
    f1 = monthly_ic(meta.loc[inside], fixed.loc[inside, ["QM", "C"]], minimum, data)
    published = pd.read_csv(ROOT/"outputs/vqm_investment_validation/tables/monthly_return_differences.csv",
                            parse_dates=["month"]).query("kind == 'rank_ic' and sample == 'S9' and left == 'C' "
                                                         "and right == 'V'").set_index("month").left_signal_metric
    mine = f1.loc[f1.model_id.eq("C")].set_index("month").rank_ic.reindex(published.index)
    f1_gap = float((mine-published).abs().max())
    if not np.allclose(mine, published, rtol=0, atol=1e-4, equal_nan=True):
        detail = pd.DataFrame(dict(mine=mine, pr143=published, rows=f1.loc[f1.model_id.eq("C")].set_index(
            "month").labeled_rows.reindex(published.index)))
        raise ValueError(f"F1 VQM Rank IC differs from PR #143:\n{detail.to_string()}")
    f1["model_id"] = "F1_"+f1.model_id
    months = pd.concat([f0.assign(universe="S9"), f1.assign(universe="F1_discounted_S9")], ignore_index=True)
    summary = months.groupby(["universe", "model_id"]).agg(
        mean_rank_ic=("rank_ic", "mean"), valid_months=("rank_ic", "count"), label_rows=("labeled_rows", "sum"),
        formed_rows=("formed_rows", "sum"), top_minus_bottom=("spread", "mean")).reset_index()
    wide = months.pivot(index="month", columns="model_id", values="rank_ic")
    tests = []
    step46 = pd.read_csv(STEP46/"incremental_effects.csv").query("period == 'independent_evaluation'").set_index("comparison")
    for left, right, family, role in CONTRASTS[:4]:
        key = f"{STEP46_NAME[left]} - {STEP46_NAME[right]}"
        row = step46.loc[key]
        P.require(np.isclose((wide[left]-wide[right]).mean(), row.delta, rtol=0, atol=1e-12), f"STEP 46 delta differs: {key}")
        tests.append(dict(family=family, role=role, metric="rank_ic", universe="S9", left=left, right=right,
                          months=int(row.valid_months), delta=row.delta, ci_low=row.bootstrap_ci_low,
                          ci_high=row.bootstrap_ci_high, t_nw2=row.t_nw2, p=row.nw_p_exploratory,
                          p_holm_published=row.p_holm, source="STEP46"))
    tests.append(dict(family="B3_filter_score", role="score_within_discounted", metric="rank_ic",
                      universe="F1_discounted_S9", left="F1_C", right="F1_QM", source="computed",
                      **confidence(wide.F1_C-wide.F1_QM, settings)))
    return summary, months, pd.DataFrame(tests), f1_gap


def selection_profile(eligible, picks, s9, discount, key):
    universe = s9.assign(_d=discount.loc[s9.index])
    rows = []
    deep = {p: universe[f"deep{p}"].sum() for p in (10, 20, 30)}
    positives = universe.m1.gt(0).sum()
    for model, chosen in picks.groupby("model"):
        work = chosen[key].merge(eligible[[*key, *PROFILE, "industry", "deep10", "deep20", "deep30"]],
                                 on=key, validate="many_to_one")
        hhi = (work.assign(month=chosen.month.to_numpy()).groupby("month").industry
               .apply(lambda s: s.value_counts(normalize=True).pow(2).sum()))
        top = work.industry.value_counts(normalize=True)
        row = dict(model=model, label=LABEL.get(model, model), rows=len(work),
                   discount_selected_share=work.m1.gt(0).mean(), discount_capture=work.m1.gt(0).sum()/positives,
                   industry_hhi_monthly_mean=hhi.mean(), top_industry=top.index[0], top_industry_share=top.iloc[0],
                   industries=work.industry.nunique())
        for p in (10, 20, 30):
            row[f"deep{p}_selected_share"] = work[f"deep{p}"].mean()
            row[f"deep{p}_capture"] = work[f"deep{p}"].sum()/deep[p]
        for field in PROFILE:
            row[f"{field}_median"] = work[field].median()
        rows.append(row)
    return pd.DataFrame(rows)


def replacement(picks, eligible, labels_by_key, value, book, settings, key):
    """B-4: QM-only / common / VQM-only within the same S9 market-month quotas."""
    pair = picks.loc[picks.model.isin(["QM", "C"])]
    count = pair.groupby(key).model.nunique().rename("n")
    pair = pair.merge(count, on=key, validate="many_to_one")
    pair["cohort"] = np.where(pair.n.eq(2), "common", np.where(pair.model.eq("QM"), "QM_only", "VQM_only"))
    union = pair.sort_values("model").drop_duplicates(key)
    cell = union.assign(common=union.cohort.eq("common")).groupby(["dt", "market"]).agg(
        union=("cohort", "size"), common=("common", "sum"))
    cell["quota"] = pair.loc[pair.model.eq("C")].groupby(["dt", "market"]).size()
    cell["jaccard"] = cell.common/cell.union
    overlap = dict(rows_common=int(union.cohort.eq("common").sum()), rows_QM_only=int(union.cohort.eq("QM_only").sum()),
                   rows_VQM_only=int(union.cohort.eq("VQM_only").sum()),
                   jaccard_pooled=union.cohort.eq("common").sum()/len(union),
                   jaccard_cell_mean=cell.jaccard.mean(), overlap_share_of_quota=cell.common.sum()/cell.quota.sum(),
                   cells=len(cell))
    detail = union[[*key, "month", "security_id", "cohort"]].merge(
        eligible[[*key, *PROFILE, "industry", "corp_code"]], on=key, validate="one_to_one")
    detail = detail.merge(labels_by_key, on=key, how="left", validate="one_to_one")
    recovery = value.loc[value.model.eq("C")].drop_duplicates(key)
    recovery = pd.concat([recovery, value.loc[value.model.eq("QM")].drop_duplicates(key)]).drop_duplicates(key)
    detail = detail.merge(recovery[[*key, "initial_discount", "depth", "level2", "discount_closed", "excess_return",
                                    "discount_narrowing"]], on=key, how="left", validate="one_to_one")
    profiles = []
    fields = [*PROFILE, "h60", "level2", "discount_closed", "excess_return", "discount_narrowing"]
    for cohort, group in detail.groupby("cohort"):
        for scope, part in [("all", group), ("initial_discount", group.loc[group.initial_discount.eq(True)])]:
            for metric in fields:
                values = part[metric].astype(float)
                q = values.quantile([.25, .5, .75])
                profiles.append(dict(check="cohort_profile", cohort=cohort, scope=scope, metric=metric,
                                     rows=len(part), n=int(values.count()), mean=values.mean(), p25=q.loc[.25],
                                     median=q.loc[.5], p75=q.loc[.75],
                                     unique_issuers=part.corp_code.nunique()))
    # Lots opened by each model's signal; cohort of the opening selection.
    trades = book["trades"]
    opening = trades.loc[trades.side.eq("buy")].sort_values("trade_date").drop_duplicates(["model", "lot_id"])
    lots = book["lots"].merge(opening[["model", "lot_id", "signal_date"]], on=["model", "lot_id"], how="left",
                              validate="one_to_one")
    tagged = pair[["model", "dt", "security_id", "cohort"]].rename(columns={"dt": "signal_date"})
    lots = lots.merge(tagged, on=["model", "signal_date", "security_id"], how="left", validate="many_to_one")
    lots = lots.loc[lots.model.isin(["QM", "C"])]
    # Lots created by a corporate action (no opening buy) or opened outside a listed selection stay visible.
    lots["cohort"] = lots.cohort.fillna("unlinked")
    for (model, cohort), group in lots.groupby(["model", "cohort"]):
        profiles.append(dict(check="lot_pnl", cohort=cohort, scope=model, metric="net_pnl_krw", rows=len(group),
                             n=len(group), mean=group.net_pnl_krw.mean(), median=group.net_pnl_krw.median(),
                             total=group.net_pnl_krw.sum(), positive_share=group.net_pnl_krw.gt(0).mean()))
    totals = lots.groupby("model").net_pnl_krw.sum()
    nav = book["daily"].sort_values("dt").groupby("model").nav_krw.last()-settings["execution"]["initial_krw"]
    P.require(np.allclose(totals, nav.loc[totals.index], atol=.01, rtol=0), "Cohort lots do not sum to NAV")
    contrasts = []
    a, b = detail.loc[detail.cohort.eq("VQM_only")], detail.loc[detail.cohort.eq("QM_only")]
    # Outcomes defined for every selection: same market-month cells.
    for metric in ("h60", "excess_return", "operating_margin", "revenue_yoy", "krx_pbr", "volatility"):
        contrasts.append(dict(family="B4_replacement", metric=metric, method="market_month", scope="all",
                              **paired_cells(a, b, metric, False, settings)))
    # Discount recovery is defined only for an initial discount: market-month-depth cells, then also industry.
    da, db = a.loc[a.initial_discount.eq(True)], b.loc[b.initial_discount.eq(True)]
    for metric in ("level2", "discount_closed", "h60", "excess_return"):
        contrasts.append(dict(family="B4_replacement", metric=metric, method="market_month_depth",
                              scope="initial_discount", **paired_cells(da.assign(industry="all"),
                                                                       db.assign(industry="all"), metric, True,
                                                                       settings)))
        contrasts.append(dict(family="B4_replacement_thin_support", metric=metric,
                              method="market_month_industry_depth", scope="initial_discount",
                              **paired_cells(da, db, metric, True, settings)))
    contrasts = pd.DataFrame(contrasts)
    return overlap, cell.reset_index(), pd.DataFrame(profiles), contrasts, detail


def regime_features(path):
    """Recompute the PR #116 classifier inputs from the STEP 45 index file and validate them on the EDA file.

    The EDA used every index session, including the 9 sessions whose two sources disagree, so this does too.
    """
    frame = pd.read_parquet(path, columns=["date", "market", "close"]).rename(columns={"date": "dt"})
    frame = frame.loc[frame.market.isin(["KOSPI", "KOSDAQ"]) & frame.close.gt(0)].sort_values(["market", "dt"])
    g = frame.groupby("market").close
    frame["return_20d"] = g.pct_change(20)
    frame["return_60d"] = g.pct_change(60)
    frame["ma60_gap"] = frame.close/g.transform(lambda s: s.rolling(60).mean())-1
    frame["drawdown_120d"] = frame.close/g.transform(lambda s: s.rolling(120).max())-1
    frame["recent_drawdown"] = frame.groupby("market").drawdown_120d.transform(lambda s: s.shift(1).rolling(20).min())
    cached = pd.read_csv(EDA/"market_regime_daily_comparison.csv", parse_dates=["dt"])
    joined = cached.merge(frame, on=["market", "dt"], suffixes=("_eda", ""), validate="one_to_one")
    agree = {f: float(np.isclose(joined[f], joined[f"{f}_eda"], rtol=0, atol=1e-8).mean())
             for f in ("return_20d", "return_60d", "ma60_gap", "recent_drawdown")}
    P.require(len(joined) > 0.95*len(cached) and min(agree.values()) == 1.0,
              f"Regime inputs do not reproduce the EDA features: {agree}")
    frozen = pd.read_csv(EDA/"market_regime_thresholds.csv").set_index("market")
    out = []
    for market, rows in frame.groupby("market"):
        t = frozen.loc[market]
        rows = rows.dropna(subset=["return_20d", "return_60d", "ma60_gap", "recent_drawdown"]).copy()
        rows["regime_fixed"] = classify(rows, .05, -.05, -.10, .03)
        rows["regime_adaptive"] = classify(rows, t.bull_threshold, t.bear_threshold, t.drawdown_threshold,
                                           t.recovery_threshold)
        out.append(rows)
    out = pd.concat(out)
    check = pd.read_csv(REGIMES, parse_dates=["dt"]).query("split == 'internal_validation'")
    match = check.merge(out, on=["market", "dt"], suffixes=("_old", ""), validate="one_to_one")
    P.require(len(match) == len(check) and match.regime_fixed.eq(match.regime_fixed_old).all()
              and match.regime_adaptive.eq(match.regime_adaptive_old).all(),
              "Frozen classifier does not reproduce the 2022-2023 month-end regimes")
    return out[["market", "dt", "regime_fixed", "regime_adaptive"]], agree


def conditional_ic(signals, labels, scores, common, eligible, regimes, settings, data):
    """B-5: VQM - QM monthly Rank IC inside pre-specified signal-date subgroups."""
    minimum = settings["evaluation"]["min_securities"]
    fixed = scores.loc[common, ["QM", "C"]].set_axis(signals.index)
    info = eligible.loc[common].set_axis(signals.index)
    meta = signals[["month", "market", "dt"]].join(labels.market_adjusted_return.rename("actual_return"))
    quint = eligible.groupby(["month", "market"]).volatility.transform(data.ablation.quintiles).loc[common]
    quint = quint.set_axis(signals.index)
    meta = meta.merge(regimes, on=["market", "dt"], how="left", validate="many_to_one").set_axis(signals.index)
    groups = {
        ("volatility", "low_Q1"): quint.eq(1), ("volatility", "middle_Q2_Q4"): quint.between(2, 4),
        ("volatility", "high_Q5"): quint.eq(5),
        ("discount_depth", "no_discount_m1_le_0"): info.m1.le(0),
        ("discount_depth", "discount_not_top20"): info.m1.gt(0) & ~info.deep20,
        ("discount_depth", "deep_top20"): info.deep20,
        ("profitability", "operating_margin_gt_0"): info.operating_margin.gt(0),
        ("profitability", "operating_margin_le_0"): info.operating_margin.le(0),
    }
    rows, monthly = [], []
    def record(dimension, group, months):
        wide = months.pivot(index="month", columns="model_id", values="rank_ic")
        n = months.loc[months.model_id.eq("C")]
        valid = wide.C.notna() & wide.QM.notna()
        rows.append(dict(family="B5_conditional", dimension=dimension, group=group,
                         rank_ic_QM=wide.QM.mean(), rank_ic_VQM=wide.C.mean(),
                         label_rows=int(n.set_index("month").labeled_rows.loc[valid[valid].index].sum()),
                         **confidence(wide.C-wide.QM, settings)))
        monthly.append(wide.assign(dimension=dimension, group=group).reset_index())
    for (dimension, group), mask in groups.items():
        record(dimension, group, monthly_ic(meta.loc[mask], fixed.loc[mask], minimum, data))
    # Regimes are per market: evaluate each market cross-section, then average markets in the same regime-month.
    for method in ("regime_fixed", "regime_adaptive"):
        for regime in ("bull", "bear", "sideways", "recovery"):
            parts = []
            for market in ("KOSPI", "KOSDAQ"):
                mask = meta.market.eq(market) & meta[method].eq(regime)
                if mask.any():
                    parts.append(monthly_ic(meta.loc[mask], fixed.loc[mask], minimum, data))
            if not parts:
                continue
            months = pd.concat(parts).groupby(["month", "model_id"], as_index=False).agg(
                rank_ic=("rank_ic", "mean"), labeled_rows=("labeled_rows", "sum"))
            record(method, regime, months)
    result = pd.DataFrame(rows)
    result["p_holm"] = data.ablation.holm(result.p)
    return result, pd.concat(monthly, ignore_index=True)


def industry_tables(picks, pnl, signals, labels, scores, common, eligible, settings, key):
    """B-6: industry weights, P&L, and within-industry Rank IC with a pre-set 20-label minimum."""
    minimum = settings["evaluation"]["min_securities"]
    rows = []
    sel = picks.loc[picks.model.isin(["QM", "C", "IN_QM", "IN_C", "INS_QM", "INS_C"])]
    share = sel.groupby(["model", "month"]).industry.value_counts(normalize=True, dropna=False).rename("w").reset_index()
    months = sel.month.nunique()
    weight = share.groupby(["model", "industry"], dropna=False).w.sum().div(months).rename("mean_selection_weight")
    first = sel.sort_values("dt").drop_duplicates(["model", "code"])[["model", "code", "industry"]]
    money = pnl.merge(first, on=["model", "code"], how="left", validate="one_to_one")
    by = money.groupby(["model", "industry"], dropna=False).agg(net_pnl_krw=("net_pnl_krw", "sum"),
                                                                 buys_krw=("buys_krw", "sum"), codes=("code", "size"))
    total = money.groupby("model").net_pnl_krw.sum()
    joined = by.join(weight, how="outer").reset_index()
    joined["net_pnl_share"] = joined.net_pnl_krw/joined.model.map(total)
    rows = joined.assign(check="industry_weight_pnl")
    # Within-industry Rank IC.
    meta = signals[["month"]].join(labels.market_adjusted_return.rename("y"))
    meta["industry"] = eligible.loc[common, "industry"].to_numpy()
    fixed = scores.loc[common, ["QM", "C"]].set_axis(signals.index)
    data = meta.join(fixed).dropna(subset=["y", "industry"])
    ic = []
    for (month, industry), cell in data.groupby(["month", "industry"]):
        if len(cell) >= minimum:
            ic.append(dict(month=month, industry=industry, n=len(cell),
                           QM=spearmanr(cell.QM, cell.y).statistic, C=spearmanr(cell.C, cell.y).statistic))
    ic = pd.DataFrame(ic)
    per_month = ic.groupby("month").agg(QM=("QM", "mean"), C=("C", "mean"), industries=("industry", "size"),
                                         label_rows=("n", "sum"))
    within = dict(check="within_industry_rank_ic", family="B6_within_industry", industry_months=len(ic), industries=ic.industry.nunique(),
                  label_rows=int(ic.n.sum()), coverage_of_labels=ic.n.sum()/data.shape[0],
                  rank_ic_QM=per_month.QM.mean(), rank_ic_VQM=per_month.C.mean(),
                  **confidence(per_month.C-per_month.QM, settings))
    return rows, within, per_month.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--debug-dir", type=Path, help="optional folder for selections and ledger parquet dumps")
    args = parser.parse_args()
    settings = json.loads(P.published("config/45_final_oos_backtest.json"))
    P.require(settings["execution"]["commission_each_side"] == "0.0015", "STEP 47 requires the 0.15% STEP 45 ledger")
    with tempfile.TemporaryDirectory(prefix="valuation-contribution-") as folder:
        temp = Path(folder)
        for folder in ("src", "config"):
            shutil.copytree(ROOT / folder, temp / folder)
        sys.path.insert(0, str(temp))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        report = importlib.import_module("src.analysis.final_oos_backtest_report")
        prior = data.read_config(temp, settings)
        settings.update(evaluation=prior[2]["evaluation"], seed=prior[2]["seed"], features_9=prior[2]["features_9"])
        key = data.KEY
        eligible, signals, published, official, labels, prices, index, sessions, _, hashes = R.input_data(
            temp, data, settings, prior)
        eligible, ranks, scores, selections, common = R.form_strategies(eligible, signals, published, official,
                                                                         settings, data)
        quotas = quotas_of(official)
        s9 = eligible.loc[common].join(scores[["QM", "C"]])
        f0 = base_picks(selections, eligible, key)
        f1, discount, supply = filtered_picks(s9, quotas, key)
        neutral, plan = neutral_picks(s9, quotas, key, f0, NEUTRAL_MIN_QUOTA, "IN")
        strict, strict_plan = neutral_picks(s9, quotas, key, f0, 0, "INS")
        neutral, plan = pd.concat([neutral, strict], ignore_index=True), pd.concat([plan, strict_plan])
        # Same industry slots for QM and VQM in every allocated cell; cells where the quota is smaller than the
        # number of S9 industries force the largest-remainder industries (degenerate split).
        allocated = plan.loc[plan.sector.ne("(점수 선정 유지)")]
        for prefix in ("IN", "INS"):
            chosen = neutral.loc[neutral.model.str.startswith(prefix+"_")].assign(
                sector=lambda f: f.industry.astype("string").fillna("미분류"))
            mix = chosen.groupby(["model", "market", "month", "sector"]).size().unstack("model")
            mix = mix.dropna(how="all").fillna(0)
            want = allocated.loc[allocated.variant.eq(prefix)].set_index(["market", "month", "sector"]).slots
            mix = mix.loc[mix.index.isin(want.index)]
            P.require(mix[f"{prefix}_QM"].eq(mix[f"{prefix}_C"]).all() and
                      mix[f"{prefix}_C"].reindex(want.index).eq(want).all(),
                      f"{prefix}: QM and VQM do not receive the planned industry slots")
        universe_sectors = s9.assign(sector=s9.industry.astype("string").fillna("미분류")).groupby(
            ["market", "month"]).sector.nunique()
        degenerate = quotas.loc[quotas.lt(universe_sectors.reindex(quotas.index))]
        discount = discount.reindex(eligible.index, fill_value=False)
        picks = pd.concat([f0, f1, neutral], ignore_index=True)
        counts = picks.groupby(["model", "market", "month"]).size().reset_index(name="n")
        counts["quota"] = [quotas[(m, t)] for m, t in zip(counts.market, counts.month)]
        P.require(counts.n.eq(counts.quota).all() and counts.groupby("model").size().nunique() == 1,
                  "A strategy breaks the frozen market-month quota")
        print(f"Formed {picks.model.nunique()} strategies x {len(f0.loc[f0.model.eq('C')]):,} selections", flush=True)

        paths = data.source_paths(ROOT)
        quotes, events, aliases = data.quote_and_event_inputs(paths, prices, sessions, [])
        dividends = data.verified_dividends(paths, quotes.dropna(subset="isin"), sessions, aliases, [])
        picks["security_id"] = picks.security_id.replace(aliases)
        book = I.execute(picks, quotes, events, dividends, sessions, settings)
        official_nav = P.table("daily_portfolio_nav").query("model == 'C'").assign(dt=lambda f: pd.to_datetime(f.dt))
        mine = book["daily"].loc[book["daily"].model.eq("C")].merge(official_nav, on="dt", suffixes=("", "_pub"))
        P.require(len(mine) == len(official_nav) and np.allclose(mine.nav_krw, mine.nav_krw_pub, atol=.01, rtol=0),
                  "VQM does not reproduce the published 0.15% STEP 45 ledger")
        print("Reproduced STEP 45 VQM NAV at 0.15%", flush=True)
        if args.debug_dir:
            args.debug_dir.mkdir(parents=True, exist_ok=True)
            picks.to_parquet(args.debug_dir/"picks.parquet")
            for name in ("daily", "lots", "trades", "holdings"):
                book[name].to_parquet(args.debug_dir/f"{name}.parquet")
            signals[key].assign(h60=labels.market_adjusted_return.to_numpy()).to_parquet(args.debug_dir/"h60.parquet")
        perf, monthly, daily, pnl = performance(book, picks, settings, report)
        tests = paired_returns(monthly, daily, settings)
        excluded, exclusion_spec = exclusion_picks(picks, pnl)
        excluded_book = I.execute(excluded, quotes, events, dividends, sessions, settings)
        x_perf, x_monthly, x_daily, _ = performance(excluded_book, excluded, settings, report)
        perf = pd.concat([perf, x_perf.loc[x_perf.model.ne("KOSPI")]], ignore_index=True)
        monthly = pd.concat([monthly, x_monthly.loc[x_monthly.model.ne("KOSPI")]], ignore_index=True)
        daily = pd.concat([daily, x_daily], ignore_index=True)
        x_wide = x_monthly.pivot(index="period", columns="model", values="net_return")
        x_wide.index = pd.to_datetime(x_wide.index)
        x_nav = x_daily.pivot(index="dt", columns="model", values="nav_krw")
        x_returns = x_nav/x_nav.shift(fill_value=settings["execution"]["initial_krw"])-1
        x_tests = []
        for tag in ("XD", "XU"):
            left, right = f"{tag}_C", f"{tag}_QM"
            x_tests.append(dict(family="B1_sensitivity_exclusion", role="post_hoc_exclusion",
                                metric="monthly_net_return", left=left, right=right,
                                **confidence(x_wide[left]-x_wide[right], settings)))
            x_tests.append(dict(family="B1_sensitivity_exclusion", role="post_hoc_exclusion", metric="sharpe",
                                left=left, right=right, **paired_sharpe(x_returns[[left, right]], settings)))
        tests = pd.concat([tests, pd.DataFrame(x_tests)], ignore_index=True)
        case = case_path(s9, quotas, f0, read_evidence("valuation_contribution_case_code"))

        signals = signals.assign(month=signals.dt.dt.to_period("M").dt.to_timestamp())
        ic_summary, ic_months, ic_tests, f1_gap = rank_ic_tables(signals, labels, scores, common, discount, settings, data)
        profile = selection_profile(eligible, picks, s9, discount, key)
        prior_formation = pd.read_csv(R.OUTPUT/"tables/formation.csv").query(
            "sample == 'S9' and reference == 'eligible' and model in ['QM', 'C']").set_index("model").precision
        mine_share = profile.set_index("model").discount_selected_share
        P.require(np.allclose(mine_share.loc[["QM", "C"]], prior_formation.loc[["QM", "C"]], rtol=0, atol=1e-12),
                  "Discount selection shares differ from PR #143")

        value = R.outcomes_for_selections(selections.loc[selections["sample"].eq("S9") &
                                                         selections.model.isin(["C", "D", "QM"])],
                                          eligible, prices, index, data)
        labelled = signals[key].assign(h60=labels.market_adjusted_return.to_numpy())
        overlap, cells, cohorts, swap, detail = replacement(picks, eligible, labelled, value, book, settings, key)
        swap["p_holm"] = swap.groupby("method").p.transform(lambda p: data.ablation.holm(p) if p.notna().any() else p)
        regimes, agreement = regime_features(paths["index"])
        conditional, conditional_months = conditional_ic(signals, labels, scores, common, eligible, regimes,
                                                         settings, data)
        industry, within, within_months = industry_tables(picks, pnl, signals, labels, scores, common, eligible,
                                                          settings, key)

    tests = pd.concat([ic_tests, tests], ignore_index=True)
    fam = tests.family.isin(["B1_model", "B3_filter_score", "B5_ex_post_market", "B6_industry_neutral",
                             "B6_industry_neutral_strict", "B1_sensitivity_exclusion"])
    tests["p_holm"] = np.nan
    tests["holm_scope"] = "none (single sensitivity row; raw p only)"
    # All STEP 47 tests are post-hoc on the observed OOS. Holm families are fixed by family x metric:
    # B1 portfolio metrics = the four B1 contrasts (VQM-QM included); B3 = three filter/score contrasts;
    # B5 ex-post market split = the two states of each contrast; B6 and exclusions = their own rows.
    for (family, metric), part in tests.loc[fam].groupby(["family", "metric"]):
        if family == "B1_model" and metric == "rank_ic":
            continue
        tests.loc[part.index, "p_holm"] = data.ablation.holm(part.p)
        tests.loc[part.index, "holm_scope"] = f"{family} x {metric} ({len(part)} tests)"
    step46 = tests.source.eq("STEP46")
    tests.loc[step46, "p_holm"] = tests.loc[step46, "p_holm_published"]
    tests.loc[step46, "holm_scope"] = "STEP 46 published family (5 Rank IC contrasts, 2024-2026)"
    ex_post = tests.family.eq("B5_ex_post_market")
    for (left, right), part in tests.loc[ex_post].groupby(["left", "right"]):
        tests.loc[part.index, "p_holm"] = data.ablation.holm(part.p)
        tests.loc[part.index, "holm_scope"] = f"B5_ex_post_market {left}-{right} (2 states)"
    supply_summary = dict(check="f1_supply", cells=len(supply), shortfall_cells=int(supply.shortfall.gt(0).sum()),
                          candidates_min=int(supply.candidates.min()), quota_max=int(supply.quota.max()),
                          f1_s9_share=supply.candidates.sum()/supply.s9.sum(),
                          max_abs_monthly_ic_gap_vs_pr143=f1_gap)
    audit = pd.DataFrame([
        dict(check="overlap_QM_VQM", **overlap), supply_summary, within,
        dict(check="regime_input_agreement", **agreement),
        *exclusion_spec, *case,
        dict(check="industry_neutral_degenerate_cells_INS", cells=int(degenerate.size),
             slots=int(degenerate.sum()), quota_max=int(degenerate.max()) if degenerate.size else 0),
        *[dict(check=f"industry_neutral_plan_{variant}", cells=part[["market", "month"]].drop_duplicates().shape[0],
               score_kept_cells=int(part.sector.eq("(점수 선정 유지)").sum()),
               score_kept_slots=int(part.loc[part.sector.eq("(점수 선정 유지)"), "slots"].sum()),
               sectors_with_slots=int(part.sector.ne("(점수 선정 유지)").sum()),
               unknown_industry_slots=int(part.loc[part.sector.eq("미분류"), "slots"].sum()))
          for variant, part in plan.groupby("variant")],
    ])
    tables = dict(model_rank_ic=ic_summary, portfolio_performance=perf, paired_tests=tests,
                  selection_profile=profile, replacement_cohorts=cohorts, replacement_contrasts=swap,
                  conditional_rank_ic=conditional, industry_breakdown=industry, audit_summary=audit,
                  monthly_returns=monthly, daily_nav=daily[["model", "dt", "nav_krw", "no_cost_nav_krw", "cash_krw",
                                                              "cost_krw"]])
    destination = args.output/"tables"
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(destination/f"{name}.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    labelled_rows = labels.market_adjusted_return.notna().to_numpy()
    manifest = dict(stage=STAGE, step45_commit=P.COMMIT, commission_each_side=settings["execution"]["commission_each_side"],
                    head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    command="python -B src/analysis/valuation_contribution.py",
                    period=dict(signal_first=str(signals.dt.min().date()), signal_last=str(signals.dt.max().date()),
                                signal_months=int(signals.month.nunique()),
                                labeled_signal_first=str(signals.loc[labelled_rows, "dt"].min().date()),
                                labeled_signal_last=str(signals.loc[labelled_rows, "dt"].max().date()),
                                valid_rank_ic_months=int(ic_summary.query("universe == 'S9' and model_id == 'C'")
                                                         .valid_months.iat[0]),
                                ledger_first=str(pd.Timestamp(perf.start.min()).date()),
                                ledger_last=str(pd.Timestamp(perf.end.max()).date()),
                                ledger_sessions=int(perf.evaluated_sessions.max()),
                                ramped_sub_period_from=str(RAMPED_FROM.date())),
                    sample=dict(name="S9", signals=int(len(signals)), h60_labels=int(labels.market_adjusted_return.notna().sum())),
                    statistics=dict(newey_west_lags=settings["evaluation"]["newey_west_lags"],
                                    bootstrap="circular block, percentile 95% interval",
                                    bootstrap_block_months=settings["evaluation"]["bootstrap_block_months"],
                                    bootstrap_draws=settings["evaluation"]["bootstrap_draws"], seed=settings["seed"],
                                    p_value="two-sided Student t on the NW(2) t statistic, df = months - 1",
                                    holm="per family x metric; see paired_tests.holm_scope"),
                    post_hoc_rules=dict(neutral_min_quota=NEUTRAL_MIN_QUOTA, case_code=read_evidence("valuation_contribution_case_code")),
                    environment=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__,
                                     scipy=importlib.import_module("scipy").__version__),
                    input_sha256=hashes, evaluation=settings["evaluation"], seed=settings["seed"],
                    step46_tables={p.name: data.features.sha256(p) for p in sorted(STEP46.glob("*.csv"))})
    (args.output/"run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {len(tables)} tables to {destination}", flush=True)


if __name__ == "__main__":
    main()
