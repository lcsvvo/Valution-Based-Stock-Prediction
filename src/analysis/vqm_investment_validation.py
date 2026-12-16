"""Replay the sealed STEP 45 ledger within a fixed positive-M1 candidate universe."""

from src.private_evidence import read_evidence

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import vqm_recovery_validation as earlier
from .vqm_recovery_statistics import confidence
from .vqm_investment_metrics import portfolio_tables, statistical_tests

P = earlier.previous
OUTPUT = P.ROOT / "outputs/vqm_investment_validation"
MODELS = ["A", "V", "VQ", "VM", "C"]
PAIRS = [("C", "V"), ("C", "A"), ("VQ", "V"), ("VM", "V"), ("C", "VQ"), ("C", "VM")]


def candidate_design(eligible, scores, official, settings, data):
    discount = eligible.m1.gt(0) & eligible.m1.lt(1) & eligible.krx_pbr.gt(0) & eligible.industry.notna()
    formation = eligible.loc[discount].join(scores[MODELS])
    formation["S9"] = formation[settings["features_9"]].notna().all(axis=1)
    formation["VQM7"] = formation[earlier.FIELDS].notna().all(axis=1)
    quotas = official.loc[official.model.eq("C")].groupby(["market", "month"]).size()
    counts = formation.loc[formation.S9].groupby(["market", "month"]).size().reindex(quotas.index, fill_value=0)
    P.require(counts.ge(quotas).all(), "Positive-M1 S9 cannot honor frozen STEP 45 quotas")
    selections = []
    for (market, month), rows in formation.groupby(["market", "month"]):
        quota = quotas.get((market, month), 0)
        support = {"S9": rows.loc[rows.S9], "VQM7": rows.loc[rows.VQM7], "native": rows}
        for sample, group in support.items():
            for model in MODELS:
                available = group.loc[group[model].notna()]
                P.require(len(available) >= quota, f"{sample}/{model} cannot honor frozen quota")
                ordered = available.sort_values([model, *data.weights.SORT_KEYS],
                                               ascending=[False, True, True, True, True])
                picks = ordered.head(quota)
                selections.append(picks[[*data.KEY, "month", "security_id", "close"]].assign(
                    sample=sample, model=model, selection_rank=np.arange(1, len(picks)+1),
                    rank_pct=np.arange(1, len(picks)+1)/len(ordered) if len(ordered) else np.nan))
    result = pd.concat(selections, ignore_index=True)
    achieved = result.groupby(["sample", "model", "market", "month"]).size()
    P.require(achieved.eq(quotas.reindex(achieved.index.droplevel([0, 1])).to_numpy()).all() and
              len(result) == 3 * len(MODELS) * int(quotas.sum()), "Selection counts differ")
    return formation, result


def label_candidates(formation, labels, paths, index, sessions, temp, data):
    subset = formation.sort_values(data.KEY, ignore_index=True).assign(eligible_key=True)
    additional = temp / "positive_m1"
    additional.mkdir()
    info = SimpleNamespace(paths=paths, signals=subset, index=index, sessions=sessions, audit=[])
    actual, _ = data.build_labels(info, additional)
    label = "market_adjusted_return"
    joint = actual.merge(labels[[*data.KEY, label, "label_status"]], on=data.KEY, validate="one_to_one",
                         suffixes=("", "_prior"))
    P.require(len(joint) == int(formation.S9.sum()) and joint.label_status.eq(joint.label_status_prior).all()
              and np.allclose(joint[label], joint[f"{label}_prior"], equal_nan=True, rtol=0, atol=1e-13),
              "Candidate restriction changed S9 outcomes")
    return actual


def evaluate_candidates(eligible, formation, picks, labels, settings, data):
    key = data.KEY
    label = "market_adjusted_return"
    frame = formation.merge(labels[key + [label, "label_status"]], on=key, validate="one_to_one")
    tagged = picks.merge(labels[key + [label]], on=key, validate="many_to_one")
    coverage, metrics, selection = [], [], []
    for (market, month), panel in eligible.groupby(["market", "month"]):
        block = frame.loc[frame.market.eq(market) & frame.month.eq(month)]
        for sample in ("S9", "VQM7", "native"):
            universe = block if sample == "native" else block.loc[block[sample]]
            for model in MODELS:
                usable = universe.loc[universe[model].notna()]
                chosen = tagged.loc[tagged.market.eq(market) & tagged.month.eq(month)
                                    & tagged.model.eq(model) & tagged["sample"].eq(sample)]
                statuses = usable.label_status.value_counts()
                coverage.append(dict(market=market, month=month, sample=sample, model=model, trading=len(panel),
                                     discount_unavailable=int(panel.m1.isna().sum()), positive_m1=len(block),
                                     usable=len(usable), lost_to_feature_support=len(block)-len(usable),
                                     selected=len(chosen), selected_h60=int(chosen[label].count()),
                                     h60_observed=int(usable[label].count()),
                                     **{f"h60_{k}": int(v) for k, v in statuses.items() if k != "observed"}))
    for sample in ("S9", "VQM7", "native"):
        universe = frame if sample == "native" else frame.loc[frame[sample]]
        monthly = data.weights.monthly_metrics(universe[["month", label]].rename(columns={label: "actual_return"}),
                                               universe[MODELS], settings["evaluation"]["min_securities"])
        metrics.append(monthly.assign(sample=sample))
        for model in MODELS:
            chosen = tagged.loc[tagged["sample"].eq(sample) & tagged.model.eq(model)]
            values = chosen[label].dropna()
            per_month = chosen.groupby("month")[label].mean()
            selection.append(dict(sample=sample, model=model, picks=len(chosen), h60_rows=len(values),
                                  mean_selected_h60=values.mean(), median_selected_h60=values.median(),
                                  positive_selected_h60=values.gt(0).mean(), monthly_mean_selected_h60=per_month.mean()))
    monthly = pd.concat(metrics)
    stats = monthly.groupby(["sample", "model_id"]).agg(
        ic_mean=("rank_ic", "mean"), ic_median=("rank_ic", "median"), ic_months=("rank_ic", "count"),
        ic_positive=("rank_ic", lambda x: x.dropna().gt(0).mean()), h60_rows=("labeled_rows", "sum"),
        formed_rows=("formed_rows", "sum"), top_h60=("q5_return", "mean"), bottom_h60=("q1_return", "mean"),
        top_minus_bottom=("spread", "mean"), spread_months=("spread", "count")
    ).reset_index().rename(columns={"model_id": "model"})
    coverage = pd.DataFrame(coverage)
    return coverage.fillna({k: 0 for k in coverage if k.startswith("h60_")}), monthly, stats, pd.DataFrame(selection)


def execute(picks, quotes, events, dividends, sessions, settings):
    dates = pd.DatetimeIndex(picks.dt.unique()).sort_values()
    positions = sessions.searchsorted(dates, side="right")
    schedule = dict(zip(dates[positions < len(sessions)], sessions[positions[positions < len(sessions)]], strict=True))
    engine = importlib.import_module("src.analysis.final_oos_backtest_ledger")
    inputs = SimpleNamespace(selected=picks, quotes=quotes, events=events, dividends=dividends,
                             sessions=sessions, executions=schedule)
    book = engine.simulate(inputs, {**settings, "models": dict.fromkeys(picks.model.unique())})
    P.require(book["daily"].cash_krw.ge(0).all() and
              not book["trades"].security_id.str.startswith("cash_slot:").any(), "Cash or fills violate constraints")
    return book


def company_pnl(book, picks, settings):
    first = picks.sort_values("dt").drop_duplicates("security_id")
    lots = book["lots"].merge(first[["security_id", "code"]], on="security_id", validate="many_to_one")
    value = lots.groupby(["model", "code"], as_index=False).agg(
        net_pnl_krw=("net_pnl_krw", "sum"), buys_krw=("total_buy_krw", "sum"),
        dividends_krw=("cash_dividends_krw", "sum"), expenses_krw=("cost_krw", "sum"),
        ending_krw=("ending_value_krw", "sum"), lots=("lot_id", "size"))
    totals = value.groupby("model").net_pnl_krw.sum()
    nav = book["daily"].sort_values("dt").groupby("model").nav_krw.last()-settings["execution"]["initial_krw"]
    P.require(np.allclose(totals, nav.reindex(totals.index), atol=.01, rtol=0), "Company P&L differs from NAV")
    value = value.sort_values(["model", "net_pnl_krw", "code"], ascending=[True, False, True])
    value["rank"] = value.groupby("model").cumcount()+1
    value["net_share"] = value.net_pnl_krw/value.model.map(totals.where(totals.ne(0)))
    gain = value.net_pnl_krw.clip(lower=0)
    value["gain_share"] = gain/gain.groupby(value.model).transform("sum")
    value["cumulative_net_share"] = value.groupby("model").net_share.cumsum()
    value["cumulative_gain_share"] = value.groupby("model").gain_share.cumsum()
    return value


def exclusions(picks, pnl):
    history = pd.read_csv(earlier.OUTPUT / "tables/investment_exclusion.csv", dtype={"codes": str})
    shared = history.query("model=='C'").set_index("excluded").codes
    P.require(shared.loc[1] == read_evidence("valuation_contribution_case_code"), "Published shared exclusion differs from the verified case")
    frames, spec = [], []
    for model in MODELS:
        original = picks.loc[picks.model.eq(model)]
        leaders = pnl.loc[pnl.model.eq(model) & pnl.net_pnl_krw.gt(0)].code
        for family in ("own", "shared"):
            for k in (1, 3, 5):
                codes = leaders.head(k).to_list() if family == "own" else shared.loc[k].split("|")
                P.require(len(codes) == k, f"Insufficient positive gain contributors for {model}")
                frame = original.copy()
                removed = frame.code.isin(codes)
                frame.loc[removed, "security_id"] = "cash_slot:" + frame.loc[removed, "security_id"]
                frame.loc[removed, "close"] = 0
                name = f"{model}_{family}_{k}"
                frames.append(frame.assign(model=name))
                spec.append(dict(model=model, scenario=name, rule=family, excluded=k, codes="|".join(codes),
                                 excluded_selection_rows=int(removed.sum())))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(spec)


def cases(eligible, formation, labels, picks, pnl, ranks, prices, background, originals, data):
    key = data.KEY
    c = pnl.loc[pnl.model.eq("C")]
    report = pd.concat([c.head(5).assign(case="top5"), c.tail(5).sort_values("rank", ascending=False).assign(case="bottom5")])
    if read_evidence("valuation_contribution_case_code") not in report.code.to_numpy() and c.code.eq(read_evidence("valuation_contribution_case_code")).any():
        report = pd.concat([report, c.loc[c.code.eq(read_evidence("valuation_contribution_case_code"))].assign(case="verified_case")])
    primary = picks.loc[picks.model.eq("C") & picks.code.isin(report.code)].copy()
    primary = primary.sort_values(["dt", "market", "selection_rank"]).drop_duplicates("code")
    ids = picks.assign(picked=True).pivot(index=key, columns="model", values="picked")
    ids = ids.reindex(columns=MODELS).fillna(False).add_prefix("selected_").reset_index()
    background_prior = pd.read_csv(earlier.OUTPUT / "tables/shap_summary.csv").query("group=='all'").set_index("feature")
    means = background_prior.loc[earlier.FIELDS, "background_mean"]
    P.require(np.allclose(means, background.mean(), atol=1e-13, rtol=0), "SHAP development baseline differs")
    phi = (ranks-means)/7
    start = formation[[*key, "krx_pbr", "m1", "operating_margin", "revenue_yoy", "volatility", "turnover", "momentum_60d", "C"]]
    start = start.join(phi.add_prefix("shap_"))
    summary = primary.merge(start, on=key, validate="one_to_one").merge(ids, on=key, validate="one_to_one")
    P.require(np.allclose(summary.C, means.mean()+summary[[f"shap_{f}" for f in earlier.FIELDS]].sum(axis=1),
                          rtol=0, atol=1e-14), "Case SHAP does not reconcile")
    value = P.value_paths(primary.assign(company_name=""), eligible, prices, data)
    columns = [*key, "krx_pbr_end", "bps", "bps_end", "log_bps", "log_pbr", "decomposition_status", "end"]
    summary = summary.merge(value[columns], on=key, validate="one_to_one").merge(
        labels[[*key, "market_adjusted_return", "label_status"]], on=key, validate="one_to_one")
    summary = summary.merge(originals[[*key, "company_name", "name_source"]], on=key, validate="one_to_one")
    summaries = summary.merge(report.drop(columns="model"), on="code", validate="one_to_one")
    return summaries


def run(temp, data, settings, config):
    eligible, originals, published_scores, official, old_labels, prices, index, sessions, bg, hashes = earlier.input_data(
        temp, data, settings, config
    )
    eligible, ranks, scores, _, _ = earlier.form_strategies(eligible, originals, published_scores, official, settings, data)
    paths = data.source_paths(P.ROOT)
    formation, picks = candidate_design(eligible, scores, official, settings, data)
    labels = label_candidates(formation, old_labels, paths, index, sessions, temp, data)
    coverage, ic_monthly, ic, returns = evaluate_candidates(eligible, formation, picks, labels, settings, data)
    print(f"Frozen positive-M1 candidates: S9={formation.S9.sum():,}, VQM7={formation.VQM7.sum():,}, all={len(formation):,}", flush=True)
    quotes, events, aliases = data.quote_and_event_inputs(paths, prices, sessions, [])
    dividends = data.verified_dividends(paths, quotes.dropna(subset="isin"), sessions, aliases, [])
    picks["security_id"] = picks.security_id.replace(aliases)
    primary = picks.loc[picks["sample"].eq("S9")].copy()
    all_picks = picks.assign(model=np.where(picks["sample"].eq("S9"), picks.model, picks["sample"]+"_"+picks.model))
    baseline = execute(all_picks, quotes, events, dividends, sessions, settings)
    pnl = company_pnl(baseline, all_picks, settings)
    primary_pnl = pnl.loc[pnl.model.isin(MODELS)]
    alternate, scenarios = exclusions(primary, primary_pnl)
    excluded = execute(alternate, quotes, events, dividends, sessions, settings)
    report = importlib.import_module("src.analysis.final_oos_backtest_report")
    performance, monthly, daily, sensitivity, contributions = portfolio_tables(
        baseline["daily"], excluded["daily"], primary_pnl, scenarios, settings, report, P
    )
    tests, paired_months = statistical_tests(ic_monthly, monthly, daily, PAIRS, settings, data)
    studies = cases(eligible, formation, labels, primary, primary_pnl, ranks, prices, bg, originals, data)
    return dict(candidate_universe_coverage=coverage, model_rank_ic=ic, model_return_comparison=returns,
                portfolio_performance=performance, monthly_return_differences=paired_months,
                daily_nav=daily, company_pnl=primary_pnl, concentration_comparison=contributions,
                exclusion_sensitivity=sensitivity, company_case_studies=studies, statistical_tests=tests), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    settings = json.loads(P.published("config/45_final_oos_backtest.json"))
    with tempfile.TemporaryDirectory(prefix="vqm-investment-") as folder:
        temp = Path(folder)
        for folder in ("src", "config"):
            shutil.copytree(P.ROOT / folder, temp / folder)
        sys.path.insert(0, str(temp))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        config = data.read_config(temp, settings)
        settings.update(evaluation=config[2]["evaluation"], seed=config[2]["seed"], features_9=config[2]["features_9"])
        tables, inputs = run(temp, data, settings, config)
        dependencies = [earlier.OUTPUT / "tables" / f"{name}.csv" for name in ("investment_exclusion", "shap_summary")]
        inputs.update({p.relative_to(P.ROOT).as_posix(): data.features.sha256(p) for p in dependencies})
    destination = args.output / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(destination / f"{name}.csv", index=False)
    (args.output/"run_manifest.json").write_text(json.dumps(dict(
        commit=P.COMMIT, inputs=inputs, evaluation=settings["evaluation"], seed=settings["seed"]), indent=2),
        encoding="utf-8")
    print(f"Wrote {len(tables)} result tables", flush=True)


if __name__ == "__main__":
    main()
