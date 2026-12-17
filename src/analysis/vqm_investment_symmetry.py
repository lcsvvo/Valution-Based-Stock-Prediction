"""Replay only the common union of C and V's five largest P&L contributors."""

from src.private_evidence import read_evidence

import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd

from .vqm_investment_validation import OUTPUT, P, execute
from .vqm_recovery_validation import V


def load_reference(temp, settings):
    for folder in ("src", "config"):
        shutil.copytree(ROOT / folder, temp / folder)
    sys.path.insert(0, str(temp))
    data = importlib.import_module("src.analysis.final_oos_backtest_data")
    config = data.read_config(temp, settings)
    manifest = json.loads((OUTPUT / "run_manifest.json").read_text(encoding="utf-8"))
    P.require(manifest["commit"] == P.COMMIT, "Investment manifest uses a different STEP 45 commit")
    # Only STEP 45 inputs are needed to rebuild the two sets of allocation keys.
    released = json.loads(P.published(f"{P.STEP45}/run_manifest.json"))["inputs"]
    for path, expected in released.items():
        if path.endswith(".parquet"):
            P.require(manifest["inputs"][path] == expected and data.features.sha256(P.ROOT / path) == expected,
                      f"STEP 45 input changed: {path}")
    return data, config, data.source_paths(P.ROOT)


def run(temp):
    def read(name):
        return pd.read_csv(OUTPUT / "tables" / f"{name}.csv", dtype={"code": str, "codes": str})

    past = read("exclusion_sensitivity")
    P.require(len(past) == 30 and not past.duplicated(["model", "rule", "excluded"]).any(),
              "Expected 30 distinct existing cash scenarios")
    strategies = ["C", "V"]
    own = past.loc[past.model.isin(strategies) & past.rule.eq("own") & past.excluded.eq(5)].set_index("model")
    verified_case = past.loc[past.model.isin(strategies) & past.rule.eq("shared") & past.excluded.eq(1)].set_index("model")
    intact = read("portfolio_performance").set_index("model").loc[strategies]
    pnl = read("company_pnl")
    concentration = read("concentration_comparison")
    union = sorted({code for codes in own.codes for code in codes.split("|")})
    P.require(verified_case.codes.eq(read_evidence("valuation_contribution_case_code")).all() and len(union) == 9, "Stored exclusion sets differ")
    for model in strategies:
        codes = pnl.loc[pnl.model.eq(model)].sort_values("rank").head(5).code.to_list()
        P.require(codes == own.loc[model, "codes"].split("|"), f"{model} own exclusions differ from ranked P&L")

    settings = json.loads(P.published("config/45_final_oos_backtest.json"))
    data, config, paths = load_reference(temp, settings)
    prices, index, sessions = data.raw_close_inputs(paths, pd.Timestamp(settings["oos_start"]))
    originals, scores, official = data.load_signals(
        P.ROOT / settings["panel"]["path"], P.ROOT / config[3]["inputs"]["roa"],
        settings, config, paths, prices, sessions, index, []
    )
    candidate = originals.loc[originals.m1.gt(0) & originals.m1.lt(1) &
                              originals.krx_pbr.gt(0) & originals.industry.notna()].copy()
    P.require(len(candidate) == 22545, "Positive-M1 S9 changed")
    candidate["C"] = scores.loc[candidate.index, "C"]
    candidate["V"] = candidate[[f"{field}_rank" for field in V]].mean(axis=1)
    quotas = official.loc[official.model.eq("C")].groupby(["market", "month"]).size()
    selected = []
    for cell, group in candidate.groupby(["market", "month"]):
        quota = quotas.get(cell, 0)
        for model in strategies:
            ordered = group.sort_values([model, *data.weights.SORT_KEYS],
                                        ascending=[False, True, True, True, True]).head(quota)
            selected.append(ordered[[*data.KEY, "security_id", "close"]].assign(
                model=model, selection_rank=np.arange(1, len(ordered)+1)
            ))
    picks = pd.concat(selected, ignore_index=True)
    P.require(picks.groupby("model").size().eq(1590).all(), "The STEP 45 quota changed")
    quotes, events, aliases = data.quote_and_event_inputs(paths, prices, sessions, [])
    dividends = data.verified_dividends(paths, quotes.dropna(subset="isin"), sessions, aliases, [])
    picks["security_id"] = picks.security_id.replace(aliases)
    expected_dates = pd.to_datetime(read("daily_nav").query("model=='C'").dt)
    result, observed = [], []
    union_picks = []
    for model in strategies:
        choices = picks.loc[picks.model.eq(model)].copy()
        for row in past.loc[past.model.eq(model)].itertuples():
            hits = choices.code.isin(row.codes.split("|"))
            P.require(hits.sum() == row.excluded_selection_rows, "Stored scenario selection count differs")
        scenarios = [
            ("intact", [], intact.loc[model, "final_nav_krw"], "existing"),
            ("own_top5", own.loc[model, "codes"].split("|"), own.loc[model, "final_nav_krw"], "existing"),
            ("union_top5", union, np.nan, "replay"),
            ("verified_case", [read_evidence("valuation_contribution_case_code")], verified_case.loc[model, "final_nav_krw"], "existing"),
            ("previous_shared_top5", past.query("model==@model and rule=='shared' and excluded==5").codes.item().split("|"),
             past.query("model==@model and rule=='shared' and excluded==5").final_nav_krw.item(), "existing"),
        ]
        for scenario, codes, nav, source in scenarios:
            hit = choices.code.isin(codes)
            result.append(dict(model=model, scenario=scenario, code_list="|".join(codes), list_size=len(codes),
                               excluded_selection_rows=int(hit.sum()), excluded_selected_codes=choices.loc[hit, "code"].nunique(),
                               final_nav_krw=nav, source=source))
            if codes:
                observed.append(choices.loc[hit, [*data.KEY, "model", "selection_rank"]].assign(scenario=scenario))
            if scenario == "union_top5":
                cash = choices.copy()
                cash.loc[hit, "security_id"] = "cash_slot:" + cash.loc[hit, "security_id"]
                cash.loc[hit, "close"] = 0
                union_picks.append(cash)

    replay = execute(pd.concat(union_picks, ignore_index=True), quotes, events, dividends, sessions, settings)
    daily = replay["daily"].sort_values(["model", "dt"])
    P.require(all(pd.DatetimeIndex(rows.dt).equals(pd.DatetimeIndex(expected_dates)) for _, rows in daily.groupby("model"))
              and len(expected_dates) == 684, "Union scenario changed the 684 trading sessions")
    ending = daily.groupby("model").nav_krw.last()
    summary = pd.DataFrame(result)
    mask = summary.source.eq("replay")
    summary.loc[mask, "final_nav_krw"] = summary.loc[mask, "model"].map(ending)
    initial = settings["execution"]["initial_krw"]
    summary["net_return"] = summary.final_nav_krw/initial-1
    summary["nav_change_vs_intact_krw"] = summary.final_nav_krw-summary.model.map(intact.final_nav_krw)
    summary["return_change_vs_intact"] = summary.nav_change_vs_intact_krw/initial
    by_scenario = summary.pivot(index="scenario", columns="model", values="net_return")
    summary["delta_c_minus_v"] = summary.scenario.map(by_scenario.C-by_scenario.V)
    for k in (1, 3, 5):
        shares = concentration.loc[concentration.top_k.eq(k)].set_index("model").net_share
        summary[f"intact_top{k}_net_pnl_share"] = summary.model.map(shares)
    return summary, pd.concat(observed, ignore_index=True).sort_values(["scenario", "model", "dt", "code"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="vqm-symmetry-") as directory:
        summary, selections = run(Path(directory))
    folder = OUTPUT / "tables"
    summary.to_csv(folder / "concentration_symmetry.csv", index=False)
    selections.to_csv(folder / "concentration_symmetry_excluded_selections.csv", index=False)
    print(summary[["model", "scenario", "list_size", "excluded_selection_rows", "net_return", "delta_c_minus_v"]]
          .to_string(index=False))
