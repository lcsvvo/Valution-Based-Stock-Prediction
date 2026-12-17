"""Rebuild STEP 33 using dated KRX, STEP 77 and verified filing inputs."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess

import pandas as pd

from src.analysis.pre_augmentation_abc_baseline import software_versions
from src.analysis.valuation_core import inputs as core
from .survivorship_events import cash_dividends, delisting_outcomes, listing_actions, verify_splits
from .survivorship_panel import MODELS, apply_verified_terminal_labels, attach_baseline_scores, fill_pr103
from .survivorship_panel import filing_issuer_evidence, market_features, month_panel
from .survivorship_panel import return_labels, terminal_labels, verified_history
from .survivorship_prices import DAILY, adjusted_returns, expand_official_exits, integrate_prices, link_exits, stage_quotes
from .survivorship_report import coverage_table, diagnostics, exit_audit, validate_outputs
from .survivorship_sources import EQUITY_GROUPS, KEY, SPELL, STAGE, krx_month, official_exits, source_inventory
from .valuation_research_inputs import digest


def save_parquet(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, compression="zstd", index=False)
    temporary.replace(path)


def run(root, raw, target, reports, scratch, pr103=None):
    years = range(2014, 2027)
    cutoff = pd.Timestamp("2026-12-04")
    code = {path.name: digest(path) for path in Path(__file__).parent.glob("survivorship_*.py")}
    paths, inputs = source_inventory(root, raw, years, pr103)
    manifest = dict(stage=STAGE, observed_through=cutoff.date().isoformat(), code=code, software=software_versions(),
                    base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    periods={"training": [2014, 2021], "validation": [2022, 2023], "coverage_only": [2024, 2026]},
                    inputs=inputs.rows)
    # A year's checkpoints are reusable only under the same data and code hashes.
    quote_inputs = [row for row in inputs.rows if row["source"] in {"STEP05_quotes", "STEP05_identity"}]
    quote_code = [inspect.getsource(func) for func in (krx_month, stage_quotes)]
    signature = hashlib.sha256(json.dumps([quote_inputs, quote_code], sort_keys=True).encode()).hexdigest()
    cache = scratch / signature
    cache.mkdir(parents=True, exist_ok=True)
    price_sources = {"STEP05_quotes", "STEP05_identity", "STEP05_prior", "STEP10", "STEP77", "STEP77_reference", "STEP26", "KRX_20037"}
    price_inputs = [row for row in inputs.rows if row["source"] in price_sources]
    price_code = [code["survivorship_prices.py"], inspect.getsource(market_features), inspect.getsource(official_exits)]
    price_signature = hashlib.sha256(json.dumps([price_inputs, price_code, str(cutoff)], sort_keys=True).encode()).hexdigest()
    price_cache = scratch / price_signature
    price_cache.mkdir(parents=True, exist_ok=True)
    for directory in (target, reports / "tables", reports / "figures"):
        directory.mkdir(parents=True, exist_ok=True)
    print("Verified source inventory", flush=True)
    index = core.market_calendar(paths, years=years)
    index = index.loc[index.dt.le(cutoff)].copy()
    index["index_return"] = index.groupby("market").close.pct_change()
    ends = index.loc[index.market.eq("KOSPI"), "dt"]
    ends = ends.groupby(ends.dt.to_period("M")).max()
    ends = pd.DatetimeIndex(ends.loc[ends.index.to_timestamp(how="end").normalize() <= cutoff])
    registry = stage_quotes(paths, years, cache)
    reported = official_exits(paths["official"], cutoff, keep_other_securities=True)
    scope = reported.assign(in_common_share_scope=reported.security_group.isin(EQUITY_GROUPS)).groupby(
        [reported.delisting_date.dt.year.rename("year"), "security_group", "in_common_share_scope"],
        dropna=False).size().rename("events").reset_index()
    official = official_exits(paths["official"], cutoff, paths["prior_exits"])
    candidates = expand_official_exits(official, paths["prior_exits"], paths["mapped"], pd.DatetimeIndex(index.dt.unique()).sort_values())
    exits = link_exits(candidates, registry)
    registry = registry.merge(exits.dropna(subset=SPELL)[[*SPELL, "delisting_date", "reason_type", "reason", "reason_source", "transfer_reported",
                              "merger_exchange_reported", "demerger_reported", "code_change_reported", "successor_code"]],
                              on=SPELL, how="left", validate="one_to_one")
    events = listing_actions(paths, years, registry)
    action_ids = events.loc[events.kind.eq("split_consolidation")].dropna(subset=SPELL)[SPELL].drop_duplicates()
    history = verified_history(paths["step19"], [paths[y, "financial_history_pit"] for y in years if y >= 2024])
    history = history.loc[history.usable_on.le(cutoff)]
    issuer_documents = filing_issuer_evidence(history, paths["filing_identity"], [cache / f"krx_{y}.parquet" for y in years])
    prices, months, event_quotes, terminal_quotes, scores = [], [], [], [], []
    tail = None
    for year in years:
        print(f"Year {year}: integration and PIT month end", flush=True)
        phase = "development" if year < 2024 else "evaluation"
        year_path = target / phase / f"year={year}"
        year_path.mkdir(parents=True, exist_ok=True)
        daily_path = year_path / "daily.parquet"
        month_path = year_path / "month_panel.parquet"
        checkpoint = price_cache / f"daily_{year}.parquet"
        if checkpoint.exists():
            daily = pd.read_parquet(checkpoint)
            window = pd.concat([tail, daily], ignore_index=True)
        else:
            base = pd.read_parquet(paths[year, "daily"], columns=DAILY)
            krx = pd.read_parquet(cache / f"krx_{year}.parquet")
            supp = pd.read_parquet(paths[year, "delisted_price_supplement"])
            daily = integrate_prices(base, krx, supp, registry, exits, index)
            window = adjusted_returns(pd.concat([tail, daily], ignore_index=True))
            features = market_features(window, index)
            daily = features.loc[features.dt.dt.year.eq(year)].copy()
            save_parquet(daily, checkpoint)
        # Previous rows carry only price evidence into the next year's feature calculation.
        tail = window.loc[window.pos.ge(window.pos.max() - 251), daily.columns.difference(
            ["momentum_20d", "momentum_60d", "momentum_120d", "beta_252d"], sort=False)].copy()
        if daily.duplicated(KEY).any() or daily.dt.lt(daily.listing_date).any():
            raise ValueError(f"Invalid listing-spell date key in {year}")
        event_quotes.append(daily.merge(action_ids, on=SPELL))
        terminal_quotes.append(daily.loc[daily.trading_status.eq("liquidation") & daily.volume.gt(0), [*KEY, "close"]])
        panel = month_panel(paths[year, "valuation_pit_panel"], paths[year, "valuation"], paths[year, "issuer_mapping"],
                            daily, history, ends[ends.year == year], issuer_documents)
        panel = fill_pr103(panel, paths.get((year, "pr103")))
        panel = panel.merge(exits.dropna(subset=SPELL)[[*SPELL, "delisting_date"]], on=SPELL, how="left", validate="many_to_one")
        panel = panel.loc[panel.dt.le(cutoff) & (panel.delisting_date.isna() | panel.dt.lt(panel.delisting_date))].drop(columns="delisting_date")
        if year < 2024:
            panel, scores_for_year = attach_baseline_scores(panel, paths[year, "peer_scores"])
            scores.append(scores_for_year)
        else:
            panel = panel.assign(**{name: float("nan") for name in MODELS})
        if panel.duplicated(KEY).any():
            raise ValueError(f"Repeated month-end security key in {year}")
        temporary = daily_path.with_suffix(".tmp")
        shutil.copyfile(checkpoint, temporary)
        temporary.replace(daily_path)
        save_parquet(panel, month_path)
        prices.append(daily_path)
        months.append(panel)
    panel = pd.concat(months, ignore_index=True)
    evidence = panel.loc[panel.issuer_verified.eq(True) & panel.issuer_available_on.le(panel.dt)].dropna(subset=["corp_code"])
    issuer = evidence[[*SPELL, "corp_code"]].drop_duplicates()
    registry = registry.merge(issuer.loc[~issuer.duplicated(SPELL, keep=False)], on=SPELL, how="left", validate="one_to_one")
    registry["listing_evidence"] = "KRX_dated_security"
    registry = pd.concat([registry, exits.loc[exits.spell.isna()].assign(listing_evidence="KRX_exit_only")], ignore_index=True)
    actions = verify_splits(events, pd.concat(event_quotes, ignore_index=True))
    settlement = delisting_outcomes(exits, paths["settlement"], pd.concat(terminal_quotes, ignore_index=True))
    print("Return labels and coverage", flush=True)
    label_key = hashlib.sha256(json.dumps([code, inputs.rows], sort_keys=True).encode()).hexdigest()
    label_cache = scratch / label_key
    label_cache.mkdir(parents=True, exist_ok=True)
    label_checkpoint = label_cache / "development_labels.parquet"
    if label_checkpoint.exists():
        labels = pd.read_parquet(label_checkpoint)
    else:
        labels = return_labels(panel, index, prices[:10], settlement, cache / "label_quotes")
        labels = labels.merge(panel[[*KEY, "in_step26"]], on=KEY, validate="many_to_one")
        before_labels = return_labels(panel.loc[panel.in_step26], index, [paths[y, "daily"] for y in range(2014, 2024)],
                                      settlement, cache / "label_original_quotes")
        before = before_labels[[*KEY, "horizon", "market_adjusted_return"]].rename(
            columns={"market_adjusted_return": "baseline_market_adjusted_return"})
        labels = labels.merge(before, on=[*KEY, "horizon"], how="left", validate="one_to_one")
        save_parquet(labels, label_checkpoint)
    scenarios = terminal_labels(labels, settlement, prices[:10], actions)
    labels = apply_verified_terminal_labels(labels, scenarios)
    checks = exit_audit(exits, paths, years, prices, panel, labels)
    coverage = coverage_table(checks, panel, labels, actions, settlement, pd.concat(scores, ignore_index=True))
    validation = validate_outputs(paths, prices, panel, labels, settlement, cutoff)
    distributions, bins, metrics = diagnostics(panel, checks, labels, reports / "figures/pbr_delisting.png")
    save_parquet(registry, target / "listing_spells.parquet")
    save_parquet(index, target / "market_calendar.parquet")
    save_parquet(history, target / "pit_quarter_versions.parquet")
    save_parquet(issuer_documents, target / "issuer_filing_evidence.parquet")
    save_parquet(actions, target / "corporate_actions.parquet")
    save_parquet(cash_dividends(paths, years), target / "cash_dividends.parquet")
    save_parquet(settlement, target / "delisting_settlement.parquet")
    save_parquet(labels, target / "development_return_labels.parquet")
    save_parquet(scenarios, target / "development_terminal_scenarios.parquet")
    for name, frame in (("episode_checks", checks), ("coverage", coverage), ("vqm_distribution", distributions),
                        ("pbr_delisting", bins), ("development_monthly_metrics", metrics), ("validation", validation),
                        ("krx_security_scope", scope)):
        frame.to_csv(reports / "tables" / f"{name}.csv", index=False, lineterminator="\n")
    if inputs.verify_unchanged():
        raise ValueError("A source file changed while STEP 33 was running")
    manifest["outputs"] = [{"path": str(p.relative_to(target)).replace("\\", "/"), "sha256": digest(p)}
                           for p in sorted(target.rglob("*.parquet"))]
    manifest["report_outputs"] = [{"path": p.relative_to(reports).as_posix(), "sha256": digest(p)}
                                  for p in sorted(reports.rglob("*")) if p.suffix in (".csv", ".png")]
    (reports / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--pr103", type=Path, help="PR #103 per_final_recovery input directory")
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, args.raw or root / "data/raw", args.data_output, args.report_output, args.scratch, args.pr103)


if __name__ == "__main__":
    main()
