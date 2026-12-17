"""Count the STEP 28 A/B/C common sample under alternative PBR availability scenarios.

The STEP 28 peer rules stay fixed. Only the set of issuer-months that has a usable PBR changes:

* ``verified``: STEP 28 verified PBR plus the PR #95 exact DART-KRX share-count recoveries.
* ``krx``: the PR #97 KRX daily PBR alone, on the same month-end session and close (the professor's choice).
* ``mixed``: ``verified`` first, gaps filled with the ``krx`` PBR.
* ``upper``: every tradable issuer-month with a point-in-time financial filing (an upper bound).

Only sample sizes are computed. Signals, returns and performance are never compared across scenarios.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.relative_valuation_peers import _edge_tables, window_growth
from src.analysis.valuation_core import inputs as core
from src.analysis.valuation_core.models import RULES
from src.preprocessing.valuation_research_inputs import digest

SCENARIOS = ("verified", "krx", "mixed", "upper")
PERIODS = ((2014, 2021, "development"), (2022, 2023, "internal_validation"), (2024, 2026, "final_oos"))
KRX_KEY = ["dt", "market", "code"]
PROOF = ["receipt", "scope", "period_end", "financial_available_on"]


def flag(values):
    """Missing booleans count as a failed condition."""
    return pd.Series(values).astype("boolean").fillna(False).to_numpy(bool)


def data_path(base, year, section):
    phase = "development" if year < 2024 else "evaluation"
    return base / phase / f"year={year}" / f"{section}.parquet"


def number(values):
    text = values.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text.mask(text.isin(["", "-"])), errors="coerce")


def verified_mask(panel, pbr_path):
    """STEP 28 verified PBR or a PR #95 exact share-count recovery with the same filing proof."""
    supplement = core._dates(pd.read_parquet(pbr_path, columns=[
        *KRX_KEY, *PROOF, "pbr_source", "pbr_supplement", "bps_supplement_krw"]))
    supplement = supplement.rename(columns={col: f"proof_{col}" for col in PROOF})
    for col in ("dt", *[f"proof_{c}" for c in PROOF if c in ("period_end", "financial_available_on")]):
        supplement[col] = pd.to_datetime(supplement[col]).astype("datetime64[ns]")
    merged = panel[[*KRX_KEY, *PROOF, "close", "eligible_key", "finance_pit"]].merge(
        supplement, on=KRX_KEY, how="left", validate="one_to_one")
    same_proof = pd.concat([merged[col].eq(merged[f"proof_{col}"]).fillna(False) for col in PROOF],
                           axis=1).all(axis=1)
    pbr, bps = merged.pbr_supplement, merged.bps_supplement_krw
    exact = (merged.eligible_key & merged.finance_pit & same_proof & merged.pbr_source.eq("exact_dart_krx")
             & pbr.gt(0) & bps.gt(0) & np.isclose(pbr, merged.close / bps, rtol=1e-9, atol=1e-9))
    return flag(panel.a_eligible) | flag(exact)


def krx_fill(panel, krx_dir, *, years=None, return_pbr=False):
    """Join the PR #97 KRX month-end PBR to each panel row and record the join checks."""
    frames = []
    dates = set(panel.dt.dt.strftime("%Y%m%d"))
    paths = (sorted(krx_dir.glob("krx_bps_pbr_*.parquet")) if years is None else
             [krx_dir / f"krx_bps_pbr_{year}.parquet" for year in years])
    for path in paths:
        frame = pd.read_parquet(path, columns=["date", "market", "stock_code", "close", "PBR", "security_type"])
        frames.append(frame.loc[frame.date.isin(dates)])
    krx = pd.concat(frames, ignore_index=True)
    krx = krx.assign(dt=pd.to_datetime(krx.date, format="%Y%m%d").astype("datetime64[ns]"),
                     code=krx.stock_code.astype(str), krx_close=number(krx.close), krx_pbr=number(krx.PBR))
    if krx.duplicated(KRX_KEY).any():
        raise ValueError("PR #97 has more than one row per session, market and security code")
    merged = panel[[*KRX_KEY, "close"]].merge(krx[[*KRX_KEY, "krx_close", "krx_pbr", "security_type"]],
                                             on=KRX_KEY, how="left", validate="one_to_one")
    same_close = np.isclose(merged.krx_close, merged.close, rtol=0, atol=0.5)
    usable = merged.krx_pbr.gt(0) & same_close & merged.security_type.eq("COMMON")
    checks = pd.DataFrame({
        "krx_row_found": merged.krx_close.notna(),
        "krx_common_share": merged.security_type.eq("COMMON"),
        "krx_close_matches_panel": same_close,
        "krx_positive_pbr": merged.krx_pbr.gt(0),
        "krx_pbr_usable": usable,
    })
    if return_pbr:
        return flag(usable), checks.apply(flag), merged.krx_pbr.where(usable & np.isfinite(merged.krx_pbr))
    return flag(usable), checks.apply(flag)


def availability(panel, history, masks):
    """Count B peers, defined C pairs and positive C peers per scenario, one synchrony matrix per pool."""
    columns = {}
    for scenario in SCENARIOS:
        columns[f"{scenario}_b_peers"] = np.zeros(len(panel), int)
        columns[f"{scenario}_c_defined"] = np.zeros(len(panel), int)
        columns[f"{scenario}_c_positive"] = np.zeros(len(panel), int)
    pooled = panel.eligible_key & panel.finance_pit & panel.sector_dated
    for day, month in panel.loc[pooled].groupby("dt"):
        month = month.sort_values("corp_code")
        groups = [g for _, g in month.groupby(core.POOL, observed=True, sort=False) if len(g) > 1]
        growth, _ = window_growth(history, month, day, RULES)
        for group in groups:
            rows = group.index.to_numpy()
            sales, operating = _edge_tables(group, growth, RULES)
            weight = RULES["revenue_weight"]
            sync = weight * sales[0] + (1 - weight) * operating[0]
            defined, positive = np.isfinite(sync), sync > 0
            np.fill_diagonal(defined, False)
            np.fill_diagonal(positive, False)
            for scenario in SCENARIOS:
                member = masks[scenario][rows]
                columns[f"{scenario}_b_peers"][rows] = member.sum() - member
                columns[f"{scenario}_c_defined"][rows] = (defined & member[None, :]).sum(axis=1)
                columns[f"{scenario}_c_positive"][rows] = (positive & member[None, :]).sum(axis=1)
    return pd.DataFrame(columns, index=panel.index)


REASONS = ("no_pbr", "no_dated_industry", "b_peers_under_5", "c_no_comparable_history",
           "c_positive_peers_under_5", "no_60d_label", "abc_label_ready")


def first_blocker(panel, counts, masks, has_label):
    """Assign each tradable issuer-month to the first STEP 28 condition it fails under each scenario."""
    minimum = RULES["min_peers"]
    pooled = (panel.eligible_key & panel.finance_pit & panel.sector_dated).to_numpy()
    reasons = {}
    for scenario in SCENARIOS:
        b = counts[f"{scenario}_b_peers"].to_numpy()
        defined = counts[f"{scenario}_c_defined"].to_numpy()
        positive = counts[f"{scenario}_c_positive"].to_numpy()
        reasons[scenario] = np.select(
            [~masks[scenario], ~pooled, b < minimum, defined == 0, positive < minimum, ~has_label],
            list(REASONS[:-1]), REASONS[-1])
    return pd.DataFrame(reasons, index=panel.index)


def labelled(panel, daily, calendar):
    """60-session labels with the period-end purge used by the industry coverage audit."""
    final, parts = core.FINAL, []
    try:
        for begin, end, phase in PERIODS:
            core.FINAL = pd.Timestamp(begin, 1, 1)
            scope = panel.loc[panel.dt.dt.year.between(begin, end)]
            folder = "development" if begin < 2024 else "evaluation"
            files = [daily / folder / "daily" / f"{year}.parquet" for year in range(begin, end + 1)]
            labels = core.final_labels(scope, calendar, files)
            kept = labels[core.LABEL].notna() & labels[core.END].lt(pd.Timestamp(end + 1, 1, 1))
            parts.append(labels.loc[kept, core.SIGNAL_KEY])
    finally:
        core.FINAL = final
    keys = pd.concat(parts, ignore_index=True).assign(label=True)
    joined = panel[core.SIGNAL_KEY].merge(keys, on=core.SIGNAL_KEY, how="left", validate="one_to_one")
    return joined.label.eq(True).to_numpy()


def period_of(dates):
    years = dates.dt.year
    return np.select([years.lt(2022), years.lt(2024)], ["development", "internal_validation"], "final_oos")


def summarise(panel, reasons):
    minimum = RULES["minimum_monthly_issuers"]
    tradable = panel.eligible_key
    long = []
    for scenario in SCENARIOS:
        table = pd.crosstab(panel.dt[tradable], reasons.loc[tradable, scenario]).reindex(columns=REASONS, fill_value=0)
        table = table.reindex(pd.DatetimeIndex(panel.dt.unique()).sort_values(), fill_value=0)
        stacked = table.stack().rename("issuer_months").reset_index()
        stacked.columns = ["dt", "blocker", "issuer_months"]
        long.append(stacked.assign(scenario=scenario))
    monthly = pd.concat(long, ignore_index=True)[["dt", "scenario", "blocker", "issuer_months"]]
    monthly["period"] = period_of(monthly.dt)
    monthly["meets_monthly_minimum"] = monthly.blocker.eq("abc_label_ready") & monthly.issuer_months.ge(minimum)
    common = monthly.loc[monthly.blocker.eq("abc_label_ready")]
    summary = common.groupby(["period", "scenario"], sort=False).agg(
        months=("dt", "size"), abc_label_issuer_months=("issuer_months", "sum"),
        months_meeting_minimum=("meets_monthly_minimum", "sum"),
        issuer_months_in_qualifying_months=("issuer_months", lambda s: int(s[s.ge(minimum)].sum())),
        median_monthly_issuers=("issuer_months", "median")).reset_index()
    summary["interval_ready"] = summary.months_meeting_minimum.ge(RULES["bootstrap_minimum_months"])
    summary["period"] = pd.Categorical(summary.period, [p[2] for p in PERIODS], ordered=True)
    summary["scenario"] = pd.Categorical(summary.scenario, SCENARIOS, ordered=True)
    summary = summary.sort_values(["period", "scenario"])
    monthly["dt"] = monthly.dt.dt.strftime("%Y-%m-%d")
    return monthly, summary


def checks_table(panel, masks, krx_checks):
    rows = []
    base = panel.eligible_key & panel.finance_pit
    for name, values in [("tradable_issuer_month", panel.eligible_key), ("pit_financial_filing", base),
                         ("dated_industry", base & panel.sector_dated),
                         *[(col, base & values) for col, values in krx_checks.items()],
                         *[(f"{s}_pbr_available", base & masks[s]) for s in SCENARIOS]]:
        for period, group in values.groupby(period_of(panel.dt)):
            rows.append(dict(check=name, period=period, issuer_months=int(group.sum())))
    return pd.DataFrame(rows)


def run(root, krx_dir, output):
    base = root / "data/processed/26_valuation_research_preprocessing"
    daily = root / "data/processed/final_preprocessing"
    pbr_path = root / "data/processed/pbr_gap_recovery/pbr_monthly.parquet"
    paths = {(y, name): data_path(base, y, name) for y in core.YEARS
             for name in ("valuation_pit_panel", "financial_history_pit", "market_features")}
    panel = core.load_panel(paths).reset_index(drop=True)
    for col in ("dt", "period_end", "financial_available_on"):
        panel[col] = pd.to_datetime(panel[col]).astype("datetime64[ns]")
    for col in ("eligible_key", "finance_pit", "sector_dated", "a_eligible"):
        panel[col] = flag(panel[col])
    calendar = core.market_calendar(paths)
    calendar["dt"] = calendar.dt.astype("datetime64[ns]")
    print(f"Panel {len(panel):,} issuer-months", flush=True)

    verified = verified_mask(panel, pbr_path)
    krx_usable, krx_checks = krx_fill(panel, krx_dir)
    pit = (panel.eligible_key & panel.finance_pit).to_numpy()
    masks = {"verified": verified & pit, "krx": krx_usable & pit, "mixed": (verified | krx_usable) & pit, "upper": pit}
    print({k: int(v.sum()) for k, v in masks.items()}, flush=True)

    history = core._dates(pd.concat([pd.read_parquet(paths[y, "financial_history_pit"],
                                                     columns=[*core.VERSION_COLUMNS, "rcept_no"])
                                     for y in core.YEARS], ignore_index=True)).drop_duplicates()
    counts = availability(panel, history, masks)
    print("Peer readiness counted", flush=True)
    label = labelled(panel.loc[pit], daily, calendar)
    has_label = np.zeros(len(panel), bool)
    has_label[np.flatnonzero(pit)] = label
    reasons = first_blocker(panel, counts, masks, has_label)
    ready = reasons.eq("abc_label_ready")
    if not all((ready[a] <= ready[b]).all() for a, b in [("verified", "mixed"), ("krx", "mixed"), ("mixed", "upper")]):
        raise ValueError("A larger PBR scenario lost an A/B/C issuer-month")

    monthly, summary = summarise(panel, reasons)
    checks = checks_table(panel, masks, krx_checks)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=False)
    monthly.to_csv(tables / "monthly_sample.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(tables / "scenario_summary.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(tables / "input_checks.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "data_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "code_sha256": digest(Path(__file__)), "pbr_gap_recovery_sha256": digest(pbr_path),
        "krx_files_sha256": {p.name: digest(p) for p in sorted(krx_dir.glob("krx_bps_pbr_*.parquet"))},
        "rules": {k: RULES[k] for k in ("window_quarters", "min_common_yoy", "revenue_weight", "min_peers",
                                        "minimum_monthly_issuers", "bootstrap_minimum_months")},
        "krx_close_tolerance_krw": 0.5,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Repository with the STEP 26 and STEP 77 data")
    parser.add_argument("--krx-dir", type=Path, required=True, help="Folder with the PR #97 yearly KRX files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "tables").exists():
        parser.error("Choose an output folder without existing tables")
    run(args.root.resolve(), args.krx_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
