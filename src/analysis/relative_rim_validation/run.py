"""STEP 37: relative undervaluation (4 peer rules) and independent validation of the PR #111 RIM.

python -m src.analysis.relative_rim_validation.run --labels <STEP 34 development_return_labels.parquet>
Inputs (read only): STEP 30 final panel and STEP 32 metric panel (PR #103), STEP 31 RIM files (PR #111),
STEP 26 financial history (main). Outputs: data/processed/37_..., outputs/37_.../{tables,figures}.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import inputs, peers, rim_check, report

STAGE = "37_relative_valuation_rim_validation"
CONFIG = Path("config/26_valuation_research_preprocessing.json")
RIM_SIGNALS = {"rim_nogrowth": "undervaluation_nogrowth", "rim_persist": "undervaluation_persist",
               "rim_growth": "undervaluation_growth"}
REL_SIGNALS = {f"rel_{m}": f"relval_{m}_undervaluation" for m in peers.MODELS}


def _month(args):
    cross, settings = args
    history = _HISTORY
    cross = cross.reset_index(drop=True)
    out, pl = peers.value_month(cross, history, settings)
    two = ["roe", "revenue_yoy"]
    # Sensitivity: STEP 26 z-score M2, ROE + revenue-growth-only M2, market-wide M1 (no M3 needed).
    z26, _ = peers.value_month(cross, None, settings, z=peers.zscore_features(cross), keep_peers=False)
    two_f, _ = peers.value_month(cross, None, settings, z=peers.percentile_features(cross, two), keep_peers=False)
    mkt, _ = peers.value_month(cross, None, settings, keep_peers=False, pool=["market"])
    sens = pd.DataFrame({"dt": out.dt, "market": out.market, "code": out.code,
                         "financial_step26_zscore": z26.relval_financial_undervaluation,
                         "financial_roe_growth_only": two_f.relval_financial_undervaluation,
                         "industry_market_wide": mkt.relval_industry_undervaluation})
    return out, pl, sens


_HISTORY = None


def _init(history):
    global _HISTORY
    _HISTORY = history


def run_relative(sample, history, settings, workers=1, log=print):
    """Months are independent cross-sections, so they run in parallel worker processes when workers > 1."""
    tasks = [(cross, settings) for _, cross in sample.groupby("dt", sort=True)]
    t = time.time()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(history,)) as pool:
            results = list(pool.map(_month, tasks, chunksize=4))
    else:
        _init(history)
        results = [_month(task) for task in tasks]
    log(f"{len(tasks)} months in {time.time() - t:.0f}s with {workers} worker(s)")
    rows, peer_rows, sens = zip(*results)
    return (pd.concat(rows, ignore_index=True), pd.concat(peer_rows, ignore_index=True),
            pd.concat(sens, ignore_index=True))


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--metric-panel", type=Path, default=None, help="STEP 32 metric panel (default: repo path)")
    ap.add_argument("--labels", type=Path, required=True, help="STEP 34 development_return_labels.parquet")
    ap.add_argument("--data-out", type=Path, default=Path("data/processed") / STAGE)
    ap.add_argument("--report-out", type=Path, default=Path("outputs") / STAGE)
    ap.add_argument("--pre2014", type=Path, default=None,
                    help="PR #63 dart_quarterly_accounts_2009_2013.parquet (default: repo path if present)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for the monthly peer valuation")
    ap.add_argument("--reuse-relative", action="store_true",
                    help="reuse the saved relative valuation and peer list; keeps the existing sensitivity.csv")
    a = ap.parse_args(argv)
    settings = json.loads((a.root / CONFIG).read_text(encoding="utf8"))
    sample = inputs.build_sample(a.root, a.metric_panel)
    if a.reuse_relative:
        saved = pd.read_parquet(a.data_out / "relative_undervaluation_monthly.parquet")
        rel = peers.add_value_price_ratio(saved[inputs.KEYS + [c for c in saved if c.startswith("relval_")
                                                                and not c.endswith("_log_value_price")]])
        rel = rel.merge(saved[inputs.KEYS + ["target_pbr", "operating_yoy_observations"]], on=inputs.KEYS)
        peer_list, sens = pd.read_parquet(a.data_out / "peer_selection.parquet"), None
    else:
        panel = inputs.load_panel(a.root)
        pre_path = a.pre2014 or a.root / inputs.PRE2014
        pre = pd.read_parquet(pre_path) if pre_path.exists() else None
        history = inputs.augment_history(inputs.load_history(a.root), panel, pre)
        rel, peer_list, sens = run_relative(sample, history, settings, a.workers)
    rel = sample.merge(rel, on=inputs.KEYS, how="left", validate="one_to_one")

    orig = pd.read_parquet(a.root / inputs.RIM_ORIGINAL)
    cur = pd.read_parquet(a.root / inputs.RIM_CURRENT)
    labels = pd.read_parquet(a.labels, columns=["dt", "market", "code", "horizon", "label_status", "split",
                                                "market_adjusted_return"])

    a.data_out.mkdir(parents=True, exist_ok=True)
    tables, figures = a.report_out / "tables", a.report_out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    keep = inputs.KEYS + ["corp_code", "industry_raw", "taxonomy_version", "size_band", "close", "bps_krw",
                          "bps_krw_step31", "bps_corrected_to_krx",
                          "target_pbr", "roe", "revenue_yoy", "debt_to_equity", "operating_yoy_observations"]
    keep += [c for c in rel.columns if c.startswith("relval_")]
    rel[keep].to_parquet(a.data_out / "relative_undervaluation_monthly.parquet", index=False)
    peer_list.to_parquet(a.data_out / "peer_selection.parquet", index=False)

    pit_unproven = cur.roe.notna().to_numpy() & sample.set_index(inputs.KEYS).roe.reindex(
        pd.MultiIndex.from_frame(cur[inputs.KEYS])).isna().to_numpy()
    rim_sup = rim_check.supplement(cur, pd.Series(pit_unproven), sample.set_index(inputs.KEYS).bps_krw.reindex(
        pd.MultiIndex.from_frame(cur[inputs.KEYS])).to_numpy())
    rim_sup.to_parquet(a.data_out / "rim_supplement_monthly.parquet", index=False)
    written = report.write_all(rel, peer_list, sens, orig, cur, sample, labels, tables, figures, rim_sup)
    sources = [a.root / inputs.RIM_ORIGINAL, a.root / inputs.RIM_CURRENT, a.metric_panel or a.root / inputs.METRIC_PANEL,
               a.labels, a.root / CONFIG, *([a.pre2014 or a.root / inputs.PRE2014]
                                            if (a.pre2014 or a.root / inputs.PRE2014).exists() else []), *sorted(a.root.glob(inputs.PANEL_GLOB)), *sorted(a.root.glob(inputs.HISTORY_GLOB))]
    manifest = dict(stage=STAGE, git_head=git_head(), python=platform.python_version(), pandas=pd.__version__,
                    settings={k: settings[k] for k in ("min_peers", "top_peers", "min_common_yoy", "financial_rank_weight",
                                                       "window_quarters")},
                    inputs_sha256={str(p): inputs.sha256(p) for p in sources},
                    outputs=dict(rows=len(rel), peer_rows=len(peer_list), rim_supplement_rows=len(rim_sup), tables=written))
    (a.report_out / "run_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(manifest["outputs"], ensure_ascii=False))


if __name__ == "__main__":
    main()
