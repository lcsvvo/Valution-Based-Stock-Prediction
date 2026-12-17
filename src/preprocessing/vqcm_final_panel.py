"""Build the December 14 VQCM release from the published STEP 39 inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis import vqcm_peer_replay as replay, vqcm_peers as peer_job, vqcm_rank_ic as rank_ic
from src.analysis.relative_rim_validation import peers

from .financial_timing import within
from .rim import payout
from .rim.bps import fix_unit
from .rim.delisted_rim import RIM_SRC
from .rim.rim import compute_rim
from .vqcm_final_financials import CUTOFF, REVIEWS, FinancialReplay, apply_monthly, matches, update_history
from .vqcm_panel import KEY, RIM_METHODS, STAGE, Inputs, sha256


DATA = Path("data/processed") / STAGE
REPORT = Path("outputs") / STAGE
BASE = DATA / "20261214_delisted_rim"
PRIOR = DATA / "20261213_s38_s36_recomputed/vqcm_panel.parquet"
HISTORY = DATA / "w4_replay_inputs/history.parquet"
GATE = REPORT / "20261213_w4_parity/run_manifest.json"
REFERENCE = REPORT / "20261213_rank_ic_s38_s36_recomputed/rank_ic_summary.csv"
FACTS = Path("data/processed/filing_and_valuation/10_filing_financials/filing_facts_development_unit_corrected_v3.parquet")
S31 = Path("data/processed/31_rim_inputs/ep_recovery/rim_valuation_monthly.parquet")
BPS = S31.parent.parent / "bps_monthly.parquet"
RELEASE = "20261214_final"
CORRECTED_RIM = "S31_rules.step10_v3"
HISTORIC = [("dt", "<", CUTOFF)]


def refresh_rim(panel, financial, keep, record):
    key = pd.MultiIndex.from_frame(panel[KEY])
    fixed = []
    old = pd.read_parquet(S31, filters=HISTORIC)
    delisted = pd.read_parquet(BASE / "delisted_rim_evidence.parquet", filters=HISTORIC)
    delisted = delisted.rename(columns={"q_roe": "roe"})
    bps_ref = pd.read_parquet(BPS, columns=[*KEY, "bps_krx_published_krw", "unit_fix_power10"], filters=HISTORIC)
    old = old.merge(bps_ref, on=KEY, how="left", validate="one_to_one")
    for evidence, is_delisted in ((old, False), (delisted, True)):
        row_ids = key.get_indexer(pd.MultiIndex.from_frame(evidence[KEY]))
        if (row_ids < 0).any():
            raise ValueError("RIM evidence contains keys outside the release panel")
        evidence.index = row_ids
        evidence = evidence.loc[keep.loc[row_ids].to_numpy()].copy()
        index = evidence.index
        evidence["corp_code"] = panel.loc[index, "q_roe_corp_code"]
        evidence["roe_scope"] = panel.loc[index, "q_roe_scope"]
        evidence["roe_before"] = evidence.roe
        evidence["bps_before"] = evidence.bps_krw
        evidence["roe_on"] = panel.loc[index, "v_rim_nogrowth_roe_available_on"]
        evidence["roe_period"] = panel.loc[index, "v_rim_nogrowth_period_end"]
        evidence["roe_receipt"] = panel.loc[index, "v_rim_nogrowth_roe_receipt"].fillna(panel.loc[index, "q_roe_receipt"])
        same_roe = (panel.loc[index, "q_roe_period_end"].eq(evidence.roe_period)
                    & panel.loc[index, "q_roe_available_on"].eq(evidence.roe_on))
        roe_anchors = evidence[["corp_code"]].assign(
            row=index, scope=evidence.roe_scope, rcept_no=evidence.roe_receipt,
            period=evidence.roe_period, asof=evidence.roe_on)
        roe_anchors = roe_anchors.loc[same_roe & evidence.roe_on.le(evidence.dt)]
        for version in ("latest", "first"):
            before, after = financial.evaluate(roe_anchors, ["roe"], version)
            accepted = matches(evidence.loc[before.index, "roe"], before.roe) & after.roe.notna()
            evidence.loc[before.index[accepted], "roe"] = after.loc[accepted, "roe"]
        evidence["bps_on"] = panel.loc[index, "v_rim_nogrowth_bps_available_on"]
        evidence["bps_period"] = panel.loc[index, "v_rim_nogrowth_bps_period_end"]
        if not is_delisted:
            # Filing-listed BPS uses the observed listed shares. Prove the
            # old value against that denominator before applying the correction.
            book = evidence[["corp_code"]].assign(row=index, scope=evidence.roe_scope,
                    rcept_no=panel.loc[index, "q_roe_receipt"], period=evidence.bps_period, asof=evidence.bps_on)
            book = book.loc[evidence.bps_source.isin(["filing_listed", "filing_unvalidated"])
                           & evidence.bps_on.le(evidence.dt) & panel.loc[index, "q_roe_period_end"].eq(evidence.bps_period)]
            before, after = financial.evaluate(book, ["equity"])
            active = before.index
            shares = panel.loc[active, "ctl_mcap"] / panel.loc[active, "close"].where(lambda x: x.gt(0))
            exchange = evidence.loc[active, "bps_krx_published_krw"]
            bps_before = fix_unit(before.equity / shares, exchange)[0]
            bps_after = fix_unit(after.equity / shares, exchange)[0]
            accepted = matches(evidence.loc[active, "bps_krw"], bps_before) & bps_after.notna()
            evidence.loc[active[accepted], "bps_krw"] = bps_after.loc[accepted]
            pit = panel.loc[active, "bps_pit_s31"]
            changed = accepted & matches(pit, bps_before) & ~matches(pit, bps_after)
            record(panel, active[changed], "bps_pit_s31", bps_after.loc[changed], "STEP10.v3.equity")
            pbr = panel.loc[active, "v_pbr_pit"]
            close = panel.loc[active, "close"]
            changed &= matches(pbr, close / bps_before)
            record(panel, active[changed], "v_pbr_pit", close.loc[changed] / bps_after.loc[changed], "STEP10.v3.equity")
        else:
            exchange = evidence.bps_source.eq("krx_published")
            evidence["bps_on"] = evidence.equity_available_on.where(~exchange, evidence.dt)
            evidence["bps_period"] = evidence.equity_period_end.where(~exchange)
        changed = (~matches(evidence.roe_before, evidence.roe) & evidence.roe.notna()
                   | (~matches(evidence.bps_before, evidence.bps_krw) & evidence.bps_krw.notna()))
        exchange = evidence.bps_source.eq("krx_published")
        timed = (within(evidence.dt, evidence.roe_period, 6) & evidence.roe_on.le(evidence.dt)
                 & (exchange | (evidence.bps_on.le(evidence.dt) & within(evidence.dt, evidence.bps_period, 6))))
        target = evidence.loc[changed & timed].copy()
        if target.empty:
            continue
        growth = None
        if not is_delisted:
            growth = payout.sustainable_growth(target.roe, target.retention_treated, cap=.05)
        value = compute_rim(target, "roe", g=growth)
        target["available_on"] = target[["roe_on", "bps_on"]].max(axis=1)
        target["source"] = RIM_SRC if is_delisted else CORRECTED_RIM
        for method in RIM_METHODS[:2] if is_delisted else RIM_METHODS:
            name = f"v_rim_{method}"
            field = f"undervaluation_{method}"
            source_ok = panel.loc[target.index, f"{name}_src"].eq(RIM_SRC if is_delisted else f"S31.ep_recovery.{field}")
            active = target.index[source_ok.fillna(False) & panel.loc[target.index, name].notna()]
            record(panel, active, name, value.loc[active, field], target.source.iat[0])
            panel.loc[active, f"{name}_available_on"] = target.loc[active, "available_on"]
            target[name] = value[field].where(target.index.isin(active))
        target["growth_g"] = growth
        fixed.append(target.reindex(columns=[*KEY, "corp_code", "source", "close", "ke", "rf", "erp", "beta_kospi_scale",
                     "roe", "roe_before", "roe_period", "roe_on", "roe_receipt", "roe_scope", "bps_krw", "bps_before",
                     "bps_source", "bps_on", "bps_period", "available_on", "growth_g", *[f"v_rim_{m}" for m in RIM_METHODS]]))
    return pd.concat(fixed, ignore_index=True) if fixed else pd.DataFrame(columns=KEY)


def peer_month(cross):
    settings = replay._SETTINGS
    result, _ = peers.value_month(cross, replay._HISTORY, settings, window_quarters=16, scoped_history=True,
                                  history_diagnostics=True, keep_peers=False, collect_peers=False,
                                  version_policy=settings["version_policy"])
    if result.operating_history_end.gt(result.dt).any():
        raise ValueError("Operating history used a future period")
    return result[[*KEY, *replay.SIGNALS, "operating_history_end"]]


def recalculate_peers(panel, history, settings, workers):
    key = pd.MultiIndex.from_frame(panel[KEY])
    with ProcessPoolExecutor(workers, initializer=replay.initialize, initargs=(history, settings)) as pool:
        for basis in ("krx", "pit"):
            cross = peer_job.build_cross(panel.loc[panel.dt.lt(CUTOFF)], basis)
            chunks = [part.reset_index(drop=True) for _, part in cross.groupby("dt", sort=True)]
            output = []
            for i, frame in enumerate(pool.map(peer_month, chunks), 1):
                output.append(frame)
                if i % 30 == 0:
                    print(f"{basis}: {i}/{len(chunks)} months", flush=True)
            result = pd.concat(output, ignore_index=True)
            result.index = key.get_indexer(pd.MultiIndex.from_frame(result[KEY]))
            for method, suffix in peer_job.FIELD.items():
                name = f"v_peer_{suffix}_{basis}"
                values = result[f"relval_{method}_undervaluation"]
                panel.loc[result.index, name] = values
                panel.loc[result.index, f"{name}_src"] = pd.Series(
                    f"S39.M{list(peer_job.FIELD).index(method)+1}.{basis}", index=result.index, dtype="string"
                ).where(values.notna())
                panel.loc[result.index, f"{name}_available_on"] = result.dt.where(values.notna())
                period = result.operating_history_end if method in ("synchrony", "combined") else pd.Series(pd.NaT, index=result.index)
                panel.loc[result.index, f"{name}_period_end"] = period.where(values.notna())
            panel.loc[result.index, f"peer_history_end_{basis}"] = result.operating_history_end


def report_comparison(panel, tables):
    columns = rank_ic.required_columns((60,))
    current = panel.loc[panel.dt.lt(CUTOFF), columns + ["is_spac"]].sort_values(KEY, ignore_index=True)
    prior = pd.read_parquet(PRIOR, columns=columns, filters=HISTORIC).sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(prior[KEY], current[KEY])
    signals = list(rank_ic.SIGNALS.values())
    common = np.isfinite(prior[signals]) & np.isfinite(current[signals])
    paired_prior = current.assign(**prior[signals].where(common))
    baseline = pd.read_csv(REFERENCE).query("horizon == 60 and outcome == 'actual'").assign(
        version="pr128", comparison="original_sample")
    reviews = [baseline]
    for data, version, sample in ((current, "final", "original_sample"),
                                  (current.loc[~current.is_spac], "final", "non_spac"),
                                  (paired_prior, "pr128", "paired"),
                                  (current.assign(**current[signals].where(common)), "final", "paired")):
        monthly = rank_ic.monthly_metrics(data, horizons=(60,), outcomes=("actual",), rank_only=True)
        reviews.append(rank_ic.summarize(monthly).assign(version=version, comparison=sample))
    comparisons = pd.concat(reviews, ignore_index=True)
    comparisons[[*rank_ic.GROUPS, "comparison", "version", "months", "firm_months", "mean_rank_ic"]].to_csv(
        tables / "m1_m4_rank_ic_60.csv", index=False)
    coverage = []
    for split, (start, stop) in rank_ic.SPLITS.items():
        in_split = current.dt.ge(start) & current.dt.lt(stop)
        for scope, cohort in (("all", in_split), ("non_spac", in_split & ~current.is_spac)):
            for version, frame in (("pr128", prior), ("final", current)):
                available = np.isfinite(frame.loc[cohort, signals]).sum()
                coverage.extend(dict(split=split, scope=scope, version=version, variable=name,
                                     rows=int(cohort.sum()), available=int(n), missing_rate=1 - n / cohort.sum())
                                for name, n in available.items())
    pd.DataFrame(coverage).to_csv(tables / "m1_m4_coverage.csv", index=False)


def write_configs(target, output_hash, rows, base_commit):
    folder = Path("config")
    config41 = folder / "41_vqcm_feature_selection.json"
    config42 = folder / "42_vqcm_baseline.json"
    step41 = json.loads(config41.read_text(encoding="utf-8"))
    step42 = json.loads(config42.read_text(encoding="utf-8"))
    output = (target / "vqcm_panel.parquet").as_posix()
    step41["inputs"].update(panel=output, panel_sha256=output_hash, panel_rows=rows, panel_version=target.name)
    step41.update(source_commit=base_commit, exclude_spac=True)
    step41["features"]["m1"]["source"] = f"STEP 39 / {target.name}"
    step42["panel"].update(path=output, sha256=output_hash)
    step42["source_commit"] = base_commit
    step42["step41_config"] = (folder / f"{config41.stem}_{target.name}.json").as_posix()
    step42["rim"]["version"] = f"STEP 31 및 STEP 39 {target.name}의 공시 시점별 RIM 증빙"
    step42["rim"]["release_evidence"] = {}
    for name, path in (("delisted", BASE / "delisted_rim_evidence.parquet"),
                       ("corrected", target / "rim_correction_evidence.parquet")):
        step42["rim"]["release_evidence"][name] = {"path": path.as_posix(), "sha256": sha256(path)}
    for source, config in ((config41, step41), (config42, step42)):
        config["stage_id"] += f"_{target.name}"
        destination = folder / f"{source.stem}_{target.name}.json"
        destination.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--run-id", default=RELEASE)
    args = parser.parse_args()
    target, report = DATA / args.run_id, REPORT / args.run_id
    if target.exists() or report.exists():
        raise FileExistsError(f"Release already exists: {args.run_id}")
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    expected = next(row["sha256"] for row in gate["inputs"] if row["path"].endswith("/history.parquet"))
    if not gate["gate_passed"] or sha256(HISTORY) != expected:
        raise ValueError("Expected the original parity-verified history as the correction base")
    panel = pd.read_parquet(BASE / "vqcm_panel.parquet")
    if len(panel) != 346_698 or panel.duplicated(KEY).any():
        raise ValueError("Unexpected STEP 39 input universe")
    financial = FinancialReplay(FACTS)
    keep = panel.dt.lt(CUTOFF) & (panel.corp_code.isin(financial.issuers) | panel.peer_corp_code.isin(financial.issuers))
    history = pd.read_parquet(HISTORY)
    changes = []

    def record(frame, idx, field, values, source):
        if not len(idx):
            return
        changes.append(frame.loc[idx, KEY].assign(field=field, before=frame.loc[idx, field], after=values, source=source))
        frame.loc[idx, field] = values
        if f"{field}_src" in frame and field != "bps_pit_s31":
            frame.loc[idx, f"{field}_src"] = source

    apply_monthly(panel, financial, keep, history, record)
    rim = refresh_rim(panel, financial, keep, record)
    updated = update_history(history, financial)
    print(f"Reviewed facts: {financial.count}; history: {updated}; RIM evidence: {len(rim)}", flush=True)
    with TemporaryDirectory() as temporary:
        projected = Path(temporary) / "history.parquet"
        fields = [*replay.VERSION_COLUMNS, "rcept_no", "recovery_only", "invalid_from", "is_comparative",
                  "phase2_gap_fill", *replay.PROVENANCE_COLUMNS]
        history.loc[history.available_on.lt(CUTOFF), list(dict.fromkeys(fields))].to_parquet(projected, index=False)
        del history
        recalculate_peers(panel, projected, gate["settings"], args.workers)
    table_path = report / "tables"
    table_path.mkdir(parents=True)
    target.mkdir(parents=True)
    output = target / "vqcm_panel.parquet"
    panel.to_parquet(output, index=False, compression="zstd", row_group_size=25_000)
    rim.to_parquet(target / "rim_correction_evidence.parquet", index=False, compression="zstd")
    if changes:
        pd.concat(changes, ignore_index=True).to_csv(table_path / "financial_changes.csv", index=False)
    written = pq.ParquetFile(output)
    if written.metadata.num_rows != len(panel) or written.schema_arrow.names != panel.columns.tolist():
        raise ValueError("Final Parquet metadata differs from the integrated panel")
    pd.testing.assert_frame_equal(pd.read_parquet(output, columns=KEY), panel[KEY])
    inputs = Inputs(Path.cwd())
    report_comparison(panel, table_path)
    sources = [BASE / "vqcm_panel.parquet", BASE / "delisted_rim_evidence.parquet", PRIOR, FACTS, S31, BPS, HISTORY,
               GATE, REFERENCE, *REVIEWS]
    manifest = dict(base_commit=inputs.head, panel_rows=len(panel), panel_columns=len(panel.columns),
                    settings=gate["settings"], last_analysis_date="2023-12-31", corrected_source_facts=financial.count,
                    corrected_history=updated, corrected_rim_rows=len(rim),
                    inputs={p.as_posix(): sha256(p) for p in sources},
                    outputs={p.as_posix(): sha256(p) for p in [*target.iterdir(), *table_path.iterdir()]})
    (report / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_configs(target, manifest["outputs"][output.as_posix()], len(panel), inputs.head)
    print(f"{output} | {len(panel):,} x {len(panel.columns)} | {manifest['outputs'][output.as_posix()]}", flush=True)


if __name__ == "__main__":
    main()
