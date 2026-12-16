"""Calculate STEP 39 PIT and KRX relative valuation after STEP 38 parity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.analysis import vqcm_peer_replay as replay
from src.analysis.relative_rim_validation import peers
from src.preprocessing.financial_timing import within
from src.preprocessing.vqcm_panel import Inputs, KEY, STAGE, listed_exits, sha256

INDUSTRY = "data/processed/38_earnings_synchrony_recovery/industry_link_evidence.parquet"
FIELD = dict(industry="ind", financial="fin", synchrony="sync", combined="comb")


def value_month(cross):
    settings = replay._SETTINGS
    return peers.value_month(
        cross, replay._HISTORY, settings, window_quarters=16, scoped_history=True,
        history_diagnostics=True, keep_peers=False, vector_peer_details=True,
        version_policy=settings["version_policy"],
    )


def industry_panel(panel, source):
    fields = ["industry_raw", "taxonomy_version", "industry_available_on", "industry_date"]
    linked = panel[KEY].merge(source[KEY + fields], on=KEY, how="left", validate="one_to_one")
    eligible = linked.industry_available_on.le(panel.dt)
    use = panel.industry_raw.isna() & eligible
    for name in fields:
        panel[name] = panel[name].where(~use, linked[name])
    origin = pd.Series("S36.month_panel", index=panel.index, dtype="string")
    panel["industry_src"] = origin.where(~use, "S38.industry_link_evidence").where(panel.industry_raw.notna())
    return int(use.sum())


def build_cross(panel, basis, s38_keys=None):
    cross = panel[[*KEY, "corp_code", "close", "industry_raw", "taxonomy_version"]].copy()
    if "peer_corp_code" in panel:
        cross["corp_code"] = panel.peer_corp_code.where(panel.peer_issuer_available_on.le(panel.dt))
    else:
        cross["corp_code"] = panel.corp_code.where(panel.issuer_available_on.le(panel.dt))
    eligible = panel.signal_tradable.eq(True)
    if s38_keys is not None:
        eligible |= pd.MultiIndex.from_frame(panel[KEY]).isin(s38_keys)
    cross["industry_timing_ok"] = eligible & panel.industry_available_on.le(panel.dt)
    scope = pd.Series(pd.NA, index=panel.index, dtype="string")
    for feature, column in zip(peers.FEATURES, ("q_roe", "q_rev_yoy", "q_debt_eq"), strict=True):
        safe = panel[f"{column}_available_on"].le(panel.dt) & within(panel.dt, panel[f"{column}_period_end"], 6)
        cross[feature] = panel[column].where(safe)
        scope = scope.fillna(panel[f"{column}_scope"].where(cross[feature].notna()))
    cross["scope"] = scope
    if basis == "pit":
        known_bps = panel.bps_pit_s31_src.isin(["krx_published", "dart_verified", "dart_supplement",
                                               "filing_net_treasury", "filing_listed", "filing_unvalidated"])
        cross["bps_krw"] = panel.bps_pit_s31.where(known_bps & panel.bps_pit_s31_available_on.le(panel.dt))
    else:
        cross["bps_krw"] = panel.krx_bps
        cross["pbr_for_peers"] = panel.v_pbr_krx
    return cross


def compare(monthly, published, basis):
    pairs = monthly.merge(published, on=KEY, how="left", validate="one_to_one", suffixes=("", "_s38"))
    rows = []
    for model in peers.MODELS:
        name = f"relval_{model}_undervaluation"
        new, old = pairs[name], pairs[f"{name}_s38"]
        comparison = pairs["published"].eq(True)
        joint = comparison & new.notna() & old.notna()
        rows.append(dict(dt=pairs.dt.iat[0], basis=basis, method=model, common=int(joint.sum()),
                         spearman=new[joint].corr(old[joint], method="spearman") if joint.sum() > 1 else np.nan,
                         changed=int((joint & new.ne(old)).sum()),
                         gained=int((comparison & new.notna() & old.isna()).sum()),
                         lost=int((comparison & new.isna() & old.notna()).sum()),
                         additional_universe_computed=int((~comparison & new.notna()).sum())))
    return rows


def diagnostics(monthly, cross, basis):
    rows = []
    for model in peers.MODELS:
        for market, part in monthly.groupby("market", sort=False):
            reason = part[f"relval_{model}_reason"]
            counts = part[f"relval_{model}_candidate_count"]
            rows.append(dict(dt=part.dt.iat[0], basis=basis, method=model, market=market,
                             check="pool", rows=len(part), valid_companies=int(
                                 (cross.market.eq(market) & cross.industry_timing_ok
                                  & cross.bps_krw.gt(0) & cross.close.gt(0)
                                  & monthly.target_pbr.gt(0)).sum()),
                             mean_candidate_count=counts.mean(), max_candidate_count=counts.max()))
            rows.extend(dict(dt=part.dt.iat[0], basis=basis, method=model, market=market,
                             check="outcome", reason=k, rows=v) for k, v in reason.value_counts().items())
    return rows


def write_results(panel, history, settings, published, report, workers, *, preserve_s38_eligibility=False):
    comparison, audit = [], []
    path = report / "peer_detail.parquet"
    writer = None
    try:
        s38_keys = pd.MultiIndex.from_frame(published[KEY]) if preserve_s38_eligibility else None
        for basis in ("pit", "krx"):
            cross = build_cross(panel, basis, s38_keys)
            dates = [chunk.reset_index(drop=True) for _, chunk in cross.groupby("dt", sort=True)]
            old = {dt: rows for dt, rows in published.groupby("dt")}
            outputs = []
            with ProcessPoolExecutor(workers, initializer=replay.initialize, initargs=(history, settings)) as pool:
                for i, ((monthly, detail), chunk) in enumerate(zip(pool.map(value_month, dates), dates, strict=True), 1):
                    if monthly.operating_history_end.gt(monthly.dt).any():
                        raise ValueError("M3 used history after the signal date")
                    for method in ("synchrony", "combined"):
                        active = monthly[f"relval_{method}_undervaluation"].notna()
                        if not monthly.loc[active, "operating_yoy_observations"].eq(12).all():
                            raise ValueError("A synchrony signal used fewer than 12 common YoY quarters")
                    comparison.extend(compare(monthly, old[chunk.dt.iat[0]], basis))
                    audit.extend(diagnostics(monthly, chunk, basis))
                    outputs.append(monthly)
                    if not detail.empty:
                        detail = detail.rename(columns={"model": "method", "financial_distance": "distance",
                                                        "operating_correlation": "correlation"}).assign(basis=basis)
                        table = pa.Table.from_pandas(detail, preserve_index=False)
                        if writer is None:
                            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                        writer.write_table(table)
                    if i % 24 == 0:
                        print(f"{basis}: {i}/{len(dates)} months", flush=True)
            values = pd.concat(outputs, ignore_index=True).set_index(KEY).reindex(panel.set_index(KEY).index)
            for method, name in FIELD.items():
                variable = f"v_peer_{name}_{basis}"
                field = f"relval_{method}_undervaluation"
                panel[variable] = values[field].to_numpy()
                present = panel[variable].notna()
                panel[f"{variable}_src"] = pd.Series(f"S39.M{list(FIELD).index(method)+1}.{basis}",
                                                      index=panel.index, dtype="string").where(present)
                panel[f"{variable}_available_on"] = panel.dt.where(present)
                period = values.operating_history_end.to_numpy() if method in ("synchrony", "combined") else pd.NaT
                panel[f"{variable}_period_end"] = pd.Series(period, index=panel.index).where(present)
            panel[f"peer_history_end_{basis}"] = values.operating_history_end.to_numpy()
    finally:
        if writer is not None:
            writer.close()
    pd.DataFrame(comparison).to_csv(report / "s38_comparison.csv", index=False)
    pd.DataFrame(audit).to_csv(report / "peer_diagnostics.csv", index=False)
    return panel


def peer_quality(panel, delisted, report):
    rows = []
    year = panel.dt.dt.year
    cohorts = [(y, label, year.eq(y) & delisted.eq(label))
               for y in sorted(year.unique()) for label in (False, True)]
    cohorts.extend(("all", label, delisted.eq(label)) for label in (False, True))
    for name in FIELD.values():
        krx = panel[f"v_peer_{name}_krx"]
        pit = panel[f"v_peer_{name}_pit"]
        for yr, label, sample in cohorts:
            rows.append(dict(check="coverage", model=name, year=yr, delisted=label, rows=int(sample.sum()),
                             krx=int(krx[sample].count()), pit=int(pit[sample].count()),
                             common=int((krx.notna() & pit.notna() & sample).sum())))
        for basis, values in (("krx", krx.dropna()), ("pit", pit.dropna())):
            rows.append(dict(check="outliers", model=name, basis=basis, rows=len(values),
                             below_minus_one=int(values.lt(-1).sum()), above_point_nine=int(values.gt(.9).sum()),
                             minimum=values.min(), p01=values.quantile(.01), p99=values.quantile(.99)))
    pd.DataFrame(rows).to_csv(report / "peer_quality.csv", index=False)


def changed_rows(panel, published):
    columns = [f"v_peer_{method}_{basis}" for method in FIELD.values() for basis in ("pit", "krx")]
    joined = published.merge(panel[KEY + columns], on=KEY, how="inner", validate="one_to_one")
    changes = []
    for method, name in FIELD.items():
        old = joined[f"relval_{method}_undervaluation"]
        for basis in ("pit", "krx"):
            new = joined[f"v_peer_{name}_{basis}"]
            changed = ~(old.eq(new) | (old.isna() & new.isna()))
            status = np.select([old.isna(), new.isna()], ["gained", "lost"], default="changed")
            changes.append(joined.loc[changed, KEY].assign(
                method=method, basis=basis, status=status[changed], s38_value=old[changed], w4_value=new[changed]))
    return pd.concat(changes, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", default="20261213_partial_month")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--restore-s38-financials", action="store_true",
                        help="Fill missing financial inputs with verified STEP 38 evidence")
    parser.add_argument("--link-dated-peer-inputs", action="store_true",
                        help="Attach STEP 38 issuer and additional STEP 36 financial evidence")
    parser.add_argument("--preserve-s38-eligibility", action="store_true",
                        help="Retain the prior fixed sample's peer eligibility on dated industry rows")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = Inputs(Path.cwd())
    gate_path = inputs.find(args.gate.as_posix())
    if gate_path is None:
        raise FileNotFoundError(args.gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate["gate_passed"] is not True:
        raise ValueError("The two STEP 38 peer calculation paths must agree on all 301,764 rows")
    history = inputs.find((args.frozen / "history.parquet").as_posix())
    inputs.find((args.frozen / "run_manifest.json").as_posix())
    required_hash = next(row["sha256"] for row in gate["inputs"] if row["path"].endswith("/history.parquet"))
    if history is None or sha256(history) != required_hash:
        raise ValueError("History differs from the history verified by STEP 38 parity")
    settings = gate["settings"]
    source = inputs.find(f"data/processed/{STAGE}/{args.base_run}/vqcm_panel.parquet")
    inputs.find(f"outputs/{STAGE}/{args.base_run}/run_manifest.json")
    panel = pd.read_parquet(source)
    if len(panel) != 346_698 or panel.duplicated(KEY).any():
        raise ValueError("Expected the complete Stage 36 security-month universe")
    published = pd.read_parquet(inputs.find(replay.PUBLISHED.as_posix()), columns=KEY + replay.SIGNALS)
    published["published"] = True
    added_industries = industry_panel(panel, pd.read_parquet(inputs.find(INDUSTRY)))
    delisted = listed_exits(panel, inputs)
    report = Path("outputs") / STAGE / args.run_id
    report.mkdir(parents=True, exist_ok=False)
    manifest = dict(stage=STAGE, step="W4", git_commit=inputs.head, settings=settings,
                    industry_links_added=added_industries,
                    inputs=[entry for _, entry in inputs.records.values()], status="failed",
                    code_sha256={p.name: sha256(p) for p in
                                 (Path(__file__), Path(peers.__file__), Path(replay.__file__))})
    try:
        if args.restore_s38_financials:
            from src.analysis import vqcm_s38_financials as financials

            saved_proof = inputs.find(financials.SAVED.as_posix())
            sample = inputs.find((args.frozen / "fixed_sample.parquet").as_posix())
            proof = pd.read_parquet(saved_proof) if saved_proof else financials.verified_candidates(inputs, sample)
            fills, used = financials.apply(panel, proof, delisted)
            if not sum(fills.values()):
                raise ValueError("No STEP 38 financial values passed the restoration checks")
            used.to_parquet(report / "s38_financial_evidence.parquet", index=False, compression="zstd")
            manifest["restored_s38_financial_inputs"] = fills
            manifest["code_sha256"][Path(financials.__file__).name] = sha256(Path(financials.__file__))
            print(f"Verified STEP 38 financial fills: {fills}", flush=True)
            archived = published.set_index(KEY)[replay.SIGNALS]
            aligned = archived.reindex(pd.MultiIndex.from_frame(panel[KEY]))
            if len(archived) != int(archived.index.isin(aligned.index).sum()):
                raise ValueError("Some archived STEP 38 rows are outside the STEP 39 universe")
            for method, name in FIELD.items():
                panel[f"s38_peer_{name}_reference"] = aligned[f"relval_{method}_undervaluation"].to_numpy()
            manifest["s38_reference_rows"] = len(archived)
        if args.link_dated_peer_inputs:
            from src.analysis import vqcm_peer_input_links as peer_links
            from src.analysis import vqcm_s38_financials as dated_financials

            fixed_path = inputs.find((args.frozen / "fixed_sample.parquet").as_posix())
            fixed = pd.read_parquet(fixed_path, columns=[*KEY, "corp_code", *peers.FEATURES])
            issuers = peer_links.link_issuers(panel, inputs, fixed)
            saved = inputs.find(f"outputs/{STAGE}/20261213_s38_s36_dated/new_s38_financial_evidence.parquet")
            proof = pd.read_parquet(saved) if saved else dated_financials.verified_candidates(inputs, fixed_path)
            fills, used = dated_financials.apply(panel, proof, delisted, peer_issuer=True)
            finance = peer_links.link_step36_financials(panel, inputs, fixed, delisted)
            issuers.to_parquet(report / "new_issuer_links.parquet", index=False, compression="zstd")
            used.to_parquet(report / "new_s38_financial_evidence.parquet", index=False, compression="zstd")
            finance.to_parquet(report / "s36_financial_evidence.parquet", index=False, compression="zstd")
            manifest["new_issuer_links"] = len(issuers)
            manifest["new_s38_financial_links"] = fills
            manifest["s36_financial_links"] = finance.feature.value_counts().to_dict()
            manifest["code_sha256"][Path(peer_links.__file__).name] = sha256(Path(peer_links.__file__))
            manifest["code_sha256"][Path(dated_financials.__file__).name] = sha256(Path(dated_financials.__file__))
            print(f"New issuer links: {len(issuers)}; S38: {fills}; S36: {manifest['s36_financial_links']}",
                  flush=True)
        manifest["preserve_s38_eligibility"] = args.preserve_s38_eligibility
        panel = write_results(panel, history, settings, published, report, args.workers,
                              preserve_s38_eligibility=args.preserve_s38_eligibility)
        peer_quality(panel, delisted, report)
        changed_rows(panel, published).to_parquet(report / "s38_changed_rows.parquet", index=False, compression="zstd")
        target = Path("data/processed") / STAGE / args.run_id
        target.mkdir(parents=True, exist_ok=False)
        panel_path = target / "vqcm_panel.parquet"
        panel.to_parquet(panel_path, index=False, compression="zstd")
        pd.testing.assert_frame_equal(pd.read_parquet(panel_path), panel, check_exact=True)
        manifest.update(status="complete", outputs={p.as_posix(): sha256(p) for p in [*report.iterdir(), panel_path]})
    finally:
        manifest["inputs"] = [entry for _, entry in inputs.records.values()]
        (report / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
