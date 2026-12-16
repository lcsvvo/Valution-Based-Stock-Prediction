"""Build historical STEP 42 inputs from the STEP 41 and dated RIM artifacts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import vqcm_feature_selection as step41
from .relative_rim_validation.rim_check import recompute_ke
from src.preprocessing.financial_timing import within
from src.preprocessing.rim.rim import rim_no_growth


KEY, LISTING_KEY, Y = step41.KEY, step41.LISTING_KEY, step41.Y
ENTRY, END, SETTLED, LABEL_SPLIT, STATUS, ENTRY_STATUS = step41.LABEL_FIELDS
IDENTITY = ["market", "code", "isin", "listing_date"]
FOLD_GROUPS = ["S1", "S2", "S3"]
DELISTED_SOURCE = "S31_rules.delisted_rim"
CORRECTED_SOURCE = "S31_rules.step10_v3"


def history_filter(config):
    splits = list(config["splits"].values())
    return [("dt", ">=", pd.Timestamp(splits[0][0])), ("dt", "<", pd.Timestamp(splits[-1][1]))]


def finite_match(left, right, *, rtol=1e-9, atol=1e-9):
    return np.isfinite(left) & np.isfinite(right) & np.isclose(left, right, rtol=rtol, atol=atol)


def rim_gates(frame, settings):
    """Use only stored STEP 39 RIM values with independently matched dated evidence."""
    time = frame.dt
    column = settings["column"]
    v0 = rim_no_growth(frame.bps_krw, frame.rim_roe, frame.ke)
    fair = np.maximum(v0, 0)
    discount = (fair - frame.rim_close) / frame.rim_close.where(frame.rim_close.gt(0))
    filing = frame.bps_source.isin(settings["filing_bps_sources"])
    exchange = frame.bps_source.eq("krx_published")
    filing_time = (frame.financial_available_on.notna()
                   & frame.account_available_on.eq(frame[f"{column}_bps_available_on"])
                   & frame.account_available_on.le(time)
                   & frame.account_period.eq(frame[f"{column}_bps_period_end"])
                   & within(time, frame.account_period, 6))
    krx = (frame.krx_bps_available_on.le(time)
           & finite_match(frame.bps_krw, frame.krx_bps, rtol=1e-6, atol=1e-6))
    roe_on, roe_period = frame[f"{column}_roe_available_on"], frame[f"{column}_period_end"]
    baseline = (frame.roe_source.eq("step30_baseline") & finite_match(frame.rim_roe, frame.account_roe)
                & frame.financial_available_on.notna() & frame.account_available_on.eq(roe_on)
                & frame.account_period.eq(roe_period))
    receipt_date = pd.to_datetime(frame.rim_receipt.astype("string").str[:8], format="%Y%m%d", errors="coerce")
    recovered = (frame.roe_source.eq("step32_recovered") & frame.rim_issuer_verified.eq(True)
                 & frame.rim_available.eq(roe_on) & frame.rim_period.eq(roe_period)
                 & frame.rim_receipt.eq(frame[f"{column}_roe_receipt"]) & receipt_date.lt(roe_on))
    expected_available = pd.concat([roe_on, frame[f"{column}_bps_available_on"]], axis=1).max(axis=1)
    return {
        "s39_finite": np.isfinite(frame[column]),
        "same_dated_issuer": (frame.corp_code.notna() & frame.account_issuer.eq(frame.corp_code)
                              & frame.account_issuer_on.le(time)),
        "same_close": finite_match(frame.rim_close, frame.close, rtol=1e-7, atol=1e-5),
        "dated_roe": (roe_on.le(time) & within(time, roe_period, 6) & (baseline | recovered)
                      & frame.roe_pit_unproven.eq(False) & frame.roe_source.eq(frame[f"{column}_roe_src"])),
        "dated_bps": (frame.bps_krw.gt(0) & frame.bps_source.eq(frame.registered_bps_source)
                      & finite_match(frame.bps_krw, frame.registered_bps)
                      & ((filing & filing_time) | (exchange & krx))
                      & frame.bps_corrected_to_krx.eq(False)),
        "dated_ke": (frame.ke.gt(0) & frame.ke_method.eq("capm_kospi_scale_10y")
                     & frame.erp_method.eq("primary_implied_ey_lf_smooth12")
                     & frame.rf_observed_on.le(time) & finite_match(frame.rf, frame.rf_10y)
                     & finite_match(frame.rf, frame.rf_reference) & finite_match(frame.erp, frame.erp_reference)
                     & finite_match(frame.beta_for_ke, frame.beta_kospi_scale)
                     & finite_match(frame.ke, recompute_ke(frame))),
        "reproduced_rim": (np.isfinite(v0) & finite_match(fair, frame.fair_value_nogrowth)
                           & finite_match(discount, frame.undervaluation_nogrowth)
                           & finite_match(discount, frame[column])
                           & frame[f"{column}_available_on"].le(time)
                           & frame[f"{column}_available_on"].eq(expected_available)),
    }


def release_rim(work, root, settings, filters, field):
    """Validate published release evidence against the dated panel and STEP 31 CAPM."""
    frames, hashes = [], {}
    for name, artifact in settings["release_evidence"].items():
        path = root / artifact["path"]
        digest = step41.sha256(path)
        if digest != artifact["sha256"]:
            raise ValueError(f"RIM evidence hash differs for {name}")
        hashes[artifact["path"]] = digest
        raw = pd.read_parquet(path, filters=filters)
        if name == "delisted":
            raw = raw.rename(columns={"q_roe": "roe", "equity_available_on": "bps_on", "equity_period_end": "bps_period"})
            published = raw.bps_source.eq("krx_published")
            raw["bps_on"] = raw.bps_on.where(~published, raw.dt)
            raw["source"] = DELISTED_SOURCE
        fields = ["source", "close", "roe", "ke", "rf", "erp", "beta_kospi_scale", "bps_krw", "bps_source",
                  "bps_on", "bps_period", field]
        frames.append(raw.reindex(columns=[*KEY, *fields]).dropna(subset=[field]))
    evidence = pd.concat(frames, ignore_index=True).drop_duplicates(KEY, keep="last")
    evidence = evidence.rename(columns={name: f"proof_{name}" for name in fields})
    frame = work.merge(evidence, on=KEY, how="left", validate="one_to_one")
    roe_on, roe_end = frame[f"{field}_roe_available_on"], frame[f"{field}_period_end"]
    bps_on = frame[f"{field}_bps_available_on"]
    delisted = frame.proof_source.eq(DELISTED_SOURCE)
    corrected = frame.proof_source.eq(CORRECTED_SOURCE)
    exchange = frame.proof_bps_source.eq("krx_published")
    filing = frame.proof_bps_source.isin([*settings["filing_bps_sources"], "filing_unvalidated"])
    book_time = (filing & frame.proof_bps_on.eq(bps_on) & frame.proof_bps_on.le(frame.dt)
                 & frame.proof_bps_period.eq(frame[f"{field}_bps_period_end"])
                 & within(frame.dt, frame.proof_bps_period, 6))
    exchange_time = exchange & (
        (delisted & frame.proof_bps_on.eq(frame.dt) & finite_match(frame.proof_bps_krw, frame.krx_bps))
        | (corrected & bps_on.isna() & finite_match(frame.proof_bps_krw, frame.registered_bps))
    )
    ke = (frame.proof_rf + frame.proof_beta_kospi_scale * frame.proof_erp).clip(lower=frame.proof_rf, upper=.30)
    fair = np.maximum(rim_no_growth(frame.proof_bps_krw, frame.proof_roe, frame.proof_ke), 0)
    value = (fair - frame.proof_close) / frame.proof_close.where(frame.proof_close.gt(0))
    available = pd.concat([roe_on, bps_on], axis=1).max(axis=1)
    gates = (frame.proof_source.eq(frame[f"{field}_src"]) & (delisted | corrected)
             & frame.corp_code.notna() & roe_on.le(frame.dt) & within(frame.dt, roe_end, 6)
             & (book_time | exchange_time) & frame.proof_bps_krw.gt(0)
             & finite_match(frame.proof_close, frame.close)
             & finite_match(frame.proof_rf, frame.rf_reference) & finite_match(frame.proof_erp, frame.erp_reference)
             & finite_match(frame.proof_ke, ke) & finite_match(frame[f"proof_{field}"], value)
             & finite_match(frame[field], value) & frame[f"{field}_available_on"].eq(available))
    return gates.fillna(False), hashes


def rim_inputs(panel, root, config):
    settings = config["rim"]
    inputs = {name: root / relative for name, relative in settings["inputs"].items()}
    hashes = {path.relative_to(root).as_posix(): step41.sha256(path) for path in inputs.values()}
    if any(hashes[settings["inputs"][name]] != digest for name, digest in settings["sha256"].items()):
        raise ValueError("A STEP 31/37 RIM or registry source differs from the pinned artifact")
    provenance = json.loads(pq.ParquetFile(inputs["rim"]).metadata.metadata[b"rim_earnings_yield_recovery"])
    if provenance["git_head"] != settings["production_commit"]:
        raise ValueError("RIM production commit differs from the audited version")
    filters = history_filter(config)
    field = settings["column"]
    rim_columns = ["close", "krx_bps", "krx_bps_available_on", field] + [
        f"{field}_{suffix}" for suffix in (
            "available_on", "period_end", "roe_available_on", "roe_receipt", "roe_src",
            "bps_available_on", "bps_period_end",
        )
    ]
    if settings.get("release_evidence"):
        rim_columns.append(f"{field}_src")
    source = pd.read_parquet(root / config["panel"]["path"], columns=[*KEY, *rim_columns], filters=filters)
    work = panel[[*LISTING_KEY, "corp_code", "split"]].merge(source, on=KEY, validate="one_to_one")
    rim_fields = ["close", "roe", "roe_source", "bps_krw", "bps_source", "available_on", "period_end", "rcept_no",
                  "issuer_timing_ok", "beta_for_ke", "ke_method", "ke", "rf", "erp", "fair_value_nogrowth",
                  "undervaluation_nogrowth"]
    raw = pd.read_parquet(inputs["rim"], columns=[*KEY, *rim_fields], filters=filters)
    raw = raw.rename(columns={"close": "rim_close", "roe": "rim_roe", "available_on": "rim_available",
                              "period_end": "rim_period", "rcept_no": "rim_receipt",
                              "issuer_timing_ok": "rim_issuer_verified"})
    work = work.merge(raw, on=KEY, how="left", validate="one_to_one")
    references = {
        "bps": {"bps_krw": "registered_bps", "bps_source": "registered_bps_source"},
        "beta": {"beta_kospi_scale": "beta_kospi_scale"},
        "step37": {"roe_pit_unproven": "roe_pit_unproven", "bps_corrected_to_krx": "bps_corrected_to_krx"},
    }
    for name, fields in references.items():
        evidence = pd.read_parquet(inputs[name], columns=[*KEY, *fields], filters=filters).rename(columns=fields)
        work = work.merge(evidence, on=KEY, how="left", validate="one_to_one")
    first, stop = filters[0][2], filters[-1][2]
    dated_keys = ["dt", *IDENTITY]
    accounting_paths = [root / settings["accounting_partition"].format(year=year)
                        for year in range(first.year, stop.year)]
    accounting = pd.concat([
        pd.read_parquet(path, columns=[
            *dated_keys, "corp_code", "issuer_available_on", "roe_verified_ratio", "period_end",
            "financial_available_on", "source_input_available_on",
        ], filters=filters)
        for path in accounting_paths
    ], ignore_index=True)
    accounting["account_available_on"] = accounting[["financial_available_on", "source_input_available_on"]].max(axis=1)
    accounting = accounting.drop(columns="source_input_available_on").rename(columns={
        "corp_code": "account_issuer", "issuer_available_on": "account_issuer_on",
        "period_end": "account_period", "roe_verified_ratio": "account_roe",
    })
    work = work.merge(accounting, on=dated_keys, how="left", validate="one_to_one")
    hashes.update({path.relative_to(root).as_posix(): step41.sha256(path) for path in accounting_paths})
    premium = pd.read_parquet(inputs["erp"], filters=[*filters, ("market_scope", "=", "KOSPI"),
                                                    ("is_primary", "=", True), ("rf_tenor", "=", "10y")])
    premium = premium[["dt", "method", "rf", "erp"]].rename(
        columns={"method": "erp_method", "rf": "rf_reference", "erp": "erp_reference"}
    )
    yields = pd.read_csv(inputs["rf"], usecols=["date", "treasury_10y_rate"], parse_dates=["date"])
    yields = yields.loc[yields.date.lt(stop)].dropna().rename(
        columns={"date": "rf_observed_on", "treasury_10y_rate": "rf_10y"}
    )
    yields["rf_observed_on"] = yields.rf_observed_on.astype(premium.dt.dtype)
    premium = pd.merge_asof(premium.sort_values("dt"), yields.sort_values("rf_observed_on"),
                            left_on="dt", right_on="rf_observed_on", direction="backward")
    work = work.merge(premium, on="dt", how="left", validate="many_to_one")
    exits = pd.read_csv(inputs["exits"], usecols=[*IDENTITY, "delisting_date"],
                        dtype={"code": "string", "isin": "string"}, parse_dates=["listing_date", "delisting_date"])
    exits = exits.dropna().drop_duplicates()
    work = work.merge(exits, on=IDENTITY, how="left", validate="many_to_one")
    gate = pd.DataFrame(rim_gates(work, settings)).fillna(False).astype(bool)
    valid = gate.all(axis=1)
    if settings.get("release_evidence"):
        release, release_hashes = release_rim(work, root, settings, filters, field)
        valid = valid.where(~work[f"{field}_src"].isin([DELISTED_SOURCE, CORRECTED_SOURCE]), release)
        hashes.update(release_hashes)
    work["rim"] = work[field].where(valid)
    work["delisted_history"] = work.delisting_date.notna()
    audit = []
    for split, rows in work.groupby("split", sort=True):
        checks = gate.loc[rows.index]
        active = pd.Series(True, index=rows.index)
        for check in checks:
            after = active & checks[check]
            audit.append(dict(split=split, scope="sequential_gate", check=check,
                              base=int(active.sum()), passed=int(after.sum()), excluded=int((active & ~after).sum())))
            active = after
        strict = rows.loc[valid.loc[rows.index]]
        for name, selected in [("strict", strict), *strict.groupby("bps_source"), *strict.groupby("roe_source")]:
            n = len(selected)
            audit.append(dict(split=split, scope="verified_rim", check=name, base=len(rows), passed=n,
                              rate=n / len(rows), p01=selected.rim.quantile(.01), p99=selected.rim.quantile(.99),
                              minimum=selected.rim.min(), maximum=selected.rim.max(),
                              zero_fair=int(selected.fair_value_nogrowth.eq(0).sum()),
                              negative_fair=int(selected.fair_value_nogrowth.lt(0).sum()),
                              greater_than_10=int(selected.rim.gt(10).sum())))
        for cohort, subset in rows.groupby("delisted_history"):
            audit.append(dict(split=split, scope="listing_cohort", check=str(cohort),
                              base=len(subset), passed=int(subset.rim.notna().sum()), rate=subset.rim.notna().mean()))
    return work[[*LISTING_KEY, "rim", "delisted_history"]], pd.DataFrame(audit), hashes


def market_percentiles(panel, fields):
    grouped = panel.groupby(["dt", "market"])[fields]
    return (grouped.rank(method="average") - .5).div(grouped.transform("count"))


def sample_flags(panel, core, all_fields, groups):
    seen = panel[all_fields].notna()
    return pd.DataFrame({
        "S1": seen[core].all(axis=1),
        "S2": seen.all(axis=1),
        "S3": pd.DataFrame({group: seen[fields].any(axis=1) for group, fields in groups.items()}).all(axis=1),
    })


def interval_mask(panel, start, stop):
    """Select signals and observed label intervals completely inside one half-open period."""
    return (panel[Y].notna() & step41.split_mask(panel.dt, (start, stop))
            & step41.split_mask(panel[ENTRY], (start, stop))
            & step41.split_mask(panel[END], (start, stop))
            & (panel[SETTLED].isna() | step41.split_mask(panel[SETTLED], (start, stop))))


def coverage_tables(panel, fields, min_securities, samples=FOLD_GROUPS):
    sets = {sample: panel[sample] for sample in samples}
    sets.update(signal_universe=pd.Series(True, index=panel.index))
    sets.update({field: panel[field].notna() for field in fields})
    groupings = [
        ("sample_coverage", ["split"]),
        ("sample_coverage_by_market", ["split", "market"]),
        ("sample_coverage_by_year", ["split", "year"]),
        ("delisted_sample_coverage", ["split", "delisted_history"]),
    ]
    table_frames = {}
    overall = panel.assign(year=panel.dt.dt.year)
    for name, grouping in groupings:
        results = []
        for keys, rows in overall.groupby(grouping, sort=True):
            base = dict(zip(grouping, keys if isinstance(keys, tuple) else (keys,), strict=True))
            for sample, mask in sets.items():
                if sample not in samples and sample != "signal_universe" and name == "sample_coverage_by_year":
                    continue
                chosen = rows.loc[mask.reindex(rows.index)]
                labeled = chosen.loc[chosen[Y].notna()]
                results.append(dict(base, sample=sample, eligible_rows=len(rows), signal_rows=len(chosen),
                                    actual_rows=len(labeled), share=len(chosen) / len(rows),
                                    securities=len(chosen[IDENTITY].drop_duplicates()),
                                    issuers=chosen.corp_code.nunique(),
                                    months=int(labeled.groupby("month").size().ge(min_securities).sum())))
        table_frames[name] = pd.DataFrame(results)
    return table_frames


def load_panel(root, analysis_root, config):
    path = analysis_root / config["step41_config"]
    base_config = json.loads(path.read_text(encoding="utf-8"))
    if (base_config["splits"] != config["splits"]
            or any(base_config["label"][key] != value for key, value in config["label"].items())
            or base_config["inputs"]["panel"] != config["panel"]["path"]
            or base_config["inputs"]["panel_sha256"] != config["panel"]["sha256"]):
        raise ValueError("STEP 42 must inherit the pinned STEP 41 input and label policy")
    core = config["features_9"]
    features = config["features_10"]
    selected = [f for f, v in base_config["selection"]["decisions"].items() if v["status"] == "core"]
    if len(core) != 9 or len(features) != 10 or set(core) != set(selected) or set(features) != {*core, "rim"}:
        raise ValueError("The model allowlist differs from STEP 41 core plus RIM")
    final = "final_design" in config
    if final:
        expected = {"development": ["2014-01-01", "2022-01-01"],
                    "internal_validation": ["2022-01-01", "2024-01-01"]}
        if (config["splits"] != expected or config["sealed_oos"] != ["2024-01-01", "2027-01-01"]
                or base_config.get("exclude_spac") is not True
                or set(config["rim"].get("release_evidence", {})) != {"delisted", "corrected"}):
            raise ValueError("Final STEP 42 requires both release proofs, SPAC exclusion and sealed history")
        shape = base_config["inputs"]["panel_rows"], base_config["inputs"]["panel_columns"]
        if tuple(config["panel_shape"]) != shape:
            raise ValueError("STEP 42 panel dimensions differ from the STEP 41 release")
        if (len(config["features_8"]) != 8 or set(config["features_8"]) != set(core) - {"fcf_yield"}):
            raise ValueError("F8 must remove only FCF Yield from F9")
    panel, _, hashes, audit = step41.load_inputs(root, base_config)
    rim, rim_audit, sources = rim_inputs(panel, root, config)
    hashes.update(sources)
    hashes[config["step41_config"]] = step41.sha256(path)
    panel = panel.merge(rim, on=LISTING_KEY, validate="one_to_one")
    specs = {**base_config["features"], "rim": dict(
        group="V", name="무성장 RIM", column=config["rim"]["column"], direction=1,
        formula=config["rim"]["formula"], unit="비율", source=config["rim"]["version"],
        timing="STEP 39 가용일·증권·ROE·BPS·Ke의 원천 및 산식 검증 통과",
    )}
    groups = step41.feature_groups({name: specs[name] for name in features})
    flags = sample_flags(panel, core, features, groups)
    if final:
        flags = flags.rename(columns={"S1": "S9", "S2": "S10", "S3": "SG"})
        flags["S8"] = panel[config["features_8"]].notna().all(axis=1)
        if ((flags.S10 & ~flags.S9) | (flags.S9 & ~flags.S8) | (flags.S10 & ~flags.SG)).any():
            raise ValueError("The final sample sets violate their inclusion relations")
    panel[flags.columns] = flags
    panel = panel.sort_values(LISTING_KEY, ignore_index=True)
    coverage = coverage_tables(panel, features, config["evaluation"]["min_securities"], tuple(flags.columns))
    if not config["rim"].get("release_evidence"):
        reference = analysis_root / "outputs/41_vqcm_feature_selection/tables/selected_feature_sample_coverage.csv"
        expected = pd.read_csv(reference).query("market=='ALL' and sample=='core'").set_index("split")
        actual = coverage["sample_coverage"].query("sample=='S1'").set_index("split")
        for new, old in (("signal_rows", "complete_rows"), ("actual_rows", "complete_observed_labels")):
            if not actual[new].sort_index().equals(expected[old].sort_index()):
                raise ValueError(f"STEP 41 core count differs: {actual[new].to_dict()} vs {expected[old].to_dict()}")
        hashes[reference.relative_to(analysis_root).as_posix()] = step41.sha256(reference)
    if panel.duplicated(LISTING_KEY).any() or not panel.dt.lt(pd.Timestamp(config["sealed_oos"][0])).all():
        raise ValueError("Duplicate or OOS listing keys in the modeling panel")
    coverage["rim_input_audit"] = rim_audit
    coverage["feature_dictionary"] = pd.DataFrame.from_dict(
        {feature: specs[feature] for feature in features}, orient="index"
    ).rename_axis("feature").reset_index()
    return panel, market_percentiles(panel, features), groups, coverage, hashes, audit


def write_datasets(panel, config, output):
    output.mkdir(parents=True, exist_ok=True)
    fields = config["features_10"]
    split_names = {"development": "development", "internal_validation": "validation"}
    for split, name in split_names.items():
        rows = panel.loc[panel.split.eq(split)]
        rows[[*LISTING_KEY, "split", *fields]].to_parquet(output / f"{name}_features.parquet", index=False)
        rows.loc[rows[Y].notna(), [*LISTING_KEY, "split", ENTRY, END, SETTLED, STATUS, ENTRY_STATUS, Y]].to_parquet(
            output / f"{name}_labels.parquet", index=False
        )
    panel[[*LISTING_KEY, "split", *FOLD_GROUPS]].to_parquet(output / "sample_manifest.parquet", index=False)
