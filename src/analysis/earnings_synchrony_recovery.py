"""Run STEP 38 coverage and development-period rank tests on PIT inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from src.analysis.relative_rim_validation import inputs, peers, report
from src.analysis.relative_rim_validation.run import CONFIG, git_head
from src.analysis.comparability_synchrony import PROVENANCE_COLUMNS, VERSION_COLUMNS, verified_period_versions
from src.analysis import comparability_synchrony, earnings_synchrony_reliability
from src.analysis import step38_financial_features as feature_recovery
from src.analysis import step38_industry_links as industry_recovery
from src.analysis.step38_issuer_links import confirmed_issuer_links
from src.preprocessing.quarterly_history_additions import version_rows


STAGE = "38_earnings_synchrony_recovery"
BASELINE = Path("data/processed/37_relative_valuation_rim_validation/relative_undervaluation_monthly.parquet")
TEAM_HISTORY = Path("outputs/quarterly_financial_supplement/financial_history_supplement.parquet")
LABELS = Path("data/processed/34_relaxed_analysis_panel/development_return_labels.parquet")
STEP36 = Path("data/processed/36_delisted_dart_api_recovery")
EXIT_TARGETS = Path("data/processed/35_delisted_financial_targets/targets.csv")
RECEIPT_LEDGER = Path("data/processed/filing_and_valuation/10_filing_financials/filing_receipts_full.parquet")
KEYS = inputs.KEYS
SIGNALS = {model: f"relval_{model}_undervaluation" for model in peers.MODELS}
REASONS = {model: f"relval_{model}_reason" for model in peers.MODELS}
BASE_COLUMNS = [*KEYS, "corp_code", "close", "bps_krw", *peers.FEATURES,
                "operating_yoy_observations", *SIGNALS.values(), *REASONS.values()]
MONTH_COLUMNS = [*KEYS, "corp_code", "scope", "close", "bps_krw", "industry_timing_ok",
                 "industry_raw", "taxonomy_version", *peers.FEATURES]
FIXED_ROWS = 301_764


def fixed_sample(root, baseline_path):
    """Recreate peer inputs on the exact STEP 37 keys and audit the latest metric evidence."""
    baseline = pd.read_parquet(baseline_path, columns=BASE_COLUMNS).sort_values(KEYS, ignore_index=True)
    if len(baseline) != FIXED_ROWS or baseline.duplicated(KEYS).any():
        raise ValueError("STEP 37 fixed sample must have 301,764 unique security-months")
    panel = inputs.load_panel(root)
    metadata = [*KEYS, "industry_raw", "taxonomy_version", "industry_timing_ok", "scope", "revenue_yoy",
                "financial_available_on", "receipt", "residual_financial_financial_available_on"]
    panel_rows = baseline[KEYS].merge(panel[metadata], on=KEYS, validate="one_to_one", indicator=True)
    if not panel_rows._merge.eq("both").all():
        raise ValueError("STEP 30 metadata is incomplete on the STEP 37 keys")
    metric_columns = ["dt", "code", "roe_verified_ratio", "roe_available_on", "roe_rcept_no",
                      "roe_issuer_timing_ok", "debt_to_equity", "debt_available_on", "debt_rcept_no"]
    metric = pd.read_parquet(root / inputs.METRIC_PANEL, columns=metric_columns).rename(
        columns={"debt_to_equity": "debt_latest"})
    latest = panel_rows.merge(metric, on=["dt", "code"], how="left", validate="one_to_one")
    sample = baseline[[*KEYS, "corp_code", "close", "bps_krw", *peers.FEATURES]].copy()
    sample[["industry_raw", "taxonomy_version", "industry_timing_ok", "scope"]] = latest[
        ["industry_raw", "taxonomy_version", "industry_timing_ok", "scope"]]
    audit = []
    for col, value, date, ref in (
        ("roe", "roe_verified_ratio", latest.roe_available_on, latest.roe_rcept_no),
        ("debt_to_equity", "debt_latest", latest.debt_available_on, latest.debt_rcept_no),
        ("revenue_yoy", "revenue_yoy", latest.financial_available_on, latest.receipt),
    ):
        available = pd.to_datetime(date)
        received = pd.to_datetime(ref.astype("string").str[:8], format="%Y%m%d", errors="coerce")
        usable = (available.le(sample.dt) & received.lt(available)
                  & ref.astype("string").str.fullmatch(r"\d{14}", na=False))
        if col == "roe":
            usable &= latest.roe_issuer_timing_ok.eq(True)
        exists = np.isfinite(latest[value].to_numpy(float))
        missing = sample[col].isna()
        accepted = missing & exists & usable
        sample.loc[accepted, col] = latest.loc[accepted, value]
        audit.append(dict(feature=col, rows=len(sample), baseline=int((~missing).sum()),
                          source_present=int(exists.sum()), only_source=int((missing & exists).sum()),
                          accepted=int(accepted.sum()), blocked=int((missing & exists & ~usable).sum()),
                          final=int(sample[col].notna().sum())))
    audit.append(dict(feature="all_three", rows=len(sample), baseline=int(baseline[list(peers.FEATURES)].notna().all(axis=1).sum()),
                      final=int(sample[list(peers.FEATURES)].notna().all(axis=1).sum())))
    return baseline, sample[MONTH_COLUMNS], panel, pd.DataFrame(audit)


def step36_inputs(root, sample, panel, industry_lag_days=30):
    fields = [*KEYS, "corp_code", "issuer_available_on", "issuer_verified", "taxonomy_version", "industry_raw",
              "industry_available_on", "industry_lag_eligible", "financial_pit", "finance_scope", "finance_available_on",
              "finance_period_end", "eligible_key", "signal_tradable", "close", "krx_bps", "roe_verified_ratio",
              "revenue_yoy", "debt_to_equity", "isin", "listing_date", "source_roe_verified_ratio",
              "source_revenue_yoy", "source_debt_to_equity"]
    paths = sorted((root / STEP36).glob("*/year=*/month_panel.parquet"))
    if not paths:
        return None
    rows = pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)
    if rows.duplicated(KEYS).any():
        raise ValueError("Duplicate STEP 36 security-months")
    dates = ["dt", "issuer_available_on", "industry_available_on", "finance_available_on", "finance_period_end",
             "listing_date"]
    for col in dates:
        rows[col] = pd.to_datetime(rows[col]).astype("datetime64[ns]")
    valid_issuer = (rows.issuer_verified.eq(True) & rows.issuer_available_on.le(rows.dt)
                    & rows.corp_code.astype("string").str.fullmatch(r"\d{8}", na=False))
    rows["corp_code"] = rows.corp_code.where(valid_issuer)
    source_fields = ["corp_code", "financial_pit", "finance_scope", "finance_available_on", "finance_period_end",
                     "roe_verified_ratio", "revenue_yoy", "debt_to_equity", "source_roe_verified_ratio",
                     "source_revenue_yoy", "source_debt_to_equity"]
    linked = sample.merge(rows[KEYS + source_fields].add_suffix("_step36").rename(
        columns={f"{key}_step36": key for key in KEYS}), on=KEYS, how="left", validate="one_to_one")
    linked = linked.merge(panel[KEYS + ["period_end"]], on=KEYS, how="left", validate="one_to_one")
    fill = linked.corp_code.isna() & linked.corp_code_step36.notna()
    linked.loc[fill, "corp_code"] = linked.loc[fill, "corp_code_step36"]
    same_statement = ((linked.scope.isna() | linked.scope.eq(linked.finance_scope_step36))
                      & (linked.period_end.isna() | linked.period_end.eq(linked.finance_period_end_step36)))
    eligible = (linked.corp_code.notna() & linked.corp_code.eq(linked.corp_code_step36)
                & linked.financial_pit_step36.eq(True) & linked.finance_available_on_step36.le(linked.dt)
                & linked.finance_period_end_step36.lt(linked.finance_available_on_step36)
                & linked.finance_scope_step36.isin(["CFS", "OFS"]) & same_statement
                & linked.finance_period_end_step36.ge(linked.dt - pd.DateOffset(months=6)))
    audit = []
    for field, value in (("roe", "roe_verified_ratio"), ("revenue_yoy", "revenue_yoy"), ("debt_to_equity", "debt_to_equity")):
        source = linked[f"source_{value}_step36"]
        available = np.isfinite(linked[f"{value}_step36"].to_numpy(float)) & source.notna()
        missing = linked[field].isna()
        accepted = eligible & available & missing
        linked.loc[accepted, field] = linked.loc[accepted, f"{value}_step36"]
        audit.append(dict(feature=field, source="STEP36", rows=len(linked), baseline=int((~missing).sum()),
                          source_present=int(available.sum()), only_source=int((missing & available).sum()),
                          accepted=int(accepted.sum()), blocked=int((missing & available & ~eligible).sum()),
                          final=int(linked[field].notna().sum())))
    audit.append(dict(feature="all_three", source="STEP36", rows=len(linked),
                      baseline=int(sample[list(peers.FEATURES)].notna().all(axis=1).sum()),
                      final=int(linked[list(peers.FEATURES)].notna().all(axis=1).sum())))
    fixed = linked[MONTH_COLUMNS]
    new = rows.merge(fixed[KEYS], on=KEYS, how="left", indicator=True, validate="one_to_one")
    new = new.loc[new._merge.eq("left_only")].copy()
    tradable = new.eligible_key.eq(True) & new.signal_tradable.eq(True)
    new["bps_krw"] = new.krx_bps.where(tradable)
    new["industry_timing_ok"] = new.industry_lag_eligible.eq(True) & new.industry_available_on.le(new.dt) & tradable
    industry_sources = []
    industry_links = pd.DataFrame()
    required_industry = [industry_recovery.CALENDAR, *industry_recovery.SNAPSHOTS]
    industry_root = next((base for base in (root, Path("."))
                          if all((base / path).is_file() for path in required_industry)), None)
    if industry_root is not None:
        target = new.loc[tradable & new.bps_krw.gt(0) & ~new.industry_timing_ok]
        industry_links, industry_sources = industry_recovery.local_industry_links(industry_root, target, industry_lag_days)
        evidence = industry_links.set_index(KEYS)
        aligned = evidence.reindex(pd.MultiIndex.from_frame(new[KEYS]))
        filled = aligned.industry_raw.notna().to_numpy()
        new.loc[filled, industry_recovery.CLASSIFICATION] = aligned.loc[filled, industry_recovery.CLASSIFICATION].to_numpy()
        new.loc[filled, "industry_timing_ok"] = True
    actual = (new.financial_pit.eq(True) & new.finance_available_on.le(new.dt)
              & new.finance_period_end.lt(new.finance_available_on) & new.corp_code.notna()
              & new.finance_scope.isin(["CFS", "OFS"]))
    new["scope"] = new.finance_scope.where(actual)
    new["roe"] = new.roe_verified_ratio.where(actual)
    for name in ("revenue_yoy", "debt_to_equity"):
        new[name] = new[name].where(actual)
    expanded = pd.concat([fixed, new[MONTH_COLUMNS]], ignore_index=True)
    if len(expanded) != len(rows):
        raise ValueError("STEP 36 does not include all STEP 37 keys")
    quarters_path = root / STEP36 / "financial_quarters.parquet"
    quarters = pd.read_parquet(quarters_path, columns=["corp_code", "scope", "rcept_no", "period_end", "receipt_date",
                                                       "available_on", "fiscal_quarter", "revenue_q", "operating_income_q"])
    quarters = quarters.assign(ordering_end=quarters.period_end, version_verified=True, currency="KRW",
                               max_input_available_date=quarters.available_on, history_source="STEP36_delisted")
    return (fixed, expanded, quarters, rows, int(fill.sum()), [quarters_path, *paths, *industry_sources],
            pd.DataFrame(audit), industry_links)


def expanded_coverage(before, after, fixed, step36_rows, exit_path):
    extra = after.merge(fixed[KEYS], on=KEYS, how="left", validate="one_to_one", indicator=True)
    groups = [("expanded_before_step36_quarters", before), ("expanded_final", after),
              ("expanded_additional_keys", extra.loc[extra._merge.eq("left_only")])]
    if exit_path.exists():
        spell = ["market", "code", "isin", "listing_date"]
        targets = pd.read_csv(exit_path, usecols=spell + ["delisting_date"],
                              dtype={"code": str, "market": str, "isin": str})
        targets["listing_date"] = pd.to_datetime(targets.listing_date).astype("datetime64[ns]")
        targets["delisting_date"] = pd.to_datetime(targets.delisting_date).astype("datetime64[ns]")
        cohort = step36_rows[KEYS + ["isin", "listing_date"]]
        cohort = cohort.merge(targets, on=spell, how="left", validate="many_to_one")
        keys = cohort.loc[cohort.dt.lt(cohort.delisting_date), KEYS]
        if len(keys):
            groups += [("delisted_before_step36_quarters", keys.merge(before, on=KEYS, validate="one_to_one")),
                       ("delisted_final", keys.merge(after, on=KEYS, validate="one_to_one"))]
    return coverage(groups)


_HISTORY = None
_SETTINGS = None
_SCOPED = False
_POLICY = "direct_first"


def _init(history, settings, scoped, version_policy="direct_first"):
    global _HISTORY, _SETTINGS, _SCOPED, _POLICY
    _HISTORY, _SETTINGS, _SCOPED, _POLICY = history, settings, scoped, version_policy


def _month(cross):
    result, _ = peers.value_month(cross, _HISTORY, _SETTINGS, keep_peers=False, window_quarters=16,
                                  scoped_history=_SCOPED, history_diagnostics=_SCOPED,
                                  version_policy=_POLICY)
    cols = [*KEYS, *SIGNALS.values(), *REASONS.values()]
    cols.extend(c for c in result if c.startswith("operating_"))
    return result[cols]


def monthly(sample, history, settings, scoped, workers, version_policy="direct_first"):
    extra = ["rcept_no", "recovery_only", "invalid_from", "is_comparative", "phase2_gap_fill",
             *PROVENANCE_COLUMNS]
    used = [*VERSION_COLUMNS, *(col for col in extra if col in history)]
    history = history[used]
    groups = [group for _, group in sample.groupby("dt", sort=True)]
    if workers == 1:
        _init(history, settings, scoped, version_policy)
        return pd.concat(map(_month, groups), ignore_index=True)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(history, settings, scoped, version_policy)) as pool:
        return pd.concat(pool.map(_month, groups, chunksize=3), ignore_index=True)


def valuation_cache_key(paths, settings):
    core = [Path(module.__file__) for module in (inputs, peers, comparability_synchrony, earnings_synchrony_reliability)]
    payload = dict(sha256=[inputs.sha256(path) for path in [*core, *paths]], settings=settings,
                   pandas=pd.__version__, numpy=np.__version__)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def staged_monthly(name, sample, history, settings, scoped, workers, cache, key):
    path = cache / f"{name}-{key}.parquet"
    if path.is_file():
        result = pd.read_parquet(path)
    else:
        print(f"{name}: {len(history):,} versions", flush=True)
        result = monthly(sample, history, settings, scoped, workers)
        pending = path.with_suffix(".pending")
        result.to_parquet(pending, index=False)
        pending.replace(path)
    counts = result[list(SIGNALS.values())].count().tolist()
    print(f"{name}: valid M1-M4 = {counts}", flush=True)
    return result


def coverage(stages):
    rows = []
    for name, res in stages:
        for year, frame in [("all", res), *res.groupby(res.dt.dt.year)]:
            for model, column in SIGNALS.items():
                n = int(frame[column].notna().sum())
                rows.append(dict(stage=name, year=str(year), model=model, rows=len(frame), computed=n,
                                 missing=len(frame) - n, missing_rate=1 - n / len(frame)))
    return pd.DataFrame(rows)


def changes(old, new):
    joined = old.merge(new, on=KEYS, suffixes=("_old", "_new"), validate="one_to_one")
    rows = []
    for model, column in SIGNALS.items():
        a, b = f"{column}_old", f"{column}_new"
        paired = joined.loc[joined[a].notna() & joined[b].notna(), ["dt", a, b]]
        daily_rank = paired.groupby("dt")[[a, b]].rank()
        spearman = [
            month[a].corr(month[b]) for _, month in daily_rank.groupby(paired.dt) if len(month) >= 20]
        rows.append(dict(model=model, paired=len(paired), gained=int((joined[a].isna() & joined[b].notna()).sum()),
                         lost=int((joined[a].notna() & joined[b].isna()).sum()),
                         changed=int((~np.isclose(paired[a], paired[b], rtol=1e-10, atol=1e-12)).sum()),
                         median_abs_difference=(paired[a] - paired[b]).abs().median(),
                         monthly_spearman_median=pd.Series(spearman, dtype=float).median()))
    return pd.DataFrame(rows)


def added_history(before, after, stage):
    keys = ["corp_code", "period_end", "scope"]
    field = "operating_income_q"
    proven = (verified_period_versions(before) & before.max_input_available_date.le(before.available_on)
              & before.scope.isin(["CFS", "OFS"]) & before.currency.eq("KRW"))
    old = before.loc[proven & before[field].notna(), [*keys, "available_on"]]
    earliest = old.groupby(keys, observed=True, sort=False).available_on.min()
    additions = after.iloc[len(before):].loc[lambda d: d[field].notna()].copy()
    known = earliest.reindex(pd.MultiIndex.from_frame(additions[keys])).to_numpy()
    additions["new_scoped_quarter"] = pd.isna(known)
    additions["earlier_available"] = ~pd.isna(known) & additions.available_on.lt(known)
    comparative = additions.get("is_comparative", pd.Series(False, index=additions.index)).eq(True).fillna(False)
    not_observed = ~pd.MultiIndex.from_frame(additions[keys[:2]]).isin(pd.MultiIndex.from_frame(old[keys[:2]]))
    additions["new_company_quarter"] = not_observed
    results = []
    for name, frame in [("all", additions), ("comparative", additions.loc[comparative]),
                        ("current_period", additions.loc[~comparative])]:
        new = frame.loc[frame.new_scoped_quarter]
        results.append(dict(stage=stage, source=name, operating_vintages=len(frame),
                            new_quarter_scopes=len(new[keys].drop_duplicates()),
                            new_company_quarters=len(frame.loc[frame.new_company_quarter, keys[:2]].drop_duplicates()),
                            companies_with_new_scope=new.corp_code.nunique(),
                            earlier_available_quarter_scopes=len(frame.loc[frame.earlier_available, keys].drop_duplicates())))
    return results


def resolve_supplement_conflicts(sources):
    """Exclude disagreements about the same receipt, scope and quarter from new patches."""
    keys = ["corp_code", "scope", "period_end", "rcept_no"]
    fields = ["operating_income_q", "revenue_q"]
    if not sources:
        return sources, {}
    source_rows = []
    for _, versions in sources:
        evidence = versions[keys + fields].copy()
        evidence["period_end"] = pd.to_datetime(evidence.period_end).astype("datetime64[ns]")
        source_rows.append(evidence)
    grouped = pd.concat(source_rows, ignore_index=True).groupby(keys, sort=False, observed=True)
    conflicts = {}
    for field in fields:
        amounts = grouped[field].agg(["min", "max"]).dropna()
        disagree = ~np.isclose(amounts["min"], amounts["max"], rtol=1e-9, atol=1)
        conflicts[field] = amounts.index[disagree]
    clean = []
    for name, versions in sources:
        versions = versions.copy()
        versions["period_end"] = pd.to_datetime(versions.period_end).astype("datetime64[ns]")
        identity = pd.MultiIndex.from_frame(versions[keys])
        for field, conflict in conflicts.items():
            versions.loc[identity.isin(conflict), field] = np.nan
        clean.append((name, versions))
    return clean, {field: len(keys) for field, keys in conflicts.items()}


def predictive(baseline, final, path):
    """Read observed 60-session outcomes only if they start and end in the same allowed split."""
    fields = [*KEYS, "split", "market_adjusted_return"]
    splits = [("development", "2014-01-01", "2022-01-01"), ("internal_validation", "2022-01-01", "2024-01-01")]
    filters = [[("split", "==", split), ("dt", ">=", pd.Timestamp(start)), ("dt", "<", pd.Timestamp(end)),
                ("label_end", "<", pd.Timestamp(end)), ("horizon", "==", 60), ("label_status", "==", "observed")]
               for split, start, end in splits]
    labels = pd.read_parquet(path, columns=fields, filters=filters)
    joined = baseline[[*KEYS, *SIGNALS.values()]].merge(final[[*KEYS, *SIGNALS.values()]], on=KEYS,
                                                        suffixes=("_baseline", "_step38"), validate="one_to_one")
    joined = joined.merge(labels, on=KEYS, validate="one_to_one")
    rows = []
    for split, group in joined.groupby("split"):
        for model, column in SIGNALS.items():
            a, b = f"{column}_baseline", f"{column}_step38"
            for scope, eligible in (("native", group), ("paired", group.dropna(subset=[a, b]))):
                for version, field in (("baseline", a), ("step38", b)):
                    ic = []
                    for _, month in eligible.groupby("dt"):
                        paired = month[[field, "market_adjusted_return"]].dropna()
                        if len(paired) >= report.MIN_FIRMS:
                            value = paired[field].rank().corr(paired.market_adjusted_return.rank())
                            if np.isfinite(value):
                                ic.append(float(value))
                    rows.append(dict(split=split, model=model, scope=scope, version=version, months=len(ic),
                                     mean_rank_ic=np.mean(ic) if ic else np.nan, newey_west_t=report._nw_t(ic)))
    return pd.DataFrame(rows)


def audit_summary(path):
    if path.suffix != ".json":
        data = pd.read_csv(path).rename(columns={"count": "result"})
        return data.assign(scope=path.stem + ":" + data.source)[["scope", "check", "result"]]

    def counts(values, prefix=""):
        for field, value in values.items():
            label = f"{prefix}.{field}" if prefix else field
            if isinstance(value, dict):
                yield from counts(value, label)
            elif isinstance(value, (int, float, bool)):
                yield label, int(value) if isinstance(value, bool) else value

    data = json.loads(path.read_text(encoding="utf8"))
    if path.stem == "collection_audit" and path.with_name("collection_verified_audit.json").is_file():
        # The raw run saw handoff files appear mid-replay. Use the verified audit for API-only totals.
        data = {key: value for key, value in data.items()
                if not key.startswith(("new_document_", "recovered_from_new_documents_"))
                and key not in {"list_api_calls", "recovered_companies_from_new_documents",
                                "recovered_company_quarters_from_new_documents"}}
    return pd.DataFrame(counts(data), columns=["check", "result"]).assign(scope=path.stem)[["scope", "check", "result"]]


def evaluate(root, baseline_path, recovery_paths, historical_path, labels, workers, report_dir, local_dir,
             prepare_only=False, source_audits=(), through_coverage=False, issuer_panels=(), issuer_replays=()):
    baseline, sample, panel, features = fixed_sample(root, baseline_path)
    settings = json.loads(CONFIG.read_text(encoding="utf8"))
    pre = pd.read_parquet(root / inputs.PRE2014)
    base_history = inputs.load_history(root)
    expanded_inputs = step36_inputs(root, sample, panel, settings["industry_extra_lag_days"])
    features["source"] = "STEP30_STEP32"
    team = version_rows(root / TEAM_HISTORY, scoped_history=True)
    recovery, source_conflicts = resolve_supplement_conflicts(
        [(path.stem, pd.read_parquet(path)) for path in recovery_paths])
    historical = [("historical_dart", pd.read_parquet(historical_path))] if historical_path else []
    classified_path = Path("data/processed/financial_disclosure_dates.parquet")
    classified_root = root if (root / classified_path).is_file() else Path(".")
    report_quarters = inputs.load_report_quarters(classified_root)
    scoped_base = inputs.augment_history(base_history, inputs.load_panel(root, history_metadata=True), pre,
                                         scoped_history=True, report_quarters=report_quarters)
    scoped_team = inputs.add_scoped_versions(scoped_base, team, "PR114")
    source_counts = added_history(scoped_base, scoped_team, "team_supplement")
    scoped = scoped_team
    for name, records in recovery:
        enriched = inputs.add_scoped_versions(scoped, records, name)
        source_counts.extend(added_history(scoped, enriched, name))
        scoped = enriched
    if recovery:
        source_counts.extend(added_history(scoped_team, scoped, "existing_raw_total"))
    local_dir.mkdir(parents=True, exist_ok=True)
    scoped.to_parquet(local_dir / "pre_collection_history.parquet", index=False)
    issuer_evidence = None
    if expanded_inputs is not None and (issuer_panels or issuer_replays):
        fixed, expanded, *aux = expanded_inputs
        spell_rows = aux[1]
        targets = expanded.merge(spell_rows[KEYS + ["isin", "listing_date"]], on=KEYS, validate="one_to_one")
        issuer_evidence = confirmed_issuer_links(targets, checked_panels=issuer_panels, receipt_replays=issuer_replays)
        linked = expanded[KEYS].merge(issuer_evidence[KEYS + ["corp_code"]], on=KEYS, how="left", validate="one_to_one")
        expanded = expanded.copy()
        expanded["corp_code"] = expanded.corp_code.fillna(linked.corp_code)
        expanded_inputs = (expanded.iloc[:len(fixed)].copy(), expanded, *aux)
    if prepare_only:
        sample_for_collection = expanded_inputs[1] if expanded_inputs is not None else sample
        sample_for_collection.to_parquet(local_dir / "collection_sample.parquet", index=False)
        return
    legacy = inputs.augment_history(base_history, panel, pre)
    legacy_team = inputs.add_pit_legacy_versions(legacy, team, "PR114")
    legacy_raw = legacy_team
    for name, frame in recovery:
        legacy_raw = inputs.add_pit_legacy_versions(legacy_raw, frame, name)
    final_history = scoped
    for name, rows in historical:
        final_history = inputs.add_scoped_versions(final_history, rows, name)
    if historical:
        source_counts.extend(added_history(scoped, final_history, "historical_dart"))
    histories = [("02_window16", legacy, False), ("03_team_supplement", legacy_team, False),
                 ("04_existing_raw", legacy_raw, False), ("05_filing_selection", scoped, True)]
    stages = [("01_step37", baseline)]
    sample_before = sample.copy()
    sample_before[list(peers.FEATURES)] = baseline[list(peers.FEATURES)]
    input_paths = [baseline_path, root / inputs.PRE2014, root / TEAM_HISTORY, CONFIG,
                   *sorted(root.glob(inputs.PANEL_GLOB)), *sorted(root.glob(inputs.HISTORY_GLOB))]
    optional = classified_root / RECEIPT_LEDGER
    key_paths = [*input_paths, classified_root / classified_path, *recovery_paths]
    if optional.is_file():
        key_paths.append(optional)
    key = valuation_cache_key([Path(__file__), *key_paths], settings)
    cache = local_dir / "valuation_cache"
    cache.mkdir(exist_ok=True)
    for stage, history, improved in histories:
        stages.append((stage, staged_monthly(stage, sample_before, history, settings, improved, workers, cache, key)))
    if through_coverage:
        return
    historical_result = (monthly(sample_before, final_history, settings, True, workers)
                         if historical else stages[-1][1])
    stages.append(("06_historical_dart", historical_result))
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    final = historical_result
    expanded_files = []
    linkage = 0
    industry_links = pd.DataFrame()
    if expanded_inputs is not None:
        sample, expanded, step36_quarters, spell_rows, linkage, expanded_files, step36_features, industry_links = expanded_inputs
        features = pd.concat([features, step36_features], ignore_index=True)
        all_history = inputs.add_scoped_versions(final_history, step36_quarters, "STEP36_delisted")
        source_counts.extend(added_history(final_history, all_history, "STEP36_delisted"))
    else:
        all_history = final_history
    account_path = root / feature_recovery.ACCOUNT_FILE
    if not account_path.is_file():
        account_path = Path(feature_recovery.ACCOUNT_FILE)
    additions = {"revenue_yoy": feature_recovery.revenue_additions(sample, all_history, panel)}
    if account_path.is_file():
        debt = feature_recovery.debt_versions(account_path)
        additions["debt_to_equity"] = feature_recovery.debt_additions(sample, debt)
    sample, additional_features = feature_recovery.apply_additions(sample, additions)
    features = pd.concat([features, additional_features], ignore_index=True)
    pd.concat([records.assign(feature=field) for field, records in additions.items()], ignore_index=True).to_parquet(
        local_dir / "financial_feature_evidence.parquet", index=False)
    print(additional_features[["feature", "accepted", "final"]].to_string(index=False), flush=True)
    if expanded_inputs is not None:
        expanded = pd.concat([sample, expanded.iloc[len(sample):]], ignore_index=True)
        print(f"07_integrated: {len(all_history):,} versions", flush=True)
        final = monthly(sample, all_history, settings, True, workers)
        print(f"STEP 36: {len(expanded):,} security-months", flush=True)
        before = monthly(expanded, final_history, settings, True, workers)
        after = monthly(expanded, all_history, settings, True, workers)
        exit_path = Path(EXIT_TARGETS)
        expanded_coverage(before, after, sample, spell_rows, exit_path).to_csv(tables / "expanded_coverage.csv", index=False)
        if exit_path.is_file():
            expanded_files.append(exit_path)
    elif not sample[list(peers.FEATURES)].equals(sample_before[list(peers.FEATURES)]):
        final = monthly(sample, final_history, settings, True, workers)
    stages.append(("07_integrated", final))
    for _, result in stages:
        if not result[KEYS].sort_values(KEYS, ignore_index=True).equals(baseline[KEYS]):
            raise ValueError("A STEP 38 stage changed the fixed sample keys")
    final.merge(sample[KEYS + ["corp_code"]], on=KEYS, validate="one_to_one").to_parquet(
        local_dir / "company_month_diagnostics.parquet", index=False)
    coverage(stages).to_csv(tables / "coverage.csv", index=False)
    pd.DataFrame(source_counts).to_csv(tables / "recovered_quarters.csv", index=False)
    features.to_csv(tables / "financial_features.csv", index=False)
    reasons = []
    for stage, frame in stages:
        for model, field in REASONS.items():
            reasons.extend(dict(stage=stage, model=model, reason=reason, rows=n) for reason, n in
                           frame[field].value_counts().items())
    pd.DataFrame(reasons).to_csv(tables / "missing_reasons.csv", index=False)
    pd.concat([changes(baseline, result).assign(stage=stage) for stage, result in stages[1:]], ignore_index=True).to_csv(
        tables / "signal_changes.csv", index=False)
    predictive(baseline, final, labels).to_csv(tables / "predictive_rank_ic.csv", index=False)
    diagnostics = [dict(check="confirmed_issuer_link_added", result=linkage),
                   dict(check="duplicate_fixed_keys", result=int(final.duplicated(KEYS).sum())),
                   dict(check="history_end_after_signal", result=int(final.operating_history_end.gt(final.dt).sum())),
                   dict(check="m3_computed_without_all_yoy", result=int((final[SIGNALS["synchrony"]].notna()
                             & final.operating_yoy_observations.ne(12)).sum())),
                   dict(check="m4_computed_without_all_yoy", result=int((final[SIGNALS["combined"]].notna()
                             & final.operating_yoy_observations.ne(12)).sum()))]
    if not industry_links.empty:
        industry_links.to_parquet(local_dir / "industry_link_evidence.parquet", index=False)
        diagnostics.append(dict(scope="expanded_final", check="verified_industry_links_added", result=len(industry_links)))
        diagnostics.append(dict(scope="expanded_final", check="industry_available_after_signal",
                                result=int(industry_links.industry_available_on.gt(industry_links.dt).sum())))
    if issuer_evidence is not None:
        issuer_evidence.to_parquet(local_dir / "issuer_link_evidence.parquet", index=False)
        fixed_links = issuer_evidence.merge(sample[KEYS], on=KEYS, validate="one_to_one")
        diagnostics.extend([dict(check="confirmed_additional_issuer_links_fixed", result=len(fixed_links)),
                            dict(check="confirmed_additional_issuer_links_expanded", result=len(issuer_evidence))])
    diagnostics.extend(dict(check=f"supplement_receipt_conflicts:{field}", result=count)
                       for field, count in source_conflicts.items())
    for stage, result in stages:
        if "operating_history_reason" in result:
            counts = result.operating_history_reason.value_counts()
            diagnostics.extend(dict(scope=stage, check=f"history:{reason}", result=int(n))
                               for reason, n in counts.items())
        for model in ("synchrony", "combined"):
            rows = result[REASONS[model]].eq("target_history_insufficient")
            diagnostics.append(dict(scope=stage, check=f"{model}:target_history_insufficient", result=int(rows.sum())))
            if "operating_peer_history_candidates" in result:
                limited = result[REASONS[model]].eq("peers_below_minimum")
                short = result.operating_peer_history_candidates.lt(settings["min_peers"])
                diagnostics.append(dict(scope=stage, check=f"{model}:insufficient_aligned_peer_histories",
                                        result=int((limited & short).sum())))
                diagnostics.append(dict(scope=stage, check=f"{model}:peer_filters_after_history",
                                        result=int((limited & ~short).sum())))
    evidence = [pd.DataFrame(diagnostics).assign(scope=lambda d: d.scope.fillna("07_integrated"))]
    evidence.extend(audit_summary(path) for path in source_audits)
    pd.concat(evidence, ignore_index=True)[["scope", "check", "result"]].to_csv(tables / "history_checks.csv", index=False)
    source_paths = [*key_paths, root / inputs.METRIC_PANEL, labels, *expanded_files, *source_audits,
                    *issuer_panels, *issuer_replays]
    if account_path.is_file():
        source_paths.append(account_path)
    if historical_path:
        source_paths.append(historical_path)
    source_code = [Path(module.__file__) for module in (inputs, peers, comparability_synchrony,
                                                        earnings_synchrony_reliability, feature_recovery, industry_recovery)]
    source_code.append(Path(__file__))
    manifest = dict(base_commit=git_head(), python=platform.python_version(), pandas=pd.__version__,
                    settings={**settings, "window_quarters": 16},
                    code_sha256={p.relative_to(Path.cwd()).as_posix(): inputs.sha256(p) for p in source_code},
                    inputs_sha256={p.as_posix(): inputs.sha256(p) for p in source_paths})
    (local_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(coverage(stages).query('year == "all"').to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--step37", type=Path)
    parser.add_argument("--recovered", type=Path, action="append", default=[])
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--source-audit", type=Path, action="append", default=[])
    parser.add_argument("--issuer-checked-panel", type=Path, action="append", default=[])
    parser.add_argument("--issuer-replay", type=Path, action="append", default=[])
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true", help="Write the PIT universe and history for collection")
    parser.add_argument("--through-coverage", action="store_true", help="Cache the first five benchmark stages")
    parser.add_argument("--report-dir", type=Path, default=Path("outputs") / STAGE)
    parser.add_argument("--local-dir", type=Path, default=Path("private") / STAGE)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    evaluate(args.inputs, args.step37 or args.inputs / BASELINE, args.recovered, args.historical,
             args.labels or args.inputs / LABELS, args.workers, args.report_dir, args.local_dir, args.prepare_only,
             args.source_audit, args.through_coverage, args.issuer_checked_panel, args.issuer_replay)


if __name__ == "__main__":
    main()
