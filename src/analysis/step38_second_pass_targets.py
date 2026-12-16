"""Audit STEP 38 acquisition priorities on the unchanged 16-quarter windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import _quarter_matrix, scoped_calendar_versions
from src.analysis.earnings_synchrony_recovery import BASELINE, CONFIG, EXIT_TARGETS, KEYS, STAGE, fixed_sample, step36_inputs
from src.analysis.relative_rim_validation import inputs, peers
from src.analysis.step38_financial_features import apply_additions
from src.preprocessing.earnings_history_historical import FIRST, LAST, TARGET_COLUMNS, VERSION_COLUMNS

THRESHOLDS = (13, 12, 11, 10)
GROUP = ["market", "taxonomy_version", "industry_raw"]
QUARTER_KEY = TARGET_COLUMNS[:4]
COHORTS = ("fixed", "expanded", "delisted")


def phase_one_inputs(root, evidence, historical, lag_days):
    """Restore the published inputs including actual issuer and feature patches."""
    _, original, panel, _ = fixed_sample(root, root / BASELINE)
    fixed, sample, delisted_quarters, spells, *_ = step36_inputs(root, original, panel, lag_days)
    links = pd.read_parquet(evidence / "issuer_link_evidence.parquet", columns=[*KEYS, "corp_code"])
    sample = sample.merge(links, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_link"))
    sample["corp_code"] = sample.corp_code.fillna(sample.pop("corp_code_link"))
    features = pd.read_parquet(evidence / "financial_feature_evidence.parquet")
    sample, _ = apply_additions(sample, dict(tuple(features.groupby("feature", observed=True))))
    sample = sample.merge(fixed[KEYS].assign(fixed=True), on=KEYS, how="left", validate="one_to_one")
    sample["fixed"] = sample.fixed.eq(True)
    spell_key = ["market", "code", "isin", "listing_date"]
    exits = pd.read_csv(EXIT_TARGETS, usecols=[*spell_key, "delisting_date"], dtype={"code": str})
    for col in ("listing_date", "delisting_date"):
        exits[col] = pd.to_datetime(exits[col]).astype("datetime64[ns]")
    dated = spells[KEYS + ["isin", "listing_date"]].merge(exits, on=spell_key, how="left", validate="many_to_one")
    sample = sample.merge(dated.loc[dated.dt.lt(dated.delisting_date), KEYS].assign(delisted=True),
                          on=KEYS, how="left", validate="one_to_one")
    sample["delisted"] = sample.delisted.eq(True)
    history = pd.read_parquet(evidence / "pre_collection_history.parquet")
    history = inputs.add_scoped_versions(history, pd.read_parquet(historical), "historical_dart")
    history = inputs.add_scoped_versions(history, delisted_quarters, "STEP36_delisted")
    return sample, history


def plan_month(history, sample, *, min_known=min(THRESHOLDS), earliest=FIRST, version_policy="direct_first"):
    """Find mismatched slots for each coherent same-scope trajectory at this signal date."""
    day = sample.dt.iat[0]
    issuers = pd.Index(sample.corp_code.unique())
    selected, anchors = scoped_calendar_versions(history, issuers, day, day.to_period("Q-DEC") - 1,
                                                 "operating_income_q", version_policy=version_policy)
    aligned = anchors.where(anchors.dt.is_quarter_end).dt.to_period("Q-DEC")
    if aligned.isna().all():
        return pd.DataFrame(columns=[*QUARTER_KEY, "dt", "missing", "early_only"]), anchors, np.zeros(len(issuers), bool)
    quarters = pd.period_range(aligned.min() - 15, aligned.max(), freq="Q-DEC")
    endpoints = quarters.get_indexer(aligned)
    positions = np.maximum(endpoints[:, None] - np.arange(15, -1, -1), 0)
    calendar_quarters = quarters.quarter.to_numpy()[positions]
    period_ends = quarters.to_timestamp(how="end").normalize().to_numpy()[positions]
    old = period_ends <= LAST.to_datetime64()
    in_range = np.ones(period_ends.shape, dtype=bool) if earliest is None else period_ends >= earliest.to_datetime64()
    complete = np.zeros(len(issuers), bool)
    from_scopes = []
    for scope in ("CFS", "OFS"):
        fiscal = _quarter_matrix(selected.loc[selected.scope.eq(scope)], "fiscal_quarter", issuers, quarters)
        fiscal = np.take_along_axis(fiscal.to_numpy(float, na_value=np.nan), positions, axis=1)
        present = np.isfinite(fiscal)
        phase = (fiscal - calendar_quarters) % 4
        low = np.min(phase, axis=1, where=present, initial=np.inf)
        high = np.max(phase, axis=1, where=present, initial=-np.inf)
        coherent = (endpoints >= 0) & (low == high)
        missing = 16 - present.sum(axis=1)
        complete |= coherent & (missing == 0)
        near = coherent & (missing > 0) & (missing <= 16 - min_known) & (present | in_range).all(axis=1)
        issuer_position, quarter_position = np.nonzero(near[:, None] & ~present)
        offsets = low[issuer_position].astype(int)
        from_scopes.append(pd.DataFrame({
            "corp_code": issuers.take(issuer_position), "scope": scope,
            "period_end": period_ends[issuer_position, quarter_position],
            "fiscal_quarter": (calendar_quarters[issuer_position, quarter_position] + offsets - 1) % 4 + 1,
            "dt": day, "missing": missing[issuer_position], "early_only": (present | old).all(axis=1)[issuer_position],
            "_position": issuer_position,
        }))
    requirements = pd.concat(from_scopes, ignore_index=True)
    requirements = requirements.loc[~complete[requirements.pop("_position").to_numpy(int)]]
    return requirements, anchors, complete


def plan_windows(sample, history):
    eligible = (sample.corp_code.notna() & sample.industry_timing_ok.eq(True)
                & sample[GROUP].notna().all(axis=1) & sample.close.gt(0) & sample.bps_krw.gt(0))
    active = sample.loc[eligible].copy()
    active["corp_code"] = active.corp_code.astype("string")
    active["features_present"] = np.isfinite(active[list(peers.FEATURES)].to_numpy(float)).all(axis=1)
    sizes = active.groupby(["dt", *GROUP], observed=True).corp_code.transform("size")
    active = active.loc[sizes.ge(6)]
    cols = [*VERSION_COLUMNS, *(c for c in ("recovery_only", "is_comparative", "invalid_from") if c in history)]
    history = history.loc[history.corp_code.isin(active.corp_code), cols].copy()
    history["corp_code"] = history.corp_code.astype("string")
    all_requirements, all_windows = [], []
    for _, group in active.groupby("dt", sort=True):
        requirements, anchors, complete = plan_month(history, group)
        group = group.copy()
        group["anchor"] = group.corp_code.map(anchors)
        group["complete"] = group.corp_code.map(pd.Series(complete, index=anchors.index)).eq(True)
        cohort = group.groupby("corp_code", observed=True).agg(
            security_months=("code", "size"), delisted_signal_months=("delisted", "sum"), fixed_signal_months=("fixed", "sum"))
        all_requirements.append(requirements.merge(cohort, left_on="corp_code", right_index=True, validate="many_to_one"))
        for name, period in (("early_only", requirements.loc[requirements.early_only.eq(True)]), ("all", requirements)):
            group[name] = group.corp_code.map(period.groupby("corp_code", observed=True).missing.min())
        all_windows.append(group[[*KEYS, *[c for c in GROUP if c not in KEYS], "anchor", "fixed", "delisted",
                                  "complete", "features_present", "early_only", "all"]])
    return pd.concat(all_requirements, ignore_index=True), pd.concat(all_windows, ignore_index=True)


def summarize(requirements, windows, baseline, settings):
    rows = []
    windows = windows.merge(baseline[KEYS + [peers.SIGNALS[model] for model in ("synchrony", "combined")]]
                            if hasattr(peers, "SIGNALS") else baseline, on=KEYS, how="left", validate="one_to_one")
    for scope, group in (("fixed", windows.loc[windows.fixed]), ("expanded", windows), ("delisted", windows)):
        display = group.delisted if scope == "delisted" else pd.Series(True, index=group.index)
        scope_requests = requirements
        if scope != "expanded":
            scope_requests = requirements.loc[requirements[f"{'fixed' if scope == 'fixed' else 'delisted'}_signal_months"].gt(0)]
        for span in ("early_only", "all"):
            span_requests = scope_requests.loc[scope_requests.early_only] if span == "early_only" else scope_requests
            for minimum in THRESHOLDS:
                admitted = group[span].le(16 - minimum)
                ready = group.complete | admitted
                groups = [group[col] for col in ["dt", *GROUP, "anchor"]]
                ready_peers = ready.groupby(groups, observed=True).transform("sum")
                financial = ready & group.features_present
                financial_peers = financial.groupby(groups, observed=True).transform("sum")
                request = span_requests.loc[span_requests.missing.le(16 - minimum)]
                m3 = ready & ready_peers.gt(settings["min_peers"])
                m4 = financial & financial_peers.gt(settings["min_peers"])
                row = dict(scope=scope, span=span, min_known=minimum,
                           target_issuers=request.corp_code.nunique(),
                           target_quarter_scopes=len(request[QUARTER_KEY].drop_duplicates()),
                           target_company_quarters=len(request[["corp_code", "period_end"]].drop_duplicates()),
                           target_company_quarters_2014_plus=len(request.loc[request.period_end.gt(LAST),
                                                                             ["corp_code", "period_end"]].drop_duplicates()),
                           potential_16q_new_rows=int((admitted & display).sum()),
                           potential_16q_and_peer_m3_new_rows=int((admitted & display & m3).sum()),
                           potential_16q_and_peer_m4_new_rows=int((admitted & display & m4).sum()))
                if scope == "fixed":
                    row["m3_missing_with_possible_peers"] = int((m3 & group.relval_synchrony_undervaluation.isna()).sum())
                    row["m4_missing_with_possible_peers"] = int((m4 & group.relval_combined_undervaluation.isna()).sum())
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("private/step38_inputs"))
    parser.add_argument("--phase-one", type=Path, default=Path("private") / STAGE / "verified_analysis")
    parser.add_argument("--historical", type=Path, default=Path("private/step38_historical/historical_versions.parquet"))
    parser.add_argument("--out", type=Path, default=Path("private/step38_second_pass"))
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text(encoding="utf8"))
    sample, history = phase_one_inputs(args.inputs, args.phase_one, args.historical, settings["industry_extra_lag_days"])
    args.out.mkdir(parents=True, exist_ok=True)
    requirements, windows = plan_windows(sample, history)
    baseline = pd.read_parquet(args.phase_one / "company_month_diagnostics.parquet",
                               columns=[*KEYS, "relval_synchrony_undervaluation", "relval_combined_undervaluation"])
    table = summarize(requirements, windows, baseline, settings)
    table.to_csv(args.out / "target_summary.csv", index=False)
    counts = requirements.assign(early_missing=requirements.missing.where(requirements.early_only))
    targets = counts.groupby(QUARTER_KEY, as_index=False, observed=True).agg(
        first_needed_on=("dt", "min"), last_needed_on=("dt", "max"), signal_months=("dt", "size"),
        security_months=("security_months", "sum"), nearest_missing_quarters=("missing", "min"),
        nearest_early_only_missing=("early_missing", "min"), delisted_signal_months=("delisted_signal_months", "sum"),
    )
    targets.sort_values(["nearest_missing_quarters", "security_months", "first_needed_on"],
                        ascending=[True, False, True]).to_parquet(args.out / "quarter_targets.parquet", index=False)
    counts.to_parquet(args.out / "requirement_months.parquet", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
