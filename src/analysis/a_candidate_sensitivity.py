"""Measure A-screen sensitivity on the existing development research Parquet."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.quality.financial_followup_evidence import issuer_industry_return, krx_issuer_code
from src.quality.financial_input_linkage import INDUSTRY_KEY, leave_one_out
from src.quality.financial_input_validation import PROCESSED, ROOT, STAGE

LOOKBACK = 120
QUANTILE = 0.95
GROUP = ["dt", "market", "taxonomy_version", "industry_raw"]
KEY = ["dt", "code"]
VINTAGE = ["market", "industry_date", "industry_available_date"]
LABELS = ["taxonomy_version", "industry_raw"]
SCENARIOS = (
    ("baseline", 0, False),
    ("industry_delay_5", 5, False),
    ("industry_delay_20", 20, False),
    ("verified_issuer_only", 0, True),
)


def snapshot_lookup(panel):
    sessions = panel[["dt", "pos"]].drop_duplicates().set_index("dt")["pos"].sort_index()
    if not sessions.index.is_unique:
        raise ValueError("Trading dates must have unique calendar positions")
    vintages = panel[VINTAGE].dropna().drop_duplicates()
    vintages["baseline_pos"] = vintages["industry_available_date"].map(sessions)
    if vintages["baseline_pos"].isna().any() or vintages.duplicated(["market", "baseline_pos"]).any():
        raise ValueError("Each vintage must have a unique baseline trading session per market")
    vintages["baseline_pos"] = vintages["baseline_pos"].astype("int64")
    vintages["same_day_pos"] = sessions.iloc[sessions.index.searchsorted(vintages["industry_date"])].to_numpy()
    keys = [*INDUSTRY_KEY, "industry_date"]
    labels = panel[keys + LABELS].dropna().drop_duplicates()
    if labels.duplicated(keys).any():
        raise ValueError("Conflicting industry labels within a vintage and security")
    return vintages, labels


def relabel(panel, vintages, labels, delay, *, same_day=False):
    """Keep the previous market vintage visible until the delayed next release."""
    effective = vintages["same_day_pos"] if same_day else vintages["baseline_pos"] + delay
    available = vintages[VINTAGE].assign(effective_pos=effective.astype("int64"))
    available = available.sort_values(["effective_pos", "industry_date"]).drop_duplicates(
        ["market", "effective_pos"], keep="last",
    )
    p = panel.drop(columns=LABELS + ["industry_date", "industry_available_date"]).reset_index(drop=True)
    p["_row"] = np.arange(len(p))
    p["pos"] = p["pos"].astype("int64")
    out = pd.merge_asof(
        p.sort_values("pos"), available,
        left_on="pos", right_on="effective_pos", by="market",
    )
    out = out.merge(labels, on=[*INDUSTRY_KEY, "industry_date"], how="left", validate="many_to_one")
    has_industry = out["industry_raw"].notna()
    date_allowed = out["industry_date"].le(out["dt"]) if same_day else out["industry_date"].lt(out["dt"])
    if (has_industry & (~out["effective_pos"].le(out["pos"]) | ~date_allowed)).any():
        raise ValueError("Attempt to use an industry label before its effective session")
    return out.sort_values("_row").drop(columns=["_row", "effective_pos"]).reset_index(drop=True)


def prior_regression_residual(y, market, industry, width=LOOKBACK):
    """OLS on the previous width observations of a continuous run."""
    out = np.full(len(y), np.nan)
    if len(y) <= width:
        return out
    m, i = market, industry
    moments = np.column_stack((y, m, i, m*m, i*i, m*i, m*y, i*y))
    cumulative = np.vstack((np.zeros(moments.shape[1]), moments.cumsum(axis=0)))
    sy, sm, si, smm, sii, smi, smy, siy = (cumulative[width:-1] - cumulative[:-width-1]).T
    a = smm - sm*sm/width
    b = smi - sm*si/width
    d = sii - si*si/width
    u = smy - sm*sy/width
    v = siy - si*sy/width
    det = a*d - b*b
    good = det > 1e-10 * (a+d)**2
    beta_m = np.divide(d*u - b*v, det, out=np.zeros_like(det), where=good)
    beta_i = np.divide(a*v - b*u, det, out=np.zeros_like(det), where=good)
    pred = sy/width + beta_m*(m[width:] - sm/width) + beta_i*(i[width:] - si/width)
    out[width:] = np.where(good, y[width:] - pred, np.nan)
    # Direct least squares handles near-collinearity and preserves the original rank check.
    for k in np.flatnonzero(~good):
        x = np.column_stack((np.ones(width), m[k:k+width], i[k:k+width]))
        coef, _, rank, _ = np.linalg.lstsq(x, y[k:k+width], rcond=None)
        if rank == 3:
            j = k + width
            out[j] = y[j] - (coef[0] + coef[1]*m[j] + coef[2]*i[j])
    return out


def screen(panel, industry_return):
    """Return comparable days and the subset flagged by the past-only A rule."""
    p = panel.assign(industry_return_used=industry_return)
    cols = ["r", "market_index_return", "industry_return_used"]
    p = p.loc[np.isfinite(p[cols]).all(axis=1)].sort_values(["code", "pos"]).reset_index(drop=True)
    boundary = p["pos"].diff().ne(1).fillna(True).to_numpy(bool, copy=True)
    for column in ("code", "spell_id", "isin", "market"):
        boundary |= p[column].ne(p[column].shift()).fillna(True).to_numpy(bool)
    breaks = np.r_[np.flatnonzero(boundary), len(p)]
    sizes = np.diff(breaks)
    residual = np.full(len(p), np.nan)
    threshold = np.full(len(p), np.nan)
    y, market, industry = p[cols].to_numpy(float).T
    for start, end in zip(breaks[:-1][sizes > LOOKBACK], breaks[1:][sizes > LOOKBACK]):
        errors = prior_regression_residual(y[start:end], market[start:end], industry[start:end])
        residual[start:end] = errors
        if end - start > 2 * LOOKBACK:
            threshold[start:end] = (pd.Series(errors).shift().rolling(LOOKBACK, min_periods=LOOKBACK)
                                     .quantile(QUANTILE).to_numpy())
    evaluable = np.isfinite(residual) & np.isfinite(threshold)
    signal = evaluable & (y > 0) & (residual > 0) & (residual >= threshold)
    checked = p.loc[evaluable, KEY + ["market"]].copy()
    checked["is_candidate"] = signal[evaluable]
    events = p.loc[signal, KEY + ["market"]].copy()
    events["abnormal_return"] = residual[signal]
    return checked, events, len(p), int(np.isfinite(residual).sum())


def compare(baseline, other, name, *, market_year=False):
    paired = baseline.merge(other, on=KEY + ["market"], how="outer", validate="one_to_one",
                            suffixes=("_base", "_alternative"))
    sections = [("all", paired)]
    sections.extend((market, group) for market, group in paired.groupby("market"))
    sections.extend((str(year), group) for year, group in paired.groupby(paired["dt"].dt.year))
    if market_year:
        sections.extend((f"{market}/{year}", group)
                        for (market, year), group in paired.groupby(["market", paired["dt"].dt.year]))
    stats = []
    for scope, p in sections:
        base = p["is_candidate_base"].eq(True).fillna(False)
        alternative = p["is_candidate_alternative"].eq(True).fillna(False)
        lost = base & ~alternative
        gained = alternative & ~base
        overlap = (base & alternative).sum()
        union = (base | alternative).sum()
        stats.append(dict(
            scenario=name, scope=scope, baseline_evaluable=int(p["is_candidate_base"].notna().sum()),
            scenario_evaluable=int(p["is_candidate_alternative"].notna().sum()),
            baseline_candidates=int(base.sum()), scenario_candidates=int(alternative.sum()),
            overlap=int(overlap), removed=int(lost.sum()), added=int(gained.sum()),
            removed_not_evaluable=int((lost & p["is_candidate_alternative"].isna()).sum()),
            added_base_not_evaluable=int((gained & p["is_candidate_base"].isna()).sum()),
            baseline_candidate_securities=p.loc[base, "code"].nunique(),
            scenario_candidate_securities=p.loc[alternative, "code"].nunique(),
            retention=float(overlap / base.sum()) if base.any() else np.nan,
            jaccard=float(overlap / union) if union else np.nan,
        ))
    return stats


def run(parquet, output, *, changes_output=None):
    destinations = [output] + ([changes_output] if changes_output else [])
    if any(path.exists() for path in destinations):
        raise FileExistsError("Choose fresh result paths")
    columns = list(dict.fromkeys(KEY + ["pos", *INDUSTRY_KEY, *VINTAGE, *LABELS, "r", "signal_eligible",
        "industry_return", "market_index_return"]))
    full = pd.read_parquet(parquet, columns=columns)
    if (full["dt"].dt.year.lt(2014) | full["dt"].dt.year.gt(2023)).any() or full.duplicated(KEY).any():
        raise ValueError("Expected unique 2014–2023 code/date keys")
    vintages, labels = snapshot_lookup(full)
    p = full.loc[full["signal_eligible"]].reset_index(drop=True)
    del full
    known = krx_issuer_code(p["isin"]).notna()
    baseline_return = p["industry_return"]
    rows = []
    change_tables = []
    for name, delay, issuer in SCENARIOS:
        labels_changed = 0
        if delay:
            relabeled = relabel(p, vintages, labels, delay)
            original = p[LABELS].fillna("")
            labels_changed = int(original.ne(relabeled[LABELS].fillna("")).any(axis=1).sum())
            factor, _ = leave_one_out(relabeled, GROUP, relabeled["signal_eligible"])
        elif issuer:
            factor = issuer_industry_return(p, known)["issuer_industry_return"]
        else:
            factor, _ = leave_one_out(p, GROUP, p["signal_eligible"])
            np.testing.assert_allclose(factor, baseline_return, rtol=0, atol=1e-12, equal_nan=True)
        checked, events, return_rows, regression_rows = screen(p, factor)
        if name == "baseline":
            baseline = checked
        comparisons = compare(baseline, checked, name)
        comparisons[0].update(
            panel_eligible=len(p), issuer_unknown_removed=int((~known).sum()) if issuer else 0,
            industry_labels_changed=labels_changed, rows_with_comparison_returns=return_rows,
            rows_with_regression=regression_rows,
        )
        rows.extend(comparisons)
        if changes_output is not None and name != "baseline":
            x = baseline.merge(checked, on=KEY + ["market"], how="outer", validate="one_to_one",
                               suffixes=("_base", "_alternative"))
            difference = x["is_candidate_base"].eq(True).fillna(False) ^ x["is_candidate_alternative"].eq(True).fillna(False)
            change_tables.append(x.loc[difference].assign(scenario=name))
        if events.duplicated(KEY).any():
            raise ValueError("Candidate security/date keys are not unique")
        print(name, len(events), "candidates", len(checked), "evaluated", flush=True)
    with parquet.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    out = pd.DataFrame(rows)
    out["input_sha256"] = digest
    out["history_sessions"] = LOOKBACK
    out["past_residual_quantile"] = QUANTILE
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, encoding="utf-8-sig", mode="x")
    if changes_output:
        changes_output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(change_tables).sort_values(["scenario", *KEY]).to_csv(
            changes_output, index=False, encoding="utf-8-sig", mode="x",
        )
    return out


def issuer_industry_timing(parquet):
    """Compare vintage dates with a fixed same-issuer exclusion and trading sample."""
    from src.quality.pre_eda_linkage import same_industry_exclude_issuer

    screen_columns = [*KEY, "pos", "market", "isin", "spell_id", "r", "market_index_return"]
    columns = list(dict.fromkeys([
        *screen_columns, *INDUSTRY_KEY, *VINTAGE, *LABELS, "research_issuer_key",
        "documented_issuer_industry_return", "signal_eligible_confirmed_halt", "official_halt_start_confirmed",
    ]))
    full = pd.read_parquet(parquet, columns=columns)
    if not full["dt"].dt.year.between(2014, 2023).all() or full.duplicated(KEY).any():
        raise ValueError("Expected unique 2014–2023 code/date keys")
    vintages, labels = snapshot_lookup(full)
    sessions = full[["dt", "pos"]].drop_duplicates().sort_values("dt")
    next_session = pd.DatetimeIndex(sessions["dt"]).searchsorted(vintages["industry_date"], side="right")
    if not np.array_equal(sessions["pos"].to_numpy()[next_session], vintages["baseline_pos"]):
        raise ValueError("Stored industry availability differs from the next trading session")
    p = full.loc[full["signal_eligible_confirmed_halt"]].reset_index(drop=True)
    del full
    keep = ~p["official_halt_start_confirmed"].fillna(False)
    factor_base = p["documented_issuer_industry_return"]
    excluded_days = p.loc[~keep, "dt"]
    p = p.loc[keep].reset_index(drop=True)
    factor_base = factor_base.loc[keep].reset_index(drop=True).copy()
    eligible = pd.Series(True, index=p.index)
    affected = p.loc[p["dt"].isin(excluded_days)]
    if len(affected):
        benchmark, _, _ = same_industry_exclude_issuer(
            affected, affected["research_issuer_key"], eligible.reindex(affected.index),
        )
        factor_base.loc[affected.index] = benchmark
    prices = p[screen_columns]
    base_checked, base_events, _, _ = screen(prices, factor_base)
    base_excess = p["r"] - factor_base
    rows = []
    for scenario, delay, same_day in [
        ("same_day_diagnostic", 0, True), ("next_session", 0, False),
        ("next_session_plus_5", 5, False), ("next_session_plus_20", 20, False),
    ]:
        if scenario == "next_session":
            checked, events, factor = base_checked, base_events, factor_base
            label_changes = 0
        else:
            relabeled = relabel(p, vintages, labels, delay, same_day=same_day)
            label_changes = int(p[LABELS].fillna("").ne(relabeled[LABELS].fillna("")).any(axis=1).sum())
            factor, _, _ = same_industry_exclude_issuer(relabeled, p["research_issuer_key"], eligible)
            del relabeled
            checked, events, _, _ = screen(prices, factor)
        retained = base_events.merge(events, on=KEY + ["market"], validate="one_to_one", suffixes=("_base", "_case"))
        excess = p["r"] - factor
        paired = np.isfinite(base_excess) & np.isfinite(excess)
        delta = excess.loc[paired] - base_excess.loc[paired]
        residual_delta = retained["abnormal_return_case"] - retained["abnormal_return_base"]
        rows.append({
            "scenario": scenario, "additional_sessions": delay, "eligible_rows": len(p),
            "evaluated_rows": len(checked), "a_candidates": len(events), "retained_a_candidates": len(retained),
            "candidate_retention": len(retained) / len(base_events),
            "changed_industry_label_rows": label_changes, "paired_excess_rows": int(paired.sum()),
            "paired_next_session_excess_mean_bps": 1e4 * base_excess.loc[paired].mean(),
            "paired_scenario_excess_mean_bps": 1e4 * excess.loc[paired].mean(),
            "paired_excess_mean_change_bps": 1e4 * delta.mean(),
            "paired_excess_mean_absolute_change_bps": 1e4 * delta.abs().mean(),
            "paired_excess_absolute_change_p95_bps": 1e4 * delta.abs().quantile(0.95),
            "retained_a_residual_mean_change_bps": 1e4 * residual_delta.mean(),
            "retained_a_residual_mean_absolute_change_bps": 1e4 * residual_delta.abs().mean(),
        })
        print(scenario, len(events), "candidates", len(retained), "retained", flush=True)
    with parquet.open("rb") as stream:
        return pd.DataFrame(rows).assign(input_sha256=hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=ROOT / PROCESSED / STAGE / "research_input.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--changes-output", type=Path)
    parser.add_argument("--issuer-industry-timing", action="store_true")
    args = parser.parse_args()
    if args.issuer_industry_timing:
        if args.changes_output or args.output.exists():
            parser.error("Choose a fresh aggregate output for --issuer-industry-timing")
        result = issuer_industry_timing(args.parquet)
        result.to_csv(args.output, index=False, encoding="utf-8-sig", mode="x")
    else:
        run(args.parquet, args.output, changes_output=args.changes_output)
