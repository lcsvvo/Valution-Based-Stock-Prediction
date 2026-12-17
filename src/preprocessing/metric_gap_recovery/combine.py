"""Combine the ROE, debt-ratio and ROA recoveries into one monthly panel and coverage tables.

Run after roe.py, debt.py and roa.py:
    python -m src.preprocessing.metric_gap_recovery.combine
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ..final_financial_metric_recovery import common_sample

BASELINE = Path("data/processed/30_integrated_financial_features/opendart_statement_scope_final")
STAGE = Path("data/processed/32_metric_gap_recovery")
TABLES = Path("outputs/32_metric_gap_recovery/tables")
KEY = ["dt", "code"]
MAX_FILING_AGE_MONTHS = 6  # regular disclosure cadence; existing panel values sit within this at the 99th percentile
METRICS = {  # final column -> (source file, source column, baseline panel column)
    "roe_verified_ratio": ("roe/roe_panel.parquet", "roe_verified_ratio_filled", "roe_verified_ratio"),
    "debt_to_equity": ("debt/debt_panel.parquet", "debt_to_equity_recovered", "debt_to_equity"),
    "roa_operating_ttm_review": ("roa/roa_panel.parquet", "roa_research", "roa_operating_ttm_review"),
}
EXTRA = {  # separately defined variants and lineage kept next to the headline values
    "roe/roe_panel.parquet": {"roe_verified_ratio_filled_extended": "roe_extended", "roe_tier": "roe_tier",
                              "roe_definition": "roe_definition", "issuer_timing_ok": "roe_issuer_timing_ok",
                              "rcept_no": "roe_rcept_no", "available_on": "roe_available_on",
                              "roe_numerator_ttm": "roe_numerator_ttm", "opening_equity": "roe_opening_equity",
                              "closing_equity": "roe_closing_equity", "scope_used": "roe_scope"},
    "debt/debt_panel.parquet": {"method": "debt_method", "capital_impairment": "capital_impairment",
                                "rcept_no": "debt_rcept_no", "available_on": "debt_available_on",
                                "liabilities": "total_liabilities", "equity": "total_equity", "scope": "debt_scope"},
    "roa/roa_panel.parquet": {"roa_research_source": "roa_source", "roa_ending_assets": "roa_ending_assets",
                              "roa_average_prior_year_end": "roa_average_prior_year_end",
                              "roa_net_income_average_assets": "roa_net_income_average_assets",
                              "roa_net_income_ending_assets": "roa_net_income_ending_assets",
                              "rcept_no": "roa_rcept_no", "available_on": "roa_available_on",
                              "missing_cause": "roa_missing_cause"},
}


def baseline_panel(columns):
    files = sorted(glob.glob(str(BASELINE / "*" / "year=*" / "valuation_pit_panel.parquet")))
    frame = pd.concat([pd.read_parquet(path, columns=columns) for path in files], ignore_index=True)
    return frame[frame.observed_eligible.eq(True)].reset_index(drop=True)


def combine():
    base = baseline_panel(None)
    out = base[KEY].copy()
    for target, (path, column, original) in METRICS.items():
        part = pd.read_parquet(STAGE / path)
        if part.duplicated(KEY).any() or len(part) != len(base):
            raise ValueError(f"{path} is not one row per eligible firm-month")
        merged = base[KEY + [original]].merge(part[KEY + [column]], on=KEY, how="left", validate="one_to_one")
        kept = merged[original].notna()
        if not np.allclose(merged.loc[kept, original], merged.loc[kept, column], rtol=1e-9, equal_nan=False):
            raise ValueError(f"{target}: an existing valid value changed")
        out[f"{target}_before"] = merged[original].to_numpy()
        age = part[KEY + ["period_end"]].merge(base[KEY], on=KEY, how="right").period_end
        age = pd.to_datetime(age)
        months = (base.dt.dt.year - age.dt.year) * 12 + (base.dt.dt.month - age.dt.month)
        stale = merged[original].isna() & merged[column].notna() & months.gt(MAX_FILING_AGE_MONTHS).to_numpy()
        out[target] = merged[column].where(~stale).to_numpy()
        out[f"{target}_stale_dropped"] = stale.to_numpy()
        names = EXTRA[path]
        out = out.merge(part[KEY + list(names)].rename(columns=names), on=KEY, how="left", validate="one_to_one")
    for prefix in ("roe", "debt", "roa"):
        bad = pd.to_datetime(out[f"{prefix}_available_on"]).gt(out.dt)
        if bad.any():
            raise ValueError(f"{prefix}: {int(bad.sum())} rows use a filing not yet available")
    return base, out


def coverage(out):
    rows = []
    year = out.dt.dt.year
    for metric in METRICS:
        for scope, mask in [("all", pd.Series(True, index=out.index))] + [
                (str(y), year.eq(y)) for y in sorted(year.unique())]:
            before, after = out.loc[mask, f"{metric}_before"].isna(), out.loc[mask, metric].isna()
            rows.append(dict(metric=metric, scope=scope, sample=int(mask.sum()), missing_before=int(before.sum()),
                             missing_after=int(after.sum()), recovered=int((before & ~after).sum()),
                             missing_before_pct=round(100 * before.mean(), 2),
                             missing_after_pct=round(100 * after.mean(), 2)))
    return pd.DataFrame(rows)


def vqm_sample(base, out):
    """Re-run the PR #103 common-sample count with the recovered ROE, debt ratio and ROA."""
    rows = []
    after = base.copy()
    for metric in METRICS:
        after[metric] = out[metric].to_numpy()
    for stage, frame in (("before", base), ("after", after)):
        for phase, mask in (("all", pd.Series(True, index=frame.index)),
                            ("development", frame.dt.dt.year.le(2023)), ("evaluation", frame.dt.dt.year.ge(2024))):
            rows.append(dict(stage=stage, phase=phase, **common_sample(frame.loc[mask])))
        three = frame[list(METRICS)].notna().all(axis=1)
        rows[-3]["three_metrics"] = int(three.sum())
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    base, out = combine()
    (STAGE / "final").mkdir(parents=True, exist_ok=True)
    out.to_parquet(STAGE / "final" / "metric_panel.parquet", index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = coverage(out)
    table.to_csv(TABLES / "coverage.csv", index=False, encoding="utf-8-sig")
    vqm_sample(base, out).to_csv(TABLES / "vqm_common_sample.csv", index=False, encoding="utf-8-sig")
    print(table[table.scope.eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
