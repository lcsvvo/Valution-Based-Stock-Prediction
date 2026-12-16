"""Convert the quarterly collection output into PIT history rows for the A·B·C analysis.

The collector writes one row per metric. The analysis reads one row per filing vintage with
``revenue_q`` and ``operating_income_q`` columns. This module pivots the collector output and
merges it into the baseline history with the PR #110 rules (``add_history``).
"""

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.comparability_synchrony import VERSION_COLUMNS

QUARTERLY = ["revenue_q", "operating_income_q"]
KEY = ["corp_code", "rcept_no", "scope", "period_end", "fiscal_quarter", "receipt_date", "available_on",
       "currency", "max_input_available_on"]


def version_rows(path, *, scoped_history=False):
    """Pivot collector rows (one per metric) to one row per filing vintage."""
    rows = pd.read_parquet(path)
    # Rows copied from the STEP 26 panel are already in the baseline history.
    rows = rows.loc[rows.metric.isin(QUARTERLY) & rows.source.ne("step26_panel")]
    if scoped_history:
        cells = [*KEY, "metric"]
        rows = rows.drop_duplicates([*cells, "amount_krw"]).drop_duplicates(cells, keep=False)
    wide = rows.pivot_table(index=KEY, columns="metric", values="amount_krw", aggfunc="first").reset_index()
    wide = wide.reindex(columns=[*KEY, *QUARTERLY])
    wide = wide.assign(ordering_end=wide.period_end, version_verified=True,
                       max_input_available_date=wide.max_input_available_on)
    for field in ("ordering_end", "period_end", "receipt_date", "available_on", "max_input_available_date"):
        wide[field] = pd.to_datetime(wide[field])
    for field in ("corp_code", "rcept_no"):
        wide[field] = wide[field].astype("string")
    if scoped_history:
        return wide[["rcept_no", *VERSION_COLUMNS]].reset_index(drop=True)
    # The C peer rule compares calendar quarters, so non-December fiscal years are left out as in PR #110.
    wide = wide.loc[wide.period_end.dt.is_quarter_end & wide.fiscal_quarter.eq(wide.period_end.dt.quarter)]
    # One vintage per company, quarter and availability date: prefer consolidated statements.
    wide = wide.sort_values(["corp_code", "ordering_end", "available_on", "scope"])
    wide = wide.drop_duplicates(["corp_code", "ordering_end", "available_on"], keep="first")
    return wide[VERSION_COLUMNS].reset_index(drop=True)


def combined_history(history_paths, addition_paths, cutoff):
    from src.analysis import c_peer_augmentation_inputs as inputs

    before = inputs.read_history(history_paths, cutoff)
    added = pd.concat([version_rows(path) for path in addition_paths], ignore_index=True)
    added = added.loc[added.available_on.le(cutoff)]
    # Baseline vintages win. A vintage the baseline already has only fills its blank quarterly values,
    # and only when the scope and receipt date agree; its provenance stays as in the baseline.
    key = inputs.VINTAGE_KEY
    meta = [c for c in VERSION_COLUMNS if c not in [*key, *QUARTERLY]]
    base = before.drop_duplicates(key, keep=False).set_index(key)
    added = added.set_index(key)
    shared = added.index.isin(base.index)
    fresh = added.loc[~shared & ~added.index.isin(before.set_index(key).index)]
    fill = added.loc[shared]
    ref = base.loc[fill.index]
    # A baseline vintage with no quarterly values (STEP 33 timing rows for delisted firms, scope blank)
    # carries no amount to conflict with: the collected vintage of the same receipt replaces it.
    empty = ref[QUARTERLY].isna().all(axis=1) & fill.receipt_date.eq(ref.receipt_date)
    replace = fill.loc[empty]
    before = before.loc[~before.set_index(key).index.isin(replace.index)]
    fresh = pd.concat([fresh, replace])
    fill, ref = fill.loc[~empty], ref.loc[~empty]
    agree = fill.scope.eq(ref.scope) & fill.receipt_date.eq(ref.receipt_date)
    fill, ref = fill.loc[agree], ref.loc[agree]
    fill = fill.assign(**{c: ref[c] for c in meta})
    for c in QUARTERLY:
        fill[c] = ref[c].where(ref[c].notna(), fill[c])
    fill = fill.loc[(ref[QUARTERLY].isna() & fill[QUARTERLY].notna()).any(axis=1)]
    added = pd.concat([fresh, fill]).reset_index()[VERSION_COLUMNS]
    # Keep only vintages that pass the PR #110 PIT checks (some baseline vintages are unverified).
    added = added.loc[added.version_verified.eq(True).fillna(False)
                      & added.ordering_end.eq(added.period_end) & added.period_end.dt.is_quarter_end
                      & added.fiscal_quarter.eq(added.period_end.dt.quarter)
                      & added.period_end.lt(added.receipt_date) & added.receipt_date.lt(added.available_on)
                      & added.max_input_available_date.le(added.available_on)
                      & added.scope.isin(["CFS", "OFS"]) & added.currency.eq("KRW")]
    return inputs.add_history(before, added), len(before) + len(replace), len(added)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--additions", type=Path, nargs="+", required=True)
    parser.add_argument("--observed-through", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    history, before, added = combined_history(args.history, args.additions, pd.Timestamp(args.observed_through))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(args.output, index=False)
    print(f"baseline {before:,} + additions {added:,} -> {len(history):,} rows")


if __name__ == "__main__":
    main()
