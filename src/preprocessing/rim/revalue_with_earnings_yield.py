"""Recalculate STEP 31 ERP and RIM from the STEP 32 signed E/P supplement."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import erp
from .cost_of_equity import compute_ke, primary_erp
from .rim import compute_rim
from .run_rim_inputs import KEYS

SUPPLEMENT = Path("data/processed/32_metric_gap_recovery/final/earnings_yield_panel_2014_supplement.parquet")
PREVIOUS = erp.OUT_DATA / "rim_valuation_monthly.parquet"
OUTPUT = erp.OUT_DATA / "ep_recovery"
TABLE = erp.OUT_TABLES / "rim_ep_recovery_summary.csv"
BETA = [*KEYS, "beta_own_index", "beta_kospi_scale", "beta_source",
        "beta_raw", "beta_negative_raw", "beta_low_obs"]
VALUE_COLUMNS = ("fair_value_nogrowth", "fair_value_persist", "fair_value_growth")
MAX_AGE_MONTHS = 6


def attach_supplement(panel, supplement):
    key = pd.MultiIndex.from_frame(panel[KEYS])
    saved = supplement.set_index(KEYS)
    if key.has_duplicates or saved.index.has_duplicates or len(key) != len(saved) or not key.isin(saved.index).all():
        raise ValueError("E/P supplement and ERP must use the same security-month sample")
    saved = saved.reindex(key).reset_index(drop=True)
    out = panel.reset_index(drop=True).copy()
    ep = saved.earnings_yield_ttm
    extra = saved.earnings_yield_ttm_before.isna() & ep.notna()
    receipt = pd.to_datetime(saved.ep_rcept_no.str[:8], format="%Y%m%d", errors="coerce")
    age = (out.dt.dt.year - saved.ep_period_end.dt.year) * 12 + out.dt.dt.month - saved.ep_period_end.dt.month
    cap = saved.ep_market_cap_krw.fillna(out.market_cap_krw)
    safe = (
        saved.ep_available_on.le(out.dt) & receipt.lt(saved.ep_available_on)
        & saved.ep_period_end.lt(receipt) & age.between(0, MAX_AGE_MONTHS)
        & np.isfinite(ep) & np.isfinite(cap) & cap.gt(0)
        & np.isclose(ep, saved.ep_ttm_net_income_krw.div(cap), rtol=1e-12, atol=0)
    )
    if (extra & ~safe).any():
        raise ValueError("A recovered E/P is missing valid point-in-time evidence or does not reconcile")
    use = extra & out.earnings_yield_ttm.isna()
    out["earnings_yield_ttm"] = out.earnings_yield_ttm.where(~use, ep)
    out["ey_uses_issuer_cap"] = use & cap.gt(out.market_cap_krw)
    out["step32_ep_used"] = use
    return out


def revalue(previous, new_erp):
    ke = compute_ke(previous[BETA], new_erp)
    ke_columns = [col for col in ke if col not in BETA]
    valuation = previous.drop(columns=ke_columns).merge(
        ke[KEYS + ke_columns], on=KEYS, how="left", validate="one_to_one"
    )
    valuation["rim_ready"] = (
        valuation.ke.gt(0) & valuation.bps_krw.gt(0) & valuation.close.gt(0) & valuation.roe.notna()
    )
    return compute_rim(valuation, "roe", g=valuation.growth_g)


def summary(previous, valuation, panel, old_erp, new_erp):
    rows = []
    old_primary, new_primary = (primary_erp(e) for e in (old_erp, new_erp))
    year = valuation.dt.dt.year
    for scope, mask in (("all", year.notna()), ("2014", year.eq(2014))):
        old, new = previous.loc[mask], valuation.loc[mask]
        days = new.dt.unique()
        for metric in ("ke", *VALUE_COLUMNS):
            paired = old[metric].notna() & new[metric].notna()
            delta = new.loc[paired, metric] - old.loc[paired, metric]
            rows.append(dict(scope=scope, metric=metric, sample=len(new),
                             available_before=int(old[metric].count()), available_after=int(new[metric].count()),
                             paired_change_median=delta.median(), before_median=old[metric].median(),
                             after_median=new[metric].median()))
        for market in erp.SCOPES:
            a, b = (x.loc[x.market_scope.eq(market) & x.dt.isin(days)].set_index("dt").erp
                    for x in (old_primary, new_primary))
            rows.append(dict(scope=scope, metric=f"erp_{market}", sample=len(b),
                             available_before=int(a.count()), available_after=int(b.count()),
                             paired_change_median=(b - a).median(), before_median=a.median(),
                             after_median=b.median()))
        ep_rows = panel.loc[panel.dt.isin(days)]
        rows.append(dict(scope=scope, metric="step32_ep_used", sample=len(ep_rows),
                         available_before=0, available_after=int(ep_rows.step32_ep_used.sum())))
        rows.append(dict(scope=scope, metric="step32_ep_uses_issuer_cap", sample=len(ep_rows),
                         available_before=0, available_after=int(ep_rows.ey_uses_issuer_cap.sum())))
    return pd.DataFrame(rows)


def write_panel(panel, output, inputs):
    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs_sha256": {},
    }
    for path in inputs:
        with path.open("rb") as stream:
            provenance["inputs_sha256"][str(path)] = file_digest(stream, "sha256").hexdigest()
    frame = pa.Table.from_pandas(panel, preserve_index=False)
    metadata = {**frame.schema.metadata, b"rim_earnings_yield_recovery": json.dumps(provenance).encode()}
    pq.write_table(frame.replace_schema_metadata(metadata), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-panel", type=Path, default=SUPPLEMENT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--table", type=Path, default=TABLE)
    args = parser.parse_args()
    if args.out.resolve() == erp.OUT_DATA.resolve():
        parser.error("Use an output folder separate from the STEP 31 input directory")

    panel = attach_supplement(erp.load_panel(), pd.read_parquet(args.ep_panel))
    idx = erp.load_indices()
    hist = erp.load_earnings_history(calendar=idx.index)
    updated = erp.build_erp(panel, idx, erp.load_risk_free(), erp.load_dividends(), hist)
    previous = pd.read_parquet(PREVIOUS)
    old_erp_file = erp.OUT_DATA / "erp_monthly.parquet"
    old_erp = pd.read_parquet(old_erp_file)
    valuation = revalue(previous, updated)
    old_rows = pd.MultiIndex.from_frame(previous[KEYS])
    panel_rows = pd.MultiIndex.from_frame(panel[KEYS])
    if old_rows.has_duplicates or len(old_rows) != len(panel_rows) or not old_rows.isin(panel_rows).all():
        raise ValueError("Existing RIM and the updated ERP must use the same security-month sample")
    result = summary(previous, valuation, panel, old_erp, updated)

    args.out.mkdir(parents=True, exist_ok=True)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    sources = [args.ep_panel, PREVIOUS, old_erp_file, erp.INDEX_PATH, erp.RF_PATH, erp.DIVIDEND_PATH,
               erp.OUT_DATA / "earnings_history.parquet", erp.OUT_DATA / "earnings_2013q3.parquet",
               Path(__file__), Path(erp.__file__), *sorted(erp.ROOT.glob(erp.PANEL_GLOB))]
    updated.to_parquet(args.out / "erp_monthly.parquet", index=False)
    write_panel(valuation, args.out / "rim_valuation_monthly.parquet", sources)
    result.to_csv(args.table, index=False, encoding="utf-8-sig")
    print(result.loc[result.metric.isin(["step32_ep_used", "erp_KOSPI", "ke", *VALUE_COLUMNS])].to_string(index=False))


if __name__ == "__main__":
    main()
