"""Frozen inputs and verified quarterly additions for C peer augmentation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import multi_horizon_abc as mh
from .comparability_synchrony import METRICS as QUARTERLY
from .pre_augmentation_abc_baseline import PERIODS, YEARS, software_versions
from .valuation_core import inputs as data, models
from src.preprocessing.valuation_research_inputs import digest

VINTAGE_KEY = ["corp_code", "ordering_end", "available_on"]
PANEL_COLUMNS = list(dict.fromkeys([
    *data.SIGNAL_KEY, *data.POOL, "split", "close", "pbr_verified", "bps_verified_krw",
    "eligible_key", "finance_pit", "sector_dated", "a_eligible",
]))
SOURCE_FILES = (
    "c_peer_augmentation_analysis.py", "c_peer_augmentation_inputs.py", "c_peer_augmentation_report.py",
    "multi_horizon_abc.py", "pbr_scenario_sample_coverage.py", "comparability_synchrony.py",
    "earnings_synchrony_reliability.py", "relative_valuation_peers.py", "relative_valuation_inputs.py",
    "relative_valuation_outcomes.py", "valuation_core/inputs.py", "valuation_core/models.py",
)


def resolve_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    cutoff = pd.Timestamp(config["observed_through"])
    if (pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize()
            or not mh.START <= cutoff < data.FINAL):
        raise ValueError("observed_through must be a calendar date in 2014–2023")
    if not config["input_version"] or not config["history"] or not config["daily"]:
        raise ValueError("input_version and nonempty history and daily lists are required")
    years = [year for year in YEARS if year <= cutoff.year]
    base = path.resolve().parent
    panel = {(y, name): mh.data_path(base / config["step26"], y, name) for y in years
             for name in ("valuation_pit_panel", "market_features")}
    krx_dir = base / config["krx_dir"]
    krx = {f"krx/{y}": krx_dir / f"krx_bps_pbr_{y}.parquet" for y in years}
    daily = [base / p for p in config["daily"]]
    delist = [base / p for p in config.get("delisted_price_supplement", [])]
    history = [base / p for p in config["history"]]
    fixed = {f"step26/{y}/{name}": p for (y, name), p in panel.items()}
    fixed.update(krx)
    fixed.update({f"daily/{i}": p for i, p in enumerate(daily)})
    fixed.update({f"delisted/{i}": p for i, p in enumerate(delist)})
    return config, cutoff, years, panel, krx_dir, daily, delist, history, fixed


def fingerprint(paths):
    """Fail with an inventory of missing files or unhydrated Git LFS objects."""
    unavailable = []
    for path in paths.values():
        if not path.is_file():
            unavailable.append(f"missing: {path}")
        else:
            with path.open("rb") as stream:
                if stream.read(40).startswith(b"version https://git-lfs.github.com/spec/"):
                    unavailable.append(f"Git LFS pointer: {path}")
    if unavailable:
        raise FileNotFoundError("Required inputs are unavailable:\n" + "\n".join(unavailable))
    return {key: digest(path) for key, path in paths.items()}


def fixed_identity(config, cutoff, fixed_hashes):
    root = Path(__file__).parent
    return dict(input_version=config["input_version"], observed_through=str(cutoff.date()),
                files=fixed_hashes, software=software_versions(), years=list(YEARS),
                split_end_exclusive={p: str(data.SPLIT_END[p].date()) for p in PERIODS},
                rules=models.RULES, horizons={str(h): list(r) for h, r in mh.HORIZONS.items()},
                code={name: digest(root / name) for name in SOURCE_FILES})


def check_daily_scope(paths):
    """Reject final-period daily partitions from footer statistics before reading rows."""
    for path in paths:
        metadata = pq.ParquetFile(path).metadata
        for group in range(metadata.num_row_groups):
            columns = metadata.row_group(group)
            stats = next((columns.column(i).statistics for i in range(columns.num_columns)
                          if columns.column(i).path_in_schema == "dt"), None)
            if stats is None or not stats.has_min_max:
                raise ValueError(f"Daily Parquet requires dt statistics to verify its date range: {path}")
            if pd.Timestamp(stats.max) >= data.FINAL:
                raise ValueError(f"Use a development daily partition ending before 2024: {path}")


def prepare_fixed(paths, years, cutoff, krx_dir, daily, delist):
    check_daily_scope(daily)
    calendar = data.market_calendar(paths, years=years)
    months = mh.completed_month_ends(calendar, cutoff)
    panel = data.load_panel(paths, years=years)
    panel = panel.loc[panel.dt.isin(months.dt)].reset_index(drop=True)
    if panel.empty:
        raise ValueError("No monthly panel rows in the configured observation window")
    for frame in (calendar, months, panel):
        frame["dt"] = frame.dt.astype("datetime64[ns]")
    panel = mh.krx_panel(panel, krx_dir)[PANEL_COLUMNS]
    # B is unavailable for fewer than five eligible peers. Use the full eligible
    # pool for labels so C can enter the evaluation in either vintage.
    anchors = panel.loc[panel.a_eligible & panel.sector_dated]
    labels = data.forward_labels(anchors, calendar, daily, horizons=mh.HORIZONS,
                                 start=mh.START, observed_through=cutoff, purge_splits=True,
                                 diagnose_halts=True)
    if delist and not labels.empty:
        labels = mh.annotate_delistings(labels, delist)
    if labels.duplicated([*data.SIGNAL_KEY, "horizon"]).any():
        raise ValueError("Duplicate security-month horizon label")
    observed = labels.loc[labels[mh.LABEL].notna()]
    limits = pd.Series(data.split(observed.dt), index=observed.index).map(data.SPLIT_END)
    if not (observed.label_end.lt(limits) & observed.label_end.le(cutoff)
            & observed.dt.lt(observed.entry_date) & observed.entry_date.lt(observed.label_end)).all():
        raise ValueError("An observed label crosses the observation or evaluation-period boundary")
    return panel, months, labels


def read_history(paths, cutoff):
    columns = data.VERSION_COLUMNS
    date = ds.field("available_on")
    return data._dates(pd.concat([
        pd.read_parquet(path, columns=columns, filters=(date <= cutoff) | date.is_null())
        for path in paths
    ], ignore_index=True).drop_duplicates())


def add_history(before, additions):
    """Append verified vintages and fill matching vintage fields using sourced values."""
    dated = (additions[VINTAGE_KEY].notna().all(axis=1)
             & additions.version_verified.eq(True)
             & additions.ordering_end.eq(additions.period_end)
             & additions.period_end.dt.is_quarter_end
             & additions.fiscal_quarter.eq(additions.period_end.dt.quarter)
             & additions.period_end.lt(additions.receipt_date)
             & additions.receipt_date.lt(additions.available_on)
             & additions.max_input_available_date.le(additions.available_on)
             & additions.scope.isin(["CFS", "OFS"]) & additions.currency.eq("KRW"))
    finite = np.isfinite(additions[list(QUARTERLY)].to_numpy(float, na_value=np.nan))
    if (not dated.fillna(False).all() or not finite.any(axis=1).all()
            or np.isinf(additions[list(QUARTERLY)].to_numpy(float, na_value=np.nan)).any()):
        raise ValueError("Quarterly additions require verified PIT dates, comparable scope and finite KRW values")

    combined = pd.concat([before, additions], ignore_index=True).drop_duplicates()
    # Keep baseline ambiguities unchanged. Only reconcile keys touched by an addition.
    touched = combined.set_index(VINTAGE_KEY).index.isin(additions.set_index(VINTAGE_KEY).index)
    matching = combined.loc[touched]
    duplicate = matching.duplicated(VINTAGE_KEY, keep=False)
    collisions = matching.loc[duplicate].groupby(VINTAGE_KEY, sort=False, dropna=False)
    metadata = [c for c in data.VERSION_COLUMNS if c not in [*VINTAGE_KEY, *QUARTERLY]]
    if (collisions[metadata].nunique(dropna=False).gt(1).any().any()
            or collisions[list(QUARTERLY)].nunique().gt(1).any().any()):
        raise ValueError("Conflicting quarterly values or provenance at the same PIT vintage")
    merged = collisions.first().reset_index()
    return pd.concat([combined.loc[~touched], matching.loc[~duplicate], merged], ignore_index=True)
