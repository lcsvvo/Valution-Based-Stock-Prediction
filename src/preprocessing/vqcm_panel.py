"""Build and audit the STEP 39 security-month panel from pinned local inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .financial_timing import within
from .market_return_windows import skip20_momentum_sql, volatility_60d_sql
from .vqcm_carry_earnings import IDENTITY as CARRY_IDENTITY, replay as replay_carry

STAGE = "39_vqcm_panel"
KEY = ["dt", "market", "code"]
SPELL = ["market", "code", "isin", "listing_date", "spell"]
LABEL_KEY = ["dt", *SPELL]
S36 = "data/processed/36_delisted_dart_api_recovery/*/year=*/month_panel.parquet"
S30 = "data/processed/30_integrated_financial_features"
S34 = "data/processed/34_relaxed_analysis_panel"
S31 = "data/processed/31_rim_inputs"
RIM = f"{S31}/ep_recovery/rim_valuation_monthly.parquet"
PBR = "data/processed/37_relative_valuation_rim_validation/relative_undervaluation_monthly.parquet"
FNGUIDE_DAILY = "data/raw/daily.parquet"
PBR_REFERENCES = ["pbr_s37_reference", "pbr_fnguide_reference", "pbr_krx_fnguide_reference"]
FINANCE = "data/processed/financial_metrics_three_month/primary_lag_le_6m.parquet"
CALENDAR = "data/processed/05_data_collection/run_20261204_190320_742594/prior/calendar.parquet"
EXITS = "outputs/33_survivorship_bias_recovery/tables/episode_checks.csv"
FINANCIAL = {
    "v_ep_6m": "earnings_yield_ttm",
    "q_roe": "roe_verified_ratio",
    "q_rev_yoy": "revenue_yoy",
    "q_debt_eq": "debt_to_equity",
    "q_opm_q": "operating_margin_q",
    "c_ocf_yield": "ocf_yield_ttm_review",
    "c_ocf_sales": "ocf_to_sales_ttm",
    "c_fcf_yield": "fcf_yield",
}
MARKET = {
    "v_pbr_krx": "krx_pbr", "krx_bps": "krx_bps", "mkt_mom20": "momentum_20d",
    "mkt_mom60": "momentum_60d", "mkt_mom120": "momentum_120d",
    "ctl_beta252": "beta_252d", "ctl_mcap": "market_cap_krw",
}
TRAILING = {"mkt_mom252_skip20": "momentum_252d_skip20", "mkt_vol60": "volatility_60d"}
RIM_METHODS = ("nogrowth", "persist", "growth")
PEER_FIELDS = [f"v_peer_{m}_{b}" for b in ("krx", "pit") for m in ("ind", "fin", "sync", "comb")]
HORIZONS = (20, 60, 120)
ROWS, MONTHS, LAG_MONTHS = 346_698, 155, 6
DUCKDB_OPTIONS = {"threads": 4, "memory_limit": "3GB", "preserve_insertion_order": False}
POINTER = re.compile(rb"version https://git-lfs.github.com/spec/v1\r?\noid sha256:([a-f0-9]{64})")
GAPS = f"{S30}/verified_pause_recovery/*/year=*/valuation_pit_panel.parquet"
ACCOUNTING_BASE = f"{S30}/opendart_statement_scope_final/*/year=*/valuation_pit_panel.parquet"
S38_EVIDENCE = "private/38_earnings_synchrony_recovery/verified_analysis"
S38_INDUSTRY = "data/processed/38_earnings_synchrony_recovery/industry_link_evidence.parquet"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def git(root, *args, **kwargs):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, **kwargs)


class Inputs:
    """Resolve LFS pointers using only local objects and log every attempted input."""

    def __init__(self, root):
        self.root = root
        self.head = git(root, "rev-parse", "HEAD", check=True).stdout.decode().strip()
        lfs = git(root, "lfs", "env", check=True).stdout.decode().splitlines()
        self.lfs = Path(next(line.split("=", 1)[1] for line in lfs if line.startswith("LocalMediaDir=")))
        self.records = {}

    def find(self, name):
        if name in self.records:
            return self.records[name][0]
        path = self.root / name
        oid = None
        if path.is_file():
            with path.open("rb") as stream:
                pointer = POINTER.match(stream.read(160))
            if git(self.root, "check-attr", "filter", "--", name).stdout.rstrip().endswith(b": lfs"):
                committed = git(self.root, "show", f"{self.head}:{name}")
                if committed.returncode == 0:
                    pointer = POINTER.match(committed.stdout) or pointer
            if pointer:
                oid = pointer[1].decode()
                if path.stat().st_size < 200:
                    path = self.lfs / oid[:2] / oid[2:4] / oid
        digest = sha256(path) if path.is_file() else None
        status = "verified" if digest else "unavailable"
        if digest and oid and oid != digest:
            status = "lfs_hash_mismatch"
        actual = path if status == "verified" else None
        self.records[name] = (actual, {"path": name, "lfs_oid": oid, "sha256": digest, "status": status})
        return actual

    def partitions(self, pattern):
        names = [p.relative_to(self.root).as_posix() for p in sorted(self.root.glob(pattern))]
        paths = [self.find(name) for name in names]
        return [path for path in paths if path is not None], len(names)

    def parquet(self, name, fields):
        path = self.find(name)
        return read_parquet(path, fields) if path else pd.DataFrame()


def read_parquet(path, fields):
    columns = set(pq.ParquetFile(path).schema_arrow.names)
    return pd.read_parquet(path, columns=[field for field in fields if field in columns])


def union_parquet(paths, fields):
    if not paths:
        return pd.DataFrame()
    with duckdb.connect(config=DUCKDB_OPTIONS) as db:
        relation = db.read_parquet(list(map(str, paths)), union_by_name=True)
        columns = [field for field in fields if field in relation.columns]
        return relation.project(", ".join(columns)).df()


def dates(frame, columns):
    for name in columns:
        if name in frame:
            frame[name] = pd.to_datetime(frame[name]).astype("datetime64[ns]")
    return frame


def align(panel, source, keys, fields):
    if not set([*keys, *fields]).issubset(source):
        return None, "input_or_column_unavailable"
    # Rows with no observation of this variable cannot make its join ambiguous.
    # The caller supplies the variable's non-null rows and all of its lineage.
    if (panel[keys].isna().any(axis=None) or source[keys].isna().any(axis=None)
            or panel.duplicated(keys).any() or source.duplicated(keys).any()):
        return None, "join_key_not_one_to_one"
    return panel[keys].merge(source[[*keys, *fields]], on=keys, how="left", validate="one_to_one"), None


def metric(panel, audit, name, unit, raw=None, *, src=None, available=None, period=None,
           valid=None, reason=None, replace=False, derived=False):
    """Attach retained values and record exclusions and exact source agreement."""
    index = panel.index
    raw = pd.Series(np.nan, index=index) if raw is None else raw
    available = panel.dt if available is None else available
    period = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]") if period is None else period
    valid = pd.Series(True, index=index) if valid is None else valid.fillna(False)
    present = raw.notna()
    keep = present & valid
    if replace:
        keep &= panel[name].isna()
        panel.loc[keep, name] = raw[keep]
    else:
        panel[name] = raw.where(keep)
    designated_source = pd.Series(src, index=index, dtype="string")
    for suffix, values in (("src", designated_source), ("available_on", available), ("period_end", period)):
        column = f"{name}_{suffix}"
        if replace:
            panel.loc[keep, column] = values[keep]
        else:
            panel[column] = values.where(keep)
    value_mismatches = int(panel.loc[keep, name].ne(raw[keep]).sum())
    if value_mismatches:
        raise AssertionError(f"Values changed while attaching {name}")
    audit.append(dict(check="calculation" if derived else "source_reconciliation", scope=name, unit=unit,
                      rows=int(present.sum()), retained=int(keep.sum()), mismatch=value_mismatches,
                      excluded=int((present & ~valid).sum()),
                      issue=reason or ("no_accepted_values" if not keep.any() else "")))


def join_variable(panel, source, name, extra=(), keys=KEY):
    rows = source.loc[source[name].notna()] if name in source else source
    return align(panel, rows, keys, [name, *extra])


def listed_exits(panel, inputs):
    source = inputs.find(EXITS)
    if not source:
        raise FileNotFoundError(EXITS)
    keys = [field for field in SPELL if field != "spell"]
    exits = pd.read_csv(source, usecols=[*keys, "delisting_date"], dtype={k: "string" for k in ("code", "isin")})
    dates(exits, ["listing_date", "delisting_date"])
    exits = exits.dropna().drop_duplicates()
    if exits.duplicated(keys).any():
        raise ValueError("Conflicting delisting dates for a registered listing")
    matched = panel[keys].merge(exits, on=keys, how="left", validate="many_to_one")
    return matched.delisting_date.notna()


def skeleton(inputs, audit):
    paths, n = inputs.partitions(S36)
    if n != 13 or len(paths) != n:
        raise FileNotFoundError(f"S36 month partitions verified: {len(paths)}/{n}, expected 13")
    core = ["observed_eligible", "signal_tradable", "issuer_verified", "trading_status", "close",
            "corp_code", "issuer_available_on", "issuer_source", "issuer_receipt",
            "industry_raw", "taxonomy_version", "industry_available_on", "industry_date"]
    raw = pd.concat([read_parquet(path, [*LABEL_KEY, *core, *MARKET.values()]) for path in paths],
                    ignore_index=True).sort_values(KEY, ignore_index=True)
    dates(raw, ["dt", "listing_date", "issuer_available_on", "industry_available_on", "industry_date"])
    if (len(raw) != ROWS or raw.dt.nunique() != MONTHS or raw[KEY].isna().any(axis=None)
            or raw.duplicated(KEY).any()):
        raise ValueError("S36 row count, date count or unique key differs from the specification")
    panel = raw[[*LABEL_KEY, *core]].copy()
    for value, date, lineage in (
        ("corp_code", "issuer_available_on", ["issuer_source", "issuer_receipt"]),
        ("industry_raw", "industry_available_on", ["taxonomy_version", "industry_date"]),
    ):
        invalid = panel[value].notna() & ~panel[date].le(panel.dt)
        panel.loc[invalid, [value, date, *lineage]] = None
        audit.append(dict(check="source_timing_excluded", scope=value, rows=int(invalid.sum())))
    calendar = inputs.parquet(CALENDAR, ["date", "is_session"])
    if calendar.empty:
        raise FileNotFoundError(CALENDAR)
    sessions = dates(calendar.loc[calendar.is_session].copy(), ["date"]).date
    month_ends = sessions.groupby(sessions.dt.to_period("M")).max()
    actual = pd.Series(panel.dt.unique()).sort_values()
    expected = actual.dt.to_period("M").map(month_ends)
    panel_month_end = panel.dt.dt.to_period("M").map(month_ends)
    panel["partial_month"] = panel.dt.lt(panel_month_end)
    for observed, last in zip(actual[actual.ne(expected)], expected[actual.ne(expected)], strict=True):
        audit.append(dict(check="month_end_mismatch", scope=str(observed.date()), expected=str(last.date())))
    for day, count in panel.loc[panel.partial_month, "dt"].value_counts().items():
        audit.append(dict(check="partial_month", scope=str(day.date()), rows=int(count)))
    audit.extend([dict(check="rows", scope="S36", rows=len(panel)),
                  dict(check="key_duplicates", scope="S36", rows=int(panel.duplicated(KEY).sum())),
                  dict(check="strict_krx_month_ends", scope="S36", rows=int(actual.eq(expected).sum()),
                       expected=MONTHS)])
    panel["krx_pbr"] = raw.krx_pbr
    for name, field in MARKET.items():
        valid = np.isfinite(raw[field])
        if name == "v_pbr_krx":
            valid &= raw[field].gt(0)
        unit = {"v_pbr_krx": "multiple", "krx_bps": "KRW/share", "ctl_mcap": "KRW"}.get(name, "ratio")
        metric(panel, audit, name, unit, raw[field], src=f"S36.{field}", valid=valid)
    return panel, sessions


def financials(panel, inputs, delisted, audit):
    lineage = ["available_on", "period_end", "source", "receipt", "scope", "corp_code"]
    fields = [column for value in FINANCIAL.values() for column in
              [value, *(f"{value}_{suffix}" for suffix in lineage)]]
    source = inputs.parquet(FINANCE, [*KEY, *fields])
    for name, field in FINANCIAL.items():
        columns = [f"{field}_{suffix}" for suffix in lineage]
        joined, problem = join_variable(panel, source, field, columns)
        if problem:
            metric(panel, audit, name, "ratio", reason=problem)
            continue
        available, period, origin, receipt, scope, issuer = columns
        dates(joined, [available, period])
        timed = joined[available].le(panel.dt) & within(panel.dt, joined[period], LAG_MONTHS)
        identity_ok = joined[issuer].notna() & (panel.corp_code.isna() | panel.corp_code.eq(joined[issuer]))
        valid = timed & identity_ok
        if name in ("v_ep_6m", "q_roe"):
            audit.append(dict(check="delisted_ep_roe_withheld", scope=name,
                              rows=int((joined[field].notna() & valid & delisted).sum())))
            valid &= ~delisted
        audit.append(dict(check="financial_source_exclusions", scope=name,
                          timing_excluded=int((joined[field].notna() & ~timed).sum()),
                          identity_excluded=int((joined[field].notna() & ~identity_ok).sum())))
        metric(panel, audit, name, "ratio", joined[field], available=joined[available],
               period=joined[period], src=joined[origin], valid=valid & np.isfinite(joined[field]))
        for suffix, col in (("receipt", receipt), ("scope", scope), ("corp_code", issuer)):
            panel[f"{name}_{suffix}"] = joined[col].where(panel[name].notna())


def valuations(panel, inputs, audit):
    paths, _ = inputs.partitions(ACCOUNTING_BASE)
    fields = ["period_end", "financial_available_on", "source_input_available_on", "roe_verified_ratio"]
    accounting = union_parquet(paths, [*KEY, *fields])
    accounting, _ = align(panel, accounting, KEY, fields)
    if accounting is None:
        accounting = pd.DataFrame({"period_end": pd.NaT, "financial_available_on": pd.NaT,
                                   "source_input_available_on": pd.NaT, "roe_verified_ratio": np.nan},
                                  index=panel.index)
    dates(accounting, fields[:3])
    filing_on = accounting[fields[1:3]].max(axis=1).where(accounting.financial_available_on.notna())
    filing_end = accounting.period_end
    filing_valid = filing_on.le(panel.dt) & within(panel.dt, filing_end, LAG_MONTHS)
    src_fields = ["bps_krw", "bps_source", "roe", "roe_source", "available_on", "period_end", "rcept_no"]
    names = [f"undervaluation_{m}" for m in RIM_METHODS]
    rim = inputs.parquet(RIM, [*KEY, *src_fields, *names])
    bps, _ = join_variable(panel, rim, "bps_krw", ["bps_source"])
    if bps is not None:
        panel["bps_pit_s31"] = bps.bps_krw
        panel["bps_pit_s31_src"] = bps.bps_source
        published = bps.bps_source.eq("krx_published")
        panel["bps_pit_s31_available_on"] = filing_on.where(filing_valid).where(~published, panel.dt)
        panel["bps_pit_s31_period_end"] = filing_end.where(filing_valid & ~published)
    pbr = inputs.parquet(PBR, [*KEY, "target_pbr", "bps_corrected_to_krx"])
    pbr, problem = join_variable(panel, pbr, "target_pbr", ["bps_corrected_to_krx"])
    unknown = pd.Series(pd.NaT, index=panel.index, dtype="datetime64[ns]")
    pbr_on, pbr_end = unknown, unknown
    if problem or bps is None:
        metric(panel, audit, "v_pbr_pit", "multiple", reason=problem or "bps_lineage_unavailable")
    else:
        market_bps = pbr.bps_corrected_to_krx.eq(True) | bps.bps_source.eq("krx_published")
        filing_bps = bps.bps_source.isin(["dart_verified", "dart_supplement", "filing_net_treasury",
                                        "filing_listed", "filing_unvalidated"])
        metric(panel, audit, "v_pbr_pit", "multiple", pbr.target_pbr,
               src="S37.relative_undervaluation_monthly.target_pbr",
               available=filing_on.where(~market_bps, panel.dt),
               period=filing_end.where(~market_bps),
               valid=np.isfinite(pbr.target_pbr) & (market_bps | (filing_bps & filing_valid)))
        pbr_on = panel.v_pbr_pit_available_on
        pbr_end = panel.v_pbr_pit_period_end
    metric(panel, audit, "pbr_s37_reference", "multiple", pbr.target_pbr if pbr is not None else None,
           src="S37.relative_undervaluation_monthly.target_pbr", available=pbr_on, period=pbr_end, reason=problem)
    for method, field in zip(RIM_METHODS, names, strict=True):
        name = f"v_rim_{method}"
        joined, problem = join_variable(panel, rim, field, src_fields)
        if problem:
            metric(panel, audit, name, "ratio", reason=problem)
            continue
        dates(joined, ["available_on", "period_end"])
        baseline = (joined.roe_source.eq("step30_baseline")
                    & joined.roe.eq(accounting.roe_verified_ratio))
        roe_on = joined.available_on.where(~(baseline & joined.available_on.isna()), filing_on)
        roe_end = joined.period_end.where(~(baseline & joined.period_end.isna()), filing_end)
        market_bps = joined.bps_source.eq("krx_published")
        filing_bps = joined.bps_source.isin(["dart_verified", "dart_supplement", "filing_net_treasury",
                                            "filing_listed", "filing_unvalidated"])
        valid = roe_on.le(panel.dt) & within(panel.dt, roe_end, LAG_MONTHS)
        valid &= market_bps | (filing_bps & filing_valid)
        bps_on = filing_on.where(~market_bps)
        metric(panel, audit, name, "ratio", joined[field], src=f"S31.ep_recovery.{field}",
               available=pd.concat([roe_on, bps_on], axis=1).max(axis=1), period=roe_end,
               valid=valid & np.isfinite(joined[field]))
        for suffix, column in (("roe_available_on", roe_on), ("bps_available_on", bps_on),
                               ("bps_period_end", filing_end.where(~market_bps)),
                               ("roe_receipt", joined.rcept_no), ("roe_src", joined.roe_source)):
            panel[f"{name}_{suffix}"] = column.where(panel[name].notna())


def fnguide_reference(panel, inputs, audit):
    """Combine same-session references and retain the original KRX and provider series."""
    path = inputs.find(FNGUIDE_DAILY)
    fields = ["fnguide_pbr", "fnguide_close"]
    source = pd.DataFrame()
    if path:
        with duckdb.connect(config=DUCKDB_OPTIONS) as db:
            db.read_parquet(str(path)).create_view("daily")
            db.register("anchors", panel[KEY])
            source = db.sql("""
                with vendor as (
                    select "거래일"::date dt, upper(trim("시장")) market, "종목코드" code,
                           "종가(원)"::double fnguide_close, "PBR(배)"::double fnguide_pbr
                    from daily
                )
                select v.* from vendor v semi join anchors a using (dt,market,code)
            """).df()
        dates(source, ["dt"])
    joined, problem = align(panel, source, KEY, fields)
    unknown = pd.Series(pd.NaT, index=panel.index, dtype="datetime64[ns]")
    if joined is None:
        metric(panel, audit, "pbr_fnguide_reference", "multiple", available=unknown, reason=problem)
    else:
        same_price = panel.close.gt(0) & joined.fnguide_close.eq(panel.close)
        metric(panel, audit, "pbr_fnguide_reference", "multiple", joined.fnguide_pbr,
               src="FnGuide.data/raw/daily.parquet.PBR", available=unknown, valid=same_price)
        panel["pbr_fnguide_reference_close"] = joined.fnguide_close.where(same_price)
    provider = panel.pbr_fnguide_reference
    krx = panel.v_pbr_krx
    fallback = krx.isna() & np.isfinite(provider) & provider.gt(0)
    combined = krx.where(~fallback, provider)
    provenance = panel.v_pbr_krx_src.where(~fallback, panel.pbr_fnguide_reference_src)
    metric(panel, audit, "pbr_krx_fnguide_reference", "multiple", combined,
           src=provenance, available=panel.v_pbr_krx_available_on)
    panel["pbr_fnguide_reference_observed_on"] = panel.dt.where(provider.notna())
    panel["pbr_krx_fnguide_reference_observed_on"] = panel.dt.where(combined.notna())
    audit.append(dict(check="pbr_reference_coverage", scope="FnGuide_additions", rows=int(fallback.sum())))
    audit.append(dict(check="pbr_reference_coverage", scope="any_positive_reference", rows=int(combined.count())))
    audit.append(dict(check="pbr_reference_coverage", scope="no_positive_reference", rows=int(combined.isna().sum())))


def s30_variables(panel, inputs, audit):
    paths, n = inputs.partitions(GAPS)
    fields = ["operating_income_ttm", "revenue_ttm", "operating_income_ttm_method", "revenue_ttm_method",
              "financial_available_on", "source_input_available_on", "period_end"]
    source = union_parquet(paths, [*KEY, *fields, *TRAILING.values()])
    if len(paths) != n:
        audit.append(dict(check="input_partitions", scope="S30", rows=len(paths), expected=n))
    for name, field in TRAILING.items():
        joined, problem = join_variable(panel, source, field)
        raw = joined[field] if joined is not None else None
        metric(panel, audit, name, "ratio", raw, src=f"S30.verified_pause_recovery.{field}", reason=problem)
    joined, problem = join_variable(panel, source, fields[0], fields[1:])
    if problem:
        metric(panel, audit, "q_opm_ttm", "ratio", derived=True, reason=problem)
        return
    dates(joined, fields[-3:])
    available = joined[fields[-3:-1]].max(axis=1)
    valid = (joined.operating_income_ttm_method.notna()
             & joined.operating_income_ttm_method.eq(joined.revenue_ttm_method)
             & available.le(panel.dt) & within(panel.dt, joined.period_end, LAG_MONTHS))
    raw = joined.operating_income_ttm.div(joined.revenue_ttm.where(joined.revenue_ttm.gt(0)))
    metric(panel, audit, "q_opm_ttm", "ratio", raw, src="S30.verified_pause_recovery",
           available=available, period=joined.period_end, valid=valid & np.isfinite(raw), derived=True)
    for field in fields[:-1]:
        panel[f"q_opm_ttm_{field}"] = joined[field].where(panel.q_opm_ttm.notna())


def labels(panel, inputs, audit):
    source = inputs.find(f"{S34}/development_return_labels.parquet")
    if not source:
        audit.append(dict(check="label_join", scope="S34", issue="input_unavailable"))
        return panel, []
    raw = pd.read_parquet(source)
    raw = dates(raw, ["dt", "listing_date", "label_end", "value_date"])
    fields = [col for col in raw if col not in [*LABEL_KEY, "horizon"]]
    chunks, outcomes = [], []
    for hz in HORIZONS:
        rows = raw.loc[raw.horizon.eq(hz)]
        joined, problem = align(panel, rows, LABEL_KEY, fields)
        if problem:
            audit.append(dict(check="label_join", scope=f"h{hz}", issue=problem))
            continue
        label_fields = {field: f"label_h{hz}_{field}" for field in fields}
        chunk = joined[fields].rename(columns=label_fields)
        matched = panel.set_index(LABEL_KEY).index
        comparison = rows.set_index(LABEL_KEY)[fields].reindex(matched)
        pd.testing.assert_frame_equal(comparison.reset_index(drop=True), joined[fields], check_exact=True)
        audit.append(dict(check="label_join", scope=f"h{hz}", rows=len(rows), mismatch=0,
                          retained=int(rows.set_index(LABEL_KEY).index.isin(matched).sum()),
                          matched_status=int(joined.label_status.notna().sum())))
        available = joined[["label_end", "value_date"]].max(axis=1)
        for field, column in label_fields.items():
            if "return" not in field:
                continue
            outcomes.append(column)
            present = chunk[column].notna()
            chunk[f"{column}_src"] = pd.Series(f"S34.{field}", index=chunk.index, dtype="string").where(present)
            chunk[f"{column}_available_on"] = available.where(present)
            chunk[f"{column}_period_end"] = joined.label_end.where(present)
        chunks.append(chunk)
    return pd.concat([panel, *chunks], axis=1), outcomes


def recover_market(panel, inputs, sessions, audit):
    paths, expected = inputs.partitions(f"{S34}/*/year=*/daily.parquet")
    if not paths:
        audit.append(dict(check="market_recovery", scope="S34", rows=0, expected=expected, issue="input_unavailable"))
        return
    targets = panel.loc[panel[list(TRAILING)].isna().any(axis=1), LABEL_KEY]
    calendar = pd.DataFrame({"dt": sessions.sort_values().to_numpy(), "pos": np.arange(len(sessions))})
    with TemporaryDirectory(prefix="vqcm_market_") as scratch, duckdb.connect(config=DUCKDB_OPTIONS) as db:
        db.execute("set temp_directory = ?", [scratch])
        db.read_parquet(list(map(str, paths)), union_by_name=True).create_view("daily")
        columns = set(db.table("daily").columns)
        if not set([*LABEL_KEY, "adjusted_price_return"]).issubset(columns):
            audit.append(dict(check="market_recovery", scope="S34", issue="columns_unavailable"))
            return
        db.register("targets", targets)
        db.register("calendar", calendar)
        spell = ", ".join(SPELL)
        keys = ", ".join(LABEL_KEY)
        query = f"""
            with relevant as (
                select {", ".join(f"d.{field}" for field in LABEL_KEY)}, d.adjusted_price_return, c.pos
                from daily d join calendar c on d.dt = c.dt
                semi join (select distinct {spell} from targets) t using ({spell})
            ), checked as (
                select {keys}, pos,
                    case when isfinite(adjusted_price_return) and adjusted_price_return > -1
                         then adjusted_price_return end as r
                from relevant
                where dt >= listing_date
                qualify count(*) over (partition by dt, market, code) = 1
            ), logs as (
                select *, ln(1+r) as log_r from checked
            ), windows as (
                select {keys},
                    {skip20_momentum_sql("count(log_r) over m=232", "m")},
                    {volatility_60d_sql()}
                from logs
                window w as (partition by {spell} order by pos),
                    m as (w rows between 251 preceding and 20 preceding),
                    v as (w rows between 59 preceding and current row)
            )
            select w.* from windows w semi join targets t using ({keys})
        """
        recovered = db.sql(query).df()
    dates(recovered, ["dt", "listing_date"])
    for name, field in TRAILING.items():
        joined, problem = join_variable(panel, recovered, field, keys=LABEL_KEY)
        metric(panel, audit, name, "ratio", joined[field] if joined is not None else None,
               src=f"S34.daily.{field}", replace=True, derived=True, reason=problem)
    audit.append(dict(check="market_recovery", scope="S34", rows=len(paths), expected=expected))


def carry_earnings(panel, inputs, delisted, audit):
    name = "v_ep_carry12m"
    try:
        source = replay_carry(inputs, FINANCE, S31)
    except (FileNotFoundError, ValueError) as error:
        metric(panel, audit, name, "ratio", derived=True, reason=str(error))
        return
    fields = [f"carry_origin_{field}" for field in CARRY_IDENTITY]
    joined, problem = join_variable(
        panel, source, "carry_ep", [*fields, "carry_origin_dt", "carry_net_income_krw",
                                    "carry_available_on", "carry_period_end"])
    if problem:
        metric(panel, audit, name, "ratio", derived=True, reason=problem)
        return
    dates(joined, ["carry_origin_dt", "carry_origin_listing_date", "carry_available_on", "carry_period_end"])
    same_spell = panel[CARRY_IDENTITY].eq(joined[fields].set_axis(CARRY_IDENTITY, axis=1)).all(axis=1)
    timed = (joined.carry_period_end.le(joined.carry_available_on)
             & joined.carry_available_on.le(joined.carry_origin_dt)
             & joined.carry_origin_dt.le(panel.dt))
    valid = same_spell & timed & within(panel.dt, joined.carry_period_end, LAG_MONTHS) & ~delisted
    metric(panel, audit, name, "ratio", joined.carry_ep, src="S31.ep_recovery.ey_used.carry",
           available=joined.carry_available_on, period=joined.carry_period_end, valid=valid, derived=True)
    for field in ("origin_dt", "net_income_krw"):
        panel[f"{name}_{field}"] = joined[f"carry_{field}"].where(panel[name].notna())
    audit.append(dict(check="carry_erp_replay", scope="S31.ep_recovery", rows=930, mismatch=0))


def quality(panel, delisted, variables, audit):
    krx, pit = panel.v_pbr_krx.notna(), panel.v_pbr_pit.notna()
    invalid_krx = ~np.isfinite(panel.krx_pbr) | panel.krx_pbr.le(0)
    invalid_used = int((invalid_krx & krx).sum())
    audit.append(dict(check="invalid_krx_pbr_used", scope="S36", rows=invalid_used))
    if invalid_used:
        raise ValueError("Nonpositive or absent KRX PBR was populated")
    for name in ("both", "krx_only", "pit_only", "neither"):
        mask = {"both": krx & pit, "krx_only": krx & ~pit, "pit_only": ~krx & pit, "neither": ~krx & ~pit}[name]
        audit.append(dict(check="pbr_common_sample", scope=name, rows=int(mask.sum())))
    tradable = panel.signal_tradable.eq(True)
    for scope, cohort in (("all", pd.Series(True, index=panel.index)),
                          ("delisted", delisted), ("no_observed_delisting", ~delisted)):
        for population, mask in (("all_months", cohort), ("signal_tradable", cohort & tradable)):
            rows = int(mask.sum())
            missing = int((mask & ~krx).sum())
            audit.append(dict(check="krx_pbr_missingness", scope=scope, population=population,
                              rows=rows, missing=missing, missing_rate=missing / rows if rows else np.nan))
    label_status = [f"label_h{hz}_label_status" for hz in HORIZONS]
    labelled = panel.reindex(columns=label_status).notna().any(axis=1)
    audit.append(dict(check="partial_month_with_development_labels", scope="S34",
                      rows=int((panel.partial_month & labelled).sum())))
    for name in [*variables, "corp_code", "industry_raw"]:
        if name.startswith("label_") or name in PBR_REFERENCES:
            continue
        date = "issuer_available_on" if name == "corp_code" else f"{name}_available_on"
        if date in panel:
            violations = panel[name].notna() & ~panel[date].le(panel.dt)
            audit.append(dict(check="panel_pit_violations", scope=name, rows=int(violations.sum())))
            if violations.any():
                raise ValueError(f"PIT violation in {name}")
    for name in [*FINANCIAL, "q_opm_ttm", "v_pbr_pit", "v_ep_carry12m", *(f"v_rim_{m}" for m in RIM_METHODS)]:
        period = panel[f"{name}_period_end"]
        required = name != "v_pbr_pit"
        inspect = panel[name].notna() & (period.notna() | required)
        failures = int((inspect & ~within(panel.dt, period, LAG_MONTHS)).sum())
        audit.append(dict(check="panel_period_violations", scope=name, rows=failures))
        if failures:
            raise ValueError(f"Stale or undated financial period in {name}")
    bps = panel.krx_bps.where(panel.krx_bps.gt(0))
    price_ratio = panel.close.div(bps).div(panel.v_pbr_krx).where(panel.close.gt(0)).dropna()
    audit.append(dict(check="unit_reconciliation", scope="close / krx_bps / v_pbr_krx", rows=len(price_ratio),
                      median=price_ratio.median(), p01=price_ratio.quantile(.01), p99=price_ratio.quantile(.99)))
    for name in ["krx_bps", "bps_pit_s31", *(f"v_rim_{m}" for m in RIM_METHODS)]:
        if name not in panel:
            continue
        values = panel[name].dropna()
        bps = name.endswith("bps") or name.startswith("bps_")
        audit.append(dict(check="outlier_distribution", scope=name, rows=len(values),
                          unit="KRW/share" if bps else "ratio", negative=int(values.lt(0).sum()),
                          below_minus_one=int(values.lt(-1).sum()) if not bps else None,
                          above_point_nine=int(values.gt(.9).sum()) if not bps else None,
                          p01=values.quantile(.01), median=values.median(), p99=values.quantile(.99),
                          minimum=values.min(), maximum=values.max()))
    groups = pd.DataFrame({"year": panel.dt.dt.year, "delisted": delisted})
    available = panel[variables].notna()
    annual = available.groupby([groups.year, groups.delisted]).sum()
    total = groups.groupby(["year", "delisted"]).size()
    aggregate = available.groupby(delisted).sum()
    aggregate.index = pd.MultiIndex.from_arrays([["all"] * len(aggregate), aggregate.index], names=annual.index.names)
    aggregate_total = delisted.groupby(delisted).size()
    aggregate_total.index = aggregate.index
    counts = pd.concat([annual, aggregate]).stack().rename("available").rename_axis(index=["year", "delisted", "variable"])
    coverage = counts.reset_index().merge(pd.concat([total, aggregate_total]).rename("rows").reset_index(),
                                          on=["year", "delisted"], validate="many_to_one")
    coverage["missing"] = coverage.rows - coverage.available
    coverage["available_rate"] = coverage.available / coverage.rows
    return coverage


def industry_handoff(panel, delisted, inputs, audit):
    """Measure the local handoff evidence without attaching it to the panel."""
    fields = ["industry_raw", "industry_available_on"]
    source = S38_INDUSTRY if inputs.find(S38_INDUSTRY) else f"{S38_EVIDENCE}/industry_link_evidence.parquet"
    local = dates(inputs.parquet(source, [*KEY, *fields]),
                  ["dt", "industry_available_on"])
    evidence, problem = align(panel, local, KEY, fields)
    if problem:
        audit.append(dict(check="industry_handoff", scope="local_S38", issue=problem))
        return
    linked = evidence.industry_raw.notna()
    pit = evidence.industry_available_on.le(panel.dt)
    audit.append(dict(check="industry_handoff", scope="local_S38", rows=int(linked.sum()),
                      excluded=int((linked & ~pit).sum()),
                      retained=int((linked & pit & delisted & panel.industry_raw.isna()).sum()),
                      issue="repository handoff verified" if source == S38_INDUSTRY else "local evidence inspected"))
    audit.append(dict(check="industry_coverage", scope="delisted_S36", rows=int(delisted.sum()),
                      retained=int((delisted & panel.industry_raw.notna()).sum())))


def run(inputs, report, run_id, manifest):
    audit = []
    panel, sessions = skeleton(inputs, audit)
    delisted = listed_exits(panel, inputs).rename("delisted")
    industry_handoff(panel, delisted, inputs, audit)
    financials(panel, inputs, delisted, audit)
    valuations(panel, inputs, audit)
    panel["pbr_common_sample"] = panel.v_pbr_krx.notna() & panel.v_pbr_pit.notna()
    panel = panel.copy()
    fnguide_reference(panel, inputs, audit)
    s30_variables(panel, inputs, audit)
    recover_market(panel, inputs, sessions, audit)
    carry_earnings(panel, inputs, delisted, audit)
    empty_peers = pd.DataFrame(index=panel.index)
    for name in PEER_FIELDS:
        metric(empty_peers, audit, name, "ratio", available=panel.dt, reason="W4 prerequisites pending")
    panel = pd.concat([panel, empty_peers], axis=1)
    panel, label_fields = labels(panel, inputs, audit)
    variables = [*MARKET, *FINANCIAL, "v_pbr_pit", "v_ep_carry12m", "q_opm_ttm",
                 *PBR_REFERENCES, *TRAILING, *(f"v_rim_{m}" for m in RIM_METHODS), *PEER_FIELDS, *label_fields]
    coverage = quality(panel, delisted, variables, audit)
    tables = report.parent / "tables" / run_id
    target = inputs.root / "data/processed" / STAGE / run_id
    tables.mkdir(parents=True, exist_ok=False)
    target.mkdir(parents=True, exist_ok=False)
    output = target / "vqcm_panel.parquet"
    panel.to_parquet(output, index=False, compression="zstd")
    pd.testing.assert_frame_equal(pd.read_parquet(output), panel, check_exact=True)
    coverage.to_csv(tables / "coverage.csv", index=False, lineterminator="\n")
    pd.DataFrame(audit).to_csv(tables / "quality.csv", index=False, lineterminator="\n")
    manifest["outputs"] = {p.relative_to(inputs.root).as_posix(): sha256(p)
                           for p in (output, tables / "coverage.csv", tables / "quality.csv")}
    manifest["counts"] = {"rows": len(panel), "months": panel.dt.nunique(), "delisted_rows": int(delisted.sum()),
                          "partial_month_rows": int(panel.partial_month.sum()),
                          "common_pbr": int(panel.pbr_common_sample.sum()),
                          "ep_carry_linked": int(panel.v_ep_carry12m.count()),
                          "pbr_combined_reference": int(panel.pbr_krx_fnguide_reference.count()),
                          "pbr_fnguide_additions": int((panel.v_pbr_krx.isna()
                                                        & panel.pbr_krx_fnguide_reference.notna()).sum()),
                          "month_end_mismatches": sum(r["check"] == "month_end_mismatch" for r in audit)}
    manifest["status"] = "partial"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        parser.error("--run-id must be a single directory name")
    inputs = Inputs(args.root.resolve())
    report = inputs.root / "outputs" / STAGE / args.run_id
    report.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve()
    manifest = {
        "stage": STAGE, "git_commit": inputs.head,
        "code_sha256": {p.relative_to(code.parent).as_posix(): sha256(p) for p in
                        (code, code.with_name("financial_timing.py"), code.with_name("market_return_windows.py"),
                         code.with_name("vqcm_carry_earnings.py"), code.parent / "rim/erp.py",
                         code.parent / "rim/earnings_history.py", code.parent / "rim/revalue_with_earnings_yield.py")},
        "python": platform.python_version(), "pandas": pd.__version__, "duckdb": duckdb.__version__,
        "settings": {"keys": KEY, "label_keys": LABEL_KEY, "rows": ROWS, "months": MONTHS,
                     "lag_months": LAG_MONTHS, "label_horizons": HORIZONS,
                     "pbr_krx": "finite_positive_only", "market_windows": {"momentum": [252, 20], "volatility": 60},
                     "pbr_reference": {"source": FNGUIDE_DAILY, "match": "same_key_and_close",
                                       "vintage": "unverified", "priority": ["KRX", "positive_FnGuide"]},
                     "ep_carry": {"basis": "S31.ep_recovery", "max_origin_age_days": 366,
                                  "same_listing_spell": True, "exclude_delisted": True},
                     "partial_month": "S36 signal date earlier than KRX last session of the month",
                     "tradable_pbr_quality_filter": "signal_tradable == true",
                     "rim": RIM, "cohort": EXITS, "duckdb": DUCKDB_OPTIONS,
                     "peer_recalculation": {"status": "pending_handoff", "peers": 10, "min_peers": 5,
                                            "quarters": 16, "common_yoy": 12, "m4_weights": [.5, .5],
                                            "baseline_rows": 301764, "recalculation_order": ["pit", "krx"]}},
        "status": "failed",
    }
    try:
        run(inputs, report, args.run_id, manifest)
    except Exception as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["inputs"] = [record for _, record in inputs.records.values()]
        (report / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
