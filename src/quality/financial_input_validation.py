"""Validate ⑪/⑫/⑮ and write the 2014–2023 research panel without changing inputs."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.backtest_support.returns import daily_return
from src.preprocessing.industry_alignment import align_industry
from src.quality import build_industry_panel as industry
from src.quality.financial_input_audits import (
    PR12_DATA, PR12_REF, QUOTE_RUN, SECURITY_RUN, compatible_quotes, market_index_returns,
    patch_review, price_quality, pr12_csv, review_resumptions, securities,
)
from src.quality.financial_input_linkage import (
    KEY, MARKET_KEY, add_trading_states, apply_historical_market, covered_days, dates,
    join_industry, leave_one_out, prepare_snapshots, require_keys,
)
from src.quality.finalize_trading_suspension import Cal as LegacyHaltCalendar, build as finalize_halts
from src.quality.paths import ROOT
from src.quality.verify_base_returns import load_krx

STAGE = "08_financial_input_validation"
FIRST_YEAR = 2014
LAST_YEAR = 2023
DAILY = "data/raw/daily.parquet"
PROCESSED = Path("data/processed")
DAILY_COLS = {
    "거래일": "dt", "종목코드": "code", "시장": "market", "기준가(원)": "base",
    "종가(원)": "close", "거래량(주)": "volume",
}


def check(rows, dataset, name, scope, total, issue, treatment, reason=""):
    rows.append(dict(dataset=dataset, check=name, scope=scope, total=int(total),
                     normal=int(total - issue), abnormal=int(issue), treatment=treatment,
                     unresolved_reason=reason))


def load_daily(root):
    d = pd.read_parquet(root / DAILY, columns=list(DAILY_COLS)).rename(columns=DAILY_COLS)
    d["dt"] = dates(d["dt"])
    require_keys(d, KEY, "provider daily")
    return d


def load_flags(root):
    p = pd.read_parquet(root / PROCESSED / "universe/daily_universe_flags.parquet")
    p["dt"] = dates(p["dt"])
    require_keys(p, KEY, "universe flags")
    return p


def load_csv(root, path):
    p = pd.read_csv(root / path, dtype={"code": "str"})
    p["dt"] = dates(p["dt"])
    require_keys(p, KEY, str(path))
    return p


def validated_returns(daily, flags, calendar):
    """Use the legacy return calculation and an externally provided session index."""
    observed = daily.loc[daily["close"].notna(), KEY + ["base", "close", "volume", "market"]]
    f = observed.merge(flags, on=KEY, how="inner", validate="one_to_one")
    p = daily_return(f)
    p["pos"] = p["dt"].map(pd.Series(np.arange(len(calendar)), index=calendar)).astype("Int32")
    p["first_spell_day"] = ~p.duplicated(["code", "spell_id"])
    previous = p.groupby(["code", "spell_id"], sort=False)
    p["prev_session_same_spell"] = p["pos"].sub(previous["pos"].shift()).eq(1).fillna(False)
    p["prev_session_positive_volume"] = (
        p["prev_session_same_spell"] & previous["volume"].shift().gt(0)
    )
    return p


def audit_industry(root, calendar, spells, rows, cases):
    directory = root / "data/raw/krx/industry_12025"
    frames, files = industry.load_files(directory)
    manifest = pd.read_csv(directory / "_manifest.csv", dtype={"name": "str"})
    absent = ~manifest["name"].isin(files["name"])
    check(rows, "11", "manifest_files", "all snapshots", len(manifest), absent.sum(),
          "compare manifest with source files")
    check(rows, "11", "non_session_files", "all snapshots", len(files), files["holiday"].sum(),
          "retain files; omit non-session snapshots from label panel")
    raw, rebuilt = industry.build_panel(frames, industry.mark_quarter_end(files))
    sectors = len({value[0] for value in industry.COMMON_MAP_V1.values()})
    check(rows, "11", "common_sector_dictionary", "legacy v1", sectors, 0, "use reviewed legacy mapping")
    names = ["date", "market", "stock_code"]
    check(rows, "11", "raw_duplicate_keys", "non-holiday source rows", len(raw), raw.duplicated(names).sum(),
          "use legacy documented duplicate label rule")
    v2 = pd.read_parquet(root / PROCESSED / "industry/industry_panel_v2.parquet")
    comp = v2[names + ["industry_raw"]].merge(rebuilt[names + ["industry_raw"]], on=names, how="outer",
                                             indicator=True, suffixes=("", "_rebuilt"), validate="one_to_one")
    diff = comp["_merge"].ne("both") | comp["industry_raw"].ne(comp["industry_raw_rebuilt"])
    check(rows, "11", "snapshot_source_reproduction", "all snapshots", len(comp), diff.sum(),
          "compare source names and dates to shared v2")
    mapped, _ = align_industry(v2)
    older = mapped[mapped["date"].dt.year.between(2013, LAST_YEAR)]
    for label, data in (("all snapshots, structural audit", mapped), ("2013–2023 snapshots", older)):
        check(rows, "11", "common_sector_missing", label, len(data), data["common_sector"].isna().sum(),
              "retain unresolved rows", "after-2023 taxonomy not used for development")
    changes = pd.read_csv(root / PROCESSED / "industry/industry_reclass_events.csv")
    changes["year"] = pd.to_datetime(changes["first_observed_date"]).dt.year
    for name, part in changes[changes["year"].between(FIRST_YEAR, LAST_YEAR)].groupby("event"):
        check(rows, "11", "observed_reclassification", name, len(part), len(part),
              "keep observed interval", "individual implementation and publication dates may be unknown")
    official = pr12_csv(root, f"{PR12_DATA}/industry_change_evidence.csv", dtype={"code": "str"})
    check(rows, "11", "official_ksic_change", "PR #12 reviewed cases", len(official),
          (~official["classification_change_verified"]).sum(), "use as change evidence only",
          "KSIC notices cannot assign the KRX market-industry label or explain snapshot omissions")
    cases.append(official.assign(check="official_ksic_change").rename(columns={"effective_date": "dt"}))
    lookups = []
    for year, group in older.groupby(older["date"].dt.year):
        reference, _ = securities(root, year, sorted(group["date"].dt.month.unique()))
        lookups.append(reference.loc[reference["dt"].isin(group["date"]),
                                     MARKET_KEY + ["isin", "listing_date"]])
    snapshot_keys = older.rename(columns={"date": "dt", "stock_code": "code", "close": "industry_close"})
    snapshot_spells = snapshot_keys[MARKET_KEY + ["industry_close"]].merge(
        spells.rename(columns={"market": "provider_market"}), on=KEY, how="inner", validate="many_to_one",
    )
    same_market = snapshot_spells["market"].eq(snapshot_spells["provider_market"])
    same_close = snapshot_spells["close"].gt(0) & snapshot_spells["close"].eq(snapshot_spells["industry_close"])
    snapshot_spells = snapshot_spells.loc[same_market | same_close, MARKET_KEY + ["spell_id"]]
    # Keep the beginning of the panel explicit when the first snapshot occurs in March.
    before_first = spells.loc[spells["dt"].eq(spells["dt"].min()), MARKET_KEY + ["spell_id"]]
    snapshot_spells = pd.concat([snapshot_spells, before_first], ignore_index=True).drop_duplicates(MARKET_KEY)
    labels = prepare_snapshots(older, pd.concat(lookups), snapshot_spells, calendar)
    check(rows, "11", "snapshot_identity_unlinked", "2013–2023 snapshots", len(labels),
          labels["isin"].isna().sum(), "exact market/code/date security join",
          "PR #19 has incomplete historical keys and sector sources include securities outside the provider")
    check(rows, "11", "snapshot_spell_unlinked", "2013–2023 snapshots", len(labels),
          labels["spell_id"].isna().sum(), "use only security and spell-linked labels")
    check(rows, "11", "snapshot_publication_unverified", "2013–2023 snapshots", len(labels), len(labels),
          "next-session proxy for conditional EDA", "historical publication times unavailable")
    coverage = mapped.assign(year=mapped["date"].dt.year, mapped=mapped["common_sector"].notna())
    coverage = coverage.groupby(["year", "market", "taxonomy_version", "industry_raw"], dropna=False,
                                observed=True)["mapped"].agg(total="size", normal="sum").reset_index()
    coverage["abnormal"] = coverage["total"] - coverage["normal"]
    coverage["missing_rate"] = coverage["abnormal"] / coverage["total"]
    return labels, coverage


def audit_prices(root, daily, p, anomaly, calendar, restrictions, rows, cases):
    start, stop = pd.Timestamp(FIRST_YEAR, 1, 1), pd.Timestamp(LAST_YEAR + 1, 1, 1)
    develop = daily["dt"].ge(start) & daily["dt"].lt(stop)
    d = daily.loc[develop]
    obs = d[d["close"].notna()]
    check(rows, "12", "daily_duplicate_keys", "2014–2023 all rows", len(d), 0, "unique code/date required")
    check(rows, "12", "daily_off_calendar", "2014–2023 all rows", len(d),
          (~d["dt"].isin(calendar)).sum(), "retain; block signal")
    check(rows, "12", "universe_join_missing", "2014–2023 observed close", len(obs), len(obs) - len(p),
          "retain; mark unknown")
    for name, mask in (("base_null", obs["base"].isna()), ("base_zero", obs["base"].eq(0)),
                       ("base_negative", obs["base"].lt(0))):
        check(rows, "12", name, "2014–2023 observed close", len(obs), mask.sum(), "mask invalid return")
    old = pd.read_parquet(root / PROCESSED / "12_adjusted_price_returns/price_returns_daily.parquet", columns=[*KEY, "r"])
    old["dt"] = dates(old["dt"])
    cmp = p[KEY + ["r"]].merge(old[old["dt"].ge(start) & old["dt"].lt(stop)], on=KEY,
                               how="outer", suffixes=("", "_pr11"),
                               validate="one_to_one", indicator=True)
    same = np.isclose(cmp["r"], cmp["r_pr11"], equal_nan=True, rtol=0, atol=1e-12) & cmp["_merge"].eq("both")
    check(rows, "12", "pr11_return_reproduction", "2014–2023 PR #11 or rebuilt return", len(cmp),
          (~same).sum(), "compare numeric values, missing values and keys")
    if (~same).any():
        cases.append(cmp.loc[~same].assign(check="pr11_return_reproduction").head(100))
    krx_path = root / "data/raw/krx/adj_12003/krx_12003_adj_raw_all.csv"
    with TemporaryDirectory(prefix="financial-12003-") as temp:
        path = Path(temp) / "legacy.csv"
        subprocess.run([sys.executable, "-m", "src.quality.verify_base_returns", "--krx", str(krx_path),
                        "--daily", str(root / DAILY), "--out", str(path)], cwd=root, check=True,
                       stdout=subprocess.PIPE)
        legacy = pd.read_csv(path, dtype={"code": "str"})
    counts = legacy[(legacy["check"] == "base_return_vs_krx") & (legacy["scope"] == "전체")].set_index("metric")["value"]
    check(rows, "12", "adjusted_return_legacy_pair", "KRX [12003] full reference sample", counts["비교 행수"],
          counts["불일치 행수"], "run verify_base_returns unchanged with an isolated output")
    cases.append(legacy.loc[legacy["metric"].eq("mismatch")].assign(check="adjusted_return_legacy_pair"))
    krx = load_krx(krx_path)
    strict = p.loc[p["prev_session_same_spell"] & p["r_raw"].notna(), KEY + ["pos", "r_raw"]].merge(
        krx, on=KEY, validate="one_to_one",
    )
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    strict = strict[strict["pos"].sub(strict["prev_dt"].map(pos)).eq(1)
                    & strict["adj_close"].gt(0) & strict["prev_adj"].gt(0)].copy()
    strict["tol"] = (0.5 / strict["adj_close"] + 0.5 / strict["prev_adj"]) * (1 + strict["r_krx"].abs())
    strict["match"] = strict["r_raw"].sub(strict["r_krx"]).abs().le(strict["tol"])
    check(rows, "12", "adjusted_return_strict_pair", "2014–2023 consecutive official sessions within spell",
          len(strict), (~strict["match"]).sum(), "exclude discontinuous comparison pairs")
    if (~strict["match"]).any():
        cases.append(strict.loc[~strict["match"]].assign(check="adjusted_return_strict_pair"))
    patched = patch_review(root, daily, anomaly)
    patched["halt_restricted"] = covered_days(patched, restrictions, "restrict_start", "restrict_end")
    for day, g in patched.groupby("dt"):
        label = f"{day:%Y-%m-%d} {g['market'].iat[0]}"
        flag = g["flag_unusual_value"].eq(True)
        matched = g["close"].notna()
        check(rows, "12", "pr20_unusual", label, len(g), flag.sum(), "retain KRX flag by exact market/code/date")
        check(rows, "12", "pr20_provider_close_unlinked", label, len(g), (~matched).sum(),
              "compare existing sample only", "different date and sample coverage")
        check(rows, "12", "pr20_legacy_anomaly_overlap", label, flag.sum(),
              (flag & g["legacy_anomaly"]).sum(), "record intersection of KRX and legacy flags")
        check(rows, "12", "pr20_quoted_zero_return_confirmed", label, flag.sum(),
              (flag & ~pd.to_numeric(g["raw_fluc_rt"], errors="coerce").eq(0)).sum(),
              "compare KRX quoted move to provider anomaly")
        check(rows, "15", "pr20_unusual_halt_overlap", label, flag.sum(), (flag & g["halt_restricted"]).sum(),
              "compare KRX unusual flags to stored restrictions")
        check(rows, "12", "pr20_close_mismatch", label, matched.sum(),
              (matched & ~g["close_match"].eq(True)).sum(), "retain observed definitions")
        check(rows, "12", "pr20_volume_mismatch", label, matched.sum(),
              (matched & ~g["volume_match"].eq(True)).sum(), "retain observed definitions")
    cases.append(patched.loc[patched["flag_unusual_value"].eq(True)].assign(check="pr20_unusual"))
    raw_zero = daily["volume"].eq(0) & daily["base"].gt(0) & daily["close"].gt(0) & daily["close"].ne(daily["base"])
    check(rows, "12", "zero_volume_nonzero_formula", "full legacy daily, structural audit",
          daily["volume"].eq(0).sum(), raw_zero.sum(), "audit separately from causal or performance analysis")
    zero_rows = daily.loc[daily["volume"].eq(0) & daily["close"].gt(0), MARKET_KEY + ["close", "base"]]
    published = zero_rows.merge(old, on=KEY, how="left", validate="one_to_one")
    published = published[published["r"].notna() & published["r"].ne(0)]
    check(rows, "12", "zero_volume_nonzero_pr11", "full PR #11, structural audit",
          len(zero_rows), len(published), "compare legacy masked return instead of unmasked formula")
    outside = published[~published["dt"].dt.year.between(FIRST_YEAR, LAST_YEAR)]
    for year, group in outside.groupby(outside["dt"].dt.year):
        quotes, _ = compatible_quotes(root, year)
        reconciled = group.merge(quotes, on=MARKET_KEY, how="left", validate="one_to_one")
        corroborated = (reconciled["close"].eq(reconciled["krx_close"]) & reconciled["krx_volume"].eq(0)
                        & reconciled["flag_unusual_value"].eq(True))
        check(rows, "12", "zero_volume_nonzero_pr11_krx_match", f"{year} structural audit", len(group),
              (~corroborated).sum(), "close, zero volume and KRX unusual flag matched together")


def audit_halts(root, daily, flags, calendar, rows, cases):
    h = pd.read_parquet(root / PROCESSED / "halt/trading_suspension_history_v3.parquet")
    restrictions = pd.read_parquet(root / PROCESSED / "halt/trading_restrictions.parquet")
    require_keys(h, ["episode_id"], "halt history")
    require_keys(restrictions, ["episode_id"], "trading restrictions")
    dates_and_volume = daily[KEY + ["close", "volume"]].rename(columns={v: k for k, v in DAILY_COLS.items()})
    rebuilt = finalize_halts(h, LegacyHaltCalendar(dates_and_volume))
    expected = restrictions.set_index("episode_id").sort_index()
    actual = rebuilt.set_index("episode_id").reindex(index=expected.index, columns=expected.columns)
    equal = actual.eq(expected).fillna(False) | (actual.isna() & expected.isna())
    check(rows, "15", "finalizer_reproduction", "all stored episodes", len(expected),
          (~equal.all(axis=1)).sum(), "replay original finalizer in memory from saved v3")
    cal = pd.DatetimeIndex(calendar)
    joined = h.merge(restrictions, on="episode_id", how="outer", suffixes=("", "_final"),
                     indicator=True, validate="one_to_one")
    tests = [
        ("episode_id_unlinked", joined["_merge"].ne("both"), "compare history and final intervals"),
        ("history_stock_code_missing", joined["stock_code"].isna(), "keep unresolved history codes"),
        ("final_stock_code_missing", joined["stock_code_final"].isna(), "cannot attach to daily panel"),
        ("final_start_missing", joined["restrict_start"].isna(), "retain unknown start separately"),
        ("core_bounds_inverted", joined["core_end"].lt(joined["core_start"]), "ignore inverted core; use final bounds"),
        ("final_bounds_inverted", joined["restrict_end"].lt(joined["restrict_start"]), "flag reversed final bounds"),
        ("estimated_resume_missing", joined["resume_dt_est"].isna(), "retain open or unconfirmed resume status"),
        ("resume_before_estimated_end", joined["resume_dt_est"].lt(joined["halt_end_dt_est"]),
         "check inverted dates; no automatic repair"),
        ("resume_same_day_as_estimated_end", joined["resume_dt_est"].eq(joined["halt_end_dt_est"]),
         "daily data cannot establish intraday order"),
    ]
    for name, col in (("restriction_start_off_session", "restrict_start"),
                      ("restriction_end_off_session", "restrict_end"), ("resume_off_session", "resume_dt_est")):
        in_cal = joined[col].between(cal.min(), cal.max())
        tests.append((name, in_cal & ~joined[col].isin(cal), "flag calendar differences; retain legacy dates"))
    for name, mask, treatment in tests:
        check(rows, "15", name, "all stored episodes", len(joined), mask.sum(), treatment)
    for preferred, group in joined.groupby("is_preferred"):
        check(rows, "15", "final_stock_code_missing", "preferred" if preferred else "other", len(group),
              group["stock_code_final"].isna().sum(), "retain without a daily code linkage")
    for name in ("core_bounds_inverted", "final_bounds_inverted", "resume_before_estimated_end"):
        mask = next(mask for label, mask, _ in tests if name == label)
        cases.append(joined.loc[mask, ["episode_id", "stock_code", "core_start", "core_end", "restrict_start",
                                      "restrict_end", "resume_dt_est"]].assign(check=name).rename(
                                          columns={"stock_code": "code", "resume_dt_est": "dt"}))
    legacy = load_csv(root, PROCESSED / "universe/resume_base_reset_flags.csv")
    codes = daily.loc[daily["code"].isin(legacy["code"]) & daily["close"].notna()]
    codes = codes.merge(flags[KEY + ["spell_id"]], on=KEY, how="inner", validate="one_to_one")
    reviewed = review_resumptions(root, codes, legacy, h)
    dev = reviewed[reviewed["event_date"].dt.year.between(FIRST_YEAR, LAST_YEAR)]
    target = dev.loc[dev["legacy_status"].eq("보유손익 불확실")]
    for value, group in dev.groupby("legacy_status"):
        check(rows, "15", "resume_legacy_price_reset_category", value, len(group), len(group),
              "retain stored category from base and share-count ratios; rights remain separate")
    bounds = flags.groupby(["code", "spell_id"])["dt"].agg(first="min", last="max").reset_index()
    multi = bounds[bounds["code"].duplicated(keep=False)]
    crossings = multi.merge(restrictions, left_on="code", right_on="stock_code", how="inner")
    hits = crossings.loc[crossings["restrict_start"].le(crossings["last"])
                         & (crossings["restrict_end"].isna() | crossings["restrict_end"].ge(crossings["first"]))]
    check(rows, "15", "restrictions_crossing_multiple_spells", "episodes linked to multi-spell codes",
          crossings["episode_id"].nunique(), hits.loc[hits["episode_id"].duplicated(), "episode_id"].nunique(),
          "review combined date intervals for every multi-spell code")
    check(rows, "15", "last_traded_close_missing", "all stored base resets, structural audit", len(reviewed),
          reviewed["last_positive_volume_close"].isna().sum(), "same spell, earlier positive-volume close")
    check(rows, "15", "pre_halt_quote_changed", "all stored base resets, structural audit", len(reviewed),
          reviewed["halted_quote_changed"].eq(True).sum(), "retain both prices for sensitivity")
    check(rows, "15", "pr12_resume_status_reproduction", "development, legacy uncertain resets", len(target),
          target["holder_return_use"].ne(target["pr12_holder_return_use"]).sum(),
          "recompute same-spell last trade and reviewed official holder terms")
    for value, group in target.groupby("holder_return_use"):
        check(rows, "15", "resume_holding_use", value, len(group), len(group),
              "apply listed restriction; retain all price rows")
    check(rows, "15", "resume_actual_cash_missing", "development, legacy uncertain resets", len(target),
          target["actual_cash"].isna().sum(), "leave actual cash missing", "shareholder receipts unavailable")
    for name, mask in (
        ("resume_last_trade_missing", target["last_positive_volume_close"].isna()),
        ("resume_previous_quote_changed", target["halted_quote_changed"].eq(True)),
        ("same_day_end_notice_missing", target["resume_notice_receipt"].isna()),
        ("stale_episode_link", target["stale_halt_episode_link"].eq(True)),
    ):
        check(rows, "15", name, "development, legacy uncertain resets", len(target), mask.sum(),
              "store evidence and holding comparison separately")
    cases.append(dev.rename(columns={"event_date": "dt"}).assign(check="resume_holding_review"))
    receipt = h["end_rcept_no"].astype("str").str.fullmatch(r"[0-9]{14}").fillna(False)
    notices = h.loc[receipt, ["stock_code", "resume_dt_est"]].dropna().drop_duplicates()
    notices = notices.rename(columns={"stock_code": "code", "resume_dt_est": "dt"})
    published = h[["episode_id", "start_notice_dt"]].assign(
        start_notice_date=lambda x: dates(x["start_notice_dt"]).dt.normalize(),
    ).drop(columns="start_notice_dt")
    restrictions = restrictions.merge(published, on="episode_id", validate="one_to_one")
    return restrictions, notices, legacy


def build_year(root, year, panel, returns, snapshots, restrictions, notices, resets, anomaly, indices, rows, cases):
    scope = str(year)
    fields = KEY + ["r_raw", "r", "spell_id", "in_universe", "first_in_universe_day", "first_spell_day",
                    "prev_session_same_spell", "prev_session_positive_volume", "boundary_type"]
    p = panel.merge(returns[fields], on=KEY, how="left", validate="one_to_one")
    p["spell_id"] = p["spell_id"].astype("Int64")
    p["in_universe"] = p["in_universe"].astype("boolean")
    ids, id_excluded = securities(root, year)
    quotes, quote_excluded = compatible_quotes(root, year)
    p = apply_historical_market(p, ids, quotes)
    market_conflict = p["provider_market"].notna()
    corrected = market_conflict & p["provider_market"].ne(p["market"])
    check(rows, "combined", "provider_market_reconciliation", scope, market_conflict.sum(),
          (market_conflict & ~corrected).sum(), "adopt dated KRX market only when close and volume agree")
    market_cases = p.loc[market_conflict, MARKET_KEY + ["provider_market", "close", "volume"]]
    market_cases = market_cases.assign(check="provider_market_reconciliation", krx_market_applied=corrected[market_conflict])
    cases.append(pd.concat([
        market_cases.loc[~market_cases["krx_market_applied"]],
        market_cases.loc[market_cases["krx_market_applied"]].head(5),
    ]))
    p = p.merge(ids, on=MARKET_KEY, how="left", validate="one_to_one")
    missing_security = p.loc[p["close"].notna() & p["isin"].isna(), KEY + ["in_universe"]]
    found_other_market = pd.MultiIndex.from_frame(missing_security[KEY]).isin(pd.MultiIndex.from_frame(ids[KEY]))
    for name, mask in (("krx_security_market_mismatch", found_other_market),
                       ("krx_security_code_date_absent", ~found_other_market)):
        check(rows, "combined", name, scope, len(missing_security), mask.sum(),
              "retain provider market; resolve transfers using dated market and issuer history")
    p = join_industry(p, snapshots)
    p = add_trading_states(p, restrictions, notices, resets)
    p = p.merge(quotes, on=MARKET_KEY, how="left", validate="one_to_one")
    p = p.merge(anomaly[KEY + ["legacy_anomaly", "legacy_anomaly_type"]], on=KEY, how="left", validate="one_to_one")
    p["legacy_anomaly"] = p["legacy_anomaly"].fillna(False)
    p["krx_unusual_value"] = p["flag_unusual_value"].fillna(False)
    quality = price_quality(p)
    p["krx_close_conflict"] = quality["close_conflict"]
    p["return_anomaly"] = p["legacy_anomaly"] | p["krx_unusual_value"] | p["krx_close_conflict"]
    p["zero_volume_nonzero_return"] = p["volume"].eq(0) & p["r_raw"].notna() & p["r_raw"].ne(0)
    available = p["dt"].ge(p["industry_available_date"]) & p["dt"].gt(p["industry_date"])
    used_label = p["industry_raw"].notna()
    if (used_label & ~available).any() or len(p) != len(panel) or p.duplicated(KEY).any():
        raise ValueError(f"{year}: join changed the daily panel or used a future industry label")
    disallowed = [
        ("provider_close_missing", p["close"].isna()),
        ("invalid_price", ~p["base"].gt(0) | ~p["close"].gt(0)),
        ("off_calendar", p["pos"].isna()),
        ("universe_unavailable_or_off", ~p["in_universe"].eq(True).fillna(False)),
        ("first_spell_or_universe_day", p["r"].isna()),
        ("halt_notice_known", p["halt_restricted_notice_known"]),
        ("positive_execution_unobserved", ~p["volume"].gt(0)),
        ("security_identity_unverified", p["isin"].isna()),
        ("listing_day", p["listing_date"].eq(p["dt"])),
        ("return_anomaly_requires_review", p["return_anomaly"]),
        ("previous_session_without_same_spell_trade", ~p["prev_session_positive_volume"].eq(True)),
    ]
    p["use_restriction"] = np.select([v.fillna(False).to_numpy(bool) for _, v in disallowed],
                                      [k for k, _ in disallowed], default="")
    p["signal_eligible"] = p["use_restriction"].eq("") & p["tradable"].eq(True).fillna(False)
    p["market_return"], p["market_n_peers"] = leave_one_out(p, ["dt", "market"], p["signal_eligible"])
    p["industry_return"], p["industry_n_peers"] = leave_one_out(
        p, ["dt", "market", "taxonomy_version", "industry_raw"], p["signal_eligible"],
    )
    p = p.merge(indices, on=["market", "dt"], how="left", validate="many_to_one")
    observed = p["close"].notna()
    zero = p["volume"].eq(0) & observed
    zero_rows = p.loc[p["zero_volume_nonzero_return"]].copy()
    in_pr11 = zero_rows["r"].notna() & zero_rows["r"].ne(0)
    pr11_zero = zero_rows.loc[in_pr11]
    krx_confirmed = (pr11_zero["krx_close"].eq(pr11_zero["close"]) & pr11_zero["krx_volume"].eq(0)
                     & pr11_zero["krx_unusual_value"])
    check(rows, "12", "zero_volume_nonzero_pr11", scope, zero.sum(), in_pr11.sum(),
          "reference masked PR #11 r; no observed execution")
    check(rows, "12", "zero_volume_nonzero_pr11_krx_match", scope, len(pr11_zero), (~krx_confirmed).sum(),
          "confirm close, zero volume and KRX unusual flag; keep cause unknown without session evidence")
    zero_conditions = [zero_rows["halt_observed_core"], zero_rows["halt_core"], zero_rows["halt_restricted"],
                       zero_rows["in_universe"].eq(False),
                       zero_rows["first_spell_day"].eq(True), zero_rows["legacy_anomaly"]]
    zero_rows["zero_volume_context"] = np.select(
        [mask.fillna(False).to_numpy(bool) for mask in zero_conditions],
        ["halt_observed_core", "halt_estimated_core", "conservative_halt_margin",
         "out_of_universe", "first_spell_day", "legacy_price_limit_flag"],
        default="no_confirmed_cause",
    )
    for reason, g in zero_rows.groupby("zero_volume_context"):
        check(rows, "12", "zero_volume_nonzero_context", f"{year} {reason}", len(g), len(g),
              "retain formula and block signal", "context does not establish corporate action or payment")
    detail = MARKET_KEY + ["volume", "base", "close", "r_raw", "r", "halt_core", "halt_restricted",
                           "legacy_anomaly_type", "zero_volume_context"]
    cases.append(zero_rows[detail].assign(check="zero_volume_nonzero_context"))
    tests = [
        ("19_security_source_exclusion", len(ids) + id_excluded, id_excluded, "exclude ambiguous KRX keys from joins"),
        ("20_quote_source_exclusion", len(quotes) + quote_excluded, quote_excluded, "exclude ambiguous KRX keys from joins"),
        ("unlinked_krx_security", observed.sum(), (observed & p["isin"].isna()).sum(), "block signal"),
        ("unlinked_krx_quote", observed.sum(), (observed & ~quality["quote_linked"]).sum(), "record coverage"),
        ("krx_only_quote_keys", len(quotes), len(quotes) - quality["quote_linked"].sum(), "keep provider panel scope"),
        ("krx_unadjusted_close_conflict", (p["krx_volume"].gt(0) & p["volume"].gt(0)).sum(),
         quality["close_conflict"].sum(), "block signal; retain both definitions for audit"),
        ("krx_volume_conflict", quality["quote_linked"].sum(), quality["volume_conflict"].sum(), "compare trade quantities"),
        ("krx_implied_base_conflict", quality["base_comparable"].sum(),
         (quality["base_comparable"] & quality["base_difference"].ne(0)).sum(), "diagnostic proxy; keep provider base"),
        ("krx_quoted_change_pct_conflict", quality["base_comparable"].sum(),
         (quality["base_comparable"] & quality["return_pct_difference"].abs().gt(0.005000001)).sum(),
         "compare percentage-point rounding; keep provider base"),
        ("zero_volume_without_core", zero.sum(), (zero & ~p["halt_core"]).sum(), "no execution is not proof of a halt"),
        ("retrospective_restriction_before_notice", p["halt_restricted"].sum(),
         (p["halt_restricted"] & ~p["halt_restricted_notice_known"]).sum(), "keep as audit flag only"),
        ("positive_volume_on_restricted_day", p["halt_restricted"].sum(),
         (p["halt_restricted"] & p["volume"].gt(0)).sum(), "block by date only when a start notice is known"),
        ("signal_eligible_in_halt_core", p["signal_eligible"].sum(),
         (p["signal_eligible"] & p["halt_core"]).sum(), "inspect any signal overlapping a halt core"),
        ("legacy_return_missing", observed.sum(), (observed & p["r"].isna()).sum(), "keep universe and spell boundaries"),
        ("signal_filtered", observed.sum(), (observed & ~p["signal_eligible"]).sum(), "preserve row with reason"),
        ("industry_unlinked", observed.sum(), (observed & ~used_label).sum(), "omit unlinked labels from benchmark"),
        ("industry_label_used_too_early", used_label.sum(), (used_label & ~available).sum(),
         "require prior snapshot and derived next-session availability"),
        ("signal_eligible_index_missing", p["signal_eligible"].sum(),
         (p["signal_eligible"] & p["market_index_return"].isna()).sum(), "use PR #23 verified KRX close series"),
        ("industry_peer_missing", p["signal_eligible"].sum(),
         (p["signal_eligible"] & p["industry_return"].isna()).sum(), "no industry adjustment without at least one peer"),
        ("after_join_duplicate_or_lost", len(panel), 0, "one row per original provider code/date"),
    ]
    for name, total, n, treatment in tests:
        area = "15" if name in ("zero_volume_without_core", "positive_volume_on_restricted_day", "signal_eligible_in_halt_core",
                                 "retrospective_restriction_before_notice") else (
            "11" if name.startswith("industry") else "combined")
        check(rows, area, name, scope, total, n, treatment)
    overlap = p["legacy_anomaly"] & p["krx_unusual_value"]
    check(rows, "12", "legacy_and_krx_unusual_overlap", scope, p["krx_unusual_value"].sum(),
          overlap.sum(), "compare flag definitions by exact joined key")
    part = p.assign(year=year, observed_close=observed, available_return=p["r"].notna(),
                    n=1, usable_industry=p["industry_return"].notna())
    coverage = part.groupby(["year", "market", "industry_raw", "common_sector"], dropna=False, observed=True).agg(
        total=("n", "sum"), observed_close=("observed_close", "sum"),
        valid_return=("available_return", "sum"), signal_eligible=("signal_eligible", "sum"),
        industry_benchmark=("usable_industry", "sum"), securities=("isin", "nunique"),
        median_other_securities=("industry_n_peers", "median"), min_other_securities=("industry_n_peers", "min"),
    ).reset_index()
    drop = ["price_basis", "flag_unusual_value", "flag_join_excluded", "krx_change", "krx_change_pct",
            "krx_close", "krx_volume"]
    return p.drop(columns=drop).sort_values(["dt", "market", "code"]), coverage


def audit_a_windows(path, rows):
    """Count candidate rows with 120 valid past sessions before any threshold."""
    p = pd.read_parquet(path, columns=[
        "code", "dt", "pos", "market", "spell_id", "isin", "signal_eligible", "market_index_return", "industry_return",
    ], filters=[("signal_eligible", "=", True)])
    usable = p["market_index_return"].notna() & p["industry_return"].notna()
    p = p.loc[usable].sort_values(KEY)
    # Compare one column at a time before combining their Boolean arrays.
    # String columns and nullable integer columns use distinct pandas backends.
    boundary = p["pos"].diff().ne(1).fillna(True).to_numpy(bool)
    for column in ("code", "spell_id", "isin", "market"):
        boundary |= p[column].ne(p[column].shift()).fillna(True).to_numpy(bool)
    p["past_sessions"] = p.groupby(boundary.cumsum()).cumcount()
    for (year, market), group in p.groupby([p["dt"].dt.year, "market"]):
        check(rows, "combined", "a_120_session_history_missing", f"{year} {market}", len(group),
              group["past_sessions"].lt(120).sum(),
              "count past consecutive same-security sessions with official market and peer industry returns")


def run(root, output, tables):
    """Produce the analysis and diagnostic tables at fresh output paths."""
    destinations = [output, *(tables / name for name in (
        "validation_checks.csv", "industry_snapshot_coverage.csv", "analysis_coverage.csv",
        "review_cases.csv", "run_manifest.json",
    ))]
    present = [str(path) for path in destinations if path.exists()]
    if present:
        raise FileExistsError("Choose fresh outputs; existing paths: " + ", ".join(present))
    rows, cases, coverage = [], [], []
    src_calendar = pd.read_parquet(root / QUOTE_RUN / "prior/calendar.parquet", columns=["date", "is_session"])
    calendar = pd.DatetimeIndex(dates(src_calendar.loc[src_calendar["is_session"], "date"])).sort_values()
    if calendar.has_duplicates:
        raise ValueError("duplicate official trading sessions")
    indices = market_index_returns(root, calendar)
    daily = load_daily(root)
    flags = load_flags(root)
    start, stop = pd.Timestamp(FIRST_YEAR, 1, 1), pd.Timestamp(LAST_YEAR + 1, 1, 1)
    dev = daily.loc[daily["dt"].ge(start) & daily["dt"].lt(stop)].copy()
    p = validated_returns(dev, flags[flags["dt"].lt(stop)], calendar)
    snapshots, snapshot_coverage = audit_industry(root, calendar, p[MARKET_KEY + ["spell_id", "close"]], rows, cases)
    anomaly = load_csv(root, PROCESSED / "universe/anomaly_flags.csv").rename(columns={"type": "legacy_anomaly_type"})
    anomaly["legacy_anomaly"] = True
    restrictions, notices, resets = audit_halts(root, daily, flags, calendar, rows, cases)
    audit_prices(root, daily, p, anomaly, calendar, restrictions, rows, cases)
    del daily, flags
    dev["pos"] = dev["dt"].map(pd.Series(np.arange(len(calendar)), index=calendar)).astype("Int32")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    with temporary.open("xb") as stream:
        try:
            writer = None
            try:
                for year in range(FIRST_YEAR, LAST_YEAR + 1):
                    panel, stats = build_year(root, year, dev[dev["dt"].dt.year.eq(year)],
                                              p[p["dt"].dt.year.eq(year)], snapshots, restrictions, notices, resets,
                                              anomaly, indices, rows, cases)
                    table = pa.Table.from_pandas(panel, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(stream, table.schema, compression="zstd")
                    writer.write_table(table.cast(writer.schema))
                    coverage.append(stats)
                    print(f"{year}: {len(panel):,} rows, {int(panel['signal_eligible'].sum()):,} eligible", flush=True)
            finally:
                if writer is not None:
                    writer.close()
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        if pq.ParquetFile(temporary).metadata.num_rows != len(dev):
            raise ValueError("Parquet readback row count does not match provider rows")
        audit_a_windows(temporary, rows)
    except BaseException:
        temporary.unlink()
        raise
    temporary.rename(output)
    tables.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("validation_checks.csv", pd.DataFrame(rows)),
        ("industry_snapshot_coverage.csv", snapshot_coverage),
        ("analysis_coverage.csv", pd.concat(coverage, ignore_index=True)),
        ("review_cases.csv", pd.concat(cases, ignore_index=True)),
    ]:
        frame.to_csv(tables / name, index=False, encoding="utf-8-sig", mode="x")
    raw_inputs = [
        root / DAILY, root / "data/raw/krx/adj_12003/krx_12003_adj_raw_all.csv",
        *sorted((root / "data/raw/krx/industry_12025").glob("*.csv")),
    ]
    raw_digests = {}
    for item in raw_inputs:
        with item.open("rb") as source:
            raw_digests[item.relative_to(root).as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = {
        "branch_base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "pr12_evidence_ref": PR12_REF, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "development_years": [FIRST_YEAR, LAST_YEAR], "rows": len(dev), "raw_sha256": raw_digests,
        "calendar": (QUOTE_RUN / "prior/calendar.parquet").as_posix(),
        "market_indices": (QUOTE_RUN / "prior/market_indices.parquet").as_posix(),
        "market_index_verification": "data/processed/06_market_data_validation/krx_index_disagreements.csv",
        "quote_directory": (QUOTE_RUN / "krx_quotes").as_posix(),
        "securities_directory": SECURITY_RUN.as_posix(),
        "python": sys.version.split()[0], "pandas": pd.__version__, "pyarrow": pa.__version__,
    }
    with (tables / "run_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return output, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, args.output or root / PROCESSED / STAGE / "research_input.parquet",
        args.tables or root / "outputs" / STAGE / "tables")
