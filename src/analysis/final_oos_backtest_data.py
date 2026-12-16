"""STEP 45 point-in-time signals, verified return labels and investment inputs."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .valuation_core.inputs import forward_labels
from . import vqcm_ablation_evaluation as ablation
from . import vqcm_baseline_data as baseline
from . import vqcm_feature_selection as features
from . import vqm_weight_optimization as weights
from src.paper_investment import bridge_events


KEY = features.LISTING_KEY
SECURITY = KEY[1:]
MODELS = ("A", "B", "C", "D", "E")
ROOT = Path(__file__).resolve().parents[2]
PRIOR = "data/processed/05_data_collection/run_20261204_190320_742594/prior"
BASE = "data/processed/final_preprocessing"
RAW_FIELDS = ["dt", "market", "code", "isin", "listing_date", "spell", "corp_code",
              "vendor_name", "security_group", "share_class", "close", "krx_close", "krx_price_agrees",
              "price_observed", "volume", "halt_confirmed", "observed_eligible", "trading_status",
              "issuer_available_on", "issuer_evidence_verified"]
RANK_GROUPS = {"A": "LOW_PBR", "B": "LOW_VOL", "C": "VQM_VE", "D": "G_3_2_5", "E": "VM"}
REASONS = {"A": "시장의 낮은 양수 PBR", "B": "과거 60거래일의 낮은 원시 변동성",
           "C": "7개 변수의 방향 조정 순위 균등", "D": "V 30%·Q 20%·M 50% 가중 순위",
           "E": "저변동성 1차 통과 후 VM 5개 변수 균등 순위"}


@dataclass
class Inputs:
    paths: dict
    audit: list
    hashes: dict
    signals: pd.DataFrame
    selected: pd.DataFrame
    scores: pd.DataFrame
    index: pd.DataFrame
    sessions: pd.DatetimeIndex
    executions: dict
    quotes: pd.DataFrame
    events: pd.DataFrame
    dividends: pd.DataFrame
    settings: dict


def source_paths(root):
    paths = {"index": root / PRIOR / "market_indices.parquet", "delisting_master": root / PRIOR / "delistings.parquet"}
    for year in (2024, 2025, 2026):
        for item in ("daily", "delisted_price_supplement"):
            paths[year, item] = root / BASE / f"evaluation/{item}/{year}.parquet"
        for item in ("corporate_actions", "delisting_settlement", "dividends"):
            paths[year, item] = root / BASE / f"reference/{item}/{year}.parquet"
        paths[year, "path"] = root / f"data/processed/34_relaxed_analysis_panel/evaluation/year={year}/daily.parquet"
        paths[year, "turnover"] = root / f"data/processed/36_delisted_dart_api_recovery/evaluation/year={year}/month_panel.parquet"
    return paths


def read_config(root, settings):
    step44_path = root / settings["step44_config"]
    step44 = json.loads(step44_path.read_text(encoding="utf-8"))
    step43_path = root / step44["step43_config"]
    step43 = json.loads(step43_path.read_text(encoding="utf-8"))
    step42_path = root / step43["step42_config"]
    step42 = json.loads(step42_path.read_text(encoding="utf-8"))
    step41_path = root / step42["step41_config"]
    step41 = json.loads(step41_path.read_text(encoding="utf-8"))
    return step44, step43, step42, step41, [step44_path, step43_path, step42_path, step41_path]


def verify_prior(root, settings, step44, step43, step42, audit):
    folder = root / settings["step44_results"]
    manifest_path = folder / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior_path = folder / "tables/final_model_candidates.csv"
    if features.sha256(prior_path) != manifest["output_sha256"]["tables/final_model_candidates.csv"]:
        raise ValueError("Published STEP 44 candidate specification changed")
    candidates = pd.read_csv(prior_path).set_index("model")
    for model, key in RANK_GROUPS.items():
        declared = settings["models"][model]
        if declared["score"] != key or candidates.loc[model, "score"] != key:
            raise ValueError(f"STEP 44 score differs for {model}")
        if "weights" in declared:
            requested = [float(Fraction(w)) for w in declared["weights"]]
            if not np.allclose(requested, candidates.loc[model, weights.WEIGHTS].to_numpy(dtype=float),
                               rtol=0., atol=1e-15):
                raise ValueError(f"STEP 44 weight differs for {model}")
    expected = {name: row["direction"] for name, row in manifest["directions"].items()
                if name in settings["signal_directions"]}
    groups = {g: step43["groups"][g] for g in ("V", "Q", "M")}
    rule = step44["two_stage"]
    if (expected != settings["signal_directions"] or groups != settings["feature_groups"]
            or not step44["common_sample"] == "S9" or settings["sample"] != "STEP44_S9"
            or settings["formation"]["final_divisor"] != rule["final_divisor"]
            or settings["formation"]["minimum_if_stage_one_nonempty"] != rule["minimum_if_stage_one_nonempty"]
            or set(step42["features_9"]) != {f for group in step43["groups"].values() for f in group}):
        raise ValueError("STEP 45 did not preserve the STEP 44 S9, directions or selection rule")
    audit.append(dict(check="frozen_step44_specification", scope="A-E", records=5, violations=0))
    return [manifest_path, prior_path]


def security_ids(frame):
    return (frame.market.astype("string") + ":" + frame.code.astype("string").str.zfill(6) + ":"
            + frame["isin"].astype("string") + ":" + frame.listing_date.dt.strftime("%Y%m%d")
            + ":" + frame.spell.astype("string"))


def raw_close_inputs(paths, start):
    px = pd.concat([pd.read_parquet(paths[y, "daily"], columns=RAW_FIELDS) for y in (2024, 2025, 2026)],
                   ignore_index=True)
    px = bridge_events.dated(px, "dt", "listing_date", "issuer_available_on")
    px = px.loc[px.market.isin(["KOSPI", "KOSDAQ"]) & px["isin"].notna() & px.listing_date.notna()
                & px.spell.notna() & px.dt.ge(start)].copy()
    px["security_id"] = security_ids(px)
    idx = pd.read_parquet(paths["index"], columns=["date", "market", "close", "source_agrees"])
    idx = bridge_events.dated(idx.rename(columns={"date": "dt"}), "dt")
    idx = idx.loc[idx.market.isin(["KOSPI", "KOSDAQ"]) & idx.source_agrees.eq(True) & idx.close.gt(0)].copy()
    idx = idx.sort_values(["market", "dt"]).reset_index(drop=True)
    idx["pos"] = idx.groupby("market").cumcount()
    verified_days = px.loc[px.krx_price_agrees.eq(True) & px.krx_close.gt(0) & px.volume.gt(0)]
    dates = idx.pivot(index="dt", columns="market", values="close").dropna().index
    daily_days = verified_days.groupby("dt").market.nunique()
    common = dates.intersection(daily_days.index[daily_days.eq(2)])
    if common.empty:
        raise ValueError("No reconciled market-index and equity price sessions")
    last = common.max()
    sessions = dates[(dates >= start) & (dates <= last)]
    if not sessions.equals(common):
        raise ValueError("An entire OOS trading session has unverified equity prices")
    return px.loc[px.dt.le(last)].copy(), idx, sessions


def load_signals(panel_path, roa_path, settings, prior, paths, px, sessions, idx, audit):
    step44, step43, step42, step41, _ = prior
    f9 = step42["features_9"]
    source_features = step41["features"]
    descriptors = ["corp_code", "close", "industry_raw", "industry_available_on", "krx_pbr", "krx_bps", "krx_bps_available_on",
                   "ctl_mcap", "ctl_mcap_available_on", "signal_tradable", "is_spac", "partial_month"]
    columns = [*KEY, *descriptors, *features.LABEL_FIELDS, step41["label"]["column"]]
    for name, spec in source_features.items():
        raw = spec["column"]
        if name in ("roa", "turnover"):
            continue
        columns.extend([raw, f"{raw}_available_on"])
        if spec["group"] in ("Q", "C"):
            columns.append(f"{raw}_period_end")
        if spec["group"] == "C":
            columns.extend(f"{raw}_{field}" for field in ("receipt", "scope", "corp_code"))
    dates = [("dt", ">=", sessions.min()), ("dt", "<=", sessions.max())]
    raw = pd.read_parquet(panel_path, columns=list(dict.fromkeys(columns)), filters=dates)
    audit += [dict(check="oos_source_signals", scope="panel", records=len(raw), violations=0, through=raw.dt.max()),
              dict(check="source_h60_labels", scope="panel", records=raw[step41["label"]["column"]].count(),
                   violations=0, detail="rebuild_from_verified_STEP34_paths"),
              dict(check="incomplete_month_signals_excluded", scope="formation", records=int(raw.partial_month.sum()),
                   violations=0)]
    full_calendar = idx.loc[idx.dt.ge(sessions.min())].groupby(
        ["market", idx.loc[idx.dt.ge(sessions.min()), "dt"].dt.to_period("M")]
    ).dt.max()
    complete = raw.loc[~raw.partial_month.eq(True) & ~raw.is_spac.eq(True)].copy()
    month_key = pd.MultiIndex.from_arrays([complete.market, complete.dt.dt.to_period("M")])
    if not np.array_equal(complete.dt.to_numpy(), full_calendar.reindex(month_key).to_numpy()):
        raise ValueError("A usable STEP 39 signal is not an observed exchange month-end")
    turns = [paths[y, "turnover"] for y in sessions.year.unique()]
    scored, excluded = features.trading_features(complete, source_features, roa_path, turns, dates)
    for field, count in excluded.items():
        audit.append(dict(check="point_in_time_value_filtered", scope=field, records=count, violations=0))
    names = pd.concat([pd.read_parquet(path, columns=[*KEY, "security_name", "share_class"]) for path in turns],
                      ignore_index=True)
    metadata = px[[*KEY, "vendor_name", "share_class", "security_group"]].rename(columns={"share_class": "vendor_class"})
    issuer_valid = px.issuer_available_on.le(px.dt) & px.issuer_evidence_verified.eq(True)
    metadata["dated_issuer"] = px.corp_code.where(issuer_valid)
    metadata = metadata.loc[metadata.dt.isin(scored.dt.unique())]
    if metadata.duplicated(KEY).any():
        raise ValueError("Dated quote names are ambiguous")
    scored = scored.merge(names, on=KEY, how="left", validate="one_to_one").merge(
        metadata, on=KEY, how="left", validate="one_to_one"
    )
    # STEP 36's OOS universe is the common-stock release; the raw quote class fills
    # the identification flag when the turnover observation is unavailable.
    common = scored.share_class.astype("string").fillna(scored.vendor_class.astype("string")).eq("보통주")
    audit.append(dict(check="not_verified_common_stock", scope="formation", records=int((~common).sum()), violations=0))
    scored = scored.loc[common].copy()
    scored["name_source"] = np.select([scored.security_name.notna(), scored.vendor_name.notna()],
                                      ["STEP36_dated_name", "daily_dated_vendor_name"], default="unverified")
    scored["company_name"] = scored.security_name.combine_first(scored.vendor_name)
    scored["corp_code"] = scored.corp_code.astype("string").fillna(scored.dated_issuer.astype("string"))
    scored["industry"] = scored.industry_raw.where(scored.industry_available_on.le(scored.dt))
    scored["bps"] = scored.krx_bps.where(scored.krx_bps_available_on.le(scored.dt))
    scored["market_cap_krw"] = scored.ctl_mcap.where(scored.ctl_mcap_available_on.le(scored.dt))
    scored["month"] = scored.dt.dt.to_period("M").dt.to_timestamp()
    scored["security_id"] = security_ids(scored)
    scored = scored.sort_values(KEY, ignore_index=True)
    scored["S9"] = scored[f9].notna().all(axis=1)
    scored["eligible_key"] = True
    rank_fields = list(settings["signal_directions"])
    oriented = baseline.market_percentiles(scored, rank_fields).multiply(settings["signal_directions"])
    group_scores, reference = weights.score_design(oriented, scored, step43["groups"])
    exact = weights.weight_grid(10).loc[["G_3_2_5"]]
    reference = reference.join(weights.apply_weights(group_scores, reference, exact))
    scores = reference[[RANK_GROUPS[m] for m in MODELS]].set_axis(MODELS, axis=1)
    scored["low_volatility_cohort"] = ablation.conditional_masks(scored)["low_volatility"]
    scored["market_volatility_percentile"] = scored.groupby(["market", "month"]).volatility.rank(pct=True)
    market_ranks = oriented[list(settings["signal_directions"])].add_suffix("_rank")
    values = scored.join(market_ranks).join(group_scores.add_suffix("_score"))
    values = values.loc[values.S9].copy()
    values["value_score_contribution"] = .30 * values.V_score
    values["quality_score_contribution"] = .20 * values.Q_score
    values["market_score_contribution"] = .50 * values.M_score
    sums = values[["value_score_contribution", "quality_score_contribution", "market_score_contribution"]].sum(axis=1)
    if not np.allclose(sums, scores.D.loc[values.index], rtol=0., atol=1e-15):
        raise ValueError("D score does not reconcile to V/Q/M contributions")
    active = scores.loc[values.index]
    rules = step44["two_stage"]
    allocation = weights.select_same_count(values.join(active), {m: m for m in MODELS},
                                            rules["final_divisor"], rules["minimum_if_stage_one_nonempty"])
    allocation_counts = allocation.groupby(["market", "month", "model"]).selected.sum().unstack("model")
    if allocation_counts.nunique(axis=1).ne(1).any():
        raise ValueError("Selections disagree within a market and month")
    selected = []
    for model, group in allocation.loc[allocation.selected].groupby("model", sort=True):
        rows = values.loc[group.index].copy()
        rows["model"] = model
        rows["score"] = scores.loc[rows.index, model]
        rows["selection_reason"] = REASONS[model]
        pool = values.loc[values.low_volatility_cohort] if model == "E" else values
        counts = pool.groupby(["month", "market"]).size().rename("candidate_count")
        ordering = ["month", "market", "score", *weights.SORT_KEYS]
        rows = rows.sort_values(ordering, ascending=[True, True, False, True, True, True, True])
        rows["selection_rank"] = rows.groupby(["month", "market"]).cumcount() + 1
        rows = rows.join(counts, on=["month", "market"], validate="many_to_one")
        rows["candidate_percentile"] = 1 - (rows.selection_rank - .5) / rows.candidate_count
        rows["stage_one_pass"] = rows.low_volatility_cohort if model == "E" else pd.NA
        rows["final_selected"] = True
        selected.append(rows)
    selected = pd.concat(selected, ignore_index=True)
    audit += [dict(check="formation_eligible_common", scope="formation", records=len(scored), violations=0),
              dict(check="common_S9_signals", scope="formation", records=len(values), violations=0),
              dict(check="company_name_missing", scope="selected", records=len(selected),
                   violations=int(selected.company_name.isna().sum())),
              dict(check="corporate_id_missing", scope="selected", records=len(selected),
                   violations=int(selected.corp_code.isna().sum())),
              dict(check="quota_identical", scope="market_month", records=len(allocation_counts), violations=0)]
    return values, active, selected


def build_labels(inputs, temporary):
    sources = [inputs.paths[y, "path"] for y in (2024, 2025, 2026)]
    with duckdb.connect(config={"threads": 4, "preserve_insertion_order": False}) as db:
        db.read_parquet([str(path) for path in sources]).create_view("step34_prices")
        cutoff = pd.Timestamp(db.sql("select max(dt) from step34_prices").fetchall()[0][0])
        local = temporary / "label_price_paths.parquet"
        # STEP 33 joins the original issuer after the listing-key price test. Keep
        # that convention because issuer-source corrections do not change prices.
        db.sql("""select dt, market, code, isin, listing_date, spell, '' as corp_code,
                   close, volume, observed_eligible, krx_price_agrees, price_observed,
                   adjusted_price_return, trading_status from step34_prices
               """).write_parquet(str(local), compression="zstd")
    signal = inputs.signals.assign(corp_code="")
    labels = forward_labels(signal, inputs.index, [local], horizons=(60,), start=inputs.sessions.min(),
                            observed_through=cutoff, purge_splits=True, diagnose_halts=True)
    labels = labels.drop(columns="corp_code").sort_values(KEY).reset_index(drop=True)
    if not inputs.signals[KEY].reset_index(drop=True).equals(labels[KEY].astype(inputs.signals[KEY].dtypes.to_dict())):
        raise ValueError("OOS labels changed the common S9 formation keys")
    observed = labels.market_adjusted_return.notna()
    if not (labels.loc[observed, "entry_date"].gt(labels.loc[observed, "dt"]).all()
            and labels.loc[observed, "label_end"].le(cutoff).all()
            and labels.loc[observed, "label_status"].eq("observed").all()):
        raise ValueError("An OOS label exceeds the verified close horizon")
    for status, count in labels.label_status.value_counts().items():
        inputs.audit.append(dict(check="h60_label_status", scope=status, records=int(count), violations=0, through=cutoff))
    labels.index = inputs.signals.index
    return labels, cutoff


def verified_dividends(paths, px, sessions, aliases, audit):
    payments = pd.concat([pd.read_parquet(paths[y, "dividends"]) for y in sessions.year.unique()], ignore_index=True)
    for c in ("record_date", "cash_payment_date", "ex_dividend_date"):
        payments[c] = pd.to_datetime(payments[c])
    payments["cash_per_share"] = pd.to_numeric(payments.cash_dividend_per_share)
    bound = (payments.mapping_status.eq("matched") & payments.payment_date_status.eq("dated")
             & payments.record_date.notna() & payments.cash_payment_date.ge(payments.record_date)
             & payments.cash_per_share.gt(0) & payments.currency.eq("KRW"))
    payments = payments.loc[bound].copy()
    payments = payments.drop_duplicates(["isin", "record_date", "cash_payment_date", "cash_per_share"])
    dupe = payments.duplicated(["isin", "record_date"], keep=False)
    audit.append(dict(check="dividend_ambiguous_schedule", scope="matched", records=int(dupe.sum()), violations=0))
    payments = payments.loc[~dupe].copy()
    official = payments.ex_dividend_date.notna() & payments.ex_dividend_evidence.notna()
    from_record = sessions.searchsorted(payments.record_date, side="right") - 3
    from_ex = sessions.searchsorted(payments.ex_dividend_date, side="left") - 1
    slot = np.where(official, from_ex, from_record)
    payments["eligibility_method"] = np.where(official, "dated_ex_dividend", "dated_record_T_plus_2")
    payments["entitlement_on"] = sessions.take(slot.clip(0, len(sessions) - 1))
    payments = payments.loc[(slot >= 0) & payments.record_date.le(sessions.max())].copy()
    id_on_date = px[["dt", "isin", "security_id"]].assign(security_id=lambda x: x.security_id.replace(aliases))
    id_on_date = id_on_date.drop_duplicates()
    id_on_date = id_on_date.loc[~id_on_date.duplicated(["dt", "isin"], keep=False)].rename(columns={"dt": "entitlement_on"})
    payments = payments.merge(id_on_date, on=["entitlement_on", "isin"], how="left", validate="many_to_one")
    audit.append(dict(check="dividend_entitlement_identity_missing", scope="matched",
                      records=int(payments.security_id.isna().sum()), violations=0))
    return payments.dropna(subset="security_id")


def quote_and_event_inputs(paths, px, sessions, audit):
    fields = [*KEY, "close", "volume", "price_observed", "krx_price_agrees", "trading_status",
              "delisting_date", "liq_start", "liq_end"]
    repaired = pd.concat([pd.read_parquet(paths[y, "path"], columns=fields) for y in sessions.year.unique()],
                         ignore_index=True)
    repaired = bridge_events.dated(repaired, "dt", "listing_date", "delisting_date", "liq_start", "liq_end")
    repaired = repaired.loc[repaired.dt.isin(sessions)].copy()
    repaired["security_id"] = security_ids(repaired)
    exact = repaired.loc[repaired.price_observed.eq(True) & repaired.krx_price_agrees.eq(True)
                         & repaired.close.gt(0) & repaired.volume.gt(0)]
    observed = px.loc[px.price_observed.eq(True) & px.krx_price_agrees.eq(True) & px.krx_close.gt(0)]
    combined = pd.concat([observed[[*SECURITY, "security_id", "dt"]], exact[[*SECURITY, "security_id", "dt"]]],
                         ignore_index=True)
    spans = combined.groupby([*SECURITY, "security_id"], as_index=False, observed=True).dt.agg(first="min", last="max")
    spans = spans.rename(columns={"security_id": "base_id"})
    events, supplement, windows, aliases, bridge_audit = bridge_events.build_events(paths, spans, pd.Series(sessions))
    from_step34 = repaired.loc[repaired.delisting_date.between(sessions.min(), sessions.max()), [
        "security_id", "market", "code", "delisting_date", "liq_start", "liq_end"
    ]].drop_duplicates()
    both = from_step34.loc[~from_step34.duplicated("security_id", keep=False)].copy()
    both = both.loc[~both.security_id.isin(windows.security_id)].copy()
    both["security_id"] = both.security_id.replace(aliases)
    forced = []
    for row in both.itertuples(index=False):
        forced.append(bridge_events.new_event("delist", row.security_id, row.delisting_date))
        if pd.notna(row.liq_start) and pd.notna(row.liq_end) and row.liq_start <= row.liq_end < row.delisting_date:
            forced.append(bridge_events.new_event("liquidation", row.security_id, row.liq_start))
    additional_windows = both.rename(columns={"delisting_date": "delist_on"})
    windows = pd.concat([windows, additional_windows], ignore_index=True)
    audit.append(dict(check="exact_step34_exit_identity", scope="corporate_action_source",
                      records=len(both), violations=0))
    actions = pd.concat([pd.read_parquet(paths[y, "corporate_actions"],
                                       columns=["market", "stock_code", "announced_listing_date", "reason"])
                         for y in sessions.year.unique()], ignore_index=True)
    actions = bridge_events.dated(actions.rename(columns={"stock_code": "code", "announced_listing_date": "dt"}), "dt")
    actions["code"] = bridge_events.normalized_code(actions.code)
    complex_rights = r"무상증자|감자|주식배당|유상증자\(구주주배정\)|합병|회사분할"
    action_rows = actions.loc[actions.reason.str.contains(complex_rights, regex=True, na=False)
                              & actions.dt.between(sessions.min(), sessions.max())]
    joined = action_rows.merge(spans, on=["market", "code"])
    joined = joined.loc[joined.dt.between(joined["first"], joined["last"])]
    ambiguous = joined.groupby(["market", "code", "dt"]).base_id.transform("nunique").gt(1)
    joined = joined.loc[~ambiguous].drop_duplicates(["base_id", "dt"])
    additional = pd.DataFrame([bridge_events.new_event("freeze_held", aliases.get(row.base_id, row.base_id), row.dt)
                               for row in joined.itertuples(index=False)])
    events = pd.concat([events, pd.DataFrame(forced), additional], ignore_index=True).drop_duplicates(
        ["security_id", "kind", "effective_on"]
    )
    audit.append(dict(check="unverified_non_split_entitlement", scope="corporate_action_source",
                      records=len(additional), violations=0))
    px = px.assign(security_id=px.security_id.replace(aliases))
    if px.duplicated(["dt", "security_id"]).any():
        raise ValueError("Verified market transfer generated conflicting quotes")
    px = px.merge(supplement[["dt", "security_id", "liq_close", "liq_volume"]],
                  on=["dt", "security_id"], how="outer", validate="one_to_one")
    exact = exact.assign(security_id=exact.security_id.replace(aliases))
    recovered = exact[["dt", "security_id", "close", "volume"]].rename(
        columns={"close": "step34_raw_close", "volume": "step34_volume"}
    )
    if recovered.duplicated(["dt", "security_id"]).any():
        raise ValueError("STEP 34 confirmed prices duplicate a reconciled security session")
    px = px.merge(recovered, on=["dt", "security_id"], how="outer", validate="one_to_one")
    has_liquidation_quote = px.liq_close.gt(0) & px.liq_volume.gt(0)
    ordinary_quote = px.krx_price_agrees.eq(True) & px.krx_close.gt(0) & px.price_observed.eq(True)
    px["price"] = px.liq_close.where(has_liquidation_quote, px.krx_close.where(ordinary_quote)).fillna(px.step34_raw_close)
    px["trade_volume"] = px.liq_volume.where(has_liquidation_quote, px.volume.where(ordinary_quote)).fillna(px.step34_volume)
    px["price_source"] = np.select([has_liquidation_quote, ordinary_quote, px.step34_raw_close.gt(0)],
                                   ["dated_krx_supplement", "reconciled_krx_raw_close", "verified_step34_raw_close"],
                                   default="missing")
    windows = windows.loc[windows.liq_start.notna(), ["security_id", "liq_start", "liq_end"]]
    if not windows.security_id.is_unique:
        raise ValueError("A held security has conflicting liquidation windows")
    px = px.merge(windows, on="security_id", how="left", validate="many_to_one")
    px["liquidation_quote"] = px.dt.ge(px.liq_start) & px.dt.le(px.liq_end)
    px["can_trade"] = px.price.gt(0) & px.trade_volume.gt(0) & ~px.halt_confirmed.eq(True)
    for name, count in bridge_audit.items():
        audit.append(dict(check=name, scope="corporate_action_source", records=count, violations=0))
    return px, events, aliases


def load(root, settings):
    path = root / settings["panel"]["path"]
    prior = read_config(root, settings)
    audit = []
    roa_path = root / prior[3]["inputs"]["roa"]
    dependencies = [path, roa_path, *verify_prior(root, settings, *prior[:3], audit), *prior[-1]]
    parquet = pq.ParquetFile(path)
    if ((parquet.metadata.num_rows, parquet.metadata.num_columns)
            != (settings["panel"]["rows"], settings["panel"]["columns"])):
        raise ValueError("The STEP 39 panel shape changed")
    paths = source_paths(root)
    hashes = {p.relative_to(root).as_posix(): features.sha256(p) for p in [*dependencies, *paths.values()]}
    if hashes[settings["panel"]["path"]] != settings["panel"]["sha256"]:
        raise ValueError("The STEP 39 panel hash changed")
    px, index, sessions = raw_close_inputs(paths, pd.Timestamp(settings["oos_start"]))
    signals, scores, selected = load_signals(path, roa_path, settings, prior, paths, px, sessions, index, audit)
    quotes, events, aliases = quote_and_event_inputs(paths, px, sessions, audit)
    dividends = verified_dividends(paths, quotes.dropna(subset="isin"), sessions, aliases, audit)
    selected["security_id"] = selected.security_id.replace(aliases)
    signals["security_id"] = signals.security_id.replace(aliases)
    executions = {}
    for signal in pd.DatetimeIndex(selected.dt.unique()).sort_values():
        place = sessions.searchsorted(signal, side="right")
        if place < len(sessions):
            executions[signal] = sessions[place]
    if len(executions) != selected.dt.nunique():
        audit.append(dict(check="signal_has_no_execution_session", scope="formation",
                          records=selected.dt.nunique() - len(executions), violations=0))
    return Inputs(paths, audit, hashes, signals, selected, scores, index, sessions,
                  executions, quotes, events, dividends, prior[2])
