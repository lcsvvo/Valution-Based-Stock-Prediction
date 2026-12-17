"""Fixed-score VQM formation, valuation recovery and exact additive SHAP."""

import argparse
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import shutil
import tempfile
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

from . import vqm_financial_followup as previous
from .vqm_recovery_statistics import recovery_tables, pnl_tables, nav_performance


V = ["low_pbr", "m1"]
Q = ["revenue_yoy", "operating_margin"]
M = ["turnover", "momentum_60d", "volatility"]
FIELDS = V + Q + M
VARIANTS = {
    "M1": ["m1"], "V": V, "VQ": V + Q, "VM": V + M, "QM": Q + M, "Q": Q, "M": M,
    "V_margin": V + [Q[1]], "V_sales": V + [Q[0]], "C_no_low_pbr": ["m1"] + Q + M,
    "C_no_m1": ["low_pbr"] + Q + M, "C_no_margin": V + [Q[0]] + M, "QM_no_margin": [Q[0]] + M,
}
ROOT = previous.ROOT
OUTPUT = ROOT / "outputs/vqm_recovery_validation"


def development_background(data, step41, f9, panel, settings):
    start, stop = map(pd.Timestamp, step41["splits"]["development"])
    filters = [("dt", ">=", start), ("dt", "<", stop)]
    specs = step41["features"]
    paths, hashes = [], {}
    for year in range(start.year, stop.year):
        relative = step41["inputs"]["turnover"].format(year=year)
        pin = re.search(rb"oid sha256:([0-9a-f]{64})", previous.published(relative))
        previous.require(pin is not None, f"Expected published LFS pointer for {relative}")
        digest = pin[1].decode()
        path = ROOT / relative
        with path.open("rb") as source:
            if source.read(4) != b"PAR1":
                path = ROOT / ".git/lfs/objects" / digest[:2] / digest[2:4] / digest
        previous.require(data.features.sha256(path) == digest, f"Development turnover changed: {relative}")
        paths.append(path)
        hashes[relative] = digest
    columns = [*data.KEY, "corp_code", "signal_tradable", "is_spac"]
    for name, spec in specs.items():
        if name in ("roa", "turnover"):
            continue
        field = spec["column"]
        columns.extend([field, field+"_available_on"])
        if spec["group"] in data.features.PANEL_ACCOUNTING:
            columns.append(field+"_period_end")
        if spec["group"] == "C":
            columns.extend(f"{field}_{col}" for col in ("receipt", "scope", "corp_code"))
    raw = pd.read_parquet(panel, columns=list(dict.fromkeys(columns)), filters=filters)
    development, _ = data.features.trading_features(raw.loc[~raw.is_spac.eq(True)], specs,
                                                   ROOT / step41["inputs"]["roa"], paths, filters)
    ranks = data.baseline.market_percentiles(development, FIELDS).mul(settings["signal_directions"])
    return ranks.loc[development[f9].notna().all(axis=1)], hashes


def input_data(temporary, data, settings, prior):
    manifest = json.loads(previous.published(f"{previous.STEP45}/run_manifest.json"))
    hashes = {}
    for path, digest in manifest["inputs"].items():
        if path.endswith(".parquet"):
            actual = data.features.sha256(ROOT / path)
            previous.require(actual == digest, f"STEP 45 data hash differs: {path}")
            hashes[path] = actual
    paths = data.source_paths(ROOT)
    prices, index, sessions = data.raw_close_inputs(paths, pd.Timestamp(settings["oos_start"]))
    panel = ROOT / settings["panel"]["path"]
    signals, scores, selected = data.load_signals(
        panel, ROOT / prior[3]["inputs"]["roa"], settings, prior, paths, prices, sessions, index, []
    )
    eligible, _ = previous.eligible_panel(data, panel, prior, paths, prices, sessions)
    ready = eligible[FIELDS].notna().all(axis=1)
    s9 = eligible[prior[2]["features_9"]].notna().all(axis=1)
    previous.require((len(eligible), int(ready.sum()), int(s9.sum())) == (84175, 60343, 44406), "Formation changed")
    previous.require(eligible.loc[s9, data.KEY].sort_values(data.KEY, ignore_index=True)
                     .equals(signals[data.KEY].reset_index(drop=True)), "Published S9 listing keys differ")
    labels, _ = data.build_labels(SimpleNamespace(paths=paths, signals=signals, index=index,
                                                  sessions=sessions, audit=[]), temporary)
    previous.require(labels.market_adjusted_return.count() == 38605, "Published S9 label support differs")
    labels.index = signals.index
    background, history_hashes = development_background(data, prior[3], prior[2]["features_9"], panel, settings)
    hashes.update(history_hashes)
    return eligible, signals, scores, selected, labels, prices, index, sessions, background, hashes


def form_strategies(eligible, signals, published_scores, official, settings, data):
    ranks = data.baseline.market_percentiles(eligible, FIELDS).mul(settings["signal_directions"])
    eligible = eligible.assign(month=eligible.dt.dt.to_period("M").dt.to_timestamp())
    eligible["low_volatility_cohort"] = data.ablation.conditional_masks(eligible)["low_volatility"]
    eligible["security_id"] = data.security_ids(eligible)
    eligible["industry"] = eligible.industry_raw.where(eligible.industry_available_on.le(eligible.dt))
    common = signals[data.KEY].merge(eligible[data.KEY].reset_index(names="eligible_row"),
                                     on=data.KEY, validate="one_to_one").eligible_row
    for field in FIELDS:
        previous.require(np.allclose(ranks.loc[common, field], signals[f"{field}_rank"], rtol=0, atol=1e-14),
                         f"STEP 45 rank mismatch: {field}")
    scores = pd.DataFrame({name: ranks[features].mean(axis=1, skipna=False)
                           for name, features in VARIANTS.items()})
    scores = scores.assign(A=eligible.low_pbr, B=-eligible.volatility, C=ranks.mean(axis=1, skipna=False),
                           D=ranks.mul(previous.coefficients(settings, "D")).sum(axis=1, skipna=False))
    names = list("ABCD")
    previous.require(np.allclose(scores.loc[common, names], published_scores.loc[signals.index, names],
                                 rtol=0, atol=1e-14), "STEP 45 model scores differ")
    # Thresholds refer to all eligible signals with an observed discount in each market-month.
    # Ties at an empirical quantile stay together.
    for p in (10, 20, 30):
        threshold = eligible.groupby(["dt", "market"]).m1.transform("quantile", q=1-p/100)
        eligible[f"deep{p}"] = eligible.m1.notna() & eligible.m1.ge(threshold)
    samples = {"S9": common, "VQM7": ranks.dropna().index}
    quotas = (official.loc[official.model.eq("C")].groupby(["market", "month"]).size().to_dict())
    formed = []
    for sample, keys in samples.items():
        work = eligible.loc[keys].join(scores)
        for cell, section in work.groupby(["market", "month"], sort=True):
            quota = quotas.get(cell, 0)
            previous.require(len(section) >= quota, "VQM7 cannot honor the S9 quota")
            for model in scores:
                order = section.sort_values([model, *data.weights.SORT_KEYS],
                                            ascending=[False, True, True, True, True]).head(quota)
                formed.append(order[[*data.KEY, "month", "security_id", "industry", "m1", "operating_margin",
                                     "deep10", "deep20", "deep30"]].assign(sample=sample, model=model,
                                   score=order[model], selection_rank=np.arange(1, quota+1)))
    selections = pd.concat(formed, ignore_index=True)
    test = selections.loc[selections["sample"].eq("S9") & selections.model.isin(names)]
    expected = official.loc[official.model.isin(names)]
    keys = [*data.KEY, "model"]
    matched = test.merge(expected[keys], on=keys, validate="one_to_one")
    previous.require(len(matched) == len(expected) == len(test), "Selection differs from published A–D")
    return eligible, ranks, scores, selections, common


def formation_table(eligible, selections, common):
    rows = []
    for sample in ("S9", "VQM7"):
        universe = eligible.loc[common] if sample == "S9" else eligible.dropna(subset=FIELDS)
        for reference, parent in (("eligible", eligible), (sample, universe)):
            for model, work in [("universe", parent), *selections.loc[selections["sample"].eq(sample)].groupby("model")]:
                discount = work.m1.dropna()
                positives = int(discount.gt(0).sum())
                row = dict(sample=sample, reference=reference, model=model, rows=len(work), m1_observed=len(discount),
                           discount_positive=positives, precision=positives/len(discount),
                           recall=positives/parent.m1.gt(0).sum(), discount_mean=discount.mean(),
                           discount_median=discount.median(), p10=discount.quantile(.1), p90=discount.quantile(.9))
                for p in (10, 20, 30):
                    hits = int(work[f"deep{p}"].sum())
                    row.update({f"deep{p}_hits": hits, f"deep{p}_capture": hits/parent[f"deep{p}"].sum(),
                                f"deep{p}_selected_share": hits/len(discount)})
                rows.append(row)
    return pd.DataFrame(rows)


def same_end_returns(outcomes, market_index, data):
    """Apply the STEP 77 adjusted-return evidence gates over the exact variable-length interval."""
    path_keys = data.KEY[1:]
    market_monthly = market_index.assign(month=market_index.dt.dt.to_period("M")).drop_duplicates(
        ["market", "month"], keep="last"
    )
    current = market_index.set_index(["market", "dt"])
    endpoints = market_monthly.set_index(["market", "month"])
    start = current.reindex(pd.MultiIndex.from_arrays([outcomes.market, outcomes.dt]))
    stop = endpoints.reindex(pd.MultiIndex.from_arrays([outcomes.market, outcomes.target_month]))
    entry = current.reset_index().set_index(["market", "pos"]).reindex(
        pd.MultiIndex.from_arrays([outcomes.market, start.pos.to_numpy()+1])
    )
    displayed = outcomes.end.notna()
    previous.require(np.array_equal(outcomes.loc[displayed, "end"].to_numpy(), stop.dt.to_numpy()[displayed]),
                     "Discount and return endpoints use different market months")
    rows = outcomes.assign(path_id=np.arange(len(outcomes)), entry=entry.dt.to_numpy(),
                           return_end=stop.dt.to_numpy(), expected=stop.pos.to_numpy()-start.pos.to_numpy()-1)
    pairs = rows[["path_id", *path_keys, "entry", "return_end", "expected"]]
    match = " AND ".join(f'p."{key}" = r."{key}"' for key in path_keys)
    series = [str(data.source_paths(ROOT)[y, "path"]) for y in (2024, 2025, 2026)]
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.register("targets", pairs)
        db.register("sessions", market_index[["market", "dt"]])
        db.read_parquet(series).create_view("panel")
        db.execute("CREATE TEMP VIEW daily AS SELECT p.* FROM panel p JOIN sessions s USING (market, dt)")
        results = db.execute(f"""
            SELECT r.path_id,
              count(p.dt) FILTER (WHERE p.dt > r.entry) AS quoted,
              count(DISTINCT p.dt) FILTER (WHERE p.dt > r.entry) AS distinct_quoted,
              count(*) FILTER (WHERE p.dt > r.entry AND p.price_observed AND p.krx_price_agrees
                AND isfinite(p.adjusted_price_return) AND p.adjusted_price_return > -1) AS verified,
              count(*) FILTER (WHERE p.dt = r.entry AND p.observed_eligible AND p.krx_price_agrees
                AND p.volume > 0 AND p.close > 0) AS entry_verified,
              sum(CASE WHEN p.dt > r.entry
                AND p.price_observed AND p.krx_price_agrees AND isfinite(p.adjusted_price_return)
                AND p.adjusted_price_return > -1 THEN ln(1+p.adjusted_price_return) END) AS log_stock
            FROM targets r LEFT JOIN daily p ON {match} AND p.dt BETWEEN r.entry AND r.return_end
            GROUP BY r.path_id
        """).df()
    rows = rows.merge(results, on="path_id", validate="one_to_one")
    mature = rows.target_month.le(outcomes.month.max())
    end_valid = mature & rows.return_end.notna() & rows.expected.gt(0)
    verified = rows.verified.eq(rows.expected) & rows.quoted.eq(rows.expected) & rows.distinct_quoted.eq(rows.expected)
    rows["return_status"] = np.select([~end_valid, rows.entry_verified.ne(1), ~verified],
                                       ["end_beyond_data", "entry_unverified", "path_unverified"], default="observed")
    rows["return_end"] = rows.return_end.where(end_valid)
    rows["stock_return"] = np.expm1(rows.log_stock.where(rows.return_status.eq("observed")))
    rows["market_return"] = (stop.close.to_numpy()/entry.close.to_numpy()-1)
    rows["excess_return"] = rows.stock_return-rows.market_return
    return rows.drop(columns=["path_id", "log_stock", "quoted", "distinct_quoted", "verified", "entry_verified"])


def outcomes_for_selections(selections, eligible, prices, market_index, data):
    # The existing engine only accepts the published model IDs. Price/share evidence
    # is security-month specific, so evaluate each listing key once under a common tag.
    unique = selections.drop_duplicates(data.KEY).assign(model="C", company_name="")
    value = previous.value_paths(unique, eligible, prices, data)
    value = same_end_returns(value, market_index, data)
    # Reconcile the previous published study's C/D endpoints on shared listing keys.
    past = pd.read_csv(ROOT / previous.OUTPUT / "tables/value_paths.csv", dtype={"code": str},
                       parse_dates=["dt", "listing_date"])
    old = past.loc[past.model.isin(["C", "D"])].drop_duplicates(data.KEY)
    check = value.merge(old[[*data.KEY, "discount_change", "log_price"]], on=data.KEY,
                        validate="one_to_one", suffixes=("", "_old"))
    previous.require(len(check) == len(old) and all(np.allclose(check[k], check[f"{k}_old"],
                     rtol=0, atol=1e-12, equal_nan=True) for k in ("discount_change", "log_price")),
                     "Previously audited value endpoints changed")
    value = selections.merge(value.drop(columns=["model", "security_id", "selection_rank", "month", "company_name",
                                                  "m1", "industry", "operating_margin"]),
                             on=data.KEY, validate="many_to_one")
    value["initial_discount"] = value.m1.gt(0)
    value["depth"] = pd.cut(value.m1, [0, .1, .2, .3, .5, np.inf], right=False,
                            labels=["0–10%", "10–20%", "20–30%", "30–50%", "50%+"]).where(value.initial_discount)
    value["discount_narrowing"] = -value.discount_change
    value["level2"] = value.discount_narrowing.gt(1e-12).where(value.discount_observed).astype(float)
    value["discount_closed"] = value.m1_end.le(0).where(value.discount_observed).astype(float)
    pair = value.discount_observed & value.excess_return.notna()
    value["level3"] = (value.level2.eq(1) & value.excess_return.gt(0)).where(pair).astype(float)
    value["stock_positive"] = value.stock_return.gt(0).where(value.stock_return.notna()).astype(float)
    value["excess_positive"] = value.excess_return.gt(0).where(value.excess_return.notna()).astype(float)
    value["log_firm_pbr"] = np.log(value.krx_pbr_end/value.krx_pbr).where(value.discount_observed)
    value["log_peer_pbr"] = np.log(value.peer_pbr_end/value.peer_pbr).where(value.discount_observed)
    relative = value.log_firm_pbr-value.log_peer_pbr
    factor = (1-value.m1) * np.expm1(relative).div(relative.where(relative.ne(0))).where(relative.ne(0), 1)
    value["firm_attribution"] = factor*value.log_firm_pbr
    value["peer_attribution"] = -factor*value.log_peer_pbr
    previous.require(np.allclose(value.firm_attribution+value.peer_attribution, value.discount_narrowing,
                                 rtol=0, atol=1e-12, equal_nan=True), "Firm/peer attribution does not add up")
    value["price_attribution"] = factor*value.log_price
    value["bps_attribution"] = -factor*value.log_bps
    value["pbr_rounding_attribution"] = factor*(value.log_firm_pbr-value.log_pbr)
    comparable = value.log_price.notna() & value.discount_observed
    previous.require(np.allclose((value.price_attribution+value.bps_attribution+
                                  value.pbr_rounding_attribution)[comparable], value.firm_attribution[comparable],
                                 rtol=0, atol=1e-12), "Price/BPS/rounding attribution does not add up")
    value["narrowing_without_price_rise"] = value.level2.eq(1) & value.stock_return.le(0)
    value["narrowing_with_bps_decline"] = value.level2.eq(1) & value.log_bps.lt(0)
    value["narrowing_with_peer_decline"] = value.level2.eq(1) & value.log_peer_pbr.lt(0)
    return value


def h60_scores(signals, labels, scores, common, data, settings):
    fixed = scores.loc[common].set_axis(signals.index)
    meta = signals[["month"]].join(labels.market_adjusted_return.rename("actual_return"))
    monthly = data.weights.monthly_metrics(meta, fixed, settings["evaluation"]["min_securities"])
    official = previous.table("oos_monthly_rank_ic").query("market=='pooled' and scope=='all_S9'")
    official["month"] = pd.to_datetime(official.month)
    fixed_models = monthly.loc[monthly.model_id.isin(list("ABCD"))]
    compare = fixed_models.merge(official, on=["month", "model_id"], suffixes=("", "_official"),
                                 validate="one_to_one")
    previous.require(len(compare) == len(fixed_models) == len(official) and
                     np.allclose(compare.rank_ic, compare.rank_ic_official, rtol=0, atol=1e-13, equal_nan=True),
                     "Monthly A–D Rank IC fails STEP 45 parity")
    by = {name: frame for name, frame in monthly.groupby("model_id")}
    result = []
    for name, frame in by.items():
        stats = data.ablation.pair_months(frame, by["C"], settings)
        result.append(dict(model=name, icir=stats["left_icir"], spread=frame.spread.mean(),
                           rank_ic=stats["left_ic"], h60_rows=stats["label_rows"], months=stats["months"],
                           delta_vs_c=stats["delta"], ci_low=stats["bootstrap_ci_low"],
                           ci_high=stats["bootstrap_ci_high"], spread_delta_vs_c=stats["mean_spread_difference"],
                           spread_paired_months=stats["spread_comparison_months"], p=stats["nw_p_exploratory"]))
    out = pd.DataFrame(result)
    different = out.model.ne("C")
    out.loc[different, "p_holm"] = data.ablation.holm(out.loc[different, "p"])
    return out


def replay_new_portfolios(eligible, scores, selections, exclusion, prices, sessions, settings, data):
    """Trade newly compared fixed signals and C replacements with the sealed ledger."""
    models = ["M1", "V", "VQ", "VM", "QM"]
    compare = selections.loc[selections["sample"].eq("S9") & selections.model.isin([*models, "C"])]
    close = eligible[[*data.KEY, "close"]]
    frames = [compare.merge(close, on=data.KEY, validate="many_to_one")]
    quotas = compare.loc[compare.model.eq("C")].groupby(["market", "month"]).size()
    s9_keys = eligible.loc[eligible[settings["features_9"]].notna().all(axis=1)].index
    universe = eligible.loc[s9_keys].join(scores[["C"]])
    groups = dict(tuple(universe.groupby(["market", "month"])))
    for k in (1, 3, 5, 10):
        removed = exclusion.loc[exclusion.model.eq("C") & exclusion.excluded.eq(k), "codes"].iat[0].split("|")
        for cell, quota in quotas.items():
            available = groups[cell].loc[~groups[cell].code.isin(removed)]
            ordered = available.sort_values(["C", *data.weights.SORT_KEYS],
                                            ascending=[False, True, True, True, True]).head(quota)
            previous.require(len(ordered) == quota, "Insufficient unexcluded next ranks in the same market-month")
            frames.append(ordered[[*data.KEY, "security_id", "close"]]
                          .assign(selection_rank=np.arange(1, quota+1), model=f"C_replace_{k}"))
    top10 = exclusion.loc[exclusion.model.eq("C") & exclusion.excluded.eq(10), "codes"].iat[0].split("|")
    cash = frames[0].loc[frames[0].model.eq("C")].copy()
    cash["model"] = "C_cash_10"
    frames.append(cash)
    chosen = pd.concat(frames, ignore_index=True)
    paths = data.source_paths(ROOT)
    quotes, events, aliases = data.quote_and_event_inputs(paths, prices, sessions, [])
    dividends = data.verified_dividends(paths, quotes.dropna(subset="isin"), sessions, aliases, [])
    chosen["security_id"] = chosen.security_id.replace(aliases)
    empty_cash = chosen.model.eq("C_cash_10") & chosen.code.isin(top10)
    chosen.loc[empty_cash, "security_id"] = "cash_slot:" + chosen.loc[empty_cash, "security_id"]
    chosen.loc[empty_cash, "close"] = 0
    executions = {}
    for signal in pd.DatetimeIndex(chosen.dt.unique()).sort_values():
        position = sessions.searchsorted(signal, side="right")
        if position < len(sessions):
            executions[signal] = sessions[position]
    simulator = importlib.import_module("src.analysis.final_oos_backtest_ledger").simulate
    book = simulator(SimpleNamespace(selected=chosen, quotes=quotes, events=events, dividends=dividends,
                                     sessions=sessions, executions=executions),
                     {**settings, "models": dict.fromkeys(chosen.model.unique())})
    daily = book["daily"]
    previous.require(daily.cash_krw.ge(0).all() and not book["trades"].security_id.str.startswith("cash_slot:").any(),
                     "Replay traded cash slots or generated negative cash")
    official = previous.table("daily_portfolio_nav")
    baseline = daily.loc[daily.model.eq("C")].assign(dt=lambda frame: frame.dt.dt.strftime("%Y-%m-%d"))
    published = official.loc[official.model.eq("C")]
    validation = baseline.merge(published, on=["model", "dt"], suffixes=("", "_published"), validate="one_to_one")
    previous.require(len(validation) == len(published) == len(baseline) and
                     np.allclose(validation.nav_krw, validation.nav_krw_published, atol=.01, rtol=0),
                     "Replacement baseline does not match the published C ledger")
    old = official.loc[official.model.isin(list("ABD"))].copy()
    old["dt"] = pd.to_datetime(old.dt)
    model_data = pd.concat([daily, old])
    return pd.DataFrame([dict(model=model, sessions=len(rows), **nav_performance(rows),
                              min_cash_krw=rows.cash_krw.min()) for model, rows in model_data.groupby("model")])


def additive_shap(ranks, background, scores, common, eligible, value, data):
    means = background.mean()
    base = means.mean()
    rank = ranks.loc[common].reset_index(drop=True)
    phi = (rank-means)/len(FIELDS)
    score = scores.loc[common, "C"].reset_index(drop=True)
    residual = (base+phi.sum(axis=1)-score).abs().max()
    previous.require(residual <= 1e-14, "Exact additive SHAP does not reproduce C score")
    keys = eligible.loc[common, [*data.KEY, "security_id"]].reset_index(drop=True)
    selected = value.loc[value["sample"].eq("S9") & value.model.eq("C"),
                         [*data.KEY, "initial_discount", "level3", "selection_rank"]]
    rows = keys.join(rank.add_prefix("rank_")).join(phi.add_prefix("shap_")).assign(score=score)
    rows = rows.merge(selected, how="left", on=data.KEY, validate="one_to_one")
    for name, fields in {"V": V, "Q": Q, "M": M}.items():
        rows[f"shap_{name}"] = rows[[f"shap_{field}" for field in fields]].sum(axis=1)
    summary = []
    chosen = rows.selection_rank.notna()
    initial = rows.initial_discount.eq(True)
    for group, subset in {"all": rows, "selected": rows.loc[chosen], "other": rows.loc[~chosen],
                          "level3_success": rows.loc[chosen & initial & rows.level3.eq(1)],
                          "level3_failure": rows.loc[chosen & initial & rows.level3.eq(0)]}.items():
        for field in [*FIELDS, "V", "Q", "M"]:
            contribution = subset[f"shap_{field}"]
            summary.append(dict(group=group, feature=field, n=len(subset), mean=contribution.mean(),
                                mean_abs=contribution.abs().mean(), p10=contribution.quantile(.1),
                                p90=contribution.quantile(.9), background_mean=means.get(field, np.nan),
                                base_score=base))
    # Deterministic visual subsample only; importance and additivity use all S9 rows.
    sample = rows.sample(n=min(4000, len(rows)), random_state=45).assign(plot="distribution")
    first = rows.loc[chosen & rows.dt.eq(rows.loc[chosen, "dt"].min())].assign(plot="first_selections")
    return pd.DataFrame(summary), pd.concat([sample, first], ignore_index=True), float(residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    settings = json.loads(previous.published("config/45_final_oos_backtest.json"))
    with tempfile.TemporaryDirectory(prefix="vqm-recovery-") as folder:
        temporary = Path(folder)
        for folder in ("src", "config"):
            shutil.copytree(ROOT / folder, temporary / folder)
        sys.path.insert(0, str(temporary))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        prior = data.read_config(temporary, settings)
        settings.update(evaluation=prior[2]["evaluation"], seed=prior[2]["seed"])
        settings["features_9"] = prior[2]["features_9"]
        eligible, s9, official_scores, official, labels, prices, index, sessions, background, hashes = input_data(
            temporary, data, settings, prior
        )
        eligible, ranks, scores, selections, common = form_strategies(eligible, s9, official_scores, official, settings, data)
        formation = formation_table(eligible, selections, common)
        value = outcomes_for_selections(selections, eligible, prices, index, data)
        pnl, industry, verified_case, exclusion = pnl_tables(previous)
        recovery, differences, margins, decomposition = recovery_tables(value, exclusion, settings, data)
        shap_summary, shap_plot, residual = additive_shap(ranks, background, scores, common, eligible, value, data)
        h60 = h60_scores(s9, labels, scores, common, data, settings)
        portfolios = replay_new_portfolios(eligible, scores, selections, exclusion, prices, sessions, settings, data)
        provenance = dict(commit=previous.COMMIT, hashes=hashes, background_rows=len(background),
                          shap_max_additivity_error=residual)
    tables = dict(formation=formation, recovery=recovery, recovery_contrasts=differences, margin=margins,
                  decomposition=decomposition, h60=h60, concentration=pnl, industry_pnl=industry,
                  verified_case_path=verified_case, investment_exclusion=exclusion, portfolios=portfolios,
                  shap_summary=shap_summary, shap_plot_inputs=shap_plot)
    destination = args.output / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    (args.output / "run_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Wrote {len(tables)} tables to {destination}")


if __name__ == "__main__":
    main()
