"""Post-hoc analysis of the published STEP 45 run. See the stage README."""

import argparse
import hashlib
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
from fractions import Fraction
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

COMMIT = "830bb3a18b1a13ca0297f9bb44d8c46cdce5af22"
STEP45 = "outputs/45_final_oos_backtest"
OUTPUT = "outputs/vqm_financial_followup"
ROOT = Path(__file__).resolve().parents[2]


def published(path):
    source = ROOT / path
    if not source.is_file():
        raise FileNotFoundError(f"Verified research input required: {path}")
    return source.read_bytes()


def table(name):
    return pd.read_csv(io.BytesIO(published(f"{STEP45}/tables/{name}.csv")),
                       dtype={"code": str, "corp_code": str})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def eligible_panel(data, panel, prior, paths, prices, sessions):
    """Reuse STEP 41 PIT validation and reproduce STEP 45 common-stock eligibility."""
    step41 = prior[3]
    specs = step41["features"]
    dates = [("dt", ">=", sessions.min()), ("dt", "<=", sessions.max())]
    raw = pd.read_parquet(panel, filters=dates)
    raw = raw.loc[~raw.partial_month.eq(True) & ~raw.is_spac.eq(True)]
    turn = [paths[y, "turnover"] for y in sessions.year.unique()]
    eligible, filtered = data.features.trading_features(
        raw, specs, ROOT / step41["inputs"]["roa"], turn, dates
    )
    key = data.KEY
    share = pd.concat([pd.read_parquet(p, columns=[*key, "share_class"]) for p in turn])
    vendor = prices.loc[prices.dt.isin(eligible.dt.unique()), [*key, "share_class"]]
    eligible = eligible.merge(share, on=key, how="left", validate="one_to_one").merge(
        vendor.rename(columns={"share_class": "vendor_class"}), on=key, how="left", validate="one_to_one"
    )
    common = eligible.share_class.astype("string").fillna(eligible.vendor_class.astype("string")).eq("보통주")
    return eligible.loc[common].copy(), filtered


def sample_audit(eligible, signals, labels, vqm7_labels, ranks, f9, filtered, data):
    mask7 = eligible[list(ranks)].notna().all(axis=1)
    mask9 = eligible[f9].notna().all(axis=1)
    key = data.KEY
    expected = eligible.loc[mask9, key].sort_values(key).reset_index(drop=True)
    require(expected.equals(signals[key].reset_index(drop=True)), "STEP 45 S9 keys differ")
    require(mask7[mask9].all(), "S9 must be a subset of VQM7")
    values = {
        "eligible": len(eligible), "vqm7_complete": int(mask7.sum()),
        "s9_complete": int(mask9.sum()), "s9_h60_observed": int(labels.market_adjusted_return.count()),
    }
    require([values[name] for name in ("eligible", "s9_complete", "s9_h60_observed")] ==
            [84175, 44406, 38605], "Published formation or label counts differ")
    records = []
    parent = len(eligible)
    for stage, count in values.items():
        records.append(dict(check="sample", scope=stage, rows=count, denominator=parent,
                            excluded=parent-count))
        parent = count
    for feature in f9:
        missing = int(eligible[feature].isna().sum())
        records.append(dict(check="feature_unavailable", scope=feature, rows=missing,
                            denominator=len(eligible), pit_or_validity_filtered_before_common=filtered[feature]))
    for status, count in labels.label_status.value_counts().items():
        records.append(dict(check="s9_label_status", scope=status, rows=count, denominator=len(signals)))
    for status, count in vqm7_labels.label_status.value_counts().items():
        records.append(dict(check="vqm7_label_status", scope=status, rows=count, denominator=int(mask7.sum())))
    patterns = eligible.loc[mask7, ["ocf_yield", "fcf_yield"]].isna().value_counts()
    for (ocf, fcf), count in patterns.items():
        records.append(dict(check="cashflow_missing_given_vqm7", scope=f"ocf={ocf}, fcf={fcf}",
                            rows=count, denominator=int(mask7.sum())))
    return pd.DataFrame(records)


def coefficients(settings, model):
    return pd.Series({
        feature: float(Fraction(weight)) / len(fields)
        for weight, fields in zip(settings["models"][model]["weights"],
                                  settings["feature_groups"].values(), strict=True)
        for feature in fields
    })


def scores_and_correlations(signals, selected, labels, settings, data):
    fields = list(settings["signal_directions"])
    rank = signals[[f"{field}_rank" for field in fields]].set_axis(fields, axis=1)
    meta = signals[["month", "market"]].join(labels.market_adjusted_return.rename("actual_return"))
    group_sizes = signals.groupby(["dt", "market"]).size()
    selected_index = selected.merge(signals[[*data.KEY]].reset_index(names="signal_row"),
                                    on=data.KEY, validate="many_to_one").set_index("signal_row")
    score_stats, profiles, drops = [], [], []
    for model in "CD":
        coef = coefficients(settings, model)
        part = rank.mul(coef)
        company = selected_index.loc[selected_index.model.eq(model)].copy()
        chosen = part.index.isin(company.index)
        require(np.allclose(part.sum(axis=1).loc[company.index], company.score, atol=1e-14, rtol=0),
                f"{model} feature scores fail to reconcile")
        selected_part = part.loc[company.index]
        result = company[["model", "dt", "market", "security_id", "company_name", "code", "score",
                          "selection_rank", "krx_pbr", "m1", "revenue_yoy", "operating_margin", "turnover",
                          "momentum_60d", "volatility"]].join(selected_part.add_prefix("contribution_"))
        result = result.join(meta.actual_return)
        for group, members in settings["feature_groups"].items():
            result[f"contribution_{group}"] = selected_part[members].sum(axis=1)
        largest = np.argsort(-selected_part.to_numpy(), axis=1, kind="stable")[:, :2]
        result["largest_contributors"] = [" | ".join(part.columns[row]) for row in largest]
        profiles.append(result.reset_index(drop=True))
        for scope, sample in [("selected", part.loc[chosen]), ("other_S9", part.loc[~chosen])]:
            matrix = sample.assign(**{g: sample[f].sum(axis=1)
                                      for g, f in settings["feature_groups"].items()})
            for field, values in matrix.items():
                q10, q50, q90 = values.quantile([.1, .5, .9])
                score_stats.append(dict(model=model, scope=scope, variable=field, rows=len(values),
                                        mean=values.mean(), p10=q10, median=q50, p90=q90))
        # Hold remaining feature weights in the same proportion, then scale to sum to one.
        full = part.sum(axis=1)
        variants = pd.DataFrame({"full": full, **{
            field: (full-part[field])/(1-coef[field]) for field in fields
        }})
        minimum = settings["evaluation"]["min_securities"]
        metrics = data.weights.monthly_metrics(meta, variants, minimum)
        base = metrics.loc[metrics.model_id.eq("full")].set_index("month")
        for field, series in metrics.groupby("model_id", sort=False):
            pair = series.set_index("month").merge(
                base, left_index=True, right_index=True, suffixes=("_variant", "_full"), validate="one_to_one"
            )
            require(pair.labeled_rows_variant.eq(pair.labeled_rows_full).all(), "Ablation label support differs")
            row = dict(model=model, omitted=field, formation_rows=int(group_sizes.sum()),
                       label_rows=int(pair.labeled_rows_full.sum()))
            for name in ("rank_ic", "spread"):
                common = pair[[f"{name}_variant", f"{name}_full"]].dropna()
                row.update({f"{name}_months": len(common), f"{name}_full": common.iloc[:, 1].mean(),
                            f"{name}_variant": common.iloc[:, 0].mean(),
                            f"{name}_delta": (common.iloc[:, 0]-common.iloc[:, 1]).mean()})
            drops.append(row)
    raw = signals[fields].mul(settings["signal_directions"])
    frames = []
    for (month, market), rows in raw.groupby([signals.month, signals.market], sort=True):
        if len(rows) < 20:
            continue
        for method in ("pearson", "spearman"):
            matrix = rows.corr(method=method)
            matrix.index.name, matrix.columns.name = "left", "right"
            frames.append(matrix.stack().rename("correlation").reset_index().assign(
                month=month, market=market, method=method, rows=len(rows)))
    monthly = pd.concat(frames)
    summary = []
    for period, block in [("all", monthly), *monthly.groupby(monthly.month.dt.year)]:
        stats = block.groupby(["method", "market", "left", "right"]).correlation.agg(
            mean="mean", min="min", max="max", months="count", high_share=lambda s: s.abs().ge(.8).mean()
        ).reset_index()
        summary.append(stats.assign(period=period))
    return pd.DataFrame(score_stats), pd.concat(profiles), pd.DataFrame(drops), pd.concat(summary)


def paired_ic(settings, data):
    months = table("oos_monthly_rank_ic")
    pooled = months.loc[months.market.eq("pooled") & months.scope.eq("all_S9")]
    by = dict(tuple(pooled.groupby("model_id")))
    rows = [dict(model=model, baseline="B", **data.ablation.pair_months(by[model], by["B"], settings))
            for model in "CD"]
    wide = pooled.pivot(index="month", columns="model_id", values="rank_ic").dropna(subset=list("BCD"))
    wide = wide.assign(C_minus_B=wide.C-wide.B, D_minus_B=wide.D-wide.B)
    return pd.DataFrame(rows), wide.reset_index()


def pnl_replay():
    ledger = table("transaction_ledger")
    ledger = ledger.loc[ledger.fill_status.isin(["filled", "partial"])].copy()
    ledger["buy"] = ledger.trade_notional_krw.where(ledger.side.eq("buy"), 0)
    ledger["sell"] = ledger.trade_notional_krw.where(ledger.side.eq("sell"), 0)
    keys = ["model", "security_id"]
    fills = ledger.groupby(keys)[["buy", "sell", "transaction_cost_krw"]].sum()
    corporate = table("corporate_action_audit")
    dividends = corporate.loc[corporate.event.eq("cash_dividend")].copy()
    payments = dividends.groupby(keys).amount_krw.sum()
    marks = table("monthly_portfolio_holdings")
    last = table("daily_portfolio_nav").sort_values("dt")
    terminal = last.groupby("model").tail(1).set_index("model")
    marks = marks.loc[marks.dt.eq(last.dt.max())]
    terminal_marks = marks.groupby(keys).market_value_krw.sum()
    published_pnl = table("company_profit_loss_contribution").set_index(keys)
    rebuilt = fills.join(payments.rename("dividends"), how="outer").join(
        terminal_marks.rename("ending"), how="outer"
    ).fillna(0)
    rebuilt["net_pnl_krw"] = rebuilt.sell-rebuilt.buy-rebuilt.transaction_cost_krw+rebuilt.dividends+rebuilt.ending
    checks = {"buy": "total_buy_krw", "sell": "total_sales_krw", "transaction_cost_krw": "cost_krw",
              "dividends": "cash_dividends_krw", "ending": "ending_value_krw", "net_pnl_krw": "net_pnl_krw"}
    check = rebuilt.merge(published_pnl[list(checks.values())], left_index=True, right_index=True,
                          how="outer", suffixes=("", "_published"), validate="one_to_one").fillna(0)
    for col, expected in checks.items():
        suffix = "_published" if col == expected else ""
        require(np.allclose(check[col], check[expected+suffix], atol=.01, rtol=0), f"Ledger differs on {col}")
    rebuilt = rebuilt.join(published_pnl[["code", "company_name"]])
    totals = rebuilt.groupby("model").net_pnl_krw.sum()
    start = table("final_portfolio_performance").set_index("model").initial_krw
    require(np.allclose(totals, (terminal.nav_krw-start).reindex(totals.index), atol=.01, rtol=0),
            "Reconstructed security P&L does not reconcile to NAV")
    rebuilt["share_of_net_pnl"] = rebuilt.net_pnl_krw / totals.reindex(rebuilt.index.get_level_values("model")).to_numpy()
    perf = []
    for model, rows in rebuilt.reset_index().groupby("model"):
        ranked = rows.loc[rows.net_pnl_krw.gt(0)].sort_values(["net_pnl_krw", "security_id"], ascending=[False, True])
        day = last.loc[last.model.eq(model)].set_index("dt").cash_krw
        for k in (0, 1, 3, 5):
            removed = ranked.head(k)
            invested = ledger.loc[ledger.model.eq(model) & ledger.security_id.isin(removed.security_id)]
            paid = dividends.loc[dividends.model.eq(model) & dividends.security_id.isin(removed.security_id)]
            cash_flow = (invested.sell-invested.buy-invested.transaction_cost_krw).groupby(invested.trade_date).sum()
            cash_flow = cash_flow.add(paid.groupby("dt").amount_krw.sum(), fill_value=0)
            min_cash = (day-cash_flow.reindex(day.index, fill_value=0).cumsum()).min()
            pnl = removed.net_pnl_krw.sum()
            perf.append(dict(model=model, excluded=k, codes="|".join(removed.code), pnl_removed_krw=pnl,
                             share_of_net_pnl=pnl/totals[model], endpoint_return=(totals[model]-pnl)/start[model],
                             minimum_cash_krw=min_cash))
    return rebuilt.reset_index(), pd.DataFrame(perf)


def cash_only_replay(by_company, concentration, selected, quotes, events, dividends, sessions, settings):
    simulate = importlib.import_module("src.analysis.final_oos_backtest_ledger").simulate
    scenarios, frames = {}, []
    for row in concentration.itertuples(index=False):
        scenario = f"{row.model}_{row.excluded}"
        target = selected.loc[selected.model.eq(row.model)].copy()
        gains = by_company.loc[by_company.model.eq(row.model) & by_company.net_pnl_krw.gt(0)]
        excluded = gains.sort_values(["net_pnl_krw", "security_id"], ascending=[False, True]).head(row.excluded)
        remove = target.security_id.isin(excluded.security_id)
        # A zero-price dummy cannot trade and retains the original equal-weight slot.
        target.loc[remove, "security_id"] = "cash_slot:" + target.loc[remove, "security_id"]
        target.loc[remove, "close"] = 0
        target["model"] = scenario
        scenarios[scenario] = settings["models"][row.model]
        frames.append(target)
    executions = {signal: sessions[sessions.searchsorted(signal, side="right")]
                  for signal in pd.DatetimeIndex(selected.dt.unique()).sort_values()
                  if sessions.searchsorted(signal, side="right") < len(sessions)}
    inputs = SimpleNamespace(selected=pd.concat(frames), quotes=quotes, events=events,
                             dividends=dividends, executions=executions, sessions=sessions)
    ledger = simulate(inputs, {**settings, "models": scenarios})
    daily = ledger["daily"].sort_values(["model", "dt"], ignore_index=True)
    trades = ledger["trades"]
    require(not trades.security_id.str.startswith("cash_slot:").any() and daily.cash_krw.ge(0).all(),
            "Exclusion replay traded cash slots or used negative cash")
    original = daily.loc[daily.model.str.endswith("_0")].copy()
    original["model"] = original.model.str[0]
    original["dt"] = original.dt.dt.strftime("%Y-%m-%d")
    published_nav = table("daily_portfolio_nav")
    published_nav = published_nav.loc[published_nav.model.isin(settings["models"])]
    parity = original.merge(published_nav, on=["model", "dt"], validate="one_to_one",
                            suffixes=("_replay", "_published"))
    require(len(parity) == len(original) == len(published_nav)
            and np.allclose(parity.nav_krw_replay, parity.nav_krw_published, atol=.01, rtol=0),
            "Cash replay baseline does not match the published daily NAV")
    daily[["model", "excluded"]] = daily.model.str.split("_", expand=True)
    daily["excluded"] = daily.excluded.astype(int)
    daily["net_return"] = daily.nav_krw/settings["execution"]["initial_krw"]-1
    grouped = daily.groupby(["model", "excluded"])
    result = grouped.agg(replay_minimum_cash_krw=("cash_krw", "min"),
                         replay_return=("net_return", "last")).reset_index()
    scenarios = concentration.merge(result, on=["model", "excluded"], validate="one_to_one")
    return scenarios, daily[["model", "excluded", "dt", "nav_krw", "cash_krw", "net_return"]]


def value_paths(selected, eligible, prices, data):
    """Three observed month-ends ahead, retaining coverage and share-basis exclusions."""
    key = data.KEY[1:]
    columns = [*data.KEY, "industry_raw", "industry_available_on", "krx_bps_available_on",
               "krx_bps", "krx_pbr", "m1", "revenue_yoy", "operating_margin"]
    endpoints = eligible[columns].copy()
    endpoints["industry"] = endpoints.industry_raw.where(endpoints.industry_available_on.le(endpoints.dt))
    endpoints["bps"] = endpoints.krx_bps.where(endpoints.krx_bps_available_on.le(endpoints.dt))
    endpoints = endpoints.drop(columns=["industry_raw", "industry_available_on", "krx_bps_available_on", "krx_bps"])
    verified = prices.loc[prices.krx_price_agrees.eq(True) & prices.krx_close.gt(0), [*data.KEY, "krx_close"]]
    endpoints = endpoints.merge(verified, on=data.KEY, how="left", validate="one_to_one")
    endpoints["month"] = endpoints.dt.dt.to_period("M")
    formation = selected.loc[selected.model.isin(list("BCD")), [*data.KEY, "model", "security_id",
                                                                "company_name", "selection_rank"]]
    rows = formation.merge(endpoints, on=data.KEY, validate="many_to_one", how="left")
    rows["target_month"] = rows.month+3
    recent = endpoints.month.max()
    rows = rows.merge(endpoints.drop(columns="month").assign(target_month=endpoints.month)
                      .rename(columns={"dt": "end"}), on=[*key, "target_month"], suffixes=("", "_end"),
                      how="left", validate="many_to_one")
    # Share-count changes include issuance and potential unit changes. Screen with the daily
    # history, including unknown share counts and gaps, before taking price/BPS log ratios.
    paths = data.source_paths(ROOT)
    price_paths = [str(paths[y, "daily"]) for y in (2024, 2025, 2026)]
    rows["path_id"] = np.arange(len(rows))
    pairs = rows[["path_id", *key, "dt", "end"]]
    condition = " AND ".join(f'p."{col}" = r."{col}"' for col in key)
    with duckdb.connect() as db:
        db.register("target_paths", pairs)
        db.read_parquet(price_paths).create_view("daily")
        states = db.execute(f"""
            SELECT r.path_id, COUNT(p.dt) AS quote_days, COUNT(p.krx_listed_shares) AS share_days,
                   MIN(p.krx_listed_shares) AS min_shares, MAX(p.krx_listed_shares) AS max_shares,
                   COUNT(DISTINCT p.dt) AS distinct_days,
                   COUNT(*) FILTER (WHERE p.corporate_action OR p.changed_listed_shares
                                    OR p.scheduled_action) AS action_days
            FROM target_paths r LEFT JOIN daily p ON {condition} AND p.dt BETWEEN r.dt AND r."end"
            GROUP BY r.path_id
        """).df()
    rows = rows.merge(states, on="path_id", validate="one_to_one")
    calendar_days = prices[["dt", "market"]].drop_duplicates().groupby("market").dt.apply(
        lambda s: pd.DatetimeIndex(s).sort_values()
    )
    expected_days = pd.Series(0, index=rows.index)
    for market, group in rows.groupby("market"):
        end = group["end"].notna()
        valid = group.loc[end]
        days = calendar_days.loc[market]
        expected_days.loc[valid.index] = days.searchsorted(valid.end, side="right")-days.searchsorted(valid.dt)
    mature = rows.target_month.le(recent)
    both = rows.end.notna()
    verified_price = rows[["krx_close", "krx_close_end"]].gt(0).all(axis=1)
    bps_zero = rows[["bps", "bps_end"]].le(0).any(axis=1)
    has_bps = rows[["bps", "bps_end"]].notna().all(axis=1)
    share_continuity = rows.quote_days.eq(expected_days) & rows.distinct_days.eq(expected_days)
    share_continuity &= rows.share_days.eq(expected_days) & rows.min_shares.gt(0)
    same_basis = rows.min_shares.eq(rows.max_shares) & rows.action_days.eq(0)
    rows["decomposition_status"] = np.select(
        [~mature, ~both, bps_zero, ~has_bps, ~verified_price, ~share_continuity, ~same_basis],
        ["end_beyond_data", "endpoint_unavailable", "nonpositive_bps", "bps_unavailable",
         "price_unverified", "share_path_unverified", "share_change_or_action"], default="observed"
    )
    discount_ok = both & rows.industry.notna() & rows.industry.eq(rows.industry_end)
    discount_ok &= rows[["m1", "m1_end"]].notna().all(axis=1)
    discount_ok &= rows[["m1", "m1_end"]].lt(1).all(axis=1) & rows[["krx_pbr", "krx_pbr_end"]].gt(0).all(axis=1)
    rows["discount_observed"] = discount_ok
    for stem in ("", "_end"):
        rows[f"peer_pbr{stem}"] = (rows[f"krx_pbr{stem}"]/(1-rows[f"m1{stem}"])).where(discount_ok)
    rows["discount_change"] = (rows.m1_end-rows.m1).where(discount_ok)
    rows["discount_pattern"] = np.select(
        [discount_ok & rows.m1.le(0), discount_ok & rows.discount_change.lt(-1e-12),
         discount_ok & rows.discount_change.gt(1e-12), discount_ok],
        ["no_initial_discount", "narrowed", "widened", "unchanged"], default="unobserved")
    observed = rows.decomposition_status.eq("observed")
    rows["log_price"] = np.log(rows.krx_close_end.where(observed)/rows.krx_close.where(observed))
    rows["log_bps"] = np.log(rows.bps_end.where(observed)/rows.bps.where(observed))
    pbr0 = rows.krx_close.where(observed)/rows.bps.where(observed)
    pbr1 = rows.krx_close_end.where(observed)/rows.bps_end.where(observed)
    rows["log_pbr"] = np.log(pbr1/pbr0)
    require(np.allclose(rows.log_price, rows.log_pbr+rows.log_bps, equal_nan=True, atol=1e-12, rtol=0),
            "Price does not equal BPS times exact PBR")
    for col in ("revenue_yoy", "operating_margin"):
        rows[f"{col}_change"] = rows[f"{col}_end"]-rows[col]
    return rows.drop(columns="path_id")


def summarize_value(value):
    """Match comparison cells separately for each outcome and weighting calendar."""
    outcomes = ["discount_change", "log_price", "log_bps", "log_pbr",
                "revenue_yoy_change", "operating_margin_change"]
    rows = []
    for name in outcomes:
        support = value[value[name].notna()]
        # Near-zero base sales can make YoY arithmetic means unrepresentative.
        cell_stat = "median" if name in ("revenue_yoy_change", "operating_margin_change") else "mean"
        monthly = support.groupby(["market", "month", "model"])[name].agg([cell_stat, "size"])
        means = monthly[cell_stat].unstack("model")
        counts = monthly["size"].unstack("model")
        for model in "CD":
            for market in ("pooled", "KOSPI", "KOSDAQ"):
                pair = means[[model, "B"]].dropna()
                if market != "pooled":
                    pair = pair.loc[pair.index.get_level_values("market") == market]
                month = pair.groupby("month").mean()
                n = counts.reindex(pair.index).sum()
                rows.append(dict(outcome=name, cell_statistic=cell_stat, model=model, baseline="B", market=market,
                                 model_rows=int(n[model]), baseline_rows=int(n.B), market_months=len(pair),
                                 months=len(month), model_mean=month[model].mean(), baseline_mean=month.B.mean(),
                                 difference=(month[model]-month.B).mean()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    manifest = json.loads(published(f"{STEP45}/run_manifest.json"))
    settings = json.loads(published("config/45_final_oos_backtest.json"))
    input_hashes = manifest["inputs"]
    for path, digest in input_hashes.items():
        if path.endswith(".parquet"):
            with (ROOT/path).open("rb") as file:
                require(hashlib.file_digest(file, "sha256").hexdigest() == digest, f"STEP45 input changed: {path}")
    with tempfile.TemporaryDirectory(prefix="vqm-followup-") as directory:
        temporary = Path(directory)
        for folder in ("src", "config"):
            shutil.copytree(ROOT / folder, temporary / folder)
        # Direct execution avoids loading the working-tree src package before this import.
        sys.path.insert(0, str(temporary))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        prior = data.read_config(temporary, settings)
        settings.update(evaluation=prior[2]["evaluation"], seed=prior[2]["seed"])
        paths = data.source_paths(ROOT)
        prices, index, sessions = data.raw_close_inputs(paths, pd.Timestamp(settings["oos_start"]))
        panel = ROOT / settings["panel"]["path"]
        audit = []
        signals, scores, selected = data.load_signals(
            panel, ROOT / prior[3]["inputs"]["roa"], settings, prior, paths, prices, sessions, index, audit
        )
        quotes, events, alias_source = data.quote_and_event_inputs(paths, prices, sessions, audit)
        dividends = data.verified_dividends(paths, quotes.dropna(subset="isin"), sessions, alias_source, audit)
        selected["security_id"] = selected.security_id.replace(alias_source)
        released = table("company_selection_explanations")
        cols = ["model", "dt", "security_id"]
        reproduced = selected.assign(dt=selected.dt.dt.strftime("%Y-%m-%d"))
        parity = reproduced.merge(released, on=cols, suffixes=("_calc", "_published"), validate="one_to_one")
        require(len(parity) == len(released) == len(selected), "Published selection keys differ")
        require(np.allclose(parity.score_calc, parity.score_published, atol=1e-14, rtol=0),
                "Published selection scores differ")
        label_input = SimpleNamespace(paths=paths, signals=signals, index=index, sessions=sessions, audit=audit)
        labels, _ = data.build_labels(label_input, temporary)
        label_check = selected.merge(labels[[*data.KEY, "market_adjusted_return"]], on=data.KEY, validate="many_to_one")
        joint = label_check.assign(dt=label_check.dt.dt.strftime("%Y-%m-%d")).merge(
            released, on=cols, validate="one_to_one"
        )
        require(np.allclose(joint.market_adjusted_return, joint.actual_h60_market_adjusted_return,
                            equal_nan=True, atol=1e-13, rtol=0), "Published selected labels differ")
        eligible, filtered = eligible_panel(data, panel, prior, paths, prices, sessions)
        complete7 = eligible[list(settings["signal_directions"])].notna().all(axis=1)
        vqm7 = eligible.loc[complete7].sort_values(data.KEY, ignore_index=True).assign(eligible_key=True)
        vqm7_input = SimpleNamespace(paths=paths, signals=vqm7, index=index, sessions=sessions, audit=[])
        coverage_directory = temporary / "coverage"
        coverage_directory.mkdir()
        vqm7_labels, _ = data.build_labels(vqm7_input, coverage_directory)
        overlap = labels.merge(vqm7_labels[[*data.KEY, "market_adjusted_return"]], on=data.KEY,
                               validate="one_to_one", suffixes=("_s9", "_vqm7"))
        require(len(overlap) == len(labels) and np.allclose(
            overlap.market_adjusted_return_s9, overlap.market_adjusted_return_vqm7, equal_nan=True,
            atol=1e-13, rtol=0
        ), "VQM7 coverage sensitivity changed the published S9 labels")
        sample = sample_audit(eligible, signals, labels, vqm7_labels, settings["signal_directions"],
                              prior[2]["features_9"], filtered, data)
        contribution, company, ablation, correlation = scores_and_correlations(
            signals, selected, labels, settings, data
        )
        paired, monthly = paired_ic(settings, data)
        by_company, concentration = pnl_replay()
        value = value_paths(selected, eligible, prices, data)
        concentration, cash_nav = cash_only_replay(
            by_company, concentration, selected, quotes, events, dividends, sessions, settings
        )

    output = args.output
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    results = dict(sample_audit=sample, contribution_summary=contribution, company_scores=company,
                   ablation=ablation, correlations=correlation, paired_rank_ic=paired, monthly_rank_ic=monthly,
                   company_pnl=by_company, concentration=concentration, value_paths=value,
                   value_comparison=summarize_value(value), cash_exclusion_nav=cash_nav)
    for name, frame in results.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    print(f"Wrote {len(results)} tables to {tables}")


if __name__ == "__main__":
    main()
