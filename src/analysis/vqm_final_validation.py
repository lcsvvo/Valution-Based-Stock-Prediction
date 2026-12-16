"""Audit the selection changes from adding Q and M to the fixed value score."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile

import duckdb
import numpy as np
import pandas as pd

from . import vqm_recovery_validation as prior
from .vqm_recovery_statistics import confidence, nearby_pairs, paired_cells

P = prior.previous
OUTPUT = P.ROOT / "outputs/vqm_final_validation"
MODELS = ["A", "M1", "V", "VQ", "VM", "C", "B"]
PAIRS = [("VQ", "V"), ("VM", "V"), ("C", "VQ"), ("C", "VM"), ("C", "V")]
TYPES = ["investable_recovery", "surface_recovery", "discount_with_excess", "trap_candidate"]
GROUPS = ["common", "V_only", "VQM_only"]
OUTCOMES = ["level2", "discount_closed", "level3_aligned", "trap", "excess_positive_aligned",
            "excess_aligned", "h60"]


def read_prior(name):
    return pd.read_csv(prior.OUTPUT / "tables" / f"{name}.csv")


def aligned_outcomes(rows, index, data):
    """Use adjustment on the next session to extend verified returns back to signal close."""
    keys = data.KEY
    entry = rows[[*keys[1:], "entry"]].drop_duplicates().rename(columns={"entry": "dt"})
    signal = rows[keys].drop_duplicates()
    paths = [str(data.source_paths(P.ROOT)[y, "path"]) for y in (2024, 2025, 2026)]
    with duckdb.connect(config={"threads": 4}) as db:
        db.register("target", pd.concat([entry, signal]).drop_duplicates())
        db.read_parquet(paths).create_view("source")
        verified = db.execute("""
            SELECT dt, market, code, isin, listing_date, spell, adjusted_price_return, close
            FROM source SEMI JOIN target USING (dt, market, code, isin, listing_date, spell)
            WHERE krx_price_agrees AND price_observed AND close > 0
        """).df()
    starting = rows.merge(verified[keys + ["close"]].rename(columns={"close": "verified_signal_close"}),
                          on=keys, how="left", validate="many_to_one")
    starting = starting.merge(verified[keys + ["adjusted_price_return"]].rename(columns={"dt": "entry"}),
                              on=[*keys[1:], "entry"], how="left", validate="many_to_one")
    merged_index = index.set_index(["market", "dt"]).close
    m0 = merged_index.reindex(pd.MultiIndex.from_frame(starting[["market", "dt"]])).to_numpy()
    m1 = merged_index.reindex(pd.MultiIndex.from_frame(starting[["market", "return_end"]])).to_numpy()
    verified_entry = np.isfinite(starting.adjusted_price_return) & starting.adjusted_price_return.gt(-1)
    verified_signal = np.isclose(starting.verified_signal_close, starting.close_signal, rtol=0, atol=1e-9)
    observed = starting.stock_return.notna() & verified_entry & verified_signal & np.isfinite(m0) & np.isfinite(m1)
    starting["stock_aligned"] = ((1+starting.stock_return)*(1+starting.adjusted_price_return)-1).where(observed)
    starting["excess_aligned"] = starting.stock_aligned-(m1/m0-1)
    starting["aligned_status"] = starting.return_status.mask(
        starting.return_status.eq("observed") & ~observed, "signal_to_entry_unverified"
    )
    joint = starting.level2.notna() & starting.excess_aligned.notna()
    positive = starting.excess_aligned.gt(0)
    recovery = starting.level2.eq(1)
    starting["level3_aligned"] = (recovery & positive).astype(float).where(joint)
    starting["excess_positive_aligned"] = positive.astype(float).where(starting.excess_aligned.notna())
    starting["stock_positive_aligned"] = starting.stock_aligned.gt(0).astype(float).where(observed)
    typed = joint & starting.initial_discount
    starting["trap"] = (~recovery & ~positive).astype(float).where(typed)
    starting["outcome_type"] = pd.Series(np.select([recovery & positive, recovery, positive],
                                                   TYPES[:3], default=TYPES[3]), index=starting.index).where(typed)
    starting["level1"] = starting.initial_discount.astype(float)
    P.require(starting.loc[joint, "end"].eq(starting.loc[joint, "return_end"]).all(),
              "Discount and aligned return have different dates")
    return starting


def quantify(series):
    quantiles = series.quantile([.1, .25, .5, .75, .9])
    return dict(n=series.count(), mean=series.mean(), p10=quantiles.loc[.1], p25=quantiles.loc[.25],
                median=quantiles.loc[.5], p75=quantiles.loc[.75], p90=quantiles.loc[.9])


def analyze_groups(value, settings, data):
    key = data.KEY
    selected = value.loc[value.model.isin(["V", "C"])]
    coverage = selected.groupby(["sample", *key]).model.nunique().rename("models").reset_index()
    selected = selected.merge(coverage, on=["sample", *key], validate="many_to_one")
    selected["cohort"] = np.where(selected.models.eq(2), "common",
                                  np.where(selected.model.eq("V"), "V_only", "VQM_only"))
    union = selected.sort_values("model").drop_duplicates(["sample", *key])
    overlaps, profiles, types, comparisons = [], [], [], []
    fields = ["m1", *prior.FIELDS, *OUTCOMES, "stock_aligned", "operating_margin_change", "revenue_yoy_change"]
    for sample, block in union.groupby("sample"):
        for market, section in [("all", block), *block.groupby("market")]:
            found = section.cohort.value_counts()
            overlaps.append(dict(sample=sample, market=market, total=len(section),
                                 jaccard=found.get("common", 0)/len(section),
                                 **{f"{g}_rows": int(found.get(g, 0)) for g in GROUPS},
                                 **{f"{g}_unique": section.loc[section.cohort.eq(g), "issuer_id"].nunique()
                                    for g in GROUPS}))
        for cohort, group in block.groupby("cohort"):
            for scope, part in [("all", group), ("initial_discount", group.loc[group.initial_discount])]:
                for metric in dict.fromkeys(fields):
                    profiles.append(dict(sample=sample, cohort=cohort, scope=scope, metric=metric,
                                         selected_rows=len(part), **quantify(part[metric])))
        for names, section in [("cohort", block), ("model", value.loc[value["sample"].eq(sample)])]:
            for name, group in section.groupby(names):
                count = group.outcome_type.count()
                for category in TYPES:
                    rows = group.loc[group.outcome_type.eq(category)]
                    types.append(dict(sample=sample, grouping=names, group=name, outcome=category,
                                      initial=int(group.initial_discount.sum()), observed=count, rows=len(rows),
                                      rate=len(rows)/count if count else np.nan))
        for case, frame in [("exclusive", block.rename(columns={"cohort": "strategy"})),
                            ("whole", value.loc[value["sample"].eq(sample)].rename(columns={"model": "strategy"}))]:
            pairs = [("VQM_only", "V_only")] if case == "exclusive" else PAIRS
            for a, b in pairs:
                for scope, pool in [("all", frame), ("initial_discount", frame.loc[frame.initial_discount])]:
                    l, r = [pool.loc[pool.strategy.eq(g)] for g in (a, b)]
                    for metric in [*OUTCOMES, *(["level1"] if scope == "all" else [])]:
                        if scope == "all" and metric in ("level2", "level3_aligned", "discount_closed", "trap"):
                            l_metric, r_metric = [g.assign(**{metric: g[metric].where(g.initial_discount, 0)})
                                                  for g in (l, r)]
                        else:
                            l_metric, r_metric = l, r
                        methods = {"market_month": lambda: paired_cells(l_metric, r_metric, metric, False, settings)}
                        if scope == "initial_discount":
                            methods.update({
                                "depth_market_month": lambda: paired_cells(l.assign(industry="all"), r.assign(industry="all"),
                                                                           metric, True, settings),
                                "depth_industry": lambda: paired_cells(l, r, metric, True, settings),
                                "nearest_2p5pp": lambda: nearby_pairs(l, r, metric, settings),
                            })
                        for method, calculate in methods.items():
                            comparisons.append(dict(sample=sample, case=case, scope=scope, left=a, right=b, excluded=0,
                                                    metric=metric, method=method, **calculate()))
        if sample == "S9":
            exclusions = read_prior("investment_exclusion").query("model=='C'").set_index("excluded")
            for k in (1, 3, 5):
                codes = exclusions.loc[k, "codes"].split("|")
                subsets = [
                    ("whole", value.loc[value["sample"].eq(sample) & value.initial_discount], "C", "V", "model"),
                    ("exclusive", block.loc[block.initial_discount], "VQM_only", "V_only", "cohort"),
                ]
                for case, pool, a, b, marker in subsets:
                    l, r = [pool.loc[pool[marker].eq(g) & ~pool.code.isin(codes)] for g in (a, b)]
                    for metric in ("level3_aligned", "trap", "excess_aligned"):
                        stats = paired_cells(l.assign(industry="all"), r.assign(industry="all"), metric, True, settings)
                        comparisons.append(dict(sample=sample, case=case, scope="initial_discount", left=a, right=b,
                                                excluded=k, metric=metric, method="depth_market_month", **stats))
    results = pd.DataFrame(comparisons)
    family = ["sample", "case", "scope", "method", "excluded"]
    results["p_holm"] = results.groupby(family).p.transform(data.ablation.holm)
    return union, pd.DataFrame(overlaps), pd.DataFrame(profiles), pd.DataFrame(types), results


def profiles_by_type(value, union, background):
    params = read_prior("shap_summary").query("group=='all'").set_index("feature")
    means = background.mean()
    P.require(np.allclose(means, params.loc[prior.FIELDS, "background_mean"], rtol=0, atol=1e-13),
              "Development SHAP background differs from the previous analysis")
    rows = pd.concat([value.assign(grouping="model", group=value.model),
                      union.assign(grouping="cohort", group=union.cohort)], ignore_index=True)
    rank_fields = [f"rank_{f}" for f in prior.FIELDS]
    phi = (rows[rank_fields].set_axis(prior.FIELDS, axis=1)-means)/7
    P.require(np.allclose(means.mean()+phi.sum(axis=1), rows.score_c, rtol=0, atol=1e-14), "SHAP sum differs")
    rows = rows.join(phi.add_prefix("shap_"))
    for name, group in {"V": prior.V, "Q": prior.Q, "M": prior.M}.items():
        rows[f"shap_{name}"] = phi[group].sum(axis=1)
        rows[f"score_{name}"] = rows[[f"rank_{f}" for f in group]].mean(axis=1)
    summaries, cases = [], []
    named = rows.assign(outcome=rows.outcome_type).dropna(subset="outcome")
    for labels, part in [(["sample", "grouping", "group"], rows.assign(outcome="all")),
                         (["sample", "grouping", "group"], named)]:
        for dims, section in part.groupby([*labels, "outcome"]):
            fields = [*prior.FIELDS, *rank_fields, "score_V", "score_Q", "score_M",
                      *[f"shap_{v}" for v in [*prior.FIELDS, "V", "Q", "M"]]]
            for field in fields:
                summaries.append(dict(zip([*labels, "outcome"], dims, strict=True), metric=field,
                                      mean_abs=section[field].abs().mean(), **quantify(section[field])))
    chosen = named.query("sample == 'S9' and grouping == 'model' and group == 'C'")
    for _, group in chosen.groupby("outcome"):
        # Earliest available signal with this outcome, then original selection rank and listing identity.
        cases.append(group.sort_values(["dt", "selection_rank", "market", "code", "isin"]).head(1))
    columns = ["outcome", "dt", "market", "code", "isin", "company_name", "score_c", "m1", "discount_narrowing",
               "excess_aligned", *[f"shap_{f}" for f in [*prior.FIELDS, "V", "Q", "M"]]]
    return pd.DataFrame(summaries), pd.concat(cases)[columns]


def margin_table(value, settings, data):
    records = []
    filtered = value.loc[value.initial_discount & value.outcome_type.notna()].copy()
    filtered["positive_margin"] = filtered.operating_margin.gt(0)
    for (sample, model), section in filtered.groupby(["sample", "model"]):
        for (depth, margin), group in section.groupby(["depth", "positive_margin"], observed=True):
            records.append(dict(sample=sample, model=model, method="depth", depth=depth, positive_margin=margin,
                                rows=len(group), level3=group.level3_aligned.mean(), trap=group.trap.mean()))
        a, b = [section.loc[section.positive_margin.eq(sign)] for sign in (True, False)]
        for metric in ["level3_aligned", "trap"]:
            stats = paired_cells(a, b, metric, True, settings)
            records.append(dict(sample=sample, model=model, method="depth_industry", metric=metric, **stats))
    result = pd.DataFrame(records)
    result["p_holm"] = result.groupby(["sample", "method"]).p.transform(data.ablation.holm)
    return result


def return_relationship(value, settings):
    exclusion = read_prior("investment_exclusion").query("model=='C'").set_index("excluded")
    rows, points = [], []
    for (sample, model), block in value.groupby(["sample", "model"]):
        for k in ([0, 1, 3, 5] if model == "C" and sample == "S9" else [0]):
            codes = exclusion.loc[k, "codes"].split("|") if k else []
            group = block.loc[block.initial_discount & ~block.code.isin(codes)]
            valid = group.dropna(subset=["level3_aligned"])
            narrowed = valid.loc[valid.level2.eq(1)]
            kept = valid.loc[valid.level2.eq(0)]
            rho = valid[["discount_narrowing", "excess_aligned"]].corr(method="spearman").iloc[0, 1]
            month_rho = valid.groupby("month")[["discount_narrowing", "excess_aligned"]].corr(method="spearman")
            month_rho = month_rho.xs("discount_narrowing", level=1).excess_aligned.dropna()
            for status, part in [("all", valid), ("narrowed", narrowed), ("not_narrowed", kept)]:
                rows.append(dict(sample=sample, model=model, excluded=k, category=status, initial_rows=len(group),
                                 positive_stock=part.stock_positive_aligned.mean(),
                                 positive_excess=part.excess_positive_aligned.mean(), level3=part.level3_aligned.mean(),
                                 spearman=rho if status == "all" else np.nan,
                                 **(confidence(month_rho, settings) if status == "all" else {}),
                                 **quantify(part.excess_aligned)))
            if sample == "S9" and model in ("V", "C") and k == 0:
                points.append(valid[["dt", "market", "code", "discount_narrowing", "excess_aligned", "outcome_type", "model"]])
    return pd.DataFrame(rows), pd.concat(points)


def link_lots(value):
    lots = P.table("company_profit_loss_lots").query("model=='C'")
    trades = P.table("transaction_ledger").query("model=='C' and side=='buy' and filled_quantity>0")
    first = trades.sort_values(["trade_date", "signal_date"]).drop_duplicates("lot_id")
    lots = lots.merge(first[["lot_id", "signal_date", "trade_date"]], on="lot_id", how="left", validate="one_to_one")
    P.require(lots.trade_date.eq(lots.entry_date).all(), "Lot opening buy differs from the published opening date")
    base = value.query("sample=='S9' and model=='C'").copy()
    base["signal_date"] = base.dt.dt.strftime("%Y-%m-%d")
    lots = lots.merge(base[["security_id_official", "signal_date", "initial_discount", "outcome_type", "return_end"]],
                      left_on=["security_id", "signal_date"], right_on=["security_id_official", "signal_date"],
                      how="left", validate="many_to_one")
    lots["outcome"] = lots.outcome_type.fillna("future_unobserved")
    lots.loc[lots.initial_discount.eq(False), "outcome"] = "no_initial_discount"
    lots.loc[lots.security_id_official.isna(), "outcome"] = "selection_unlinked"
    total = P.table("final_portfolio_performance").query("model=='C'").pnl_krw.iat[0]
    P.require(abs(lots.net_pnl_krw.sum()-total) <= .01, "Lot amounts differ from final portfolio P&L")
    exclusions = read_prior("investment_exclusion").query("model=='C'").set_index("excluded")
    result = []
    for k in (0, 1, 3, 5):
        codes = exclusions.loc[k, "codes"].split("|") if k else []
        block = lots.loc[~lots.code.isin(codes)]
        for outcome, group in block.groupby("outcome"):
            result.append(dict(excluded=k, outcome=outcome, lots=len(group), securities=group.security_id.nunique(),
                               net_pnl_krw=group.net_pnl_krw.sum(),
                               share_of_remaining_pnl=group.net_pnl_krw.sum()/block.net_pnl_krw.sum(),
                               positive_lots=group.net_pnl_krw.gt(0).sum()))
    return pd.DataFrame(result)


def model_summary(value):
    rows = []
    for (sample, model), group in value.groupby(["sample", "model"]):
        under = group.loc[group.initial_discount]
        row = dict(sample=sample, model=model, formation=len(group), discount_rate=group.initial_discount.mean(),
                   return_observed=group.excess_aligned.count(), joint_observed=under.level3_aligned.count(),
                   **{f"{m}_{stat}": getattr(under[m], stat)() for m in OUTCOMES for stat in ("mean", "count")})
        for col in ("return_status", "aligned_status", "decomposition_status"):
            row.update({f"{col}_{k}": n for k, n in group[col].value_counts().items()})
        row.update({f"discount_status_{k}": n for k, n in group.discount_status.value_counts().items()})
        rows.append(row)
    return pd.DataFrame(rows)


def h60_differences(signals, labels, scores, common, data, settings):
    fixed = scores.loc[common, MODELS].set_axis(signals.index)
    meta = signals[["month"]].join(labels.market_adjusted_return.rename("actual_return"))
    monthly = data.weights.monthly_metrics(meta, fixed, settings["evaluation"]["min_securities"])
    published = read_prior("h60").set_index("model")
    average = monthly.groupby("model_id").rank_ic.mean()
    P.require(np.allclose(average, published.loc[average.index, "rank_ic"], atol=1e-13, rtol=0),
              "H60 model IC does not reproduce the previous run")
    by = dict(tuple(monthly.groupby("model_id")))
    rows = pd.DataFrame([dict(left=a, right=b, **data.ablation.pair_months(by[a], by[b], settings))
                         for a, b in PAIRS])
    rows["p_holm"] = data.ablation.holm(rows.nw_p_exploratory)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    settings = json.loads(P.published("config/45_final_oos_backtest.json"))
    with tempfile.TemporaryDirectory(prefix="vqm-final-") as directory:
        temporary = Path(directory)
        for folder in ("src", "config"):
            shutil.copytree(P.ROOT / folder, temporary / folder)
        sys.path.insert(0, str(temporary))
        data = importlib.import_module("src.analysis.final_oos_backtest_data")
        config = data.read_config(temporary, settings)
        settings.update(evaluation=config[2]["evaluation"], seed=config[2]["seed"])
        eligible, s9, official_scores, official, labels, prices, index, sessions, background, hashes = prior.input_data(
            temporary, data, settings, config
        )
        eligible, ranks, scores, selections, common = prior.form_strategies(
            eligible, s9, official_scores, official, settings, data
        )
        targets = selections.loc[selections.model.isin([*MODELS, "D"])]
        value = prior.outcomes_for_selections(targets, eligible, prices, index, data)
        value = value.loc[value.model.isin(MODELS)]
        label = labels[[*data.KEY, "market_adjusted_return"]].rename(columns={"market_adjusted_return": "h60"})
        # H60 remains the fixed S9 comparison. VQM7 does not inherit a partial set of S9 outcomes.
        features = [field for field in prior.FIELDS if field not in value.columns]
        enrich = eligible[[*data.KEY, "close", "corp_code", *features]].join(ranks.add_prefix("rank_")).join(scores.C.rename("score_c"))
        value = value.merge(enrich.rename(columns={"close": "close_signal"}), on=data.KEY, validate="many_to_one")
        value = value.merge(label, on=data.KEY, how="left", validate="many_to_one")
        value["h60"] = value.h60.where(value["sample"].eq("S9"))
        # Official company/alias keys follow the published ledger.
        quotes, _, aliases = data.quote_and_event_inputs(data.source_paths(P.ROOT), prices, sessions, [])
        del quotes
        value["security_id_official"] = value.security_id.replace(aliases)
        value["issuer_id"] = value.corp_code.astype("string").replace("", pd.NA).fillna(value.security_id)
        names = official[[*data.KEY, "company_name"]].drop_duplicates(data.KEY)
        value = value.merge(names, on=data.KEY, how="left", validate="many_to_one")
        value["discount_status"] = np.select([value.discount_observed, value.decomposition_status.eq("end_beyond_data"),
                                              value.end.isna(), value.industry.isna() | ~value.industry.eq(value.industry_end)],
                                             ["observed", "end_beyond_data", "endpoint_unavailable", "industry_unmatched"],
                                             default="pbr_or_m1_unusable")
        value = aligned_outcomes(value, index, data)
        union, overlap, groups, types, contrasts = analyze_groups(value, settings, data)
        shp, examples = profiles_by_type(value, union, background)
        relation, plot_rows = return_relationship(value, settings)
        outputs = dict(overlap=overlap, cohort_profiles=groups, outcome_types=types, contrasts=contrasts,
                       model_summary=model_summary(value), margin=margin_table(value, settings, data),
                       shap_profiles=shp, cases=examples, return_relationship=relation, relationship_points=plot_rows,
                       lot_pnl=link_lots(value), h60_contrasts=h60_differences(s9, labels, scores, common, data, settings))
    folder = options.output / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, result in outputs.items():
        result.to_csv(folder / f"{name}.csv", index=False)
    manifest = dict(commit=P.COMMIT, panel_hashes=hashes, background_rows=len(background),
                    np_version=np.__version__, pd_version=pd.__version__, settings=settings["evaluation"],
                    reference_files={f"tables/{name}.csv": data.features.sha256(prior.OUTPUT / "tables" / f"{name}.csv")
                                     for name in ["h60", "shap_summary", "investment_exclusion"]})
    (options.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(outputs)} tables")


if __name__ == "__main__":
    main()
