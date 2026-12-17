"""Audit coverage and compare the fixed low-PBR signal in development only."""

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.valuation_core.models import evaluate
from .survivorship_panel import MODELS
from .survivorship_prices import EPISODE
from .survivorship_sources import KEY, SPELL

VQM = ["krx_pbr", "krx_bps", "earnings_yield", "roe_verified_ratio", "revenue_yoy", "operating_income_q",
       "debt_to_equity", "momentum_20d", "momentum_60d", "momentum_120d", "turnover_ratio", "market_cap_krw", "beta_252d"]


def exit_audit(exits, paths, years, daily_files, panel, labels):
    """Keep the denominator fixed to the official common-share episode records."""
    audit = exits.copy()
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB", "preserve_insertion_order": False}) as db:
        db.register("exits", audit[["exit_id", *EPISODE, "isin", "spell"]])
        db.read_parquet(str(paths["vendor"])).create_view("vendor")
        db.read_parquet(str(paths["mapped"])).create_view("mapped")
        for name, files in (("previous", [paths[y, "daily"] for y in years]), ("recovered", daily_files),
                            ("step18", [paths[y, "step18"] for y in years if paths[y, "step18"]])):
            if files:
                db.read_parquet([str(p) for p in files]).create_view(name)
        vendor = db.sql('''select e.exit_id, count(distinct v."거래일") as vendor_days from exits e join vendor v
            on upper(trim(v."시장"))=e.market and lpad(regexp_replace(v."종목코드", '^A', ''),6,'0')=e.code
            and try_cast(v."거래일" as date)>=e.listing_date and try_cast(v."거래일" as date)<e.delisting_date
            and v."종가(원)">0 and v."거래량(주)">0 group by e.exit_id''').df()
        audit = audit.merge(vendor, on="exit_id", how="left", validate="one_to_one")
        for name, spell, valid in (("mapped", "spell_id", "s.close>0 and s.volume>0"),
                                   ("step18", "spell_id", "s.close>0 and s.volume>0"),
                                   ("previous", "spell", "s.close>0 and s.volume>0 and s.price_observed and s.krx_price_agrees"),
                                   ("recovered", "spell", "s.close>0 and s.volume>0 and s.price_observed and s.krx_price_agrees")):
            matched = db.sql(f"""select e.exit_id, count(distinct s.dt) as {name}_days, max(s.dt) as {name}_last_trade
                from exits e join {name} s on s.market=e.market and s.code=e.code and s.isin=e.isin
                and s.listing_date=e.listing_date and cast(s.{spell} as varchar)=cast(e.spell as varchar)
                and s.dt<e.delisting_date and {valid}
                group by e.exit_id""").df()
            audit = audit.merge(matched, on="exit_id", how="left", validate="one_to_one")
    sample = panel.merge(exits.dropna(subset=SPELL)[["exit_id", *SPELL, "delisting_date"]], on=SPELL, validate="many_to_one")
    sample = sample.loc[sample.dt.lt(sample.delisting_date)]
    groups = sample.groupby("exit_id")
    coverage = groups.agg(old_months=("in_step26", "sum"), months=("dt", "size"), pit_months=("financial_pit", "sum"))
    coverage["old_pit_months"] = sample.financial_pit.where(sample.in_step26, False).groupby(sample.exit_id).sum()
    coverage["score_months"] = sample[list(MODELS)].notna().any(axis=1).groupby(sample.exit_id).sum()
    observed_labels = labels.loc[labels.horizon.eq(60), [*KEY, "market_adjusted_return", "baseline_market_adjusted_return"]]
    linked_labels = sample[[*KEY, "exit_id"]].merge(observed_labels, on=KEY, validate="one_to_one")
    for field, output in (("market_adjusted_return", "label_60_months"), ("baseline_market_adjusted_return", "old_label_60_months")):
        coverage[output] = linked_labels[field].notna().groupby(linked_labels.exit_id).sum()
    audit = audit.merge(coverage, on="exit_id", how="left", validate="one_to_one")
    counts = [c for c in audit if c.endswith(("_days", "_months")) or c == "months"]
    audit[counts] = audit[counts].fillna(0).astype(int)
    conditions = [audit.exit_identity.ne("linked"), audit.recovered_days.eq(0), audit.months.eq(0), audit.pit_months.eq(0)]
    audit["remaining_gap"] = np.select(conditions, ["listing_identity", "verified_price", "month_end", "pit_financial"],
                                        default="pit_available")
    audit["original_gap"] = np.select([audit.vendor_days.eq(0), audit.mapped_days.eq(0), audit.previous_days.eq(0),
                                       audit.old_months.eq(0), audit.old_pit_months.eq(0)],
                                      ["vendor_price", "step10_link_or_price", "step77_verified_price", "step26_month_end",
                                       "step26_pit_financial"], default="pit_available")
    audit["development_model_gap"] = np.select(
        [audit.delisting_date.ge("2024-01-01"), audit.score_months.eq(0), audit.label_60_months.eq(0)],
        ["evaluation_not_scored", "no_existing_peer_score", "no_verified_60_session_label"], default="score_and_label_available")
    return audit


def coverage_table(audit, panel, labels, actions, settlements, scores):
    rows = []

    def add(year, scope, metric, before, after, total, before_total=None):
        rows.append(dict(year=year, scope=scope, metric=metric, before=before, after=after, denominator=total,
                         baseline_denominator=total if before_total is None else before_total))

    for year, group in audit.groupby(audit.delisting_date.dt.year):
        for reason, fragment in group.groupby("reason_type"):
            add(year, "exit_reason", reason, None, len(fragment), len(group))
        for name, before, after in (("verified_price", "previous_days", "recovered_days"),
                                    ("month_end", "old_months", "months"), ("pit_finance", "old_pit_months", "pit_months")):
            add(year, "official_exits", name, group[before].gt(0).sum(), group[after].gt(0).sum(), len(group))
        settled = settlements.loc[settlements.exit_id.isin(group.exit_id) & settlements.scenario.eq("base")]
        add(year, "official_exits", "verified_liquidation_trade", None, settled.proceeds_krw.notna().sum(), len(group))
    for year, group in panel.groupby(panel.dt.dt.year):
        before = group.loc[group.in_step26]
        add(year, "listing", "distinct_listing_spells", len(before[SPELL].drop_duplicates()),
            len(group[SPELL].drop_duplicates()), None)
        add(year, "listing", "distinct_verified_issuers", before.corp_code.nunique(), group.corp_code.nunique(), None)
        for field in VQM:
            filled = before.pr103_fields.str.contains(f"{'per' if field == 'earnings_yield' else field};", regex=False)
            add(year, "VQM_months", field, (before[field].notna() & ~filled).sum(), group[field].notna().sum(),
                len(group), len(before))
    for (year, horizon), group in labels.groupby([labels.dt.dt.year, "horizon"]):
        add(year, "labels", str(horizon), group.baseline_market_adjusted_return.notna().sum(),
            group.market_adjusted_return.notna().sum(), len(group), group.in_step26.sum())
    splits = actions.loc[actions.kind.eq("split_consolidation")]
    for year, group in splits.groupby(splits.announced_on.dt.year):
        add(year, "corporate_actions", "split_ratio_verified", None, group.ratio.notna().sum(), len(group))
        add(year, "corporate_actions", "split_ratio_unresolved", None, group.ratio.isna().sum(), len(group))
    requested = scores.loc[scores.model.isin(MODELS)]
    for (year, model), group in requested.groupby([requested.dt.dt.year, "model"]):
        add(year, "frozen_STEP26_model_availability", model, group.valuation_ready.eq(True).sum(),
            panel.loc[panel.dt.dt.year.eq(year), model].notna().sum(), len(group))
    return pd.DataFrame(rows)


def validate_outputs(paths, daily_files, panel, labels, settlements, through):
    checks = {
        "repeated_month_key": int(panel.duplicated(KEY).sum()),
        "future_issuer_or_financial_inputs_in_verified_month": int((panel.financial_pit & panel[
            ["issuer_available_on", "financial_available_on", "source_input_available_on"]].gt(panel.dt, axis=0).any(axis=1)).sum()),
        "evaluation_performance_labels": int(labels.dt.ge("2024-01-01").sum()),
        "verified_missing_terminal_date": int((settlements.proceeds_krw.notna() & settlements.value_date.isna()).sum()),
    }
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.read_parquet([str(p) for p in daily_files]).create_view("integrated")
        db.read_parquet([str(paths[y, "daily"]) for y in range(2014, 2027)]).create_view("baseline")
        unchanged = 0
        for year in range(2014, 2027):
            unchanged += db.execute('''
                select count(*) from integrated i join baseline b using (dt, market, code, isin, listing_date, spell)
                where year(i.dt) = ? and year(b.dt) = ? and i.price_source = 'STEP77'
                and (i.close is distinct from b.close or i.volume is distinct from b.volume
                     or i.adjusted_price_return is distinct from b.adjusted_price_return)
            ''', [year, year]).fetchall()[0][0]
        checks["altered_existing_close_volume_or_adjusted_return"] = unchanged
        checks["out_of_listing_boundary_observations"] = db.execute('''
            select count(*) from integrated where dt < listing_date or dt > ? or dt >= delisting_date
        ''', [through.date()]).fetchall()[0][0]
        checks["liquidation_marked_ordinary_entry"] = db.sql('''
            select count(*) from integrated where trading_status = 'liquidation' and observed_eligible
        ''').fetchall()[0][0]
    frame = pd.DataFrame(checks.items(), columns=["check", "violations"])
    if frame.violations.any():
        raise ValueError(f"STEP 33 output invariants failed: {checks}")
    return frame


def diagnostics(panel, audit, labels, figure_path):
    development = panel.loc[panel.dt.lt("2024-01-01")].copy()
    exits = audit.loc[audit.delisting_date.lt("2024-01-01")].dropna(subset=SPELL)[SPELL].assign(exited=True)
    development = development.merge(exits, on=SPELL, how="left", validate="many_to_one")
    development["population"] = np.where(development.exited.eq(True), "exited_by_2023", "no_matched_exit_by_2023")
    distributions = development.groupby("population")[VQM].agg(["count", "median"]).stack(level=0).reset_index()
    distributions = distributions.rename(columns={"level_1": "variable"})
    valued = development.loc[development.krx_pbr.gt(0)].copy()
    valued["pbr_group"] = pd.cut(valued.krx_pbr, [0, .5, 1., 2., np.inf])
    bins = valued.groupby("pbr_group", observed=False).agg(months=("dt", "size"), exited_months=("exited", lambda x: x.eq(True).sum()))
    bins = bins.reset_index()
    bins["exit_fraction"] = bins.exited_months.div(bins.months.where(bins.months.gt(0)))
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.bar(bins.pbr_group.astype(str), bins.exit_fraction * 100, color="#376783")
    ax.set(title="Matched delisting by KRX PBR, 2014–2023", xlabel="KRX PBR (positive only)",
           ylabel="Months from a matched delisting (%)")
    ax.grid(axis="y", alpha=.25)
    figure.tight_layout()
    figure.savefig(figure_path, dpi=300)
    plt.close(figure)

    result = []
    scored = valued[[*KEY, "in_step26", "krx_pbr", "split"]].merge(
        labels.loc[labels.horizon.eq(60), [*KEY, "market_adjusted_return", "baseline_market_adjusted_return"]],
        on=KEY, validate="one_to_one")
    scored["low_pbr"] = -scored.krx_pbr
    same = scored.loc[scored.in_step26 & scored[["market_adjusted_return", "baseline_market_adjusted_return"]].notna().all(axis=1)]
    for sample, candidates, label in (
        ("original_population", scored.loc[scored.in_step26], "baseline_market_adjusted_return"),
        ("expanded_population", scored, "market_adjusted_return"),
        ("same_sample_before", same, "baseline_market_adjusted_return"),
        ("same_sample_after", same, "market_adjusted_return"),
    ):
        candidates = candidates.assign(corp_code=candidates["isin"] + "/" + candidates.market + "/" + candidates.spell)
        metrics, _ = evaluate(candidates, model_names=("low_pbr",), sample_models={"common": ("low_pbr",)},
                              label=label)
        result.append(metrics.assign(population=sample))
    return distributions, bins, pd.concat(result, ignore_index=True)
