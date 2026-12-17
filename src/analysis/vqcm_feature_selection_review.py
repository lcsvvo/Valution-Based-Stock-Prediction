"""Reassess STEP 41 on the final panel and preserve its historical benchmark."""

import json
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from . import vqcm_feature_selection as step41
from .vqcm_baseline_data import rim_inputs, sample_flags
from src.preprocessing.financial_timing import within


MATCH_KEY = [*step41.LISTING_KEY, "split", "month"]
HISTORY = {"development": ["2014-01-01", "2022-01-01"],
           "internal_validation": ["2022-01-01", "2024-01-01"]}


def validate_history(config):
    if (list(config["splits"].items()) != list(HISTORY.items())
            or config["sealed_oos"] != ["2024-01-01", "2027-01-01"]
            or config["exclude_spac"] is not True):
        raise ValueError("Final STEP 41 requires its historical splits, sealed OOS and SPAC exclusion")


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def version_comparison(versions, keys, metrics):
    """Keep the three available-population estimates on the same row."""
    before = None
    for version, table in versions.items():
        values = table.set_index(keys)[metrics].add_suffix(f"_{version}")
        if before is None:
            before = values
        else:
            before = before.join(values, how="outer", validate="one_to_one")
    for metric in metrics:
        before[f"{metric}_delta_final_published"] = before[f"{metric}_final"] - before[f"{metric}_published"]
        before[f"{metric}_delta_spac"] = before[f"{metric}_old_non_spac"] - before[f"{metric}_published"]
        before[f"{metric}_delta_final_old_non_spac"] = before[f"{metric}_final"] - before[f"{metric}_old_non_spac"]
    return before.reset_index()


def signal_coverage(panel, samples, *, annual=False):
    groups = [("ALL", panel)] + list(panel.groupby("market", sort=True))
    for market, market_rows in groups:
        keys = ["split", "delisted_history"]
        if annual:
            keys.append(market_rows.dt.dt.year.rename("year"))
        for values, rows in market_rows.groupby(keys, sort=True):
            dimensions = dict(zip(("split", "delisted_history", "year"), values))
            label = rows[step41.Y].notna()
            for sample, selected in samples.items():
                available = selected.loc[rows.index]
                n = int(available.sum())
                yield dict(market=market, **dimensions, sample=sample, eligible_rows=len(rows),
                           actual_rows=int(label.sum()), available_rows=n,
                           available_actual_rows=int((available & label).sum()),
                           coverage=n / len(rows), missing_rate=1 - n / len(rows))


def label_overlap(panel, fields, groups):
    combinations = {**{name: [name] for name in fields},
                    **{f"group:{name}": members for name, members in groups.items()},
                    "all_features": fields}
    result = []
    for split, market, rows in step41.reporting_partitions(panel):
        for year, part in [(0, rows), *rows.groupby(rows.dt.dt.year)]:
            observed = part[step41.Y].notna()
            for scope, members in combinations.items():
                result.append(dict(split=split, market=market, year=year, scope=scope,
                                   eligible_actual_rows=int(observed.sum()),
                                   available_actual_rows=int((part[members].notna().all(axis=1) & observed).sum())))
    return pd.DataFrame(result)


def paired_inputs(old, final, fields):
    # Listing identity prevents a reused ticker from matching a different security.
    keep = [*MATCH_KEY, *fields, step41.Y]
    joined = old[keep].merge(final[keep], on=MATCH_KEY, how="inner", validate="one_to_one",
                             suffixes=("_old", "_final"))
    return {
        version: joined[[*MATCH_KEY, *(f"{name}_{version}" for name in [*fields, step41.Y])]]
        .rename(columns={f"{name}_{version}": name for name in [*fields, step41.Y]})
        for version in ("old", "final")
    }


def matched_comparison(old, final, config):
    fields = list(config["features"])
    versions = paired_inputs(old, final, fields)
    a, b = versions.values()
    minimum = config["minimum_securities"]
    label_both = a[step41.Y].notna() & b[step41.Y].notna()
    flags = {name: a[name].notna() & b[name].notna() for name in fields}
    blocks, availability = [], []
    common = {version: rows.assign(**{name: rows[name].where(flags[name]) for name in fields})
              for version, rows in versions.items()}
    for version, rows in common.items():
        monthly = step41.monthly_correlations(rows, fields, minimum)
        stats = step41.summarize_correlations(monthly, config["high_correlation"]["spearman_threshold"])
        blocks.append(stats.assign(version=version, metric="correlation", comparison="pair_common"))
    for split, market, rows in step41.reporting_partitions(a):
        ix = rows.index
        for name in fields:
            previous, current = a.loc[ix, name], b.loc[ix, name]
            both = flags[name].loc[ix]
            changed = both & ~np.isclose(previous, current, rtol=1e-9, atol=1e-12)
            availability.append(dict(split=split, market=market, feature=name, metric="availability",
                                     comparison="listed_key_common", eligible_rows=len(ix),
                                     available_both=int(both.sum()), changed_values=int(changed.sum()),
                                     gained_values=int((current.notna() & previous.isna()).sum()),
                                     lost_values=int((previous.notna() & current.isna()).sum()),
                                     actual_both=int(label_both.loc[ix].sum())))
    results = []
    all_common = pd.DataFrame(flags).all(axis=1)
    for version, rows in common.items():
        for split, month, market, section in step41.cross_sections(rows):
            for name in fields:
                for sample, selected in (("feature_common", label_both), ("all_features_common", label_both & all_common)):
                    candidate = section.loc[selected.loc[section.index]]
                    metrics = step41.evaluate_signal(candidate[name], candidate[step41.Y], minimum)
                    results.append(dict(version=version, split=split, month=month, market=market, feature=name,
                                        scope="matched", sample=sample, **metrics))
    monthly = pd.DataFrame(results)
    for version, rows in monthly.groupby("version", sort=True):
        summary = step41.summarize_predictions(step41.equal_markets(rows), config["newey_west_lags"])
        blocks.append(summary.rename(columns={"sample": "comparison"}).assign(version=version, metric="rank_ic"))
    left_corr, right_corr = blocks[:2]
    if not left_corr[step41.CORR_KEY + ["common_rows"]].equals(right_corr[step41.CORR_KEY + ["common_rows"]]):
        raise ValueError("Matched correlation samples differ between panel versions")
    left_ic, right_ic = blocks[2:]
    check = ["split", "market", "feature", "comparison", "labeled_rows"]
    if not left_ic[check].equals(right_ic[check]):
        raise ValueError("Matched label samples differ between panel versions")
    for block in blocks[:2]:
        block["pair_key"] = block.left + "|" + block.right
    audit = {"matched_listing_rows": len(a), "matched_actual_rows": int(label_both.sum()),
             "matched_actual_value_changes": int((label_both & a[step41.Y].ne(b[step41.Y])).sum()),
             "old_non_spac_only_trading_rows": len(old) - len(a),
             "final_only_trading_rows": len(final) - len(b)}
    return pd.concat([pd.DataFrame(availability), *blocks], ignore_index=True), audit


def financial_audit(path, panel, config):
    features = {name: spec["column"] for name, spec in config["features"].items()
                if spec["group"] in ("Q", "C") and name != "roa"}
    fields = ["src", "receipt", "scope", "corp_code", "available_on", "period_end"]
    columns = [*step41.KEY, "corp_code", "issuer_available_on", "delisted_spell_corp_code",
               "peer_corp_code", "peer_issuer_available_on"]
    for column in features.values():
        columns.extend([column, *(f"{column}_{name}" for name in fields)])
    raw = pd.read_parquet(path, columns=columns, filters=[
        ("dt", ">=", pd.Timestamp("2014")), ("dt", "<", pd.Timestamp("2024")),
        ("signal_tradable", "=", True), ("is_spac", "=", False),
    ])
    data = panel[[*step41.KEY, "split", "delisted_history", *features]].merge(
        raw, on=step41.KEY, how="left", validate="one_to_one"
    )
    rows = []
    for feature, column in features.items():
        source = data[f"{column}_src"].fillna("missing")
        source_family = source.str.split(r"\.|/", n=1, regex=True).str[0]
        issuer = data[f"{column}_corp_code"]
        compiled_issuer = data.corp_code.where(data.issuer_available_on.le(data.dt))
        peer_issuer = data.peer_corp_code.where(data.peer_issuer_available_on.le(data.dt))
        known = compiled_issuer.fillna(peer_issuer).fillna(data.delisted_spell_corp_code)
        mismatched = issuer.notna() & known.notna() & issuer.ne(known)
        present = np.isfinite(data[column])
        retained = data[feature].notna()
        details = pd.DataFrame({
            "split": data.split, "delisted_history": data.delisted_history, "source": source_family,
            "raw_rows": present, "retained_rows": retained,
            "late_or_missing_available": present & ~data[f"{column}_available_on"].le(data.dt),
            "stale_or_missing_period": present & ~within(data.dt, data[f"{column}_period_end"], 6),
            "missing_receipt": present & data[f"{column}_receipt"].isna(),
            "invalid_statement_scope": present & ~data[f"{column}_scope"].isin(["CFS", "OFS"]),
            "issuer_conflict": present & mismatched.fillna(False),
            "issuer_unresolved": present & (known.isna() | issuer.isna()),
        })
        rows.append(details.groupby(["split", "delisted_history", "source"], as_index=False).sum()
                    .assign(feature=feature))
    return pd.concat(rows, ignore_index=True)


def run(root, config, final, tables):
    settings = config["final_review"]
    old_config_path = root / settings["published_config"]
    rim_config_path = root / settings["rim_config"]
    old_config, rim_config = map(read_config, [old_config_path, rim_config_path])
    if (old_config["splits"] != HISTORY or rim_config["splits"] != HISTORY
            or rim_config["sealed_oos"] != config["sealed_oos"]
            or rim_config["panel"] != {"path": config["inputs"]["panel"], "sha256": config["inputs"]["panel_sha256"]}
            or rim_config["label"] != {key: config["label"][key] for key in rim_config["label"]}):
        raise ValueError("STEP 41/42 historical, panel or label specifications differ")
    fields = list(config["features"])
    groups = step41.feature_groups(config["features"])
    core = rim_config["features_9"]
    if (set(core) != set(tables["feature_selection_summary"].query("status == 'core'").feature)
            or set(rim_config["features_10"]) != {*core, "rim"}):
        raise ValueError("STEP 42 reproduction feature sets differ")
    minimum = config["minimum_securities"]
    hashes = {path.relative_to(root).as_posix(): step41.sha256(path) for path in [old_config_path, rim_config_path]}
    old, prior, old_hashes, old_audit = step41.load_inputs(root, old_config)
    hashes.update(old_hashes)
    panel_path = root / config["inputs"]["panel"]
    flags = pd.read_parquet(panel_path, columns=[*step41.LISTING_KEY, "is_spac"],
                            filters=[("dt", "<", pd.Timestamp("2024"))])
    old_flags = old[step41.LISTING_KEY].merge(flags, on=step41.LISTING_KEY, how="left", validate="one_to_one")
    if old_flags.is_spac.isna().any():
        raise ValueError("A historical listing cannot be classified under the final-panel SPAC mask")
    old_non_spac = old.loc[~old_flags.is_spac.to_numpy(dtype=bool)].copy()
    print(f"이전 패널 {len(old):,}건, 동일 스팩 제외 기준 {len(old_non_spac):,}건", flush=True)

    def published(name):
        path = root / "outputs" / old_config["stage_id"] / "tables" / f"{name}.csv"
        hashes[path.relative_to(root).as_posix()] = step41.sha256(path)
        return read_csv(path)

    native_coverage, years, _ = step41.coverage_and_distribution(old_non_spac, fields, groups)
    coverage = pd.concat([native_coverage.assign(year=0), years], ignore_index=True)
    after_coverage = pd.concat([tables["feature_coverage"].assign(year=0), tables["feature_coverage_by_year"]],
                               ignore_index=True)
    prior_coverage = pd.concat([published("feature_coverage").assign(year=0),
                                published("feature_coverage_by_year")], ignore_index=True)
    versions = {"published": (prior_coverage, old), "old_non_spac": (coverage, old_non_spac),
                "final": (after_coverage, final)}
    coverage_keys = ["split", "market", "scope", "year"]
    comparison_coverage = version_comparison(
        {name: table.merge(label_overlap(panel, fields, groups), on=coverage_keys, validate="one_to_one")
         for name, (table, panel) in versions.items()},
        coverage_keys, ["eligible_rows", "available_rows", "missing_rate", "coverage",
                        "eligible_actual_rows", "available_actual_rows"]
    )
    old_monthly = step41.monthly_correlations(old_non_spac, fields, minimum)
    old_corr = step41.summarize_correlations(old_monthly, config["high_correlation"]["spearman_threshold"])
    comparison_corr = version_comparison(
        {"published": published("all_feature_correlation").query("scope == 'pairwise'"), "old_non_spac": old_corr,
         "final": tables["all_feature_correlation"].query("scope == 'pairwise'")},
        step41.CORR_KEY, ["mean_spearman", "mean_pearson", "common_rows", "valid_months"]
    )
    old_prediction = step41.prediction_monthly(old_non_spac, fields, groups, [], minimum, common_groups=False)
    old_summary = step41.evaluate_predictability(old_prediction, prior, config)
    prediction_tables = ["single_feature_rank_ic", "low_pbr_conditional_rank_ic", "partial_rank_correlation"]
    previous = {name: published(name) for name in prediction_tables}
    for summaries in (previous, old_summary, tables):
        singles = summaries["single_feature_rank_ic"]
        singles["absolute_ic_rank"] = (singles.groupby(["split", "market"]).mean_rank_ic
                                       .transform(lambda values: values.abs().rank(ascending=False, method="min")))
    comparisons = []
    for name in prediction_tables:
        metrics = ["mean_rank_ic", "rank_ic_months", "evaluated_rows"]
        if name == "single_feature_rank_ic":
            metrics += ["absolute_ic_rank"]
        if name != "partial_rank_correlation":
            metrics += ["mean_spread"]
        comparisons.append(version_comparison(
            {"published": previous[name], "old_non_spac": old_summary[name], "final": tables[name]},
            step41.EVAL_KEY, metrics
        ))
    matched, match_audit = matched_comparison(old_non_spac, final, config)

    print("STEP 42의 두 RIM 보완 증빙 및 원천 증빙 검증", flush=True)
    verified, rim_audit, rim_hashes = rim_inputs(final, root, rim_config)
    hashes.update(rim_hashes)
    extended = final.merge(verified, on=step41.LISTING_KEY, validate="one_to_one")
    if len(extended) != len(final):
        raise ValueError("RIM evidence reduced the eligible signal universe")
    field = rim_config["rim"]["column"]
    rim_sources = pd.read_parquet(panel_path, columns=[*step41.KEY, field, f"{field}_src"],
                                  filters=[("dt", "<", pd.Timestamp("2024"))])
    source = extended[[*step41.KEY, "split", "rim"]].merge(rim_sources, on=step41.KEY, validate="one_to_one")
    source_rows = source.loc[source[field].notna()].assign(passed=source.rim.notna())
    source_audit = source_rows.groupby(["split", f"{field}_src"], as_index=False).agg(
        base=(field, "size"), passed=("passed", "sum")
    ).rename(columns={f"{field}_src": "check"})
    source_audit = source_audit.assign(scope="panel_source", excluded=source_audit.base - source_audit.passed,
                                       rate=source_audit.passed / source_audit.base)
    evidence = pd.DataFrame([
        dict(scope="release_evidence", check=name, path=spec["path"], sha256=hashes[spec["path"]])
        for name, spec in rim_config["rim"]["release_evidence"].items()
    ])
    rim_audit = pd.concat([rim_audit, source_audit, evidence], ignore_index=True)
    extended_fields = [*fields, "rim"]
    extended_groups = {**groups, "V": [*groups["V"], "rim"]}
    combinations = [(left, right, [left, right]) for left, right in combinations_with_replacement(extended_fields, 2)
                    if right == "rim"]
    rim_monthly = step41.monthly_correlations(extended, extended_fields, minimum, combinations)
    rim_corr = step41.summarize_correlations(rim_monthly, config["high_correlation"]["spearman_threshold"])
    rim_predictions = step41.prediction_monthly(
        extended, extended_fields, extended_groups, [("low_pbr", "rim"), ("m1", "rim"), ("roe", "rim")],
        minimum, value_extensions=("rim",), targets=("rim",),
    )
    rim_summary = step41.evaluate_predictability(rim_predictions, prior, config)
    rim_predictability = pd.concat([
        rim_summary[name].loc[rim_summary[name].feature.eq("rim") | rim_summary[name]["sample"].str.startswith("pair:")]
        .assign(analysis=name)
        for name in [*prediction_tables, "common_sample_rank_ic", "regime_feature_predictability"]
    ], ignore_index=True)
    _, _, distribution = step41.coverage_and_distribution(extended, ["rim"], {"V": ["rim"]})
    availability = extended[extended_fields].notna()
    masks = {**{f"{group}_any": availability[names].any(axis=1) for group, names in groups.items()},
             **{f"{group}_all": availability[names].all(axis=1) for group, names in groups.items()}}
    yes = pd.Series(True, index=extended.index)
    recommended = settings["recommended_features"]
    alternatives = settings["comparison_features"]
    baseline_fields = rim_config["features_10"]
    baseline_groups = {group: [name for name in names if name in baseline_fields]
                       for group, names in extended_groups.items()}
    masks.update(sample_flags(extended, core, baseline_fields, baseline_groups).to_dict("series"))
    masks.update(signal_universe=yes,
                 all_groups_any_16=pd.DataFrame({group: masks[f"{group}_any"] for group in groups}).all(axis=1),
                 all_groups_any_17=pd.DataFrame({group: availability[names].any(axis=1)
                                                for group, names in extended_groups.items()}).all(axis=1),
                 all_16=availability[fields].all(axis=1), all_17=availability.all(axis=1),
                 recommended=availability[recommended].all(axis=1),
                 comparison_without_fcf=availability[alternatives].all(axis=1))
    cohort = pd.DataFrame(signal_coverage(extended, masks))
    old_cohort = root / settings["published_step42_coverage"]
    hashes[old_cohort.relative_to(root).as_posix()] = step41.sha256(old_cohort)
    previous_cohort = read_csv(old_cohort)[["split", "delisted_history", "sample", "eligible_rows",
                                           "signal_rows", "actual_rows"]]
    cohort = cohort.merge(previous_cohort.assign(market="ALL").rename(columns={
        "eligible_rows": "old_step42_eligible_rows", "signal_rows": "old_step42_signal_rows",
        "actual_rows": "old_step42_actual_rows",
    }), on=["split", "market", "delisted_history", "sample"], how="left", validate="one_to_one")
    cohort["change_in_sample_actual_rows"] = cohort.available_actual_rows - cohort.old_step42_actual_rows
    feature_coverage = pd.DataFrame(signal_coverage(
        extended, {name: availability[name] for name in extended_fields}, annual=True
    ))
    feature_coverage = pd.concat([
        pd.DataFrame(signal_coverage(extended, {name: availability[name] for name in extended_fields})).assign(year=0),
        feature_coverage,
    ], ignore_index=True)
    selection = tables["feature_selection_summary"].copy()
    rim_choice = pd.DataFrame([dict(feature="rim", name="무성장 RIM", group="V", **settings["rim_decision"])])
    selection = pd.concat([selection, rim_choice], ignore_index=True)
    selection["previous_core"] = selection.feature.isin(core)
    selection["recommended"] = selection.feature.isin(recommended)
    selection["comparison_without_fcf"] = selection.feature.isin(alternatives)
    for split in HISTORY:
        rim_mask = selection.feature.eq("rim")
        eligible = extended.loc[extended.split.eq(split)]
        selection.loc[rim_mask, f"{split}_coverage"] = eligible.rim.notna().mean()
        for scope, market, key in (("single", step41.POOLED, "pooled_rank_ic"),
                                   ("low_pbr", step41.MARKET_EQUAL, "low_pbr_rank_ic")):
            hit = rim_predictability.query("feature == 'rim' and scope == @scope and market == @market and split == @split")
            selection.loc[rim_mask, f"{split}_{key}"] = hit.loc[hit.analysis.ne("regime_feature_predictability"),
                                                                "mean_rank_ic"].item()
    return {
        "before_after_feature_coverage": comparison_coverage,
        "before_after_correlation": comparison_corr,
        "before_after_rank_ic": pd.concat(comparisons, ignore_index=True),
        "matched_sample_comparison": matched,
        "delisted_feature_coverage": feature_coverage,
        "delisted_sample_coverage": cohort,
        "financial_pit_audit": financial_audit(panel_path, extended, config),
        "rim_extended_correlation": rim_corr,
        "rim_predictability": rim_predictability,
        "rim_input_audit": rim_audit,
        "rim_distribution": distribution,
        "revised_feature_selection_summary": selection,
    }, hashes, {"historical_comparison": {**old_audit, **match_audit, "old_non_spac_trading_rows": len(old_non_spac)},
                "verified_rim_rows": int(extended.rim.notna().sum())}
