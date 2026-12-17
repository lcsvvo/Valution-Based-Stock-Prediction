"""Build and audit the STEP 19 quarterly earnings synchrony maps."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from .comparability_synchrony import VERSION_COLUMNS
from .earnings_synchrony_map import METRICS, PANEL_COLUMNS, price_universe
from .earnings_synchrony_reliability import PairUniverse, Specification, edge_frame, snapshot_growth

STAGE = "19_earnings_synchrony_reliability"
PRIMARY_METRIC = METRICS["operating_income_q"]
HISTORY = "issuer_quarter_versions.parquet"
PRICE = "price_financial.parquet"
MODEL_ORDER = ("A", "B", "C", "D")
ID_BASE = 100_000_000
HIST_BINS = np.linspace(-1, 1, 41)


def file_metadata(path):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    parquet = pq.ParquetFile(path)
    return {"sha256": sha, "bytes": path.stat().st_size, "rows": parquet.metadata.num_rows,
            "schema": {field.name: str(field.type) for field in parquet.schema_arrow}}


def load_inputs(old, latest, history, delta, shared_history, years):
    files = {"historical_versions": history, "historical_shared_accounts": shared_history,
             "issuer_delta": delta, "baseline_versions": old / HISTORY}
    for data, folder in (("baseline", old), ("latest", latest)):
        files.update({f"{data}_price_{year}": folder / PRICE / f"{year}.parquet" for year in years})
    manifest = {key: file_metadata(path) for key, path in files.items()}
    manifest["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                           "pandas": pd.__version__, "pyarrow": pyarrow.__version__}

    base, combined = (pd.read_parquet(path) for path in (old / HISTORY, history))
    matched = combined.loc[combined.rcept_no.isin(base.rcept_no)].reset_index(drop=True)
    pd.testing.assert_frame_equal(base, matched)
    extra = combined.loc[~combined.rcept_no.isin(base.rcept_no)]
    if combined.rcept_no.duplicated().any() or pd.to_datetime(extra.ordering_end).ge("2014-01-01").any():
        raise ValueError("Historical splice overlaps post-2013 history or repeats a receipt")
    shared = pd.read_parquet(shared_history, columns=["rcept_no", "quarter_end", "fs_div", "metric", "amount"])
    if shared.duplicated(["rcept_no", "fs_div", "metric"]).any() or not shared.rcept_no.isin(extra.rcept_no).all():
        raise ValueError("The shared accounts do not match the historical receipt ledger")
    for field, metric in {"revenue_q": "revenue", "operating_income_q": "operating_income"}.items():
        selected = extra.loc[extra[field].notna(), ["rcept_no", "scope", "period_end", field]]
        source = shared.loc[shared.metric.eq(metric)].rename(columns={"fs_div": "scope"})
        check = selected.merge(source, on=["rcept_no", "scope"], how="left", validate="one_to_one")
        if not (pd.to_datetime(check.period_end).eq(pd.to_datetime(check.quarter_end))
                & check[field].eq(check.amount.map(float, na_action="ignore"))).all():
            raise ValueError(f"Historical ledger values disagree with the shared account file: {field}")
    manifest["historical_distinct_additional_receipts"] = len(extra)
    updates = pd.read_parquet(delta)
    for col in ("dt", "issuer_available_on"):
        updates[col] = pd.to_datetime(updates[col])
    if (updates.duplicated(["code", "dt"]).any()
            or not updates.issuer_available_on.le(updates.dt).all()
            or not updates.corp_code.astype("string").str.fullmatch(r"[0-9]{8}", na=False).all()):
        raise ValueError("Invalid or non-PIT issuer delta")

    def dates(frame):
        for col in ("ordering_end", "period_end", "receipt_date", "available_on", "max_input_available_date"):
            frame[col] = pd.to_datetime(frame[col])
        return frame.loc[frame.available_on.lt("2024-01-01"), [*VERSION_COLUMNS, "rcept_no"]].copy()

    return dates(base), dates(combined), updates, manifest


def overlay_issuer_delta(rows, updates):
    """Use PR #64 only for still-unlinked rows carrying a verified, dated replacement."""
    columns = ["code", "dt"]
    linked = rows[columns].merge(updates, on=columns, how="left", validate="one_to_one")
    linked.index = rows.index
    matched = linked.corp_code.notna()
    if (matched & rows.corp_code.notna()).any():
        raise ValueError("PR #64 delta overlaps an already linked security-day")
    if not linked.loc[matched, "issuer_available_on"].le(linked.loc[matched, "dt"]).all():
        raise ValueError("Future issuer evidence")
    frame = rows.copy(deep=False)
    for field in ("corp_code", "issuer_available_on", "issuer_source", "issuer_receipt"):
        if field in rows and field in linked:
            frame[field] = rows[field].where(~matched, linked[field])
    frame["issuer_link_confirmed_asof"] = rows.issuer_link_confirmed_asof.where(~matched, True)
    return frame, int(matched.sum())


def snapshot_inputs(directory, years, updates):
    for year in years:
        path = directory / PRICE / f"{year}.parquet"
        dates = pd.read_parquet(path, columns=["dt"]).dt.dropna().drop_duplicates().sort_values()
        native = pd.DataFrame({"native": dates, "day": pd.to_datetime(dates)})
        if not native.day.dt.year.eq(year).all():
            raise ValueError(f"Price partition includes rows outside {year}")
        anchors = native.groupby(native.day.dt.to_period("Q-DEC"), sort=True).tail(1)
        if len(anchors) != 4:
            raise ValueError(f"Four quarterly trading anchors required for {year}")
        rows = pd.read_parquet(path, columns=["dt", "listing_date", "isin", *PANEL_COLUMNS],
                               filters=[("dt", "in", anchors.native.tolist())])
        rows["dt"] = pd.to_datetime(rows.dt)
        rows["issuer_available_on"] = pd.to_datetime(rows.issuer_available_on)
        for as_of in anchors.day:
            frame = rows.loc[rows.dt.eq(as_of)]
            frame, count = overlay_issuer_delta(frame, updates.loc[updates.dt.eq(as_of)])
            metadata, unlinked = price_universe(frame, as_of)
            linked_listings = frame.loc[frame.corp_code.isin(metadata.index) & frame.price_signal_eligible.eq(True)
                                        & frame.issuer_link_confirmed_asof.eq(True)
                                        & frame.issuer_available_on.le(as_of)].copy()
            age = (as_of - pd.to_datetime(linked_listings.listing_date)).dt.days
            linked_listings["listing_age"] = pd.cut(age, [0, 366, 1096, 3653, np.inf], right=False,
                                                     labels=["under_1y", "1_to_3y", "3_to_10y", "10y_or_more"])
            security = linked_listings.groupby("corp_code").code
            metadata["security_code"] = security.first().where(security.nunique().eq(1)).astype("string")
            by_issuer = linked_listings.groupby("corp_code").listing_age
            metadata["listing_age"] = by_issuer.first().where(by_issuer.nunique().eq(1)).astype("string").fillna("unknown")
            yield as_of, metadata, int(unlinked.sum()), count


def active_nodes(left, right, valid, count):
    return np.bincount(np.concatenate([left[valid], right[valid]]), minlength=count) > 0


def top_keys(left, right, weight, selected, keys, top_k):
    ids = np.flatnonzero(selected & (weight > 0))
    ids = ids[np.lexsort((right[ids], left[ids], -weight[ids]))]
    incidence = pd.DataFrame({"issuer": np.column_stack([left[ids], right[ids]]).ravel(),
                              "edge": np.repeat(ids, 2)})
    incidence["rank"] = incidence.groupby("issuer", sort=False).cumcount()
    return {k: np.unique(keys[incidence.loc[incidence["rank"].lt(k), "edge"].to_numpy()]) for k in top_k}


def overlap_sizes(first, second):
    common = len(np.intersect1d(first, second, assume_unique=True))
    union = len(first) + len(second) - common
    return common, common / union if union else np.nan


def stability_rows(pairs, keys, models, previous, config, context):
    a_valid, a_weights = models["A"]
    left, right = pairs.left, pairs.right
    rules = config["stability"]
    top_k = rules["top_k"]
    for label, (valid, weight) in models.items():
        shared = a_valid & valid
        old, new = a_weights[shared], weight[shared]
        delta = new - old
        practical = np.minimum(np.abs(old), np.abs(new)) >= rules["practical_direction_threshold"]
        change = np.sign(old) != np.sign(new)
        ranks = pd.DataFrame({"old": old.round(12), "new": new.round(12)}).rank()
        row = {**context, "model": label, "common_pairs": len(old), "mean_difference": delta.mean() if len(delta) else np.nan,
               "mean_abs_difference": np.abs(delta).mean() if len(delta) else np.nan,
               "median_abs_difference": np.median(np.abs(delta)) if len(delta) else np.nan,
               "sign_change_rate": change.mean() if len(delta) else np.nan,
               "practical_pairs": int(practical.sum()),
               "practical_sign_change_rate": change[practical].mean() if practical.any() else np.nan,
               "spearman": ranks.old.corr(ranks.new) if len(ranks) > 1 else np.nan,
               "all_edge_jaccard": shared.sum() / (a_valid | valid).sum() if (a_valid | valid).any() else np.nan}
        top_a = top_keys(left, right, a_weights, shared, keys, top_k)
        top_other = top_keys(left, right, weight, shared, keys, top_k)
        for k in top_k:
            common, jaccard = overlap_sizes(top_a[k], top_other[k])
            row[f"top{k}_common_jaccard"] = jaccard
            row[f"top{k}_a_retention"] = common / len(top_a[k]) if len(top_a[k]) else np.nan
        history_key = context["scope"], context["metric"], label
        selected = keys[valid]
        top_all = top_keys(left, right, weight, valid, keys, top_k)
        if history_key in previous:
            earlier, earlier_keys, earlier_top = previous[history_key]
            row["prior_as_of"] = earlier
            common, row["adjacent_edge_jaccard"] = overlap_sizes(earlier_keys, selected)
            row["adjacent_edge_retention"] = common / len(earlier_keys) if len(earlier_keys) else np.nan
            for k in top_k:
                _, row[f"top{k}_adjacent_jaccard"] = overlap_sizes(earlier_top[k], top_all[k])
        previous[history_key] = (context["as_of"], selected, top_all)
        yield row


def distribution_rows(n, raw, weight, valid, spec, limit, context):
    for count in np.unique(n[valid]):
        mask = valid & (n == count)
        xs, ys = raw[mask], weight[mask]
        raw_hist = np.histogram(xs, HIST_BINS)[0]
        shrunk_hist = np.histogram(ys, HIST_BINS)[0]
        for i, (left, right) in enumerate(zip(HIST_BINS[:-1], HIST_BINS[1:])):
            yield {**context, "check": "distribution", "n_obs": count, "bin_start": left, "bin_end": right,
                   "raw_edges": raw_hist[i], "weighted_edges": shrunk_hist[i]}
        yield {**context, "check": "shrinkage", "n_obs": count, "raw_edges": len(xs),
               "mean_abs_adjustment": np.mean(np.abs(ys - xs)), "raw_extreme": int((np.abs(xs) >= limit).sum()),
               "weighted_extreme": int((np.abs(ys) >= limit).sum()), "lambda": spec.shrinkage}


def sample_rows(metadata, linked, eligible, active, base_active, growth, context):
    count = np.isfinite(growth).sum(axis=1)
    absence = np.select([count == 0, count < growth.shape[1]], ["no_valid_yoy", "partial_yoy"], default="full_yoy")
    frame = metadata.assign(active=active.astype(int), eligible=eligible.astype(int),
                            linked=linked, added=(active & ~base_active).astype(int), history=absence)
    for dimension in ("market", "industry", "size", "listing_age", "history"):
        for stratum, subset in frame.groupby(dimension, observed=True, dropna=False):
            yield {**context, "dimension": dimension, "stratum": stratum, "linked_issuers": len(subset),
                   "eligible_issuers": int(subset.eligible.sum()), "connected_issuers": int(subset.active.sum()),
                   "new_issuers": int(subset.added.sum())}


def validate_baseline(directory, context, pairs, model, ids, reference):
    scope, metric, as_of = (context[key] for key in ("scope", "metric", "as_of"))
    part = directory / "map" / f"snapshot={as_of:%Y-%m-%d}" / "edges.parquet"
    expected = pd.read_parquet(part, columns=["src_id", "dst_id", "weight"],
                               filters=[("scope", "==", scope), ("metric", "==", metric),
                                        ("edge_status", "==", "computed")])
    actual, weights = model
    if (not np.array_equal(ids[pairs.left[actual]], expected.src_id.to_numpy())
            or not np.array_equal(ids[pairs.right[actual]], expected.dst_id.to_numpy())):
        raise ValueError(f"Model A pair keys differ from STEP 13 at {context}")
    diff = np.abs(weights[actual] - expected.weight.to_numpy())
    if (diff > 1e-12).any():
        raise ValueError(f"Model A weight differs from STEP 13 at {context}")
    reference.append({**context, "check": "strict_vs_step13", "pairs": len(diff),
                      "max_abs_difference": diff.max(initial=0), "violations": 0})


def specifications(config):
    specs = {name: Specification(**val) for name, val in config["models"].items()}
    for window in config["sensitivity"]["complete_windows"]:
        specs[f"strict_{window}"] = Specification(window, window - 4, True)
    for threshold in config["sensitivity"]["pairwise_min_obs"]:
        if threshold != specs["C"].min_obs:
            specs[f"pairwise_{threshold}"] = Specification(20, threshold, False)
    for strength in config["sensitivity"]["shrinkage"]:
        if strength != specs["D"].shrinkage:
            specs[f"shrink_{strength}"] = Specification(20, specs["C"].min_obs, False, strength)
    return specs


def run_maps(root, config, old, latest, historical_versions, baseline_replay, *, work=None):
    work = work or root / "private" / STAGE
    table_dir = root / "outputs" / STAGE / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    years = range(config["development_years"][0], config["development_years"][1] + 1)
    delta = root / "data/processed/18_issuer_exception_recovery/issuer_updates.parquet"
    accounts = root / "data/processed/10_filing_financials_history/dart_quarterly_accounts_2009_2013.parquet"
    base, combined, updates, manifest = load_inputs(old, latest, historical_versions, delta, accounts, years)
    specs = specifications(config)
    tables = {name: [] for name in ("quarterly_coverage", "stability", "weight_diagnostics",
                                     "sample_composition", "reproduction_checks")}
    for dataset, versions, directory, applied in (("baseline", base, old, updates.iloc[:0]),
                                                  ("latest", combined, latest, updates)):
        previous = {}
        for as_of, metadata, unlinked, recovered in snapshot_inputs(directory, years, applied):
            path = work / "maps" / dataset / f"{as_of:%Y-%m-%d}"
            path.mkdir(parents=True, exist_ok=True)
            codes, ids = metadata.index.to_numpy(dtype=np.int64), metadata.issuer_id.to_numpy()
            for scope, metric, quarters, growth in snapshot_growth(versions, metadata.index, as_of,
                                                                    as_of.to_period("Q-DEC") - 1):
                context = {"dataset": dataset, "as_of": as_of, "scope": scope, "metric": metric}
                pairs = PairUniverse.compute(growth, specs)
                keys = codes[pairs.left] * ID_BASE + codes[pairs.right]
                complete = {}
                base_valid = pairs.model(specs["A"])[1]
                base_active = active_nodes(pairs.left, pairs.right, base_valid, len(ids))
                for name, spec in specs.items():
                    eligible_pair, valid, n, _, raw, weight = pairs.model(spec)
                    width = spec.window_quarters - 4
                    node_count = np.isfinite(growth[:, -width:]).sum(axis=1)
                    eligible_node = node_count >= spec.min_obs
                    active = active_nodes(pairs.left, pairs.right, valid, len(ids))
                    label = {**context, "model": name}
                    tables["quarterly_coverage"].append({
                        **label, "linked_issuers": len(ids), "unlinked_eligible_securities": unlinked,
                        "issuer_delta_applied": recovered, "eligible_issuers": int(eligible_node.sum()),
                        "connected_issuers": int(active.sum()), "new_issuers": int((active & ~base_active).sum()),
                        "isolated_eligible_issuers": int((eligible_node & ~active).sum()),
                        "computed_edges": int(valid.sum()), "new_edges": int((valid & ~base_valid).sum()),
                        "lost_edges": int((base_valid & ~valid).sum()), "constant_pairs": int((eligible_pair & ~valid).sum()),
                        "below_minimum_pairs": int(eligible_node.sum() * (eligible_node.sum() - 1) // 2 - eligible_pair.sum()),
                        "positive_edges": int((valid & (weight > 0)).sum()), "negative_edges": int((valid & (weight < 0)).sum()),
                    })
                    if name in MODEL_ORDER:
                        complete[name] = valid, weight
                        edges = edge_frame(pairs, spec, ids, name, scope, metric, as_of, quarters)
                        edges.to_parquet(path / f"{scope}_{metric}_{name}.parquet", index=False)
                        tables["sample_composition"].extend(sample_rows(metadata, 1, eligible_node, active,
                                                                          base_active, growth, label))
                    tables["weight_diagnostics"].extend(distribution_rows(
                        n, raw, weight, valid, spec, config["stability"]["extreme_threshold"], label))
                tables["stability"].extend(stability_rows(pairs, keys, complete, previous, config, context))
                if dataset == "baseline":
                    validate_baseline(baseline_replay, context, pairs, complete["A"], ids,
                                      tables["reproduction_checks"])
                valid_16 = pairs.correlations[16][0] == 16
                c_valid, c_raw = complete["C"]
                if not np.array_equal(base_valid, valid_16 & c_valid):
                    raise ValueError("C with 16 common observations does not reproduce A")
                sign_changes = int((np.sign(c_raw[c_valid]) != np.sign(complete["D"][1][c_valid])).sum())
                if sign_changes:
                    raise ValueError("Positive reliability multiplier changed signs")
                tables["reproduction_checks"].append({**context, "check": "A_vs_C16_and_C_vs_D_sign",
                                                        "pairs": int(base_valid.sum()), "violations": 0})
            print(f"{dataset} {as_of:%Y-%m-%d} complete", flush=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(table_dir / f"{name}.csv", index=False)
    coverage = pd.DataFrame(tables["quarterly_coverage"])
    cols = ["linked_issuers", "eligible_issuers", "connected_issuers", "computed_edges", "new_issuers",
            "new_edges", "lost_edges", "isolated_eligible_issuers", "constant_pairs"]
    frame = coverage.assign(year=coverage.as_of.dt.year)
    annual = frame.groupby(["dataset", "year", "scope", "metric", "model"])[cols].sum().reset_index()
    total = frame.groupby(["dataset", "scope", "metric", "model"])[cols].sum().reset_index().assign(year="all")
    earliest = frame.loc[frame.computed_edges.gt(0)].groupby(["dataset", "scope", "metric", "model"]).as_of.min()
    summary = pd.concat([annual, total]).join(earliest.rename("first_computed_as_of"),
                                                on=["dataset", "scope", "metric", "model"])
    summary.to_csv(table_dir / "model_comparison.csv", index=False)
    manifest["design"] = config
    manifest["latest_post_2013_receipt_source"] = "baseline full ledger; latest handoff has no replacement receipt ledger"
    manifest["price_lineage"] = {"baseline": "4bb09f9e2f6507cfbaffd8284c94a2a213490265",
                                   "latest": "run_20261209_021008_344603 plus PR #64 issuer delta"}
    (root / "outputs" / STAGE / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                                 encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-pit", type=Path, required=True)
    parser.add_argument("--latest-pit", type=Path, required=True)
    parser.add_argument("--historical-versions", type=Path, required=True)
    parser.add_argument("--baseline-replay", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    config = json.loads((root / "config" / f"{STAGE}.json").read_text(encoding="utf-8"))
    run_maps(root, config, args.old_pit, args.latest_pit, args.historical_versions, args.baseline_replay)


if __name__ == "__main__":
    main()
