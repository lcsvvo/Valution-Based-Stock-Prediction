"""Quarterly point-in-time earnings synchrony for the full dated issuer universe."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow

from .comparability_map_inputs import EDGE_FIELDS, validate_map_edges
from .comparability_synchrony import (
    PIT_DIR, SCOPES, VERSION_COLUMNS, _latest_calendar_quarters,
    _quarter_matrix, _symmetric_yoy,
)
from .earnings_synchrony_audit import audit_saved_snapshot, compare_step11
from .map_pilot_earnings import selected_rules

STAGE = "13_earnings_synchrony_map"
FIRST_YEAR, LAST_YEAR = 2014, 2023
WIDTH = 16
METRICS = {
    "operating_income_q": "operating_income_symmetric_yoy",
    "revenue_q": "sales_symmetric_yoy",
}
THRESHOLDS, TOP_K = (0.3, 0.5, 0.7), (5, 10)
PANEL_COLUMNS = [
    "code", "corp_code", "price_signal_eligible", "issuer_link_confirmed_asof",
    "issuer_available_on", "market", "krx_market_cap_krw", "industry_raw",
    "industry_date", "industry_available_date",
]
PAIR = ["src_id", "dst_id"]
EVIDENCE = ["corp_code", "quarter", "rcept_no", "available_on", "receipt_version"]


def price_universe(rows, as_of):
    """Use the STEP 11 universe and carry only metadata available on the anchor."""
    candidates = rows.loc[rows.price_signal_eligible.eq(True)].copy()
    linked = (
        candidates.issuer_link_confirmed_asof.eq(True)
        & pd.to_datetime(candidates.issuer_available_on).le(as_of)
        & candidates.corp_code.astype("string").str.fullmatch(r"[0-9]{8}", na=False)
    ).fillna(False)
    sample = candidates.loc[linked].copy()
    industry_available = pd.to_datetime(sample.industry_available_date)
    sample["industry"] = sample.industry_raw.where(
        pd.to_datetime(sample.industry_date).lt(industry_available) & industry_available.le(as_of)
    )
    firms = sample.groupby("corp_code", sort=True)
    metadata = firms[["market", "industry"]].first().where(firms[["market", "industry"]].nunique().eq(1))
    cap = firms.krx_market_cap_krw.first().where(firms.size().eq(1))
    cap = cap.where(cap.gt(0))
    metadata["size"] = pd.Series("unknown", index=metadata.index)
    metadata.loc[cap.notna(), "size"] = np.where(
        cap.dropna().lt(cap.median()), "below_snapshot_median", "at_or_above_snapshot_median"
    )
    metadata["issuer_evidence_available_on"] = firms.issuer_available_on.min()
    metadata["issuer_id"] = "DART:" + metadata.index.astype(str)
    metadata = metadata.fillna({"market": "unknown", "industry": "unknown"})
    exclusions = candidates.loc[~linked].groupby("market", dropna=False).code.nunique()
    return metadata.sort_values("issuer_id"), exclusions


def prepare_snapshot(versions, metadata, as_of, end_quarter):
    quarters = pd.period_range(end=end_quarter, periods=WIDTH + 4, freq="Q-DEC")
    issuers = metadata.index
    history = _latest_calendar_quarters(versions, issuers, as_of, quarters)
    matrices = {
        col: _quarter_matrix(history, col, issuers, quarters)
        for col in ["scope", "rcept_no", "available_on", *METRICS]
    }
    labels = matrices["scope"]
    scopes = np.select(
        [labels.eq(name).fillna(False).to_numpy(bool) for name in SCOPES],
        list(SCOPES.values()), default=0,
    )
    receipts = matrices["rcept_no"].to_numpy()
    dates = matrices["available_on"].to_numpy(dtype="datetime64[ns]")
    mixed = (scopes > 0).all(axis=1) & (scopes != scopes[:, [-1]]).any(axis=1)
    published = as_of + pd.Timedelta(days=1)
    for field, metric in METRICS.items():
        changes = _symmetric_yoy(matrices[field].to_numpy(dtype=float, na_value=np.nan), scopes)
        complete = np.isfinite(changes).all(axis=1)
        constant = complete & (changes == changes[:, :1]).all(axis=1)
        for scope, code in SCOPES.items():
            same_scope = (scopes == code).all(axis=1)
            eligible = same_scope & complete
            status = np.select(
                [eligible & constant, eligible, same_scope, mixed, (scopes > 0).all(axis=1)],
                ["constant_series", "eligible", "missing_metric", "mixed_scope", "other_scope"],
                default="missing_verified_quarters",
            )
            nodes = metadata.assign(
                as_of=as_of, available_on=published, last_earnings_quarter=str(end_quarter),
                scope=scope, metric=metric, node_status=status,
                n_obs=np.where(eligible, WIDTH, 0),
            ).reset_index(drop=True)
            count = int(eligible.sum())
            vectors = pd.DataFrame({
                "issuer_id": np.repeat(metadata.issuer_id.to_numpy()[eligible], WIDTH),
                "as_of": as_of, "available_on": published, "scope": scope, "metric": metric,
                "quarter": np.tile(quarters[4:].astype(str), count),
                "value": changes[eligible].ravel(),
                "current_receipt": receipts[eligible, 4:].ravel(),
                "prior_receipt": receipts[eligible, :-4].ravel(),
                "current_evidence_available_on": dates[eligible, 4:].ravel(),
                "prior_evidence_available_on": dates[eligible, :-4].ravel(),
            })
            vectors["financial_evidence_available_on"] = vectors[
                ["current_evidence_available_on", "prior_evidence_available_on"]
            ].max(axis=1)
            if vectors[["current_receipt", "prior_receipt", "financial_evidence_available_on"]].isna().any().any():
                raise ValueError("Eligible vector without dated receipt evidence")
            if (vectors.financial_evidence_available_on.gt(as_of).any()
                    or pd.to_datetime(nodes.issuer_evidence_available_on).gt(as_of).any()):
                raise ValueError("Future financial or issuer evidence")
            yield scope, metric, nodes, vectors, history[EVIDENCE], eligible, changes[eligible]


def build_edges(nodes, eligible, changes, context):
    ids = nodes.issuer_id.to_numpy()[eligible]
    if not pd.Index(ids).is_monotonic_increasing or not pd.Index(ids).is_unique:
        raise ValueError("Issuer IDs must be unique and sorted")
    centered = changes - changes.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    norm[(changes == changes[:, :1]).all(axis=1)] = 0
    normalized = np.divide(
        centered, norm[:, None], out=np.full_like(centered, np.nan), where=norm[:, None] > 0,
    )
    i, j = np.triu_indices(len(ids), k=1)
    weights = np.clip((normalized @ normalized.T)[i, j], -1, 1)
    edges = pd.DataFrame({
        "src_id": ids[i], "dst_id": ids[j], "weight": weights, **context,
        "available_on": context["as_of"] + pd.Timedelta(days=1),
        "relation": "earnings_synchrony", "lag": pd.Series(pd.NA, index=range(len(i)), dtype="Int64"),
        "n_obs": WIDTH, "validation_status": "verified",
        "edge_status": np.where(np.isfinite(weights), "computed", "insufficient_input"),
    })
    edges = edges[list(EDGE_FIELDS)]
    validate_map_edges(edges, decision_day=context["as_of"] + pd.Timedelta(days=1))
    expected = (norm > 0).sum()
    if edges.weight.notna().sum() != expected * (expected - 1) // 2:
        raise ValueError("Expected every unordered nonconstant pair to have a Pearson weight")
    return edges


def _rule_keys(frame):
    return pd.MultiIndex.from_frame(frame[PAIR])


def compare_snapshots(old, new):
    old_date, old_nodes, old_weights, old_rules = old
    new_date, new_nodes, new_weights, new_rules = new
    shared = old_nodes.intersection(new_nodes)
    common = old_weights[PAIR + ["weight"]].merge(
        new_weights[PAIR + ["weight"]], on=PAIR, suffixes=("_old", "_new"), validate="one_to_one",
    )
    ranks = common[["weight_old", "weight_new"]].rank()
    rho = ranks.weight_old.corr(ranks.weight_new) if len(common) > 1 else np.nan
    output = []
    for label, current in new_rules.items():
        old_keys, new_keys = [
            _rule_keys(frame.loc[frame.src_id.isin(shared) & frame.dst_id.isin(shared)])
            for frame in (old_rules[label], current)
        ]
        union = len(old_keys.union(new_keys))
        output.append({
            "previous_as_of": old_date, "as_of": new_date, "rule": label,
            "previous_nodes": len(old_nodes), "current_nodes": len(new_nodes), "common_nodes": len(shared),
            "node_retention": len(shared) / len(old_nodes) if len(old_nodes) else np.nan,
            "common_weighted_pairs": len(common), "weight_rank_spearman": rho,
            "common_node_rule_union": union,
            "edge_jaccard": len(old_keys.intersection(new_keys)) / union if union else np.nan,
        })
    return pd.DataFrame(output)


def audit_receipts(previous, history, as_of, previous_as_of):
    if previous is None:
        return {"as_of": as_of, "verified_firm_quarters": len(history), "first_snapshot": True}
    matched = previous.merge(history, on=["corp_code", "quarter"], suffixes=("_old", ""),
                             validate="one_to_one")
    switched = matched.loc[matched.rcept_no.ne(matched.rcept_no_old)]
    if switched.available_on.le(previous_as_of).any() or switched.available_on.gt(as_of).any():
        raise ValueError("A replaced receipt was available outside its first eligible interval")
    all_selected = history.loc[history.available_on.gt(previous_as_of)]
    return {
        "as_of": as_of, "previous_as_of": previous_as_of, "first_snapshot": False,
        "verified_firm_quarters": len(history), "matched_firm_quarters": len(matched),
        "newly_available_originals": int(all_selected.receipt_version.eq("original").sum()),
        "newly_available_amendments": int(all_selected.receipt_version.eq("amendment").sum()),
        "replaced_receipts": len(switched),
        "replaced_by_amendments": int(switched.receipt_version.eq("amendment").sum()),
    }


def _input_files(pit):
    history = pit / "issuer_quarter_versions.parquet"
    years = [pit / "price_financial.parquet" / f"{year}.parquet" for year in range(FIRST_YEAR, LAST_YEAR + 1)]
    unavailable = [str(path) for path in [history, *years]
                   if not path.is_file() or path.stat().st_size < 4 or _magic(path) != b"PAR1"]
    if unavailable:
        raise FileNotFoundError("Materialized STEP 18 Parquet required: " + ", ".join(unavailable))
    return history, years


def _magic(path):
    with path.open("rb") as stream:
        return stream.read(4)


def _snapshot_inputs(paths):
    for path in paths:
        dates = pd.read_parquet(path, columns=["dt"]).dt.dropna().drop_duplicates()
        dates = pd.DataFrame({"native": dates, "day": pd.to_datetime(dates)}).sort_values("day")
        year = int(path.stem)
        dates = dates.loc[dates.day.dt.year.eq(year)]
        quarterly = dates.groupby(dates.day.dt.to_period("Q-DEC"), sort=True).tail(1)
        if len(quarterly) != 4:
            raise ValueError(f"Expected four quarterly trading anchors in {path}")
        # Read only anchor rows and the columns used by the issuer universe.
        panel = pd.read_parquet(path, columns=["dt", *PANEL_COLUMNS], filters=[
            ("dt", "in", quarterly.native.tolist())
        ])
        for row in quarterly.itertuples(index=False):
            rows = panel.loc[pd.to_datetime(panel.dt).eq(row.day)]
            if rows.empty:
                raise ValueError(f"No security rows at {row.day}")
            yield row.day, row.day.to_period("Q-DEC") - 1, rows


def _write_snapshot(directory, as_of, nodes, vectors, edges):
    partition = directory / "map" / f"snapshot={as_of:%Y-%m-%d}"
    partition.mkdir(parents=True)
    text_columns = {
        "nodes": ["issuer_id", "scope", "metric", "market", "industry", "size", "node_status", "last_earnings_quarter"],
        "vectors": ["issuer_id", "scope", "metric", "quarter", "current_receipt", "prior_receipt"],
        "edges": ["src_id", "dst_id", "scope", "metric", "relation", "edge_status", "validation_status"],
    }
    for filename, frames in [("nodes", nodes), ("vectors", vectors), ("edges", edges)]:
        frame = pd.concat(frames, ignore_index=True)
        frame = frame.astype({column: "string" for column in text_columns[filename]})
        frame.to_parquet(partition / f"{filename}.parquet", index=False)
    return partition


def _sample_table(nodes):
    groups = []
    for field in ("market", "industry", "size"):
        counts = nodes.groupby([field, "node_status"], observed=True).size().rename("issuers").reset_index()
        groups.append(counts.rename(columns={field: "stratum"}).assign(dimension=field))
    return pd.concat(groups, ignore_index=True)


def _draw_map_panel(ax, nodes, edges, title, cmap, *, title_size=12):
    ids = pd.Index(nodes.issuer_id)
    ax.set(xticks=[], yticks=[])
    ax.set_title(title, fontsize=title_size)
    if not len(ids):
        ax.text(.5, .5, "No eligible issuers", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        return
    matrix = np.full((len(ids), len(ids)), np.nan)
    i, j = ids.get_indexer(edges.src_id), ids.get_indexer(edges.dst_id)
    matrix[i, j] = matrix[j, i] = edges.weight.to_numpy()
    ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    if len(ids) == 1:
        ax.text(.5, .5, "No pairs", transform=ax.transAxes, ha="center", va="center", fontsize=8)


def _draw_figures(directory, coverage):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    fig, (issuer_ax, edge_ax) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained")
    for (scope, metric), frame in coverage.groupby(["scope", "metric"]):
        name = "Operating income" if metric == METRICS["operating_income_q"] else "Sales"
        issuer_ax.plot(frame.as_of, frame.vector_eligible, marker=".", label=f"{scope} · {name}")
        edge_ax.plot(frame.as_of, frame.computed_pairs, marker=".")
    issuer_ax.set(title="Earnings synchrony coverage by quarterly snapshot", ylabel="Issuers with 16 YoY values")
    edge_ax.set(ylabel="Pairs with Pearson r", xlabel="Quarterly snapshot date")
    for ax in (issuer_ax, edge_ax):
        ax.grid(axis="y", alpha=.2)
    issuer_ax.legend(frameon=False)
    fig.savefig(figures / "coverage.png", dpi=300)
    plt.close(fig)

    groups = [(scope, metric) for metric in METRICS.values() for scope in SCOPES]
    names = dict(zip(METRICS.values(), ("Operating income", "Sales")))
    cmap = plt.colormaps["RdBu_r"].with_extremes(bad="#e3e7eb")
    colorbar = ScalarMappable(norm=Normalize(-1, 1), cmap=cmap)
    caption = "Both axes ordered by DART ID · gray denotes missing r or the diagonal"
    days = sorted(coverage.as_of.unique())
    years = len(days) // 4
    quarterly = {
        key: plt.subplots(years, 4, figsize=(9, 2 * years + .5), layout="constrained")
        for key in groups
    }
    latest, latest_axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    for position, day in enumerate(days):
        partition = directory / "map" / f"snapshot={day:%Y-%m-%d}"
        nodes = pd.read_parquet(partition / "nodes.parquet", columns=["scope", "metric", "issuer_id", "n_obs"])
        edges = pd.read_parquet(partition / "edges.parquet", columns=["scope", "metric", *PAIR, "weight"])
        for i, (scope, metric) in enumerate(groups):
            cohort = nodes.loc[nodes.scope.eq(scope) & nodes.metric.eq(metric) & nodes.n_obs.eq(WIDTH)]
            pairs = edges.loc[edges.scope.eq(scope) & edges.metric.eq(metric)]
            ax = quarterly[scope, metric][1].flat[position]
            _draw_map_panel(ax, cohort, pairs, f"{day:%Y-%m-%d} · n={len(cohort)}", cmap, title_size=9)
            if position == len(days) - 1:
                _draw_map_panel(latest_axes.flat[i], cohort, pairs, f"{names[metric]} · {scope} · n={len(cohort)}", cmap)
    for (scope, metric), (fig, axes) in quarterly.items():
        fig.suptitle(f"{names[metric]} · {scope} · quarterly snapshots\n{caption}")
        fig.colorbar(colorbar, ax=axes, label="Pearson r", shrink=.8)
        fig.savefig(figures / f"{metric}_{scope.lower()}_quarterly.png", dpi=300)
        plt.close(fig)
    latest.suptitle(f"Signed Pearson weights · {days[-1]:%Y-%m-%d}\n{caption}")
    latest.colorbar(colorbar, ax=latest_axes, label="Pearson r", shrink=.8)
    latest.savefig(figures / "latest_map.png", dpi=300)
    plt.close(latest)


def run_map(root, *, pit=None, destination=None, step11=None):
    """Produce versioned outputs atomically after all snapshots pass validation."""
    pit = Path(pit or root / PIT_DIR)
    destination = Path(destination or root / "private" / STAGE)
    history_path, paths = _input_files(pit)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    versions = pd.read_parquet(history_path, columns=[*VERSION_COLUMNS, "rcept_no", "receipt_version"])
    columns = ["ordering_end", "period_end", "receipt_date", "available_on", "max_input_available_date"]
    for col in columns:
        versions[col] = pd.to_datetime(versions[col])
    versions = versions.loc[versions.available_on.lt("2024-01-01")].copy()
    first_source_quarter = versions.loc[
        versions.version_verified.eq(True) & versions.period_end.dt.is_quarter_end, "period_end"
    ].dt.to_period("Q-DEC").min()
    results = {
        name: [] for name in ("coverage", "sample", "rules", "stability", "filing_updates", "unlinked", "validation")
    }
    previous, previous_history, previous_day = {}, None, None
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        directory = Path(temporary) / "result"
        directory.mkdir()
        for as_of, end_quarter, rows in _snapshot_inputs(paths):
            metadata, unlinked = price_universe(rows, as_of)
            quarters = pd.period_range(end=end_quarter, periods=WIDTH + 4, freq="Q-DEC")
            before_source = int((quarters < first_source_quarter).sum()) if pd.notna(first_source_quarter) else np.nan
            results["unlinked"].append(unlinked.rename("unlinked_eligible_securities").reset_index().assign(as_of=as_of))
            nodes, vectors, edges = [], [], []
            prepared = prepare_snapshot(versions, metadata, as_of, end_quarter)
            for scope, metric, node, vector, history, eligible, changes in prepared:
                context = {"as_of": as_of, "scope": scope, "metric": metric}
                edge = build_edges(node, eligible, changes, context)
                valid = edge.loc[edge.edge_status.eq("computed")]
                ids = pd.Index(node.loc[eligible, "issuer_id"])
                counts, rules = selected_rules(valid, ids, THRESHOLDS, TOP_K)
                key = scope, metric
                snapshot = as_of, ids, valid, rules
                if key in previous:
                    results["stability"].append(compare_snapshots(previous[key], snapshot).assign(scope=scope, metric=metric))
                previous[key] = snapshot
                nodes.append(node)
                vectors.append(vector)
                edges.append(edge)
                results["rules"].append(counts.assign(**context))
                results["sample"].append(_sample_table(node).assign(**context))
                results["coverage"].append({
                    **context, "last_earnings_quarter": str(end_quarter),
                    "first_required_earnings_quarter": str(quarters[0]),
                    "quarters_before_step18_history": before_source,
                    "linked_issuers": len(node), "vector_eligible": int(eligible.sum()),
                    "vector_share": eligible.mean() if len(node) else np.nan,
                    **node.node_status.value_counts().add_prefix("nodes_").to_dict(),
                    "pairs": len(edge), "computed_pairs": len(valid), "constant_pairs": len(edge) - len(valid),
                    "positive_pairs": int(valid.weight.gt(0).sum()), "negative_pairs": int(valid.weight.lt(0).sum()),
                    "zero_pairs": int(valid.weight.eq(0).sum()),
                })
            results["filing_updates"].append(audit_receipts(previous_history, history, as_of, previous_day))
            previous_history, previous_day = history, as_of
            partition = _write_snapshot(directory, as_of, nodes, vectors, edges)
            results["validation"].append(audit_saved_snapshot(partition, versions, as_of, METRICS, WIDTH))
        results = {
            name: pd.concat(rows, ignore_index=True) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
            for name, rows in results.items()
        }
        node_counts = ["nodes_" + status for status in (
            "eligible", "constant_series", "missing_metric", "mixed_scope", "other_scope", "missing_verified_quarters"
        )]
        coverage = results["coverage"]
        for field in node_counts:
            coverage[field] = coverage.get(field, pd.Series(0, index=coverage.index)).fillna(0).astype(int)
        if not coverage[node_counts].sum(axis=1).eq(coverage.linked_issuers).all():
            raise ValueError("Issuer status counts do not account for the full universe")
        if step11 is not None:
            results["step11_comparison"] = compare_step11(step11, coverage, METRICS, WIDTH)
        tables = directory / "tables"
        tables.mkdir()
        for name, table in results.items():
            table.to_csv(tables / f"{name}.csv", index=False)
        _draw_figures(directory, coverage)
        fingerprints = {}
        for path in [history_path, *paths]:
            with path.open("rb") as stream:
                fingerprints[path.relative_to(pit).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "step18_sha256": fingerprints, "window": WIDTH, "thresholds": THRESHOLDS, "top_k": TOP_K,
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow.__version__, "snapshot_count": int(coverage.as_of.nunique()),
            "step18_first_verified_calendar_quarter": str(first_source_quarter) if pd.notna(first_source_quarter) else None,
        }
        if step11 is not None:
            with Path(step11).open("rb") as stream:
                manifest["step11_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        directory.rename(destination)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pit", type=Path, help="Directory containing the materialized STEP 18 outputs")
    parser.add_argument("--output", type=Path, help="Fresh destination directory")
    parser.add_argument("--step11", type=Path, help="Saved STEP 11 earnings_formula_comparison.csv")
    args = parser.parse_args()
    results = run_map(Path.cwd(), pit=args.pit, destination=args.output, step11=args.step11)
    coverage = results["coverage"]
    print(coverage.loc[coverage.as_of.eq(coverage.as_of.max())].to_string(index=False))


if __name__ == "__main__":
    main()
