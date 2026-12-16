"""Read back each earnings map and reconcile it with the dated STEP 18 inputs."""

import numpy as np
import pandas as pd

from .comparability_map_inputs import validate_map_edges


def audit_saved_snapshot(partition, versions, as_of, metrics, width):
    nodes, vectors, edges = (
        pd.read_parquet(partition / f"{name}.parquet") for name in ("nodes", "vectors", "edges")
    )
    key = ["scope", "metric", "issuer_id"]
    next_day = as_of + pd.Timedelta(days=1)
    validate_map_edges(edges, decision_day=next_day)
    for frame in (nodes, vectors, edges):
        if not (frame.as_of.eq(as_of) & frame.available_on.eq(next_day)).all():
            raise ValueError(f"Incorrect snapshot dates at {as_of:%Y-%m-%d}")

    if nodes.duplicated(key).any() or vectors.duplicated([*key, "quarter"]).any():
        raise ValueError(f"Duplicate node or vector quarter at {as_of:%Y-%m-%d}")
    indexed = nodes.set_index(key)
    complete = indexed.node_status.isin(["eligible", "constant_series"])
    counts = vectors.groupby(key).size()
    if (len(counts.index.difference(indexed.index))
            or not counts.reindex(indexed.index, fill_value=0).eq(indexed.n_obs).all()
            or not indexed.n_obs.eq(np.where(complete, width, 0)).all()):
        raise ValueError(f"Vector coverage disagrees with node status at {as_of:%Y-%m-%d}")

    quarters = pd.PeriodIndex(vectors.quarter, freq="Q-DEC")
    last = as_of.to_period("Q-DEC") - 1
    if not ((quarters >= last - width + 1) & (quarters <= last)).all():
        raise ValueError(f"Vector quarters outside the common calendar at {as_of:%Y-%m-%d}")

    candidates = versions.loc[versions.available_on.le(as_of)].copy()
    latest_day = candidates.groupby(["corp_code", "ordering_end"]).available_on.transform("max")
    latest = candidates.loc[candidates.available_on.eq(latest_day)]
    latest = latest.loc[~latest.duplicated(["corp_code", "ordering_end"], keep=False)]
    latest = latest.set_index(["corp_code", "ordering_end"])
    corp_codes = vectors.issuer_id.str.removeprefix("DART:")
    endpoint_values, endpoint_dates, amendments = [], [], 0
    for endpoint, calendar in (("current", quarters), ("prior", quarters - 4)):
        receipt_key = pd.MultiIndex.from_arrays([corp_codes, calendar.to_timestamp(how="end").normalize()])
        evidence = latest.reindex(receipt_key).reset_index(drop=True)
        dates = vectors[f"{endpoint}_evidence_available_on"]
        if not (
            evidence.rcept_no.eq(vectors[f"{endpoint}_receipt"]).fillna(False)
            & evidence.available_on.eq(dates) & dates.le(as_of)
            & evidence.scope.eq(vectors.scope).fillna(False) & evidence.version_verified.eq(True)
        ).all():
            raise ValueError(f"Missing, stale, or future {endpoint} receipt at {as_of:%Y-%m-%d}")
        endpoint_values.append(np.select(
            [vectors.metric.eq(metric).to_numpy(dtype=bool) for metric in metrics.values()],
            [evidence[field].to_numpy(dtype=float, na_value=np.nan) for field in metrics],
            default=np.nan,
        ))
        endpoint_dates.append(dates)
        amendments += int(evidence.receipt_version.eq("amendment").sum())
    current, prior = endpoint_values
    scale = np.abs(current) + np.abs(prior)
    expected = np.divide(2 * (current - prior), scale, out=np.zeros_like(scale), where=scale != 0)
    if (not np.isfinite(expected).all() or not np.allclose(vectors.value, expected, atol=1e-12, rtol=0)
            or not vectors.financial_evidence_available_on.eq(pd.concat(endpoint_dates, axis=1).max(axis=1)).all()
            or not pd.to_datetime(nodes.issuer_evidence_available_on).le(as_of).all()):
        raise ValueError(f"Invalid vector value or evidence date at {as_of:%Y-%m-%d}")

    src, dst = (
        indexed.reindex(pd.MultiIndex.from_frame(edges[["scope", "metric", column]])).reset_index(drop=True)
        for column in ("src_id", "dst_id")
    )
    both_variable = src.node_status.eq("eligible") & dst.node_status.eq("eligible")
    group_sizes = complete.groupby(level=["scope", "metric"]).sum()
    pair_count = (group_sizes * (group_sizes - 1) // 2).sum()
    if (len(edges) != pair_count or not edges.n_obs.eq(width).all()
            or not (src.n_obs.eq(width) & dst.n_obs.eq(width)).all()
            or not edges.edge_status.eq(np.where(both_variable, "computed", "insufficient_input")).all()
            or not edges.weight.dropna().between(-1, 1).all()):
        raise ValueError(f"Incorrect edge coverage, endpoints or null weights at {as_of:%Y-%m-%d}")
    return {
        "as_of": as_of, "node_rows": len(nodes), "vector_rows": len(vectors), "edge_rows": len(edges),
        "receipt_endpoints_checked": 2 * len(vectors), "amended_receipt_endpoints": amendments,
        "duplicate_edge_rows": 0, "future_or_stale_receipt_endpoints": 0, "unexpected_missing_values": 0,
    }


def compare_step11(path, coverage, metrics, width):
    baseline = pd.read_csv(path)
    formula = {
        "symmetric_op": metrics["operating_income_q"],
        "symmetric_sales": metrics["revenue_q"],
    }
    latest = coverage.loc[coverage.as_of.eq(coverage.as_of.max())]
    baseline = baseline.loc[
        baseline.anchor_year.eq(latest.as_of.dt.year.iloc[0]) & baseline.quarters.eq(width)
        & baseline.stratum.eq("all") & baseline.check.eq("complete_issuers")
        & baseline.formula.isin(formula), ["scope", "formula", "value"],
    ].assign(metric=lambda rows: rows.formula.map(formula))
    result = latest[["as_of", "scope", "metric", "vector_eligible"]].merge(
        baseline[["scope", "metric", "value"]].rename(columns={"value": "step11_issuers"}),
        on=["scope", "metric"], how="left", validate="one_to_one",
    )
    if result.step11_issuers.isna().any():
        raise ValueError("STEP 11 table is missing a 16-quarter year-end cohort")
    result["step11_issuers"] = result.step11_issuers.astype(int)
    result["delta"] = result.vector_eligible - result.step11_issuers
    return result
