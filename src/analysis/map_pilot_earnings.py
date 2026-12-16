"""Compare earnings graph rules while preserving signed pairwise values."""

import numpy as np
import pandas as pd


def selected_rules(edges, nodes, thresholds, top_ks):
    rules = {"all_signed": edges, "negative": edges.loc[edges.weight.lt(0)]}
    rules.update({f"positive_{cut:.1f}": edges.loc[edges.weight.ge(cut)] for cut in thresholds})
    positive = edges.loc[edges.weight.gt(0)].sort_values(["weight", "src_id", "dst_id"], ascending=[False, True, True])
    incidence = pd.concat([positive["src_id"].rename("node"), positive["dst_id"].rename("node")]).to_frame()
    incidence = incidence.join(positive[["weight", "src_id", "dst_id"]]).sort_values(
        ["weight", "src_id", "dst_id"], ascending=[False, True, True])
    for k in top_ks:
        keep = incidence.groupby("node", sort=False).head(k).index.unique()
        rules[f"positive_top{k}_union"] = edges.loc[keep]
    rows = []
    for label, selected in rules.items():
        degree = pd.concat([selected["src_id"], selected["dst_id"]]).value_counts().reindex(nodes, fill_value=0)
        total = len(selected)
        rows.append({"rule": label, "nodes": len(nodes), "edges": total,
                     "density": total / (len(nodes) * (len(nodes) - 1) / 2) if len(nodes) > 1 else np.nan,
                     "isolates": int(degree.eq(0).sum()), "max_degree": int(degree.max()) if len(degree) else 0,
                     "top5_incidence_share": degree.nlargest(5).sum() / (2 * total) if total else np.nan})
    return pd.DataFrame(rows), rules


def _signed_edges(frame):
    wide = frame.pivot(index="issuer_id", columns="quarter", values="value").sort_index()
    nodes = wide.dropna()
    if nodes.shape[1] != 16:
        raise ValueError("Earnings pilot requires exactly 16 contiguous distinct quarters")
    calendar = pd.PeriodIndex(nodes.columns, freq="Q-DEC")
    if not (np.diff(calendar.asi8) == 1).all():
        raise ValueError("The earnings observation quarters are not contiguous")
    ids = nodes.index.to_numpy()
    i, j = np.triu_indices(len(ids), k=1)
    corr = nodes.T.corr().to_numpy()[i, j]
    pairs = pd.DataFrame({"src_id": ids[i], "dst_id": ids[j], "weight": corr})
    trimmed = nodes.where(~np.isclose(nodes.abs(), 2)).T
    retained = trimmed.corr(min_periods=12).to_numpy()[i, j]
    keep = np.isfinite(corr) & np.isfinite(retained)
    cells = np.isclose(nodes.abs(), 2)
    summary = {"bound_cells": int(cells.sum()), "change_cells": cells.size, "computed_pairs": int(np.isfinite(corr).sum()),
               "usable_after_dropping_bound_cells": int(keep.sum()),
               "rank_after_dropping_bound_cells": pd.Series(corr[keep]).rank().corr(pd.Series(retained[keep]).rank()) if keep.sum() > 1 else np.nan,
               "median_abs_weight_change": np.median(np.abs(corr[keep] - retained[keep])) if keep.any() else np.nan}
    return ids, pairs, summary


def run_earnings_pilot(vectors, metadata, config):
    full = vectors.loc[vectors["issuer_id"].isin(metadata.index)].copy()
    evaluations, stability, exported = [], [], []
    previous = {}
    pilot_size = config["pilot_size"]
    for (anchor, scope, metric), frame in full.groupby(["as_of", "scope", "metric"], sort=True):
        for scale in config["scale_comparison"]:
            sample = frame.loc[frame["issuer_id"].isin(metadata.head(scale).index)]
            if sample.empty:
                continue
            if sample["financial_evidence_available_on"].gt(anchor).any() or sample["available_on"].gt(anchor).any():
                raise ValueError("Future earnings feature in the pilot")
            nodes, pairs, bound = _signed_edges(sample)
            valid = pairs.loc[np.isfinite(pairs["weight"])]
            summary, rules = selected_rules(valid, nodes, config["earnings_thresholds"], config["earnings_top_k_candidates"])
            context = dict(as_of=anchor, scope=scope, metric=metric, scale=scale)
            shares = []
            for selected in rules.values():
                endpoints = pd.concat([selected["src_id"], selected["dst_id"]])
                names = endpoints.map(metadata["industry_raw"]).dropna()
                shares.append(names.value_counts(normalize=True).max() if len(names) else np.nan)
            evaluations.append(summary.assign(**context, top_sector_incidence_share=shares, **bound))
            for label, chosen in rules.items():
                idx = (scale, scope, metric, label)
                if idx in previous:
                    prev_anchor, prev_nodes, prev, previous_values = previous[idx]
                    shared = set(prev_nodes).intersection(nodes)
                    restrict = lambda data: data.loc[data.src_id.isin(shared) & data.dst_id.isin(shared)]
                    restrict_previous = restrict(prev)
                    restrict_chosen = restrict(chosen)
                    left = set(zip(restrict_previous.src_id, restrict_previous.dst_id))
                    right = set(zip(restrict_chosen.src_id, restrict_chosen.dst_id))
                    on = ["src_id", "dst_id"]
                    weights = restrict(previous_values).merge(restrict(valid), on=on, suffixes=("_old", "_new"), validate="one_to_one")
                    stability.append({**context,"rule":label,"previous_anchor":prev_anchor,"common_nodes":len(shared),
                                      "common_weighted_pairs":len(weights),"edge_jaccard":len(left & right) / len(left | right) if left|right else np.nan,
                                      "weight_rank_spearman":weights.weight_old.rank().corr(weights.weight_new.rank()) if len(weights)>1 else np.nan})
                previous[idx] = (anchor, nodes, chosen, valid)
            if scale == pilot_size:
                exported.append(pairs.assign(**context, available_on=anchor, relation="earnings_synchrony", lag=pd.NA,
                                             n_obs=np.where(pairs["weight"].notna(),16,0),
                                             edge_status=np.where(pairs["weight"].notna(),"computed","insufficient_input"),
                                             validation_status="verified"))
    edges = pd.concat(exported, ignore_index=True)
    return pd.concat(evaluations,ignore_index=True), pd.DataFrame(stability), edges
