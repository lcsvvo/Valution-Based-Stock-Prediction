"""STEP 26 peer readiness using scoped, date-aligned candidate pairs."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from src.analysis.earnings_synchrony_reliability import pairwise_pearson
from src.analysis.relative_valuation_peers import _ranking

MODELS = ("M1", "M2", "M3", "M4", "M5")
FEATURES = ["roe_verified_ratio", "revenue_yoy", "debt_to_equity"]
GROUP = ["market", "taxonomy_version", "industry_raw", "scope"]


def standardize(frame):
    raw = frame[FEATURES].to_numpy(float)
    valid = np.isfinite(raw).all(axis=1)
    out = np.full_like(raw, np.nan)
    if valid.any():
        complete = raw[valid]
        scale = complete.std(axis=0)
        out[valid] = np.divide(complete - complete.mean(axis=0), scale,
                               out=np.zeros_like(complete), where=scale > 0)
    return out


def matrices(vectors, minimum):
    size = len(vectors)
    left, right = np.triu_indices(size, 1)
    n, mask, r = pairwise_pearson(vectors, left, right, minimum=minimum)
    counts, masks = np.zeros((size, size), dtype=np.uint8), np.zeros((size, size), dtype=np.uint16)
    corr = np.full((size, size), np.nan)
    counts[left, right] = counts[right, left] = n
    masks[left, right] = masks[right, left] = mask
    corr[left, right] = corr[right, left] = r
    return corr, counts, masks


def choose(model, indices, keys, distance, operating, ocf, settings):
    if model == "M1" or not len(indices):
        return indices
    if model == "M4":
        score = combined_rank(distance[indices], operating[indices], settings["financial_rank_weight"])
    else:
        score = {"M2": -distance, "M3": operating, "M5": ocf}[model][indices]
    return _ranking(keys, indices, score, True)[:settings["top_peers"]]


def combined_rank(distance, operating, weight):
    if len(distance) <= 1:
        return np.ones(len(distance))
    return (weight*rankdata(-distance) + (1-weight)*rankdata(operating) - 1) / (len(distance)-1)


def score_peers(panel, trajectories, end_quarter, settings):
    """Measure both selection readiness and strict valuation readiness."""
    source = panel.loc[panel.peer_base & panel.industry_timing_ok].sort_values("corp_code").copy()
    if source.duplicated("corp_code").any():
        raise ValueError("Issuer must be unique at each decision date")
    z = standardize(source)
    source["source_position"] = np.arange(len(source))
    pairs, scores = [], []
    minimum = settings["min_common_yoy"]
    target_n = settings["top_peers"]
    for context, group in source.groupby(GROUP, observed=True, sort=True):
        keys = group.corp_code.to_numpy(str)
        distance = cdist(z[group.source_position], z[group.source_position])
        scope = context[-1]
        operating, n_op, mask_op = matrices(trajectories[scope]["op"].loc[keys].to_numpy(), minimum)
        ocf, n_ocf, mask_ocf = matrices(trajectories[scope]["ocf"].loc[keys].to_numpy(), minimum)
        rev = trajectories[scope]["rev"].loc[keys].notna().sum(axis=1).to_numpy()
        strict_values = group.strict_value.to_numpy(bool)
        strict_industry = group.strict_industry.to_numpy(bool)
        lagged = group.industry_lag_eligible.to_numpy(bool)
        pbr = group.pbr_verified.to_numpy(float)
        size = len(keys)
        positions = np.arange(size)
        left, right = np.nonzero(~np.eye(size, dtype=bool))
        native_ranks = {f"{model.lower()}_{pool}_rank": np.zeros((size, size), dtype=np.uint16)
                        for model in MODELS for pool in ("native", "valuation")}
        rank_scores = np.full((size, size), np.nan)
        for i, issuer in enumerate(group.itertuples(index=False)):
            others = positions != i
            fin = others & np.isfinite(distance[i])
            op = others & (operating[i] > 0)
            cash = others & (ocf[i] > 0)
            native = dict(M1=others, M2=fin, M3=op, M4=fin & op, M5=cash)
            common = fin & op
            rank_scores[i, common] = combined_rank(distance[i, common], operating[i, common],
                                                    settings["financial_rank_weight"])
            for model, model_mask in native.items():
                masks = {"native": model_mask}
                if model in {"M2", "M4"}:
                    masks["m2_m4_common"] = common
                if model in {"M1", "M2", "M3", "M4"}:
                    masks["m1_m4_common"] = common
                masks["m1_m5_common"] = common & cash
                for pool, mask in masks.items():
                    candidate = np.flatnonzero(mask)
                    chosen = choose(model, candidate, keys, distance[i], operating[i], ocf[i], settings)
                    if pool == "native":
                        native_ranks[f"{model.lower()}_native_rank"][i, chosen] = np.arange(1, len(chosen)+1)
                    valued = np.flatnonzero(mask & strict_values & strict_values[i])
                    value_peers = choose(model, valued, keys, distance[i], operating[i], ocf[i], settings)
                    count = len(value_peers)
                    median = np.median(pbr[value_peers]) if count >= settings["min_peers"] else np.nan
                    fair = issuer.bps_verified_krw * median
                    if pool == "native":
                        native_ranks[f"{model.lower()}_valuation_rank"][i, value_peers] = np.arange(1, count+1)
                    scores.append(dict(
                        dt=issuer.dt, corp_code=issuer.corp_code, **dict(zip(GROUP, context)), model=model,
                        pool=pool, candidate_count=len(candidate), selected_count=len(chosen),
                        strict_value_candidate_count=len(valued), strict_value_peer_count=count,
                        selection_ready=len(chosen) >= settings["min_peers"], valuation_ready=np.isfinite(fair),
                        strict_industry_selection_ready=bool(strict_industry[i] and
                            (mask & strict_industry).sum() >= settings["min_peers"]),
                        strict_industry_valuation_ready=bool(strict_industry[i] and strict_values[i] and
                            (mask & strict_industry & strict_values).sum() >= settings["min_peers"]),
                        lagged_industry_selection_ready=bool(lagged[i] and
                            (mask & lagged).sum() >= settings["min_peers"]),
                        peer_count_status="below_minimum" if len(chosen) < settings["min_peers"] else
                        "below_target" if len(chosen) < target_n else "target_reached",
                        close=issuer.close, strict_bps=issuer.bps_verified_krw, peer_pbr_median=median,
                        estimated_price=fair, relative_discount=1-issuer.close/fair))
        pair_fin = np.isfinite(distance[left, right])
        pair_op = operating[left, right] > 0
        pairs.append(pd.DataFrame({
            "dt": group.dt.iat[0], "corp_code": keys[left], "peer_corp_code": keys[right],
            **dict(zip(GROUP, context)), "end_quarter": str(end_quarter),
            "financial_distance": distance[left, right], "operating_correlation": operating[left, right],
            "operating_common_n": n_op[left, right], "operating_quarter_mask": mask_op[left, right],
            "ocf_correlation": ocf[left, right], "ocf_common_n": n_ocf[left, right],
            "ocf_quarter_mask": mask_ocf[left, right], "m4_native_score": rank_scores[left, right],
            "target_revenue_yoy_observations": rev[left], "peer_revenue_yoy_observations": rev[right],
            "both_strict_value": strict_values[left] & strict_values[right],
            "both_industry_public_dates_verified": strict_industry[left] & strict_industry[right],
            "both_lagged_industry": lagged[left] & lagged[right],
            "m1_candidate": True, "m2_candidate": pair_fin, "m3_candidate": pair_op,
            "m4_candidate": pair_fin & pair_op, "m5_candidate": ocf[left, right] > 0,
            **{name: values[left, right] for name, values in native_ranks.items()},
        }))
    return (pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(), pd.DataFrame(scores))


def peer_checks(pairs, scores, min_common, min_peers):
    if scores.empty:
        return {}
    checks = {
        "duplicate_pair": pairs.duplicated(["dt", "corp_code", "peer_corp_code"]).sum(),
        "self_peer": pairs.corp_code.eq(pairs.peer_corp_code).sum(),
        "operating_pair_shortfall": (pairs.m3_candidate & pairs.operating_common_n.lt(min_common)).sum(),
        "ocf_pair_shortfall": (pairs.m5_candidate & pairs.ocf_common_n.lt(min_common)).sum(),
        "peer_count_shortfall": (scores.valuation_ready & scores.strict_value_peer_count.lt(min_peers)).sum(),
        "valuation_formula_mismatch": (~np.isclose(scores.estimated_price,
            scores.strict_bps * scores.peer_pbr_median, equal_nan=True)).sum(),
    }
    return {key: int(n) for key, n in checks.items()}
