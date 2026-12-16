"""Select comparable issuers without using price outcomes or discount ranks."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .earnings_synchrony_reliability import pairwise_pearson, snapshot_growth
from .relative_valuation_inputs import FEATURES

MODELS = ("M1", "M2", "M3", "M4")
POOL_KEYS = ["market","taxonomy_version","industry_raw","scope"]


def cross_sectional_features(frame):
    """Use complete contemporaneous candidates; mark unavailable feature vectors."""
    raw = frame[FEATURES].to_numpy(float)
    valid = np.isfinite(raw).all(axis=1)
    out = np.full_like(raw, np.nan)
    if valid.any():
        complete = raw[valid]
        location = complete.mean(axis=0)
        scale = complete.std(axis=0)
        out[valid] = np.divide(complete-location,scale,out=np.zeros_like(complete),where=scale>0)
    return out


def rank_points(values, larger_is_better):
    if len(values) == 1:
        return np.ones(1)
    rank = pd.Series(values).rank(method="average", ascending=larger_is_better).to_numpy()
    return (rank-1)/(len(values)-1)


def window_growth(history, eligible, day, config):
    """Reuse the STEP 19 calendar and deliberately stop at the completed prior quarter."""
    if config["window_quarters"] != 20:
        raise ValueError("The STEP 19 receipt replay contract uses a 20-quarter source window.")
    issuers = pd.Index(eligible.corp_code.astype(str).unique())
    if issuers.empty:
        return {}, {}
    end_quarter = pd.Timestamp(day).to_period("Q-DEC") - 1
    # Use the STEP 19 generation map, retaining the identity of each quarterly position.
    vectors = {scope: {} for scope in eligible.scope.unique()}
    dates = {}
    for scope, metric, quarters, values in snapshot_growth(history,issuers,day,end_quarter):
        if scope in vectors:
            vectors[scope][metric] = values
            dates[scope] = quarters[4:]
    return dict(positions={key: i for i,key in enumerate(issuers)},vectors=vectors),dates


def _edge_tables(group, growth, settings):
    size = len(group)
    left, right = np.triu_indices(size,k=1)
    matrix = np.full((size,size),np.nan)
    count = np.zeros((size,size),dtype=np.uint8)
    masks = np.zeros((size,size),dtype=np.uint16)
    result = {}
    source = growth["vectors"].get(group.scope.iat[0],{})
    keys = group.corp_code.map(growth["positions"]).to_numpy(dtype=int)
    for metric, vectors in source.items():
        n, m, r = pairwise_pearson(vectors[keys],left,right,minimum=settings["min_common_yoy"])
        correlation, counts, quarters = matrix.copy(), count.copy(), masks.copy()
        correlation[left,right] = correlation[right,left] = r
        counts[left,right] = counts[right,left] = n
        quarters[left,right] = quarters[right,left] = m
        result[metric] = (correlation,counts,quarters)
    if len(result) != 2:
        raise ValueError("Expected both revenue and operating-income trajectories from STEP 19.")
    return result["sales_symmetric_yoy"],result["operating_income_symmetric_yoy"]


def _ranking(keys, indices, score, descending):
    direction = -1 if descending else 1
    return indices[np.lexsort((keys[indices],direction*score))]


def _model_peers(model, indices, keys, distance, synchrony, config):
    combined = np.full(len(keys),np.nan)
    if model == "M1":
        return indices,combined
    if model == "M2":
        peers = _ranking(keys,indices,distance[indices],False)
    elif model == "M3":
        peers = _ranking(keys,indices,synchrony[indices],True)
    else:
        if len(indices):
            share = config["financial_rank_weight"]
            combined[indices] = (share*rank_points(distance[indices],False)
                + (1-share)*rank_points(synchrony[indices],True))
        peers = _ranking(keys,indices,combined[indices],True)
    return peers[:config["top_peers"]],combined


def select_peers(eligible, growth, quarters, settings, industry_evidence, split):
    """Keep native model coverage and a common Model 2–4 candidate comparison."""
    group_rows, peer_rows = [], []
    if eligible.empty:
        return group_rows,peer_rows
    if eligible.duplicated(["dt","corp_code"]).any():
        raise ValueError("Peer input must contain distinct issuers per month.")
    eligible = eligible.sort_values("corp_code").copy()
    standardized = cross_sectional_features(eligible)
    eligible["position"] = np.arange(len(eligible))
    for _, group in eligible.groupby(POOL_KEYS,sort=True,observed=True):
        keys = group.corp_code.to_numpy(str)
        stocks = group.code.to_numpy(str)
        price = group.close.to_numpy(float)
        bps = group.bps_verified_krw.to_numpy(float)
        pbr = group.pbr_verified.to_numpy(float)
        z = standardized[group.position]
        distance = cdist(z,z,metric="euclidean")
        (rev, n_rev, mask_rev), (op, n_op, mask_op) = _edge_tables(group,growth,settings)
        w = settings["revenue_weight"]
        synchrony = w*rev + (1-w)*op
        day, scope = group.dt.iat[0],group.scope.iat[0]
        final_quarter = str(quarters[scope][-1])
        for i, target in enumerate(group.itertuples(index=False)):
            others = np.arange(len(keys)) != i
            financial = others & np.isfinite(distance[i])
            ordered_earnings = others & np.isfinite(synchrony[i]) & (synchrony[i]>0)
            common = financial & ordered_earnings
            context = dict(dt=day,corp_code=keys[i],code=stocks[i],market=target.market,scope=scope,
                           taxonomy_version=target.taxonomy_version,industry_raw=target.industry_raw,
                           industry_evidence=industry_evidence,split=split,valuation_available_on=day,
                           issuer_available_on=target.issuer_available_on,financial_available_on=target.financial_available_on,
                           industry_available_on=target.industry_available_on,receipt=target.receipt,close=price[i],
                           verified_bps=bps[i],pbr=pbr[i],risk_class=target.risk_class,risk_flags_observed=target.risk_flags_observed,
                           risk_flags_hit=target.risk_flags_hit,feature_complete=bool(target.feature_complete),
                           financial_peer_count=int(financial.sum()),synchrony_peer_count=int(ordered_earnings.sum()),
                           common_peer_count=int(common.sum()),synchrony_end_quarter=final_quarter)
            native = {"M1":others,"M2":financial,"M3":ordered_earnings,"M4":common}
            for model in MODELS:
                plans = [("native",native[model])]
                if model != "M1":
                    plans.append(("common_candidates",common))
                for pool, mask in plans:
                    indices = np.flatnonzero(mask)
                    chosen, combined = _model_peers(model,indices,keys,distance[i],synchrony[i],settings)
                    adequate = len(chosen)>=settings["min_peers"]
                    peer_median = float(np.median(pbr[chosen])) if adequate else np.nan
                    fair_price = bps[i]*peer_median
                    status = ("insufficient_peers" if not adequate
                              else "five_to_nine" if len(chosen)<settings["top_peers"]
                              else "valid")
                    group_rows.append(dict(**context,pool=pool,model=model,candidate_count=len(indices),
                        peer_count=len(chosen),peer_pbr_median=peer_median,estimated_price=fair_price,
                        discount=1-price[i]/fair_price,upside=fair_price/price[i]-1,status=status))
                    for rank,j in enumerate(chosen,1):
                        peer_rows.append(dict(dt=day,corp_code=keys[i],code=stocks[i],issuer_peer=keys[j],
                            peer_code=stocks[j],peer_pbr=pbr[j],scope=scope,market=target.market,
                            industry_raw=target.industry_raw,taxonomy_version=target.taxonomy_version,
                            industry_evidence=industry_evidence,pool=pool,model=model,rank=rank,
                            eligible_valuation=adequate,financial_distance=distance[i,j],synchrony=synchrony[i,j],
                            corr_revenue=rev[i,j],corr_operating=op[i,j],common_revenue=int(n_rev[i,j]),
                            common_operating=int(n_op[i,j]),quarters_mask_revenue=int(mask_rev[i,j]),
                            quarters_mask_operating=int(mask_op[i,j]),combined_score=combined[j]))
    return group_rows,peer_rows


def check_peer_output(valuations, peers, config):
    if valuations.empty:
        return {"self_or_duplicate_peer":0,"peer_count_or_formula_mismatch":0,"peer_group_mismatch":0,
                "synchrony_observation_shortfall":0,"lookahead_in_target":0}
    keys = ["dt","corp_code","industry_evidence","pool","model"]
    dup = int(valuations.duplicated(keys).sum())
    finite = valuations.estimated_price.notna()
    formula_errors = int((finite != valuations.peer_count.ge(config["min_peers"])).sum())
    for actual, expected in [
        (valuations.estimated_price,valuations.verified_bps*valuations.peer_pbr_median),
        (valuations.discount,1-valuations.close/valuations.estimated_price),
        (valuations.upside,valuations.estimated_price/valuations.close-1),
    ]:
        formula_errors += int((~np.isclose(actual,expected,rtol=1e-9,atol=1e-9,equal_nan=True)).sum())
    future_target = int((valuations[["issuer_available_on","financial_available_on","industry_available_on"]]
                         .gt(valuations.dt,axis=0).any(axis=1)).sum())
    peer_errors, group_errors, shortfall = 0,0,0
    if not peers.empty:
        peer_errors = int((peers.corp_code.eq(peers.issuer_peer)).sum())+int(
            peers.duplicated([*keys,"issuer_peer"]).sum())
        counts = peers.groupby(keys,sort=False).agg(stored_peer_count=("issuer_peer","size"),
                                                 stored_pbr_median=("peer_pbr","median")).reset_index()
        aligned = valuations.merge(counts,on=keys,how="left",validate="one_to_one")
        formula_errors += int((aligned.stored_peer_count.fillna(0)!=aligned.peer_count).sum())
        valid = aligned.estimated_price.notna()
        formula_errors += int((~np.isclose(aligned.loc[valid,"stored_pbr_median"],
                                          aligned.loc[valid,"peer_pbr_median"])).sum())
        comparisons = peers.merge(valuations[keys+POOL_KEYS],on=keys,how="left",suffixes=("","_issuer"),validate="many_to_one")
        group_errors = int(comparisons[POOL_KEYS].ne(
            comparisons[[f"{key}_issuer" for key in POOL_KEYS]].set_axis(POOL_KEYS,axis=1)).any(axis=1).sum())
        needs_sync = peers.model.isin(["M3","M4"]) | peers.pool.eq("common_candidates")
        shortfall = int((needs_sync & (~peers.synchrony.gt(0) | ~peers.common_revenue.ge(config["min_common_yoy"])
                                        | ~peers.common_operating.ge(config["min_common_yoy"]))).sum())
    counts = {"self_or_duplicate_peer":dup+peer_errors,"peer_count_or_formula_mismatch":formula_errors,
              "peer_group_mismatch":group_errors,"synchrony_observation_shortfall":shortfall,
              "lookahead_in_target":future_target}
    if any(counts.values()):
        raise ValueError(f"Peer invariants failed: {counts}")
    return counts


def peer_overlap(peers):
    """Measure same issuer-month selected-list similarity for valid model pairs."""
    if peers.empty:
        return []
    keys = ["dt","corp_code","industry_evidence","pool"]
    chosen = peers.loc[peers.eligible_valuation].groupby(keys+["model"],sort=False).issuer_peer.agg(set)
    out = []
    for group, values in chosen.groupby(level=keys,sort=False):
        group_peers = dict(zip(values.index.get_level_values("model"),values))
        for a,b in combinations(sorted(group_peers),2):
            x,y = group_peers[a],group_peers[b]
            out.append(dict(dt=group[0],industry_evidence=group[2],pool=group[3],model_a=a,model_b=b,
                           jaccard=len(x & y)/len(x | y),intersection=len(x & y)))
    return out
