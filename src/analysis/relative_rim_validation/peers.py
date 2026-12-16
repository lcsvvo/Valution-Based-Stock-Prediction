"""STEP 37 relative undervaluation with four peer rules on the STEP 31 RIM sample.

Fair price = target BPS x median PBR of the selected peers; undervaluation = 1 - close / fair price.
Peer rules reuse STEP 26 (config/26_valuation_research_preprocessing.json):
  industry   (M1): every other issuer in the same month, market, taxonomy version and industry
  financial  (M2): nearest issuers by Euclidean distance of ROE, revenue YoY and debt-to-equity
  synchrony  (M3): positive Pearson correlation of operating-income symmetric YoY (STEP 19 history)
  combined   (M4): STEP 26 combined_rank of M2 distance and M3 correlation, 50:50
Only peers with a valid PBR (BPS > 0, close > 0) are ranked; M2-M4 keep the top 10 and every rule
needs at least 5 peers. Nothing is imputed; a missing value leaves the row unvalued with a reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from src.analysis.earnings_synchrony_reliability import pairwise_pearson, scoped_operating_growth, snapshot_growth
from src.analysis.relative_valuation_peers import _ranking
from src.preprocessing.valuation_research_peers import combined_rank

MODELS = ("industry", "financial", "synchrony", "combined")
STEP26_NAME = dict(industry="M1", financial="M2", synchrony="M3", combined="M4")
FEATURES = ("roe", "revenue_yoy", "debt_to_equity")
POOL = ["market", "taxonomy_version", "industry_raw"]
OP_METRIC = "operating_income_symmetric_yoy"


def percentile_features(frame: pd.DataFrame, features=FEATURES) -> np.ndarray:
    """Cross-sectional percentile ranks of complete feature vectors (NaN where any feature is missing).

    STEP 26 used mean/std z-scores; revenue YoY reaches +-10^6 in this panel, so one issuer would set
    the scale for everyone. Ranks keep the STEP 26 features and Euclidean metric without a parameter.
    """
    raw = frame[list(features)].to_numpy(float)
    valid = np.isfinite(raw).all(axis=1)
    out = np.full_like(raw, np.nan)
    if valid.sum() > 1:
        ranks = pd.DataFrame(raw[valid]).rank(method="average").to_numpy()
        out[valid] = (ranks - 1) / (valid.sum() - 1)
    elif valid.sum() == 1:
        out[valid] = 0.5
    return out


def zscore_features(frame: pd.DataFrame, features=FEATURES) -> np.ndarray:
    """The STEP 26 standardisation (complete vectors, population std), kept for the sensitivity check."""
    raw = frame[list(features)].to_numpy(float)
    valid = np.isfinite(raw).all(axis=1)
    out = np.full_like(raw, np.nan)
    if valid.any():
        x = raw[valid]
        scale = x.std(axis=0)
        out[valid] = np.divide(x - x.mean(axis=0), scale, out=np.zeros_like(x), where=scale > 0)
    return out


def operating_vectors(history: pd.DataFrame, cross: pd.DataFrame, day: pd.Timestamp, *,
                      window_quarters=20, scoped_history=False, diagnostics=False,
                      version_policy="direct_first"):
    """Compute a single available operating-income scope per issuer at the signal date."""
    width = window_quarters - 4
    if not 4 <= width <= 16:
        raise ValueError("The quarter history must contain between 8 and 20 quarters")
    corp = cross.corp_code.astype("string")
    issuers = pd.Index(corp.dropna().unique())
    end_quarter = pd.Timestamp(day).to_period("Q-DEC") - 1
    if scoped_history:
        vectors, anchors = scoped_operating_growth(history, issuers, day, end_quarter, window_quarters,
                                                    version_policy=version_policy)
    else:
        vectors = {
            scope: (values, np.isfinite(levels), np.zeros(len(issuers), dtype=bool))
            for scope, metric, _, values, levels in snapshot_growth(
                history, issuers, day, end_quarter, window_quarters=window_quarters, with_levels=True,
            )
            if metric == OP_METRIC
        }
        anchors = pd.Series(end_quarter.end_time.normalize(), index=issuers, dtype="datetime64[ns]")
    position = issuers.get_indexer(corp)
    cfs, ofs = (np.vstack([vectors[scope][0], np.full(width, np.nan)])[position] for scope in ("CFS", "OFS"))
    n_cfs, n_ofs = np.isfinite(cfs).sum(axis=1), np.isfinite(ofs).sum(axis=1)
    cfs_present, ofs_present = (
        np.vstack([vectors[scope][1], np.zeros(window_quarters, dtype=bool)])[position]
        for scope in ("CFS", "OFS")
    )
    cfs_levels, ofs_levels = cfs_present.sum(axis=1), ofs_present.sum(axis=1)
    preferred_cfs = cross.scope.eq("CFS").fillna(False).to_numpy(bool)
    preferred_ofs = cross.scope.eq("OFS").fillna(False).to_numpy(bool)
    if scoped_history:
        prefer_cfs = preferred_cfs & (n_cfs == width)
        prefer_ofs = preferred_ofs & (n_ofs == width)
        fallback_cfs = (n_cfs > n_ofs) | ((n_cfs == n_ofs) & (cfs_levels >= ofs_levels))
    else:
        prefer_cfs = preferred_cfs & (n_cfs > 0)
        prefer_ofs = preferred_ofs & (n_ofs > 0)
        fallback_cfs = n_cfs >= n_ofs
    use_cfs = prefer_cfs | (~prefer_ofs & fallback_cfs)
    out = np.where(use_cfs[:, None], cfs, ofs)
    if not diagnostics:
        return out
    dates = anchors.reindex(corp).to_numpy(dtype="datetime64[ns]")
    mixed = np.r_[vectors["CFS"][2] | vectors["OFS"][2], False][position]
    chosen_levels = np.where(use_cfs, cfs_levels, ofs_levels)
    chosen_yoy = np.where(use_cfs, n_cfs, n_ofs)
    union_levels = (cfs_present | ofs_present).sum(axis=1)
    off_calendar = ~pd.DatetimeIndex(dates).is_quarter_end
    scope_reason = np.select(
        [position < 0, np.isnat(dates), off_calendar, chosen_yoy == width,
         mixed, chosen_levels == 0, (union_levels == window_quarters)
         & (np.maximum(cfs_levels, ofs_levels) < window_quarters)],
        ["issuer_link_unconfirmed", "no_verified_period", "off_calendar_period", "complete",
         "fiscal_phase_conflict", "quarterly_account_unavailable", "scope_history_incomplete"],
        default="quarterly_history_incomplete",
    )
    details = {
        "operating_history_end": dates,
        "operating_history_scope": np.where(chosen_levels > 0, np.where(use_cfs, "CFS", "OFS"), ""),
        "operating_history_reason": scope_reason,
        "operating_valid_quarters": chosen_levels,
        "operating_union_valid_quarters": union_levels,
        "operating_cfs_valid_quarters": cfs_levels,
        "operating_ofs_valid_quarters": ofs_levels,
        "operating_cfs_yoy_observations": n_cfs,
        "operating_ofs_yoy_observations": n_ofs,
    }
    return out, details


def _correlation_matrix(vectors: np.ndarray, minimum: int) -> np.ndarray:
    size = len(vectors)
    corr = np.full((size, size), np.nan)
    eligible = np.flatnonzero(np.isfinite(vectors).sum(axis=1) >= minimum)
    if len(eligible) < 2:
        return corr
    left, right = (eligible[positions] for positions in np.triu_indices(len(eligible), 1))
    _, _, r = pairwise_pearson(vectors, left, right, minimum=minimum)
    corr[left, right] = corr[right, left] = r
    return corr


def _select(model, candidates, codes, distance, correlation, settings):
    if model == "industry" or not len(candidates):
        return candidates
    if model == "financial":
        score = -distance[candidates]
    elif model == "synchrony":
        score = correlation[candidates]
    else:
        score = combined_rank(distance[candidates], correlation[candidates], settings["financial_rank_weight"])
    return _ranking(codes, candidates, score, True)[: settings["top_peers"]]


def _value_group(idx, codes, candidate_pbr, valid, distance, correlation, bps, close, op_obs,
                 settings, res, reason, history_peers, dates, finite_features, diagnostics,
                 peer_detail=None, day=None, market=None, candidates=None):
    """Value a group with the same rankings when individual peer records are not requested."""
    candidates = valid if candidates is None else candidates
    others = valid[:, None] & candidates[None, :]
    np.fill_diagonal(others, False)
    financial = others & np.isfinite(distance)
    synchrony = others & (correlation > 0)
    if diagnostics:
        with_history = others & (op_obs[idx] >= settings["min_common_yoy"])[None, :]
        if dates is not None:
            with_history &= dates[:, None] == dates
        history_peers[idx] = with_history.sum(axis=1)

    code_order = np.argsort(codes, kind="stable")
    for model, mask in zip(MODELS, (others, financial, synchrony, financial & synchrony)):
        count = mask.sum(axis=1)
        chosen_count = count if model == "industry" else np.minimum(count, settings["top_peers"])
        res[f"{model}_candidate_count"][idx] = count
        res[f"{model}_peer_count"][idx] = chosen_count
        accepted = chosen_count >= settings["min_peers"]
        reason[model][idx[valid & ~accepted]] = "peers_below_minimum"
        if model in ("synchrony", "combined"):
            insufficient = op_obs[idx] < settings["min_common_yoy"]
            reason[model][idx[valid & ~accepted & insufficient]] = "target_history_insufficient"
        if model in ("financial", "combined"):
            reason[model][idx[valid & ~accepted & ~finite_features]] = "target_features_missing"
        if not accepted.any():
            continue

        selected = mask[accepted]
        if model == "industry":
            amounts = np.where(selected, candidate_pbr, np.nan)
            if peer_detail is not None:
                targets, ordinal = np.nonzero(selected[:, code_order])
                chosen_peers = code_order[ordinal]
                ranks = np.arange(len(targets)) - np.repeat(
                    np.r_[0, np.cumsum(count[accepted])[:-1]], count[accepted]) + 1
        else:
            if model == "financial":
                score = -distance[accepted]
            elif model == "synchrony":
                score = correlation[accepted]
            else:
                weight = settings["financial_rank_weight"]
                ranks_dist = rankdata(np.where(selected, -distance[accepted], np.nan), axis=1, nan_policy="omit")
                ranks_op = rankdata(np.where(selected, correlation[accepted], np.nan), axis=1, nan_policy="omit")
                score = (weight * ranks_dist + (1 - weight) * ranks_op - 1) / np.maximum(count[accepted, None] - 1, 1)
            ordered_score = np.where(selected, score, -np.inf)[:, code_order]
            top = np.argsort(-ordered_score, axis=1, kind="stable")[:, :settings["top_peers"]]
            chosen = code_order[top]
            amounts = np.where(np.take_along_axis(selected, chosen, axis=1), candidate_pbr[chosen], np.nan)
            if peer_detail is not None:
                targets, ordinal = np.nonzero(np.take_along_axis(selected, chosen, axis=1))
                chosen_peers = chosen[targets, ordinal]
                ranks = ordinal + 1

        median = np.nanmedian(amounts, axis=1)
        rows = idx[accepted]
        fair = bps[rows] * median
        res[f"{model}_peer_pbr_median"][rows] = median
        res[f"{model}_fair_price"][rows] = fair
        res[f"{model}_undervaluation"][rows] = 1 - close[rows] / fair
        reason[model][rows] = "computed"
        if peer_detail is not None:
            local_targets = np.flatnonzero(accepted)[targets]
            peer_detail.append(pd.DataFrame(dict(
                dt=day, market=market, code=codes[local_targets], model=model,
                peer_rank=ranks.astype(np.int16), peer_code=codes[chosen_peers],
                peer_pbr=candidate_pbr[chosen_peers], financial_distance=distance[local_targets, chosen_peers],
                operating_correlation=correlation[local_targets, chosen_peers],
            )))


def value_month(cross: pd.DataFrame, history: pd.DataFrame | None, settings: dict, *, z=None, keep_peers=True,
                pool=POOL, window_quarters=20, scoped_history=False, history_diagnostics=False,
                version_policy="direct_first", collect_peers=True, vector_peer_details=False):
    """Value one month's cross-section. Returns (row results, selected peer list for M2-M4).

    `z` replaces the M2 feature matrix and `pool` the grouping (sensitivity runs). history=None skips M3/M4.
    """
    day = cross.dt.iat[0]
    cross = cross.reset_index(drop=True)
    if scoped_history and (window_quarters != 16 or settings["min_common_yoy"] != 12):
        raise ValueError("Scoped synchrony requires 16 operating-income quarters and 12 common YoY observations")
    z = percentile_features(cross) if z is None else z
    details = {}
    if history is None:
        op = np.full((len(cross), window_quarters - 4), np.nan)
    else:
        vectors = operating_vectors(history, cross, day, window_quarters=window_quarters,
                                    scoped_history=scoped_history, diagnostics=history_diagnostics or scoped_history,
                                    version_policy=version_policy)
        if scoped_history or history_diagnostics:
            op, details = vectors
        else:
            op = vectors
    op_obs = np.isfinite(op).sum(axis=1)
    history_peers = np.zeros(len(cross), dtype=np.int32)
    bps, close = cross.bps_krw.to_numpy(float), cross.close.to_numpy(float)
    valid_pbr = np.isfinite(bps) & (bps > 0) & np.isfinite(close) & (close > 0)
    pbr = np.where(valid_pbr, close / np.where(valid_pbr, bps, 1.0), np.nan)
    peer_eligible = valid_pbr
    if "pbr_for_peers" in cross:
        supplied = cross.pbr_for_peers.to_numpy(float)
        peer_eligible = np.isfinite(supplied) & (supplied > 0)
        valid_pbr = valid_pbr & peer_eligible
        pbr = np.where(peer_eligible, supplied, np.nan)
    pooled = cross.industry_timing_ok.to_numpy(bool) & cross[POOL].notna().all(axis=1).to_numpy()
    pool = list(pool)
    codes = cross.code.to_numpy(str)
    n = len(cross)
    res = {f"{m}_{c}": np.full(n, np.nan) for m in MODELS for c in ("peer_pbr_median", "fair_price", "undervaluation")}
    res.update({f"{m}_{c}": np.zeros(n, dtype=np.int32) for m in MODELS for c in ("candidate_count", "peer_count")})
    reason = {m: np.full(n, "", dtype=object) for m in MODELS}
    peers = []
    for m in MODELS:
        reason[m][~pooled] = "industry_unavailable"
        reason[m][pooled & ~valid_pbr] = "target_bps_nonpositive_or_missing"
        reason[m][pooled & ~peer_eligible] = ("target_pbr_nonpositive_or_missing" if "pbr_for_peers" in cross
                                              else "target_bps_nonpositive_or_missing")
    pooled_rows = np.flatnonzero(pooled)
    for _, local in cross.loc[pooled].groupby(pool, observed=True, sort=True).indices.items():
        idx = pooled_rows[np.asarray(local)]  # positions in `cross`, not in the filtered frame
        g_codes = codes[idx]
        dist = cdist(z[idx], z[idx])
        corr = _correlation_matrix(op[idx], settings["min_common_yoy"])
        dates = None
        if scoped_history and history is not None:
            dates = details["operating_history_end"][idx]
            corr[dates[:, None] != dates] = np.nan
        g_valid = valid_pbr[idx]
        if not keep_peers:
            _value_group(idx, g_codes, pbr[idx], g_valid, dist, corr, bps, close, op_obs,
                         settings, res, reason, history_peers, dates, np.isfinite(z[idx]).all(axis=1),
                         history_diagnostics, peers if vector_peer_details else None,
                         day, cross.market.iat[idx[0]], peer_eligible[idx])
            continue
        for i, row in enumerate(idx):
            if not valid_pbr[row]:
                continue
            others = peer_eligible[idx].copy()
            others[i] = False
            if history_diagnostics:
                known = others & (op_obs[idx] >= settings["min_common_yoy"])
                if scoped_history and history is not None:
                    known &= dates == dates[i]
                history_peers[row] = np.count_nonzero(known)
            fin = others & np.isfinite(dist[i])
            syn = others & (corr[i] > 0)
            masks = dict(industry=others, financial=fin, synchrony=syn, combined=fin & syn)
            for m, mask in masks.items():
                cand = np.flatnonzero(mask)
                enough = len(cand) >= settings["min_peers"]
                chosen = _select(m, cand, g_codes, dist[i], corr[i], settings) if enough else cand
                res[f"{m}_candidate_count"][row] = len(cand)
                peer_count = len(chosen) if enough or m == "industry" else min(len(cand), settings["top_peers"])
                res[f"{m}_peer_count"][row] = peer_count
                if len(chosen) >= settings["min_peers"]:
                    med = float(np.median(pbr[idx[chosen]]))
                    fair = bps[row] * med
                    res[f"{m}_peer_pbr_median"][row] = med
                    res[f"{m}_fair_price"][row] = fair
                    res[f"{m}_undervaluation"][row] = 1 - close[row] / fair
                    reason[m][row] = "computed"
                    if collect_peers and m != "industry":
                        peers.append(pd.DataFrame(dict(
                            dt=day, market=cross.market.iat[row], code=codes[row], model=m,
                            peer_rank=np.arange(1, len(chosen) + 1, dtype=np.int16), peer_code=g_codes[chosen],
                            peer_pbr=pbr[idx[chosen]], financial_distance=dist[i, chosen],
                            operating_correlation=corr[i, chosen])))
                elif m in ("financial", "combined") and not np.isfinite(z[row]).all():
                    reason[m][row] = "target_features_missing"
                elif m in ("synchrony", "combined") and op_obs[row] < settings["min_common_yoy"]:
                    reason[m][row] = "target_history_insufficient"
                else:
                    reason[m][row] = "peers_below_minimum"
    out = cross[["dt", "market", "code"]].copy()
    out["target_pbr"] = pbr
    out["operating_yoy_observations"] = op_obs.astype(np.int16)
    if history_diagnostics:
        out = out.assign(**details, operating_peer_history_candidates=history_peers)
    for m in MODELS:
        for c in ("candidate_count", "peer_count", "peer_pbr_median", "fair_price", "undervaluation"):
            out[f"relval_{m}_{c}"] = res[f"{m}_{c}"]
        out[f"relval_{m}_reason"] = reason[m]
    add_value_price_ratio(out)
    peer_frame = pd.concat(peers, ignore_index=True) if peers else pd.DataFrame()
    return out, peer_frame


def add_value_price_ratio(out: pd.DataFrame) -> pd.DataFrame:
    """log(fair price / close) = log(peer median PBR) - log(target PBR). Same order as 1 - close/fair, but
    symmetric: 1 - close/fair runs to -10^3 for a tiny target BPS, fair/close to 10^6 for a huge one."""
    for m in MODELS:
        out[f"relval_{m}_log_value_price"] = -np.log1p(-out[f"relval_{m}_undervaluation"])
    return out
