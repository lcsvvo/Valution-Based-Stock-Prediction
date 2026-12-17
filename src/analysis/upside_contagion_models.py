"""Pair-level contrasts, joint event regressions and calibration."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from .price_map_robust_pairs import _estimate
from .price_map_stats import PAIR, baseline_rows, cluster_stats, pair_baseline, pair_test


OUTCOMES = ("AR1", "AR2", "AR3", "CAR3")

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(192)
_UNIFORM = (_NODES + 1) / 2
_WEIGHTS = _WEIGHTS / 2


@lru_cache(maxsize=128)
def _t_denominators(degrees):
    return np.sqrt(stats.chi2.ppf(_UNIFORM, degrees) / degrees)


def t_power(degrees, alpha, noncentrality):
    """Integrate over chi-square denominators to avoid unstable sparse-tail NCT CDFs."""
    df, delta = np.broadcast_arrays(degrees, noncentrality)
    out = np.full(df.shape, np.nan)
    for nu in np.unique(df[np.isfinite(df) & (df > 0)]):
        take = df == nu
        critical = stats.t.isf(alpha / 2, nu) * _t_denominators(nu)
        dc = delta[take][:, None]
        out[take] = (special.ndtr(dc - critical) + special.ndtr(-dc - critical)) @ _WEIGHTS
    return out


@lru_cache(maxsize=512)
def _mde_for_df(nu, alpha):
    stop = 2 * (stats.t.isf(alpha / 2, nu) + 2)
    return optimize.brentq(lambda d: float(t_power(nu, alpha, d)) - .8, 0, stop)


def mde_multiplier(degrees, alpha):
    """Noncentrality required for 80% two-sided power at the chosen alpha."""
    df, inverse = np.unique(np.asarray(degrees), return_inverse=True)
    return np.array([_mde_for_df(float(d), float(alpha)) for d in df])[inverse]


def response_columns(model):
    return dict(zip(OUTCOMES, [f"ar_{model}_{h}" for h in (1, 2, 3)] + [f"car_{model}_3"]))


def adjust(p, method):
    """Row-wise step-up adjustment for a fixed family; missing hypotheses cannot reject."""
    p = np.asarray(p, dtype=float)
    clean = np.where(np.isfinite(p), p, 1.0)
    m = p.shape[-1]
    if m == 0:
        return p.copy()
    order = np.argsort(clean, axis=-1)
    ranked = np.take_along_axis(clean, order, axis=-1)
    rank = np.arange(1, m + 1)
    factor = {"BH": m / rank, "BY": (m / rank) * (special.digamma(m + 1) + np.euler_gamma),
              "Holm": m - rank + 1}[method]
    scaled = ranked * factor
    q = (np.maximum.accumulate(scaled, axis=-1) if method == "Holm" else
         np.minimum.accumulate(scaled[..., ::-1], axis=-1)[..., ::-1])
    result = np.empty_like(q)
    np.put_along_axis(result, order, np.minimum(q, 1), axis=-1)
    return np.where(np.isfinite(p), result, np.nan)


def qualify(tab, rules, minimum):
    return (tab.n_events.ge(minimum) & tab.clusters.ge(rules["min_clusters"])
            & tab.n_controls.ge(rules["min_control_days"])
            & np.isfinite(tab.se) & tab.se.gt(0))


def legacy_contrast(data, scope, single, every, columns, rules, minimum, mask):
    """Use PR #50's A-specific exclusion and its sum-of-variances inference."""
    panel = data.panel
    original = panel["b_ok"]
    panel["b_ok"] = original & mask
    try:
        counts = single.pair.value_counts()
        possible = counts.index[counts.ge(minimum)]
        # Removal matters only for pairs that could pass the event gate.
        source = every.loc[every.pair.isin(possible), ["a", "b", "b_row"]].rename(columns=dict(zip(("a", "b"), PAIR)))
        exclusions = baseline_rows(panel, scope, source)
        event = single.loc[single.pair.isin(possible)]
        rows = {}
        for name, column in columns.items():
            values = panel[column].to_numpy(float)[event.b_row.to_numpy()]
            tab = cluster_stats(values, event.pair, event.day.to_numpy() // rules["block_sessions"])
            keep = tab.index.to_numpy(int)
            ids = pd.MultiIndex.from_arrays([keep // data.size, keep % data.size], names=PAIR)
            controls = pair_baseline(panel, scope, exclusions, column, rules["block_sessions"])
            controls = controls.reindex(ids).set_axis(tab.index)
            out = pair_test(tab, controls).rename(columns={"n": "n_events"})
            out["raw_n_events"] = out.n_events
            out["n_controls"] = controls.base_n
            out["p_value"] = out.p_value.where(qualify(out, rules, minimum))
            # Pairs below the raw count gate remain visible in the attrition ledger.
            rows[name] = out
        return rows
    finally:
        panel["b_ok"] = original


def quiet_contrast(data, scope, pairs, values, rules, minimum, mask, *, scores=False):
    quiet = scope & mask & data.panel.b_ok.to_numpy() & (data.panel.k.to_numpy() == 0)
    return _estimate(data, pairs, quiet, values, rules, keep_scores=scores, minimum=minimum)


def block_scores(scores, ids, blocks, counts):
    """Normalized centered influence per calendar block, on a shared calendar grid."""
    matrix = scores.score.unstack(fill_value=0).reindex(index=ids, columns=blocks, fill_value=0)
    return matrix.fillna(0).to_numpy(float) / counts[:, None]


def normal_prior(effect, variance):
    """Marginal-likelihood variance for a zero-centered random-effects prior."""
    scale = max(np.mean(effect**2), np.mean(variance), 1e-12)
    y2, v = effect**2 / scale, variance / scale

    def loss(tau2):
        total = v + tau2
        return float(np.sum(np.log(total) + y2 / total))

    fit = optimize.minimize_scalar(loss, bounds=(0, 25), method="bounded")
    return fit.x * scale if fit.fun < loss(0) else 0.0


def posterior(effect, variance, prior_var):
    weight = prior_var / (prior_var + variance)
    return weight * effect, np.sqrt(weight * variance)


def _center_by_group(matrix, codes):
    sizes = np.bincount(codes)
    sums = np.zeros((len(sizes), matrix.shape[1]))
    np.add.at(sums, codes, matrix)
    return matrix - sums[codes] / sizes[codes, None]


def joint_contrast(data, scope, every, rules, study, minimum, *, keep_scores=False,
                   condition_group_shock=False, source_filter=None):
    """Per-B OLS and ridge with industry-quarter fixed effects and joint-support checks."""
    panel = data.panel
    width = study["block_sessions"]
    y_all = panel.ar_E3_1.to_numpy(float)
    ready = scope & panel.b_ok.to_numpy() & np.isfinite(y_all)
    target = pd.DataFrame({"b": data.issuer[ready], "row": np.flatnonzero(ready)})
    exposed = every.loc[ready[every.b_row.to_numpy()]].sort_values("b")
    event_groups = exposed.groupby("b", sort=False).indices
    ymd = data.panel.dt.dt.year.to_numpy() * 4 + data.panel.dt.dt.quarter.to_numpy()
    k_all = panel.k.to_numpy()
    market = panel.market_index_return.to_numpy(float)
    sector = panel.native.to_numpy(float)
    output, influence = [], []
    n_groups = data.group.max() + 1
    for b, group in target.groupby("b", sort=False):
        if b not in event_groups:
            continue
        rows = group.row.to_numpy()
        ev = exposed.iloc[event_groups[b]]
        all_sources, n = np.unique(ev.a, return_counts=True)
        sources = all_sources[n >= minimum]
        if source_filter is not None:
            sources = np.intersect1d(sources, source_filter)
        if not len(sources):
            continue
        active = ev.loc[ev.a.isin(sources)]
        slot = np.searchsorted(rows, active.b_row)
        x = np.zeros((len(rows), len(sources)))
        x[slot, np.searchsorted(sources, active.a)] = 1
        day = data.day[rows]
        source_days = x.sum(axis=0).astype(int)
        source_only = (k_all[rows] == 1)
        unique_days = x[source_only].sum(axis=0).astype(int)
        blocks, block_id = np.unique(day // width, return_inverse=True)
        source_blocks = np.zeros((len(blocks), len(sources)))
        unique_blocks = source_blocks.copy()
        np.add.at(source_blocks, block_id, x)
        np.add.at(unique_blocks, block_id[source_only], x[source_only])
        event_blocks = (source_blocks > 0).sum(axis=0)
        distinct_blocks = (unique_blocks > 0).sum(axis=0)
        g = len(blocks)
        strata, fixed = np.unique(ymd[rows] * n_groups + data.group[rows], return_inverse=True)
        count = k_all[rows]
        remaining_count = count - x.sum(axis=1)
        group_shock = np.column_stack((count, count > 0))
        exposure_control = group_shock if condition_group_shock else remaining_count
        nuisance = np.column_stack((market[rows], sector[rows], exposure_control))
        centered = _center_by_group(np.column_stack((x, y_all[rows], group_shock, nuisance)), fixed)
        k = len(sources)
        joined, z = centered[:, :k + 3], centered[:, k + 3:]
        residualized = joined - z @ np.linalg.lstsq(z, joined, rcond=1e-10)[0]
        x, y, common = residualized[:, :k], residualized[:, k], residualized[:, k + 1:]
        gram = x.T @ x
        eig, vec = np.linalg.eigh(gram)
        positive = eig > max(eig[-1], 1.) * 1e-9
        rank = int(positive.sum())
        null = vec[:, ~positive]
        null_loading = np.linalg.norm(null, axis=1)
        source_sum_residual = np.linalg.norm(x.sum(axis=1)) / max(np.linalg.norm(x), 1e-12)
        inverse = np.linalg.pinv(gram, rcond=1e-9, hermitian=True)
        vif = np.diag(inverse) * np.diag(gram)
        identified = ((rank == k) & (vif <= study["maximum_vif"])
                      & (unique_days >= study["minimum_unique_source_days"])
                      & (distinct_blocks >= study["minimum_unique_source_blocks"]))
        sufficient = (identified & (event_blocks >= rules["min_clusters"])
                      & (len(rows) - source_days >= rules["min_control_days"])
                      & (len(rows) > len(strata) + k + z.shape[1] + 5))
        # Source coefficients are on their original binary scale. The penalty is
        # calibrated in equivalent event-days and does not shrink nuisance terms.
        ridge_inverse = np.linalg.inv(gram + study["ridge_penalty_event_equivalents"] * np.eye(k))
        result = pd.DataFrame({"pair": sources * data.size + b, "n_events": source_days,
                               "raw_n_events": source_days, "n_controls": len(rows) - source_days,
                               "clusters": event_blocks, "model_blocks": g, "unique_source_days": unique_days,
                               "unique_source_blocks": distinct_blocks, "vif": vif, "rank": rank,
                               "source_columns": k, "identified": identified, "rank_deficient": rank != k,
                               "nullspace_loading": null_loading,
                               "source_sum_relative_residual": source_sum_residual,
                               "unmodeled_shock_days": np.count_nonzero(remaining_count)})
        for label, inv in (("ols", inverse), ("ridge", ridge_inverse)):
            beta = inv @ x.T @ y
            scores = np.zeros((g, k))
            np.add.at(scores, block_id, x * (y - x @ beta)[:, None])
            scores -= scores.mean(axis=0)
            scores = (scores @ inv) * np.sqrt(g / (g - 1)) if g > 1 else np.full((g, k), np.nan)
            se = np.linalg.norm(scores, axis=0)
            inference = sufficient & np.isfinite(se) & (se > 0)
            df = np.maximum(event_blocks - 1, 1)
            critical = stats.t.isf(study["alpha"] / 2, df)
            result[f"{label}_effect"] = np.where(identified, beta, np.nan)
            result[f"{label}_se"] = np.where(inference, se, np.nan)
            result[f"{label}_p_value"] = np.where(
                inference, 2 * stats.t.sf(np.abs(beta / np.where(se > 0, se, np.nan)), df), np.nan)
            result[f"{label}_ci_low"] = np.where(inference, beta - critical * se, np.nan)
            result[f"{label}_ci_high"] = np.where(inference, beta + critical * se, np.nan)
            loading = inv @ x.T @ common
            result[f"{label}_count_loading"] = np.where(inference, loading[:, 0], np.nan)
            result[f"{label}_shock_day_loading"] = np.where(inference, loading[:, 1], np.nan)
            if source_filter is not None and label == "ols" and k > 1:
                # In a rank-deficient design, a contrast can still be estimated if
                # its weights are orthogonal to every null-space direction.
                factor = k / (k - 1)
                contrast_load = np.linalg.norm(factor * (null - null.mean(axis=0)), axis=1)
                viable = (contrast_load < 1e-7) & (event_blocks >= rules["min_clusters"])
                contrast = factor * (beta - beta.mean())
                contrast_se = np.linalg.norm(factor * (scores - scores.mean(axis=1, keepdims=True)), axis=0)
                viable &= np.isfinite(contrast_se) & (contrast_se > 0)
                result["relative_nullspace_loading"] = contrast_load
                result["relative_effect"] = np.where(viable, contrast, np.nan)
                result["relative_se"] = np.where(viable, contrast_se, np.nan)
                result["relative_p"] = np.where(viable, 2 * stats.t.sf(np.abs(contrast / contrast_se), df), np.nan)
            if keep_scores:
                ids = result.pair.to_numpy()[inference]
                influence.append((label, ids, blocks, scores[:, inference].T,
                                  (inv @ gram)[np.ix_(inference, inference)]))
        output.append(result)
    return pd.concat(output, ignore_index=True).set_index("pair"), influence


def separate_joint(result, method):
    fields = ["effect", "se", "p_value", "ci_low", "ci_high"]
    mapping = {f"{method}_{f}": f for f in fields}
    return result[["n_events", "raw_n_events", "n_controls", "clusters", *mapping]].rename(columns=mapping)


def calibration(errors, se, df, pair, outcomes, policy, *, ridge=None, prior=None, seed=None):
    """Simulate mixed null/signal families from shared calendar block perturbations."""
    alpha = policy["alpha"]
    draws, n = errors.shape
    if not n:
        return []
    _, i = np.unique(pair, return_inverse=True)
    rng = np.random.default_rng(policy["random_seed"] if seed is None else seed)
    selected = np.zeros((draws, i.max() + 1))
    for row in selected:
        ids = rng.choice(len(row), max(1, len(row) // 10), replace=False)
        row[ids] = rng.choice((-1, 1), size=len(ids))
    critical = stats.t.isf(alpha / 2, df)
    masks = {name: outcomes == name for name in np.unique(outcomes)}
    daily = np.isin(outcomes, OUTCOMES[:3])
    families = [f for f in (daily, ~daily) if f.any()]
    rows = []
    for bp in policy["effect_bp"]:
        truth = selected[:, i] * (bp / 1e4)
        inject = truth.copy()
        if ridge is not None:
            for cols, influence in ridge:
                inject[:, cols] = truth[:, cols] @ influence.T
        estimate = errors + inject
        p = 2 * stats.t.sf(np.abs(estimate / se), df)
        bounds = critical * se
        if prior is not None:
            estimate, posterior_sd = posterior(estimate, se**2, prior)
            bounds = 1.96 * posterior_sd
        signal = truth != 0
        lo, hi = estimate - bounds, estimate + bounds
        for family in families:
            m = family.sum()
            family_label = "daily" if np.all(daily[family]) else "car"
            threshold = alpha / (m * (special.digamma(m + 1) + np.euler_gamma))
            by = adjust(p[:, family], "BY") <= alpha
            bh = adjust(p[:, family], "BH") <= alpha
            for label, mask in {**masks, f"family_{family_label}": family}.items():
                if not np.any(mask) or np.any(mask & ~family):
                    continue
                index = mask[family]
                true = signal[:, mask]
                null = ~true
                pp = p[:, mask]
                nominal = pp <= alpha
                reject_by, reject_bh = by[:, index], bh[:, index]
                count_null = null.sum()
                count_signal = true.sum()

                def fdr(reject):
                    return np.mean((reject & null).sum(axis=1) / np.maximum(1, reject.sum(axis=1)))

                def power(reject):
                    return (reject & true).sum() / count_signal if count_signal else np.nan

                rows.append(dict(outcome=label, effect_bp=bp, pairs=int(mask.sum()), draws=draws,
                                 nominal_power=power(nominal), by_power=power(reject_by), bh_power=power(reject_bh),
                                 sparse_by_power=power(pp <= threshold), by_fdr=fdr(reject_by), bh_fdr=fdr(reject_bh),
                                 by_any_rejection=reject_by.any(axis=1).mean(), bh_any_rejection=reject_bh.any(axis=1).mean(),
                                 nominal_null_rejection=(nominal & null).sum() / count_null if count_null else np.nan,
                                 coverage=np.mean((lo[:, mask] <= truth[:, mask]) & (hi[:, mask] >= truth[:, mask])),
                                 rmse_bp=np.sqrt(np.mean((estimate[:, mask] - truth[:, mask])**2)) * 1e4,
                                 signal_rmse_bp=np.sqrt(np.mean((estimate[:, mask][true] - truth[:, mask][true])**2)) * 1e4
                                 if count_signal else np.nan))
    return rows
