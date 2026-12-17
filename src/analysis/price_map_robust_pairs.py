"""STEP 13 directed pair maps, matched quiet-date placebos, and design power."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special, stats

from .map_pilot_contagion import adjust_by
from .price_map_edges import STATUSES


LAGS = (1, 2, 3)
KEY = ["pair", "lag"]
OUTCOMES = {"AR1": 1, "AR2": 2, "AR3": 3, "CAR3": 0, "PRE1": -1, "AR1_clipped": -2}
PLACEBO_SPECS = ("raw", "market", "e2_b", "e2_ab", "e2_all", "E3")
LEGACY_SPECS = ("E0", "E1", "E2", "E3")


@dataclass
class PairPanel:
    """Numerical issuer/date keys shared by the pair estimators and placebo draws."""

    panel: pd.DataFrame
    issuer: np.ndarray
    names: np.ndarray
    day: np.ndarray
    group: np.ndarray
    dates: pd.Series
    eligible: np.ndarray
    b_ready: np.ndarray

    @classmethod
    def from_frame(cls, panel):
        issuer, names = pd.factorize(panel["corp_code"], sort=True)
        by_day = panel[["pos", "dt"]].drop_duplicates().set_index("pos")["dt"]
        if issuer.min() < 0 or not by_day.index.is_unique or by_day.duplicated().any():
            raise ValueError("Pair panel requires nonmissing issuers and one date per calendar position")
        group = pd.factorize(panel["group"], sort=True)[0]
        eligible = panel["bottom_10"].fillna(False).to_numpy(bool) & (group >= 0)
        current = ["market_index_return", "native", "prior_own"]
        b_ready = (np.isfinite(panel[current].to_numpy(float)).all(axis=1)
                   if all(name in panel for name in current) else np.ones(len(panel), bool))
        return cls(panel, issuer, np.asarray(names), panel["pos"].to_numpy(int), group, by_day, eligible, b_ready)

    @property
    def size(self):
        return len(self.names)

    def flags(self, tail):
        return (self.panel[f"a_top{tail}"].to_numpy(bool) & self.eligible,
                self.panel[f"k_top{tail}"].to_numpy(int))

    def scope(self, years, *, extension=False):
        first = 2014 if extension else 2018
        if not (first <= years[0] <= years[1] <= 2023):
            raise ValueError(f"Pair map window must lie in {first}–2023: {years}")
        window = self.dates[self.dates.dt.year.between(*years)]
        # Use a common T+3 support at every split; no T+1-only sample at a calendar cutoff.
        eligible = self.eligible & (self.day >= window.index.min()) & (self.day <= window.index.max() - 3)
        if extension:
            fit_start = self.dates[self.dates.dt.year.ge(2018)].index.min()
            eligible &= (self.day >= fit_start) | self.panel["extended_ready"].to_numpy(bool)
        return eligible

    def response(self, tail, outcome, clipping):
        lag = OUTCOMES[outcome]
        if lag > 0:
            column = f"ar_E3_{lag}" if tail == 5 else f"ar_tail{tail}_{lag}"
            return self.panel[column].to_numpy(float)
        if lag == 0:
            return self.panel["car_E3_3"].to_numpy(float) if tail == 5 else sum(
                self.response(tail, f"AR{h}", clipping) for h in LAGS
            )
        if lag == -1:
            return self.panel["pre_E3_1"].to_numpy(float)
        return np.clip(self.response(tail, "AR1", clipping), -clipping, clipping)


def _event_pairs(data, scope, a, n_a, *, single):
    b = scope & data.b_ready & ~a
    if single:
        a = a & (n_a == 1)
    left = pd.DataFrame({"day": data.day[scope & a], "group": data.group[scope & a],
                         "a": data.issuer[scope & a], "a_row": np.flatnonzero(scope & a)})
    right = pd.DataFrame({"day": data.day[b], "group": data.group[b], "b": data.issuer[b],
                          "b_row": np.flatnonzero(b)})
    pairs = left.merge(right, on=["day", "group"], how="inner")
    pairs["pair"] = pairs["a"] * data.size + pairs["b"]
    return pairs


def _b_control_cells(data, quiet, values, block):
    mask = quiet & np.isfinite(values)
    cells = pd.DataFrame({"b": data.issuer[mask], "group": data.group[mask],
                          "block": data.day[mask] // block, "v": values[mask]})
    by_block = cells.groupby(["b", "group", "block"], sort=False).v.agg(n="size", total="sum").reset_index()
    totals = by_block.groupby(["b", "group"], sort=False)[["n", "total"]].sum()
    totals["control_mean"] = totals["total"] / totals["n"]
    return by_block, totals


def _estimate(data, events, quiet, values, config, *, keep_scores=False, minimum=None):
    """Same-B control mean within native group; a common date block carries both sample scores."""
    block = config["block_sessions"]
    min_events = config["min_events"] if minimum is None else minimum
    by_block, means = _b_control_cells(data, quiet, values, block)
    frame = events[["pair", "b", "group", "day", "b_row"]].copy()
    frame["response"] = values[frame.pop("b_row").to_numpy()]
    frame = frame[np.isfinite(frame["response"])].join(means[["n", "control_mean"]], on=["b", "group"])
    frame["delta"] = frame["response"] - frame["control_mean"]
    raw_n = frame.groupby("pair", sort=False).size()
    frame = frame.loc[frame["delta"].notna()].copy()
    frame["block"] = frame["day"] // block
    grouped = frame.groupby("pair", sort=False)
    result = grouped.agg(n_events=("delta", "size"), effect=("delta", "mean"), clusters=("block", "nunique"))
    result["raw_n_events"] = raw_n

    cohort = frame.groupby(["pair", "b", "group"], sort=False).size().rename("n_event_bg").reset_index()
    cohort = cohort.join(means[["n", "control_mean"]], on=["b", "group"])
    result["n_controls"] = cohort.groupby("pair", sort=False)["n"].sum()
    result = result.reindex(raw_n.index)
    result["raw_n_events"] = raw_n
    supported = result.index[(result["n_events"] >= min_events)
                             & (result["clusters"] >= config["min_clusters"])
                             & (result["n_controls"] >= config["min_control_days"])]
    result[["se", "p_value", "ci_low", "ci_high"]] = np.nan
    if len(supported) == 0:
        return result, None

    e = frame.loc[frame["pair"].isin(supported), ["pair", "block", "delta"]]
    e = e.join(result["effect"], on="pair")
    e["u"] = e["delta"] - e["effect"]
    scores = e.groupby(["pair", "block"], sort=False).u.agg(event_score="sum", count="size")
    c = cohort.loc[cohort["pair"].isin(supported)].merge(by_block, on=["b", "group"], suffixes=("_bg", "_block"))
    c["u"] = (c["total"] - c["n_block"] * c["control_mean"]) * c["n_event_bg"] / c["n_bg"]
    control_scores = c.groupby(["pair", "block"], sort=False).u.sum()
    scores = scores.join(control_scores.rename("control_score"), how="outer").fillna(0)
    scores["score"] = scores.pop("event_score") - scores.pop("control_score")
    squares = (scores["score"] ** 2).groupby(level="pair").sum()
    part = result.loc[supported]
    g = part["clusters"]
    se = np.sqrt((g / (g - 1)) * squares.reindex(supported)) / part["n_events"]
    se = se.where(se > 0)
    crit = stats.t.ppf(1 - config["alpha"] / 2, g - 1)
    result.loc[supported, "se"] = se
    result.loc[supported, "p_value"] = 2 * stats.t.sf(np.abs(part["effect"] / se), g - 1)
    result.loc[supported, "ci_low"] = part["effect"] - crit * se
    result.loc[supported, "ci_high"] = part["effect"] + crit * se
    return result, scores if keep_scores else None


def _estimate_window(data, config, years, tail, outcomes, *, fit=False, full_status=False, extension=False):
    scope = data.scope(years, extension=extension)
    a, n_a = data.flags(tail)
    pairs = _event_pairs(data, scope, a, n_a, single=True)
    quiet = scope & data.b_ready & (n_a == 0)
    clipping = config["extreme_abs_daily_return"]
    if full_status:
        universe = pd.Index(_event_pairs(data, scope, a, n_a, single=False)["pair"].unique(), name="pair")
        single_candidates = pd.Index(pairs["pair"].unique())
    tables, score_tables = [], {}
    minimum = config["min_events"] if fit else config.get("holdout_min_events", 5)
    for outcome in outcomes:
        values = data.response(tail, outcome, clipping)
        keep_scores = fit and full_status and tail == 5 and outcome in {"AR1", "AR2", "AR3"}
        out, scores = _estimate(data, pairs, quiet, values, config, keep_scores=keep_scores, minimum=minimum)
        if full_status:
            out = out.reindex(universe)
            # A genuine single event with an unavailable response is distinct from joint-A-only pairs.
            out["single_a_candidate"] = out.index.isin(single_candidates)
        if scores is not None:
            score_tables[outcome] = scores
        tables.append(out.assign(lag=OUTCOMES[outcome], outcome=outcome).reset_index())
    return pd.concat(tables, ignore_index=True), score_tables, pairs


def _classify(fit, validation, config):
    fit = fit.merge(validation[[*KEY, "effect", "p_value", "n_events"]], on=KEY, how="left",
                    suffixes=("", "_validation"), validate="one_to_one")
    alpha = config["alpha"]
    fit["q_value"] = np.nan
    fit["family"] = np.where(fit["lag"].isin(LAGS), "daily_three_lags", "sensitivity_" + fit["outcome"])
    for _, family in fit.loc[fit["p_value"].notna()].groupby("family"):
        fit.loc[family.index, "q_value"] = adjust_by(family["p_value"])
    same = np.sign(fit["effect"]) == np.sign(fit["effect_validation"])
    fit["same_sign"] = same.where(fit["effect_validation"].notna())
    fit["validation_one_sided_p"] = np.where(same, fit["p_value_validation"] / 2, 1 - fit["p_value_validation"] / 2)
    consistent = fit["validation_one_sided_p"].le(alpha) & fit["n_events_validation"].ge(
        config.get("holdout_min_events", 5))
    confirmed = fit["q_value"].le(alpha) & consistent & fit["n_events"].ge(config["edge_confirm_min_events"])
    fit["status"] = np.select(
        [~fit["single_a_candidate"], fit["p_value"].isna(), confirmed, fit["p_value"].le(alpha)],
        ["not_evaluated", "insufficient_data", "confirmed", "exploratory"], default="no_evidence")
    return fit


def _comparison(left, right, alpha, *, right_is_validation):
    joined = left.merge(right, on=KEY, suffixes=("_left", "_right"), how="inner")
    common = joined["p_value_left"].notna() & joined["p_value_right"].notna()
    both = joined.loc[common]
    nominated = both["p_value_left"].le(alpha)
    l_set = pd.MultiIndex.from_frame(left.loc[left["p_value"].le(alpha), KEY])
    r_set = pd.MultiIndex.from_frame(right.loc[right["p_value"].le(alpha), KEY])
    overlap = len(l_set.intersection(r_set))
    union = len(l_set.union(r_set))
    signs = (np.sign(both["effect_left"]) == np.sign(both["effect_right"]))
    return {"joint_testable": len(both), "joint_of_left_nominal": int(nominated.sum()),
            "left_testable": int(left["p_value"].notna().sum()), "right_testable": int(right["p_value"].notna().sum()),
            "left_nominal": len(l_set), "right_nominal": len(r_set), "nominal_overlap": overlap,
            "jaccard": overlap / union if union else np.nan,
            "joint_jaccard": ((both["p_value_right"].le(alpha) & nominated).sum()
                              / (both["p_value_right"].le(alpha) | nominated).sum()
                              if (both["p_value_right"].le(alpha) | nominated).any() else np.nan),
            "sign_agreement": signs.mean(), "sign_agreement_left_nominal": signs[nominated].mean(),
            "pearson": both["effect_left"].corr(both["effect_right"]) if len(both) > 1 else np.nan,
            "spearman": both["effect_left"].rank().corr(both["effect_right"].rank()) if len(both) > 1 else np.nan,
            "left_median_effect": both["effect_left"].median(), "right_median_effect": both["effect_right"].median(),
            "validation_directional_p_share": (np.where(signs[nominated], both.loc[nominated, "p_value_right"] / 2,
                                                        1 - both.loc[nominated, "p_value_right"] / 2) <= alpha).mean()
            if right_is_validation and nominated.any() else np.nan}


def _map_summary(fit, tail, alpha):
    rows = []
    for outcome, one in fit.groupby("outcome", sort=False):
        qualified = one[one["p_value"].notna()]
        ci_half = (qualified["ci_high"] - qualified["ci_low"]) / 2
        adopted = one[one["status"].isin(["confirmed", "exploratory"])]
        counts = one["status"].value_counts()
        for status in STATUSES:
            rows.append({"check": "status", "tail_pct": tail, "outcome": outcome, "status": status,
                         "pair_lags": int(counts.get(status, 0)), "status_share": counts.get(status, 0) / len(one)})
        rows.append({"check": "map", "tail_pct": tail, "outcome": outcome, "testable": len(qualified),
                     "candidate_pairs": len(one), "nominal": len(adopted), "positive_share": adopted["effect"].gt(0).mean(),
                     "median_effect": qualified["effect"].median(), "median_absolute_effect": qualified["effect"].abs().median(),
                     "median_ci_half_width": ci_half.median(),
                     "median_ci_low": qualified["ci_low"].median(), "median_ci_high": qualified["ci_high"].median(),
                     "median_se": qualified["se"].median(), "median_event_n": qualified["n_events"].median()})
    daily = fit[fit["lag"].isin(LAGS)]
    adopted = daily[daily["status"].isin(["confirmed", "exploratory"])]
    rows.append({"check": "map", "tail_pct": tail, "outcome": "any_daily_lag",
                 "testable": daily.loc[daily["p_value"].notna(), "pair"].nunique(),
                 "candidate_pairs": daily["pair"].nunique(), "nominal": adopted["pair"].nunique(),
                 "positive_share": adopted["effect"].gt(0).mean(), "nominal_pair_lags": len(adopted),
                 "by_pair_lags": int(daily["q_value"].le(alpha).sum())})
    return rows


def _baseline_keys(data, baseline):
    if baseline is None:
        return None
    ids = pd.Index(data.names).astype(str)
    out = baseline.copy()
    src = ids.get_indexer(out["src_id"].str.removeprefix("DART:"))
    dst = ids.get_indexer(out["dst_id"].str.removeprefix("DART:"))
    take = (src >= 0) & (dst >= 0) & out["lag"].isin(LAGS).to_numpy()
    out = out.loc[take].assign(pair=src[take] * data.size + dst[take])
    out["p_value"] = out["p_value"].where(out["validation_status"].isin(["confirmed", "exploratory", "no_evidence"]))
    return out


def _mde_multiplier(df, alpha):
    """80% two-sided noncentral-t power with a fixed standard error."""
    degrees, indexes = np.unique(np.asarray(df), return_inverse=True)
    critical = stats.t.isf(alpha / 2, degrees)
    low = np.zeros(len(degrees))
    high = 2 * (critical + 2)
    for _ in range(30):
        midpoint = (low + high) / 2
        power = stats.nct.sf(critical, degrees, midpoint) + stats.nct.cdf(-critical, degrees, midpoint)
        low = np.where(power < .8, midpoint, low)
        high = np.where(power < .8, high, midpoint)
    return ((low + high) / 2)[indexes]


def _resample_blocks(scores, pairs, blocks, weights):
    """Centered nonparametric bootstrap of jointly estimated calendar block scores."""
    x = scores["score"].unstack(fill_value=0).reindex(index=pairs, columns=blocks, fill_value=0)
    n = scores["count"].unstack(fill_value=0).reindex(index=pairs, columns=blocks, fill_value=0)
    x = x.fillna(0).to_numpy(float).T
    n = n.fillna(0).to_numpy(float).T
    size = weights @ n
    active = weights @ (n > 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = (weights @ x) / size
        square = ((weights @ (x * x)) - 2 * shift * (weights @ (x * n))
                  + shift**2 * (weights @ (n * n))).clip(min=0)
        se = np.sqrt(square * active / (active - 1)) / size
    usable = (active > 1) & (se > 0) & np.isfinite(se)
    return np.where(usable, shift, np.nan), np.where(usable, se, np.nan), active - 1


def _power(data, fit, score_tables, config):
    alpha = config["alpha"]
    family = fit.loc[fit["lag"].isin(LAGS) & fit["p_value"].notna()]
    if family.empty:
        return pd.DataFrame()
    m = len(family)
    sparse_alpha = alpha / (m * (special.digamma(m + 1) + np.euler_gamma))
    block = config["block_sessions"]
    scope = data.scope(config["fit_years"])
    blocks = np.unique(data.day[scope] // block)
    rng = np.random.default_rng(config["random_seed"] + 27)
    weights = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)),
                              size=config["bootstrap_draws"]).astype(float)
    rows = []
    for outcome, scores in score_tables.items():
        group = family.loc[family["outcome"].eq(outcome)].set_index("pair")
        if group.empty:
            continue
        df = group["clusters"] - 1
        shift, se, boot_df = _resample_blocks(scores, group.index, blocks, weights)
        group["mde_80_nominal_bp"] = _mde_multiplier(df, alpha) * group["se"] * 1e4
        group["mde_80_sparse_by_bp"] = _mde_multiplier(df, sparse_alpha) * group["se"] * 1e4
        size_bins = pd.cut(group["n_events"], [9, 19, 29, np.inf], labels=["10–19", "20–29", "30+"])
        actual_stat = (group["effect"].abs() / group["se"]).to_numpy()
        boot_t = np.abs(shift / se)
        # Monte Carlo p-values with a plus-one numerator. They are a nominal diagnostic
        # because their resolution cannot reach the very small BY first-rank cutoff.
        usable = np.isfinite(boot_t)
        empirical_p = ((boot_t >= actual_stat).sum(axis=0) + 1) / (usable.sum(axis=0) + 1)
        critical_nominal = stats.t.isf(alpha / 2, np.maximum(boot_df, 1))
        critical_sparse = stats.t.isf(sparse_alpha / 2, np.maximum(boot_df, 1))
        for label in ("all", *size_bins.cat.categories):
            mask = np.ones(len(group), bool) if label == "all" else size_bins.eq(label).to_numpy()
            sample = group.loc[mask]
            if sample.empty:
                continue
            base = {"outcome": outcome, "event_bin": label, "pairs": len(sample), "family_pair_lags": m,
                    "median_events": sample["n_events"].median(), "median_event_blocks": sample["clusters"].median(),
                    "median_se_bp": sample["se"].median() * 1e4,
                    "median_mde_80_nominal_bp": sample["mde_80_nominal_bp"].median(),
                    "median_mde_80_sparse_by_bp": sample["mde_80_sparse_by_bp"].median(),
                    "mde_80_nominal_p10_bp": sample["mde_80_nominal_bp"].quantile(.1),
                    "mde_80_nominal_p90_bp": sample["mde_80_nominal_bp"].quantile(.9),
                    "real_nominal_share_cr1": sample["p_value"].le(alpha).mean(),
                    "real_nominal_share_block_resample": (empirical_p[mask] <= alpha).mean(),
                    "bootstrap_draws": len(weights), "bootstrap_usable_share": usable[:, mask].mean(),
                    "sparse_by_first_rank_alpha": sparse_alpha}
            for bp in config["injected_effect_bp"]:
                test = np.abs((shift[:, mask] + bp / 1e4) / se[:, mask])
                compared = np.isfinite(test)
                denom = compared.sum(axis=1)
                if not np.any(denom):
                    continue
                hit_nominal = np.divide((test >= critical_nominal[:, mask]).sum(axis=1), denom,
                                        where=denom > 0, out=np.full(len(denom), np.nan))
                hit_sparse = np.divide((test >= critical_sparse[:, mask]).sum(axis=1), denom,
                                       where=denom > 0, out=np.full(len(denom), np.nan))
                rows.append({**base, "injected_bp": bp, "nominal_rejection_share": np.nanmean(hit_nominal),
                             "sparse_by_rejection_share": np.nanmean(hit_sparse),
                             "nominal_mcse": np.nanstd(hit_nominal, ddof=1) / np.sqrt(np.isfinite(hit_nominal).sum()),
                             "sparse_by_mcse": np.nanstd(hit_sparse, ddof=1) / np.sqrt(np.isfinite(hit_sparse).sum())})
    return pd.DataFrame(rows)


def _b_only_peers(data, lookup, b_rows, days):
    """Restore the legacy dated leave-B-out benchmark on any threshold's quiet day."""
    panel = data.panel
    stride = int(data.group.max() + 1)
    key = data.day * stride + data.group
    counts = np.full((data.day.max() + 1) * stride, np.nan)
    base_n = panel["nn_1"].to_numpy(float)
    donor = (data.group >= 0) & np.isfinite(base_n)
    counts[key[donor]] = base_n[donor]
    # The stored count excludes the normal top-5% A set. Restore their finite
    # benchmark observations, including where the target B itself was in that set.
    excluded = panel["a_top5"].to_numpy(bool) & np.isfinite(panel["xlead_1"].to_numpy())
    np.add.at(counts, key[excluded], 1)
    restored = counts[key[b_rows]]
    future = lookup[data.issuer[b_rows], days + 1]
    native = panel["native"].to_numpy(float)
    same_group = (future >= 0) & (data.group[future] == data.group[b_rows])
    return np.where(same_group, restored * native[future], np.nan), restored


def _quiet_pool(data, strata, scope, a, n_a, quarters, config, tail, lags, receiver_mask=None):
    """Candidate dates matching both issuer IDs, quarter, group, and observed B responses."""
    days = np.unique(data.day[scope])
    table = pd.DataFrame({"day": days, "quarter": quarters[days]})
    grid = strata.reset_index(names="stratum").merge(table, on="quarter", how="inner")
    lookup = np.full((data.size, int(data.day.max()) + 1), -1, dtype=np.int32)
    lookup[data.issuer, data.day] = np.arange(len(data.panel), dtype=np.int32)
    day = grid["day"].to_numpy()
    ar = lookup[grid["a"], day]
    br = lookup[grid["b"], day]
    close = np.zeros(lookup.shape, dtype=bool)
    for offset in range(-3, 4):
        close[data.issuer[a], np.clip(data.day[a] + offset, 0, close.shape[1] - 1)] = True
    group = grid["group"].to_numpy()
    valid = ((ar >= 0) & (br >= 0) & scope[ar] & scope[br]
             & (data.group[ar] == group) & (data.group[br] == group)
             & (n_a[ar] == 0) & ~close[grid["a"].to_numpy(), day]
             & data.panel["signal_evaluable"].to_numpy(bool)[ar] & data.b_ready[br])
    if receiver_mask is not None:
        valid &= receiver_mask[br]
    grid = grid.loc[valid, ["day", "stratum"]].copy()
    ar, br = ar[valid], br[valid]
    beta = data.panel["bi3"].to_numpy(float)[br]
    for lag in lags:
        if tail == 5:
            sx = data.panel[f"sx_{lag}"].to_numpy(float)[br]
            nn = data.panel[f"nn_{lag}"].to_numpy(float)[br]
        else:
            sx, nn = _b_only_peers(data, lookup, br, grid["day"].to_numpy())
        xa = data.panel[f"xlead_{lag}"].to_numpy(float)[ar]
        has_a = np.isfinite(xa)
        remain = nn - has_a
        with np.errstate(divide="ignore", invalid="ignore"):
            amended = (sx - np.where(has_a, xa, 0.0)) / remain
            benchmark_change = sx / nn - amended
        return_column = f"ar_E3_{lag}" if tail == 5 else f"ar_tail{tail}_{lag}"
        y = data.panel[return_column].to_numpy(float)[br] + beta * benchmark_change
        grid[f"ar{lag}"] = np.where(remain >= 1, y, np.nan)
        if tail == 5 and lag == 1 and config.get("event_type") == "down":
            adjusted = {name: data.panel[f"ar_{name}_{lag}"].to_numpy(float)[br] for name in LEGACY_SPECS[:-1]}
            grid["E0"] = np.where(remain >= 1, adjusted["E0"] + benchmark_change, np.nan)
            grid["E1"] = np.where(remain >= 1, adjusted["E1"], np.nan)
            grid["E2"] = np.where(remain >= 1, adjusted["E2"]
                                  + data.panel["bi2"].to_numpy(float)[br] * benchmark_change, np.nan)
            grid["E3"] = grid[f"ar{lag}"]
        if tail == 5 and lag == 1 and all(x in data.panel for x in ("raw_1", "market_1", "e2_b_1", "bi2")):
            for spec in ("raw", "market", "e2_b"):
                grid[spec] = data.panel[f"{spec}_1"].to_numpy(float)[br]
            adj = grid["e2_b"] + data.panel["bi2"].to_numpy(float)[br] * benchmark_change
            grid["e2_ab"] = adj.where(remain >= config["min_industry_peers"])
            grid["e2_all"] = grid["e2_ab"]
            grid["E3"] = grid["ar1"]
    return grid.dropna(subset=[f"ar{lag}" for lag in lags]).sort_values("stratum", ignore_index=True)


def _matched_test(pair, block, value, m, alpha, minimum, min_clusters):
    """Conditional t diagnostic on fixed matched quiet-date reference pools."""
    n = np.bincount(pair, minlength=m)
    total = np.bincount(pair, weights=value, minlength=m)
    n_block = block.max() + 1
    buckets = pair * n_block + block
    groups = np.bincount(buckets, minlength=m * n_block).reshape(m, n_block)
    by_block = np.bincount(buckets, weights=value, minlength=m * n_block).reshape(m, n_block)
    g = (groups > 0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        effect = total / n
        scores = by_block - effect[:, None] * groups
        se = np.sqrt((scores**2).sum(axis=1) * g / (g - 1)) / n
    valid = (n >= minimum) & (g >= min_clusters) & np.isfinite(se) & (se > 0)
    p = np.where(valid, 2 * stats.t.sf(np.abs(effect / np.where(se > 0, se, np.nan)), g - 1), np.nan)
    nominal = p <= alpha
    pooled = value.mean()
    date_scores = by_block.sum(axis=0) - pooled * groups.sum(axis=0)
    g_total = np.count_nonzero(groups.sum(axis=0))
    pooled_se = np.linalg.norm(date_scores) * np.sqrt(g_total / (g_total - 1)) / len(value) if g_total > 1 else np.nan
    return {"testable": int(valid.sum()), "nominal": int(nominal.sum()),
            "nominal_share": nominal.sum() / valid.sum() if valid.any() else np.nan,
            "negative_nominal_share": (effect[nominal] < 0).mean() if nominal.any() else np.nan,
            "median_effect": np.median(effect[valid]) if valid.any() else np.nan,
            "median_se": np.median(se[valid]) if valid.any() else np.nan,
            "pooled_effect": pooled, "pooled_conditional_se": pooled_se}


def _placebo(data, fit, pairs, config, *, tail=5, lags=None, receiver_mask=None):
    scope = data.scope(config["fit_years"])
    a, k = data.flags(tail)
    lags = (LAGS if tail == 5 else (1,)) if lags is None else lags
    qualified = fit.loc[fit["lag"].isin(lags) & fit["p_value"].notna(), "pair"].unique()
    real = pairs.loc[pairs["pair"].isin(qualified)].copy()
    quarter = np.full(data.day.max() + 1, -1, dtype=int)
    quarter[data.dates.index.to_numpy()] = (data.dates.dt.year * 4 + data.dates.dt.quarter).to_numpy()
    real["quarter"] = quarter[real["day"].to_numpy()]
    y_cols = [f"ar{lag}" for lag in lags]
    for lag, label in zip(lags, y_cols):
        column = f"ar_E3_{lag}" if tail == 5 else f"ar_tail{tail}_{lag}"
        real[label] = data.panel[column].to_numpy(float)[real["b_row"].to_numpy()]
    real = real.dropna(subset=y_cols)
    attrs = {"broad_pairs": len(qualified), "broad_complete_pair_days": len(real), "tail_pct": tail,
             "scope": "E3_daily_and_CAR3" if lags == LAGS else ("E3_T1" if tail == 5 else "E3_tail_sensitivity_T1")}
    if real.empty:
        return pd.DataFrame([dict(sample="coverage", **attrs, matched_pairs=0, matched_pair_days=0)])
    keys = ["pair", "a", "b", "group", "quarter"]
    strata = real.groupby(keys, sort=False).size().rename("n_real").reset_index()
    real = real.merge(strata.reset_index(names="stratum")[[*keys, "stratum"]], on=keys, validate="many_to_one")
    pool = _quiet_pool(data, strata, scope, a, k, quarter, config, tail, lags, receiver_mask=receiver_mask)
    primary = _matched_runs(data, strata, real, pool, y_cols, config, attrs, car=lags == LAGS)
    use_legacy = config.get("event_type") == "down"
    specs = LEGACY_SPECS if use_legacy else PLACEBO_SPECS
    if tail != 5 or not all(spec in pool for spec in specs):
        return primary

    b_rows = real["b_row"].to_numpy()
    for spec in specs:
        column = f"ar_{spec}_1" if use_legacy else {"e2_ab": "e2_all_1", "E3": "ar_E3_1"}.get(spec, f"{spec}_1")
        # Actual single-A E2 A/B exclusion equals the all-A exclusion.
        real[spec] = data.panel[column].to_numpy(float)[b_rows]
    real = real.dropna(subset=list(specs))
    pool = pool.dropna(subset=list(specs))
    secondary = _matched_runs(data, strata, real, pool, list(specs), config,
                              {**attrs, "scope": "common_spec_T1", "broad_complete_pair_days": len(real)}, car=False)
    return pd.concat([primary, secondary], ignore_index=True)


def _matched_runs(data, strata, real, pool, y_cols, config, attrs, *, car):
    n_real = np.bincount(real["stratum"].to_numpy(int), minlength=len(strata))
    n_pool = np.bincount(pool["stratum"].to_numpy(int), minlength=len(strata))
    stratum_ok = (n_real > 0) & (n_pool > n_real)
    attrs = dict(attrs, unsupported_strata=int(((n_real > 0) & ~stratum_ok).sum()))
    supported_controls = np.maximum(n_pool - n_real, 0)
    supported_controls[~stratum_ok] = 0
    enough = (strata.assign(controls=supported_controls)
              .groupby("pair")["controls"].sum().ge(config["min_control_days"]))
    stratum_ok &= strata["pair"].map(enough).to_numpy(bool)
    if not stratum_ok.any():
        return pd.DataFrame([dict(sample="coverage", **attrs, matched_pairs=0, matched_pair_days=0)])
    pool = pool.loc[stratum_ok[pool["stratum"]]].reset_index(drop=True)
    real = real.loc[stratum_ok[real["stratum"]]].reset_index(drop=True)
    means = pool.groupby("stratum")[y_cols].mean().reindex(strata.index).to_numpy()
    r_stratum = real["stratum"].to_numpy()
    c_stratum = pool["stratum"].to_numpy()
    c_day = pool["day"].to_numpy()
    ref = means[r_stratum]
    c_vals = pool[y_cols].to_numpy()
    r_vals = real[y_cols].to_numpy()
    pair_index = pd.Index(real["pair"].unique())
    pair_id = pair_index.get_indexer(strata["pair"])
    r_pair, c_pair = pair_id[r_stratum], pair_id[c_stratum]
    n_matched = len(pair_index)
    block_width = config["block_sessions"]
    offset = min(int(real["day"].min()), int(c_day.min())) // block_width
    r_block = real["day"].to_numpy() // block_width - offset
    c_block = c_day // block_width - offset
    attrs.update(matched_pairs=n_matched, matched_pair_days=len(real), candidate_quiet_pair_days=len(pool),
                 matched_pair_day_share=len(real) / attrs["broad_complete_pair_days"],
                 placebo_stratum="same AB + native group + quarter", min_control_days=config["min_control_days"])
    opts = (n_matched, config["alpha"], config["min_events"], config["min_clusters"])
    outcomes = [label.upper() for label in y_cols] + (["CAR3"] if car else [])

    def summarize(sample, draw, matched_pair, block, delta):
        tests = []
        if car:
            delta = np.column_stack([delta, delta.sum(axis=1)])
        for i, outcome in enumerate(outcomes):
            tests.append({**attrs, "sample": sample, "draw": draw, "outcome": outcome,
                          **_matched_test(matched_pair, block, delta[:, i], *opts)})
        return tests

    rows = summarize("real", 0, r_pair, r_block, r_vals - ref)
    starts = np.repeat(np.cumsum(n_pool[stratum_ok]) - n_pool[stratum_ok], n_pool[stratum_ok])
    ranks = np.arange(len(pool)) - starts
    rng = np.random.default_rng(config["random_seed"] + 13)
    for draw in range(1, config["placebo_draws"] + 1):
        # A given session gets the same priority across every AB stratum; calendar co-movement
        # is carried into the fake maps rather than sampling each pair independently.
        priority = rng.random(data.day.max() + 1)
        order = np.lexsort((priority[c_day], c_stratum))
        chosen = order[ranks < n_real[c_stratum[order]]]
        cs = c_stratum[chosen]
        # Reference is the same candidate pool less the pseudo-event subset itself.
        chosen_total = np.column_stack([np.bincount(cs, weights=c_vals[chosen, i], minlength=len(strata))
                                       for i in range(len(y_cols))])
        active = np.flatnonzero(stratum_ok)
        remaining_mean = means.copy()
        remaining_mean[active] = ((means[active] * n_pool[active, None] - chosen_total[active])
                                  / (n_pool - n_real)[active, None])
        placebo = summarize("placebo", draw, c_pair[chosen], c_block[chosen], c_vals[chosen] - remaining_mean[cs])
        paired_real = summarize("paired_real", draw, r_pair, r_block, r_vals - remaining_mean[r_stratum])
        for record, comparator in zip(placebo, paired_real):
            rows.append({**record, "paired_real_nominal": comparator["nominal"],
                         "paired_real_nominal_share": comparator["nominal_share"],
                         "paired_real_pooled_effect": comparator["pooled_effect"]})
    detail = pd.DataFrame(rows)
    summary = []
    for outcome, group in detail.groupby("outcome", sort=False):
        null = group.loc[group["sample"].eq("placebo")]
        compare = null[["nominal_share", "paired_real_nominal_share"]].dropna()
        rate = compare["nominal_share"]
        paired_gap = compare["paired_real_nominal_share"] - rate
        tail_n = int((paired_gap <= 0).sum())
        p_mc = (tail_n + 1) / (len(rate) + 1) if len(rate) else np.nan
        summary.append({**attrs, "sample": "monte_carlo_summary", "outcome": outcome, "draws": len(null),
                        "null_usable_draws": len(rate), "nominal": null["nominal"].mean(),
                        "testable": null["testable"].mean(), "nominal_share": rate.mean(),
                        "null_nominal_share_p025": rate.quantile(.025), "null_nominal_share_p975": rate.quantile(.975),
                        "null_nominal_share_mcse": rate.std() / np.sqrt(len(rate)) if len(rate) else np.nan,
                        "real_minus_null_nominal_share": paired_gap.mean(), "real_rank_mc_p": p_mc,
                        "pooled_effect": null["pooled_effect"].mean(),
                        "paired_real_pooled_effect": null["paired_real_pooled_effect"].mean(),
                        "paired_real_minus_null_pooled_mcse": (
                            (null["paired_real_pooled_effect"] - null["pooled_effect"]).std() / np.sqrt(len(null))
                            if len(null) else np.nan),
                        "real_rank_mcse": np.sqrt(p_mc * (1 - p_mc) / len(rate)) if len(rate) else np.nan})
    return pd.concat([pd.DataFrame(summary), detail], ignore_index=True)


def pair_analysis(panel, baseline_edges, config):
    """Return compact pair tables plus private firm-to-firm edge rows."""
    data = PairPanel.from_frame(panel)
    rows, maps = [], []
    daily = ["AR1", "AR2", "AR3"]
    baseline = _baseline_keys(data, baseline_edges)
    core_fit = core_scores = core_pairs = None
    matched_inputs = []
    for tail in config["thresholds"]:
        print(f"[STEP 13 robustness] Pair support and validation, top {tail}%", flush=True)
        outcomes = list(OUTCOMES) if tail == 5 else [*daily, "CAR3"]
        fit, scores, candidates = _estimate_window(data, config, config["fit_years"], tail, outcomes,
                                                   fit=True, full_status=True)
        validation, _, _ = _estimate_window(data, config, config["validation_years"], tail, outcomes)
        classified = _classify(fit, validation, config)
        rows.extend(_map_summary(classified, tail, config["alpha"]))
        for name in outcomes:
            f = fit.loc[fit["outcome"].eq(name)]
            v = validation.loc[validation["outcome"].eq(name)]
            rows.append({"check": "fit_vs_validation", "tail_pct": tail, "outcome": name,
                         **_comparison(f, v, config["alpha"], right_is_validation=True)})
            if tail == 5 and name in daily and baseline is not None:
                b = baseline.loc[baseline["lag"].eq(OUTCOMES[name])]
                rows.append({"check": "original_vs_robust", "tail_pct": tail, "outcome": name,
                             **_comparison(b, f, config["alpha"], right_is_validation=False)})
        maps.append(classified.assign(tail_pct=tail))
        matched_inputs.append((tail, fit.loc[fit["lag"].isin(LAGS) & fit["p_value"].notna(), KEY + ["p_value"]],
                               candidates))
        if tail == 5:
            core_fit, core_scores, core_pairs = classified, scores, candidates

    if core_fit is None:
        raise ValueError("Top 5% baseline is required for the robustness analysis")
    core_daily = core_fit.loc[core_fit["lag"].isin(LAGS)]
    rolling = {(tuple(config["fit_years"]), True): core_daily}
    for fold in config["rolling_folds"]:
        train, test = (fold["fit"], fold["validation"]) if isinstance(fold, dict) else fold
        for years, fit in ((train, True), (test, False)):
            key = (tuple(years), fit)
            if key not in rolling:
                rolling[key] = _estimate_window(data, config, key[0], 5, daily, fit=fit)[0]
        first, second = rolling[(tuple(train), True)], rolling[(tuple(test), False)]
        for outcome in daily:
            rows.append({"check": "rolling", "tail_pct": 5, "outcome": outcome,
                         "fit_years": "–".join(map(str, train)), "validation_years": "–".join(map(str, test)),
                         **_comparison(first.loc[first["outcome"].eq(outcome)], second.loc[second["outcome"].eq(outcome)],
                                       config["alpha"], right_is_validation=True)})

    primary = core_fit.loc[core_fit["outcome"].eq("AR1")]
    daily_counts = core_pairs.groupby("day").size()
    group_counts = core_pairs.groupby(["day", "group"]).size()
    rows.append({"check": "candidate_dependence", "tail_pct": 5, "outcome": "AR1",
                 "candidate_pairs": core_pairs["pair"].nunique(), "pair_days": len(core_pairs),
                 "unique_a_issuers": core_pairs["a"].nunique(), "unique_b_issuers": core_pairs["b"].nunique(),
                 "unique_calendar_days": len(daily_counts), "unique_native_group_days": len(group_counts),
                 "max_pair_days_per_calendar_day": daily_counts.max(), "max_pair_days_per_native_group_day": group_counts.max(),
                 "median_pair_days_per_calendar_day": daily_counts.median()})
    if "extended_ready" in panel:
        expanded_years = [config["candidate_extension_years"][0], config["fit_years"][1]]
        expanded, _, _ = _estimate_window(data, config, expanded_years, 5, ["AR1"], fit=True, extension=True)
        rows.append({"check": "primary_vs_early_extended_fit", "tail_pct": 5, "outcome": "AR1",
                     "fit_years": "–".join(map(str, config["fit_years"])), "comparison_years": "–".join(map(str, expanded_years)),
                     **_comparison(primary, expanded, config["alpha"], right_is_validation=False)})
    for other in ("PRE1", "AR1_clipped"):
        alternative = core_fit.loc[core_fit["outcome"].eq(other)].assign(lag=1)
        rows.append({"check": "ar1_vs_sensitivity", "tail_pct": 5, "outcome": other,
                     **_comparison(primary, alternative, config["alpha"], right_is_validation=False)})
    print("[STEP 13 robustness] Block-resampling power and matched quiet-date placebo", flush=True)
    power = _power(data, core_fit, core_scores, config)
    placebo = pd.concat([_placebo(data, fit, candidates, config, tail=tail)
                         for tail, fit, candidates in matched_inputs], ignore_index=True)
    edges = pd.concat(maps, ignore_index=True)
    keys = edges.pop("pair").to_numpy()
    edges.insert(0, "src_id", "DART:" + pd.Series(data.names[keys // data.size], dtype="string"))
    edges.insert(1, "dst_id", "DART:" + pd.Series(data.names[keys % data.size], dtype="string"))
    return {"map_stability": pd.DataFrame(rows), "power": power, "placebo": placebo, "pair_edges": edges}
