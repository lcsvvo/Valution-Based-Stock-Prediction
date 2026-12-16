"""STEP 13 directed A->B price-contagion edges, adoption status, out-of-period checks and auxiliary maps."""

import numpy as np
import pandas as pd
from scipy import stats

from .map_pilot_contagion import adjust_by
from .price_map_panel import HORIZONS
from .price_map_stats import (PAIR, expected_model_tests, fake_events, in_years, pair_days, placebo_returns,
                              real_returns)


STATUSES = ["confirmed", "exploratory", "no_evidence", "insufficient_data", "not_evaluated"]


def pair_estimates(panel, window, model, block, *, fake_rng=None, quiet_only=False, horizons=HORIZONS):
    """Lag-level edge statistics for one window; with fake_rng, the same on same-A placebo days."""
    single = pair_days(panel, window, single=True)
    every = pair_days(panel, window)
    if fake_rng is None:
        events, returns, removed = single, real_returns(panel, single, model), None
    else:
        events = fake_events(panel, window, single, fake_rng)
        returns, removed = placebo_returns(panel, events, model), events
    tested = expected_model_tests(panel, window, events, returns, every, model, block, removed=removed,
                                  quiet_only=quiet_only, horizons=horizons)
    ar = tested.loc[tested["kind"].eq("ar")].drop(columns="kind")
    car = tested.loc[tested["kind"].eq("car"), [*PAIR, "lag", "mean", "median", "effect", "p_value", "ci_low", "ci_high"]]
    car = car.rename(columns={"mean": "mean_car", "median": "median_car", "effect": "car_effect",
                              "p_value": "car_p_value", "ci_low": "car_ci_low", "ci_high": "car_ci_high"})
    edges = ar.rename(columns={"mean": "mean_ar", "median": "median_ar", "n": "n_events", "base_n": "n_controls",
                               "base_mean": "baseline_ar"}).merge(car, on=[*PAIR, "lag"], how="left")
    edges["effect_size"] = edges["effect"] / np.sqrt(edges["base_var"])
    edges = edges.join(events.groupby(PAIR)["dt"].nunique().rename("n_unique_dates"), on=PAIR)
    per_year = events.groupby([*PAIR, events["dt"].dt.year.rename("year")]).size()
    top_year = per_year.groupby(level=[0, 1]).max() / per_year.groupby(level=[0, 1]).sum()
    edges = edges.join(top_year.rename("top_year_share"), on=PAIR)
    # Pairs whose A spiked only together with other A firms: the single-A estimand is not evaluable.
    only_joint = every[PAIR].drop_duplicates()
    only_joint = only_joint.loc[~only_joint.set_index(PAIR).index.isin(edges.set_index(PAIR).index)]
    missing = pd.concat([only_joint.assign(lag=h) for h in horizons], ignore_index=True)
    joint_n = every.groupby(PAIR)["dt"].nunique().rename("n_all_a_events")
    edges = pd.concat([edges, missing], ignore_index=True).join(joint_n, on=PAIR)
    edges["n_events"] = edges["n_events"].fillna(0).astype(int)
    return edges


def evaluable(edges, config, minimum=None):
    """Enough events, event clusters and baseline days for a pair-lag test, with a finite standard error."""
    minimum = config["edge_explore_min_events"] if minimum is None else minimum
    return (edges["n_events"].ge(minimum) & edges["clusters"].fillna(0).ge(config["edge_min_clusters"])
            & edges["n_controls"].fillna(0).ge(config["edge_min_baseline_days"]) & np.isfinite(edges["se"]))


def add_by(edges, config):
    """BY within the evaluated family (all evaluated pairs and lags), separately for AR and CAR."""
    evaluated = evaluable(edges, config)
    edges["q_value"] = np.nan
    edges["car_q_value"] = np.nan
    edges.loc[evaluated, "q_value"] = adjust_by(edges.loc[evaluated, "p_value"]).to_numpy()
    edges.loc[evaluated, "car_q_value"] = adjust_by(edges.loc[evaluated, "car_p_value"]).to_numpy()
    return edges


def add_holdout(edges, holdout):
    fields = holdout[[*PAIR, "lag", "n_events", "effect", "p_value"]].rename(
        columns={"n_events": "holdout_events", "effect": "holdout_effect", "p_value": "holdout_p_value"})
    out = edges.merge(fields, on=[*PAIR, "lag"], how="left")
    out["holdout_events"] = out["holdout_events"].fillna(0).astype(int)
    same = np.sign(out["holdout_effect"]) == np.sign(out["effect"])
    half = out["holdout_p_value"] / 2
    out["holdout_one_sided_p"] = np.where(same, half, 1 - half)
    out.loc[out["holdout_effect"].isna(), "holdout_one_sided_p"] = np.nan
    out["holdout_sign_agree"] = same.where(out["holdout_effect"].notna())
    return out


def classify(edges, config, *, confirm_min=None):
    """Five states: confirmed, exploratory, no_evidence, insufficient_data, not_evaluated."""
    confirm_min = config["edge_confirm_min_events"] if confirm_min is None else confirm_min
    n = edges["n_events"]
    evaluated = evaluable(edges, config)
    holdout = (edges["holdout_events"].ge(config["holdout_min_events"])
               & edges["holdout_one_sided_p"].le(config["holdout_one_sided_p_max"]))
    confirmed = evaluated & n.ge(confirm_min) & edges["q_value"].le(config["confirm_q_max"]) & holdout
    exploratory = evaluated & ~confirmed & edges["p_value"].le(config["explore_p_max"])
    status = np.select([n.eq(0), ~evaluated, confirmed, exploratory],
                       ["not_evaluated", "insufficient_data", "confirmed", "exploratory"], "no_evidence")
    return pd.Series(status, index=edges.index)


def fit_direction_stability(panel, config, model, block):
    """Sign of each pair-lag effect in every fit year, for the direction-stability criterion."""
    lo, hi = config["fit_years"]
    years = []
    for year in range(lo, hi + 1):
        e = pair_estimates(panel, in_years(panel, (year, year)), model, block)
        years.append(e.loc[e["n_events"].ge(3), [*PAIR, "lag", "effect"]].assign(year=year))
    signs = pd.concat(years, ignore_index=True)
    signs["sign"] = np.sign(signs["effect"])
    return signs.groupby([*PAIR, "lag"])["sign"].agg(years_observed="size", year_sign_sum="sum").reset_index()


def joint_regression(panel, window, model, block, min_events=10):
    """Per B: AR on indicators of every A spike in its group (co-spike adjusted, all A events), CR1 by block."""
    every = pair_days(panel, window)
    out = []
    for h in HORIZONS:
        y_all = panel[f"ar_{model}_{h}"].to_numpy(float)
        base = panel.loc[panel["b_ok"] & window & np.isfinite(y_all), ["corp_code", "pos"]].reset_index(names="b_row")
        base["dst_id"] = "DART:" + base["corp_code"].astype(str)
        events = every.loc[np.isfinite(y_all[every["b_row"].to_numpy()])]
        by_b = dict(tuple(events.groupby("dst_id")))
        for dst, rows in base.groupby("dst_id", sort=False):
            ev = by_b.get(dst)
            if ev is None:
                continue
            counts = ev["src_id"].value_counts()
            sources = counts.index[counts.ge(min_events)]
            if len(sources) == 0:
                continue
            position = pd.Series(np.arange(len(rows)), index=rows["b_row"].to_numpy())
            col = {s: c + 1 for c, s in enumerate(sources)}
            x = np.zeros((len(rows), len(sources) + 1))
            x[:, 0] = 1
            kept = ev.loc[ev["src_id"].isin(sources)]
            x[position.reindex(kept["b_row"].to_numpy()).to_numpy(int), kept["src_id"].map(col).to_numpy()] = 1
            y = y_all[rows["b_row"].to_numpy()]
            if len(y) <= x.shape[1] + 5:
                continue
            xtx_inv = np.linalg.pinv(x.T @ x)
            beta = xtx_inv @ x.T @ y
            resid = y - x @ beta
            cluster = rows["pos"].to_numpy() // block
            score = pd.DataFrame(x * resid[:, None]).groupby(cluster).sum().to_numpy()
            g = len(score)
            meat = score.T @ score * g / (g - 1)
            se = np.sqrt(np.clip(np.diag(xtx_inv @ meat @ xtx_inv), 0, None))[1:]
            t = beta[1:] / se
            out.append(pd.DataFrame({"src_id": sources, "dst_id": dst, "lag": h, "joint_effect": beta[1:],
                                     "joint_se": se, "joint_p_value": 2 * stats.t.sf(np.abs(t), g - 1),
                                     "n_all_a_events": counts.loc[sources].to_numpy(), "joint_clusters": g}))
    joint = pd.concat(out, ignore_index=True)
    joint["joint_q_value"] = adjust_by(joint["joint_p_value"]).to_numpy()
    return joint


def _newey_west(x, resid, lags):
    """HAC meat on a full session calendar: rows are consecutive sessions, a missing session has a zero score."""
    score = np.nan_to_num(x * resid[:, None])
    meat = score.T @ score
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        gamma = score[lag:].T @ score[:-lag]
        meat += w * (gamma + gamma.T)
    return meat


def sector_contagion(panel, window, lags):
    """Common-21 sector map: sector J market-model AR on t+h regressed on every sector's A spike share on t."""
    universe = panel.loc[window & panel["bottom_10"] & panel["group"].notna() & panel["common_sector"].notna()]
    share = (universe.groupby(["dt", "common_sector"], observed=True)["a"].mean().unstack("common_sector").fillna(0))
    rows = []
    for h in HORIZONS:
        b = universe.loc[universe["b_ok"]]
        response = b.groupby(["dt", "common_sector"], observed=True)[f"ar_E1_{h}"].mean().unstack("common_sector")
        x_frame = share  # every session in the window, so HAC lags count sessions, not surviving rows
        x = np.column_stack([np.ones(len(x_frame)), x_frame.to_numpy(float)])
        for target in response.columns:
            y = response[target].reindex(x_frame.index).to_numpy(float)
            ok = np.isfinite(y)
            xx, yy = x[ok], y[ok]
            inv = np.linalg.pinv(xx.T @ xx)
            beta = inv @ xx.T @ yy
            resid = np.where(ok, y - x @ beta, 0.0)
            cov = inv @ _newey_west(x, resid, lags) @ inv
            se = np.sqrt(np.clip(np.diag(cov), 0, None))[1:]
            t = beta[1:] / se
            rows.append(pd.DataFrame({"src_sector": x_frame.columns, "dst_sector": target, "lag": h,
                                      "effect_per_10pp": beta[1:] * 0.1, "se_per_10pp": se * 0.1,
                                      "p_value": 2 * stats.norm.sf(np.abs(t)), "days": int(ok.sum()),
                                      "mean_spike_share": x_frame.loc[ok].mean().to_numpy()}))
    table = pd.concat(rows, ignore_index=True)
    table["q_value"] = adjust_by(table["p_value"]).to_numpy()
    return table
