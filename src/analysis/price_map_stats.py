"""STEP 13 pair-day construction, clustered pair tests, same-B baselines and placebo A events."""

import numpy as np
import pandas as pd
from scipy import stats

from .price_map_panel import HORIZONS


PAIR = ["src_id", "dst_id"]


def in_years(panel, years):
    """Rows whose event date and full T+3 outcome both fall inside the inclusive year range."""
    lo, hi = years
    last = pd.Timestamp(hi, 12, 31)
    return panel["dt"].dt.year.between(lo, hi) & (panel["observed_3"].le(last) | panel["observed_3"].isna())


def pair_days(panel, window, *, single=None):
    """A-B pair-days: every A in the group on t with every eligible B in that group on t.

    single=True keeps days with exactly one A in the group, False keeps days with two or more.
    """
    a = panel.loc[panel["a"] & window, ["dt", "group", "corp_code", "k"]].reset_index(names="a_row")
    b = panel.loc[panel["b_ok"] & window, ["dt", "group", "corp_code", "pos"]].reset_index(names="b_row")
    if single is True:
        a = a.loc[a["k"].eq(1)]
    elif single is False:
        a = a.loc[a["k"].gt(1)]
    days = a.merge(b, on=["dt", "group"], suffixes=("_a", "_b"))
    days = days.loc[days["corp_code_a"].ne(days["corp_code_b"])]
    days["src_id"] = "DART:" + days.pop("corp_code_a").astype(str)
    days["dst_id"] = "DART:" + days.pop("corp_code_b").astype(str)
    return days.reset_index(drop=True)


def cluster_stats(values, keys, clusters):
    """Per-key mean with a cluster-robust variance of that mean (CR1 over clusters within the key)."""
    frame = pd.DataFrame({"key": keys, "cluster": clusters, "v": values})
    frame = frame.loc[np.isfinite(frame["v"])]
    grouped = frame.groupby("key", sort=False)["v"]
    out = grouped.agg(n="size", mean="mean", median="median")
    frame["e"] = frame["v"] - frame["key"].map(out["mean"])
    by_cluster = frame.groupby(["key", "cluster"], sort=False)["e"].sum()
    g = by_cluster.groupby(level=0).size()
    ss = (by_cluster ** 2).groupby(level=0).sum()
    out["clusters"] = g
    out["var_mean"] = (g / (g - 1)).where(g > 1) * ss / out["n"] ** 2
    return out


def pair_test(event, baseline=None):
    """Two-sided t on event mean minus baseline mean; both variances date-block clustered, df = event clusters - 1."""
    out = event.copy()
    base_mean = 0.0 if baseline is None else baseline["base_mean"]
    base_var = 0.0 if baseline is None else baseline["base_var_mean"]
    out["effect"] = out["mean"] - base_mean
    out["se"] = np.sqrt(out["var_mean"] + base_var)
    df = (out["clusters"] - 1).clip(lower=1)
    tstat = out["effect"] / out["se"]
    out["t"] = tstat
    out["p_value"] = 2 * stats.t.sf(np.abs(tstat), df)
    half = stats.t.ppf(0.975, df) * out["se"]
    out["ci_low"] = out["effect"] - half
    out["ci_high"] = out["effect"] + half
    return out


def near(panel, rows, span):
    """(index into rows, panel row) for rows within +-span sessions of each given row, same issuer.

    Relies on the panel being issuer-contiguous and session-sorted.
    """
    corp, pos, n = panel["corp_code"].to_numpy(), panel["pos"].to_numpy(), len(panel)
    source, found = [], []
    for o in range(-span, span + 1):
        r = np.clip(rows + o, 0, n - 1)
        keep = (rows + o >= 0) & (rows + o < n) & (corp[r] == corp[rows]) & (np.abs(pos[r] - pos[rows]) <= span)
        source.append(np.flatnonzero(keep))
        found.append(r[keep])
    return np.concatenate(source), np.concatenate(found)


def group_quiet(panel, span):
    """Rows with no A in the issuer's group on any session within +-span of the row."""
    busy = np.zeros(len(panel), bool)
    busy[near(panel, np.flatnonzero(panel["k"].to_numpy() > 0), span)[1]] = True
    return ~busy


def baseline_rows(panel, window, all_days, removed=None, span=3):
    """Pairs and the B rows leaving each pair's baseline: B-days within +-span sessions of an A spike or pretend day."""
    days = pd.concat([d[[*PAIR, "b_row"]] for d in (all_days, removed) if d is not None], ignore_index=True)
    code = days.groupby(PAIR, sort=False).ngroup().to_numpy()
    _, first = np.unique(code, return_index=True)
    pairs = days.iloc[first][PAIR].set_axis(code[first])
    pairs["b_corp"] = panel["corp_code"].to_numpy()[days["b_row"].to_numpy()[first]]
    source, row = near(panel, days["b_row"].to_numpy(), span)
    ok = (panel["b_ok"] & window).to_numpy()
    taken = pd.DataFrame({"pair": code[source], "b_row": row})[ok[row]].drop_duplicates()
    return pairs, taken


def pair_baseline(panel, window, removal, column, block, *, quiet_only=False):
    """Same-B mean on B-days away from A's spikes, with a date-block CR1 variance of that mean.

    B totals by block minus each pair's removed rows, combined algebraically so no pair x block grid is built.
    quiet_only keeps only B-days with no A of any firm in the group that day (sensitivity check).
    """
    pairs, taken = removal
    v_all = panel[column].to_numpy(float)
    ok = (panel["b_ok"] & window).to_numpy() & np.isfinite(v_all)
    if quiet_only:
        ok &= panel["k"].to_numpy() == 0
    idx = np.flatnonzero(ok)
    corp, g = panel["corp_code"].to_numpy(), panel["pos"].to_numpy() // block
    cells = pd.DataFrame({"b": corp[idx], "g": g[idx], "v": v_all[idx], "q": v_all[idx] ** 2})
    cells = cells.groupby(["b", "g"]).agg(N=("v", "size"), S=("v", "sum"), Q=("q", "sum"))
    per_b = pd.DataFrame({"n": cells["N"], "s": cells["S"], "ss": cells["Q"], "G": 1, "SS2": cells["S"] ** 2,
                          "SN": cells["S"] * cells["N"], "NN": cells["N"] ** 2}).groupby(level="b").sum()
    r = taken["b_row"].to_numpy()
    keep = ok[r]
    r = r[keep]
    drop = pd.DataFrame({"pair": taken["pair"].to_numpy()[keep], "b": corp[r], "g": g[r], "v": v_all[r], "q": v_all[r] ** 2})
    drop = drop.groupby(["pair", "b", "g"]).agg(c=("v", "size"), d=("v", "sum"), dq=("q", "sum")).reset_index()
    drop = drop.join(cells, on=["b", "g"])
    agg = pd.DataFrame({"pair": drop["pair"], "C": drop["c"], "D": drop["d"], "DQ": drop["dq"],
                        "SD": drop["S"] * drop["d"], "DD": drop["d"] ** 2, "SC": drop["S"] * drop["c"],
                        "DN": drop["d"] * drop["N"], "DC": drop["d"] * drop["c"], "NC": drop["N"] * drop["c"],
                        "CC": drop["c"] ** 2, "E": (drop["c"] == drop["N"]).astype(int)}).groupby("pair").sum()
    agg = agg.reindex(pairs.index, fill_value=0)
    tot = per_b.reindex(pairs["b_corp"].to_numpy()).fillna(0).set_axis(pairs.index)
    n = tot["n"] - agg["C"]
    s = tot["s"] - agg["D"]
    ss = tot["ss"] - agg["DQ"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (s / n).where(n > 0)
        sum_s2 = tot["SS2"] - 2 * agg["SD"] + agg["DD"]
        sum_sn = tot["SN"] - agg["SC"] - agg["DN"] + agg["DC"]
        sum_n2 = tot["NN"] - 2 * agg["NC"] + agg["CC"]
        clusters = tot["G"] - agg["E"]
        resid = (sum_s2 - 2 * m * sum_sn + m ** 2 * sum_n2).clip(lower=0)
        out = pd.DataFrame({"base_n": n, "base_mean": m, "base_clusters": clusters})
        out["base_var"] = ((ss - s ** 2 / n) / (n - 1)).clip(lower=0).where(n > 1)
        out["base_var_mean"] = (clusters / (clusters - 1) * resid / n ** 2).where(clusters > 1)
    out.index = pd.MultiIndex.from_frame(pairs[PAIR])
    return out


def fake_events(panel, window, real_single, rng, span=3):
    """Same-A quiet days (no A in the group, no own spike within +-span sessions), as many per A as its real events."""
    wanted = real_single.groupby("src_id")["dt"].nunique()
    close = np.zeros(len(panel), bool)
    close[near(panel, np.flatnonzero(panel["a"].to_numpy()), span)[1]] = True
    pool = panel.loc[window & panel["bottom_10"] & panel["group"].notna() & panel["signal_evaluable"]
                     & ~panel["a"] & panel["k"].eq(0) & ~close, ["corp_code", "dt", "group"]].reset_index(names="a_row")
    pool["src_id"] = "DART:" + pool["corp_code"].astype(str)
    pool = pool.loc[pool["src_id"].isin(wanted.index)]
    pool["draw"] = rng.random(len(pool))
    pool = pool.sort_values(["src_id", "draw"])
    pool["rank"] = pool.groupby("src_id").cumcount()
    chosen = pool.loc[pool["rank"] < pool["src_id"].map(wanted)]
    b = panel.loc[panel["b_ok"] & window, ["dt", "group", "corp_code", "pos"]].reset_index(names="b_row")
    days = chosen[["a_row", "src_id", "dt", "group", "corp_code"]].merge(b, on=["dt", "group"], suffixes=("_a", "_b"))
    days = days.loc[days["corp_code_a"].ne(days["corp_code_b"])].drop(columns=["corp_code_a"])
    days["dst_id"] = "DART:" + days.pop("corp_code_b").astype(str)
    return days.reset_index(drop=True)


def placebo_returns(panel, days, model):
    """Re-benchmark B as if the pretend A had spiked: remove A from B's industry benchmark on t+h."""
    b, a = days["b_row"].to_numpy(), days["a_row"].to_numpy()
    out = {}
    cum = np.zeros(len(days))
    if model in ("E0", "E1"):
        beta = np.full(len(days), 1.0 if model == "E0" else 0.0)
    else:
        beta = panel["bi2" if model == "E2" else "bi3"].to_numpy(float)[b]
    for h in HORIZONS:
        sx = panel[f"sx_{h}"].to_numpy(float)[b]
        nn = panel[f"nn_{h}"].to_numpy(float)[b]
        xa = panel[f"xlead_{h}"].to_numpy(float)[a]
        with np.errstate(divide="ignore", invalid="ignore"):
            base = sx / nn
            fake = np.where(np.isfinite(xa), np.where(nn > 1, (sx - xa) / (nn - 1), np.nan), base)
        value = panel[f"ar_{model}_{h}"].to_numpy(float)[b] + beta * (base - fake)
        cum = cum + value
        out[f"ar_{h}"] = value
        out[f"car_{h}"] = cum
    return pd.DataFrame(out, index=days.index)


def real_returns(panel, days, model):
    b = days["b_row"].to_numpy()
    return pd.DataFrame({f"{kind}_{h}": panel[f"{kind}_{model}_{h}"].to_numpy(float)[b]
                         for h in HORIZONS for kind in ("ar", "car")}, index=days.index)


def expected_model_tests(panel, window, events, returns, all_days, model, block, *, removed=None,
                         quiet_only=False, horizons=HORIZONS):
    """Pair tests of event AR/CAR against the same-B baseline away from A spikes, for each horizon."""
    rows = []
    keys = events["src_id"] + ">" + events["dst_id"]
    clusters = events["pos"].to_numpy() // block
    if events.empty:
        return pd.DataFrame(columns=[*PAIR, "lag", "kind", "n", "base_n", "clusters", "effect",
                                     "se", "p_value", "ci_low", "ci_high", "mean", "median", "base_mean", "base_var"])
    removal = baseline_rows(panel, window, all_days, removed)
    for h in horizons:
        for kind in ("ar", "car"):
            column = f"{kind}_{model}_{h}"
            event = cluster_stats(returns[f"{kind}_{h}"].to_numpy(float), keys.to_numpy(), clusters)
            event.index = pd.MultiIndex.from_tuples([tuple(key.split(">")) for key in event.index], names=PAIR)
            base = pair_baseline(panel, window, removal, column, block, quiet_only=quiet_only).reindex(event.index)
            tested = pair_test(event, base)
            value = returns[f"{kind}_{h}"].to_numpy(float)
            reference = base["base_mean"].reindex(pd.MultiIndex.from_frame(events[PAIR])).to_numpy()
            positive = pd.Series(np.where(np.isfinite(value) & np.isfinite(reference), value > reference, np.nan),
                                 index=pd.MultiIndex.from_frame(events[PAIR]))
            share = positive.groupby(level=[0, 1]).mean()
            tested["positive_rate"] = share.reindex(tested.index)
            rows.append(tested.join(base).assign(kind=kind, lag=h, model=model).reset_index())
    return pd.concat(rows, ignore_index=True)
