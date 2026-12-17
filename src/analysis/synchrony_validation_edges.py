"""Audit held-forward stability of A-common and C-only quarterly edges."""
from pathlib import Path

import numpy as np
import pandas as pd

from .run_earnings_synchrony_reliability import ID_BASE, overlap_sizes, top_keys


def edge_data(path, scope, model, metric):
    cols = ["src_id", "dst_id", "weight", "n_obs", "common_quarters", "ci_lower", "ci_upper"]
    data = pd.read_parquet(path / f"{scope}_{metric}_{model}.parquet", columns=cols,
                           filters=[("edge_status", "==", "computed")])
    a = data.src_id.str.removeprefix("DART:").astype("int64").to_numpy()
    b = data.dst_id.str.removeprefix("DART:").astype("int64").to_numpy()
    keys = a * ID_BASE + b
    if (a >= b).any() or (np.diff(keys) <= 0).any():
        raise ValueError("Unexpected edge key order or duplication")
    date = pd.Timestamp(path.name)
    quarters = pd.period_range(end=date.to_period("Q-DEC") - 1, periods=16, freq="Q-DEC")
    names = {str(q): 1 << i for i, q in enumerate(quarters)}
    values, patterns = pd.factorize(data.common_quarters)
    masks = np.array([sum(names[q] for q in label.split(",")) for label in patterns], dtype=np.uint16)[values]
    n = data.n_obs.to_numpy()
    if not np.array_equal(np.bitwise_count(masks), n):
        raise ValueError("Frozen count differs from common calendar mask")
    return {"key": keys, "r": data.weight.to_numpy(), "n": n, "mask": masks,
            "width": (data.ci_upper - data.ci_lower).to_numpy()}


def make_cache(source, work, config):
    metric = config["metric"]
    dates = sorted(p for p in (source / "maps/latest").iterdir() if p.is_dir())
    work.mkdir(parents=True, exist_ok=True)
    for scope in config["scopes"]:
        for date in dates:
            path = work / f"{scope}_{date.name}.npz"
            if path.is_file():
                continue
            c, a = (edge_data(date, scope, m, metric) for m in ("C", "A"))
            same = np.isin(c["key"], a["key"], assume_unique=True)
            if not np.array_equal(same, c["n"] == 16):
                raise ValueError("A–C inclusion or full-observation count drift")
            if not np.allclose(c["r"][same], a["r"], rtol=0, atol=1e-12):
                raise ValueError("A–C common edge weight drift")
            temporary = path.with_name(path.stem + ".tmp.npz")
            np.savez(temporary, **c, common_a=same)
            temporary.replace(path)
        print(f"Cached 40 edge snapshots for {scope}", flush=True)
    return [p.name for p in dates]


def load_edges(work, scope, date):
    with np.load(work / f"{scope}_{date}.npz") as data:
        return {name: data[name] for name in data.files}


def _summarize(r, widths, threshold):
    return {"mean_r": r.mean(), "mean_abs_r": np.abs(r).mean(), "median_abs_r": np.median(np.abs(r)),
            "extreme_rate": (np.abs(r) >= threshold).mean(), "positive_rate": (r > 0).mean(),
            "negative_rate": (r < 0).mean(), "median_fisher_width": np.median(widths)}


def _rank(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return pd.Series(x.round(12)).rank().corr(pd.Series(y.round(12)).rank())


def edge_phase(source, output, work, config):
    settings = config["edges"]
    dates = make_cache(source, work, settings)
    summaries = []
    for scope in settings["scopes"]:
        for i, day in enumerate(dates):
            current = load_edges(work, scope, day)
            k, r, n = current["key"], current["r"], current["n"]
            if k.size == 0:
                continue
            endpoints_a, endpoints_b = k // ID_BASE, k % ID_BASE
            for label, cohort in (("common_a", current["common_a"]), ("new_c", ~current["common_a"])):
                for size in np.unique(n[cohort]):
                    keep = cohort & (n == size)
                    info = dict(scope=scope, as_of=day, cohort=label, n_obs=int(size), edges=int(keep.sum()))
                    summaries.append({**info, "check": "distribution",
                                      **_summarize(r[keep], current["width"][keep], settings["extreme_r"])})
                    if day == dates[-1]:
                        hist, bins = np.histogram(r[keep], bins=np.linspace(-1, 1, 41))
                        summaries.extend({**info, "check": "histogram", "bin_left": bins[j], "bin_right": bins[j+1],
                                          "bin_count": int(value)} for j, value in enumerate(hist))
            for lag in settings["lags_quarters"]:
                if i + lag >= len(dates):
                    continue
                next_day = dates[i + lag]
                later = load_edges(work, scope, next_day)
                _, left, right = np.intersect1d(k, later["key"], assume_unique=True, return_indices=True)
                if not len(left):
                    continue
                for label, cohort in (("common_a", current["common_a"]), ("new_c", ~current["common_a"])):
                    for size in np.unique(n[cohort]):
                        actual = cohort & (n == size)
                        present = actual[left]
                        x, y = r[left[present]], later["r"][right[present]]
                        info = dict(scope=scope, as_of=day, next_as_of=next_day, lag_quarters=lag, cohort=label,
                                    n_obs=int(size), edges=int(actual.sum()), held_pairs=len(x),
                                    held_share=len(x)/actual.sum(), raw_window_overlap=max(20-lag, 0))
                        if len(x):
                            practical = np.minimum(np.abs(x), np.abs(y)) >= settings["practical_r"]
                            kept_ids = k[left[present]]
                            mask = current["mask"][left[present]].astype(np.uint32)
                            future_mask = later["mask"][right[present]].astype(np.uint32) << lag
                            keep = np.ones(len(x), bool)
                            top_old, top_new = (top_keys(kept_ids//ID_BASE, kept_ids%ID_BASE, values, keep,
                                                        kept_ids, settings["top_k"]) for values in (x,y))
                            info.update(mean_weight_change=(y-x).mean(), mean_abs_change=np.abs(y-x).mean(),
                                        sign_change=(np.sign(x) != np.sign(y)).mean(),
                                        practical_count=int(practical.sum()),
                                        practical_sign_agreement=(np.sign(x[practical]) == np.sign(y[practical])).mean()
                                        if practical.any() else np.nan, spearman=_rank(x, y),
                                        mean_overlap_yoy=np.bitwise_count(mask & future_mask).mean())
                            for top in settings["top_k"]:
                                count, jac = overlap_sizes(top_old[top], top_new[top])
                                info[f"top{top}_jaccard"] = jac
                                info[f"top{top}_retention"] = count / len(top_old[top]) if len(top_old[top]) else np.nan
                            if lag == 4:
                                for pattern in pd.Series(mask).value_counts().head(3).index:
                                    group = mask == pattern
                                    summaries.append({**info, "check": "pattern_stability", "mask": int(pattern),
                                                      "held_pairs": int(group.sum()),
                                                      "spearman": _rank(x[group], y[group]),
                                                      "mean_abs_change": np.abs(x[group]-y[group]).mean(),
                                                      "sign_change": (np.sign(x[group]) != np.sign(y[group])).mean()})
                        summaries.append({**info, "check": "following_snapshot"})
            if pd.Timestamp(day).month == 12:
                print(f"Edge stability {scope} {day}", flush=True)
    pd.DataFrame(summaries).to_csv(output / "new_edge_reliability.csv", index=False)
