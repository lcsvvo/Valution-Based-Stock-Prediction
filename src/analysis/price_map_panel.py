"""STEP 13 B-day panel: A-excluded industry benchmarks and pre-event expected-return models.

Every B row at day t carries its abnormal returns on t+1..t+3. The industry benchmark on those days
excludes B and every A that spiked in B's group on t, so a spiking A cannot enter its own counterfactual.
Expected-return coefficients come from the 120 sessions that end on t-1.
"""

import numpy as np
import pandas as pd

from .map_pilot_inputs import PIT, annual_frames, historical_signals


GROUP = ["market", "taxonomy_version", "industry_raw"]
HORIZONS = (1, 2, 3)
MODELS = ("E0", "E1", "E2", "E3")
RUN_KEYS = ("corp_code", "code", "market", "isin", "spell_id")


def group_label(frame):
    label = frame["market"].astype("string")
    for name in GROUP[1:]:
        label = label + "|" + frame[name].astype("string")
    return label.where(frame[GROUP].notna().all(axis=1))


def _year(root, year, *, keep_size=False, pit=PIT, first_sessions=None, raw=None):
    kept, bench = annual_frames(root, year, pit=pit, first_sessions=first_sessions, raw=raw)
    take = bench.loc[bench[GROUP].notna().all(axis=1) & bench["benchmark_id"].notna() & np.isfinite(bench["r"])]
    issuers = (take.groupby(["dt", *GROUP, "benchmark_id"], observed=True, sort=False)["r"].mean()
               .rename("x").reset_index())
    totals = (issuers.groupby(["dt", *GROUP], observed=True, sort=False)["x"]
              .agg(peer_sum="sum", peer_n="count").reset_index())
    kept = kept.assign(benchmark_id="DART:" + kept["corp_code"].astype("string"))
    kept = kept.merge(issuers, on=["dt", *GROUP, "benchmark_id"], how="left", validate="one_to_one")
    kept = kept.merge(totals, on=["dt", *GROUP], how="left", validate="many_to_one")
    drop = ["benchmark_id", "common21"]
    if not keep_size:
        drop.append("krx_market_cap_krw")
    return kept.drop(columns=drop)


def run_starts(frame):
    """Index of the first row of each contiguous security run, for rows sorted by corp_code and pos."""
    breaks = frame["pos"].diff().ne(1).to_numpy(bool, copy=True)
    for name in RUN_KEYS:
        breaks |= frame[name].ne(frame[name].shift()).fillna(True).to_numpy(bool)
    breaks[0] = True
    start = np.where(breaks, np.arange(len(frame)), 0)
    return np.maximum.accumulate(start)


def rolling_coef(y, x, start, width):
    """OLS on rows j-width..j-1 of the same run; NaN when any of them is missing or the design is singular."""
    n, k = x.shape
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    yy = np.where(ok, y, 0.0)
    xx = np.where(ok[:, None], x, 0.0)
    cross = (xx[:, :, None] * xx[:, None, :]).reshape(n, k * k)
    moments = np.column_stack([cross, xx * yy[:, None], ~ok])
    cumulative = np.vstack([np.zeros(moments.shape[1]), np.cumsum(moments, axis=0)])
    j = np.arange(n)
    lo = j - width
    ready = (lo >= start) & (lo >= 0)
    lo = np.clip(lo, 0, None)
    window = cumulative[j] - cumulative[lo]
    ready &= window[:, -1] < 0.5
    coef = np.full((n, k), np.nan)
    if not ready.any():
        return coef
    xtx = window[ready, :k * k].reshape(-1, k, k)
    xty = window[ready, k * k:k * k + k]
    scale = np.sqrt(np.einsum("nii->ni", xtx).clip(1e-300))
    normed = xtx / scale[:, :, None] / scale[:, None, :]
    eig = np.linalg.eigvalsh(normed)
    good = eig[:, 0] > 1e-8 * eig[:, -1]
    solved = np.full((len(xtx), k), np.nan)
    if good.any():
        solved[good] = np.linalg.solve(xtx[good], xty[good][:, :, None])[:, :, 0]
    coef[ready] = solved
    return coef


def _lead(values, start, h):
    """Value at row j+h of the same run, else NaN."""
    out = np.full(len(values), np.nan)
    same = np.zeros(len(values), dtype=bool)
    same[:-h] = start[h:] == start[:-h]
    out[:-h][same[:-h]] = values[h:][same[:-h]]
    return out


def build_panel(root, config, *, pit=PIT, last_year=2023, last_year_sessions=None, batch_rows=None,
                output_columns=None, annual_input=None, selected_events=None, models=MODELS):
    frames = []
    for year in range(config["price_warmup_year"], last_year + 1):
        first_sessions = last_year_sessions if year == last_year else None
        raw = annual_input(year) if annual_input is not None else None
        frames.append(_year(root, year, pit=pit, first_sessions=first_sessions, raw=raw))
    p = pd.concat(frames, ignore_index=True)
    del frames
    tail = config["a_tail_default"]
    if selected_events is None:
        signal = historical_signals(p, "native", [tail], width=config["a_lookback"])
        p["signal_evaluable"] = signal["signal_evaluable"].eq(True).to_numpy()
        p["spike"] = signal[f"top{tail}"].eq(True).to_numpy()
        p["residual"] = signal["residual"].to_numpy()
    else:
        keys = list(selected_events.index.names)
        selected = selected_events.reindex(pd.MultiIndex.from_frame(p[keys]))
        p["spike"] = selected.notna().to_numpy()
        p["residual"] = selected.to_numpy()
        readiness = historical_signals(p, "native", [], width=config["a_lookback"])
        p["signal_evaluable"] = readiness["signal_evaluable"].eq(True).to_numpy()
    p["group"] = group_label(p)
    p = p.sort_values(["corp_code", "pos"], ignore_index=True)
    start = run_starts(p)
    p["run"] = start
    # The stored leave-one-out benchmark must equal the rebuilt group totals without the issuer itself.
    rebuilt = (p["peer_sum"] - p["x"]) / (p["peer_n"] - 1)
    gap = (rebuilt - p["native"]).abs()
    identity_gap = float(gap[np.isfinite(p["native"])].max())
    # A event: past-only top-tail residual in the default liquidity universe, with a resolved group.
    p["a"] = p["spike"] & p["bottom_10"] & p["group"].notna()
    k = p.loc[p["a"]].groupby(["dt", "group"], observed=True).size().rename("k")
    p = p.join(k, on=["dt", "group"])
    p["k"] = p["k"].fillna(0).astype("int16")

    r = p["r"].to_numpy(float)
    m = p["market_index_return"].to_numpy(float)
    ind = p["native"].to_numpy(float)
    prior = np.full(len(p), np.nan)
    same = np.r_[False, start[1:] == start[:-1]]
    prior[same] = r[:-1][same[1:]]
    p["prior_own"] = prior
    one = np.ones(len(p))
    width = config["a_lookback"]
    def fit(features):
        design = np.column_stack(features)
        if batch_rows is None:
            return rolling_coef(r, design, start, width)
        coef = np.full(design.shape, np.nan)
        for first in range(0, len(r), batch_rows):
            end = min(len(r), first + batch_rows)
            lookback = max(0, first - width)
            batch = slice(lookback, end)
            local_start = np.maximum(start[batch] - lookback, 0)
            coef[first:end] = rolling_coef(r[batch], design[batch], local_start, width)[first - lookback:]
        return coef

    features = {"E1": [one, m], "E2": [one, m, ind], "E3": [one, m, ind, prior]}
    coefs = {model: fit(features[model]) for model in models if model in features}
    for model, column in (("E2", "bi2"), ("E3", "bi3")):
        if model in coefs:
            p[column] = coefs[model][:, 2].astype("float32")

    group_codes = pd.factorize(p["group"])[0].astype(float)
    group_codes[group_codes < 0] = np.nan
    x = p["x"].to_numpy(float)
    peer_sum = p["peer_sum"].to_numpy(float)
    peer_n = p["peer_n"].to_numpy(float)
    dt_int = p["dt"].to_numpy("datetime64[ns]").astype("int64").astype(float)
    a = p["a"].to_numpy(bool)
    cum = {model: np.zeros(len(p)) for model in models}
    for h in HORIZONS:
        stays = _lead(group_codes, start, h) == group_codes
        r_h, m_h, ind_h = (_lead(v, start, h) for v in (r, m, ind))
        x_h, sum_h, n_h = (_lead(v, start, h) for v in (x, peer_sum, peer_n))
        valid = stays & np.isfinite(r_h) & np.isfinite(m_h) & np.isfinite(ind_h) & np.isfinite(x_h) & np.isfinite(sum_h)
        r_prev = r if h == 1 else _lead(r, start, h - 1)
        # Spiking A issuers in the same group on t, still present in that group's benchmark on t+h.
        spike_x = pd.DataFrame({"dt": p["dt"].to_numpy()[a], "group": p["group"].to_numpy()[a],
                                "x": np.where(stays & np.isfinite(x_h), x_h, np.nan)[a]})
        spike_x = spike_x.groupby(["dt", "group"])["x"].agg(["sum", "count"])
        joined = spike_x.reindex(pd.MultiIndex.from_arrays([p["dt"], p["group"]])).to_numpy()
        s_a = np.nan_to_num(joined[:, 0])
        c_a = np.nan_to_num(joined[:, 1])
        sx = sum_h - x_h - s_a
        nn = n_h - 1 - c_a
        valid &= (nn >= 1) & ~a
        excl = np.where(valid, sx / np.where(nn >= 1, nn, np.nan), np.nan)
        for model in models:
            if model == "E0":
                expected = excl
            else:
                beta = coefs[model]
                expected = beta[:, 0] + beta[:, 1] * m_h
                if model in ("E2", "E3"):
                    expected += beta[:, 2] * excl
                if model == "E3":
                    expected += beta[:, 3] * r_prev
            value = np.where(valid, r_h - expected, np.nan)
            cum[model] = cum[model] + value
            if output_columns is None or f"ar_{model}_{h}" in output_columns:
                p[f"ar_{model}_{h}"] = value.astype("float32")
            if output_columns is None or f"car_{model}_{h}" in output_columns:
                p[f"car_{model}_{h}"] = cum[model].astype("float32")
        # Ingredients to remove one extra pretend spiker (placebo A) from the benchmark.
        if output_columns is None or f"sx_{h}" in output_columns:
            p[f"sx_{h}"] = np.where(valid, sx, np.nan)
            p[f"nn_{h}"] = np.where(valid, nn, np.nan).astype("float32")
            p[f"xlead_{h}"] = np.where(stays, x_h, np.nan).astype("float32")
            p[f"observed_{h}"] = pd.to_datetime(np.where(valid, _lead(dt_int, start, h), np.nan))
    p["b_ok"] = (p["bottom_10"] & p["group"].notna() & ~p["a"]
                 & np.isfinite(p[["market_index_return", "native", "prior_own"]]).all(axis=1))
    keep = p["dt"].dt.year.ge(config["price_report_first_year"])
    p.rename(columns={"spike": f"native_top{tail}"}, inplace=True)
    columns = p.columns.drop(["peer_sum", "peer_n"]) if output_columns is None else output_columns
    out = p.loc[keep, columns].reset_index(drop=True)
    out.attrs["benchmark_identity_max_gap"] = identity_gap
    return out
