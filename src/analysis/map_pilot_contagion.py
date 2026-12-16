"""Build a small directed event-study pilot with dated, earlier B controls."""

from collections import defaultdict

import numpy as np
import pandas as pd


RULES = {"native": ["market", "taxonomy_version", "industry_raw"], "common21": ["market", "common_sector"]}
PAIR = ["src_id", "dst_id"]


def _group_labels(frame, variant):
    cols = RULES[variant]
    valid = frame[cols].notna().all(axis=1)
    values = frame[cols[0]].astype("string")
    for col in cols[1:]:
        values = values + "|" + frame[col].astype("string")
    return values.where(valid)


def _price_outcomes(frame, variant, offsets):
    """Returns after the signal; each leg needs the same eligible security and industry."""
    p = frame.sort_values(["corp_code", "pos"]).copy()
    groupby = p.groupby(["corp_code", "code", "market", "isin", "spell_id", "group"], observed=True)
    previous = groupby[["pos", "r"]].shift(1)
    p["prior_own"] = previous["r"].where(previous["pos"].eq(p["pos"] - 1))
    valid = pd.Series(True, index=p.index)
    r_sum = np.ones(len(p))
    i_sum = np.ones(len(p))
    for lag in offsets:
        future = groupby[["pos", "dt", "r", variant]].shift(-lag)
        valid &= future["pos"].eq(p["pos"] + lag) & np.isfinite(future["r"]) & np.isfinite(future[variant])
        r_sum = r_sum * (1 + future["r"])
        i_sum = i_sum * (1 + future[variant])
        p[f"day{lag}"] = (future["r"] - future[variant]).where(valid)
        p[f"cum{lag}"] = (r_sum - i_sum).where(valid)
        p[f"observed{lag}"] = future["dt"].where(valid)
    return p


def choose_control(controls, event_pos, used, *, max_lag=60):
    """Use an earlier eligible session whose entire three-day outcome preceded the event."""
    positions = sorted(controls)
    upper = np.searchsorted(positions, event_pos - 4, side="right")
    for pos in reversed(positions[:upper]):
        if pos < event_pos - max_lag:
            return None
        if pos not in used:
            return controls[pos]
    return None


def event_candidates(price, cohort, config, variant):
    """Estimate only within the pilot; count concurrent A events across the larger screened universe."""
    candidates, b, a = pilot_frames(price, cohort, config, variant)
    return candidates, match_controls(candidates, b, config, variant), a


def pilot_frames(price, cohort, config, variant):
    """Candidate A-B pair-days and the B rows that can serve as their controls."""
    p = price.assign(group=_group_labels(price, variant))
    signal = f"{variant}_top{config['a_tail_default']}"
    base = config["liquidity_default"]
    broad = p.loc[p[signal] & p[base] & p["group"].notna()]
    concurrent = broad.groupby(["dt", "group"], observed=True)["corp_code"].nunique().rename("simultaneous_a")
    targets = p.loc[p["corp_code"].isin(cohort["corp_code"]) & p["group"].notna()].copy()
    targets = _price_outcomes(targets, variant, config["price_event_windows"])
    targets = targets.join(concurrent, on=["dt", "group"]).assign(simultaneous_a=lambda f: f["simultaneous_a"].fillna(0))
    targets["eligible_now"] = targets[base] & targets[["market_index_return", variant, "prior_own"]].notna().all(axis=1)
    # Treat own A events as ineligible B days, as in the prior EDA. A choices do not use outcome strength.
    targets["is_a"] = targets[signal] & targets[base]
    a = targets.loc[targets["is_a"], ["dt", "group", "corp_code", "pos"]].rename(columns={"corp_code":"src"})
    b = targets.loc[targets["eligible_now"] & ~targets["is_a"], ["dt", "group", "corp_code", "pos", "market",
                     "industry_raw", "relative_size", "simultaneous_a", "r", "prior_own", "market_index_return", variant,
                     "code", "isin", "spell_id", *[f"{kind}{h}" for h in (1, 2, 3) for kind in ("day", "cum", "observed")]]]
    candidates = a.merge(b, on=["dt", "group", "pos"], validate="many_to_many").rename(columns={"corp_code":"dst"})
    candidates = candidates.loc[candidates["src"].ne(candidates["dst"])].copy()
    candidates["src_id"] = "DART:" + candidates["src"].astype(str)
    candidates["dst_id"] = "DART:" + candidates["dst"].astype(str)
    return candidates, b, a


def match_controls(candidates, b, config, variant):
    """STEP 12 rule: same B spell and group, 2%p bins, 4-60 sessions earlier, no reuse within a pair."""
    candidates = candidates.copy()
    width = config["price_control_bin_width"]
    matching = ["group", "code", "isin", "spell_id"]
    banded = ["market_index_return", variant, "prior_own"]
    records = {}
    controls = b.loc[b["simultaneous_a"].eq(0) & b["observed3"].notna()].copy()
    for column in banded:
        controls[column + "_bin"] = np.floor(controls[column] / width).astype(int)
        candidates[column + "_bin"] = np.floor(candidates[column] / width).astype(int)
    matching += [column + "_bin" for column in banded]
    for key, group in controls.groupby(["corp_code", *matching], observed=True, sort=False):
        records[key] = {row.pos: row for row in group.itertuples(index=False)}
    tuples = candidates.sort_values("pos").itertuples(index=False)
    selected = []
    used = defaultdict(set)
    for event in tuples:
        if pd.isna(event.observed3):
            continue
        pair = (event.src_id, event.dst_id)
        key = (event.dst, *(getattr(event, name) for name in matching))
        match = choose_control(records.get(key, {}), event.pos, used[pair], max_lag=config["price_control_max_lag_sessions"])
        if match is None:
            continue
        if match.observed3 >= event.dt:
            raise ValueError("Control outcomes are not fully known before the A event")
        used[pair].add(match.pos)
        values = {f"{kind}{h}": getattr(event, f"{kind}{h}") - getattr(match, f"{kind}{h}")
                  for h in config["price_event_windows"] for kind in ("day", "cum")}
        selected.append({"src_id":event.src_id,"dst_id":event.dst_id,"dt":event.dt,"pos":event.pos,"control_dt":match.dt,
                         "market":event.market,"industry_raw":event.industry_raw,"size":event.relative_size,
                         "simultaneous_a":event.simultaneous_a,"observed_on":event.observed3,**values})
    fields = [*PAIR, "dt", "pos", "control_dt", "market", "industry_raw", "size", "simultaneous_a", "observed_on",
              *[f"{kind}{h}" for h in (1,2,3) for kind in ("day","cum")]]
    matched = pd.DataFrame(selected, columns=fields)
    for name in ("dt", "control_dt", "observed_on"):
        matched[name] = pd.to_datetime(matched[name])
    return matched


def _interval(differences, block, n_draws, rng):
    # Repeated events inside a calendar block are resampled together, not as independent rows.
    cluster = pd.DataFrame({"diff":differences,"block":block}).groupby("block")["diff"].agg(["sum","size"])
    n = len(cluster)
    if n < 5:
        return np.nan, np.nan, np.nan, n
    draws = rng.integers(0,n,size=(n_draws,n))
    values = cluster["sum"].to_numpy()[draws].sum(axis=1) / cluster["size"].to_numpy()[draws].sum(axis=1)
    estimate = np.mean(differences)
    low, high = np.quantile(values,[.025,.975])
    p = (1 + np.count_nonzero(np.abs(values-estimate) >= abs(estimate))) / (n_draws+1)
    return low, high, p, n


def adjust_by(values):
    """Benjamini–Yekutieli for a family of dependent directed pair/horizon tests."""
    value = pd.Series(values, dtype=float)
    ranked = value.dropna().sort_values()
    n = len(ranked)
    if n:
        correction = np.sum(1/np.arange(1,n+1))
        estimate = ranked.to_numpy()*n*correction/np.arange(1,n+1)
        value.loc[ranked.index] = np.minimum(1,np.minimum.accumulate(estimate[::-1])[::-1])
    return value


def _fit_edges(candidates, matched, cut, start_year, config, *, only_one=False, minimum=None):
    lower = pd.Timestamp(start_year,1,1)
    possible = candidates.loc[candidates.dt.between(lower,cut)]
    sample = matched.loc[matched.dt.between(lower,cut) & matched.observed_on.le(cut)]
    if only_one:
        sample = sample.loc[sample.simultaneous_a.eq(1)]
    results = []
    rng = np.random.default_rng(config["random_seed"])
    groups = {key: value for key,value in sample.groupby(PAIR, sort=True)}
    minimum = config["price_pilot_default_min_events"] if minimum is None else minimum
    for pair, candidate in possible.groupby(PAIR, sort=True):
        rows = groups.get(pair,sample.iloc[:0])
        n_obs = rows.dt.nunique()
        blocks = rows.pos.to_numpy()//config["price_bootstrap_block_sessions"]
        for kind in ("day","cum"):
            for lag in config["price_event_windows"]:
                value = rows[f"{kind}{lag}"].to_numpy(float)
                adequate = n_obs >= minimum and len(np.unique(blocks)) >= 5
                lo, hi, p, n_blocks = (_interval(value,blocks,config["price_bootstrap_draws"],rng)
                                       if adequate else (np.nan,np.nan,np.nan,len(np.unique(blocks))))
                results.append(dict(src_id=pair[0], dst_id=pair[1], relation="price_contagion",
                                    metric="matched_daily_excess" if kind=="day" else "matched_cumulative_excess",
                                    weight=value.mean() if adequate else np.nan,
                                    as_of=cut, available_on=cut if adequate else pd.NaT, scope=None, n_obs=n_obs, lag=lag,
                                    validation_status="partial", edge_status="computed" if adequate else "insufficient_input",
                                    candidate_events=candidate.dt.nunique(), n_blocks=n_blocks, lower95=lo,upper95=hi,p_value=p,
                                    latest_realized_on=rows.observed_on.max() if n_obs else pd.NaT,
                                    mean_if_any=value.mean() if n_obs else np.nan))
    table = pd.DataFrame(results)
    table["adjusted_by"] = np.nan
    family = table["metric"].eq("matched_daily_excess")
    table.loc[family,"adjusted_by"] = adjust_by(table.loc[family,"p_value"])
    return table


def _summarize_pair_events(candidates, matched):
    missing_t3 = candidates["observed3"].isna().sum()
    return {
        "candidate_pairs": len(candidates[PAIR].drop_duplicates()),
        "candidate_pair_events": len(candidates),
        "missing_t3_pair_events": missing_t3,
        "unmatched_with_t3_pair_events": len(candidates) - missing_t3 - len(matched),
        "matched_pairs": len(matched[PAIR].drop_duplicates()),
        "matched_pair_events": len(matched),
    }


def run_price_pilot(price, metadata, config):
    cohort = metadata.head(config["pilot_size"])
    rows, periods, matched_all, samples = [], [], [], []
    candidate_keys = {}
    frozen = None
    cutoffs = price.groupby(price.dt.dt.year)["dt"].max()
    for variant in RULES:
        candidates, matched, events = event_candidates(price, cohort, config, variant)
        candidate_keys[variant] = candidates[["dt", *PAIR]].drop_duplicates()
        matched_all.append(matched.assign(industry_basis=variant))
        for stamp, a in events.groupby(events.dt.dt.year):
            c = candidates.loc[candidates.dt.dt.year.eq(stamp)]
            m = matched.loc[matched.dt.dt.year.eq(stamp)]
            rows.append({"year":stamp,"industry_basis":variant,"sample":"all","a_issuers":a.src.nunique(),"a_events":len(a),
                         **_summarize_pair_events(c, m),
                         "matched_candidate_a_events":m[["src_id","dt"]].drop_duplicates().shape[0],
                         "simultaneous_matched_pair_events":m.simultaneous_a.gt(1).sum()})
            compare = m.rename(columns={"size":"relative_size"})
            for field in ("market","industry_raw","relative_size"):
                for label, group in c.groupby(field, observed=True):
                    got = compare.loc[compare[field].eq(label)]
                    rows.append({"year":stamp,"industry_basis":variant,"sample":field,"group":label,
                                 **_summarize_pair_events(group, got)})
        if variant != "native":
            continue
        for year in (2020,2021,2022,2023):
            cut = cutoffs.loc[year]
            start = year-2
            fit = _fit_edges(candidates,matched,cut,start,config)
            if frozen is None:
                frozen = fit.copy()
            periods.append(fit.assign(fit="rolling",fit_start_year=start,validation_year=year+1 if year<2023 else pd.NA))
            trial = _fit_edges(candidates,matched,cut,start,config,minimum=min(config["price_event_minima"]))
            trial["metric"] += "_exploratory10"
            periods.append(trial.assign(fit="exploratory10",fit_start_year=start,validation_year=year+1 if year<2023 else pd.NA))
            if year==2023:
                continue
            test_cut = cutoffs.loc[year+1]
            later = matched.loc[matched.dt.gt(cut)&matched.observed_on.le(test_cut)]
            later_pair = later.groupby(PAIR)["day1"].agg(["mean","size"]).rename(columns={"mean":"holdout_effect","size":"holdout_events"})
            for design, method in [("frozen2020",frozen),("trailing3",fit),
                                   ("trailing3_single_A",_fit_edges(candidates,matched,cut,start,config,only_one=True))]:
                for minimum in config["price_event_minima"]:
                    m = method.loc[method.metric.eq("matched_daily_excess")&method.lag.eq(1)&method.n_obs.ge(minimum)].join(later_pair,on=PAIR)
                    m = m.loc[m.n_blocks.ge(5)]
                    observed = m.loc[m.holdout_events.ge(3)]
                    samples.append(dict(train_cut=method.as_of.iloc[0],validation_year=year+1,design=design,min_events=minimum,
                                        candidate_pairs=method[PAIR].drop_duplicates().shape[0],supported_pairs=len(m),
                                        with_three_validation_events=len(observed),sum_validation_pair_events=observed.holdout_events.sum(),
                                        sign_agreement=(np.sign(observed.mean_if_any)==np.sign(observed.holdout_effect)).mean() if len(observed) else np.nan,
                                        rank_spearman=observed.mean_if_any.rank().corr(observed.holdout_effect.rank()) if len(observed)>1 else np.nan))
    return (pd.DataFrame(rows).convert_dtypes(), pd.DataFrame(samples).convert_dtypes(), pd.concat(periods,ignore_index=True),
            pd.concat(matched_all,ignore_index=True), candidate_keys)
