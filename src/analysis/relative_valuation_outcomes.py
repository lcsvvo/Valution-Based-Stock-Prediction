"""Outcome and paired inference contracts for a later approved performance run.

STEP 24's readiness pipeline does not import this module. All inputs here are
caller-supplied and tested with synthetic outcomes.
"""

from itertools import product

import numpy as np
import pandas as pd

IDENTITY = ["market","code","isin","listing_date","spell"]
KEY = ["dt","corp_code"]


def fixed_target_path(anchor, security_path, market_returns, sessions, h, split_end):
    """Evaluate a fixed decision-time fair price using a continuous adjusted-return path."""
    day, price, target = (anchor[key] for key in ("dt","close","estimated_price"))
    day = pd.Timestamp(day)
    sessions = pd.DatetimeIndex(sessions)
    if not sessions.is_unique or not sessions.is_monotonic_increasing or h<=0 or day not in sessions:
        raise ValueError("Expected positive horizon and unique ordered exchange sessions including the anchor.")
    if pd.Timestamp(split_end).year>=2024 or (len(sessions) and sessions[-1].year>=2024):
        raise ValueError("Holdout outcomes must use a separate approved evaluation stage.")
    if not (np.isfinite(price) and np.isfinite(target) and min(price,target)>0):
        raise ValueError("Target and anchor prices must be positive and available.")
    pos = sessions.get_loc(day)
    end = pos+h
    end_day = sessions[end] if end<len(sessions) else pd.NaT
    result = dict(horizon=h,label_end=end_day,market_adjusted_return=np.nan,price_return=np.nan,
                  discount_narrowing=np.nan,observed_sessions=0,first_hit_sessions=np.nan,
                  event_observed=False,at_target_initially=bool(price>=target),status="cross_split_or_incomplete_calendar")
    if pd.isna(end_day) or end_day>pd.Timestamp(split_end):
        return result
    window = sessions[pos+1:end+1]
    if security_path.dt.duplicated().any() or not market_returns.index.is_unique:
        raise ValueError("Duplicate security or market dates cannot define a continuous path.")
    path = security_path.set_index("dt").reindex(window)
    same = path[IDENTITY].eq(pd.Series({col:anchor[col] for col in IDENTITY})).all(axis=1)
    raw = path.adjusted_price_return.to_numpy(float)
    valid = same & path.price_observed.eq(True) & path.price_basis_verified.eq(True)
    valid = valid.to_numpy(bool) & np.isfinite(raw) & (raw>=-1)
    bad = np.flatnonzero(~valid)
    observed = int(bad[0]) if len(bad) else h
    adjusted_index = price*np.cumprod(1+raw[:observed])
    hit = np.flatnonzero(adjusted_index>=target) if price<target else []
    result.update(observed_sessions=observed,first_hit_sessions=int(hit[0]+1) if len(hit) else np.nan,
                  event_observed=bool(len(hit)),status="incomplete_security_path")
    if observed!=h:
        return result
    price_return = adjusted_index[-1]/price-1
    market = market_returns.reindex(window).to_numpy(float)
    market_ok = np.isfinite(market).all() and (market>=-1).all()
    result.update(price_return=price_return,discount_narrowing=(adjusted_index[-1]-price)/target,
        market_adjusted_return=price_return-(np.prod(1+market)-1) if market_ok else np.nan,
        status="complete" if market_ok else "incomplete_market_path")
    return result


def recovery_curve(labels):
    """Keep originally above-target, censored, fully observed and recovered cases distinct."""
    observed = labels.loc[~labels.at_target_initially & labels.observed_sessions.gt(0)].copy()
    observed["time"] = observed.first_hit_sessions.where(observed.event_observed,observed.observed_sessions)
    survival = 1.0
    rows = []
    for time in sorted(observed.time.unique()):
        at_risk = int(observed.time.ge(time).sum())
        event = int((observed.time.eq(time)&observed.event_observed).sum())
        censored = int((observed.time.eq(time)&~observed.event_observed).sum())
        survival *= 1-event/at_risk
        rows.append(dict(sessions=int(time),at_risk=at_risk,hits=event,censored=censored,
                         estimated_cumulative_hit=1-survival))
    return pd.DataFrame(rows)


def model_month_metrics(labeled, quantiles=5):
    """Compute available-sample and all-four common-sample monthly diagnostics."""
    fields = [*KEY,"split","industry_evidence","model","pool","horizon","discount","market_adjusted_return"]
    rows = labeled[fields].loc[labeled.industry_evidence.eq("official_publication")].copy()
    if not rows.empty and pd.to_datetime(rows.dt).dt.year.ge(2024).any():
        raise ValueError("Final holdout is outside STEP 24.")
    rows = rows.loc[np.isfinite(rows.discount)&np.isfinite(rows.market_adjusted_return)]
    common_columns = ["split","dt","corp_code","horizon"]
    native = rows.loc[rows.pool.eq("native") & rows.model.isin(["M1","M2","M3","M4"])]
    joint = rows.loc[(rows.model.eq("M1") & rows.pool.eq("native"))
        | (rows.model.isin(["M2","M3","M4"]) & rows.pool.eq("common_candidates"))].copy()
    if native.duplicated([*common_columns,"model"]).any() or joint.duplicated([*common_columns,"model"]).any():
        raise ValueError("Multiple model outcomes for one issuer-month-horizon.")
    common = joint.groupby(common_columns).model.transform("nunique").eq(4)
    joined = pd.concat([native.assign(sample="native"),joint.loc[common].assign(sample="common_all_four")])
    out = []
    for keys, group in joined.groupby(["split","dt","horizon","model","sample"],sort=True):
        ordered = group.sort_values(["discount","corp_code"])
        n = len(ordered)
        tail = n//quantiles
        distinct = ordered.discount.nunique()>1
        rank_ic = (ordered.discount.rank().corr(ordered.market_adjusted_return.rank())
                   if n>=2 and distinct and ordered.market_adjusted_return.nunique()>1 else np.nan)
        spread = (ordered.market_adjusted_return.iloc[-tail:].mean()-ordered.market_adjusted_return.iloc[:tail].mean()
                  if tail>=2 and distinct else np.nan)
        out.append(dict(zip(["split","dt","horizon","model","sample"],keys))|dict(
            firm_months=n,rank_ic=rank_ic,top_minus_bottom=spread))
    return pd.DataFrame(out)


def _paired_block(values, block, reps, rng, minimum):
    finite = np.isfinite(values)
    n = int(finite.sum())
    if n<minimum or len(values)<block:
        return dict(months=n,estimate=np.nan,ci_low=np.nan,ci_high=np.nan,p_value=np.nan)
    mean = np.mean(values[finite])
    blocks = int(np.ceil(len(values)/block))
    starts = rng.integers(0,len(values),size=(reps,blocks,1))
    i = ((starts+np.arange(block))%len(values)).reshape(reps,-1)[:,:len(values)]
    draws = values[i]
    good = np.isfinite(draws).sum(axis=1)
    boot = np.divide(np.nansum(draws,axis=1),good,out=np.full(reps,np.nan),where=good>0)
    boot = boot[np.isfinite(boot)]
    lo,hi = np.quantile(boot,[.025,.975])
    p = (1+(np.abs(boot-mean)>=abs(mean)).sum())/(1+len(boot))
    return dict(months=n,estimate=mean,ci_low=lo,ci_high=hi,p_value=p)


def paired_inference(metrics, config):
    """Use month blocks of paired model outcomes and Holm for each split's primary family."""
    if metrics.empty:
        return pd.DataFrame()
    comparison, results = ("M1","M2"),[]
    for (split,horizon), group in metrics.loc[metrics["sample"].eq("common_all_four")].groupby(["split","horizon"]):
        blocks = {20:2,60:4,120:7}
        block = blocks[horizon]
        rng = np.random.default_rng(config["bootstrap_seed"]+int(horizon))
        first,last = group.dt.min(),group.dt.max()
        months = pd.period_range(first,last,freq="M")
        group = group.assign(month=pd.to_datetime(group.dt).dt.to_period("M"))
        for comparator,metric in product(comparison,("rank_ic","top_minus_bottom")):
            aligned = group.pivot(index="month",columns="model",values=metric).reindex(index=months,columns=["M4",comparator])
            summary = _paired_block((aligned.M4-aligned[comparator]).to_numpy(float),block,
                                    config["bootstrap_reps"],rng,config["minimum_evaluation_months"])
            results.append(dict(split=split,horizon=horizon,block_months=block,comparator=comparator,metric=metric,
                                p_holm=np.nan,**summary))
    out = pd.DataFrame(results)
    if out.empty:
        return out
    primary = out.loc[out.horizon.eq(config["primary_horizon_sessions"])]
    for _, family in primary.groupby("split"):
        ordered = family.p_value.dropna().sort_values()
        adjusted = np.maximum.accumulate((4-np.arange(len(ordered)))*ordered.to_numpy()).clip(0,1)
        out.loc[ordered.index,"p_holm"] = adjusted
    return out
