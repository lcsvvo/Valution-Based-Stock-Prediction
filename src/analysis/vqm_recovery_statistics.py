"""Common-support inference and audit tables for VQM recovery."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t


CONTRASTS = [
    ("C", "V"), ("C", "A"), ("C", "M1"), ("VQ", "V"), ("VM", "V"), ("C", "VQ"), ("C", "VM"),
    ("V_margin", "V"), ("V_sales", "V"), ("C", "C_no_margin"), ("QM", "QM_no_margin"),
    ("D", "V"), ("C", "QM"), ("C", "C_no_low_pbr"), ("C", "C_no_m1"),
]
METRICS = ["level2", "level3", "discount_narrowing", "discount_closed",
           "stock_positive", "excess_positive", "excess_return", "operating_margin_change", "revenue_yoy_change"]


def confidence(series, settings):
    """Keep missing calendar positions in both the HAC and the circular bootstrap."""
    month = series.index.to_period("M")
    calendar = pd.period_range(month.min(), month.max(), freq="M")
    x = pd.Series(series.to_numpy(), index=month).reindex(calendar).to_numpy()
    valid = np.isfinite(x)
    n = valid.sum()
    center = np.nanmean(x)
    if n < 6:
        return dict(months=n, delta=center, ci_low=np.nan, ci_high=np.nan, t_nw2=np.nan, p=np.nan)
    errors = np.where(valid, x-center, 0)
    lags = settings["evaluation"]["newey_west_lags"]
    variance = errors@errors
    for lag in range(1, lags+1):
        variance += 2*(1-lag/(lags+1))*(errors[lag:]@errors[:-lag])
    t = center*n/np.sqrt(variance) if variance > 0 else np.nan
    block = settings["evaluation"]["bootstrap_block_months"]
    draws = settings["evaluation"]["bootstrap_draws"]
    rng = np.random.default_rng(settings["seed"])
    starts = rng.integers(len(x), size=(draws, int(np.ceil(len(x)/block)), 1))
    ids = ((starts+np.arange(block)) % len(x)).reshape(draws, -1)[:, :len(x)]
    samples = x[ids]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.nansum(samples, axis=1)[counts > 0]/counts[counts > 0]
    low, high = np.quantile(means, [.025, .975])
    return dict(months=n, delta=center, ci_low=low, ci_high=high, t_nw2=t,
                p=2*student_t.sf(abs(t), n-1) if np.isfinite(t) else np.nan)


def outcome_summary(value):
    rows = []
    for (sample, model), picks in value.groupby(["sample", "model"]):
        initial = picks.loc[picks.initial_discount]
        for scope, group in [("all", picks), ("discounted", initial), *initial.groupby("depth", observed=True)]:
            row = dict(sample=sample, model=model, scope=scope, rows=len(group), initial_m1_mean=group.m1.mean(),
                       initial_m1_median=group.m1.median())
            for metric in METRICS:
                observed = group[metric].dropna()
                row[f"{metric}_n"] = len(observed)
                row[f"{metric}_mean"] = observed.mean()
                row[f"{metric}_median"] = observed.median()
            for field in ("level2", "level3"):
                successes = int(group[field].eq(1).sum())
                missing = int(group[field].isna().sum())
                row[f"{field}_successes"] = successes
                row[f"{field}_rate_bound_low"] = successes/len(group)
                row[f"{field}_rate_bound_high"] = (successes+missing)/len(group)
            if scope == "all":
                for status, counts in group.return_status.value_counts().items():
                    row[f"return_{status}"] = counts
                reason = np.select([group.return_status.eq("end_beyond_data"), group.end.isna(),
                                    group.industry.isna() | ~group.industry.eq(group.industry_end),
                                    ~group.discount_observed],
                                   ["end_beyond_data", "endpoint_unavailable", "industry_unmatched",
                                    "pbr_or_m1_unusable"], default="observed")
                for status, count in pd.Series(reason).value_counts().items():
                    row[f"discount_{status}"] = count
                for status, count in group.decomposition_status.value_counts().items():
                    row[f"basis_{status}"] = count
            rows.append(row)
    return pd.DataFrame(rows)


def paired_cells(left, right, metric, matched, settings):
    strata = ["month", "market", "industry", "depth"] if matched else ["month", "market"]
    required = [*strata, metric, "m1"]
    a = left.dropna(subset=required)
    b = right.dropna(subset=required)
    # For unstable YoY ratio tails, estimate contrasts of cell medians.
    stat = "median" if metric in ("operating_margin_change", "revenue_yoy_change") else "mean"
    def aggregate(rows):
        return rows.groupby(strata, observed=True).agg(rate=(metric, stat), n=(metric, "size"), m1=("m1", "mean"))
    cell = aggregate(a).merge(aggregate(b), left_index=True, right_index=True, suffixes=("_a", "_b"))
    if cell.empty:
        return dict(pre_a=len(a), pre_b=len(b), cells=0, months=0)
    mass = cell[["n_a", "n_b"]].min(axis=1) if matched else pd.Series(1, index=cell.index)
    weights = mass/mass.groupby(level="month").transform("sum")
    monthly = cell[["rate_a", "rate_b", "m1_a", "m1_b"]].mul(weights, axis=0).groupby(level="month").sum()
    return dict(pre_a=len(a), pre_b=len(b), matched_a=int(cell.n_a.sum()), matched_b=int(cell.n_b.sum()),
                cells=len(cell), matched_mass=int(mass.sum()), raw_initial_a=a.m1.mean(), raw_initial_b=b.m1.mean(),
                matched_initial_a=monthly.m1_a.mean(), matched_initial_b=monthly.m1_b.mean(),
                rate_a=monthly.rate_a.mean(), rate_b=monthly.rate_b.mean(),
                **confidence(monthly.rate_a-monthly.rate_b, settings))


def nearby_pairs(left, right, metric, settings, caliper=.025, distinct=False):
    """Maximize pairs first, then minimize initial-discount distances within each cell."""
    strata = ["month", "market", "industry", "depth"]
    required = [*strata, metric, "m1"]
    a = left.dropna(subset=required).sort_values("security_id")
    b = right.dropna(subset=required).sort_values("security_id")
    if distinct:
        key = ["month", "security_id"]
        shared = pd.MultiIndex.from_frame(a[key]).intersection(pd.MultiIndex.from_frame(b[key]))
        a = a.loc[~pd.MultiIndex.from_frame(a[key]).isin(shared)]
        b = b.loc[~pd.MultiIndex.from_frame(b[key]).isin(shared)]
    left_cells = dict(tuple(a.groupby(strata, observed=True)))
    right_cells = dict(tuple(b.groupby(strata, observed=True)))
    result = []
    for cell in sorted(left_cells.keys() & right_cells.keys()):
        l, r = left_cells[cell], right_cells[cell]
        distance = np.abs(l.m1.to_numpy()[:, None]-r.m1.to_numpy())
        identical = l.security_id.to_numpy()[:, None] == r.security_id.to_numpy()
        allowed = distance <= caliper
        i, j = linear_sum_assignment(np.where(allowed, distance, 1e4))
        keep = allowed[i, j]
        if keep.any():
            lk, rk = l.iloc[i[keep]], r.iloc[j[keep]]
            result.append(pd.DataFrame(dict(month=cell[0], rate_a=lk[metric].to_numpy(),
                                            rate_b=rk[metric].to_numpy(), m1_a=lk.m1.to_numpy(),
                                            m1_b=rk.m1.to_numpy(), absolute_gap=distance[i[keep], j[keep]],
                                            identical=identical[i[keep], j[keep]])))
    initial = dict(pre_a=len(a), pre_b=len(b), raw_initial_a=a.m1.mean(), raw_initial_b=b.m1.mean())
    if not result:
        return dict(**initial, cells=0, months=0)
    paired = pd.concat(result, ignore_index=True)
    monthly = paired.groupby("month").mean()
    return dict(**initial, cells=len(result), matched_a=len(paired), matched_b=len(paired), matched_mass=len(paired),
                matched_initial_a=monthly.m1_a.mean(), matched_initial_b=monthly.m1_b.mean(),
                matched_pair_abs_gap=paired.absolute_gap.mean(), identical_pairs=int(paired.identical.sum()),
                rate_a=monthly.rate_a.mean(),
                rate_b=monthly.rate_b.mean(), **confidence(monthly.rate_a-monthly.rate_b, settings))


def recovery_tables(value, exclusion, settings, data):
    summary = outcome_summary(value)
    records, margin, attribution = [], [], []
    fields = ["level2", "level3", "discount_narrowing", "excess_return",
              "stock_positive", "excess_positive", "discount_closed",
              "operating_margin_change", "revenue_yoy_change"]
    for sample, sample_rows in value.groupby("sample"):
        if sample == "S9":
            # Use the published profit ranking only as an ex-post sensitivity.
            scenarios = {0: sample_rows}
            for k in (1, 3, 5, 10):
                ranked = exclusion.loc[exclusion.model.eq("C") & exclusion.excluded.eq(k), "codes"].iat[0]
                scenarios[k] = sample_rows.loc[~sample_rows.code.isin(ranked.split("|"))]
        else:
            scenarios = {0: sample_rows}
        for cutoff, rows in scenarios.items():
            base = rows.loc[rows.initial_discount]
            models = dict(tuple(base.groupby("model")))
            comparisons = CONTRASTS if cutoff == 0 else [("C", "V")]
            for a, b in comparisons:
                for matched in (False, True):
                    for metric in (fields if cutoff == 0 else ["level2", "level3", "excess_return"]):
                        result = paired_cells(models[a], models[b], metric, matched, settings)
                        records.append(dict(sample=sample, model=a, reference=b, scope="discounted",
                                            excluded_top_c=cutoff, matched=matched, metric=metric,
                                            method="common_bins" if matched else "market_month", **result))
                for metric in ("level2", "level3", "excess_return"):
                    result = nearby_pairs(models[a], models[b], metric, settings)
                    records.append(dict(sample=sample, model=a, reference=b, scope="discounted",
                                        excluded_top_c=cutoff, matched=True, metric=metric,
                                        method="nearest_2p5pp", **result))
                    if (a, b) == ("C", "V"):
                        distinct = nearby_pairs(models[a], models[b], metric, settings, distinct=True)
                        records.append(dict(sample=sample, model=a, reference=b, scope="discounted",
                                            excluded_top_c=cutoff, matched=True, metric=metric,
                                            method="nearest_distinct_2p5pp", **distinct))
            if cutoff == 0:
                all_models = dict(tuple(rows.groupby("model")))
                for a, b in CONTRASTS[:7]:
                    for metric in ["level2", "level3"]:
                        left, right = [all_models[g].assign(**{metric: all_models[g][metric].where(
                            all_models[g].initial_discount, 0)}) for g in (a, b)]
                        result = paired_cells(left, right, metric, False, settings)
                        records.append(dict(sample=sample, model=a, reference=b, scope="all_joint_event",
                                            excluded_top_c=0, matched=False, metric=metric,
                                            method="market_month", **result))
    for model in ("A", "V", "VQ", "VM", "C", "D"):
        rows = value.loc[value["sample"].eq("S9") & value.initial_discount & value.model.eq(model)].copy()
        rows["margin_group"] = np.where(rows.operating_margin.gt(0), "positive", "nonpositive")
        for (depth, bucket), group in rows.groupby(["depth", "margin_group"], observed=True):
            margin.append(dict(model=model, kind="within_depth", depth=depth, group=bucket, rows=len(group),
                               **{f"{k}_{s}": getattr(group[k], s)() for k in fields for s in ("mean", "count", "median")}))
        high, low = [rows.loc[rows.margin_group.eq(g)] for g in ("positive", "nonpositive")]
        for metric in ("level2", "level3", "excess_return", "operating_margin_change", "revenue_yoy_change"):
            margin.append(dict(model=model, kind="matched_positive_minus_nonpositive", metric=metric,
                               **paired_cells(high, low, metric, True, settings)))
        for pattern, subset in [("all", rows), ("narrowed", rows.loc[rows.level2.eq(1)]),
                                ("not_narrowed", rows.loc[rows.level2.eq(0)])]:
            for estimand, block, components in [
                ("pbr_and_peer", subset.loc[subset.discount_observed], ["firm_attribution", "peer_attribution"]),
                ("same_share_basis", subset.loc[subset.discount_observed & subset.log_price.notna()],
                 ["price_attribution", "bps_attribution", "peer_attribution", "pbr_rounding_attribution"]),
            ]:
                for col in ["discount_narrowing", *components]:
                    attribution.append(dict(model=model, pattern=pattern, estimand=estimand, component=col,
                                            n=block[col].count(), mean=block[col].mean(), median=block[col].median()))
            for field, support in [("narrowing_without_price_rise", subset.stock_return.notna()),
                                   ("narrowing_with_bps_decline", subset.log_bps.notna()),
                                   ("narrowing_with_peer_decline", subset.log_peer_pbr.notna())]:
                block = subset.loc[support & subset.level2.notna()]
                attribution.append(dict(model=model, pattern=pattern, estimand="event_frequency", component=field,
                                        n=len(block), mean=block[field].mean(), median=np.nan))
    contrasts = pd.DataFrame(records)
    families = ["sample", "scope", "excluded_top_c", "method", "metric"]
    contrasts["p_holm"] = contrasts.groupby(families)["p"].transform(data.ablation.holm)
    margins = pd.DataFrame(margin)
    adjusted = margins.kind.eq("matched_positive_minus_nonpositive")
    margins.loc[adjusted, "p_holm"] = margins.loc[adjusted].groupby("metric").p.transform(data.ablation.holm)
    return summary, contrasts, margins, pd.DataFrame(attribution)


def nav_performance(rows):
    values = np.r_[100_000_000., rows.sort_values("dt").nav_krw.to_numpy()]
    returns = values[1:]/values[:-1]-1
    return dict(replay_return=values[-1]/values[0]-1,
                mdd=(values/np.maximum.accumulate(values)-1).min(),
                sharpe=np.sqrt(252)*returns.mean()/returns.std(ddof=1))


def pnl_tables(previous):
    from src.private_evidence import read_evidence

    case_code = read_evidence("valuation_contribution_case_code")
    stage = previous.ROOT / previous.OUTPUT / "tables"
    pnl = pd.read_csv(stage / "company_pnl.csv", dtype={"code": str})
    nav = pd.read_csv(stage / "cash_exclusion_nav.csv", parse_dates=["dt"])
    exclusion = pd.read_csv(stage / "concentration.csv", dtype={"codes": str})
    published = previous.table("company_profit_loss_contribution")
    pnl = pnl.merge(published[["model", "security_id", "industry"]], on=["model", "security_id"], validate="one_to_one")
    records, industries, additional = [], [], []
    for model, rows in pnl.groupby("model"):
        gains = rows.loc[rows.net_pnl_krw.gt(0)].sort_values(["net_pnl_krw", "security_id"], ascending=[False, True])
        gross_gain = gains.net_pnl_krw.sum()
        net = rows.net_pnl_krw.sum()
        ranked = rows.sort_values(["net_pnl_krw", "security_id"], ascending=[False, True]).reset_index(drop=True)
        for place, row in enumerate(ranked.itertuples(), start=1):
            records.append(dict(model=model, rank=place, code=row.code, security_id=row.security_id,
                                company_name=row.company_name, net_pnl_krw=row.net_pnl_krw, positive_rate=len(gains)/len(rows),
                                pnl_median_krw=rows.net_pnl_krw.median(), net_share=row.net_pnl_krw/net,
                                gain_share=max(row.net_pnl_krw, 0)/gross_gain))
        for industry, group in rows.groupby("industry", dropna=False):
            industry_net = group.net_pnl_krw.sum()
            industries.append(dict(model=model, industry=industry, securities=len(group), net_pnl_krw=industry_net,
                                   net_share=industry_net/net, gain_share=group.net_pnl_krw.clip(lower=0).sum()/gross_gain))
        for top in (1, 3, 5, 10):
            removed = gains.head(top)
            amount = removed.net_pnl_krw.sum()
            additional.append(dict(model=model, excluded=top, codes="|".join(removed.code),
                                   gain_share=amount/gross_gain, net_share=amount/net))
    impact = []
    for (model, excluded), rows in nav.groupby(["model", "excluded"]):
        impact.append(dict(model=model, excluded=excluded, **nav_performance(rows)))
    impact = pd.DataFrame(impact)
    check = impact.merge(exclusion[["model", "excluded", "replay_return"]], on=["model", "excluded"],
                         suffixes=("", "_prior"), validate="one_to_one")
    previous.require(np.allclose(check.replay_return, check.replay_return_prior, atol=1e-12, rtol=0)
                     and len(check) == len(exclusion), "Cash exclusion NAV does not reconcile")
    impact = impact.merge(pd.DataFrame(additional), on=["model", "excluded"], how="outer", validate="one_to_one")
    ledger = previous.table("transaction_ledger")
    verified_case = ledger.loc[ledger.code.eq(case_code) & ledger.filled_quantity.gt(0),
                         ["model", "trade_date", "trade_type", "side", "raw_trade_price", "filled_quantity",
                          "trade_notional_krw", "transaction_cost_krw"]].copy()
    daily = verified_case.trade_notional_krw.where(verified_case.side.eq("sell"), -verified_case.trade_notional_krw)
    verified_case["cash_flow_krw"] = daily-verified_case.transaction_cost_krw
    dividends = previous.table("corporate_action_audit")
    dividends = dividends.loc[dividends.code.eq(case_code) & dividends.event.eq("cash_dividend"),
                              ["model", "dt", "amount_krw"]].rename(columns={"dt": "trade_date",
                                                                             "amount_krw": "cash_flow_krw"})
    verified_case = pd.concat([verified_case, dividends.assign(trade_type="cash_dividend")], ignore_index=True)
    verified_case = verified_case.sort_values(["model", "trade_date"])
    verified_case["cumulative_cash_flow_krw"] = verified_case.groupby("model").cash_flow_krw.cumsum()
    return pd.DataFrame(records), pd.DataFrame(industries), verified_case, impact
