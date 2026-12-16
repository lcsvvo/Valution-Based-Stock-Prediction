"""Performance and paired calendar-block inference for the VQM investment audit."""

import numpy as np
import pandas as pd

from .vqm_recovery_statistics import confidence


def statistics(rows, initial, annual, report):
    rows = rows.sort_values("dt")
    result = report.daily_stats(rows, initial, annual)
    result["pre_cost_same_fills_return"] = rows.no_cost_nav_krw.iloc[-1]/initial-1
    daily = rows.nav_krw/rows.nav_krw.shift(fill_value=initial)-1
    result["daily_win_rate"] = daily.gt(0).mean()
    quotes = rows.groupby(rows.dt.dt.to_period("M")).nav_krw.last()
    result["monthly_win_rate"] = (quotes/quotes.shift(fill_value=initial)-1).gt(0).mean()
    if rows.cost_krw.notna().all():
        rebalances = rows.loc[rows.signal_date.ne(rows.signal_date.shift())]
        result.update(cost_krw=rows.cost_krw.sum(), mean_rebalance_turnover=rebalances.turnover.mean(),
                      mean_daily_cash_weight=rows.cash_weight.mean(), min_cash_krw=rows.cash_krw.min(),
                      unresolved_mark_krw=rows.unresolved_mark_krw.iloc[-1],
                      zero_recovery_return=rows.zero_recovery_nav_krw.iloc[-1]/initial-1)
    return result


def portfolio_tables(baseline, excluded, pnl, scenarios, settings, report, previous):
    initial, annual = settings["execution"]["initial_krw"], settings["reporting"]["annual_sessions"]
    reference = previous.table("daily_portfolio_nav").query("model in ['B','KOSPI']").copy()
    reference["dt"] = pd.to_datetime(reference.dt)
    actual = baseline.sort_values(["model", "dt"], ignore_index=True).copy()
    previous.require(actual.dt.min() == reference.dt.min() and actual.dt.max() == reference.dt.max(), "STEP45 period changed")
    expected = pd.DatetimeIndex(reference.loc[reference.model.eq("B"), "dt"])
    previous.require(len(expected) == 684 and all(pd.DatetimeIndex(rows.dt).equals(expected)
                     for _, rows in actual.groupby("model")), "Unequal session coverage")
    actual["no_cost_nav_krw"] = actual.nav_krw+actual.groupby("model").cost_krw.cumsum()
    daily = pd.concat([actual, reference], ignore_index=True)
    monthly, _ = report.period_returns(daily, initial)
    report_rows = []
    kospi = monthly.loc[monthly.model.eq("KOSPI")].set_index("period").net_return
    monthly["kospi"] = monthly.period.map(kospi)
    monthly["market_state"] = np.where(monthly.kospi.gt(0), "up", "non_up")
    monthly["excess_vs_kospi"] = monthly.net_return-monthly.kospi
    b = monthly.loc[monthly.model.eq("B")].set_index("period").net_return
    monthly["excess_vs_low_volatility"] = monthly.net_return-monthly.period.map(b)
    for model, rows in daily.groupby("model"):
        stats = statistics(rows, initial, annual, report)
        section = monthly.loc[monthly.model.eq(model)]
        by_regime = section.groupby("market_state").excess_vs_kospi.mean()
        report_rows.append(dict(model=model, **stats, excess_vs_kospi_monthly_mean=section.excess_vs_kospi.mean(),
                                excess_in_up_market=by_regime.get("up", np.nan),
                                excess_in_non_up_market=by_regime.get("non_up", np.nan)))
    performance = pd.DataFrame(report_rows)
    perf = performance.set_index("model")
    baseline_return = perf.net_return
    performance["endpoint_vs_kospi"] = performance.net_return-baseline_return.KOSPI
    performance["endpoint_vs_low_volatility"] = performance.net_return-baseline_return.B
    excluded = excluded.sort_values(["model", "dt"], ignore_index=True)
    previous.require(all(pd.DatetimeIndex(rows.dt).equals(expected) for _, rows in excluded.groupby("model")),
                     "Exclusions changed the session calendar")
    excluded["no_cost_nav_krw"] = excluded.nav_krw+excluded.groupby("model").cost_krw.cumsum()
    impact = pd.DataFrame([dict(scenario=model, **statistics(rows, initial, annual, report))
                           for model, rows in excluded.groupby("model")]).merge(scenarios, on="scenario", validate="one_to_one")
    impact["delta_vs_intact"] = impact.net_return-impact.model.map(baseline_return)
    no_effect = impact.loc[impact.excluded_selection_rows.eq(0)]
    previous.require(np.allclose(no_effect.delta_vs_intact, 0, atol=1e-12, rtol=0), "Absent exclusions changed NAV")
    concentration = []
    for model, rows in pnl.groupby("model"):
        for k in (1, 3, 5):
            top = rows.head(k)
            concentration.append(dict(model=model, top_k=k, codes="|".join(top.code),
                                      net_share=top.net_share.sum(min_count=1), gain_share=top.gain_share.sum(),
                                      pnl_krw=top.net_pnl_krw.sum(), invested_codes=len(rows),
                                      positive_share=rows.net_pnl_krw.gt(0).mean(),
                                      median_company_pnl_krw=rows.net_pnl_krw.median(),
                                      total_pnl_krw=rows.net_pnl_krw.sum()))
    daily = daily[["model", "dt", "nav_krw", "no_cost_nav_krw", "cash_krw", "zero_recovery_nav_krw"]]
    return performance, monthly, daily, impact, pd.DataFrame(concentration)


def paired_sharpe(returns, settings):
    """Block-resample paired daily moments by calendar month and test their delta-method contrast."""
    x = returns.to_numpy()
    n = len(x)
    annual = np.sqrt(settings["reporting"]["annual_sessions"])
    m = x.mean(axis=0)
    d = x.std(axis=0, ddof=0)
    factor = annual*np.sqrt((n-1)/n)
    delta = factor*(m[0]/d[0]-m[1]/d[1])
    influence = factor*((x-m)/d-m*((x-m)**2-d**2)/(2*d**3))
    months = returns.index.to_period("M").to_timestamp()
    by_month = pd.DataFrame(influence, index=months).groupby(level=0).sum()
    proxy = (by_month.iloc[:, 0]-by_month.iloc[:, 1])*len(by_month)/n+delta
    infer = confidence(proxy, settings)
    daily = pd.DataFrame(dict(n=1, a=x[:, 0], b=x[:, 1], aa=x[:, 0]**2, bb=x[:, 1]**2), index=months)
    sums = daily.groupby(level=0).sum().to_numpy()
    nmonths = len(sums)
    config = settings["evaluation"]
    draws, block = config["bootstrap_draws"], config["bootstrap_block_months"]
    rng = np.random.default_rng(settings["seed"])
    anchors = rng.integers(nmonths, size=(draws, int(np.ceil(nmonths/block)), 1))
    picked = ((anchors+np.arange(block)) % nmonths).reshape(draws, -1)[:, :nmonths]
    length, a, b, aa, bb = sums[picked].sum(axis=1).T
    mean_a, mean_b = a/length, b/length
    valid = (aa/length > mean_a**2) & (bb/length > mean_b**2)
    boot = annual*np.sqrt((length[valid]-1)/length[valid])*(
        mean_a[valid]/np.sqrt(aa[valid]/length[valid]-mean_a[valid]**2)
        -mean_b[valid]/np.sqrt(bb[valid]/length[valid]-mean_b[valid]**2))
    lo, hi = np.quantile(boot, [.025, .975])
    return {**infer, "delta": delta, "ci_low": lo, "ci_high": hi}


def statistical_tests(ic, monthly, daily, pairs, settings, data):
    output, series = [], []
    wide = monthly.pivot(index="period", columns="model", values="net_return")
    wide.index = pd.to_datetime(wide.index)
    invested = daily.pivot(index="dt", columns="model", values="nav_krw")
    returns = invested/invested.shift(fill_value=settings["execution"]["initial_krw"])-1
    for a, b in [*pairs, ("C", "B"), ("C", "KOSPI")]:
        comparison = wide[a]-wide[b]
        output.append(dict(sample="S9" if b not in ["B", "KOSPI"] else "external_benchmark", metric="monthly_net_return",
                           left=a, right=b, **confidence(comparison, settings)))
        output.append(dict(sample="S9" if b not in ["B", "KOSPI"] else "external_benchmark", metric="sharpe",
                           left=a, right=b, **paired_sharpe(returns[[a, b]], settings)))
        if b not in ("B", "KOSPI"):
            for sample in ["S9", "VQM7"]:
                months = ic.loc[ic["sample"].eq(sample)].pivot(index="month", columns="model_id", values="rank_ic")
                for m in ["rank_ic", "spread"]:
                    values = months if m=="rank_ic" else ic.loc[ic["sample"].eq(sample)].pivot(
                        index="month", columns="model_id", values="spread")
                    signal_delta = (values[a]-values[b]).dropna()
                    if not signal_delta.empty:
                        output.append(dict(sample=sample, metric=m, left=a, right=b, **confidence(signal_delta, settings)))
                    series.append(pd.DataFrame(dict(kind=m, sample=sample, month=values.index, left=a, right=b,
                                                    left_signal_metric=values[a].to_numpy(),
                                                    right_signal_metric=values[b].to_numpy(),
                                                    delta=(values[a]-values[b]).to_numpy())))
            for state, dates in [("KOSPI_up", wide.index[wide.KOSPI.gt(0)]),
                                 ("KOSPI_non_up", wide.index[wide.KOSPI.le(0)])]:
                output.append(dict(sample="S9", metric=state, left=a, right=b,
                                   **confidence(comparison.loc[dates], settings)))
        series.append(pd.DataFrame(dict(kind="pair", month=wide.index, left=a, right=b,
                                        net_return=wide[a].to_numpy(), baseline_return=wide[b].to_numpy(),
                                        delta=comparison.to_numpy())))
    detail = monthly.rename(columns={"model": "left"}).assign(kind="strategy", month=pd.to_datetime(monthly.period))
    result = pd.DataFrame(output)
    result["hac_se"] = result.delta.div(result.t_nw2.where(result.t_nw2.ne(0))).abs()
    result["p_holm"] = result.groupby(["sample", "metric"]).p.transform(data.ablation.holm)
    return result, pd.concat([detail, *series], ignore_index=True)
