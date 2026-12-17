"""05단계의 Notion 우선 EDA. 비교 기준을 바꿨을 때 표본이 얼마나 달라지는지 확인한다."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SHOCK_TAILS = (1, 5, 10)
EARNINGS = ("sales_yoy", "op_income_yoy_over_prior_assets")
LABELS = {
    "sales_yoy": "Sales YoY", "op_income_yoy_over_prior_assets": "Operating income change / prior assets",
    "pbr_diagnostic": "Provider PBR (positive BPS)", "roe_diagnostic_pct": "Usable ROE",
}
COLORS = ("#234a72", "#2a8c79", "#b96b2c")


def summarize_companies(prices, active, tradable_value, quarter):
    """기업별 가격·재무 관측 범위 및 거래대금 근사값. 미래의 관측치를 포함한 EDA 집계다."""
    recorded = prices.notna()
    daily = pd.DataFrame({
        "input_dates": len(prices),
        "active_days": active.sum(),
        "valid_return_days": recorded.sum(),
        "median_close_times_volume_krw": tradable_value.median(),
    })
    daily["missing_return_share_on_active_days"] = 1 - (
        (recorded & active).sum() / daily["active_days"].replace(0, np.nan)
    )
    for label, ordered in (("first_trade_observed", active), ("last_trade_observed", active.iloc[::-1])):
        daily[label] = ordered.idxmax().where(daily["active_days"].gt(0))

    changes = quarter.copy()
    changes["both"] = changes["closing_month"].eq(12) & np.isfinite(changes[list(EARNINGS)]).all(axis=1)
    grouped = changes.groupby("ticker")
    daily = daily.join(grouped.size().rename("quarter_rows"), how="outer")
    daily = daily.join(grouped["both"].sum().rename("valid_earnings_quarters"))
    complete = changes.loc[changes["both"]].assign(
        period=lambda data: data["fiscal_year"].astype(str) + "Q" + data["fiscal_quarter"].astype(str)
    )
    periods = complete.groupby("ticker")["period"].agg(["min", "max"]).rename(columns={
        "min": "first_earnings_quarter", "max": "last_earnings_quarter",
    })
    daily = daily.join(periods)
    daily["missing_joint_earnings_share"] = 1 - daily["valid_earnings_quarters"] / daily["quarter_rows"]
    return daily.rename_axis("ticker").reset_index()


def summarize_shocks(prices, window, min_history):
    """당일 자기 종목을 뺀 평균을 차감하고, 당일 이전 분포로만 충격을 판정한다."""
    counts = prices.notna().sum(axis=1)
    others = prices.rsub(prices.sum(axis=1), axis=0).div(counts.sub(1).where(counts.gt(1)), axis=0)
    residual = prices - others
    history = residual.shift(1).rolling(window, min_periods=min_history)
    # 양의 원시수익률과 양의 초과 움직임을 둘 다 요구한다.
    rising = prices.gt(0) & residual.gt(0)
    tables = []
    for top in SHOCK_TAILS:
        cutoff = history.quantile(1 - top / 100)
        cutoff.iloc[:window] = np.nan
        eligible = residual.notna() & cutoff.notna()
        events = eligible & rising & residual.gt(cutoff)
        annual_counts = eligible.groupby(eligible.index.year).sum().stack()
        annual_events = events.groupby(events.index.year).sum().stack()
        table = pd.concat([annual_counts.rename("eligible_days"), annual_events.rename("events")], axis=1)
        table.index = table.index.set_names(["year", "ticker"])
        table = table.loc[table["eligible_days"].gt(0)].reset_index()
        table["top_pct"] = top
        table["event_share"] = table["events"] / table["eligible_days"]
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarize_feature_distributions(quarter):
    """PBR·ROE와 분기 변화의 개발기간 분포. 업종이나 공시시점을 적용하지 않은 값이다."""
    values = quarter.assign(
        pbr_diagnostic=quarter["pbr_reported"].where(quarter["bps"].gt(0) & quarter["pbr_reported"].gt(0)),
        roe_diagnostic_pct=quarter["roe_pct"].where(quarter["roe_status"].eq("valid")),
    )
    rows = []
    for year, group in values.groupby("fiscal_year"):
        for metric in LABELS:
            sample = group.loc[np.isfinite(group[metric]), metric]
            quantiles = sample.quantile([0.1, 0.5, 0.9])
            rows.append({
                "year": year, "metric": metric, "observations": len(sample),
                "p10": quantiles.loc[0.1], "median": quantiles.loc[0.5], "p90": quantiles.loc[0.9],
            })
    return pd.DataFrame(rows)


def _pair_correlations(values, available, pair_index, n):
    """공통 분기에서만 쌍별 피어슨 상관계수를 계산한다. 한쪽이 상수이면 비워 둔다."""
    data = np.where(available, values, 0)
    mask = available.astype("float64")
    first = (data @ mask.T)[pair_index]
    second = (mask @ data.T)[pair_index]
    first_square = (np.square(data) @ mask.T)[pair_index]
    second_square = (mask @ np.square(data).T)[pair_index]
    cross = (data @ data.T)[pair_index]
    safe_n = np.where(n > 0, n, 1)
    first_variation = first_square - np.square(first) / safe_n
    second_variation = second_square - np.square(second) / safe_n
    defined = (n >= 2) & (first_variation > first_square * 1e-12) & (second_variation > second_square * 1e-12)
    result = np.full(len(n), np.nan)
    result[defined] = (cross[defined] - first[defined] * second[defined] / n[defined]) / np.sqrt(
        first_variation[defined] * second_variation[defined]
    )
    return np.clip(result, -1, 1)


def summarize_correlations(quarter, end_year, levels):
    """최근 20개 분기에서 두 변화 지표가 모두 있는 회사 쌍을 한 번씩 비교한다."""
    data = quarter.loc[
        quarter["closing_month"].eq(12) & quarter["fiscal_year"].between(end_year - 4, end_year)
    ].copy()
    data["period"] = pd.PeriodIndex.from_fields(year=data["fiscal_year"], quarter=data["fiscal_quarter"], freq="Q-DEC")
    series = [data.pivot(index="ticker", columns="period", values=metric).to_numpy() for metric in EARNINGS]
    both = np.isfinite(series[0]) & np.isfinite(series[1])
    keep = both.any(axis=1)
    both = both[keep]
    pair_index = np.triu_indices(len(both), k=1)
    float_mask = both.astype("float64")
    n = (float_mask @ float_mask.T)[pair_index].astype("int16")
    edges = np.linspace(-1, 1, 21)
    rows = []
    for metric, values in zip(EARNINGS, series):
        correlation = _pair_correlations(values[keep], both, pair_index, n)
        for level in levels:
            enough = n >= level
            sample = correlation[enough & np.isfinite(correlation)]
            counts, _ = np.histogram(sample, bins=edges)
            median = np.median(sample) if len(sample) else np.nan
            for i, count in enumerate(counts):
                rows.append({
                    "end_year": end_year, "metric": metric, "min_common_quarters": level,
                    "eligible_pairs": int(enough.sum()), "defined_pairs": len(sample),
                    "median_correlation": median, "bin_left": edges[i], "bin_right": edges[i + 1],
                    "pairs_in_bin": int(count),
                })
    return pd.DataFrame(rows)


def plot_priority(tables):
    """표에 있는 분포만 그림에 사용한다."""
    figures = {}
    coverage = tables["company_coverage"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, key, title, scale in (
        (axes[0], "valid_return_days", "Valid return days", 1),
        (axes[1], "valid_earnings_quarters", "Valid earnings quarters", 1),
        (axes[2], "missing_return_share_on_active_days", "Missing returns on active days (%)", 100),
    ):
        ax.hist(coverage[key].dropna() * scale, bins=20, color=COLORS[0])
        ax.set(xlabel=title, ylabel="Companies")
    figures["company_data_coverage"] = fig
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    liquidity = coverage["median_close_times_volume_krw"].dropna()
    ax.hist(np.log10(liquidity[liquidity.gt(0)]), bins=24, color=COLORS[1])
    ax.set(xlabel="Log10 median close × volume (KRW)", ylabel="Companies", title="Approximate traded value by company")
    figures["company_traded_value"] = fig
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    annual = tables["a_event_sensitivity"].groupby(["year", "top_pct"])["events"].sum().unstack()
    for top, color in zip(SHOCK_TAILS, COLORS):
        ax.plot(annual.index, annual[top], "o-", color=color, label=f"Top {top}%")
    ax.set(xlabel="Year", ylabel="Events", title="A. Preliminary shocks after subtracting the market proxy")
    ax.legend()
    figures["a_event_sensitivity"] = fig

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
    correlations = tables["earnings_pair_correlations"]
    for ax, metric in zip(axes, EARNINGS):
        for (threshold, data), color in zip(correlations.loc[correlations["metric"].eq(metric)].groupby("min_common_quarters"), COLORS):
            share = data["pairs_in_bin"] / data["defined_pairs"].replace(0, np.nan)
            edges = np.r_[data["bin_left"], data["bin_right"].iloc[-1]]
            ax.stairs(share * 100, edges, color=color, label=f"At least {threshold} quarters")
        ax.set(xlabel="Pearson correlation", title=LABELS[metric])
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Pairs in interval (%)")
    figures["earnings_correlations"] = fig
    return figures
