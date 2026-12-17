"""Plot the STEP 42 coverage, rank metrics, error metrics and model diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .vqcm_baseline_metrics import BASELINES, QUINTILES
from .vqcm_feature_selection_figures import korean_font, save


PERIODS = ["학습 2014–2021", "내부 검증 2022–2023"]
COLORS = ["#245981", "#bd612e", "#2d7865", "#936b92", "#b1973e", "#486c73"]
MODELS = {"E01": "Elastic Net · 9개", "E02": "Elastic Net · 9개", "E03": "Elastic Net · 10개",
          "E04": "LightGBM · 9개", "E05": "LightGBM · 9개", "E06": "LightGBM · 10개",
          "E07": "Elastic Net · 결측 허용", "E08": "LightGBM · 결측 허용"}
LABELS = {**BASELINES, **MODELS}


def percent(value):
    return 100 * value


def column_bars(ax, frame, field, label, *, horizontal=False, multiplier=1.):
    position = np.arange(len(frame))
    values = frame[field] * multiplier
    colors = ["#b75b45" if x < 0 else "#285e80" for x in values.fillna(0)]
    if horizontal:
        ax.barh(position, values, color=colors, height=.68)
        ax.set_yticks(position, frame[label])
        ax.invert_yaxis()
        ax.axvline(0, color="#687783", linewidth=.65)
        ax.grid(axis="x", alpha=.18)
    else:
        ax.bar(position, values, color=colors, width=.68)
        ax.set_xticks(position, frame[label], rotation=35, ha="right")
        ax.axhline(0, color="#687783", linewidth=.65)
        ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)


def paired_bars(ax, matrix, names, labels, *, percent_values=False, limits=None):
    positions = np.arange(len(matrix))
    count = len(matrix.columns)
    width = .75 / count
    for j, key in enumerate(matrix):
        values = matrix[key] * (100 if percent_values else 1)
        ax.barh(positions + width * (j - (count - 1) / 2), values,
                height=width * .93, color=COLORS[j], label=labels[j])
    ax.set_yticks(positions, [names.get(name, name) for name in matrix.index])
    ax.invert_yaxis()
    ax.axvline(0, color="#687783", linewidth=.65)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    if limits:
        ax.set_xlim(limits)


def s2_validation(tables):
    frames = [tables["baseline_performance"], tables["model_performance_summary"]]
    return (pd.concat(frames).query("sample_id=='S2' and prediction_kind=='validation'")
            .assign(label=lambda data: data.model_id.map(LABELS)))


def plot_coverage(tables, names):
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 6.4), layout="constrained")
    cover = tables["sample_coverage"]
    values = cover.pivot(index="sample", columns="split", values="share")
    paired_bars(left, values.reindex(["S1", "S2", "S3"]),
                {"S1": "S1 · 핵심 9개", "S2": "S2 · RIM 포함 10개", "S3": "S3 · 결측 허용"},
                PERIODS, percent_values=True, limits=(0, 104))
    left.set(xlabel="신호일 거래 적격 표본 중 비율 (%)", title="RIM 추가와 결측 허용에 따른 표본")
    paired_bars(right, values.reindex(list(names)), names, PERIODS, percent_values=True, limits=(0, 104))
    right.set(xlabel="시점 검증 가용률 (%)", title="설명변수별 확보율")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    return figure


def plot_ranks(tables):
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.5, 7.1), layout="constrained")
    scores = s2_validation(tables).dropna(subset="mean_rank_ic").sort_values("mean_rank_ic", ascending=False)
    column_bars(left, scores, "mean_rank_ic", "label", horizontal=True)
    left.set(xlabel="평균 월별 Rank IC", title="내부 검증 · S2 동일 표본")
    grid = tables["cross_validation_results"].query("selected and model_id in ['E02','E03','E05','E06']")
    for i, (model, part) in enumerate(grid.groupby("model_id", sort=True)):
        right.plot(part.fold_id, part.mean_rank_ic, marker="o", linewidth=1.6, color=COLORS[i], label=LABELS[model])
    right.set_xticks(sorted(grid.fold_id.unique()))
    right.set(xlabel="학습 구간 내부 검증 연도", ylabel="평균 월별 Rank IC", title="학습 구간 시간순 검증 · S2")
    right.axhline(0, color="#687783", linewidth=.7)
    right.grid(alpha=.17)
    right.legend(frameon=False, loc="best")
    return figure


def plot_time_and_distribution(tables):
    focus = ["B2", "B5", "B6", "E03", "E06"]
    data = tables["monthly_rank_ic"].query(
        "sample_id=='S2' and prediction_kind=='validation' and market=='pooled' and model_id in @focus"
    ).assign(month=lambda frame: pd.to_datetime(frame.month))
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for i, model in enumerate(focus):
        subset = data.loc[data.model_id.eq(model)].sort_values("month")
        left.plot(subset.month, subset.rank_ic, color=COLORS[i], label=LABELS[model], linewidth=1.6)
    left.set(title="내부 검증의 월별 Rank IC · S2", xlabel="신호 월", ylabel="Rank IC")
    left.tick_params(axis="x", labelrotation=30)
    left.legend(frameon=False, fontsize=9, ncol=2)
    series = [data.loc[data.model_id.eq(model), "rank_ic"].dropna() for model in focus]
    right.boxplot(series, vert=False, patch_artist=True,
                  boxprops={"facecolor": "#afc5d3"}, medianprops={"color": "#a64e38", "linewidth": 1.7})
    right.set_yticks(range(1, len(focus) + 1), [LABELS[key] for key in focus])
    right.set(title="동일 표본의 월간 Rank IC 분포", xlabel="Rank IC")
    right.axvline(0, color="#687783", linewidth=.7)
    left.axhline(0, color="#687783", linewidth=.7)
    return figure


def plot_portfolios(tables):
    focus = ["B2", "B5", "B6", "E03", "E06"]
    monthly = tables["monthly_quantile_returns"].query(
        "sample_id=='S2' and prediction_kind=='validation' and market=='pooled' and model_id in @focus"
    )
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.9), layout="constrained")
    for i, (model, scores) in enumerate(monthly.groupby("model_id", sort=True)):
        left.plot(range(1, 6), percent(scores[QUINTILES].mean()), label=LABELS[model], linewidth=1.7,
                  marker="o", color=COLORS[i])
    left.set_xticks(range(1, 6))
    left.set(xlabel="예측 점수 분위", ylabel="평균 시장조정수익률 (%)", title="점수 분위별 60거래일 수익률 · S2")
    left.legend(frameon=False, ncol=2, fontsize=9)
    left.axhline(0, color="#687783", linewidth=.65)
    scores = s2_validation(tables).dropna(subset="mean_spread").sort_values("mean_spread", ascending=False)
    column_bars(right, scores, "mean_spread", "label", horizontal=True, multiplier=100)
    right.set(xlabel="상위 20% - 하위 20% (%p)", title="상하위 예측 점수의 수익률 격차")
    return figure


def plot_errors_and_rim(tables):
    figure, axes = plt.subplots(2, 2, figsize=(13.4, 10.2), layout="constrained")
    ids = ["B0", "B1", "E02", "E03", "E05", "E06"]
    scores = s2_validation(tables).set_index("model_id").reindex(ids)
    for ax, (field, label, factor) in zip(axes.flat, [
        ("mae", "평균 절대 오차 (%)", 100), ("rmse", "제곱평균제곱근 오차 (%)", 100),
        ("oos_r2_vs_train_mean", "학습 평균 대비 OOS R²", 1),
    ]):
        column_bars(ax, scores, field, "label", horizontal=True, multiplier=factor)
        ax.set(xlabel=label, title="내부 검증 · S2")
    delta = tables["rim_incremental_effect"].query("prediction_kind=='validation'").copy()
    ax = axes[1, 1]
    for i, row in enumerate(delta.itertuples()):
        if np.isfinite(row.bootstrap_ci_low):
            ax.hlines(i, row.bootstrap_ci_low, row.bootstrap_ci_high, color=COLORS[i], linewidth=2)
        ax.scatter(row.delta, i, color=COLORS[i], s=50)
    ax.set_yticks(range(len(delta)), ["Elastic Net", "LightGBM"][:len(delta)])
    ax.axvline(0, color="#687783", linewidth=.7)
    ax.set(title="RIM 추가 효과 · S2 동일 표본", xlabel="10개 - 9개 Rank IC (시간 블록 95% 구간)")
    return figure


def plot_drivers(tables, names):
    figure, axes = plt.subplots(1, 3, figsize=(16, 6.5), layout="constrained")
    elastic = tables["elastic_net_coefficients"].query("model_id=='E03'").sort_values("coefficient", ascending=False)
    boost = tables["lightgbm_feature_importance"].query("model_id=='E06'").sort_values("gain", ascending=False)
    for ax, table, field, title, xlabel in [
        (axes[0], elastic, "coefficient", "Elastic Net · S2 10개", "표준화 회귀계수"),
        (axes[1], boost, "gain", "LightGBM · S2 10개", "분할 이득 합계"),
        (axes[2], boost.sort_values("splits", ascending=False), "splits", "LightGBM · S2 10개", "분할 사용 횟수"),
    ]:
        column_bars(ax, table.assign(label=table.feature.map(names)), field, "label", horizontal=True)
        ax.set(title=title, xlabel=xlabel)
    return figure


def plot_market_and_examples(tables):
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.3, 6), layout="constrained")
    focus = ["B2", "B5", "B6", "E03", "E06"]
    data = tables["model_performance_by_market"].query(
        "sample_id=='S2' and prediction_kind=='validation' and scope=='overall' and model_id in @focus"
    )
    by_market = data.pivot(index="model_id", columns="market", values="mean_rank_ic").reindex(focus)
    by_market = by_market.reindex(columns=["KOSPI", "KOSDAQ", "market_equal"])
    paired_bars(left, by_market, LABELS, ["KOSPI", "KOSDAQ", "시장 동일 가중"])
    left.set(title="시장별 순위 예측력 · S2", xlabel="평균 월별 Rank IC")
    left.legend(frameon=False, loc="best", fontsize=9)
    values = tables["model_performance_summary"].query(
        "prediction_kind=='validation' and model_id in ['E01','E03','E07','E04','E06','E08']"
    ).assign(algorithm=lambda x: np.where(x.model_id.isin(["E01", "E03", "E07"]), "Elastic Net", "LightGBM"))
    matrix = values.pivot(index="sample_id", columns="algorithm", values="mean_rank_ic").reindex(["S1", "S2", "S3"])
    paired_bars(right, matrix, {"S1": "S1 · 9개 완전관측", "S2": "S2 · 10개 완전관측", "S3": "S3 · 결측 허용"},
                ["Elastic Net", "LightGBM"])
    right.set(title="완전관측 사양과 확장 사양", xlabel="평균 월별 Rank IC")
    right.legend(frameon=False, loc="best", fontsize=9)
    return figure


def write_figures(tables, destination, *, font=None):
    names = tables["feature_dictionary"].set_index("feature").name.to_dict()
    destination.mkdir(parents=True, exist_ok=True)
    plots = [
        ("sample_coverage.png", plot_coverage, (tables, names)),
        ("rank_ic_comparison.png", plot_ranks, (tables,)),
        ("rank_ic_time_and_distribution.png", plot_time_and_distribution, (tables,)),
        ("score_quantile_returns.png", plot_portfolios, (tables,)),
        ("forecast_errors_and_rim.png", plot_errors_and_rim, (tables,)),
        ("coefficients_and_importance.png", plot_drivers, (tables, names)),
        ("market_and_sample_performance.png", plot_market_and_examples, (tables,)),
    ]
    with plt.rc_context({"font.family": korean_font(font), "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False, "font.size": 10}):
        return [save(plot(*args), destination, name) for name, plot, args in plots]
