"""Render the final STEP 42 research comparisons with Korean labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .vqcm_baseline_metrics import BASELINES
from .vqcm_feature_selection_figures import korean_font, save


NAVY = "#174c68"
TEAL = "#2c8279"
ORANGE = "#aa552a"
GRAY = "#7f9099"
BLUE = "#3c76a4"
NAMES = {**BASELINES, "B8_variable": "변수 균등 가중"}
STAGE_LABELS = {"development_fit": "학습 적합", "development_oof": "시간순 OOF", "validation": "내부 검증"}
SAMPLE_NAMES = {"S8": "S8 · FCF 제외 8개", "S9": "S9 · 핵심 9개", "S10": "S10 · RIM 포함 10개",
                "SG": "SG · 정보군별 가용"}
METRIC = "mean_rank_ic"


def charts(title, xlabel, *, size=(8, 4.8)):
    figure, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set(title=title, xlabel=xlabel)
    ax.axvline(0, color=GRAY, linewidth=.8)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    return figure, ax


def bars(ax, table, *, colors=(NAVY, ORANGE, TEAL), legend=True):
    y = np.arange(len(table))
    width = .74 / len(table.columns)
    for i, (name, values) in enumerate(table.items()):
        offset = (i - (len(table.columns) - 1) / 2) * width
        ax.barh(y + offset, values, height=width * .88, color=colors[i % len(colors)], label=name)
    ax.set_yticks(y, [str(index) for index in table.index])
    ax.invert_yaxis()
    if legend and len(table.columns) > 1:
        ax.legend(frameon=False, loc="best")


def validation(tables, name):
    table = tables[name]
    return table.loc[table.prediction_kind.eq("validation")].copy()


def readable_model(model_id):
    exp, algorithm = model_id.split("_", 1)
    return f"{exp} {'Elastic Net' if algorithm == 'EN' else 'LightGBM'}"


def model_matrix(frame, value):
    frame = frame.assign(experiment=frame.model_id.str.split("_").str[0],
                         algorithm=frame.model_id.str.split("_").str[1])
    return frame.pivot(index="experiment", columns="algorithm", values=value).reindex(columns=["EN", "LGBM"]).rename(
        columns={"EN": "Elastic Net", "LGBM": "LightGBM"}
    )


def sample_charts(tables):
    root = Path(__file__).resolve().parents[2]
    old = pd.read_csv(root / "outputs/42_vqcm_baseline/tables/sample_coverage.csv")
    old = old.loc[old["sample"].isin(["S1", "S2", "S3"])].copy()
    old["sample"] = old["sample"].map({"S1": "S9", "S2": "S10", "S3": "SG"})
    current = tables["sample_coverage"]
    compare = old.merge(current, on=["split", "sample"], suffixes=("_old", "_new"), validate="one_to_one")
    compare["label"] = compare["sample"] + " · " + compare.split.map({"development": "학습", "internal_validation": "검증"})
    fig, ax = charts("기존·최종 모델링 표본", "실제 라벨 교집합 증권·월")
    bars(ax, compare.set_index("label")[["actual_rows_old", "actual_rows_new"]].rename(
        columns={"actual_rows_old": "기존 PR #130", "actual_rows_new": "최종"}
    ))
    yield fig, "01_before_after_samples.png"
    fig, ax = charts("최종 사양별 신호일 확보율", "시점 적격 신호 중 가용 (%)")
    filtered = current.loc[current["sample"].isin(SAMPLE_NAMES)]
    availability = filtered.pivot(index="sample", columns="split", values="share").reindex(SAMPLE_NAMES).rename(
        index=SAMPLE_NAMES, columns={"development": "학습", "internal_validation": "내부 검증"}
    )
    bars(ax, 100 * availability)
    yield fig, "02_sample_coverage.png"


def comparison_chart(tables, key, title, sample):
    values = validation(tables, key).copy()
    values["algorithm"] = values.left.str.split("_").str[1].map({"EN": "Elastic Net", "LGBM": "LightGBM"})
    view = values.set_index("algorithm")[["right_ic", "left_ic"]]
    view.columns = ["비교 기준", "변경 사양"]
    fig, ax = charts(title, f"월평균 Rank IC · 동일 {sample} 평가")
    bars(ax, view)
    return fig


def core_charts(tables):
    base = validation(tables, "baseline_performance").query("sample_id == 'S10'").dropna(subset=METRIC)
    fig, ax = charts("단순 기준선의 내부 검증 성능", "월평균 Rank IC · 동일 S10", size=(9, 5.6))
    values = base.sort_values(METRIC, ascending=False).set_index("model_id")[[METRIC]].rename(index=NAMES)
    bars(ax, values)
    yield fig, "03_baseline_rank_ic.png"
    native = validation(tables, "model_performance_summary").query("evaluation_scope == 'native'")
    fig, ax = charts("Elastic Net과 LightGBM의 내부 검증", "월평균 Rank IC · 실험별 주 평가 표본")
    bars(ax, model_matrix(native, METRIC))
    yield fig, "04_models_rank_ic.png"
    yield comparison_chart(tables, "fcf_incremental_effect", "FCF Yield 추가 효과", "S9"), "05_fcf_incremental.png"
    yield comparison_chart(tables, "fcf_sample_expansion_effect", "FCF 제외 모델의 확대 학습", "S9"), "06_fcf_expansion.png"
    yield comparison_chart(tables, "rim_incremental_effect", "무성장 RIM 추가 효과", "S10"), "07_rim_incremental.png"
    sensitivity = validation(tables, "rim_transformation_sensitivity").query("market == 'pooled'")
    representations = {"raw": "RIM 원값", "winsorized": "학습 1·99% 분위 제한", "rank": "시장·월 순위"}
    fig, ax = charts("무성장 RIM 변환 민감도", "월평균 Rank IC · 동일 S10")
    bars(ax, sensitivity.pivot(index="rim_transform", columns="algorithm", values=METRIC)
         .reindex(representations).rename(index=representations))
    yield fig, "08_rim_sensitivity.png"
    monthly = validation(tables, "monthly_model_performance").query(
        "sample_id == 'S9' and market == 'pooled' and model_id in ['E1_EN', 'E1_LGBM', 'B6']"
    )
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    for model_id, color in [("E1_EN", NAVY), ("E1_LGBM", ORANGE), ("B6", TEAL)]:
        points = monthly.loc[monthly.model_id.eq(model_id)].sort_values("month")
        label = NAMES[model_id] if model_id in NAMES else readable_model(model_id)
        ax.plot(pd.to_datetime(points.month), points.rank_ic, color=color, marker="o", markersize=3, label=label)
    ax.axhline(0, color=GRAY, linewidth=.8)
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    ax.set(title="동일 S9의 월별 Rank IC", xlabel="신호 월", ylabel="월별 Rank IC")
    yield fig, "09_monthly_rank_ic.png"
    paired = validation(tables, "paired_model_comparison").query(
        "comparison in ['fcf_incremental_effect','fcf_sample_expansion_effect','rim_incremental_effect','missing_sample_expansion_effect']"
    )
    names = {"fcf_incremental_effect": "FCF 추가", "fcf_sample_expansion_effect": "FCF 제외 확대 학습",
             "rim_incremental_effect": "RIM 추가", "missing_sample_expansion_effect": "결측 허용 확대 학습"}
    paired["label"] = paired.comparison.map(names) + " · " + paired.left.str.split("_").str[1].map(
        {"EN": "Elastic Net", "LGBM": "LightGBM"}
    )
    fig, ax = charts("동일 평가 표본의 모델 차이", "Rank IC 차이와 3개월 블록 95% 구간", size=(9.5, 5.7))
    y = np.arange(len(paired))
    ax.hlines(y, paired.bootstrap_ci_low, paired.bootstrap_ci_high, color=NAVY)
    ax.scatter(paired.delta, y, color=ORANGE, zorder=3)
    ax.set_yticks(y, paired.label)
    ax.invert_yaxis()
    yield fig, "10_paired_ic_intervals.png"
    all_models = tables["model_performance_summary"].query("evaluation_scope == 'native'").copy()
    compare = all_models.pivot(index="model_id", columns="prediction_kind", values=METRIC)
    fig, ax = charts("학습 적합·시간순 OOF·내부 검증", "월평균 Rank IC · 실험별 주 평가 표본", size=(9, 7))
    bars(ax, compare.reindex(columns=STAGE_LABELS).rename(columns=STAGE_LABELS).rename(index=readable_model))
    yield fig, "11_fit_oof_validation.png"
    errors = native.set_index("model_id")[["mae", "rmse"]].rename(index=readable_model, columns={"mae": "MAE", "rmse": "RMSE"})
    fig, ax = charts("시장조정수익률 예측 오차", "실제 라벨 기준 오차 (%)", size=(9, 7))
    bars(ax, errors * 100)
    yield fig, "12_return_errors.png"
    portfolios = validation(tables, "monthly_quantile_returns").query(
        "sample_id == 'S9' and market == 'pooled' and model_id in ['E1_EN', 'E1_LGBM', 'B6']"
    )
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for key, color in [("E1_EN", NAVY), ("E1_LGBM", ORANGE), ("B6", TEAL)]:
        rows = portfolios.loc[portfolios.model_id.eq(key), metrics_columns()]
        ax.plot(range(1, 6), rows.mean() * 100, color=color, marker="o",
                label=NAMES[key] if key in NAMES else readable_model(key))
    ax.set(title="동일 S9 신호의 분위별 실제 수익률", xlabel="예측 점수 분위 · 1 하위, 5 상위", ylabel="60거래일 시장조정수익률 (%)",
           xticks=range(1, 6))
    ax.axhline(0, color=GRAY, linewidth=.8)
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    yield fig, "13_quantile_returns.png"


def metrics_columns():
    return [f"q{number}_return" for number in range(1, 6)]


def diagnostics_charts(tables):
    names = tables["feature_dictionary"].set_index("feature").name.to_dict()
    weights = tables["elastic_net_coefficients"].query("fold_id == 'final' and model_id in ['E1_EN','E4_EN','E5_EN','E6_EN']")
    values = weights.pivot(index="feature", columns="model_id", values="coefficient").rename(index=names, columns=readable_model)
    fig, ax = charts("Elastic Net 변수별 표준화 회귀계수", "시장조정수익률 변화 · 표준화 입력 1단위", size=(9, 6))
    bars(ax, values)
    yield fig, "14_elastic_coefficients.png"
    weights = tables["lightgbm_feature_importance"].query("fold_id == 'final' and model_id in ['E1_LGBM','E4_LGBM','E5_LGBM','E6_LGBM']").copy()
    weights["share"] = weights.gain.div(weights.groupby("model_id").gain.transform("sum")) * 100
    fig, ax = charts("LightGBM 변수별 분할 이득", "모델별 분할 이득 비중 (%)", size=(9, 6))
    bars(ax, weights.pivot(index="feature", columns="model_id", values="share").rename(index=names, columns=readable_model))
    yield fig, "15_lightgbm_importance.png"
    groups = tables["feature_group_importance"].query("fold_id == 'final'").copy()
    groups["gain_share"] *= 100
    fig, ax = charts("LightGBM 정보군별 분할 이득", "모델별 분할 이득 비중 (%)")
    values = groups.pivot(index="model_id", columns="group", values="gain_share").rename(index=readable_model)
    bars(ax, values.reindex(columns=["V", "Q", "C", "M"]))
    yield fig, "16_feature_group_importance.png"
    markets = validation(tables, "model_performance_by_market").query(
        "scope == 'overall' and market in ['KOSPI','KOSDAQ'] and sample_id == 'S10' "
        "and model_id in ['E4_EN','E5_EN','E4_LGBM','E5_LGBM','B5','B6']"
    )
    fig, ax = charts("동일 S10의 시장별 내부 검증", "월평균 Rank IC")
    bars(ax, markets.pivot(index="model_id", columns="market", values=METRIC).rename(
        index=lambda key: NAMES[key] if key in NAMES else readable_model(key)
    ))
    yield fig, "17_market_validation.png"
    cohort = tables["step41_sample_reconciliation"].query("delisted_history and sample in ['S9','S10','SG']")
    root = Path(__file__).resolve().parents[2]
    old = pd.read_csv(root / "outputs/42_vqcm_baseline/tables/delisted_sample_coverage.csv")
    old = old.query("delisted_history and sample in ['S1','S2','S3']").copy()
    old["sample"] = old["sample"].map({"S1": "S9", "S2": "S10", "S3": "SG"})
    joined = cohort.merge(old[["split", "sample", "actual_rows"]], on=["split", "sample"],
                          suffixes=("_new", "_old"), validate="one_to_one")
    labels = joined["sample"].map(SAMPLE_NAMES) + " · " + joined.split.map(
        {"development": "학습", "internal_validation": "검증"}
    )
    view = joined.set_index(labels)[["actual_rows_old", "actual_rows_new"]].rename(
        columns={"actual_rows_old": "기존 PR #130", "actual_rows_new": "최종"}
    )
    fig, ax = charts("상장폐지 이력 기업의 모델링 가능 표본", "실제 라벨 교집합 증권·월", size=(9, 5))
    bars(ax, view)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{value:,.0f}" for value in container.datavalues], padding=4, fontsize=9)
    ax.set_xlim(0, float(view.max().max()) * 1.12)
    yield fig, "18_delisted_coverage.png"


def write_figures(tables, destination, font=None):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": korean_font(font), "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        plots = (sample_charts(tables), core_charts(tables), diagnostics_charts(tables))
        return [save(figure, destination, name) for group in plots for figure, name in group]
