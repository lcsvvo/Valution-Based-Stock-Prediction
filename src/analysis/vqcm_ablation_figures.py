"""Korean-language figures for the STEP 43 research comparisons."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .vqcm_ablation_evaluation import METHODS
from .vqcm_ablation_training import CODES, GROUPS
from .vqcm_feature_selection_figures import korean_font, save


GROUP_COLORS = dict(V="#2165a1", Q="#37844e", C="#765ba1", M="#bd6f2a")
METHOD_NAMES = dict(EN="Elastic Net", LGBM="LightGBM", GE="정보군 균등", VE="변수 균등")
METHOD_COLORS = ["#1e6791", "#b9522a", "#37866f", "#755da6"]
BASE_NAMES = dict(B2="저PBR", B3="M1 업종 상대가치", B4="저회전율", B5="저변동성",
                  B6="역방향 60일 모멘텀", B7="전체 변수 균등", B8="전체 정보군 균등", B9="저회전율·저변동성")
REGIMES = dict(bull="상승", bear="하락", sideways="횡보", recovery="회복")
GROUP_NAMES = dict(V="가치", Q="기업의 질", C="현금흐름", M="시장 반응")


def horizontal(title, xlabel, size=(8.5, 5.5)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set(title=title, xlabel=xlabel)
    ax.axvline(0, color="#657786", linewidth=.75)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    return fig, ax


def bars(ax, frame, colors=METHOD_COLORS):
    y = np.arange(len(frame))
    size = .78 / len(frame.columns)
    for index, (label, values) in enumerate(frame.items()):
        ax.barh(y + (index - (len(frame.columns) - 1) / 2) * size, values,
                height=size * .88, color=colors[index % len(colors)], label=label)
    ax.set_yticks(y, frame.index)
    ax.invert_yaxis()
    if len(frame.columns) > 1:
        ax.legend(frameon=False)


def heat(ax, frame, *, magnitude=None, span=(-.04, .24), label="월평균 Rank IC"):
    values = frame.to_numpy(dtype=float)
    cmap = plt.get_cmap("RdBu_r" if magnitude else "YlGnBu").copy()
    cmap.set_bad("#eef0f2")
    limits = (-magnitude, magnitude) if magnitude else span
    artist = ax.imshow(values, aspect="auto", cmap=cmap, vmin=limits[0], vmax=limits[1])
    ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=15, ha="right")
    ax.set_yticks(range(len(frame.index)), frame.index)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        foreground = cmap(artist.norm(value)) if np.isfinite(value) else (.9, .9, .9, 1.)
        brightness = .2126 * foreground[0] + .7152 * foreground[1] + .0722 * foreground[2]
        ax.text(col, row, f"{value:+.3f}" if magnitude and np.isfinite(value) else
                f"{value:.3f}" if np.isfinite(value) else "·", ha="center", va="center",
                color="white" if brightness < .46 else "#193549", fontsize=8)
    ax.figure.colorbar(artist, ax=ax, label=label, shrink=.85)


def method_matrix(frame, value="mean_rank_ic", index="combination"):
    return frame.pivot(index=index, columns="method", values=value).reindex(columns=METHODS).rename(
        columns=METHOD_NAMES
    )


def interval_chart(frame, title, label="Rank IC 차이와 95% 순환 블록 구간"):
    fig, ax = horizontal(title, label, (10, max(3.6, 2.2 + .38 * len(frame))))
    pos = np.arange(len(frame))
    branches = frame.method.map(dict(zip(METHODS, METHOD_COLORS))).fillna("#286874")
    ax.hlines(pos, frame.bootstrap_ci_low, frame.bootstrap_ci_high, color=branches)
    ax.scatter(frame.delta, pos, c=branches, zorder=3)
    ax.set_yticks(pos, frame.display)
    ax.invert_yaxis()
    return fig


def composition():
    fig, ax = plt.subplots(figsize=(7.5, 8.2), layout="constrained")
    ax.set(xlim=(0, 4), ylim=(len(GROUPS), 0), title="VQCM 정보군 조합")
    ax.set_xticks(np.arange(len(CODES)) + .5, [GROUP_NAMES[g] for g in CODES])
    ax.set_yticks(np.arange(len(GROUPS)) + .5, [f"{key}  {group}" for group, key in GROUPS.items()])
    for row, group in enumerate(GROUPS):
        for col, letter in enumerate(CODES):
            included = letter in group
            ax.add_patch(Rectangle((col + .04, row + .05), .92, .9,
                                   color=GROUP_COLORS[letter] if included else "#eff1f3", linewidth=0))
            if included:
                ax.text(col + .5, row + .5, letter, color="white", ha="center", va="center")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def readable_id(value):
    if value in BASE_NAMES:
        return BASE_NAMES[value]
    numbers = {key: word for word, key in GROUPS.items()}
    code, suffix = value.split("_", 1)
    return f"{numbers.get(code, code)} · {METHOD_NAMES.get(suffix, suffix)}"


def group_figures(tables):
    base = tables["group_combination_performance"].query("prediction_kind == 'validation'")
    full = method_matrix(base).reindex(GROUPS)
    yield composition(), "01_group_design.png"
    fig, ax = plt.subplots(figsize=(8.2, 8.3), layout="constrained")
    ax.set_title("동일 S9의 정보군 조합별 내부 검증 Rank IC")
    heat(ax, full)
    yield fig, "02_validation_heatmap.png"
    fig, ax = horizontal("V·Q·C·M 단독 조합", "내부 검증 월평균 Rank IC · 동일 S9")
    bars(ax, full.reindex(CODES))
    yield fig, "03_single_groups.png"
    fig, ax = horizontal("15개 조합의 내부 검증 순위", "월평균 Rank IC · 동일 S9", (9, 8))
    bars(ax, full.loc[full.max(axis=1).sort_values(ascending=False).index])
    yield fig, "04_group_order.png"
    effects = tables["all_marginal_group_effects"]
    for before, name, title in [("M", "05_value_into_market.png", "시장 정보에 가치평가를 추가한 효과"),
                                ("V", "06_market_into_value.png", "가치평가에 시장 정보를 추가한 효과")]:
        points = effects.query("before == @before and after == 'VM'").copy()
        points["display"] = points.method.map(METHOD_NAMES)
        yield interval_chart(points, title), name
    points = effects.query("before == 'VM' and after in ['VQM','VCM']").copy()
    points["display"] = points.after + " · " + points.method.map(METHOD_NAMES)
    yield interval_chart(points, "VM에 기업의 질 또는 현금흐름 추가"), "07_quality_and_cash_into_vm.png"
    points = tables["group_ablation_effect"].query("comparison == 'group_addition'").copy()
    points["display"] = "제거 " + points.added.map(GROUP_NAMES) + " · " + points.method.map(METHOD_NAMES)
    yield interval_chart(points, "전체 VQCM에서 정보군 하나를 제거한 비교",
                         "Rank IC 차이 · 전체 VQCM − 제거 후 사양"), "08_ablation_intervals.png"
    data = effects.assign(edge=effects.before + " → " + effects.after)
    fig, ax = plt.subplots(figsize=(9, 12), layout="constrained")
    ax.set_title("동일 S9에서 가능한 28개 정보군 추가 효과")
    values = method_matrix(data, "delta", "edge")
    extent = max(.05, float(np.nanmax(abs(values.to_numpy()))))
    heat(ax, values, magnitude=extent, label="추가 후 − 추가 전 Rank IC")
    yield fig, "09_all_marginal_effects.png"


def benchmark_figures(tables):
    data = tables["group_combination_performance"].query("prediction_kind == 'validation'")
    baseline = tables["baseline_performance"].query("prediction_kind == 'validation' and model_id in ['B4','B5','B7','B8','B9']")
    subset = data.query("combination in ['M','VM','VQCM'] and method in ['LGBM','VE']")
    refs = pd.concat([baseline, subset]).sort_values("mean_rank_ic", ascending=False)
    fig, ax = horizontal("복합 사양과 강한 시장 기준선", "내부 검증 월평균 Rank IC · 동일 S9", (10, 6.7))
    series = refs.set_index("model_id")[["mean_rank_ic"]].rename(index=readable_id)
    bars(ax, series)
    yield fig, "10_market_benchmarks.png"
    ml = tables["simple_vs_ml_comparison"].query("simple == 'GE'")
    fig, ax = horizontal("머신러닝의 동일 정보군 균등 결합 대비 차이", "Rank IC 차이 · 동일 S9", (9, 7.8))
    bars(ax, ml.pivot(index="after", columns="method", values="delta").reindex(GROUPS).rename(columns=METHOD_NAMES))
    yield fig, "11_ml_vs_equal_rank.png"
    individual = tables["individual_feature_combination"].query("prediction_kind == 'validation' and market == 'pooled'").copy()
    individual["specification"] = individual.model_id.str.rsplit("_", n=1).str[0]
    labels = {"V1": "저PBR", "V2": "M1", "V3": "저PBR·M1", "M1-single": "저회전율",
              "M2-single": "저변동성", "M3-single": "역모멘텀", "M4-pair": "저회전율·저변동성",
              "M5-pair": "저회전율·역모멘텀", "M6-pair": "저변동성·역모멘텀", "M7-full": "시장 변수 3개",
              "VM1": "저PBR·저회전율", "VM2": "저PBR·저변동성", "VM3": "M1·저회전율", "VM4": "M1·저변동성",
              "VM5": "저PBR·저회전율·저변동성", "VM6": "M1·저회전율·저변동성", "VM7": "저PBR·M1·저회전율·저변동성"}
    grid = individual.pivot(index="specification", columns="method", values="mean_rank_ic")
    fig, ax = horizontal("개별 가치평가와 시장 변수 결합", "내부 검증 월평균 Rank IC · 동일 S9", (10, 9))
    bars(ax, grid.reindex(labels).rename(index=labels, columns=METHOD_NAMES))
    yield fig, "12_individual_pairs.png"
    oof = tables["group_combination_oof_performance"]
    joined = data.merge(oof[["model_id", "mean_rank_ic"]], on="model_id", suffixes=("_val", "_oof"), validate="one_to_one")
    fig, ax = plt.subplots(figsize=(8.4, 6.4), layout="constrained")
    limits = np.array([min(joined.mean_rank_ic_oof.min(), joined.mean_rank_ic_val.min()),
                       max(joined.mean_rank_ic_oof.max(), joined.mean_rank_ic_val.max())])
    ax.plot(limits, limits, linestyle="--", color="#70838d", linewidth=.7)
    for method, color in zip(METHODS, METHOD_COLORS):
        rows = joined.loc[joined.method.eq(method)]
        ax.scatter(rows.mean_rank_ic_oof, rows.mean_rank_ic_val, label=METHOD_NAMES[method], color=color, alpha=.8)
    ax.set(title="조합별 시간순 OOF와 내부 검증", xlabel="학습 시간순 OOF Rank IC", ylabel="내부 검증 Rank IC")
    ax.grid(alpha=.17)
    ax.legend(frameon=False)
    yield fig, "13_oof_validation.png"
    timeline = tables["group_combination_rank_ic_monthly"].query(
        "prediction_kind == 'validation' and market == 'pooled' and model_id in ['A04_VE','A07_VE','A15_VE','B5']"
    )
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    for (key, rows), color in zip(timeline.groupby("model_id"), METHOD_COLORS):
        sorted_rows = rows.sort_values("month")
        ax.plot(pd.to_datetime(sorted_rows.month), sorted_rows.rank_ic, color=color, marker="o",
                markersize=2.8, label=readable_id(key))
    ax.axhline(0, color="#73828e", linewidth=.8)
    ax.set(title="내부 검증 월별 Rank IC", xlabel="신호 월", ylabel="월별 Rank IC")
    ax.legend(frameon=False)
    ax.grid(alpha=.17)
    yield fig, "14_monthly_ic.png"
    selected = tables["strong_baseline_comparison"].query("after in ['M','VM','VQCM'] and right == 'B5' and method in ['EN','LGBM','VE']").copy()
    selected["display"] = selected.after + " · " + selected.method.map(METHOD_NAMES)
    yield interval_chart(selected, "저변동성 대비 동일 표본 성능 차이"), "15_lowvol_relative_intervals.png"


def context_figures(tables):
    focus = ["B2", "B3", "B4", "B5", "A04_EN", "A04_LGBM", "A04_VE", "A07_EN", "A07_LGBM",
             "A07_VE", "A12_VE", "A13_VE", "A15_VE"]
    for table, title, name in [
        ("low_pbr_conditional_performance", "시장별 저PBR 하위 20% 내부 예측력", "16_low_pbr_conditional.png"),
        ("low_volatility_conditional_performance", "시장별 저변동성 하위 20% 내부 예측력", "17_low_vol_conditional.png"),
    ]:
        data = tables[table].query("market == 'pooled' and model_id in @focus").set_index("model_id").reindex(focus).dropna(subset="mean_rank_ic")
        fig, ax = horizontal(title, "내부 검증 월평균 Rank IC · 조건부 공통 S9", (9.5, 7.4))
        bars(ax, data[["mean_rank_ic"]].rename(index=lambda key: f"{readable_id(key)} · {int(data.loc[key, 'valid_ic_months'])}개월"))
        yield fig, name
    ids = ["B2","B4","B5","A01_VE","A04_VE","A07_VE","A12_VE","A13_VE","A15_VE"]
    data = tables["regime_model_performance"].query(
        "prediction_kind == 'validation' and market == 'market_equal' and model_id in @ids"
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.1), layout="constrained")
    for ax, method, title in zip(axes, ["adaptive", "fixed"], ["적응 국면", "고정 국면"], strict=True):
        frame = data.loc[data.regime_method.eq(method)].pivot(index="model_id", columns="regime", values="mean_rank_ic")
        ax.set_title(title)
        heat(ax, frame.reindex(index=ids, columns=REGIMES).rename(index=readable_id, columns=REGIMES),
             span=(-.08, .4), label="시장 동일 가중 Rank IC")
    fig.suptitle("시장 국면별 주요 조합 · 내부 검증")
    yield fig, "18_market_regimes.png"
    data = tables["market_model_performance"].query(
        "prediction_kind == 'validation' and market in ['KOSPI','KOSDAQ'] and model_id in @focus"
    )
    fig, ax = horizontal("KOSPI와 KOSDAQ의 동일 표본 성능", "월평균 Rank IC", (9.6, 7.8))
    bars(ax, data.pivot(index="model_id", columns="market", values="mean_rank_ic").reindex(focus).rename(index=readable_id))
    yield fig, "19_markets.png"
    f8 = tables["fcf_exclusion_robustness"].query(
        "prediction_kind == 'validation' and scenario == 'fcf_excluded' and method in ['EN','LGBM']"
    )
    sg = tables["expanded_sample_robustness"].query(
        "prediction_kind == 'validation' and scenario == 'expanded_missing' "
        "and evaluation_scope == 'trained_SG9' and method in ['EN','LGBM']"
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.5), layout="constrained")
    for ax, frame, title in zip(axes, [f8, sg], ["같은 S9에서 FCF 제외", "SG9 확대 학습 후 동일 S9 평가"], strict=True):
        values = frame.pivot(index="combination", columns="method", values="delta_vs_s9_validation").rename(columns=METHOD_NAMES)
        bars(ax, values)
        ax.axvline(0, color="#657786", linewidth=.75)
        ax.set(title=title, xlabel="Rank IC 차이 · 변경 사양 − 기준 S9")
        ax.grid(axis="x", alpha=.18)
    yield fig, "20_robustness.png"


def write_figures(tables, destination, font=None):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": [korean_font(font), "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        return [save(figure, destination, name)
                for fn in (group_figures, benchmark_figures, context_figures) for figure, name in fn(tables)]
