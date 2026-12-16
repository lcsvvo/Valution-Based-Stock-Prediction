"""Korean graphics for the three STEP 44 experiments."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .vqcm_feature_selection_figures import korean_font, save
from .vqm_weight_optimization import FIT, MARKET_ID, OOF, VALIDATION, WEIGHTS


STAGES = {FIT: "학습 전체", OOF: "학습 시간순 OOF", VALIDATION: "내부 검증"}
COLORS = {FIT: "#788a9e", OOF: "#246896", VALIDATION: "#c47938"}
GROUP_COLORS = ("#2165a1", "#37844e", "#bd6f2a")
NAMES = {"LOW_VOL": "저변동성", "LOW_PBR": "저PBR", MARKET_ID: "시장 정보 M",
         "VQM_VE": "VQM 변수 균등", "VQM_GE": "VQM 정보군 균등", "VM": "가치·시장 VM",
         "V": "가치 V", "QM": "기업의 질·시장 QM", "DUAL_MARKET": "저회전율·저변동성"}


def short_name(model):
    if not model.startswith("G_") or model in NAMES:
        return NAMES.get(model, model)
    return "V·Q·M " + "/".join(f"{int(x) * 10}" for x in model.split("_")[1:]) + "%"


def add_zero(ax, *, horizontal=False):
    if horizontal:
        ax.axvline(0, color="#6b7888", linewidth=.8)
        ax.grid(axis="x", alpha=.2)
    else:
        ax.axhline(0, color="#6b7888", linewidth=.8)
        ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)


def condition_figure(tables):
    pairs = tables["paired_model_comparison"].query("metric == 'rank_ic' and scope == 'low_volatility'")
    checks = [("VM", MARKET_ID, "VM − M"), ("VM", "LOW_VOL", "VM − 저변동성"),
              ("VM", "V", "VM − V"), ("VQM_VE", "VM", "VQM − VM")]
    fig, ax = plt.subplots(figsize=(9.4, 5.1), layout="constrained")
    for offset, (stage, key) in enumerate(STAGES.items()):
        block = pairs.loc[pairs.stage.eq(stage)].set_index(["left", "right"])
        for pos, (left, right, _) in enumerate(checks):
            row = block.loc[(left, right)]
            y = pos + (offset - 1) * .20
            ax.plot([row.bootstrap_ci_low, row.bootstrap_ci_high], [y, y], color=COLORS[stage], linewidth=2)
            ax.scatter(row.delta, y, color=COLORS[stage], label=key if pos == 0 else None, s=29, zorder=3)
    ax.set(title="저변동성 집단에서 가치평가와 기업의 질을 추가한 효과",
           xlabel="짝지은 월평균 Rank IC 차이 · 95% 블록 구간",
           yticks=np.arange(len(checks)), yticklabels=[record[2] for record in checks])
    ax.invert_yaxis()
    add_zero(ax, horizontal=True)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    return fig


def grid_figure(tables):
    grid = tables["weight_grid_search_oof"]
    frame = grid.loc[grid.model_id.str.startswith("G_")]
    heat = frame.pivot(index="w_q", columns="w_v", values="mean_rank_ic")
    values = heat.to_numpy()
    extent = (-5, 105, -5, 105)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#f1f4f6")
    plot = ax.imshow(values, origin="lower", extent=extent, cmap=cmap, aspect="equal")
    mid = np.nanmin(values) + .65 * (np.nanmax(values) - np.nanmin(values))
    for q, row in enumerate(values):
        for v, value in enumerate(row):
            if np.isfinite(value):
                ax.text(v * 10, q * 10, f"{value:.3f}", ha="center", va="center",
                        fontsize=8, color="white" if value > mid else "#172434")
    pick = grid.loc[grid.selected_overall].iloc[0]
    if pick.model_id.startswith("G_"):
        ax.add_patch(Rectangle((pick.w_v * 100 - 5, pick.w_q * 100 - 5), 10, 10,
                               fill=False, edgecolor="#dc7446", linewidth=2.4))
    title = f"VQM 가중치 격자 · 학습 시간순 OOF\n선택 사양 {short_name(pick.model_id)}"
    ax.set(title=title, xlabel="가치평가 V 비중 (%)", ylabel="기업의 질 Q 비중 (%)",
           xticks=range(0, 101, 10), yticks=range(0, 101, 10))
    fig.colorbar(plot, ax=ax, shrink=.74, label="월평균 Rank IC")
    return fig


def weight_figure(tables):
    grid = tables["weight_grid_search_oof"].set_index("model_id")
    overall = grid.index[grid.selected_overall].item()
    positive = grid.index[grid.selected_all_positive].item()
    mix = grid.loc[["VQM_VE", "VQM_GE", overall, positive], WEIGHTS].to_numpy() * 100
    names = ["변수 균등", "정보군 균등", "전체 후보 OOF 최고", "세 정보군 양수 OOF 최고"]
    fig, ax = plt.subplots(figsize=(9.4, 4.5), layout="constrained")
    start = np.zeros(len(mix))
    for i, name in enumerate(("가치평가 V", "기업의 질 Q", "시장 반응 M")):
        size = mix[:, i]
        ax.barh(names, size, left=start, color=GROUP_COLORS[i], height=.59, label=name)
        for y, value in enumerate(size):
            if value >= 8:
                ax.text(start[y] + value / 2, y, f"{value:.1f}%", ha="center", va="center", color="white")
        start += size
    ax.set(title="기준 사양과 OOF 선정 사양의 정보군 비중", xlabel="가중치 (%)", xlim=(0, 100))
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.35))
    return fig


def stage_bars(ax, values, key, *, width=.32):
    x = np.arange(len(values))
    for pos, stage in enumerate((OOF, VALIDATION)):
        ax.bar(x + (pos - .5) * width, values[stage], width, label=STAGES[stage], color=COLORS[stage])
    ax.set_xticks(x, values[key])
    add_zero(ax)


def weight_performance_figure(tables):
    summary = tables["selected_weight_performance"].query("sample_id == 'S9'")
    grid = tables["weight_grid_search_oof"]
    best = grid.loc[grid.selected_overall, "model_id"].item()
    positive = grid.loc[grid.selected_all_positive, "model_id"].item()
    wanted = list(dict.fromkeys(["VQM_VE", "VQM_GE", best, positive, "LOW_VOL"]))
    values = summary.pivot(index="model_id", columns="stage", values="mean_rank_ic").loc[wanted].reset_index()
    values["title"] = values.model_id.map(short_name)
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    stage_bars(ax, values, "title")
    ax.set(title="가중치 조정 전후의 공통 S9 성능", ylabel="월평균 Rank IC")
    ax.legend(frameon=False, ncol=2)
    return fig


def candidates_figure(tables):
    result = tables["final_model_candidates"]
    all_scores = result.loc[result.model.ne("E")].copy()
    all_scores["title"] = all_scores.model + " · " + all_scores.score.map(short_name)
    all_scores = all_scores.rename(columns={"oof_ic": OOF, "validation_ic": VALIDATION})
    conditional = tables["conditional_value_reproduction"].query("model_id in ['LOW_VOL','VM']")
    conditional = conditional.pivot(index="model_id", columns="stage", values="mean_rank_ic").reset_index()
    conditional["title"] = conditional.model_id.map(short_name)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), width_ratios=[2.2, 1], layout="constrained")
    for ax, view, title in zip(axes, (all_scores, conditional), ("전체 공통 S9", "저변동성 집단 내부"), strict=True):
        stage_bars(ax, view, "title")
        ax.set(title=title, ylabel="월평균 Rank IC")
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("STEP 45 비교 후보의 순위 예측력")
    return fig


def selection_figure(tables):
    summary = tables["two_stage_selection_performance"].query("market == 'pooled'")
    values = summary.pivot(index="model", columns="stage", values="mean_selected_return").mul(100).reset_index()
    values["title"] = ["A · 저PBR", "B · 저변동성", "C · 변수 균등", "D · 가중 결합", "E · 저변동성 후 VM"]
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    stage_bars(ax, values, "title")
    ax.set(title="같은 종목 수를 선정한 미래 수익률", ylabel="월평균 60거래일 시장조정수익률 (%)")
    ax.legend(frameon=False, ncol=2)
    return fig


def write_figures(tables, destination, font):
    destination.mkdir(parents=True, exist_ok=True)
    charts = [(condition_figure, "01_conditional_value.png"), (grid_figure, "02_oof_weight_grid.png"),
              (weight_figure, "03_weight_composition.png"), (weight_performance_figure, "04_weight_performance.png"),
              (candidates_figure, "05_final_candidates.png"), (selection_figure, "06_equal_count_returns.png")]
    with plt.rc_context({"font.family": [korean_font(font), "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        return [save(plot(tables), destination, name) for plot, name in charts]
