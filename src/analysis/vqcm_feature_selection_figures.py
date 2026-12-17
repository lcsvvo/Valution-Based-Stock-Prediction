"""Render the STEP 41 tables as Korean-language research figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ft2font import FT2Font
import numpy as np
import pandas as pd

from .vqcm_feature_selection import MARKET_EQUAL, POOLED


SPLITS = {"development": "학습 2014–2021", "internal_validation": "내부 검증 2022–2023"}
PERIOD_COLORS = ["#125b86", "#be6330"]
REGIMES = dict(bull="상승장", bear="하락장", sideways="횡보·혼조장", recovery="회복장")
STATES = dict(core="핵심 유지", redundant="중복 제거 후보", extension="확장 실험", deferred="PIT·데이터 보류")
STATE_COLORS = dict(core="#216b54", redundant="#8e603e", extension="#4d6789", deferred="#737373")


def korean_font(font):
    if font is not None:
        candidates = [font]
    else:
        preferred = ("Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic", "NanumGothic")
        system = {item.name: Path(item.fname) for item in font_manager.fontManager.ttflist}
        candidates = [system[name] for name in preferred if name in system]
        candidates.extend([Path("C:/Windows/Fonts/malgun.ttf"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")])
    for path in candidates:
        if path.is_file() and all(ord(c) in FT2Font(str(path)).get_charmap() for c in "가나다획률"):
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    raise RuntimeError("한글 글꼴이 필요합니다. --font에 Noto Sans KR 또는 맑은 고딕 파일을 지정하세요.")


def save(fig, destination, name):
    fig.savefig(destination / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)
    return name


def feature_bars(ax, table, keys, names, measure, *, market, scale=1):
    selected = table.loc[table.market.eq(market)]
    index = np.arange(len(keys))
    for i, (split, title) in enumerate(SPLITS.items()):
        values = selected.loc[selected.split.eq(split)].set_index("feature")[measure].reindex(keys)
        ax.barh(index + (i - .5) * .34, scale * values, height=.31, color=PERIOD_COLORS[i], label=title)
    ax.set_yticks(index, [names[key] for key in keys])
    ax.invert_yaxis()
    ax.axvline(0, color="#435264", linewidth=.65)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)


def heatmap(ax, table, keys, names, measure, *, size=7):
    values = table.set_index(["left", "right"])[measure]
    array = np.array([[values.get((row, col), values.get((col, row), np.nan)) for col in keys]
                      for row in keys])
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e8edf1")
    artist = ax.imshow(array, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(keys)), [names[key] for key in keys], rotation=55, ha="right", fontsize=size + 1)
    ax.set_yticks(range(len(keys)), [names[key] for key in keys], fontsize=size + 1)
    for i, j in np.ndindex(array.shape):
        value = array[i, j]
        ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "·", ha="center", va="center",
                color="white" if abs(value) >= .64 else "#162a38", fontsize=size)
    return artist


def heatmap_tables(tables):
    correlation = tables["all_feature_correlation"]
    return correlation.loc[correlation.market.eq(MARKET_EQUAL) & correlation.scope.eq("pairwise")]


def plot_coverage(tables, keys, names):
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 7.2), layout="constrained")
    table = tables["feature_coverage"].rename(columns={"scope": "feature"})
    feature_bars(left, table, keys, names, "coverage", market="ALL", scale=100)
    left.set(xlabel="거래 적격 증권·월 중 가용 (%)", xlim=(0, 103), title="후보별 시점 기준 확보율")
    sample_names = {"all_features": "16개 전체", "group:V": "가치(V)", "group:Q": "기업의 질(Q)",
                    "group:C": "현금흐름(C)", "group:M": "시장 반응(M)", "core": "핵심 후보",
                    "balanced": "균형형 후보"}
    samples = tables["selected_feature_sample_coverage"].rename(columns={"sample": "feature"})
    feature_bars(right, samples, list(sample_names), sample_names, "coverage", market="ALL", scale=100)
    right.set(xlabel="거래 적격 증권·월 중 완전관측 (%)", xlim=(0, 103), title="정보군·선정안별 공통 표본")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    return figure


def plot_group_correlations(tables, groups, names):
    data = heatmap_tables(tables)
    figure, axes = plt.subplots(4, 2, figsize=(11.6, 16), layout="constrained")
    for row, (group, keys) in enumerate(groups.items()):
        for col, (split, title) in enumerate(SPLITS.items()):
            ax = axes[row, col]
            artist = heatmap(ax, data.loc[data.split.eq(split)], keys, names, "mean_spearman", size=9)
            ax.set_title(f"{group} · {title}")
    figure.colorbar(artist, ax=axes, shrink=.76, label="평균 월별 Spearman ρ")
    figure.suptitle("정보군 내부 상관관계 · 시장 동일 가중")
    return figure


def plot_full_correlations(tables, keys, names):
    data = heatmap_tables(tables)
    figure, axes = plt.subplots(2, 2, figsize=(18, 17), layout="constrained")
    for row, (metric, title) in enumerate((("mean_spearman", "Spearman"), ("mean_pearson", "Pearson"))):
        for col, (split, period) in enumerate(SPLITS.items()):
            ax = axes[row, col]
            artist = heatmap(ax, data.loc[data.split.eq(split)], keys, names, metric)
            ax.set_title(f"{title} · {period}")
    figure.colorbar(artist, ax=axes, shrink=.8, label="평균 월별 상관계수")
    figure.suptitle("VQCM 16개 후보의 전체 상관관계 · 시장 동일 가중")
    return figure


def plot_stability(tables, features):
    data = heatmap_tables(tables).loc[lambda x: x.left.ne(x.right)]
    data = data.assign(within=data.left_group.eq(data.right_group))
    pivot = data.pivot(index=["left", "right", "within"], columns="split", values="mean_spearman").dropna()
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.7), layout="constrained")
    for scope, label, color in [(False, "정보군 간", "#9bb4c5"), (True, "정보군 내부", "#8c4d3b")]:
        selected = pivot.loc[pivot.index.get_level_values("within") == scope]
        left.scatter(selected.development, selected.internal_validation, color=color, label=label,
                     alpha=.85, edgecolor="white", linewidth=.35, s=43)
    left.plot([-1, 1], [-1, 1], color="#526472", linestyle="--", linewidth=.7)
    left.axhline(0, color="#bac3cc", linewidth=.7)
    left.axvline(0, color="#bac3cc", linewidth=.7)
    left.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="학습 Spearman ρ", ylabel="내부 검증 Spearman ρ",
             title="학습·내부 검증의 쌍별 상관구조")
    left.legend(frameon=False)
    top = data.loc[data.split.eq("development")].nlargest(9, "mean_abs_method_difference").iloc[::-1]
    labels = [f"{features[a]['name']} × {features[b]['name']}" for a, b in zip(top.left, top.right, strict=True)]
    right.barh(labels, top.mean_abs_method_difference, color="#5e7e99", height=.68)
    right.set(xlabel="월별 절대 차이의 평균", title="학습에서 Pearson과 Spearman 차이가 큰 쌍")
    right.grid(axis="x", alpha=.18)
    right.set_axisbelow(True)
    return figure


def plot_predictability(tables, keys, names, features):
    figure, (left, right) = plt.subplots(1, 2, figsize=(13.3, 7.3), layout="constrained")
    feature_bars(left, tables["single_feature_rank_ic"], keys, names, "mean_rank_ic", market=POOLED)
    left.set(xlabel="평균 월별 Rank IC", title="거래 적격 표본 · 두 시장 통합 단면")
    conditional = [key for key in keys if features[key]["group"] != "V"]
    feature_bars(right, tables["low_pbr_conditional_rank_ic"], conditional, names, "mean_rank_ic", market=MARKET_EQUAL)
    right.set(xlabel="평균 월별 Rank IC", title="시장별 저PBR 하위 20% 내부")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    return figure


def plot_regimes(tables, keys, names):
    frame = tables["regime_feature_predictability"]
    frame = frame.loc[frame.market.eq(MARKET_EQUAL) & frame.method.eq("adaptive")
                      & frame.split.eq("internal_validation")]
    figure, axes = plt.subplots(1, 2, figsize=(13, 8), layout="constrained")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, (scope, title) in zip(axes, [("single", "거래 적격 표본"), ("low_pbr", "저PBR 하위 20% 내부")],
                                  strict=True):
        data = frame.loc[frame.scope.eq(scope)].set_index(["feature", "regime"])
        grid = pd.MultiIndex.from_product([keys, REGIMES], names=["feature", "regime"])
        values = data.reindex(grid).mean_rank_ic.to_numpy().reshape(len(keys), len(REGIMES))
        months = data.reindex(grid).rank_ic_months.to_numpy().reshape(values.shape)
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e8edf1")
        image = ax.imshow(values, norm=norm, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(REGIMES)), list(REGIMES.values()))
        ax.set_yticks(range(len(keys)), [names[key] for key in keys])
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            ax.text(j, i, f"{value:.2f} ({int(months[i, j])})" if np.isfinite(value) else "·",
                    color="white" if abs(value) >= .64 else "#142534", ha="center", va="center", fontsize=8)
        ax.set_title(title)
    figure.colorbar(image, ax=axes, shrink=.72, label="평균 월별 Rank IC")
    figure.suptitle("내부 검증의 국면별 순위 예측력 · 괄호는 평가월 수")
    return figure


def plot_selection(tables, names):
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.3, 8.6), layout="constrained",
                                         gridspec_kw={"width_ratios": [1.25, 1]})
    comparison = tables["redundant_feature_comparison"]
    comparison = comparison.loc[comparison.split.eq("development")].sort_values("mean_abs_spearman", ascending=False)
    pairs = comparison[["left", "right"]].drop_duplicates().head(6)
    comparison = pairs.merge(comparison, on=["left", "right"], validate="one_to_many")
    positions = np.arange(len(comparison))
    left.scatter(comparison.coverage * 100, positions, color="#31847a", s=36)
    left.set(xlabel="학습 가용 증권·월 (%)", xlim=(0, 103), title="상관 상위 비교쌍의 확보율과 동일 표본 예측력")
    left.set_yticks(positions, [f"{names[r.feature]}  ({names[r.left]} × {names[r.right]})"
                                for r in comparison.itertuples()])
    left.invert_yaxis()
    left.grid(axis="x", alpha=.18)
    top = left.twiny()
    top.scatter(comparison.mean_rank_ic, positions, color="#a44c34", marker="D", s=28)
    top.axvline(0, color="#b3a6a1", linewidth=.65)
    top.set_xlabel("학습 동일 표본 평균 Rank IC", color="#a44c34")
    left.xaxis.label.set_color("#31847a")
    selection = tables["feature_selection_summary"]
    y = np.arange(len(selection))
    right.set(xlim=(0, 1), ylim=(len(selection) - .5, -.5), title="후속 모델 후보와 균형형 구성")
    right.set_yticks(y, [f"{r.group}  {r.name}" for r in selection.itertuples()])
    right.set_xticks([])
    for i, row in enumerate(selection.itertuples()):
        color = STATE_COLORS.get(row.status, "#737373")
        right.text(.05, i, STATES.get(row.status, "검토 중"), color=color, va="center", fontweight="bold")
        if row.balanced:
            right.text(.62, i, "균형형", color="#425264", va="center")
        right.axhline(i + .5, color="#e3e9ed", linewidth=.55)
    return figure


def write_figures(tables, config, destination, font=None):
    from .vqcm_feature_selection import feature_groups

    features = config["features"]
    names = {name: spec["name"] for name, spec in features.items()}
    keys = list(features)
    destination.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.family": korean_font(font), "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False, "font.size": 10}):
        return [
            save(plot_coverage(tables, keys, names), destination, "feature_coverage.png"),
            save(plot_group_correlations(tables, feature_groups(features), names), destination, "group_correlations.png"),
            save(plot_full_correlations(tables, keys, names), destination, "all_feature_correlations.png"),
            save(plot_stability(tables, features), destination, "correlation_stability.png"),
            save(plot_predictability(tables, keys, names, features), destination, "feature_predictability.png"),
            save(plot_regimes(tables, keys, names), destination, "regime_predictability.png"),
            save(plot_selection(tables, names), destination, "feature_selection.png"),
        ]


def plot_revision_correlations(tables, config, names):
    data = tables["before_after_correlation"].query("split == 'internal_validation' and market == @MARKET_EQUAL")
    watch = {frozenset(pair) for pair in config["comparison_pairs"]}
    data = data.loc[data[["left", "right"]].apply(frozenset, axis=1).isin(watch)].copy()
    data["pair"] = data.left + "|" + data.right
    matched = tables["matched_sample_comparison"].query(
        "metric == 'correlation' and split == 'internal_validation' and market == @MARKET_EQUAL"
    )
    fixed = matched.pivot(index="pair_key", columns="version", values="mean_spearman").reindex(data.pair)
    labels = [f"{names[a]} × {names[b]}" for a, b in zip(data.left, data.right, strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True, layout="constrained")
    y = np.arange(len(labels))
    for ax, a, b, title in [
        (axes[0], data.mean_spearman_published, data.mean_spearman_final, "각 시점의 최대 가용 표본"),
        (axes[1], fixed.old, fixed.final, "두 패널에 공통으로 가용한 증권·월"),
    ]:
        ax.hlines(y, a, b, color="#9db2c0")
        ax.scatter(a, y, facecolors="white", edgecolors=PERIOD_COLORS[0], label="수정 전")
        ax.scatter(b, y, c=PERIOD_COLORS[1], marker="D", s=22, label="최종")
        ax.set(title=title, xlabel="평균 월별 Spearman ρ", xlim=(-1.05, 1.05))
        ax.axvline(0, color="#435264", linewidth=.65)
        ax.grid(axis="x", alpha=.18)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.suptitle("주요 변수 쌍의 수정 전후 상관 · 내부 검증 · 시장 동일 가중")
    return fig


def plot_revision_coverage(tables, names):
    data = tables["before_after_feature_coverage"].query("year == 0 and market == 'ALL'")
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), sharey=True, layout="constrained")
    y = np.arange(len(names))
    for ax, (split, title) in zip(axes, SPLITS.items(), strict=True):
        values = data.loc[data.split.eq(split)].set_index("scope").reindex(names)
        for i, (version, label, color) in enumerate([
            ("published", "기존 공개", "#8998a5"), ("old_non_spac", "기존 스팩 제외", PERIOD_COLORS[0]),
            ("final", "최종", PERIOD_COLORS[1]),
        ]):
            ax.barh(y + (i - 1) * .23, values[f"coverage_{version}"] * 100, height=.21, label=label, color=color)
        ax.set(title=title, xlabel="거래 적격 증권·월 중 가용 (%)", xlim=(0, 103))
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, names.values())
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("수정 전후 후보별 확보율")
    return fig


def plot_partial_and_rim(tables, names):
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.6), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.2, 1]})
    results = tables["rim_predictability"]
    partial = pd.concat([tables["partial_rank_correlation"], results.query("analysis == 'partial_rank_correlation'")])
    labels = {**names, "rim": "무성장 RIM"}
    candidates = [name for name in labels if name not in ("low_pbr", "m1")]
    feature_bars(left, partial, candidates, labels, "mean_rank_ic", market=MARKET_EQUAL)
    left.set(title="저PBR·M1 통제 후 부분 순위상관", xlabel="평균 월별 부분 순위상관")
    right_labels = {"low_pbr": "저PBR", "m1": "M1", "roe": "ROE"}
    pairs = tables["rim_extended_correlation"].query("market == @MARKET_EQUAL and right == 'rim'")
    feature_bars(right, pairs.rename(columns={"left": "feature"}), list(right_labels), right_labels,
                 "mean_spearman", market=MARKET_EQUAL)
    right.set(title="무성장 RIM과 주요 변수의 유효 쌍별 상관", xlabel="평균 월별 Spearman ρ", xlim=(-1, 1))
    handles, legend = left.get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncol=2, frameon=False)
    return fig


def plot_rim_signals(tables, names):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    result = tables["rim_predictability"]
    common = result.query("analysis == 'common_sample_rank_ic' and scope == 'common'")
    groups = {"pair:low_pbr|rim": "저PBR", "pair:m1|rim": "M1", "pair:roe|rim": "ROE"}
    idx = np.arange(len(groups))
    data = common.query("split == 'internal_validation' and market == @MARKET_EQUAL")
    rim = data.loc[data.feature.eq("rim")].set_index("sample").mean_rank_ic.reindex(groups)
    peer = data.loc[data.feature.ne("rim")].set_index("sample").mean_rank_ic.reindex(groups)
    left.barh(idx - .17, rim, height=.31, color=PERIOD_COLORS[1], label="무성장 RIM")
    left.barh(idx + .17, peer, height=.31, color=PERIOD_COLORS[0], label="비교 변수")
    left.set_yticks(idx, groups.values())
    left.invert_yaxis()
    left.legend(frameon=False)
    left.set(title="내부 검증 · 변수 쌍별 동일 표본", xlabel="평균 월별 Rank IC")
    scopes = {"single": "단일", "low_pbr": "저PBR 내부", "partial": "저PBR·M1 통제"}
    selected = result.query("feature == 'rim' and market == @MARKET_EQUAL and sample in ['available', 'value_common']")
    selected = selected.loc[selected.analysis.ne("regime_feature_predictability"), ["split", "market", "scope", "mean_rank_ic"]]
    feature_bars(right, selected.rename(columns={"scope": "feature"}), list(scopes), scopes,
                 "mean_rank_ic", market=MARKET_EQUAL)
    right.set(title="무성장 RIM의 평가 사양별 결과", xlabel="평균 월별 상관 · 사양별 최대 가용 표본")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.axvline(0, color="#435264", linewidth=.65)
        ax.grid(axis="x", alpha=.18)
    return fig


def plot_cohort_selection(tables, names):
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(17, 7), layout="constrained")
    features = tables["delisted_feature_coverage"].query(
        "year == 0 and market == 'ALL' and delisted_history and split == 'internal_validation'"
    ).set_index("sample")
    labels = {**names, "rim": "무성장 RIM"}
    selected = features.reindex(labels)
    left.barh(list(labels.values()), selected.coverage * 100, color="#518b9d")
    left.invert_yaxis()
    left.set(title="상장폐지 이력 기업 · 시점 적격 확보율", xlabel="거래 적격 증권·월 중 가용 (%)")
    samples = tables["delisted_sample_coverage"].query(
        "market == 'ALL' and delisted_history and split == 'internal_validation'"
    ).set_index("sample").loc[["S1", "S2", "S3"]]
    positions = np.arange(len(samples))
    middle.barh(positions - .17, samples.old_step42_actual_rows, height=.31, color=PERIOD_COLORS[0], label="기존 STEP 42")
    middle.barh(positions + .17, samples.available_actual_rows, height=.31, color=PERIOD_COLORS[1], label="최종")
    middle.set_yticks(positions, ["핵심 9개", "핵심 9개 + RIM", "정보군별 1개 이상"])
    middle.invert_yaxis()
    middle.set(title="상장폐지 이력 기업 · 모델 입력 가능 표본", xlabel="실제 라벨 동시 확보 증권·월")
    middle.legend(frameon=False)
    selection = tables["revised_feature_selection_summary"]
    y = np.arange(len(selection))
    for x, field in enumerate(["previous_core", "recommended", "comparison_without_fcf"]):
        right.scatter(np.repeat(x, len(y)), y, s=25, c=np.where(selection[field], "#216b54", "#e1e7e8"))
    right.set_xticks([0, 1, 2], ["기존", "권고", "FCF 제외"], rotation=20)
    right.set_yticks(y, selection.name)
    right.set(title="후속 검증용 변수 구성", xlim=(-.5, 2.5))
    right.invert_yaxis()
    fig.suptitle("상장폐지 이력 표본과 변수 구성 · 내부 검증 2022–2023")
    return fig


def write_review_figures(tables, config, destination, font=None):
    names = {name: spec["name"] for name, spec in config["features"].items()}
    with plt.rc_context({"font.family": korean_font(font), "axes.unicode_minus": False, "font.size": 10}):
        return [
            save(plot_revision_correlations(tables, config, names), destination, "before_after_correlations.png"),
            save(plot_revision_coverage(tables, names), destination, "before_after_coverage.png"),
            save(plot_partial_and_rim(tables, names), destination, "partial_rank_and_rim_correlations.png"),
            save(plot_rim_signals(tables, names), destination, "rim_predictability.png"),
            save(plot_cohort_selection(tables, names), destination, "delisted_coverage_and_selection.png"),
        ]
