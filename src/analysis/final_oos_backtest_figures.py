"""Korean presentation charts from the verified STEP 45 result tables."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .final_oos_backtest_data import MODELS
from .final_oos_backtest_report import NAMES
from .vqcm_feature_selection_figures import korean_font, save


COLORS = dict(A="#8265a5", B="#1f6ea1", C="#3b8661", D="#bd6f2a", E="#bd4a67", KOSPI="#344957")


def titles(ax, title, y=None, x=None, horizontal=False):
    ax.set(title=title, ylabel=y, xlabel=x)
    ax.grid(axis="x" if horizontal else "y", alpha=.18)
    ax.set_axisbelow(True)


def label_company(rows):
    return rows.company_name.fillna("이름 미확인") + " " + rows.code.astype("string")


def figures(tables, dev):
    prediction = tables["oos_prediction_performance"]
    p = prediction.query("scope == 'all_S9' and market == 'pooled'").set_index("model").reindex(list("ABCD"))
    source = dev.set_index("model").reindex(p.index)
    x = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(8.9, 4.9), layout="constrained")
    ax.bar(x-.18, source.validation_ic, .36, color="#9dabb9", label="2022–2023 내부 검증")
    ax.bar(x+.18, p.mean_rank_ic, .36, color="#246c94", label="독립 OOS")
    ax.axhline(0, linewidth=.7, color="#738390")
    ax.set_xticks(x, [f"{m} · {NAMES[m]}" for m in p.index])
    titles(ax, "순위 예측력 · 공통 S9", y="월평균 Rank IC")
    ax.legend(frameon=False)
    yield fig, "01_oos_rank_ic.png"

    daily = tables["daily_portfolio_nav"]
    fig, ax = plt.subplots(figsize=(10.3, 5.1), layout="constrained")
    for key in (*MODELS, "KOSPI"):
        rows = daily.loc[daily.model.eq(key)]
        ax.plot(rows.dt, rows.nav_krw / 1e8, color=COLORS[key], linewidth=1.4 if key == "KOSPI" else 1.2,
                linestyle="--" if key == "KOSPI" else "-", label=NAMES[key])
    ax.axhline(1, color="#8e9ba3", linewidth=.7)
    ax.legend(frameon=False, ncol=3)
    titles(ax, "모델별 1억 원 모의투자와 KOSPI 가격지수", y="일별 순자산 (억 원)")
    yield fig, "02_portfolio_nav.png"

    final = tables["final_portfolio_performance"].set_index("model").reindex(MODELS)
    fig, axs = plt.subplots(1, 2, figsize=(10.1, 4.9), layout="constrained")
    right = (final.net_return*100).to_numpy()
    left = (final.final_nav_krw/1e8).to_numpy()
    for ax, values, title, unit, fmt in [(axs[0], left, "최종 평가자산", "억 원", "{:.2f}"),
                                         (axs[1], right, "비용 반영 누적수익률", "%", "{:+.1f}")]:
        bars = ax.bar(MODELS, values, color=[COLORS[m] for m in MODELS], width=.66)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4)
        ax.margins(y=.13)
        titles(ax, title, y=unit)
    yield fig, "03_final_portfolio_performance.png"

    fig, ax = plt.subplots(figsize=(9.8, 4.7), layout="constrained")
    for key in MODELS:
        rows = daily.loc[daily.model.eq(key)]
        ax.plot(rows.dt, rows.drawdown*100, color=COLORS[key], label=NAMES[key], linewidth=1.15)
    titles(ax, "모형별 누적 최고점 대비 하락폭", y="순자산 하락폭 (%)")
    ax.legend(frameon=False, ncol=3)
    yield fig, "04_drawdown.png"

    annual = tables["annual_portfolio_returns"]
    years = annual.loc[annual.model.isin(MODELS)].pivot(index="label", columns="model", values="net_return")
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout="constrained")
    x = np.arange(len(years))
    for i, key in enumerate(MODELS):
        ax.bar(x + (i-2)*.15, years[key]*100, width=.14, label=NAMES[key], color=COLORS[key])
    ax.set_xticks(x, years.index)
    ax.legend(frameon=False, ncol=3)
    ax.axhline(0, linewidth=.7, color="#738390")
    titles(ax, "연도별 실제 가격 모의투자 수익률", y="비용 반영 수익률 (%)")
    yield fig, "05_annual_returns.png"

    cases = tables["company_case_studies"].copy()
    cases["label"] = cases.model + " · " + label_company(cases)
    fig, ax = plt.subplots(figsize=(9.9, 5.4), layout="constrained")
    y = np.arange(len(cases))
    ax.barh(y, cases.lot_net_return*100, color=[COLORS[k] for k in cases.model])
    ax.set_yticks(y, cases.label)
    for i, row in enumerate(cases.itertuples()):
        if pd.isna(row.lot_net_return):
            ax.text(0, i, "미체결 또는 확인 불가", va="center")
    ax.axvline(0, linewidth=.7, color="#738390")
    titles(ax, "최초 리밸런싱의 B·D 실제 기업 사례", x="해당 보유구간 순손익률 (%)", horizontal=True)
    ax.invert_yaxis()
    yield fig, "06_company_cases.png"

    contributions = tables["top_profit_loss_companies"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.1), layout="constrained")
    for model, ax in zip(("B","D"), axes, strict=True):
        rows = contributions.loc[contributions.model.eq(model)].sort_values("net_pnl_krw", ascending=False)
        values = rows.net_pnl_krw / 1e6
        ax.barh(np.arange(len(rows)), values, color=np.where(values < 0, "#af5370", COLORS[model]))
        ax.set_yticks(np.arange(len(rows)), label_company(rows))
        ax.axvline(0, linewidth=.7, color="#738390")
        ax.invert_yaxis()
        titles(ax, f"{model} · {NAMES[model]}", x="수익 기여도 (백만 원)", horizontal=True)
    fig.suptitle("기업별 수익·손실 상위 · 비용과 배당 포함")
    yield fig, "07_company_contributions.png"

    view = tables["company_selection_explanations"].groupby("model").agg(
        krx_pbr=("krx_pbr","median"), operating_margin=("operating_margin","median"),
        turnover=("turnover","median"), volatility=("volatility","median")).reindex(MODELS)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), layout="constrained")
    details = [("krx_pbr", "PBR", "배", 1), ("operating_margin", "분기 영업이익률", "%", 100),
               ("turnover", "거래회전율", "%", 100), ("volatility", "60거래일 변동성", "%", 100)]
    for ax, (key, title, unit, scale) in zip(axes.flat, details, strict=True):
        ax.bar(MODELS, view[key]*scale, color=[COLORS[m] for m in MODELS])
        titles(ax, title, y=unit)
    fig.suptitle("모형별 실제 선정 기업 특성 · 관측 중앙값")
    yield fig, "08_company_characteristics.png"


def write_figures(tables, dev, destination, font=None):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": [korean_font(font), "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        return [save(fig, destination, name) for fig, name in figures(tables, dev)]
