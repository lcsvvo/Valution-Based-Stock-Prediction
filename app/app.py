from pathlib import Path
from io import BytesIO
from html import escape
import base64
from datetime import datetime

import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageDraw

from data_source import assessment_date, load_mascot, load_snapshot, snapshot_revision
from market_snapshot import SOURCE_HOMES, fetch_market_snapshot
from news import fetch_naver_news, fetch_news, select_news
from settings import gemini_settings, naver_settings
from watchlist import sync_watchlist, toggle_watchlist
from valuation import (
    BALANCED, BASELINE_HINT, COLORS, CONTRIBUTION_HINT, FACTOR_DESCRIPTIONS, FACTORS, LABELS,
    POSITION_HINT, RESEARCH_DIFFERENCE, RESEARCH_SLIDER_WEIGHTS, RESEARCH_WEIGHTS, compare,
    display_contributions, factor_position, factor_positions, overall_position,
    normalize, position_percent, rank_movement, redistribute, strengths, weight_label,
)

RANK_LIMIT = 7
METRIC_ROWS = {
    "V": (("low_pbr", "주가순자산비율 (PBR)"), ("m1", "업종 중앙값 대비 PBR 할인율")),
    "Q": (("revenue_yoy", "분기 매출 증가율 (전년 동기 대비)"), ("operating_margin", "분기 영업이익률")),
    "C": (("ocf_yield", "영업현금흐름 수익률"), ("fcf_yield", "잉여현금흐름 수익률")),
    "M": (("turnover", "거래회전율"), ("momentum_60d", "60거래일 수정주가 수익률"),
          ("volatility", "최근 60거래일 일간 변동성")),
}
NEWS_VIEWS = {
    "전체": None,
    "기업 실적": {"earnings"},
    "공시·배당": {"filing", "shareholder"},
    "증시": {"market"},
    "선택 기업": None,
}
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="VALUE QUEST", layout="wide")
st.html((ROOT / "dashboard.css").read_text(encoding="utf-8"))
try:
    DATE = assessment_date()
    revision = snapshot_revision()
    from research import cumulative_returns, load_research

    PERIOD, _, RISK = load_research()
    cumulative_chart = cumulative_returns()
except (OSError, ValueError, TypeError, KeyError):
    st.title("VALUE QUEST")
    st.info("기업 평가와 전략 차트를 보려면 승인된 데이터 스냅샷이 필요합니다.")
    st.markdown(
        "연구 모형은 가치·기업의 질·시장 반응에 속한 일곱 변수의 "
        "시장·월별 순위를 같은 비중으로 결합합니다."
    )
    st.caption("데이터 요구사항과 로컬 실행 방법은 저장소의 docs/reproduction.md에 있습니다.")
    st.stop()

from assistant_engine import respond

ss = st.session_state
ss.setdefault("weights", BALANCED)
ss.setdefault("research_preset", False)
ss.setdefault("selected", None)
ss.setdefault("chat", [])
if ss.research_preset and ss.weights != RESEARCH_SLIDER_WEIGHTS:
    ss.weights = RESEARCH_SLIDER_WEIGHTS
    for factor, weight in zip(FACTORS, ss.weights):
        ss[f"weight_{factor}"] = weight
for factor, weight in zip(FACTORS, ss.weights):
    ss.setdefault(f"weight_{factor}", weight)


def set_weights(weights, research_preset=False):
    ss.weights = weights
    ss.research_preset = research_preset
    for factor, weight in zip(FACTORS, weights):
        ss[f"weight_{factor}"] = weight


def change_weight(index):
    active = RESEARCH_WEIGHTS if ss.research_preset else ss.weights
    set_weights(redistribute(active, index, ss[f"weight_{FACTORS[index]}"]))


@st.cache_data(show_spinner=False)
def snapshot(revision):
    return load_snapshot(revision)


@st.cache_data(ttl=600, show_spinner=False)
def market_feed():
    return fetch_news()


@st.cache_data(ttl=300, show_spinner=False)
def market_quotes():
    return fetch_market_snapshot()


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def naver_company_feed(name, code, search_name, _client_id, _client_secret):
    return fetch_naver_news(name, code, _client_id, _client_secret, search_name=search_name)


api_key, model = gemini_settings()
naver_id, naver_secret = naver_settings()
main_avatar = load_mascot("main_muhan.png")
ai_avatar = load_mascot("ai_muhan.png")
with st.container(key="dashboard_header", gap="small"):
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="brand_header"):
        if main_avatar:
            st.image(main_avatar, width=105)
        st.html('<div class="brand"><b>VALUE QUEST</b>'
                '<span class="brand-tagline">데이터 기반 기업가치 평가 서비스</span></div>', width="content")
    with st.container(key="dashboard_heading"):
        title, date_label = st.columns([3, 1], vertical_alignment="bottom")
        title.title("무한이의 기업가치 분석", anchor=False)
        date_label.html(f'<p class="assessment-date">평가 기준일 · {DATE:%Y.%m.%d}</p>')


weights = RESEARCH_WEIGHTS if ss.research_preset else ss.weights
slider_progress = "".join(
    f".st-key-weight_{factor} {{--weight-progress:{weight}%;}}"
    for factor, weight in zip(FACTORS, ss.weights)
)
stack_progress = "".join(
    f"--weight-{factor.lower()}:{weight:.10%};"
    for factor, weight in zip(FACTORS, normalize(weights))
)
st.html(f"<style>{slider_progress}.weight-stack{{{stack_progress}}}</style>")

with st.container(key="weights"):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html('<h2 class="weight-title">무한이의 평가 기준</h2>')
        with st.container(horizontal=True, vertical_alignment="center", width="content", gap="xsmall"):
            st.button("연구 모형 적용", key="research_weights", width="content",
                      help=RESEARCH_DIFFERENCE, on_click=set_weights, args=(RESEARCH_SLIDER_WEIGHTS, True))
            st.button("", icon=":material/restart_alt:", key="reset_weights", width="content",
                      help="평가 비중 초기화 · 네 가지 요소를 각각 25%로 되돌립니다.",
                      on_click=set_weights, args=(BALANCED,))
    for index, (column, factor, label) in enumerate(zip(st.columns(4), FACTORS, LABELS)):
        with column:
            percentage = weight_label(weights, index).removesuffix("%")
            st.html(f'<div class="weight-value" style="--weight-accent:{COLORS[index]}">'
                    f'<span title="{FACTOR_DESCRIPTIONS[index]}">{factor} · {label}</span>'
                    f'<strong>{percentage}<small>%</small></strong></div>')
            st.slider(f"{factor} · {label}", 0, 100, step=1, key=f"weight_{factor}",
                      on_change=change_weight, args=(index,), help=FACTOR_DESCRIPTIONS[index], label_visibility="collapsed")

    segments = "".join(
        f'<span style="width:var(--weight-{factor.lower()});background:{color}"></span>'
        for factor, color in zip(FACTORS, COLORS)
    )
    st.html('<div class="weight-summary"><span>평가 비중</span>'
            f'<div class="weight-stack" aria-hidden="true">{segments}</div>'
            f'<span class="weight-stack-total" aria-label="합계 {sum(ss.weights)}%">{sum(ss.weights)}%</span></div>')

try:
    rows = snapshot(revision)
    dataset_ready = True
except (OSError, ValueError, TypeError, KeyError):
    rows = []
    dataset_ready = False
@st.cache_data(show_spinner=False)
def snapshot_positions(rows):
    return factor_positions(rows)


ranked = compare(rows, weights, snapshot_positions(rows))
by_id = {row["id"]: row for row in ranked}
stored = sync_watchlist()
saved = set(stored or ())
available_saved = [row["id"] for row in ranked if row["id"] in saved]
saved_pair = [identity for identity in ss.get("saved_pair", ()) if identity in available_saved]
if len(saved_pair) != 2:
    saved_pair = available_saved[:2]
selected = None


@st.cache_data(show_spinner=False)
def sparkline(prices, change, selected, show_average=False):
    if change > 0.5:
        line_color, point_color = "#4D866C", "#286247"
    elif change < -0.5:
        line_color, point_color = "#AC646F", "#823D4C"
    else:
        line_color, point_color = "#63758F", "#324862"
    width, height, padding = 300, 84, 8
    low, high = min(prices), max(prices)
    points = [
        (padding + i * (width - 2 * padding) / (len(prices) - 1),
         height - padding - (value - low) * (height - 2 * padding) / (high - low) if high > low else height / 2)
        for i, value in enumerate(prices)
    ]
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    if show_average:
        average_y = sum(y for _, y in points) / len(points)
        for x in range(padding, width - padding, 12):
            draw.line(((x, average_y), (min(x + 6, width - padding), average_y)), fill="#A0AEC1", width=3)
    draw.line(points, fill=line_color, width=7 if selected else 5, joint="curve")
    x, y = points[-1]
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=point_color)
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def price_trend(row, selected):
    if not row["price_window"]:
        return '<span class="rank-cell" title="검증된 수정주가 60거래일 미충족">—</span>'
    start, prices = row["price_window"]
    change = (prices[-1] / prices[0] - 1) * 100
    description = escape(f"{row['name']} 수정주가 · {start} ~ {row['date']} · {change:+.1f}%", quote=True)
    return (f'<img class="rank-sparkline" src="data:image/png;base64,{sparkline(prices, change, selected)}" '
            f'alt="{description}" title="{description}">')


def render_market_snapshot():
    quotes, checked = market_quotes()
    parts = ['<section class="market-snapshot" aria-label="시장 현황"><h4>시장 현황</h4>']
    for entry in quotes:
        parts.append(f'<div class="market-quote"><a class="market-symbol" href="{entry.source}" '
                     f'target="_blank" rel="noopener noreferrer">{entry.name}</a>')
        if entry.value is None:
            parts.append('<small>시세 조회 불가</small></div>')
            continue
        parts.append(f'<strong>{entry.value:,.2f}</strong>')
        if entry.change is not None:
            direction = "rank-up" if entry.change > 0 else "rank-down" if entry.change < 0 else ""
            parts.append(f'<span class="market-change {direction}">{entry.change:+.2f}%</span>')
            graph = sparkline(entry.history, entry.change, False, show_average=True)
            start, end = entry.session_dates[0], entry.session_dates[-1]
            parts.append(f'<figure class="market-trend" title="연한 점선은 표시 기간의 평균입니다.">'
                         f'<img class="market-sparkline" src="data:image/png;base64,{graph}" '
                         f'alt="{entry.name} 최근 {len(entry.history)}개 관측값과 기간 평균선">'
                         f'<figcaption><span>{start:%m.%d}</span><span>{end:%m.%d}</span></figcaption></figure>')
        basis = (f"{entry.as_of:%m.%d %H:%M} KST 기준" if isinstance(entry.as_of, datetime)
                 else f"{entry.as_of:%m.%d} 일별 시세")
        parts.append(f'<small>{basis}</small></div>')
    providers = dict.fromkeys(entry.provider for entry in quotes if entry.value is not None)
    sources = " · ".join(f'<a href="{SOURCE_HOMES[name]}" target="_blank" rel="noopener noreferrer">{name}</a>'
                         for name in providers)
    status = "지연 시세" if sources else "시세 연결 지연"
    parts.append(f'<p class="market-source"><span title="조회 {checked:%Y.%m.%d %H:%M} KST">'
                 f'{status} · {checked:%H:%M} 조회</span>{f"<span>{sources}</span>" if sources else ""}</p></section>')
    st.html("".join(parts))


def news_tag(title):
    categories = (
        ("shareholder", "주주환원", ("배당", "자사주", "자기주식", "주주환원")),
        ("earnings", "기업실적", ("실적", "매출", "영업이익", "순이익", "흑자", "적자", "수익성")),
        ("filing", "공시", ("공시",)),
        ("company", "기업동향", ("합병", "증자", "인수", "분할", "상장")),
    )
    for kind, label, keywords in categories:
        if any(keyword in title for keyword in keywords):
            return kind, label
    return "market", "시장동향"


def position_hint(population):
    return f"평가 대상 {population:,}개 기업. {POSITION_HINT}"


def contribution_label(value):
    return "—" if value is None else f"{value:.2f}"


def strength_summary(company):
    strong, weak = strengths(company)
    return f"강점 {', '.join(strong) or '—'} · 약점 {', '.join(weak) or '—'}"


def score_table(company):
    parts = ['<div class="factor-table"><div class="factor-head factor-grid">'
             '<span>평가 요소</span><span>요소별 상대적 위치</span><span>가중치</span>'
             f'<span title="{CONTRIBUTION_HINT}">가중치 반영 기여도</span></div>']
    contributions = display_contributions(company)
    actual = company.get("metrics", {})
    best = max((value for value in company["contributions"] if value is not None), default=0)
    for i, (factor, label, color) in enumerate(zip(FACTORS, LABELS, COLORS)):
        position = company["factor_positions"].get(factor)
        position_html = factor_position(company, factor)
        progress = ""
        if position:
            progress = (f'<span class="track factor-progress" aria-hidden="true">'
                        f'<i style="width:{100 - position_percent(*position):.2f}%;background:{color}"></i></span>')
            position_html = f'<span title="{position_hint(position[1])}">{position_html}</span>'
        contribution = contributions[i] if position else None
        highlight = ' class="best"' if best > 0 and company["contributions"][i] == best else ""
        weight_note = '<small class="detail-meta">종합 미반영</small>' if position and weights[i] == 0 else ""
        parts.append(f'<details class="factor-detail"><summary class="factor-grid factor-row">'
                     f'<span title="{FACTOR_DESCRIPTIONS[i]}"><span class="letter">{factor}</span>{label}'
                     f'<span class="factor-chevron"></span></span>'
                     f'<span>{position_html}</span><span>{weight_label(weights, i)}{weight_note}</span>'
                     f'<span><b{highlight}>{contribution_label(contribution)}</b></span>{progress}</summary>'
                     '<dl class="factor-metrics"><div><dt>평가 지표</dt><dd>실제 수치</dd></div>')
        for field, name in METRIC_ROWS[factor]:
            value = actual.get(field)
            formatted = "—" if value is None else f"{value:.2f}배" if field == "low_pbr" else f"{value:.2%}"
            parts.append(f"<div><dt>{name}</dt><dd>{formatted}</dd></div>")
        parts.append("</dl></details>")
    st.html("".join(parts) + "</div>")


def comparison(company):
    with st.container(key="comparison_controls"):
        chooser, mode = st.columns([8, 2], gap="small", vertical_alignment="bottom")
    use_saved = mode.checkbox("관심 기업끼리 비교", key="compare_saved",
                              help="저장한 기업에 현재 평가 가중치를 동일하게 적용합니다.")
    if use_saved:
        if len(available_saved) < 2:
            st.info("비교하려면 관심 기업을 두 곳 이상 저장해 주세요.")
            return
        options = saved_pair + [identity for identity in available_saved if identity not in saved_pair]
        pair = chooser.multiselect(
            "관심 기업 선택", options, default=saved_pair, max_selections=2,
            key="saved_comparison_selection", format_func=lambda identity: by_id[identity]["name"],
        )
        if len(pair) != 2:
            st.info("비교할 관심 기업 두 곳을 선택해 주세요.")
            return
        ss.saved_pair = pair
        firms = [by_id[identity] for identity in pair]
    else:
        alternatives = [row["id"] for row in ranked if row["id"] != company["id"]]
        if not alternatives:
            st.info("비교할 기업이 없습니다.")
            return
        if ss.get("compare_firm") not in alternatives:
            ss.compare_firm = alternatives[0]
        other_id = chooser.selectbox(
            "비교 기업", alternatives, key="compare_firm",
            format_func=lambda identity: f"{by_id[identity]['name']} ({by_id[identity]['code']})",
        )
        other = by_id[other_id]
        firms = [company, other]
    entries = ['<div class="company-comparison"><table><thead><tr><th scope="col">평가 기준</th>']
    entries.extend(f'<th scope="col">{escape(row["name"])}</th>' for row in firms)
    entries.append('</tr></thead><tbody><tr><th scope="row">순위 · 상대적 위치</th>')
    entries.extend(
        f'<td title="{position_hint(row["population"])}">'
        f'{str(row["rank"]) + "위 · " if row["rank"] is not None else ""}{overall_position(row)}</td>'
        for row in firms
    )
    entries.append("</tr>")
    shown = [display_contributions(row) for row in firms]
    for i, (factor, label) in enumerate(zip(FACTORS, LABELS)):
        entries.append(f'<tr><th scope="row" title="{FACTOR_DESCRIPTIONS[i]}">{factor} · {label}</th>')
        for row, contributions in zip(firms, shown):
            position = row["factor_positions"].get(factor)
            note = '<small class="detail-meta">종합 미반영</small>' if position and weights[i] == 0 else ""
            title = f' title="{position_hint(position[1])}"' if position else ""
            contribution = contribution_label(contributions[i] if position else None)
            bar = ""
            if position:
                width = 100 - position_percent(*position)
                bar = (f'<div class="track comparison-track" aria-hidden="true">'
                       f'<i style="width:{width:.2f}%"></i></div>')
            entries.append(f'<td><div class="comparison-values">'
                           f'<span{title}>{factor_position(row, factor)}</span>'
                           f'<small class="detail-meta" title="{CONTRIBUTION_HINT}">'
                           f'기여도 {contribution}</small></div>{bar}'
                           f'{note}</td>')
        entries.append("</tr>")
    entries.append('<tr><th scope="row">상대적 강점·약점</th>')
    entries.extend(f"<td>{escape(strength_summary(row))}</td>" for row in firms)
    st.html("".join(entries) + "</tr></tbody></table></div>")


with st.container(key="analysis_row"):
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True, key="ranking", height="stretch"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.html(f'<div class="card-heading"><div><h3>맞춤형 기업 순위 TOP {RANK_LIMIT}</h3>'
                        '<span class="detail-meta">VQCM 기반 맞춤형 기업가치 순위</span></div></div>')
                with st.popover("", icon=":material/search:", help="기업 검색", key="rank_search"):
                    query = st.text_input("기업 검색", placeholder="기업명·종목코드·업종",
                                          key="firm_search").strip().casefold()
                    if query:
                        st.button("검색어 지우기", key="clear_firm_search", on_click=ss.update,
                                  kwargs={"firm_search": ""})
            all_tab, saved_tab = st.tabs(["전체 기업", "관심 기업"], key="ranking_views", on_change="rerun")
            showing_saved = bool(saved_tab.open)
            view = saved_tab if showing_saved else all_tab
            st.html(f'<style>.st-key-ranking [role="tablist"] [role="tab"]:last-child::after '
                    f'{{content:" ({len(available_saved)})";margin-left:0.2rem;}}</style>')
            visible = [row for row in ranked if (not showing_saved or row["id"] in available_saved) and query in
                       f"{row['name']} {row['code']} {row['sector']} {row['market']}".casefold()]
            if not showing_saved:
                visible = visible[:RANK_LIMIT]
            ids = [row["id"] for row in visible]
            if ss.selected not in ids:
                ss.selected = ids[0] if ids else None
            selected = by_id.get(ss.selected)
            with view:
                if visible:
                    with st.container(key="ranking_table", gap=None):
                        widths = [0.55, 1.7, 1.05, 1.35, 1.35, 1.15, 0.55]
                        headings = (
                            ("순위", "종합 점수가 같으면 종목 식별자 오름차순으로 정렬합니다."),
                            ("기업명", ""), ("기본 순위", BASELINE_HINT),
                            ("상대적 약점", "다른 평가 요소보다 상대적 위치가 낮은 항목입니다."),
                            ("60일 수정주가", ""), ("상대적 위치", position_hint(len(rows))), ("관심", ""),
                        )
                        for column, (heading, hint) in zip(st.columns(widths), headings):
                            column.html(f'<span class="rank-label" title="{hint}">{heading}</span>')
                        for row in visible:
                            number, company, baseline, strength, trend, total, bookmark = st.columns(
                                widths, vertical_alignment="center"
                            )
                            rank = f'{row["rank"]:02d}' if row["rank"] is not None else "—"
                            number.html(f'<span class="rank-cell">{rank}</span>')
                            change = row["change"]
                            with company:
                                with st.container(key=f"rank_company_{row['id']}", gap=None):
                                    st.button(row["name"], key=f"firm_{row['id']}",
                                              type="primary" if row["id"] == ss.selected else "secondary",
                                              on_click=ss.update, kwargs={"selected": row["id"]}, width="stretch")
                            direction = "rank-up" if change and change > 0 else "rank-down" if change else ""
                            baseline_rank = f'{row["base_rank"]}위' if row["base_rank"] is not None else "—"
                            movement = rank_movement(row)
                            delta = (f"▲{change}" if change > 0 else f"▼{-change}") if change else (
                                "변동 없음" if change == 0 else "비교 불가"
                            )
                            baseline.html(f'<span class="rank-cell" title="{movement} · {BASELINE_HINT}">'
                                          f'{baseline_rank}<small class="rank-cell rank-movement {direction}">{delta}</small></span>')
                            _, weaknesses = strengths(row)
                            strength.html(f'<span class="rank-cell rank-strength">'
                                          f'{escape(", ".join(weaknesses) or "—")}</span>')
                            trend.html(price_trend(row, row["id"] == ss.selected))
                            total.html(f'<strong class="rank-cell rank-score" title="{position_hint(len(rows))}">'
                                       f'{overall_position(row)}</strong>')
                            marked = row["id"] in saved
                            bookmark.button("", key=f"bookmark_{row['id']}",
                                            icon=":material/bookmark:" if marked else ":material/bookmark_border:",
                                            help="관심 기업에서 삭제" if marked else "관심 기업에 저장",
                                            on_click=toggle_watchlist, args=(row["id"],), disabled=stored is None)
                elif dataset_ready:
                    st.info("저장한 관심 기업이 없습니다." if showing_saved and not query else "검색 결과가 없습니다.")
                else:
                    st.warning("확정 연구 데이터를 불러오지 못했습니다. 데이터 경로와 원본 버전을 확인해 주세요.")

    with right:
        with st.container(border=True, key="detail", height="stretch"):
            if selected:
                position = overall_position(selected)
                share = position_percent(selected["rank"], len(rows)) if selected["rank"] is not None else 100
                st.html(f'<div class="card-heading detail-heading"><div><h3>{escape(selected["name"])} 상세 분석</h3>'
                        f'<span class="detail-meta">{escape(selected["market"])} · {escape(selected["sector"])}</span>'
                        f'<span class="detail-meta" title="{BASELINE_HINT}">{rank_movement(selected)}</span></div>'
                        f'<div class="score-gauge relative-gauge" style="--score-progress:{100-share:.2f}%" '
                        f'title="{position_hint(len(rows))}"><div><b>{position}</b><small>상대적 위치</small></div></div></div>')
                analysis_tab, comparison_tab = st.tabs(
                    ["개별 분석", "기업 비교"], key="detail_tabs", on_change="rerun"
                )
                if analysis_tab.open:
                    with analysis_tab:
                        st.html(f'<p class="evaluation-note">{escape(strength_summary(selected))} · VQCM 요소 간 상대 비교</p>')
                        score_table(selected)
                if comparison_tab.open:
                    with comparison_tab:
                        comparison(selected)
            else:
                st.html('<div class="card-heading"><h3>기업 상세 분석</h3></div>')
                st.write("순위에서 기업을 선택하면 분석 결과를 볼 수 있습니다.")


def benchmark_panel():
    metrics = (
        ("누적 수익률", "누적 수익률", "%", False),
        ("MDD", "최대 낙폭 (MDD)", "%", True),
        ("Sharpe", "Sharpe Ratio", "", False),
        ("변동성", "변동성", "%", True),
    )
    cards = []
    for key, label, unit, lower_is_better in metrics:
        strategy, market = RISK[key]
        difference = abs(strategy) - abs(market) if lower_is_better else strategy - market
        favorable = difference < 0 if lower_is_better else difference > 0
        direction = "benchmark-favorable" if favorable else "benchmark-unfavorable" if difference else ""
        if lower_is_better and difference:
            delta = f"{abs(difference):.2f}%p {'낮음' if difference < 0 else '높음'}"
        else:
            delta = f"{difference:+.2f}" + ("%p" if unit else "")
        strategy_value = f"{strategy:+.2f}{unit}" if key == "누적 수익률" else f"{strategy:.2f}{unit}"
        cards.append(f'<div><span>{label}</span><strong>{strategy_value}</strong>'
                     f'<small>KOSPI {market:.2f}{unit}</small><small class="{direction}">{delta}</small></div>')
    st.html('<div class="benchmark-grid" aria-label="VQM 균등과 KOSPI 비교">' + "".join(cards) + "</div>")


with st.container(key="research_row"):
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True, key="performance", height="stretch"):
            st.html('<div class="card-heading"><h3>연구 검증 전략 성과</h3></div>'
                    f'<p class="evaluation-note">{PERIOD[0]} ~ {PERIOD[1]} · 거래비용 편도 0.15%</p>')
            with st.container(key="performance_split", height="stretch"):
                summary_column, chart_column = st.columns([2, 3], gap="small")
                with summary_column:
                    st.html('<h4 class="performance-section-title">VQM 변수 균등</h4>')
                    benchmark_panel()
                with chart_column:
                    try:
                        dates, strategy, benchmark = cumulative_chart
                    except (OSError, ValueError, KeyError):
                        st.info("누적 수익률 추이를 불러오지 못했습니다.")
                    else:
                        st.html('<h4 class="performance-section-title">누적 수익률 추이</h4>')
                        chart = go.Figure()
                        for name, values, color in (
                            ("VQM 변수 균등", strategy, "#142B55"),
                            ("KOSPI", benchmark, "#8095D6"),
                        ):
                            chart.add_scatter(
                                x=dates, y=values, mode="lines", name=name,
                                line=dict(color=color, width=2.5),
                                hovertemplate="%{x|%Y-%m-%d}<br>%{y:+.2f}%",
                            )
                        last_session = len(dates) - 1
                        date_ticks = [dates[last_session * index // 3] for index in range(4)]
                        chart.update_layout(
                            margin=dict(l=4, r=30, t=34, b=10),
                            paper_bgcolor="white", plot_bgcolor="white",
                            legend=dict(orientation="h", x=0, y=1, yanchor="bottom"),
                            xaxis=dict(tickmode="array", tickvals=date_ticks, tickformat="%Y.%m",
                                       tickfont=dict(size=10), fixedrange=True, automargin=True),
                            yaxis=dict(ticksuffix="%", nticks=6, fixedrange=True, automargin=True,
                                       gridcolor="#E4E8F0", zerolinecolor="#C3CEDF"),
                        )
                        st.plotly_chart(chart, width="stretch", height="stretch", config={"displayModeBar": False},
                                        key="research_cumulative_returns")

    with right:
        with st.container(border=True, key="market", height="stretch"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.html('<div class="card-heading"><h3>주요 시장 이슈</h3></div>')
                if st.button("", key="refresh_news", icon=":material/refresh:",
                             help="뉴스 새로고침", width="content"):
                    market_feed.clear()
                    naver_company_feed.clear()
                    market_quotes.clear()
            with st.container(key="market_split"):
                news_column, snapshot_column = st.columns([7, 3], gap="small")
                with news_column:
                    tabs = st.tabs(list(NEWS_VIEWS), key="market_tabs", on_change="rerun")
                    active_news, categories = next((tab, kinds) for tab, kinds in zip(tabs, NEWS_VIEWS.values()) if tab.open)
                    with st.spinner("뉴스 확인 중…"):
                        news, checked = market_feed()
                    with active_news:
                        candidates = news if categories is None else [
                            item for item in news if news_tag(item["title"])[0] in categories
                        ]
                        company_only = active_news is tabs[-1]
                        company_available = not company_only or selected is not None
                        if company_only and selected:
                            st.html(f'<p class="evaluation-note">{escape(selected["name"])} 관련 뉴스</p>')
                        items = select_news(candidates, selected["name"] if selected else None, limit=4,
                                            code=selected["code"] if selected else None,
                                            company_only=company_only) if company_available else []
                        naver_status = None
                        if company_only and selected and naver_id and naver_secret:
                            try:
                                naver_items, naver_checked = naver_company_feed(
                                    selected["name"], selected["code"], selected.get("news_name"), naver_id, naver_secret,
                                )
                            except (requests.RequestException, ValueError, TypeError, KeyError):
                                naver_status = "조회 실패"
                            else:
                                if naver_items:
                                    items, checked = naver_items, naver_checked
                                else:
                                    naver_status = "검색 결과 없음"
                            if naver_status and items:
                                st.caption(f"네이버 뉴스 {naver_status} · RSS 관련 기사")
                        if not company_available:
                            st.info("순위에서 기업을 선택해 주세요.")
                        elif not items:
                            if naver_status == "조회 실패":
                                st.info("네이버 뉴스에 연결하지 못했습니다. 잠시 후 새로고침해 주세요.")
                            elif naver_status == "검색 결과 없음":
                                st.info("최근 30일 내 관련 뉴스 검색 결과가 없습니다.")
                            elif not news:
                                st.info("뉴스를 가져오지 못했습니다.")
                            else:
                                st.info("수집한 RSS에서 선택 기업의 관련 기사를 찾지 못했습니다."
                                        if company_only else "해당 분류의 기사가 없습니다.")
                        for item in items:
                            category, label = news_tag(item["title"])
                            st.html(f'<article class="news-item"><span class="news-tag news-tag-{category}">{label}</span>'
                                    f'<div><a href="{escape(item["link"], quote=True)}" target="_blank" rel="noopener noreferrer">'
                                    f'{escape(item["title"])} ↗</a>'
                                    f'<small>{escape(item["source"])} · {escape(item["date"])}</small></div></article>')
                    st.html(f'<p class="news-updated">뉴스 업데이트 {escape(checked)}</p>')
                with snapshot_column:
                    render_market_snapshot()


notes = []
if dataset_ready:
    notes.append(f'<p><b>평가 대상</b> {len(rows):,}종목</p>')
notes.append(f'<p>{POSITION_HINT}</p>')
st.html('<footer class="dashboard-notes" aria-label="데이터 안내">' + "".join(notes) + "</footer>")


def send_question(question=None):
    query = (question or ss.get("chat_question", "")).strip()
    if not query:
        return
    current_saved = [identity for identity in ss.get("saved_pair", ()) if identity in available_saved]
    answer = respond(query, rows, weights, ss.selected, api_key, model,
                     ss.get("external_enabled", True), news=news, ranked=ranked,
                     saved_ids=current_saved if len(current_saved) == 2 else saved_pair)
    ss.chat = [*ss.chat[-9:], (query, answer)]


with st.container(key="chat_launcher"):
    chat = st.popover("무한이에게 질문하기", icon=":material/support_agent:",
                      key="muhan_chat", on_change="rerun")
    if ai_avatar:
        with st.container(key="launcher_avatar", gap=None):
            st.image(ai_avatar, width=56)
    if chat.open:
        with chat, st.container(key="muhan_panel"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                              gap="xsmall", wrap=False, key="muhan_header"):
                with st.container(horizontal=True, vertical_alignment="center", width="content",
                                  gap="xsmall", wrap=False, key="muhan_identity"):
                    if ai_avatar:
                        st.image(ai_avatar, width=40)
                    st.html('<div class="muhan-brand"><strong>무한이 AI</strong>'
                            '<span>기업가치 분석 도우미</span></div>')
                with st.container(horizontal=True, vertical_alignment="center", gap=None,
                                  width="content", wrap=False, key="muhan_actions"):
                    if st.button("", icon=":material/settings:", help="Gemini 설정", key="muhan_settings"):
                        ss.muhan_settings_open = not ss.get("muhan_settings_open", False)
                    st.button("", icon=":material/restart_alt:", help="대화 초기화", key="clear_chat",
                              on_click=ss.update, kwargs={"chat": []})
                    st.button("", icon=":material/close:", help="채팅창 닫기", key="close_muhan",
                              on_click=ss.update, kwargs={"muhan_chat": False})

            if ss.get("muhan_settings_open", False):
                with st.container(key="muhan_preferences"):
                    st.checkbox("Gemini로 외부 질문 보내기",
                                value=bool(api_key) and ss.get("external_enabled", True),
                                disabled=not api_key,
                                on_change=lambda: ss.update(external_enabled=ss.gemini_consent),
                                key="gemini_consent")

            if ss.chat:
                with st.container(height=340, border=False, autoscroll=True, key="muhan_history"):
                    for query, answer, *legacy_context in ss.chat:
                        if legacy_context:
                            answer = "\n".join(line for line in answer.splitlines() if not line.startswith("STEP ")).rstrip()
                        with st.chat_message("user"):
                            st.markdown(query)
                        with st.chat_message("assistant", avatar=ai_avatar):
                            st.markdown(answer)
            else:
                with st.container(key="muhan_welcome"):
                    st.html('<div class="muhan-greeting"><p>안녕하세요! 무엇이 궁금하신가요?</p>'
                            '<p>기업의 평가 근거부터 시장 흐름까지 함께 살펴봐요.</p></div>')
                    suggestions = (
                        ("기업 선정 이유", "이 기업이 선정된 이유는?"),
                        ("가중치 변경 효과", "가치 비중을 50%로 변경하면?"),
                        ("전략 수익률", "VQM 균등 전략의 수익률은?"),
                    )
                    with st.container(horizontal=True, wrap=True, gap="xxsmall", key="muhan_suggestions"):
                        for i, (label, question) in enumerate(suggestions):
                            st.button(f"{label} ↗", key=f"quick_{i}", on_click=send_question, args=(question,))

            with st.container(key="chat_composer"):
                st.chat_input("무한이에게 질문하세요", key="chat_question", max_chars=800, on_submit=send_question)
