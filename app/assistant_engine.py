"""Answer research questions locally and fetch external context only when requested."""
from functools import lru_cache
import re

from news import select_news
from research import load_research
from valuation import (
    FACTORS, LABELS, RESEARCH_DIFFERENCE, compare,
    display_contributions, factor_position, overall_position, rank_movement, redistribute,
    strengths, weight_label,
)

GREETING = re.compile(r"(?:안녕(?:하세요|하십니까|해요)?|반갑습니다|반가워요|하이|hi|hello)[.!?~\s]*", re.I)
MIXED_REPEAT = re.compile(r"(?<!\w)([가-힣]{2,12})\s+(?:the|a|an|and|or|of|to|in|on|for)\s+\1", re.I)

LOCAL = re.compile(r"기업\s*[A-H](?![a-z])|선택\s*기업|이\s*기업|순위|기여|점수|가중치|비중|"
                   r"개인화|균형형|백테스트|VQCM|VQM|선정\s*(?:이유|근거)|Rank\s*IC|상위권|상대적|강점|약점|관심\s*기업|평가\s*기준|"
                   r"(?:우리|연구|고정)\s*(?:전략|모형|성과|결과)", re.I)
CURRENT = re.compile(r"뉴스|기사|공시|오늘|최근|최신|실시간|전망|시황|현재\s*(?:시장|주가|금리|환율)", re.I)
PERFORMANCE = re.compile(r"수익률|백테스트|성과|MDD|Sharpe|Rank\s*IC|낙폭", re.I)
SCENARIO = re.compile(r"(기업의 질|현금흐름|시장 반응|가치|[VQCM])\s*(?:의)?\s*"
                      r"(?:가중치|비중)?\s*(?:을|를|이|가)?\s*(\d+(?:\.\d+)?)\s*(?:%|퍼센트)", re.I)


def named_company(question, ranked):
    for row in sorted(ranked, key=lambda item: -len(item["name"])):
        for token in {row["name"], row.get("code", "")} - {""}:
            if re.search(r"(?<!\w)" + re.escape(token) + r"(?![A-Za-z0-9])", question, re.I):
                return row
    return None


def classify(question, named=False):
    local = bool(LOCAL.search(question)) or (named and bool(CURRENT.search(question)))
    if local:
        return "mixed" if CURRENT.search(question) else "local"
    return "external"


def firm_breakdown(firm, raw):
    strong, weak = strengths(firm)
    contributions = display_contributions(firm)
    details = []
    for i, (factor, label) in enumerate(zip(FACTORS, LABELS)):
        position = factor_position(firm, factor)
        line = f"- {label} {position} · 가중치 {weight_label(raw, i)}"
        if factor in firm["factor_positions"]:
            value = contributions[i]
            line += f" · 가중치 반영 기여도 {value:.2f}" if value is not None else ""
            if raw[i] == 0:
                line += " · 종합 미반영"
        details.append(line)
    rank = f" · {firm['rank']}위" if firm["rank"] is not None else ""
    strengths_text = f"상대적 강점 {', '.join(strong) or '없음'} · 상대적 약점 {', '.join(weak) or '없음'}"
    return (
        f"**{firm['name']} · {overall_position(firm)}{rank}**\n\n"
        f"기본 순위 대비 {rank_movement(firm)}\n\n{strengths_text}\n\n"
        + "\n".join(details)
    )


def local_answer(question, rows, raw, firm, saved_firms=()):
    if re.search(r"관심\s*기업", question) and re.search(r"비교|차이|다르|강점|약점|요소", question):
        if len(saved_firms) < 2:
            return "관심 기업을 두 곳 이상 저장하면 동일한 가중치로 비교할 수 있어요."
        return "**관심 기업 비교 · 현재 가중치 적용**\n\n" + "\n\n".join(
            firm_breakdown(row, raw) for row in saved_firms
        )
    model_question = re.search(r"연구|VQM", question, re.I)
    if model_question and re.search(r"차이|다르|뜻|설명|정의|뭐|어떻|가중치|비중", question) and not SCENARIO.search(question):
        weights = " · ".join(f"{factor} {weight_label(raw, i)}" for i, factor in enumerate(FACTORS))
        return f"{RESEARCH_DIFFERENCE}\n\n현재 평가 비중은 {weights}입니다."
    if PERFORMANCE.search(question) and not SCENARIO.search(question):
        if re.search(r"내\s*전략|개인화|내\s*가중치|맞춤형", question):
            return "개인화 기준의 백테스트는 아직 없습니다."
        _, STRATEGIES, RISK = load_research()
        if re.search(r"MDD|Sharpe|낙폭|변동성", question, re.I):
            return "VQM 균등 / KOSPI\n\n" + "\n".join(
                f"- {label}  {a:.2f} / {b:.2f}" + ("%" if label != "Sharpe" else "")
                for label, (a, b) in RISK.items()
            )
        selected = [row for row in STRATEGIES if row[0] in question] or STRATEGIES
        result = "\n".join(f"- {name}  {ret:.2f}% / {ic:.4f}" for name, ret, ic in selected)
        return f"**비용 후 누적 수익률 / Rank IC**\n\n{result}\n\n저변동성→VM의 Rank IC는 저변동성 종목 안에서 계산합니다."

    if match := SCENARIO.search(question):
        label, requested = match.groups()
        index = LABELS.index(label) if label in LABELS else FACTORS.index(label.upper())
        if not float(requested).is_integer() or not 0 <= float(requested) <= 100:
            return "비중을 0~100 사이의 정수 %로 입력해 주세요."
        new = redistribute(raw, index, int(float(requested)))
        scenario = compare(rows, new)
        top = ", ".join(f"{row['name']} {overall_position(row)}" for row in scenario[:3])
        weights = " · ".join(f"{factor} {weight}%" for factor, weight in zip(FACTORS, new))
        delta = ""
        if firm:
            after = next(row for row in scenario if row["id"] == firm["id"])
            delta = f"\n\n{firm['name']} {firm['rank']}위 → {after['rank']}위"
        return f"**가중치 시뮬레이션**\n\n{weights}\n\n상위 3개  {top}{delta}"

    if not firm:
        return "해당 기업의 내부 평가 결과를 확인할 수 없습니다."
    explanation = (
        " 가중치를 바꾸면 요소별 기여도가 달라지고 전체 기업을 같은 기준으로 다시 정렬합니다."
        if re.search(r"가중치|비중|바뀌|달라", question) else ""
    )
    return (firm_breakdown(firm, raw) + "\n\n"
            "상위 비율은 전체 평가 집단에서의 위치입니다. 요소별 약점은 상대 평가이며 절대적 재무 위험을 뜻하지 않습니다."
            + explanation)



@lru_cache(maxsize=4)
def available_model(key, preferred):
    from google import genai
    from google.genai import types

    with genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000)) as client:
        names = {model.name.removeprefix("models/") for model in client.models.list()
                 if model.name and "generateContent" in (model.supported_actions or [])}
    if preferred:
        name = preferred.removeprefix("models/")
        if name in names:
            return name
    verified = "gemini-3.5-flash-lite"
    if verified in names:
        return verified
    stable = [name for name in names if re.fullmatch(r"gemini-\d+(?:\.\d+)?-flash", name)]
    if not stable:
        raise RuntimeError("No available Flash text model")
    return max(stable, key=lambda name: tuple(map(int, name.split("-")[1].split("."))))


def gemini_answer(question, key, preferred, company=None):
    from google import genai
    from google.genai import types

    current = bool(CURRENT.search(question))
    prompt = question if not company else f"공개 기업명: {company}. 외부 금융 정보만 설명하세요. 질문: {question}"
    config = types.GenerateContentConfig(
        system_instruction=(
            "질문에 자연스러운 한국어로 바로 답하세요. 한 문장에 같은 표현을 반복하거나 한국어 조사 자리에 영어 관사를 넣지 마세요. "
            "금융 약어와 고유명사는 그대로 쓰세요. 미래 주가나 수익률을 예측하지 마세요. "
            "현재 시장 사실은 검색 근거가 있을 때만 설명하세요. 내부 점수, 순위, 투자 성과는 계산하거나 추정하지 마세요. "
            "확인한 사실과 AI 해석을 구분하고 매수·매도 추천이나 지시를 하지 마세요."
        ),
        tools=[types.Tool(google_search=types.GoogleSearch())] if current else None,
    )
    model = available_model(key, preferred)
    with genai.Client(api_key=key, http_options=types.HttpOptions(timeout=20000)) as client:
        response = client.models.generate_content(model=model, contents=prompt, config=config)
    links = []
    for candidate in response.candidates or []:
        meta = candidate.grounding_metadata
        for chunk in getattr(meta, "grounding_chunks", None) or []:
            url = getattr(chunk.web, "uri", None)
            if url and url.startswith("https://") and url not in links:
                links.append(url)
    if current and not links:
        return "현재 시장 정보를 확인할 검색 출처가 반환되지 않았습니다."
    result = response.text or "답변을 생성하지 못했습니다."
    if links:
        result += "\n\n" + " · ".join(f"[검색 출처 {i}]({url})" for i, url in enumerate(links[:5], 1))
    return result


def news_sources(question, items, company):
    if not CURRENT.search(question):
        return ""
    if not company and not re.search(r"코스피|코스닥|증시|시장|시황", question):
        return ""
    sources = select_news(items, company["name"] if company else None, limit=3,
                          code=company.get("code") if company else None, company_only=bool(company))
    if not sources:
        return ""
    links = []
    for item in sources:
        title = item["title"].replace("[", "(").replace("]", ")")
        link = item["link"].replace(")", "%29")
        links.append(f"- [{title}]({link}) · {item['source']} · {item['date']}")
    return "\n\n**관련 RSS 기사**\n\n" + "\n".join(links)


def respond(question, rows, raw, selected, key="", model="", external_enabled=True, news=(),
            *, ranked=None, saved_ids=()):
    if GREETING.fullmatch(question.strip()):
        return "안녕하세요! 기업 평가나 금융 개념에 대해 궁금한 게 있나요?"
    if re.search(r"(?:매수|매도|사야|팔아야).{0,12}(?:추천|해도|할까|하나요|해야)|"
                 r"(?:미래|향후|내일|목표).{0,12}(?:주가|수익률)|(?:주가|수익률).{0,8}예측", question):
        return "현재 평가 결과와 고정 연구 전략의 과거 성과를 설명할 수 있어요. 투자 결정에는 별도의 판단이 필요합니다."
    ranked = compare(rows, raw) if ranked is None else ranked
    by_id = {row["id"]: row for row in ranked}
    saved_firms = [by_id[identity] for identity in saved_ids if identity in by_id]
    named = named_company(question, ranked)
    explicit_code = re.search(r"(?<!\d)\d{6}(?!\d)", question)
    firm = named
    if firm is None and not explicit_code:
        firm = by_id.get(selected)
    route = classify(question, named is not None)
    if route == "local":
        return local_answer(question, rows, raw, firm, saved_firms)
    internal = local_answer(question, rows, raw, firm, saved_firms) + "\n\n**외부 정보**\n\n" if route == "mixed" else ""
    if not key or not external_enabled:
        sources = news_sources(question, news, firm if internal else None)
        if sources:
            return internal + "확인 가능한 RSS 기사입니다." + sources
        return internal + "외부 질문은 Gemini 연결이 필요합니다. 내부 분석은 계속 이용할 수 있습니다."
    try:
        external_answer = gemini_answer(question, key, model, firm["name"] if internal and firm else None)
        return internal + MIXED_REPEAT.sub(r"\1", external_answer)
    except Exception as error:
        if getattr(error, "code", None) == 429:
            message = "Gemini 요청 한도에 도달했습니다."
        else:
            message = "Gemini에 연결하지 못했습니다."
        company = firm if internal and firm else None
        return internal + message + news_sources(question, news, company)
