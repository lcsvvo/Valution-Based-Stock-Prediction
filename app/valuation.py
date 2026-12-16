"""Personalized ranking and exact percentage apportionment."""
import math

FACTORS = ("V", "Q", "C", "M")
LABELS = ("가치", "기업의 질", "현금흐름", "시장 반응")
COLORS = ("#8799EC", "#B3C2FD", "#DCC8EB", "#FCD4D9")
BALANCED = (25, 25, 25, 25)
# Number of equally weighted variables in V, Q, C and M for model C (VQM_VE).
RESEARCH_WEIGHTS = (2, 2, 0, 3)
# Nearest whole-percent slider positions that preserve a total of 100.
RESEARCH_SLIDER_WEIGHTS = (29, 28, 0, 43)
FACTOR_DESCRIPTIONS = (
    "주가순자산비율과 업종 중앙값 대비 할인율로 가격을 비교합니다.",
    "분기 매출 증가율과 영업이익률로 성장성과 수익성을 살펴봅니다.",
    "영업현금흐름과 잉여현금흐름의 수익률로 현금 창출력을 비교합니다.",
    "거래회전율, 최근 60거래일 수익률과 변동성으로 시장 반응을 살펴봅니다.",
)
BASELINE_HINT = "기본 순위는 V·Q·C·M에 각각 25%를 적용합니다. 순위 변화는 가중치에 따른 상대평가 변화이며 주가 변동과는 별개입니다."
POSITION_HINT = "상위 비율은 순위 ÷ 평가 대상 수 × 100입니다. 주가 상승 확률, 기대수익률, 투자 성공 확률을 뜻하지 않습니다."
CONTRIBUTION_HINT = "기존 요소 점수 × 실제 적용 가중치입니다. 상위 비율이나 순위에 대한 기여율이 아닙니다."
RESEARCH_DIFFERENCE = (
    "개인화 평가는 V·Q·C·M 요소 점수에 사용자 가중치를 적용합니다. "
    "연구 모형은 V·Q에 각각 2/7, C에 0, M에 3/7을 적용합니다. "
    "각 정보군의 변수 순위를 균등 평균하므로 V·Q·M의 변수 7개가 각각 1/7씩 반영됩니다. "
    "기업 순위는 대시보드의 현재 평가 집단을 기준으로 표시합니다."
)


def redistribute(raw, index, value):
    if not 0 <= value <= 100:
        raise ValueError("비중은 0~100% 범위여야 합니다.")
    remaining = [i for i in range(len(FACTORS)) if i != index]
    units = [raw[i] for i in remaining]
    if not sum(units):
        units = [1] * len(remaining)
    divisor = sum(units)
    portions = [divmod(unit * (100 - value), divisor) for unit in units]
    spare = 100 - value - sum(whole for whole, _ in portions)
    by_remainder = sorted(range(len(units)), key=lambda i: -portions[i][1])
    result = [0] * len(FACTORS)
    result[index] = value
    for position, (whole, _) in enumerate(portions):
        result[remaining[position]] = whole + (position in by_remainder[:spare])
    return tuple(result)


def normalize(raw):
    if len(raw) != len(FACTORS) or any(not math.isfinite(x) or x < 0 for x in raw) or not sum(raw):
        raise ValueError("유효한 가중치 4개가 필요합니다.")
    return tuple(x / sum(raw) for x in raw)


def rank_companies(rows, raw):
    weights = normalize(raw)
    ranked = []
    for row in rows:
        contributions = tuple(
            0.0 if weight == 0 else row[factor] * weight if evaluated(row.get(factor)) else None
            for factor, weight in zip(FACTORS, weights)
        )
        score = None if None in contributions else sum(contributions)
        ranked.append({**row, "contributions": contributions, "score": score, "rank": None})
    ranked.sort(key=lambda row: (row["score"] is None, -(row["score"] or 0), row["id"]))
    for i, row in enumerate(ranked, start=1):
        if row["score"] is not None:
            row["rank"] = i
    return ranked


def evaluated(value):
    return value is not None and math.isfinite(value)


def factor_positions(rows):
    positions = {row["id"]: {} for row in rows}
    for factor in FACTORS:
        eligible = sorted(
            (row for row in rows if evaluated(row.get(factor))),
            key=lambda row: -row[factor],
        )
        previous = None
        for index, row in enumerate(eligible, 1):
            if row[factor] != previous:
                rank = index
            previous = row[factor]
            positions[row["id"]][factor] = (rank, len(eligible))
    return positions


def compare(rows, raw, positions=None):
    base = {row["id"]: row["rank"] for row in rank_companies(rows, BALANCED)}
    positions = factor_positions(rows) if positions is None else positions
    results = rank_companies(rows, raw)
    for row in results:
        baseline = base[row["id"]]
        rank = row["rank"]
        row.update(base_rank=baseline, population=len(rows),
                   change=baseline - rank if baseline is not None and rank is not None else None,
                   factor_positions=positions[row["id"]])
    return results


def position_percent(rank, population):
    return rank / population * 100


def position_label(rank, population):
    if rank is None:
        return "미평가"
    return f"상위 {max(0.01, position_percent(rank, population)):.2f}%"


def overall_position(row):
    return position_label(row["rank"], row["population"])


def factor_position(row, factor):
    position = row["factor_positions"].get(factor)
    return position_label(*position) if position else "미평가"


def strengths(row):
    positions = row["factor_positions"]
    if not positions:
        return (), ()
    relative = {factor: position_percent(*positions[factor]) for factor in positions}
    best, worst = min(relative.values()), max(relative.values())
    if best == worst:
        return (), ()
    return (tuple(label for factor, label in zip(FACTORS, LABELS) if relative.get(factor) == best),
            tuple(label for factor, label in zip(FACTORS, LABELS) if relative.get(factor) == worst))


def rank_movement(row):
    change = row["change"]
    if change is None:
        return "비교 불가"
    delta = f"▲{change}" if change > 0 else f"▼{-change}" if change < 0 else "변동 없음"
    return f"{row['base_rank']}위 → {row['rank']}위 ({delta})"


def weight_label(raw, index):
    weight = normalize(raw)[index]
    if tuple(raw) == RESEARCH_WEIGHTS and weight:
        return f"{weight:.2%}"
    return f"{weight:.0%}"


def profile_name(raw):
    return "균형형" if tuple(raw) == BALANCED else "직접 설정"


def display_contributions(row):
    if row["score"] is None:
        return tuple(round(value, 2) if value is not None else None for value in row["contributions"])
    scaled = [value * 100 for value in row["contributions"]]
    cents = [math.floor(value) for value in scaled]
    order = sorted(range(len(cents)), key=lambda i: -(scaled[i] - cents[i]))
    remainder = round(row["score"] * 100) - sum(cents)
    for i in order[:remainder]:
        cents[i] += 1
    return tuple(value / 100 for value in cents)
