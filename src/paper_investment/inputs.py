"""Map local CSV sources onto the engine's point-in-time input contract."""

import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from sys import intern


def number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError(f"유한한 수가 필요합니다 ({value})")
    return result


def optional_number(value):
    return number(value) if value else None


def flag(value):
    if value in {"1", "true", "True"}:
        return True
    if value in {"0", "false", "False"}:
        return False
    raise ValueError(f"불리언 값은 1/0 또는 true/false여야 합니다 ({value})")


def identifier(value):
    if not value:
        raise ValueError("식별자가 비어 있습니다")
    return intern(value)


@dataclass(frozen=True, slots=True)
class Quote:
    close: Decimal | None
    volume: Decimal
    value: Decimal | None
    eligible: bool
    buy_blocked: bool
    sell_blocked: bool
    market: str
    industry: str


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    security: str
    effective: date
    known: date
    ratio: Decimal | None
    amount: Decimal | None
    replacement: str


@dataclass(frozen=True, slots=True)
class Rules:
    cash: Decimal
    start: date
    end: date | None
    interval: int
    fraction: Decimal
    minimum: int
    commission: Decimal
    slippage: Decimal
    taxes: tuple
    annual_sessions: int
    concentration: Decimal
    min_peers: int
    max_c_peers: int

    @classmethod
    def read(cls, raw):
        result = cls(
            number(raw["initial_cash"]), date.fromisoformat(raw["start_date"]),
            date.fromisoformat(raw["end_date"]) if raw["end_date"] else None,
            raw["decision_interval"], number(raw["selection_fraction"]),
            raw["min_candidates"], number(raw["commission"]), number(raw["slippage"]),
            tuple(sorted((date.fromisoformat(key), number(value))
                         for key, value in raw["sell_tax"].items())),
            raw["annual_sessions"], number(raw["concentration_share"]),
            raw["min_peers"], raw["max_c_peers"],
        )
        if any(type(x) is not int or x < 1 for x in (
            result.interval, result.minimum, result.annual_sessions, result.min_peers,
            result.max_c_peers,
        )):
            raise ValueError("거래일 간격·최소 수량·연환산 거래일은 양의 정수여야 합니다")
        if (result.cash <= 0 or not 0 < result.fraction <= 1
                or int(result.minimum * result.fraction) < 1
                or not 0 < result.concentration <= 1
                or not result.taxes or result.taxes[0][0] > result.start
                or result.commission < 0 or result.slippage < 0
                or any(tax < 0 or tax + result.commission + result.slippage >= 1
                       for _, tax in result.taxes)
                or result.max_c_peers < result.min_peers
                or (result.end and result.end < result.start)):
            raise ValueError("투자 설정값 범위를 확인하세요")
        return result

    def tax(self, day):
        return next(tax for since, tax in reversed(self.taxes) if since <= day)


FIELDS = {
    "calendar": ("date", "month_end"),
    "market": ("date", "security_id", "close", "volume", "turnover_value",
               "eligible", "buy_blocked", "sell_blocked", "market", "industry"),
    "scores": ("month_end", "available_on", "security_id", "corp_code", "a", "b", "c"),
    "pbr": ("month_end", "available_on", "security_id", "corp_code", "pbr"),
    "peers": ("month_end", "available_on", "security_id", "peer_id", "group", "rank"),
    "events": ("effective_on", "available_on", "security_id", "kind", "ratio",
               "cash_per_share", "replacement_id"),
    "indices": ("date", "kospi", "kosdaq"),
}


class LocalInputs:
    def __init__(self, base, sources):
        self.base = base
        self.sources = sources

    def path(self, name):
        return (self.base / self.sources[name]["path"]).resolve()

    def rows(self, name):
        source = self.sources[name]
        mapping = source["columns"]
        fields = FIELDS[name]
        if set(mapping) != set(fields) or len(set(mapping.values())) != len(fields):
            raise ValueError(f"{name} 컬럼 매핑을 확인하세요 ({', '.join(fields)})")
        path = self.path(name)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            if handle.read(120).startswith("version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"실제 파일이 필요한 Git LFS 포인터입니다 ({path})")
            handle.seek(0)
            reader = csv.DictReader(handle)
            if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
                    or not set(mapping.values()).issubset(reader.fieldnames)):
                raise ValueError(f"{name} CSV 헤더와 컬럼 매핑을 확인하세요")
            if name in {"scores", "pbr", "peers"} and set(reader.fieldnames) != set(mapping.values()):
                raise ValueError(f"{name}에는 모의투자 입력 열만 제공하세요")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"CSV 열 수 오류 ({path}, {reader.line_num}행)")
                yield {field: row[mapping[field]].strip() for field in fields}

    def market(self):
        result = {}
        for row in self.rows("market"):
            day = date.fromisoformat(row["date"])
            security = identifier(row["security_id"])
            quotes = result.setdefault(day, {})
            if security in quotes:
                raise ValueError(f"가격 키 중복 ({day}, {security})")
            quote = Quote(optional_number(row["close"]), number(row["volume"]),
                          optional_number(row["turnover_value"]), flag(row["eligible"]),
                          flag(row["buy_blocked"]), flag(row["sell_blocked"]),
                          intern(row["market"]), intern(row["industry"]))
            if quote.volume < 0 or (quote.value is not None and quote.value < 0):
                raise ValueError(f"음수 거래량 또는 거래대금 ({day}, {security})")
            if quote.eligible and (not quote.market or not quote.industry):
                raise ValueError(f"적격 종목의 시장·업종 분류 누락 ({day}, {security})")
            quotes[security] = quote
        return result

    def calendar(self):
        dates = {}
        reported_ends = set()
        for row in self.rows("calendar"):
            day = date.fromisoformat(row["date"])
            if day in dates:
                raise ValueError(f"거래일 중복 ({day})")
            dates[day] = flag(row["month_end"])
            if dates[day]:
                reported_ends.add(day)
        last_by_month = {(day.year, day.month): day for day in sorted(dates)}
        if (not reported_ends.issubset(last_by_month.values())
                or set(sorted(last_by_month.values())[:-1]) - reported_ends):
            raise ValueError("거래일 달력의 월말 플래그를 확인하세요")
        return sorted(dates), reported_ends

    def events(self):
        keys = set()
        settlements = {}
        delistings = {}
        for row in self.rows("events"):
            event = Event(row["kind"], identifier(row["security_id"]),
                          date.fromisoformat(row["effective_on"]),
                          date.fromisoformat(row["available_on"]),
                          optional_number(row["ratio"]), optional_number(row["cash_per_share"]),
                          row["replacement_id"])
            key = (event.kind, event.security, event.effective)
            if key in keys:
                raise ValueError(f"기업행위 키 중복 ({key})")

            keys.add(key)
            if event.kind in {"cash", "exchange"}:
                if event.security in settlements or (event.amount is not None and event.amount < 0):
                    raise ValueError(f"정산 중복 또는 단가 오류 ({key})")
                settlements[event.security] = max(event.effective, event.known)
            if event.kind == "delist":
                delistings[event.security] = max(event.effective, event.known)
            if event.kind in {"split", "exchange"}:
                if event.ratio is None or event.ratio <= 0:
                    raise ValueError(f"기업행위 비율 오류 ({key})")
                if event.kind == "exchange" and (
                    not event.replacement or event.replacement == event.security
                ):
                    raise ValueError(f"교부 종목 ID 오류 ({key})")
            elif event.kind == "cash":
                if event.amount is None or event.amount < 0:
                    raise ValueError(f"정산 단가 오류 ({key})")
            elif event.kind not in {"freeze", "resume", "liquidation", "delist"}:
                raise ValueError(f"지원하지 않는 기업행위 ({key})")
            yield event
        for security, settlement in settlements.items():
            if security not in delistings or settlement < delistings[security]:
                raise ValueError(f"정산에는 같은 증권의 선행 상장폐지 기록이 필요합니다 ({security})")

    def indices(self):
        result = {}
        for row in self.rows("indices"):
            day = date.fromisoformat(row["date"])
            values = (number(row["kospi"]), number(row["kosdaq"]))
            if day in result or min(values) <= 0:
                raise ValueError(f"시장지수 중복 또는 가격 오류 ({day})")
            result[day] = values
        return result
