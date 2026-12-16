"""Delayed market quotes and daily history for the dashboard."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import isfinite
import logging
from urllib.parse import quote

import requests

KST = timezone(timedelta(hours=9), "KST")
LOGGER = logging.getLogger(__name__)
YAHOO = "Yahoo Finance"
NAVER = "네이버 증권"
SOURCE_HOMES = {YAHOO: "https://finance.yahoo.com/", NAVER: "https://m.stock.naver.com/"}
INSTRUMENTS = (
    ("KOSPI", "^KS11", KST),
    ("KOSDAQ", "^KQ11", KST),
    ("원·달러 환율", "KRW=X", timezone.utc),
)


@dataclass(frozen=True)
class MarketQuote:
    name: str
    symbol: str
    value: float | None = None
    change: float | None = None
    as_of: date | datetime | None = None
    history: tuple[float, ...] = ()
    session_dates: tuple[date, ...] = ()
    provider: str = YAHOO

    @property
    def source(self):
        if self.provider == NAVER:
            if self.symbol == "KRW=X":
                return "https://m.stock.naver.com/marketindex/exchange/FX_USDKRW"
            return f"https://m.stock.naver.com/domestic/index/{self.name}/total"
        return f"https://finance.yahoo.com/quote/{quote(self.symbol, safe='')}/"


def parse_quote(name, symbol, exchange_zone, result, now):
    metadata = result["meta"]
    value = float(metadata["regularMarketPrice"])
    as_of = datetime.fromtimestamp(metadata["regularMarketTime"], timezone.utc)
    if metadata["symbol"] != symbol or not isfinite(value) or value <= 0 or as_of > now:
        raise ValueError("Unverified market quote")

    dates = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]
    as_of_session = as_of.astimezone(exchange_zone).date()
    previous = {}
    for stamp, close in zip(dates, closes, strict=True):
        session = datetime.fromtimestamp(stamp, exchange_zone).date()
        if session < as_of_session and close is not None and isfinite(close) and close > 0:
            previous[session] = close
    sessions = sorted(previous)[-9:]
    history = tuple(previous[session] for session in sessions)
    change = (value / history[-1] - 1) * 100 if history else None
    return MarketQuote(name, symbol, value, change, as_of.astimezone(KST),
                       (*history, value), (*sessions, as_of_session))


def fetch_yahoo(name, symbol, exchange_zone):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
    response = requests.get(url, params={"range": "1mo", "interval": "1d"},
                            headers={"User-Agent": "VALUE QUEST dashboard"}, timeout=(3, 5))
    response.raise_for_status()
    result, = response.json()["chart"]["result"]
    return parse_quote(name, symbol, exchange_zone, result, datetime.now(timezone.utc))


def fetch_naver(name, symbol):
    root = "https://m.stock.naver.com"
    params = {"page": 1, "pageSize": 12}
    is_exchange = symbol == "KRW=X"
    if is_exchange:
        url = f"{root}/front-api/marketIndex/prices"
        params.update(category="exchange", reutersCode="FX_USDKRW")
    else:
        url = f"{root}/api/index/{name}/price"
    response = requests.get(url, params=params, timeout=(3, 5))
    response.raise_for_status()
    payload = response.json()
    rows = payload["result"] if is_exchange else payload
    today = datetime.now(KST).date()
    daily = {}
    for row in rows:
        session = date.fromisoformat(row["localTradedAt"])
        value = float(row["closePrice"].replace(",", ""))
        if isfinite(value) and value > 0 and session <= today:
            daily[session] = value
    sessions = tuple(sorted(daily)[-10:])
    if not sessions:
        raise ValueError("No dated Naver market quotes")
    values = tuple(daily[session] for session in sessions)
    change = (values[-1] / values[-2] - 1) * 100 if len(values) > 1 else None
    return MarketQuote(name, symbol, values[-1], change, sessions[-1], values, sessions, NAVER)


def fetch_quote(instrument):
    name, symbol, exchange_zone = instrument
    providers = ((YAHOO, fetch_yahoo, (name, symbol, exchange_zone)),
                 (NAVER, fetch_naver, (name, symbol)))
    for provider, fetch, args in providers:
        try:
            return fetch(*args)
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, OverflowError, OSError) as error:
            response = getattr(error, "response", None)
            detail = response.status_code if response is not None else type(error).__name__
            LOGGER.warning("Market quote unavailable: %s %s (%s)", provider, symbol, detail)
    return MarketQuote(name, symbol)


def fetch_market_snapshot():
    with ThreadPoolExecutor(max_workers=len(INSTRUMENTS)) as pool:
        quotes = tuple(pool.map(fetch_quote, INSTRUMENTS))
    return quotes, datetime.now(KST)
