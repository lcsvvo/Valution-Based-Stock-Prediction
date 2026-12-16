"""Fetch public RSS once, then prioritize and deduplicate for the selected company."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from html import unescape
import calendar
import re
from urllib.parse import urlsplit

import feedparser
import requests

FEEDS = [
    ("한국경제 증권", "https://www.hankyung.com/feed/finance"),
    ("매일경제 증권", "https://www.mk.co.kr/rss/50200011/"),
    ("연합뉴스 산업", "https://www.yna.co.kr/rss/industry.xml"),
]
KST = timezone(timedelta(hours=9))
RELEVANT = re.compile("실적|영업이익|순이익|매출|공시|배당|자사주|현금흐름|증시|코스피|코스닥|금리|주가|기업가치|"
                      "수익성|밸류업|증권|반도체|상장|증자|합병")
PRIORITY = re.compile("실적|영업이익|순이익|공시|배당|자사주|현금흐름|밸류업|기업가치|증자|합병")


def fetch_one(feed):
    source, url = feed
    try:
        response = requests.get(url, timeout=(3, 5), headers={"User-Agent": "MUHAN RSS reader"})
        response.raise_for_status()
        entries = feedparser.parse(response.content).entries
    except (requests.RequestException, ValueError):
        return []
    items = []
    for entry in entries:
        title = str(entry.get("title", "")).strip()
        link = str(entry.get("link", ""))
        target = urlsplit(link)
        if not title or target.scheme not in ("http", "https") or not target.netloc:
            continue
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        timestamp = calendar.timegm(published) if published else 0
        date = datetime.fromtimestamp(timestamp, KST).strftime("%m.%d %H:%M KST") if timestamp else "발행 시각 미제공"
        items.append(dict(source=source, title=title, link=link, timestamp=timestamp, date=date))
    return items


def fetch_news():
    with ThreadPoolExecutor(max_workers=len(FEEDS)) as pool:
        items = [item for feed in pool.map(fetch_one, FEEDS) for item in feed]
    return items, datetime.now(KST).strftime("%m.%d %H:%M KST")


COMPANY_SUFFIX = r"(?=$|[^\w]|(?:은|는|이|가|을|를|의|에|도|과|와|서|로)(?!\w))"


def company_pattern(company, code=None):
    name = re.sub(r"㈜|\(주\)|주식회사", "", company or "").strip()
    tokens = {token for token in (company, name) if token}
    alternatives = [r"(?<!\w)" + re.escape(token) + COMPANY_SUFFIX for token in sorted(tokens, key=len, reverse=True)]
    if code and re.fullmatch(r"\d{6}", code):
        alternatives.extend((
            r"(?<!\w)(?:KRX|종목(?:코드)?)\s*(?:[:：]\s*|\s+)" + code + r"(?!\d)",
            r"\(\s*" + code + r"\s*\)",
        ))
    return re.compile("|".join(alternatives), re.I) if alternatives else None


def select_news(items, company=None, limit=5, *, code=None, company_only=False):
    match = company_pattern(company, code)
    if company_only:
        eligible = [item for item in items if match and match.search(item["title"])]
    else:
        eligible = [item for item in items if RELEVANT.search(item["title"])]
    eligible.sort(key=lambda item: (bool(match and match.search(item["title"])),
                                   bool(PRIORITY.search(item["title"])), item["timestamp"]), reverse=True)
    results, seen = [], []
    for item in eligible:
        title = re.sub(r"[^\w]+", "", item["title"].casefold())
        url = urlsplit(item["link"])
        canonical = (url.netloc, url.path or "/", url.query if len(url.path) <= 1 else "")
        if any(canonical == link or SequenceMatcher(None, title, previous).ratio() >= 0.87 for previous, link in seen):
            continue
        results.append(item)
        seen.append((title, canonical))
        if len(results) == limit:
            break
    return results


NAVER_NEWS_URL = "https://naverapihub.apigw.ntruss.com/search/v1/news"


def fetch_naver_news(company, code, client_id, client_secret, *, search_name=None):
    search_name = search_name or company
    response = requests.get(
        NAVER_NEWS_URL,
        params={"query": search_name, "display": 40, "sort": "sim"},
        headers={"X-NCP-APIGW-API-KEY-ID": client_id, "X-NCP-APIGW-API-KEY": client_secret},
        timeout=(3, 5),
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise requests.RequestException("NAVER news request failed")
    now = datetime.now(KST)
    earliest = now - timedelta(days=30)
    match = company_pattern(company, code)
    match_alias = company_pattern(search_name)
    results, seen = [], set()
    for entry in response.json()["items"]:
        title = unescape(re.sub(r"</?b>", "", entry["title"], flags=re.I)).strip()
        snippet = unescape(re.sub(r"</?b>", "", entry.get("description", ""), flags=re.I))
        link = entry.get("originallink") or entry["link"]
        target = urlsplit(link)
        published = parsedate_to_datetime(entry["pubDate"]).astimezone(KST)
        if target.scheme not in ("http", "https") or not target.hostname or not title:
            continue
        if not earliest <= published <= now or not any(
            pattern and (pattern.search(title) or pattern.search(snippet)) for pattern in (match, match_alias)
        ):
            continue
        key = (target.hostname, target.path, target.query)
        if key in seen:
            continue
        seen.add(key)
        results.append(dict(title=title, link=link, source="네이버 뉴스 검색",
                            date=published.strftime("%m.%d %H:%M KST")))
        if len(results) == 4:
            break
    return results, now.strftime("%m.%d %H:%M KST")
