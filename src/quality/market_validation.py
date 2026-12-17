"""Checks for the two index series and historical KRX quote partitions."""

from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.preprocessing.build_research_inputs import DAILY, LIMIT_CHANGE, validate_keys
from src.quality.market_calendar import BOK, HOLIDAYS, INDEX_REFERENCE, STAGE

RUN = Path("data/processed/05_data_collection/run_20261204_190320_742594")
MASTER = RUN.parent / "run_20261206_012336/historical_securities"
PATCH = Path("outputs/05_data_collection/tables/krx_quotes_patch_20261206_023358/krx_3day_checks.csv")
KEY = ["market", "stock_code", "date"]
FIELDS = {
    "open": "TDD_OPNPRC",
    "high": "TDD_HGPRC",
    "low": "TDD_LWPRC",
    "close": "TDD_CLSPRC",
    "volume": "ACC_TRDVOL",
    "turnover_krw": "ACC_TRDVAL",
    "market_cap_krw": "MKTCAP",
    "listed_shares": "LIST_SHRS",
}
START, END = "2008-01-01", "2026-12-03"
QUOTE_START = "2013-01-01"
# Five weekday closures missing in the annual 2008 response. Sources in the stage README.
OTHER_CLOSURES = pd.to_datetime(["2008-02-06", "2008-02-07", "2008-02-08", "2008-05-01", "2008-06-06"])


class Results:
    def __init__(self):
        self.rows = []
        self.cases = []

    def add(self, part, check, scope, count, total, evidence, *, status=None):
        count, total = int(count), int(total)
        if status is None:
            status = "미검증" if total == 0 else ("검토" if count else "통과")
        self.rows.append((part, check, scope, count, total, status, evidence))

    def case(self, check, scope, date, code, evidence):
        self.cases.append((check, scope, str(pd.Timestamp(date).date()), code, evidence))


def original_index(chart, source, cache):
    path = cache / f"bok_{chart}.xlsx"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(BOK + str(chart), timeout=60) as response:
            raw = response.read()
    sheet = pd.read_excel(BytesIO(raw), header=None)
    if (
        sheet.iloc[2, 1] != source
        or sheet.iloc[3, 1:].tolist() != ["코스피(좌축)", "코스닥(우축)"]
        or not sheet.iloc[5, 1:].eq("일").all()
    ):
        raise ValueError(f"Unexpected BOK chart {chart}")
    values = sheet.iloc[7:].set_axis(["date", "KOSPI", "KOSDAQ"], axis=1)
    values["date"] = pd.to_datetime(values.date)
    validate_keys(values, ["date"])
    return values.set_index("date").apply(pd.to_numeric), sha256(raw).hexdigest()


def check_indices(result, cache):
    index = pd.read_parquet(RUN / "prior/market_indices.parquet")
    validate_keys(index, ["market", "date"])
    if set(index.market) != {"KOSPI", "KOSDAQ"}:
        raise ValueError("Unexpected index markets")
    calendar = pd.read_parquet(RUN / "prior/calendar.parquet")
    prior = pd.DatetimeIndex(calendar.loc[calendar.is_session.eq(True), "date"])
    holidays = pd.read_csv(HOLIDAYS, parse_dates=["date"])
    if set(holidays.date.dt.year) != set(range(2008, 2027)):
        raise ValueError("Incomplete annual holiday responses")
    raw_sessions = pd.bdate_range(START, END).difference(holidays.date)
    sessions = raw_sessions.difference(OTHER_CLOSURES)
    krx, krx_hash = original_index(858, "한국거래소", cache)
    ecos, ecos_hash = original_index(531, "ECOS", cache)
    official = pd.read_csv(INDEX_REFERENCE, parse_dates=["date"])
    validate_keys(official, ["market", "date"])
    for market, frame in index.groupby("market"):
        frame = frame.sort_values("date").set_index("date")
        obs = frame.index
        result.add(
            "A", "index_schema_keys", market, 0, len(obs), "시장·날짜 유일, 날짜·숫자형 및 필수 열 검사"
        )
        if not (
            isinstance(obs, pd.DatetimeIndex)
            and all(pd.api.types.is_numeric_dtype(frame[c]) for c in ["close", "ecos_close"])
        ):
            raise ValueError("Index types")
        result.add(
            "A",
            "index_missing_invalid",
            market,
            (~np.isfinite(frame.close) | frame.close.le(0)).sum(),
            len(obs),
            "KRX 지수 결측·비유한·비양수",
        )
        for check, expected in [
            ("prior_calendar", prior),
            ("krx_annual_only", raw_sessions),
            ("official_sessions", sessions),
        ]:
            diff = expected.symmetric_difference(obs)
            resolved = check == "krx_annual_only" and len(diff) > 0 and diff.isin(OTHER_CLOSURES).all()
            result.add(
                "B",
                check,
                market,
                len(diff),
                len(expected),
                "기대 거래일과 관측일 양방향 차이",
                status="휴장 근거 확인" if resolved else None,
            )
            for day in diff:
                result.case(
                    check, market, day, "", "기대일의 지수 없음" if day in expected else "기대일 밖 지수"
                )
        for label, col, ref, digest in [
            ("KRX_858", "close", krx, krx_hash),
            ("ECOS_531", "ecos_close", ecos, ecos_hash),
        ]:
            source = ref[market].reindex(obs)
            bad = source.isna() | frame[col].ne(source)
            result.add("B", "original_" + label, market, bad.sum(), len(obs), "원본 XLSX sha256=" + digest)
            for day in obs[bad]:
                result.case("original_" + label, market, day, "", f"{frame.at[day, col]} / {source.at[day]}")
        unequal = frame.close.round(2).ne(frame.ecos_close.round(2))
        result.add("B", "KRX_vs_ECOS", market, unequal.sum(), len(obs), "원출처 간 0.01포인트 표시값 비교")
        direct = official.loc[official.market.eq(market)].set_index("date").krx_api_close
        disputed = frame.loc[unequal, "close"]
        aligned = disputed.reindex(disputed.index.union(direct.index))
        result.add(
            "B",
            "direct_KRX_disputes",
            market,
            aligned.ne(direct.reindex(aligned.index)).sum(),
            len(aligned),
            "불일치 키와 공식 거래소 일별 지수 CLSPRC_IDX 대조",
        )
        for day, row in frame.loc[unequal].iterrows():
            result.case(
                "KRX_vs_ECOS",
                market,
                day,
                "",
                f"KRX {row.close}, ECOS {row.ecos_close}, 거래소 직접 {direct.get(day)} pt",
            )
        returns = frame.close.reindex(sessions).pct_change(fill_method=None).iloc[1:]
        result.add(
            "B",
            "invalid_market_return",
            market,
            (~np.isfinite(returns)).sum(),
            len(returns),
            "공식 거래일 오름차순, 첫날 제외, 종가지수 비율−1, 무보간",
        )
        extreme = returns.abs() > np.where(returns.index < LIMIT_CHANGE, 0.15, 0.30)
        result.add(
            "B",
            "large_index_move",
            market,
            extreme.sum(),
            len(returns),
            "지수 오류 선별용으로 당시 개별주 일반 제한폭을 넘는 일변동 점검",
        )
        for day in returns.index[extreme]:
            result.case("large_index_move", market, day, "", f"지수 일변동 {returns.at[day]:.6%}")
    return pd.DataFrame({"date": sessions, "prev_date": sessions.to_series().shift().to_numpy()})


def check_patch(result):
    reference = pd.read_csv(PATCH, parse_dates=["date"])
    for row in reference.itertuples():
        market, date = row.market, row.date
        month = f"{market.lower()}_{date:%Y_%m}.parquet"
        service = "stk_bydd_trd" if market == "KOSPI" else "ksq_bydd_trd"
        raw = (Path("data/raw/05_data_collection/krx_api") / service / f"{date:%Y%m%d}.json").read_bytes()
        if sha256(raw).hexdigest() != row.raw_sha256:
            raise ValueError(f"PR #20 raw digest changed: {month}")
        original = pd.DataFrame(json.loads(raw)["OutBlock_1"]).rename(
            columns={v: k for k, v in FIELDS.items()}
        )
        original = original.assign(
            stock_code=original.ISU_CD,
            market=original.MKT_NM,
            date=pd.to_datetime(original.BAS_DD, format="%Y%m%d"),
        )
        for col in FIELDS:
            original[col] = pd.to_numeric(original[col])
        for folder in ["krx_quotes", "daily_external"]:
            monthly = pd.read_parquet(RUN / folder / month)
            daily = monthly.loc[monthly.date.eq(date)].rename(columns=lambda c: c.removesuffix("__krx"))
            cols = list(FIELDS)
            a, b = (f.set_index(KEY)[cols].sort_index() for f in (original, daily))
            validate_keys(daily, KEY)
            keys = a.index.union(b.index)
            mismatch = a.reindex(keys).ne(b.reindex(keys)).any(axis=1)
            scope = f"{market} {date:%Y-%m-%d} {folder}"
            result.add("C", "patch_values", scope, mismatch.sum(), len(keys), "원문 해시·키·8개 값 대조")
            result.add(
                "C",
                "patch_count_delta",
                scope,
                abs(len(daily) - row.new_quote_rows),
                row.new_quote_rows,
                "PR #20 보고 행 수와 최신 일별 행 수 차이",
            )
            if folder == "krx_quotes":
                unusual = daily.loc[daily.flag_unusual_value]
                result.add(
                    "C",
                    "patch_unusual",
                    scope,
                    len(unusual),
                    len(daily),
                    "기존 flag_unusual_value 재집계",
                    status="관찰",
                )
    return reference


def check_partitions(result):
    months = pd.period_range(QUOTE_START, END, freq="M")
    expected = {f"{market}_{m.year}_{m.month:02d}.parquet" for market in ["kospi", "kosdaq"] for m in months}
    for folder, columns in [
        (RUN / "krx_quotes", list(FIELDS)),
        (RUN / "daily_external", [c + "__krx" for c in FIELDS]),
    ]:
        paths = sorted(folder.glob("*.parquet"))
        diff = expected.symmetric_difference(p.name for p in paths)
        result.add(
            "A",
            "monthly_files",
            folder.name,
            len(diff),
            len(expected),
            "예정 월·시장 파일 집합과 양방향 대조",
        )
        for path in paths:
            schema = pq.read_schema(path)
            for col in KEY + columns:
                typ = str(schema.field(col).type)
                valid = (
                    typ.startswith("timestamp")
                    if col == "date"
                    else "string" in typ
                    if col in KEY
                    else typ in {"int64", "double", "int32"}
                )
                if not valid:
                    raise ValueError(f"{path.name} {col}: {typ}")
        result.add(
            "A", "partition_schema", folder.name, 0, len(paths), "파일별 시장·코드 문자열, 날짜, 8개 수치 열"
        )


def quote_tables(db, sessions):
    db.register("sessions", sessions)
    for name, path in [
        ("quotes", RUN / "krx_quotes/*.parquet"),
        ("master", MASTER / "*.parquet"),
        ("daily", Path("data/raw/daily.parquet")),
        ("halts", Path("data/processed/halt/trading_restrictions.parquet")),
        ("delists", RUN / "prior/delistings.parquet"),
    ]:
        db.read_parquet(str(path)).create_view(name)
    db.execute("""create temp table q as select market, stock_code, date::date as date, open, high, low, close, volume,
                  turnover_krw, market_cap_krw, listed_shares, flag_unusual_value, price_basis,
                  flag_invalid_numeric, flag_join_excluded from quotes""")
    names = {v: k for k, v in DAILY.items()}
    db.execute(f"""create temp table provider as select 시장 as market, 종목코드 as stock_code, 거래일 as date,
                 "{names["open"]}" as open, "{names["close"]}" as close, "{names["base"]}" as base,
                 "{names["volume"]}" as volume from daily""")
    db.execute("""create temp table h as select distinct stock_code,core_start::date as core_start,
                  core_end::date as core_end from halts
                  where stock_code is not null and core_start is not null""")
    db.execute("""create temp table listing as select market,stock_code,
                  min(try_strptime(listing_date,'%Y%m%d')) as first_listing,
                  max(date) as last_seen, count(distinct isin) as identities from master group by all""")


def grouped_checks(db, result, source, rules):
    """Count each denominator separately so NULL operands cannot pass an arithmetic test."""
    terms = []
    for _, _, population, issue, _ in rules:
        terms.extend(
            [f"count(*) filter(where {population})", f"count(*) filter(where ({population}) and ({issue}))"]
        )
    sql = f"select market,{','.join(terms)} from {source} group by market order by market"
    for market, *values in db.execute(sql).fetchall():
        for (part, name, _, _, evidence), (n, bad) in zip(rules, zip(values[::2], values[1::2])):
            result.add(part, name, market, bad, n, evidence)


def check_quotes(db, result, patch):
    rules = [
        (
            "A",
            "invalid_key",
            "true",
            "date is null or market not in ('KOSPI','KOSDAQ') or not coalesce(regexp_full_match(stock_code,'[0-9A-Z]{6}'),false)",
            "시장·날짜·6자리 영숫자 코드",
        ),
        (
            "A",
            "source_flag",
            "true",
            "flag_invalid_numeric or flag_join_excluded",
            "기존 수집 단계 숫자·결합 제외 플래그",
        ),
        (
            "C",
            "price_definition",
            "true",
            "price_basis is distinct from 'krx_unadjusted'",
            "KRX 일별 시세 정의",
        ),
    ]
    for col in FIELDS:
        part = "A" if col in ["open", "high", "low", "close", "volume"] else "D"
        rules.append((part, "missing_" + col, "true", f"{col} is null", "일별 KRX 시세 필수값"))
        rules.append((part, "negative_" + col, f"{col} is not null", f"{col}<0", "음수 개수"))
        rules.append((part, "zero_" + col, f"{col} is not null", f"{col}=0", "0값 개수, 무체결 별도 분류"))
    cap_bad = "close::hugeint*listed_shares <> market_cap_krw"
    outside = "turnover_krw < low::hugeint*volume or turnover_krw > high::hugeint*volume"
    rules.extend(
        [
            (
                "D",
                "cap_identity",
                "close>0 and listed_shares>0 and market_cap_krw is not null",
                cap_bad,
                "종가(원) × 상장주식 수(주), 원 단위 정확 일치",
            ),
            (
                "D",
                "turnover_range",
                "volume>0 and high>=low and low>0 and turnover_krw is not null",
                outside,
                "거래대금/거래량이 일중 저가~고가 밖, 거래 세션 범위 확인 대상",
            ),
            (
                "D",
                "zero_pair",
                "volume is not null and turnover_krw is not null",
                "(volume=0) <> (turnover_krw=0)",
                "거래량 0과 거래대금 0의 상호 일치",
            ),
            (
                "C",
                "ohlc_order",
                "volume>0 and least(open,high,low,close)>0",
                "low>least(open,close) or high<greatest(open,close)",
                "양수 체결 OHLC의 순서",
            ),
            (
                "C",
                "trades_without_range",
                "volume>0",
                "low<=0 or high<=0 or open<=0",
                "체결량 양수인데 시·고·저가에 0 이하 존재",
            ),
        ]
    )
    grouped_checks(db, result, "q", rules)
    for market, n, unique in db.execute(
        "select market,count(*),count(distinct (stock_code,date)) from q group by market"
    ).fetchall():
        result.add("A", "duplicate_keys", market, n - unique, n, "종목·거래일 중복 초과 행")
    for market in ["KOSPI", "KOSDAQ"]:
        observed = pd.DatetimeIndex(
            db.execute("select distinct date from q where market=?", [market]).df().date
        )
        expected = pd.DatetimeIndex(
            db.execute("select date from sessions where date>=?", [QUOTE_START]).df().date
        )
        diff = expected.symmetric_difference(observed)
        result.add(
            "A",
            "quote_sessions",
            market,
            len(diff),
            len(expected),
            "시세·거래대금·상장주식 수 시장별 관측일 양방향 대조",
        )
        for day in diff:
            result.case("quote_sessions", market, day, "", "시장 파일 날짜 차이")
    for name, condition in [
        ("turnover_range", f"volume>0 and high>=low and low>0 and ({outside})"),
        ("cap_identity", f"close>0 and listed_shares>0 and ({cap_bad})"),
        ("trades_without_range", "volume>0 and least(low,high,open)<=0"),
    ]:
        rows = db.execute(f"""select market,date,stock_code,close,listed_shares,market_cap_krw,volume,low,high,turnover_krw
            from q where {condition}
            qualify row_number() over(partition by market order by date,stock_code)<=6 order by all""").fetchall()
        for market, date, code, close, shares, cap, volume, low, high, amount in rows:
            evidence = f"C={close}, 주={shares}, 시총={cap}, V={volume}, L/H={low}/{high}, 대금={amount}"
            if name == "turnover_range":
                service = "stk_bydd_trd" if market == "KOSPI" else "ksq_bydd_trd"
                file = Path("data/raw/05_data_collection/krx_api") / service / f"{date:%Y%m%d}.json"
                raw = json.loads(file.read_bytes())["OutBlock_1"]
                fields = ["TDD_LWPRC", "TDD_HGPRC", "ACC_TRDVOL", "ACC_TRDVAL"]
                matches = [tuple(int(r[c]) for c in fields) for r in raw if r["ISU_CD"] == code]
                evidence += ", KRX 원문 " + ("일치" if matches == [(low, high, volume, amount)] else "재검토")
            result.case(name, market, date, code, evidence)
    db.execute("""create temp view unusual as select q.*,
          case when volume=0 and turnover_krw=0 and open=0 and high=0 and low=0 and close>0 then
            case when exists (select 1 from h where h.stock_code=q.stock_code and q.date between h.core_start
                    and coalesce(h.core_end,date '9999-12-31')) then '무체결·정지 핵심구간 중첩' else '무체결·정지 미확인' end
          when volume>0 and least(open,high,low)=0 then '체결량 양수·장중가격 0'
          else '기타 원문 확인' end as reason from q where flag_unusual_value""")
    db.register("patch_days", patch[["market", "date"]])
    for (
        market,
        date,
        code,
        reason,
        volume,
        amount,
    ) in db.execute("""select market,date,stock_code,reason,volume,turnover_krw
            from unusual join patch_days using(market,date) order by all""").fetchall():
        result.case("patch_unusual", market, date, code, f"{reason}, 거래량 {volume}주, 거래대금 {amount}원")
    for (
        market,
        reason,
        n,
        total,
    ) in db.execute("""select market,reason,count(*),sum(count(*)) over(partition by market)
           from unusual group by market,reason order by all""").fetchall():
        result.add(
            "C",
            "unusual_class",
            f"{market} {reason}",
            n,
            total,
            "기존 이상 플래그의 관측 패턴별 건수",
            status="관찰",
        )
    for market, date, code, reason in db.execute("""select market,date,stock_code,reason from unusual
            qualify row_number() over(partition by market,reason order by date,stock_code)<=3 order by all""").fetchall():
        result.case("unusual_class", market, date, code, reason)
    db.read_parquet(str(RUN / "daily_external/*.parquet")).create_view("ext")
    values = " or ".join(f"q.{col} is distinct from e.{col}__krx" for col in FIELDS)
    for market, n, bad in db.execute(f"""select coalesce(q.market,e.market),count(*),
          count(*) filter(where e.market is null or q.market is null or {values})
          from q full join (select * from ext where krx_present) e using(market,date,stock_code)
          group by 1""").fetchall():
        result.add(
            "A", "integrated_krx_values", market, bad, n, "월별 daily_external KRX 표시행 키·8개 값 전수 대조"
        )
    # The daily security master is independent of whether a quote or provider row exists.
    db.execute("""create temp table missing_master_quotes as select distinct m.market,m.date,m.stock_code
          from master m anti join q using(market,date,stock_code) where not m.flag_join_excluded""")
    for market, n, bad in db.execute("""select m.market,count(*),count(*) filter(where g.date is not null)
             from (select distinct market,stock_code,date from master where not flag_join_excluded) m
             left join missing_master_quotes g using(market,date,stock_code) group by 1""").fetchall():
        result.add(
            "C",
            "listed_key_without_quote",
            market,
            bad,
            n,
            "당일 KRX 종목기본정보에 있고 시세 키 없음, 상장만으로 체결을 단정할 수 없음",
        )
    for market, date, code in db.execute("""select * from missing_master_quotes
            qualify row_number() over(partition by market order by date,stock_code)<=10 order by all""").fetchall():
        result.case("listed_key_without_quote", market, date, code, "당일 상장 마스터에 존재, 시세 미관측")


def provider_checks(db, result):
    # Compare on the historical exchange. A vendor's current exchange label can be retrospective.
    for table in ["provider", "q"]:
        n, keys = db.execute(f"select count(*),count(distinct (stock_code,date)) from {table}").fetchall()[0]
        result.add(
            "A", "cross_market_code_date", table, n - keys, n, "시장 라벨을 제외한 출처 대조 키의 유일성"
        )
        if n != keys:
            raise ValueError(f"Ambiguous code/date match in {table}")
    db.read_parquet("data/processed/universe/daily_universe_flags.parquet").create_view("universe")
    db.execute("""create temp table unmatched_provider as select p.market,p.date,p.stock_code,u.in_universe
           from provider p anti join q using(stock_code,date)
           left join universe u on u.dt=p.date and u.code=p.stock_code where p.close>0""")
    for market, inside, n in db.execute("""select market,in_universe,count(*) from unmatched_provider
           group by all order by all""").fetchall():
        result.add(
            "C",
            "provider_only_close",
            f"{market} in_universe={inside}",
            n,
            n,
            "공급자 양수 종가·KRX 미관측, 기존 시점별 유니버스 플래그",
            status="검토" if inside is not False else "관찰",
        )
    for market, date, code, inside in db.execute("""select * from unmatched_provider
          qualify row_number() over(partition by market,in_universe order by date,stock_code)<=3 order by all""").fetchall():
        result.case("provider_only_close", market, date, code, f"기존 유니버스 플래그 {inside}")
    db.execute("""create temp table common_prices as select q.market,q.date,q.stock_code,q.close,q.open,
             q.volume,p.close as provider_close,p.open as provider_open,p.base,p.market as provider_market
             from q join provider p using(stock_code,date)""")
    grouped_checks(
        db,
        result,
        "common_prices",
        [
            (
                "C",
                "common_close",
                "close>0 and provider_close>0",
                "close<>provider_close",
                "코드·날짜 공통, 양쪽 양수 종가, KRX 당시 시장",
            ),
            (
                "C",
                "common_open",
                "open>0 and provider_open>0",
                "open<>provider_open",
                "양쪽 양수 시가, 원 단위",
            ),
            (
                "C",
                "market_label",
                "close>0 and provider_close>0",
                "market<>provider_market",
                "공급자 시장 라벨과 당시 KRX 시장 차이",
            ),
        ],
    )
    for (
        market,
        date,
        code,
        difference,
    ) in db.execute("""select market,date,stock_code,close-provider_close from common_prices
        where close>0 and provider_close>0 and close<>provider_close
        qualify row_number() over(partition by market order by abs(close-provider_close) desc,date,stock_code)<=10
        order by all""").fetchall():
        result.case("common_close", market, date, code, f"KRX−공급자 종가 {difference:g}원")
    # Only consecutive market sessions, with no forward filling across a closed or absent session.
    db.execute(f"""create temp table jumps as with prev as
        (select market,date,stock_code,close,lag(close) over w as previous,lag(date) over w as lag_date
         from q window w as (partition by market,stock_code order by date))
        select a.*,p.base,p.close as provider_close,case
          when p.close=a.close and p.base>0 and p.base<>previous then '공급자 기준가 재설정'
          when p.close=a.close and p.base=previous then '공급자 기준가 유지'
          else '일치 기준가 근거 부족' end as reason
        from prev a join sessions s on a.date=s.date and a.lag_date=s.prev_date
        left join provider p on p.stock_code=a.stock_code and p.date=a.date
        where a.close>0 and previous>0 and abs(a.close/previous-1)>
              (case when a.date<date '{LIMIT_CHANGE.date()}' then 0.15 else 0.30 end)+1e-10""")
    for (
        market,
        reason,
        n,
        total,
    ) in db.execute("""select market,reason,count(*),sum(count(*)) over(partition by market)
          from jumps group by market,reason order by all""").fetchall():
        result.add(
            "C",
            "raw_jump_class",
            f"{market} {reason}",
            n,
            total,
            "인접 거래일 종가 변동 절댓값이 당시 일반 가격제한폭을 초과한 후보",
            status="검토",
        )
    for (
        market,
        date,
        code,
        reason,
        ratio,
    ) in db.execute("""select market,date,stock_code,reason,close/previous from jumps
         qualify row_number() over(partition by market,reason order by abs(ln(close/previous)) desc,date,stock_code)<=5
         order by all""").fetchall():
        result.case("raw_jump_class", market, date, code, f"{reason}, 종가 배율 {ratio:.6g}")
    # Do not infer prelisting/postdelisting from the provider's first or last valid price.
    db.execute("""create temp table relist as select distinct d.market,d.stock_code,d.delisting_date,
             min(try_strptime(m.listing_date,'%Y%m%d')) as relisted
             from delists d join (select distinct market,stock_code,listing_date from master) m using(market,stock_code)
             where try_strptime(m.listing_date,'%Y%m%d')>d.delisting_date group by all""")
    db.execute("""create temp table gaps as
          with delist as (select market,stock_code,max(delisting_date) as ended from delists group by all)
          select p.market,p.date,p.stock_code,case
          when q.close>0 then 'KRX 양수 종가로 보완 가능'
          when q.stock_code is not null then 'KRX 행 존재·종가 비유효'
          when exists(select 1 from h where h.stock_code=p.stock_code and p.date between h.core_start
                      and coalesce(h.core_end,date '9999-12-31')) then '정지 핵심구간 중첩'
          when exists(select 1 from missing_master_quotes g where g.stock_code=p.stock_code and g.date=p.date)
               then '당일 상장 마스터에 존재·시세 없음'
          when exists(select 1 from relist r where r.stock_code=p.stock_code and r.market=p.market
                and p.date>=r.delisting_date and p.date<r.relisted) then '해당 시장 폐지~재상장 사이'
          when l.identities=1 and p.date<l.first_listing and (d.ended is null or d.ended>=l.first_listing)
               then '해당 시장 상장 전 후보'
          when l.identities=1 and p.date>=d.ended and l.last_seen<=d.ended then '해당 시장 폐지 이후 후보'
          else '근거 부족' end as reason
          from provider p left join q on p.date=q.date and p.stock_code=q.stock_code
          left join listing l on l.market=p.market and l.stock_code=p.stock_code
          left join delist d on d.market=p.market and d.stock_code=p.stock_code
          where p.close is null or p.close<=0""")
    for (
        market,
        reason,
        n,
        total,
    ) in db.execute("""select market,reason,count(*),sum(count(*)) over(partition by market)
            from gaps group by market,reason order by all""").fetchall():
        result.add(
            "C",
            "provider_gap",
            f"{market} {reason}",
            n,
            total,
            "공급자 종가 결측·비양수 행의 배타적 분류",
            status="관찰",
        )
    for market, date, code, reason in db.execute("""select * from gaps
           qualify row_number() over(partition by market,reason order by date,stock_code)<=3 order by all""").fetchall():
        result.case("provider_gap", market, date, code, reason)


def run(cache=Path("data/raw/05_data_collection/2026-12-04")):
    result = Results()
    sessions = check_indices(result, cache)
    patch = check_patch(result)
    check_partitions(result)
    with TemporaryDirectory() as tmp, duckdb.connect(str(Path(tmp) / "checks.db")) as db:
        db.execute("set threads=3")
        db.execute("set memory_limit='2GB'")
        db.execute("set preserve_insertion_order=false")
        quote_tables(db, sessions)
        check_quotes(db, result, patch)
        provider_checks(db, result)
    summary = pd.DataFrame(
        result.rows, columns=["part", "check", "scope", "count", "denominator", "status", "evidence"]
    )
    cases = pd.DataFrame(result.cases, columns=["check", "scope", "date", "stock_code", "evidence"])
    return summary.sort_values(["part", "check", "scope"]), cases.sort_values(
        ["check", "scope", "date", "stock_code"]
    )


def save(summary, cases):
    folder = Path("outputs") / STAGE / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "validation_summary.csv", index=False)
    cases.to_csv(folder / "exception_cases.csv", index=False)
