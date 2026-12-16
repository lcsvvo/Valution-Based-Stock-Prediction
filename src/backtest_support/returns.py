"""일별 수익률과 윈도우 지표 — 백테스트용 순수 함수

패널(long) 입력 컬럼: code, dt, base, close, spell_id, in_universe, first_in_universe_day
  - load_panel(): RAW_DIR/daily.parquet + data/processed/universe/daily_universe_flags.parquet 로 생성.
    종가 null 행은 패널에 없음(= 유니버스 밖). 패널은 (code, dt) 정렬 상태여야 함.

규칙
  - r = 종가/기준가 - 1 은 배당 제외 가격수익률임(현금배당은 기준가에 반영되지 않음).
  - r_raw 는 마스크 전 값, r 은 아래 행을 NaN 으로 마스크한 값
      in_universe=False 행, spell 의 첫 유효 행(상장 첫날·재상장 첫날), OFF→ON 전환일(first_in_universe_day)
  - 윈도우 지표는 윈도우 안 모든 날이 in_universe, 같은 spell, 연속 거래일(달력 위치 기준), r 非NaN 일 때만 값을 가짐.
    그렇지 않으면 NaN. 후행 윈도우는 앵커일 t 를 포함하며 t 이후 정보를 쓰지 않음.
  - 원 가격 수준(종가)은 지표에 쓰지 않음. ma_ratio 는 r 로 만든 상대 가격지수만 사용함.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.quality.paths import RAW_DIR, ROOT  # noqa: E402

UNIVERSE_DIR = ROOT / "data" / "processed" / "universe"
DELISTING_DIR = ROOT / "data" / "processed" / "delisting"
PANEL_COLS = ["code", "dt", "base", "close", "spell_id", "in_universe", "first_in_universe_day"]
DELIST_GAP_DAYS = 10  # spell 종료일 이후 이 일수 안에 폐지일이 있으면 폐지로 봄


def load_panel(raw_dir: Path = RAW_DIR, flags_path: Path | None = None) -> pd.DataFrame:
    """daily 와 유니버스 플래그를 합쳐 (code, dt) 정렬 패널 반환. 종가 null 행은 제외됨.

    추가 컬럼: volume(거래량), mcap(시가총액, 백만원). 보유손익 플래그 계산에 사용함.
    """
    flags_path = flags_path or UNIVERSE_DIR / "daily_universe_flags.parquet"
    d = pd.read_parquet(
        Path(raw_dir) / "daily.parquet",
        columns=["거래일", "종목코드", "기준가(원)", "종가(원)", "거래량(주)", "시가총액(상장예정주식수 포함)(백만원)"],
    )
    d.columns = ["dt", "code", "base", "close", "volume", "mcap"]
    d["dt"] = pd.to_datetime(d["dt"])
    d = d[d["close"].notna()]
    f = pd.read_parquet(flags_path, columns=["code", "dt", "spell_id", "in_universe", "first_in_universe_day"])
    f["dt"] = pd.to_datetime(f["dt"])
    p = d.merge(f, on=["code", "dt"], how="inner")
    return p.sort_values(["code", "dt"]).reset_index(drop=True)


def _check_sorted(panel: pd.DataFrame) -> None:
    code = pd.factorize(panel["code"])[0]
    dt = panel["dt"].to_numpy()
    same = code[1:] == code[:-1]
    n_blocks = int((~same).sum()) + 1 if len(code) else 0
    if (same & (dt[1:] <= dt[:-1])).any() or n_blocks != len(np.unique(code)):
        raise ValueError("패널은 (code, dt) 로 정렬되어 있고 code 가 한 덩어리여야 함")


def daily_return(panel: pd.DataFrame) -> pd.DataFrame:
    """r_raw(마스크 전), r(마스크 후), pos(달력 위치) 컬럼을 추가한 패널 반환.

    r = NaN: in_universe=False, spell 첫 유효 행, OFF→ON 전환일(first_in_universe_day).
    """
    p = panel.sort_values(["code", "dt"]).reset_index(drop=True).copy()
    base = p["base"].where(p["base"] > 0)
    p["r_raw"] = p["close"] / base - 1
    first_row = ~p.duplicated(["code", "spell_id"])
    mask = (~p["in_universe"].astype(bool)) | first_row | p["first_in_universe_day"].astype(bool)
    p["r"] = p["r_raw"].where(~mask)
    cal = np.sort(p["dt"].unique())
    p["pos"] = np.searchsorted(cal, p["dt"].to_numpy())
    return p


def _prep(panel: pd.DataFrame):
    if "r" not in panel or "pos" not in panel:
        raise ValueError("daily_return() 를 먼저 적용한 패널이 필요함")
    _check_sorted(panel)
    code = pd.factorize(panel["code"])[0].astype(np.int64)
    pos = panel["pos"].to_numpy(np.int64)
    spell = panel["spell_id"].to_numpy(np.int64)
    r = panel["r"].to_numpy(float)
    ok = np.isfinite(r) & (r > -1) & panel["in_universe"].to_numpy(bool)
    return code, pos, spell, r, ok


def _rsum(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """누적합으로 구한 행 lo..hi 합(범위 밖 인덱스는 호출 측이 마스크)."""
    s = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    return s[np.clip(hi + 1, 0, n)] - s[np.clip(lo, 0, n)]


def _window_valid(code, pos, spell, ok, lo, hi) -> np.ndarray:
    """행 lo..hi 가 한 종목·한 spell·연속 거래일이고 모두 ok 인지."""
    n = len(code)
    inb = (lo >= 0) & (hi < n) & (hi >= lo)
    l, h = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    cnt = _rsum(ok.astype(float), lo, hi)
    length = hi - lo + 1
    return inb & (code[l] == code[h]) & (spell[l] == spell[h]) & (pos[h] - pos[l] == length - 1) & (cnt == length)


def momentum(panel: pd.DataFrame, lookback: int, skip: int = 0) -> pd.Series:
    """t-lookback+1 .. t-skip 의 복리 수익률. 유효성은 t-lookback+1 .. t 전체에 대해 요구함."""
    if lookback <= skip or skip < 0:
        raise ValueError("lookback > skip >= 0 필요")
    code, pos, spell, r, ok = _prep(panel)
    i = np.arange(len(code))
    valid = _window_valid(code, pos, spell, ok, i - lookback + 1, i)
    lr = np.log1p(np.where(ok, r, 0.0))
    v = np.expm1(_rsum(lr, i - lookback + 1, i - skip))
    return pd.Series(np.where(valid, v, np.nan), index=panel.index, name=f"mom_{lookback}_{skip}")


def cum_return(panel: pd.DataFrame, window: int) -> pd.Series:
    """t-window+1 .. t 의 복리 수익률."""
    return momentum(panel, window, 0).rename(f"cumret_{window}")


def volatility(panel: pd.DataFrame, window: int) -> pd.Series:
    """t-window+1 .. t 일별 r 의 표본표준편차(ddof=1)."""
    if window < 2:
        raise ValueError("window >= 2 필요")
    code, pos, spell, r, ok = _prep(panel)
    i = np.arange(len(code))
    valid = _window_valid(code, pos, spell, ok, i - window + 1, i)
    x = np.where(ok, r, 0.0)
    s1 = _rsum(x, i - window + 1, i)
    s2 = _rsum(x * x, i - window + 1, i)
    var = np.maximum(s2 - s1 * s1 / window, 0.0) / (window - 1)
    return pd.Series(np.where(valid, np.sqrt(var), np.nan), index=panel.index, name=f"vol_{window}")


def ma_ratio(panel: pd.DataFrame, window: int) -> pd.Series:
    """상대 가격지수(연속 유효 구간 안 cumprod(1+r))의 오늘 값 / 최근 window 일 평균. 원 가격 수준은 쓰지 않음."""
    code, pos, spell, r, ok = _prep(panel)
    n = len(code)
    i = np.arange(n)
    prev_ok = np.concatenate([[False], ok[:-1]])
    prev_link = np.concatenate([[False], (code[1:] == code[:-1]) & (pos[1:] - pos[:-1] == 1) & (spell[1:] == spell[:-1])])
    run = np.cumsum(ok & ~(prev_ok & prev_link))
    lr = np.log1p(np.where(ok, r, 0.0))
    logp = pd.Series(lr).groupby(run).cumsum().to_numpy()
    idx = np.exp(logp)
    valid = _window_valid(code, pos, spell, ok, i - window + 1, i)
    mean = _rsum(idx, i - window + 1, i) / window
    with np.errstate(invalid="ignore", divide="ignore"):
        v = idx / mean
    return pd.Series(np.where(valid, v, np.nan), index=panel.index, name=f"maratio_{window}")


def _terminal_events(panel: pd.DataFrame, outcomes: pd.DataFrame | None, reused: pd.DataFrame | None):
    """(code, spell_id)별 폐지 종료일(Series, 인덱스 MultiIndex). 폐지가 아닌 spell 은 제외."""
    g = panel.groupby(["code", "spell_id"])
    end = g["dt"].max()
    last_date = panel["dt"].max()
    end = end[end < last_date]
    if reused is None:
        reused = pd.read_csv(UNIVERSE_DIR / "reused_code_delistings.csv", dtype={"code": str})
    if outcomes is None:
        outcomes = pd.read_csv(DELISTING_DIR / "delisting_outcomes.csv", dtype={"stock_code": str})
    keys = set(zip(reused["code"].astype(str), reused["spell_id"].astype(int)))
    od = outcomes.assign(delist_date=pd.to_datetime(outcomes["delist_date"], errors="coerce")).dropna(subset=["delist_date"])
    by_code = {c: v["delist_date"].to_numpy() for c, v in od.groupby("stock_code")}
    keep = []
    for (c, s), e in end.items():
        hit = (c, int(s)) in keys
        if not hit and c in by_code:
            d = by_code[c]
            hit = bool(((d >= np.datetime64(e)) & (d <= np.datetime64(e) + np.timedelta64(DELIST_GAP_DAYS, "D"))).any())
        keep.append(hit)
    return end[np.array(keep, dtype=bool)]


def forward_return(panel: pd.DataFrame, h: int, outcomes: pd.DataFrame | None = None,
                   reused: pd.DataFrame | None = None) -> pd.DataFrame:
    """t+1 .. t+h 의 복리 수익률(fwd_ret). 예측 목표(target)로만 쓰고 feature 로 쓰면 안 됨.

    윈도우의 모든 날이 in_universe, 같은 spell, 연속 거래일, r 非NaN 일 때만 값을 가짐.
    반환 컬럼: fwd_ret, terminal_event(bool), terminal_date
      - terminal_event=True: 행의 spell 이 t+1..t+h 안에서 끝나고 그 종료가 폐지임
        (daily 마지막 날 이전 종료이며 reused_code_delistings 에 있거나, delisting_outcomes 폐지일이
        종료일 후 10일 이내). 이때 fwd_ret 는 NaN 으로 남지만 행은 유지됨.
        호출 측은 `delisting.terminal_value` 로 채워야 하며 dropna 로 제거하면 안 됨(생존편향).
      - daily 는 고정 생존 표본이라 폐지 종목 대부분은 이 패널이 아닌 delisted_prices.parquet 에 있음.
    """
    code, pos, spell, r, ok = _prep(panel)
    n = len(code)
    i = np.arange(n)
    valid = _window_valid(code, pos, spell, ok, i + 1, i + h)
    lr = np.log1p(np.where(ok, r, 0.0))
    fwd = np.where(valid, np.expm1(_rsum(lr, i + 1, i + h)), np.nan)

    term = np.zeros(n, dtype=bool)
    tdate = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    ev = _terminal_events(panel, outcomes, reused)
    if len(ev):
        key = pd.MultiIndex.from_arrays([panel["code"], panel["spell_id"]])
        end_dt = pd.Series(ev.to_numpy(), index=ev.index).reindex(key)
        end_dt = end_dt.to_numpy().astype("datetime64[ns]")
        has = ~np.isnat(end_dt)
        cal = np.sort(panel["dt"].unique())
        end_pos = np.where(has, np.searchsorted(cal, end_dt), -1)
        term = has & (end_pos > pos) & (end_pos <= pos + h)
        tdate = np.where(term, end_dt, tdate)
    return pd.DataFrame({"fwd_ret": fwd, "terminal_event": term, "terminal_date": pd.to_datetime(tdate)},
                        index=panel.index)


def delisted_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """delisted_prices 의 일별 수익률. 기준가 컬럼이 없어 기준가 = 종가 - 대비(KRX 대비는 기준가 대비)로 추정함.

    종목·episode 별 일자순 r = 종가/추정기준가 - 1. 각 episode 첫 행과 추정기준가 <= 0 행은 NaN.
    """
    p = prices[["종목코드", "episode", "일자", "종가", "대비"]].copy()
    p["일자"] = pd.to_datetime(p["일자"])
    p = p.sort_values(["종목코드", "episode", "일자"]).reset_index(drop=True)
    p["base"] = p["종가"] - p["대비"]
    base = p["base"].where(p["base"] > 0)
    p["r"] = (p["종가"] / base - 1).where(p.duplicated(["종목코드", "episode"]))
    p["base_source"] = "종가-대비(추정)"
    return p.rename(columns={"종목코드": "code", "일자": "dt", "종가": "close"})[
        ["code", "episode", "dt", "close", "base", "r", "base_source"]
    ]
