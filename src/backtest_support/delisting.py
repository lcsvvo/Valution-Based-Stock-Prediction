"""상장폐지 종목의 종료 가치(terminal value) — 백테스트용

입력: data/processed/delisting/delisting_outcomes.csv (src/quality/build_delisting_outcomes.py 산출)
      data/processed/delisting/delisted_prices.parquet (정리매매 체결 확인, 원주가)

시나리오
  base        CONFIRMED_TRADE → 정리매매 첫 거래 가능일(거래량>0) 종가(관측 체결가)
              LINKED_TRANSFER → 손익 이벤트 아님. link_to_code 로 보유 연결
              UNRESOLVED_*    → 값 없음(value=None). 자동 청산하지 않고 상태만 반환 → 호출 측이 동결·제외·민감도 중 선택
  last_price  가정: 마지막 체결가(거래량>0 마지막 날 종가). 실현일은 폐지일(정지 중 미리 청산하지 않음)
  zero        가정: 0원 회수
  liq_last / liq_vwap  (정리매매 종목만) 마지막 정리매매일 종가 / 정리매매 VWAP 근사(거래대금/거래량)
가정 시나리오 결과는 is_assumed=True 로 실제값과 구분한다.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTCOMES = ROOT / "data" / "processed" / "delisting" / "delisting_outcomes.csv"
PRICES = ROOT / "data" / "processed" / "delisting" / "delisted_prices.parquet"
SCENARIOS = ("base", "last_price", "zero", "liq_last", "liq_vwap")


class TradeRestrictedError(Exception):
    """매매 불가 날짜에 매도·매수를 시도함."""


@dataclass(frozen=True)
class TerminalValue:
    stock_code: str
    episode: int
    scenario: str
    status: str                       # CONFIRMED_TRADE / LINKED_TRANSFER / UNRESOLVED_* / ASSUMED
    value: Optional[float]            # 1주당 회수액(원, 원주가 기준). 미확정이면 None
    value_date: Optional[pd.Timestamp]
    is_assumed: bool
    link_to_code: Optional[str] = None
    note: str = ""


def load_outcomes(path=OUTCOMES):
    o = pd.read_csv(path, dtype={"stock_code": str, "link_to_code": str, "krx_successor_code": str})
    for c in [c for c in o.columns if c.endswith("_date") or c in ("liq_start", "liq_end")]:
        o[c] = pd.to_datetime(o[c], errors="coerce")
    return o


def _row(episode, outcomes):
    if isinstance(episode, (pd.Series, dict)):
        return pd.Series(episode)
    code, ep = episode
    o = outcomes if outcomes is not None else load_outcomes()
    m = o[(o["stock_code"] == str(code)) & (o["episode"] == int(ep))]
    if len(m) != 1:
        raise KeyError(f"폐지 episode 없음: {code} #{ep}")
    return m.iloc[0]


def terminal_value(episode, scenario="base", outcomes=None):
    """폐지 1건의 종료 가치. episode = outcomes 행(Series/dict) 또는 (stock_code, episode) 튜플.

    UNRESOLVED 는 예외 없이 value=None 과 상태를 돌려준다. 마지막 가격으로 자동 청산하지 않는다.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario ∈ {SCENARIOS}")
    r = _row(episode, outcomes)
    code, ep, st = r["stock_code"], int(r["episode"]), r["recovery_status"]
    base = dict(stock_code=code, episode=ep, scenario=scenario)
    if st == "LINKED_TRANSFER":
        return TerminalValue(**base, status=st, value=None, value_date=r["link_date"], is_assumed=False,
                             link_to_code=r["link_to_code"], note="이전상장: 손익 이벤트 아님, 새 코드로 보유 연결")
    if scenario == "base":
        if st == "CONFIRMED_TRADE":
            return TerminalValue(**base, status=st, value=float(r["recovery_actual"]),
                                 value_date=r["settlement_date"], is_assumed=False, note=str(r["recovery_actual_source"]))
        return TerminalValue(**base, status=st, value=None, value_date=None, is_assumed=False,
                             note=f"미확정 — 자동 청산 안 함. 확인 자료: {r['check_source_hint']}")
    if scenario == "zero":
        return TerminalValue(**base, status="ASSUMED", value=0.0, value_date=r["delist_date"], is_assumed=True,
                             note="가정: 0원 회수")
    if scenario == "last_price":
        v = r["recovery_assumed_last_price"]
        return TerminalValue(**base, status="ASSUMED", value=None if pd.isna(v) else float(v),
                             value_date=r["delist_date"], is_assumed=True,
                             note="가정: 마지막 체결가, 실현일=폐지일(정지 중 미리 청산 안 함)")
    col = {"liq_last": ("liq_last_trade_close", "liq_last_trade_date"),
           "liq_vwap": ("liq_vwap_approx", "liq_last_trade_date")}[scenario]
    if r["treatment_type"] != "DISTRESS_WITH_LIQUIDATION_TRADING" or pd.isna(r[col[0]]):
        return TerminalValue(**base, status=st, value=None, value_date=None, is_assumed=True,
                             note="정리매매 체결 없음 → 해당 민감도 없음")
    return TerminalValue(**base, status="CONFIRMED_TRADE", value=float(r[col[0]]), value_date=r[col[1]],
                         is_assumed=scenario == "liq_vwap",
                         note="정리매매 마지막 체결 종가(관측)" if scenario == "liq_last" else "정리매매 VWAP 근사(거래대금/거래량)")


def liquidation_sale(episode, date, outcomes=None, prices=None):
    """정리매매 기간 매도. 거래량>0 인 날만 그날 종가로 체결, 아니면 TradeRestrictedError."""
    r = _row(episode, outcomes)
    t = pd.Timestamp(date)
    if pd.isna(r["liq_start"]) or not (r["liq_start"] <= t <= r["liq_end"]):
        raise TradeRestrictedError(f"{r['stock_code']} {t.date()} 정리매매 기간 아님")
    p = prices if prices is not None else pd.read_parquet(PRICES)
    m = p[(p["종목코드"] == r["stock_code"]) & (p["episode"] == int(r["episode"])) & (pd.to_datetime(p["일자"]) == t)]
    if not len(m) or m["거래량"].iloc[0] <= 0:
        raise TradeRestrictedError(f"{r['stock_code']} {t.date()} 정리매매 체결 없음(거래량 0 또는 행 없음)")
    return float(m["종가"].iloc[0])
