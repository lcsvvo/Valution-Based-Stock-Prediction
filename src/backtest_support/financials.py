"""분기 재무 as-of 결합 — 백테스트용 순수 함수

회계분기 말 날짜와 그 시점의 상장 상태(spell)를 계산하고, 패널에 재무를 시점 맞춰 붙임.

회계연도 규칙(quarterly.parquet 검증 결과)
  - 회계연도 Y 는 회계기간 12개월 중 7개월 이상이 속한 해임(6개월 대 6개월이면 결산이 있는 해).
    결산월 m 이 6~12 이면 Q4 말 = Y년 m월, 1~5 이면 Q4 말 = (Y+1)년 m월. Qq 말은 Q4 말보다 3*(4-q)개월 앞섬.
  - 근거(quarterly.parquet 의 마지막 유효 분기, 2026-11 수집 시점): 12월 결산 2026Q3(2026-09 말), 6월·9월 결산 2026Q4·2026Q3(2026-06 말)로
    결산월 연도 규칙과 일치하나, 3월 결산은 2026Q2 가 마지막이라 (Y+1)년 규칙(2026Q2 = 2026-09 말)에만 맞음.
    모든 결산월에서 분기 말이 daily 마지막 날을 넘는 유효 분기가 없음.
  - 03 재무 전처리(src/preprocessing)와의 관계
    - 12월 결산: 03의 quarter_end(회계연도 Y, 분기×3월 말)와 동일함.
    - 비12월 결산 55종목: 04 검증에서 회계연도 라벨(기말연도·기초연도)이 미확정으로 남음. 여기 규칙은 잠정 규칙임.
      1~5월 결산 24종목은 03의 기말연도 가설과 1년 차이남. 분기 말은 spell 판정에만 쓰이며, 판정이 달라지는 분기는 87개(대부분 2014년 daily 시작 전후).
    - 실제 보고 기간 말(DART 보고서 기간 등)이 확인되면 join_financials_asof(period_end_col=...)로 이 규칙 대신 사용함.
  - 분기 말 상태 = daily 거래일 중 분기 말 이전 마지막 거래일의 행. ON, OFF, 공백(그 날 종가 행 없음),
    코드재사용 이전 회사(reused_code_delistings.csv 의 spell).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.quality.paths import ROOT  # noqa: E402

UNIVERSE_DIR = ROOT / "data" / "processed" / "universe"
STATUS_REUSED = "코드재사용 이전 회사"


def quarter_end(fiscal_year, fiscal_quarter, settle_month) -> pd.DatetimeIndex:
    """회계분기 말(월말) 날짜. 규칙은 모듈 docstring 참조."""
    y = np.asarray(fiscal_year, dtype=int)
    q = np.asarray(fiscal_quarter, dtype=int)
    m = np.asarray(settle_month, dtype=int)
    q4_year = np.where(m <= 5, y + 1, y)
    q4_idx = q4_year * 12 + (m - 1)  # 월 인덱스(연*12 + 월-1)
    idx = q4_idx - 3 * (4 - q)
    year, month = idx // 12, idx % 12 + 1
    return pd.DatetimeIndex(pd.to_datetime(dict(year=year, month=month, day=1))) + pd.offsets.MonthEnd(0)


def load_flags(flags_path: Path | None = None) -> pd.DataFrame:
    f = pd.read_parquet(flags_path or UNIVERSE_DIR / "daily_universe_flags.parquet",
                        columns=["code", "dt", "spell_id", "in_universe"])
    f["dt"] = pd.to_datetime(f["dt"])
    return f


def load_reused(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or UNIVERSE_DIR / "reused_code_delistings.csv", dtype={"code": str})


def quarter_status(code, qend, flags: pd.DataFrame, reused: pd.DataFrame | None = None) -> pd.DataFrame:
    """(code, 분기 말)별 상태. 반환 컬럼: code, quarter_end, status_day, status, spell_id.

    status_day = 분기 말 이전 마지막 거래일(거래일 캘린더 = flags 의 dt 합집합), 없으면 NaT.
    status: ON, OFF, 공백, 코드재사용 이전 회사. spell_id 는 공백이면 NaN.
    """
    reused = load_reused() if reused is None else reused
    cal = np.sort(flags["dt"].unique())
    qe = pd.DatetimeIndex(qend)
    pos = np.searchsorted(cal, qe.to_numpy(), side="right") - 1
    day = pd.to_datetime(np.where(pos >= 0, cal[np.clip(pos, 0, None)], np.datetime64("NaT")))
    # 분기 말이 캘린더 마지막 날 이후면 그 시점 상태를 알 수 없으므로 공백이 아닌 NaT 상태로 둠
    out = pd.DataFrame({"code": np.asarray(code, dtype=object), "quarter_end": qe, "status_day": day})
    m = out.merge(flags.rename(columns={"dt": "status_day"}), on=["code", "status_day"], how="left")
    reused_keys = set(zip(reused["code"].astype(str), reused["spell_id"].astype(int)))
    in_reused = np.array([(c, int(s)) in reused_keys if pd.notna(s) else False for c, s in zip(m["code"], m["spell_id"])])
    status = np.where(m["spell_id"].isna(), "공백", np.where(m["in_universe"].fillna(False).astype(bool), "ON", "OFF"))
    status = np.where(in_reused, STATUS_REUSED, status)
    m["status"] = status
    m.loc[m["status_day"].isna(), "status"] = "공백"
    beyond = qe.to_numpy() > cal[-1]
    m.loc[beyond, "status"] = "캘린더 이후"
    return m[["code", "quarter_end", "status_day", "status", "spell_id"]]


def join_financials_asof(panel: pd.DataFrame, fin: pd.DataFrame, available_col: str, value_cols: list[str],
                         flags: pd.DataFrame | None = None, reused: pd.DataFrame | None = None,
                         period_end_col: str | None = None) -> pd.DataFrame:
    """패널(code, dt, spell_id) 각 행에 그 시점에 쓸 수 있는 가장 최근 분기 재무를 붙임.

    입력
      - panel: code, dt, spell_id 컬럼 필요(load_panel() 결과).
      - fin: code, fiscal_year, fiscal_quarter, settle_month, available_col, value_cols 컬럼 필요.
        available_col 은 그 재무를 쓸 수 있게 되는 날짜(공시일 등)이며 호출 측이 준비함.
        이 함수는 공시일을 만들지 않음(공시일 수집은 별도 작업).
      - period_end_col(선택): 실제 보고 기간 말 날짜 열. 값이 있는 행은 결산월 규칙 대신 이 날짜로 spell 을 판정함.
    규칙
      - 후행 as-of: 행 (code, dt)마다 available_col <= dt 인 가장 최근 fin 행을 사용함.
      - spell 가드: fin 행의 spell = 회계분기 말 시점 거래 상태의 spell. fin spell 과 패널 spell 이 같을 때만 결합함.
        분기 말이 공백(상장 전, spell 사이, 폐지 후)이거나 코드재사용 이전 회사 spell 이면 어떤 패널 행에도 결합하지 않음.
      - 보수적 규칙: 재상장 종목은 새 spell 안에서 새 공시가 나오기 전까지 재상장 전 재무를 쓰지 못함(값 NaN).
      - 같은 가용일에 여러 분기가 있으면 더 늦은 회계분기를 사용함.
    반환: panel 컬럼 + value_cols + fin_period(예: '2020Q3'), fin_available_date. 결합 실패 행은 값 NaN.
    """
    flags = load_flags() if flags is None else flags
    f = fin.copy()
    f["quarter_end"] = quarter_end(f["fiscal_year"], f["fiscal_quarter"], f["settle_month"])
    if period_end_col is not None:
        actual = pd.to_datetime(f[period_end_col])
        f["quarter_end"] = actual.where(actual.notna(), f["quarter_end"])
    st = quarter_status(f["code"], f["quarter_end"], flags, reused)
    f["fin_spell"] = st["spell_id"].to_numpy()
    f["fin_status"] = st["status"].to_numpy()
    f = f[f["fin_status"].isin(["ON", "OFF"]) & f["fin_spell"].notna() & f[available_col].notna()].copy()
    f["fin_spell"] = f["fin_spell"].astype(int)
    f["fin_period"] = f["fiscal_year"].astype(int).astype(str) + "Q" + f["fiscal_quarter"].astype(int).astype(str)
    f["fin_available_date"] = pd.to_datetime(f[available_col]).astype("datetime64[ns]")
    f["_qe"] = f["quarter_end"]
    f = f.sort_values(["fin_available_date", "_qe"])

    p = panel.copy()
    p["_row"] = np.arange(len(p))
    p["_dt"] = pd.to_datetime(p["dt"]).astype("datetime64[ns]")
    p["spell_id"] = p["spell_id"].astype("int64")
    left = p.sort_values("_dt")
    f["fin_spell"] = f["fin_spell"].astype("int64")
    right = f[["code", "fin_spell", "fin_available_date", "fin_period", *value_cols]]
    # 같은 (code, spell)의 fin 만 후보가 되도록 spell 을 키로 함께 사용
    m = pd.merge_asof(left, right.rename(columns={"fin_spell": "spell_id"}), left_on="_dt", right_on="fin_available_date",
                      by=["code", "spell_id"], direction="backward")
    m = m.sort_values("_row").drop(columns=["_row", "_dt"])
    return m.reset_index(drop=True)
