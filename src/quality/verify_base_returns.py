"""기준가 수익률(종가/기준가-1)과 KRX [12003] 수정종가 수익률 대조 → verification/base_return_vs_krx.csv

입력: RAW_DIR/krx/adj_12003/krx_12003_adj_raw_all.csv (adj=='Y'), RAW_DIR/daily.parquet
규칙
  - 조회창이 겹치므로 (code, dt) 중복 제거 후 종목별 날짜순 정렬
  - KRX 수익률: 종목별 직전 KRX 행 대비 수정종가 비율-1
  - 비교 대상: KRX 직전 행 날짜 = daily 해당 종목의 직전 유효 행 날짜(연속 거래일)
    - 서로 떨어진 조회창 사이 쌍은 제외됨
    - daily 공백(상장폐지 후 재상장)을 건너는 쌍은 포함됨 → 198940 2023-01-19 불일치 1건
  - daily 수익률 r = 종가/기준가-1 (같은 거래일)
  - 허용오차 = (0.5/adj_t + 0.5/adj_{t-1}) × (1+|r_krx|), 일치 = |r - r_krx| <= 허용오차
추가 검증: delisted_prices 의 추정 기준가(종가-대비)가 daily 기준가와 겹치는 행에서 일치하는지(delisted_implied_base).
출력은 요약(check, scope, metric, value)과 불일치 행을 한 파일에 long format 으로 저장함.
2024년 이후 성과는 계산하지 않음(검증 대상은 KRX 조회 범위의 수익률 일치 여부만).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.quality.paths import RAW_DIR, ROOT  # noqa: E402


def load_krx(path: Path) -> pd.DataFrame:
    k = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    k = k[k["adj"] == "Y"].copy()
    k["dt"] = pd.to_datetime(k["TRD_DD"], format="%Y/%m/%d")
    k["adj_close"] = pd.to_numeric(k["TDD_CLSPRC"].str.replace(",", "", regex=False), errors="coerce")
    k = k.dropna(subset=["adj_close"]).drop_duplicates(["code", "dt"]).sort_values(["code", "dt"])
    g = k.groupby("code")
    k["prev_dt"] = g["dt"].shift()
    k["prev_adj"] = g["adj_close"].shift()
    k = k.dropna(subset=["prev_adj"])
    k["r_krx"] = k["adj_close"] / k["prev_adj"] - 1
    return k[["code", "dt", "prev_dt", "adj_close", "prev_adj", "r_krx"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--krx", default=str(RAW_DIR / "krx" / "adj_12003" / "krx_12003_adj_raw_all.csv"))
    ap.add_argument("--daily", default=str(RAW_DIR / "daily.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "verification" / "base_return_vs_krx.csv"))
    a = ap.parse_args()

    k = load_krx(Path(a.krx))
    d = pd.read_parquet(a.daily, columns=["거래일", "종목코드", "기준가(원)", "종가(원)"])
    d.columns = ["dt", "code", "base", "close"]
    d["dt"] = pd.to_datetime(d["dt"])
    d["r"] = d["close"] / d["base"] - 1
    dv = d[d["close"].notna()].sort_values(["code", "dt"]).copy()
    dv["daily_prev_dt"] = dv.groupby("code")["dt"].shift()
    m = k.merge(dv[["code", "dt", "daily_prev_dt", "r"]], on=["code", "dt"], how="inner").dropna(subset=["r"])
    m = m[m["prev_dt"] == m["daily_prev_dt"]]
    m["tol"] = (0.5 / m["adj_close"] + 0.5 / m["prev_adj"]) * (1 + m["r_krx"].abs())
    m["diff"] = m["r"] - m["r_krx"]
    m["match"] = m["diff"].abs() <= m["tol"]

    v = d[(d["dt"] >= "2014-01-01") & (d["dt"] <= "2023-12-31") & d["close"].notna()]
    n_bad_base = int((v["base"].isna() | (v["base"] == 0)).sum())

    rows = [
        ("base_return_vs_krx", "전체", "비교 행수", len(m)),
        ("base_return_vs_krx", "전체", "비교 종목수", m["code"].nunique()),
        ("base_return_vs_krx", "전체", "일치 행수", int(m["match"].sum())),
        ("base_return_vs_krx", "전체", "불일치 행수", int((~m["match"]).sum())),
        ("base_null_zero", "daily 2014-2023 종가 유효 행", "기준가 null 또는 0 행수", n_bad_base),
    ]
    # delisted_prices 추정 기준가(종가-대비) vs daily 기준가, 겹치는 (code, dt) 행
    dp = pd.read_parquet(ROOT / "data" / "processed" / "delisting" / "delisted_prices.parquet",
                         columns=["종목코드", "일자", "종가", "대비"])
    dp["dt"] = pd.to_datetime(dp["일자"])
    ov = dp.merge(d[["code", "dt", "base"]], left_on=["종목코드", "dt"], right_on=["code", "dt"], how="inner")
    ov = ov.dropna(subset=["base"])
    n_ov, n_eq = len(ov), int(((ov["종가"] - ov["대비"]) == ov["base"]).sum())
    rows += [
        ("delisted_implied_base", "delisted_prices ∩ daily", "daily 겹치는 행수", n_ov),
        ("delisted_implied_base", "delisted_prices ∩ daily", "daily 겹치는 행 일치", n_eq),
    ]
    s = pd.DataFrame(rows, columns=["check", "scope", "metric", "value"])
    mm = m[~m["match"]].copy()
    mm.insert(0, "check", "base_return_vs_krx")
    mm.insert(1, "scope", "불일치 행")
    mm["prev_dt"] = mm["prev_dt"].dt.strftime("%Y-%m-%d")
    mm["dt"] = mm["dt"].dt.strftime("%Y-%m-%d")
    mm["metric"] = "mismatch"
    mm["value"] = mm["diff"]
    mm = mm[["check", "scope", "metric", "value", "code", "dt", "prev_dt", "r", "r_krx", "tol", "diff"]]
    out = pd.concat([s, mm], ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(s.to_string(index=False))
    print(mm.to_string(index=False))


if __name__ == "__main__":
    main()
