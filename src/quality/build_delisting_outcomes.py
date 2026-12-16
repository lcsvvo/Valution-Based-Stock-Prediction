"""⑬ 상장폐지 손익 처리표 — 폐지 1건(episode)마다 처리 유형·회수 상태 부여

입력 (원자료, Git 제외 경로)
  --summary  data/raw/krx/delisted_prices/delisted_price_summary.csv   KRX [20038] 폐지종목 episode 요약
  --prices   data/raw/krx/delisted_prices/delisted_prices_raw.parquet  KRX [20038] 폐지종목 일별 시세(원주가)
  --delist   data/raw/krx/delisting/krx_delisted_20130101_20261204.csv KRX 상장폐지 목록(폐지사유·정리매매기간)
  --halt     data/processed/halt/trading_suspension_history_v3.parquet  ⑮ 정지 구간(참고 열만 사용)

산출 (--out, 기본 data/processed/delisting)
  delisting_outcomes.csv   episode 1행. 처리 유형·관측 체결가·회수 상태·가정값(별도 열)·확인 자료 힌트
  delisted_prices.parquet  원자료 병합본 사본(원주가, 수정주가 아님) + price_basis 열
  delisting_needs_check.csv  needs_check=True 목록(추가 수집 없음, 확인 자료 힌트만)

원칙
  - 실제값(recovery_actual)과 가정값(recovery_assumed_*)은 다른 열. 실제값은 지금 정리매매 체결가 기반만 채움.
  - 정리매매 체결가는 거래량>0 인 날의 종가만 사용(거래량 0 날의 종가는 체결가가 아님).
  - 미확인 대가(합병·공개매수·청산 분배금)는 추정하지 않고 UNRESOLVED_* 로 둠.
  - 폐지사유 텍스트 규칙(RULES)은 위에서부터 첫 일치. 규칙표는 docs/additional_data_README.md 에도 같은 내용.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# (treatment_type, 정규식, 설명) — 위에서부터 첫 일치
RULES = [
    ("TRANSFER_LISTING", r"코스닥시장 ?이전상장|코스닥시장 ?상장$|유가증권시장 ?이전상장",
     "이전상장(코넥스→코스닥, 코스닥→코스피). 같은 회사 보통주 코드로의 정리는 제외"),
    ("MERGER", r"피흡수합병|완전자회사|주식교환|주식이전",
     "피흡수합병·스팩소멸합병·완전자회사화·주식교환/이전"),
    ("DISTRESS", r"파산",
     "해산사유 발생(파산선고) — 부실로 분류"),
    ("SPAC_OR_FUND_LIQUIDATION", r"상장예비심사|SPAC",
     "스팩: (합병)상장예비심사 청구서 미제출로 관리종목 지정 후 미해소 → 해산·신탁 분배"),
    ("PREFERRED_DELIST", r"종류주식",
     "종류주식(우선주) 상장주식수·시가총액·거래량 요건 미달"),
    ("VOLUNTARY", r"신청에 의한 상장폐지|상장폐지 ?신청",
     "신청에 의한(자진) 상장폐지"),
    ("DISSOLUTION", r"해산 ?사유|존속기간 만료",
     "해산 사유 발생·존속기간 만료 — 증권 종류로 세분(아래 refine_dissolution)"),
    ("DISTRESS", r"감사|의견거절|자본.{0,4}잠식|부도|계속성|투명성|시가총액.*미달|매출액 미달|영업손실|"
                 r"미제출|주식분포|검토의견|부적정|거래정지",
     "부실·감사의견·자본잠식·실질심사·시장요건 미달·공시서류 미제출"),
]
FUND_NAME = re.compile(r"스팩|SPAC|선박|리츠|REIT|투자회사", re.I)

HINTS = {
    "TRANSFER_LISTING": "KRX 이전상장 공시(신규 상장일·코드)",
    "MERGER": "DART 합병결정/주식교환·이전결정 공시(합병비율·교환비율, 신주 상장일·대금 지급일)",
    "MERGER_DISSOLUTION": "DART 합병결정 공시 또는 해산 공고(해산 사유가 합병인지 확인)",
    "VOLUNTARY": "공개매수신고서·결과보고서(공개매수 가격·기간), 정리매매 여부",
    "DISTRESS_NO_TRADING": "KIND 상장폐지 공시·정리매매 공고(정리매매 미실시 사유), 청산·회생 공고",
    "SPAC_OR_FUND_LIQUIDATION": "청산 공고·신탁 분배금 지급 공시(1주당 분배금·지급일)",
    "PREFERRED_DELIST": "DART 종류주식 상장폐지 후 처리 공시(전환·소각·매수청구), 비상장 유지 여부",
    "CONVERSION": "DART 존속기간 만료에 따른 보통주 전환 공시(전환비율·신주 상장일)",
    "OTHER": "KIND 상장폐지 공시 본문",
}


def is_preferred(code, name):
    return (str(code)[-1] != "0") or bool(re.search(r"우[A-Z]?$|우B$|우선주|\d우", str(name)))


def classify(reason, code, name, liq_start):
    """폐지사유 텍스트 → (treatment_type, rule_note, hint_key)"""
    r = str(reason or "")
    for tt, pat, note in RULES:
        if re.search(pat, r):
            break
    else:
        return "OTHER", "규칙 미일치", "OTHER"
    if tt == "DISSOLUTION":
        if pd.notna(liq_start) and not FUND_NAME.search(str(name)):
            # 해산 사유 발생 + 정리매매 실시 → 파산 등 부실 해산(예: 한진해운)
            return "DISTRESS", "해산 사유 발생 + 정리매매 실시 → 부실 해산", "DISTRESS_NO_TRADING"
        if FUND_NAME.search(str(name)):
            return "SPAC_OR_FUND_LIQUIDATION", "해산·존속기간 만료 + 스팩·펀드형 명칭", "SPAC_OR_FUND_LIQUIDATION"
        if "존속기간" in r and is_preferred(code, name):
            # 존속기간 있는 종류주식: 만료 시 보통주 전환. 같은 회사 보통주 코드로의 정리 → 이전상장 아님
            return "PREFERRED_DELIST", "존속기간 만료 종류주식(보통주 전환 추정, 대가 미확인)", "CONVERSION"
        # 일반 회사의 '해산 사유 발생'(정리매매 없음)은 유가증권시장 규정상 합병에 따른 해산이 대부분. 합병 여부는 미확인
        return "MERGER", "해산 사유 발생(일반 회사) → 합병 해산 추정, 합병 여부 미확인", "MERGER_DISSOLUTION"
    if tt == "DISTRESS":
        return "DISTRESS", note, "DISTRESS_NO_TRADING"
    return tt, note, tt


def build(summary, prices, out):
    s = pd.read_csv(summary, dtype={"종목코드": str, "이전상장후_종목코드": str})
    p = pd.read_parquet(prices)
    p["종목코드"] = p["종목코드"].astype(str)
    for c in ["폐지일", "정리매매시작", "정리매매종료", "첫거래일", "마지막거래일"]:
        s[c] = pd.to_datetime(s[c], errors="coerce")
    rows = []
    for r in s.itertuples(index=False):
        g = p[(p["종목코드"] == r.종목코드) & (p["episode"] == r.episode)].sort_values("일자")
        traded = g[g["거래량"] > 0]
        tt, rule_note, hint_key = classify(r.폐지사유, r.종목코드, r.종목명, r.정리매매시작)
        has_liq = pd.notna(r.정리매매시작)
        liq = g[(g["일자"] >= r.정리매매시작) & (g["일자"] <= r.정리매매종료)] if has_liq else g.iloc[0:0]
        liq_tr = liq[liq["거래량"] > 0]
        pre = traded[traded["일자"] < r.정리매매시작] if has_liq else traded
        link_code = link_date = None
        conv_code = r.이전상장후_종목코드 if isinstance(r.이전상장후_종목코드, str) else None
        if tt == "TRANSFER_LISTING":
            # KRX 목록에 이전상장후 코드가 비어 있으면 같은 코드로 이전(코넥스→코스닥은 코드 유지)
            link_code = conv_code or r.종목코드
            link_date = r.폐지일
        if tt == "DISTRESS":
            tt = "DISTRESS_WITH_LIQUIDATION_TRADING" if len(liq_tr) else "DISTRESS_NO_TRADING"
        rec = dict(
            stock_code=r.종목코드, episode=int(r.episode), corp_name=r.종목명, market=r.시장구분,
            delist_date=r.폐지일, delist_reason=r.폐지사유, treatment_type=tt, classification_note=rule_note,
            is_preferred=is_preferred(r.종목코드, r.종목명),
            first_obs_date=r.첫거래일, last_obs_date=r.마지막거래일,
            last_trade_date=traded["일자"].max() if len(traded) else pd.NaT,
            last_trade_price=float(traded["종가"].iloc[-1]) if len(traded) else np.nan,
            last_normal_trade_date=pre["일자"].max() if len(pre) else pd.NaT,
            last_normal_trade_price=float(pre["종가"].iloc[-1]) if len(pre) else np.nan,
            liq_start=r.정리매매시작, liq_end=r.정리매매종료,
            liq_obs_days=len(liq), liq_tradable_days=len(liq_tr),
            liq_first_trade_date=liq_tr["일자"].min() if len(liq_tr) else pd.NaT,
            liq_first_trade_close=float(liq_tr["종가"].iloc[0]) if len(liq_tr) else np.nan,
            liq_last_trade_date=liq_tr["일자"].max() if len(liq_tr) else pd.NaT,
            liq_last_trade_close=float(liq_tr["종가"].iloc[-1]) if len(liq_tr) else np.nan,
            liq_vwap_approx=(float(liq_tr["거래대금"].sum() / liq_tr["거래량"].sum()) if len(liq_tr) else np.nan),
            link_to_code=link_code, link_date=link_date,
            krx_successor_code=conv_code,
        )
        if tt == "DISTRESS_WITH_LIQUIDATION_TRADING":
            rec.update(recovery_actual=rec["liq_first_trade_close"],
                       recovery_actual_source="정리매매 첫 거래 가능일(거래량>0) 종가, KRX [20038] 관측",
                       recovery_status="CONFIRMED_TRADE", settlement_date_known=True,
                       settlement_date=rec["liq_first_trade_date"])
        elif tt == "TRANSFER_LISTING":
            rec.update(recovery_actual=np.nan, recovery_actual_source="손익 이벤트 아님(새 시장 코드로 보유 연결)",
                       recovery_status="LINKED_TRANSFER", settlement_date_known=True, settlement_date=link_date)
        else:
            status = {"MERGER": "UNRESOLVED_MERGER", "VOLUNTARY": "UNRESOLVED_VOLUNTARY",
                      "DISTRESS_NO_TRADING": "UNRESOLVED_DISTRESS",
                      "SPAC_OR_FUND_LIQUIDATION": "UNRESOLVED_LIQUIDATION"}.get(tt, "UNRESOLVED_OTHER")
            rec.update(recovery_actual=np.nan, recovery_actual_source=None, recovery_status=status,
                       settlement_date_known=False, settlement_date=pd.NaT)
        # 가정값(민감도) — 실제값과 별도 열
        rec["recovery_assumed_last_price"] = rec["last_trade_price"]
        rec["recovery_assumed_zero"] = 0.0
        rec["needs_check"] = rec["recovery_status"].startswith("UNRESOLVED") or \
            (tt == "TRANSFER_LISTING")
        rec["check_source_hint"] = (HINTS["TRANSFER_LISTING"] if tt == "TRANSFER_LISTING" else
                                    None if rec["recovery_status"] == "CONFIRMED_TRADE" else HINTS[hint_key])
        rows.append(rec)
    o = pd.DataFrame(rows).sort_values(["delist_date", "stock_code"]).reset_index(drop=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    o.to_csv(out / "delisting_outcomes.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    nc = o[o["needs_check"]][["stock_code", "episode", "corp_name", "market", "delist_date", "delist_reason",
                              "treatment_type", "recovery_status", "check_source_hint"]]
    nc.to_csv(out / "delisting_needs_check.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    pp = p.copy()
    pp["price_basis"] = "원주가(KRX [20038], 수정주가 아님)"
    pp.to_parquet(out / "delisted_prices.parquet", index=False)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="data/raw/krx/delisted_prices/delisted_price_summary.csv")
    ap.add_argument("--prices", default="data/raw/krx/delisted_prices/delisted_prices_raw.parquet")
    ap.add_argument("--out", default="data/processed/delisting")
    a = ap.parse_args()
    o = build(a.summary, a.prices, a.out)
    print(o["treatment_type"].value_counts().to_string())
    print(o["recovery_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
