"""
⑨ 재무제표 공시 시점 수집 (OpenDART list.json)

3조 분석노트북에서 가져온 부분
- API 키 로드: .env / .env.txt의 DART_API_KEY 또는 OPENDART_API_KEY
- corpCode.xml 다운로드·파싱 + checkpoint (노트북 1-1)
- list.json 호출, report_nm 기반 보고서 구분, 연장신고서 제외 (노트북 1-2 find_business_report_v2)
- checkpoint·실패 사유 기록·중간 저장·sleep (노트북 1-4)
- lineage 검증: rcept_no 중복, report_nm 대상기간 파싱, 비12월 결산 식별 (노트북 1-5)

노트북과 다르게 바꾼 부분
- 기업별 1건 선택 → 최초·정정 공시 전부 보존
- corpCode에서 stock_code 빈 기업(상장폐지 가능성)을 버리지 않음
- 기업별 조회 → 3개월 구간별 전체 조회(시장 필터 없음). 당시 공시한 상장폐지 기업도 포함
- 사업보고서만 → 사업·반기·분기보고서 전부, reprt_code(11011/11012/11013/11014) 부여
- 사용 가능일 = 접수일 다음 거래일

사용 예
  python collect_disclosure_dates.py --start 20130101 --end 20261231 \
      --calendar data/raw/daily.parquet --date-col 일자
"""
import argparse
import json
import os
import re
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

API = "https://opendart.fss.or.kr/api"
SLEEP = 0.5
REPRT_CODE = {"annual": "11011", "half": "11012", "q1": "11013", "q3": "11014"}


class RateLimit(Exception):
    pass


# ── API 키 (노트북 0) ─────────────────────────────────────────────
def load_api_key(root: Path) -> str:
    key = os.getenv("DART_API_KEY") or os.getenv("OPENDART_API_KEY")
    if key:
        return key
    for name in (".env", ".env.txt"):
        p = root / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"\s*(?:export\s+)?(?:OPENDART|DART)_API_KEY\s*=\s*(.*)", line)
            if m:
                return m.group(1).strip().strip("\"'")
    sys.exit("[ENV] DART_API_KEY를 .env 또는 .env.txt에서 찾지 못함")


# ── corpCode (노트북 1-1, 상장폐지 기업 유지) ───────────────────────
def load_corp_codes(raw_dir: Path, key: str) -> pd.DataFrame:
    path = raw_dir / "corpCode.xml"
    if not path.exists():
        res = requests.get(f"{API}/corpCode.xml", params={"crtfc_key": key}, timeout=60)
        res.raise_for_status()
        with zipfile.ZipFile(BytesIO(res.content)) as zf:
            name = [n for n in zf.namelist() if n.endswith(".xml")][0]
            path.write_bytes(zf.read(name))
    root = ET.parse(path).getroot()
    df = pd.DataFrame([{
        "corp_code": (c.findtext("corp_code") or "").strip(),
        "corp_name_master": (c.findtext("corp_name") or "").strip(),
        "stock_code_master": (c.findtext("stock_code") or "").strip(),
    } for c in root.findall(".//list")])
    df["stock_code_master"] = df["stock_code_master"].where(
        df["stock_code_master"].str.len() > 0).str.zfill(6)
    return df


# ── 조회 구간 (corp_code 없이 조회 시 최대 3개월) ───────────────────
def windows(start: str, end: str):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        w_end = min(s + pd.DateOffset(months=3) - pd.Timedelta(days=1), e)
        yield s.strftime("%Y%m%d"), w_end.strftime("%Y%m%d")
        s = w_end + pd.Timedelta(days=1)


def get_json(params, tries=3):
    """네트워크 오류는 3회까지 재시도"""
    for t in range(tries):
        try:
            return requests.get(f"{API}/list.json", params=params, timeout=30).json()
        except (requests.RequestException, ValueError):
            if t == tries - 1:
                raise
            time.sleep(5 * (t + 1))


def fetch_window(key, bgn, end, corp_cls, cache_dir: Path):
    """한 구간의 정기공시 전체. 모든 페이지 성공 시에만 캐시 저장(= checkpoint).
    corp_cls=""이면 시장 필터 없이 전부 받는다(상장폐지 기업 누락 방지)."""
    cache = cache_dir / f"{bgn}_{end}_{corp_cls or 'ALL'}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8")), True
    rows, page, total = [], 1, 1
    while page <= total:
        params = {
            "crtfc_key": key, "bgn_de": bgn, "end_de": end,
            "pblntf_ty": "A", "last_reprt_at": "N",          # N: 최초·정정 전부
            "sort": "date", "sort_mth": "asc",
            "page_no": page, "page_count": 100,
        }
        if corp_cls:
            params["corp_cls"] = corp_cls
        js = get_json(params)
        st = js.get("status")
        if st == "013":                                     # 조회 데이터 없음
            break
        if st == "020":                                     # 요청 한도 초과
            raise RateLimit(js.get("message"))
        if st != "000":
            raise RuntimeError(f"status={st}: {js.get('message')}")
        rows += js.get("list", [])
        total = int(js.get("total_page", 1))
        page += 1
        time.sleep(SLEEP)
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows, False


# ── 정제 (노트북 1-2 필터 + 1-5 대상기간 파싱 확장) ────────────────
def classify(nm: str):
    nm = str(nm)
    if "연장" in nm or "신고서" in nm:                      # 노트북과 동일한 제외 규칙
        return None
    if "반기보고서" in nm:
        return "half"
    if "분기보고서" in nm:
        return "quarter"
    if "사업보고서" in nm:
        return "annual"
    return None


def build(raw_rows: list, corp: pd.DataFrame, cal: pd.DatetimeIndex | None) -> pd.DataFrame:
    df = pd.DataFrame(raw_rows)
    if df.empty:
        return df
    df["doc_type"] = df["report_nm"].map(classify)
    df = df[df["doc_type"].notna()].copy()

    tag = df["report_nm"].str.extract(r"^\s*\[([^\]]+)\]")[0]
    df["amend_tag"] = tag                                    # 기재정정·첨부정정·첨부추가 등
    df["is_amendment"] = tag.notna()
    # 수치가 바뀔 수 있는 정정은 기재정정. 첨부정정·첨부추가는 첨부서류만 변경
    df["amend_may_change_numbers"] = tag.fillna("").str.contains("기재정정")
    per = df["report_nm"].str.extract(r"\((\d{4})[.\-](\d{2})\)")
    df["period_year"] = pd.to_numeric(per[0], errors="coerce")
    df["period_month"] = pd.to_numeric(per[1], errors="coerce")
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d")

    # 결산월: 사업보고서 대상월의 최빈값. 없으면 12로 가정하고 표시
    fye = (df[df["doc_type"] == "annual"].groupby("corp_code")["period_month"]
           .agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan))
    df["fye_month"] = df["corp_code"].map(fye)
    df["fye_assumed"] = df["fye_month"].isna()
    df["fye_month"] = df["fye_month"].fillna(12)

    gap = (df["period_month"] - df["fye_month"]) % 12        # 결산월 기준 경과 개월
    df["report_type"] = np.select(
        [df["doc_type"] == "annual", df["doc_type"] == "half",
         (df["doc_type"] == "quarter") & (gap == 3), (df["doc_type"] == "quarter") & (gap == 9)],
        ["annual", "half", "q1", "q3"], default="unknown")
    df["reprt_code"] = df["report_type"].map(REPRT_CODE)
    # 사업연도 = 해당 기간이 속한 결산연도
    df["bsns_year"] = np.where(df["period_month"] <= df["fye_month"],
                               df["period_year"], df["period_year"] + 1)

    # 최초·정정 연결: 같은 기업·보고서유형·대상기간 묶음
    key = ["corp_code", "report_type", "period_year", "period_month"]
    df = df.sort_values(key + ["rcept_dt", "rcept_no"])
    orig = df[~df["is_amendment"]].groupby(key)["rcept_no"].first().rename("first_rcept_no")
    df = df.join(orig, on=key)
    df["is_first_filing"] = df["rcept_no"] == df["first_rcept_no"]
    df["no_original_found"] = df["first_rcept_no"].isna()
    g = df.groupby(key)["rcept_dt"]
    df["first_rcept_dt"] = df.groupby(key)["rcept_dt"].transform("min")
    df["last_rcept_dt"] = g.transform("max")
    df["n_filings"] = g.transform("size")
    df["n_originals"] = (~df["is_amendment"]).groupby([df[k] for k in key]).transform("sum")

    # 사용 가능일 = 접수일 다음 거래일 (시각 미제공 → 보수적 처리)
    if cal is not None:
        cal = cal.sort_values().unique()
        idx = np.searchsorted(cal, df["rcept_dt"].values, side="right")
        ok = idx < len(cal)
        df["available_date"] = pd.NaT
        df.loc[ok, "available_date"] = cal[idx[ok]]
        df["available_date_source"] = np.where(ok, "next_trading_day", "beyond_calendar")
    else:
        df["available_date"] = df["rcept_dt"] + pd.offsets.BDay(1)
        df["available_date_source"] = "next_weekday_approx"   # 공휴일 미반영
    df["rcept_dt_source"] = "actual"                           # API 접수일(시각 없음)

    # 종목코드: 공시 응답값 우선, 없으면 corpCode 마스터
    df = df.merge(corp, on="corp_code", how="left")
    df["stock_code"] = df["stock_code"].replace("", np.nan).fillna(df["stock_code_master"])
    df["stock_code"] = df["stock_code"].where(df["stock_code"].isna(),
                                              df["stock_code"].astype(str).str.zfill(6))
    df["market"] = df["corp_cls"].map({"Y": "KOSPI", "K": "KOSDAQ", "N": "KONEX", "E": "기타"})
    # corp_cls는 현재 기준일 수 있음 → 상장 여부는 KRX·KIND 상장/폐지 목록으로 최종 판정
    df["listed_candidate"] = df["corp_cls"].isin(["Y", "K"]) | df["stock_code"].notna()

    cols = ["corp_code", "stock_code", "corp_name", "market", "corp_cls",
            "bsns_year", "reprt_code", "report_type", "period_year", "period_month",
            "fye_month", "fye_assumed", "report_nm", "amend_tag", "is_amendment", "amend_may_change_numbers",
            "is_first_filing", "first_rcept_no", "rcept_no", "rcept_dt", "rcept_dt_source",
            "first_rcept_dt", "last_rcept_dt", "n_filings", "n_originals",
            "no_original_found", "available_date", "available_date_source", "listed_candidate", "flr_nm"]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True)


# ── 검증 (노트북 1-5 lineage 확장) ───────────────────────────────
def validate(df: pd.DataFrame) -> dict:
    first = df[df["is_first_filing"]]
    return {
        "rows": len(df),
        "corps": int(df["corp_code"].nunique()),
        "rcept_no_duplicates": int(df["rcept_no"].duplicated().sum()),
        "amendments": int(df["is_amendment"].sum()),
        "amendments_may_change_numbers": int(df["amend_may_change_numbers"].sum()),
        "listed_candidate_rows": int(df["listed_candidate"].sum()),
        "not_listed_candidate_rows": int((~df["listed_candidate"]).sum()),
        "groups_without_original": int(df.loc[df["no_original_found"], ["corp_code", "report_type",
                                       "period_year", "period_month"]].drop_duplicates().shape[0]),
        "groups_multiple_originals": int((first.groupby(["corp_code", "report_type", "period_year",
                                         "period_month"]).size() > 1).sum()),
        "report_type_unknown": int((df["report_type"] == "unknown").sum()),
        "period_parse_fail": int(df["period_year"].isna().sum()),
        "non_dec_fye_corps": int(df.loc[df["fye_month"] != 12, "corp_code"].nunique()),
        "fye_assumed_corps": int(df.loc[df["fye_assumed"], "corp_code"].nunique()),
        "stock_code_missing": int(df["stock_code"].isna().sum()),
        "available_date_beyond_calendar": int((df["available_date_source"] == "beyond_calendar").sum()),
        "missing_rate": df.isna().mean().round(4).to_dict(),
        "first_filings_by_year_market_type": (
            first[first["listed_candidate"]]
            .groupby(["bsns_year", "market", "report_type"], dropna=False).size()
            .rename("n").reset_index().astype({"bsns_year": "Int64"}).to_dict("records")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--start", default="20130101")          # 2014 분석 시작 직전 공시 포함
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y%m%d"))
    ap.add_argument("--raw-dir", default="data/raw/dart_disclosure")
    ap.add_argument("--out", default="data/processed/financial_disclosure_dates.parquet")
    ap.add_argument("--calendar", help="거래일 추출용 daily parquet")
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--corp-cls", default="", help="비우면 전체(권장). Y/K로 제한 시 상장폐지 기업 누락 가능")
    a = ap.parse_args()

    root = Path(a.root)
    raw = root / a.raw_dir
    (raw / "list").mkdir(parents=True, exist_ok=True)
    key = load_api_key(root)
    corp = load_corp_codes(raw, key)

    fails, rows, stopped = [], [], False
    jobs = [(b, e, a.corp_cls) for b, e in windows(a.start, a.end)]
    for i, (b, e, c) in enumerate(jobs, 1):
        try:
            r, cached = fetch_window(key, b, e, c, raw / "list")
            rows += r
            print(f"[{i}/{len(jobs)}] {b}-{e} {c}: {len(r)}건{' (cache)' if cached else ''}")
        except RateLimit as ex:
            print(f"[중단] 일일 호출 한도: {ex}. 내일 같은 명령으로 이어서 실행")
            fails.append({"bgn": b, "end": e, "corp_cls": c, "reason": f"rate_limit:{ex}"})
            stopped = True
            break
        except Exception as ex:
            fails.append({"bgn": b, "end": e, "corp_cls": c, "reason": str(ex)})
            print(f"[실패] {b}-{e} {c}: {ex}")
    pd.DataFrame(fails, columns=["bgn", "end", "corp_cls", "reason"]).to_csv(
        raw / "failures.csv", index=False, encoding="utf-8-sig")

    if stopped or fails:
        print(f"[미완료] 실패 구간 {len(fails)}개 → 재실행 시 성공 구간은 캐시 사용")
        if stopped:
            return

    cal = None
    if a.calendar:
        import pyarrow.parquet as pq
        names = pq.read_schema(root / a.calendar).names
        col = a.date_col if a.date_col in names else next(
            (c for c in ["date", "Date", "일자", "날짜", "기준일", "trade_date", "trd_dd"] if c in names), None)
        if col is None:
            sys.exit(f"[calendar] 날짜 컬럼을 찾지 못함. --date-col로 지정: {names}")
        print(f"[calendar] 날짜 컬럼 = {col}")
        d = pd.read_parquet(root / a.calendar, columns=[col])[col].drop_duplicates()
        if not pd.api.types.is_datetime64_any_dtype(d):
            d = pd.to_datetime(d.astype(str).str.replace(r"\D", "", regex=True).str[:8], format="%Y%m%d")
        cal = pd.DatetimeIndex(d.unique())
    df = build(rows, corp, cal)
    out = root / a.out
    if fails:                                    # 구간 누락이 있으면 최종 파일명으로 저장하지 않음
        out = out.with_name(out.stem + "_partial.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    rep = validate(df)
    rep["failed_windows"] = len(fails)
    (out.parent / "financial_disclosure_dates_validation.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items()
                      if k not in ("missing_rate", "first_filings_by_year_market_type")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
