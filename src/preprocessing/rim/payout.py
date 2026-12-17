"""RIM 입력용 배당성향·유보율(retention)·지속가능성장률 준비.

- 현금배당(16번, 금융위원회 주식배당정보)을 회계연도(FY)별 보통주 주당배당금(DPS)으로 집계함
- FY 순이익(지배주주 TTM, 연말 기준)과 결합해 배당성향·유보율을 월말 표본에 PIT로 붙임
- ROE는 다루지 않음. sustainable_growth()는 ROE 입력을 받는 순수 함수임
실행: python -m src.preprocessing.rim.payout
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PANEL_GLOB = (
    "data/processed/30_integrated_financial_features/opendart_statement_scope_final/"
    "*/year=*/valuation_pit_panel.parquet"
)
DIVIDENDS = "data/processed/16_corporate_actions/cash_dividends.parquet"
DISCLOSURE = "data/processed/financial_disclosure_dates.parquet"
ALOT_CACHE = "data/raw/31_rim_inputs/opendart_alot"
ALOT_URL = "https://opendart.fss.or.kr/api/alotMatter.json"
ALOT_FIRST_YEAR = 2015  # OpenDART 배당 API는 사업연도 2015 이후만 제공함(2013·2014 조회는 status 013)
FSC_EXTRACT = "data/raw/31_rim_inputs/fsc_dividends_2012_2013.parquet"
FSC_RANGE = (pd.Timestamp("2012-01-01"), pd.Timestamp("2013-12-31"))
OUT_DATA = "data/processed/31_rim_inputs"
OUT_TABLES = "outputs/31_rim_inputs/tables"
OUT_FIGURES = "outputs/31_rim_inputs/figures"

# 배당 API 배당기준일 조회 범위. 이 범위 밖 FY는 "배당 없음"과 "미수집"을 구분할 수 없음
API_START = pd.Timestamp("2014-01-01")
API_END = pd.Timestamp("2026-12-03")
POST_FYE_WINDOW_DAYS = 100  # 결산일 뒤 이 기간 안의 비분기말 기준일은 직전 FY 결산배당으로 봄
FALLBACK_REPORT_LAG_DAYS = 90  # 사업보고서 공시일을 모를 때 결산일 + 90일
POOL_YEARS = 3
STALE_MONTHS = 18  # 사업보고서 공시 주기상 정상 지연(약 15개월)을 넘는 FY는 사용하지 않음
PAYOUT_CAP = 1.0

PANEL_COLS = [
    "dt", "market", "code", "isin", "observed_eligible", "net_income_ttm", "roe_numerator",
    "net_income_ttm_currency", "period_end", "financial_available_on", "krx_listed_shares", "close", "per", "outstanding_common",
    "per_recovery_income_ttm_krw", "per_linked_period_end", "per_linked_financial_available_on",
]


# ---------------------------------------------------------------- 날짜 유틸
def _month_end(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)


def _is_quarter_end(ts: pd.Timestamp) -> bool:
    return ts.month in (3, 6, 9, 12) and ts == ts + pd.offsets.MonthEnd(0)


def fiscal_year_end_for_record_date(record_date, fye_month: int = 12) -> pd.Timestamp:
    """배당기준일이 귀속되는 회계연도 결산일.

    - 기준일 이후 처음 도래하는 결산일(결산배당 12-31, 중간·분기배당 3-31/6-30/9-30은 같은 FY)
    - 결산일 직후 POST_FYE_WINDOW_DAYS 이내이면서 분기말이 아닌 기준일(예: 2-28, 4-1)은
      기준일을 결산 후 정한 직전 FY 결산배당으로 처리함
    """
    r = pd.Timestamp(record_date).normalize()
    fye_month = int(fye_month)
    candidates = [_month_end(y, fye_month) for y in (r.year - 1, r.year, r.year + 1)]
    prev_fye = max(c for c in candidates if c < r) if any(c < r for c in candidates) else None
    next_fye = min(c for c in candidates if c >= r)
    if prev_fye is not None and (r - prev_fye).days <= POST_FYE_WINDOW_DAYS and not _is_quarter_end(r):
        return prev_fye
    return next_fye


def vectorized_fiscal_year_end(record_dates: pd.Series, fye_months: pd.Series) -> pd.Series:
    out = [fiscal_year_end_for_record_date(r, m) for r, m in zip(record_dates, fye_months.fillna(12))]
    return pd.Series(out, index=record_dates.index, dtype="datetime64[ns]")


# ---------------------------------------------------------------- 입력 적재
def load_panel(root: Path = ROOT) -> pd.DataFrame:
    files = sorted(glob.glob(str(root / PANEL_GLOB)))
    if not files:
        raise FileNotFoundError(PANEL_GLOB)
    frames = [pd.read_parquet(f, columns=PANEL_COLS) for f in files]
    panel = pd.concat(frames, ignore_index=True)
    panel["code"] = panel["code"].astype(str)
    return panel


def annual_reports(root: Path = ROOT) -> pd.DataFrame:
    """종목별 사업보고서 최초 공시 가능일과 결산월(fye_month)."""
    d = pd.read_parquet(root / DISCLOSURE)
    a = d[d.report_type == "annual"].dropna(subset=["stock_code", "period_year", "period_month"])
    a = a.assign(
        fye=[_month_end(int(y), int(m)) for y, m in zip(a.period_year, a.period_month)],
        available_date=pd.to_datetime(a.available_date),
    )
    # 정정공시는 최초 공시일을 사용함(정정 이전 값은 PIT 기준으로 이미 공개되어 있음)
    out = a.groupby(["stock_code", "fye"], as_index=False).agg(
        report_available_on=("available_date", "min"), fye_month=("period_month", "first"),
        corp_code=("corp_code", "first"), bsns_year=("bsns_year", "first"),
    )
    return out.rename(columns={"stock_code": "code"})


def firm_fye_months(reports: pd.DataFrame) -> pd.Series:
    return reports.groupby("code")["fye_month"].agg(lambda s: int(s.mode().iloc[0]))


def link_dividends(div: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """종목코드 결측 행을 패널 ISIN으로 연결. 통화가 원화가 아니거나 결측인 행은 제외 표시."""
    d = div.copy()
    isin_map = (
        panel.dropna(subset=["isin"]).drop_duplicates(["isin", "code"]).groupby("isin")["code"].agg(list)
    )
    unique_map = isin_map[isin_map.map(len) == 1].map(lambda x: x[0])
    d["code"] = d["stock_code"]
    miss = d["code"].isna()
    d.loc[miss, "code"] = d.loc[miss, "isin"].map(unique_map)
    d["link_status"] = np.where(~miss, "stock_code", np.where(d["code"].notna(), "isin_panel", "unlinked"))
    d["dps"] = pd.to_numeric(d["cash_dividend_per_share"], errors="coerce")
    d["record_date"] = pd.to_datetime(d["record_date"])
    d["usable"] = d["dps"].gt(0) & d["currency"].eq("KRW")
    return d


# ---------------------------------------------------------------- FY 집계
def _reassign_post_year_q1_records(d: pd.DataFrame) -> pd.DataFrame:
    """결산 후 첫 분기말(예: 12월 결산의 3-31) 기준일이 해당 FY의 유일한 기록이고 직전 FY에 기록이 없으면 직전 FY 결산배당으로 봄.

    최근 결산배당 기준일을 3-31로 두는 회사가 늘어, 단순 규칙은 직전 FY를 무배당으로 오분류함(OpenDART 대조로 확인)
    """
    d = d.copy()
    keys = d.groupby(["code", "share_class", "fye"]).size().rename("n")
    d = d.join(keys, on=["code", "share_class", "fye"])
    have = set(zip(d.code, d.share_class, d.fye))
    q1_end = d["fye"] - pd.DateOffset(years=1) + pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
    prev = d["fye"] - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)
    prev_empty = np.array([(c, sc, pf) not in have for c, sc, pf in zip(d.code, d.share_class, prev)])
    cand = ((d["n"] == 1) & (d["record_date"] == q1_end)).to_numpy() & prev_empty
    d.loc[cand, "fye"] = prev[cand]
    return d.drop(columns="n")


def aggregate_dividends(div: pd.DataFrame, fye_months: pd.Series, reports: pd.DataFrame,
                        panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """(code, FY 결산일, 주식종류)별 DPS 합계와 PIT 가능일.

    가능일 = max(사업보고서 최초 공시 가능일, 결산일 이후 기준일의 최대값).
    결산 후 기준일이 확정공시보다 늦으면 기준일까지 기다리는 보수적 규칙임
    """
    d = div[div.usable & div.code.notna()].copy()
    d["fye_month"] = d["code"].map(fye_months).fillna(12)
    d["fye"] = vectorized_fiscal_year_end(d["record_date"], d["fye_month"])
    d = _reassign_post_year_q1_records(d)
    d["post_fye_record"] = d["record_date"] > d["fye"]
    # 총배당금 = sum(기준일별 DPS x 기준일 직전 월말 주식수). 주식수는 유통주식수(자기주식 제외) 우선, 없으면 KRX 상장 보통주수
    if panel is not None:
        d["shares"], d["share_basis"] = shares_for_dividend(panel, d, "record_date")
    else:
        d["shares"], d["share_basis"] = np.nan, "none"
    d["total"] = d["dps"] * d["shares"]
    g = d.groupby(["code", "fye", "share_class"])
    agg = g.agg(
        dps=("dps", "sum"),
        dividend_total_krw=("total", lambda s: s.sum() if s.notna().all() else np.nan),
        n_records=("dps", "size"),
        last_record_date=("record_date", "max"),
        share_basis=("share_basis", lambda x: "none" if (x == "none").any()
                     else (x.iloc[0] if x.nunique() == 1 else "mixed")),
    ).reset_index()
    post = d[d.post_fye_record].groupby(["code", "fye", "share_class"])["record_date"].max().rename("post_fye_record_date")
    agg = agg.merge(post.reset_index(), on=["code", "fye", "share_class"], how="left")
    agg = agg.merge(reports[["code", "fye", "report_available_on"]], on=["code", "fye"], how="left")
    fallback = agg["fye"] + pd.Timedelta(days=FALLBACK_REPORT_LAG_DAYS)
    base = agg["report_available_on"].fillna(fallback)
    agg["available_on"] = pd.concat([base, agg["post_fye_record_date"]], axis=1).max(axis=1)
    return agg


def annual_net_income(panel: pd.DataFrame, fye_months: pd.Series) -> pd.DataFrame:
    """FY 결산 기준(period_end = 결산월) TTM 순이익. 지배주주 순이익(roe_numerator) 우선, 없으면 net_income_ttm."""
    p = panel.dropna(subset=["period_end"]).copy()
    p["fye_month"] = p["code"].map(fye_months).fillna(12)
    p = p[p["period_end"].dt.month == p["fye_month"]]
    p = p[p["net_income_ttm_currency"].isna() | (p["net_income_ttm_currency"] == "KRW")]
    p["ni"] = p["roe_numerator"].where(p["roe_numerator"].notna(), p["net_income_ttm"])
    p["ni_source"] = np.where(p["roe_numerator"].notna(), "controlling_ni_roe_numerator",
                              np.where(p["net_income_ttm"].notna(), "net_income_ttm", None))
    p["fye"] = p["period_end"] + pd.offsets.MonthEnd(0)
    p = p.sort_values(["code", "fye", "dt"])
    # EPS 대조용: 패널 PER(주가/TTM EPS)에서 역산한 결산 시점 TTM EPS. 순이익·주식수와 독립인 값은 아니며 정의 대조용
    p["eps_per"] = np.where(p["per"] > 0, p["close"] / p["per"], np.nan)
    p = p[p["ni"].notna() | p["eps_per"].notna()]
    first = p.groupby(["code", "fye"], as_index=False).first()  # 처음 관측된(최초 공시) 값만 사용
    first = first[["code", "fye", "ni", "ni_source", "eps_per", "financial_available_on"]]
    # 보충: PER 복구용 TTM 소득(per_recovery_income_ttm_krw). period_end가 비어 있는 초기 행(2014~2015)의 결산 순이익을 채움.
    # 지배/총 소득 구분이 확정되지 않았으므로 출처를 따로 표시하고 기본 값이 없는 FY에만 씀
    q = panel.dropna(subset=["per_recovery_income_ttm_krw", "per_linked_period_end"]).copy()
    q["fye_month"] = q["code"].map(fye_months).fillna(12)
    q = q[q["per_linked_period_end"].dt.month == q["fye_month"]]
    q["fye"] = q["per_linked_period_end"] + pd.offsets.MonthEnd(0)
    q = q.sort_values(["code", "fye", "dt"]).groupby(["code", "fye"], as_index=False).first()
    q = q.assign(ni=q["per_recovery_income_ttm_krw"], ni_source="per_recovery_income_ttm",
                 financial_available_on=q["per_linked_financial_available_on"], eps_per=np.nan)
    q = q[["code", "fye", "ni", "ni_source", "eps_per", "financial_available_on"]]
    merged = first.merge(q, on=["code", "fye"], how="outer", suffixes=("", "_q"))
    use_q = merged["ni"].isna() & merged["ni_q"].notna()
    for c in ["ni", "ni_source", "financial_available_on"]:
        merged.loc[use_q, c] = merged.loc[use_q, f"{c}_q"]
    merged["eps_per"] = merged["eps_per"].fillna(merged["eps_per_q"])
    return merged[["code", "fye", "ni", "ni_source", "eps_per", "financial_available_on"]].rename(
        columns={"financial_available_on": "ni_available_on"}
    )


def shares_at(panel: pd.DataFrame, keys: pd.DataFrame, date_col: str, tol_days: int = 45,
              value_col: str = "krx_listed_shares", forward_days: int = 0) -> pd.Series:
    """기준일 직전 월말 패널 값(주식수). 기본은 기준일 이전 값만 사용.

    forward_days>0이면 패널 시작(2014-01) 이전 기준일에 한해 기준일 이후 forward_days 안의 첫 값을 씀.
    주식수는 배당성향 분모 계산에만 쓰고, 해당 FY 배당성향은 사업보고서 공시일 이후에만 노출되므로 시점 누출이 없음
    """
    left = keys[["code", date_col]].dropna().reset_index().rename(columns={date_col: "_d"}).sort_values("_d")
    right = (panel[["code", "dt", value_col]].dropna().sort_values("dt")
             .rename(columns={"dt": "_d", value_col: "sh"}))
    left["_d"] = left["_d"].astype("datetime64[ns]")
    right["_d"] = right["_d"].astype("datetime64[ns]")
    m = pd.merge_asof(left, right, on="_d", by="code", direction="backward",
                      tolerance=pd.Timedelta(days=tol_days))
    res = m.set_index("index")["sh"].reindex(keys.index)
    if forward_days:
        pre = keys[date_col] < panel["dt"].min()
        need = res.isna() & pre
        if need.any():
            l2 = left[left["index"].isin(res.index[need])]
            m2 = pd.merge_asof(l2, right, on="_d", by="code", direction="forward",
                               tolerance=pd.Timedelta(days=forward_days))
            res = res.fillna(m2.set_index("index")["sh"].reindex(keys.index))
    return res


KRX_RAW = ROOT / "data/raw/05_data_collection/krx_api"
KRX_RAW_MAX_GAP_DAYS = 14  # 기준일 직전 KRX 거래일까지 최대 10거래일 내외


def krx_raw_listed_shares(start: pd.Timestamp, end: pd.Timestamp, root: Path = KRX_RAW) -> pd.DataFrame:
    """KRX 일별 시세 원자료(stk/ksq_bydd_trd)의 상장주식수(LIST_SHRS). 패널 시작 이전 기준일 전용."""
    rows = []
    for service in ("stk_bydd_trd", "ksq_bydd_trd"):
        for f in sorted((root / service).glob("*.json")):
            day = pd.Timestamp(f.stem)
            if not (start <= day <= end):
                continue
            for r in json.loads(f.read_text(encoding="utf-8")).get("OutBlock_1", []):
                shares = pd.to_numeric(str(r.get("LIST_SHRS", "")).replace(",", ""), errors="coerce")
                if shares and shares > 0:
                    rows.append((day, str(r["ISU_CD"]).zfill(6), float(shares)))
    return pd.DataFrame(rows, columns=["_d", "code", "sh"])


def shares_from_krx_raw(keys: pd.DataFrame, date_col: str, before: pd.Timestamp) -> pd.Series:
    """기준일 이하 마지막 KRX 거래일의 상장주식수(관측값). before 이전 기준일만 대상."""
    target = keys[keys[date_col].notna() & (keys[date_col] < before)]
    if target.empty:
        return pd.Series(np.nan, index=keys.index)
    lo = target[date_col].min() - pd.Timedelta(days=KRX_RAW_MAX_GAP_DAYS)
    raw = krx_raw_listed_shares(lo, target[date_col].max())
    if raw.empty:
        return pd.Series(np.nan, index=keys.index)
    left = target[["code", date_col]].reset_index().rename(columns={date_col: "_d"})
    left["_d"] = left["_d"].astype("datetime64[ns]")
    raw["_d"] = raw["_d"].astype("datetime64[ns]")
    m = pd.merge_asof(left.sort_values("_d"), raw.sort_values("_d"), on="_d", by="code", direction="backward",
                      tolerance=pd.Timedelta(days=KRX_RAW_MAX_GAP_DAYS))
    return m.set_index("index")["sh"].reindex(keys.index)


def shares_for_dividend(panel: pd.DataFrame, keys: pd.DataFrame, date_col: str):
    """배당 대상 주식수. 자기주식 제외 유통주식수(outstanding_common)를 우선하고, 없으면 상장주식수.

    상장주식수에는 자기주식이 포함되어 총배당금과 배당성향을 과대 추정함(자기주식은 배당을 받지 않음)
    패널 시작(2014-01) 이전 기준일은 기준일 직전 KRX 거래일의 상장주식수 관측값을 패널 이후 값보다 우선함
    """
    out = shares_at(panel, keys, date_col, tol_days=100, value_col="outstanding_common", forward_days=60)
    raw = shares_from_krx_raw(keys, date_col, panel["dt"].min())
    lst = shares_at(panel, keys, date_col, tol_days=45, forward_days=60)
    pre = keys[date_col] < panel["dt"].min()
    out = out.where(~pre | raw.isna())  # 패널 이전 기준일: 기준일 이후 유통주식수보다 기준일 관측값 우선
    basis = np.select([out.notna(), raw.notna(), lst.notna()],
                      ["outstanding_common", "krx_daily_raw_listed", "krx_listed_shares"], "none")
    return out.fillna(raw).fillna(lst), pd.Series(basis, index=keys.index)


# ---------------------------------------------------------------- FSC 주식배당정보 2012~2013 보강
def _fsc_key() -> str:
    """FSC_STOCK_ISSUANCE_API_KEY_2를 환경변수 또는 .env에서 읽음. 값은 출력·저장하지 않음."""
    import urllib.parse

    key = os.getenv("FSC_STOCK_ISSUANCE_API_KEY_2")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("FSC_STOCK_ISSUANCE_API_KEY_2="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit("FSC_STOCK_ISSUANCE_API_KEY_2가 필요함")
    return urllib.parse.unquote(key)


def collect_fsc_2012_2013(panel: pd.DataFrame, cache_dir: Path, root: Path = ROOT, size: int = 1000) -> int:
    """FSC 주식배당정보 스냅샷 전체 페이지를 받아 배당기준일 2012~2013 현금배당만 저장함. 반환: API 호출 수.

    수집 클래스(src.quality.stock_dividend_api.DividendAPI)를 수정 없이 재사용하며 키는 메모리에서만 주입함.
    페이지 캐시는 저장소 밖(cache_dir)에 두고, 저장소에는 키 없는 필터 결과만 남김. 규칙은 collect_corporate_actions와 동일
    (양수 보통주 현금 DPS, KRW, ISIN·단축코드 연결)
    """
    import math

    from src.preprocessing.collect_corporate_actions import domestic_short_code, parse_amount, parse_date, text
    from src.quality.stock_dividend_api import DividendAPI

    api = DividendAPI(cache_dir)
    api.key = _fsc_key()
    calls = 0
    first = api.page(1, 5)
    calls += 1
    anchor = str(first.rows[0]["basDt"])
    total = first.total
    pages = math.ceil(total / size)
    rows = []
    for n in range(1, pages + 1):
        done = (api.folder({"basDt": anchor}, size) / f"page_{n:05d}.json").is_file()
        page = api.page(n, size, basDt=anchor)
        calls += 0 if done else 1
        rows.extend(page.rows)
    isin_code = (panel.dropna(subset=["isin"]).drop_duplicates(["isin", "code"]).groupby("isin")["code"].agg(list))
    isin_code = isin_code[isin_code.map(len) == 1].map(lambda x: x[0])
    out = []
    for r in rows:
        amount, record = parse_amount(r["stckGenrDvdnAmt"]), parse_date(r["dvdnBasDt"])
        if amount is None or amount <= 0 or record is None:
            continue
        rec = pd.Timestamp(record)
        if not FSC_RANGE[0] <= rec <= FSC_RANGE[1]:
            continue
        if "무배당" in (text(r.get("stckDvdnRcdNm")) or ""):
            continue
        share_code = text(r.get("scrsItmsKcd"))
        share = {"0101": "common", "0201": "preferred"}.get(share_code) or (
            "preferred" if "우선" in (text(r.get("scrsItmsKcdNm")) or "") else "other_or_unknown")
        isin = text(r["isinCd"])
        code = isin_code.get(isin) or (domestic_short_code(isin) if share == "common" else None)
        out.append({
            "stock_code": code, "isin": isin, "company_name": text(r.get("stckIssuCmpyNm")),
            "issuer_id": text(r.get("crno")), "share_class": share, "cash_dividend_per_share": str(amount),
            "currency": "KRW" if isin and isin.startswith("KR") else None, "record_date": rec,
            "cash_payment_date": parse_date(r["cashDvdnPayDt"]), "reason_code": text(r.get("stckDvdnRcd")),
            "api_snapshot_date": anchor,
        })
    df = pd.DataFrame(out).drop_duplicates(["isin", "record_date", "share_class", "cash_dividend_per_share"])
    path = root / FSC_EXTRACT
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return calls


def load_fsc_extension(root: Path = ROOT) -> pd.DataFrame:
    path = root / FSC_EXTRACT
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_parquet(path)
    d["cash_dividend_per_share"] = d["cash_dividend_per_share"].astype(str)
    return d


# ---------------------------------------------------------------- OpenDART 배당 보고값
def _num(x):
    if x is None:
        return np.nan
    t = str(x).replace(",", "").strip()
    if t in ("", "-", "N/A"):
        return np.nan
    try:
        return float(t)
    except ValueError:
        return np.nan


def _dart_key() -> str:
    key = os.getenv("DART_API_KEY") or os.getenv("OPENDART_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("DART_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("DART_API_KEY가 환경변수 또는 .env에 필요함")
    return key


def collect_alot(pairs: pd.DataFrame, root: Path = ROOT, max_calls: int = 6000, pause: float = 0.12) -> int:
    """OpenDART alotMatter(배당에 관한 사항)를 (corp_code, bsns_year)별로 수집해 응답 본문만 저장함.

    인증키는 요청 파라미터로만 쓰고 저장·출력하지 않음(응답 JSON에 키가 없음). 이미 저장된 쌍은 건너뜀.
    반환: 실제 API 호출 수
    """
    import requests

    cache = root / ALOT_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    key = _dart_key()
    calls = 0
    sess = requests.Session()
    for corp, year in pairs[["corp_code", "bsns_year"]].drop_duplicates().itertuples(index=False):
        path = cache / f"{corp}_{int(year)}.json"
        if path.exists() or calls >= max_calls:
            continue
        for attempt in range(4):
            try:
                r = sess.get(ALOT_URL, params={"crtfc_key": key, "corp_code": corp, "bsns_year": int(year),
                                               "reprt_code": "11011"}, timeout=30)
                calls += 1
                body = r.json()
                break
            except Exception:  # noqa: BLE001 - 네트워크 오류는 재시도
                time.sleep(2 * (attempt + 1))
        else:
            continue
        if body.get("status") == "020":  # 일일 한도 초과
            break
        if body.get("status") in ("000", "013"):
            path.write_text(json.dumps({"status": body["status"], "list": body.get("list", [])},
                                       ensure_ascii=False), encoding="utf-8")
        time.sleep(pause)
    return calls


def load_alot(root: Path = ROOT) -> pd.DataFrame:
    """저장된 alotMatter 응답에서 당기(thstrm) 값만 추출. 전기·전전기 열은 교차검증용 prior_dps만 보존."""
    rows = []
    for f in sorted((root / ALOT_CACHE).glob("*.json")):
        corp, year = f.stem.split("_")
        body = json.loads(f.read_text(encoding="utf-8"))
        lst = body.get("list", [])
        base = {"corp_code": corp, "bsns_year": float(year), "alot_queried": True}
        if not lst:
            rows.append({**base, "alot_found": False})
            continue
        first = min(x["rcept_no"] for x in lst)  # 최초 공시 기준
        lst = [x for x in lst if x["rcept_no"] == first]
        dps = payout = ni = tot = np.nan
        dps_seen = False
        for x in lst:
            se = x["se"].replace(" ", "")
            if "주당현금배당금" in se and x.get("stock_knd") == "보통주":
                dps_seen = True
                dps = _num(x["thstrm"])
                dps = 0.0 if (x["thstrm"].strip() in ("-", "") ) else dps
            elif "현금배당성향" in se and (np.isnan(payout) or "연결" in se):
                payout = _num(x["thstrm"])
            elif "당기순이익" in se and "연결" in se:
                ni = _num(x["thstrm"])
            elif se.startswith("현금배당금총액"):
                tot = _num(x["thstrm"])
        rcept = pd.Timestamp(first[:8])
        rows.append({**base, "alot_found": True, "rcept_no_alot": first,
                     "dps_reported": dps if dps_seen else np.nan,
                     "payout_reported": payout / 100 if pd.notna(payout) else np.nan,
                     "reported_zero": bool(dps_seen and dps == 0),
                     "ni_reported_mkrw": ni, "dividend_total_reported_mkrw": tot,
                     "reported_available_on": rcept + pd.offsets.BDay(1)})
    return pd.DataFrame(rows)


def alot_query_pairs(fy_treated: pd.DataFrame, seed: int = 20260101, n_zero: int = 1200, n_paid: int = 400) -> pd.DataFrame:
    """조회 대상: 순이익 대체가 필요한 FY, 중간 공백 0배당 FY, 무배당·배당 검증 표본(2015 이후)."""
    f = fy_treated[(fy_treated.bsns_year >= ALOT_FIRST_YEAR) & (fy_treated.bsns_year <= API_END.year - 1)
                   & fy_treated.corp_code.notna()].copy()
    f = f.sort_values(["code", "fye"])
    paid = (f.dps > 0).astype(int)
    prev, nxt = paid.groupby(f.code).shift(1), paid.groupby(f.code).shift(-1)
    gap = (paid == 0) & (prev == 1) & (nxt == 1)
    need = f.payout_status.isin(["loss_making_paid", "paid_ni_missing", "unknown_ni_missing", "unknown_shares_missing"])
    cov = f[f.dividend_coverage == "api_covered"]
    zeros = cov[(cov.dps == 0) & ~gap.reindex(cov.index, fill_value=False)]
    paids = cov[(cov.dps > 0) & (cov.payout_status == "paid")]
    parts = [f[need | gap], zeros.sample(min(n_zero, len(zeros)), random_state=seed),
             paids.sample(min(n_paid, len(paids)), random_state=seed)]
    out = pd.concat(parts)[["corp_code", "bsns_year"]].drop_duplicates()
    out["bsns_year"] = out["bsns_year"].astype(int)
    return out


# ---------------------------------------------------------------- FY 표
FY_NI_SOURCE = "filing_facts_fy_ni"
FY_NI_PATH = "data/processed/31_rim_inputs/fy_net_income.parquet"
Q3_PATH = "data/processed/31_rim_inputs/earnings_2013q3.parquet"
Q3_FY_SOURCE = "dart_q3_2013_fy_prior"


def load_fy_net_income(root: Path = ROOT) -> pd.DataFrame | None:
    """공시 기반 FY 순이익(earnings_history.fiscal_year_table). 없으면 None."""
    path = root / FY_NI_PATH
    if not path.exists():
        return None
    t = pd.read_parquet(path)
    t["fye"] = pd.to_datetime(t["fy_end"]) + pd.offsets.MonthEnd(0)
    t["origin"] = t["origin"].fillna("filing_facts")
    q3p = root / Q3_PATH
    if q3p.exists():  # 2013년 3분기 보고서 비교 열의 FY2012 순이익(2013-11 공시). 2014-01~03 직전 FY 순이익 공백을 메움
        q = pd.read_parquet(q3p).dropna(subset=["fy_net_income_prior"])
        q = pd.DataFrame({
            "corp_code": q["corp_code"], "code": q["code"], "fy_net_income": q["fy_net_income_prior"], "basis": q["basis"],
            "origin": Q3_FY_SOURCE, "available_on": pd.to_datetime(q["fy_prior_available_on"]), "rcept_no": q["fy_rcept_no"],
            "fye": (pd.to_datetime(q["period_end"]) - pd.DateOffset(months=9)) + pd.offsets.MonthEnd(0)})
        q["fy_end"] = q["fye"]
        t = pd.concat([t, q], ignore_index=True).sort_values(["code", "fye", "available_on"]).drop_duplicates(["code", "fye"])
    return t


def fill_ni_from_filings(ni: pd.DataFrame, fy_ni: pd.DataFrame | None, fye_months: pd.Series) -> pd.DataFrame:
    """FY 표에서 순이익이 비어 있는 (code, fye)에만 공시 FY 순이익을 채움. 새 FY 키는 만들지 않음.

    결산월이 기업의 결산월과 다른 행(단기 사업연도 등)은 쓰지 않음. 가능일은 해당 공시의 available_on.
    """
    if fy_ni is None or not len(fy_ni):
        return ni
    t = fy_ni[fy_ni["fye"].dt.month == fy_ni["code"].map(fye_months).fillna(12)]
    t = t[["code", "fye", "fy_net_income", "available_on", "origin"]].rename(columns={"fy_net_income": "ni_f", "available_on": "avail_f"})
    m = ni.merge(t, on=["code", "fye"], how="left")
    use = m["ni"].isna() & m["ni_f"].notna()
    m.loc[use, "ni"] = m.loc[use, "ni_f"]
    m.loc[use, "ni_source"] = np.where(m.loc[use, "origin"] == Q3_FY_SOURCE, Q3_FY_SOURCE, FY_NI_SOURCE)
    m.loc[use, "ni_available_on"] = pd.to_datetime(m.loc[use, "avail_f"])
    return m.drop(columns=["ni_f", "avail_f", "origin"])


def build_fy_table(panel: pd.DataFrame, div: pd.DataFrame, reports: pd.DataFrame,
                   alot: pd.DataFrame | None = None, fy_ni: pd.DataFrame | None = None) -> pd.DataFrame:
    fye_months = firm_fye_months(reports)
    agg = aggregate_dividends(div, fye_months, reports, panel)
    common = agg[agg.share_class == "common"].drop(columns="share_class")
    pref = agg[agg.share_class == "preferred"][["code", "fye", "dps"]].rename(columns={"dps": "dps_preferred_krw"})
    ni = annual_net_income(panel, fye_months)

    # FY 후보: 사업보고서가 확인된 FY, 배당이 있는 FY, 순이익이 있는 FY의 합집합
    keys = pd.concat([reports[["code", "fye"]], common[["code", "fye"]], ni[["code", "fye"]]]).drop_duplicates()
    fy = keys.merge(reports[["code", "fye", "report_available_on", "corp_code", "bsns_year"]], on=["code", "fye"], how="left")
    fy = fy.merge(common.drop(columns="report_available_on"), on=["code", "fye"], how="left")
    fy = fy.merge(pref, on=["code", "fye"], how="left").merge(ni, on=["code", "fye"], how="left")
    fy["fye_month"] = fy["code"].map(fye_months).fillna(12)
    fy = fill_ni_from_filings(fy, fy_ni, fye_months)

    fy["has_dividend_record"] = fy["dps"].notna()
    fy["dps"] = fy["dps"].fillna(0.0)
    fy["report_known"] = fy["report_available_on"].notna()
    fallback = fy["fye"] + pd.Timedelta(days=FALLBACK_REPORT_LAG_DAYS)
    fy["annual_known_on"] = fy["report_available_on"].fillna(fy["ni_available_on"]).fillna(fallback)
    fy["available_on"] = fy["available_on"].fillna(fy["annual_known_on"])
    # NI는 최초 공시 가능일 이후에만 쓰므로 FY 가능일은 NI 가능일 이상이어야 함
    fy["available_on"] = pd.concat([fy["available_on"], fy["ni_available_on"]], axis=1).max(axis=1)
    if alot is not None and len(alot):
        fy["bsns_year"] = pd.to_numeric(fy["bsns_year"], errors="coerce")
        fy = fy.merge(alot, on=["corp_code", "bsns_year"], how="left")
        known = fy["reported_available_on"].notna()
        fy.loc[known, "available_on"] = fy.loc[known, ["available_on", "reported_available_on"]].max(axis=1)
    fy["dividend_total_krw"] = np.where(fy["has_dividend_record"], fy["dividend_total_krw"], 0.0)
    fy["eps_krw"] = fy["eps_per"]

    # 배당 없음 vs 미수집: 수집 범위 안 FY(기준일이 API 범위에 완전히 포함)이고 종목코드가 연결된 경우만 0 확정
    # FY의 가장 이른 분기 기준일(결산일 - 9개월)이 API 시작일 이후이고 결산일이 API 종료일 이전이어야 함
    in_range = (fy["fye"] - pd.DateOffset(months=9) >= API_START) & (fy["fye"] <= API_END)
    fy["dividend_coverage"] = np.where(in_range, "api_covered", "outside_api_range")
    fy["payout_raw_total"] = np.where(fy.ni > 0, fy.dividend_total_krw / fy.ni, np.nan)
    fy["payout_raw_dps_eps"] = np.where(fy.eps_krw > 0, fy.dps / fy.eps_krw, np.nan)
    fy["shares_fye_krx"] = shares_at(panel, fy.assign(_k=fy["fye"]), "_k")
    return fy.sort_values(["code", "fye"]).reset_index(drop=True)


# ---------------------------------------------------------------- 처리 규칙
def treat_payout(dps, ni, dividend_total, covered: bool, pooled_ratio=np.nan, cap: float = PAYOUT_CAP,
                 reported=np.nan, reported_zero=False, reported_dps=np.nan, eps_ratio=np.nan):
    """단일 FY 배당성향 처리. 반환: (status, raw, treated, source, substituted, method).

    - raw: 실제 계산값(총배당금/NI). NI>0이고 주식수가 있을 때만 정의됨. 대체값과 섞지 않음
    - substituted: raw를 쓸 수 없을 때의 대체값(OpenDART 보고 성향 > 3개년 합계 > 상한 1)
    - treated: raw가 있으면 [0, cap] winsorise한 raw, 없으면 clip한 substituted
    - 수집 범위 밖: unknown_outside_api_range
    - 배당 없음(DPS=0): treated=0. OpenDART 보고값이 0이면 확정(opendart_reported_zero), API 부재만이면 약한 근거(api_absent_zero)
    - API에 배당이 없는데 OpenDART 보고 DPS>0이면 API 누락으로 보고 보고 성향을 사용(paid_dart_only)
    """
    nan = np.nan
    clipv = lambda v: float(np.clip(v, 0, cap))  # noqa: E731
    api_zero = dps == 0 or pd.isna(dps)
    overturned = api_zero and pd.notna(reported_dps) and reported_dps > 0
    if not covered and not overturned:
        return "unknown_outside_api_range", nan, nan, "none", nan, "none"
    if api_zero and not overturned:
        src = "opendart_reported_zero" if reported_zero else "api_absent_zero"
        status = "loss_making_zero" if (pd.notna(ni) and ni <= 0) else "zero_dividend"
        raw = 0.0 if (pd.notna(ni) and ni > 0) else nan
        return status, raw, 0.0, src, 0.0, "zero_dividend"
    ni_ok = pd.notna(ni)
    if overturned:
        status, raw = "paid_dart_only", nan
    elif ni_ok and ni > 0:
        raw = dividend_total / ni if pd.notna(dividend_total) else nan
        if pd.notna(raw):
            return "paid", float(raw), clipv(raw), "own_fy", nan, "computed"
        status = "unknown_shares_missing"
    else:
        raw = nan
        status = "loss_making_paid" if ni_ok else "paid_ni_missing"
    # raw를 쓸 수 없음: 대체값 선택
    if pd.notna(reported):
        return status, raw, clipv(reported), "opendart_alot_reported", clipv(reported), "reported_substitute"
    if pd.notna(eps_ratio) and not (ni_ok and ni <= 0):
        return status, raw, clipv(eps_ratio), "dps_over_eps_per", clipv(eps_ratio), "dps_eps_substitute"
    if pd.notna(pooled_ratio):
        return status, raw, clipv(pooled_ratio), "pooled_3y", clipv(pooled_ratio), "pooled_3y_substitute"
    if status == "loss_making_paid":
        return status, raw, cap, "capped_loss", cap, "capped_loss_substitute"
    return ("unknown_ni_missing" if status == "paid_ni_missing" else status), raw, nan, "none", nan, "none"


def sustainable_growth(roe, retention, cap=None):
    """지속가능성장률 g = ROE x b. cap(예: 무위험이자율·장기 명목 GDP 성장률)으로 상한을 둠.

    ROE 또는 retention이 결측이면 NaN. cap은 스칼라 또는 Series. 정상성장 RIM은 g < Ke가 필요하므로
    호출 측에서 g를 Ke와 비교해야 하며, 여기서는 cap만 적용함
    """
    g = np.asarray(roe, dtype="float64") * np.asarray(retention, dtype="float64")
    if cap is not None:
        g = np.where(np.isnan(g), np.nan, np.minimum(g, np.asarray(cap, dtype="float64")))
    return pd.Series(g, index=getattr(roe, "index", None)) if hasattr(roe, "index") else g


def pooled_payout(fy: pd.DataFrame, years: int = POOL_YEARS) -> pd.Series:
    """FY별 최근 years개 FY 배당총액 합 / 순이익 합. 두 값이 모두 있는 FY만 사용, 합계 NI<=0이면 NaN."""
    both = fy[["code", "fye", "dividend_total_krw", "ni"]].copy()
    ok = both.dividend_total_krw.notna() & both.ni.notna()
    both["div_ok"] = both.dividend_total_krw.where(ok)
    both["ni_ok"] = both.ni.where(ok)
    g = both.groupby("code")
    div_sum = g["div_ok"].transform(lambda s: s.rolling(years, min_periods=1).sum())
    ni_sum = g["ni_ok"].transform(lambda s: s.rolling(years, min_periods=1).sum())
    return pd.Series(np.where(ni_sum > 0, div_sum / ni_sum, np.nan), index=fy.index)


def treat_fy_table(fy: pd.DataFrame) -> pd.DataFrame:
    fy = fy.copy()
    fy["payout_pooled_3y"] = pooled_payout(fy)
    for c in ["payout_reported", "dps_reported", "reported_zero", "reported_available_on"]:
        if c not in fy:
            fy[c] = np.nan if c != "reported_zero" else False
    fy["reported_zero"] = fy["reported_zero"].fillna(False).astype(bool)  # 조회하지 않은 FY는 확인 안 됨
    covered = (fy["dividend_coverage"] == "api_covered").to_numpy()
    res = [
        treat_payout(dps, ni, tot, cov, pool, reported=rep, reported_zero=bool(rz), reported_dps=rd, eps_ratio=er)
        for dps, ni, tot, cov, pool, rep, rz, rd, er in zip(
            fy.dps, fy.ni, fy.dividend_total_krw, covered, fy.payout_pooled_3y,
            fy.payout_reported, fy.reported_zero, fy.dps_reported, fy.payout_raw_dps_eps)
    ]
    fy[["payout_status", "payout_raw", "payout_treated", "payout_source", "payout_substituted", "payout_method"]] = (
        pd.DataFrame(res, index=fy.index))
    fy["retention_treated"] = 1.0 - fy["payout_treated"]
    # 공시 FY 순이익으로 계산한 배당성향은 출처를 따로 표시함
    if "ni_source" in fy:
        for src in (FY_NI_SOURCE, Q3_FY_SOURCE):
            fy.loc[(fy["payout_source"] == "own_fy") & (fy["ni_source"] == src), "payout_source"] = src
    return fy


# ---------------------------------------------------------------- 월별 PIT 결합
def attach_monthly(sample: pd.DataFrame, fy: pd.DataFrame) -> pd.DataFrame:
    """각 (dt, code)에 dt 시점에 배당·순이익이 모두 공개된 가장 최근 FY를 붙임.

    FY 가능일 = max(배당 가능일, 사업보고서 공시 가능일, NI 가능일). 이 날짜 이전 dt에는 해당 FY를 쓰지 않음
    """
    f = fy.copy()
    f["fy_available_on"] = f["available_on"]
    f["fy_available_on"] = f["fy_available_on"].astype("datetime64[ns]")
    f = f.sort_values("fy_available_on")
    left = sample.assign(dt=sample["dt"].astype("datetime64[ns]")).sort_values("dt")
    m = pd.merge_asof(left, f, left_on="dt", right_on="fy_available_on", by="code", direction="backward")
    return m


def build_monthly(sample: pd.DataFrame, fy_treated: pd.DataFrame) -> pd.DataFrame:
    m = attach_monthly(sample, fy_treated)
    # 월 단위에서 확정 불가 사유 구분
    stale = m["fye"].notna() & (m["fye"] < m["dt"] - pd.DateOffset(months=STALE_MONTHS))
    no_fy = m["fye"].isna() | stale
    status = m["payout_status"].copy()
    status[m["fye"].isna()] = "unknown_no_fiscal_year"
    status[stale] = "unknown_stale_fiscal_year"
    unknown = status.str.startswith("unknown")
    m.loc[no_fy, ["fye", "dps"]] = np.nan
    m["dps"] = np.where((m["dps"] == 0) & (m["dps_reported"] > 0), m["dps_reported"], m["dps"])
    for c in ["payout_reported", "payout_substituted", "dps_reported", "dps_preferred_krw", "ni", "ni_source", "eps_krw", "dividend_total_krw", "payout_raw",
              "payout_raw_dps_eps", "payout_pooled_3y", "payout_treated", "retention_treated"]:
        m.loc[no_fy, c] = np.nan if c != "ni_source" else None
    out = pd.DataFrame({
        "dt": m["dt"], "market": m["market"], "code": m["code"],
        "fiscal_year_used": m["fye"].dt.year.astype("Float64"),
        "fiscal_year_end": m["fye"],
        "dps_krw": m["dps"].where(~unknown),
        "dps_preferred_krw": m["dps_preferred_krw"],
        "net_income_krw": m["ni"],
        "net_income_source": m["ni_source"],
        "eps_krw": m["eps_krw"],
        "dividend_total_krw": m["dividend_total_krw"],
        "payout_raw": m["payout_raw"],
        "payout_reported": m["payout_reported"],
        "payout_substituted": m["payout_substituted"],
        "payout_method": m["payout_method"].where(~no_fy, "none"),
        "share_basis": m["share_basis"].where(~no_fy),
        "payout_raw_dps_eps": m["payout_raw_dps_eps"],
        "payout_pooled_3y": m["payout_pooled_3y"],
        "payout_treated": m["payout_treated"],
        "retention_treated": m["retention_treated"],
        "payout_status": status,
        "payout_source": m["payout_source"].where(~no_fy, "none"),
        "available_on": m["fy_available_on"].where(~no_fy),
    })
    return out.sort_values(["dt", "market", "code"]).reset_index(drop=True)


# ---------------------------------------------------------------- 점검 표
def coverage_tables(monthly: pd.DataFrame) -> pd.DataFrame:
    m = monthly.assign(year=monthly.dt.dt.year, missing=monthly.retention_treated.isna())
    rows = []

    def add(check, scope, g):
        rows.append({"check": check, "scope": scope, "n": len(g), "value": float(g.missing.mean()),
                     "metric": "retention_missing_rate"})

    add("retention_missing", "all", m)
    for k, g in m.groupby("market"):
        add("retention_missing", f"market={k}", g)
    for k, g in m.groupby("year"):
        add("retention_missing", f"year={k}", g)
    for (mk, y), g in m.groupby(["market", "year"]):
        add("retention_missing", f"market={mk}|year={y}", g)
    for k, n in m.payout_status.value_counts().items():
        rows.append({"check": "status_count", "scope": f"status={k}", "n": int(n),
                     "value": float(n / len(m)), "metric": "share_of_rows"})
    for k, n in m[m.missing].payout_status.value_counts().items():
        rows.append({"check": "missing_cause", "scope": f"status={k}", "n": int(n),
                     "value": float(n / m.missing.sum()), "metric": "share_of_missing"})
    return pd.DataFrame(rows)


def distribution_table(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["payout_treated", "retention_treated", "payout_raw"]:
        for mk, g in [("ALL", monthly)] + list(monthly.groupby("market")):
            s = g[col].dropna()
            if s.empty:
                continue
            rows.append({"check": "distribution", "scope": f"{col}|market={mk}", "n": int(len(s)),
                         "p10": s.quantile(.1), "median": s.median(), "p90": s.quantile(.9),
                         "mean": s.mean(), "p01": s.quantile(.01), "p99": s.quantile(.99)})
    return pd.DataFrame(rows)


def validation_table(fy: pd.DataFrame, div: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(check, scope, value, n=np.nan, note=""):
        rows.append({"check": check, "scope": scope, "value": value, "n": n, "note": note})

    add("dividend_link", "rows_total", len(div))
    for k, n in div.link_status.value_counts().items():
        add("dividend_link", k, int(n), int(n))
    add("dividend_link", "common_unlinked", int(((div.link_status == "unlinked") & (div.share_class == "common")).sum()))
    add("dividend_link", "unusable_currency_or_amount", int((~div.usable).sum()))
    cov = fy[(fy.dividend_coverage == "api_covered") & fy.report_known]
    for y, g in cov.groupby(cov.fye.dt.year):
        add("paying_firm_share", f"fy={y}", float((g.dps > 0).mean()), len(g), "api_covered 사업보고서 확인 FY")
    both = fy[fy.payout_raw_total.notna() & fy.payout_raw_dps_eps.notna() & (fy.payout_raw_total > 0)]
    if len(both):
        rel = (both.payout_raw_total / both.payout_raw_dps_eps - 1).abs()
        add("definition_compare", "total_vs_dps_eps_median_abs_rel_diff", float(rel.median()), len(both))
        add("definition_compare", "total_vs_dps_eps_p90_abs_rel_diff", float(rel.quantile(.9)), len(both))
        add("definition_compare", "corr", float(both.payout_raw_total.corr(both.payout_raw_dps_eps, method="spearman")), len(both))
    # 중간에 비어 있는 FY(전후 FY 배당 있음, 해당 FY 없음)는 수집 누락 후보
    f = fy[(fy.dividend_coverage == "api_covered")].sort_values(["code", "fye"])
    paid = (f.dps > 0).astype(int)
    prev = paid.groupby(f.code).shift(1)
    nxt = paid.groupby(f.code).shift(-1)
    gap = ((paid == 0) & (prev == 1) & (nxt == 1))
    add("gap_check", "zero_between_two_paid_fy", int(gap.sum()), int(((paid == 0) & prev.notna() & nxt.notna()).sum()),
        "수집 누락 가능 FY(관찰 사실. 원인 미확정)")
    add("loss_treatment", "paid_with_nonpositive_ni_fy", int((fy.payout_status == "loss_making_paid").sum()))
    add("winsorise", "own_fy_payout_capped_at_1", int((fy.payout_raw > PAYOUT_CAP).sum()), int(fy.payout_raw.notna().sum()))
    return pd.DataFrame(rows)


def alot_validation(fy: pd.DataFrame, n_calls: int, n_cached: int) -> pd.DataFrame:
    rows = []

    def add(check, scope, value, n=np.nan, note=""):
        rows.append({"check": check, "scope": scope, "value": value, "n": n, "note": note})

    add("opendart_alot", "calls_this_run", n_calls)
    add("opendart_alot", "cached_responses_total", n_cached)
    if "alot_found" not in fy:
        return pd.DataFrame(rows)
    q = fy[fy.alot_queried.fillna(False).astype(bool)]
    add("opendart_alot", "queried_fy", len(q))
    add("opendart_alot", "found_report", int(q.alot_found.fillna(False).astype(bool).sum()), len(q))
    f = q[q.alot_found.fillna(False).astype(bool)]
    # 0배당 확인: API 부재 0배당 FY를 DART 보고 DPS와 대조
    z = f[(f.dividend_coverage == "api_covered") & (f.dps == 0)]
    add("zero_confirmation", "api_zero_fy_with_dart", len(z))
    add("zero_confirmation", "confirmed_by_dart_zero", int((z.dps_reported == 0).sum()), len(z))
    add("zero_confirmation", "overturned_by_dart_positive", int((z.dps_reported > 0).sum()), len(z),
        "API에는 없고 OpenDART는 양의 DPS 보고")
    add("zero_confirmation", "dart_dps_not_reported", int(z.dps_reported.isna().sum()), len(z))
    fy2 = fy.sort_values(["code", "fye"])
    paid = (fy2.dps > 0).astype(int)
    gap = ((paid == 0) & (paid.groupby(fy2.code).shift(1) == 1) & (paid.groupby(fy2.code).shift(-1) == 1)
           & (fy2.dividend_coverage == "api_covered"))
    g = fy2[gap & fy2.alot_found.fillna(False).astype(bool)]
    add("gap_zero_check", "gap_fy_total", int(gap.sum()))
    add("gap_zero_check", "gap_fy_with_dart", len(g))
    add("gap_zero_check", "gap_confirmed_zero", int((g.dps_reported == 0).sum()), len(g))
    add("gap_zero_check", "gap_overturned_positive", int((g.dps_reported > 0).sum()), len(g))
    # 배당 DPS 일치: API vs DART (같은 FY)
    p = f[(f.dps > 0) & (f.dps_reported > 0)]
    if len(p):
        rel = (p.dps / p.dps_reported - 1).abs()
        add("dps_agreement", "api_vs_dart_within_1pct", float((rel < 0.01).mean()), len(p))
    # 계산 성향 vs 보고 성향
    b = f[f.payout_raw.notna() & f.payout_reported.notna() & (f.dps > 0)]
    if len(b):
        add("payout_agreement", "computed_vs_reported_spearman", float(b.payout_raw.corr(b.payout_reported, method="spearman")), len(b))
        add("payout_agreement", "median_abs_diff", float((b.payout_raw - b.payout_reported).abs().median()), len(b))
        add("payout_agreement", "within_10pp_share", float(((b.payout_raw - b.payout_reported).abs() < 0.10).mean()), len(b),
            "순이익 정의(지배/연결)와 주식수 차이로 불일치 가능")
    # 적자 기업 대체값 비교
    l = fy[fy.payout_status == "loss_making_paid"]
    add("loss_substitution", "loss_making_paid_fy", len(l))
    for k, n in l.payout_method.value_counts().items():
        add("loss_substitution", f"method={k}", int(n), len(l))
    both = l[l.payout_reported.notna() & l.payout_pooled_3y.notna()]
    if len(both):
        add("loss_substitution", "reported_vs_pooled3y_median_abs_diff",
            float((both.payout_reported.clip(0, 1) - both.payout_pooled_3y.clip(0, 1)).abs().median()), len(both))
    capped = l[(l.payout_method == "capped_loss_substitute")]
    add("loss_substitution", "reported_available_where_pooled_missing",
        int(l[l.payout_pooled_3y.isna()].payout_reported.notna().sum()), int(l.payout_pooled_3y.isna().sum()))
    return pd.DataFrame(rows)


def source_coverage(monthly: pd.DataFrame) -> pd.DataFrame:
    m = monthly.assign(year=monthly.dt.dt.year)
    t = m.groupby(["year", "payout_source"]).size().rename("n").reset_index()
    t["value"] = t.n / t.groupby("year").n.transform("sum")
    return pd.DataFrame({"check": "source_share_by_year", "scope": "year=" + t.year.astype(str) + "|source=" + t.payout_source,
                         "n": t.n, "value": t.value, "metric": "share_of_rows"})


def make_figure(monthly: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = monthly.assign(year=monthly.dt.dt.year)
    t = (m.groupby(["year", "payout_status"]).size().unstack(fill_value=0))
    t = t.div(t.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    t.plot(kind="bar", stacked=True, ax=ax, width=0.85, colormap="tab20")
    ax.set_ylabel("share of rows")
    ax.set_xlabel("year")
    ax.set_title("payout_status by year")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 실행
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--collect-alot", action="store_true", help="OpenDART alotMatter 대상 FY를 수집(키는 .env/환경변수)")
    ap.add_argument("--max-calls", type=int, default=6000)
    ap.add_argument("--collect-fsc", action="store_true", help="FSC 배당정보 2012~2013 추출을 새로 수집")
    ap.add_argument("--fsc-cache", default=os.environ.get("TEMP", ".") + "/fsc_dividend_cache")
    args = ap.parse_args(argv)
    root = Path(args.root)

    panel = load_panel(root)
    sample = panel[panel.observed_eligible == True][["dt", "market", "code"]].copy()  # noqa: E712
    reports = annual_reports(root)
    raw_div = pd.read_parquet(root / DIVIDENDS)
    fsc_calls = 0
    if args.collect_fsc:
        fsc_calls = collect_fsc_2012_2013(panel, Path(args.fsc_cache), root)
    ext = load_fsc_extension(root)
    global API_START
    if len(ext):
        API_START = FSC_RANGE[0]  # 2012-01-01부터 배당기준일 수집 범위로 확장됨
        raw_div = pd.concat([raw_div, ext[ext.record_date < pd.Timestamp("2014-01-01")]], ignore_index=True)
    div = link_dividends(raw_div, panel)
    fy_ni = load_fy_net_income(root)
    fy = treat_fy_table(build_fy_table(panel, div, reports, fy_ni=fy_ni))
    n_calls = 0
    if args.collect_alot:
        n_calls = collect_alot(alot_query_pairs(fy), root, max_calls=args.max_calls)
    alot = load_alot(root)
    if len(alot):
        fy = treat_fy_table(build_fy_table(panel, div, reports, alot, fy_ni=fy_ni))
    monthly = build_monthly(sample, fy)
    assert len(monthly) == len(sample) and not monthly.duplicated(["dt", "market", "code"]).any()
    assert (monthly.available_on.dropna() <= monthly.dt[monthly.available_on.notna()]).all()

    out = root / OUT_DATA
    out.mkdir(parents=True, exist_ok=True)
    monthly.to_parquet(out / "payout_monthly.parquet", index=False)
    cols = ["code", "fye", "dps", "dps_preferred_krw", "dividend_total_krw", "ni", "ni_source", "eps_krw",
            "payout_raw", "payout_raw_dps_eps", "payout_pooled_3y", "payout_treated", "retention_treated",
            "payout_status", "payout_source", "dividend_coverage", "available_on", "n_records",
            "payout_reported", "payout_substituted", "payout_method", "dps_reported", "share_basis"]
    fy[[c for c in cols if c in fy]].to_parquet(out / "payout_annual.parquet", index=False)

    tdir = root / OUT_TABLES
    tdir.mkdir(parents=True, exist_ok=True)
    pd.concat([coverage_tables(monthly), source_coverage(monthly)]).to_csv(tdir / "payout_coverage.csv", index=False, encoding="utf-8-sig")
    distribution_table(monthly).to_csv(tdir / "payout_distribution.csv", index=False, encoding="utf-8-sig")
    n_cached = len(list((root / ALOT_CACHE).glob("*.json"))) if (root / ALOT_CACHE).exists() else 0
    pd.concat([validation_table(fy, div, monthly), alot_validation(fy, n_calls, n_cached)]).to_csv(tdir / "payout_validation.csv", index=False, encoding="utf-8-sig")
    make_figure(monthly, root / OUT_FIGURES / "payout_status_by_year.png")
    manifest = {"alot_calls": n_calls, "fsc_calls": fsc_calls, "rows": len(monthly), "retention_missing_rate": float(monthly.retention_treated.isna().mean())}
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
