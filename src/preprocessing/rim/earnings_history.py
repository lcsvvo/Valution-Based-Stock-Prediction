"""공시 기반 기업별 순이익 이력(PIT)과 TTM 순이익.

- 원천: data/processed/filing_and_valuation/10_filing_financials/filing_facts_full.parquet (amount는 원 단위, precision_unit은 반올림 단위)
- 보고서(rcept_no)마다 한 행. available_on은 원천 available_date(공시 다음 거래일)이며 정정공시는 자기 접수일 이후에만 반영됨
- 연간 FY 순이익: 사업보고서 당기 값. 지배주주(parent_net_income, 연결) 우선, 없으면 별도(separate_net_income)
- TTM = FY(직전 연도) + YTD(당기) - YTD(전년 동기). 세 값 모두 같은 보고서·같은 기준(basis)에서 가져옴(비교 열은 당기 값과 함께 공시됨)
  같은 보고서에 직전 FY 비교 열이 없으면 이전에 공시된 사업보고서(available_on 이하)의 FY 값을 씀(`fy_source`에 기록)
- 사업보고서의 TTM은 FY 값 자체
실행: python -m src.preprocessing.rim.earnings_history
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FACTS = "data/processed/filing_and_valuation/10_filing_financials/filing_facts_full.parquet"
OUT_DATA = "data/processed/31_rim_inputs"
OUT_TABLES = "outputs/31_rim_inputs/tables"
PANEL_GLOB = "data/processed/30_integrated_financial_features/opendart_statement_scope_final/*/year=*/valuation_pit_panel.parquet"

BASES = (("parent_net_income", "CFS"), ("separate_net_income", "OFS"))  # 우선순위 순서
BASIS_NAME = {"parent_net_income": "consolidated_parent", "separate_net_income": "separate"}
ANNUAL_CODE = "11011"
MIN_FY_DAYS = 300  # 연간 기간으로 인정하는 최소 일수(첫 해 단기 사업연도 제외)
TOL_DAYS = 5  # 전년 동기 날짜 일치 허용(윤년·말일 차이)
Q3_SOURCE = "dart_q3_2013"
FACTS_SOURCE = "filing_facts_full"
MAX_AGE_DAYS = 548  # 기준일 대비 결산일이 이보다 오래된 TTM은 쓰지 않음(약 18개월)


# --------------------------------------------------------------------------- 적재
def load_net_income_facts(root: Path = ROOT) -> pd.DataFrame:
    cols = ["ticker", "corp_code", "rcept_no", "available_date", "correction_tag", "report_code", "report_period_end",
            "fiscal_start", "fs_div", "metric", "start", "end", "currency", "amount", "period_role"]
    f = pd.read_parquet(root / FACTS, columns=cols, filters=[("metric", "in", [b[0] for b in BASES])])
    f = f[f["currency"] == "KRW"].copy()
    f["amount"] = pd.to_numeric(f["amount"], errors="coerce")
    f = f.dropna(subset=["amount"])
    f["basis_key"] = f["metric"] + "|" + f["fs_div"]
    f = f[f["basis_key"].isin([f"{m}|{d}" for m, d in BASES])]
    for c in ("available_date", "report_period_end", "fiscal_start", "start", "end"):
        f[c] = pd.to_datetime(f[c])
    f["length"] = (f["end"] - f["start"]).dt.days + 1
    return f.rename(columns={"ticker": "code", "available_date": "available_on"})


def _dedupe(x: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """같은 키의 중복 사실(xbrl·document)은 첫 값 사용. 값이 다른 키 수는 attrs에 남김."""
    n_conflict = int((x.groupby(keys)["amount"].nunique() > 1).sum())
    out = x.drop_duplicates(keys)
    out.attrs["n_conflict"] = n_conflict
    return out


# --------------------------------------------------------------------------- 구성요소 추출
def extract_components(f: pd.DataFrame) -> pd.DataFrame:
    """보고서·기준별 당기 YTD, 직전 FY, 전년 동기 YTD(같은 보고서의 비교 열)."""
    key = ["rcept_no", "basis_key"]
    head = f.drop_duplicates(key)[key + ["code", "corp_code", "available_on", "correction_tag", "report_code", "report_period_end", "fiscal_start"]]

    cur = f[(f["period_role"] == "current") & (f["start"] == f["fiscal_start"]) & (f["end"] == f["report_period_end"])]
    cur = _dedupe(cur, key)[key + ["amount", "length"]].rename(columns={"amount": "ytd_net_income", "length": "ytd_days"})

    cmp_ = f[f["period_role"] == "comparative"].merge(head[key + ["fiscal_start", "report_period_end"]].rename(
        columns={"fiscal_start": "fs0", "report_period_end": "pe0"}), on=key)
    # 직전 FY: 현재 회계연도 시작 하루 전에 끝나는 약 1년 구간
    fy = cmp_[((cmp_["end"] - (cmp_["fs0"] - pd.Timedelta(days=1))).abs().dt.days <= TOL_DAYS) & (cmp_["length"] >= MIN_FY_DAYS)]
    fy = _dedupe(fy, key)[key + ["amount"]].rename(columns={"amount": "fy_prior_in_filing"})
    # 전년 동기 YTD: 시작·종료가 모두 1년 전
    s_prev = cmp_["fs0"] - pd.DateOffset(years=1)
    e_prev = cmp_["pe0"] - pd.DateOffset(years=1)
    py = cmp_[((cmp_["start"] - s_prev).abs().dt.days <= TOL_DAYS) & (cmp_["end"] - e_prev).abs().dt.days.le(TOL_DAYS)]
    py = _dedupe(py, key)[key + ["amount"]].rename(columns={"amount": "ytd_prior_net_income"})
    out = head.merge(cur, on=key, how="inner").merge(fy, on=key, how="left").merge(py, on=key, how="left")
    out.attrs["n_conflict"] = cur.attrs.get("n_conflict", 0)
    return out


def build_history(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(earnings_history, fy_net_income). 보고서(rcept_no)당 한 행."""
    c = extract_components(f)
    c["is_annual"] = (c["report_code"] == ANNUAL_CODE)
    c["basis_rank"] = c["basis_key"].map({f"{m}|{d}": i for i, (m, d) in enumerate(BASES)})
    c["period_end"] = c["report_period_end"]
    c["fy_end_prior"] = c["fiscal_start"] - pd.Timedelta(days=1)

    ann = c[c["is_annual"] & (c["ytd_days"] >= MIN_FY_DAYS)].copy()
    # 직전 FY 대체값: 같은 기준의 이전 사업보고서 FY (available_on 이하, 최신 공시 우선)
    prior = ann[["code", "basis_key", "period_end", "available_on", "ytd_net_income"]].rename(
        columns={"period_end": "fy_end_prior", "available_on": "prior_available_on", "ytd_net_income": "fy_prior_from_annual"})
    q = c[~c["is_annual"]].reset_index().rename(columns={"index": "_i"})
    m = q[["_i", "code", "basis_key", "fy_end_prior", "available_on"]].merge(prior, on=["code", "basis_key", "fy_end_prior"])
    m = m[m["prior_available_on"] <= m["available_on"]].sort_values("prior_available_on").groupby("_i").last()
    q["fy_prior_from_annual"] = q["_i"].map(m["fy_prior_from_annual"])
    q["fy_prior_available_on"] = q["_i"].map(m["prior_available_on"])
    c = pd.concat([ann, q[q["ytd_days"] < MIN_FY_DAYS].drop(columns="_i")], ignore_index=True)

    c["fy_source"] = np.where(c["is_annual"], "annual_report", np.where(c["fy_prior_in_filing"].notna(), "same_filing_comparative",
                                                                        np.where(c["fy_prior_from_annual"].notna(), "prior_annual_report", None)))
    c["fy_prior"] = c["fy_prior_in_filing"].fillna(c["fy_prior_from_annual"])
    c["ttm_net_income"] = np.where(c["is_annual"], c["ytd_net_income"],
                                   c["fy_prior"] + c["ytd_net_income"] - c["ytd_prior_net_income"])
    c["fy_net_income"] = np.where(c["is_annual"], c["ytd_net_income"], np.nan)
    # 보고서당 한 기준: 연결·지배주주 우선, 그 기준이 TTM을 못 만들면 별도 기준
    c["_ok"] = c["ttm_net_income"].notna()
    c = c.sort_values(["rcept_no", "_ok", "basis_rank"], ascending=[True, False, True]).drop_duplicates("rcept_no")
    c["basis"] = c["basis_key"].str.split("|").str[0].map(BASIS_NAME)
    c["is_correction"] = c["correction_tag"].fillna("").str.strip() != ""
    hist = c[["corp_code", "code", "period_end", "report_code", "ttm_net_income", "fy_net_income", "basis", "available_on", "rcept_no",
              "ytd_net_income", "ytd_prior_net_income", "fy_prior", "fy_source", "is_correction"]].assign(source=FACTS_SOURCE).sort_values(
        ["code", "available_on", "rcept_no"]).reset_index(drop=True)
    hist = hist[hist["ttm_net_income"].notna() | hist["fy_net_income"].notna()].reset_index(drop=True)
    return hist, fiscal_year_table(f)


def fiscal_year_table(f: pd.DataFrame) -> pd.DataFrame:
    """FY별 순이익: 사업보고서 당기 값(annual_report) 또는 다음 보고서의 직전 FY 비교 열(comparative, 해당 보고서 공시일부터 유효).

    같은 FY에 여러 출처가 있으면 가장 먼저 이용 가능해진 값을 씀. 기준은 연결·지배주주 우선.
    """
    c = extract_components(f)
    ann = c[(c["report_code"] == ANNUAL_CODE) & (c["ytd_days"] >= MIN_FY_DAYS)]
    a = pd.DataFrame({"corp_code": ann["corp_code"], "code": ann["code"], "fy_end": ann["report_period_end"],
                      "fy_net_income": ann["ytd_net_income"], "basis_key": ann["basis_key"], "available_on": ann["available_on"],
                      "rcept_no": ann["rcept_no"], "origin": "annual_report"})
    cm = c[(c["report_code"] != ANNUAL_CODE) & c["fy_prior_in_filing"].notna()]
    b = pd.DataFrame({"corp_code": cm["corp_code"], "code": cm["code"], "fy_end": cm["fiscal_start"] - pd.Timedelta(days=1),
                      "fy_net_income": cm["fy_prior_in_filing"], "basis_key": cm["basis_key"], "available_on": cm["available_on"],
                      "rcept_no": cm["rcept_no"], "origin": "comparative"})
    t = pd.concat([a, b], ignore_index=True)
    t["basis_rank"] = t["basis_key"].map({f"{m}|{d}": i for i, (m, d) in enumerate(BASES)})
    # 출처 중 먼저 이용 가능해진 값 우선. 같은 공시일이면 연결 우선
    t = t.sort_values(["code", "fy_end", "available_on", "basis_rank", "rcept_no"]).drop_duplicates(["code", "fy_end"])
    t["basis"] = t["basis_key"].str.split("|").str[0].map(BASIS_NAME)
    return t[["corp_code", "code", "fy_end", "fy_net_income", "basis", "origin", "available_on", "rcept_no"]].reset_index(drop=True)


# --------------------------------------------------------------------------- PIT 조회
def effective_history(hist: pd.DataFrame) -> pd.DataFrame:
    """TTM이 있는 행만, 이미 더 최근 결산이 공시된 뒤 나온 과거 결산 정정은 제외(최신 결산 우선). available_on 오름차순."""
    h = hist[hist["ttm_net_income"].notna()].copy()
    for c in ("available_on", "period_end"):
        h[c] = pd.to_datetime(h[c]).astype("datetime64[ns]")
    h["rcept_no"] = h["rcept_no"].fillna("")
    h = h.sort_values(["code", "available_on", "rcept_no"])
    prev_max = h.groupby("code")["period_end"].transform(lambda s: s.cummax().shift())
    return h[prev_max.isna() | (h["period_end"] >= prev_max)].reset_index(drop=True)


def ttm_asof(hist: pd.DataFrame, codes, dates, max_age_days: int = MAX_AGE_DAYS) -> pd.DataFrame:
    """(code, dt)별로 available_on <= dt인 최신 결산 TTM. 반환 열: ttm_net_income, period_end, available_on, basis, source."""
    q = pd.DataFrame({"code": np.asarray(codes), "dt": pd.to_datetime(np.asarray(dates)).astype("datetime64[ns]")})
    q["_i"] = np.arange(len(q))
    h = hist if "source" in hist else hist.assign(source=FACTS_SOURCE)
    e = effective_history(h)[["code", "available_on", "period_end", "ttm_net_income", "basis", "source"]]
    m = pd.merge_asof(q.sort_values("dt"), e.sort_values("available_on"), left_on="dt", right_on="available_on", by="code", direction="backward")
    stale = (m["dt"] - m["period_end"]).dt.days > max_age_days
    m.loc[stale, ["ttm_net_income", "period_end", "available_on", "basis", "source"]] = np.nan
    return m.sort_values("_i").drop(columns=["_i", "dt", "code"]).reset_index(drop=True)


def snap_to_trading_day(dates: pd.Series, calendar) -> pd.Series:
    """각 날짜를 달력(거래일 목록)에서 그 날 이상인 첫 거래일로 이동. 달력 밖이면 그대로 둠."""
    cal = pd.DatetimeIndex(sorted(set(pd.to_datetime(calendar))))
    d = pd.to_datetime(dates)
    pos = cal.searchsorted(d.to_numpy())
    ok = pos < len(cal)
    out = d.copy()
    out[ok] = cal[pos[ok]]
    return out


def ttm_from_q3_2013(q3: pd.DataFrame, calendar=None) -> pd.DataFrame:
    """earnings_2013q3.parquet(2013-09 누적 순이익, 별도 모듈 산출물)를 earnings_history 형식으로 변환.

    TTM = FY2012 + YTD(2013Q3) - YTD(2012Q3). 전년 동기 누적(`ytd_prior_net_income`) 열이 없으면 TTM을 만들 수 없어 빈 표를 반환함(추정 금지).
    """
    need = {"corp_code", "code", "period_end", "ytd_net_income", "fy_net_income_prior", "ytd_prior_net_income", "available_on"}
    cols = ["corp_code", "code", "period_end", "report_code", "ttm_net_income", "fy_net_income", "basis", "available_on", "rcept_no", "source"]
    if not need.issubset(q3.columns):
        return pd.DataFrame(columns=cols)
    d = q3.dropna(subset=["ytd_net_income", "fy_net_income_prior", "ytd_prior_net_income"]).copy()
    d["ttm_net_income"] = d["fy_net_income_prior"] + d["ytd_net_income"] - d["ytd_prior_net_income"]
    d["period_end"] = pd.to_datetime(d["period_end"])
    d["available_on"] = pd.to_datetime(d["available_on"])
    d["report_code"], d["fy_net_income"], d["source"] = "11014", np.nan, Q3_SOURCE
    for c in ("basis", "rcept_no"):
        if c not in d:
            d[c] = None
    if calendar is not None:  # 원천은 공휴일 없는 영업일 기준이라 KRX 거래일로 이동(가능일을 늦추는 방향만)
        d["available_on"] = snap_to_trading_day(d["available_on"], calendar)
    return d[cols]


# --------------------------------------------------------------------------- 검증
def validate_against_panel(hist: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """패널의 (code, period_end, financial_available_on)별 net_income_ttm·roe_numerator와 비교(같은 결산·같은 공시일 이전 값)."""
    p = panel.dropna(subset=["period_end", "financial_available_on"]).copy()
    p["period_end"] = pd.to_datetime(p["period_end"])
    p["financial_available_on"] = pd.to_datetime(p["financial_available_on"])
    p = p.drop_duplicates(["code", "period_end", "financial_available_on"])
    h = hist[hist["ttm_net_income"].notna()]
    rows = []
    for ref in ("net_income_ttm", "roe_numerator"):
        pp = p.dropna(subset=[ref])
        pp = pp[pp[ref] != 0]
        # 같은 (code, period_end)에서 패널 공시일 이하로 공시된 최신 보고서 값과 비교
        m = pp.merge(h[["code", "period_end", "available_on", "ttm_net_income"]], on=["code", "period_end"])
        m = m[m["available_on"] <= m["financial_available_on"]].sort_values("available_on")
        m = m.groupby(["code", "period_end", "financial_available_on"], as_index=False).last()
        r = m["ttm_net_income"] / m[ref]
        for label, g in (("all", r), ("year_2014_2015", r[m["financial_available_on"].dt.year.isin([2014, 2015])]), ("year_2016_plus", r[m["financial_available_on"].dt.year >= 2016])):
            rows.append({"reference": ref, "scope": label, "n": int(g.notna().sum()), "median_ratio": float(g.median()),
                         "share_within_1pct": float(((g - 1).abs() <= 0.01).mean()), "share_within_10pct": float(((g - 1).abs() <= 0.10).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    f = load_net_income_facts()
    hist, fy = build_history(f)
    out = ROOT / OUT_DATA
    out.mkdir(parents=True, exist_ok=True)
    hist.to_parquet(out / "earnings_history.parquet", index=False)
    fy.to_parquet(out / "fy_net_income.parquet", index=False)
    files = sorted(glob.glob(str(ROOT / PANEL_GLOB)))
    panel = pd.concat([pd.read_parquet(x, columns=["code", "period_end", "financial_available_on", "net_income_ttm", "roe_numerator", "observed_eligible"]) for x in files])
    panel = panel[panel["observed_eligible"].astype(bool)]
    v = validate_against_panel(hist, panel)
    tdir = ROOT / OUT_TABLES
    tdir.mkdir(parents=True, exist_ok=True)
    v.to_csv(tdir / "earnings_history_validation.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({"rows": len(hist), "fy_rows": len(fy), "ttm_rows": int(hist.ttm_net_income.notna().sum())}))
    print(v.to_string())


if __name__ == "__main__":
    main()
