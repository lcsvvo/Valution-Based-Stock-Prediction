"""
KRX [12025] 업종분류 현황 → 업종 패널·v1 일관성 검증·v1 공통 업종 대응표·매핑률

입력: data/raw/krx/industry_12025/ 의 {YYYYMMDD}_{KOSPI|KOSDAQ}.csv (cp949) + _manifest.csv
  컬럼: 종목코드,종목명,시장구분,업종명,종가,대비,등락률,시가총액 (종목코드는 문자열 유지)

산출 (--output-dir):
  industry_panel.parquet          행 = (date, market, stock_code). 휴장일 파일 제외.
                                  중복 게재(한 종목이 두 업종명에 실림)는 큰 업종 하나만 남기고 industry_raw_dup 에 기록
  industry_taxonomy_check_v1.csv  v1 기간 날짜별 업종명 집합 변화 + 기업 이동 판정 + 기업 단위 재분류 요약
  industry_common_map_v1.csv      (market, industry_raw) → common_sector, 다:1만 허용
  industry_mapping_rate.csv       분기말 스냅샷별 매핑률(rate) + 공통 업종별 기업 수·시총 비중(sector_share)

규칙
- 휴장일 파일: 종가·시가총액이 전부 비어 있는 파일. 패널에서 제외(매니페스트에는 남아 있음).
  같은 분기의 직전 거래일 파일이 분기말 스냅샷이 된다.
- 분기말 스냅샷(is_quarter_end): 분기 안에서 마지막 비휴장 파일이고, 날짜가 분기 마지막 날
  기준 QE_WINDOW_DAYS 이내인 파일(진행 중인 분기의 중간 파일은 제외).
- 분류체계 버전: 매니페스트 taxonomy 컬럼 우선, 없으면 TAXONOMY_BOUNDARIES로 판정(둘이 다르면 경고).
- 공통 업종 대응은 v1 체계에만 적용. 2024 개편 이후(KOSDAQ_v2/v3, KOSPI_v2) 통합은 보류.
- 특정 연구 기간(개발/홀드아웃)에 종속되지 않음. 입력 폴더의 모든 파일을 처리한다.

사용 예
  python src/quality/build_industry_panel.py \
      --input-dir data/raw/krx/industry_12025 --output-dir data/processed/industry
"""
import argparse
import glob
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

ENCODING = "cp949"
QE_WINDOW_DAYS = 7
COLS = {"종목코드": "stock_code", "종목명": "stock_name", "시장구분": "market_raw",
        "업종명": "industry_raw", "종가": "close", "시가총액": "market_cap"}

# (market, 버전, 시작일, 종료일) — KRX 업종 개편 경계. 매니페스트 taxonomy가 없을 때만 사용
TAXONOMY_BOUNDARIES = [
    ("KOSDAQ", "KOSDAQ_v1", "00000000", "20240630"),
    ("KOSDAQ", "KOSDAQ_v2", "20240701", "20241208"),
    ("KOSDAQ", "KOSDAQ_v3", "20241209", "99999999"),
    ("KOSPI", "KOSPI_v1", "00000000", "20241208"),
    ("KOSPI", "KOSPI_v2", "20241209", "99999999"),
]
V1 = {"KOSPI": "KOSPI_v1", "KOSDAQ": "KOSDAQ_v1"}

# ---------------------------------------------------------------------------
# v1 공통 업종 대응표: (market, industry_raw) -> (common_sector, rationale)
# 원칙: 원본 업종 하나는 정확히 하나의 공통 업종으로(다:1만 허용). 업종명만으로 기계적 대응.
# ---------------------------------------------------------------------------
_SAME = "양 시장 동일 업종명"
SVC = ("서비스(IT·미디어·기타)",
       "KOSPI v1 일반서비스는 인터넷·게임·IT서비스·엔터·방송·광고·레저·렌탈·리츠·엔지니어링(+2014년 전후 지주사, "
       "일부 바이오)까지 섞인 포괄 업종이어서 KOSDAQ 쪽 세분 서비스 업종을 모두 묶는 넓은 공통 업종으로 둠")
COMMON_MAP_V1 = {
    # 금융
    ("KOSPI", "은행"): ("금융", "KOSDAQ은 금융 단일 업종 → KOSPI 금융 세분 업종 통합"),
    ("KOSPI", "보험"): ("금융", "KOSDAQ은 금융 단일 업종 → KOSPI 금융 세분 업종 통합"),
    ("KOSPI", "증권"): ("금융", "KOSDAQ은 금융 단일 업종 → KOSPI 금융 세분 업종 통합"),
    ("KOSPI", "기타금융"): ("금융", "KOSDAQ은 금융 단일 업종 → KOSPI 금융 세분 업종 통합(지주회사 포함)"),
    ("KOSDAQ", "금융"): ("금융", "KOSDAQ 금융(지주회사·창투·캐피탈·스팩 포함)"),
    # IT 하드웨어
    ("KOSPI", "전기·전자"): ("IT하드웨어", "KOSPI는 반도체·부품·통신장비가 전기·전자 하나에 포함"),
    ("KOSDAQ", "전기·전자"): ("IT하드웨어", "KOSPI 전기·전자와 같은 이름. KOSDAQ IT 하드웨어 세분 업종과 함께 통합"),
    ("KOSDAQ", "반도체"): ("IT하드웨어", "KOSPI에서는 전기·전자에 포함되는 업종"),
    ("KOSDAQ", "IT부품"): ("IT하드웨어", "KOSPI에서는 전기·전자에 포함되는 업종"),
    ("KOSDAQ", "통신장비"): ("IT하드웨어", "KOSPI에서는 전기·전자에 포함되는 업종"),
    ("KOSDAQ", "정보기기"): ("IT하드웨어", "KOSPI에서는 전기·전자에 포함되는 업종"),
    # 서비스(포괄)
    ("KOSPI", "일반서비스"): SVC,
    ("KOSDAQ", "일반서비스"): (SVC[0], "KOSPI 일반서비스와 같은 이름(KOSDAQ 쪽도 바이오 연구개발·교육·여행 등 혼재)"),
    ("KOSDAQ", "소프트웨어"): (SVC[0], "KOSPI에서는 일반서비스에 포함(예: 엔씨소프트·더존비즈온)"),
    ("KOSDAQ", "인터넷"): (SVC[0], "KOSPI에서는 일반서비스에 포함"),
    ("KOSDAQ", "디지털컨텐츠"): (SVC[0], "KOSPI에서는 일반서비스에 포함(예: 넷마블·크래프톤)"),
    ("KOSDAQ", "컴퓨터서비스"): (SVC[0], "KOSPI에서는 일반서비스에 포함"),
    ("KOSDAQ", "방송서비스"): (SVC[0], "KOSPI에서는 일반서비스에 포함(예: SBS·스카이라이프·CJ CGV)"),
    ("KOSDAQ", "오락·문화"): (SVC[0], "KOSPI에서는 일반서비스에 포함(예: 강원랜드·하이브·GKL)"),
    ("KOSDAQ", "출판·매체복제"): (SVC[0], "KOSPI에 대응 업종명 없음. 미디어 성격으로 일반서비스 쪽에 포함"),
    ("KOSDAQ", "부동산"): (SVC[0], "KOSPI에 부동산 업종명 없음. KOSPI 리츠·부동산개발은 일반서비스에 포함"),
    # 통신서비스
    ("KOSPI", "통신"): ("통신서비스", "KOSPI 통신(이동통신 3사 등)"),
    ("KOSDAQ", "통신서비스"): ("통신서비스", "KOSPI 통신과 업종명 대응(유선·부가통신·VAN 포함)"),
    # 유틸리티
    ("KOSPI", "전기·가스"): ("전기·가스·수도", "KOSDAQ 전기·가스·수도와 업종명 대응"),
    ("KOSDAQ", "전기·가스·수도"): ("전기·가스·수도", "KOSPI 전기·가스와 업종명 대응"),
}
for _ind in ["건설", "광업", "금속", "기계·장비", "기타제조", "농업, 임업 및 어업", "비금속", "섬유·의류",
             "운송·창고", "운송장비·부품", "유통", "음식료·담배", "의료·정밀기기", "제약", "종이·목재", "화학"]:
    for _m in ("KOSPI", "KOSDAQ"):
        COMMON_MAP_V1[(_m, _ind)] = (_ind, _SAME)


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip()
                         .replace({"": np.nan, "nan": np.nan, "-": np.nan}), errors="coerce")


def version_by_rule(market, d):
    for m, v, a, b in TAXONOMY_BOUNDARIES:
        if m == market and a <= d <= b:
            return v
    return None


def load_files(input_dir):
    man_path = os.path.join(input_dir, "_manifest.csv")
    man = pd.read_csv(man_path, dtype=str, encoding="utf-8-sig") if os.path.exists(man_path) else None
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    files = [f for f in files if re.fullmatch(r"\d{8}_(KOSPI|KOSDAQ)\.csv", os.path.basename(f))]
    if man is not None:
        have = {os.path.basename(f)[:-4] for f in files}
        miss = sorted(set(man["name"]) - have)
        extra = sorted(have - set(man["name"]))
        if miss:
            print(f"[경고] 매니페스트에 있으나 파일 없음: {miss}", file=sys.stderr)
        if extra:
            print(f"[경고] 매니페스트에 없는 파일: {extra}", file=sys.stderr)
    tax = dict(zip(man["name"], man["taxonomy"])) if man is not None and "taxonomy" in man else {}
    frames, info = [], []
    for f in files:
        name = os.path.basename(f)[:-4]
        d, mkt = name.split("_")
        x = pd.read_csv(f, encoding=ENCODING, dtype=str)
        x = x.rename(columns=COLS)
        x["close"] = to_num(x["close"])
        x["market_cap"] = to_num(x["market_cap"])
        holiday = bool(x["close"].isna().all() and x["market_cap"].isna().all())
        v_rule = version_by_rule(mkt, d)
        v = tax.get(name) or v_rule
        if tax.get(name) and v_rule and tax[name] != v_rule:
            print(f"[경고] {name}: 매니페스트 {tax[name]} ≠ 경계규칙 {v_rule}", file=sys.stderr)
        x["date"] = pd.Timestamp(d)
        x["market"] = mkt
        x["taxonomy_version"] = v
        x["source_file"] = os.path.basename(f)
        if (x["market_raw"] != mkt).any():
            print(f"[경고] {name}: 시장구분 불일치 {x['market_raw'].unique()}", file=sys.stderr)
        info.append({"name": name, "date": pd.Timestamp(d), "market": mkt, "holiday": holiday,
                     "n": len(x), "taxonomy_version": v})
        frames.append(x)
    info = pd.DataFrame(info)
    return frames, info


def mark_quarter_end(info):
    info = info.copy()
    info["is_quarter_end"] = False
    ok = info[~info["holiday"]].copy()
    ok["q"] = ok["date"].dt.to_period("Q")
    for (_, _), g in ok.groupby(["market", "q"]):
        last = g.loc[g["date"].idxmax()]
        q_end = last["q"].end_time.normalize()
        if (q_end - last["date"]).days <= QE_WINDOW_DAYS:
            info.loc[info["name"] == last["name"], "is_quarter_end"] = True
    return info


def build_panel(frames, info):
    """휴장일 제외 원본 행(raw)과 (date, market, stock_code) 단일 행 패널을 함께 반환.

    한 날짜·시장에서 같은 종목이 두 업종명으로 중복 게재되면(예: KOSDAQ v1 '부동산'은
    '일반서비스' 소속 종목이 한 번 더 실린 것), 그 날짜에 종목 수가 더 많은 업종명을 남기고
    나머지는 industry_raw_dup 에 기록한다.
    """
    keep = set(info.loc[~info["holiday"], "name"])
    qe = set(info.loc[info["is_quarter_end"], "name"])
    out = []
    for x in frames:
        name = x["source_file"].iat[0][:-4]
        if name not in keep:
            continue
        x = x.copy()
        x["is_quarter_end"] = name in qe
        out.append(x)
    raw = pd.concat(out, ignore_index=True)
    raw = raw[["date", "market", "stock_code", "stock_name", "industry_raw", "taxonomy_version",
               "close", "market_cap", "is_quarter_end", "source_file"]]
    size = raw.groupby(["date", "market", "industry_raw"])["stock_code"].transform("size")
    raw = raw.assign(_size=size)
    key = ["date", "market", "stock_code"]
    dup_mask = raw.duplicated(key, keep=False)
    if dup_mask.any():
        d = raw[dup_mask]
        num_cols = ["close", "market_cap"]
        if (d.groupby(key)[num_cols].nunique() > 1).any().any():
            raise ValueError("중복 게재 행의 종가·시총이 서로 다름")
        print(f"[정보] 중복 게재 {d.groupby(key).ngroups}건(종목·날짜): "
              f"{sorted(d['industry_raw'].unique())}", file=sys.stderr)
    p = raw.sort_values(key + ["_size", "industry_raw"], ascending=[True, True, True, False, True])
    alt = (p[p.duplicated(key, keep="first")].groupby(key)["industry_raw"]
           .agg(lambda s: " | ".join(sorted(s))).rename("industry_raw_dup"))
    p = p.drop_duplicates(key, keep="first").drop(columns="_size")
    p = p.merge(alt, left_on=key, right_index=True, how="left")
    raw = raw.drop(columns="_size")
    return raw, p.sort_values(key).reset_index(drop=True)


def taxonomy_check_v1(raw, p):
    """raw: 중복 게재 포함 원본 행(업종명 집합 판정용), p: 단일 행 패널(이동 판정용)."""
    rows = []
    for mkt, ver in V1.items():
        q = p[(p["market"] == mkt) & (p["taxonomy_version"] == ver)]
        rq = raw[(raw["market"] == mkt) & (raw["taxonomy_version"] == ver)]
        dates = sorted(q["date"].unique())
        sets = {d: set(rq.loc[rq["date"] == d, "industry_raw"]) for d in dates}
        rlook = {d: rq[rq["date"] == d] for d in dates}
        lookup = {d: q[q["date"] == d].set_index("stock_code") for d in dates}
        # 다른 시장 소속 확인용(시장 이전)
        other = p[p["market"] != mkt]
        for d in dates:
            rows.append({"check_type": "n_industries", "market": mkt, "taxonomy_version": ver,
                         "date": d.strftime("%Y%m%d"), "n_prev": None, "n_curr": len(sets[d]),
                         "detail": " | ".join(sorted(sets[d]))})
        for a, b in zip(dates[:-1], dates[1:]):
            A, B = lookup[a], lookup[b]
            common = A.index.intersection(B.index)
            moved = common[A.loc[common, "industry_raw"].values != B.loc[common, "industry_raw"].values]
            flows = Counter(zip(A.loc[moved, "industry_raw"], B.loc[moved, "industry_raw"]))
            ndup = int(rq[rq["date"] == b].duplicated("stock_code").sum())
            rows.append({"check_type": "firm_reclass", "market": mkt, "taxonomy_version": ver,
                         "date_prev": a.strftime("%Y%m%d"), "date": b.strftime("%Y%m%d"),
                         "n_prev": len(A), "n_curr": len(B), "n_moved": len(moved),
                         "verdict": "; ".join(v for v in [
                             (f"대량 재분류(업종명 불변, 최대 흐름 {flows.most_common(1)[0][0][0]}→{flows.most_common(1)[0][0][1]} "
                              f"{flows.most_common(1)[0][1]}건) → 체계 내 재편 성격, 시계열 단절 주의"
                              if len(moved) >= max(20, 0.02 * len(A)) and flows.most_common(1)[0][1] >= 10 else
                              f"대량 개별 재분류({len(moved)}건, 특정 흐름 집중 없음)" if len(moved) >= max(20, 0.02 * len(A))
                              else None),
                             f"중복 게재 {ndup}건" if ndup else None] if v) or None,
                         "detail": "; ".join(f"{s}→{t}:{c}" for (s, t), c in flows.most_common())})
            for ind in sorted(sets[a] - sets[b]):
                ra = rlook[a]
                firms = ra[ra["industry_raw"] == ind].set_index("stock_code")
                det, kinds = [], []
                for code, r in firms.iterrows():
                    only_dup = (code in B.index and A.loc[code, "industry_raw"] != ind
                                and A.loc[code, "industry_raw"] == B.loc[code, "industry_raw"])
                    if only_dup:
                        kinds.append("dup")
                        det.append(f"{code} {r['stock_name']}: {a:%Y%m%d}에 {A.loc[code, 'industry_raw']}와 중복 게재, "
                                   f"{b:%Y%m%d}에는 {B.loc[code, 'industry_raw']}만 게재")
                    elif code in B.index:
                        kinds.append("move")
                        det.append(f"{code} {r['stock_name']}→{B.loc[code, 'industry_raw']}")
                    else:
                        om = other[(other["stock_code"] == code) & (other["date"] == b)]
                        if len(om):
                            kinds.append("market")
                            det.append(f"{code} {r['stock_name']}→{om['market'].iat[0]} {om['industry_raw'].iat[0]}")
                        else:
                            kinds.append("gone")
                            det.append(f"{code} {r['stock_name']}→목록 제외(상장폐지 등)")
                verdict = ("업종명 소멸(해당 업종 기업 0개): 소속 기업이 "
                           + ("상위 업종과의 중복 게재만 해제(실질 이동 없음)" if set(kinds) == {"dup"} else
                              "다른 업종으로 개별 재분류" if set(kinds) == {"move"} else
                              "목록에서 제외" if set(kinds) == {"gone"} else "재분류/제외/시장이전 혼재")
                           + f"; 같은 기간 전체 재분류 {len(moved)}건 → "
                           + ("체계 재편 아님(개별 이동)" if len(firms) <= 5 else "검토 필요"))
                rows.append({"check_type": "industry_removed", "market": mkt, "taxonomy_version": ver,
                             "date_prev": a.strftime("%Y%m%d"), "date": b.strftime("%Y%m%d"),
                             "industry_raw": ind, "n_prev": len(firms), "n_curr": 0,
                             "n_moved": len(moved), "detail": "; ".join(det), "verdict": verdict})
            for ind in sorted(sets[b] - sets[a]):
                rb = rlook[b]
                firms = rb[rb["industry_raw"] == ind].set_index("stock_code")
                det, kinds = [], []
                for code, r in firms.iterrows():
                    if code in A.index:
                        kinds.append("move")
                        det.append(f"{code} {r['stock_name']}←{A.loc[code, 'industry_raw']}")
                    else:
                        kinds.append("new")
                        det.append(f"{code} {r['stock_name']}←신규 편입(상장·시장이전 등)")
                verdict = ("업종명 등장: 소속 기업이 "
                           + ("기존 기업의 개별 재분류" if set(kinds) == {"move"} else
                              "신규 편입" if set(kinds) == {"new"} else "재분류/신규 혼재")
                           + f"; 같은 기간 전체 재분류 {len(moved)}건 → "
                           + ("체계 재편 아님(개별 이동)" if len(firms) <= 5 else "검토 필요"))
                rows.append({"check_type": "industry_added", "market": mkt, "taxonomy_version": ver,
                             "date_prev": a.strftime("%Y%m%d"), "date": b.strftime("%Y%m%d"),
                             "industry_raw": ind, "n_prev": 0, "n_curr": len(firms),
                             "n_moved": len(moved), "detail": "; ".join(det), "verdict": verdict})
    cols = ["check_type", "market", "taxonomy_version", "date_prev", "date", "industry_raw",
            "n_prev", "n_curr", "n_moved", "verdict", "detail"]
    out = pd.DataFrame(rows)
    for c in cols:
        if c not in out:
            out[c] = None
    for c in ["n_prev", "n_curr", "n_moved"]:
        out[c] = out[c].astype("Int64")
    return out[cols]


def common_map_v1(raw):
    """raw(중복 게재 포함)에 나타난 v1 업종명 기준으로 대응표를 만든다."""
    p = raw
    m = pd.DataFrame([{"market": k[0], "taxonomy_version": V1[k[0]], "industry_raw": k[1],
                       "common_sector": v[0], "rationale": v[1]} for k, v in COMMON_MAP_V1.items()])
    assert not m.duplicated(["market", "industry_raw"]).any(), "1:다 매핑 존재"
    obs = p[p["taxonomy_version"].isin(V1.values())]
    stat = (obs.groupby(["market", "industry_raw"])
            .agg(first_date=("date", "min"), last_date=("date", "max"),
                 n_firms_max=("date", lambda s: s.value_counts().max())).reset_index())
    m = m.merge(stat, on=["market", "industry_raw"], how="left")
    m["observed_in_data"] = m["first_date"].notna()
    for c in ["first_date", "last_date"]:
        m[c] = m[c].dt.strftime("%Y%m%d")
    unmapped = obs[["market", "industry_raw"]].drop_duplicates().merge(
        m[["market", "industry_raw"]], how="left", indicator=True)
    unmapped = unmapped[unmapped["_merge"] == "left_only"]
    if len(unmapped):
        print(f"[경고] v1 미매핑 업종: {unmapped[['market','industry_raw']].values.tolist()}", file=sys.stderr)
    m = m[m["observed_in_data"]].drop(columns="observed_in_data")  # 데이터에 없는 이름은 표에서 제외
    dup_only = (obs.assign(_d=obs.duplicated(["date", "market", "stock_code"], keep=False))
                .groupby(["market", "industry_raw"])["_d"].all())
    m["note"] = [("v1 원본에서 모든 소속 종목이 다른 업종과 중복 게재됨 → 패널 industry_raw에는 나타나지 않음"
                  if dup_only.get((r.market, r.industry_raw), False) else "") for r in m.itertuples()]
    return m.sort_values(["common_sector", "market", "industry_raw"]).reset_index(drop=True)


def mapping_rate(p, cmap):
    q = p[p["is_quarter_end"]].merge(cmap[["market", "industry_raw", "taxonomy_version", "common_sector"]],
                                     on=["market", "industry_raw", "taxonomy_version"], how="left")
    rows = []
    for d, g in q.groupby("date"):
        for mk, h in [("ALL", g)] + list(g.groupby("market")):
            vers = sorted(h["taxonomy_version"].unique())
            in_scope = all(v in V1.values() for v in vers)
            mapped = h["common_sector"].notna()
            cap = h["market_cap"].sum()
            rows.append({"table": "rate", "date": d.strftime("%Y%m%d"), "market": mk,
                         "taxonomy_version": "+".join(vers),
                         "status": "v1" if in_scope else ("v1+개편후 혼재(통합 보류)" if any(v in V1.values() for v in vers)
                                                          else "개편후(통합 보류)"),
                         "n_firms": len(h), "n_mapped": int(mapped.sum()),
                         "firm_rate": mapped.mean(), "cap": cap,
                         "cap_mapped": h.loc[mapped, "market_cap"].sum(),
                         "cap_rate": h.loc[mapped, "market_cap"].sum() / cap if cap else np.nan,
                         "unmapped_industries": " | ".join(sorted(h.loc[~mapped, "industry_raw"].unique()))})
            if mk == "ALL" and not in_scope:
                continue
            hm = h[mapped]
            for s, k in hm.groupby("common_sector"):
                rows.append({"table": "sector_share", "date": d.strftime("%Y%m%d"), "market": mk,
                             "taxonomy_version": "+".join(vers), "status": "v1", "common_sector": s,
                             "n_firms": len(k), "cap": k["market_cap"].sum(),
                             "firm_share": len(k) / len(hm), "cap_share": k["market_cap"].sum() / hm["market_cap"].sum()})
    cols = ["table", "date", "market", "taxonomy_version", "status", "common_sector", "n_firms", "n_mapped",
            "firm_rate", "cap", "cap_mapped", "cap_rate", "firm_share", "cap_share", "unmapped_industries"]
    out = pd.DataFrame(rows)
    for c in cols:
        if c not in out:
            out[c] = None
    return out[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="data/raw/krx/industry_12025")
    ap.add_argument("--output-dir", default="data/processed/industry")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    frames, info = load_files(a.input_dir)
    info = mark_quarter_end(info)
    print("휴장일 파일(패널 제외):", info.loc[info["holiday"], "name"].tolist())
    raw, p = build_panel(frames, info)
    p.to_parquet(os.path.join(a.output_dir, "industry_panel.parquet"), index=False)
    chk = taxonomy_check_v1(raw, p)
    chk.to_csv(os.path.join(a.output_dir, "industry_taxonomy_check_v1.csv"), index=False, encoding="utf-8-sig")
    cmap = common_map_v1(raw)
    cmap.to_csv(os.path.join(a.output_dir, "industry_common_map_v1.csv"), index=False, encoding="utf-8-sig")
    rate = mapping_rate(p, cmap)
    rate.to_csv(os.path.join(a.output_dir, "industry_mapping_rate.csv"), index=False, encoding="utf-8-sig")
    print(f"패널 {len(p):,}행, 종목 {p['stock_code'].nunique():,}개, 기간 {p['date'].min():%Y-%m-%d}~{p['date'].max():%Y-%m-%d}, "
          f"분기말 스냅샷 {p.loc[p['is_quarter_end'], 'date'].nunique()}개")


if __name__ == "__main__":
    main()
