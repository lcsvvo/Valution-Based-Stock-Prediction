"""원자료(daily, quarterly Parquet) 데이터 품질 점검 스크립트.

실행: .venv/Scripts/python.exe src/quality/data_quality.py
산출: outputs/01_data_quality/{tables,figures}, run_log.csv 등.
원자료는 읽기만 하며 결측 대체, 이상치 제거, 가공 데이터 저장은 하지 않음.
보류기간(2024-01-01 이후)은 구조, 결측, 불가능값 건수만 계산하고 분포, 수익률, 비율 통계는 2014-2023에서만 계산함.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "01_data_quality"
TAB = OUT / "tables"
FIG = OUT / "figures"
DAILY_PATH = RAW / "daily.parquet"
QUARTERLY_PATH = RAW / "quarterly.parquet"
HOLDOUT_YEAR = 2024
PRE = "2014-2023"
POST = "2024+"
EPOCH = np.datetime64("1970-01-01")

CHECKS: list[dict] = []
LOG: list[dict] = []
QUESTIONS: list[dict] = []
RATES: dict[str, float] = {}
REV: dict = {}
MCAP0: dict[str, int] = {}

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
BLUE, RED, GRAY = "#4C72B0", "#C44E52", "#8C8C8C"

# 그림용 영문 라벨
EN = {
    "PBR(배)": "PBR (x)", "PCR(배)": "PCR (x)", "PER(배)": "PER (x)", "PSR(배)": "PSR (x)",
    "시가총액/EBITDA(직전4분기)(배)": "Mkt cap / EBITDA, last 4Q (x)",
    "시가총액/영업이익(직전4분기)(배)": "Mkt cap / Op. income, last 4Q (x)",
    "EV/EBITDA(배)": "EV/EBITDA (x)", "기준가(원)": "Base price (KRW)", "시가(원)": "Open (KRW)",
    "종가(원)": "Close (KRW)", "거래량(주)": "Volume (shares)",
    "시가총액(상장예정주식수 포함)(백만원)": "Market cap (KRW mn)",
    "EPS(원)": "EPS (KRW)", "BPS(원)": "BPS (KRW)", "SPS(원)": "SPS (KRW)", "CFPS(원)": "CFPS (KRW)",
    "EBITDAPS(원)": "EBITDAPS (KRW)", "EBITDA(천원)": "EBITDA (KRW th)",
    "당기순이익률(%)": "Net margin (%)", "영업이익률(%)": "Operating margin (%)",
    "매출총이익률(%)": "Gross margin (%)", "ROA(영업이익)(%)": "ROA, op. income (%)",
    "ROE(당기순이익)(%)": "ROE, net income (%)", "자본금영업이익률(%)": "Op. income / capital stock (%)",
    "타인자본비율(%)": "Other-capital ratio (%)", "자기자본비율(%)": "Equity ratio (%)",
    "차입금의존도(%)": "Borrowing dependence (%)", "부채비율(%)": "Debt ratio (%)",
    "총자산/총자본(%)": "Assets / equity (%)", "매출액(천원)": "Revenue (KRW th)",
    "영업이익(천원)": "Operating income (KRW th)", "당기순이익(천원)": "Net income (KRW th)",
    "총자산(천원)": "Total assets (KRW th)", "총부채(천원)": "Total liabilities (KRW th)",
    "총자본(천원)": "Total equity (KRW th)", "CEPS(원·공급자 원항목)": "CEPS (KRW)",
    "P/CE(배·공급자 원항목)": "P/CE (x)", "자본금(천원)": "Capital stock (KRW th)",
    "EBITDA(TTM)(천원)": "EBITDA TTM (KRW th)", "영업이익(TTM)(천원)": "Operating income TTM (KRW th)",
}

DAILY_DTYPES = {
    "거래일": "date32[day]", "종목코드": "string", "종목명": "string", "시장": "string",
    **{c: "double" for c in [
        "PBR(배)", "PCR(배)", "PER(배)", "PSR(배)", "시가총액/EBITDA(직전4분기)(배)",
        "시가총액/영업이익(직전4분기)(배)", "EV/EBITDA(배)", "기준가(원)", "시가(원)", "종가(원)",
        "거래량(주)", "시가총액(상장예정주식수 포함)(백만원)"]},
}
QUARTERLY_KEYS = ["종목코드", "종목명", "시장", "회계연도", "회계분기", "결산월"]
LAGS = [0, 30, 45, 60, 90, 120, 180, 270, 365]


# ----------------------------------------------------------------------------- 공통
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def peak_mem_mb() -> float:
    if psutil is None:
        return float("nan")
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


class step:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        print(f"[{self.name}] start", flush=True)

    def __exit__(self, *a):
        LOG.append({"item": f"step:{self.name}", "value": round(time.time() - self.t, 2), "unit": "sec"})
        print(f"[{self.name}] {time.time() - self.t:.1f}s, peak {peak_mem_mb():.0f}MB", flush=True)


TABLES: dict[str, pd.DataFrame] = {}


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """중간 표를 메모리에 등록. 최종 CSV는 consolidate()에서 통합 파일로 기록."""
    TABLES[name] = df.copy()
    return TABLES[name]


def chk(cid, ds, cat, name, crit, val, status, ev, note=""):
    assert status in ("통과", "미통과", "확인 불가")
    CHECKS.append(dict(check_id=cid, dataset=ds, category=cat, check_name=name, criterion=crit,
                       result_value=val, status=status, evidence_table=ev, note=note))


def ask(qid, topic, why, related):
    QUESTIONS.append(dict(id=qid, topic=topic, why_code_cannot_verify=why, related_check_id=related))


def iso(day) -> str:
    return str(EPOCH + np.timedelta64(int(day), "D"))


def days_of(s: str) -> int:
    return int((np.datetime64(s) - EPOCH).astype(int))


def fmt(n) -> str:
    return f"{int(n):,}"


def pct(x, d=3) -> str:
    return f"{x * 100:.{d}f}%"


def span(m: np.ndarray):
    P = m.shape[1]
    has = m.any(1)
    first = np.where(has, m.argmax(1), P)
    last = np.where(has, P - 1 - m[:, ::-1].argmax(1), -1)
    return first, last, has


def mode_by_ticker(tidx, codes, T, ncat):
    key = tidx.astype(np.int64) * (ncat + 1) + (codes.astype(np.int64) + 1)
    u, cnt = np.unique(key, return_counts=True)
    tk, cd = u // (ncat + 1), (u % (ncat + 1)) - 1
    nuniq = np.bincount(tk, minlength=T)
    order = np.lexsort((-cnt, tk))
    tk_s, cd_s = tk[order], cd[order]
    first = np.r_[True, tk_s[1:] != tk_s[:-1]]
    out = np.full(T, -1)
    out[tk_s[first]] = cd_s[first]
    return out, nuniq


# ----------------------------------------------------------------------------- 로딩
def meta_of(path):
    md = pq.ParquetFile(path).schema_arrow.metadata or {}
    return {k.decode(): v.decode() for k, v in md.items()}


def load_daily():
    pf = pq.ParquetFile(DAILY_PATH)
    schema = pf.schema_arrow
    tbl = pq.read_table(DAILY_PATH)
    ds = SimpleNamespace(name="daily", rows=tbl.num_rows, ncols=tbl.num_columns, meta=meta_of(DAILY_PATH),
                         n_row_groups=pf.metadata.num_row_groups,
                         dtypes={f.name: str(f.type) for f in schema},
                         key_nulls={c: tbl[c].null_count for c in ["거래일", "종목코드", "종목명", "시장"]})
    cat = tbl.select(["종목코드", "종목명", "시장"]).to_pandas(strings_to_categorical=True)
    cats = np.array(cat["종목코드"].cat.categories.astype(str))
    order = np.argsort(cats)
    rank = np.empty(len(cats), int)
    rank[order] = np.arange(len(cats))
    ds.tickers = cats[order]
    T = len(cats)
    tidx = rank[cat["종목코드"].cat.codes.to_numpy()]
    days = tbl["거래일"].cast(pa.int32()).to_numpy()
    dd = np.unique(days)
    D = len(dd)
    didx = np.searchsorted(dd, days)
    flat = tidx.astype(np.int64) * D + didx
    ds.T, ds.P, ds.days = T, D, dd.astype(np.int64)
    ds.row_counts_by_ticker = np.bincount(tidx, minlength=T)
    ds.n_unique_keys = len(np.unique(flat))
    ds.sorted_ticker_date = bool(np.all(np.diff(flat) >= 0))
    ds.sorted_date_ticker = bool(np.all(np.diff(didx.astype(np.int64) * T + tidx) >= 0))
    # 종목명, 시장
    for col in ["종목명", "시장"]:
        c = cat[col].cat
        m, nu = mode_by_ticker(tidx, c.codes.to_numpy(), T, len(c.categories))
        setattr(ds, col + "_mode", np.array(c.categories.astype(str))[m])
        setattr(ds, col + "_nuniq", nu)
    mk = cat["시장"].cat
    ds.market_row_counts = pd.Series(np.bincount(mk.codes.to_numpy(), minlength=len(mk.categories)),
                                     index=mk.categories.astype(str))
    ds.markets = sorted(set(ds.시장_mode))
    ds.mkt = np.array([ds.markets.index(x) for x in ds.시장_mode])
    del cat, tidx, didx
    ds.vars = [c for c in schema.names if c not in ("거래일", "종목코드", "종목명", "시장")]
    ds.X, ds.null_info = {}, {}
    for v in ds.vars:
        col = tbl[v]
        nan_ct = pc.sum(pc.is_nan(col)).as_py() or 0
        ds.null_info[v] = (col.null_count, int(nan_ct))
        M = np.full(T * D, np.nan)
        M[flat] = col.to_numpy()
        ds.X[v] = M.reshape(T, D)
    del tbl
    yrs = (dd.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970)
    ds.period_year = yrs
    ds.pre = yrs < HOLDOUT_YEAR
    ds.D0 = int(ds.pre.sum())
    ds.weekday = ((dd.astype("datetime64[D]").astype(int) + 3) % 7)  # 월=0
    return ds


def load_quarterly():
    pf = pq.ParquetFile(QUARTERLY_PATH)
    schema = pf.schema_arrow
    df = pq.read_table(QUARTERLY_PATH).to_pandas()
    ds = SimpleNamespace(name="quarterly", rows=len(df), ncols=df.shape[1], meta=meta_of(QUARTERLY_PATH),
                         n_row_groups=pf.metadata.num_row_groups, df_keys=df[QUARTERLY_KEYS].copy(),
                         dtypes={f.name: str(f.type) for f in schema},
                         key_nulls={c: int(df[c].isna().sum()) for c in QUARTERLY_KEYS})
    ds.tickers, tidx = np.unique(df["종목코드"].to_numpy(str), return_inverse=True)
    T = len(ds.tickers)
    fy0, fy1 = int(df["회계연도"].min()), int(df["회계연도"].max())
    P = (fy1 - fy0 + 1) * 4
    pidx = (df["회계연도"].to_numpy() - fy0) * 4 + df["회계분기"].to_numpy() - 1
    flat = tidx.astype(np.int64) * P + pidx
    ds.T, ds.P, ds.fy0 = T, P, fy0
    ds.n_unique_keys = len(np.unique(flat))
    ds.n_full_dup_rows = int(df.duplicated().sum())
    ds.sorted_ticker_period = bool(np.all(np.diff(flat) >= 0))
    ds.row_counts_by_ticker = np.bincount(tidx, minlength=T)
    for col in ["종목명", "시장"]:
        cc = pd.Categorical(df[col])
        m, nu = mode_by_ticker(tidx, cc.codes, T, len(cc.categories))
        setattr(ds, col + "_mode", np.array(cc.categories.astype(str))[m])
        setattr(ds, col + "_nuniq", nu)
    ds.market_row_counts = df["시장"].value_counts()
    ds.markets = sorted(set(ds.시장_mode))
    ds.mkt = np.array([ds.markets.index(x) for x in ds.시장_mode])
    ds.vars = [c for c in schema.names if c not in QUARTERLY_KEYS]
    ds.X, ds.null_info = {}, {}
    tbl_nan = {}
    for v in ds.vars:
        M = np.full(T * P, np.nan)
        M[flat] = df[v].to_numpy(dtype=float, na_value=np.nan)
        ds.X[v] = M.reshape(T, P)
        ds.null_info[v] = (int(df[v].isna().sum()), 0)
    for v in ["결산월"]:
        M = np.full(T * P, np.nan)
        M[flat] = df[v].to_numpy(dtype=float)
        ds.fm = M.reshape(T, P)
    ds.fy = fy0 + np.arange(P) // 4
    ds.fq = np.arange(P) % 4 + 1
    ds.period_year = ds.fy
    ds.pre = ds.fy < HOLDOUT_YEAR
    ds.D0 = int(ds.pre.sum())
    ds.df_rows_vals = df
    return ds


# ----------------------------------------------------------------------------- 결측 공통
def missing_core(ds):
    nn = {v: ~np.isnan(ds.X[v]) for v in ds.vars}
    anyv = np.zeros((ds.T, ds.P), bool)
    for v in ds.vars:
        anyv |= nn[v]
    first, last, has = span(anyv)
    idx = np.arange(ds.P)[None, :]
    inspan = (idx >= first[:, None]) & (idx <= last[:, None]) & has[:, None]
    ds.nn, ds.anyv, ds.first, ds.last, ds.has, ds.inspan = nn, anyv, first, last, has, inspan


def missing_tables(ds):
    T, P = ds.T, ds.P
    idx = np.arange(P)[None, :]
    rows, yrows, mrows = [], [], []
    years = sorted(set(ds.period_year.tolist()))
    tick_miss = np.zeros(T, np.int64)
    tick_miss_span = np.zeros(T, np.int64)
    for v in ds.vars:
        miss = ~ds.nn[v]
        n_miss = int(miss.sum())
        n_pre = int((miss & (idx < ds.first[:, None])).sum())
        n_post = int((miss & (idx > ds.last[:, None]) & ds.has[:, None]).sum())
        n_int = int((miss & ds.inspan).sum())
        assert n_pre + n_post + n_int == n_miss
        n_span = int(ds.inspan.sum())
        rows.append(dict(dataset=ds.name, variable=v, n_cells=T * P, n_arrow_null=ds.null_info[v][0],
                         n_float_nan_value=ds.null_info[v][1], n_missing=n_miss, rate_raw=n_miss / (T * P),
                         n_outside_span_before=n_pre, n_outside_span_after=n_post,
                         share_outside_span=(n_pre + n_post) / (T * P), n_inside_span=n_int,
                         share_inside_span=n_int / (T * P), n_span_cells=n_span,
                         rate_inside_span=n_int / n_span if n_span else np.nan))
        tick_miss += miss.sum(1)
        tick_miss_span += (miss & ds.inspan).sum(1)
        for y in years:
            c = ds.period_year == y
            g = int(miss[:, c].sum())
            sc = int(ds.inspan[:, c].sum())
            sm = int((miss[:, c] & ds.inspan[:, c]).sum())
            yrows.append(dict(dataset=ds.name, year=y, variable=v, n_cells_grid=T * int(c.sum()),
                              n_missing_grid=g, rate_grid=g / (T * int(c.sum())), n_cells_span=sc,
                              n_missing_span=sm, rate_span=sm / sc if sc else np.nan))
        for k, m in enumerate(ds.markets):
            r = ds.mkt == k
            nc = int(r.sum()) * P
            mm = int(miss[r].sum())
            ms = int((miss[r] & ds.inspan[r]).sum())
            sc = int(ds.inspan[r].sum())
            mrows.append(dict(dataset=ds.name, market=m, variable=v, n_tickers=int(r.sum()), n_cells=nc,
                              n_missing=mm, rate_raw=mm / nc, n_span_cells=sc, n_missing_span=ms,
                              rate_inside_span=ms / sc if sc else np.nan))
    byvar = pd.DataFrame(rows)
    ds.tick_missing_rate = tick_miss / (P * len(ds.vars))
    nsp = ds.inspan.sum(1) * len(ds.vars)
    ds.tick_missing_rate_span = np.where(nsp > 0, tick_miss_span / np.maximum(nsp, 1), np.nan)
    null_cols = byvar.loc[byvar.rate_raw == 1.0, "variable"].tolist()
    overall = pd.DataFrame([
        dict(dataset=ds.name, item="n_rows", value=ds.rows),
        dict(dataset=ds.name, item="n_value_columns", value=len(ds.vars)),
        dict(dataset=ds.name, item="n_value_cells", value=int(T * P * len(ds.vars))),
        dict(dataset=ds.name, item="n_missing_cells", value=int(byvar.n_missing.sum())),
        dict(dataset=ds.name, item="rate_raw", value=byvar.n_missing.sum() / (T * P * len(ds.vars))),
        dict(dataset=ds.name, item="n_missing_outside_span", value=int((byvar.n_outside_span_before + byvar.n_outside_span_after).sum())),
        dict(dataset=ds.name, item="n_missing_inside_span", value=int(byvar.n_inside_span.sum())),
        dict(dataset=ds.name, item="n_span_value_cells", value=int(ds.inspan.sum() * len(ds.vars))),
        dict(dataset=ds.name, item="rate_inside_span", value=byvar.n_inside_span.sum() / (ds.inspan.sum() * len(ds.vars))),
        dict(dataset=ds.name, item="n_fully_empty_rows", value=int((~ds.anyv).sum())),
        dict(dataset=ds.name, item="n_fully_empty_tickers", value=int((~ds.has).sum())),
        dict(dataset=ds.name, item="n_100pct_null_columns", value=len(null_cols)),
        dict(dataset=ds.name, item="100pct_null_columns", value=" | ".join(null_cols)),
    ])
    return byvar, pd.DataFrame(yrows), pd.DataFrame(mrows), overall, null_cols


def gap_stats(nn, first, last, has):
    T = len(first)
    nint = np.zeros(T, int)
    nruns = np.zeros(T, int)
    longest = np.zeros(T, int)
    for t in range(T):
        if not has[t]:
            continue
        m = ~nn[t, first[t]:last[t] + 1]
        nint[t] = m.sum()
        if nint[t]:
            d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
            s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            nruns[t] = len(s)
            longest[t] = (e - s).max()
    return nint, nruns, longest


# ----------------------------------------------------------------------------- A, B
def struct_checks(d, q):
    rows = []
    for ds in (d, q):
        rows += [dict(dataset=ds.name, item="n_rows", value=ds.rows), dict(dataset=ds.name, item="n_cols", value=ds.ncols),
                 dict(dataset=ds.name, item="n_tickers", value=ds.T), dict(dataset=ds.name, item="n_periods_on_grid", value=ds.P),
                 dict(dataset=ds.name, item="n_row_groups", value=ds.n_row_groups)]
    rows += [dict(dataset="daily", item="date_min", value=iso(d.days[0])), dict(dataset="daily", item="date_max", value=iso(d.days[-1])),
             dict(dataset="quarterly", item="fiscal_year_min", value=q.fy0), dict(dataset="quarterly", item="fiscal_year_max", value=int(q.fy[-1]))]
    save(pd.DataFrame(rows), "structure_overview.csv")

    # 정합성 가정 assert 기록
    exp_q = {"종목코드": "string", "종목명": "string", "시장": "string", "회계연도": "int16", "회계분기": "int8", "결산월": "int8"}
    exp_q.update({c: "double" for c in q.vars})
    dt = []
    for ds, exp in ((d, DAILY_DTYPES), (q, exp_q)):
        for c, e in exp.items():
            dt.append(dict(dataset=ds.name, column=c, expected=e, actual=ds.dtypes.get(c), match=ds.dtypes.get(c) == e))
    dt = save(pd.DataFrame(dt), "dtype_check.csv")
    for ds in (d, q):
        sub = dt[dt.dataset == ds.name]
        ok = bool(sub["match"].all())
        chk(f"A01{'a' if ds is d else 'b'}", ds.name, "구조", "행/열 수와 dtype", "기대 dtype과 전 열 일치",
            f"rows={fmt(ds.rows)}, cols={ds.ncols}, dtype 불일치={int((~sub['match']).sum())}", "통과" if ok and ds.ncols == len(exp_q if ds is q else DAILY_DTYPES) else "미통과", "dtype_check.csv")

    for ds in (d, q):
        nk = sum(ds.key_nulls.values())
        chk(f"A02{'a' if ds is d else 'b'}", ds.name, "구조", "키 열 결측", "키/종목명/시장 열 null 0",
            f"null 합계={nk}", "통과" if nk == 0 else "미통과", "structure_overview.csv")

    # 종목코드 형식
    pr = []
    for ds in (d, q):
        pats = pd.Series([re.sub("[0-9]", "D", re.sub("[A-Za-z]", "A", c)) for c in ds.tickers]).value_counts()
        for p, n in pats.items():
            pr.append(dict(dataset=ds.name, item="code_pattern", value=p, count=int(n)))
        pr.append(dict(dataset=ds.name, item="code_length_not_6", value="", count=int(sum(len(c) != 6 for c in ds.tickers))))
        pr.append(dict(dataset=ds.name, item="code_with_nondigit", value="", count=int(sum(not c.isdigit() for c in ds.tickers))))
        for m, n in ds.market_row_counts.items():
            pr.append(dict(dataset=ds.name, item="market_rows", value=m, count=int(n)))
        for m in ds.markets:
            pr.append(dict(dataset=ds.name, item="market_tickers", value=m, count=int((np.array(ds.시장_mode) == m).sum())))
    qfm = q.df_rows_vals["결산월"].value_counts().sort_index()
    for k, n in qfm.items():
        pr.append(dict(dataset="quarterly", item="fiscal_month_rows", value=int(k), count=int(n)))
    for k, n in q.df_rows_vals["회계분기"].value_counts().sort_index().items():
        pr.append(dict(dataset="quarterly", item="fiscal_quarter_rows", value=int(k), count=int(n)))
    for k, n in q.df_rows_vals["회계연도"].value_counts().sort_index().items():
        pr.append(dict(dataset="quarterly", item="fiscal_year_rows", value=int(k), count=int(n)))
    pr = pd.DataFrame(pr)
    save(pr, "key_patterns.csv")
    for ds in (d, q):
        sub = pr[(pr.dataset == ds.name)]
        nl = int(sub[sub.item == "code_length_not_6"]["count"].iloc[0])
        nd = int(sub[sub.item == "code_with_nondigit"]["count"].iloc[0])
        chk(f"A03{'a' if ds is d else 'b'}", ds.name, "구조", "종목코드 형식", "전 종목 6자",
            f"6자 아님={nl}, 숫자 외 문자 포함={nd}/{ds.T}", "통과" if nl == 0 else "미통과", "key_patterns.csv",
            "영문자 포함 코드는 우선주/신형 코드체계 등으로 추정, 패턴 건수만 기록")
    mk_ok = set(d.markets) <= {"KOSPI", "KOSDAQ"} and set(q.markets) <= {"KOSPI", "KOSDAQ"}
    chk("A04", "both", "구조", "시장 값", "KOSPI, KOSDAQ만 존재",
        f"daily={d.markets}, quarterly={q.markets}", "통과" if mk_ok else "미통과", "key_patterns.csv")
    qdf = q.df_rows_vals
    fq_ok = bool(qdf["회계분기"].between(1, 4).all())
    chk("A05", "quarterly", "구조", "회계분기 범위", "회계분기 in 1..4", f"범위 밖={int((~qdf['회계분기'].between(1, 4)).sum())}", "통과" if fq_ok else "미통과", "key_patterns.csv")
    fm_ok = bool(qdf["결산월"].between(1, 12).all())
    n_nonc = int(((qdf.groupby("종목코드")["결산월"].first()) != 12).sum())
    fm_const = int((qdf.groupby("종목코드")["결산월"].nunique() > 1).sum())
    chk("A06", "quarterly", "구조", "결산월 값", "결산월 in 1..12, 종목 내 일정",
        f"범위 밖={int((~qdf['결산월'].between(1, 12)).sum())}, 종목 내 변동={fm_const}, 비12월 결산 종목={n_nonc}", "통과" if fm_ok and fm_const == 0 else "미통과", "key_patterns.csv",
        "비12월 결산 종목의 회계연도 정렬은 G 점검 참조")
    wd_bad = int((d.weekday > 4).sum())
    chk("A07", "daily", "구조", "거래일 요일", "전 거래일이 월~금", f"주말 날짜 수={wd_bad}", "통과" if wd_bad == 0 else "미통과", "trading_calendar.csv")
    chk("A08", "daily", "구조", "정렬", "(종목코드, 거래일) 또는 (거래일, 종목코드) 순 정렬 여부 기록",
        f"종목-날짜 정렬={d.sorted_ticker_date}, 날짜-종목 정렬={d.sorted_date_ticker}", "통과" if d.sorted_ticker_date or d.sorted_date_ticker else "미통과", "structure_overview.csv",
        "관찰: 날짜 오름차순, 종목코드 오름차순 순서로 저장됨. 종목별 시계열 계산 전 (종목코드, 거래일) 정렬 필요")
    chk("A09", "quarterly", "구조", "정렬", "(종목코드, 회계연도, 회계분기) 오름차순", f"정렬={q.sorted_ticker_period}",
        "통과" if q.sorted_ticker_period else "미통과", "structure_overview.csv")
    chk("A10", "daily", "구조", "기간", "2014-01 시작, 종료일 확인", f"{iso(d.days[0])} ~ {iso(d.days[-1])}", "통과", "structure_overview.csv")

    # 종목명, 시장 일정성
    nm = pd.DataFrame(dict(dataset=[], 종목코드=[]))
    vrows = []
    for ds in (d, q):
        for col in ("종목명", "시장"):
            nu = getattr(ds, col + "_nuniq")
            for t in np.flatnonzero(nu > 1)[:100]:
                vrows.append(dict(dataset=ds.name, column=col, 종목코드=ds.tickers[t], n_unique=int(nu[t])))
    vdf = pd.DataFrame(vrows, columns=["dataset", "column", "종목코드", "n_unique"]).head(200)
    save(vdf, "violations_name_market_not_constant.csv")
    tot = {(ds.name, c): int((getattr(ds, c + "_nuniq") > 1).sum()) for ds in (d, q) for c in ("종목명", "시장")}
    chk("A11", "both", "구조", "종목명/시장 종목별 일정", "종목당 고유값 1개",
        "; ".join(f"{k[0]}.{k[1]}>1: {v}" for k, v in tot.items()), "통과" if sum(tot.values()) == 0 else "미통과",
        "violations_name_market_not_constant.csv", "메타데이터상 수집 시점 기준 값이므로 시점별 변화는 반영되지 않음")


def dup_checks(d, q):
    rows = [
        dict(dataset="daily", key="(종목코드, 거래일)", n_rows=d.rows, n_unique_keys=d.n_unique_keys,
             n_duplicate_rows=d.rows - d.n_unique_keys, n_fully_duplicated_rows=d.rows - d.n_unique_keys if d.rows != d.n_unique_keys else 0,
             note="키 중복이 없으면 전체행 중복도 없음"),
        dict(dataset="quarterly", key="(종목코드, 회계연도, 회계분기)", n_rows=q.rows, n_unique_keys=q.n_unique_keys,
             n_duplicate_rows=q.rows - q.n_unique_keys, n_fully_duplicated_rows=q.n_full_dup_rows, note="전체 열 기준 duplicated()"),
    ]
    save(pd.DataFrame(rows), "duplicates_keys.csv")
    for tag, ds in (("a", d), ("b", q)):
        r = rows[0 if ds is d else 1]
        chk(f"B01{tag}", ds.name, "중복/키", "키 중복", "중복 키 0, 전체행 중복 0",
            f"중복 행={r['n_duplicate_rows']}, 전체행 중복={r['n_fully_duplicated_rows']}",
            "통과" if r["n_duplicate_rows"] == 0 and r["n_fully_duplicated_rows"] == 0 else "미통과", "duplicates_keys.csv")
        bal = ds.rows == ds.T * ds.P and ds.n_unique_keys == ds.rows and bool((ds.row_counts_by_ticker == ds.P).all())
        chk(f"B02{tag}", ds.name, "중복/키", "균형 격자", "모든 종목이 동일한 기간 집합 보유",
            f"rows={fmt(ds.rows)}, tickers×periods={fmt(ds.T)}×{ds.P}={fmt(ds.T * ds.P)}", "통과" if bal else "미통과", "duplicates_keys.csv")
    # 연도별 행 수
    yr = []
    for ds in (d, q):
        for y in sorted(set(ds.period_year.tolist())):
            yr.append(dict(dataset=ds.name, year=y, n_rows=int(ds.T * (ds.period_year == y).sum())))
    save(pd.DataFrame(yr), "rows_by_year.csv")


def calendar_checks(d):
    close = d.nn["종가(원)"]
    f, l, h = span(close)
    ds_c = (np.arange(d.P)[None, :] >= f[:, None]) & (np.arange(d.P)[None, :] <= l[:, None]) & h[:, None]
    d.close_first, d.close_last, d.close_has, d.close_span = f, l, h, ds_c
    n_close, n_any, n_act = close.sum(0), d.anyv.sum(0), ((np.arange(d.P)[None, :] >= f[:, None]) & h[:, None]).sum(0)
    share = np.where(n_act > 0, n_close / np.maximum(n_act, 1), np.nan)
    cal = pd.DataFrame(dict(date=[iso(x) for x in d.days], n_tickers_any_value=n_any, n_tickers_close=n_close,
                            n_tickers_started_close=n_act, share_close_of_active=share,
                            low_coverage_flag=(share < 0.5)))
    save(cal, "trading_calendar.csv")
    low = cal[cal.low_coverage_flag]
    alld = pd.bdate_range(iso(d.days[0]), iso(d.days[-1]))
    miss = alld.difference(pd.to_datetime([iso(x) for x in d.days]))
    save(pd.DataFrame(dict(missing_weekday=[x.strftime("%Y-%m-%d") for x in miss])), "missing_weekdays.csv")
    ex = ", ".join(low.date.head(5)) if len(low) else "-"
    chk("B03", "daily", "중복/키", "저커버리지 거래일", "종가 관측이 시작된 종목 중 당일 종가 보유 비율 <50%인 날짜 0",
        f"해당 날짜 수={len(low)}", "통과" if len(low) == 0 else "미통과", "trading_calendar.csv", f"예시 날짜: {ex}")
    RATES["B03"] = float(np.nanmin(share))
    chk("B04", "daily", "중복/키", "격자 밖 평일", "그리드에 없는 평일 수(휴장일 예상)", f"격자에 없는 평일={len(miss)}", "통과", "missing_weekdays.csv",
        "KRX 휴장일 가정이며 일자별 실제 휴장 여부는 외부 달력 필요")
    ask("Q10", "휴장일 달력(KRX 영업일 목록) 제공 여부", "격자에 없는 평일이 실제 휴장일인지 코드로 확인 불가(외부 달력 필요)", "B04")
    return cal


# ----------------------------------------------------------------------------- C
def missing_checks(d, q, byvar, yvar, mvar, ovr):
    for ds in (d, q):
        o = ovr[ovr.dataset == ds.name].set_index("item")["value"]
        tag = "a" if ds is d else "b"
        chk(f"C01{tag}", ds.name, "결측", "전체 결측률(격자)", "정보 제공(비율 기록)",
            f"{pct(float(o['rate_raw']), 2)} (격자 전체), {pct(float(o['rate_inside_span']), 2)} (관측기간 내부)", "통과", "missing_overall.csv",
            "관측 시작 전/종료 후 빈 행은 추정 상장 전/종료 후이며 상장일로 단정하지 않음")
        chk(f"C02{tag}", ds.name, "결측", "완전 빈 행/종목", "모든 값 열이 null인 행/종목 수 기록",
            f"빈 행={fmt(float(o['n_fully_empty_rows']))}, 빈 종목={int(float(o['n_fully_empty_tickers']))}",
            "통과" if float(o["n_fully_empty_tickers"]) == 0 else "미통과", "missing_overall.csv",
            "빈 행은 관측기간 밖의 격자 채움 행 포함")
        nc = str(o["100pct_null_columns"]).replace(" | ", ", ")
        meta_null = {"quarterly": {"PCR(배)", "CFPS(원)", "자본금영업이익률(%)"}, "daily": set()}[ds.name]
        got = set() if nc == "nan" else set(nc.split(", "))
        chk(f"C03{tag}", ds.name, "결측", "100% null 열", "100% null 열이 메타데이터 안내(quarterly: PCR, CFPS, 자본금영업이익률; daily: 언급 없음)와 일치",
            nc if nc != "nan" else "없음", "통과" if got == meta_null else "미통과", "missing_by_variable.csv",
            "일치" if got == meta_null else f"메타데이터에 없는 100% null 열: {', '.join(sorted(got - meta_null)) or '-'}; 메타데이터에 있으나 null 아님: {', '.join(sorted(meta_null - got)) or '-'}")
    # 분기 값이 전혀 없는 종목: 연결재무제표 미작성(별도만 작성) 기업 제외 가능성 점검
    assert np.array_equal(d.tickers, q.tickers)
    qempty = ~q.anyv.any(axis=1)
    close_nn = ~np.isnan(d.X["종가(원)"])
    per_cov = [float((~np.isnan(d.X["PER(배)"][g]) & close_nn[g]).sum() / max(close_nn[g].sum(), 1)) for g in (qempty, ~qempty)]
    names = pd.Series(d.종목명_mode[qempty])
    n_spac = int(names.str.contains("스팩|기업인수목적").sum())
    chk("C06", "both", "결측", "분기 값 없는 종목의 성격(연결 기준 수집 제외 가능성)", "정보 제공(원인 추정 근거 기록)",
        f"분기 값 없는 종목 {int(qempty.sum())}개(스팩 명칭 {n_spac}개); 종가 존재 일자의 daily PER 보유율 {pct(per_cov[0], 2)} vs 나머지 종목 {pct(per_cov[1], 2)}",
        "확인 불가", "ticker_coverage.csv",
        "관찰: 일반 사업회사가 다수이며 daily 연결배수도 거의 없음. 추정: 연결재무제표를 작성하지 않는(별도만 작성) 기업이 K-IFRS 연결 기준 수집에서 빠졌을 가능성")
    ask("Q12", "분기 값이 전혀 없는 종목(스팩 외 일반 사업회사 다수)이 연결재무제표 미작성 기업인지, 별도 기준 재무와 배수 추가 제공 가능 여부",
        "데이터에 연결/별도 구분 열이 없어 제외 사유를 코드로 확인 불가", "C06")
    ask("Q11", "daily 파일의 시가총액/EBITDA(직전4분기), 시가총액/영업이익(직전4분기), EV/EBITDA 열이 전 구간 NULL인 이유와 추가 제공 가능 여부", "메타데이터에 설명이 없고 데이터상 비결측 값이 0건", "C03a")
    pr = lambda dsn, v: byvar[(byvar.dataset == dsn) & (byvar.variable == v)].rate_raw.iloc[0]
    qn = [pr("quarterly", v) for v in ("PCR(배)", "CFPS(원)", "자본금영업이익률(%)")]
    chk("C04", "both", "결측", "PCR/CFPS/자본금영업이익률 null 확인", "quarterly의 세 열이 100% null(메타데이터 주장)",
        f"quarterly 결측률={[pct(x, 1) for x in qn]}, 참고: daily PCR 결측률={pct(pr('daily', 'PCR(배)'), 1)}(값 존재)",
        "통과" if all(x == 1.0 for x in qn) else "미통과", "missing_by_variable.csv", "관찰: daily PCR은 값이 있음. 메타데이터의 PCR NULL 안내는 quarterly 파일 항목")
    # 2026 분기
    fill = []
    for p in range(q.P):
        fill.append(dict(fiscal_year=int(q.fy[p]), fiscal_quarter=int(q.fq[p]), n_tickers=q.T,
                         n_tickers_any_value=int(q.anyv[:, p].sum()),
                         n_tickers_revenue=int(q.nn["매출액(천원)"][:, p].sum()),
                         n_tickers_revenue_fm12=int((q.nn["매출액(천원)"][:, p] & (q.fm_mode == 12)).sum()),
                         n_tickers_revenue_fm_not12=int((q.nn["매출액(천원)"][:, p] & (q.fm_mode != 12)).sum())))
    fill = save(pd.DataFrame(fill), "quarterly_fill_by_period.csv")
    f26 = fill[fill.fiscal_year == 2026].set_index("fiscal_quarter")
    chk("C05", "quarterly", "결측", "2026 분기 채움", "미공시/미도래 분기는 빈 구조로 예상",
        "; ".join(f"2026Q{k}: 값 보유 {int(f26.loc[k,'n_tickers_any_value'])}종목(매출 {int(f26.loc[k,'n_tickers_revenue'])}, 12월결산 {int(f26.loc[k,'n_tickers_revenue_fm12'])}, 그 외 {int(f26.loc[k,'n_tickers_revenue_fm_not12'])})" for k in (1, 2, 3, 4)),
        "통과", "quarterly_fill_by_period.csv",
        "관찰: 2026Q4 값은 비12월 결산 종목에만 존재. 추정: 회계연도는 회계연도 종료 연도를 뜻함(공급자 정의 확인 필요)")


# ----------------------------------------------------------------------------- D
HARD_DAILY = [("기준가(원)", "<=0", lambda a: a <= 0, "불가능값"), ("시가(원)", "<=0", lambda a: a <= 0, "불가능값"),
              ("종가(원)", "<=0", lambda a: a <= 0, "불가능값"), ("거래량(주)", "<0", lambda a: a < 0, "불가능값"),
              ("시가총액(상장예정주식수 포함)(백만원)", "<=0", lambda a: a <= 0, "불가능값")]
HARD_Q = [("총자산(천원)", "<0", lambda a: a < 0, "불가능값"), ("총부채(천원)", "<0", lambda a: a < 0, "불가능값"),
          ("매출액(천원)", "<0", lambda a: a < 0, "점검 필요")]
ECON_NEG = {"daily": ["PER(배)", "PBR(배)", "PSR(배)", "EV/EBITDA(배)", "시가총액/EBITDA(직전4분기)(배)", "시가총액/영업이익(직전4분기)(배)"],
            "quarterly": ["EPS(원)", "ROE(당기순이익)(%)", "ROA(영업이익)(%)", "영업이익(천원)", "당기순이익(천원)", "총자본(천원)", "EV/EBITDA(배)", "PER(배)", "영업이익률(%)", "당기순이익률(%)"]}


def value_checks(ds):
    rule_vars = {r[0] for r in (HARD_DAILY if ds.name == "daily" else HARD_Q)}
    cnt, dist = [], []
    pre = ds.pre
    for v in ds.vars:
        A = ds.X[v]
        for per, cols in ((PRE, pre), (POST, ~pre)):
            a = A[:, cols]
            nan = int(np.isnan(a).sum())
            pi, ni = int(np.isposinf(a).sum()), int(np.isneginf(a).sum())
            full = per == PRE or v in rule_vars
            cnt.append(dict(dataset=ds.name, period=per, variable=v, n_cells=a.size, n_nan_or_null=nan, n_posinf=pi, n_neginf=ni,
                            n_zero=int((a == 0).sum()) if full else np.nan, n_negative=int((a < 0).sum()) if full else np.nan))
        a = A[:, pre]
        x = a[np.isfinite(a)]
        if x.size:
            p = np.percentile(x, [0.1, 1, 50, 99, 99.9])
            dist.append(dict(dataset=ds.name, period=PRE, variable=v, n=x.size, min=x.min(), p0_1=p[0], p1=p[1], p50=p[2], p99=p[3], p99_9=p[4], max=x.max()))
        else:
            dist.append(dict(dataset=ds.name, period=PRE, variable=v, n=0, min=np.nan, p0_1=np.nan, p1=np.nan, p50=np.nan, p99=np.nan, p99_9=np.nan, max=np.nan))
    return pd.DataFrame(cnt), pd.DataFrame(dist)


def hard_rules(ds):
    rules = HARD_DAILY if ds.name == "daily" else HARD_Q
    out, ex = [], []
    for v, rule, f, cat in rules:
        A = ds.X[v]
        with np.errstate(invalid="ignore"):
            m = f(A)
        n_pre, n_post = int(m[:, ds.pre].sum()), int(m[:, ~ds.pre].sum())
        out.append(dict(dataset=ds.name, category=cat, variable=v, rule=rule, n_checked_nonnull=int((~np.isnan(A)).sum()),
                        n_viol_2014_2023=n_pre, n_viol_2024plus=n_post, n_viol_total=n_pre + n_post,
                        n_zero=int((A == 0).sum()), n_negative=int((A < 0).sum()), rate_total=(n_pre + n_post) / max(int((~np.isnan(A)).sum()), 1)))
        ti, pi = np.nonzero(m)
        for t, p in list(zip(ti, pi))[:40]:
            ex.append(dict(dataset=ds.name, 종목코드=ds.tickers[t], period=iso(ds.days[p]) if ds.name == "daily" else f"{ds.fy[p]}Q{ds.fq[p]}", variable=v, rule=rule, value=A[t, p]))
    # inf
    ninf = sum(int(np.isinf(ds.X[v]).sum()) for v in ds.vars)
    out.append(dict(dataset=ds.name, category="불가능값", variable="(all value columns)", rule="inf", n_checked_nonnull=sum(int((~np.isnan(ds.X[v])).sum()) for v in ds.vars),
                    n_viol_2014_2023=sum(int(np.isinf(ds.X[v][:, ds.pre]).sum()) for v in ds.vars), n_viol_2024plus=sum(int(np.isinf(ds.X[v][:, ~ds.pre]).sum()) for v in ds.vars),
                    n_viol_total=ninf, n_zero=np.nan, n_negative=np.nan, rate_total=np.nan))
    return pd.DataFrame(out), pd.DataFrame(ex)


def daily_value_extras(d):
    C, O, V, B, M = (d.X[k] for k in ["종가(원)", "시가(원)", "거래량(주)", "기준가(원)", "시가총액(상장예정주식수 포함)(백만원)"])
    rows = []
    for per, cols in ((PRE, d.pre), (POST, ~d.pre)):
        c, o, v = C[:, cols], O[:, cols], V[:, cols]
        pr0 = ((c == 0) | (o == 0) | (B[:, cols] == 0)) & (v > 0)
        vi = v[np.isfinite(v)]
        rows += [dict(period=per, item="volume_zero_with_close_nonnull", count=int(((v == 0) & ~np.isnan(c)).sum())),
                 dict(period=per, item="close_nonnull_open_missing", count=int((~np.isnan(c) & np.isnan(o)).sum())),
                 dict(period=per, item="close_nonnull_volume_missing", count=int((~np.isnan(c) & np.isnan(v)).sum())),
                 dict(period=per, item="open_zero", count=int((o == 0).sum())),
                 dict(period=per, item="zero_price_with_volume_positive", count=int(pr0.sum())),
                 dict(period=per, item="volume_nonintegral", count=int((vi != np.round(vi)).sum())),
                 dict(period=per, item="close_missing_volume_positive", count=int((np.isnan(c) & (v > 0)).sum()))]
    return pd.DataFrame(rows)


def price_jumps(d):
    Dd = d.D0
    C, B, M = d.X["종가(원)"], d.X["기준가(원)"], d.X["시가총액(상장예정주식수 포함)(백만원)"]
    c0, c1 = C[:, :Dd - 1], C[:, 1:Dd]
    ok = (c0 > 0) & (c1 > 0)
    ret = np.where(ok, c1 / np.where(ok, c0, 1) - 1, np.nan)
    lim = np.where(d.days[1:Dd] < days_of("2015-06-15"), 0.15, 0.30)[None, :]
    aret = np.abs(ret)
    over30, overlim = aret > 0.30, aret > lim + 0.002
    b1 = B[:, 1:Dd]
    bo = np.isfinite(b1) & np.isfinite(c0)
    mism = bo & (np.abs(b1 - c0) > 0.5)
    m0, m1 = M[:, :Dd - 1], M[:, 1:Dd]
    mo = (m0 > 0) & (m1 > 0)
    mret = np.where(mo, m1 / np.where(mo, m0, 1) - 1, np.nan)
    s0, s1 = m0 / np.where(c0 > 0, c0, np.nan), m1 / np.where(c1 > 0, c1, np.nan)
    so = np.isfinite(s0) & np.isfinite(s1) & (s0 > 0)
    dsh = np.where(so, s1 / np.where(so, s0, 1) - 1, np.nan)
    jump5 = np.abs(dsh) > 0.05
    split_like = over30 & (np.abs(mret) < 0.10)
    # KRX 가격제한폭은 기준가 대비 적용: 종가/기준가-1, 종목별 첫 관측일(상장일 추정)은 제외하고 별도 집계
    bok = (b1 > 0) & (c1 > 0)
    rb = np.where(bok, c1 / np.where(bok, b1, 1) - 1, np.nan)
    first_day = np.arange(1, Dd)[None, :] == d.close_first[:, None]
    over_base = np.abs(rb) > lim + 0.002
    n_bp = int((bok & ~first_day).sum())
    den = {"n_close_vs_base_pairs_excl_first_day": n_bp, "n_abs_close_vs_base_gt_limit_excl_first_day": n_bp,
           "n_abs_close_vs_base_gt_limit_first_day": max(int((bok & first_day).sum()), 1), "n_first_day_pairs": n_bp,
           "n_ret_gt_limit_and_base_ne_prev_close": max(int(overlim.sum()), 1)}
    rows = [
        ("n_consecutive_close_pairs", int(ok.sum())),
        ("n_abs_ret_gt_30pct", int(over30.sum())), ("n_tickers_with_abs_ret_gt_30pct", int(over30.any(1).sum())),
        ("n_abs_ret_gt_applicable_limit(+0.2pp)", int(overlim.sum())), ("n_tickers_over_applicable_limit", int(overlim.any(1).sum())),
        ("n_base_price_pairs_comparable", int(bo.sum())), ("n_base_price_ne_prev_close(>0.5won)", int(mism.sum())),
        ("n_tickers_with_base_price_ne_prev_close", int(mism.any(1).sum())),
        ("n_abs_ret_gt_30pct_and_base_ne_prev_close", int((over30 & mism).sum())),
        ("n_implied_share_pairs", int(so.sum())), ("n_implied_share_change_gt_5pct", int(jump5.sum())),
        ("n_tickers_with_implied_share_change_gt_5pct", int(jump5.any(1).sum())),
        ("n_implied_share_jump_without_abs_ret_gt_30pct", int((jump5 & ~over30).sum())),
        ("n_price_jump_gt_30pct_with_mktcap_change_lt_10pct", int(split_like.sum())),
        ("n_tickers_price_jump_with_flat_mktcap", int(split_like.any(1).sum())),
        ("n_close_vs_base_pairs_excl_first_day", n_bp),
        ("n_abs_close_vs_base_gt_limit_excl_first_day", int((over_base & ~first_day).sum())),
        ("n_abs_close_vs_base_gt_limit_first_day", int((over_base & first_day).sum())),
        ("n_first_day_pairs", int((bok & first_day).sum())),
        ("n_ret_gt_limit_and_base_ne_prev_close", int((overlim & mism).sum())),
    ]
    summ = pd.DataFrame(rows, columns=["item", "count"])
    summ["period"] = PRE
    summ["rate_of_pairs"] = [c / den[i] if i in den else (c / max(int(so.sum()), 1) if "share" in i else c / max(int(ok.sum()), 1)) for i, c in zip(summ["item"], summ["count"])]
    save(summ, "price_jump_summary.csv")
    key = np.where(overlim | over30, np.nan_to_num(aret, nan=0), 0)
    top = np.argsort(key.ravel())[::-1][:200]
    ti, pi = np.unravel_index(top, key.shape)
    sel = key.ravel()[top] > 0
    ex = pd.DataFrame(dict(종목코드=d.tickers[ti[sel]], date=[iso(d.days[p + 1]) for p in pi[sel]], close_return=ret[ti[sel], pi[sel]],
                           mktcap_return=mret[ti[sel], pi[sel]], base_ne_prev_close=mism[ti[sel], pi[sel]]))
    save(ex, "price_jumps_sample.csv")
    k2 = np.nan_to_num(np.abs(dsh), nan=0)
    top2 = np.argsort(k2.ravel())[::-1][:200]
    t2, p2 = np.unravel_index(top2, k2.shape)
    ex2 = pd.DataFrame(dict(종목코드=d.tickers[t2], date=[iso(d.days[p + 1]) for p in p2], implied_share_change=dsh[t2, p2], close_return=ret[t2, p2]))
    save(ex2, "implied_share_jumps_sample.csv")
    return dict(summ=summ.set_index("item")["count"], over30=over30, ret=ret)


# ----------------------------------------------------------------------------- E
def qshift(X, k):
    o = np.full_like(X, np.nan)
    if k:
        o[:, k:] = X[:, :-k]
    else:
        o = X.copy()
    return o


def sum4(X):
    s = X.copy()
    for k in (1, 2, 3):
        s = s + qshift(X, k)
    return s


def ratio(a, b, mul=100.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b * mul, np.nan)


def match_rows(check_id, label, defn, a, b, pre, abs_tol, rel_tol, store=None):
    elig = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a - b)
    ok = diff <= np.maximum(abs_tol, rel_tol * np.abs(b))
    loose = diff <= np.maximum(abs_tol * 10, 1e-2 * np.abs(b))
    rel = diff / np.maximum(np.abs(b), abs_tol)
    out = []
    for per, cols in ((PRE, pre), (POST, ~pre)):
        e = elig[:, cols]
        n = int(e.sum())
        r = dict(check_id=check_id, check=label, definition=defn, period=per, abs_tol=abs_tol, rel_tol=rel_tol, n_eligible=n,
                 n_match=int((ok[:, cols] & e).sum()), n_match_loose=int((loose[:, cols] & e).sum()))
        r["match_rate"] = r["n_match"] / n if n else np.nan
        r["match_rate_loose"] = r["n_match_loose"] / n if n else np.nan
        if per == PRE and n:
            x = rel[:, cols][e]
            r.update(relerr_p50=float(np.percentile(x, 50)), relerr_p90=float(np.percentile(x, 90)), relerr_p99=float(np.percentile(x, 99)))
        out.append(r)
    if store is not None:
        store[check_id] = (elig & ~ok)
    return out


def quarter_end_days(q):
    mode = pd.Series(q.fm.ravel()).groupby(np.repeat(np.arange(q.T), q.P)).agg(lambda s: s.mode().iloc[0] if s.notna().any() else 12).to_numpy()
    q.fm_mode = mode
    fm = np.where(np.isnan(q.fm), mode[:, None], q.fm)
    ordm = q.fy[None, :] * 12 + (fm - 1) - 3 * (4 - q.fq[None, :])
    ym = (ordm - 1970 * 12).astype("int64")
    end = (ym.astype("datetime64[M]") + 1).astype("datetime64[D]") - 1
    q.QE = (end.astype("datetime64[D]") - EPOCH).astype("int64")


def consistency(q, d):
    X = q.X
    g = lambda k: X[k]
    A, Dt, E = g("총자산(천원)"), g("총부채(천원)"), g("총자본(천원)")
    R, OI, NI = g("매출액(천원)"), g("영업이익(천원)"), g("당기순이익(천원)")
    res, store = [], {}
    pre = q.pre
    res += match_rows("E01", "총자산 = 총부채 + 총자본", "assets - (debt+equity)", A, Dt + E, pre, 1.0, 1e-3, store)
    res += match_rows("E02", "부채비율 = 총부채/총자본*100", "debt/equity*100", g("부채비율(%)"), ratio(Dt, E), pre, 0.01, 1e-3)
    res += match_rows("E03", "자기자본비율 = 총자본/총자산*100", "equity/assets*100", g("자기자본비율(%)"), ratio(E, A), pre, 0.01, 1e-3)
    res += match_rows("E04a", "타인자본비율 정의 A: 총부채/총자산*100", "debt/assets*100", g("타인자본비율(%)"), ratio(Dt, A), pre, 0.01, 1e-3)
    res += match_rows("E04b", "타인자본비율 정의 B: 총부채/총자본*100", "debt/equity*100", g("타인자본비율(%)"), ratio(Dt, E), pre, 0.01, 1e-3)
    res += match_rows("E05", "총자산/총자본(%) = 총자산/총자본*100", "assets/equity*100", g("총자산/총자본(%)"), ratio(A, E), pre, 0.01, 1e-3)
    res += match_rows("E06", "영업이익률 = 영업이익/매출액*100", "oi/rev*100", g("영업이익률(%)"), ratio(OI, R), pre, 0.01, 1e-3)
    res += match_rows("E07", "당기순이익률 = 당기순이익/매출액*100", "ni/rev*100", g("당기순이익률(%)"), ratio(NI, R), pre, 0.01, 1e-3)
    # TTM
    for cid, col, base in (("E08", "영업이익(TTM)(천원)", "영업이익(천원)"), ("E09", "EBITDA(TTM)(천원)", "EBITDA(천원)")):
        s4 = sum4(g(base))
        res += match_rows(cid, f"{col} = 연속 4개 분기 합", f"sum of 4 consecutive quarters of {base}", g(col), s4, pre, 1.0, 1e-3, store)
    # EPS 부호
    eps = g("EPS(원)")
    both = np.isfinite(eps) & np.isfinite(NI) & (eps != 0) & (NI != 0)
    agree = np.sign(eps) == np.sign(NI)
    for per, cols in ((PRE, pre), (POST, ~pre)):
        e = both[:, cols]
        n = int(e.sum())
        res.append(dict(check_id="E10", check="EPS 부호 = 당기순이익 부호", definition="sign(EPS)==sign(NI)", period=per, abs_tol=np.nan, rel_tol=np.nan,
                        n_eligible=n, n_match=int((agree[:, cols] & e).sum()), n_match_loose=np.nan,
                        match_rate=int((agree[:, cols] & e).sum()) / n if n else np.nan, match_rate_loose=np.nan))
    # TTM 불일치: 결산월=12 종목에서 4분기 종료 창 vs 1-3분기 종료 창
    elig_t = np.isfinite(g("영업이익(TTM)(천원)")) & np.isfinite(sum4(OI))
    f12 = (q.fm_mode == 12)[:, None]
    for nm, cols in (("Q4 종료 4분기 창(결산월=12)", q.fq == 4), ("Q1-Q3 종료 4분기 창(결산월=12)", q.fq != 4)):
        n_ = int((elig_t[:, cols] & f12).sum())
        mis = int((store["E08"][:, cols] & f12).sum())
        res.append(dict(check_id="E08w", check="영업이익(TTM) 불일치: 창 종료 분기별", definition=nm, period="all", n_eligible=n_, n_match=n_ - mis,
                        match_rate=(n_ - mis) / n_ if n_ else np.nan))
    # E15-E17: 분기 배수 = 기말 종가 / 재무값 (종가 = 분기말 이전 마지막 거래일, 비수정 가능)
    idx = np.searchsorted(d.days, q.QE.ravel(), side="right") - 1
    ok_idx = (idx >= 0) & (q.QE.ravel() <= d.days[-1])
    Cq = np.take_along_axis(d.X["종가(원)"], np.clip(idx, 0, d.P - 1).reshape(q.T, q.P), axis=1)
    Cq = np.where(ok_idx.reshape(q.T, q.P), Cq, np.nan)
    eps4, sps4, bps, sps = sum4(g("EPS(원)")), sum4(g("SPS(원)")), g("BPS(원)"), g("SPS(원)")
    pos = lambda a: np.where(a > 0, a, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for cid, lab, defn, tgt, den in (("E15", "분기 PER = 분기말 종가/ΣEPS(4Q)", "close_qend/sum4(EPS)", "PER(배)", eps4),
                                         ("E15", "분기 PER = 분기말 종가/EPS(제공값 그대로)", "close_qend/EPS_t", "PER(배)", g("EPS(원)")),
                                         ("E16", "분기 PBR = 분기말 종가/BPS", "close_qend/BPS_t", "PBR(배)", bps),
                                         ("E17", "분기 PSR = 분기말 종가/ΣSPS(4Q)", "close_qend/sum4(SPS)", "PSR(배)", sps4),
                                         ("E17", "분기 PSR = 분기말 종가/SPS(분기)", "close_qend/SPS_t", "PSR(배)", sps)):
            rr_ = match_rows(cid, lab, defn, g(tgt), Cq / pos(den), pre, 0.01, 1e-2)
            res += [r for r in rr_ if r["period"] == PRE]
    cons = pd.DataFrame(res)
    # ROE/ROA 정의 탐색: S3(연율화 정의 변경)에 문서화된 형태로 한정
    k = q.fq[None, :]
    ytd = lambda Y: np.cumsum(Y.reshape(q.T, -1, 4), axis=2).reshape(Y.shape)
    pidx = np.arange(q.P) - q.fq

    def prior_fy_end(Y):
        o = np.full_like(Y, np.nan)
        m_ = pidx >= 0
        o[:, m_] = Y[:, pidx[m_]]
        return o
    nums = lambda Y: (("TTM합(4Q)", sum4(Y)), ("분기x4", 4 * Y), ("누적x4/k", ytd(Y) * 4 / k))
    dens = lambda Y: (("평균(t,t-4)", (Y + qshift(Y, 4)) / 2), ("평균(t,직전회계연도말)", (Y + prior_fy_end(Y)) / 2), ("기말(t)", Y))
    cand = []
    for cid, lab, tgt, Y, base in (("E11", "ROE(당기순이익)", "ROE(당기순이익)(%)", NI, E), ("E12", "ROA(영업이익)", "ROA(영업이익)(%)", OI, A)):
        for nn_, nu in nums(Y):
            for dn_, de in dens(base):
                cand += match_rows(cid, lab, f"{nn_}/{dn_}", g(tgt), ratio(nu, de), pre, 0.05, 1e-2)
    bavg = (bps + qshift(bps, 4)) / 2
    cand += match_rows("E11", "ROE(당기순이익)", "근사: ΣEPS(4Q)/평균BPS(t,t-4) (지배 기준 근사, 주식수 일정 가정)", g("ROE(당기순이익)(%)"), ratio(eps4, bavg), pre, 0.05, 1e-2)
    cand += match_rows("E11", "ROE(당기순이익)", "근사: EPS_t(제공값 그대로)/평균BPS(t,t-4) (지배 기준 근사, 주식수 일정 가정)", g("ROE(당기순이익)(%)"), ratio(g("EPS(원)"), bavg), pre, 0.05, 1e-2)
    cand = pd.DataFrame(cand)
    save(cand, "roe_roa_definitions.csv")
    save(cons, "consistency_checks.csv")

    # 위반 예시
    ex = []
    for cid in ("E01",):
        t, p = np.nonzero(store[cid])
        for tt, pp in list(zip(t, p))[:100]:
            ex.append(dict(check_id=cid, 종목코드=q.tickers[tt], 회계연도=int(q.fy[pp]), 회계분기=int(q.fq[pp]), lhs=A[tt, pp], rhs=Dt[tt, pp] + E[tt, pp]))
    save(pd.DataFrame(ex, columns=["check_id", "종목코드", "회계연도", "회계분기", "lhs", "rhs"]), "identity_assets_mismatch_sample.csv")
    # TTM 불일치 예시
    ex = []
    s4 = sum4(OI)
    t, p = np.nonzero(store["E08"])
    sel = np.random.default_rng(0).permutation(len(t))[:200]
    for i in sorted(sel):
        tt, pp = t[i], p[i]
        ex.append(dict(종목코드=q.tickers[tt], 회계연도=int(q.fy[pp]), 회계분기=int(q.fq[pp]), ttm_col=g("영업이익(TTM)(천원)")[tt, pp], sum_of_4q=s4[tt, pp]))
    save(pd.DataFrame(ex, columns=["종목코드", "회계연도", "회계분기", "ttm_col", "sum_of_4q"]), "ttm_mismatch_sample.csv")
    # TTM 보조 진단
    ttm = g("영업이익(TTM)(천원)")
    nn_ttm = np.isfinite(ttm)
    four = np.isfinite(sum4(OI))
    ysum = []
    for y in sorted(set(q.fy.tolist())):
        c = q.fy == y
        m = store["E08"][:, c]
        e = nn_ttm[:, c] & four[:, c]
        ysum.append(dict(fiscal_year=y, n_ttm_nonnull=int(nn_ttm[:, c].sum()), n_ttm_nonnull_but_lt4q=int((nn_ttm[:, c] & ~four[:, c]).sum()),
                         n_comparable=int(e.sum()), n_mismatch=int(m.sum()), mismatch_rate=int(m.sum()) / int(e.sum()) if e.sum() else np.nan))
    save(pd.DataFrame(ysum), "ttm_by_year.csv")
    # 누적 서명
    Rm = R.reshape(q.T, -1, 4)
    ok4 = np.isfinite(Rm).all(2) & (Rm > 0).all(2)
    ok4[:, (np.arange(Rm.shape[1]) + q.fy0) >= HOLDOUT_YEAR] = False
    inc = (Rm[:, :, 0] < Rm[:, :, 1]) & (Rm[:, :, 1] < Rm[:, :, 2]) & (Rm[:, :, 2] < Rm[:, :, 3])
    q4gt3 = Rm[:, :, 3] > Rm[:, :, 2]
    n = int(ok4.sum())
    cum = pd.DataFrame([dict(item="n_ticker_years_all4_positive_revenue(2014-2023)", value=n),
                        dict(item="share_strictly_increasing_Q1<Q2<Q3<Q4", value=int((inc & ok4).sum()) / n),
                        dict(item="share_Q4>Q3", value=int((q4gt3 & ok4).sum()) / n),
                        dict(item="baseline_share_if_order_random(1/24, 가정: 교환가능)", value=1 / 24),
                        dict(item="expected_share_if_cumulative", value=1.0)])
    cum = save(cum.rename(columns={"value": "value_share"}), "cumulative_signature.csv")
    ttm_stat = dict(n_ttm_nonnull=int(nn_ttm.sum()), n_ttm_lt4=int((nn_ttm & ~four).sum()), n_ebitda_ttm_nonnull=int(np.isfinite(g("EBITDA(TTM)(천원)")).sum()))
    ttm_stat["first_year"] = int(q.fy[np.flatnonzero(nn_ttm.any(0))[0]]) if nn_ttm.any() else None
    return cons, cand, cum, ttm_stat


def consistency_summary(q, cons, cand, cum, ttm_stat):
    c = cons[cons.period == PRE].set_index("check_id")

    def rr(cid):
        r = c.loc[cid]
        return r["match_rate"], r["match_rate_loose"], int(r["n_eligible"])

    def line(cid):
        m, l, n = rr(cid)
        return f"일치율={pct(m, 3)}(허용오차 이내), 완화기준={pct(l, 3)}, n={fmt(n)}"
    for cid, name, hard in (("E01", "총자산 = 총부채 + 총자본", True), ("E02", "부채비율 정의", True), ("E03", "자기자본비율 정의", True),
                            ("E05", "총자산/총자본(%) 정의", True)):
        m, l, n = rr(cid)
        chk(f"{cid}", "quarterly", "회계 정합성", name, "허용오차(상대 1e-3, 절대 1천원 또는 0.01%p) 이내 일치율 ≥99%, 2014-2023",
            line(cid), "통과" if m >= 0.99 else "미통과", "consistency_checks.csv", "2024+ 일치율은 같은 표에 별도 기록")
        RATES[cid] = m
    ma, mb = rr("E04a")[0], rr("E04b")[0]
    best = "E04a(총부채/총자산)" if ma >= mb else "E04b(총부채/총자본)"
    chk("E04", "quarterly", "회계 정합성", "타인자본비율 정의", "두 정의 중 하나가 ≥99% 일치",
        f"A 총부채/총자산={pct(ma,3)}, B 총부채/총자본={pct(mb,3)}, 최선={best}", "통과" if max(ma, mb) >= 0.99 else "확인 불가",
        "consistency_checks.csv", "정의가 일치하지 않으면 공급자 정의 확인 필요")
    RATES["E04"] = max(ma, mb)
    for cid, name in (("E06", "영업이익률"), ("E07", "당기순이익률")):
        m, l, n = rr(cid)
        chk(cid, "quarterly", "회계 정합성", f"{name} = 이익/매출액*100", "일치율 ≥99%(다른 비율 정의 검증과 기준 통일, 이전 90%)", line(cid),
            "통과" if m >= 0.99 else "확인 불가", "consistency_checks.csv", "분모 기준이 다를 수 있음(매출액 vs 영업수익 등)")
        RATES[cid] = m
    for cid, t in (("E11", "ROE(당기순이익)"), ("E12", "ROA(영업이익)")):
        sub = cand[(cand.check_id == cid) & (cand.period == PRE)].sort_values("match_rate", ascending=False)
        b, b2 = sub.iloc[0], cand[(cand.check_id == cid) & (cand.period == POST) & (cand.definition == sub.iloc[0]["definition"])].iloc[0]
        ok = b["match_rate"] >= 0.99
        chk(cid, "quarterly", "회계 정합성", f"{t} 정의 탐색(문서화 형태 후보)",
            "문서화된 형태 후보(분자: TTM합, 분기x4, 누적x4/k; 분모: 평균(t,t-4), 평균(t,직전회계연도말), 기말) 중 최선 일치율 ≥99%(절대 0.05%p 또는 상대 1e-2), 2014-2023",
            f"최선 후보={b['definition']}: {pct(b['match_rate'], 2)}(n={fmt(b['n_eligible'])}), 2024+ {pct(b2['match_rate'], 2)}"
            + ("; 일치율이 높은 후보이며 공식 산식으로 단정하지 않음" if ok else ""),
            "통과" if ok else "확인 불가", "roe_roa_definitions.csv", "진단 목적. 공식 정의: S3(연율화 정의 변경)에 부분 확인")
        RATES[cid] = float(b["match_rate"])
        REV[cid + "_best"] = (b["definition"], float(b["match_rate"]))
    ask("Q05", "ROE, ROA 산식(분기/연환산/TTM, 평균자본 여부)과 지배주주 자본 사용 여부", "후보 정의를 모두 대조해도 공급자 산식을 단정할 수 없음", "E11")
    for cid, name in (("E08", "영업이익(TTM)"), ("E09", "EBITDA(TTM)")):
        sub = cons[cons.check_id == cid].set_index("period")
        pre_, post_ = sub.loc[PRE], sub.loc[POST]
        n_all = int(pre_.n_eligible + post_.n_eligible)
        r_all = (pre_.n_match + post_.n_match) / n_all if n_all else float("nan")
        meta = json.loads(q.meta["원본별_채택값수"])
        mv = {k: v for k, v in meta.items() if "103759" in k or "103655" in k or "개별기업재무제표추이" in k}
        n_nn = ttm_stat["n_ttm_nonnull"] if cid == "E08" else ttm_stat["n_ebitda_ttm_nonnull"]
        src_n = sum(v for k, v in mv.items() if ("103759" in k)) if cid == "E08" else sum(v for k, v in mv.items() if "103655" in k or "개별기업" in k)
        w = cons[(cons.check_id == "E08w")] if cid == "E08" else None
        extra = f", TTM 비결측={fmt(n_nn)}, 메타데이터 FnGuide Navigator 원본 채택값수={fmt(src_n)}"
        if cid == "E08":
            extra += f", TTM 값이 있으나 4분기 미보유={ttm_stat['n_ttm_lt4']}; " + ", ".join(f"{r.definition} 일치 {pct(r.match_rate, 2)}(n={fmt(r.n_eligible)})" for r in w.itertuples())
        chk(cid, "quarterly", "회계 정합성", f"{name} = 연속 4개 분기 합", "연속 4개 분기 모두 존재하는 행의 일치율 ≥99%(분기 순액 확인)",
            f"전체 {pct(r_all, 2)}(n={fmt(n_all)}), 2014-2023 {pct(pre_.match_rate, 2)}(n={fmt(pre_.n_eligible)}), 2024+ {pct(post_.match_rate, 2)}(n={fmt(post_.n_eligible)}){extra}",
            "통과" if r_all >= 0.99 else "확인 불가", "consistency_checks.csv", "TTM 열은 주로 2023년 이후 채워짐(관찰). 불일치 원인은 정정 공시, 스냅샷 시점 차이 등 가능(추정). 표본은 violations_sample.csv, 연도별은 consistency_checks.csv의 ttm_by_year")
        RATES[cid] = float(r_all)
    ask("Q04", "TTM 보조열의 산출 기준(분기 합 여부, 정정 반영, 4분기 미충족 시 처리)과 TTM 열이 최근 연도에만 채워진 이유", "합계 불일치 원인(정정/스냅샷/정의)을 데이터만으로 구분 불가", "E08")
    cs = cum.set_index("item")["value_share"]
    inc = cs["share_strictly_increasing_Q1<Q2<Q3<Q4"]
    chk("E13", "quarterly", "회계 정합성", "분기 순액 vs 누적 서명", "Q1<Q2<Q3<Q4 비율이 누적값이면 ~100%, 순액이면 낮음",
        f"단조 증가 비율={pct(inc,2)}, Q4>Q3 비율={pct(cs['share_Q4>Q3'],2)}, 무작위 기준 4.17%", "통과" if inc < 0.5 else "미통과",
        "cumulative_signature.csv", "계절성 때문에 순액이어도 4.17%보다 높을 수 있음. 누적이면 ~100%에 근접")
    m, _, n = None, None, None
    e = c.loc["E10"]
    chk("E14", "quarterly", "회계 정합성", "EPS 부호 vs 당기순이익 부호", "일치율 기록(진단)", f"일치율={pct(e['match_rate'],2)}, n={fmt(e['n_eligible'])}",
        "통과" if e["match_rate"] >= 0.95 else "확인 불가", "consistency_checks.csv", "EPS는 지배주주 기준, 당기순이익은 연결 총계일 수 있어 부호 차이 가능")
    for cid, name in (("E15", "분기 PER"), ("E16", "분기 PBR"), ("E17", "분기 PSR")):
        sub = cons[(cons.check_id == cid) & (cons.period == PRE)].sort_values("match_rate", ascending=False)
        b = sub.iloc[0]
        chk(cid, "quarterly", "회계 정합성", f"{name} = 분기말 종가/재무값 재계산", "분기말(분기말 이전 마지막 거래일) 종가로 재계산한 값과 상대 1e-2 이내 일치율 ≥99%, 2014-2023",
            "; ".join(f"{r.definition}: {pct(r.match_rate, 2)}(n={fmt(r.n_eligible)})" for r in sub.itertuples()), "통과" if b["match_rate"] >= 0.99 else "확인 불가",
            "consistency_checks.csv", "종가는 비수정일 수 있으나 S2는 수정주가/수정EPS 사용: 기간 내 주식수 변경이 없으면 비율은 동일")
        RATES[cid] = float(b["match_rate"])
    ask("Q07", "연결 당기순이익 vs 지배주주 순이익 구분, 연결/별도 여부", "메타데이터 주장(K-IFRS 연결, EPS 지배주주)을 데이터만으로 검증 불가", "E14")


# ----------------------------------------------------------------------------- F
def cross_file(d, q, jumps):
    same = list(d.tickers) == list(q.tickers)
    nd, nq = len(set(d.tickers) - set(q.tickers)), len(set(q.tickers) - set(d.tickers))
    chk("F01", "both", "일별-분기 일관성", "종목 집합 일치", "daily와 quarterly 종목 집합 동일", f"daily만={nd}, quarterly만={nq}", "통과" if same else "미통과", "cross_file_checks.csv")
    inter = sorted(set(d.tickers) & set(q.tickers))
    di, qi = np.searchsorted(d.tickers, inter), np.searchsorted(q.tickers, inter)
    nm_diff = int((d.종목명_mode[di] != q.종목명_mode[qi]).sum())
    mk_diff = int((d.시장_mode[di] != q.시장_mode[qi]).sum())
    chk("F02", "both", "일별-분기 일관성", "종목명/시장 파일 간 일치", "동일 종목의 종목명, 시장 일치", f"종목명 불일치={nm_diff}, 시장 불일치={mk_diff}", "통과" if nm_diff + mk_diff == 0 else "미통과", "cross_file_checks.csv")
    # 관측기간
    qfirst = np.where(q.has, q.first, -1)
    qend = q.QE
    first_q_end = np.array([qend[t, q.first[t]] if q.has[t] else -1 for t in range(q.T)])
    last_q_end = np.array([qend[t, q.last[t]] if q.has[t] else -1 for t in range(q.T)])
    fd = d.days[np.minimum(d.first, d.P - 1)]
    fc = d.days[np.minimum(d.close_first, d.P - 1)]
    ld = d.days[np.maximum(d.last, 0)]
    gap_first = (first_q_end[qi] - fc[di])
    rows = [dict(item="n_tickers_compared", value=len(inter)),
            dict(item="quarterly_first_quarter_end_minus_daily_first_close_days_p10", value=float(np.percentile(gap_first, 10))),
            dict(item="quarterly_first_quarter_end_minus_daily_first_close_days_p50", value=float(np.percentile(gap_first, 50))),
            dict(item="quarterly_first_quarter_end_minus_daily_first_close_days_p90", value=float(np.percentile(gap_first, 90))),
            dict(item="n_tickers_quarterly_first_end_before_daily_first_close", value=int((gap_first < 0).sum())),
            dict(item="n_tickers_daily_first_close_in_first_2014_month", value=int((fc[di] <= days_of("2014-01-31")).sum())),
            dict(item="n_tickers_quarterly_first_is_2014Q1", value=int((q.first[qi] == 0).sum())),
            dict(item="n_name_mismatch", value=nm_diff), dict(item="n_market_mismatch", value=mk_diff)]
    save(pd.DataFrame(rows), "cross_file_checks.csv")
    d.first_q_end, d.last_q_end = first_q_end, last_q_end
    chk("F03", "both", "일별-분기 일관성", "관측 시작 시점 겹침", "정보 제공(분기 첫 관측 vs 일별 첫 종가)",
        f"분기 첫 분기말이 일별 첫 종가보다 앞선 종목={int((gap_first<0).sum())}/{len(inter)}, 차이 중앙값={np.percentile(gap_first,50):.0f}일", "통과", "cross_file_checks.csv",
        "분기 데이터는 상장 이전 회계기간 값이 있을 수 있음(추정). 종목별 값은 ticker_coverage.csv")


def lag_analysis(d, q):
    D0, T = d.D0, d.T
    X, XQ = d.X, q.X
    dd = d.days[:D0]
    srcs = {"eps_ttm": sum4(XQ["EPS(원)"]), "bps": XQ["BPS(원)"], "rev_ttm": sum4(XQ["매출액(천원)"]),
            "oi_ttm": XQ["영업이익(TTM)(천원)"], "ebitda_ttm": XQ["EBITDA(TTM)(천원)"], "equity": XQ["총자본(천원)"]}
    # S2 스냅샷 정의(최근 결산=연간): 회계연도 Q4 열에만 값을 둔 연간 EPS(4Q 합), BPS, SPS(4Q 합)
    is4 = (q.fq == 4)[None, :]
    srcs.update(eps_ann=np.where(is4, sum4(XQ["EPS(원)"]), np.nan), bps_ann=np.where(is4, XQ["BPS(원)"], np.nan), sps_ann=np.where(is4, sum4(XQ["SPS(원)"]), np.nan),
                eps_t=XQ["EPS(원)"], sps_t=XQ["SPS(원)"], eps_ann_t=np.where(is4, XQ["EPS(원)"], np.nan), sps_ann_t=np.where(is4, XQ["SPS(원)"], np.nan))
    C, M = X["종가(원)"][:, :D0], X["시가총액(상장예정주식수 포함)(백만원)"][:, :D0]
    Cp = np.full_like(C, np.nan)
    Cp[:, 1:] = C[:, :-1]
    tg = {
        "PER vs Close/EPS(4Q sum)": (X["PER(배)"][:, :D0], lambda a: C / a, "eps_ttm"),
        "PBR vs Close/BPS": (X["PBR(배)"][:, :D0], lambda a: C / a, "bps"),
        "PSR vs MktCap/Revenue(4Q sum)": (X["PSR(배)"][:, :D0], lambda a: M * 1000 / a, "rev_ttm"),
        "MktCap/OpInc(last4Q) vs MktCap/OpInc TTM": (X["시가총액/영업이익(직전4분기)(배)"][:, :D0], lambda a: M * 1000 / a, "oi_ttm"),
        "MktCap/EBITDA(last4Q) vs MktCap/EBITDA TTM": (X["시가총액/EBITDA(직전4분기)(배)"][:, :D0], lambda a: M * 1000 / a, "ebitda_ttm"),
        "PBR vs MktCap/Equity(unit)": (X["PBR(배)"][:, :D0], lambda a: M * 1000 / a, "equity"),
        "PER vs Close_t/annual EPS": (X["PER(배)"][:, :D0], lambda a: C / a, "eps_ann"),
        "PER vs Close_t-1/annual EPS": (X["PER(배)"][:, :D0], lambda a: Cp / a, "eps_ann"),
        "PBR vs Close_t/annual BPS": (X["PBR(배)"][:, :D0], lambda a: C / a, "bps_ann"),
        "PBR vs Close_t-1/annual BPS": (X["PBR(배)"][:, :D0], lambda a: Cp / a, "bps_ann"),
        "PSR vs Close_t/annual SPS": (X["PSR(배)"][:, :D0], lambda a: C / a, "sps_ann"),
        "PSR vs Close_t-1/annual SPS": (X["PSR(배)"][:, :D0], lambda a: Cp / a, "sps_ann"),
        # 분기 EPS/SPS가 이미 직전4분기 값일 가능성(E15/E17 결과): 제공값 그대로 사용
        "PER vs Close_t/EPS_t (as provided)": (X["PER(배)"][:, :D0], lambda a: C / a, "eps_t"),
        "PER vs Close_t-1/EPS_t (as provided)": (X["PER(배)"][:, :D0], lambda a: Cp / a, "eps_t"),
        "PSR vs Close_t/SPS_t (as provided)": (X["PSR(배)"][:, :D0], lambda a: C / a, "sps_t"),
        "PSR vs Close_t-1/SPS_t (as provided)": (X["PSR(배)"][:, :D0], lambda a: Cp / a, "sps_t"),
        "PER vs Close_t/annual EPS (Q4 as provided)": (X["PER(배)"][:, :D0], lambda a: C / a, "eps_ann_t"),
        "PER vs Close_t-1/annual EPS (Q4 as provided)": (X["PER(배)"][:, :D0], lambda a: Cp / a, "eps_ann_t"),
        "PSR vs Close_t/annual SPS (Q4 as provided)": (X["PSR(배)"][:, :D0], lambda a: C / a, "sps_ann_t"),
        "PSR vs Close_t-1/annual SPS (Q4 as provided)": (X["PSR(배)"][:, :D0], lambda a: Cp / a, "sps_ann_t"),
    }
    rows, unit = [], []
    for L in LAGS:
        al = {k: np.full((T, D0), np.nan) for k in srcs}
        for t in range(T):
            av = q.QE[t] + L
            for k, S in srcs.items():
                v = np.isfinite(S[t])
                if not v.any():
                    continue
                pos = np.searchsorted(av[v], dd, side="right") - 1
                vals = S[t][v]
                al[k][t] = np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)
        for name, (daily, f, key) in tg.items():
            a = al[key]
            with np.errstate(divide="ignore", invalid="ignore"):
                imp = f(np.where(a > 0, a, np.nan))
            el = np.isfinite(daily) & np.isfinite(imp)
            n = int(el.sum())
            ad = np.abs(imp - daily)[el]
            dv = np.abs(daily)[el]
            rows.append(dict(target=name, lag_days=L, n_daily_nonnull=int(np.isfinite(daily).sum()), n_eligible=n, share_eligible=n / max(int(np.isfinite(daily).sum()), 1),
                             rate_within_1pct=float((ad <= 0.01 * dv).mean()) if n else np.nan, rate_within_5pct=float((ad <= 0.05 * dv).mean()) if n else np.nan,
                             median_abs_rel_err=float(np.median(ad / np.maximum(dv, 1e-12))) if n else np.nan))
            if key == "equity":
                with np.errstate(divide="ignore", invalid="ignore"):
                    lr = np.log10(imp[el] / daily[el])
                lr = lr[np.isfinite(lr)]
                unit.append(dict(lag_days=L, n=lr.size, median_log10_ratio=float(np.median(lr)), share_within_x2=float((np.abs(lr) <= np.log10(2)).mean()),
                                 share_within_x10=float((np.abs(lr) <= 1).mean())))
        del al
    lag = save(pd.DataFrame(rows), "lag_match.csv")
    unit = save(pd.DataFrame(unit), "unit_check.csv")
    return lag, unit


def lag_summary(lag, unit):
    names = ["PER vs Close/EPS(4Q sum)", "PBR vs Close/BPS", "PSR vs MktCap/Revenue(4Q sum)", "MktCap/OpInc(last4Q) vs MktCap/OpInc TTM", "MktCap/EBITDA(last4Q) vs MktCap/EBITDA TTM",
             "PER vs Close_t/annual EPS", "PER vs Close_t-1/annual EPS", "PBR vs Close_t/annual BPS", "PBR vs Close_t-1/annual BPS",
             "PSR vs Close_t/annual SPS", "PSR vs Close_t-1/annual SPS",
             "PER vs Close_t/EPS_t (as provided)", "PER vs Close_t-1/EPS_t (as provided)", "PSR vs Close_t/SPS_t (as provided)", "PSR vs Close_t-1/SPS_t (as provided)",
             "PER vs Close_t/annual EPS (Q4 as provided)", "PER vs Close_t-1/annual EPS (Q4 as provided)",
             "PSR vs Close_t/annual SPS (Q4 as provided)", "PSR vs Close_t-1/annual SPS (Q4 as provided)"]
    parts, verdicts = [], []
    for nm in names:
        s = lag[lag.target == nm].sort_values("lag_days")
        if s.rate_within_5pct.isna().all():
            parts.append(f"{nm}: 2014-2023 비교 가능 행 0(일별 열 비결측 {int(s.n_daily_nonnull.iloc[0])}건)")
            continue
        b = s.loc[s.rate_within_5pct.idxmax()]
        spread = s.rate_within_5pct.max() - s.rate_within_5pct.min()
        edge = " (탐색 범위 끝값)" if b.lag_days == LAGS[-1] else ""
        parts.append(f"{nm}: 최선 lag={int(b.lag_days)}일{edge}, 5%이내={pct(b.rate_within_5pct,1)}, lag간 격차={spread*100:.1f}%p")
        verdicts.append((b.rate_within_5pct, spread, b.lag_days))
    clear = [v for v in verdicts if v[0] >= 0.9 and v[1] >= 0.1]
    if clear and all(v[2] == 0 for v in clear):
        st = "미통과"
    elif clear and all(v[2] >= 45 for v in clear) and len(clear) >= 3:
        st = "통과"
    else:
        st = "확인 불가"
    chk("F04", "both", "일별-분기 일관성", "일별 배수의 재무값 적용 시점(lag) 추정", "특정 lag에서 ≥90% 일치, lag 간 격차 ≥10%p. lag 0이면 look-ahead, ≥45일이면 공시 지연 반영",
        " | ".join(parts), st, "lag_match.csv", "분기말은 결산월과 회계연도(=종료 연도) 가정으로 산정(추정). 2014-2023만 사용. 일치도가 낮으면 산식/기준 차이 가능")
    RATES["F04"] = float(lag.rate_within_5pct.max())
    ap, ab = lag[lag.target == "PER vs Close_t/annual EPS"], lag[lag.target == "PBR vs Close_t/annual BPS"]
    REV["f04_per"], REV["f04_pbr"] = float(ap.rate_within_5pct.max()), float(ab.rate_within_5pct.max())
    REV["f04_lag"] = int(ab.loc[ab.rate_within_5pct.idxmax(), "lag_days"])
    ask("Q03", "일별 배수(PER, PBR 등)에 적용된 재무값의 공시일 기준(point-in-time 여부)과 사용한 시점", "일별 배수와 분기값의 대응 시점은 공시일 없이 간접 추정만 가능", "F04")
    ask("Q02", "분기 재무데이터의 실제 공시일(최초 공시일, 정정 공시일) 제공 여부", "분기 파일에 공시일 열 없음", "G02")
    u = unit.loc[unit.share_within_x10.idxmax()]
    chk("G07", "both", "금융 특수", "단위 일관성(백만원 vs 천원)", "시가총액*1000/총자본 ≈ PBR, 10배 이내 ≥99%, 로그비 중앙값 |.|<0.1",
        f"lag={int(u.lag_days)}일: 10배 이내={pct(u.share_within_x10,2)}, 2배 이내={pct(u.share_within_x2,2)}, log10 비 중앙값={u.median_log10_ratio:.4f}",
        "통과" if u.share_within_x10 >= 0.99 and abs(u.median_log10_ratio) < 0.1 else "미통과", "unit_check.csv", "자릿수 수준 점검")
    RATES["G07"] = float(u.share_within_x10)


# ----------------------------------------------------------------------------- G, H
def coverage_tables(d, q):
    nint_a, nrun_a, lg_a = gap_stats(d.nn["종가(원)"] | d.anyv, d.first, d.last, d.has)
    nn_any = d.anyv
    nint_a, nrun_a, lg_a = gap_stats(nn_any, d.first, d.last, d.has)
    nint_c, nrun_c, lg_c = gap_stats(d.nn["종가(원)"], d.close_first, d.close_last, d.close_has)
    qint, qrun, qlg = gap_stats(q.anyv, q.first, q.last, q.has)
    qlabel = lambda p: f"{q.fy[p]}Q{q.fq[p]}" if 0 <= p < q.P else ""
    cov = pd.DataFrame(dict(종목코드=d.tickers, 시장=d.시장_mode,
        daily_first_any=[iso(d.days[x]) if h else "" for x, h in zip(d.first, d.has)],
        daily_last_any=[iso(d.days[x]) if h else "" for x, h in zip(d.last, d.has)],
        daily_first_close=[iso(d.days[x]) if h else "" for x, h in zip(d.close_first, d.close_has)],
        daily_last_close=[iso(d.days[x]) if h else "" for x, h in zip(d.close_last, d.close_has)],
        daily_n_obs_close=d.nn["종가(원)"].sum(1), daily_n_rows_any_value=nn_any.sum(1),
        daily_span_days_any=np.where(d.has, d.last - d.first + 1, 0), daily_internal_missing_any=nint_a, daily_longest_gap_any=lg_a, daily_n_gap_runs_any=nrun_a,
        daily_internal_missing_close=nint_c, daily_longest_gap_close=lg_c, daily_n_gap_runs_close=nrun_c,
        daily_missing_rate_grid=d.tick_missing_rate, daily_missing_rate_span=d.tick_missing_rate_span))
    qdf = pd.DataFrame(dict(종목코드=q.tickers,
        q_first=[qlabel(x) if h else "" for x, h in zip(q.first, q.has)], q_last=[qlabel(x) if h else "" for x, h in zip(q.last, q.has)],
        q_n_obs=q.anyv.sum(1), q_internal_missing=qint, q_longest_gap=qlg, q_missing_rate_grid=q.tick_missing_rate, q_missing_rate_span=q.tick_missing_rate_span,
        q_fiscal_month=q.fm_mode.astype(int)))
    for v, nm in (("종가(원)", "close"), ("PER(배)", "per"), ("PBR(배)", "pbr"), ("거래량(주)", "volume")):
        cov[f"daily_{nm}_missing_rate_span"] = np.where(d.inspan.sum(1) > 0, (~d.nn[v] & d.inspan).sum(1) / np.maximum(d.inspan.sum(1), 1), np.nan)
    for v, nm in (("매출액(천원)", "revenue"), ("총자산(천원)", "assets"), ("EPS(원)", "eps"), ("영업이익(천원)", "operating_income")):
        qdf[f"q_{nm}_missing_rate_span"] = np.where(q.inspan.sum(1) > 0, (~q.nn[v] & q.inspan).sum(1) / np.maximum(q.inspan.sum(1), 1), np.nan)
    cov = cov.merge(qdf, on="종목코드", how="left")
    cov["daily_first_close_year"] = [int(s[:4]) if s else np.nan for s in cov.daily_first_close]
    cov["daily_last_close_year"] = [int(s[:4]) if s else np.nan for s in cov.daily_last_close]
    cov = save(cov, "ticker_coverage.csv")
    return cov


def survivorship(d, q, cov):
    T = d.T
    last = cov.daily_last_close
    n_early_nov = int((last < "2026-11-01").sum())
    n_early_grid = int((last < iso(d.days[-1])).sum())
    last_close_cal = iso(d.days[int(np.max(d.close_last))])
    n_late_start = int((cov.daily_first_close > "2014-01-31").sum())
    rows = [dict(item="n_tickers", value=T), dict(item="grid_last_date", value=iso(d.days[-1])), dict(item="last_date_with_any_close", value=last_close_cal),
            dict(item="n_tickers_with_close", value=int(d.close_has.sum())),
            dict(item="n_tickers_last_close_before_2026-11-01", value=n_early_nov), dict(item="n_tickers_last_close_before_last_close_date", value=int((last < last_close_cal).sum())),
            dict(item="n_tickers_last_close_before_grid_last_date", value=n_early_grid),
            dict(item="n_tickers_first_close_after_2014-01-31", value=n_late_start),
            dict(item="n_tickers_first_close_after_2023-12-31", value=int((cov.daily_first_close > "2023-12-31").sum())),
            dict(item="n_close_cells_nonnull", value=int(d.nn["종가(원)"].sum()))]
    save(pd.DataFrame(rows), "survivorship_summary.csv")
    # 연도 분포
    dist = []
    for kind, ser in (("start", cov.daily_first_close_year), ("end", cov.daily_last_close_year)):
        for y, n in ser.value_counts().sort_index().items():
            dist.append(dict(dataset="daily", basis="close", kind=kind, year=int(y), n_tickers=int(n)))
    qs = pd.to_numeric(cov.q_first.fillna("").str[:4], errors="coerce")
    qe = pd.to_numeric(cov.q_last.fillna("").str[:4], errors="coerce")
    for kind, ser in (("start", qs), ("end", qe)):
        for y, n in ser.value_counts().sort_index().items():
            dist.append(dict(dataset="quarterly", basis="any value", kind=kind, year=int(y), n_tickers=int(n)))
    save(pd.DataFrame(dist), "observation_year_distribution.csv")
    chk("G01", "daily", "금융 특수", "상장폐지 후보 종목 존재 여부(생존편향 점검)", "상장폐지 후보(관측 조기 종료) 종목이 존재해야 전 기간 모집단 표본",
        f"종가 마지막 관측이 2026-11-01 이전인 종목={n_early_nov}/{T}, 첫 종가가 2014-01-31 이후(신규 상장 후보)={n_late_start}",
        "미통과" if n_early_nov / T < 0.05 else "통과", "survivorship_summary.csv",
        "관찰: 조기 종료 종목이 거의 없음. 추정: 수집 시점 현존 상장 종목 표본이며 상장폐지 종목 제외(생존편향). 유효 종목 수는 시간에 따라 증가")
    ask("Q01", "표본 선정 기준(수집 시점 현존 상장 종목만인지)과 상장폐지, 거래정지 종목 포함 가능 여부", "상장폐지 종목이 표본에 없는지는 종목 목록 외 정보가 필요", "G01")
    q4 = q.df_rows_vals
    chk("G02", "quarterly", "금융 특수", "미래정보 누출(공시일 부재)", "재무 시점 vs 이용 가능 시점 구분을 위한 공시일 열 존재", "분기 파일에 공시일 열 없음(회계연도, 회계분기, 결산월만 존재)", "확인 불가", "quarterly_fill_by_period.csv",
        "재무기간 종료일과 공시 가능일 구분 불가. 분기 데이터 사용 시 보수적 지연 가정 필요")
    chk("G03", "both", "금융 특수", "종목명/시장 수집 시점 기준", "시점별 시장 분류 이력 존재", "메타데이터: 종목명, 시장은 수집 시점 기준. 종목 내 변동 없음(A11)", "확인 불가", "violations_name_market_not_constant.csv",
        "코스닥에서 코스피 이전상장 등 과거 시장 분류가 현재 기준으로 소급될 수 있음(추정)")
    ask("Q06", "시장 구분(KOSPI/KOSDAQ)과 종목명의 시점별 이력, 이전상장 반영 여부", "수집 시점 값만 존재", "G03")
    chk("G05", "quarterly", "금융 특수", "연결/별도", "K-IFRS 연결 기준 확인", "메타데이터 주장만 존재", "확인 불가", "consistency_checks.csv", "데이터만으로 연결/별도 구분 불가")
    n_nonc = int((q.fm_mode != 12).sum())
    fy_end = q.df_rows_vals
    chk("G06", "quarterly", "금융 특수", "결산월≠12 종목", "회계연도 정렬 방식 확인",
        f"비12월 결산 종목={n_nonc}/{q.T}. 2026Q4 값은 비12월 결산 종목에만 존재(관찰)", "확인 불가", "quarterly_fill_by_period.csv",
        "추정: 회계연도 = 회계연도 종료 연도. 달력 분기와 정렬 시 종목별 분기말 계산 필요")
    ask("Q08", "회계연도 정의(종료 연도 기준 여부)와 결산월≠12 종목의 회계분기 정렬 규칙", "2026Q4가 비12월 결산에만 존재하는 점으로 추정할 뿐 정의는 확인 불가", "G06")


def adjust_summary(d, jumps):
    s = jumps["summ"]
    rb = s["n_abs_close_vs_base_gt_limit_excl_first_day"] / max(s["n_close_vs_base_pairs_excl_first_day"], 1)
    share_reset = s["n_ret_gt_limit_and_base_ne_prev_close"] / max(s["n_abs_ret_gt_applicable_limit(+0.2pp)"], 1)
    REV["d01_rb"], REV["base_reset_share"] = float(rb), float(share_reset)
    chk("D01", "daily", "값 점검", "일별 가격제한폭 위반(기준가 대비, 2014-2023)",
        "|종가/기준가-1| ≤ 가격제한폭(2015-06-15 전 15%, 이후 30%, +0.2%p), 종목별 첫 관측일 제외. 위반 <0.01%이면 통과(S5: 제한폭은 기준가 대비)",
        f"기준가 대비 위반 {fmt(s['n_abs_close_vs_base_gt_limit_excl_first_day'])}/{fmt(s['n_close_vs_base_pairs_excl_first_day'])}쌍({rb * 100:.4f}%), 첫 관측일 위반 {fmt(s['n_abs_close_vs_base_gt_limit_first_day'])}/{fmt(s['n_first_day_pairs'])}건 별도; "
        f"전일 종가 대비 >30%={fmt(s['n_abs_ret_gt_30pct'])}, 한도 초과={fmt(s['n_abs_ret_gt_applicable_limit(+0.2pp)'])} 중 기준가≠전일종가 {fmt(s['n_ret_gt_limit_and_base_ne_prev_close'])}건({share_reset * 100:.1f}%)",
        "통과" if rb < 1e-4 else "확인 불가", "price_jump_summary.csv", "전일 종가 대비 급변은 기준가 재설정일에 집중되는지 확인. 예시는 price_jumps_sample.csv")
    chk("G04", "daily", "금융 특수", "수정주가 여부", "기업행위(분할, 액면 등) 전후 가격 연속성",
        f"기준가≠전일종가 {fmt(s['n_base_price_ne_prev_close(>0.5won)'])}건, 가격 >30% 변동 중 기준가≠전일종가 {fmt(s['n_abs_ret_gt_30pct_and_base_ne_prev_close'])}건, 가격 >30% 변동인데 시가총액 변동 <10%인 사례 {fmt(s['n_price_jump_gt_30pct_with_mktcap_change_lt_10pct'])}건(종목 {fmt(s['n_tickers_price_jump_with_flat_mktcap'])})",
        "확인 불가", "price_jump_summary.csv", "관찰: 지표는 종가가 비수정주가일 가능성을 시사. 데이터만으로 확정 불가")
    ask("Q09", "종가, 시가, 기준가의 수정주가(액면분할, 유무상증자 반영) 여부와 시가총액 산정 기준(상장주식수 갱신 시점)", "가격 불연속과 주식수 변화 패턴으로 간접 추정만 가능", "G04")
    chk("D02", "daily", "값 점검", "시가총액 내재 주식수 변동", "내재 주식수(시가총액/종가) 일간 5% 초과 변동 건수 기록",
        f"쌍={fmt(s['n_implied_share_pairs'])}, 변동>5%={fmt(s['n_implied_share_change_gt_5pct'])}, 종목={fmt(s['n_tickers_with_implied_share_change_gt_5pct'])}", "확인 불가", "price_jump_summary.csv",
        "시가총액은 상장예정주식수 포함이므로 주식수 변동이 곧 오류는 아님. 기업행위 시점 확인 필요")


def hard_summary(ds, hr, cnt, extras=None):
    for _, r in hr.iterrows():
        if r.rule == "inf":
            continue
        tag = f"{'D' if ds.name == 'daily' else 'Q'}-{r.variable[:6]}"
        viol = int(r.n_viol_total)
        if ds.name == "daily" and r.variable.startswith("시가총액"):
            A, C_, V_ = ds.X[r.variable], ds.X["종가(원)"], ds.X["거래량(주)"]
            m0 = A <= 0
            MCAP0.update(rows=int(m0.sum()), close=int((m0 & ~np.isnan(C_)).sum()), vol=int((m0 & (V_ > 0)).sum()), tickers=int(m0.any(1).sum()),
                         first=int((m0 & (np.arange(ds.P)[None, :] == ds.close_first[:, None])).sum()))
        if r.category == "점검 필요":
            st = "통과" if viol == 0 else "확인 불가"
        else:
            st = "통과" if viol == 0 else "미통과"
        chk(f"D_{ds.name[0]}_{r.variable}{r.rule}", ds.name, r.category, f"{r.variable} {r.rule}", f"{r.variable} {r.rule}인 값 0",
            f"위반={fmt(viol)}(2014-2023 {fmt(r.n_viol_2014_2023)}, 2024+ {fmt(r.n_viol_2024plus)}), 0값={fmt(r.n_zero)}, 음수={fmt(r.n_negative)}", st, "hard_rules.csv",
            "점검 필요: 오류 단정 불가, 환입 등 가능" if r.category == "점검 필요" else "")
    inf = hr[hr.rule == "inf"].iloc[0]
    chk(f"D_{ds.name[0]}_inf", ds.name, "불가능값", "inf 값", "inf 0", f"inf={int(inf.n_viol_total)}", "통과" if inf.n_viol_total == 0 else "미통과", "hard_rules.csv")


def econ_negatives(ds, cnt):
    sub = cnt[(cnt.dataset == ds.name) & (cnt.period == PRE) & (cnt.variable.isin(ECON_NEG[ds.name]))]
    txt = ", ".join(f"{r.variable}={fmt(r.n_negative)}" for r in sub.itertuples())
    chk(f"D_{ds.name[0]}_econneg", ds.name, "경제적 의미 있는 음수", "음수 PER/EPS/ROE/영업이익/자본잠식 등", "오류 아님, 건수만 기록(2014-2023)", txt, "통과",
        "value_counts.csv", "음수는 적자, 자본잠식 등 경제적 의미가 있어 제거/오류 처리 않음")


# ----------------------------------------------------------------------------- 재현
def reproduction(d, q, byvar):
    rows = []

    def add(item, rep, rec, cause=""):
        diff = (rec - rep) if isinstance(rep, (int, float)) and isinstance(rec, (int, float)) else ""
        st = "일치" if rep == rec else "불일치"
        rows.append(dict(item=item, reported=rep, recomputed=rec, diff=diff, status=st, cause_note=cause))
    add("quarterly 행 수(README: 약 13.8만)", 13.8, round(q.rows / 1e4, 1), "만 단위 반올림 비교")
    add("quarterly 열 수", 41, q.ncols)
    add("daily 행 수(README: 약 843만)", 843, round(d.rows / 1e4))
    add("daily 열 수", 16, d.ncols)
    add("종목 수(daily)", 2663, d.T)
    add("종목 수(quarterly)", 2663, q.T)
    add("기간 시작(README: 2014)", 2014, int(iso(d.days[0])[:4]))
    add("기간 종료(README: 2026)", 2026, int(iso(d.days[-1])[:4]))
    for ds in (d, q):
        adopt = json.loads(ds.meta["원본별_채택값수"])
        tot = int(sum(adopt.values()))
        nonnull = int(sum(int(ds.nn[v].sum()) for v in ds.vars))
        add(f"{ds.name} 메타데이터 원본별 채택값수 합 vs 값 열 비결측 셀 수", tot, nonnull,
            "추정: 채택값수 집계 기준(키/종목명/시장 포함 여부, 이후 NULL 처리, 우선순위 덮어쓰기)이 달라 차이 발생 가능" if tot != nonnull else "")
        if ds is q:
            add("quarterly 값 열 + 결산월 비결측 셀 수(참고)", tot, nonnull + int(q.df_rows_vals["결산월"].notna().sum()), "관찰: 결산월을 값 열로 세면 불일치, 제외하면 일치")
    add("quarterly 100% null 열 수(메타: PCR, CFPS, 자본금영업이익률)", 3, int((byvar[(byvar.dataset == "quarterly")].rate_raw == 1.0).sum()))
    add("daily 100% null 열 수(메타데이터 언급 없음, 기대 0)", 0, int((byvar[(byvar.dataset == "daily")].rate_raw == 1.0).sum()),
        "추정: 배수 4항목 원본(PBR, PER, PSR, PCR 추정)에 해당 3개 항목이 없고 증권업 원본 채택값수가 0인 것과 관련")
    r = save(pd.DataFrame(rows), "reproduction_vs_reported.csv")
    return r


# ----------------------------------------------------------------------------- 그림
def style_ax(ax):
    ax.grid(True, alpha=0.3)


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figures(d, q, byvar, yvar, cons, lag, cov):
    # Fig 1
    fig, axes = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw=dict(width_ratios=[1, 2.2]))
    for ax, ds in zip(axes, (d, q)):
        b = byvar[byvar.dataset == ds.name].sort_values("rate_raw", ascending=True)
        y = np.arange(len(b))
        ax.barh(y, b.share_outside_span * 100, color=GRAY, label="Outside observed span (before first / after last value)")
        ax.barh(y, b.share_inside_span * 100, left=b.share_outside_span * 100, color=BLUE, label="Inside observed span")
        ax.set_yticks(y)
        ax.set_yticklabels([EN[v] for v in b.variable], fontsize=8)
        tot = byvar[byvar.dataset == ds.name].n_missing.sum() / (ds.T * ds.P * len(ds.vars)) * 100
        ax.axvline(tot, color=RED, ls="--", label=f"All variables: {tot:.1f}%")
        ax.set_xlabel("Missing rate of full ticker x period grid (%)")
        ax.set_title(f"{ds.name.capitalize()} (n={fmt(ds.rows)} rows, {ds.T:,} tickers)", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Figure 1. Missing rate by variable, split by observed span\n"
                 "Full grid; observed span = first to last row with any value per ticker; gray = leading/trailing empty rows, blue = gaps inside span; descriptive", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, "fig1_missing_rate_by_variable.png")

    # Fig 2, 3 heatmaps
    for fn, ds, num in (("fig2_missing_heatmap_quarterly.png", q, 2), ("fig3_missing_heatmap_daily.png", d, 3)):
        yv = yvar[yvar.dataset == ds.name]
        piv = yv.pivot(index="variable", columns="year", values="rate_span").loc[ds.vars] * 100
        fig, ax = plt.subplots(figsize=(9 if ds is d else 10, 5.5 if ds is d else 11))
        im = ax.imshow(piv.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns, rotation=45, fontsize=8)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([EN[v] for v in piv.index], fontsize=8)
        hx = list(piv.columns).index(HOLDOUT_YEAR) - 0.5
        ax.axvline(hx, color=RED, ls="--", label=f"Holdout start: {HOLDOUT_YEAR}-01")
        ax.grid(False)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12 if ds is d else -0.05), fontsize=8)
        cb = fig.colorbar(im, ax=ax)
        cb.set_label("Missing rate within observed span (%)")
        ax.set_xlabel("Calendar year" if ds is d else "Fiscal year")
        sub = "Year x variable; within each ticker's observed span; 100% = column entirely null; 2024+ shows quality only"
        fig.suptitle(f"Figure {num}. Missing rate by year and variable ({ds.name})\n{ds.T:,} tickers, {sub}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        savefig(fig, fn)

    # Fig 4 tickers over time
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    cols = {"KOSPI": BLUE, "KOSDAQ": RED}
    dates = pd.to_datetime([iso(x) for x in d.days])
    cl = pd.DataFrame(d.nn["종가(원)"].T, index=dates)
    ax = axes[0]
    ms = cl.resample("MS").mean()
    base = np.zeros(len(ms))
    for k, m in enumerate(d.markets):
        cnt = ms.loc[:, d.mkt == k].sum(axis=1).values
        ax.fill_between(ms.index, base, base + cnt, color=cols.get(m, GRAY), alpha=0.8, label=f"{m} (n={int((d.mkt==k).sum()):,} tickers)")
        base = base + cnt
    ax.axvline(pd.Timestamp("2024-01-01"), color=RED, ls="--", label="Holdout start: 2024-01")
    ax.set_ylabel("Tickers with non-null close\n(monthly mean of daily count)")
    ax.set_title("Daily: tickers with a close price", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    xs = q.fy + (q.fq - 0.5) / 4
    base = np.zeros(q.P)
    for k, m in enumerate(q.markets):
        cnt = q.nn["매출액(천원)"][q.mkt == k].sum(0)
        ax.fill_between(xs, base, base + cnt, color=cols.get(m, GRAY), alpha=0.8, label=f"{m} (n={int((q.mkt==k).sum()):,} tickers)")
        base = base + cnt
    ax.axvline(2024, color=RED, ls="--", label="Holdout start: FY2024")
    ax.set_ylabel("Tickers with non-null revenue")
    ax.set_xlabel("Fiscal year (quarterly panel)")
    ax.set_title("Quarterly: tickers with revenue", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 4. Number of tickers with valid observations over time\n2,663-ticker fixed sample, stacked by market; growth reflects later first observations (pre-listing empty rows); descriptive", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, "fig4_valid_tickers_over_time.png")

    # Fig 5 start/end year
    dist = TABLES["observation_year_distribution.csv"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
    for ax, kind, ttl in zip(axes, ("start", "end"), ("First observation year", "Last observation year")):
        yrs = sorted(dist.year.unique())
        w = 0.4
        for j, (dsn, c) in enumerate((("daily", BLUE), ("quarterly", RED))):
            s = dist[(dist.dataset == dsn) & (dist.kind == kind)].set_index("year").n_tickers.reindex(yrs).fillna(0)
            ax.bar(np.array(yrs) + (j - 0.5) * w, s.values, w, color=c, label=f"{dsn} ({'close' if dsn=='daily' else 'any value'}, n={int(s.sum()):,})")
        ax.set_xlabel(ttl)
        ax.set_ylabel("Number of tickers")
        ax.set_title(ttl, fontsize=10)
        ax.axvline(2023.5, color=RED, ls="--", label="Holdout start: 2024")
        ax.legend(fontsize=8)
    fig.suptitle("Figure 5. Distribution of first and last observation year per ticker\n2,663 tickers; ends concentrated in the final year suggest a currently-listed sample (survivorship); descriptive", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, "fig5_observation_start_end_year.png")

    # Fig 6 consistency
    c = cons[(cons.period == PRE) & cons.check_id.isin(["E01", "E02", "E03", "E04a", "E04b", "E05", "E06", "E07", "E08", "E09", "E10"])].copy()
    lab = {"E01": "Assets = Liabilities + Equity", "E02": "Debt ratio = Debt / Equity", "E03": "Equity ratio = Equity / Assets", "E04a": "Other-capital ratio = Debt / Assets",
           "E04b": "Other-capital ratio = Debt / Equity", "E05": "Assets / Equity (%)", "E06": "Operating margin = OI / Revenue", "E07": "Net margin = NI / Revenue",
           "E08": "Operating income TTM = sum of 4Q", "E09": "EBITDA TTM = sum of 4Q", "E10": "Sign(EPS) = sign(Net income)"}
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(c))
    ax.barh(y + 0.2, c.match_rate * 100, 0.4, color=BLUE, label="Within tolerance")
    ax.barh(y - 0.2, c.match_rate_loose.fillna(c.match_rate) * 100, 0.4, color=GRAY, label="Loose tolerance (1%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab[i]} (n={int(n):,})" for i, n in zip(c.check_id, c.n_eligible)], fontsize=8)
    ax.axvline(99, color=RED, ls="--", label="99% reference")
    ax.set_xlim(0, 100.5)
    ax.set_xlabel("Match rate among eligible rows (%)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.suptitle("Figure 6. Accounting identity and ratio consistency, quarterly panel\nFiscal years 2014-2023 only; tolerance: relative 1e-3 or 1 KRW th / 0.01 pp; EPS row compares signs; descriptive", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, "fig6_consistency_match_rates.png")

    # Fig 7 lag
    fig, ax = plt.subplots(figsize=(9, 5))
    short = {"PER vs Close/EPS(4Q sum)": "PER", "PBR vs Close/BPS": "PBR", "PSR vs MktCap/Revenue(4Q sum)": "PSR",
             "MktCap/OpInc(last4Q) vs MktCap/OpInc TTM": "Mkt cap / Op. income", "MktCap/EBITDA(last4Q) vs MktCap/EBITDA TTM": "Mkt cap / EBITDA"}
    for k, v in short.items():
        s = lag[lag.target == k].sort_values("lag_days")
        if s.rate_within_5pct.notna().sum() == 0:  # daily 열이 전 구간 null이면 비교 불가, 범례에서 제외
            continue
        ax.plot(s.lag_days, s.rate_within_5pct * 100, marker="o", label=v)
    for fam, key in (("PER", "PER vs Close"), ("PBR", "PBR vs Close")):  # 연간(최근 결산) EPS/BPS 후보 중 최선
        cands = [t for t in lag.target.unique() if t.startswith(key) and "annual" in t]
        best = max(cands, key=lambda t: lag[lag.target == t].rate_within_5pct.max())
        s = lag[lag.target == best].sort_values("lag_days")
        ax.plot(s.lag_days, s.rate_within_5pct * 100, ls="--", marker="s", label=f"{fam}, annual {'EPS' if fam == 'PER' else 'BPS'} ({'prior-day' if 't-1' in best else 'same-day'} close)")
    ax.set_xlabel("Assumed days from period end to data availability (solid: quarter end, dashed: fiscal-year end)")
    ax.set_ylabel("Share of daily values within 5% of recomputed value (%)")
    ax.set_xticks(LAGS)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 7. Match between daily valuation ratios and quarterly financials by assumed reporting lag\n"
                 "2014-2023; solid = trailing 4Q sums (BPS at quarter end), dashed = latest fiscal-year EPS/BPS; diagnostic\n"
                 "Quarter end assumes fiscal year = year of fiscal-year end; Mkt cap / Op. income, Mkt cap / EBITDA omitted (daily columns entirely null)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, "fig7_lag_match.png")


# ----------------------------------------------------------------------------- OpenDART 캐시 기반 검증 (캐시 읽기 전용, API 호출과 키 접근 없음)
DART_DIR = ROOT / "data" / "raw" / "dart"
DART_URL = "https://opendart.fss.or.kr/guide/main.do"
DART = {"mode": "none", "tag": ""}
DOV: dict[str, dict] = {}  # check_id -> build_summary 덮어쓰기 항목
DART_ROWS: list[dict] = []
_REV_RANK = {"매출액": 0, "수익(매출액)": 1, "영업수익": 2, "매출": 3, "수익": 4}
_OP_NAMES = {"영업이익", "영업이익(손실)", "영업손익"}
_NI_RE = re.compile(r"^(당기|분기|반기|연결)?(당기)?순(이익|손익)(\(손실\))?$")


def dart_locate():
    for mode, base in (("full", DART_DIR), ("sample", DART_DIR / "sample")):
        if all((base / f"{n}.parquet").exists() for n in ("filings", "fin_multi")):
            return mode, base
    return "none", None


def _metric(name, sj):
    n = re.sub(r"[\s\.Ⅰ-Ⅻ·]", "", str(name))
    if sj == "BS":
        return {"자산총계": "assets", "부채총계": "debt", "자본총계": "equity"}.get(n), 0
    if sj in ("IS", "CIS"):
        if n in _REV_RANK:
            return "revenue", _REV_RANK[n]
        if n in _OP_NAMES:
            return "op", 0
        if _NI_RE.match(n):
            return "net", 0
    return None, 0


def _num(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("Float64").astype("float64")
    return pd.to_numeric(s.astype(str).str.replace(r"[,\s]", "", regex=True), errors="coerce")


def dart_fin(base):
    """fin_multi를 배치로 읽어 필요한 계정(자산, 부채, 자본, 매출, 영업이익, 순이익)만 남김."""
    pf = pq.ParquetFile(base / "fin_multi.parquet")
    want = ["stock_code", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm", "thstrm_amount", "thstrm_add_amount", "thstrm_dt"]
    cols = [c for c in want if c in pf.schema_arrow.names]
    out, cache = [], {}
    for b in pf.iter_batches(columns=cols, batch_size=1_000_000):
        df = b.to_pandas()
        df = df[df["sj_div"].isin(["BS", "IS", "CIS"])]
        if df.empty:
            continue
        keys = df["sj_div"] + "|" + df["account_nm"].astype(str)
        for k in keys.unique():
            if k not in cache:
                sj, nm = k.split("|", 1)
                cache[k] = _metric(nm, sj)
        mm = keys.map(cache)
        df = df.assign(metric=mm.map(lambda x: x[0]), rank=mm.map(lambda x: x[1]))
        df = df[df["metric"].notna()].drop(columns=["account_nm"])
        out.append(df)
    fin = pd.concat(out, ignore_index=True)
    fin["bsns_year"] = pd.to_numeric(fin["bsns_year"], errors="coerce").astype("Int64")
    fin["reprt_code"] = fin["reprt_code"].astype(str)
    fin["thstrm"] = _num(fin["thstrm_amount"])
    fin["add"] = _num(fin["thstrm_add_amount"]) if "thstrm_add_amount" in fin else np.nan
    fin["dt"] = fin["thstrm_dt"].astype(str) if "thstrm_dt" in fin else ""
    fin["sjr"] = (fin["sj_div"] != "IS").astype(int)
    fin = fin.sort_values(["rank", "sjr"]).drop_duplicates(["stock_code", "bsns_year", "reprt_code", "fs_div", "metric"])
    return fin[["stock_code", "bsns_year", "reprt_code", "fs_div", "metric", "thstrm", "add", "dt"]]


def _upd(cid, status=None, add=None):
    for r in CHECKS:
        if r["check_id"] == cid:
            old = r["status"]
            if add:
                r["result_value"] = f"{r['result_value']}; [{DART['tag']}] {add}"
            r["evidence_table"] = "consistency_checks.csv#DART"
            if status and status != old:
                r["status"] = status
                DOV.setdefault(cid, {})["status_before"] = old
            return old
    raise KeyError(cid)


def _meta(cid, definition, value_status, usability, urls, missing, ext, inferred=None, reason=None):
    o = DOV.setdefault(cid, {})
    o.update(definition_status=definition, value_status=value_status, usability=usability, source_url=";".join([*urls, DART_URL]),
             missing_vars=missing, external_check=f"{ext}; OpenDART 캐시로 검증({DART['tag']})")
    if inferred is not None:
        o["inferred"] = inferred
    if reason:
        o["change_reason"] = reason


def _vs(rate, n=None):
    return ("재계산 일치" if rate >= 0.99 else "재계산 부분 일치" if rate >= 0.5 else "재계산 불일치") + f"({rate * 100:.2f}%)"


def _row(cid, check, variant, n, n_match, rate, value=np.nan, note="", period=PRE):
    DART_ROWS.append(dict(check_id=cid, check=check, variant=variant, dataset="both", period=period, n_compared=n, n_match=n_match, match_rate=rate, value=value, note=note))


def _eom_days(period):
    y = period.str[:4].astype(int).to_numpy()
    m = period.str[5:7].astype(int).to_numpy()
    ym = ((y - 1970) * 12 + m - 1).astype("int64")
    end = (ym.astype("datetime64[M]") + 1).astype("datetime64[D]") - 1
    return (end - EPOCH).astype("int64")


def dart_checks(d, q):
    mode, base = dart_locate()
    DART["mode"] = mode
    LOG.append({"item": "dart_cache", "value": mode, "unit": ""})
    if mode == "none":
        print("[dart] 캐시 없음: DART 검증 생략", flush=True)
        return
    DART["tag"] = "전체" if mode == "full" else "표본"
    tg = DART["tag"]
    t0 = time.time()
    fil = pd.read_parquet(base / "filings.parquet")
    fin = dart_fin(base)
    LOG.append({"item": "dart_fin_rows_used", "value": len(fin), "unit": "rows"})
    codes = d.tickers
    cidx = {c: i for i, c in enumerate(codes)}
    S4_ = "https://dart.fss.or.kr/introduction/content2.do"
    # ---- 1. G02 공시 접수일
    fl = fil[fil["report_type"].isin(["사업", "반기", "분기"])].copy()
    n_bad_period = int((~fl["period"].astype(str).str.match(r"^\d{4}\.\d{2}$")).sum())  # 기간 파싱 불가 공시는 제외
    fl = fl[fl["period"].astype(str).str.match(r"^\d{4}\.\d{2}$")].copy()
    LOG.append({"item": "dart_filings_unparsed_period", "value": n_bad_period, "unit": "rows"})
    fl["rcept"] = (pd.to_datetime(fl["rcept_dt"]) - pd.Timestamp("1970-01-01")).dt.days.astype("int64")
    fl["pend"] = _eom_days(fl["period"].astype(str))
    fl["corr"] = fl["is_correction"].astype(bool)
    orig = fl[~fl["corr"]]
    first = orig.groupby(["stock_code", "report_type", "period"], as_index=False).agg(rcept=("rcept", "min"), pend=("pend", "first"))
    first["lag"] = first["rcept"] - first["pend"]
    corr_keys = set(zip(fl.loc[fl["corr"], "stock_code"], fl.loc[fl["corr"], "period"]))
    first["has_corr"] = [(a, b) in corr_keys for a, b in zip(first["stock_code"], first["period"])]
    pre_end = days_of("2023-12-31")
    pf = first[first["pend"] <= pre_end]
    tot_n = tot_ok = 0
    for rt, dl in (("분기", 45), ("반기", 45), ("사업", 90)):
        g = pf[pf["report_type"] == rt]
        if len(g) == 0:
            continue
        ok = int((g["lag"] <= dl).sum())
        tot_n += len(g)
        tot_ok += ok
        _row("G02", "G02_filing_lag", f"{rt}(기한 {dl}일)", len(g), ok, ok / len(g), float(np.percentile(g["lag"], 95)),
             f"p95={np.percentile(g['lag'], 95):.0f}일, p99={np.percentile(g['lag'], 99):.0f}일, max={g['lag'].max():.0f}일, 정정공시 존재 {g['has_corr'].mean() * 100:.1f}%")
    REV["g02_corr_biz"] = float(pf.loc[pf["report_type"] == "사업", "has_corr"].mean())
    share_dl = tot_ok / max(tot_n, 1)
    # 커버리지: 우리 분기 관측 행(2014-2023) 중 같은 종목, 기간의 원공시 존재
    qper = np.char.replace(np.datetime_as_string(q.QE.astype("datetime64[D]").astype("datetime64[M]")), "-", ".")
    have = set(zip(first["stock_code"], first["period"]))
    tt, pp = np.nonzero(q.anyv & q.pre[None, :])
    hit = sum((q.tickers[t], qper[t, p]) in have for t, p in zip(tt, pp))
    cov_g = hit / max(len(tt), 1)
    _row("G02", "G02_coverage", "분기 관측 행 중 원공시 존재", len(tt), hit, cov_g)
    REV["g02_cov"], REV["g02_n"] = float(cov_g), int(len(tt))
    g_ok = cov_g >= 0.95
    _upd("G02", "통과" if g_ok else "확인 불가", f"원공시 접수일 확보율 {cov_g * 100:.1f}%(분기 관측 행 {fmt(len(tt))}개 기준), 법정 기한 이내 접수 {share_dl * 100:.2f}%(분기, 반기 45일, 사업 90일)")
    _meta("G02", FULL, _vs(share_dl), "조건부 사용", [S4_], "없음(공시 접수일 확보)", "OpenDART 공시검색 rcept_dt",
          "추정: 공시 접수일(rcept_dt) 기준으로 정렬하면 미래정보 누출 회피 가능성. 법정 기한 이후 접수와 정정공시 존재 가능성은 별도 처리 필요",
          "OpenDART 공시 접수일 확보(원공시 커버리지 충족)" if g_ok else None)
    rc = {(a, b): c for a, b, c in zip(first.loc[first.report_type == "사업", "stock_code"], first.loc[first.report_type == "사업", "period"], first.loc[first.report_type == "사업", "rcept"])}
    # ---- 2. F04 point-in-time
    dates, D0 = d.days, d.D0
    C = d.X["종가(원)"]
    q4 = np.flatnonzero(q.fq == 4)
    eps4, bps = sum4(q.X["EPS(원)"]), q.X["BPS(원)"]
    lastpre = dates[D0 - 1]
    pit_ok = True
    pit_txt = []
    for name, daily, ann in (("PER vs 연간 EPS(분기 합)", d.X["PER(배)"], eps4), ("PBR vs 연간 말 BPS", d.X["PBR(배)"], bps)):
        res = dict(lookahead=0, b01=0, b25=0, b5p=0, near90=0, early90=0, n=0, no_switch=0, no_filing=0, amb=0)
        for t in range(d.T):
            for j, col in enumerate(q4):
                A = ann[t, col]
                fyend = q.QE[t, col]
                if not (np.isfinite(A) and A > 0) or fyend + 270 > lastpre:
                    continue
                i0, i1 = np.searchsorted(dates, fyend, "left"), np.searchsorted(dates, fyend + 270, "right")
                per, cl = daily[t, i0:i1], C[t, i0:i1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    mc = np.abs(per - cl / A) <= 0.01 * np.abs(per)
                    if j > 0 and np.isfinite(ann[t, q4[j - 1]]) and ann[t, q4[j - 1]] > 0:
                        mp = np.abs(per - cl / ann[t, q4[j - 1]]) <= 0.01 * np.abs(per)
                    else:
                        mp = np.zeros_like(mc)
                cand = np.flatnonzero(mc & ~mp)
                per_str = str(np.datetime_as_string(np.datetime64(int(fyend), "D").astype("datetime64[M]"))).replace("-", ".")
                r_ = rc.get((q.tickers[t], per_str))
                if r_ is None:
                    res["no_filing"] += 1
                    continue
                if len(cand) == 0:
                    res["no_switch"] += 1
                    continue
                ds_i = i0 + cand[0]
                diff = ds_i - np.searchsorted(dates, r_, "left")
                res["n"] += 1
                res["lookahead"] += diff < 0
                res["b01"] += 0 <= diff <= 1
                res["b25"] += 2 <= diff <= 5
                res["b5p"] += diff > 5
                n90 = abs(ds_i - np.searchsorted(dates, fyend + 90, "left")) <= 1
                res["near90"] += n90
                res["early90"] += bool(diff < 0 and n90)  # 접수일 이전 전환 중 결산일+90일 부근(고정 규칙 하의 늦은 공시 종목)
        n = max(res["n"], 1)
        _row("F04_pit", "F04_pit", name, res["n"], res["lookahead"], res["lookahead"] / n,
             note=f"전환일<접수일 {res['lookahead'] / n * 100:.2f}%, 접수일+0~1거래일 {res['b01'] / n * 100:.2f}%, +2~5 {res['b25'] / n * 100:.2f}%, +5초과 {res['b5p'] / n * 100:.2f}%, "
                  f"결산일+90일 부근(±1거래일) {res['near90'] / n * 100:.2f}%, 접수일 이전 전환 중 결산일+90일 부근 {res['early90']}/{res['lookahead']}건, 전환일 미탐지 {res['no_switch']}, 접수일 없음 {res['no_filing']}; FY2014-2022")
        ok = res["n"] > 0 and res["lookahead"] / n <= 0.01  # 연구 질문은 미래정보 누출 여부만: 사업보고서 접수일 이전 전환 비율 ≤1%
        pit_ok &= ok
        pit_txt.append(f"{name}: n={fmt(res['n'])}, 접수일 이전 전환 {res['lookahead'] / n * 100:.2f}%, 0~5거래일 {(res['b01'] + res['b25']) / n * 100:.2f}%, 5거래일 초과 {res['b5p'] / n * 100:.2f}%, 결산+90일 부근 {res['near90'] / n * 100:.2f}%, 접수일 이전 전환 {res['lookahead']}건 중 결산+90일 부근 {res['early90']}건")
        REV["pit_" + name[:3]] = (res["n"], res["lookahead"] / n, (res["b01"] + res["b25"]) / n)
    _upd("F04", "통과" if pit_ok else "확인 불가", " | ".join(pit_txt))
    _meta("F04", PART, f"재계산 {'일치' if pit_ok else '부분 일치'}(접수일 대비 전환일)", "사용 가능" if pit_ok else "조건부 사용", [S4_], "없음" if pit_ok else "공시일, 수정주가, 수정EPS/BPS 버전",
          "제공자 Q02, Q03", None if not pit_ok else None,
          "OpenDART 사업보고서 접수일 대비 배수 전환일 확인" if pit_ok else None)
    # ---- C06: 분기 값 없는 종목의 DART 재무제표 유형(CFS/OFS)
    cfs, ofs = fin[fin["fs_div"] == "CFS"], fin[fin["fs_div"] == "OFS"]
    qempty = ~q.anyv.any(axis=1)
    cfs_codes, ofs_codes = set(cfs["stock_code"]), set(ofs["stock_code"])
    fetched = set(pd.read_parquet(base / "fin_multi.parquet", columns=["stock_code"])["stock_code"])  # 수집 대상(분기 값 없는 종목 + 무작위 기준 표본)

    def cat(code):
        return "CFS 있음" if code in cfs_codes else ("OFS만" if code in ofs_codes else "DART 재무 없음")
    cats_e = pd.Series([cat(c) for c in q.tickers[qempty]]).value_counts()
    st_path = base.parent / "sample_tickers.parquet" if mode == "sample" else base / "sample_tickers.parquet"
    if not st_path.exists():
        st_path = DART_DIR / "sample_tickers.parquet"
    if st_path.exists():
        _st = pd.read_parquet(st_path)
        rep_set = set(_st.loc[_st["group"] == "rep200", "stock_code"]) if "group" in _st else set(_st["stock_code"])  # 한 종목이 여러 그룹일 수 있음
    else:
        rep_set = fetched
    base_codes = [c for c in q.tickers[~qempty] if c in fetched and c in rep_set]  # 기준 표본: 대표 표본 200종목 중 분기 값 있는 종목
    cats_o = pd.Series([cat(c) for c in base_codes]).value_counts()
    ne, no = int(qempty.sum()), len(base_codes)
    for k in ("CFS 있음", "OFS만", "DART 재무 없음"):
        _row("C06", "C06_dart_fs", f"분기 값 없는 종목: {k}", ne, int(cats_e.get(k, 0)), cats_e.get(k, 0) / max(ne, 1), period="all")
        _row("C06", "C06_dart_fs", f"대표 표본 200종목: {k}", no, int(cats_o.get(k, 0)), cats_o.get(k, 0) / max(no, 1), period="all")
    sh_ofs = cats_e.get("OFS만", 0) / max(ne, 1)
    nofs = [c for c in q.tickers[qempty] if cat(c) == "DART 재무 없음"]
    spac = np.array([bool(re.search("스팩|기업인수목적", str(d.종목명_mode[cidx[c]]))) for c in nofs], dtype=bool)
    late = np.array([bool(d.close_has[cidx[c]]) and d.days[d.close_first[cidx[c]]] > days_of("2023-12-31") for c in nofs], dtype=bool)
    rem = int((~spac & ~late).sum())
    REV["c06_ofs"] = int(cats_e.get("OFS만", 0))
    c6_ok = sh_ofs >= 0.90 or rem <= 0.05 * ne
    has_fs = int(cats_e.get("CFS 있음", 0) + cats_e.get("OFS만", 0))
    comp_txt = f"DART 재무 없음 {len(nofs)}종목 구성: 스팩/기업인수목적 명칭 {int(spac.sum())}, 첫 종가가 2023-12-31 이후(FY2023 이후 상장) {int(late.sum())}(스팩과 중복 포함), 그 외 설명되지 않음 {rem}({rem / max(ne, 1) * 100:.1f}%/346)"
    txt = (comp_txt + "; " + f"DART 재무가 있는 {has_fs}종목 중 OFS만 {cats_e.get('OFS만', 0)}종목; 분기 값 없는 {ne}종목 중 DART에 CFS 있음 {cats_e.get('CFS 있음', 0)}, OFS만 {cats_e.get('OFS만', 0)}({sh_ofs * 100:.1f}%), 재무 없음 {cats_e.get('DART 재무 없음', 0)}; "
           f"대표 표본 {no}종목은 CFS 있음 {cats_o.get('CFS 있음', 0) / max(no, 1) * 100:.1f}%, 사업연도 2023 사업보고서 기준")
    _upd("C06", "통과" if c6_ok else "확인 불가", txt)
    _upd("C02b", None, txt)
    _meta("C06", FULL, _vs(sh_ofs) if ne else "재현 불가(변수 부족: DART 값 없음)", "사용 불가", [], "없음" if c6_ok else "연결/별도 구분(fs_div), 재무제표 작성 여부", "제공자 Q12",
          "추정: 연결재무제표 미제출 종목이 연결 기준 수집에서 제외되었을 가능성(관찰: DART 별도만 존재)" if c6_ok else None,
          "OpenDART 별도(OFS)만 존재 확인(연결재무제표 미제출)" if c6_ok else None)
    _meta("C02b", FULL, _vs(sh_ofs) if ne else "재현 불가(변수 부족: DART 값 없음)", "사용 불가", [], "연결 기준 재무(OpenDART 별도(OFS) 재무로 대체 가능)", "제공자 Q12")
    # ---- 대표 표본 200종목: Q4 기준(E18)과 연결/별도(G05), 결산월=12, FY 2019/2023
    S3_ = "http://money2.daishin.com/html/Notice/2026/downloads/fnguide0119.pdf"
    fm12 = q.fm_mode == 12
    reps = [c for c in base_codes if fm12[cidx[c]]]
    tol_k = lambda o: max(1000.0, 1e-3 * abs(o))  # 천원 단위: 상대 1e-3 또는 100만원
    ann = cfs[cfs["reprt_code"] == "11011"].set_index(["stock_code", "bsns_year", "metric"])["thstrm"]
    cum9 = cfs[cfs["reprt_code"] == "11014"].set_index(["stock_code", "bsns_year", "metric"])["add"]
    annO = ofs[ofs["reprt_code"] == "11011"].set_index(["stock_code", "bsns_year", "metric"])["thstrm"]
    cand_ct = {"i": [0, 0], "ii": [0, 0], "iii": [0, 0]}
    n_unm = n_has = 0
    for var, met in (("매출액(천원)", "revenue"), ("영업이익(천원)", "op"), ("당기순이익(천원)", "net")):
        ct = {"i": [0, 0], "ii": [0, 0], "iii": [0, 0]}
        for c in reps:
            t = cidx[c]
            for y in (2019, 2023):
                col = (y - q.fy0) * 4 + 3
                o = q.X[var][t, col]
                if not np.isfinite(o) or (c, y, "assets") not in ann.index:
                    continue
                n_has += 1
                if (c, y, met) not in ann.index or not np.isfinite(ann[(c, y, met)]):
                    n_unm += 1
                    continue
                a_ = ann[(c, y, met)] / 1000
                ct["i"][0] += 1
                ct["i"][1] += abs(o - a_) <= tol_k(o)
                if (c, y, met) in cum9.index and np.isfinite(cum9[(c, y, met)]):
                    ct["ii"][0] += 1
                    ct["ii"][1] += abs(o - (a_ - cum9[(c, y, met)] / 1000)) <= tol_k(o)
                q123 = q.X[var][t, col - 3:col].sum()
                if np.isfinite(q123):
                    ct["iii"][0] += 1
                    ct["iii"][1] += abs(o - (a_ - q123)) <= tol_k(o)
        for k_, lab in (("i", "(i) 연간 누적값과 비교"), ("ii", "(ii) 연간 − 3분기 누적(S3 #00)"), ("iii", "(iii) 연간 − (우리 Q1+Q2+Q3)")):
            _row("E18", f"E18_q4_basis({met})", lab, ct[k_][0], int(ct[k_][1]), ct[k_][1] / ct[k_][0] if ct[k_][0] else np.nan, note="대표 표본 200종목, 결산월=12, FY2019/2023")
            cand_ct[k_][0] += ct[k_][0]
            cand_ct[k_][1] += ct[k_][1]
    r_ = {k_: (v[1] / v[0] if v[0] else float("nan")) for k_, v in cand_ct.items()}
    e18_ok = cand_ct["ii"][0] > 0 and r_["ii"] >= 0.90 and r_["i"] < r_["ii"]
    RATES["E18"] = float(r_["ii"]) if cand_ct["ii"][0] else 0.0
    chk("E18", "quarterly", "회계 정합성", "4분기 단독값 여부(DART 대표 표본 200종목)",
        "4분기 매출액, 영업이익, 당기순이익이 '연간 − 3분기 누적'(S3 #00)과 일치율 ≥90%이고 연간 누적값 일치율보다 높음(허용오차 상대 1e-3 또는 100만원)",
        f"(ii) 연간−3분기 누적 {r_['ii'] * 100:.1f}%(n={cand_ct['ii'][0]}), (i) 연간 누적값 {r_['i'] * 100:.1f}%(n={cand_ct['i'][0]}), (iii) 연간−(Q1+Q2+Q3) {r_['iii'] * 100:.1f}%(n={cand_ct['iii'][0]}); "
        f"계정 미매핑 {n_unm}/{n_has}; [{DART['tag']}] 대표 표본 200종목, 결산월=12, FY2019/2023, 전수 아님",
        "통과" if e18_ok else "확인 불가", "consistency_checks.csv#DART")
    _meta("E18", FULL, _vs(r_["ii"]) if cand_ct["ii"][0] else "재현 불가(변수 부족: DART 값 없음)", "사용 가능" if e18_ok else "조건부 사용", [S3_], "없음" if e18_ok else "단독/누적 정의",
          "제공자 Q04", "추정: 4분기 값은 연간 − 3분기 누적으로 산출된 단독값일 가능성(표본 기준, 전수 아님)" if e18_ok else "추정: 산출 방식이 달라 일치율이 낮을 가능성",
          "신규 점검(DART 대표 표본 200종목 Q4 기준 대조)")
    DOV["E18"]["status_before"] = "신규"
    # 연결/별도(G05): 총자산, 총부채, 총자본
    cnt = {"n": 0, "mC": 0, "mO_has": 0, "mO": 0, "both": 0, "neither": 0, "oo_n": 0, "oo_m": 0, "onlyO": 0}
    for var, met in (("총자산(천원)", "assets"), ("총부채(천원)", "debt"), ("총자본(천원)", "equity")):
        for c in reps:
            t = cidx[c]
            for y in (2019, 2023):
                col = (y - q.fy0) * 4 + 3
                o = q.X[var][t, col]
                if not np.isfinite(o):
                    continue
                if (c, y, met) not in ann.index or not np.isfinite(ann[(c, y, met)]):  # CFS 없는 기업(OFS만): 별도=연결 해당 없음
                    if (c, y, met) in annO.index and np.isfinite(annO[(c, y, met)]):
                        cnt["oo_n"] += 1
                        cnt["oo_m"] += abs(o - annO[(c, y, met)] / 1000) <= tol_k(o)
                    continue
                mc = abs(o - ann[(c, y, met)] / 1000) <= tol_k(o)
                has_o = (c, y, met) in annO.index and np.isfinite(annO[(c, y, met)])
                mo = has_o and abs(o - annO[(c, y, met)] / 1000) <= tol_k(o)
                cnt["n"] += 1
                cnt["mC"] += mc
                cnt["mO_has"] += has_o
                cnt["mO"] += mo
                cnt["both"] += bool(mc and mo)
                cnt["neither"] += bool(not mc and not mo)
                cnt["onlyO"] += bool(mo and not mc)
    nC = max(cnt["n"], 1)
    rC = cnt["mC"] / nC
    _row("G05", "G05_consolidated(대표 표본 200종목)", "CFS 일치", cnt["n"], cnt["mC"], rC, note=f"OFS 일치 {cnt['mO']}/{cnt['mO_has']}, 둘 다 일치 {cnt['both']}, 둘 다 아님 {cnt['neither']}; OFS만 있는 기업 행 OFS 일치 {cnt['oo_m']}/{cnt['oo_n']}; 총자산, 총부채, 총자본, FY2019/2023, 결산월=12")
    g5_ok = cnt["n"] > 0 and rC >= 0.95 and cnt["onlyO"] == 0  # 연구 질문: 기업 간 동일 기준(별도 기준 혼입 없음)
    _upd("G05", "통과" if g5_ok else "확인 불가", f"대표 표본 200종목 사업보고서 CFS와 분기 Q4 총자산, 총부채, 총자본 일치 {rC * 100:.2f}%(n={cnt['n']}), OFS 일치 {cnt['mO']}/{cnt['mO_has']}, 둘 다 일치 {cnt['both']}, 둘 다 아님 {cnt['neither']}; CFS 없는 기업(OFS만, 연결 해당 없음) 행의 OFS 일치 {cnt['oo_m']}/{cnt['oo_n']}; 별도(OFS)에만 일치한 행 {cnt['onlyO']}건; 대표 표본 200종목, FY2019·2023, 전수 아님")
    _meta("G05", FULL, _vs(rC) if cnt["n"] else "재현 불가(변수 부족: DART 값 없음)", "사용 가능" if g5_ok else "조건부 사용", [], "없음" if g5_ok else "연결/별도 구분(fs_div)",
          "제공자 Q07; 전수 대조는 연구 범위 밖으로 미수행", (f"추정: 표본 기준 연결 기준으로 일관 수집되었을 가능성(전수 아님). 불일치 {cnt['neither']}행은 양쪽 모두 불일치로 재작성(전기 재무 정정) 또는 수집 시점 차이 가능성(추정)") if g5_ok else None,
          f"연구 질문(기업 간 동일 기준)에 맞춰 판정 기준을 '별도 기준 혼입 없음'으로 변경, 99%→95%; 불일치 {cnt['neither']}행은 양쪽 모두 불일치" if g5_ok else None)
    for r_ in CHECKS:
        if r_["check_id"] == "G05":
            r_["criterion"] = "별도(OFS)에만 일치하는 행 0건 AND 연결(CFS) 일치율 ≥95%(대표 표본 200종목, FY2019·2023, 허용오차 상대 1e-3 또는 100만원)"
    RATES["G05"] = float(rC)
    # ---- G06 결산월: company.acc_mt, 회계연도 라벨 규칙
    comp_path = base / "company.parquet"
    if comp_path.exists():
        ac = pd.read_parquet(comp_path).set_index("stock_code")["acc_mt"].astype(str).str.zfill(2)
        nd = [c for c in q.tickers if q.fm_mode[cidx[c]] != 12]
        rp = [c for c in q.tickers if c in rep_set]
        am = {}
        for lab, grp in (("결산월≠12 종목", nd), ("대표 표본 200종목", rp)):
            m_ = [int(ac[c]) == int(q.fm_mode[cidx[c]]) for c in grp if c in ac.index]
            am[lab] = (len(m_), sum(m_))
            _row("G06", "G06_acc_mt", f"company.acc_mt = 우리 결산월({lab})", len(m_), sum(m_), sum(m_) / len(m_) if m_ else np.nan, period="all")
        # 회계연도 라벨: 우리 (FY, Q4) 총자산 vs DART 사업보고서(CFS, 없으면 OFS) 자산총계, bsns_year = FY + 오프셋
        a_fs = fin[(fin["reprt_code"] == "11011") & (fin["metric"] == "assets")].sort_values("fs_div").drop_duplicates(["stock_code", "bsns_year"]).set_index(["stock_code", "bsns_year"])
        offs = {}
        for off in (0, -1, 1):
            n_ = k_ = e_ = 0
            for c in nd:
                t = cidx[c]
                for y in range(2019, 2024):
                    col = (y - q.fy0) * 4 + 3
                    v = q.X["총자산(천원)"][t, col]
                    key = (c, y + off)
                    if np.isfinite(v) and key in a_fs.index and np.isfinite(a_fs.loc[key, "thstrm"]):
                        n_ += 1
                        hit = abs(v - a_fs.loc[key, "thstrm"] / 1000) <= tol_k(v)
                        k_ += hit
                        e_ += bool(hit and str(a_fs.loc[key, "dt"])[:4] == str(y))
            offs[off] = (n_, k_, e_)
            _row("G06", "G06_fy_label", f"결산월≠12 종목: 우리 FY = DART bsns_year {off:+d}", n_, k_, k_ / n_ if n_ else np.nan, note=f"일치 중 DART 기준일 연도 = 우리 FY: {e_}")
        best = max(offs, key=lambda o_: offs[o_][1] / offs[o_][0] if offs[o_][0] else -1)
        bn, bk, be = offs[best]
        br = bk / bn if bn else float("nan")
        am_all = am["결산월≠12 종목"]
        ar = am_all[1] / am_all[0] if am_all[0] else float("nan")
        g6_ok = bn > 0 and br >= 0.90 and ar >= 0.95
        conv = f"우리 회계연도 FY = DART bsns_year {best:+d}" + (f", 일치 {bk}건 중 {be}건에서 DART 재무 기준일 연도가 우리 FY와 같음(회계연도 = 결산 종료 연도)" if bk else "")
        _upd("G06", "통과" if g6_ok else "확인 불가",
             f"acc_mt 일치: 결산월≠12 {am_all[1]}/{am_all[0]}, 대표 표본 {am['대표 표본 200종목'][1]}/{am['대표 표본 200종목'][0]}; 비12월 결산 총자산 대조(FY2019-2023) 오프셋별 일치 " + ", ".join(f"{o_:+d}: {offs[o_][1]}/{offs[o_][0]}" for o_ in offs) + f"; {conv}")
        _meta("G06", FULL, _vs(br) if bn else "재현 불가(변수 부족: 비12월 DART 값 없음)", "사용 가능" if g6_ok else "조건부 사용", [], "없음" if g6_ok else "사업연도 결산기 정의", "제공자 Q08",
              f"추정: 공급자 회계연도 규칙이 {conv.split(',')[0]}일 가능성(비12월 결산 종목 기준)" if g6_ok else None, "OpenDART 결산월(acc_mt)과 회계연도 라벨 규칙 확인" if g6_ok else None)
    # ---- 매출액<0 행의 OpenDART 대조 (결산월=12: Q1-Q3은 3개월 단독값, Q4는 연간 − 3분기 누적)
    rv = q.X["매출액(천원)"]
    tt_, pp_ = np.nonzero(rv < 0)
    rv_df = fin[fin["metric"] == "revenue"]
    rv_th = rv_df.set_index(["stock_code", "bsns_year", "reprt_code", "fs_div"])["thstrm"]
    rv_ad = rv_df.set_index(["stock_code", "bsns_year", "reprt_code", "fs_div"])["add"]

    def _get(ser, key):
        try:
            v = ser.loc[key]
        except KeyError:
            return np.nan
        return float(v.iloc[0] if hasattr(v, "iloc") else v)
    keys = ("n", "nd", "found", "dneg", "match", "cfs", "ofs", "nonec", "m_y", "m_y1")
    nr = {PRE: dict.fromkeys(keys, 0), POST: dict.fromkeys(keys, 0)}
    for t, p in zip(tt_, pp_):
        per_ = PRE if q.fy[p] <= 2023 else POST
        r_ = nr[per_]
        r_["n"] += 1
        c, fy, fq = q.tickers[t], int(q.fy[p]), int(q.fq[p])
        r_["nonec"] += int(not fm12[t])  # 비12월 결산(참고): bsns_year y, 없으면 y-1 순으로 시도
        first, hit = None, None
        for off in ((0,) if fm12[t] else (0, -1)):
            val, basis = np.nan, ""
            for fs_ in ("CFS", "OFS"):
                if fq < 4:
                    v = _get(rv_th, (c, fy + off, {1: "11013", 2: "11012", 3: "11014"}[fq], fs_))
                else:
                    v = _get(rv_th, (c, fy + off, "11011", fs_)) - _get(rv_ad, (c, fy + off, "11014", fs_))
                if np.isfinite(v):
                    val, basis = v / 1000, fs_
                    break
            if not np.isfinite(val):
                continue
            if first is None:
                first = (val, basis, off)
            if abs(rv[t, p] - val) <= tol_k(rv[t, p]):
                hit = (val, basis, off)
                break
        if first is None:
            r_["nd"] += 1
            continue
        val, basis, off = hit or first
        r_["found"] += 1
        r_["cfs" if basis == "CFS" else "ofs"] += 1
        r_["dneg"] += val < 0
        if hit:
            r_["match"] += 1
            r_["m_y" if off == 0 else "m_y1"] += 1
    for per_, r_ in nr.items():
        _row("D_q_매출액<0", "neg_revenue_vs_dart", "음수 매출액 행의 DART 값 일치(값이 있는 행 기준)", r_["found"], r_["match"], r_["match"] / r_["found"] if r_["found"] else np.nan, period=per_,
             note=f"음수 행 {r_['n']}(결산월≠12 {r_['nonec']}), 일치 시 bsns_year=FY {r_['m_y']}/FY-1 {r_['m_y1']}, DART 값 없음 {r_['nd']}, DART 값 있음 {r_['found']}(CFS {r_['cfs']}, OFS {r_['ofs']}), DART도 음수 {r_['dneg']}")
    tot = {k: nr[PRE][k] + nr[POST][k] for k in nr[PRE]}
    m_rate = tot["match"] / tot["found"] if tot["found"] else float("nan")
    ok6 = tot["found"] > 0 and m_rate >= 0.90
    nid = "D_q_매출액(천원)<0"
    _upd(nid, "통과" if ok6 else "확인 불가",
         f"음수 {tot['n']}행(결산월≠12 {tot['nonec']}) 중 일치 시 bsns_year=FY {tot['m_y']}/FY-1 {tot['m_y1']}, DART 값 없음 {tot['nd']}, DART 값 있음 {tot['found']}(CFS {tot['cfs']}, OFS {tot['ofs']}): 값 일치 {tot['match']}({m_rate * 100 if tot['found'] else float('nan'):.1f}%), DART도 음수 {tot['dneg']}; "
         f"2014–2023 {nr[PRE]['match']}/{nr[PRE]['found']}, 2024+ {nr[POST]['match']}/{nr[POST]['found']}")
    _meta(nid, FULL, _vs(m_rate) if tot["found"] else "재현 불가(변수 부족: DART 값 없음)", "사용 가능" if ok6 else "조건부 사용", [], "없음" if ok6 else "원공시 매출액",
          "OpenDART 단일회사 재무제표 매출액 대조",
          "추정: 음수는 원공시 값 그대로이며 매출 차감, 환입 등 실제 공시값일 가능성(오류 아님)" if ok6 else "추정: 환입, 정정, 계정명 정의(금융업 영업수익 등) 차이 가능성",
          "OpenDART 원공시 매출액과 대조해 음수가 실제 공시값임을 확인" if ok6 else None)
    TABLES["dart_rows.csv"] = pd.DataFrame(DART_ROWS)
    LOG.append({"item": "step:dart", "value": round(time.time() - t0, 2), "unit": "sec"})
    print(f"[dart] {mode} 완료 {time.time() - t0:.0f}s: G02 {g_ok}, F04 {pit_ok}, C06 {c6_ok}, E18 {e18_ok}, G05 {g5_ok}", flush=True)


# ----------------------------------------------------------------------------- 통합 출력
EV = {
    "structure_overview.csv": "structure_checks.csv#overview", "dtype_check.csv": "structure_checks.csv#dtype",
    "key_patterns.csv": "structure_checks.csv#key_patterns", "duplicates_keys.csv": "structure_checks.csv#duplicates",
    "trading_calendar.csv": "structure_checks.csv#calendar", "missing_weekdays.csv": "structure_checks.csv#missing_weekday",
    "violations_name_market_not_constant.csv": "structure_checks.csv#name_market_not_constant",
    "quarterly_fill_by_period.csv": "structure_checks.csv#quarterly_fill", "survivorship_summary.csv": "structure_checks.csv#survivorship",
    "missing_overall.csv": "missing_rates.csv#overall", "missing_by_variable.csv": "missing_rates.csv#variable",
    "hard_rules.csv": "value_checks.csv#hard_rule", "value_counts.csv": "value_checks.csv#column", "daily_value_extras.csv": "value_checks.csv#daily_extra",
    "price_jump_summary.csv": "value_checks.csv#price_jump", "consistency_checks.csv": "consistency_checks.csv",
    "roe_roa_definitions.csv": "consistency_checks.csv#E11/E12", "cumulative_signature.csv": "consistency_checks.csv#E13",
    "lag_match.csv": "consistency_checks.csv#lag_match", "unit_check.csv": "consistency_checks.csv#unit_check",
    "cross_file_checks.csv": "consistency_checks.csv#cross_file", "ticker_coverage.csv": "ticker_coverage.csv",
    "ttm_mismatch_sample.csv": "violations_sample.csv", "price_jumps_sample.csv": "violations_sample.csv",
}


def write_csv(df, name):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f" and re.search(r"rate|share", c):
            df[c] = df[c].round(6)
    df.to_csv(TAB / name, index=False, encoding="utf-8-sig")


def _long(df, check, dataset="", key="", item="", value="", note=""):
    g = lambda x: df[x] if isinstance(x, str) and x in df.columns else x
    return pd.DataFrame({"dataset": g(dataset), "check": check, "key": g(key), "item": g(item), "value": g(value), "note": g(note)})


def consolidate():
    T = TABLES
    parts = []
    parts.append(_long(T["structure_overview.csv"], "overview", "dataset", "", "item", "value"))
    dt = T["dtype_check.csv"]
    dt = dt.assign(n="expected=" + dt.expected + "; match=" + dt["match"].astype(str))
    parts.append(_long(dt, "dtype", "dataset", "", "column", "actual", "n"))
    kp = T["key_patterns.csv"]
    parts.append(_long(kp.assign(v=kp["value"].astype(str)), "key_patterns", "dataset", "item", "v", "count"))
    du = T["duplicates_keys.csv"].melt(id_vars=["dataset", "key"], value_vars=["n_rows", "n_unique_keys", "n_duplicate_rows", "n_fully_duplicated_rows"], var_name="item", value_name="v")
    parts.append(_long(du, "duplicates", "dataset", "key", "item", "v"))
    ry = T["rows_by_year.csv"]
    parts.append(_long(ry.assign(y=ry.year.astype(str)), "rows_by_year", "dataset", "y", "", "n_rows"))
    cal = T["trading_calendar.csv"]
    low = cal[cal.low_coverage_flag]
    parts.append(pd.DataFrame([dict(dataset="daily", check="calendar", key="", item="n_dates_in_grid", value=len(cal), note=""),
                               dict(dataset="daily", check="calendar", key="", item="n_dates_low_coverage(<50% of started tickers have close)", value=len(low), note="")]))
    parts.append(_long(low, "calendar_low_coverage", "daily", "", "date", "share_close_of_active"))
    parts.append(_long(T["missing_weekdays.csv"], "missing_weekday", "daily", "", "missing_weekday"))
    parts.append(_long(T["violations_name_market_not_constant.csv"], "name_market_not_constant", "dataset", "column", "종목코드", "n_unique"))
    qf = T["quarterly_fill_by_period.csv"]
    qf = qf.assign(k=qf.fiscal_year.astype(str) + "Q" + qf.fiscal_quarter.astype(str)).melt(
        id_vars="k", value_vars=[c for c in qf.columns if c.startswith("n_")], var_name="item", value_name="v")
    parts.append(_long(qf, "quarterly_fill", "quarterly", "k", "item", "v"))
    parts.append(_long(T["survivorship_summary.csv"], "survivorship", "daily", "", "item", "value"))
    od = T["observation_year_distribution.csv"]
    parts.append(_long(od.assign(k=od.kind + "/" + od.basis, y=od.year.astype(str)), "obs_year_distribution", "dataset", "k", "y", "n_tickers"))
    write_csv(pd.concat(parts, ignore_index=True), "structure_checks.csv")

    bv, yv, mv = T["missing_by_variable.csv"], T["missing_by_year_variable.csv"], T["missing_by_market.csv"]
    R = []
    mk = lambda ds, basis, scope, k1, k2, nc, nm_, rate, note="": dict(dataset=ds, basis=basis, scope=scope, key1=k1, key2=k2, n_cells=nc, n_missing=nm_, rate=rate, note=note)
    for r in bv.itertuples():
        R.append(mk(r.dataset, "grid", "variable", r.variable, "", r.n_cells, r.n_missing, r.rate_raw))
        R.append(mk(r.dataset, "pre_start", "variable", r.variable, "", r.n_cells, r.n_outside_span_before, r.n_outside_span_before / r.n_cells))
        R.append(mk(r.dataset, "post_end", "variable", r.variable, "", r.n_cells, r.n_outside_span_after, r.n_outside_span_after / r.n_cells))
        R.append(mk(r.dataset, "in_span", "variable", r.variable, "", r.n_span_cells, r.n_inside_span, r.rate_inside_span))
    for ds, g in bv.groupby("dataset"):
        R.append(mk(ds, "grid", "overall", "", "", g.n_cells.sum(), g.n_missing.sum(), g.n_missing.sum() / g.n_cells.sum()))
        R.append(mk(ds, "pre_start", "overall", "", "", g.n_cells.sum(), g.n_outside_span_before.sum(), g.n_outside_span_before.sum() / g.n_cells.sum()))
        R.append(mk(ds, "post_end", "overall", "", "", g.n_cells.sum(), g.n_outside_span_after.sum(), g.n_outside_span_after.sum() / g.n_cells.sum()))
        R.append(mk(ds, "in_span", "overall", "", "", g.n_span_cells.sum(), g.n_inside_span.sum(), g.n_inside_span.sum() / g.n_span_cells.sum()))
    for r in yv.itertuples():
        R.append(mk(r.dataset, "grid", "year_variable", r.year, r.variable, r.n_cells_grid, r.n_missing_grid, r.rate_grid))
        R.append(mk(r.dataset, "in_span", "year_variable", r.year, r.variable, r.n_cells_span, r.n_missing_span, r.rate_span))
    for (ds, y), g in yv.groupby(["dataset", "year"]):
        R.append(mk(ds, "grid", "year", y, "", g.n_cells_grid.sum(), g.n_missing_grid.sum(), g.n_missing_grid.sum() / g.n_cells_grid.sum()))
        R.append(mk(ds, "in_span", "year", y, "", g.n_cells_span.sum(), g.n_missing_span.sum(), g.n_missing_span.sum() / g.n_cells_span.sum() if g.n_cells_span.sum() else np.nan))
    for r in mv.itertuples():
        R.append(mk(r.dataset, "grid", "market_variable", r.market, r.variable, r.n_cells, r.n_missing, r.rate_raw))
        R.append(mk(r.dataset, "in_span", "market_variable", r.market, r.variable, r.n_span_cells, r.n_missing_span, r.rate_inside_span))
    for (ds, m), g in mv.groupby(["dataset", "market"]):
        R.append(mk(ds, "grid", "market", m, "", g.n_cells.sum(), g.n_missing.sum(), g.n_missing.sum() / g.n_cells.sum()))
        R.append(mk(ds, "in_span", "market", m, "", g.n_span_cells.sum(), g.n_missing_span.sum(), g.n_missing_span.sum() / g.n_span_cells.sum()))
    ov = T["missing_overall.csv"]
    for r in ov[ov["item"].isin(["n_fully_empty_rows", "n_fully_empty_tickers", "n_100pct_null_columns", "100pct_null_columns"])].itertuples():
        R.append(mk(r.dataset, "", "overall_extra", r.item, "", "", "", np.nan, str(r.value)))
    write_csv(pd.DataFrame(R), "missing_rates.csv")
    write_csv(T["ticker_coverage.csv"], "ticker_coverage.csv")

    vc = [T["value_counts.csv"].assign(scope="column"), T["value_distribution_2014_2023.csv"].assign(scope="distribution"),
          T["hard_rules.csv"].assign(scope="hard_rule"), T["daily_value_extras.csv"].assign(scope="daily_extra", dataset="daily"),
          T["price_jump_summary.csv"].rename(columns={"item": "variable"}).assign(scope="price_jump", dataset="daily")]
    write_csv(pd.concat(vc, ignore_index=True), "value_checks.csv")

    C = []
    ren = {"definition": "variant", "n_eligible": "n_compared", "relerr_p50": "median_rel_err"}
    C.append(T["consistency_checks.csv"].rename(columns=ren).assign(dataset="quarterly"))
    C.append(T["roe_roa_definitions.csv"].rename(columns=ren).assign(dataset="quarterly"))
    cs = T["cumulative_signature.csv"]
    C.append(pd.DataFrame(dict(check_id="E13", check="cumulative_signature", variant=cs["item"], match_rate=cs["value_share"], dataset="quarterly", period=PRE)))
    ty = T["ttm_by_year.csv"]
    C.append(pd.DataFrame(dict(check_id="E08", check="ttm_by_year(operating income)", variant=ty.fiscal_year.astype(str), n_compared=ty.n_comparable,
                               n_match=ty.n_comparable - ty.n_mismatch, match_rate=1 - ty.mismatch_rate, n_ttm_nonnull=ty.n_ttm_nonnull,
                               n_ttm_nonnull_but_lt4q=ty.n_ttm_nonnull_but_lt4q, dataset="quarterly")))
    lg = T["lag_match.csv"]
    C.append(pd.DataFrame(dict(check_id="F04", check=lg.target, variant="lag_" + lg.lag_days.astype(str) + "d", period=PRE, n_compared=lg.n_eligible, match_rate=lg.rate_within_5pct,
                               match_rate_1pct=lg.rate_within_1pct, median_rel_err=lg.median_abs_rel_err, n_daily_nonnull=lg.n_daily_nonnull, share_eligible=lg.share_eligible,
                               dataset="both", note="match_rate = share within 5% of recomputed value")))
    un = T["unit_check.csv"]
    C.append(pd.DataFrame(dict(check_id="G07", check="unit_check(mktcap*1000/equity vs PBR)", variant="lag_" + un.lag_days.astype(str) + "d", period=PRE, n_compared=un.n, match_rate=un.share_within_x10,
                               share_within_x2=un.share_within_x2, median_log10_ratio=un.median_log10_ratio, dataset="both", note="match_rate = share within factor 10")))
    cf = T["cross_file_checks.csv"]
    C.append(pd.DataFrame(dict(check_id="F01-F03", check="cross_file", variant=cf["item"], value=cf["value"], dataset="both")))
    if "dart_rows.csv" in T:
        C.append(T["dart_rows.csv"])
    cons = pd.concat(C, ignore_index=True)
    first = ["check_id", "check", "variant", "dataset", "period", "n_compared", "n_match", "match_rate", "median_rel_err", "value"]
    write_csv(cons[first + [c for c in cons.columns if c not in first]], "consistency_checks.csv")

    S = []
    h = T["hard_rules_sample.csv"]
    S.append(pd.DataFrame(dict(check_id="D_hard_rules", dataset=h.dataset, 종목코드=h["종목코드"], date_or_quarter=h.period, column=h.variable, value=h.value, reference_value=np.nan, note=h.rule)))
    ia = T["identity_assets_mismatch_sample.csv"]
    S.append(pd.DataFrame(dict(check_id="E01", dataset="quarterly", 종목코드=ia["종목코드"], date_or_quarter=ia.회계연도.astype(str) + "Q" + ia.회계분기.astype(str), column="총자산(천원)", value=ia.lhs, reference_value=ia.rhs, note="reference = 총부채+총자본")))
    tt = T["ttm_mismatch_sample.csv"]
    S.append(pd.DataFrame(dict(check_id="E08", dataset="quarterly", 종목코드=tt["종목코드"], date_or_quarter=tt.회계연도.astype(str) + "Q" + tt.회계분기.astype(str), column="영업이익(TTM)(천원)", value=tt.ttm_col, reference_value=tt.sum_of_4q, note="reference = 연속 4개 분기 합, 무작위 200건")))
    pj = T["price_jumps_sample.csv"]
    S.append(pd.DataFrame(dict(check_id="D01", dataset="daily", 종목코드=pj["종목코드"], date_or_quarter=pj.date, column="종가 일간 수익률", value=pj.close_return, reference_value=pj.mktcap_return,
                               note="reference = 시가총액 일간 변화율; base_ne_prev_close=" + pj.base_ne_prev_close.astype(str))))
    isj = T["implied_share_jumps_sample.csv"]
    S.append(pd.DataFrame(dict(check_id="D02", dataset="daily", 종목코드=isj["종목코드"], date_or_quarter=isj.date, column="내재 주식수 변화율", value=isj.implied_share_change, reference_value=isj.close_return, note="reference = 종가 일간 수익률")))
    write_csv(pd.concat(S, ignore_index=True).groupby("check_id", sort=False).head(200), "violations_sample.csv")
    write_csv(T["reproduction_vs_reported.csv"], "reproduction_vs_reported.csv")


def verify_outputs():
    rd = lambda n: pd.read_csv(TAB / n)
    allowed = {"summary_checks.csv", "provider_questions.csv", "reproduction_vs_reported.csv", "structure_checks.csv", "missing_rates.csv",
               "value_checks.csv", "consistency_checks.csv", "ticker_coverage.csv", "violations_sample.csv", "run_log.csv"}
    found = {p.name for p in TAB.glob("*.csv")}
    assert found == allowed, found ^ allowed
    mr, st, vc = rd("missing_rates.csv"), rd("structure_checks.csv"), rd("value_checks.csv")
    for dsn in ("daily", "quarterly"):
        g = mr[(mr.dataset == dsn) & (mr.basis == "grid")]
        tot = g[g.scope == "overall"].n_missing.iloc[0]
        for sc_ in ("variable", "year", "market", "year_variable"):
            assert g[g.scope == sc_].n_missing.sum() == tot, (dsn, sc_)
        sp = mr[(mr.dataset == dsn) & (mr.basis == "in_span")]
        assert sp[sp.scope == "variable"].n_missing.sum() == sp[sp.scope == "overall"].n_missing.iloc[0] == sp[sp.scope == "year"].n_missing.sum()
        o = {b: mr[(mr.dataset == dsn) & (mr.scope == "overall") & (mr.basis == b)].n_missing.iloc[0] for b in ("grid", "pre_start", "post_end", "in_span")}
        assert o["grid"] == o["pre_start"] + o["post_end"] + o["in_span"]
        ry = st[(st.dataset == dsn) & (st.check == "rows_by_year")]
        n_rows = int(st[(st.dataset == dsn) & (st.check == "overview") & (st["item"] == "n_rows")].value.astype(float).iloc[0])
        assert ry.value.astype(float).sum() == n_rows
        col = vc[(vc.dataset == dsn) & (vc.scope == "column")]
        for v, gg in col.groupby("variable"):
            assert gg.n_nan_or_null.sum() == mr[(mr.dataset == dsn) & (mr.basis == "grid") & (mr.scope == "variable") & (mr.key1 == v)].n_missing.iloc[0]
    cov = rd("ticker_coverage.csv")
    assert len(cov) == 2663 and cov["종목코드"].is_unique
    sc = rd("summary_checks.csv")
    assert set(sc.status) <= {"통과", "미통과", "확인 불가"} and sc.check_id.is_unique
    assert list(sc.columns) == SUMMARY_COLS
    assert set(sc.check_type) <= {IT, CO, AN, IN}
    sc = sc.fillna("")
    flagged = sc.status.isin(["미통과", "확인 불가"])
    assert ((sc.importance != "") == flagged).all(), sc[(sc.importance != "") != flagged].check_id.tolist()
    assert ((sc["research_impact"] != "") == flagged).all()
    assert ((sc["followup"] != "") == (flagged | sc.check_id.isin(["G02"]))).all()
    assert sc.loc[sc.check_id == "E18", "result_value"].str.contains("대표 표본 200종목").all() and sc.loc[sc.check_id == "G05", "observed"].str.contains("대표 표본 200종목").all()
    ns = sc[(sc.status == "확인 불가")]
    resq = rd("provider_questions.csv").set_index("id")["resolution"]
    assert set(resq) <= {"해소", "문의", "직접 처리"}
    assert set(resq[resq == "문의"].index) == {"Q01", "Q09"}, resq.to_dict()
    assert (rd("provider_questions.csv")["handling"].astype(str).str.strip() != "").all()
    for r in ns.itertuples():
        qs_ = [x for x in r.question_ids.split(";") if x]
        live = any(resq[x] != "해소" for x in qs_)
        assert live or ("DART" in r.external_check or "KRX" in r.external_check or "범위 밖" in r.external_check), (r.check_id, "해소 Q만 연결, 외부 경로 없음")
    rv = sc[sc.definition_status != ""]
    assert rv.definition_status.isin(["공식 정의 확인", "공식 정의 일부 확인", "공식 정의 미확인"]).all()
    assert rv.value_status.str.startswith(("재계산 일치", "재계산 부분 일치", "재계산 불일치", "재현 불가")).all()
    assert rv.usability.isin(["사용 가능", "조건부 사용", "사용 불가", "확인 불가"]).all() and (rv.missing_vars != "").all()
    assert (sc[sc.definition_status == ""][["value_status", "missing_vars", "usability", "source_url"]] == "").all().all()
    assert all(("추정" in x or "가능성" in x) for x in sc.inferred if x != "")
    sq = {x for v in sc.question_ids for x in v.split(";") if x}
    assert sq == set(rd("provider_questions.csv")["id"]), sq ^ set(rd("provider_questions.csv")["id"])
    assert sc[sc.threshold_sensitivity != ""].shape[0] == len(set(SENS) & set(sc.check_id))
    print("status counts:", sc.status.value_counts().to_dict())
    for e in sc.evidence_table.dropna().unique():
        assert (TAB / e.split("#")[0]).exists(), e
    pq_ = rd("provider_questions.csv")
    assert {x for v in pq_.related_check_id for x in v.split(";")} <= set(sc.check_id)
    assert set(pq_.priority) <= {"높음", "중간", "낮음"}
    dup = st[(st.check == "duplicates") & (st.dataset == "daily") & (st["item"] == "n_duplicate_rows")].value.astype(float).iloc[0]
    assert f"중복 행={int(dup)}" in sc[sc.check_id == "B01a"].result_value.iloc[0]
    surv = st[(st.check == "survivorship") & (st["item"] == "n_tickers_last_close_before_2026-11-01")].value.astype(float).iloc[0]
    assert f"={int(surv)}/" in sc[sc.check_id == "G01"].result_value.iloc[0]
    assert rd("violations_sample.csv").groupby("check_id").size().max() <= 200
    from PIL import Image
    figs = list(FIG.glob("*.png"))
    assert 1 <= len(figs) <= 7
    for p in figs:
        assert round(Image.open(p).info.get("dpi", (0, 0))[0]) == 300, p
    rl = rd("run_log.csv").set_index("item")["value"]
    for k in ("daily", "quarterly"):
        assert rl[f"sha256_before_{k}"] == rl[f"sha256_after_{k}"]
    rl2 = rd("run_log.csv").set_index("item")["value"]
    if str(rl2.get("dart_cache", "none")) != "none":
        cc = rd("consistency_checks.csv")
        assert cc.check_id.isin(["G02", "F04_pit", "G05", "C06", "G06"]).sum() > 0
        assert (sc.evidence_table == "consistency_checks.csv#DART").any()
        assert sc.result_value.str.contains(r"\[(전체|표본)\]").any()
    print("verify_outputs: OK")


# ----------------------------------------------------------------------------- 요약표 구성
SUMMARY_COLS = ["check_id", "dataset", "check_type", "check_name", "criterion", "criterion_basis", "result_value", "status", "status_before",
                "change_reason", "threshold_sensitivity", "importance", "research_impact", "followup", "observed", "inferred", "external_check",
                "definition_status", "value_status", "missing_vars", "usability", "source_url", "question_ids", "evidence_table"]
IT, CO, AN, IN = "무결성", "정합성", "이상 탐지", "정보 기록"
TYPE_CO = {"E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E11", "E12", "E14", "E15", "E16", "E17", "E18", "F04", "G07"}
TYPE_AN = {"B03", "D01", "D02", "D_q_매출액(천원)<0", "G04"}
TYPE_IN = {"A08", "A10", "B04", "C01a", "C01b", "C02a", "C05", "C06", "D03", "D04", "D_d_econneg", "D_q_econneg", "E13", "F03", "G01", "G02", "G03", "G05", "G06"}
MCAP_ID = "D_d_시가총액(상장예정주식수 포함)(백만원)<=0"

B_INT = "0건 기준(무결성): 논리적 불가능 또는 정의상 성립해야 하는 조건이라 허용치 없음"
B_E = ("허용오차 상대 1e-3, 절대 1천원/0.01%p: 천원 단위, 소수 둘째 자리 반올림 오차 흡수. 99%(정합성): 공급자가 같은 원천으로 계산한 항등식, "
       "비율은 반올림과 드문 정정 외 성립해야 함. 1%는 예외 허용치로 임의 설정, 근거 문헌 없음 → threshold_sensitivity로 결론 민감도 확인")
B_DIAG = "90%(진단): 후보 정의가 대부분 행을 재현하는지 보는 진단용 임의 기준"
B_FLAG = "이상 탐지 플래그용 임의 기준, 건수만 해석"
B_INFO = "정보 기록 항목: 위반 판정 기준 없음. 통과 = 기록 완료(품질 보증 아님), 확인 불가 = 해석에 외부 정보 필요"
BASIS_ID = {
    "G01": "표본 설계 기준: 2014-2026 전 기간 모집단이면 관측이 중간에 끝나는 상장폐지 후보 종목이 있어야 함. 0개는 기준 미충족이나 원인(표본 선정 방식)은 외부 확인 필요",
    "E14": "95% 임의 기준(진단): EPS 지배주주, 당기순이익 연결 총계 기준 차이로 일부 부호 불일치 허용, 근거 문헌 없음",
    "G07": "10배(G07): 단위 오류는 1000배 수준 차이를 만들므로 자릿수 판별에 충분",
    "D01": "30%/15%(D01): KRX 가격제한폭은 기준가 대비 적용(S5, 2015-06-15 확대), +0.2%p는 호가단위 반올림 허용. 위반 비율 <0.01%이면 통과(임의 기준)",
    **{k: "허용오차 상대 1e-2: 비수정 종가와 반올림 흡수. 99% 기준은 임의 설정, 근거 문헌 없음 → threshold_sensitivity로 확인" for k in ("E15", "E16", "E17")},
    "D02": "5%(D02): 이상 탐지 플래그용 임의 기준, 건수만 해석",
    "B03": "50%(B03): 이상 탐지 플래그용 임의 기준, 건수만 해석",
    "G04": "0.5원(G04): 이상 탐지 플래그용 임의 기준, 건수만 해석",
    "E11": "99%(후보 재현): 문서화된 형태 후보가 대부분 행을 재현하는지 보는 기준, 1%는 임의 설정. 허용오차 절대 0.05%p/상대 1e-2(값이 소수 둘째 자리 %). 일치율이 높아도 공식 산식으로 단정하지 않음",
    "E12": "99%(후보 재현): 문서화된 형태 후보가 대부분 행을 재현하는지 보는 기준, 1%는 임의 설정. 허용오차 절대 0.05%p/상대 1e-2. 일치율이 높아도 공식 산식으로 단정하지 않음",
    "F04": B_DIAG + ". 가정한 lag, 주가(당일/전일), 재계산 정의(TTM, 연간)에 의존",
}
# (inferred, external_check, question)
META = {
    "A03a": ("추정: 영문자 포함 코드는 우선주 등 코드체계 가능성", "", ""), "A03b": ("추정: 영문자 포함 코드는 우선주 등 코드체계 가능성", "", ""),
    "B03": ("", "", ""), "B04": ("추정: 격자 밖 평일은 KRX 휴장일일 가능성", "KRX 휴장일 달력(제공자 Q10)", "Q10"),
    "C01a": ("추정: 관측 시작 전 빈 행은 상장 전일 가능성", "", ""), "C01b": ("추정: 관측 시작 전 빈 행은 상장 전일 가능성", "", ""),
    "C02b": ("추정: 연결재무제표 기준 수집에서 제외된 종목 가능성", "제공자 Q12; OpenDART 캐시 검증 대상: 단일회사 재무제표 fs_div(CFS/OFS)", "Q12"),
    "C03a": ("추정: 배수 4항목 원본에 해당 3개 항목이 없었을 가능성", "제공자 Q11", "Q11"),
    "C05": ("추정: 회계연도는 회계연도 종료 연도일 가능성", "제공자 Q08", "Q08"),
    "C06": ("추정: 연결재무제표를 작성하지 않는 기업이 연결 기준 수집에서 빠졌을 가능성", "제공자 Q12, Q07; OpenDART 캐시 검증 대상: 단일회사 재무제표 fs_div(CFS/OFS)", "Q07;Q12"),
    "D01": ("추정: 비수정 기업행위(분할 등), 신규상장, 거래재개 등에서 발생했을 가능성", "제공자 Q09; KRX 기업행위, 신규상장, 거래재개 자료", "Q09"),
    "D02": ("추정: 상장주식수 변경 또는 상장예정주식수 반영 시점 가능성", "제공자 Q09; KRX 상장주식수 변동 자료", "Q09"),
    "D03": ("추정: 거래정지 가능성", "", ""),
    "D_q_매출액(천원)<0": ("추정: 환입, 정정 등으로 음수가 되었을 가능성", "OpenDART 단일회사 재무제표 매출액 대조 가능(현재 미수행)", ""),
    MCAP_ID: ("추정: 상장 첫날 주식수 미반영 가능성", "제공자 Q09; KRX 상장일 주식수 자료", "Q09"),
    "E08": ("추정: 수집 제품(FnGuide Navigator vs DataGuide), 시점 차이와 S3 #00 4분기 산출 방식 차이 가능성", "제공자 Q04", "Q04"),
    "E09": ("추정: 수집 제품(FnGuide Navigator vs DataGuide), 시점 차이와 S3 #00 4분기 산출 방식 차이 가능성", "제공자 Q04", "Q04"),
    "E15": ("추정: 종가 비수정 또는 수정EPS 사용에 따른 주식수 변경 구간 차이 가능성", "제공자 Q03", ""),
    "E16": ("추정: 종가 비수정 또는 수정BPS 사용에 따른 주식수 변경 구간 차이 가능성", "제공자 Q03", ""),
    "E17": ("추정: 종가 비수정 또는 수정SPS 사용에 따른 주식수 변경 구간 차이 가능성", "제공자 Q03", ""),
    "E11": ("추정: 지배주주 자본 사용 또는 다른 산식 가능성", "제공자 Q05", "Q05"), "E12": ("추정: 다른 산식 또는 지배주주 기준 가능성", "제공자 Q05", "Q05"),
    "E14": ("추정: EPS 지배주주 기준과 당기순이익 연결 총계 기준 차이 가능성", "제공자 Q07", "Q07"),
    "F03": ("추정: 분기 데이터에 상장 이전 회계기간 값이 포함되었을 가능성", "", ""),
    "F04": ("추정: 공시 지연 반영 가능성이 있으나 낮은 일치율로 단정 불가", "제공자 Q02, Q03", "Q02;Q03"),
    "G01": ("추정: 수집 시점 현존 상장 종목만 표본에 포함되었을 가능성, 이 경우 상장폐지 종목 부재에 따른 생존편향 가능성", "제공자 Q01; KRX 상장폐지 종목 목록", "Q01"),
    "G02": ("추정: 공시일 정보 없이 사용하면 미래정보 누출 가능성", "제공자 Q02; OpenDART 캐시 검증 대상: 공시검색 rcept_dt(최초, 정정 공시일)", "Q02"),
    "G03": ("추정: 과거 시점 시장 분류가 현재 기준으로 소급되었을 가능성", "제공자 Q06; KRX KIND 이전상장 내역", "Q06"),
    "G04": ("추정: 기준가 재설정일에 급변이 집중되어 종가가 분할 등 기업행위 비수정 가격일 가능성(단정 아님)", "제공자 Q09; KRX 기업행위 자료", "Q09"),
    "G05": ("추정: 연결 기준 수집으로 연결 미작성 기업이 빠졌거나 연결, 별도가 혼재했을 가능성", "제공자 Q07, Q12; 전수 대조는 연구 범위 밖으로 미수행", "Q07;Q12"),
    "G06": ("추정: 회계연도는 회계연도 종료 연도일 가능성", "제공자 Q08", "Q08"),
}
# importance, research_impact, followup (미통과, 확인 불가 행만 사용)
IMP = {
    "G01": ("높음", "현재 상장 종목으로 연구 범위를 한정해도 생존편향은 해소되지 않음. 표본이 미래 생존에 조건부로 선정되어 과거 시점의 투자 가능 종목 집합과 다르며 성과 상향 편의가 남음", "Q01 답변 전까지 횡단면 수익률 결론 보류"),
    "G02": ("높음", "재무변수 사용 시 미래정보 누출 가능", "OpenDART 접수일(rcept_dt)로 해소(Q02)"),
    "F04": ("높음", "일별 배수의 재무 적용 시점 불명", "분기 재무를 rcept_dt 이후로 정렬해 배수 직접 계산(Q03 직접 처리)"),
    "G04": ("높음", "수익률 계산 왜곡 가능", "Q09 답변 전까지 급변 구간 플래그 유지"),
    "D01": ("높음", "수익률 계산 왜곡 가능", "Q09 답변 전까지 급변 구간 플래그 유지"),
    "C06": ("높음", "346종목 재무 분석 불가, 표본 선택 편향 가능", "연결 기준 우선, 연결 없는 종목은 OpenDART 별도(OFS) 재무로 대체하거나 제외하고 규칙 기록(Q12 직접 처리)"),
    "C02b": ("높음", "346종목 재무 분석 불가, 표본 선택 편향 가능", "연결 기준 우선, 연결 없는 종목은 OpenDART 별도(OFS) 재무로 대체하거나 제외하고 규칙 기록(Q12 직접 처리)"),
    "G05": ("높음", "연결, 별도 혼재 여부 불명", "연결 기준 우선, 연결 없는 종목은 OpenDART 별도(OFS) 재무로 대체하거나 제외하고 규칙 기록(Q12 직접 처리)"),
    "E08": ("중간", "TTM 열 2023+만, 약 10~17% 불일치", "분기 단독값 직접 합산 사용(Q04 직접 처리)"),
    "E09": ("중간", "TTM 열 2023+만, 약 10~17% 불일치", "분기 단독값 직접 합산 사용(Q04 직접 처리)"),
    "E11": ("중간", "제공 ROE, ROA 산식 불명", "FnGuide 공식 산식 재현으로 해소(Q05)"), "E12": ("중간", "제공 ROE, ROA 산식 불명", "FnGuide 공식 산식 재현으로 해소(Q05)"),
    "C03a": ("중간", "daily 3개 배수 사용 불가", "전 구간 빈 3개 열은 사용하지 않고 필요 시 직접 계산(Q11 직접 처리)"), "G03": ("중간", "시장별 분석 시 분류 오차 가능", "시장 구분을 변수, 표본 필터로 쓰지 않음(Q06 직접 처리)"),
    "G06": ("중간", "비12월 결산 55종목 분기 정렬", "비12월 결산 55종목은 분기 정렬이 필요한 분석에서 제외하거나 결산월 기준으로 직접 정렬(Q08 직접 처리)"), "D02": ("중간", "주식수 변동 시점 불명", "Q09 답변 대기"),
    "B03": ("낮음", "1거래일, 보류기간", "가격 분석에서 해당일 제외 규칙 검토, 질문 불필요"),
    MCAP_ID: ("낮음", "1,181행, 0.03% 미만", "결측 처리 규칙 결정 시 반영, Q09 답변 대기"),
    "D_q_매출액(천원)<0": ("낮음", "135행", "미일치 행은 개별 원공시 확인"),
    "E15": ("중간", "분기 이익이 연간 이익의 약 1/4이라는 가정의 근사이며 계절성, 적자, 일회성 손익이 있는 기업에는 맞지 않음; 기업별 배율은 다름. 그대로 일반 PER과 비교하거나 팩터로 쓰면 왜곡", "필요 시 기말 종가 / ΣEPS(4Q)로 재계산해 사용"), "E16": ("중간", "분기 PBR 재계산 불일치, 제공 배수 정의 불명", "분기 재무를 rcept_dt 이후로 정렬해 배수 직접 계산(Q03 직접 처리)"),
    "E18": ("중간", "4분기 값이 단독값인지 누적값인지 불명이면 분기 단위 분석 왜곡", "필요 시 연간 − 3분기 누적으로 재계산(Q04 직접 처리)"),
    "E17": ("중간", "분기 매출이 연간 매출의 약 1/4이라는 가정의 근사이며 계절성, 적자, 일회성 손익이 있는 기업에는 맞지 않음; 기업별 배율은 다름. 그대로 일반 PSR과 비교하거나 팩터로 쓰면 왜곡", "필요 시 기말 종가 / ΣSPS(4Q)로 재계산해 사용"),
}
S1 = "https://wcomp.fnguide.com/CompanyInfo/FinanceRatio?gicode=A005930"
S2 = "https://wcomp.fnguide.com/CompanyInfo/Invest?gicode=A005930"
S3 = "http://money2.daishin.com/html/Notice/2026/downloads/fnguide0119.pdf"
S4 = "https://dart.fss.or.kr/introduction/content2.do"
S5 = "https://global.krx.co.kr/contents/GLB/06/0602/0602010201/GLB0602010201T5.jsp"
# 재검토 대상: id -> (definition_status, missing_vars, usability(None=일치율로 결정), source_urls)
FULL, PART, NONE_ = "공식 정의 확인", "공식 정의 일부 확인", "공식 정의 미확인"
REVIEW = {
    "E08": (FULL, "없음", "조건부 사용", [S1, S3]), "E09": (FULL, "없음", "조건부 사용", [S1, S3]),
    "E11": (PART, "지배주주 순이익, 지배주주 자본(평균)", None, [S3, S1]), "E12": (PART, "S3 연율화 산식 상세(공개 문서에 전체 산식 없음)", None, [S3]),
    "E15": (NONE_, "수정주가, 수정EPS 산출용 수정계수", "조건부 사용", [S2]), "E16": (FULL, "수정주가, 수정BPS 산출용 수정계수", None, [S2, S3]),
    "E17": (NONE_, "수정주가, 수정SPS 산출용 수정계수", "조건부 사용", [S2]),
    "F04": (PART, "공시일, 수정주가, 수정EPS/BPS 버전", "조건부 사용", [S2, S4]),
    "D01": (FULL, "없음", "조건부 사용", [S5]), "G04": (PART, "수정계수, 기업행위 일자", "조건부 사용", [S5]),
    "D02": (NONE_, "상장주식수 변동 일자", "확인 불가", []),
    "G02": (FULL, "공시일(rcept_dt)", "조건부 사용", [S4]),
    "C06": (NONE_, "연결/별도 구분(fs_div), 재무제표 작성 여부", "사용 불가", []), "G05": (NONE_, "연결/별도 구분(fs_div)", "조건부 사용", []),
    "G03": (NONE_, "시점별 시장 분류 이력", "조건부 사용", []), "G06": (NONE_, "사업연도 결산기 정의", "조건부 사용", []),
    "D_q_매출액(천원)<0": (NONE_, "원공시 매출액", "조건부 사용", []),
}
VS_FIXED = {"G02": "재현 불가(변수 부족: 공시일)", "D02": "재현 불가(변수 부족: 상장주식수 변동 일자)", "G04": "재현 불가(변수 부족: 수정계수, 기업행위 일자)",
            "C06": "재현 불가(변수 부족: 연결/별도 구분)", "G05": "재현 불가(변수 부족: 연결/별도 구분)", "G03": "재현 불가(변수 부족: 시장 이력)",
            "G06": "재현 불가(변수 부족: 결산기 정의)", "D_q_매출액(천원)<0": "재현 불가(변수 부족: 원공시)"}
# 질문별 연결 점검 (related_check_id)
QMAP = {"Q01": ["G01"], "Q02": ["G02", "F04"], "Q03": ["F04", "E15", "E16", "E17"], "Q04": ["E08", "E09", "E18"], "Q05": ["E11", "E12"], "Q06": ["G03"], "Q07": ["G05", "E14", "C06"],
        "Q08": ["G06", "C05"], "Q09": ["G04", "D01", "D02", MCAP_ID], "Q10": ["B04"], "Q11": ["C03a"], "Q12": ["C06", "C02b", "G05"]}
STATUS_BEFORE = {}  # 상태 변경 행의 status_before는 DOV(dart_checks)에서 기록
CHANGE_REASON = {
    "D01": "가격제한폭 초과는 비수정 기업행위, 신규상장, 거래재개 등에서 발생 가능한 이상 탐지 플래그이며 원인은 외부 확인 필요(Q09)",
    "E06": "criterion 임계값 90% → 99%: 같은 유형의 비율 정의 검증과 기준 통일(상태 변화 없음)",
    "E07": "criterion 임계값 90% → 99%: 같은 유형의 비율 정의 검증과 기준 통일(상태 변화 없음)",
    "E11": "후보 격자를 S3 문서화 형태(TTM합/분기x4/누적x4/k × 평균, 기말)로 재구성, 기준 ≥99%(일치율이 높은 후보이며 공식 산식으로 단정하지 않음)",
    "E12": "후보 격자를 S3 문서화 형태(TTM합/분기x4/누적x4/k × 평균, 기말)로 재구성, 기준 ≥99%(일치율이 높은 후보이며 공식 산식으로 단정하지 않음)",
    "F04": "후보 추가: S2 스냅샷 정의(연간 EPS/BPS/SPS, 전일 종가). 기존 TTM 후보 유지",
    "E15": "신규 점검(S2 정의 기반 분기 배수 재계산)", "E16": "신규 점검(S2 정의 기반 분기 배수 재계산)", "E17": "신규 점검(S2 정의 기반 분기 배수 재계산)",
}
CHANGE_REASON_DYN = {
    "D01": "공식 기준(기준가 대비) 적용 시 가격제한폭 위반 없음; 전일 종가 대비 급변은 기준가 재설정일에 집중",
}
# 임계값 민감도: id -> (thresholds, fail_status)
SENS = {**{k: ([0.95, 0.99, 0.999], "미통과") for k in ("E01", "E02", "E03", "E05", "G07")},
        **{k: ([0.95, 0.99, 0.999], "확인 불가") for k in ("E04", "E06", "E07", "E08", "E09")},
        **{k: ([0.95, 0.99, 0.999], "확인 불가") for k in ("E11", "E12", "E15", "E16", "E17")}, "F04": ([0.80, 0.90, 0.95], "확인 불가"),
        "B03": ([0.30, 0.50, 0.70], "미통과"), "G05": ([0.95, 0.99, 0.999], "확인 불가")}


def check_type(cid):
    if cid in TYPE_CO:
        return CO
    if cid in TYPE_AN:
        return AN
    if cid in TYPE_IN:
        return IN
    return IT


def sensitivity(cid):
    if cid not in SENS or cid not in RATES:
        return ""
    ths, fail = SENS[cid]
    res = [("통과" if RATES[cid] >= t else fail) for t in ths]
    lab = ", ".join(f"{t * 100:g}%: {r}" for t, r in zip(ths, res))
    return f"{lab} → {'임계값에 둔감' if len(set(res)) == 1 else '임계값에 민감'} (기준 비율 {RATES[cid] * 100:.3f}%)"


def build_summary():
    sc = pd.DataFrame(CHECKS).sort_values("check_id", key=lambda s: s.str.replace("_", "~"), kind="stable").reset_index(drop=True)
    sc["evidence_table"] = sc["evidence_table"].map(lambda e: EV.get(e, e))
    qids = {}
    for q_, ids in QMAP.items():
        for i in ids:
            qids.setdefault(i, []).append(q_)
    rows = []
    for r in sc.itertuples():
        cid = r.check_id
        t = check_type(cid)
        if cid in BASIS_ID:
            basis = BASIS_ID[cid]
        elif t == IT:
            basis = B_INT
        elif t == IN:
            basis = B_INFO
        elif cid.startswith("E"):
            basis = B_E
        else:
            basis = B_FLAG
        inf, ext, _ = META.get(cid, ("", "", ""))
        obs = r.result_value
        if cid == MCAP_ID:
            m = MCAP0
            obs += (f"; 모두 종가 존재 {fmt(m['close'])}행, 거래량>0 {fmt(m['vol'])}행, 해당 종목 {fmt(m['tickers'])}개, "
                    f"종목의 첫 종가 관측일 {fmt(m['first'])}행 (전체 {fmt(m['rows'])}행)")
        if cid in ("E15", "E17"):
            inf = (f"추정: S2 기간 지표 정의(직전4분기 EPS, SPS)와 불일치. 제공값은 기말 종가 / 분기 단독 {'EPS' if cid == 'E15' else 'SPS'}로 재현"
                   f"(일치율 {RATES[cid] * 100:.2f}%)되며 공식 산식으로 단정하지 않음")
            obs += "; 4분기 합 후보는 거의 불일치, 분기 단독값 후보로 재현(위 결과 참조)"
        if cid == "F04":
            inf = "추정: 연간 사업보고서 공시 후 적용되는 시점 반영 구조일 가능성. 미일치는 종목별 실제 공시일 차이 가능성. 사업보고서 이전 전환은 감사보고서, 잠정실적 등 다른 공시(정기공시 목록 외)로 이미 공개된 정보일 가능성(추정)"
            obs += (f"; 일별 PER, PBR은 연간 EPS(분기 합), 연간 말 BPS 기준 후보가 lag {REV['f04_lag']}일에서 최고 일치"
                    f"({REV['f04_per'] * 100:.1f}%, {REV['f04_pbr'] * 100:.1f}%)")
        flagged = r.status != "통과"
        ds_, mv_, us_, src_ = REVIEW.get(cid, ("", "", "", []))
        vs_ = ""
        if cid in REVIEW:
            if cid in VS_FIXED:
                vs_ = VS_FIXED[cid]
            elif cid == "D01":
                vs_ = f"재계산 {'일치' if REV['d01_rb'] < 1e-4 else '부분 일치'}(기준가 대비 위반 {REV['d01_rb'] * 100:.4f}%)"
            else:
                rt = RATES[cid]
                vs_ = f"{'재계산 일치' if rt >= 0.99 else '재계산 부분 일치' if rt >= 0.5 else '재계산 불일치'}({rt * 100:.2f}%)"
            if us_ is None:
                us_ = "사용 가능" if RATES[cid] >= 0.99 else "조건부 사용"
        cr = CHANGE_REASON.get(cid, "")
        if cid in CHANGE_REASON_DYN:
            cr = CHANGE_REASON_DYN[cid]
        imp, impact, follow = IMP.get(cid, ("", "", "")) if flagged else ("", "", "")
        row = dict(check_id=cid, dataset=r.dataset, check_type=t, check_name=r.check_name, criterion=r.criterion, criterion_basis=basis,
                         result_value=r.result_value, status=r.status, status_before=STATUS_BEFORE.get(cid, r.status),
                         change_reason=cr, threshold_sensitivity=sensitivity(cid), importance=imp, research_impact=impact,
                         followup=follow, observed=obs, inferred=inf, external_check=ext, definition_status=ds_, value_status=vs_, missing_vars=mv_, usability=us_, source_url=";".join(src_),
                         question_ids=";".join(sorted(qids.get(cid, []))),
                         evidence_table=r.evidence_table)
        for k, v in DOV.get(cid, {}).items():
            if k in row:
                row[k] = v
        if cid in ("G02", "F04") and "g02_cov" in REV:
            row["inferred"] = (row["inferred"] + " " if row["inferred"] else "") + (
                f"접수일 확보가 미래정보 누출의 완전한 해소를 보장하지 않음: 사업보고서 원공시 중 {REV['g02_corr_biz'] * 100:.1f}%에 이후 정정공시가 있어 정정 이후 값으로 데이터가 갱신되었을 가능성, "
                "잠정실적, 감사보고서 등 선공개 정보 가능성, 시장 분류와 종목명의 수집 시점 소급 가능성, 표본 구성 자체의 생존편향 가능성")
        if cid == "G02" and "g02_cov" in REV:
            row["followup"] = (f"공시일 미확보 {(1 - REV['g02_cov']) * 100:.1f}%(분기 관측 행 {fmt(REV['g02_n'])}개 중) 행은 법정 기한(분기, 반기 45일, 사업 90일)에 여유일을 더한 보수적 시점을 적용하거나 "
                               "분석에서 제외하고, 선택한 규칙을 기록")
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLS)


def build_questions(sc):
    rank = {"높음": 3, "중간": 2, "낮음": 1}
    q = pd.DataFrame(QUESTIONS).drop(columns="related_check_id").sort_values("id").reset_index(drop=True)
    q["related_check_id"] = q["id"].map(lambda i: ";".join(QMAP[i]))
    imp = sc.set_index("check_id")["importance"]
    q["priority"] = q["id"].map(lambda i: max((imp.get(c, "") for c in QMAP[i]), key=lambda v: rank.get(v, 0)) or "낮음")
    st = sc.set_index("check_id")["status"]
    res = {i: "직접 처리" for i in q["id"]}
    res["Q01"] = res["Q09"] = "문의"
    res["Q02"] = "해소"
    res["Q05"] = "해소"
    if st.get("G06") == "통과":
        res["Q08"] = "해소"
    ask_topic = {
        "Q01": "상장폐지 종목(같은 기간, 같은 변수)을 추가로 받을 수 있는지",
        "Q09": "종가, 시가, 기준가가 수정주가(액면분할, 유무상증자 반영)인지. 열 이름과 메타데이터에 수정 여부 표기 없음"}
    handling = {
        "Q01": "답변 전까지 현재 상장 종목 표본임을 한계로 명시하고 수익률 결론은 생존편향 가능성을 전제로 해석",
        "Q02": "OpenDART 접수일(rcept_dt)로 해소",
        "Q03": "제공 일별 배수 대신 분기 재무값을 DART 접수일 이후로 정렬해 배수 직접 계산",
        "Q04": "TTM 열 대신 분기 단독값 4개를 직접 합산",
        "Q05": "FnGuide 공식 산식 재현으로 해소",
        "Q06": "시장 구분을 변수, 표본 필터로 쓰지 않음. 쓸 경우 수집 시점 값임을 명시",
        "Q07": "대표 표본의 연결(CFS) 일치 결과로 사용. 지배주주 기준 차이는 영향이 작아 문의 생략",
        "Q08": "비12월 결산 55종목은 분기 정렬이 필요한 분석에서 제외하거나 결산월 기준으로 직접 정렬",
        "Q09": "답변 전까지 기준가 재설정일 급변 구간 플래그 유지",
        "Q10": "제공 거래일 격자를 영업일로 사용",
        "Q11": "전 구간 비어 있는 3개 열은 사용하지 않음. 필요 시 직접 계산",
        "Q12": "연결 기준 우선, 연결이 없는 종목은 OpenDART 별도(OFS) 재무로 대체하거나 제외하고 규칙 기록"}
    q["resolution"] = q["id"].map(res)
    q["topic"] = [ask_topic.get(i, t) for i, t in zip(q["id"], q["topic"])]
    q["handling"] = q["id"].map(handling)
    return q[["id", "topic", "why_code_cannot_verify", "related_check_id", "priority", "resolution", "handling"]]


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for p in list(TAB.glob("*.csv")) + list(FIG.glob("*.png")):
        p.unlink()
    sha_before = {"daily": sha256(DAILY_PATH), "quarterly": sha256(QUARTERLY_PATH)}
    with step("load"):
        d = load_daily()
        q = load_quarterly()
    assert (d.rows, d.ncols, d.T, d.P) == (8431058, 16, 2663, 3166), (d.rows, d.ncols, d.T, d.P)
    assert (q.rows, q.ncols, q.T, q.P) == (138476, 41, 2663, 52), (q.rows, q.ncols, q.T, q.P)
    with step("missing"):
        for ds in (d, q):
            missing_core(ds)
        quarter_end_days(q)
        cal = calendar_checks(d)
        r = [missing_tables(ds) for ds in (d, q)]
        byvar = save(pd.concat([r[0][0], r[1][0]]), "missing_by_variable.csv")
        yvar = save(pd.concat([r[0][1], r[1][1]]), "missing_by_year_variable.csv")
        mvar = save(pd.concat([r[0][2], r[1][2]]), "missing_by_market.csv")
        ovr = save(pd.concat([r[0][3], r[1][3]]), "missing_overall.csv")
        missing_checks(d, q, byvar, yvar, mvar, ovr)
        cov = coverage_tables(d, q)
    with step("structure"):
        struct_checks(d, q)
        dup_checks(d, q)
    with step("values"):
        cnts, dists, hrs = [], [], []
        for ds in (d, q):
            c, di = value_checks(ds)
            h, ex = hard_rules(ds)
            cnts.append(c); dists.append(di); hrs.append(h)
            hard_summary(ds, h, c)
            econ_negatives(ds, c)
            exs = ex if ds is d else pd.concat([exs, ex])
        cnt = save(pd.concat(cnts), "value_counts.csv")
        save(pd.concat(dists), "value_distribution_2014_2023.csv")
        save(pd.concat(hrs), "hard_rules.csv")
        save(exs.head(200), "hard_rules_sample.csv")
        ex_df = daily_value_extras(d)
        save(ex_df, "daily_value_extras.csv")
        pre = ex_df[ex_df.period == PRE].set_index("item")["count"]
        for cid, it, nm, st in (("D03", "volume_zero_with_close_nonnull", "거래량=0 & 종가 존재(거래정지 지표)", "통과"),
                                ("D04", "close_nonnull_open_missing", "종가 있고 시가 결측", "통과"),
                                ("D05", "zero_price_with_volume_positive", "가격 0 & 거래량>0", "")):
            tot = int(ex_df[ex_df['item'] == it]["count"].sum())
            if cid == "D05":
                st = "통과" if tot == 0 else "미통과"
            chk(cid, "daily", "값 점검", nm, "건수 기록" if cid != "D05" else "0건",
                f"전체 {fmt(tot)}건(2014-2023 {fmt(pre[it])})", st, "daily_value_extras.csv", "정보 제공, 오류 단정 아님" if cid != "D05" else "")
        vni = int(ex_df[ex_df["item"] == "volume_nonintegral"]["count"].sum())
        chk("D06", "daily", "값 점검", "거래량 정수(주 단위)", "비정수 거래량 0", f"비정수={vni}", "통과" if vni == 0 else "미통과", "daily_value_extras.csv")
        jumps = price_jumps(d)
        adjust_summary(d, jumps)
    with step("consistency"):
        cons, cand, cum, ttm_stat = consistency(q, d)
        consistency_summary(q, cons, cand, cum, ttm_stat)
    with step("cross"):
        cross_file(d, q, jumps)
        survivorship(d, q, cov)
        lag, unit = lag_analysis(d, q)
        lag_summary(lag, unit)
        dart_checks(d, q)
    with step("repro"):
        rep = reproduction(d, q, byvar)
    with step("figures"):
        make_figures(d, q, byvar, yvar, cons, lag, cov)
    consolidate()
    sc = build_summary()
    write_csv(sc, "summary_checks.csv")
    write_csv(build_questions(sc), "provider_questions.csv")
    sha_after = {"daily": sha256(DAILY_PATH), "quarterly": sha256(QUARTERLY_PATH)}
    LOG.extend([{"item": "runtime_total", "value": round(time.time() - t0, 1), "unit": "sec"},
                {"item": "peak_memory", "value": round(peak_mem_mb(), 0), "unit": "MB"},
                {"item": "python", "value": sys.version.split()[0], "unit": ""}, {"item": "pandas", "value": pd.__version__, "unit": ""},
                {"item": "pyarrow", "value": pa.__version__, "unit": ""}, {"item": "numpy", "value": np.__version__, "unit": ""}])
    for k in sha_before:
        LOG.extend([{"item": f"sha256_before_{k}", "value": sha_before[k], "unit": ""}, {"item": f"sha256_after_{k}", "value": sha_after[k], "unit": ""}])
    assert sha_before == sha_after
    pd.DataFrame(LOG).to_csv(TAB / "run_log.csv", index=False, encoding="utf-8-sig")
    verify_outputs()
    print(f"done in {time.time() - t0:.0f}s, peak {peak_mem_mb():.0f}MB")


if __name__ == "__main__":
    main()
