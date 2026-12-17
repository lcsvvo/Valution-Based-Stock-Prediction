"""Resumable OpenDART fetcher (corp map, company, filings, major accounts).

Usage: .venv/Scripts/python.exe src/quality/dart_fetch.py [--sample]
Responses are cached per request under data/raw/dart/_raw/ (key excluded),
so reruns skip completed calls. The API key is read from env DART_API_KEY or
.env / .env.txt and is never printed or stored.
"""

from src.private_evidence import read_evidence
import argparse
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from src.quality.dart_protocol import BASE, StopFetch
else:
    from dart_protocol import BASE, StopFetch

ROOT = Path(__file__).resolve().parents[2]
DART_DIR = ROOT / "data" / "raw" / "dart"
RAW = DART_DIR / "_raw"
QUARTERLY = ROOT / "data" / "raw" / "quarterly.parquet"
YEARS = range(2015, 2027)
REPRT = ["11013", "11012", "11014", "11011"]
FATAL = {"020": "daily limit reached", "010": "unregistered key", "011": "unusable key", "012": "IP not allowed"}
MAX_RPS = 8

_lock = threading.Lock()
_last = [0.0]
STATS = Counter()
STATUS = Counter()
_key = None


def get_key():
    global _key
    if _key:
        return _key
    k = os.environ.get("DART_API_KEY")
    if not k:
        for name in (".env", ".env.txt"):
            p = ROOT / name
            if p.exists():
                for line in p.read_text(encoding="utf-8-sig").splitlines():
                    m = re.match(r"\s*(?:export\s+)?DART_API_KEY\s*=\s*(.*)", line)
                    if m:
                        k = m.group(1).strip().strip("'\"")
                        break
            if k:
                break
    if not k:
        sys.exit("DART_API_KEY not found")
    _key = k
    return k


def _throttle():
    with _lock:
        now = time.monotonic()
        wait = _last[0] + 1.0 / MAX_RPS - now
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()


def _http(endpoint, params):
    q = urllib.parse.urlencode({"crtfc_key": get_key(), **params})
    url = f"{BASE}{endpoint}?{q}"
    last = None
    for i in range(5):
        _throttle()
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                STATS["calls"] += 1
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = type(e).__name__  # never include URL (contains key)
            STATS["retries"] += 1
            time.sleep(2 ** i)
    raise RuntimeError(f"network failure on {endpoint}: {last}")


def _cache_path(endpoint, params, ext="json"):
    s = "&".join(f"{k}={params[k]}" for k in sorted(params))
    name = f"{endpoint}__{s}"
    if len(name) > 120:
        name = f"{endpoint}__{hashlib.md5(s.encode()).hexdigest()}"
    return RAW / f"{name.replace('/', '_')}.{ext}"


def call_json(endpoint, params):
    p = _cache_path(endpoint, params)
    if p.exists():
        STATS["cached"] += 1
        return json.loads(p.read_text(encoding="utf-8"))
    data = json.loads(_http(endpoint, params).decode("utf-8"))
    st = data.get("status")
    STATUS[st] += 1
    if st in FATAL:
        raise StopFetch(f"status {st}: {FATAL[st]}")
    if st not in ("000", "013"):
        STATS["errors"] += 1
        print(f"  warn: {endpoint} status={st} msg={data.get('message')}", flush=True)
        return data  # not cached; retried next run
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def load_universe():
    t = pq.read_table(QUARTERLY, columns=["종목코드"]).to_pandas()
    return sorted(t["종목코드"].astype(str).str.zfill(6).unique())


def sample_codes():
    d = pd.read_parquet(QUARTERLY)
    d["종목코드"] = d["종목코드"].astype(str).str.zfill(6)
    vals = d.columns[6:]
    nn = d.groupby("종목코드")[list(vals)].apply(lambda g: g.notna().any().any())
    empty = sorted(nn[~nn].index)[:16]
    non12 = sorted(d.loc[d["결산월"] != 12, "종목코드"].unique())[:5]
    return sorted(set(read_evidence("dart_audit_sample_codes")) | set(empty) | set(non12))


def get_corp_map(universe):
    p = RAW / "corpCode.zip"
    if not p.exists():
        raw = _http("corpCode.xml", {})
        if raw[:2] != b"PK":
            raise StopFetch("corpCode.xml did not return a zip: " + raw[:200].decode("utf-8", "replace"))
        p.write_bytes(raw)
    z = zipfile.ZipFile(p)
    root = ET.fromstring(z.read(z.namelist()[0]))
    rows = []
    for e in root.iter("list"):
        sc = (e.findtext("stock_code") or "").strip()
        if sc:
            rows.append((sc.zfill(6), e.findtext("corp_code").strip(), (e.findtext("corp_name") or "").strip(),
                         (e.findtext("modify_date") or "").strip()))
    df = pd.DataFrame(rows, columns=["stock_code", "corp_code", "corp_name", "modify_date"])
    df = df[df.stock_code.isin(universe)]
    n = df.groupby("stock_code").size().rename("n_candidates")
    df = df.sort_values(["stock_code", "modify_date"]).drop_duplicates("stock_code", keep="last")
    df = df.merge(n, on="stock_code").reset_index(drop=True)
    return df


def parallel(fn, items, workers=4):
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, items)):
            out.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(items)} calls so far={STATS['calls']}", flush=True)
    return out


def fetch_company(cmap):
    def one(r):
        d = call_json("company.json", {"corp_code": r.corp_code})
        if d.get("status") != "000":
            return None
        return dict(stock_code=r.stock_code, corp_code=r.corp_code, corp_name=d.get("corp_name"),
                    corp_cls=d.get("corp_cls"), acc_mt=d.get("acc_mt"), est_dt=d.get("est_dt"),
                    induty_code=d.get("induty_code"))
    rows = [x for x in parallel(one, list(cmap.itertuples())) if x]
    cols = ["stock_code", "corp_code", "corp_name", "corp_cls", "acc_mt", "est_dt", "induty_code"]
    df = pd.DataFrame(rows, columns=cols)
    df["acc_mt"] = df["acc_mt"].astype("string").str.zfill(2)
    return df


def parse_report(nm):
    tag = ""
    m = re.match(r"\s*(\[[^\]]+\])", nm)
    if m:
        tag = m.group(1)
    body = nm[len(tag):].strip() if tag else nm
    t = "사업" if body.startswith("사업보고서") else "반기" if body.startswith("반기보고서") \
        else "분기" if body.startswith("분기보고서") else "기타"
    pm = re.search(r"\((\d{4}\.\d{2})\)", body)
    return t, (pm.group(1) if pm else None), tag


def fetch_filings(cmap):
    def one(r):
        rows, page = [], 1
        while True:
            d = call_json("list.json", dict(corp_code=r.corp_code, bgn_de="20140101", end_de="20261128",
                                            pblntf_ty="A", page_no=page, page_count=100))
            if d.get("status") != "000":
                break
            rows += [(r.stock_code, x) for x in d["list"]]
            if page >= int(d.get("total_page", 1)):
                break
            page += 1
        return rows
    flat = [x for rs in parallel(one, list(cmap.itertuples())) for x in rs]
    out = []
    for sc, x in flat:
        t, per, tag = parse_report(x["report_nm"])
        out.append(dict(stock_code=sc, corp_code=x["corp_code"], report_nm=x["report_nm"], rcept_no=x["rcept_no"],
                        rcept_dt=x["rcept_dt"], flr_nm=x.get("flr_nm"), rm=x.get("rm"), report_type=t, period=per,
                        is_correction="정정" in tag, correction_tag=tag or None))
    cols = ["stock_code", "corp_code", "report_nm", "rcept_no", "rcept_dt", "flr_nm", "rm", "report_type",
            "period", "is_correction", "correction_tag"]
    df = pd.DataFrame(out, columns=cols)
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d", errors="coerce")
    return df


def fetch_fin(cmap, years=YEARS, reprts=REPRT):
    codes = list(cmap.corp_code)
    c2s = dict(zip(cmap.corp_code, cmap.stock_code))
    chunks = [",".join(codes[i:i + 100]) for i in range(0, len(codes), 100)]
    tasks = [(c, y, r) for y in years for r in reprts for c in chunks]

    def one(t):
        c, y, r = t
        d = call_json("fnlttMultiAcnt.json", dict(corp_code=c, bsns_year=y, reprt_code=r))
        if d.get("status") != "000":
            return []
        return [dict(x, bsns_year=y, reprt_code=r) for x in d["list"]]
    rows = [x for rs in parallel(one, tasks) for x in rs]
    cols = ["stock_code", "corp_code", "bsns_year", "reprt_code", "fs_div", "fs_nm", "sj_div", "account_nm",
            "thstrm_nm", "thstrm_dt", "thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "frmtrm_add_amount",
            "currency", "rcept_no"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["stock_code"] = df["corp_code"].map(c2s)
    for c in cols:
        if c not in df:
            df[c] = None
    df = df[cols].copy()
    for c in ["thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "frmtrm_add_amount"]:
        s = df[c].astype("string").str.replace(",", "", regex=False).str.strip()
        s = s.where(~s.isin(["", "-"]), pd.NA)
        df[c] = pd.to_numeric(s, errors="coerce").astype("Int64")
    df["bsns_year"] = df["bsns_year"].astype(int)
    return df


def make_groups(universe):
    d = pd.read_parquet(QUARTERLY)
    d["종목코드"] = d["종목코드"].astype(str).str.zfill(6)
    nn = d.groupby("종목코드")[list(d.columns[6:])].apply(lambda g: g.notna().any().any())
    emp = sorted(nn[~nn].index)
    nondec = sorted(d.loc[d["결산월"] != 12, "종목코드"].unique())
    mk = d.groupby("종목코드")["시장"].first()
    others = mk[~mk.index.isin(emp)]
    rng = np.random.default_rng(0)
    rep = []
    for m, g in others.groupby(others):  # proportional stratified, 200 total
        k = round(200 * len(g) / len(others))
        rep += list(rng.choice(sorted(g.index), k, replace=False))
    rep = sorted(rep)
    rows = [(c, mk[c], "empty346") for c in emp] + [(c, mk[c], "rep200") for c in rep]         + [(c, mk[c], "nondec55") for c in nondec]
    return pd.DataFrame(rows, columns=["stock_code", "market", "group"])


def run(sample):
    t0 = time.time()
    RAW.mkdir(parents=True, exist_ok=True)
    out = DART_DIR / ("sample" if sample else "")
    out.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    if sample:
        universe = sample_codes()
        print("sample tickers:", len(universe), universe)
    stopped = None
    try:
        cmap = get_corp_map(universe)
        cmap.to_parquet(out / "corp_map.parquet", index=False)
        unmapped = sorted(set(universe) - set(cmap.stock_code))
        print(f"mapped {len(cmap)}/{len(universe)}; unmapped: {unmapped}", flush=True)
        if sample:
            fetch_company(cmap).to_parquet(out / "company.parquet", index=False)
            print("company done", flush=True)
        else:
            grp = make_groups(universe)
            grp.to_parquet(DART_DIR / "sample_tickers.parquet", index=False)
            print(grp.group.value_counts().to_dict(), flush=True)
            g = lambda n: set(grp.stock_code[grp.group == n])
            fetch_company(cmap[cmap.stock_code.isin(g("rep200") | g("nondec55"))]).to_parquet(
                out / "company.parquet", index=False)
            print("company done", flush=True)
        fetch_filings(cmap).to_parquet(out / "filings.parquet", index=False)
        print("filings done", flush=True)
        if sample:
            fin = fetch_fin(cmap)
        else:
            sub = lambda n: cmap[cmap.stock_code.isin(g(n))]
            fin = pd.concat([fetch_fin(sub("empty346"), [2023], ["11011"]),
                             fetch_fin(sub("rep200"), [2019, 2023], ["11011", "11014"]),
                             fetch_fin(sub("nondec55"), [2022, 2023], ["11011"])], ignore_index=True)
            fin = fin.drop_duplicates(["corp_code", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm", "thstrm_nm", "thstrm_dt"])
        fin.to_parquet(out / "fin_multi.parquet", index=False)
        print("fin_multi done", flush=True)
    except StopFetch as e:
        stopped = str(e)
        print("STOPPED:", e, "- rerun to resume (cache kept)", flush=True)
    if sample and not stopped:
        (DART_DIR / "_SAMPLE_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    print("calls:", STATS["calls"], "cached:", STATS["cached"], "retries:", STATS["retries"],
          "errors:", STATS["errors"], "statuses(new calls):", dict(STATUS), f"runtime {time.time() - t0:.0f}s")
    return stopped


def run_negrev():
    """Add tickers with negative 매출액(천원) to sample_tickers and append their DART rows to fin_multi."""
    t0 = time.time()
    d = pd.read_parquet(QUARTERLY)
    d["종목코드"] = d["종목코드"].astype(str).str.zfill(6)
    neg = d[d["매출액(천원)"] < 0]
    need = {}  # (year, reprt) -> set(stock_code)
    for r in neg.itertuples():
        y, k, sc = int(r.회계연도), int(r.회계분기), r.종목코드
        reps = {1: ["11013"], 2: ["11012"], 3: ["11014"], 4: ["11011", "11014"]}[k]
        years = [y] + ([y - 1] if k == 4 and r.결산월 != 12 else [])
        for yy in years:
            for rp in reps:
                need.setdefault((yy, rp), set()).add(sc)
    cmap = pd.read_parquet(DART_DIR / "corp_map.parquet")
    parts = []
    try:
        for (yy, rp), scs in sorted(need.items()):
            parts.append(fetch_fin(cmap[cmap.stock_code.isin(scs)], [yy], [rp]))
    except StopFetch as e:
        print("STOPPED:", e)
    codes = sorted(neg["종목코드"].unique())
    mk = d.groupby("종목코드")["시장"].first()
    st = pd.read_parquet(DART_DIR / "sample_tickers.parquet")
    st = st[st.group != "negrev"]
    add = pd.DataFrame({"stock_code": codes, "market": [mk[c] for c in codes], "group": "negrev"})
    pd.concat([st, add], ignore_index=True).to_parquet(DART_DIR / "sample_tickers.parquet", index=False)
    old = pd.read_parquet(DART_DIR / "fin_multi.parquet")
    new = pd.concat([old] + parts, ignore_index=True)
    new = new.drop_duplicates(["corp_code", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm",
                               "thstrm_nm", "thstrm_dt"])
    new.to_parquet(DART_DIR / "fin_multi.parquet", index=False)
    print(f"negrev rows={len(neg)} tickers={len(codes)} request-sets={len(need)} fin rows {len(old)} -> {len(new)}",
          "calls:", STATS["calls"], "cached:", STATS["cached"], "statuses:", dict(STATUS),
          f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--negrev", action="store_true", help="append fin rows for negative-revenue tickers")
    a = ap.parse_args()
    if a.negrev:
        run_negrev()
        sys.exit(0)
    sys.exit(1 if run(a.sample) else 0)
