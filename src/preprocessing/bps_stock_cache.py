"""Read PR #52 stock-count responses by the original request key."""

import hashlib
import io
import json
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

TIMING = Path("data/processed/09_pre_eda_financial_readiness/filing_timing.parquet")
ARCHIVES = "data/raw/18_full_recovery/archives"
COUNTS = ["issued_common", "treasury_common", "outstanding_common"]


def stock_counts(payload, receipt, corp_code, period_end):
    """Require the receipt, issuer and settlement of the reported stock table."""
    if payload.get("status") != "000":
        return None
    records = {}
    for row in payload.get("list", ()):
        if (row.get("rcept_no") != receipt or row.get("corp_code") != corp_code
                or re.sub(r"[.\-\s]", "", row.get("stlm_dt") or "") != period_end.strftime("%Y%m%d")):
            return None
        label = re.sub(r"\s+", "", row.get("se") or "")
        if label in records:
            return None
        records[label] = [str(row.get(field, "")).strip().replace(",", "")
                          for field in ("istc_totqy", "tesstk_co", "distb_stock_co")]
    common = records.get("보통주") or records.get("보통주식")
    total = records.get("합계") or records.get("총계")
    if not common or common != total or not all(re.fullmatch(r"[0-9]+", value) for value in common):
        return None
    issued, treasury, outstanding = map(int, common)
    if issued - treasury == outstanding and outstanding > 0:
        return issued, treasury, outstanding
    return None


def _manifest(revision, name):
    payload = subprocess.check_output(["git", "show", f"{revision}:{ARCHIVES}/{name}_manifest.csv"])
    return pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")


def reuse_stock_cache(history, revision):
    common_git = Path(subprocess.check_output(["git", "rev-parse", "--git-common-dir"], text=True).strip())
    bundles = _manifest(revision, "bundle")
    locations = {}
    for bundle, sha in bundles[["bundle", "sha256"]].itertuples(index=False, name=None):
        pointer = common_git / "lfs" / "objects" / sha[:2] / sha[2:4] / sha
        checkout = Path(ARCHIVES) / bundle
        for path in (pointer, checkout):
            if path.is_file() and path.stat().st_size > 1024:
                locations[bundle] = path
                break
    if not locations:
        print("PR #52 stock-response ZIPs unavailable locally", flush=True)
        return pd.DataFrame(columns=["rcept_no", "status", "source"])
    manifest = _manifest(revision, "file")
    manifest = manifest.loc[manifest.relative_path.str.contains("/stockTotqySttus.json__", regex=False)].copy()
    manifest["filename"] = manifest.relative_path.str.rsplit("/", n=1).str[-1]
    files = manifest.set_index("filename")[["bundle", "relative_path", "sha256"]]
    timing = pd.read_parquet(TIMING, columns=["rcept_no", "source_bsns_year", "source_fye_assumed"])
    select = (history.version_verified & history.issued_common.isna()
              & history.equity.notna() & history.period_end.dt.year.between(2018, 2023))
    targets = history.loc[select, ["rcept_no", "corp_code", "period_end", "report_code"]].merge(
        timing.loc[timing.source_fye_assumed.eq(False)].dropna(subset=["source_bsns_year"]),
        on="rcept_no", validate="one_to_one",
    )
    results = []
    indices = history.set_index("rcept_no").index
    with ExitStack() as stack:
        archives = {bundle: stack.enter_context(ZipFile(path)) for bundle, path in locations.items()}
        for row in targets.itertuples(index=False):
            query = f"bsns_year={int(row.source_bsns_year)}&corp_code={row.corp_code}&reprt_code={row.report_code}"
            filename = f"stockTotqySttus.json__{hashlib.sha256(query.encode('ascii')).hexdigest()}.json"
            status, source = "not_in_pr52_archive", None
            if filename in files.index:
                bundle, member, sha = files.loc[filename]
                status, source = "bundle_missing", f"{bundle}/{filename}"
                if bundle in archives:
                    raw = archives[bundle].read(member)
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError(f"PR #52 cached payload hash mismatch: {source}")
                    payload = json.loads(raw)
                    counts = stock_counts(payload, row.rcept_no, row.corp_code, row.period_end)
                    status = "version_or_share_class_unconfirmed" if payload.get("status") == "000" else "api_no_value"
                    if counts is not None:
                        index = history.index[indices.get_loc(row.rcept_no)]
                        history.loc[index, COUNTS] = counts
                        history.loc[index, "share_source"] = source
                        status = "reused"
            results.append((row.rcept_no, status, source))
    return pd.DataFrame(results, columns=["rcept_no", "status", "source"])
