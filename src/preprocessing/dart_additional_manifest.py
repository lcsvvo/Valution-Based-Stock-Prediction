"""Freeze and enrich the exact STEP 24 PR #83 collection cohort."""

import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from src.quality.filing_archive import atomic_bytes

TARGET_COUNT = 16_036
SEED = 242420
PR83_TARGET_SHA256 = "0d13d0ced0a9a18d140f2719312638b34bc7172907125dcfcf5aae95a7240075"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def space_labels(row, config):
    start, end = int(row.dt_first[:4]), int(row.dt_last[:4])
    return "|".join(
        name for name, bounds in (("development", config["development_years"]),
                                  ("internal_validation", config["validation_years"]))
        if start <= bounds[1] and end >= bounds[0]
    )


def freeze(source, output, receipts, api_cache, config):
    source_sha = digest(source)
    if source_sha != PR83_TARGET_SHA256:
        raise ValueError("candidate CSV differs from the sealed PR #83 source")
    manifest = pd.read_csv(source, dtype={"receipt": str, "corp_code": str, "report_code": str},
                           keep_default_na=False)
    if (manifest.receipt.nunique() != TARGET_COUNT or
            not manifest.receipt.str.fullmatch(r"[0-9]{14}").all() or
            not manifest.corp_code.str.fullmatch(r"[0-9]{8}").all()):
        raise ValueError("invalid fixed target count or identifier")
    if manifest.duplicated(["receipt", "scope"]).any():
        raise ValueError("duplicate receipt/scope target")
    for column in ("corp_code", "period_end", "receipt_date", "fiscal_year", "report_code"):
        if manifest.groupby("receipt")[column].nunique().gt(1).any():
            raise ValueError(f"conflicting {column} for a receipt")
    source_columns = ["rcept_no", "corp_code", "ticker", "correction_tag", "task", "cached_current_accounts"]
    lookup = pd.read_parquet(receipts, columns=source_columns).rename(columns={"rcept_no": "receipt"})
    manifest = manifest.merge(lookup, on=["receipt", "corp_code"], validate="many_to_one", how="left")
    api_ids = set(pd.read_parquet(api_cache, columns=["rcept_no"]).rcept_no.dropna())
    manifest["existing_api_cache"] = manifest.receipt.isin(api_ids)
    manifest["sample_split"] = [space_labels(row, config) for row in manifest.itertuples(index=False)]
    if (manifest.sample_split.eq("").any() or
            manifest.receipt_date.ge(str(config["holdout_first_year"])).any()):
        raise ValueError("receipt or sample window outside study")
    manifest["collection_status"] = "pending"
    manifest["retry_count"] = 0
    manifest["failure_reason"] = ""
    manifest = manifest.rename(columns={"receipt": "rcept_no", "ticker": "stock_code",
                                        "scope": "fs_div", "financial_available_on": "available_on"})
    manifest = manifest.sort_values(["rcept_no", "fs_div"])
    data = manifest.to_csv(index=False, lineterminator="\n").encode()
    manifest_path = output / "targets.csv"
    if manifest_path.exists() and manifest_path.read_bytes() != data:
        raise ValueError("sealed manifest differs from this run's inputs")
    atomic_bytes(manifest_path, data)
    checks = {"source_sha256": source_sha, "manifest_sha256": hashlib.sha256(data).hexdigest(),
              "scope_rows": len(manifest), "fixed_receipts": manifest.rcept_no.nunique()}
    atomic_bytes(output / "target_checks.json", (json.dumps(checks, indent=2) + "\n").encode())
    return manifest


def pilot_receipts(targets, count=50):
    """Seed each nonempty stratum, then fill from a deterministic permutation."""
    shuffled = targets.sample(frac=1, random_state=SEED)
    selected = set()
    for column in ("fs_div", "report_code", "correction_tag", "sample_split", "market"):
        if column in shuffled:
            selected.update(shuffled.dropna(subset=[column]).drop_duplicates(column).rcept_no)
    selected.update(shuffled[shuffled.receipt_date.str.startswith("2014-")].head(10).rcept_no)
    selected.update(shuffled[shuffled.sample_split.str.contains("internal_validation")].head(10).rcept_no)
    selected.update(shuffled[shuffled.pending_variables.str.contains("debt_to_equity")].head(5).rcept_no)
    ordered = shuffled.rcept_no.drop_duplicates().tolist()
    chosen = [number for number in ordered if number in selected][:count]
    remaining = (number for number in ordered if number not in selected)
    chosen.extend(number for _, number in zip(range(count - len(chosen)), remaining))
    return chosen
