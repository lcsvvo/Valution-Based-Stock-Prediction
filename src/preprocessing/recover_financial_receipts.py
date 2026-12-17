"""Recover missing filing vintages by exact receipt, using local archives first."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from decimal import Decimal
import hashlib
import io
from pathlib import Path
import time
from zipfile import BadZipFile, ZipFile

from lxml import etree
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .collect_financial_gaps import (
    DOC_MANIFEST, DOCS, api_key, fetch_original, original_targets, quota_used_today, record,
)
from .dart_additional_collection import receipt_documents
from .dart_account_aliases import ACCOUNT_MAPPING_VERSION, CAPEX_PURCHASES
from .dart_additional_facts import XBRL_ACCOUNTS, duration_role, parse_document, valuation_account
from .dart_additional_fallback import parse as parse_xbrl
from .dart_additional_parse import LONG_SCHEMA
from .filing_facts import ASSETS, LIABILITIES, OPERATING, REVENUE, xml


STEP10 = Path("data/raw/10_filing_financials/archives")
FOLDERS = {"document": "original_zip", "xbrl": "xbrl_zip"}
BASIC = {ASSETS, LIABILITIES, REVENUE, OPERATING, "operating_cash_flow"}
SCHEMA = LONG_SCHEMA.append(pa.field("archive_kind", pa.string())).append(pa.field("archive_location", pa.string()))
STATUS_COLUMNS = ["receipt", "corp_code", "scope", "period_end", "api_result",
                  "archive_kinds", "account_rows", "missing_core_accounts", "missing_capex_accounts", "state"]


def local_sources(output, wanted):
    sources = defaultdict(list)
    for kind, folders in (
        ("document", [output / FOLDERS["document"], DOCS]),
        ("xbrl", [output / FOLDERS["xbrl"]]),
    ):
        for folder in folders:
            for path in folder.glob("*.zip"):
                if path.stem in wanted:
                    sources[path.stem].append((kind, path, None, None))
    if DOC_MANIFEST.is_file():
        manifest = pd.read_csv(DOC_MANIFEST, dtype={"rcept_no": str})
        for row in manifest.loc[
                manifest.rcept_no.isin(wanted) & manifest.kind.eq("document")].itertuples(index=False):
            path = DOC_MANIFEST.parent / row.archive
            if path.is_file() and path.stat().st_size > 1024:
                sources[row.rcept_no].append(("document", path, row.member, row.sha256))
    manifest_path = STEP10 / "file_manifest.csv"
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path)
        for row in manifest.itertuples(index=False):
            member = Path(row.relative_path)
            if member.suffix == ".zip" and member.stem in wanted and member.parts[0] in FOLDERS:
                path = STEP10 / row.bundle
                if path.is_file() and path.stat().st_size > 1024:
                    sources[member.stem].append((member.parts[0], path, row.relative_path, None))
    return sources


def document_cover(raw, receipt):
    with ZipFile(io.BytesIO(raw)) as archive:
        members = receipt_documents(archive, receipt)
        main = next((name for name in members if Path(name).name.lower() == receipt + ".xml"), None)
        if main is None:
            return None, None
        root = xml(archive.read(main), recover=True)
    if root is None:
        return None, None
    corp = set(root.xpath("//COMPANY-NAME/@AREGCIK"))
    ends = set(root.xpath("//COVER//*[@AUNIT='PERIODTO']/@AUNITVALUE"))
    return next(iter(corp)) if len(corp) == 1 else None, next(iter(ends)) if len(ends) == 1 else None


def exact_accounts(kind, raw, meta):
    """Require the target issuer, report period, scope and current monetary context."""
    checksum = hashlib.sha256(raw).hexdigest()
    end = pd.Timestamp(meta["period_end"]).date()
    source = io.BytesIO(raw)
    if kind == "document":
        if document_cover(raw, meta["rcept_no"]) != (meta["corp_code"], end.strftime("%Y%m%d")):
            return []
        facts, core, checks = parse_document(source, meta, checksum)
        blocked = {scope for scope, result in checks["scopes"].items() if result["conflicting"]}
        accepted = "parsed"
        for item in facts:
            item["normalized_account"] = item["normalized_account"] or valuation_account(
                item["account_id"], item["account_nm"], item["fs_div"], item["sj_div"])
            if (item["sj_div"] == "CF" and item["normalized_account"] in CAPEX_PURCHASES
                    and item["normalized_amount"] is not None):
                item["normalized_amount"] = str(-abs(Decimal(item["normalized_amount"])))
    else:
        core, facts, _ = parse_xbrl(source, meta, checksum, "exact_receipt")
        blocked = {item["fs_div"] for item in core if item["validation_status"] == "balance_conflict"}
        accepted = "parsed_xbrl_context"
        for item in facts:
            prefix, _, concept = item["account_id"].partition(":")
            if (prefix.lower() in {"ifrs", "ifrs-full", "dart"} and concept in XBRL_ACCOUNTS
                    and "ComponentsOfEquityAxis" not in item["account_detail"]):
                item["normalized_account"], item["sj_div"] = XBRL_ACCOUNTS[concept]
                if item["normalized_account"] in CAPEX_PURCHASES:
                    item["normalized_amount"] = str(-abs(Decimal(item["normalized_amount"])))
    # The core parser handles canonical statement labels and exact-period
    # parent interests that the long-form parser can miss.
    for item in core:
        if item["validation_status"] != "eligible":
            continue
        subtype, role = duration_role(item["period_start"], item["period_end"], end, [])
        facts.append(item | {"sj_div": item["source_table"], "period_type": subtype, "value_role": role,
                             "raw_amount": item["normalized_amount"], "validation_status": accepted})
    unique = {}
    for item in facts:
        scope, metric = item["fs_div"], item["normalized_account"]
        if (scope not in meta["scopes"] or item["period_end"] != end or item["value_role"] != "current"
                or item["validation_status"] != accepted or item["currency"] != "KRW" or not metric):
            continue
        if scope in blocked and item["period_start"] is None:
            continue
        if item["sj_div"] not in {"BS", "IS", "CIS", "CF"}:
            continue
        key = (scope, metric, item["period_start"], item["normalized_amount"])
        unique.setdefault(key, item | {"archive_kind": kind, "validation_status": "parsed"})
    return list(unique.values())


def complete(facts, scopes):
    required = BASIC | CAPEX_PURCHASES
    covered = defaultdict(set)
    for item in facts:
        covered[item["fs_div"]].add(item["normalized_account"])
    return all(required.issubset(covered[scope]) for scope in scopes)


def read_source(stacks, bundles, path, member):
    if member is None:
        return path.read_bytes()
    if path not in bundles:
        bundles[path] = stacks.enter_context(ZipFile(path))
    return bundles[path].read(member)


def download_archive(db, output, libraries, kind, meta, key, session):
    receipt = meta["rcept_no"]
    report = meta["report_code"] if kind == "xbrl" else None
    response, result = fetch_original(libraries[kind], receipt, key, session, report_code=report)
    raw = None
    if result[1] in {"document_saved", "xbrl_saved"}:
        raw = response.raw
        folder = output / FOLDERS[kind]
        folder.mkdir(exist_ok=True)
        target = folder / f"{receipt}.zip"
        staging = target.with_suffix(".tmp")
        staging.write_bytes(raw)
        staging.replace(target)
    record(db, f"{kind}:{receipt}", receipt, f"opendartreader_{kind}", None, result, response.calls)
    return raw, result[1], response.calls


@contextmanager
def staged_parquet(path):
    staging = path.with_suffix(".tmp")
    try:
        with pq.ParquetWriter(staging, SCHEMA, compression="zstd") as writer:
            yield writer
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def local_batch(output, limit, *, archive_root=None):
    directory = output / "local_recovered"
    archive_root = archive_root or output
    queue = output / "local_recovery_queue.parquet"
    if not queue.is_file():
        raise SystemExit("Run plan with source_availability.csv before reuse-local")
    targets = pd.read_parquet(queue)
    prior = sorted(directory.glob("batch-*.csv"))
    done = set()
    for path in prior:
        status = pd.read_csv(path, dtype={"receipt": str})
        receipts = set(status.receipt)
        done.update(receipts)
        version = status.get("account_mapping_version")
        if ("missing_capex_accounts" in status and version is not None
                and version.eq(ACCOUNT_MAPPING_VERSION).all()):
            continue
        if len(receipts) <= limit:
            available = local_sources(archive_root, receipts)
            refreshed = targets.loc[targets.receipt.isin(receipts)]
            if set(refreshed.receipt) == receipts and set(available) == receipts:
                return refreshed, available, path.with_suffix("")
    targets = targets.loc[~targets.receipt.isin(done)].sort_values(
        ["priority", "missing_month_rows"], ascending=[True, False])
    sources = local_sources(archive_root, set(targets.receipt))
    available = targets.loc[targets.receipt.isin(sources), "receipt"].drop_duplicates().head(limit)
    targets = targets.loc[targets.receipt.isin(available)].copy()
    if targets.empty:
        print("No additional local archive receipts are available.")
        return targets, sources, None
    directory.mkdir(exist_ok=True)
    batch = f"batch-{int(prior[-1].stem.split('-')[1]) + 1 if prior else 1:05d}"
    return targets, sources, directory / batch


def recover(db, output, budget, interval, *, local_limit=None, local_archive_root=None):
    import requests
    from opendartreader import dart_finstate, dart_list

    if local_limit is not None:
        targets, sources, batch = local_batch(output, local_limit, archive_root=local_archive_root)
        if batch is None:
            return
        path, report_path = batch.with_suffix(".parquet"), batch.with_suffix(".csv")
    else:
        targets = original_targets(db, output, include_older=False)
        targets = targets.assign(recovered_api_version=targets.api_result.eq("listed_receipt_match"))
        targets = targets.sort_values(["recovered_api_version", "priority", "missing_month_rows"],
                                      ascending=[True, True, False]).drop(columns="recovered_api_version")
        targets.to_parquet(output / "version_recovery_queue.parquet", index=False)
        sources = local_sources(output, set(targets.receipt))
        path = output / "exact_receipt_accounts.parquet"
        report_path = output / "version_recovery_status.csv"
    print(f"Exact receipt targets: {targets.receipt.nunique():,}; request budget: {budget:,}", flush=True)
    deferred = {row[0] for row in db.execute(
        "SELECT request_key FROM attempts WHERE source IN "
        "('opendartreader_xbrl','opendartreader_document') AND state='no_data'")}
    key = api_key(budget) if budget else None
    if budget and quota_used_today(db):
        print("DART quota already reached today. Reusing local archives only.")
        budget = 0
    status = []
    count = 0
    next_request = 0.0
    bundles = {}
    parse_errors = (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError, etree.XMLSyntaxError)
    libraries = {"xbrl": dart_finstate, "document": dart_list}
    with ExitStack() as stack, requests.Session() as session, staged_parquet(path) as writer:
        for receipt, group in targets.groupby("receipt", sort=False):
            fields = ["corp_code", "period_end", "receipt_date", "available_on", "bsns_year", "reprt_code"]
            context = group[fields].drop_duplicates()
            scopes = sorted(group.scope.unique())
            facts, used, attempted, seen = [], set(), set(), set()
            if len(context) == 1 and not context.isna().any(axis=None):
                row = context.iloc[0]
                meta = dict(corp_code=row.corp_code, rcept_no=receipt, stock_code=None,
                            fiscal_year=int(row.bsns_year), report_code=row.reprt_code, scopes=scopes,
                            **{field: row[field].date().isoformat()
                               for field in ("period_end", "receipt_date", "available_on")})
                for kind, archive, member, expected_sha in sources[receipt]:
                    try:
                        raw = read_source(stack, bundles, archive, member)
                        digest = hashlib.sha256(raw).hexdigest()
                        if (expected_sha and expected_sha != digest) or digest in seen:
                            continue
                        seen.add(digest)
                        parsed = exact_accounts(kind, raw, meta)
                    except parse_errors:
                        continue
                    attempted.add(kind)
                    if parsed:
                        location = f"{archive.as_posix()}!{member}" if member else archive.as_posix()
                        facts.extend(item | {"archive_location": location} for item in parsed)
                        used.add(kind)
                    if complete(facts, scopes):
                        break
                for kind in ("xbrl", "document"):
                    if complete(facts, scopes) or count >= budget:
                        break
                    if kind in attempted or f"{kind}:{receipt}" in deferred:
                        continue
                    time.sleep(max(0, next_request - time.monotonic()))
                    raw, state, calls = download_archive(db, output, libraries, kind, meta, key, session)
                    count += calls
                    if count and count % 100 == 0:
                        print(f"Exact receipt network requests this run: {count:,}", flush=True)
                    next_request = time.monotonic() + interval
                    if raw:
                        try:
                            parsed = exact_accounts(kind, raw, meta)
                        except parse_errors:
                            parsed = []
                        if parsed:
                            location = (output / FOLDERS[kind] / f"{receipt}.zip").as_posix()
                            facts.extend(item | {"archive_location": location} for item in parsed)
                            used.add(kind)
                    elif state != "no_data":
                        print(f"Exact receipt downloads paused: {state}")
                        budget = count
            if facts:
                writer.write_table(pa.Table.from_pylist(facts, schema=SCHEMA))
            for scope in scopes:
                selected = [item for item in facts if item["fs_div"] == scope]
                available = {item["normalized_account"] for item in selected}
                missing = BASIC - available
                status.append((receipt, group.corp_code.iat[0], scope, group.period_end.iat[0],
                               group.api_result.iat[0], "|".join(sorted(used)), len(selected),
                               "|".join(sorted(missing)), "|".join(sorted(CAPEX_PURCHASES - available)),
                               "core_accounts_present" if not missing else
                               "partial_exact_accounts" if selected else "no_verified_exact_accounts"))
    results = pd.DataFrame(status, columns=STATUS_COLUMNS)
    results["account_mapping_version"] = ACCOUNT_MAPPING_VERSION
    staging_report = report_path.with_suffix(".csv.tmp")
    results.to_csv(staging_report, index=False)
    staging_report.replace(report_path)
    print(f"Exact receipts: {targets.receipt.nunique():,}; network requests this run: {count:,}")
    if not results.empty:
        print(results.groupby("state").agg(keys=("receipt", "size"), accounts=("account_rows", "sum")))
