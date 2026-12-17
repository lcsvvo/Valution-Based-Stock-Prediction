"""Run the STEP 26/30 local financial metric supplement without collecting data."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .financial_metric_accounts import dates_ns, normalize_saved_api, prepare_history, read_history
from .financial_metric_bulk import normalize_bulk
from .financial_metric_calculation import (
    AMOUNTS, BASE_COLUMNS, FILING, INPUT_COLUMNS, KEY, LEGACY, LINEAGE, METRICS, OLD_DEFINITION,
    OPTIONAL, QUARTERLY_CASH_METRICS, RECOVERED_FIELDS, REQUIRED_AND_LEGACY, apply_metric_supplement,
    attach_recovered_filings, calculate_month, finite,
)
from .financial_metric_comparatives import (
    read_annual_ocf_comparatives, read_prior_ytd_comparatives, read_receipt_comparatives,
)
from .financial_metric_comparatives import LINEAGE as OCF_COMPARATIVE_LINEAGE
from .valuation_research_inputs import digest


ROOT = Path(__file__).resolve().parents[2]
STEP26 = ROOT / "data/processed/26_valuation_research_preprocessing"
COLLECTION = ROOT / "private/financial_gap_collection"
OUTPUT = ROOT / "private/financial_metric_calculation"
MONTHLY_TEMPLATE = ROOT / "data/processed/26_risk_free_rate_supplement"
DISCLOSURE_LEDGER = ROOT / "data/processed/financial_disclosure_dates.parquet"
FILING_DATES = ["dt", "period_end", "receipt_date", "financial_available_on"]
FINAL_RECOVERY_METRICS = ("ocf_yield", "roe_verified_ratio", "roa", "operating_margin_q", "revenue_yoy", "debt_to_equity")


def input_plan(step26, source, external, years):
    annual = sorted(step26.glob("*/*/valuation_pit_panel.parquet"))
    years = set(years) if years else set(range(2014, 2027))
    annual = [path for path in annual if int(path.parent.name.split("=")[-1]) in years]
    observed_years = {int(path.parent.name.split("=")[-1]) for path in annual}
    if observed_years != years:
        raise FileNotFoundError(f"Missing STEP 26 panel years: {sorted(years - observed_years)}")
    histories = sorted(step26.glob("*/*/financial_history_pit.parquet"))
    calendars = sorted(step26.glob("*/*/market_features.parquet"))
    if not histories or not calendars:
        raise FileNotFoundError("STEP 26 receipt history and market calendar Parquet are required")
    source_files = {"api": source / "source_accounts.parquet", "queue": source / "receipt_targets.parquet",
                    "exact": source / "exact_receipt_accounts.parquet"}
    accounts = [source_files["exact"]] if source_files["exact"].is_file() else []
    accounts += sorted((source / "local_recovered").glob("batch-*.parquet"))
    for entry in external:
        paths = sorted(entry.glob("*.parquet")) if entry.is_dir() else [entry]
        if not paths or not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"No normalized local accounts at {entry}")
        accounts.extend(paths)
    return annual, histories, calendars, source_files, list(dict.fromkeys(accounts))


def capture(paths, scratch):
    """Hold an immutable local copy while collection can atomically publish new files."""
    files, manifest = {}, []
    for index, original in enumerate(dict.fromkeys(paths)):
        copy = scratch / f"{index:03d}-{original.name}"
        for _ in range(4):
            try:
                before = original.stat()
                shutil.copyfile(original, copy)
                after = original.stat()
                if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                    rows = pq.ParquetFile(copy).metadata.num_rows if original.suffix.lower() == ".parquet" else None
                    break
            except (FileNotFoundError, PermissionError):
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Could not capture a stable Parquet snapshot: {original.name}")
        files[original] = copy
        resolved = original.resolve()
        label = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else original.name
        manifest.append(dict(path=label, bytes=after.st_size, rows=rows, sha256=digest(copy)))
    return files, manifest


def write_frame(writer, frame):
    # Fix transport types across years and empty complete-case partitions.
    selected = frame.copy()
    for field in selected:
        if field in {"market", "code", "corp_code", "receipt", "scope", "phase",
                     "missing_required_metrics", "reported_comparative_metrics"} or (
                         field in LINEAGE and field.endswith(("_receipt", "_accounts"))):
            selected[field] = selected[field].astype("string")
        elif field in {"dt", "period_end", "receipt_date", "financial_available_on",
                       "calculation_available_on", "prior_comparison_available_on", "ocf_comparative_available_on",
                       "ttm_inputs_available_on"}:
            selected[field] = pd.to_datetime(selected[field]).astype("datetime64[ns]")
    table = pa.Table.from_pandas(selected, preserve_index=False)
    if writer is not None:
        writer.write_table(table.cast(writer.schema))
    return table


def read_filing_supplement(path):
    saved = pd.read_parquet(path)
    time_fields = [name for name in LINEAGE if name.endswith("_available_on")]
    dates_ns(saved, [*FILING_DATES, *time_fields])
    valid = (saved[[*KEY, *FILING]].notna().all(axis=1) & saved.observed_eligible.eq(True)
             & saved.scope.isin(["CFS", "OFS"]) & saved.period_end.lt(saved.receipt_date)
             & saved.receipt_date.lt(saved.financial_available_on) & saved.financial_available_on.le(saved.dt)
             & saved.calculation_receipt.eq(saved.receipt)
             & saved.calculation_available_on.eq(saved.financial_available_on)
             & saved.receipt.str[:8].eq(saved.receipt_date.dt.strftime("%Y%m%d")))
    for name in time_fields:
        valid &= saved[name].isna() | saved[name].le(saved.dt)
    for name in ("prior_comparison", "ocf_comparative"):
        valid &= saved[f"{name}_receipt"].isna().eq(saved[f"{name}_available_on"].isna())
    if saved.duplicated(KEY).any() or not valid.fillna(False).all():
        raise ValueError("Invalid or duplicate recovered filing evidence")
    values = saved[list(RECOVERED_FIELDS.values())].set_axis(list(RECOVERED_FIELDS), axis=1).apply(finite)
    return pd.concat([saved[[*KEY, *FILING]],
                      saved[list(OCF_COMPARATIVE_LINEAGE)].add_prefix("saved_"),
                      values], axis=1).assign(filing_recovered=True)


def evaluate_year(path, phase, history, comparatives=None, receipt_comp=None, filing=None, ytd_comp=None, corporations=None):
    pq_file = pq.ParquetFile(path)
    fields = sorted(BASE_COLUMNS.intersection(pq_file.schema_arrow.names))
    required = {*KEY, *FILING, "observed_eligible", "issuer_timing_ok", "financial_timing_ok", "market_cap_krw"}
    if not required.issubset(fields):
        raise ValueError("STEP 26 panel lacks verified monthly security or filing keys")
    panel = pd.read_parquet(path, columns=fields).reindex(columns=sorted(BASE_COLUMNS))
    panel = dates_ns(panel, ["dt", "period_end", "receipt_date", "financial_available_on"])
    panel = panel.loc[panel.observed_eligible.fillna(False)].copy()
    if corporations is not None:
        recovered_keys = filing[KEY] if filing is not None else panel[KEY].iloc[:0]
        panel = panel.loc[panel.corp_code.isin(corporations) | pd.MultiIndex.from_frame(panel[KEY]).isin(
            pd.MultiIndex.from_frame(recovered_keys))]
        if panel.empty:
            return None
    if panel.duplicated(KEY).any():
        raise ValueError("Duplicate monthly security keys")
    parts = []
    for day, at_day in panel.groupby("dt", sort=True):
        at_day = at_day.reset_index(drop=True)
        recovered = None
        linked = at_day
        if filing is not None:
            candidates = filing.loc[filing.dt.eq(day)]
            linked = attach_recovered_filings(at_day, candidates)
            recovered = at_day[KEY].merge(candidates, on=KEY, how="left", validate="one_to_one")
            applied = linked.filing_recovered
            if not applied.any():
                recovered = None
            else:
                recovered = recovered.where(applied, axis=0).assign(filing_recovered=applied)
                # The newly verified receipt supplies its own account inputs.
                fields = [*AMOUNTS, "roe_numerator", "roe_closing_equity", "ebit_ttm"]
                linked[fields] = linked[fields].where(~applied, axis=0)
        contacts = linked.loc[linked.issuer_timing_ok.eq(True), "corp_code"]
        periods = history.ordering_end.isna() | history.ordering_end.ge(day - pd.DateOffset(months=36))
        window = history.loc[history.corp_code.isin(contacts) & periods]
        meta, before, after, extra, reason, safe, amounts = calculate_month(
            linked, window, day, comparatives, receipt_comp, recovered, ytd_comp)
        if (before.notna() & before.ne(after)).any(axis=None):
            raise ValueError("A verified baseline metric changed")
        meta["phase"] = phase
        # Candidate columns remain null wherever the baseline already supplies a value.
        patch = after.where(before.isna())
        for field, value in amounts.items():
            if field not in patch:
                patch[field] = value.where(finite(at_day[field]).isna() | meta.filing_recovered)
        for field in QUARTERLY_CASH_METRICS:
            if field not in patch:
                patch[field] = extra[field].where(finite(at_day[field]).isna() | meta.filing_recovered)
        if (patch.notna().any(axis=1) & ~safe).any():
            raise ValueError("Supplement proposed on an unverified monthly filing")
        saved_fields = list(RECOVERED_FIELDS)
        saved_cells = patch[saved_fields].notna() & (
            recovered[saved_fields].notna() if recovered is not None else False)
        parts.append((meta, before, after, extra, reason, safe, patch, saved_cells))
    if not parts:
        raise ValueError(f"No eligible STEP 26 rows in {path.name}")
    return [pd.concat(component, ignore_index=True) for component in zip(*parts, strict=True)]


def manifest_identity(manifest, years, metrics_only=False):
    package_versions = {name: version(name) for name in ("financetoolkit", "pandas", "numpy", "duckdb", "pyarrow")}
    directory = Path(__file__).parent
    sources = ("run_financial_metric_calculation.py", "financial_metric_calculation.py",
               "financial_metric_accounts.py", "financial_metric_comparatives.py", "financial_metric_bulk.py",
               "financial_metric_ttm.py",
               "financial_gap_pit_inputs.py", "valuation_research_cashflow.py",
               "valuation_research_history.py", "dart_additional_facts.py", "dart_account_aliases.py",
               "filing_repair_bulk.py", "filing_facts.py", "dart_archive_repair_rules.py")
    code = {name: digest(directory / name) for name in sources}
    signature = json.dumps({"inputs": manifest, "code": code, "versions": package_versions,
                            "years": sorted(years or range(2014, 2027)), "metrics_only": metrics_only}, sort_keys=True)
    return hashlib.sha256(signature.encode()).hexdigest()[:16], package_versions, code


def reports(meta, before, after, extra, reasons, safe, saved, reference, coverage, residual):
    valid = after[list(METRICS)].notna().all(axis=1) & safe
    counts = Counter()
    for market, group in meta.groupby("market", sort=True):
        idx = group.index
        phase = group.phase.iat[0]
        year = int(group.dt.dt.year.iat[0])
        counts[phase, "eligible"] += len(group)
        counts[phase, "complete"] += int(valid.loc[idx].sum())
        for metric in [*REQUIRED_AND_LEGACY, *OPTIONAL]:
            old = int(before.loc[idx, metric].isna().sum()) if metric in before else None
            data = after if metric in after else extra
            missing = int(data.loc[idx, metric].isna().sum())
            record = dict(phase=phase, year=year, market=market, metric=metric,
                          sample=len(group), missing_before=old, missing_after=missing,
                          filled=old - missing if old is not None else None,
                          recovered_filing_filled=int(saved.loc[idx, metric].sum()) if metric in saved else None)
            if reference is not None and metric in reference:
                previous = reference.loc[idx, metric]
                current = data.loc[idx, metric]
                record.update(reference_missing=int(previous.isna().sum()),
                              reference_filled=int((previous.isna() & current.notna()).sum()),
                              reference_lost=int((previous.notna() & current.isna()).sum()),
                              reference_changed=int((previous.notna() & current.notna() & previous.ne(current)).sum()))
            coverage.append(record)
            for reason, number in reasons.loc[idx, metric].value_counts().items():
                residual.append(dict(phase=phase, year=year, market=market, metric=metric,
                                     reason=reason, count=int(number)))
    return valid, counts


def coverage_table(records, reference_fields):
    detail = pd.DataFrame(records).assign(scope="year_market")
    measures = ["sample", "missing_before", "missing_after", "filled", "recovered_filing_filled"]
    if reference_fields:
        measures += ["reference_missing", "reference_filled", "reference_lost", "reference_changed"]
    annual = detail.groupby(["phase", "year", "metric"], as_index=False)[measures].sum(min_count=1)
    annual = annual.assign(scope="year", market="all")
    by_phase = detail.groupby(["phase", "metric"], as_index=False)[measures].sum(min_count=1)
    by_phase = by_phase.assign(scope="phase", market="all")
    total = detail.groupby("metric", as_index=False)[measures].sum(min_count=1)
    total = total.assign(scope="all", phase="all", market="all")
    result = pd.concat([detail, annual, by_phase, total], ignore_index=True)
    result["missing_before_pct"] = 100 * result.missing_before / result["sample"]
    result["missing_after_pct"] = 100 * result.missing_after / result["sample"]
    result["improvement_pp"] = result.missing_before_pct - result.missing_after_pct
    if reference_fields:
        result["reference_metric"] = result.metric.map(reference_fields)
        result["reference_missing_pct"] = 100 * result.reference_missing / result["sample"]
    return result


def compare_year(path, meta, phase):
    """Compare identical decision keys to the previous result, with explicit formula names."""
    previous_columns = set(pq.ParquetFile(path).schema_arrow.names)
    mapping = {name: name if name in previous_columns else OLD_DEFINITION.get(name, name)
               for name in REQUIRED_AND_LEGACY}
    if "roa_net_income_ttm" not in previous_columns:
        mapping["roa_net_income_ttm"] = "roa"
    mapping = {name: old for name, old in mapping.items() if old in previous_columns}
    year = int(meta.dt.dt.year.iat[0])
    start = datetime(year, 1, 1)
    end = datetime(year + 1, 1, 1)
    cols = [*KEY, *dict.fromkeys(mapping.values())]
    old = pd.read_parquet(path, columns=cols, filters=[("phase", "=", phase), ("dt", ">=", start), ("dt", "<", end)])
    dates_ns(old, ["dt"])
    keys = pd.MultiIndex.from_frame(meta[KEY])
    old = old.set_index(KEY)
    if not old.index.is_unique or len(old) != len(keys) or not keys.isin(old.index).all():
        raise ValueError("Comparison run does not match the eligible security-month sample")
    aligned = old.reindex(keys).reset_index(drop=True)
    return pd.DataFrame({name: finite(aligned[source]) for name, source in mapping.items()}), mapping


def verify_recorded_inputs(record, manifest, required):
    previous = {item["path"]: item["sha256"] for item in record["inputs"]}
    current = {item["path"]: item["sha256"] for item in manifest}
    for path in required:
        resolved = path.resolve()
        label = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else path.name
        if label not in current or previous.get(label) != current[label]:
            raise ValueError(f"Input differs from the saved result: {label}")


def update_latest(output, run):
    pointer = output / "latest.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=output, delete=False) as temporary:
        path = Path(temporary.name)
        json.dump({"run": run.name, "manifest": f"{run.name}/run_manifest.json"}, temporary)
    path.replace(pointer)


def run(args):
    protected = [args.collection, args.step26, args.monthly_template]
    bulk_directory = getattr(args, "bulk_archives", None)
    bulk_archives = sorted(bulk_directory.glob("*.zip")) if bulk_directory is not None else []
    ledger = getattr(args, "disclosure_ledger", None)
    ledger_validation = ledger.with_name(f"{ledger.stem}_validation.json") if ledger is not None else None
    bulk_run = getattr(args, "reuse_bulk_run", None)
    compare_run = getattr(args, "compare_run", None)
    filing_run = getattr(args, "filing_supplement", None)
    supplemental = getattr(args, "supplemental_collection", None)
    metrics_only = getattr(args, "metrics_only", False)
    corporation_file = getattr(args, "corporations_from", None)
    if corporation_file is not None and not metrics_only:
        raise ValueError("A corporation selection requires --metrics-only")
    local_supplement = getattr(args, "supplemental_accounts", [])
    supplemental_accounts = [path for entry in local_supplement
                             for path in (sorted(entry.glob("*.parquet")) if entry.is_dir() else [entry])]
    protected.extend(local_supplement)
    extra_raw = extra_queue = extra_pit = None
    if supplemental is not None:
        if supplemental.resolve() == args.collection.resolve():
            raise ValueError("Supplemental collection must be separate from the base collection")
        extra_raw = supplemental / "source_accounts.parquet"
        extra_queue = supplemental / "receipt_targets.parquet"
        extra_pit = supplemental / "pit_api_accounts.parquet"
        if not extra_raw.is_file() or not extra_queue.is_file():
            raise FileNotFoundError("Export the supplemental collection before calculating metrics")
        protected.append(supplemental)
    if bulk_run is not None and bulk_directory is not None:
        raise ValueError("Choose one bulk input")
    if bulk_directory is not None:
        protected.append(bulk_directory)
        if not bulk_archives:
            raise FileNotFoundError(f"No local OpenDART ZIP files in {bulk_directory}")
        if ledger_validation is None or not ledger.is_file() or not ledger_validation.is_file():
            raise FileNotFoundError("Local bulk statements require a disclosure ledger and its validation JSON")
    imported = {}
    if bulk_run is not None:
        protected.append(bulk_run)
        imported.update(bulk=bulk_run / "bulk_receipt_accounts.parquet",
                        bulk_audit=bulk_run / "bulk_archive_audit.csv", bulk_manifest=bulk_run / "run_manifest.json")
    if compare_run is not None:
        protected.append(compare_run)
        imported["comparison"] = compare_run / "financial_metrics.parquet"
    if filing_run is not None:
        protected.append(filing_run)
        imported.update(filing=filing_run / "filing_metric_supplement.parquet",
                        filing_summary=filing_run / "summary.json")
        certified = json.loads(imported["filing_summary"].read_text(encoding="utf8"))["baseline_run"]
        if not certified.startswith("run_") or Path(certified).name != certified:
            raise ValueError("Invalid filing supplement baseline run")
        root = (bulk_run or compare_run).parent if bulk_run or compare_run else OUTPUT
        imported["filing_manifest"] = root / certified / "run_manifest.json"
    if bulk_run is not None or filing_run is not None:
        if ledger_validation is None or not ledger.is_file() or not ledger_validation.is_file():
            raise FileNotFoundError("Reusing filing or bulk evidence requires the original disclosure ledger and validation")
    if any(args.output.resolve().is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Use a separate calculation output directory")
    annual, histories, calendars, sources, accounts = input_plan(
        args.step26, args.collection, args.accounts, args.year)
    args.output.mkdir(parents=True, exist_ok=True)
    templates = {}
    for path in annual:
        overlay = args.monthly_template / path.relative_to(args.step26)
        templates[path] = overlay if overlay.is_file() else path
    with tempfile.TemporaryDirectory(prefix=".calculation-", dir=args.output) as directory:
        scratch = Path(directory)
        source_paths = [path for path in sources.values() if path.is_file()]
        if ledger is not None and ledger.is_file():
            source_paths.append(ledger)
        if bulk_archives or bulk_run is not None or filing_run is not None:
            source_paths.extend([ledger_validation, *bulk_archives])
        extra_files = [extra_raw, extra_queue] if supplemental else []
        if corporation_file is not None:
            extra_files.append(corporation_file)
        if extra_pit is not None and extra_pit.is_file():
            extra_files.append(extra_pit)
        files, manifest = capture([*annual, *templates.values(), *histories, *calendars, *accounts, *source_paths,
                                   *imported.values(), *extra_files, *supplemental_accounts], scratch)
        bulk_record = None
        if bulk_run is not None:
            bulk_record = json.loads(files[imported["bulk_manifest"]].read_text(encoding="utf8"))
            verify_recorded_inputs(bulk_record, manifest, [ledger, ledger_validation, *histories])
            if pq.ParquetFile(files[imported["bulk"]]).metadata.num_rows != bulk_record["bulk_receipt_account_cells"]:
                raise ValueError("Bulk Parquet row count differs from its saved manifest")
        filing = None
        if filing_run is not None:
            filing_record = json.loads(files[imported["filing_manifest"]].read_text(encoding="utf8"))
            verify_recorded_inputs(filing_record, manifest, [*annual, *histories, *calendars, *accounts,
                                                             *[p for p in source_paths if p not in bulk_archives]])
            filing = read_filing_supplement(files[imported["filing"]])
            summary = json.loads(files[imported["filing_summary"]].read_text(encoding="utf8"))
            found_cells = int(filing[list(RECOVERED_FIELDS)].notna().sum().sum())
            if (summary["baseline_run"] != certified or found_cells != summary["filled_cells"]
                    or len(filing) != summary["rows_with_added_metrics"]):
                raise ValueError("Filing sidecar differs from its saved summary")
        fingerprint, package_versions, code = manifest_identity(manifest, args.year, metrics_only)
        destination = args.output / f"run_{fingerprint}"
        if destination.is_dir():
            update_latest(args.output, destination)
            return destination, json.loads((destination / "run_manifest.json").read_text(encoding="utf8"))["coverage"]
        results = scratch / "result"
        results.mkdir()
        if sources["api"] in files and sources["queue"] in files:
            normalized_api = scratch / "saved_api_normalized.parquet"
            normalize_saved_api(files[sources["api"]], files[sources["queue"]], normalized_api)
            account_snapshots = [normalized_api, *(files[path] for path in accounts)]
        else:
            account_snapshots = [files[path] for path in accounts]
        supplemental_snapshots = [files[path] for path in supplemental_accounts]
        if supplemental is not None:
            normalized = files.get(extra_pit)
            if normalized is None:
                normalized = scratch / "supplemental_api_normalized.parquet"
                normalize_saved_api(files[extra_raw], files[extra_queue], normalized)
            supplemental_snapshots.append(normalized)
        dates = pd.concat([pd.read_parquet(files[path], columns=["dt"]).dt for path in calendars], ignore_index=True)
        calendar = pd.DatetimeIndex(pd.to_datetime(dates).dropna().drop_duplicates().sort_values())
        history = read_history([files[path] for path in histories])
        corporations = None
        if corporation_file is not None:
            corporations = set(pd.read_parquet(files[corporation_file], columns=["corp_code"]).corp_code.dropna())
            history = history.loc[history.corp_code.isin(corporations)]
            if filing is not None:
                filing = filing.loc[filing.corp_code.isin(corporations)]
        bulk_path, bulk_summary, written = None, None, 0
        if bulk_archives:
            print(f"Checking {len(bulk_archives):,} local OpenDART ZIP files against the disclosure ledger.", flush=True)
            bulk_path = results / "bulk_receipt_accounts.parquet"
            snapshot_hash = dict(zip(files, (item["sha256"] for item in manifest), strict=True))
            bulk_summary = normalize_bulk([(path, files[path], snapshot_hash[path]) for path in bulk_archives],
                                          files[ledger], files[ledger_validation], history, bulk_path)
            bulk_summary.to_csv(results / "bulk_archive_audit.csv", index=False, encoding="utf-8-sig")
            written = pq.ParquetFile(bulk_path).metadata.num_rows
            print(f"Local OpenDART bulk cells linked to receipts: {written:,}", flush=True)
            if not written:
                bulk_path = None
        elif bulk_run is not None:
            bulk_path = results / "bulk_receipt_accounts.parquet"
            shutil.copyfile(files[imported["bulk"]], bulk_path)
            shutil.copyfile(files[imported["bulk_audit"]], results / "bulk_archive_audit.csv")
            bulk_summary = pd.read_csv(results / "bulk_archive_audit.csv")
            written = bulk_record["bulk_receipt_account_cells"]
            if not written:
                bulk_path = None
        with duckdb.connect(config={"threads": 4}) as db:
            history, conflicts, accepted = prepare_history(
                db, history, account_snapshots, calendar, bulk_path, supplemental_snapshots)
        comparatives = receipt_comp = ytd_comp = None
        raw_snapshots = [files[path] for path in (sources["api"], extra_raw) if path in files]
        if raw_snapshots and ledger in files:
            annual_parts = [read_annual_ocf_comparatives(raw, files[ledger], history) for raw in raw_snapshots]
            comparatives = pd.concat(annual_parts, ignore_index=True)
            comparatives = comparatives.drop_duplicates(
                ["corp_code", "scope", "period_end", "source_receipt"], keep="first")
            receipt_keys = ["corp_code", "scope", "rcept_no", "period_end", "available_on"]
            receipt_parts = [read_receipt_comparatives(raw, files[ledger], history) for raw in raw_snapshots]
            if any(not part.empty for part in receipt_parts):
                receipt_comp = pd.concat([part for part in receipt_parts if not part.empty], ignore_index=True)
                receipt_comp = receipt_comp.groupby(receipt_keys, sort=False, as_index=False).first()
            ytd_parts = [read_prior_ytd_comparatives(raw, files[ledger], history) for raw in raw_snapshots]
            if any(not part.empty for part in ytd_parts):
                ytd_comp = pd.concat([part for part in ytd_parts if not part.empty], ignore_index=True)
                ytd_comp = ytd_comp.groupby(receipt_keys, sort=False, as_index=False).first()
        print(f"Usable local account contexts: {accepted:,}; conflicting groups: {conflicts:,}", flush=True)
        coverage, residual, totals = [], [], Counter()
        writers = {}
        reference_fields = {}
        recovered_rows = reconstructed_rows = disagreeing_rows = 0
        saved_cells = 0
        with ExitStack() as stack:
            for path in annual:
                phase = path.parent.parent.name
                found = filing if phase == "evaluation" else None
                year_result = evaluate_year(files[path], phase, history, comparatives, receipt_comp, found, ytd_comp,
                                            corporations)
                if year_result is None:
                    continue
                meta, before, after, optional, reasons, safe, patch, saved = year_result
                reference = None
                if compare_run is not None:
                    reference, reference_fields = compare_year(files[imported["comparison"]], meta, phase)
                valid, counts = reports(meta, before, after, optional, reasons, safe, saved, reference, coverage, residual)
                totals.update(counts)
                patch_fields = patch.notna().any(axis=1) | meta.filing_recovered
                complete = pd.concat([meta[[*KEY, "phase"]], after[list(METRICS)]], axis=1).loc[valid]
                recovered_rows += int(meta.filing_recovered.sum())
                saved_cells += int(saved.sum().sum())
                reconstructed_rows += int(meta.ttm_reconstructed_accounts.notna().sum())
                disagreeing_rows += int(meta.ttm_disagreeing_accounts.notna().sum())
                if complete.isna().any(axis=None) or np.isinf(complete[list(METRICS)].to_numpy()).any():
                    raise ValueError("The complete-case output is not fully finite")
                delivered = {
                    "financial_metrics": pd.concat([meta, after], axis=1),
                    "step26_step30_supplement": pd.concat([meta, patch], axis=1).loc[patch_fields],
                    "complete_financial_metrics": complete,
                    "optional_metrics": pd.concat([meta[[*KEY, "phase"]], optional], axis=1),
                }
                if metrics_only:
                    diagnostics = reasons[list(FINAL_RECOVERY_METRICS)].astype("string").add_suffix("_missing_reason")
                    delivered = {"financial_metrics": pd.concat([
                        delivered["financial_metrics"], safe.rename("pit_verified"), diagnostics], axis=1)}
                for name, frame in delivered.items():
                    if name not in writers:
                        table = write_frame(None, frame)
                        writers[name] = stack.enter_context(pq.ParquetWriter(
                            results / f"{name}.parquet", table.schema, compression="zstd"))
                        writers[name].write_table(table)
                    else:
                        write_frame(writers[name], frame)
                print(f"{phase} {path.parent.name}: {len(meta):,} eligible, {len(complete):,} complete", flush=True)
                if metrics_only:
                    continue
                materialized = results / "step26_step30_patched" / path.relative_to(args.step26)
                materialized.parent.mkdir(parents=True, exist_ok=True)
                template = pd.read_parquet(files[templates[path]])
                if templates[path] != path:
                    expected = pd.read_parquet(files[path], columns=[*KEY, *FILING]).sort_values(KEY)
                    actual = template[[*KEY, *FILING]].sort_values(KEY)
                    pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual.reset_index(drop=True),
                                                  check_dtype=False)
                dates_ns(template, FILING_DATES)
                if meta.filing_recovered.any():
                    template = attach_recovered_filings(template, meta.loc[meta.filing_recovered])
                    fields = [field for field in AMOUNTS if field in template]
                    template[fields] = template[fields].where(~template.filing_recovered, axis=0)
                merged = apply_metric_supplement(template, delivered["step26_step30_supplement"], revised_roa=True)
                if len(merged) != len(template):
                    raise ValueError("Applying the supplement changed the panel population")
                merged.to_parquet(materialized, index=False, compression="zstd")
        coverage_table(coverage, reference_fields).to_csv(results / "coverage.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(residual).to_csv(results / "missing_reasons.csv", index=False, encoding="utf-8-sig")
        definitions = [(field, group, formula, "|".join(INPUT_COLUMNS[field]), condition, field in METRICS)
                       for field, (group, formula, condition) in (REQUIRED_AND_LEGACY | OPTIONAL).items()]
        pd.DataFrame(definitions, columns=["metric", "group", "formula", "input_columns", "evidence_gate", "required"]).to_csv(
            results / "metric_definitions.csv", index=False, encoding="utf-8-sig")
        summary = {phase: {name: totals[phase, name] for name in ("eligible", "complete")}
                   for phase, _ in sorted(totals)}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        record = dict(created_at=datetime.now(timezone.utc).isoformat(), code_commit=commit.stdout.strip(),
                      versions=package_versions, code_sha256=code, inputs=manifest, coverage=summary,
                      accepted_account_contexts=accepted, conflicting_account_groups=conflicts,
                      verified_annual_ocf_comparatives=0 if comparatives is None else len(comparatives),
                      verified_receipt_comparatives=0 if receipt_comp is None else len(receipt_comp),
                      raw_api_snapshot_used=sources["api"] in files and sources["queue"] in files,
                      ttm_reconstructed_rows=reconstructed_rows, ttm_disagreement_rows=disagreeing_rows)
        if metrics_only:
            record["metrics_only"] = True
        if compare_run is not None:
            record["comparison_run"] = compare_run.name
        if supplemental is not None:
            record["supplemental_collection"] = supplemental.name
        if filing_run is not None:
            eligible_filing_rows = filing.dt.dt.year.isin(args.year or range(2014, 2027)).sum()
            record["filing_supplement"] = dict(run=filing_run.name, candidate_rows=int(eligible_filing_rows),
                                              recovered_rows=recovered_rows, saved_cells=saved_cells)
        if bulk_summary is not None:
            record["bulk_archives"] = {status: int(count) for status, count in bulk_summary.status.value_counts().items()}
            record["bulk_receipt_account_cells"] = written
        (results / "run_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
        results.replace(destination)
    update_latest(args.output, destination)
    return destination, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step26", type=Path, default=STEP26)
    parser.add_argument("--collection", type=Path, default=COLLECTION)
    parser.add_argument("--supplemental-collection", type=Path, help="Add exact-receipt accounts from a separately exported collection")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--monthly-template", type=Path, default=MONTHLY_TEMPLATE,
                        help="Optional existing annual panel overlay to preserve in the materialized output")
    parser.add_argument("--disclosure-ledger", type=Path, default=DISCLOSURE_LEDGER,
                        help="Local annual disclosure ledger used to validate comparative OCF")
    parser.add_argument("--accounts", action="append", type=Path, default=[])
    parser.add_argument("--supplemental-accounts", action="append", type=Path, default=[],
                        help="Additional normalized accounts after the baseline and ZIP inputs")
    parser.add_argument("--metrics-only", action="store_true", help="Prepare candidates without publishing annual panels")
    parser.add_argument("--corporations-from", type=Path, help="Limit a candidate run to corp_code values in a Parquet")
    bulk = parser.add_mutually_exclusive_group()
    bulk.add_argument("--bulk-archives", type=Path, help="Local OpenDART ZIP directory for receipt-verified supplementation")
    bulk.add_argument("--reuse-bulk-run", type=Path, help="Use a previous run's verified bulk account Parquet")
    parser.add_argument("--filing-supplement", type=Path, help="Existing filing recovery run directory")
    parser.add_argument("--compare-run", type=Path, help="Previous local metric run for same-sample coverage comparison")
    parser.add_argument("--year", action="append", type=int, help="Restrict the published panels, while keeping history")
    parser.add_argument("--require-full-coverage", action="store_true",
                        help="Return a nonzero status if any eligible row lacks a required metric")
    args = parser.parse_args()
    location, coverage = run(args)
    print(location)
    if args.require_full_coverage and any(value["complete"] != value["eligible"] for value in coverage.values()):
        print("Full coverage criterion failed. See coverage.csv and missing_reasons.csv.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
