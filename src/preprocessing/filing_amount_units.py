"""Reconcile STEP 10 KRW facts against original, independently reviewed amounts."""

import argparse
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq


MILLION = Decimal(1_000_000)
FACT_KEY = ("rcept_no", "corp_code", "fs_div", "metric", "start", "end", "currency")
REVIEWED_AMOUNTS = Path(__file__).resolve().parents[2] / "config/10_filing_amount_corrections.json"


def confirmed_million_scale(xbrl_amount, original_amount, original_precision):
    return (
        original_precision == 1
        and original_amount != 0
        and xbrl_amount == original_amount * MILLION
    )


def fact_key(row):
    return tuple(row[field] for field in FACT_KEY)


def load_reviewed_amounts(path):
    reviewed = {}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            entries = [row for row in csv.DictReader(stream) if row["status"] == "confirmed"]
    else:
        entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        key = fact_key(entry)
        if key in reviewed or entry["currency"] != "KRW" or not entry["reference"].strip():
            raise ValueError(f"Invalid or duplicate disclosure evidence for {key}")
        before = Decimal(entry["xbrl_amount"])
        original = Decimal(entry["original_amount"])
        if not before.is_finite() or not original.is_finite() or original != original.to_integral_value():
            raise ValueError(f"Invalid monetary value for {key}")
        if entry.get("amount_rule") == "official_account_reconciliation":
            if original == before or not entry.get("comparison_reference", "").strip() or not entry.get(
                "reconciliation", "",
            ).strip():
                raise ValueError(f"Missing official account reconciliation for {key}")
        elif not confirmed_million_scale(before, original, 1):
            raise ValueError(f"Disclosure evidence does not establish a million-fold mismatch for {key}")
        reviewed[key] = entry
    if not reviewed:
        raise ValueError("No reviewed disclosure amounts supplied")
    return reviewed


def repair_reviewed_parquet(source, output, evidence=REVIEWED_AMOUNTS, *, before=None):
    """Write a new STEP 10 Parquet, changing only exact fingerprints backed by evidence."""
    if output.exists():
        raise FileExistsError(output)
    reviewed = load_reviewed_amounts(evidence)
    receipts = pa.array(sorted({key[0] for key in reviewed}))
    seen = set()
    changed = 0
    dataset = ds.dataset(source, format="parquet")
    period_filter = (ds.field("receipt_date") < before) & (ds.field("end") < before) if before else None
    with TemporaryDirectory(dir=output.parent) as temporary:
        receipt_column = dataset.schema.get_field_index("rcept_no")
        if receipt_column < 0:
            raise ValueError("Input Parquet has no rcept_no field")
        staged = Path(temporary) / output.name
        with pq.ParquetWriter(staged, dataset.schema, compression="zstd") as writer:
            for batch in dataset.to_batches(filter=period_filter, batch_size=65_536):
                if pc.any(pc.is_in(batch.column(receipt_column), value_set=receipts)).as_py():
                    rows = batch.to_pylist()
                    for row in rows:
                        key = fact_key(row)
                        if key not in reviewed:
                            continue
                        if key in seen:
                            raise ValueError(f"Duplicate source fact for {key}")
                        seen.add(key)
                        entry = reviewed[key]
                        amount = Decimal(row["amount"])
                        if amount == Decimal(entry["original_amount"]):
                            continue
                        expected_checks = ({entry["input_source_check"]} if "input_source_check" in entry
                                           else {"xbrl_only", "document_key_ambiguous"})
                        if (
                            amount != Decimal(entry["xbrl_amount"])
                            or row["source"] != entry.get("input_source", "xbrl")
                            or Decimal(row["precision_unit"]) != MILLION
                            or row["source_check"] not in expected_checks
                        ):
                            raise ValueError(f"Source fact differs from reviewed fingerprint for {key}")
                        row.update(
                            amount=entry["original_amount"],
                            precision_unit="1",
                            source="document",
                            reference=entry["reference"],
                            source_check="document_resolves_xbrl_ambiguity",
                        )
                        changed += 1
                    batch = pa.RecordBatch.from_pylist(rows, schema=batch.schema)
                writer.write_batch(batch)
        if seen != reviewed.keys():
            raise ValueError(f"Reviewed facts missing from input: {sorted(reviewed.keys() - seen)}")
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path for a new corrected copy")
    parser.add_argument("--evidence", type=Path, default=REVIEWED_AMOUNTS)
    parser.add_argument("--before", help="Exclude receipts and financial periods on or after this ISO date")
    args = parser.parse_args()
    changed = repair_reviewed_parquet(args.input, args.output, args.evidence, before=args.before)
    print(f"Corrected {changed} reviewed facts in {args.output}")


if __name__ == "__main__":
    main()
