"""Verify STEP 10 LFS bundles and restore the original archives needed by STEP 11."""

import argparse
import csv
import hashlib
import io
import json
import re
import stat
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from src.quality.filing_archive import atomic_bytes

BUNDLE_NAME = re.compile(r"archives_[0-9]{4}\.zip")
MEMBER_PATH = re.compile(r"(xbrl|document)/([0-9]{14})\.(zip|json)")
SHA256 = re.compile(r"[0-9a-f]{64}")
RECEIPT = re.compile(r"[0-9]{14}")
INDEX = pa.schema([
    ("rcept_no", pa.string()), ("source_type", pa.string()), ("bundle", pa.string()),
    ("relative_path", pa.string()), ("bytes", pa.int64()), ("sha256", pa.string()),
    ("status", pa.string()),
])
STATUS_COLUMNS = ("bundle", "bytes", "sha256", "member_count", "target_members", "restored", "status", "detail")


def read_manifests(directory):
    with (directory / "bundle_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        bundles = {}
        for row in csv.DictReader(stream):
            name = row["bundle"]
            if not BUNDLE_NAME.fullmatch(name) or name in bundles or not SHA256.fullmatch(row["sha256"]):
                raise ValueError(f"bad or duplicate bundle manifest entry: {name!r}")
            bundles[name] = (int(row["bytes"]), row["sha256"], int(row["file_count"]))
            if bundles[name][0] <= 0 or bundles[name][2] <= 0:
                raise ValueError(f"non-positive archive size or count: {name!r}")
    entries, seen = defaultdict(dict), set()
    with (directory / "file_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name, relative, size = row["bundle"], row["relative_path"], int(row["bytes"])
            if name not in bundles or not MEMBER_PATH.fullmatch(relative) or relative in seen or size <= 0:
                raise ValueError(f"bad or duplicate member manifest entry: {relative!r}")
            entries[name][relative] = size
            seen.add(relative)
    for name, (_, _, count) in bundles.items():
        if len(entries[name]) != count:
            raise ValueError(f"manifest file count mismatch: {name}")
    return bundles, entries


def bundle_path(manifest_dir, object_dir, name, size, digest):
    local = manifest_dir / name
    if local.is_file() and local.stat().st_size == size:
        return local
    if object_dir is not None:
        cached = object_dir / digest[:2] / digest[2:4] / digest
        if cached.is_file():
            return cached
    return None


def validate_nested(data, kind, receipt, suffix):
    if suffix == "json":
        try:
            response = json.loads(data)
        except (ValueError, UnicodeError) as error:
            raise ValueError("invalid status JSON") from error
        status = response.get("status") if isinstance(response, dict) else None
        if status not in {"013", "014"}:
            raise ValueError("unrecognized archive status JSON")
        return status
    with ZipFile(io.BytesIO(data)) as original:
        names = [PurePosixPath(info.filename).name for info in original.infolist() if not info.is_dir()]
        if kind == "xbrl":
            valid = any(name.casefold().endswith(".xbrl") for name in names)
        else:
            valid = any(re.fullmatch(rf"{receipt}(?:_[0-9]+)?\.xml", name, re.I) for name in names)
        if not valid:
            raise ValueError(f"nested ZIP lacks the expected {kind} file")
    return "000"


def restore_bundle(path, name, size, sha256, manifest, targets, output):
    if path.stat().st_size != size:
        raise ValueError("bundle size mismatch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("bundle SHA-256 mismatch")
        stream.seek(0)
        with ZipFile(stream) as archive:
            members = {}
            for info in archive.infolist():
                relative = info.filename
                if (relative not in manifest or relative in members or info.is_dir()
                        or stat.S_ISLNK(info.external_attr >> 16) or info.file_size != manifest[relative]):
                    raise ValueError(f"unexpected ZIP member or metadata: {relative!r}")
                members[relative] = info
            if set(members) != set(manifest):
                raise ValueError("bundle member list differs from file manifest")
            index = []
            for relative in targets:
                kind, receipt, suffix = MEMBER_PATH.fullmatch(relative).groups()
                data = archive.read(members[relative])
                digest = hashlib.sha256(data).hexdigest()
                row = {"rcept_no": receipt, "source_type": kind, "bundle": name, "relative_path": relative,
                       "bytes": len(data), "sha256": digest, "status": ""}
                try:
                    row["status"] = validate_nested(data, kind, receipt, suffix)
                except (ValueError, BadZipFile) as error:
                    row["status"] = f"invalid_original: {error}"
                    index.append(row)
                    continue
                destination = output / "archives" / relative
                if not destination.resolve().is_relative_to(output):
                    raise ValueError(f"destination resolves outside output: {relative}")
                if destination.is_file():
                    with destination.open("rb") as existing:
                        if hashlib.file_digest(existing, "sha256").hexdigest() != digest:
                            raise ValueError(f"existing cache file differs from bundle: {relative}")
                else:
                    atomic_bytes(destination, data)
                index.append(row)
    return index


def write_index(output, records, statuses):
    table = pa.Table.from_pylist(records, schema=INDEX)
    stream = io.BytesIO()
    pq.write_table(table, stream, compression="zstd")
    atomic_bytes(output / "archive_index.parquet", stream.getvalue())
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, STATUS_COLUMNS)
    writer.writeheader()
    writer.writerows(statuses)
    atomic_bytes(output / "bundle_status.csv", text.getvalue().encode("utf-8-sig"))


def restore(directory, object_dir, unresolved, output, only=()):
    bundles, entries = read_manifests(directory)
    unknown = set(only) - bundles.keys()
    if unknown:
        raise ValueError(f"unknown bundle selection: {sorted(unknown)}")
    receipts = set(pq.read_table(unresolved, columns=["rcept_no"]).column("rcept_no").unique().to_pylist()) - {None}
    if any(not isinstance(value, str) or not RECEIPT.fullmatch(value) for value in receipts):
        raise ValueError("unresolved_facts.parquet has invalid receipt IDs")
    output = output.resolve()
    print(f"unresolved_receipts={len(receipts)} manifest_bundles={len(bundles)}", flush=True)
    records, statuses = [], []
    for name, (size, digest, count) in bundles.items():
        if only and name not in only:
            continue
        targets = [relative for relative in entries[name] if MEMBER_PATH.fullmatch(relative)[2] in receipts]
        status = {"bundle": name, "bytes": size, "sha256": digest, "member_count": count,
                  "target_members": len(targets), "restored": 0, "status": "verified", "detail": ""}
        path = bundle_path(directory, object_dir, name, size, digest)
        if path is None:
            status.update(status="bundle_unavailable", detail="materialized ZIP and LFS object unavailable")
        else:
            try:
                restored = restore_bundle(path, name, size, digest, entries[name], targets, output)
            except (ValueError, OSError, BadZipFile, RuntimeError) as error:
                status.update(status="bundle_invalid", detail=str(error))
            else:
                records.extend(restored)
                accepted = sum(r["status"] in {"000", "013", "014"} for r in restored)
                status["restored"] = accepted
                if accepted != len(targets):
                    status.update(status="verified_with_invalid_originals", detail=f"unreadable={len(targets) - accepted}")
        statuses.append(status)
        print(f"{name} {status['status']} targets={len(targets)} restored={status['restored']}", flush=True)
    write_index(output, records, statuses)
    counts = Counter(row["source_type"] for row in records if row["status"] == "000")
    unique = len({row["rcept_no"] for row in records if row["status"] == "000"})
    print(f"archives={dict(counts)} unique_receipts={unique}", flush=True)
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--lfs-objects", type=Path)
    parser.add_argument("--unresolved", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bundle", action="append", default=[], help="limit this restoration report to named bundles")
    args = parser.parse_args()
    statuses = restore(args.manifest_dir, args.lfs_objects, args.unresolved, args.output, args.bundle)
    return 2 if any(row["status"] in {"bundle_unavailable", "bundle_invalid"} for row in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())
