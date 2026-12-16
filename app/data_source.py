"""Load an authorized evaluation snapshot from a local directory."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os

def data_dir():
    configured = os.environ.get("VALUE_QUEST_SNAPSHOT_DIR")
    if not configured:
        raise FileNotFoundError("Set VALUE_QUEST_SNAPSHOT_DIR to an authorized snapshot directory.")
    return Path(configured).expanduser()


def _manifest():
    return json.loads((data_dir() / "manifest.json").read_text(encoding="utf-8"))


SNAPSHOT = "companies.json.gz"


def assessment_date():
    return datetime.fromisoformat(_manifest()["evaluation_date"])


def snapshot_revision():
    return _manifest()["files_sha256"][SNAPSHOT]


def verified_data(name, digest=None):
    payload = (data_dir() / name).read_bytes()
    if sha256(payload).hexdigest() != (digest or _manifest()["files_sha256"][name]):
        raise ValueError(f"Data checksum mismatch: {name}")
    return payload


def load_snapshot(revision):
    rows = json.loads(gzip.decompress(verified_data(SNAPSHOT, revision)))
    if len(rows) != _manifest()["company_count"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Company snapshot size or identifiers do not match the manifest")
    return rows
