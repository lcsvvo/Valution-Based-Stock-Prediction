"""Load an authorized evaluation snapshot from disk or a pinned GitHub commit."""
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import re

import requests


@lru_cache(maxsize=4)
def _github_file(source, token, name):
    match = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", source, re.ASCII)
    if not match or not token:
        raise ValueError("Configure a pinned GitHub snapshot and a read token.")
    repository, revision = match.groups()
    response = requests.get(
        f"https://api.github.com/repos/{repository}/contents/streamlit/data/{name}",
        params={"ref": revision},
        headers={
            "Accept": "application/vnd.github.raw+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        allow_redirects=False,
        timeout=(5, 15),
    )
    if response.status_code != 200:
        raise OSError(f"GitHub snapshot request failed (HTTP {response.status_code}).")
    return response.content


def _read_file(name):
    configured = os.environ.get("VALUE_QUEST_SNAPSHOT_DIR")
    if configured:
        return (Path(configured).expanduser() / name).read_bytes()
    source = os.environ.get("VALUE_QUEST_SNAPSHOT_GITHUB", "")
    if not source:
        raise FileNotFoundError("Configure an authorized snapshot directory or GitHub source.")
    return _github_file(source, os.environ.get("VALUE_QUEST_SNAPSHOT_TOKEN", ""), name)


def _manifest():
    return json.loads(_read_file("manifest.json"))


SNAPSHOT = "companies.json.gz"


def assessment_date():
    return datetime.fromisoformat(_manifest()["evaluation_date"])


def snapshot_revision():
    return _manifest()["files_sha256"][SNAPSHOT]


def verified_data(name, digest=None):
    payload = _read_file(name)
    if sha256(payload).hexdigest() != (digest or _manifest()["files_sha256"][name]):
        raise ValueError(f"Data checksum mismatch: {name}")
    return payload


def load_snapshot(revision):
    rows = json.loads(gzip.decompress(verified_data(SNAPSHOT, revision)))
    if len(rows) != _manifest()["company_count"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Company snapshot size or identifiers do not match the manifest")
    return rows
