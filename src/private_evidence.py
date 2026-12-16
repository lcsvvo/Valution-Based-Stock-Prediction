"""Load verified record-level audit evidence supplied by the authorized researcher."""

import json
import os
from pathlib import Path


def read_evidence(field):
    path = Path(
        os.environ.get("VQ_AUDIT_EVIDENCE")
        or Path(__file__).resolve().parents[1] / "private" / "audit_evidence.json"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Original audit evidence is required for {field!r}. Set VQ_AUDIT_EVIDENCE."
        )
    with path.open(encoding="utf-8") as source:
        return json.load(source)[field]
