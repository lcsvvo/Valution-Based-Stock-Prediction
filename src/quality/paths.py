"""원자료 경로 공통 설정.

환경변수 VBSP_RAW_DIR 로 원자료 폴더를 바꿀 수 있음(기본값은 저장소의 data/raw).
원자료는 읽기만 하며 쓰지 않음.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("VBSP_RAW_DIR", ROOT / "data" / "raw"))
