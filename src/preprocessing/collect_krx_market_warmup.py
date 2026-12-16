"""Collect the KRX sessions needed by the STEP 30 756-session price feature."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/05_data_collection/krx_api"
INDEX = ROOT / "data/processed/05_data_collection/run_20261204_190320_742594/prior/market_indices.parquet"
SERVICES = ("stk_bydd_trd", "ksq_bydd_trd", "stk_isu_base_info", "ksq_isu_base_info")


def api_key():
    if value := os.environ.get("KRX_API_KEY"):
        return value
    config = ROOT / ".env"
    if config.is_file():
        match = re.search(r"^\s*(?:export\s+)?KRX_API_KEY\s*=\s*(.+)$",
                          config.read_text("utf-8-sig"), re.MULTILINE)
        if match:
            return match[1].strip().strip("\"'")
    raise RuntimeError("KRX_API_KEY is unavailable")


def collect_one(key, service, day):
    target = RAW / service / f"{day}.json"
    if target.exists():
        return False
    request = Request(f"https://data-dbg.krx.co.kr/svc/apis/sto/{service}?basDd={day}",
                      headers={"AUTH_KEY": key})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=25) as response:
                body = response.read()
            rows = json.loads(body).get("OutBlock_1", [])
            if not rows:
                raise ValueError(f"Empty KRX response for {service} {day}")
            if service.endswith("_trd") and any(str(row.get("BAS_DD")) != day for row in rows):
                raise ValueError(f"KRX response date differs for {service} {day}")
            if service.endswith("_info") and any(
                    not row.get("ISU_CD") or not re.fullmatch(r"[0-9]{8}", str(row.get("LIST_DD")))
                    or str(row["LIST_DD"]) > day for row in rows):
                raise ValueError(f"Invalid listing evidence for {service} {day}")
            with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                temp.write(body)
                staging = Path(temp.name)
            try:
                if not target.exists():
                    staging.rename(target)
            finally:
                staging.unlink(missing_ok=True)
            return True
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"KRX {service} {day} returned HTTP {error.code}") from None
            wait = error.headers.get("Retry-After", "")
            sleep(max(2 ** (attempt + 1), int(wait) if wait.isdigit() else 0))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise RuntimeError(f"KRX {service} {day} could not be reached") from None
            sleep(2 ** (attempt + 1))
        except json.JSONDecodeError:
            if attempt == 3:
                raise RuntimeError(f"KRX {service} {day} returned non-JSON responses") from None
            sleep(2 ** (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2011-01-11")
    parser.add_argument("--end", default="2012-12-31")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    args = parser.parse_args()
    first, last = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if not pd.Timestamp("2010-01-04") <= first <= last < pd.Timestamp("2013-01-01"):
        raise ValueError("Expected a dated KRX session range before 2013")
    dates = pd.to_datetime(pd.read_parquet(INDEX, columns=["date"]).date.drop_duplicates())
    days = sorted(dates.loc[dates.between(first, last)].dt.strftime("%Y%m%d"))
    if not days:
        raise ValueError("No official sessions in the requested range")
    key = api_key()
    jobs = [(service, day) for day in days for service in SERVICES]
    for service in SERVICES:
        (RAW / service).mkdir(parents=True, exist_ok=True)
    print(f"KRX {days[0]}–{days[-1]}: {len(days)} sessions, {len(jobs)} market/service requests", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        done = 0
        for index, downloaded in enumerate(workers.map(lambda job: collect_one(key, *job), jobs), 1):
            done += downloaded
            if index % 100 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} checked, {done} newly downloaded", flush=True)


if __name__ == "__main__":
    main()
