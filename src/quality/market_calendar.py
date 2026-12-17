"""Retrieve the KRX annual holiday list separately from prices and index volume."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

STAGE = "06_market_data_validation"
HOLIDAYS = Path("data/processed") / STAGE / "krx_holidays.csv"
INDEX_REFERENCE = HOLIDAYS.with_name("krx_index_disagreements.csv")
KRX = "https://open.krx.co.kr/contents/"
PAGE = "/contents/MKD/01/0110/01100305/MKD01100305.jsp"
BOK = "https://snapshot.bok.or.kr/api/chart/exportChart?chart_id="


def fetch_holidays(first=2008, last=2026):
    records = []
    for year in range(first, last + 1):
        params = {"bld": "MKD/01/0110/01100305/mkd01100305_01", "name": "form"}
        token_url = KRX + "COM/GenerateOTP.jspx?" + urlencode(params, safe="/")
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://open.krx.co.kr" + PAGE}
        with urlopen(Request(token_url, headers=headers), timeout=30) as response:
            code = response.read().decode().strip()
        form = {"code": code, "search_bas_yy": year, "gridTp": "KRX", "pagePath": PAGE}
        request = Request(KRX + "OPN/99/OPN99000001.jspx", data=urlencode(form).encode(), headers=headers)
        with urlopen(request, timeout=30) as response:
            raw = response.read()
        days = [row["calnd_dd"] for row in json.loads(raw)["block1"]]
        if not days or len(set(days)) != len(days) or any(day[:4] != str(year) for day in days):
            raise ValueError(f"Invalid KRX holiday response for {year}")
        records.extend((day, hashlib.sha256(raw).hexdigest()) for day in sorted(days))
    return pd.DataFrame(records, columns=["date", "year_response_sha256"])


def fetch_index_disagreements(index, key):
    """Retain the official close and response digest for conflicting observations only."""
    rows = []
    for row in index[index.close.round(2).ne(index.ecos_close.round(2))].itertuples():
        service, label = {"KOSPI": ("kospi_dd_trd", "코스피"), "KOSDAQ": ("kosdaq_dd_trd", "코스닥")}[
            row.market
        ]
        day = row.date.strftime("%Y%m%d")
        url = f"https://data-dbg.krx.co.kr/svc/apis/idx/{service}?basDd={day}"
        with urlopen(Request(url, headers={"AUTH_KEY": key}), timeout=30) as response:
            raw = response.read()
        matches = [r for r in json.loads(raw)["OutBlock_1"] if r["IDX_NM"] == label and r["BAS_DD"] == day]
        if len(matches) != 1:
            raise ValueError(f"Expected one headline index for {row.market} {day}")
        rows.append(
            (
                row.market,
                row.date.date(),
                float(matches[0]["CLSPRC_IDX"]),
                hashlib.sha256(raw).hexdigest(),
                service,
            )
        )
    return pd.DataFrame(rows, columns=["market", "date", "krx_api_close", "response_sha256", "service"])


if __name__ == "__main__":
    HOLIDAYS.parent.mkdir(parents=True, exist_ok=True)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, help="Compare disputed rows of market_indices.parquet")
    args = parser.parse_args()
    if args.index:
        fetch_index_disagreements(pd.read_parquet(args.index), os.environ["KRX_API_KEY"]).to_csv(
            INDEX_REFERENCE, index=False
        )
    else:
        fetch_holidays().to_csv(HOLIDAYS, index=False)
