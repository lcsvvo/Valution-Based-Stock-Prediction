"""Collect dated cash dividends and audit the team's listing-event evidence."""

from src.private_evidence import read_evidence

import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.quality.paths import RAW_DIR, ROOT
from src.quality.stock_dividend_api import CACHE, DividendAPI, DividendAPIError, atomic_bytes, collect_snapshot, verify_pilot

STAGE = "16_corporate_actions"
PRIOR = ROOT / "data/processed/05_data_collection/run_20261204_190320_742594/prior"
DEFAULT_DAILY = RAW_DIR / "daily.parquet"
TEAM_INPUTS = {
    "securities": "85f89e6da7cb3f5e03d6d3f1f4f92fde0b1d2de7f47cb966afbce83aa683178f",
    "daily_quotes": "2e4bf1af54ab35a222eba2ae94c6df539e9547b7cb153118ff60474196fedac6",
}
START = date(2014, 1, 1)
SYMBOL = re.compile(r"[0-9A-Z]{6}")
ISIN = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")
AMOUNT = pa.decimal128(28, 8)
SCHEMA = pa.schema([
    ("stock_code", pa.string()), ("isin", pa.string()), ("company_name", pa.string()),
    ("security_name", pa.string()), ("issuer_id", pa.string()),
    ("share_class", pa.string()), ("source_share_class_code", pa.string()),
    ("source_share_class_name", pa.string()),
    ("cash_dividend_per_share", AMOUNT), ("source_differential_dividend_amount", AMOUNT),
    ("currency", pa.string()), ("record_date", pa.date32()), ("cash_payment_date", pa.date32()),
    ("ex_dividend_date", pa.date32()), ("ex_dividend_evidence", pa.string()),
    ("api_snapshot_date", pa.date32()), ("reason_code", pa.string()), ("reason_name", pa.string()),
    ("mapping_status", pa.string()), ("mapping_method", pa.string()), ("payment_date_status", pa.string()),
    ("same_security_record_date_variant", pa.bool_()),
])


def team_input(prior, cache, name):
    oid = TEAM_INPUTS[name]
    source = prior / f"{name}.parquet"
    download = cache / "team_lfs" / "objects" / oid[:2] / oid[2:4] / oid
    for path in (source, download):
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == oid:
            return path
    raise FileNotFoundError(f"origin/main Git LFS data is required for {name}.parquet (SHA-256 {oid})")


def stock_scope(path, supplement):
    dates, codes = set(), set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=250000, columns=["거래일", "종목코드"]):
        dates.update(d for d in batch.column(0).unique().to_pylist() if d is not None)
        codes.update(code for code in batch.column(1).unique().to_pylist() if code and SYMBOL.fullmatch(code))
    if not dates or not codes:
        raise ValueError("daily data does not contain trading dates and stock codes")
    extra = pd.read_parquet(supplement, columns=["date", "stock_code", "close"])
    extra = extra[extra.close.gt(0) & extra.stock_code.str.fullmatch(SYMBOL, na=False)]
    if extra.empty:
        raise ValueError("team supplement does not contain confirmed quotes")
    return max(max(dates), extra.date.max().date()), codes | set(extra.stock_code)


def security_map(path):
    data = pd.read_parquet(path, columns=["isin", "stock_code"]).dropna().drop_duplicates()
    data = data[data.stock_code.str.fullmatch(SYMBOL, na=False) & data["isin"].str.fullmatch(ISIN, na=False)]
    unique = data[~data.duplicated("isin", keep=False)]
    return dict(zip(unique["isin"], unique.stock_code))


def text(value):
    return None if value is None else str(value).strip() or None


def parse_date(value):
    value = text(value)
    if value is not None and re.fullmatch(r"[0-9]{8}", value):
        try:
            return datetime.strptime(value, "%Y%m%d").date()
        except ValueError:
            pass
    return None


def parse_amount(value):
    if text(value) is None:
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
        if result.is_finite() and result == result.quantize(Decimal("0.00000001")):
            return result
    except InvalidOperation:
        pass
    return None


def domestic_short_code(isin):
    if not isin or not isin.startswith("KR7") or not ISIN.fullmatch(isin):
        return None
    digits = "".join(char if char.isdigit() else str(ord(char) - 55) for char in isin)
    checksum = sum(sum(map(int, str(int(char) * (1 + i % 2)))) for i, char in enumerate(reversed(digits)))
    return isin[3:9] if checksum % 10 == 0 else None


def payment_status(raw, paid, record):
    if paid is not None:
        return "earlier_than_record_date" if paid < record else "dated"
    return "missing" if text(raw) in {None, "0", "00000000", "-"} else "invalid"


def cash_events(rows, universe, last, snapshot, master, ex_dates):
    counts = Counter()
    output = {}
    variants = Counter()
    for source in rows:
        amount = parse_amount(source["stckGenrDvdnAmt"])
        differential = parse_amount(source.get("stckGrdnDvdnAmt"))
        record = parse_date(source["dvdnBasDt"])
        if amount is None:
            counts["missing_or_invalid_cash_amount"] += 1
        if amount is None or amount <= 0:
            if differential is not None and differential > 0:
                counts["differential_amount_without_positive_per_share_cash"] += 1
            counts["without_positive_cash_amount"] += 1
            continue
        if record is None:
            counts["positive_cash_invalid_record_date"] += 1
            continue
        if not START <= record <= last:
            counts["cash_outside_record_date_range"] += 1
            continue
        counts["source_cash_rows_in_period"] += 1
        if "무배당" in (text(source.get("stckDvdnRcdNm")) or ""):
            counts["positive_cash_with_no_dividend_reason"] += 1
            continue

        share_code = text(source.get("scrsItmsKcd"))
        share_name = text(source["scrsItmsKcdNm"])
        share = {"0101": "common", "0201": "preferred"}.get(share_code)
        if share is None:
            share = "preferred" if "우선" in (share_name or "") else "other_or_unknown"
        isin = text(source["isinCd"])
        candidate = master.get(isin)
        method = "team_security_master" if candidate else None
        if candidate is None and share == "common":
            candidate = domestic_short_code(isin)
            method = "domestic_common_isin_code" if candidate else None
        mapping = "unmapped_isin" if candidate is None else "matched"
        if candidate is not None and candidate not in universe:
            counts["valid_short_code_outside_price_universe"] += 1
            continue
        raw_paid = source["cashDvdnPayDt"]
        paid = parse_date(raw_paid)
        ex_date, proof = ex_dates.get((isin, record), (None, None))
        item = {
            "stock_code": candidate, "isin": isin, "company_name": text(source.get("stckIssuCmpyNm")),
            "security_name": text(source.get("isinCdNm")), "issuer_id": text(source.get("crno")),
            "share_class": share, "source_share_class_code": share_code, "source_share_class_name": share_name,
            "cash_dividend_per_share": amount, "source_differential_dividend_amount": differential,
            "currency": "KRW" if isin and isin.startswith("KR") else None,
            "record_date": record, "cash_payment_date": paid,
            "ex_dividend_date": ex_date, "ex_dividend_evidence": proof, "api_snapshot_date": snapshot,
            "reason_code": text(source.get("stckDvdnRcd")), "reason_name": text(source.get("stckDvdnRcdNm")),
            "mapping_status": mapping, "mapping_method": method, "payment_date_status": payment_status(raw_paid, paid, record),
        }
        security = isin or (item["issuer_id"], item["company_name"], item["security_name"])
        group = security, record, share_code
        key = group + (item["issuer_id"], paid, amount, differential, item["reason_code"])
        if key in output:
            counts["duplicate_event_rows_removed"] += 1
            continue
        output[key] = item
        variants[group] += 1
    for key, item in output.items():
        item["same_security_record_date_variant"] = variants[key[:3]] > 1
    return list(output.values()), counts


def listing_review(path, last, universe):
    data = pd.read_parquet(path)
    within = data[data.announced_listing_date.between(pd.Timestamp(START), pd.Timestamp(last))
                  & data.stock_code.isin(universe)].copy()
    reason = within.reason.fillna("").str.replace(r"\s+", "", regex=True)
    patterns = {
        "split": r"액면분할|주식분할",
        "reverse_split": r"액면병합|주식병합",
        "capital_increase": r"유상증자|무상증자|유무상증자",
        "capital_reduction": r"감자|자본감소",
    }
    results, masks = [], {}
    for category, pattern in patterns.items():
        mask = reason.str.contains(pattern, regex=True)
        masks[category] = mask
        rows = within[mask]
        for check, n in (
            ("source_listing_rows", len(rows)),
            ("with_issue_share_count", rows.issue_share_count.notna().sum()),
            ("effective_date_unconfirmed", len(rows)),
            ("ratio_unconfirmed", len(rows)),
        ):
            results.append({"check": check, "scope": category, "value": int(n)})
    selected = pd.DataFrame(masks)
    review = within.loc[selected.any(axis=1), [
        "stock_code", "company_name", "market", "listing_type", "reason", "announced_listing_date",
        "issue_share_count", "par_value_reported", "source_batch", "source_row",
    ]].copy()
    review["event_types"] = selected.loc[review.index].apply(
        lambda row: "|".join(row.index[row]), axis=1,
    )
    review["effective_date"] = pd.NaT
    review["action_ratio"] = pd.NA
    return results, review


def verify_output(path, expected, universe, last, sessions):
    table = pq.read_table(path)
    if table.schema != SCHEMA or table.num_rows != len(expected):
        raise ValueError("cash dividend output schema or row count differs")
    rows = table.to_pylist()
    if rows != expected:
        raise ValueError("stored cash dividends differ from verified rows")
    for row in rows:
        code = row["stock_code"]
        if (row["mapping_status"] == "matched") != (code in universe):
            raise ValueError("cash dividend stock identifier does not match the documented scope")
        isin = row["isin"]
        expected_currency = "KRW" if isin and isin.startswith("KR") else None
        if not START <= row["record_date"] <= last or row["currency"] != expected_currency:
            raise ValueError("cash dividend date or currency differs from the documented scope")
        if row["cash_dividend_per_share"] <= 0:
            raise ValueError("positive cash dividend amount is required")
        ex_date, proof = row["ex_dividend_date"], row["ex_dividend_evidence"]
        if ex_date is not None and (not proof or ex_date not in sessions or ex_date >= row["record_date"]):
            raise ValueError("cash dividend ex-date needs an explicit KRX source")


def run(daily, prior, cache, output_dir, data_dir):
    last, universe = stock_scope(daily, team_input(prior, cache, "daily_quotes"))
    master = security_map(team_input(prior, cache, "securities"))
    calendar = pd.read_parquet(prior / "calendar.parquet")
    sessions = set(calendar.loc[calendar.is_session.fillna(False), "date"].dt.date)
    if last not in sessions:
        raise ValueError("last quote date is outside the verified KRX session calendar")
    listing, listing_rows = listing_review(prior / "share_listing_events.parquet", last, universe)
    api = DividendAPI(cache)
    pilot = verify_pilot(api)
    raw, progress = collect_snapshot(api, pilot)
    ex_dates = {
        (isin, date.fromisoformat(record)): (date.fromisoformat(ex), source)
        for isin, record, ex, source in read_evidence("krx_dividend_ex_dates")
    }
    cash, counts = cash_events(raw, universe, last, parse_date(pilot["basDt"]), master, ex_dates)
    header = [
        {"check": "first_record_date_in_scope", "scope": "cash", "value": START},
        {"check": "last_quote_session", "scope": "cash", "value": last},
        {"check": "price_universe_tickers", "scope": "cash", "value": len(universe)},
        {"check": "security_master_isins", "scope": "cash", "value": len(master)},
        *({"check": k, "scope": "api", "value": v} for k, v in progress.items()),
        *({"check": k, "scope": "cash", "value": v} for k, v in sorted(counts.items())),
        *listing,
    ]
    if progress["status"] == "complete" or raw:
        file = data_dir / "cash_dividends.parquet"
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(cash, schema=SCHEMA), sink)
        atomic_bytes(file, sink.getvalue().to_pybytes())
        verify_output(file, cash, universe, last, sessions)
        status = Counter(x["mapping_status"] for x in cash)
        classes = Counter(x["share_class"] for x in cash)
        payments = Counter(x["payment_date_status"] for x in cash)
        methods = Counter(x["mapping_method"] or "unmapped" for x in cash)
        currencies = Counter(x["currency"] or "unconfirmed" for x in cash)
        checks = {"cash_events": len(cash), "mapped_tickers": len({x["stock_code"] for x in cash if x["stock_code"]}),
                  "ex_date_unconfirmed": sum(x["ex_dividend_date"] is None for x in cash),
                  "same_security_record_date_variant_rows": sum(x["same_security_record_date_variant"] for x in cash)}
        for scope, totals in (("result", checks), ("mapping", status), ("mapping_method", methods),
                              ("share_class", classes), ("payment_date", payments), ("currency", currencies)):
            header.extend({"check": k, "scope": scope, "value": v} for k, v in sorted(totals.items()))
        print(f"cash={len(cash)} mapped_tickers={checks['mapped_tickers']} unmapped={status['unmapped_isin']} "
              f"ex_date_unconfirmed={checks['ex_date_unconfirmed']} through={last}", flush=True)
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, ["check", "scope", "value"])
    writer.writeheader()
    writer.writerows(header)
    atomic_bytes(output_dir / "collection_summary.csv", csv_text.getvalue().encode("utf-8-sig"))
    review_file = output_dir / "share_listing_review.csv"
    atomic_bytes(review_file, listing_rows.to_csv(index=False).encode("utf-8-sig"))
    reread = pd.read_csv(review_file, dtype={"stock_code": str})
    if (len(reread) != len(listing_rows) or not set(reread.stock_code) <= universe
            or reread.duplicated(["market", "source_batch", "source_row"]).any()):
        raise ValueError("listing-event review differs from the indexed team source rows")
    print(progress, flush=True)
    return int(progress["status"] != "complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily", type=Path, default=DEFAULT_DAILY)
    p.add_argument("--prior", type=Path, default=PRIOR)
    p.add_argument("--cache", type=Path, default=CACHE)
    args = p.parse_args()
    try:
        return run(args.daily, args.prior, args.cache, ROOT / "outputs" / STAGE / "tables",
                   ROOT / "data/processed" / STAGE)
    except DividendAPIError as error:
        print(f"OpenDATA: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
