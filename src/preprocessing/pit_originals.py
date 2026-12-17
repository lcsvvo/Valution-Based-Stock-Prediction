"""Extract dated issuer names and share-count evidence from exact OpenDART originals."""
import argparse
import hashlib
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from lxml import etree

from src.quality.filing_archive import FilingArchives

STAGE = "18_price_financial_pit"
PROCESSED = Path("data/processed")
DATA = PROCESSED / STAGE
RAW = Path("data/raw") / STAGE
STEP09 = PROCESSED / "09_pre_eda_financial_readiness/followup"
FIN_DIR = Path("data/processed/filing_and_valuation/10_filing_financials")
FROZEN = FIN_DIR.parent / "16_final_financial_panel/integrated/issuer_quarter_final_panel.parquet"
PRICE = PROCESSED / "10_price_mapping/price_panel.parquet"
TABLES = Path("outputs") / STAGE / "tables"


def request_plan(archives, receipts):
    queue = pd.read_csv("private/pit_full/unresolved_security_spells.csv", dtype={"code": str})
    ledger = pd.read_parquet(STEP09 / "filing_timing.parquet")
    original = ledger[ledger.receipt_version.eq("original") & ledger.receipt_date.between("2014", "2023-12-31")]
    joined = queue.merge(original, left_on="code", right_on="stock_code")
    joined = joined[joined.available_on.ge(joined[["listing_date", "first_dt"]].apply(pd.to_datetime).max(axis=1))
                    & joined.available_on.le(pd.to_datetime(joined.last_dt))]
    first = joined.sort_values(["observations", "available_on"], ascending=[False, True]).drop_duplicates(
        ["code", "isin", "spell_id", "market", "listing_date"])
    known = {p.stem for p in (archives / "document").glob("*")}
    first = first[~first.rcept_no.isin(known)][["rcept_no", "corp_code", "code", "observations"]]
    first["reason"] = "earliest_original_in_unlinked_spell"
    # Prioritize missing current accounts only where STEP 10 never requested the document.
    f = pd.read_parquet(receipts)
    f = f[f.receipt_date.astype(str).between("2014-01-01", "2023-12-31") & f.report_period_end.astype(str).ge("2014")
          & f.document_status.eq("not_requested") & f.missing_accounts.fillna("").ne("")
          & ~f.rcept_no.isin(known)].sort_values("rcept_no")
    f = f.drop_duplicates("corp_code").rename(columns={"ticker": "code"})
    f["reason"] = "missing_current_account_unrequested_document"
    return pd.concat([first.head(40), f.head(20)[["rcept_no", "corp_code", "code", "reason"]]]).drop_duplicates("rcept_no")


def read_document(path, *, allow_combined_share_unit=False):
    with zipfile.ZipFile(path) as z:
        names = [name for name in z.namelist() if name.lstrip("/") == path.stem + ".xml"]
        if len(names) != 1:
            return None
        raw = z.read(names[0])
    try:
        body = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        body = raw.decode("cp949", errors="replace")
    header = re.search(r'<COMPANY-NAME\b[^>]*AREGCIK="(\d{8})"[^>]*>([^<>]+)</COMPANY-NAME>', body[:12000])
    if not header:
        return None
    cover = body.partition("<COVER>")[2].partition("</COVER>")[0]
    periods = re.findall(r'AUNIT="PERIODTO"\s+AUNITVALUE="(\d{8})"', cover)
    row = dict(doc_corp=header[1], historical_name=header[2], cover_end=periods[0] if len(periods) == 1 else None)
    tables = re.findall(r'<TABLE-GROUP\b[^>]*ACLASS="TOT_STK"[^>]*>.*?</TABLE-GROUP>', body, re.S)
    if len(tables) != 1 or not row["cover_end"]:
        return row
    table = etree.fromstring(tables[0].replace("&cr;", " ").encode(), etree.XMLParser(recover=True, no_network=True))
    def fields(key):
        return [("".join(e.itertext()).strip(), e.get("AUNITVALUE"))
                for e in table.xpath('//*[@ACODE=$k or @AUNIT=$k]', k=key)]
    dates = fields("BASE_DT")
    stock_units = fields("STOCK")
    ordinary = any(re.fullmatch(r"\(?단위[:：]주\)?", re.sub(r"\s+", "", v))
                   for v, _ in stock_units)
    combined_units = fields("STOCKPERCENT") if allow_combined_share_unit and not stock_units else []
    combined = (len(combined_units) == 1 and combined_units[0][1] == "1"
                and re.fullmatch(r"\(단위[:：]주,%\)", re.sub(r"\s+", "", combined_units[0][0])))
    if len(dates) != 1 or dates[0][1] != row["cover_end"] or not (ordinary or combined):
        return row
    classes = [s for s, _ in fields("STK_KND_TOT")]
    if classes.count("보통주") != 1:
        return row
    counts = {}
    for key in ["ISU_STK3", "TRS_STK", "FLT_STK"]:
        values, totals = fields(key), fields("SUM_" + key)
        if len(values) != len(classes) or len(totals) != 1:
            return row
        def amount(s):
            return int(s.replace(",", "")) if re.fullmatch(r"\d+(,\d{3})*", s) else None
        total = amount(totals[0][0])
        common = amount(values[classes.index("보통주")][0])
        if total is None or total != common:
            return row
        counts[key] = total
    issued, treasury, outstanding = counts.values()
    if issued - treasury == outstanding and outstanding > 0:
        row.update(issued_common=issued, treasury_common=treasury, outstanding_common=outstanding)
    return row


def extract(archives, destinations):
    timing = pd.read_parquet(STEP09 / "filing_timing.parquet", columns=["rcept_no", "stock_code"])
    queue = pd.read_csv("private/pit_full/unresolved_security_spells.csv", dtype={"code": str})
    targets = set(timing.loc[timing.stock_code.isin(queue.code), "rcept_no"])
    frozen = pd.read_parquet(FROZEN, columns=["rcept_no", "report_period_end", "equity"])
    share_targets = set(frozen.loc[frozen.equity.notna() & frozen.report_period_end.dt.year.between(2014,2023), "rcept_no"])
    def read(item):
        path, kind, origin = item
        receipt = path.stem
        if kind == "document":
            row = read_document(path)
        else:
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if n.endswith(".xbrl") and re.match(r"^\d{8}_", n)]
                if len(names) != 1:
                    return None
                b = z.read(names[0])
                names_ko = set(re.findall(rb'<[\w-]+:EntityRegistrantName\b[^>]*xml:lang="ko"[^>]*>([^<>]+)<', b))
                if len(names_ko) != 1:
                    return None
                row = dict(doc_corp=names[0][:8], historical_name=names_ko.pop().decode("utf-8"))
        if row:
            return dict(rcept_no=receipt, kind=kind, origin=origin,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **row)
        return None

    jobs = [(p, kind, origin) for directory, origin in [(archives, "local"), (RAW, "collected")]
            for kind in ["document", "xbrl"] for p in sorted((directory/kind).glob("*.zip"))
            if "2014" <= p.stem[:4] <= "2023"
            and (origin == "collected" or p.stem in targets or kind == "document" and p.stem in share_targets)]
    print("Local and collected archive targets:", len(jobs), flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for index, row in enumerate(pool.map(read, jobs), 1):
            if row:
                rows.append(row)
            if index % 2500 == 0:
                print("Scanned", index, "of", len(jobs), flush=True)
    df = pd.DataFrame(rows)
    for col in ("issued_common", "treasury_common", "outstanding_common"):
        df[col] = df.get(col, pd.Series(dtype="Int64")).astype("Int64")
    df.to_parquet(destinations, index=False)
    print(df.groupby(["origin", "kind"]).size(), "share tables", df.issued_common.count(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "collect", "extract"])
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--financial-dir", type=Path, default=FIN_DIR)
    args = p.parse_args()
    plan = TABLES / "collection_plan.csv"
    if args.action == "plan":
        TABLES.mkdir(parents=True, exist_ok=True)
        df = request_plan(args.archives, args.financial_dir / "filing_receipts_full.parquet")
        df.to_csv(plan, index=False, mode="x")
        print(df.groupby("reason").size())
    elif args.action == "collect":
        client = FilingArchives(cache=RAW)
        for rid in pd.read_csv(plan, dtype=str).rcept_no.unique():
            if any((args.archives / "document" / (rid + ext)).exists() for ext in [".zip", ".json"]):
                continue
            _, status = client.get(rid)
            print(rid, status, flush=True)
    else:
        DATA.mkdir(parents=True, exist_ok=True)
        path = DATA / "original_evidence.parquet"
        if path.exists():
            raise FileExistsError(path)
        extract(args.archives, path)


if __name__ == "__main__":
    main()
