"""Link KIND listing events to the DART company mapping without assuming ticker continuity."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _name_key(names):
    return (
        names.astype("string").str.normalize("NFKC").str.casefold()
        .str.replace(r"주식회사|\(주\)", "", regex=True)
        .str.replace(r"\s+", "", regex=True).replace("", pd.NA)
    )


def _event_rows(listings, delistings):
    listing = listings.rename(columns={"announced_listing_date": "event_date", "listing_type": "event_type"})
    exit_events = delistings.rename(columns={"delisting_date": "event_date"}).assign(event_type="상장폐지")
    events = pd.concat([
        listing.assign(source="KIND_listing"),
        exit_events.assign(source="KIND_delisting"),
    ], ignore_index=True)
    if not (
        events["stock_code"].str.fullmatch(r"[0-9A-Z]{6}").fillna(False).all()
        and events[["market", "event_date"]].notna().all().all()
    ):
        raise ValueError("KIND event has a missing date, market, or invalid stock code")
    return events


def _join_dart(events, mapping, companies, filings, reused):
    current = companies[["stock_code", "company_name", "market", "listing_date", "corp_code_candidate"]].rename(
        columns={"company_name": "kind_snapshot_name", "market": "kind_snapshot_market",
                 "listing_date": "kind_snapshot_listing_date", "corp_code_candidate": "kind_snapshot_corp_code"}
    )
    dart = mapping[["stock_code", "corp_code", "corp_name", "mapping_status", "fye_month", "fye_status"]].rename(
        columns={"corp_code": "dart_registry_corp_code", "corp_name": "dart_registry_name",
                 "fye_month": "dart_fye_month_reference", "fye_status": "dart_fye_status_reference"}
    )
    events = events.merge(dart, how="left", on="stock_code", validate="many_to_one")
    events = events.merge(current, how="left", on="stock_code", validate="many_to_one")

    # Filing stock codes can come from a DART registry fallback; names corroborate an
    # identity, but neither the filing nor a name match establishes a listing interval.
    evidence = filings[["stock_code", "corp_code", "corp_name"]].dropna().copy()
    evidence["name_key"] = _name_key(evidence["corp_name"])
    evidence = evidence.dropna(subset=["name_key"])[["stock_code", "name_key", "corp_code"]].drop_duplicates()
    support = evidence.groupby(["stock_code", "name_key"])["corp_code"].agg(
        filing_name_candidate_count="nunique", filing_name_corp_code_candidate="first"
    ).reset_index()
    events["name_key"] = _name_key(events["company_name"])
    events = events.merge(support, how="left", on=["stock_code", "name_key"], validate="many_to_one")
    candidate_count = events["filing_name_candidate_count"].fillna(0).astype(int)
    events["filing_name_candidate_count"] = candidate_count
    filing_corp = events["filing_name_corp_code_candidate"].where(candidate_count.eq(1))
    events["filing_name_corp_code_candidate"] = filing_corp

    dart_code = events["dart_registry_corp_code"]
    kind_code = events["kind_snapshot_corp_code"]
    code_conflict = (
        (kind_code.notna() & dart_code.notna() & kind_code.ne(dart_code))
        | (filing_corp.notna() & dart_code.notna() & filing_corp.ne(dart_code))
    ).fillna(False)
    filing_match = filing_corp.eq(dart_code).fillna(False)
    dart_name_match = events["name_key"].eq(_name_key(events["dart_registry_name"])).fillna(False)
    kind_name_match = (
        events["name_key"].eq(_name_key(events["kind_snapshot_name"])) & kind_code.eq(dart_code)
    ).fillna(False)
    before_listing = events["event_date"].lt(events["kind_snapshot_listing_date"])
    known_reuse = events["stock_code"].isin(reused["code"])
    events["before_snapshot_listing_date"] = before_listing
    events["known_code_reuse"] = known_reuse
    events["dart_link_status"] = np.select(
        [known_reuse, code_conflict | candidate_count.gt(1),
         dart_code.isna() & filing_corp.notna(), dart_code.isna(),
         events["mapping_status"].ne("unique_in_dart_registry").fillna(False),
         before_listing, dart_name_match | kind_name_match, filing_match],
        ["review_known_code_reuse", "review_conflicting_corp_code",
         "filing_candidate_only", "no_dart_match",
         "review_registry_identity", "review_before_snapshot_listing",
         "matched_current_name", "matched_filing_name"],
        default="review_name_mismatch",
    )
    events["linked_dart_corp_code"] = dart_code.where(events["dart_link_status"].str.startswith("matched_"))
    events[["dart_fye_month_reference", "dart_fye_status_reference"]] = events[
        ["dart_fye_month_reference", "dart_fye_status_reference"]
    ].where(events["linked_dart_corp_code"].notna(), axis=0)
    return events.drop(columns=["name_key", "mapping_status"])


def _join_transfers(events, outcomes):
    keys = ["stock_code", "market", "event_date"]
    # Only carry the existing KRX-derived transfer evidence on an exact exit-event key.
    transfers = outcomes.loc[
        outcomes["treatment_type"].eq("TRANSFER_LISTING"),
        ["stock_code", "market", "delist_date", "link_to_code", "link_date", "krx_successor_code"],
    ].rename(columns={"delist_date": "event_date", "link_to_code": "prior_transfer_target",
                      "link_date": "prior_transfer_date"})
    transfers["event_date"] = pd.to_datetime(transfers["event_date"], errors="raise")
    transfers["source"] = "KIND_delisting"
    transfers["prior_transfer_key_match"] = True
    events = events.merge(transfers, how="left", on=[*keys, "source"], validate="many_to_one")
    events["prior_transfer_key_match"] = events["prior_transfer_key_match"].eq(True)
    target = events["reason"].str.extract(
        r"^\s*(유가증권|코스닥|코넥스)\s*시장\s*(?:이전\s*)?상장\s*$", expand=False
    )
    is_exit = events["source"].eq("KIND_delisting")
    events["kind_transfer_target_market"] = target.map(
        {"유가증권": "KOSPI", "코스닥": "KOSDAQ", "코넥스": "KONEX"}
    ).where(is_exit)
    kind_reason = target.notna() | events["reason"].str.fullmatch(r"\s*이전\s*상장\s*", na=False)
    events["transfer_candidate"] = events["prior_transfer_key_match"] | (is_exit & kind_reason)

    # Multiple source rows can describe the same new listing. Pair events only when
    # KIND names the destination and both sources agree on date, code, and company name.
    events["transfer_name_key"] = _name_key(events["company_name"])
    match_keys = ["stock_code", "event_date", "kind_transfer_target_market", "transfer_name_key"]
    entries = events.loc[events["event_type"].isin(["신규상장", "재상장"]), [*keys, "transfer_name_key"]]
    entries = entries.rename(columns={"market": "kind_transfer_target_market"}).dropna().drop_duplicates()
    events = events.merge(entries.assign(kind_transfer_same_day=True), how="left", on=match_keys, validate="many_to_one")
    events["kind_transfer_same_day"] = (
        events["kind_transfer_same_day"].eq(True)
        & events["source"].eq("KIND_delisting")
        & events["kind_transfer_target_market"].ne(events["market"])
        & ~events["known_code_reuse"]
    )
    return events.drop(columns=["transfer_name_key"])


def build_listing_events(listings, delistings, mapping, companies, filings, reused, outcomes):
    events = _join_dart(_event_rows(listings, delistings), mapping, companies, filings, reused)
    events = _join_transfers(events, outcomes)
    return events.sort_values(["stock_code", "event_date", "source", "source_batch", "source_row"], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    data = root / "data/processed"
    events = build_listing_events(
        pd.read_parquet(args.kind_dir / "share_listing_events.parquet"),
        pd.read_parquet(args.kind_dir / "delistings.parquet"),
        pd.read_parquet(data / "stock_master/dart_company_mapping.parquet"),
        pd.read_parquet(args.kind_dir / "listed_companies.parquet"),
        pd.read_parquet(data / "financial_disclosure_dates.parquet", columns=["stock_code", "corp_code", "corp_name"]),
        pd.read_csv(data / "universe/reused_code_delistings.csv", dtype={"code": "string"}),
        pd.read_csv(data / "delisting/delisting_outcomes.csv", dtype={"stock_code": "string", "link_to_code": "string",
                                                                    "krx_successor_code": "string"}),
    )
    checks = pd.concat({
        "dart_link_status": events.groupby(["event_type", "dart_link_status"]).size(),
        "transfer_candidate": events.assign(status=np.select(
            [events["kind_transfer_same_day"], events["prior_transfer_key_match"]],
            ["KIND_same_day_match", "prior_key_match"], default="KIND_reason_only"
        ))
            .loc[events["transfer_candidate"]].groupby(["event_type", "status"]).size(),
    }, names=["check", "event_type", "status"]).rename("rows").reset_index()
    events.to_parquet(data / "stock_master/stock_listing_events_dart.parquet", index=False)
    report = root / "outputs/stock_master/tables"
    report.mkdir(parents=True, exist_ok=True)
    checks.to_csv(report / "listing_event_checks.csv", index=False)
    print(events.groupby("dart_link_status").size().to_string())
    print(f"Total events: {len(events):,}, possible transfers: {events['transfer_candidate'].sum():,}")


if __name__ == "__main__":
    main()
