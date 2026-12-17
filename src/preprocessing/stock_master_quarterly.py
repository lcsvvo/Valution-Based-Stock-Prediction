"""Build a 2014–2023 quarter-end stock master with dated identity evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.stock_master_listing import _name_key

SERVICES = {"KOSPI": "stk_isu_base_info", "KOSDAQ": "ksq_isu_base_info"}
FIELDS = {
    "ISU_SRT_CD": "stock_code", "ISU_CD": "isin", "ISU_NM": "security_name",
    "ISU_ABBRV": "short_name", "MKT_TP_NM": "market",
    "KIND_STKCERT_TP_NM": "share_class", "LIST_DD": "listing_date",
}
KEY = ["snapshot_date", "market", "stock_code"]


def read_snapshots(calendar_path, directory):
    calendar = pd.read_parquet(calendar_path, columns=["date", "is_session"])
    sessions = calendar.loc[calendar["is_session"].fillna(False) & calendar["date"].dt.year.between(2014, 2023), "date"]
    ends = sessions.groupby(sessions.dt.to_period("Q")).max()
    if not ends.index.equals(pd.period_range("2014Q1", "2023Q4", freq="Q")):
        raise ValueError("The trading calendar does not contain all 40 quarters")
    frames = []
    for as_of in ends:
        day = as_of.strftime("%Y%m%d")
        for market, service in SERVICES.items():
            path = directory / service / f"{day}.json"
            rows = pd.DataFrame(json.loads(path.read_bytes())["OutBlock_1"])
            if rows.empty or not rows["MKT_TP_NM"].eq(market).all() or (
                "BAS_DD" in rows and not rows["BAS_DD"].dropna().eq(day).all()
            ):
                raise ValueError(f"Invalid KRX snapshot: {service}/{path.name}")
            frames.append(rows[list(FIELDS)].rename(columns=FIELDS).assign(snapshot_date=as_of))
    stocks = pd.concat(frames, ignore_index=True)
    stocks["snapshot_date"] = stocks["snapshot_date"].astype("datetime64[ns]")
    stocks["listing_date"] = pd.to_datetime(stocks["listing_date"], format="%Y%m%d", errors="raise")
    if (
        stocks[list(FIELDS.values())].isna().any().any()
        or not stocks["stock_code"].str.fullmatch(r"[0-9A-Z]{6}").all()
        or stocks["listing_date"].gt(stocks["snapshot_date"]).any()
        or stocks.duplicated(KEY).any()
    ):
        raise ValueError("Missing fields, malformed codes, future listing dates, or duplicate stock rows")
    return stocks.sort_values(KEY, ignore_index=True)


def _aliases(stocks):
    aliases = stocks[["stock_code", "market", "snapshot_date"]].copy()
    aliases["row"] = stocks.index
    names = pd.concat([
        aliases.assign(name_key=_name_key(stocks["security_name"])),
        aliases.assign(name_key=_name_key(stocks["short_name"])),
    ], ignore_index=True)
    trailing_share_class = names["row"].map(stocks["share_class"]).eq("보통주") & names["name_key"].str.endswith(
        "보통주", na=False
    )
    common_alias = names.loc[trailing_share_class].copy()
    common_alias["name_key"] = common_alias["name_key"].str.removesuffix("보통주").replace("", pd.NA)
    return pd.concat([names, common_alias], ignore_index=True).dropna(subset=["name_key"]).drop_duplicates(
        ["row", "name_key"]
    )


def attach_corporate_identity(stocks, aliases, mapping, filings, reuse_codes):
    evidence = filings.dropna(subset=["stock_code", "corp_code", "available_date"]).copy()
    evidence["name_key"] = _name_key(evidence["corp_name"])
    evidence = evidence.dropna(subset=["name_key"])
    first = evidence.groupby(["stock_code", "name_key", "corp_code"], as_index=False)["available_date"].min()
    eligible = aliases.merge(first, on=["stock_code", "name_key"], how="inner")
    eligible = eligible.loc[eligible["available_date"].le(eligible["snapshot_date"])]
    dated = eligible.groupby("row").agg(
        dated_dart_candidate_count=("corp_code", "nunique"),
        dated_corp_code=("corp_code", "first"),
        dated_dart_evidence_available_date=("available_date", "min"),
    )
    master = stocks.join(dated)
    master["dated_dart_candidate_count"] = master["dated_dart_candidate_count"].fillna(0).astype(int)

    registry = mapping.set_index("stock_code")
    master["dart_registry_code_reference"] = master["stock_code"].map(registry["corp_code"])
    registry_names = _name_key(registry["corp_name"])
    match = aliases["name_key"].eq(aliases["stock_code"].map(registry_names)).fillna(False)
    registry_name_match = master.index.isin(aliases.loc[match, "row"])
    registry_status = master["stock_code"].map(registry["mapping_status"])
    has_registry = master["dart_registry_code_reference"].notna()
    unique_dated = master["dated_dart_candidate_count"].eq(1)
    registry_conflict = unique_dated & has_registry & master["dated_corp_code"].ne(master["dart_registry_code_reference"])
    master["known_code_reuse"] = master["stock_code"].isin(reuse_codes)
    master["dart_link_status"] = np.select(
        [master["known_code_reuse"], master["dated_dart_candidate_count"].gt(1), registry_conflict,
         has_registry & registry_status.ne("unique_in_dart_registry"), unique_dated,
         registry_name_match, has_registry],
        ["review_known_code_reuse", "review_multiple_dated_ids", "review_registry_dated_conflict",
         "review_registry_identity", "matched_dated_dart", "registry_name_only", "review_registry_name"],
        default="no_dated_identity",
    )
    linked = master["dart_link_status"].eq("matched_dated_dart")
    master["dart_corp_code"] = master.pop("dated_corp_code").where(linked)
    master["dated_dart_evidence_available_date"] = master["dated_dart_evidence_available_date"].where(linked)
    same_corp = linked & master["dart_corp_code"].eq(master["dart_registry_code_reference"])
    master["dart_fye_month_reference"] = master["stock_code"].map(registry["fye_month"]).where(same_corp)
    master["dart_fye_status_reference"] = master["stock_code"].map(registry["fye_status"]).where(same_corp)
    return master


def _event_candidates(aliases, events):
    fields = ["stock_code", "market", "company_name", "event_date", "event_type", "reason"]
    event = events[fields].drop_duplicates().copy()
    event["name_key"] = _name_key(event["company_name"])
    event["event_date"] = event["event_date"].astype("datetime64[ns]")
    return aliases.merge(event.dropna(subset=["name_key"]), on=["stock_code", "market", "name_key"])


def _attach_transfers(master, aliases, events):
    moves = events.loc[events["kind_transfer_same_day"], [
        "stock_code", "market", "company_name", "event_date", "kind_transfer_target_market",
    ]].rename(columns={"market": "prior_market", "kind_transfer_target_market": "market"})
    moves["name_key"] = _name_key(moves["company_name"])
    moves["event_date"] = moves["event_date"].astype("datetime64[ns]")
    by_name = aliases.merge(moves.dropna(subset=["name_key"]), on=["stock_code", "market", "name_key"])
    by_name = by_name.loc[
        by_name["event_date"].le(by_name["snapshot_date"])
        & by_name["event_date"].ge(by_name["row"].map(master["listing_date"]))
    ].assign(kind_transfer_match_basis="same_name")

    # Historical KRX names can differ from names retained in the KIND listing table.
    # Require observed consecutive quarters, the same ISIN, and an intervening KIND transfer.
    observations = master[["stock_code", "market", "snapshot_date", "isin", "listing_date"]].sort_values(
        ["stock_code", "snapshot_date"]
    )
    observations = observations.loc[~observations.duplicated(["stock_code", "snapshot_date"], keep=False)]
    previous = observations.groupby("stock_code")[["market", "snapshot_date", "isin"]].shift()
    consecutive = observations["snapshot_date"].dt.to_period("Q").eq(
        previous["snapshot_date"].dt.to_period("Q") + 1
    )
    switch = consecutive & observations["market"].ne(previous["market"]) & observations["isin"].eq(previous["isin"])
    episode_keys = ["stock_code", "market", "isin", "listing_date"]
    transitions = observations.loc[switch].assign(
        prior_market=previous.loc[switch, "market"],
        prior_snapshot=previous.loc[switch, "snapshot_date"],
    )
    transitions = transitions.merge(
        moves[["stock_code", "market", "prior_market", "event_date"]].drop_duplicates(),
        on=["stock_code", "market", "prior_market"],
    )
    transitions = transitions.loc[
        transitions["event_date"].gt(transitions["prior_snapshot"])
        & transitions["event_date"].le(transitions["snapshot_date"])
        & transitions["event_date"].ge(transitions["listing_date"])
    ]
    by_switch = observations.reset_index(names="row").merge(
        transitions[[*episode_keys, "prior_market", "event_date"]].drop_duplicates(),
        on=episode_keys,
    )
    by_switch = by_switch.loc[by_switch["event_date"].le(by_switch["snapshot_date"])].assign(
        kind_transfer_match_basis="observed_market_switch"
    )
    fields = ["row", "event_date", "prior_market", "kind_transfer_match_basis"]
    matched = pd.concat([by_switch[fields], by_name[fields]], ignore_index=True)
    matched = matched.drop_duplicates(["row", "event_date", "prior_market"], keep="last")
    latest = matched.groupby("row")["event_date"].transform("max")
    matched = matched.loc[matched["event_date"].eq(latest)].drop_duplicates("row", keep=False)
    return matched.set_index("row").rename(
        columns={"prior_market": "kind_transfer_from_market", "event_date": "kind_transfer_date"}
    )


def attach_listing_history(master, aliases, events):
    material = events.loc[
        events["event_type"].isin(["신규상장", "재상장", "상장폐지"])
        | (events["event_type"].eq("변경상장") & events["reason"].str.contains("상호변경", na=False))
    ]
    possible = _event_candidates(aliases, material)
    observed = possible.loc[
        possible["event_date"].le(possible["snapshot_date"])
        & possible["event_date"].ge(possible["row"].map(master["listing_date"]))
    ]
    last_date = observed.groupby("row")["event_date"].transform("max")
    recent = observed.loc[observed["event_date"].eq(last_date)]
    recent = recent.groupby("row").agg(
        last_kind_event_date=("event_date", "first"),
        last_kind_event_types=("event_type", lambda x: " | ".join(sorted(set(x)))),
        last_kind_event_reasons=("reason", lambda x: " | ".join(sorted(set(x.dropna()) - {""}))),
    )
    result = master.join(recent)
    result["review_kind_exit_by_snapshot"] = result["last_kind_event_types"].str.contains("상장폐지", na=False)

    # Retrospective only. These exit dates never decide membership or assign a DART ID.
    exits = possible.loc[
        possible["event_type"].eq("상장폐지")
        & possible["event_date"].ge(possible["row"].map(master["listing_date"]))
        & ~possible["row"].map(master["known_code_reuse"])
    ]
    exit_ref = exits.groupby("row").agg(
        kind_exit_date_count=("event_date", "nunique"),
        kind_exit_date_reference=("event_date", "first"),
        kind_exit_reason_reference=("reason", "first"),
    )
    result = result.join(exit_ref)
    single_exit = result["kind_exit_date_count"].eq(1)
    result["kind_exit_date_reference"] = result["kind_exit_date_reference"].where(single_exit)
    result["kind_exit_reason_reference"] = result["kind_exit_reason_reference"].where(single_exit)
    result["kind_exit_after_snapshot_reference"] = result["kind_exit_date_reference"].gt(result["snapshot_date"])

    return result.join(_attach_transfers(master, aliases, events))


def summarize(master):
    rows = master.assign(
        quarter=master["snapshot_date"].dt.to_period("Q").astype(str),
        linked=master["dart_corp_code"].notna(),
        event_attached=master["last_kind_event_date"].notna(),
        transfer_attached=master["kind_transfer_date"].notna(),
        exit_ref=master["kind_exit_date_reference"].notna(),
    )
    coverage = rows.groupby(["quarter", "market"]).agg(
        snapshots=("stock_code", "size"), dart_linked=("linked", "sum"),
        kind_event_attached=("event_attached", "sum"), transfer_attached=("transfer_attached", "sum"),
        retrospective_exit_attached=("exit_ref", "sum"),
    ).stack().rename_axis(["quarter", "market", "category"])
    status = rows.groupby(["quarter", "market", "dart_link_status"]).size().rename_axis(
        ["quarter", "market", "category"]
    )
    return pd.concat({"coverage": coverage, "dart_link_status": status}, names=["check"]).rename("rows").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calendar", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    data = root / "data/processed"
    master_dir = data / "stock_master"
    stocks = read_snapshots(args.calendar, root / "private/krx_quarterly_basic")
    aliases = _aliases(stocks)
    mapping = pd.read_parquet(master_dir / "dart_company_mapping.parquet")
    events = pd.read_parquet(master_dir / "stock_listing_events_dart.parquet")
    filings = pd.read_parquet(
        data / "financial_disclosure_dates.parquet",
        columns=["stock_code", "corp_code", "corp_name", "available_date"],
    )
    reuse_codes = pd.read_csv(data / "universe/reused_code_delistings.csv", dtype={"code": "string"})["code"]
    master = attach_corporate_identity(stocks, aliases, mapping, filings, reuse_codes)
    master = attach_listing_history(master, aliases, events)
    master.insert(1, "quarter", master["snapshot_date"].dt.to_period("Q").astype(str))
    master.to_parquet(master_dir / "quarterly_stock_master.parquet", index=False)
    summarize(master).to_csv(root / "outputs/stock_master/tables/quarterly_stock_master_checks.csv", index=False)
    print(master["dart_link_status"].value_counts().to_string())
    print(f"Rows: {len(master):,}, quarters: {master['quarter'].nunique()}")


if __name__ == "__main__":
    main()
