"""Audit issuer, historical industry, and trading-event evidence without rewriting the panel."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.event_values import holding_scenarios
from src.quality.financial_input_audits import PR12_DATA, PR12_OUTPUT, pr12_csv
from src.quality.financial_input_validation import PROCESSED, STAGE

GROUP = ["dt", "market", "taxonomy_version", "industry_raw"]
ROOT = Path(__file__).resolve().parents[2]


def krx_issuer_code(isin):
    """Domestic KRX stock ISIN issuer component, with the ISIN checksum validated."""
    value = isin.astype("string")
    candidate = value.str.fullmatch(r"KR7[A-Z0-9]{8}[0-9]").fillna(False)
    codes = value.loc[candidate].drop_duplicates()
    verified = []
    for code in codes:
        numeric = "".join(str(int(char, 36)) for char in code)
        digits = [int(char) * (1 + index % 2) for index, char in enumerate(reversed(numeric))]
        if sum(num // 10 + num % 10 for num in digits) % 10 == 0:
            verified.append(code)
    return value.str.slice(3, 8).where(value.isin(verified))


def label_availability(panel, releases=None):
    """Gate issuer and peer labels on dated, version-specific source release evidence."""
    keys = ["market", "industry_date", "source_file"]
    source = panel[keys + ["dt", "industry_raw"]]
    if releases is None or releases.empty:
        return pd.Series(False, index=panel.index)
    required = keys + ["published_at", "source_url"]
    evidence = releases[required].copy()
    evidence["industry_date"] = pd.to_datetime(evidence["industry_date"]).astype("datetime64[ns]")
    if (evidence[required].isna().any().any() or evidence.duplicated(keys).any()
            or not evidence["source_url"].str.startswith("https://").all()):
        raise ValueError("Each vintage requires one traceable release record")
    time = evidence["published_at"].astype("string")
    if not time.str.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?(?:Z|[+-]\d\d:\d\d)").all():
        raise ValueError("Use an explicit UTC offset for each release timestamp")
    evidence["published_day"] = pd.to_datetime(time, utc=True, format="ISO8601").dt.tz_convert(
        "Asia/Seoul",
    ).dt.tz_localize(None).dt.normalize()
    if evidence["published_day"].lt(evidence["industry_date"]).any():
        raise ValueError("An observed snapshot cannot be distributed before its observation date")
    joined = source.merge(evidence[keys + ["published_day"]], on=keys, how="left", validate="many_to_one")
    # The research design uses only labels distributed on an earlier local day.
    usable = joined["industry_raw"].notna() & joined["published_day"].lt(joined["dt"])
    return pd.Series(usable.to_numpy(), index=panel.index)


def issuer_industry_return(panel, eligible):
    """Exclude all securities of the target issuer from the verified-issuer peer set."""
    picked = panel.loc[eligible & panel[GROUP].notna().all(axis=1), GROUP + ["isin", "r"]].copy()
    picked["issuer"] = krx_issuer_code(picked["isin"])
    known = picked.loc[picked["issuer"].notna()].copy()
    pool = known.groupby(GROUP, observed=True)["r"]
    own = known.groupby([*GROUP, "issuer"], observed=True)["r"]
    count = pool.transform("size") - own.transform("size")
    out = (pool.transform("sum") - own.transform("sum")).div(count.where(count.gt(0)))
    # Co-listed classes of other issuers are still securities-weighted.
    return pd.DataFrame({
        "issuer_industry_return": out.reindex(panel.index),
        "issuer_industry_n_peer_securities": count.reindex(panel.index).astype("Int32"),
        "additional_own_securities_excluded": own.transform("size").sub(1).reindex(panel.index).astype("Int32"),
    })


def audit_panel(path, releases):
    columns = ["dt", "code", "market", "isin", "r", "signal_eligible", "taxonomy_version", "industry_raw",
               "industry_date", "source_file", "industry_return"]
    rows = []
    for year in range(2014, 2024):
        # Predicate-pushdown keeps complete dates together regardless of row groups.
        p = pd.read_parquet(path, columns=columns, filters=[
            ("dt", ">=", pd.Timestamp(year, 1, 1)), ("dt", "<", pd.Timestamp(year + 1, 1, 1)),
            ("signal_eligible", "=", True),
        ])
        if p.duplicated(["code", "dt"]).any():
            raise ValueError("Expected unique panel code/date keys")
        known = krx_issuer_code(p["isin"]).notna()
        scoped = issuer_industry_return(p, p["signal_eligible"])
        strict = label_availability(p, releases)
        eligible = p["industry_raw"].notna()
        full = p["industry_return"].notna()
        reduced = scoped["issuer_industry_return"].notna()
        same = np.isclose(p["industry_return"], scoped["issuer_industry_return"], rtol=0, atol=1e-12, equal_nan=True)
        for check, total, count in (
            ("issuer_code_verified", len(p), known.sum()),
            ("issuer_return_available", len(p), reduced.sum()),
            ("extra_own_security_excluded", (eligible & known).sum(), scoped["additional_own_securities_excluded"].gt(0).sum()),
            ("benchmark_changed_on_matched_targets", (full & reduced).sum(), (full & reduced & ~same).sum()),
            ("industry_release_verified", eligible.sum(), strict.sum()),
            ("strict_industry_return_available", strict.sum(),
             issuer_industry_return(p, strict)["issuer_industry_return"].notna().sum() if strict.any() else 0),
        ):
            rows.append({"year": year, "check": check, "population": int(total), "observed": int(count)})
    return rows


def official_halt_boundaries(evidence, history):
    """Return independently verified onset and release times for matching episode keys."""
    dates = evidence.loc[evidence["domain"].eq("halt")].copy()
    if dates.duplicated(["code", "episode_id", "evidence_kind"]).any():
        raise ValueError("Multiple official entries for the same halt boundary")
    match = dates.merge(history, left_on=["episode_id", "code"], right_on=["episode_id", "stock_code"],
                        how="left", validate="many_to_one")
    unlinked = ~match["receipt"].eq(match["start_rcept_no"]).fillna(False) & ~match["receipt"].eq(
        match["end_rcept_no"],
    ).fillna(False)
    if unlinked.any():
        raise ValueError("KIND receipt does not link to the expected stock and halt episode")
    exact = match["effective_time_kst"].notna()
    result = match.loc[exact, ["code", "episode_id", "evidence_kind", "source_url"]].copy()
    instant = match.loc[exact, "effective_date_kst"] + " " + match.loc[exact, "effective_time_kst"]
    result["effective_at_kst"] = pd.to_datetime(instant, format="%Y-%m-%d %H:%M:%S").dt.tz_localize("Asia/Seoul")
    return result


def audit_events(root, evidence):
    history = pd.read_parquet(root / PROCESSED / "halt/trading_suspension_history_v3.parquet", columns=[
        "episode_id", "stock_code", "start_rcept_no", "end_rcept_no",
    ])
    boundaries = official_halt_boundaries(evidence, history)
    print(f"{len(boundaries)} exact KIND boundaries in {boundaries['episode_id'].nunique()} episodes")
    terms = pr12_csv(root, f"{PR12_DATA}/corporate_evidence.csv", dtype={"code": "str"})
    old = pr12_csv(root, f"{PR12_OUTPUT}/event_verification.csv", dtype={"code": "str"})
    old["dt"] = pd.to_datetime(old["event_date"], format="ISO8601").dt.normalize()
    source_confirmed = terms[terms["scope"].eq("holding_resolution") & terms["official"].eq(True)
                             & terms["terms_complete"].eq(True) & terms["component_terms_verified"].eq(True)
                             & ~terms["superseded"].eq(True)]
    rows = []
    for item in source_confirmed.itertuples():
        event = old.loc[old["scope"].eq("resume") & old["code"].eq(item.code)
                        & old["dt"].eq(pd.Timestamp(item.resume_date))]
        if len(event) != 1:
            raise ValueError(f"Holding event is unlinked: {item.evidence_id}")
        r = event.iloc[0]
        action = pd.DataFrame([{
            "event_id": item.evidence_id, "effective_date": item.record_date,
            "holder_share_ratio": item.holder_share_ratio, "cash_per_original": item.cash_per_original,
            "cost_per_original": item.cost_per_original, "source_url": item.source_url,
            "terms_verified": True, "rounding_rule": item.rounding_rule,
        }])
        for shares in (1, 100, 1000):
            result = holding_scenarios(item.last_traded_close, item.resume_close, item.reference_price, action,
                                       initial_shares=shares)
            rows.append({
                "code": item.code, "resume_date": item.resume_date, "assumed_original_shares": shares,
                "holder_group": item.holder_group, "price_return": r["reference_price_return"],
                "scenario_holding_return": result["confirmed_action_return"], "actual_account_cash": None,
                "source_url": item.source_url,
            })
    return rows


def run(root, panel, tables, releases):
    output = [tables / n for n in ("followup_coverage.csv", "holding_scenarios.csv")]
    if any(path.exists() for path in output):
        raise FileExistsError("Choose an unused follow-up output path")
    evidence = pd.read_csv(root / "outputs" / STAGE / "tables" / "official_followup_evidence.csv",
                           dtype={"code": "string", "receipt": "string"})
    rows = audit_panel(panel, releases)
    scenarios = audit_events(root, evidence)
    tables.mkdir(parents=True, exist_ok=True)
    for path, data in zip(output, (rows, scenarios)):
        pd.DataFrame(data).to_csv(path, mode="x", index=False, encoding="utf-8-sig")
    with panel.open("rb") as stream:
        print("Input Parquet SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--industry-releases", type=Path)
    args = parser.parse_args()
    releases = pd.read_csv(args.industry_releases) if args.industry_releases else None
    run(ROOT, ROOT / PROCESSED / STAGE / "research_input.parquet", args.tables, releases)
