"""Conservative security, issuer, and filing-time links for the development panel."""

import numpy as np
import pandas as pd

from src.preprocessing.filing_availability import next_session
from src.preprocessing.stock_master_listing import _name_key
from src.preprocessing.stock_master_quarterly import _aliases
from src.quality.financial_followup_evidence import GROUP, krx_issuer_code
from src.quality.financial_input_linkage import dates, require_keys


SECURITY = ["market", "code", "isin", "listing_date"]
IDENTITY = [*SECURITY, "security_name", "short_name", "share_class"]


def select_status(conditions, statuses, *, default):
    masks = [condition.to_numpy(dtype=bool, na_value=False) for condition in conditions]
    return pd.array(np.select(masks, statuses, default=default), dtype="string")


def filing_timing(disclosures, periods, contexts, calendar, cutoff):
    """Keep one row per receipt, including date-only and unconfirmed fiscal periods."""
    p = disclosures.loc[disclosures["rcept_dt"].lt(cutoff)].copy()
    require_keys(p, ["rcept_no"], "DART receipt")
    p["receipt_date"] = dates(p.pop("rcept_dt")).dt.normalize()
    p["receipt_identifier_date"] = pd.to_datetime(
        p["rcept_no"].str[:8], format="%Y%m%d", errors="coerce",
    )
    valid = (
        p["rcept_no"].str.fullmatch(r"[0-9]{14}")
        & p["receipt_identifier_date"].notna()
        & p["receipt_date"].notna()
    )
    p["receipt_date_disagrees"] = valid & p["receipt_identifier_date"].ne(p["receipt_date"])
    conservative_day = p[["receipt_date", "receipt_identifier_date"]].max(axis=1).where(valid)
    p["available_on"] = next_session(conservative_day, calendar)
    p["availability_basis"] = select_status(
        [~valid, p["available_on"].notna() & p["receipt_date_disagrees"], p["available_on"].notna()],
        ["invalid_receipt_date", "next_session_after_later_date", "next_session_time_unknown"],
        default="outside_calendar",
    )
    p["receipt_version"] = select_status(
        [~p["is_amendment"], p["amend_tag"].str.contains("첨부", na=False)],
        ["original", "attachment"], default="amendment",
    )
    originals = p.set_index("rcept_no")[["corp_code", "receipt_date", "receipt_version"]]
    known_original = (
        p["first_rcept_no"].map(originals["corp_code"]).eq(p["corp_code"])
        & p["first_rcept_no"].map(originals["receipt_version"]).eq("original")
        & p["first_rcept_no"].map(originals["receipt_date"]).le(p["receipt_date"])
    )
    p["original_receipt"] = p.pop("first_rcept_no").where(known_original)
    p["receipt_time_kst"] = pd.NaT
    p["receipt_session"] = "unknown"
    p["reported_period_month"] = pd.to_datetime(
        {"year": p.pop("period_year"), "month": p.pop("period_month"), "day": 1}, errors="coerce",
    )
    p = p.rename(columns={
        "fye_month": "source_fye_month_reference", "fye_assumed": "source_fye_assumed",
        "reprt_code": "source_reprt_code", "bsns_year": "source_bsns_year", "report_type": "source_report_type",
    })
    # The archived quarter label can use an issuer's later annual reports.
    # Derive a candidate only from an annual receipt already available at the time.
    annual = p.loc[p["source_report_type"].eq("annual") & p["receipt_version"].eq("original") & p["available_on"].notna()
                   & p["reported_period_month"].notna(), ["corp_code", "available_on", "reported_period_month"]].copy()
    annual["prior_annual_fye_month"] = annual.pop("reported_period_month").dt.month
    annual = annual.dropna(subset=["corp_code"]).drop_duplicates()
    annual = annual.drop_duplicates(["corp_code", "available_on"], keep=False)
    q = p.loc[p["corp_code"].notna() & p["receipt_date"].notna(), ["corp_code", "receipt_date"]].reset_index(names="_row")
    recent = pd.merge_asof(q.sort_values("receipt_date"), annual.sort_values("available_on"),
                           by="corp_code", left_on="receipt_date", right_on="available_on")
    p["prior_annual_fye_month"] = recent.set_index("_row")["prior_annual_fye_month"].astype("Int8")
    gap = (p["reported_period_month"].dt.month - p["prior_annual_fye_month"]) % 12
    p["report_type"] = p["source_report_type"].where(p["source_report_type"].isin(["annual", "half"]))
    p["report_type"] = p["report_type"].fillna(pd.Series(select_status(
        [gap.eq(3), gap.eq(9)], ["q1", "q3"], default="quarter_unknown",
    ), index=p.index))

    # Balance-sheet dates and duration contexts are independent receipt evidence.
    a = periods.dropna(subset=["matched_receipt", "actual_period_end"])[
        ["matched_receipt", "code", "actual_period_end", "evidence_basis"]
    ].rename(columns={"matched_receipt": "rcept_no", "code": "stock_code", "actual_period_end": "period_end",
                      "evidence_basis": "source"})
    a = a.merge(p[["rcept_no", "stock_code"]], on=["rcept_no", "stock_code"], validate="many_to_one")
    b = contexts[["rcept_no", "corp_code", "period_start", "period_end", "basis"]].drop_duplicates()
    b = b.merge(p[["rcept_no", "corp_code", "report_type"]], on=["rcept_no", "corp_code"], validate="many_to_one")
    b["source"] = b["basis"].map({
        "xbrl_instant": "receipt_xbrl", "xbrl_duration": "receipt_xbrl",
        "html_quarter": "receipt_dart_html", "html_cumulative": "receipt_dart_html",
    }).fillna("receipt_context")
    a["explicit_receipt_period"] = True
    b["explicit_receipt_period"] = False
    end_evidence = pd.concat([a[["rcept_no", "period_end", "source", "explicit_receipt_period"]],
                              b[["rcept_no", "period_end", "source", "explicit_receipt_period"]]], ignore_index=True)
    end_evidence["period_end"] = dates(end_evidence["period_end"])
    end_evidence = end_evidence.merge(p[["rcept_no", "receipt_date", "reported_period_month"]], on="rcept_no")
    end_evidence = end_evidence.loc[
        end_evidence["period_end"].lt(end_evidence["receipt_date"])
        & (end_evidence["explicit_receipt_period"] | end_evidence["period_end"].dt.to_period("M").eq(
            end_evidence["reported_period_month"].dt.to_period("M")
        ))
    ]
    ends = end_evidence.groupby("rcept_no").agg(
        actual_period_end=("period_end", "first"), end_count=("period_end", "nunique"),
        period_evidence=("source", lambda value: "|".join(sorted(set(value)))),
    )
    p = p.join(ends, on="rcept_no")
    p["actual_period_end"] = p["actual_period_end"].where(p["end_count"].eq(1))
    p["reported_month_differs_from_verified_end"] = p["actual_period_end"].notna() & (
        p["actual_period_end"].dt.to_period("M").ne(p["reported_period_month"].dt.to_period("M"))
    )
    b["period_end"] = dates(b["period_end"])
    b["period_start"] = dates(b["period_start"])
    b = b.loc[b["period_end"].eq(b["rcept_no"].map(p.set_index("rcept_no")["actual_period_end"]))
              & b["period_start"].lt(b["period_end"])].copy()
    b["target_basis"] = b["report_type"].map({"annual": "annual", "half": "ytd", "q1": "quarter", "q3": "quarter"})
    typed = b["basis"].eq(b["target_basis"])
    typed |= b["basis"].eq("html_quarter") & b["target_basis"].eq("quarter")
    typed |= b["basis"].eq("html_cumulative") & b["target_basis"].isin(["annual", "ytd"])
    untyped = b["basis"].eq("xbrl_duration") & b["report_type"].isin(["annual", "half", "q1"])
    preferred = b.loc[typed]
    # When a typed duration is absent, use a unique duration for annual, half, or first-quarter reports.
    candidate = b.loc[untyped & ~b["rcept_no"].isin(preferred["rcept_no"])]
    duration = pd.concat([preferred, candidate]).groupby("rcept_no").agg(
        actual_period_start=("period_start", "first"), start_count=("period_start", "nunique"),
        duration_basis=("target_basis", "first"),
    )
    p = p.join(duration, on="rcept_no")
    p["actual_period_start"] = p["actual_period_start"].where(p["start_count"].eq(1))
    p["period_status"] = select_status(
        [p["end_count"].gt(1) | p["start_count"].gt(1),
         p["actual_period_start"].notna(), p["actual_period_end"].notna()],
        ["conflicting_contexts", "start_and_end_verified", "end_verified_start_unconfirmed"],
        default="actual_period_unconfirmed",
    )
    return p.drop(columns=["end_count", "start_count"]).sort_values(["corp_code", "receipt_date", "rcept_no"])


def filing_asof(panel, filings):
    """Attach the latest day of known receipts for the daily panel's verified issuer."""
    right = filings.dropna(subset=["corp_code", "available_on"])[
        ["corp_code", "available_on", "rcept_no", "actual_period_end"]
    ].copy()
    keys = ["corp_code", "available_on"]
    right["receipts_on_day"] = right.groupby(keys)["rcept_no"].transform("size").astype("Int32")
    ambiguous = right["receipts_on_day"].gt(1)
    right["rcept_no"] = right["rcept_no"].mask(ambiguous)
    right["actual_period_end"] = right["actual_period_end"].mask(ambiguous)
    right = right.drop_duplicates(keys).rename(columns={"corp_code": "dart_corp_code"})
    left = panel.loc[panel["dart_corp_code"].notna(), ["dt", "dart_corp_code"]].reset_index(names="_row")
    left["dt"] = dates(left["dt"])
    right["available_on"] = dates(right["available_on"])
    found = pd.merge_asof(left.sort_values("dt"), right.sort_values("available_on"),
                          left_on="dt", right_on="available_on", by="dart_corp_code")
    fields = ["available_on", "rcept_no", "actual_period_end", "receipts_on_day"]
    return panel.join(found.set_index("_row")[fields].add_prefix("latest_filing_"))


def issuer_anchors(disclosures):
    """Code and exact historical name, backed by a dated DART receipt."""
    p = disclosures.dropna(subset=["stock_code", "corp_code", "available_date"]).copy()
    name = p[["stock_code", "corp_code", "available_date", "corp_name"]]
    submitter = p.loc[p["report_type"].eq("annual"), ["stock_code", "corp_code", "available_date", "flr_nm"]]
    name = pd.concat([name, submitter.rename(columns={"flr_nm": "corp_name"})], ignore_index=True)
    name["name_key"] = _name_key(name.pop("corp_name"))
    return name.dropna().drop_duplicates().rename(columns={"available_date": "evidence_available_on"})


def link_issuers(securities, anchors, previous=None):
    """Resolve dated names inside the KRX listing, with separate preferred-share evidence."""
    groups = securities[IDENTITY].drop_duplicates(ignore_index=True)
    aliases = _aliases(groups.assign(snapshot_date=pd.NaT).rename(columns={"code": "stock_code"}))
    evidence = aliases.merge(anchors, on=["stock_code", "name_key"])
    listing = evidence["row"].map(groups["listing_date"])
    # Keep evidence inside the observed listing so a reused ticker cannot inherit an old issuer.
    evidence = evidence.loc[evidence["evidence_available_on"].ge(listing)]
    first = evidence.groupby(["row", "corp_code"], as_index=False)["evidence_available_on"].min()
    first = first.sort_values(["evidence_available_on", "corp_code"])
    first["active_candidates"] = first.groupby("row").cumcount() + 1
    first = first.drop_duplicates(["row", "evidence_available_on"], keep="last")
    keys = securities.merge(groups.reset_index(names="row"), on=IDENTITY, validate="many_to_one")
    p = pd.merge_asof(keys.sort_values("dt"), first, left_on="dt", right_on="evidence_available_on", by="row")
    p = p.drop(columns="row").reset_index(drop=True)
    preferred = p["share_class"].str.contains("우선주", na=False)
    direct = ~preferred & p["active_candidates"].eq(1)
    p["dart_corp_code"] = p.pop("corp_code").where(direct)
    p["issuer_evidence_available_on"] = p.pop("evidence_available_on").where(direct)
    p["issuer_link_status"] = select_status(
        [direct, p["active_candidates"].gt(1), preferred,
         p["security_name"].str.contains("스팩|기업인수목적", na=False)],
        ["dated_dart_name_and_code", "conflicting_dated_issuers", "preferred_no_dated_link", "spac_no_dated_link"],
        default="no_dated_issuer_link",
    )
    if "calendar_pos" in p:
        p = carry_issuer_identity(p, previous)
    lookup = pd.Series(krx_issuer_code(p["isin"].drop_duplicates()).array, index=p["isin"].drop_duplicates())
    p["krx_issuer_component"] = p["isin"].map(lookup)
    p["_family"] = p["code"].str[:5].where(p["krx_issuer_component"].notna())
    family_keys = ["market", "dt", "krx_issuer_component", "_family"]
    preferred = p["issuer_link_status"].eq("preferred_no_dated_link")
    ref = p.loc[p["share_class"].eq("보통주") & p["dart_corp_code"].notna(), [
        *family_keys, "dart_corp_code", "issuer_evidence_available_on", "security_name", "short_name",
    ]].dropna(subset=family_keys)
    ref["_full"] = _name_key(ref.pop("security_name")).str.removesuffix("보통주")
    ref["_short"] = _name_key(ref.pop("short_name"))
    keys = [*family_keys, "_issuer_name"]
    ref = ref.melt(id_vars=family_keys + ["dart_corp_code", "issuer_evidence_available_on"],
                   value_vars=["_full", "_short"], value_name="_issuer_name").drop(columns="variable")
    ref = ref.dropna(subset=keys).drop_duplicates().drop_duplicates(keys, keep=False)
    pref = p.loc[preferred & p["_family"].notna(), [*family_keys, "security_name"]].reset_index(names="_row")
    pref["_issuer_name"] = _name_key(pref.pop("security_name")).str.replace(
        r"\d*우선주(?:\((?:구형|신형|전환)\))?$", "", regex=True,
    )
    found = pref.merge(ref, on=[*family_keys, "_issuer_name"], validate="many_to_one").set_index("_row")
    p.loc[found.index, "issuer_link_status"] = "dated_common_same_krx_family"
    for col in ["dart_corp_code", "issuer_evidence_available_on"]:
        p.loc[found.index, col] = found[col]
    p["issuer_evidence_available_on"] = dates(p["issuer_evidence_available_on"])
    p["issuer_link_status"] = p["issuer_link_status"].astype("string")
    return p.drop(columns=["_family", "active_candidates"])


def carry_issuer_identity(panel, previous):
    """Keep a dated issuer anchor through a continuous, unchanged KRX security."""
    keys = ["isin", "code"]
    fields = [*keys, "listing_date", "market", "calendar_pos", "dt",
              "dart_corp_code", "issuer_evidence_available_on", "issuer_link_status"]
    current = panel[fields].assign(_row=panel.index)
    if previous is not None:
        current = pd.concat([previous[fields].assign(_row=-1), current], ignore_index=True)
    ordered = current.sort_values([*keys, "calendar_pos"]).reset_index(drop=True)
    same_listing = ordered["listing_date"].eq(ordered["listing_date"].shift()) & (
        ordered["market"].eq(ordered["market"].shift())
    )
    observed_transfer = ordered["market"].ne(ordered["market"].shift()) & ordered["listing_date"].eq(ordered["dt"])
    continuous = (
        ordered["isin"].eq(ordered["isin"].shift())
        & ordered["code"].eq(ordered["code"].shift())
        & ordered["calendar_pos"].diff().eq(1)
        & (same_listing | observed_transfer)
        & ~ordered["issuer_link_status"].eq("conflicting_dated_issuers")
    )
    run = (~continuous.fillna(False)).to_numpy(dtype=bool).cumsum()
    values = ["dart_corp_code", "issuer_evidence_available_on"]
    carry = ordered.groupby(run, sort=False)[values].ffill()
    add = (
        ordered["_row"].ge(0) & ordered["dart_corp_code"].isna() & carry["dart_corp_code"].notna()
        & ~ordered["issuer_link_status"].eq("preferred_no_dated_link")
    )
    rows = ordered.loc[add, "_row"]
    panel.loc[rows.to_numpy(), values] = carry.loc[add, values].set_axis(rows)
    panel.loc[rows.to_numpy(), "issuer_link_status"] = "dated_continuous_krx_security"
    return panel


def same_industry_exclude_issuer(panel, issuer, eligible):
    """Keep security weights and remove every eligible class of the target issuer."""
    p = panel.loc[eligible & issuer.notna() & panel[GROUP].notna().all(axis=1), GROUP + ["r"]].copy()
    p["issuer"] = issuer.reindex(p.index)
    pool = p.groupby(GROUP, observed=True)["r"]
    own = p.groupby([*GROUP, "issuer"], observed=True)["r"]
    own_count = own.transform("size")
    n = pool.transform("size") - own_count
    benchmark = (pool.transform("sum") - own.transform("sum")).div(n.where(n.gt(0)))
    return (
        benchmark.reindex(panel.index), n.reindex(panel.index).astype("Int32"),
        own_count.sub(1).reindex(panel.index).astype("Int32"),
    )
