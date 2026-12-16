"""Audit snapshot-level finance, SPAC and REIT evidence without assigning historical labels."""

from src.private_evidence import read_evidence

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.financial_preprocessing import SPAC_PATTERN
from src.preprocessing.build_research_inputs import validate_keys

DART_COMPANY_REFERENCE = "https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019002"
KSIC_REFERENCE = "https://sgis.mods.go.kr/upload/sbr/2025_sbr_guide.pdf#page=49"
MOLIT_REIT_REFERENCE = "https://reits.molit.go.kr/pub/main/mainPage"
MOLIT_REIT_SNAPSHOT = "2026-12-03"
# The 19:55 KST listing snapshot. Names are transcribed in the displayed order.
# Individually checked, keyed by the stock code and issuer name seen in KIND.
KIND_DOCUMENT_ROOT = "https://kind.krx.co.kr/external/"
FINANCE_NAME_CUE = r"(?:은행|증권|보험|금융지주|캐피탈|생명)$"
FINANCE_PREFIXES = ("64", "65", "66")
# The first two digits are checked against KSIC divisions, not treated as a legal classification.
KSIC_DIVISIONS = frozenset("""
01 02 03 05 06 07 08 10 11 12 13 14 15 16 17 18 19 20 21 22 23
24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 41 42 45 46 47
49 50 51 52 55 56 58 59 60 61 62 63 64 65 66 68 70 71 72 73
74 75 76 84 85 86 87 90 91 94 95 96 97 98 99
""".split())


def _details(eligibility, registry, company):
    for frame in (eligibility, registry, company):
        validate_keys(frame, ["ticker"])
    result = eligibility.merge(registry, how="left", on="ticker", validate="one_to_one").merge(
        company, how="left", on="ticker", validate="one_to_one"
    )
    registry_unique = result["dart_registry_n_candidates"].eq(1) & result["dart_registry_corp_code"].notna()
    same_identity = (
        registry_unique
        & result["dart_company_corp_code"].notna()
        & result["dart_company_corp_code"].eq(result["dart_registry_corp_code"])
    )
    industry_code = result["dart_industry_code"].astype("string").str.strip()
    division = industry_code.str[:2]
    has_usable_code = (
        same_identity
        & industry_code.str.fullmatch(r"[0-9]{2,5}", na=False)
        & division.isin(KSIC_DIVISIONS)
    )
    industry_financial = has_usable_code & division.isin(FINANCE_PREFIXES)
    result["finance_ksic_division"] = division.where(has_usable_code)
    result["finance_status"] = np.select(
        [industry_financial, has_usable_code], ["dart_code_maps_to_ksic_k", "dart_code_maps_outside_ksic_k"],
        default="unknown",
    )
    result["finance_64992_holding_code"] = industry_financial & industry_code.eq("64992").fillna(False)
    result["finance_name_cue_unclassified"] = (
        ~has_usable_code & ~result["spac_candidate"]
        & result["name"].str.contains(FINANCE_NAME_CUE, na=False)
    )
    result["finance_unverifiable_reason"] = np.select(
        [
            result["dart_company_corp_code"].isna().to_numpy(dtype=bool),
            (~same_identity).to_numpy(dtype=bool),
            (~has_usable_code).to_numpy(dtype=bool),
        ],
        ["no_dart_company_record", "dart_issuer_identity_unverified", "dart_industry_code_missing_or_unrecognized"],
        default="",
    )

    name_spac = registry_unique & result["dart_registry_name"].str.contains(SPAC_PATTERN, na=False)
    result["dart_spac_name_cue"] = name_spac
    result["spac_names_comparable"] = registry_unique & result["dart_registry_name"].notna() & result["name"].notna()
    result["spac_name_agreement"] = result["spac_candidate"].eq(name_spac).where(result["spac_names_comparable"])
    kind = pd.DataFrame.from_dict(
        read_evidence("kind_spac_documents"), orient="index", columns=["kind_spac_name", "kind_document_date", "kind_document_path"]
    )
    kind.index.name = "ticker"
    result = result.join(kind, on="ticker", validate="one_to_one")
    kind_confirmed = (
        result["kind_document_path"].notna()
        & result["name"].eq(result["kind_spac_name"])
    )
    result["spac_evidence_url"] = (KIND_DOCUMENT_ROOT + result["kind_document_path"]).where(kind_confirmed)
    result["spac_evidence_date"] = result["kind_document_date"].where(kind_confirmed)
    result["spac_status"] = np.select(
        [kind_confirmed, name_spac & result["spac_candidate"], name_spac | result["spac_candidate"]],
        ["kind_document_confirmed", "both_names_candidate", "one_name_candidate"],
        default="no_name_evidence",
    )
    result["spac_unverifiable_reason"] = np.select(
        [kind_confirmed, result["kind_document_path"].notna(), result["spac_candidate"] | name_spac],
        ["", "kind_issuer_name_differs", "kind_document_not_checked"],
        default="no_candidate_match_and_no_historical_registry",
    )

    unique_name = ~result["name"].duplicated(keep=False)
    ministry_confirmed = (
        unique_name & registry_unique & result["name"].isin(read_evidence("molit_reit_names"))
        & result["name"].eq(result["dart_registry_name"])
    )
    legal_reit_name = same_identity & result["dart_company_name"].str.contains("부동산투자회사", na=False)
    result["dart_reit_legal_name_cue"] = legal_reit_name
    result["reit_status"] = np.select(
        [ministry_confirmed, legal_reit_name, result["reit_candidate"]],
        ["molit_snapshot_confirmed", "dart_legal_name_candidate", "provider_name_candidate"],
        default="no_snapshot_or_name_evidence",
    )
    result["reit_evidence_url"] = MOLIT_REIT_REFERENCE
    result["reit_evidence_url"] = result["reit_evidence_url"].where(ministry_confirmed)
    result["reit_evidence_date"] = MOLIT_REIT_SNAPSHOT
    result["reit_evidence_date"] = result["reit_evidence_date"].where(ministry_confirmed)
    result["reit_unverifiable_reason"] = np.select(
        [
            ministry_confirmed,
            result["name"].isin(read_evidence("molit_reit_names")),
            result["reit_candidate"] | legal_reit_name,
        ],
        ["", "official_name_identity_unverified", "official_snapshot_name_unmatched"],
        default="no_candidate_match_and_no_historical_registry",
    )
    result["usage_limit"] = "snapshot_audit_only_historical_status_unverified"
    return result.drop(columns=["kind_spac_name", "kind_document_date", "kind_document_path"])


def _summary(details):
    rows = []

    def add(check, total, verifiable, definition, reason, *, matches=None, positive=None, sources=None):
        rows.append({
            "row_type": "summary", "check": check, "n_universe": len(details),
            "n_total": int(total), "n_verifiable": int(verifiable), "n_unverifiable": int(total - verifiable),
            "match_denominator": int(verifiable) if matches is not None else None,
            "n_match": int(matches) if matches is not None else None,
            "match_rate": matches / verifiable if matches is not None and verifiable else None,
            "n_positive": int(positive) if positive is not None else None,
            "definition": definition,
            "unverifiable_reason": reason if total != verifiable else "",
            "reference_url": sources,
        })

    finance_evaluable = details["finance_status"].ne("unknown")
    finance_positive = details["finance_status"].eq("dart_code_maps_to_ksic_k")
    add("finance_dart_code", len(details), finance_evaluable.sum(),
        "industry_code_coverage_and_count_in_ksic_k_including_64992_holding_companies",
        "see_finance_unverifiable_reason_per_ticker",
        positive=finance_positive.sum(), sources=f"{DART_COMPANY_REFERENCE} | {KSIC_REFERENCE}")
    add("spac_names", len(details), details["spac_names_comparable"].sum(),
        "stage03_spac_name_flag_vs_dart_registry_name_pattern_agreement",
        "one_or_both_names_or_dart_identity_missing", matches=details["spac_name_agreement"].sum(),
        positive=(details["spac_candidate"] & details["dart_spac_name_cue"]).sum())
    spac_candidates = details["spac_candidate"] | details["dart_spac_name_cue"]
    kind = details["spac_status"].eq("kind_document_confirmed")
    add("spac_kind_documents", (spac_candidates | kind).sum(), kind.sum(),
        "targeted_kind_documents_identity_and_spac_status_on_document_date",
        "kind_document_not_checked_or_identity_unverified", matches=kind.sum(), positive=kind.sum(),
        sources=KIND_DOCUMENT_ROOT)
    reit = details["reit_status"].eq("molit_snapshot_confirmed")
    add("reit_stage03_vs_molit", details["reit_candidate"].sum(), (details["reit_candidate"] & reit).sum(),
        "stage03_reit_candidates_confirmed_by_exact_name_and_dart_identity_in_molit_snapshot",
        "molit_snapshot_or_identity_unverified", matches=(details["reit_candidate"] & reit).sum(),
        positive=(details["reit_candidate"] & reit).sum(), sources=MOLIT_REIT_REFERENCE)
    add("reit_molit_universe_coverage", len(read_evidence("molit_reit_names")), reit.sum(),
        "molit_snapshot_listed_names_with_unique_provider_name_and_dart_issuer_identity",
        "issuer_identity_not_matched_to_supplied_universe", matches=reit.sum(), positive=reit.sum(),
        sources=MOLIT_REIT_REFERENCE)
    summary = pd.DataFrame(rows)
    count_columns = [column for column in summary if column.startswith("n_") or column == "match_denominator"]
    summary[count_columns] = summary[count_columns].astype("Int64")
    return summary


def company_classification_validation(eligibility_path, dart_dir):
    """Return an audit table with summary counts and one evidence row per ticker."""
    dart_dir = Path(dart_dir)
    eligibility = pd.read_parquet(eligibility_path, columns=["ticker", "name", "spac_candidate", "reit_candidate"])
    registry = pd.read_parquet(
        dart_dir / "corp_map.parquet", columns=["stock_code", "corp_code", "corp_name", "n_candidates"]
    ).rename(columns={
        "stock_code": "ticker", "corp_code": "dart_registry_corp_code", "corp_name": "dart_registry_name",
        "n_candidates": "dart_registry_n_candidates",
    })
    company = pd.read_parquet(
        dart_dir / "company.parquet", columns=["stock_code", "corp_code", "corp_name", "induty_code"]
    ).rename(columns={
        "stock_code": "ticker", "corp_code": "dart_company_corp_code", "corp_name": "dart_company_name",
        "induty_code": "dart_industry_code",
    })
    details = _details(eligibility, registry, company)
    details = details.sort_values("ticker", kind="stable").reset_index(drop=True)
    return pd.concat([_summary(details), details.assign(row_type="detail")], ignore_index=True)
