"""Conservative, version-specific translation of KRX snapshot industries.

The 21 legacy sectors are a research grouping, not a KRX/KRICS taxonomy. Names
which survived a revision are not automatically equivalent across revisions.
No issuer's later classification is carried backwards or used to impute gaps.
"""
from __future__ import annotations

import pandas as pd

from src.quality.build_industry_panel import COMMON_MAP_V1, SVC, V1

KRX_REVISION_SOURCE = "https://data.krx.co.kr/contents/MDC/STAT/standard/MDCSTAT006.jsp"
DECEMBER_NOTICE_SOURCE = "https://m.eugenefn.com/no20r.do?msgId=477293&pageNo=1&topFlag=0"

# Direct comparisons of the last/first snapshots at the July boundary show that
# each of these post-revision KOSDAQ industries received firms from more than
# one legacy common sector. A single sector label would assert false equivalence.
# This list is deliberately fixed: running on a truncated panel cannot make an
# ambiguous industry appear unambiguous merely by removing the conflicting firms.
KOSDAQ_MIXED = frozenset({
    "금속", "금융", "기계·장비", "기타제조", "비금속", "운송장비·부품",
    "유통", "의료·정밀기기", "일반서비스", "전기·전자", "출판·매체복제", "화학",
})
KOSPI_MIXED = frozenset({"금속", "섬유·의류", "음식료·담배"})
KNOWN_VERSIONS = {"KOSPI_v1", "KOSPI_v2", "KOSDAQ_v1", "KOSDAQ_v2", "KOSDAQ_v3"}
POST_NEW_SERVICE = frozenset({"IT 서비스", "부동산", "오락·문화"})


def _mapping(market: str, version: str, industry: str) -> dict:
    key = dict(market=market, taxonomy_version=version, industry_raw=industry)
    base = COMMON_MAP_V1.get((market, industry))
    candidate = base[0] if base else pd.NA
    if version not in KNOWN_VERSIONS or not version.startswith(market + "_"):
        return {**key, "common_sector": pd.NA, "common_sector_candidate": candidate,
                "common_sector_status": "unresolved_unknown_taxonomy", "mapping_relation": "unresolved",
                "rationale": "미등록 시장·분류체계 버전: 이름만으로 대응하지 않음", "source_url": KRX_REVISION_SOURCE}
    if version == V1[market]:
        return {**key, "common_sector": candidate, "common_sector_candidate": candidate,
                "common_sector_status": "legacy_v1" if base else "unresolved_unknown_industry",
                "mapping_relation": "legacy_many_to_one" if base else "unresolved",
                "rationale": base[1] if base else "기존 v1 대응표에 없는 원본 업종",
                "source_url": "src/quality/build_industry_panel.py#COMMON_MAP_V1"}

    mixed = KOSDAQ_MIXED if market == "KOSDAQ" else KOSPI_MIXED
    if industry in mixed:
        return {**key, "common_sector": pd.NA, "common_sector_candidate": candidate,
                "common_sector_status": "unresolved_mixed_legacy_scopes", "mapping_relation": "one_to_many_unresolved",
                "rationale": "개편 경계 원본에서 서로 다른 기존 공통 업종의 유입 확인; 동일 업종명 기계 대응 보류",
                "source_url": KRX_REVISION_SOURCE}

    # IT services, real estate and entertainment all fit the EXISTING broad
    # service grouping. They are not asserted to be comparable peer companies.
    if industry in POST_NEW_SERVICE:
        candidate = SVC[0]
        rationale = "기존 포괄 서비스(IT·미디어·기타)의 경제적 범위 안에 있는 신설·세분 업종 통합"
        relation = "service_split_recombined"
    elif market == "KOSDAQ" and industry == "통신" and version == "KOSDAQ_v3":
        # Exact old-vs-new scope cannot be certified from a name or from the
        # intermediate v2 general-services bucket. Keep a candidate only.
        return {**key, "common_sector": pd.NA, "common_sector_candidate": "통신서비스",
                "common_sector_status": "unresolved_new_scope", "mapping_relation": "unresolved",
                "rationale": "신설 통신의 전체 세부 코드·포괄범위와 과거 통신서비스의 공식 대응 미확보",
                "source_url": DECEMBER_NOTICE_SOURCE}
    elif base:
        rationale = "기존 공통 업종 정의와 원본 업종의 경제적 범위 대응; 확인된 경계 혼합 업종 제외"
        relation = "scope_correspondence"
    else:
        return {**key, "common_sector": pd.NA, "common_sector_candidate": candidate,
                "common_sector_status": "unresolved_unknown_industry", "mapping_relation": "unresolved",
                "rationale": "확인된 공통 업종 대응 없음; 기타·미분류를 임의 대체하지 않음",
                "source_url": KRX_REVISION_SOURCE}
    return {**key, "common_sector": candidate, "common_sector_candidate": candidate,
            "common_sector_status": "rule_based_scope", "mapping_relation": relation,
            "rationale": rationale, "source_url": DECEMBER_NOTICE_SOURCE if industry in POST_NEW_SERVICE else KRX_REVISION_SOURCE}


def align_industry(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a new panel and auditable mapping; input rows/raw fields stay intact.

    Post-2024 mapped values are validated processing rules, not an official
    21-sector concordance. Mixed categories retain a candidate for review, while
    the usable ``common_sector`` remains missing. KRICS is kept separate.
    """
    keys = ["market", "taxonomy_version", "industry_raw"]
    if not set(keys).issubset(panel.columns) or panel[keys].isna().any().any():
        raise ValueError("non-missing market, taxonomy_version, industry_raw required")
    mapping = pd.DataFrame([_mapping(*row) for row in panel[keys].drop_duplicates().itertuples(index=False, name=None)])
    mapping = mapping.sort_values(keys).reset_index(drop=True)
    if mapping.duplicated(keys).any():
        raise ValueError("ambiguous version-specific industry mapping")
    original = panel.copy()
    p = original.copy()
    p["_industry_row"] = range(len(p))
    # Preserve the original common-sector values as provenance rather than
    # silently rewriting the previously shared v2 dataset.
    p["common_sector_v1_reference"] = p.get("common_sector", pd.Series(pd.NA, index=p.index))
    p = p.drop(columns=["common_sector", "common_sector_status", "common_sector_candidate"], errors="ignore")
    fields = keys + ["common_sector", "common_sector_candidate", "common_sector_status", "rationale"]
    p = p.merge(mapping[fields].rename(columns={"rationale": "_new_sector_note"}), on=keys, how="left", validate="many_to_one")
    p["common_sector_note"] = p.pop("_new_sector_note")
    # Existing v1 mappings have already been reviewed; a supplied v1 value must
    # agree with the shared dictionary, otherwise the caller must resolve it.
    legacy = p.taxonomy_version.eq(p.market.map(V1)) & p.common_sector_v1_reference.notna()
    if not p.loc[legacy, "common_sector"].eq(p.loc[legacy, "common_sector_v1_reference"]).all():
        raise ValueError("existing v1 common sector differs from reviewed mapping")
    p = p.sort_values("_industry_row").drop(columns="_industry_row")
    p.index = original.index
    return p, mapping
