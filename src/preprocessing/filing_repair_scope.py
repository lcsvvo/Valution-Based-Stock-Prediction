"""Audit evidence of consolidated or stand-alone financial statements."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import zipfile

from lxml import etree
import pandas as pd

from src.preprocessing.collect_filing_financials import write_csv
from src.preprocessing.filing_facts import SECTION_NUMBER, compact, xml

CFS_SECTION = re.compile(r"^연결재무제표(?:\(연결\))?$")
ABSENT_SECTION = re.compile(
    r"^(?:당사(?:는|의)?|연결재무제표(?:는|가)?)?"
    r"(?:해당(?:사항)?없(?:음|습니다)|연결재무제표(?:를)?작성하지(?:않습니다|않았습니다|아니합니다|아니하였습니다))"
    r"[.。]?$"
)
EXPLICIT_ABSENCE = re.compile(
    r"(?:당사|회사)는[가-힣0-9()·,\s]{0,70}"
    r"연결재무제표(?:를)?(?:작성하지(?:않습니다|않았습니다|아니합니다|아니하였습니다)|작성대상이아닙니다)"
)
FINANCIAL_CHAPTER = re.compile(r"^재무에관한사항$")


def original_cfs_absence(path, receipt):
    """Require self-referential text or an explicit empty consolidated statement section."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if Path(name).name == f"{receipt}.xml"]
            if len(members) != 1:
                return ""
            tree = xml(archive.read(members[0]), recover=True)
    except (OSError, ValueError, etree.LxmlError, zipfile.BadZipFile):
        return ""
    if tree is None:
        return ""
    for section in tree.iter():
        if not isinstance(section.tag, str) or not re.fullmatch(r"SECTION(?:-\d+)?", section.tag):
            continue
        title = SECTION_NUMBER.sub("", compact(section.findtext("TITLE") or ""))
        if CFS_SECTION.fullmatch(title):
            for paragraph in section.xpath("./P|./PGBRK/P|./TABLE/TR/TD"):
                paragraph_text = compact("".join(paragraph.itertext())).strip("()[]-–—")
                if re.fullmatch(r"(?:당사는(?:사업보고서제출일|보고기간종료일)현재[,:]?)?해당사항(?:이)?없(?:음|습니다)[.]?", paragraph_text):
                    return f"{receipt}.xml:{paragraph.sourceline}:{paragraph_text[:140]}"
                if re.fullmatch(r"당사는보고기간종료일현재[,:]?연결재무제표작성대상에해당하지않습니다[.]?", paragraph_text):
                    return f"{receipt}.xml:{paragraph.sourceline}:{paragraph_text[:140]}"
                if ABSENT_SECTION.fullmatch(paragraph_text) or EXPLICIT_ABSENCE.search(paragraph_text):
                    return f"{receipt}.xml:{paragraph.sourceline}:{paragraph_text[:140]}"
        elif FINANCIAL_CHAPTER.fullmatch(title):
            for paragraph in section.xpath("./P"):
                paragraph_text = compact("".join(paragraph.itertext()))
                match = EXPLICIT_ABSENCE.search(paragraph_text)
                if match:
                    return f"{receipt}.xml:{paragraph.sourceline}:{match[0]}"
    return ""


def collect_scope_evidence(receipts, current, checkpoint, archives, major_file):
    """Classify every receipt using affirmative evidence and record the scope gap."""
    if major_file and Path(major_file).is_file():
        major_scope = pd.read_parquet(major_file, columns=["rcept_no", "exact_scopes", "api_outcome"])
        remote = {row.rcept_no: (row.exact_scopes, row.api_outcome)
                  for row in major_scope.itertuples(index=False)}
    else:
        remote = {}
    result = []
    for row in receipts:
        receipt = row["rcept_no"]
        offline = checkpoint.get(receipt, {})
        api_scope, api_outcome = remote.get(receipt, ("", ""))
        present = {fact["fs_div"] for fact in current.get(receipt, [])}
        present.update(api_scope.split("|"))
        present.discard("")
        if offline.get("cfs_seen"):
            present.add("CFS")
        archive = None
        evidence = ""
        if row["collection_status"] != "complete" and "CFS" not in present:
            archive, _, _ = archives._archive_evidence(receipt, None)
            if archive:
                evidence = original_cfs_absence(archive, receipt)
        if "CFS" in present:
            scope_status = "confirmed_cfs_exists"
        elif (evidence or offline.get("ofs_only")) and "OFS" in present:
            scope_status = "confirmed_ofs_only"
        elif evidence or offline.get("ofs_only"):
            scope_status = "confirmed_cfs_absent_ofs_unverified"
        elif "OFS" in present:
            scope_status = "ofs_observed_cfs_unverified"
        else:
            scope_status = "scope_unverified"
        result.append({"rcept_no": receipt, "ticker": row["ticker"], "corp_code": row["corp_code"],
                       "status": scope_status, "document_available": archive is not None,
                       "major_api_scopes": api_scope, "major_api_outcome": api_outcome, "evidence": evidence})
    return result


def scope_summary(path, scope, receipts):
    """Report share denominators without treating absent API rows as proof of non-filing."""
    observed = Counter(row["status"] for row in scope)
    repaired = Counter(row["repair_status"] for row in receipts)
    by_issuer = defaultdict(set)
    for row in scope:
        by_issuer[row["corp_code"]].add(row["status"])
    confirmed_no_cfs = {"confirmed_ofs_only", "confirmed_cfs_absent_ofs_unverified"}
    all_only = sum(bool(statuses) and not (statuses - confirmed_no_cfs) for statuses in by_issuer.values())
    any_only = sum(bool(statuses & confirmed_no_cfs) for statuses in by_issuer.values())
    records = [{"denominator": "receipt", "status": result, "count": count, "denominator_count": len(receipts)}
               for result, count in sorted(observed.items())]
    records += [
        {"denominator": "issuer", "status": "cfs_absence_confirmed_in_at_least_one_receipt", "count": any_only,
         "denominator_count": len(by_issuer)},
        {"denominator": "issuer", "status": "cfs_absence_confirmed_for_every_examined_receipt", "count": all_only,
         "denominator_count": len(by_issuer)},
        {"denominator": "receipt", "status": "complete_confirmed_cfs_or_ofs_only",
         "count": repaired["complete_cfs"] + repaired["complete_ofs_only"], "denominator_count": len(receipts)},
    ]
    write_csv(path, records, ["denominator", "status", "count", "denominator_count"])
