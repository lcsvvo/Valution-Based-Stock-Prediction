"""Receipt-level evidence extraction for the STEP 14 CFS preparation audit.

Pure functions: archives and cache files are only read, nothing is written and nothing is fetched.
Every evidence row has the columns in ``EVIDENCE_COLUMNS``. A receipt that cannot be read yields a
``source_unreadable`` row (level U) instead of an exception.
"""

import json
import re
import zipfile
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

from src.preprocessing import filing_facts as ff
from src.preprocessing.filing_facts import compact

EVIDENCE_COLUMNS = (
    "rcept_no", "evidence_type", "direction", "level", "source_type", "source_path", "source_receipt_no",
    "evidence_location", "evidence_text", "publication_date", "decision_date", "metric",
)
CANDIDATE_COLUMNS = (
    "rcept_no", "metric", "value", "currency", "unit_multiplier", "start", "end", "label", "source_type",
    "evidence_location", "validation", "adopted", "note",
)

STATEMENT_NAMES = r"(?:재무상태표|대차대조표|포괄손익계산서|손익계산서)"
STRICT_HEADING = re.compile(
    rf"^[\[<(]?(?:\d+[.)]\s*)?(?:요약)?(?:분기|반기)?연결(?:분기|반기)?(?P<kind>{STATEMENT_NAMES})"
    r"(?:[(\[<（].*|제\d.*|\d{4}.*|단위.*|[:：].*)?$"
)
NAMES = r"(?:재무상태표|대차대조표|손익계산서|포괄손익|자본변동표|현금흐름표)"
LOOSE_STATEMENT = re.compile(rf"연결(?:분기|반기|중간)?[)\]]?{NAMES}|{NAMES}[(\[]?연결[)\]]")
TOC_LINE = re.compile(r"\.{3,}|·{3,}|…|-{3,}|ㆍ{3,}")
STANDARD_BOILERPLATE = re.compile(r"기업회계기준서제\d+호")
TEMPLATE_PHRASE = "연결재무제표를작성하는주권상장법인"
TEMPLATE_NOISE = ("◆click◆", "삽입", ".dsl", ".ixd")
NOTES_TITLE = re.compile(r"연결재무제표(?:에대한)?주석")
NOTES_TEXT = re.compile(r"지배기업과(?:그)?종속기업|연결회사의개요|연결재무제표작성기준|연결기업의개요")
AUDIT_TITLE = re.compile(
    r"연결재무제표에대한(?:감사|검토)보고서|연결재무제표(?:감사|검토)보고서|연결(?:감사|검토)보고서"
    r"|우리는[^.]{0,80}연결재무상태표")
ABSENCE_SECTION_P = re.compile(r"(?:당사는.{0,80}현재)?해당사항(?:이)?없(?:음|습니다|다)[.]?")
ABSENCE_ANY = re.compile(
    r"(?:당사|회사)는[^.。]{0,60}연결재무제표(?:를)?(?:작성하지않|작성하지아니|작성대상(?:회사)?(?:가|이)?아[니닌]"
    r"|작성대상에해당하지않|작성의무가없)"
    # "회사는 … 당기말 현재 연결대상 종속기업을 보유하고 있지 아니하므로" (current period only, never 전기말)
    r"|(?:당사|회사)는[^.。]{0,80}(?:당(?:기|분기|반기)말|보고기간종료일|(?:작성)?기준일)현재"
    r"연결대상종속(?:기업|회사)(?:을|를|이|가)?(?:보유하고있지(?:아니|않)|존재하지(?:아니|않)|없)")
ABSENCE_SUBSIDIARY = re.compile(r"연결대상종속회사(?:개황|현황)(?:.{0,40}?)해당사항(?:이)?없")
SCOPE_CHANGE = re.compile(r"연결대상(?:에서)?제외|연결범위(?:의)?변동|종속기업.{0,20}(?:처분|청산|합병)")
SCOPE_PERIOD = re.compile(r"당기|당분기|당반기|당해|[12]\d{3}년|제?\d+기")
SCOPE_NEGATION = re.compile(r"없(?:음|습니다|으며|다)|해당사항|경우|해외사업장|지배력의상실|일부처분|않")
SCOPE_DISPOSAL_PERIOD = re.compile(r"당(?:기|분기|반기)(?:중|에)|[12]\d{3}년")
PRIMARY_CONCEPTS = set(ff.CODES) | {
    "Assets", "Liabilities", "CurrentAssets", "NoncurrentAssets", "LiabilitiesAndEquity", "GrossProfit",
    "ProfitLossBeforeTax", "CashFlowsFromUsedInOperatingActivities", "IncomeTaxExpenseContinuingOperations",
}
SKIP_TAGS = {"COMMENT", "WARNING", "LIBRARYLIST", "FILENAME"}
CELL_TAGS = ("TD", "TH", "TE", "TU")


# ---------------------------------------------------------------------------------------------- helpers
def _txt(element):
    return compact("".join(element.itertext()))


def _title_text(element):
    return ff.SECTION_NUMBER.sub("", _txt(element))


def _iso(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(pd.Timestamp(value).date())


def _as_date(value):
    return pd.Timestamp(value).date()


def _row(rcept_no, evidence_type, direction, level, source_type, path, location, text, decision_date,
         *, source_receipt_no=None, metric=""):
    return {
        "rcept_no": str(rcept_no), "evidence_type": evidence_type, "direction": direction, "level": level,
        "source_type": source_type, "source_path": str(path) if path is not None else "",
        "source_receipt_no": str(source_receipt_no or rcept_no), "evidence_location": location,
        "evidence_text": text[:200], "publication_date": _iso(decision_date),
        "decision_date": _iso(decision_date), "metric": metric,
    }


def _unreadable(rcept_no, source_type, path, reason, decision_date):
    return _row(rcept_no, "source_unreadable", "neutral", "U", source_type, path, "", reason, decision_date)


def archive_paths(rcept_no, roots):
    """First existing document and XBRL zip for a receipt across archive roots."""
    found = {"document": None, "xbrl": None}
    for root in roots:
        for kind in found:
            candidate = Path(root) / kind / f"{rcept_no}.zip"
            if found[kind] is None and candidate.exists():
                found[kind] = candidate
    return found


def _document_members(path, rcept_no):
    """[(member name, is_main, root element)] for every xml member; raises on an unreadable archive."""
    members = []
    with zipfile.ZipFile(path) as zipped:
        for name in zipped.namelist():
            if not name.lower().endswith(".xml"):
                continue
            base = name.rsplit("/", 1)[-1]
            is_main = base == f"{rcept_no}.xml"
            try:
                root = ff.xml(zipped.read(name), recover=True)
            except Exception:
                root = None
            if root is not None:
                members.append((name, is_main, root))
    if not members:
        raise ValueError("no_xml_member")
    if not any(m[1] for m in members):
        # Unusual member naming: treat members without an attachment suffix as the main document.
        members = [(n, not re.search(r"_\d+\.xml$", n, re.I), r) for n, _, r in members]
    return members


def _blocks(root):
    """Top-level TITLE, P and TABLE elements in document order (no descent into tables)."""
    stack = [iter([root])]
    while stack:
        for element in stack[-1]:
            if not isinstance(element.tag, str) or element.tag in SKIP_TAGS:
                continue
            if element.tag in {"TITLE", "P", "TABLE"}:
                yield element
            else:
                stack.append(iter(element))
                break
        else:
            stack.pop()


def _numeric_cells(table):
    count = 0
    for cell in table.iter(*CELL_TAGS):
        text = compact(ff.cell_text(cell))
        if re.fullmatch(r"(?:19|20)\d\d", text):
            continue
        try:
            if ff.document_amount(cell) is not None:
                count += 1
        except Exception:
            continue
    return count


def _first_row_text(table):
    rows = ff.table_rows(table)
    if not rows:
        return ""
    raw = "".join(rows[0].itertext())
    return compact(raw) if len(raw) <= 600 else ""


def _block_text(block):
    if block.tag == "TABLE":
        return _first_row_text(block)
    raw = "".join(block.itertext())
    return compact(raw) if len(raw) <= 600 else ""


def _heading_table_header(table):
    """Caption lines of a statement table: single-cell rows plus rows carrying a date or a unit."""
    lines = []
    for row in ff.table_rows(table)[:6]:
        line = ff.cell_text(row)
        if len(row) == 1 or ff.DATES.search(line) or ff.statement_unit(line):
            lines.append(re.sub(r"(\d) (?=\d)", r"", line))
    return lines


def _is_loose_heading(text):
    return (0 < len(text) <= 100 and LOOSE_STATEMENT.search(text)
            and not TOC_LINE.search(text) and TEMPLATE_PHRASE not in text
            and not STANDARD_BOILERPLATE.search(text) and "참조" not in text
            and not re.search(r"다\.?$|니다|하여|으며|하며", text))


def _statement_scan(root):
    """Strict statement tables and loose title hits of one xml member.

    Returns (strict, loose). strict: dicts with kind, heading, header lines and the numeric data table.
    loose: dicts with the title line, whether a numeric table follows and whether the nearest preceding
    section title is a consolidated section.
    """
    strict, loose = [], []
    pending, loose_pending, section = None, None, ""
    for block in _blocks(root):
        text = _block_text(block)
        if block.tag == "TITLE":
            pending = loose_pending = None
            section = _title_text(block)
            if _is_loose_heading(text):
                loose_pending = {"line": block.sourceline, "text": text, "numeric": False,
                                 "consolidated_section": section.startswith("연결재무제표")}
                loose.append(loose_pending)
            continue
        heading = STRICT_HEADING.match(text) if len(text) <= 100 else None
        if _is_loose_heading(text):
            loose_pending = {"line": block.sourceline, "text": text, "numeric": False,
                             "consolidated_section": section.startswith("연결재무제표")}
            loose.append(loose_pending)
        if heading and not TOC_LINE.search(text) and "참조" not in text:
            pending = {"kind": heading["kind"], "heading": block, "header": [text], "line": block.sourceline}
        if block.tag == "TABLE":
            numeric = _numeric_cells(block) >= 3
            if numeric and loose_pending is not None:
                loose_pending["numeric"] = True
                loose_pending = None
            if pending is not None and numeric:
                if pending["heading"] is block:
                    pending["header"] = _heading_table_header(block) or pending["header"]
                pending["table"] = block
                pending["table_is_heading"] = pending["heading"] is block
                strict.append(pending)
                pending = None
            elif pending is not None and pending["heading"] is not block:
                rows = ff.table_rows(block)
                if rows and all(len(r) <= 2 for r in rows) and len(rows) <= 10:
                    pending["header"].extend(
                        ff.cell_text(r) for r in rows if ff.DATES.search(ff.cell_text(r)) or ff.statement_unit(ff.cell_text(r)))
            elif pending is not None:
                rows = ff.table_rows(block)
                pending["header"] = _heading_table_header(block) or pending["header"]
        elif pending is not None and block.tag == "P" and (ff.DATES.search(text) or ff.statement_unit(text)):
            pending["header"].append(ff.cell_text(block))
    return strict, loose


def _section_content(title):
    """Elements after a TITLE up to the next sibling TITLE, minus DART template wrappers."""
    content = []
    for sibling in title.itersiblings():
        if not isinstance(sibling.tag, str):
            continue
        if sibling.tag == "TITLE":
            break
        if sibling.tag in SKIP_TAGS or sibling.tag == "PGBRK":
            continue
        content.append(sibling)
    return content


def _content_is_empty(content):
    for element in content:
        if element.tag == "TABLE" or element.find(".//TABLE") is not None:
            return False
        text = _txt(element)
        for noise in TEMPLATE_NOISE:
            text = text.replace(noise, "")
        text = re.sub(r"『[^』]*』", "", text)
        if text:
            return False
    return True


# ------------------------------------------------------------------------------------- document evidence
def document_evidence(path, rcept_no, decision_date):
    try:
        members = _document_members(path, rcept_no)
    except Exception as error:
        return [_unreadable(rcept_no, "document", path, f"document unreadable: {type(error).__name__}: {error}",
                            decision_date)]
    try:
        return _document_rows(path, rcept_no, decision_date, members)
    except Exception as error:  # parser defect on an odd structure: never abort the receipt scan
        return [_unreadable(rcept_no, "document", path, f"document parse failed: {type(error).__name__}: {error}",
                            decision_date)]


def _document_rows(path, rcept_no, decision_date, members):
    rows = []
    seen = set()

    def add(evidence_type, direction, level, name, is_main, line, text, key=None):
        key = key or (evidence_type, name)
        if key in seen:
            return
        seen.add(key)
        rows.append(_row(rcept_no, evidence_type, direction, level, "document" if is_main else "document_attachment",
                         path, f"{name}:L{line}", text, decision_date))

    strict_found, loose_hits, kinds = False, [], set()
    for name, is_main, root in sorted(members, key=lambda m: not m[1]):
        strict, loose = _statement_scan(root)
        for item in strict:
            strict_found = True
            if item["kind"] in kinds or len(kinds) >= 4:
                continue
            kinds.add(item["kind"])
            add("doc_cfs_statement_table", "present", "A", name, is_main, item["line"], item["header"][0],
                key=("doc_cfs_statement_table", item["kind"]))
        for item in loose:
            if item["numeric"]:
                loose_hits.append((name, is_main, item))
        # Elements reused by the text rules.
        titles = [e for e in root.iter("TITLE")]
        title_texts = [_title_text(t) for t in titles]
        if is_main:
            for title, text in zip(titles, title_texts):
                if NOTES_TITLE.fullmatch(text):
                    body = "".join(_txt(e) for e in _section_content(title))[:60000]
                    match = NOTES_TEXT.search(body)
                    if match:
                        add("doc_cfs_notes_text", "present", "A", name, True, title.sourceline,
                            body[max(0, match.start() - 20):match.end() + 60], key=("doc_cfs_notes_text",))
                if text == "연결재무제표" or NOTES_TITLE.fullmatch(text):
                    for element in _section_content(title):
                        if element.tag == "P":
                            ptext = _txt(element)
                            if 0 < len(ptext) <= 150 and ABSENCE_SECTION_P.fullmatch(ptext):
                                add("doc_absence_statement", "absent", "A", name, True, element.sourceline,
                                    f"(section {text}) {ptext}", key=("absence", "section"))
            for index, text in enumerate(title_texts):
                if text == "연결재무제표" and index + 2 < len(titles):
                    notes, nxt = title_texts[index + 1], title_texts[index + 2]
                    if (NOTES_TITLE.fullmatch(notes) and re.fullmatch(r"재무제표", nxt)
                            and _content_is_empty(_section_content(titles[index]))
                            and _content_is_empty(_section_content(titles[index + 1]))):
                        add("doc_empty_cfs_section", "absent", "B", name, True, titles[index].sourceline,
                            f"{text} / {notes} / {nxt} without table or text", key=("doc_empty_cfs_section",))
        else:
            head = _txt(root)[:3000]
            match = AUDIT_TITLE.search(head)
            if match:
                add("audit_report_consolidated", "present", "A", name, False, root.sourceline or 1,
                    head[max(0, match.start() - 20):match.end() + 60], key=("audit", name))
        # Text rules over leaf paragraphs and cells.
        for element in root.iter("P", *CELL_TAGS):
            raw = "".join(element.itertext())
            if len(raw) > 6000 or "연결" not in raw.replace(" ", "") and "종속" not in raw:
                continue
            text = compact(raw)
            if not text or len(text) > 4000:
                continue
            if TEMPLATE_PHRASE in text:
                add("template_marker", "neutral", "U", name, is_main, element.sourceline, text[:120],
                    key=("template_marker",))
            match = ABSENCE_ANY.search(text)
            if match:
                add("doc_absence_statement", "absent", "A", name, is_main, element.sourceline,
                    text[max(0, match.start() - 10):match.end() + 60], key=("absence", "text"))
            match = ABSENCE_SUBSIDIARY.search(text)
            if match:
                add("doc_absence_statement", "absent", "A", name, is_main, element.sourceline,
                    text[max(0, match.start() - 5):match.end() + 5], key=("absence", "subsidiary"))
            if len(text) <= 600 and not STANDARD_BOILERPLATE.search(text) and TEMPLATE_PHRASE not in text:
                for sentence in re.split(r"(?<=[.。])", text):
                    match = SCOPE_CHANGE.search(sentence)
                    if (match and SCOPE_PERIOD.search(sentence) and not SCOPE_NEGATION.search(sentence)
                            and (not match.group().startswith("종속기업") or SCOPE_DISPOSAL_PERIOD.search(sentence))):
                        if sum(1 for r in rows if r["evidence_type"] == "scope_change_text") < 3:
                            add("scope_change_text", "scope_change", "A", name, is_main, element.sourceline,
                                sentence[:200], key=("scope", name, element.sourceline))
                        break
        if is_main:
            for block in _blocks(root):
                text = _txt(block) if block.tag != "TABLE" else ""
                if block.tag != "TABLE" and "연결대상종속회사현황(요약)" in text and len(text) < 120:
                    table = block.getnext()
                    while table is not None and table.tag != "TABLE" and table.tag != "TITLE":
                        table = table.getnext()
                    total = _subsidiary_total(table) if table is not None and table.tag == "TABLE" else None
                    if total == 0:
                        add("doc_subsidiary_count_zero", "absent", "A", name, True, block.sourceline,
                            "연결대상 종속회사 현황(요약) 합계 0", key=("subsidiary_zero",))
    if loose_hits and not strict_found:
        name, is_main, item = loose_hits[0]
        add("doc_cfs_title_unparsed", "present", "B", name, is_main, item["line"],
            f"{item['text'][:120]} numeric_table=yes consolidated_section={'yes' if item['consolidated_section'] else 'no'}"
            f" loose_hits={len(loose_hits)}", key=("unparsed",))
    for name, is_main, item in loose_hits[:3]:
        add("doc_cfs_title_loose", "present", "B", name, is_main, item["line"],
            f"{item['text'][:120]} numeric_table=yes consolidated_section={'yes' if item['consolidated_section'] else 'no'}",
            key=("loose", name, item["line"]))
    return rows


def _subsidiary_total(table):
    """Total row of a 연결대상 종속회사 현황(요약) table: 합계/계 in the 기말 columns, or None when unreadable."""
    total = None
    for row in ff.table_rows(table):
        cells = [ff.cell_text(c) for c in row]
        if cells and compact(cells[0]) in {"합계", "계", "합계(개)", "소계"} or any(compact(c) in {"합계", "계"} for c in cells[:2]):
            numbers = [ff.document_amount(c) for c in row]
            numbers = [n for n in numbers if n is not None]
            if numbers:
                total = numbers[-1] if total is None else total
    return int(total) if total is not None else None


# ------------------------------------------------------------------------------------------------- XBRL
def _xbrl_scan(path):
    """Counts by consolidation axis over every instance file and context of an XBRL zip."""
    counts = Counter()
    with zipfile.ZipFile(path) as zipped:
        names = [n for n in zipped.namelist() if n.lower().endswith(".xbrl")]
        if not names:
            raise ValueError("no_xbrl_instance")
        for name in names:
            root = ff.xbrl_xml(zipped.read(name))
            scope = {}
            for context in root.findall("{*}context"):
                members = [(m.get("dimension", "").split(":")[-1], (m.text or "").strip().split(":")[-1])
                           for m in context.iter("{*}explicitMember")]
                axis = {v for a, v in members if a == "ConsolidatedAndSeparateFinancialStatementsAxis"}
                if "ConsolidatedMember" in axis:
                    scope[context.get("id")] = "consolidated"
                elif "SeparateMember" in axis:
                    scope[context.get("id")] = "separate"
                elif not members and context.find(".//{*}typedMember") is None:
                    scope[context.get("id")] = "default"
                else:
                    scope[context.get("id")] = "other"
            counts["contexts_consolidated"] += sum(1 for v in scope.values() if v == "consolidated")
            for element in root:
                if not isinstance(element.tag, str) or not element.get("contextRef") or not element.get("unitRef"):
                    continue
                kind = scope.get(element.get("contextRef"))
                local = element.tag.rsplit("}", 1)[-1]
                if kind == "consolidated":
                    counts["consolidated"] += 1
                elif kind == "separate":
                    counts["separate"] += 1
                elif kind == "default" and local in PRIMARY_CONCEPTS:
                    counts["no_axis_primary"] += 1
            counts["files"] += 1
    return counts


def xbrl_evidence(path, rcept_no, decision_date):
    try:
        counts = _xbrl_scan(path)
    except Exception as error:
        return [_unreadable(rcept_no, "xbrl", path, f"xbrl unreadable: {type(error).__name__}: {error}", decision_date)]
    cons, sep, default = counts["consolidated"], counts["separate"], counts["no_axis_primary"]
    text = f"consolidated={cons} separate={sep} no_axis_primary={default} files={counts['files']}"
    if cons >= 1:
        return [_row(rcept_no, "xbrl_consolidated_context", "present", "B", "xbrl", path, "ConsolidatedMember", text,
                     decision_date)]
    if sep >= 20 and default == 0:
        return [_row(rcept_no, "xbrl_separate_only", "absent", "B", "xbrl", path, "SeparateMember", text, decision_date)]
    return [_row(rcept_no, "xbrl_scope_ambiguous", "neutral", "U", "xbrl", path, "ConsolidatedAndSeparateFinancialStatementsAxis",
                 text, decision_date)]


# ----------------------------------------------------------------------------------------------- API cache
def api_cache_evidence(json_dir, corp_code, year, report_code, rcept_no, decision_date):
    path = Path(json_dir) / f"fnlttSinglAcntAll.json__bsns_year={year}&corp_code={corp_code}&fs_div=CFS&reprt_code={report_code}.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    status, rows = str(payload.get("status", "")), payload.get("list") or []
    if status == "000" and rows:
        receipts = sorted({str(r.get("rcept_no", "")) for r in rows if isinstance(r, dict)} - {""})
        if str(rcept_no) in receipts:
            return [_row(rcept_no, "api_cfs_same_receipt", "present", "B", "api_cache", path, path.name,
                         f"status 000 rows={len(rows)} rcept_no={rcept_no}", decision_date)]
        other = receipts[0] if receipts else ""
        return [_row(rcept_no, "api_cfs_other_receipt", "neutral", "U", "api_cache", path, path.name,
                     f"cached CFS rows belong to receipt {other}, not {rcept_no}", decision_date,
                     source_receipt_no=other or rcept_no)]
    return [_row(rcept_no, "api_cfs_absent_same_receipt", "neutral", "U", "api_cache", path, path.name,
                 f"status {status or 'unknown'} without rows; absence of data is not evidence of absence", decision_date)]


# ------------------------------------------------------------------------------------ account candidates
def _expected_months(report_code):
    return {"11013": 3, "11012": 6, "11014": 9, "11011": 12}.get(str(report_code))


def _period_ok(fact, months, report_end):
    if fact.end != report_end:
        return False
    if fact.start is None:
        return fact.metric in ff.BALANCE_METRICS
    if months is None:
        return False
    span = (fact.end.year - fact.start.year) * 12 + fact.end.month - fact.start.month + 1
    return span == months and fact.start.day == 1


def _scale(fact):
    unit = ff.statement_unit(f"(단위:{fact.source_unit})") if fact.source_unit else None
    if unit:
        return unit[1]
    return 1 if fact.source == "xbrl" else None


def _tolerance(*facts):
    return sum((f.precision_unit for f in facts), Decimal(0)) / 2 + Decimal("0.5") * 0


def _equal(a, b):
    return a.currency == b.currency and abs(a.amount - b.amount) <= max(_tolerance(a, b), Decimal(0))


def _identity(fact, pool):
    """Owner + non-controlling = total from the same source, all three present."""
    pair = {ff.INCOME: (ff.TOTAL_INCOME, ff.NCI_INCOME), ff.EQUITY: (ff.TOTAL_EQUITY, ff.NCI_EQUITY)}.get(fact.metric)
    if not pair:
        return False
    total = [f for f in pool if f.metric == pair[0] and f.start == fact.start and f.end == fact.end
             and f.currency == fact.currency and f.statement.rsplit(":", 1)[0] == fact.statement.rsplit(":", 1)[0]]
    nci = [f for f in pool if f.metric == pair[1] and f.start == fact.start and f.end == fact.end
           and f.currency == fact.currency and f.statement.rsplit(":", 1)[0] == fact.statement.rsplit(":", 1)[0]]
    if not total or not nci:
        return False
    return abs(fact.amount + nci[0].amount - total[0].amount) <= _tolerance(fact, total[0], nci[0])


def _document_facts(path, rcept_no, report_end):
    from src.preprocessing.research_residual_parser import extended_labels  # label variants of the residual pass

    facts, seen, attachments = [], set(), set()
    diagnostics = {}  # statement kind -> [tables found, facts produced, parser reasons]
    with extended_labels(set()):
        for name, is_main, root in sorted(_document_members(path, rcept_no), key=lambda m: not m[1]):
            strict, _ = _statement_scan(root)
            if not is_main:
                attachments.add(name)
            audit = ff.ParserDiagnostics()
            for item in strict:
                kind = item["kind"]
                header = "\n".join(item["header"])
                if item.get("table_is_heading"):
                    header = "\n".join(item["header"])
                try:
                    produced = list(ff.statement_facts(item["table"], header, "CFS", kind, report_end, name, audit, True))
                except Exception:
                    produced = []
                entry = diagnostics.setdefault(kind, [0, 0, set()])
                entry[0] += 1
                entry[1] += len(produced)
                entry[2].update(getattr(audit, "reasons", {}).keys())
                for fact in produced:
                    key = (fact.statement, fact.metric, fact.start, fact.end, fact.amount, fact.account_name)
                    if key not in seen:
                        seen.add(key)
                        facts.append(fact)
    _document_facts.last_diagnostics = diagnostics
    return facts, attachments


BALANCE_KINDS = {"재무상태표", "대차대조표"}


def _statement_state(metric, diagnostics, xbrl_facts):
    """Whether the statement that carries ``metric`` was actually read: parsed / parse_failed / not_found."""
    kinds = BALANCE_KINDS if metric == ff.EQUITY else {k for k in diagnostics if k not in BALANCE_KINDS}
    found = [diagnostics[k] for k in kinds if k in diagnostics]
    if any(entry[1] > 0 for entry in found) or xbrl_facts:
        return "parsed", ""
    if found:
        return "parse_failed", ",".join(sorted(set().union(*(entry[2] for entry in found)))) or "no_rows"
    return "not_found", ""


def _xbrl_cfs_facts(path, report_end):
    with zipfile.ZipFile(path) as zipped:
        identifiers = Counter()
        for name in zipped.namelist():
            if name.lower().endswith(".xbrl"):
                root = ff.xbrl_xml(zipped.read(name))
                identifiers.update(i.text.strip() for i in root.iter("{*}identifier") if i.text)
    if not identifiers:
        return []
    corp = identifiers.most_common(1)[0][0]
    return [f for f in ff.xbrl_facts(path, corp, report_end, include_components=True) if f.fs_div == "CFS"]


def account_candidates(document_path, xbrl_path, rcept_no, report_code, report_period_end, metrics):
    report_end = _as_date(report_period_end)
    months = _expected_months(report_code)
    targets = set(metrics)
    doc_facts, xbrl_facts, attachments, diagnostics = [], [], set(), {}
    if document_path:
        try:
            doc_facts, attachments = _document_facts(document_path, rcept_no, report_end)
            diagnostics = getattr(_document_facts, "last_diagnostics", {})
        except Exception:
            doc_facts, attachments = [], set()
    if xbrl_path:
        try:
            xbrl_facts = _xbrl_cfs_facts(xbrl_path, report_end)
        except Exception:
            xbrl_facts = []
    current_doc = [f for f in doc_facts if f.end == report_end]
    current_xbrl = [f for f in xbrl_facts if f.end == report_end]
    candidates = []

    def doc_source(fact):
        return "document_attachment" if fact.statement.split(":")[0] in attachments else "document"

    def build(fact, source_type, validation, note, period_ok):
        scale = _scale(fact)
        name = re.sub(r"\s+", "", fact.account_name or "")
        loss_only = "손실" in name and "이익" not in name  # loss-only line: sign of the number is not verified
        return {
            "rcept_no": str(rcept_no), "metric": fact.metric, "value": int(fact.amount), "currency": fact.currency,
            "unit_multiplier": scale, "start": fact.start, "end": fact.end,
            "label": fact.account_name or fact.account_id, "source_type": source_type,
            "evidence_location": fact.reference, "validation": validation,
            "adopted": bool(validation != "none" and period_ok and scale is not None and not loss_only), "note": note
            + (";loss_label_sign_unverified" if loss_only else ""),
        }

    for metric in sorted(targets):
        doc_hits = [f for f in current_doc if f.metric == metric]
        xbrl_hits = [f for f in current_xbrl if f.metric == metric]
        doc_hits = [f for f in doc_hits if _period_ok(f, months, report_end)] or doc_hits
        xbrl_hits = [f for f in xbrl_hits if _period_ok(f, months, report_end)] or xbrl_hits
        if not doc_hits and not xbrl_hits:
            pair = {ff.INCOME: ff.TOTAL_INCOME, ff.EQUITY: ff.TOTAL_EQUITY}.get(metric)
            totals = [f for f in current_doc + current_xbrl if pair and f.metric == pair]
            if totals:
                nci_metric = ff.NCI_INCOME if metric == ff.INCOME else ff.NCI_EQUITY
                has_nci = any(f.metric == nci_metric for f in current_doc + current_xbrl)
                total = totals[0]
                candidates.append({
                    "rcept_no": str(rcept_no), "metric": metric, "value": None, "currency": total.currency,
                    "unit_multiplier": _scale(total), "start": total.start, "end": total.end,
                    "label": total.account_name or total.account_id,
                    "source_type": doc_source(total) if total in current_doc else "xbrl",
                    "evidence_location": total.reference, "validation": "none", "adopted": False,
                    "note": "only_total_reported" if not has_nci else "only_total_reported;nci_line_present",
                })
                continue
            # No row: the account is missing from the original only if its statement was actually read.
            state, reasons = _statement_state(metric, diagnostics, current_xbrl)
            if state != "parsed":
                candidates.append({
                    "rcept_no": str(rcept_no), "metric": metric, "value": None, "currency": "", "unit_multiplier": None,
                    "start": None, "end": report_end, "label": "", "source_type": "document",
                    "evidence_location": "", "validation": "none", "adopted": False,
                    "note": f"statement_{state}" + (f":{reasons}" if reasons else ""),
                })
            continue
        for fact in doc_hits:
            period_ok = _period_ok(fact, months, report_end)
            peers = [x for x in xbrl_hits if _period_ok(x, months, report_end) and x.start == fact.start]
            second = [o for o in doc_hits if o.statement != fact.statement and o.start == fact.start and _equal(o, fact)]
            if any(_equal(x, fact) for x in peers):
                validation, note = "xbrl_match", "xbrl_agrees"
            elif second:
                validation, note = "second_statement_match", ""
            elif _identity(fact, current_doc):
                validation, note = "identity", ""
            else:
                validation, note = "none", "candidate_unvalidated"
            if peers and not any(_equal(x, fact) for x in peers):
                validation, note = "none", "conflict_doc_xbrl"
            if not period_ok:
                note = (note + ";" if note else "") + "period_not_identified"
            if any(c["metric"] == metric and c["start"] == fact.start and c["value"] == int(fact.amount)
                   and c["source_type"] in {"document", "document_attachment"} for c in candidates):
                continue  # same value already reported from an earlier (main-first) table; kept as validation only
            candidates.append(build(fact, doc_source(fact), validation, note, period_ok))
        for fact in xbrl_hits:
            period_ok = _period_ok(fact, months, report_end)
            matches_doc = any(_equal(d, fact) and d.start == fact.start for d in doc_hits)
            if matches_doc:
                continue  # already reported once as a validated document row
            validation = "identity" if _identity(fact, current_xbrl) else "none"
            note = "xbrl_only" if not doc_hits else "conflict_doc_xbrl"
            if validation == "none":
                note += ";candidate_unvalidated"
            if not period_ok:
                note += ";period_not_identified"
            candidates.append(build(fact, "xbrl", validation, note, period_ok))
    return candidates


# --------------------------------------------------------------------------------------------- wrapper
def scan_receipt(row, roots, json_dir):
    rcept_no = str(row["rcept_no"])
    decision_date = row["available_date"]
    evidence, candidates = [], []
    try:
        paths = archive_paths(rcept_no, roots)
        if paths["document"] is None and paths["xbrl"] is None:
            evidence.append(_unreadable(rcept_no, "other", None, "no document or xbrl archive found", decision_date))
        if paths["document"] is not None:
            evidence += document_evidence(paths["document"], rcept_no, decision_date)
        if paths["xbrl"] is not None:
            evidence += xbrl_evidence(paths["xbrl"], rcept_no, decision_date)
        try:
            year = _as_date(row["report_period_end"]).year
            evidence += api_cache_evidence(json_dir, row["corp_code"], year, row["report_code"], rcept_no, decision_date)
        except Exception:
            pass
        confirmed = any(e["direction"] == "present" and e["level"] in {"A", "B"} and e["evidence_type"] not in {
            "doc_cfs_title_loose", "doc_cfs_title_unparsed"} for e in evidence)
        if confirmed:
            candidates = account_candidates(paths["document"], paths["xbrl"], rcept_no, row["report_code"],
                                            row["report_period_end"], list(row["metrics"]))
    except Exception as error:
        evidence.append(_unreadable(rcept_no, "other", None, f"scan failed: {type(error).__name__}: {error}", decision_date))
    return evidence, candidates
