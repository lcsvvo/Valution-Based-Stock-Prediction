"""Extract current-period evidence from legacy OpenDART periodic reports."""

import hashlib
import re
import subprocess
import sys
import zipfile
from copy import deepcopy
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from types import ModuleType

from lxml import etree

PR34 = "0f85581e37a3593daf18a4e35414a0fa68d36d7f"
METRICS = ("revenue", "operating_income")
SCOPES = ("CFS", "OFS")
SECTION = re.compile(r"(?:재무제표등|부속명세서|(?:연결|별도|개별)?재무제표)$")
INCOME_GROUP = re.compile(r"(?:\{XBRL\}(?:IS(?:_S)?\d*|CIS\d*)|SUB_PIS)$")
INCOME_CAPTION = re.compile(r"^(?:\d+[.)]|\(\d+\))?(?:반기|분기)?(연결|별도|개별)?"
                           r"(?:반기|분기)?(포괄손익계산서|손익계산서)")
IFRS = re.compile(r"한국채택국제회계기준|K[- ]?IFRS", re.I)
# K-IFRS standards are also named "기업회계기준서 제1xxx호"; only the older K-GAAP series (제1~제25호) counts.
GAAP = re.compile(r"일반기업회계기준|기업회계기준서(?!제?1\d{3}호)|한국의기업회계기준")
DECLARED_BASIS = re.compile(
    r"(?P<ifrs>한국채택국제회계기준|K-IFRS)|"
    r"(?P<gaap>일반기업회계기준|한국의기업회계기준|(?:한국|대한민국)에서일반적으로인정된회계처리기준|"
    r"기업회계기준(?!서|\d))", re.I,
)
DECLARED_ACTION = re.compile(r"^(?:\([^()]{1,25}\))?(?:제1034호)?(?:에따라|에따른|에의거|에근거|으로작성|을적용하여|을준수하여)")
FUTURE_OR_COMPARATIVE = re.compile(r"작성할예정|작성하는경우|적용할경우|도입할예정|전환일이전|도입준비|"
                                   r"이에따른차이|작성된전기|작성된직전|작성한전기|작성된\d{4}년")
PERIOD_LABELS = {"누계": "누적", "누계액": "누적", "누적액": "누적"}


def load_pr34(component="filing_facts"):
    """Use the merged PR #34 parser without changing STEP 10's local implementation."""
    if component not in {"filing_facts", "filing_repair_rules"}:
        raise ValueError("Unsupported PR #34 component")
    name = "_filing_history_pr34_" + component
    if name in sys.modules:
        return sys.modules[name]
    source = subprocess.check_output(["git", "show", f"{PR34}:src/preprocessing/{component}.py"])
    if component == "filing_repair_rules":
        facts = load_pr34()
        source = source.replace(b"from src.preprocessing.filing_facts import (",
                                f"from {facts.__name__} import (".encode())
    module = ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f"{PR34}:src/preprocessing/{component}.py", "exec"), module.__dict__)
    return module


def dated_cover(root, field):
    values = set(root.xpath(f".//COVER//*[@AUNIT='{field}']/@AUNITVALUE"))
    if len(values) != 1:
        return None
    try:
        return date.fromisoformat(values.pop())
    except ValueError:
        return None


def read_statement(table, header, scope, kind, end, member, parser, audit):
    # Older paper forms printed 누계 and occasionally used 년 for the month delimiter.
    # Normalize only those labels in memory, leaving the referenced source intact.
    rows = parser.table_rows(table)
    if any(parser.compact(parser.cell_text(cell)) in PERIOD_LABELS for row in rows[:5] for cell in row):
        table = deepcopy(table)
        for row in parser.table_rows(table)[:5]:
            for cell in row:
                value = PERIOD_LABELS.get(parser.compact(parser.cell_text(cell)))
                if value is not None:
                    for child in list(cell):
                        cell.remove(child)
                    cell.text = value
        audit.reasons["legacy_cumulative_header_alias"] += 1
    header = re.sub(r"(\d{4}\s*년\s*\d{1,2}\s*)년(\s*\d{1,2}\s*일)", r"\1월\2", header)
    return parser.statement_facts(table, header, scope, kind, end, member, audit, False)


def legacy_tables(root, member, end, parser, audit):
    """Use DART's typed statement groups inside the old annex and insertion templates."""
    for group in root.iter("TABLE-GROUP"):
        code = group.get("ACLASS", "")
        if not INCOME_GROUP.fullmatch(code):
            continue
        section = next((p for p in group.iterancestors() if p.tag in ("SECTION-1", "SECTION-2")), None)
        if section is None:
            continue
        title = parser.SECTION_NUMBER.sub("", parser.compact(section.findtext("TITLE") or ""))
        if not SECTION.fullmatch(title):
            continue
        heading, header = "", []
        for node in group.xpath("./TITLE|./P|./TABLE"):
            if node.tag != "TABLE":
                value = parser.cell_text(node)
                if parser.TITLES.fullmatch(parser.SECTION_NUMBER.sub("", parser.compact(value))):
                    heading = value
                elif parser.DATES.search(value) or parser.statement_unit(value):
                    header.append(value)
                continue
            rows = parser.table_rows(node)
            if not rows or not len(rows[0]):
                continue
            first = parser.cell_text(rows[0][0])
            if parser.TITLES.fullmatch(parser.SECTION_NUMBER.sub("", parser.compact(first))):
                heading = first
            if not any(parser.fiscal_header(row) for row in rows[:6]):
                header.append(parser.cell_text(node))
                continue
            caption = parser.TITLES.fullmatch(parser.SECTION_NUMBER.sub("", parser.compact(heading)))
            if not caption or caption[2] not in {"손익계산서", "포괄손익계산서"}:
                break
            qualifier = caption[1] or caption[3]
            title_cfs = title.startswith("연결") or qualifier == "연결"
            type_ofs = "_S" in code or code == "{XBRL}IS"
            if title_cfs and type_ofs or code.startswith("{XBRL}CIS") and qualifier in {"개별", "별도"}:
                audit.reasons["document_scope_conflict"] += 1
                break
            if title_cfs or code.startswith("{XBRL}CIS"):
                scope = "CFS"
            elif type_ofs or title.startswith(("별도", "개별")) or qualifier in {"별도", "개별"}:
                scope = "OFS"
            elif getattr(audit, "separate_only_document", False):
                scope = "OFS"
                audit.reasons["unlabelled_statement_accepted_as_separate"] += 1
            else:
                audit.reasons["document_scope_unverified"] += 1
                break
            audit.scopes.add(scope)
            yield from read_statement(node, "\n".join(header), scope, caption[2], end, member, parser, audit)
            break


def basis_claims(root, parser):
    # Prefer the stated current basis near the start of the financial section.
    # Statements without an explicit claim remain usable as printed observations.
    claims = []
    for section in root.xpath(".//SECTION-1"):
        if "재무에관한사항" not in parser.compact(section.findtext("TITLE") or ""):
            continue
        for node in section.xpath("./P|./TABLE|./SECTION-2/P")[:70]:
            if node.tag == "TABLE" and len(parser.table_rows(node)) > 4:
                continue
            value = parser.compact(parser.cell_text(node))
            scope = "CFS" if "연결재무제표" in value else None
            if not (len(value) <= 1600 and re.search(r"작성|준수|따라|의거|적용", value)):
                continue
            if re.search(r"도입예정|적용예정|도입준비|적용될|기준에따를경우|재무제표와의차이", value):
                continue
            if IFRS.search(value) and not re.search(r"국제회계기준이전의|도입이전|전환이전", value):
                claims.append((scope, "K-IFRS", node.sourceline))
            elif GAAP.search(value) and not IFRS.search(value):
                claims.append((scope, "K-GAAP", node.sourceline))
    return claims


def embedded_statements(root, member, end, parser, audit, attached_scope=None):
    """Read legacy tables pasted directly under a financial-statement heading."""
    for section in root.xpath(".//SECTION-1|.//SECTION-2"):
        section_title = parser.SECTION_NUMBER.sub("", parser.compact(section.findtext("TITLE") or ""))
        if not (SECTION.fullmatch(section_title) or attached_scope and section_title == "첨부된재무제표"):
            continue
        for table in section.xpath("./TABLE|./LIBRARY/TABLE|./INSERTION/LIBRARY/TABLE"):
            rows = parser.table_rows(table)
            if not any(parser.fiscal_header(row) for row in rows[:6]):
                continue
            header = []
            caption = None
            for node in list(table.itersiblings(preceding=True))[:7]:
                if node.tag in {"PGBRK", "SPAN"}:
                    continue
                if node.tag == "TABLE" and any(parser.fiscal_header(r) for r in parser.table_rows(node)[:6]):
                    break
                content = parser.cell_text(node)
                if len(content) > 1200:
                    break
                if parser.DATES.search(content) or parser.statement_unit(content):
                    header.insert(0, content)
                caption = INCOME_CAPTION.match(parser.SECTION_NUMBER.sub("", parser.compact(content)))
                if caption and parser.DATES.search(" ".join(header)):
                    break
            if caption is None:
                continue
            qualifier, kind = caption.groups()
            scope = "CFS" if qualifier == "연결" or section_title.startswith("연결") else "OFS"
            if attached_scope is not None:
                if qualifier and scope != attached_scope:
                    continue
                scope = attached_scope
            audit.scopes.add(scope)
            yield from read_statement(table, "\n".join(header), scope, kind, end, member, parser, audit)


def proof_of_operating_definition(facts, roots, parser, *, by_fact=False):
    """Check the 2012 definition against the printed gross-profit and SG&A rows."""
    locators = {(f.statement.split(":")[0], int(f.statement.split(":")[-1]))
                for f in facts if f.metric == "operating_income"}
    tables = {(member, table.sourceline): table for member, root in roots.items()
              for table in root.iter("TABLE") if (member, table.sourceline) in locators}
    proofs = {}
    for fact in facts:
        if fact.metric != "operating_income":
            continue
        member, _, line = fact.statement.split(":")
        table = tables.get((member, int(line)))
        unit = parser.statement_unit(f"단위:{fact.source_unit}")
        if table is None or unit is None:
            continue
        labels = {}
        for row, positions in zip(parser.table_rows(table), parser.header_cells(parser.table_rows(table))):
            if len(row) > 1:
                label = parser.normalized_label(parser.cell_text(row[0]))
                labels.setdefault(label, []).append(positions)
        expected = parser.normalized_label(fact.account_name)
        gross = [row for label, rows in labels.items()
                 if re.fullmatch(r"매출총(?:이익|손실|손익)(?:\((?:이익|손실)\))?", label) for row in rows]
        expense = [row for label, rows in labels.items()
                   if label in {"판매비와관리비", "판매비및관리비", "판매비및일반관리비", "판매비와일반관리비",
                                "판매관리비", "판매비와관리비합계"} for row in rows]
        operating = labels.get(expected, [])
        if len(gross) != 1 or len(expense) != 1 or len(operating) != 1:
            continue
        scale = Decimal(unit[1])
        evidence = []
        for column, cell in operating[0].items():
            actual = parser.document_amount(cell)
            if actual is None or column == 0 or actual * scale != fact.amount:
                continue
            if column not in gross[0] or column not in expense[0]:
                evidence.append(False)
                continue
            left, right = (parser.document_amount(row[0][column]) for row in (gross, expense))
            evidence.append(left is not None and right is not None and
                            abs((left - right) * scale - fact.amount) <= scale)
        if evidence and all(evidence):
            proofs[fact if by_fact else fact.reference] = f"{fact.statement}:매출총이익-판매비와관리비"
    return proofs


def load_attachment(archive, member, corp, end, parser):
    suffix = re.search(r"_(0076[01])\.xml$", member)
    if suffix is None:
        return None
    root = parser.xml(archive.read(member), recover=True)
    if root is None or dated_cover(root, "PERIODTO") != end:
        return None
    companies = set(root.xpath("./COMPANY-NAME/@AREGCIK | ./DOCUMENT-HEADER/COMPANY-NAME/@AREGCIK"))
    document_type = root.xpath("string((./DOCUMENT-NAME | ./DOCUMENT-HEADER/DOCUMENT-NAME)/@ACODE)")
    if companies != {corp} or document_type != suffix[1]:
        return None
    return root, "CFS" if suffix[1] == "00761" else "OFS"


def declared_accounting_basis(path, corp, expected_end, parser):
    """Find explicit preparation statements in the same receipt and its audit attachments."""
    with zipfile.ZipFile(path) as archive:
        principal = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == f"{path.stem}.xml"]
        if len(principal) != 1:
            return []
        original = parser.xml(archive.read(principal[0]), recover=True)
        if original is None or dated_cover(original, "PERIODTO") != expected_end:
            return []
        sources = [(principal[0], original, None)]
        for member in archive.namelist():
            resource = load_attachment(archive, member, corp, expected_end, parser)
            if resource:
                sources.append((member, *resource))
    return statement_basis_declarations(sources, parser)


def statement_basis_declarations(sources, parser):
    """Extract explicit preparation claims from verified filing and audit statement trees."""
    found = {}
    for member, root, attachment_scope in sources:
        sections = root.xpath(".//SECTION-1|.//SECTION-2")
        for section in sections:
            title = parser.compact(section.findtext("TITLE") or "")
            if not re.search(r"재무에관한사항|재무제표|감사인의감사의견|외부감사인의감사보고서|부속명세서", title):
                continue
            outcome = "작성|공정하게표시"
            if attachment_scope and re.search(r"감사인의감사의견|외부감사인의감사보고서", title):
                outcome += "|적정하게표시"
            for node in section.xpath(".//P[not(.//P) and not(.//TABLE)]|.//TD[not(.//P) and not(.//TABLE)]"):
                value = parser.compact(parser.cell_text(node))
                if len(value) > 2500 or "재무제표" not in value:
                    continue
                for wording in DECLARED_BASIS.finditer(value):
                    before = value[max(0, wording.start() - 65):wording.start()]
                    after = value[wording.end():wording.end() + 110]
                    action = DECLARED_ACTION.match(after)
                    matches = list(re.finditer(outcome, after))
                    if action is None or not matches:
                        continue
                    claim = after[:matches[-1].end() + 20]
                    if FUTURE_OR_COMPARATIVE.search(claim) or re.search(r"과거회계기준|종전회계기준", before[-22:]):
                        continue
                    if ("적정하게표시" in claim and re.search(
                        r"(?:전기|전년|전분기|비교)(?:의)?(?:연결|별도|개별)?재무제표(?:는|가|를)?$", before
                    )):
                        continue
                    if "재무제표" not in before + claim:
                        continue
                    scope_context = before[-35:] + claim
                    scope_names = set(re.findall(r"(연결|별도|개별)재무제표", scope_context))
                    body_scope = "CFS" if scope_names == {"연결"} else (
                        "OFS" if scope_names and "연결" not in scope_names else None)
                    if attachment_scope and body_scope and body_scope != attachment_scope:
                        continue
                    scope = attachment_scope or body_scope
                    basis = "K-IFRS" if wording.lastgroup == "ifrs" else "K-GAAP"
                    strength = 3 if attachment_scope else 2 if body_scope else 1
                    found.setdefault((scope, basis, strength), f"{member}:{node.sourceline}")
    return [[scope, basis, location, strength] for (scope, basis, strength), location in found.items()]


def extract_document(path, row, parser):
    receipt = row["rcept_no"]
    end = date.fromisoformat(row["period_end"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"sha256": digest, "archive_valid": False, "parser_revision": 4,
              "facts": [], "diagnostics": {}, "scopes": [], "basis_claims": []}
    attachments = {}
    try:
        with zipfile.ZipFile(path) as archive:
            result["archive_valid"] = True
            names = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == f"{receipt}.xml"]
            if len(names) != 1:
                return "document_member_unverified", result
            root = parser.xml(archive.read(names[0]), recover=True)
            if row["doc_type"] == "annual":
                for member in archive.namelist():
                    resource = load_attachment(archive, member, row["corp_code"], end, parser)
                    if resource:
                        attachments[member] = resource
    except (OSError, ValueError, zipfile.BadZipFile, etree.XMLSyntaxError):
        return "parsing_failed", result
    if root is None or root.tag != "DOCUMENT":
        return "parsing_failed", result
    companies = set(root.xpath("./COMPANY-NAME/@AREGCIK | ./DOCUMENT-HEADER/COMPANY-NAME/@AREGCIK"))
    if companies != {row["corp_code"]}:
        return "document_issuer_unverified", result
    cover_end = dated_cover(root, "PERIODTO")
    cover_start = dated_cover(root, "PERIODFROM")
    result.update(cover_start=str(cover_start) if cover_start else None,
                  cover_end=str(cover_end) if cover_end else None,
                  document_report_code=root.xpath("string((./DOCUMENT-NAME | ./DOCUMENT-HEADER/DOCUMENT-NAME)/@ACODE)") or None)
    if cover_end is None or cover_start is None or cover_start > cover_end:
        return "document_period_unverified", result
    if (cover_end.year, cover_end.month) != (end.year, end.month):
        return "document_period_unverified", result
    regular_end = cover_end == end
    end = cover_end

    audit = parser.ParserDiagnostics()
    try:
        raw = parser.statement_sections(root, names[0], end, audit)
        raw.extend(legacy_tables(root, names[0], end, parser, audit))
        raw.extend(embedded_statements(root, names[0], end, parser, audit))
        for member, (attachment, scope) in attachments.items():
            raw.extend(embedded_statements(attachment, member, end, parser, audit, scope))
    except (ValueError, OverflowError, etree.XMLSyntaxError):
        return "parsing_failed", result
    # Prefer exact values with the highest precision. Contradictory printed amounts
    # are held for review, including when the original used two statement formats.
    groups = {}
    for fact in raw:
        if fact.end == end and fact.start and fact.metric in METRICS:
            groups.setdefault(fact.key, {})[fact.reference] = fact
    proof = {}
    if end.year == 2012:
        proof = proof_of_operating_definition(
            [fact for sources in groups.values() for fact in sources.values()],
            {names[0]: root, **{n: value[0] for n, value in attachments.items()}}, parser)
    for sources in groups.values():
        rows = list(sources.values())
        best = min(rows, key=lambda f: (f.precision_unit, f.reference))
        agrees = all(abs(best.amount - f.amount) <= max(best.precision_unit, f.precision_unit) / Decimal(2)
                     for f in rows)
        for fact in rows:
            item = {k: str(v) if isinstance(v, (Decimal, date)) else v for k, v in asdict(fact).items()}
            result["facts"].append(item | {
                "verification_status": "conflicting_original_values" if not agrees
                else "verified" if fact == best else "matching_original_value",
                "operating_definition_proof": proof.get(fact.reference),
            })
    result.update(diagnostics=dict(audit.reasons), scopes=sorted(audit.scopes),
                  cfs_absence=sorted(audit.cfs_absence_evidence),
                  basis_claims=basis_claims(root, parser))
    if not regular_end:
        return "document_period_unverified", result
    return ("parsed" if groups else "account_not_disclosed" if audit.statement_currencies else "parsing_failed"), result
