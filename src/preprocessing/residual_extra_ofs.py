"""Targeted original-receipt OFS re-extraction and filing-date checks."""

from collections import defaultdict
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

from lxml import etree
import pandas as pd

from src.preprocessing import cfs_preparation as cp, cfs_preparation_evidence as ev, filing_facts as ff
from src.preprocessing import cfs_statement_investigation as statement
from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_repair import REPORT_TITLE
from src.preprocessing.final_cfs_recovery import ARCHIVE_ERRORS, read_xbrl, sha
from src.preprocessing.final_missing import standard_duration
from src.preprocessing.ofs_original_replay import ArchivedFact, index_archives, _loss_only_document
from src.preprocessing.ofs_source import LEGACY_OFS_METRIC, OFS_METRIC, RECEIPT_DATES, RECEIPT_META, _known_receipts
from src.preprocessing.research_residual_parser import extended_labels

KEY = ["rcept_no", "metric"]
ROOT = Path(__file__).resolve().parents[2]
LIST_DIRECTORIES = (ROOT / "data/raw/dart_disclosure/list", ROOT / "data/raw/dart/_raw")
OFS_SCOPE = {"별도", "개별"}
REPORT_KIND = {"11011": "사업", "11012": "반기", "11013": "분기", "11014": "분기"}
ACTIONS = ["rcept_no", "metric", "ofs_metric", "result", "missing_source_kinds", "official_date_reference"]
OVERLAY = KEY + [
    "ofs_metric", "corp_code", "ticker", "report_code", "report_period_end", "start", "end", "duration",
    "amount", "currency", "unit_multiplier", "precision_unit", "reported_unit", "account_name", "fs_div",
    "financial_statement_scope", "period_role", "source_rcept_no", "publication_date", "source_available_date",
    "source_type", "source_reference", "source_path", "source_sha256", "corroborating_reference", "validation",
    "official_date_reference",
]


def _relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def cached_filing_dates(receipts, list_directories=None):
    """Match bounded local OpenDART list records by exact receipt number."""
    dirs = LIST_DIRECTORIES if list_directories is None else list_directories
    if receipts.empty:
        return {}
    keys = set(receipts.rcept_no)
    corporations = set(receipts.corp_code)
    dates = set(receipts.receipt_date.dropna().dt.strftime("%Y%m%d")) | {key[:8] for key in keys}
    paths = set()
    for folder in map(Path, dirs):
        for path in folder.glob("*_ALL.json"):
            m = re.fullmatch(r"(\d{8})_(\d{8})_ALL", path.stem)
            if m and any(m[1] <= d <= m[2] for d in dates):
                paths.add(path)
        for corp in corporations:
            paths.update(folder.glob(f"list.json__*corp_code={corp}&*.json"))
    found = defaultdict(dict)
    for path in sorted(paths):
        try:
            payload = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            payload = payload.get("list", []) if payload.get("status") == "000" else []
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict) or item.get("rcept_no") not in keys:
                continue
            identity = tuple(str(item.get(field, "")) for field in
                             ("corp_code", "stock_code", "rcept_dt", "report_nm"))
            found[item["rcept_no"]].setdefault(identity, _relative(path))
    return found


def confirmed_dates(receipts, sessions, list_directories=None):
    """Resolve delayed filing dates only when the original official listing proves the saved PIT window."""
    checked = _known_receipts(receipts, sessions)
    checked["official_date_reference"] = ""
    review = checked.loc[~checked.timing_verified]
    evidence = cached_filing_dates(review, list_directories)
    expected_available = next_session(checked.receipt_date, sessions)
    for index, row in review.iterrows():
        choices = evidence.get(row.rcept_no, {})
        if len(choices) != 1 or pd.isna(row.report_period_end):
            continue
        (corp, ticker, filed, title), reference = next(iter(choices.items()))
        match = REPORT_TITLE.match(title)
        date = pd.to_datetime(filed, format="%Y%m%d", errors="coerce")
        if (not re.fullmatch(r"\d{14}", row.rcept_no) or not match or pd.isna(date)
                or date != row.receipt_date or not row.report_period_end < date < row.available_date
                or filed < row.rcept_no[:8] or expected_available.loc[index] != row.available_date
                or (corp, ticker) != (row.corp_code, row.ticker)
                or match[1] != REPORT_KIND.get(str(row.report_code))
                or (int(match[2]), int(match[3])) != (row.report_period_end.year, row.report_period_end.month)):
            continue
        checked.loc[index, ["timing_verified", "official_date_reference"]] = [True, reference]
    return checked


def _explicit_ofs_tables(root):
    """Yield narrowly scoped primary OFS tables with nonstandard column layouts."""
    heading = None
    blocked = False
    active_section = None
    for block in ev._blocks(root):
        rows = ff.table_rows(block) if block.tag == "TABLE" else []
        first = ff.cell_text(rows[0][0]) if rows and len(rows[0]) else (
            ff.cell_text(block) if block.tag != "TABLE" else "")
        title = ff.SECTION_NUMBER.sub("", ff.compact(first))
        sections = [(parent, ff.SECTION_NUMBER.sub("", ff.compact(ff.cell_text(parent.find("TITLE")))))
                    for parent in block.iterancestors()
                    if parent.tag.startswith("SECTION") and parent.find("TITLE") is not None]
        section = sections[0][0] if sections else None
        if section is not active_section:
            heading = None
            blocked = False
            active_section = section
        if block.tag == "TITLE" or statement.NOISE.search(title):
            heading = None
        if re.fullmatch(r"[<(\[]?(?:원화환산(?:기준)?|원화기준|환산재무제표|참고용환산재무제표)[:>\])]*", title):
            blocked = True
            heading = None
        if blocked:
            continue
        match = ff.TITLES.fullmatch(title.removeprefix("요약")) if len(title) < 110 else None
        if match:
            qualifier = match[1] or match[3]
            kind = match[2]
            scope_section = next((section_scope for _, label in sections if (
                section_scope := ff.SECTION_TITLE.fullmatch(label)
            )), None)
            section_is_ofs = scope_section is not None and "연결" not in scope_section.groups()
            statement_is_ofs = qualifier in OFS_SCOPE or qualifier is None and section_is_ofs
            contradictory = (match[1] and match[3] and match[1] != match[3]
                             or scope_section is not None and not section_is_ofs)
            if (statement_is_ofs and not contradictory
                    and kind in {"재무상태표", "대차대조표", "포괄손익계산서", "손익계산서"}
                    and not any(statement.NOISE.search(label) for _, label in sections)):
                heading = (kind, [first])
            else:
                heading = None
        if heading is None:
            continue
        if rows and len(rows) > 7 and ev._numeric_cells(block) >= 3:
            yield heading[0], block, heading[1]
            heading = None
        elif rows:
            heading[1].extend(" ".join(ff.cell_text(cell) for cell in row) for row in rows)
        elif block.tag == "P" and not match:
            heading[1].append(first)


def _project_ofs(table, kind, selection, name, report_end, diagnostic):
    """Send the one proven current column to the existing OFS amount/account parser."""
    index, positions, start, unit, _ = selection
    projected = etree.Element("TABLE")
    head = etree.SubElement(projected, "TR")
    etree.SubElement(head, "TD").text = "과목"
    etree.SubElement(head, "TD").text = "당기"
    rows = ff.table_rows(table)
    for number, (row, columns) in enumerate(zip(rows, ff.header_cells(rows))):
        if number <= index or len(row) < 2 or ff.DATES.search(ff.cell_text(row[0])):
            continue
        group = [cell for cell in dict.fromkeys(columns.get(i) for i in positions) if cell is not None]
        amounts = [cell for cell in group if ff.document_amount(cell) is not None]
        if (len(amounts) != 1 or amounts[0] is row[0]
                or any(ff.cell_text(cell) not in {"", "-", "–", "—"} for cell in group if cell is not amounts[0])):
            continue
        values = etree.SubElement(projected, "TR")
        for cell in (row[0], amounts[0]):
            copy = deepcopy(cell)
            for attr in ("ROWSPAN", "COLSPAN"):
                copy.attrib.pop(attr, None)
            values.append(copy)
    header = (f"{start} {report_end}" if start else str(report_end)) + f"\n(단위: {unit[2]})"
    return list(ff.statement_facts(
        projected, header, "OFS", kind, report_end, name, diagnostic, False, original_line=table.sourceline,
    ))


def document_facts(path, row):
    end = row.report_period_end.date()
    diagnostic = ff.ParserDiagnostics()
    pattern = re.compile(rf"{row.rcept_no}(?:_\d+)?\.xml", re.IGNORECASE)
    facts = []
    with extended_labels(set()):
        for name, _, root in ev._document_members(path, row.rcept_no):
            if not pattern.fullmatch(Path(name).name):
                continue
            facts.extend(ff.statement_sections(root, name, end, diagnostic))
            for kind, table, caption in _explicit_ofs_tables(root):
                _, selected = statement.select_current(table, caption, kind, row.report_code, end)
                if selected:
                    facts.extend(_project_ofs(table, kind, selected, name, end, diagnostic))
    return facts


def _duration(report_code, legacy_metric, start, end):
    if standard_duration(report_code, legacy_metric, start, end):
        if legacy_metric == ff.EQUITY:
            return "instant"
        return {"11011": "annual", "11013": "quarter_and_ytd"}.get(str(report_code), "ytd")
    if str(report_code) in {"11012", "11014", "11011"} and legacy_metric != ff.EQUITY:
        if pd.notna(start) and pd.Timestamp(start) == pd.Timestamp(end) - pd.offsets.MonthBegin(3):
            return "quarter"
    return ""


def _source_index(row, copies):
    archive = defaultdict(list)
    broken = set()
    for kind, paths in copies.items():
        digests = set()
        for path in paths:
            try:
                digest = sha(path)
                if digest in digests:
                    continue
                digests.add(digest)
                facts = read_xbrl(path, row) if kind == "xbrl" else document_facts(path, row)
                for fact in facts:
                    if fact.fs_div == "OFS" and fact.metric in OFS_METRIC and fact.end == row.report_period_end.date():
                        archive[OFS_METRIC[fact.metric]].append(ArchivedFact(fact, path, kind, digest))
            except ARCHIVE_ERRORS:
                broken.add(kind)
    return archive, broken


def _snapshot_amounts(records, row):
    amounts = defaultdict(set)
    checked = set()
    references = {}
    for old in records:
        start, end = pd.to_datetime(old.start), pd.to_datetime(old.end)
        if (old.fs_div != "OFS" or old.period_role != "current" or end != row.report_period_end
                or old.corp_code != row.corp_code or old.ticker != row.ticker
                or pd.to_datetime(old.receipt_date) != row.receipt_date
                or pd.to_datetime(old.available_date) != row.available_date
                or old.source_type not in {"xbrl", "document"}
                or pd.isna(old.source_reference) or not old.source_reference):
            continue
        try:
            value = Decimal(str(old.amount))
        except InvalidOperation:
            continue
        if value.is_finite():
            key = (start.date() if pd.notna(start) else None, end.date(), old.currency)
            amounts[key].add(value)
            references.setdefault(key, old.source_reference)
            if getattr(old, "verification_complete", False) is True:
                checked.add(key)
    return amounts, checked, references


def _adjudicate(target, row, hits, previous):
    valid = defaultdict(list)
    for item in hits:
        fact = item.fact
        factor = ev._scale(fact)
        if (factor is not None and factor > 0 and fact.precision_unit > 0
                and _duration(row.report_code, target.metric, fact.start, fact.end)
                and re.fullmatch("[A-Z]{3}", fact.currency) and not _loss_only_document(fact)):
            valid[(fact.start, fact.end, fact.currency)].append(item)
    if not valid:
        return None, "source_account_unextracted" if not hits else "period_unit_or_sign_unverified"

    old, checked, references = _snapshot_amounts(previous, row)
    if any(len({m.fact.amount for m in known} | old.get(key, set())) > 1 for key, known in valid.items()):
        return None, "original_amount_conflict"
    if set(old) - set(valid):
        return None, "some_original_contexts_not_reparsed"
    if len({key[2] for key in valid}) != 1:
        return None, "original_currency_conflict"

    options = []
    for key, matches in valid.items():
        chosen = min(matches, key=lambda m: (m.fact.precision_unit, m.kind, m.fact.reference))
        peer = next((item.fact.reference for item in matches if item.kind != chosen.kind), "")
        same_snapshot = old.get(key, set()) == {chosen.fact.amount}
        if peer or same_snapshot:
            if not peer:
                peer = references[key]
            method = "same_receipt_xml_xbrl_match" if len({item.kind for item in matches}) == 2 else "same_receipt_snapshot_replay"
            duration = _duration(row.report_code, target.metric, chosen.fact.start, chosen.fact.end)
            options.append((key, chosen, peer, method, duration))
    if not options:
        return None, "original_account_not_corroborated"
    if set(old) - {option[0] for option in options}:
        return None, "some_original_contexts_not_corroborated"
    fresh = [option for option in options if option[0] not in checked]
    if not fresh:
        return None, "existing_verified_original_unchanged"
    _, source, peer, method, duration = min(fresh, key=lambda option: (option[-1] == "quarter", option[1].fact.reference))
    fact = source.fact
    return {
        "rcept_no": row.rcept_no, "metric": target.metric, "ofs_metric": target.ofs_metric,
        "corp_code": row.corp_code, "ticker": row.ticker, "report_code": row.report_code,
        "report_period_end": row.report_period_end, "start": fact.start, "end": fact.end, "duration": duration,
        "amount": str(fact.amount), "currency": fact.currency, "unit_multiplier": ev._scale(fact),
        "precision_unit": str(fact.precision_unit), "reported_unit": fact.source_unit,
        "account_name": fact.account_name or fact.account_id, "fs_div": "OFS", "financial_statement_scope": "OFS",
        "period_role": "current", "source_rcept_no": row.rcept_no, "publication_date": row.receipt_date,
        "source_available_date": row.available_date, "source_type": source.kind, "source_reference": fact.reference,
        "source_path": _relative(source.path), "source_sha256": source.digest, "corroborating_reference": peer,
        "validation": method, "official_date_reference": row.official_date_reference,
    }, method


def _replay_receipt(receipt, group, copies, history):
    accepted, findings = [], []
    first = next(group.itertuples(index=False))
    eligible = bool(group.timing_verified.eq(True).any())
    archives, broken = _source_index(first, copies) if eligible and copies else ({}, set())
    missing = "|".join(kind for kind in ("document", "xbrl") if kind not in copies or kind in broken)
    for target in group.itertuples(index=False):
        details = {
            "rcept_no": receipt, "metric": target.metric, "ofs_metric": target.ofs_metric,
            "missing_source_kinds": "", "official_date_reference": target.official_date_reference,
        }
        target_period = pd.to_datetime(getattr(target, "report_period_end_target", None))
        target_corp = getattr(target, "corp_code_target", None)
        mismatch = (pd.notna(target_period) and target_period != target.report_period_end) or (
            pd.notna(target_corp) and target_corp != target.corp_code)
        target_status = getattr(target, "status", None)
        overlay = None
        if mismatch:
            result = "target_receipt_metadata_conflict"
        elif not eligible:
            result = "receipt_or_availability_unverified"
        elif pd.isna(target_status) or target_status != cp.CONFIRMED_ABSENT:
            result = "cfs_absence_not_confirmed"
        elif not copies:
            result = "archive_not_cached"
        elif broken:
            result = "original_archive_unreadable"
        else:
            overlay, result = _adjudicate(target, target, archives.get(target.ofs_metric, ()),
                                          history[(receipt, target.ofs_metric)])
        if overlay is not None:
            accepted.append(overlay)
        elif result in {"archive_not_cached", "original_archive_unreadable", "source_account_unextracted",
                        "original_account_not_corroborated", "some_original_contexts_not_reparsed",
                        "some_original_contexts_not_corroborated"}:
            details["missing_source_kinds"] = missing
        findings.append({**details, "result": result})
    return accepted, findings


def replay_ofs(targets, receipts, roots, sessions, audit_facts=None, *, list_directories=None, checkpoint=None):
    """Recheck only supplied OFS keys and return source-confirmed overlays and all findings."""
    targets = targets.copy()
    if checkpoint is not None:
        checkpoint.start_phase("OFS", targets.rcept_no.nunique())
    if not len(targets):
        if checkpoint is not None:
            checkpoint.finish_phase()
        return pd.DataFrame(columns=OVERLAY), pd.DataFrame(columns=ACTIONS)
    if "ofs_metric" not in targets:
        targets["ofs_metric"] = targets.metric.map(LEGACY_OFS_METRIC)
    if (targets.duplicated(KEY).any() or targets.ofs_metric.isna().any()
            or not targets.ofs_metric.eq(targets.metric.map(LEGACY_OFS_METRIC)).all()):
        raise ValueError("Unexpected or duplicate OFS target")
    if receipts.rcept_no.duplicated().any():
        raise ValueError("Duplicate receipt metadata")
    required = ["rcept_no", *RECEIPT_META]
    relevant = receipts.loc[receipts.rcept_no.isin(set(targets.rcept_no)), required].copy()
    verified = confirmed_dates(relevant, sessions, list_directories)
    accounts = targets.merge(verified, on="rcept_no", how="left", validate="many_to_one", suffixes=("_target", ""))
    roots_by_receipt = index_archives(roots, accounts.loc[accounts.timing_verified.eq(True), "rcept_no"])
    history = defaultdict(list)
    if audit_facts is not None and not audit_facts.empty:
        keys = set(accounts[["rcept_no", "ofs_metric"]].itertuples(index=False, name=None))
        for fact in audit_facts.itertuples(index=False):
            key = (fact.rcept_no, fact.metric)
            if key in keys:
                history[key].append(fact)

    accepted, findings = [], []
    for receipt, group in accounts.groupby("rcept_no", sort=True):
        copies = roots_by_receipt.get(receipt, {})
        def analyze():
            return _replay_receipt(receipt, group, copies, history)
        recovered, detected = analyze() if checkpoint is None else checkpoint.replay(receipt, analyze)
        accepted.extend(recovered)
        findings.extend(detected)
    if checkpoint is not None:
        checkpoint.finish_phase()
    return pd.DataFrame(accepted, columns=OVERLAY), pd.DataFrame(findings, columns=ACTIONS)
