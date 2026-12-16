"""Read-only investigation of STEP 14's unresolved statement-parser pairs."""

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import date
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

from lxml import etree
import pandas as pd

from src.preprocessing import cfs_preparation as cp, cfs_preparation_evidence as evidence, filing_facts as ff
from src.preprocessing.final_missing import standard_duration
from src.preprocessing.research_residual_parser import extended_labels

KEY = ["rcept_no", "metric"]
COMPONENTS = {ff.INCOME: (ff.TOTAL_INCOME, ff.NCI_INCOME), ff.EQUITY: (ff.TOTAL_EQUITY, ff.NCI_EQUITY)}
GROUP = re.compile(r"^(?:제?\d+(?:\([당전]+\))?기|[12]\d{3}년(?:도)?|당기|전기|전전기|당분기|전분기|당반기|전반기)")
FISCAL_NUMBER = re.compile(r"제(\d+)(?:\([당전]+\))?기")
HTML_SPACING = re.compile(r"(?<=\d) (?=\d)")
NOISE = re.compile(r"목차|재무제표(?:에대한)?주석")


def unresolved_pairs(pairs, candidates):
    notes = candidates.loc[candidates.note.str.startswith("statement_", na=False), KEY + ["note"]]
    missing = pairs.loc[pairs.receipt_cfs_status.eq(cp.CONFIRMED_PRESENT)
                        & pairs.pair_status.eq(cp.PARSER_ISSUE) & ~pairs.recovered, KEY]
    return missing.merge(notes, on=KEY, validate="one_to_one")


def source_statements(root):
    """Search explicit consolidated primary-statement headings, including XML TITLE elements."""
    kind = None
    for block in evidence._blocks(root):
        rows = ff.table_rows(block) if block.tag == "TABLE" else []
        first = ff.cell_text(rows[0][0]) if rows and len(rows[0]) else (
            ff.cell_text(block) if block.tag != "TABLE" else "")
        title = ff.compact(first)
        heading = evidence.STRICT_HEADING.fullmatch(title) if len(title) <= 100 else None
        if block.tag == "TITLE" or NOISE.search(title) or (
            "재무제표" in title and block.tag == "P" and len(title) < 45
        ):
            kind = None
        if heading and not any(
            NOISE.search(ff.compact(ff.cell_text(parent.find("TITLE"))))
            for parent in block.iterancestors()
            if parent.tag.startswith("SECTION") and parent.find("TITLE") is not None
        ):
            kind = heading["kind"]
            caption = [first]
            heading_line = block.sourceline
            heading_tag = block.tag
        if not kind:
            continue
        if rows and len(rows) > 7 and evidence._numeric_cells(block) >= 3:
            # The first financial-looking table after this heading is the only eligible table.
            yield kind, block, caption, heading_line, heading_tag
            kind = None
        elif rows:
            caption.extend(" ".join(ff.cell_text(cell) for cell in row) for row in rows)
        elif block.tag == "P" and not heading:
            caption.append(first)


def select_current(table, caption, kind, report_code, report_end):
    """Identify one current column group using the source's dated captions and headers."""
    rows = ff.table_rows(table)
    header = [HTML_SPACING.sub("", line) for line in caption]
    # A table may carry the period caption or unit on a separate full-width row.
    header.extend(ff.cell_text(row[0]) for row in rows[:6] if len(row) == 1)
    unit = ff.statement_unit("\n".join(header + [table.get("UNIT", "")]))
    if unit is None:
        return "currency_or_unit_unrecognized", None
    metric = ff.EQUITY if kind in evidence.BALANCE_KINDS else ff.INCOME
    lines = []
    for raw in header:
        try:
            dates = tuple(date(*map(int, hit.groups())) for hit in ff.DATES.finditer(raw))
        except ValueError:
            return "period_mismatch", None
        if not dates:
            continue
        if (metric == ff.EQUITY and len(dates) != 1) or (metric != ff.EQUITY and len(dates) != 2):
            return "period_mismatch", None
        number = FISCAL_NUMBER.search(ff.compact(raw))
        period = (None if metric == ff.EQUITY else dates[0], dates[-1], number[1] if number else None)
        if period not in lines:
            lines.append(period)
    if not lines or lines[0][1] != report_end:
        return "period_mismatch", None
    period_groups = defaultdict(list)
    for start, end, number in lines:
        period_groups[end].append((start, number))
    current = [(start, number) for start, number in period_groups[report_end]
               if standard_duration(report_code, metric, start, report_end)]
    if len(current) != 1:
        return "nonstandard_or_ambiguous_duration", None
    start, number = current[0]
    matrix = list(ff.header_cells(rows[:6]))
    for row_index, columns in enumerate(matrix):
        groups = [cell for cell in dict.fromkeys(columns.values()) if GROUP.match(ff.compact(ff.cell_text(cell)))]
        if len(groups) != len(period_groups):
            continue
        group = groups[0]
        name = ff.compact(ff.cell_text(group))
        group_number = FISCAL_NUMBER.search(name)
        # Require a positive link between the printed date and the printed amount heading.
        if not ((number and group_number and number == group_number[1])
                or (not group_number and name.startswith(("당", str(report_end.year))))):
            continue
        if group_number and "전" in name:
            continue
        positions = [index for index, cell in columns.items() if cell is group]
        if len(period_groups[report_end]) > 1:
            subheader = matrix[row_index + 1] if row_index + 1 < len(matrix) else {}
            months = evidence._expected_months(report_code)
            labels = {f"{months}개월", "누적"}
            positions = [index for index in positions
                         if index in subheader and ff.compact(ff.cell_text(subheader[index])) in labels]
        elif row_index + 1 < len(matrix):
            # Multiple named amount subcolumns cannot be collapsed into one without explicit dates.
            subcells = {ff.compact(ff.cell_text(matrix[row_index + 1][i]))
                        for i in positions if i in matrix[row_index + 1] and matrix[row_index + 1][i] is not group}
            if len(subcells & {"3개월", "6개월", "9개월", "누적", "당분기", "분기"}) > 1:
                continue
        if positions:
            return "grouped_amount_columns" if len(positions) > 1 else "single_amount_column", (
                row_index, positions, start, unit, " | ".join(line for line in header if ff.DATES.search(line)
                                                              or ff.statement_unit(line)),
            )
    return "quarter_ytd_header_unrecognized", None


def projected_facts(table, kind, selection, name, report_end):
    """Pass the original label and one explicit amount per row to the existing account mapper."""
    index, positions, start, unit, _ = selection
    selected = etree.Element("TABLE")
    head_row = etree.SubElement(selected, "TR")
    etree.SubElement(head_row, "TD").text = "과목"
    etree.SubElement(head_row, "TD").text = "당기"
    rows = ff.table_rows(table)
    for row_number, (row, columns) in enumerate(zip(rows, ff.header_cells(rows))):
        if row_number <= index or len(row) < 2 or ff.DATES.search(ff.cell_text(row[0])):
            continue
        group = [cell for cell in dict.fromkeys(columns.get(i) for i in positions) if cell is not None]
        amounts = [cell for cell in group if ff.document_amount(cell) is not None]
        # Keep attribution headings even when they have no amount. A grouped amount can
        # contribute a value only when all its other cells are visual spacers or dash markers.
        verified_cell = (
            len(amounts) == 1 and amounts[0] is not row[0]
            and all(ff.cell_text(cell) in {"", "-", "–", "—"} for cell in group if cell is not amounts[0])
        )
        clone = etree.SubElement(selected, "TR")
        label = deepcopy(row[0])
        amount = deepcopy(amounts[0]) if verified_cell else etree.Element("TD")
        for cell in (label, amount):
            for attr in ("ROWSPAN", "COLSPAN"):
                cell.attrib.pop(attr, None)
            clone.append(cell)
    header = f"{start} {report_end}" if start else str(report_end)
    header += f"\n(단위: {unit[2]})"
    with extended_labels(set()):
        return list(ff.statement_facts(
            selected, header, "CFS", kind, report_end, name, ff.ParserDiagnostics(), True,
            original_line=table.sourceline,
        ))


def comparable(fact, peer):
    return (fact.start, fact.end, fact.currency) == (peer.start, peer.end, peer.currency)


def has_ambiguous_loss(fact):
    label = ff.compact(fact.account_name or "")
    return "손실" in label and "이익" not in label


def corroboration(fact, doc_facts, xbrl_facts):
    """Accept only an independent match or an explicit same-table parent/NCI/total identity."""
    peers = [peer for peer in xbrl_facts if peer.metric == fact.metric and comparable(fact, peer)]
    if peers:
        if all(evidence._equal(fact, peer) for peer in peers):
            return "xbrl_match", peers[0].reference, {}
        return "conflict_doc_xbrl", "", {}
    second = [peer for peer in doc_facts if peer.metric == fact.metric and comparable(fact, peer)
              and peer.statement != fact.statement and not has_ambiguous_loss(peer) and evidence._equal(fact, peer)]
    if second:
        return "second_statement_match", second[0].reference, {}
    if fact.metric in COMPONENTS:
        components = [[peer for peer in doc_facts if peer.statement == fact.statement and peer.metric == metric
                       and comparable(fact, peer) and not has_ambiguous_loss(peer)] for metric in COMPONENTS[fact.metric]]
        if all(len({peer.amount for peer in group}) == 1 for group in components):
            total, nci = [group[0] for group in components]
            if abs(fact.amount + nci.amount - total.amount) <= evidence._tolerance(fact, nci, total):
                return "identity", f"{total.reference} | {nci.reference}", {
                    "reported_total": str(total.amount), "reported_nci": str(nci.amount),
                    "identity_tolerance": str(evidence._tolerance(fact, nci, total)),
                }
    return "uncorroborated", "", {}


def investigate_receipt(row, notes, roots):
    paths = evidence.archive_paths(row.rcept_no, roots)
    report_end = row.report_period_end.date()
    statements, facts, xbrl = defaultdict(list), [], []
    archive_status = "no_document_archive"
    if paths["document"]:
        try:
            for name, _, root in evidence._document_members(paths["document"], row.rcept_no):
                for kind, table, caption, line, tag in source_statements(root):
                    reason, selection = select_current(table, caption, kind, row.report_code, report_end)
                    location = f"{name}:L{line} / table L{table.sourceline}"
                    layout = f"{reason}|title_element" if tag == "TITLE" else reason
                    balance = kind in evidence.BALANCE_KINDS
                    statements[balance].append((layout, location, selection[-1] if selection else " | ".join(caption)))
                    if selection:
                        for fact in projected_facts(table, kind, selection, name, report_end):
                            facts.append((fact, location, layout, selection[-1]))
            archive_status = "no_explicit_consolidated_primary_table"
        except (OSError, BadZipFile, ValueError, etree.LxmlError) as exc:
            return [{"rcept_no": row.rcept_no, "metric": m, "checkpoint_note": note, "probe_status": "document_read_error",
                     "layout": type(exc).__name__} for m, note in notes]
    if facts and paths["xbrl"]:
        try:
            xbrl = evidence._xbrl_cfs_facts(paths["xbrl"], report_end)
        except (OSError, BadZipFile, ValueError, etree.LxmlError):
            xbrl = None
    all_facts = [entry[0] for entry in facts]
    results = []
    for metric, note in notes:
        result = {"rcept_no": row.rcept_no, "metric": metric, "checkpoint_note": note}
        hits = [entry for entry in facts if entry[0].metric == metric]
        matching = statements[metric == ff.EQUITY]
        if not hits:
            if matching:
                layout, location, caption = matching[0]
                result.update(probe_status="no_supported_current_account", source_location=location,
                              layout=";".join(sorted({item[0] for item in matching})), source_caption=caption)
            else:
                result.update(probe_status=archive_status)
        elif len({(f.start, f.currency, f.amount) for f, _, _, _ in hits}) != 1:
            result.update(probe_status="document_values_conflict", source_location=" | ".join(h[1] for h in hits))
        else:
            usable = [entry for entry in hits if not has_ambiguous_loss(entry[0])]
            if not usable or xbrl is None:
                result.update(probe_status="loss_sign_unverified" if not usable else "xbrl_unreadable",
                              source_location=hits[0][1])
            else:
                matches = [(entry, *corroboration(entry[0], all_facts, xbrl)) for entry in usable]
                if any(status == "conflict_doc_xbrl" for _, status, _, _ in matches):
                    result.update(probe_status="conflict_doc_xbrl", source_location=hits[0][1])
                else:
                    entry, status, peer, validation_detail = next((m for m in matches if m[1] in cp.VALIDATED), matches[0])
                    fact, location, layout, caption = entry
                    result.update(probe_status=status, source_location=location, layout=layout, source_caption=caption,
                                  source_reference=fact.reference, label=fact.account_name, source_unit=fact.source_unit,
                                  start=fact.start, end=fact.end, currency=fact.currency, corroborating_reference=peer)
                    # The detailed audit records amounts with corroboration only.
                    if status in cp.VALIDATED:
                        result.update(corroborated_amount=str(fact.amount), **validation_detail)
        results.append(result)
    return results


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=cp.OUTPUT)
    parser.add_argument("--tables", type=Path, default=cp.TABLES)
    args = parser.parse_args(argv)
    pairs = pd.read_parquet(args.input / "cfs_preparation_pairs.parquet")
    candidates = pd.read_parquet(args.input / "cfs_parser_recovery_candidates.parquet")
    queue = pd.read_parquet(args.input / "cfs_preparation_queue.parquet")
    targets = unresolved_pairs(pairs, candidates)
    notes = {rid: list(group[["metric", "note"]].itertuples(index=False, name=None))
             for rid, group in targets.groupby("rcept_no")}
    receipts = queue[queue.rcept_no.isin(notes)]
    roots = cp.known_archive_roots()
    records = []
    for row in receipts.itertuples(index=False):
        records.extend(investigate_receipt(row, notes[row.rcept_no], roots))
    detail = pd.DataFrame(records)
    if len(detail) != len(targets) or detail.duplicated(KEY).any() or set(
        detail[KEY].itertuples(index=False, name=None)
    ) != set(targets[KEY].itertuples(index=False, name=None)):
        raise ValueError("Parser investigation population disagrees with saved STEP 14 results")
    detail["decision_date"] = detail.rcept_no.map(receipts.set_index("rcept_no").available_date)
    detail["source_rcept_no"] = detail.rcept_no
    detail["report_period_end"] = detail.rcept_no.map(receipts.set_index("rcept_no").report_period_end)
    detail["source_publication_date"] = detail.decision_date
    if detail.decision_date.isna().any():
        raise ValueError("Missing original decision date in parser investigation")
    detail["checkpoint_reason"] = detail.checkpoint_note.str.split(":", n=1).str[0]
    summary = detail.groupby(["checkpoint_reason", "checkpoint_note", "probe_status"], as_index=False).agg(
        receipts=("rcept_no", "nunique"), pairs=("metric", "size"),
    )
    cp.write(detail, args.tables / "cfs_statement_investigation.csv")
    cp.write(summary, args.tables / "cfs_statement_investigation_summary.csv")
    print(detail.groupby(["checkpoint_reason", "probe_status"]).agg(
        receipts=("rcept_no", "nunique"), pairs=("metric", "size"),
    ).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
