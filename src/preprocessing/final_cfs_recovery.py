"""Targeted recovery using only official archives of the original receipt."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sqlite3
from zipfile import BadZipFile, ZipFile

from lxml import etree
import pandas as pd

from src.preprocessing import cfs_preparation as cp, cfs_preparation_evidence as ev, filing_facts as ff
from src.preprocessing import cfs_statement_investigation as investigation
from src.preprocessing.final_missing import standard_duration
from src.preprocessing.research_residual_parser import extended_labels


KEY = ["rcept_no", "metric"]
RECEIPT_COLUMNS = ["rcept_no", "corp_code", "ticker", "report_code", "report_period_end",
                   "receipt_date", "available_date"]
RECOVERY_COLUMNS = KEY + [
    "corp_code", "ticker", "report_period_end", "report_code", "amount", "currency", "start", "end",
    "unit_multiplier", "precision_unit", "account_name", "evidence_location", "source_type",
    "source_path", "source_sha256", "source_rcept_no", "source_available_date", "publication_date", "validation",
    "corroborating_reference", "reported_total", "reported_nci", "identity_tolerance", "fs_div", "period_role",
]
SCOPE_COLUMNS = ["rcept_no", "status", "previous_status", "proof", "publication_date", "source_rcept_no",
                 "source_available_date", "confidence_level"]
AUDIT_COLUMNS = KEY + ["corp_code", "previous_status", "status", "checkpoint_note",
                       "investigation_status", "result", "detail"]
SOURCE_KINDS = {"document", "xbrl"}
ARCHIVE_ERRORS = (BadZipFile, ValueError, OSError, etree.LxmlError)
CONFIRMED_PRESENT, CONFIRMED_ABSENT, UNCONFIRMED = cp.CONFIRMED_PRESENT, cp.CONFIRMED_ABSENT, cp.UNCONFIRMED
CONSOLIDATION_AXIS = "ConsolidatedAndSeparateFinancialStatementsAxis"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dated(frame, *columns):
    return frame.assign(**{column: pd.to_datetime(frame[column], format="mixed", errors="coerce")
                           for column in columns})


def receipt_timing_ok(row, sessions=None):
    received, available, period = row.receipt_date, row.available_date, row.report_period_end
    parsed_receipt = re.fullmatch(r"[0-9]{14}", row.rcept_no)
    if not (parsed_receipt and pd.notna(received) and pd.notna(available) and pd.notna(period)
            and received.strftime("%Y%m%d") == row.rcept_no[:8] and period < received < available):
        return False
    if sessions is None:
        return True
    index = sessions.searchsorted(received, side="right")
    return index < len(sessions) and sessions[index] == available


def read_document(path, row):
    """Read the same receipt's body and numbered attachments using existing statement rules."""
    matched = []
    end = row.report_period_end.date()
    member_pattern = re.compile(rf"{row.rcept_no}(?:_[0-9]+)?\.xml", re.IGNORECASE)
    diagnostic = ff.ParserDiagnostics()
    for name, _, root in ev._document_members(path, row.rcept_no):
        if not member_pattern.fullmatch(Path(name).name):
            continue
        with extended_labels(set()):
            matched.extend(ff.statement_sections(root, name, end, diagnostic, include_components=True))
        for kind, table, caption, _, _ in investigation.source_statements(root):
            _, selection = investigation.select_current(table, caption, kind, row.report_code, end)
            if selection:
                matched.extend(investigation.projected_facts(table, kind, selection, name, end))
    return [fact for fact in matched if fact.fs_div == "CFS"]


def read_xbrl(path, row):
    """Check that each fact has a unique explicit scope in the original firm's Context."""
    allowed = {}
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".xbrl")]
        if not members or len(set(members)) != len(members):
            raise ValueError("missing_or_duplicate_xbrl_instance")
        for name in members:
            root = ff.xbrl_xml(archive.read(name))
            contexts = {}
            duplicate = set()
            for context in root.findall("{*}context"):
                context_id = context.get("id")
                if context_id in contexts:
                    duplicate.add(context_id)
                dimensions = [(entry.get("dimension", "").split(":")[-1], (entry.text or "").strip().split(":")[-1])
                              for entry in context.iter("{*}explicitMember")]
                axis = [member for dim, member in dimensions if dim == CONSOLIDATION_AXIS]
                unique_axes = len({dim for dim, _ in dimensions}) == len(dimensions)
                contexts[context_id] = len(axis) == 1 and unique_axes and axis[0] in {
                    "ConsolidatedMember", "SeparateMember",
                } and context.findtext(".//{*}identifier", "").strip() == row.corp_code
            allowed[name] = {context for context, valid in contexts.items() if context and valid and context not in duplicate}
    with extended_labels(set()):
        facts = ff.xbrl_facts(path, row.corp_code, row.report_period_end.date(), include_components=True)
    return [fact for fact in facts
            if fact.reference.rsplit(":", 2)[-1] in allowed.get(fact.reference.rsplit(":", 2)[0], ())]


def fresh_evidence(row, new_kinds, archive_paths, facts, failed):
    rows = []
    end = row.report_period_end.date()
    for kind in sorted(new_kinds - failed):
        path = archive_paths[kind]
        current = [fact for fact in facts[kind] if fact.end == end]
        direct_cfs = [fact for fact in current if fact.fs_div == "CFS"]
        if direct_cfs:
            rows.append(ev._row(row.rcept_no, "original_current_cfs_fact", cp.PRESENT, "A", kind,
                                path, direct_cfs[0].reference, "original current-period consolidated statement",
                                row.available_date))
        if kind == "document":
            rows.extend(item for item in ev.document_evidence(path, row.rcept_no, row.available_date)
                        if item["source_type"] == "document"
                        and Path(item["evidence_location"].split(":L", 1)[0]).name == f"{row.rcept_no}.xml"
                        and (item["evidence_type"] in {cp.LOOSE, cp.UNPARSED, "doc_empty_cfs_section"}
                             or (item["evidence_type"] == "doc_absence_statement"
                                 and (item["evidence_text"].startswith("(section ")
                                      or (ev.ABSENCE_ANY.search(item["evidence_text"])
                                          and "전기" not in item["evidence_text"])))))
        elif any(fact.fs_div == "OFS" for fact in current):
            rows.extend(item for item in ev.xbrl_evidence(path, row.rcept_no, row.available_date)
                        if item["evidence_type"] in {"xbrl_separate_only", cp.SCOPE_AMBIGUOUS})
    return rows


def scope_decision(row, previous, old, fresh, archive_paths, new_kinds):
    """Require same-receipt dated evidence and a newly supplied decisive source."""
    if not fresh:
        return previous, None
    frame = pd.DataFrame([*old, *fresh])
    frame = dated(frame, "publication_date", "decision_date")
    frame = frame.loc[frame.source_receipt_no.eq(row.rcept_no) & frame.publication_date.notna()
                      & frame.publication_date.le(row.available_date) & frame.decision_date.eq(row.available_date)
                      & ~frame.source_type.eq("other_receipt")].copy()
    frame["fresh"] = frame.index >= len(old)
    frame["source_type"] = frame.source_type.replace({"document_attachment": "document"})
    frame["pit_usable"] = True
    frame["evidence_id"] = frame.index
    decision = cp.decide_receipt(frame, {
        "readable": True, "has_document": "document" in archive_paths, "has_xbrl": "xbrl" in archive_paths,
        "neighbors": [],
    })
    used = frame[frame.evidence_id.isin(decision["decisive_ids"])]
    status = decision["status"]
    observed = set(frame.loc[frame.fresh & frame.level.eq("A"), "direction"])
    opposite = ((previous == CONFIRMED_PRESENT and cp.ABSENT in observed)
                or (previous == CONFIRMED_ABSENT and cp.PRESENT in observed))
    if opposite:
        # Frozen scope decisions are retained, but a contradictory new source blocks new adoption.
        return previous, {"previous_status": previous, "status": previous, "conflict": True, "proof": "scope_conflict"}
    if (previous in {CONFIRMED_PRESENT, CONFIRMED_ABSENT} or status not in {CONFIRMED_PRESENT, CONFIRMED_ABSENT}
            or decision["review_status"] != "auto_confirmed"
            or not (used.fresh & used.source_type.isin(new_kinds)).any()):
        return previous, None
    proof_columns = ["evidence_type", "source_type", "source_path", "evidence_location", "evidence_text"]
    proof = json.dumps(used[proof_columns].fillna("").to_dict("records"), ensure_ascii=False)
    return status, {
        "rcept_no": row.rcept_no, "previous_status": previous, "status": status, "proof": proof,
        "publication_date": row.receipt_date.date().isoformat(), "source_rcept_no": row.rcept_no,
        "source_available_date": row.available_date.date().isoformat(), "confidence_level": decision["confidence_level"],
    }


def valid_fact(fact, row):
    return (fact.fs_div == "CFS" and fact.end == row.report_period_end.date()
            and standard_duration(row.report_code, fact.metric, fact.start, fact.end)
            and fact.precision_unit.is_finite() and fact.precision_unit > 0
            and fact.amount.is_finite() and re.fullmatch(r"[A-Z]{3}", fact.currency)
            and ev._scale(fact) is not None and not investigation.has_ambiguous_loss(fact))


def select_fact(metric, row, docs, xbrl, probe=None):
    """Reject disagreeing candidates, then require independent original evidence or a same-table identity."""
    doc_hits = [fact for fact in docs if fact.metric == metric]
    xbrl_hits = [fact for fact in xbrl if fact.metric == metric]
    all_hits = doc_hits + xbrl_hits
    hits = [fact for fact in all_hits if valid_fact(fact, row)]
    if not hits:
        outcome = ("loss_label_sign_unverified" if any(investigation.has_ambiguous_loss(fact) for fact in all_hits)
                   else "period_unit_or_context_unverified" if all_hits else "account_not_extracted")
        return None, outcome, {}
    if len({(fact.start, fact.end, fact.currency) for fact in hits}) != 1:
        return None, "currency_or_period_conflict", {}
    if any(not ev._equal(fact, other) for i, fact in enumerate(hits) for other in hits[i + 1:]):
        return None, "source_values_conflict", {}
    usable = set(hits)
    doc_hits = [fact for fact in doc_hits if fact in usable]
    xbrl_hits = [fact for fact in xbrl_hits if fact in usable]
    options = []
    for fact in doc_hits:
        kind, reference, details = investigation.corroboration(fact, docs, xbrl_hits)
        if kind in cp.VALIDATED:
            options.append((fact, kind, {**details, "corroborating_reference": reference}))
    for fact in xbrl_hits:
        kind, reference, details = investigation.corroboration(fact, xbrl, [])
        # Another context alone is not an independent XBRL source.
        if kind == "identity":
            options.append((fact, kind, {**details, "corroborating_reference": reference}))
    if not options:
        return None, "candidate_uncorroborated", {}
    options = [option for option in options if expected_replay(probe, option[0])]
    if not options:
        return None, "investigation_value_did_not_replay", {}
    rank = {"xbrl_match": 0, "second_statement_match": 1, "identity": 2}
    return min(options, key=lambda result: (rank[result[1]], result[0].precision_unit, result[0].reference))


def expected_replay(probe, fact):
    """A saved investigation value is released only after an exact replay of amount and context."""
    if not probe or probe.get("probe_status") not in cp.VALIDATED:
        return True
    try:
        amount = Decimal(probe["corroborated_amount"])
        expected_start = pd.Timestamp(probe["start"]).date() if probe.get("start") else None
        expected_end = pd.Timestamp(probe["end"]).date()
    except (KeyError, InvalidOperation, ValueError, TypeError):
        return False
    return (amount == fact.amount and probe.get("currency") == fact.currency and expected_start == fact.start
            and expected_end == fact.end)


def one_receipt(row, targets, prior_scope, old, new_kinds, paths, hashes, notes, probes, recheck_local=False):
    accepted, audits = [], []
    facts, failed = {"document": [], "xbrl": []}, set()
    fresh_scope = prior_scope
    update = None
    readable = bool(paths)
    if readable:
        for kind, path in paths.items():
            try:
                facts[kind] = read_document(path, row) if kind == "document" else read_xbrl(path, row)
            except ARCHIVE_ERRORS:
                failed.add(kind)
    if readable and new_kinds:
        new = fresh_evidence(row, new_kinds, paths, facts, failed)
        fresh_scope, update = scope_decision(row, prior_scope, old, new, paths, new_kinds)
    if (recheck_local and readable and not failed and update is None
            and prior_scope == UNCONFIRMED):
        # Only a newly interpreted standard-period consolidated fact can reopen a saved local hold.
        # Local rechecking never upgrades absence from weak or repeated negative signals.
        direct = {kind: [fact for fact in found if valid_fact(fact, row)]
                  for kind, found in facts.items()}
        fresh = [item for item in fresh_evidence(row, set(paths), paths, direct, failed)
                 if item["evidence_type"] == "original_current_cfs_fact"]
        fresh_scope, update = scope_decision(row, prior_scope, old, fresh, paths, set(paths))
    conflict = bool(update and update.get("conflict"))
    if conflict:
        update = None
    for metric in targets:
        key = (row.rcept_no, metric)
        status, details = None, {}
        fact = None
        probe = probes.get(key, {})
        if conflict:
            status = "new_scope_evidence_conflicts_with_frozen_decision"
        elif fresh_scope != CONFIRMED_PRESENT:
            status = "scope_not_confirmed_cfs"
        elif not readable or failed:
            status = "source_archive_unreadable" if failed else "source_archive_unavailable"
        else:
            fact, status, details = select_fact(metric, row, facts["document"], facts["xbrl"], probe)
        if fact is not None:
            record = {
                "rcept_no": row.rcept_no, "metric": metric, "corp_code": row.corp_code, "ticker": row.ticker,
                "report_period_end": str(fact.end), "report_code": row.report_code, "amount": str(fact.amount),
                "currency": fact.currency, "start": str(fact.start) if fact.start else None, "end": str(fact.end),
                "unit_multiplier": ev._scale(fact), "precision_unit": str(fact.precision_unit),
                "account_name": fact.account_name or fact.account_id, "evidence_location": fact.reference,
                "source_type": fact.source, "source_path": str(paths[fact.source]), "source_sha256": hashes[fact.source],
                "source_rcept_no": row.rcept_no, "source_available_date": row.available_date.date().isoformat(),
                "publication_date": row.receipt_date.date().isoformat(),
                "validation": status, "fs_div": "CFS", "period_role": "current", **details,
            }
            accepted.append(record)
        audits.append({
            "rcept_no": row.rcept_no, "metric": metric, "corp_code": row.corp_code, "previous_status": prior_scope,
            "status": fresh_scope, "checkpoint_note": notes.get(key, ""),
            "investigation_status": probe.get("probe_status", ""),
            "result": f"recovered_{status}" if fact is not None else status,
            "detail": "|".join(sorted(failed)),
        })
    return accepted, update, audits


def source_manifest(frame):
    """Verify that an archive manifest names original receipt-specific local files and bytes."""
    records = defaultdict(dict)
    if frame is None:
        return records
    for row in frame.itertuples(index=False):
        path = Path(row.archive_path)
        if (row.source_kind not in SOURCE_KINDS or path.name.lower() != f"{row.rcept_no}.zip"
                or not path.is_file() or sha(path) != row.sha256):
            raise ValueError(f"Invalid archive in new collection manifest for {row.rcept_no}")
        if row.source_kind in records[row.rcept_no]:
            raise ValueError(f"Duplicate new archive for {row.rcept_no} / {row.source_kind}")
        records[row.rcept_no][row.source_kind] = path
    return records


def _cached_replay(connection, receipt, signature, run):
    if connection is None:
        return run()
    cached = connection.execute("SELECT payload FROM replay WHERE receipt=? AND signature=?",
                                (receipt, signature)).fetchone()
    if cached:
        return json.loads(cached[0])
    result = run()
    with connection:
        connection.execute("INSERT OR REPLACE INTO replay VALUES (?, ?, ?)",
                           (receipt, signature, json.dumps(result, ensure_ascii=False)))
    return result


def _recovery_inputs(preparation_dir, classification_file, investigation_file, new):
    preparation = Path(preparation_dir)
    pairs = pd.read_parquet(preparation / "cfs_preparation_pairs.parquet")
    audit = pd.read_parquet(preparation / "cfs_preparation_audit.parquet", columns=["rcept_no", "status", "reason"])
    candidates = pd.read_parquet(preparation / "cfs_parser_recovery_candidates.parquet")
    known_recovered = set(candidates.loc[candidates.adopted, KEY].itertuples(index=False, name=None))
    direct = pairs.loc[pairs.pair_status.eq(cp.PARSER_ISSUE) & ~pairs.recovered, KEY]
    extra = pd.read_parquet(classification_file, filters=[("rcept_no", "in", list(new))],
                            columns=KEY + ["scope_status", "cfs_absent", "step08_recovered", "final_missing"]
                            ) if new else pd.DataFrame(columns=KEY + [
                                "scope_status", "cfs_absent", "step08_recovered", "final_missing"])
    known_recovered.update(extra.loc[extra.step08_recovered.eq(True), KEY].itertuples(index=False, name=None))
    targets = pd.concat([direct, extra.loc[extra.final_missing.eq(True), KEY]]).drop_duplicates()
    local = set(audit.loc[audit.status.eq(UNCONFIRMED) & audit.reason.astype("string").str.contains(
        r"possible_cfs_parse_failure|xbrl_scope_ambiguous", na=False,
    ), "rcept_no"]) - set(new)
    targets = pd.concat([targets, pairs.loc[pairs.rcept_no.isin(local) & ~pairs.recovered, KEY]]).drop_duplicates()
    statuses = audit.set_index("rcept_no").status.to_dict()
    for receipt, group in extra.groupby("rcept_no"):
        if receipt not in statuses:
            if group.cfs_absent.eq(True).any():
                statuses[receipt] = CONFIRMED_ABSENT
            elif group.scope_status.eq("confirmed_cfs_exists").any():
                statuses[receipt] = CONFIRMED_PRESENT
    checkpoint_notes = {}
    for key, group in candidates.groupby(KEY):
        checkpoint_notes[key] = "|".join(sorted(set(group.note.dropna()) - {""}))
    probes = pd.read_csv(investigation_file, dtype=str, keep_default_na=False).set_index(KEY).to_dict("index")
    old = defaultdict(list)
    revisit = set(new) | local
    if revisit:
        evidence = pd.read_parquet(preparation / "cfs_preparation_evidence.parquet",
                                   filters=[("rcept_no", "in", sorted(revisit))])
        evidence = evidence.loc[evidence.evidence_type.ne(cp.MARKER) & evidence.pit_usable
                                & ~evidence.source_type.eq("other_receipt")].copy()
        for column in ("publication_date", "decision_date"):
            evidence[column] = evidence[column].dt.strftime("%Y-%m-%d")
        for row in evidence[cp.EVIDENCE_COLUMNS].fillna("").to_dict("records"):
            old[row["rcept_no"]].append(row)
    return targets, statuses, checkpoint_notes, probes, old, known_recovered, local


def run_recovery(preparation_dir, receipt_file, investigation_file, roots, *, new_sources=None, checkpoint_dir=None,
                 sample=None, excluded=None, classification_file=cp.CLASSIFICATION, sessions=None):
    """Replay only the remaining targeted parser issues and receipts with newly collected originals."""
    new = source_manifest(new_sources)
    targets, statuses, notes, probes, old, recovered, local = _recovery_inputs(
        preparation_dir, classification_file, investigation_file, new,
    )
    excluded = recovered | set(excluded or ())
    keys = defaultdict(set)
    for receipt, metric in targets[KEY].itertuples(index=False, name=None):
        if (receipt, metric) not in excluded:
            keys[receipt].add(metric)
    eligible = sorted(set(keys) | set(new), key=lambda receipt: (
        receipt not in new,
        not any(probes.get((receipt, metric), {}).get("probe_status") in cp.VALIDATED for metric in keys[receipt]),
        receipt,
    ))
    if sample is not None:
        if sample < 1:
            raise ValueError("sample must be positive")
        eligible = eligible[:sample]
    receipts = pd.read_parquet(receipt_file, columns=RECEIPT_COLUMNS, filters=[("rcept_no", "in", eligible)])
    if receipts.rcept_no.duplicated().any() or set(receipts.rcept_no) != set(eligible):
        raise ValueError("Target receipt metadata is missing or duplicated")
    receipts = dated(receipts, "receipt_date", "available_date", "report_period_end")
    payload = ([], [], [])
    code_hashes = [sha(Path(module.__file__)) for module in (cp, ev, ff, investigation)]
    code_hashes.append(sha(Path(__file__)))
    connection = None
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(checkpoint_dir / "replay.sqlite3")
        connection.execute("CREATE TABLE IF NOT EXISTS replay (receipt TEXT PRIMARY KEY, signature TEXT, payload TEXT)")
    try:
        for count, row in enumerate(receipts.itertuples(index=False), start=1):
            scope = statuses.get(row.rcept_no, UNCONFIRMED)
            metrics = sorted(keys[row.rcept_no])
            fresh = new.get(row.rcept_no, {})
            if not receipt_timing_ok(row, sessions):
                payload[2].extend({
                    "rcept_no": row.rcept_no, "metric": metric, "corp_code": row.corp_code, "previous_status": scope,
                    "status": scope, "result": "receipt_or_availability_unverified",
                } for metric in metrics)
                continue
            paths = {kind: path for kind, path in ev.archive_paths(row.rcept_no, roots).items() if path}
            paths.update(fresh)
            hashes = {kind: sha(path) for kind, path in paths.items()}
            signature = sha256(json.dumps([
                code_hashes, list(map(str, row)), metrics, scope, hashes, {k: str(v) for k, v in paths.items()},
                sorted(fresh), row.rcept_no in local, old[row.rcept_no],
                [notes.get((row.rcept_no, metric)) for metric in metrics],
                [probes.get((row.rcept_no, metric)) for metric in metrics],
            ], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            accepted, update, checks = _cached_replay(connection, row.rcept_no, signature, lambda: one_receipt(
                row, metrics, scope, old[row.rcept_no], set(fresh), paths, hashes, notes, probes, row.rcept_no in local,
            ))
            payload[0].extend(accepted)
            if update:
                payload[1].append(update)
            payload[2].extend(checks)
            if count % 50 == 0:
                print(f"CFS targeted replay {count:,}/{len(receipts):,} receipts", flush=True)
    finally:
        if connection is not None:
            connection.close()
    result = tuple(pd.DataFrame(records, columns=columns) for records, columns in zip(
        payload, (RECOVERY_COLUMNS, SCOPE_COLUMNS, AUDIT_COLUMNS),
    ))
    recoveries, scopes, audit = result
    if recoveries.duplicated(KEY).any() or scopes.rcept_no.duplicated().any() or audit.duplicated(KEY).any():
        raise ValueError("Duplicate output in final targeted recovery")
    return result
