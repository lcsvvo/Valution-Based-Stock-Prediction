"""STEP 14 audit of CFS preparation for the 30,823 pairs whose cause is ``cfs_preparation_unconfirmed``.

Unit of investigation: the receipt. Every pair inherits the status of its receipt; only inside
``confirmed_cfs_present`` is there an account-level sub-status (parser issue vs target missing).
No stage downloads anything or calls OpenDART; every source is an already collected archive or cached JSON.

Stages (outputs are replaced atomically; each stage can be rerun):
- ``queue``: receipt queue and queue statistics from the final missing classification.
- ``scan``: resumable evidence scan, one pass per receipt, checkpoint shards under ``private/``.
- ``decide``: receipt decision order of the design spec, pair statuses, recovery candidates, tables.
- ``plan``: additional collection targets (plan only).
- ``verify``: all consistency checks; exit code 1 when one fails.
- ``audit_adopted``: post-hoc comparison of saved adoptions without replaying any preceding stage.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.preprocessing.cfs_preparation_evidence import archive_paths, scan_receipt
from src.preprocessing.filing_facts import EQUITY, INCOME, METRICS, OPERATING, REVENUE
from src.preprocessing.final_missing import known_archive_roots

ROOT = Path(__file__).resolve().parents[2]
STAGE = "11_filing_financial_repair"
BASE = ROOT / "data/processed/filing_and_valuation" / STAGE
CLASSIFICATION = BASE / "final_missing/final_missing_classification.parquet"
SCOPE = BASE / "parser_v2/snapshot/scope_evidence.parquet"
RECEIPTS = BASE / "parser_v2/snapshot/repaired_filing_receipts.parquet"
OVERLAY = BASE / "research_panel/residual_parser_overlay.parquet"
OUTPUT = BASE / "cfs_preparation"
TABLES = ROOT / "outputs" / STAGE / "tables/cfs_preparation"
PRIVATE = ROOT / "private" / STAGE / "cfs_preparation"
SCAN_DIR = PRIVATE / "scan"
JSON_DIR = ROOT / "private" / STAGE / "archives/json"
FULL_PAIRS = 30823
CAUSE = "cfs_preparation_unconfirmed"
BATCH = 200
INCOMPLETE = 3

PRESENT, ABSENT, SCOPE_CHANGE, NEUTRAL = "present", "absent", "scope_change", "neutral"
CONFIRMED_PRESENT, CONFIRMED_ABSENT = "confirmed_cfs_present", "confirmed_cfs_absent"
SCOPE_CHANGED, UNCONFIRMED = "cfs_scope_change", "cfs_preparation_unconfirmed"
PARSER_ISSUE, TARGET_MISSING = "cfs_present_parser_issue", "cfs_present_target_missing"
MARKER = "scan_marker"
LOOSE, UNPARSED, SCOPE_AMBIGUOUS = "doc_cfs_title_loose", "doc_cfs_title_unparsed", "xbrl_scope_ambiguous"
# The scanner flags these inside evidence_text (key=1): a numeric table follows the title; the table sits under a
# consolidated heading.
NUMERIC_FLAGS = ("numeric_table=yes", "numeric_table=1", "numeric=1")
CONSOLIDATED_FLAGS = ("consolidated_section=yes", "under_consolidated=1")
PARENT_METRICS = {INCOME, EQUITY}
# Evidence types the decision uses (other_receipt_status only for the scope-change rule).
DECISION_SIGNALS = frozenset({
    "doc_cfs_statement_table", "doc_cfs_notes_text", "audit_report_consolidated", "xbrl_consolidated_context",
    "api_cfs_same_receipt", "doc_absence_statement", "doc_subsidiary_count_zero", "doc_empty_cfs_section",
    "xbrl_separate_only", "api_cfs_absent_same_receipt", "scope_change_text", "template_marker",
    "other_receipt_status", "api_cfs_other_receipt", "doc_cfs_title_loose", "doc_cfs_title_unparsed", "xbrl_scope_ambiguous"})
# Validation-only signals: independent of the decision and never ground truth.
VALIDATION_SIGNALS = frozenset({
    "api_cache_cfs_rows", "api_cache_cfs_no_rows", "later_receipt_comparative_cfs", "later_comparative_equals_original_ofs",
    "neighbor_scope_evidence_all_present", "neighbor_scope_evidence_all_absent"})
VALIDATED = {"xbrl_match", "second_statement_match", "identity"}
LEVEL_RANK = {"A": 3, "B": 2, "C": 1, "U": 0}
SCOPE_STATUS = {"confirmed_cfs_exists": PRESENT, "confirmed_ofs_only": ABSENT,
                "confirmed_cfs_absent_ofs_unverified": ABSENT}

EVIDENCE_COLUMNS = ["rcept_no", "evidence_type", "direction", "level", "source_type", "source_path",
                    "source_receipt_no", "evidence_location", "evidence_text", "publication_date", "decision_date",
                    "metric"]
CANDIDATE_COLUMNS = ["rcept_no", "metric", "value", "currency", "unit_multiplier", "start", "end", "label",
                     "source_type", "evidence_location", "validation", "adopted", "note"]
QUEUE_COLUMNS = ["rcept_no", "corp_code", "stock_code", "fiscal_year", "report_code", "report_period_end",
                 "available_date", "metrics", "pairs"]


# Helpers ------------------------------------------------------------------------------------------------

def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig") if path.suffix == ".csv" else frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def read_optional(path, columns=None):
    return pd.read_parquet(path, columns=columns) if Path(path).is_file() else None


def normalise_evidence(rows):
    frame = pd.DataFrame(rows, columns=EVIDENCE_COLUMNS) if not isinstance(rows, pd.DataFrame) else rows.copy()
    for column in EVIDENCE_COLUMNS:
        if column not in frame:
            frame[column] = None
    frame = frame[EVIDENCE_COLUMNS].copy()
    for column in ("publication_date", "decision_date"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in EVIDENCE_COLUMNS:
        if column not in ("publication_date", "decision_date"):
            frame[column] = frame[column].fillna("").astype(str)
    frame["evidence_text"] = frame.evidence_text.str.slice(0, 200)
    return add_pit(frame)


def add_pit(frame):
    """Evidence published after the audited receipt's decision date is never usable (PIT)."""
    frame = frame.copy()
    later = frame.publication_date.notna() & frame.decision_date.notna() & frame.publication_date.gt(frame.decision_date)
    frame["pit_usable"] = ~later
    return frame


def normalise_candidates(rows):
    frame = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS) if not isinstance(rows, pd.DataFrame) else rows.copy()
    for column in CANDIDATE_COLUMNS:
        if column not in frame:
            frame[column] = None
    frame = frame[CANDIDATE_COLUMNS].copy()
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    frame["unit_multiplier"] = pd.to_numeric(frame.unit_multiplier, errors="coerce")
    frame["adopted"] = frame.adopted.fillna(False).astype(bool)
    for column in CANDIDATE_COLUMNS:
        if column not in ("value", "unit_multiplier", "adopted"):
            frame[column] = frame[column].fillna("").astype(str)
    return frame


def sample_receipts(queue, sample):
    """Deterministic subset of about ``sample`` receipts (every k-th by receipt number)."""
    if not sample or len(queue) <= sample:
        return queue
    ordered = queue.sort_values("rcept_no")
    return ordered.iloc[:: max(1, len(ordered) // sample)].head(sample).reset_index(drop=True)


# Stage queue --------------------------------------------------------------------------------------------

def build_queue(classification):
    """One row per receipt, plus the pair table, from the cfs_preparation_unconfirmed pairs."""
    pairs = classification[classification.cause.eq(CAUSE)].copy()
    pairs["fiscal_year"] = pd.to_datetime(pairs.report_period_end).dt.year
    pairs = pairs.rename(columns={"ticker": "stock_code"})
    keys = ["rcept_no", "corp_code", "stock_code", "fiscal_year", "report_code", "report_period_end", "available_date"]
    queue = (pairs.groupby(keys, dropna=False, observed=True)
             .agg(metrics=("metric", lambda x: sorted(set(x))), pairs=("metric", "size")).reset_index())
    queue["report_code"] = queue.report_code.astype(str)
    return queue[QUEUE_COLUMNS].sort_values("rcept_no").reset_index(drop=True), pairs[
        ["rcept_no", "corp_code", "stock_code", "fiscal_year", "report_code", "metric"]]


def pair_table(queue):
    """Pair frame (rcept_no, metric) derived from the queue's metrics lists."""
    rows = queue[["rcept_no", "corp_code", "stock_code", "fiscal_year", "report_code", "metrics"]].explode("metrics")
    return rows.rename(columns={"metrics": "metric"}).reset_index(drop=True)


def queue_stats(queue):
    pairs = int(queue.pairs.sum())
    rows = [("queue", "total_pairs", len(queue), pairs), ("queue", "unique_receipts", len(queue), pairs),
            ("queue", "unique_issuers", queue.corp_code.nunique(), pairs)]
    for year, group in queue.groupby("fiscal_year"):
        rows.append(("queue_by_year", str(year), len(group), int(group.pairs.sum())))
    exploded = pair_table(queue)
    for metric, group in exploded.groupby("metric"):
        rows.append(("queue_by_metric", metric, group.rcept_no.nunique(), len(group)))
    per_issuer = queue.groupby("corp_code").size()
    for low in (2, 5, 10, 20):
        issuers = per_issuer[per_issuer >= low].index
        repeated = queue[queue.corp_code.isin(issuers)]
        rows.append(("queue_repeated_issuer", f"issuers_with_{low}_or_more_unconfirmed_receipts", len(issuers), int(repeated.pairs.sum())))
    rows.append(("queue_repeated_issuer", "max_unconfirmed_receipts_per_issuer", int(per_issuer.max()) if len(per_issuer) else 0, None))
    return pd.DataFrame(rows, columns=["section", "item", "receipts", "pairs"])


# Stage scan ---------------------------------------------------------------------------------------------

def shard_files(scan_dir, kind):
    return sorted(Path(scan_dir).glob(f"{kind}_*.parquet"))


def completed_receipts(scan_dir):
    done = set()
    for path in shard_files(scan_dir, "evidence"):
        done |= set(pd.read_parquet(path, columns=["rcept_no"]).rcept_no)
    return done


def marker_row(row, documents, error=""):
    text = f"document={int(bool(documents.get('document')))};xbrl={int(bool(documents.get('xbrl')))};error={error}"
    return {"rcept_no": row["rcept_no"], "evidence_type": MARKER, "direction": NEUTRAL, "level": "U",
            "source_type": "other", "source_path": "", "source_receipt_no": row["rcept_no"],
            "evidence_location": "", "evidence_text": text, "publication_date": row["available_date"],
            "decision_date": row["available_date"], "metric": ""}


def scan_one(row, roots, json_dir):
    """Evidence and candidate rows of one receipt; always at least the marker row."""
    row = dict(row)
    error, evidence, candidates = "", [], []
    documents = {}
    try:
        documents = archive_paths(row["rcept_no"], roots)
        evidence, candidates = scan_receipt(row, roots, json_dir)
    except Exception as exc:  # one broken archive must not stop the scan; it becomes source_unreadable
        error = f"{type(exc).__name__}: {exc}"[:120]
    return [marker_row(row, documents, error)] + list(evidence), list(candidates)


def flush(scan_dir, evidence, candidates):
    if not evidence:
        return
    numbers = [int(p.stem.split("_")[1]) for p in shard_files(scan_dir, "evidence")]
    number = max(numbers, default=0) + 1
    write(normalise_evidence(evidence), Path(scan_dir) / f"evidence_{number:06d}.parquet")
    if candidates:
        write(normalise_candidates(candidates), Path(scan_dir) / f"candidates_{number:06d}.parquet")


def scan(queue, scan_dir, roots, json_dir, limit=0, force=False, batch=BATCH):
    """Scan queue receipts not yet in a shard. Returns (scanned_now, remaining)."""
    scan_dir = Path(scan_dir)
    if force:
        for path in shard_files(scan_dir, "evidence") + shard_files(scan_dir, "candidates"):
            path.unlink()
    todo = queue[~queue.rcept_no.isin(completed_receipts(scan_dir))]
    if limit:
        todo = todo.head(limit)
    evidence, candidates, scanned, interrupted = [], [], 0, False
    try:
        for count, row in enumerate(todo.to_dict("records"), 1):
            rows, found = scan_one(row, roots, json_dir)
            evidence += rows
            candidates += found
            scanned += 1
            if count % batch == 0:
                flush(scan_dir, evidence, candidates)
                evidence, candidates = [], []
                print(f"scanned {scanned}/{len(todo)}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        # the receipt in progress is not in the buffer; every buffered receipt is complete
        flush(scan_dir, evidence, candidates)
    remaining = int((~queue.rcept_no.isin(completed_receipts(scan_dir))).sum())
    if interrupted:
        print("interrupted; checkpoint written, rerun to resume", flush=True)
    return scanned, remaining


def load_scan(scan_dir, queue):
    parts = [pd.read_parquet(p) for p in shard_files(scan_dir, "evidence")]
    evidence = pd.concat(parts, ignore_index=True) if parts else normalise_evidence([])
    cparts = [pd.read_parquet(p) for p in shard_files(scan_dir, "candidates")]
    candidates = pd.concat(cparts, ignore_index=True) if cparts else normalise_candidates([])
    keep = set(queue.rcept_no)
    evidence = evidence[evidence.rcept_no.isin(keep)].drop_duplicates()
    candidates = candidates[candidates.rcept_no.isin(keep)].drop_duplicates()
    # decision dates come from the queue (the audited receipt), never from the scan
    decision = queue.set_index("rcept_no").available_date
    evidence["decision_date"] = pd.to_datetime(evidence.rcept_no.map(decision))
    return add_pit(evidence), candidates


# Stage decide -------------------------------------------------------------------------------------------

def best_level(frame):
    return max(frame.level, key=lambda level: LEVEL_RANK.get(level, 0)) if len(frame) else "U"


def decide_receipt(evidence, context):
    """Decision order of the design spec for one receipt.

    ``evidence`` needs evidence_type, direction, level, source_type, pit_usable and evidence_id.
    ``context``: readable, has_document, has_xbrl, neighbors (statuses 'present'/'absent' of the previous or next
    PIT-usable receipt of the issuer). Returns a dict; decisive_ids lists the evidence the status rests on."""
    ev = evidence[evidence.pit_usable.astype(bool) & evidence.evidence_type.ne(MARKER)] if len(evidence) else evidence
    if len(ev) and "evidence_text" not in ev:
        ev = ev.assign(evidence_text="")
    ids = lambda f: [int(i) for i in f.evidence_id]
    own = ev[ev.source_type.ne("other_receipt")] if len(ev) else ev
    text = own.evidence_text.fillna("").str.lower() if len(own) and "evidence_text" in own else pd.Series(dtype=str)
    flagged = lambda flags: text.apply(lambda t: any(f in t for f in flags)) if len(text) else pd.Series(dtype=bool)
    unparsed = own[own.evidence_type.eq(UNPARSED)] if len(own) else own
    unparsed_cfs = unparsed[flagged(CONSOLIDATED_FLAGS).reindex(unparsed.index, fill_value=False)] if len(unparsed) else unparsed
    loose_numeric = (own[own.evidence_type.eq(LOOSE) & flagged(NUMERIC_FLAGS).reindex(own.index, fill_value=False)]
                     if len(own) else own)
    # the loose title detector and unparsed titles alone never confirm presence; unparsed under a consolidated heading does
    present = own[own.direction.eq(PRESENT) & own.level.isin(["A", "B"]) & ~own.evidence_type.isin([LOOSE, UNPARSED])]
    present = pd.concat([present, unparsed_cfs]) if len(unparsed_cfs) else present
    blockers = pd.concat([unparsed, loose_numeric]) if len(unparsed) or len(loose_numeric) else own.iloc[0:0]
    absent_a = own[own.direction.eq(ABSENT) & own.level.eq("A")]
    absent_b = own[own.direction.eq(ABSENT) & own.level.eq("B")]
    ambiguous = own[own.evidence_type.eq(SCOPE_AMBIGUOUS)] if len(own) else own
    scope_a = own[own.direction.eq(SCOPE_CHANGE) & own.level.eq("A")]
    has_doc, has_xbrl = bool(context.get("has_document")), bool(context.get("has_xbrl"))
    template = bool(len(own) and own.evidence_type.eq("template_marker").any())

    def result(status, level, review, reason, decisive=(), needs=""):
        return {"status": status, "confidence_level": level, "review_status": review, "reason": reason,
                "decisive_ids": list(decisive), "needs_source": needs}

    if not context.get("readable", True):
        needs = "|".join(k for k, have in (("document", has_doc), ("xbrl", has_xbrl)) if not have) or "document|xbrl"
        return result(UNCONFIRMED, "U", "needs_collection", "source_unreadable", needs=needs)
    if (len(present) or len(blockers)) and len(absent_a):
        return result(UNCONFIRMED, "U", "needs_review", "conflicting_evidence",
                      ids(present) + ids(blockers) + ids(absent_a))
    neighbors = set(context.get("neighbors") or [])
    own_direction = PRESENT if len(present) else (ABSENT if len(absent_a) else None)
    if len(scope_a) and ((own_direction and any(n != own_direction for n in neighbors))
                         or (own_direction is None and len(neighbors) > 1)):
        return result(SCOPE_CHANGED, "C", "needs_review", "scope_change_text_with_opposite_neighbor_receipt",
                      ids(scope_a) + ids(present) + ids(absent_a))
    if len(present):
        level = best_level(present)
        two_b = present[present.level.eq("B")].source_type.nunique() >= 2
        review = "auto_confirmed" if level == "A" or two_b else "single_source_b"
        return result(CONFIRMED_PRESENT, level, review, "cfs_present_evidence", ids(present))
    if len(blockers):  # a consolidated-looking title or table the strict parser did not read: never an absence
        return result(UNCONFIRMED, "C", "needs_review", "possible_cfs_parse_failure", ids(blockers))
    if len(absent_a):
        return result(CONFIRMED_ABSENT, "A", "auto_confirmed", "absence_statement", ids(absent_a))
    if absent_b.source_type.nunique() >= 2 and not len(ambiguous):
        return result(CONFIRMED_ABSENT, "B", "auto_confirmed", "two_independent_absence_sources", ids(absent_b))
    missing = ["no_A_or_B_cfs_present_evidence", "no_A_absence_evidence"]
    if len(absent_b):
        missing.append("single_B_absence_only")
    if len(ambiguous):
        missing.append("xbrl_scope_ambiguous")
    if not has_doc:
        missing.append("document_missing")
    if not has_xbrl:
        missing.append("xbrl_missing")
    c_evidence = ev[ev.level.eq("C") & ev.direction.isin([PRESENT, ABSENT])] if len(ev) else ev
    level = "C" if len(absent_b) or len(c_evidence) else "U"
    needs = []
    if not has_doc:
        needs.append("document")
    if not has_xbrl and (template or not len(own[own.direction.isin([PRESENT, ABSENT])])):
        needs.append("xbrl")
    return result(UNCONFIRMED, level, "needs_review" if level == "C" else "pending", ";".join(missing),
                  needs="|".join(needs))


def other_receipt_evidence(queue, scope, receipts, pit=True):
    """Context only: the previous and next confirmed receipts of the same issuer published by the decision date."""
    status = scope[scope.status.isin(SCOPE_STATUS)][["rcept_no", "status"]]
    other = (receipts[["rcept_no", "corp_code", "report_period_end", "available_date"]]
             .merge(status, on="rcept_no")
             .rename(columns={"rcept_no": "other_rcept_no", "report_period_end": "other_period_end",
                              "available_date": "other_available"}))
    other["other_period_end"] = pd.to_datetime(other.other_period_end)
    other["other_available"] = pd.to_datetime(other.other_available)
    base = queue[["rcept_no", "corp_code", "report_period_end", "available_date"]].copy()
    base["report_period_end"] = pd.to_datetime(base.report_period_end)
    base["available_date"] = pd.to_datetime(base.available_date)
    merged = base.merge(other, on="corp_code")
    merged = merged[merged.other_rcept_no.ne(merged.rcept_no)]
    if pit:
        merged = merged[merged.other_available.le(merged.available_date)]
    previous = merged[merged.other_period_end.lt(merged.report_period_end)].sort_values(
        ["rcept_no", "other_period_end", "other_available"]).groupby("rcept_no").tail(1).assign(position="previous")
    following = merged[merged.other_period_end.gt(merged.report_period_end)].sort_values(
        ["rcept_no", "other_period_end", "other_available"]).groupby("rcept_no").head(1).assign(position="next")
    chosen = pd.concat([previous, following], ignore_index=True)
    chosen["direction"] = chosen.status.map(SCOPE_STATUS)
    evidence = pd.DataFrame({
        "rcept_no": chosen.rcept_no, "evidence_type": "other_receipt_status", "direction": chosen.direction,
        "level": "C", "source_type": "other_receipt", "source_path": "", "source_receipt_no": chosen.other_rcept_no,
        "evidence_location": chosen.position, "evidence_text": ("scope_evidence " + chosen.status).str.slice(0, 200),
        "publication_date": chosen.other_available, "decision_date": chosen.available_date, "metric": ""})
    return normalise_evidence(evidence)


def decide_receipts(queue, evidence):
    """Receipt rows with status; evidence needs evidence_id and pit_usable."""
    markers = evidence[evidence.evidence_type.eq(MARKER)].drop_duplicates("rcept_no").set_index("rcept_no").evidence_text
    groups = {key: frame for key, frame in evidence.groupby("rcept_no")}
    empty = evidence.iloc[0:0]
    rows = []
    for row in queue.to_dict("records"):
        rcept = row["rcept_no"]
        frame = groups.get(rcept, empty)
        marker = markers.get(rcept, "")
        parts = dict(item.split("=", 1) for item in str(marker).split(";") if "=" in item)
        has_doc, has_xbrl = parts.get("document") == "1", parts.get("xbrl") == "1"
        scanned = rcept in markers.index
        context = {"has_document": has_doc, "has_xbrl": has_xbrl,
                   "readable": scanned and (has_doc or has_xbrl) and not parts.get("error"),
                   "neighbors": list(frame[frame.evidence_type.eq("other_receipt_status") & frame.pit_usable
                                           & frame.evidence_location.isin(["previous", "next"])].direction)}
        decision = decide_receipt(frame, context)
        used = frame[frame.evidence_id.isin(decision["decisive_ids"])] if len(frame) else frame
        decision.update({
            "rcept_no": rcept, "scanned": scanned, "has_document": has_doc, "has_xbrl": has_xbrl,
            "evidence_rows": int(len(frame[frame.evidence_type.ne(MARKER)])) if len(frame) else 0,
            "evidence_pit_usable": int(frame[frame.evidence_type.ne(MARKER)].pit_usable.sum()) if len(frame) else 0,
            "evidence_post_decision": int((~frame[frame.evidence_type.ne(MARKER)].pit_usable).sum()) if len(frame) else 0,
            "decisive_evidence_types": "|".join(sorted(set(used.evidence_type))) if len(used) else "",
            "decisive_evidence_ids": "|".join(map(str, decision["decisive_ids"])),
            "evidence_summary": "|".join(sorted(f"{t}:{d}:{l}" for t, d, l in set(zip(
                frame.evidence_type, frame.direction, frame.level)) if t != MARKER)) if len(frame) else ""})
        decision.pop("decisive_ids")
        rows.append(decision)
    audit = queue.merge(pd.DataFrame(rows), on="rcept_no", how="left", validate="one_to_one")
    audit["metrics"] = audit.metrics.map(lambda m: "|".join(m))
    return audit


def loss_only_label(labels):
    """A loss-only line (e.g. '당기순손실') reports losses as positive numbers; the sign cannot be taken as is.
    Labels that name both directions ('순이익(손실)') are not affected."""
    text = labels.fillna("").astype(str).str.replace(r"\s+", "", regex=True)
    return text.str.contains("손실", regex=False) & ~text.str.contains("이익", regex=False)


def adopted_candidates(candidates, status, overlay_pairs):
    """Adoption only for validated, same-receipt CFS candidates of confirmed-present receipts (never 08 pairs)."""
    c = candidates.copy()
    c["adopted_requested"] = c.adopted
    c = c.merge(status[["rcept_no", "status"]], on="rcept_no", how="left")
    total_only = c.note.str.contains("only_total_reported", na=False)
    loss_only = loss_only_label(c.label) if "label" in c else pd.Series(False, index=c.index)
    c["adopted"] = (c.adopted_requested & c.validation.isin(VALIDATED) & c.status.eq(CONFIRMED_PRESENT)
                    & ~total_only & c.value.notna() & ~loss_only)
    c.loc[loss_only & c.adopted_requested, "note"] = (c.note.fillna("") + ";loss_label_sign_unverified").str.lstrip(";")
    key = list(zip(c.rcept_no, c.metric))
    c["step08_pair"] = pd.Series([k in overlay_pairs for k in key], index=c.index, dtype=bool)
    c.loc[c.step08_pair, "adopted"] = False
    c["candidate_status"] = np.where(c.adopted, "adopted", "candidate_unvalidated")
    return c.drop(columns=["status"])


def pair_statuses(queue, audit, candidates):
    pairs = pair_table(queue).merge(
        audit[["rcept_no", "status", "confidence_level", "review_status", "reason"]], on="rcept_no", validate="many_to_one")
    pairs = pairs.rename(columns={"status": "receipt_cfs_status"})
    unread = candidates.note.str.startswith("statement_", na=False)  # statement found but unreadable, or absent
    usable = candidates[~candidates.note.str.contains("only_total_reported", na=False) & ~unread]
    parser = set(zip(usable.rcept_no, usable.metric))
    not_read = set(zip(candidates[unread].rcept_no, candidates[unread].metric))
    total_only = set(zip(candidates[candidates.note.str.contains("only_total_reported", na=False)].rcept_no,
                         candidates[candidates.note.str.contains("only_total_reported", na=False)].metric))
    present = pairs.receipt_cfs_status.eq(CONFIRMED_PRESENT)
    key = list(zip(pairs.rcept_no, pairs.metric))
    has_parser = pd.Series([k in parser for k in key], index=pairs.index)
    unreadable = pd.Series([k in not_read for k in key], index=pairs.index)
    # A statement that was found but could not be read is a parser issue, never "account not in the original".
    pairs["pair_status"] = np.where(~present, pairs.receipt_cfs_status,
                                    np.where(has_parser | unreadable, PARSER_ISSUE, TARGET_MISSING))
    pairs["account_value_status"] = np.select(
        [present & has_parser, present & unreadable, pairs.pair_status.eq(TARGET_MISSING)],
        ["present_in_original_cfs", "not_assessed", "not_found_in_original"], default="not_assessed")
    pairs["note"] = [("only_total_reported" if k in total_only and m in PARENT_METRICS else "")
                     for k, m in zip(key, pairs.metric)]
    adopted = set(zip(candidates[candidates.adopted].rcept_no, candidates[candidates.adopted].metric))
    pairs["recovered"] = [k in adopted for k in key]
    return pairs


def summary_tables(queue, audit, pairs, evidence):
    rows = [queue_stats(queue)]
    status = audit.groupby("status").agg(receipts=("rcept_no", "size"), pairs=("pairs", "sum")).reset_index()
    decision = [("status", r.status, int(r.receipts), int(r.pairs)) for r in status.itertuples()]
    for level, group in audit.groupby(["status", "confidence_level"]):
        decision.append(("status_by_confidence", "|".join(level), len(group), int(group.pairs.sum())))
    for review, group in audit.groupby("review_status"):
        decision.append(("review_status", review, len(group), int(group.pairs.sum())))
    for reason, group in audit.groupby("reason"):
        decision.append(("reason", reason, len(group), int(group.pairs.sum())))
    for name, group in pairs.groupby("pair_status"):
        decision.append(("pair_status", name, group.rcept_no.nunique(), len(group)))
    decision.append(("recovery", "adopted_validated_pairs", int(pairs[pairs.recovered].rcept_no.nunique()), int(pairs.recovered.sum())))
    decision.append(("evidence", "evidence_rows", None, int(evidence.evidence_type.ne(MARKER).sum())))
    decision.append(("evidence", "post_decision_rows_not_used", None, int((~evidence.pit_usable).sum())))
    rows.append(pd.DataFrame(decision, columns=["section", "item", "receipts", "pairs"]))
    summary = pd.concat(rows, ignore_index=True)
    by_year = pairs.groupby(["fiscal_year", "pair_status"]).agg(
        receipts=("rcept_no", "nunique"), pairs=("rcept_no", "size")).reset_index()
    by_metric = pairs.groupby(["metric", "pair_status"]).agg(
        receipts=("rcept_no", "nunique"), pairs=("rcept_no", "size"), recovered=("recovered", "sum")).reset_index()
    return summary, by_year, by_metric


def overlay_cfs_pairs(path):
    overlay = read_optional(path)
    if overlay is None or overlay.empty:
        return set()
    return set(zip(overlay.loc[overlay.fs_div.eq("CFS"), "rcept_no"], overlay.loc[overlay.fs_div.eq("CFS"), "metric"]))


def decide(queue, evidence, candidates, scope, receipts, overlay_pairs):
    """All decision outputs as a dict of frames."""
    queue = queue.copy()
    queue["available_date"] = pd.to_datetime(queue.available_date)
    context = other_receipt_evidence(queue, scope, receipts)
    scanned = evidence[evidence.rcept_no.isin(set(queue.rcept_no))]
    evidence = pd.concat([scanned[scanned.evidence_type.ne("other_receipt_status")], context], ignore_index=True)
    evidence["decision_date"] = pd.to_datetime(evidence.rcept_no.map(queue.set_index("rcept_no").available_date))
    evidence = add_pit(evidence).reset_index(drop=True)
    evidence["evidence_id"] = np.arange(len(evidence))
    audit = decide_receipts(queue, evidence)
    candidates = adopted_candidates(candidates, audit[["rcept_no", "status"]], overlay_pairs)
    candidates = candidates[~candidates.step08_pair]
    pairs = pair_statuses(queue, audit, candidates)
    summary, by_year, by_metric = summary_tables(queue, audit, pairs, evidence)
    return {"audit": audit, "evidence": evidence, "candidates": candidates, "pairs": pairs,
            "target_missing": pairs[pairs.pair_status.eq(TARGET_MISSING)], "summary": summary,
            "by_year": by_year, "by_metric": by_metric}


# Stage plan ---------------------------------------------------------------------------------------------

def collection_targets(audit, roots):
    need = audit[audit.needs_source.fillna("").ne("")]
    rows = []
    for row in need.itertuples(index=False):
        paths = archive_paths(row.rcept_no, roots)
        for kind in row.needs_source.split("|"):
            cached = paths.get(kind) is not None
            valid_code = kind == "document" or str(row.report_code) in {"11011", "11012", "11013", "11014"}
            api_needed = (not cached) and valid_code
            priority = 1 if row.reason == "source_unreadable" else (2 if kind == "xbrl" else 3)
            rows.append({"rcept_no": row.rcept_no, "corp_code": row.corp_code, "source_kind": kind,
                         "report_code": row.report_code, "already_cached": cached, "api_needed": api_needed,
                         "estimated_requests": int(api_needed), "priority": priority, "pairs": int(row.pairs),
                         "evidence_sought": ("cfs_present_or_absent_A_evidence" if kind == "document"
                                             else "consolidated_vs_separate_contexts")})
    columns = ["rcept_no", "corp_code", "source_kind", "report_code", "already_cached", "api_needed",
               "estimated_requests", "priority", "pairs", "evidence_sought"]
    return pd.DataFrame(rows, columns=columns).sort_values(["priority", "rcept_no", "source_kind"]).reset_index(drop=True)


# Stage verify -------------------------------------------------------------------------------------------

def verify_checks(queue, results, overlay_pairs, sample=False, unchanged=0, adopted_audit=None):
    audit, evidence, candidates, pairs = results["audit"], results["evidence"], results["candidates"], results["pairs"]
    stats = audit.status.value_counts()
    summary = results["summary"]
    expected_pairs = len(pairs) if sample else FULL_PAIRS
    pair_stats = pairs.groupby("receipt_cfs_status").size()
    by_receipt = pairs.groupby("rcept_no").receipt_cfs_status.nunique()
    inherited = pairs.merge(audit[["rcept_no", "status"]], on="rcept_no")
    wrong_pair = inherited[(inherited.receipt_cfs_status != inherited.status)
                           | ((inherited.pair_status != inherited.status)
                              & ~inherited.pair_status.isin([PARSER_ISSUE, TARGET_MISSING]))
                           | ((inherited.status != CONFIRMED_PRESENT) & inherited.pair_status.isin([PARSER_ISSUE, TARGET_MISSING]))]
    marked = evidence[evidence.evidence_id.notna()].set_index("evidence_id")

    def decisive(row):
        ids = [int(i) for i in str(row.decisive_evidence_ids).split("|") if i != ""]
        return marked.loc[[i for i in ids if i in marked.index]]

    absent_bad = used_post = 0
    for row in audit.itertuples(index=False):
        used = decisive(row)
        if len(used) and (~used.pit_usable).any():
            used_post += 1
        if row.status == CONFIRMED_ABSENT:
            a = used[(used.direction == ABSENT) & (used.level == "A")]
            b = used[(used.direction == ABSENT) & (used.level == "B")]
            if not (len(a) or b.source_type.nunique() >= 2):
                absent_bad += 1
    adopted = candidates[candidates.adopted]
    parent_total = adopted[adopted.metric.isin(PARENT_METRICS) & adopted.note.str.contains("only_total_reported", na=False)]
    adopted_status = adopted.merge(audit[["rcept_no", "status"]], on="rcept_no", how="left")
    rows = [
        ("pairs_in", len(pairs) - (int(queue.pairs.sum()) if sample else FULL_PAIRS), 0),
        ("pairs_in_equals_queue_pairs", len(pairs) - int(queue.pairs.sum()), 0),
        ("receipts_in_minus_unique_receipts", len(audit) - queue.rcept_no.nunique(), 0),
        ("duplicate_receipts_in_audit", int(audit.rcept_no.duplicated().sum()), 0),
        ("receipts_not_scanned", int((~audit.scanned.astype(bool)).sum()), 0),
        ("pairs_with_inconsistent_receipt_status", int(len(wrong_pair) + (by_receipt > 1).sum()), 0),
        ("status_totals_minus_receipts", int(stats.sum()) - len(audit), 0),
        ("summary_receipts_by_status_minus_unique_receipts",
         int(summary.loc[summary.section.eq("status"), "receipts"].sum()) - queue.rcept_no.nunique(), 0),
        ("summary_pairs_by_status_minus_pairs_in",
         int(summary.loc[summary.section.eq("status"), "pairs"].sum()) - expected_pairs, 0),
        ("by_year_pairs_minus_pairs_in", int(results["by_year"].pairs.sum()) - expected_pairs, 0),
        ("by_metric_pairs_minus_pairs_in", int(results["by_metric"].pairs.sum()) - expected_pairs, 0),
        ("tables_without_receipts_and_pairs_columns", sum(
            not {"receipts", "pairs"} <= set(results[k].columns) for k in ("summary", "by_year", "by_metric")), 0),
        ("absent_receipts_with_loose_or_unparsed_cfs", int(audit.status.eq(CONFIRMED_ABSENT).mul(
            audit.evidence_summary.str.contains(UNPARSED)).sum()), 0),
        ("pair_totals_minus_pairs_in", int(pair_stats.sum()) - int(queue.pairs.sum()), 0),
        ("absent_decisions_without_A_or_two_B", absent_bad, 0),
        ("decisions_using_post_decision_evidence", used_post, 0),
        ("adopted_recoveries_not_validated", int((~adopted.validation.isin(VALIDATED)).sum()), 0),
        ("adopted_recoveries_not_cfs", int((adopted_status.status != CONFIRMED_PRESENT).sum()), 0),
        ("parent_metrics_from_total_line", len(parent_total), 0),
        ("adopted_from_loss_only_label", int(loss_only_label(adopted.label).sum()) if "label" in adopted else 0, 0),
        ("step08_adopted_pairs_touched", len(set(zip(pairs.rcept_no, pairs.metric)) & overlay_pairs)
         + len(set(zip(candidates.rcept_no, candidates.metric)) & overlay_pairs), 0),
        ("input_files_modified", unchanged, 0),
        ("decision_and_validation_signals_overlap", len(DECISION_SIGNALS & VALIDATION_SIGNALS), 0),
        ("evidence_types_outside_decision_signals", int((~evidence.evidence_type.isin(DECISION_SIGNALS | {MARKER})).sum()), 0),
        ("validation_signals_outside_validation_set", len({sig[0] for sig in SIGNALS} - VALIDATION_SIGNALS), 0),
        ("pairs_without_account_value_status", int(pairs.account_value_status.isna().sum()), 0),
    ]
    checks = pd.DataFrame(rows, columns=["check", "count", "expected"])
    if adopted_audit is not None:
        checks = pd.concat([checks, adopted_value_checks(adopted_audit)], ignore_index=True)
    return checks


def input_stamps(paths):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths if Path(p).is_file()}


# Stage validate -----------------------------------------------------------------------------------------
# Automatic contradiction rates, never accuracy. Signals never feed the decision. Accuracy comes only from the
# manual review (score_review). The random and the risk sample are never pooled.

SEED = 20240614
SAMPLE_PER_STATUS = 60
RISK_CAP = 150
AUTO_KIND = "auto_contradiction_rate"
ROLE = "auxiliary_contradiction_possibility"
REVIEW_METRIC_COLUMNS = {m: f"reviewer_{m}" for m in METRICS}
BLIND_FORBIDDEN = {"status", "auto_status", "reason", "direction", "evidence_text", "evidence_location",
                   "decisive_evidence_types", "sample_type", "contradicted", "contradicting_signals", "stratum"}


def api_cache_signal(queue, json_dir):
    """Per receipt: True when a cached CFS response of the same corp/year/report (any rcept_no) has rows,
    False when it exists without rows, None when nothing is cached."""
    out = {}
    for row in queue.itertuples(index=False):
        year = pd.Timestamp(row.report_period_end).year
        path = Path(json_dir) / (f"fnlttSinglAcntAll.json__bsns_year={year}&corp_code={row.corp_code}"
                                 f"&fs_div=CFS&reprt_code={row.report_code}.json")
        if not path.is_file():
            out[row.rcept_no] = None
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            out[row.rcept_no] = bool(payload.get("status") == "000" and payload.get("list"))
        except (OSError, ValueError):
            out[row.rcept_no] = None
    return pd.Series(out, dtype=object)


def later_comparative_pairs(*frames):
    keys = set()
    for frame in frames:
        if frame is not None and len(frame):
            keys |= set(zip(frame.rcept_no, frame.metric))
    return keys


OFS_METRIC = {"revenue": "revenue", "operating_income": "operating_income", "parent_net_income": "separate_net_income",
              "parent_equity": "separate_equity"}


def later_equal_to_original_ofs(post_hoc, ofs):
    """(rcept_no, metric) whose later same-period 'CFS' comparative equals this receipt's own current OFS value.

    When an issuer starts consolidating later, the next report's consolidated comparative carries the former
    stand-alone figures; such a value is consistent with the receipt's CFS absence, not a contradiction."""
    if post_hoc is None or ofs is None or post_hoc.empty or ofs.empty:
        return set()
    ph = post_hoc.assign(ofs_metric=post_hoc.metric.map(OFS_METRIC), start=pd.to_datetime(post_hoc.start, errors="coerce"),
                         end=pd.to_datetime(post_hoc.end, errors="coerce"),
                         value=pd.to_numeric(post_hoc.amount, errors="coerce"))
    of = ofs.assign(start=pd.to_datetime(ofs.start, errors="coerce"), end=pd.to_datetime(ofs.end, errors="coerce"),
                    ofs_value=pd.to_numeric(ofs.amount, errors="coerce")).rename(columns={"metric": "ofs_metric"})
    m = ph.merge(of[["rcept_no", "ofs_metric", "start", "end", "currency", "ofs_value"]],
                 on=["rcept_no", "ofs_metric", "start", "end", "currency"])
    m = m[m.value.notna() & m.value.eq(m.ofs_value)]
    return set(zip(m.rcept_no, m.metric))


def signal_frame(queue, audit, evidence, pairs, api, later, scope, receipts, later_explained=frozenset()):
    """One row per receipt with the validation signals only (the decision evidence is not used here)."""
    neighbors = other_receipt_evidence(queue, scope, receipts, pit=False)
    neighbors = neighbors[neighbors.direction.isin([PRESENT, ABSENT])]
    nb = neighbors.groupby("rcept_no").direction.agg(lambda d: set(d))
    frame = audit[["rcept_no", "status", "pairs"]].copy()
    frame["api_rows"] = frame.rcept_no.map(api)
    frame["neighbors_present"] = frame.rcept_no.map(lambda r: nb.get(r) == {PRESENT} if r in nb.index else None)
    frame["neighbors_absent"] = frame.rcept_no.map(lambda r: nb.get(r) == {ABSENT} if r in nb.index else None)
    counts = pd.Series([r for r, _ in later], dtype=object).value_counts()
    frame["later_pairs"] = frame.rcept_no.map(counts).fillna(0).astype(int)
    frame["later_comparative"] = frame.later_pairs.gt(0)
    explained = pd.Series([r for r, _ in later_explained], dtype=object).value_counts()
    frame["later_explained_pairs"] = frame.rcept_no.map(explained).fillna(0).astype(int)
    frame["later_explained"] = frame.later_explained_pairs.gt(0)
    return frame


# name, evaluable column, hit definition, statuses it contradicts, role. Neighbour signals are used by the decision only
# for the scope-change rule, so they are never evaluated against cfs_scope_change.
SIGNALS = [
    ("api_cache_cfs_rows", "api_rows", lambda f: f.api_rows.eq(True), [CONFIRMED_ABSENT], ROLE),
    ("api_cache_cfs_no_rows", "api_rows", lambda f: f.api_rows.eq(False), [], "informational"),
    ("later_receipt_comparative_cfs", None, lambda f: f.later_comparative, [CONFIRMED_ABSENT], ROLE),
    ("later_comparative_equals_original_ofs", None, lambda f: f.later_explained, [], "consistent_with_absence"),
    ("neighbor_scope_evidence_all_present", "neighbors_present", lambda f: f.neighbors_present.eq(True),
     [CONFIRMED_ABSENT], ROLE),
    ("neighbor_scope_evidence_all_absent", "neighbors_absent", lambda f: f.neighbors_absent.eq(True),
     [CONFIRMED_PRESENT], ROLE),
]


def contradiction_flags(frame):
    """Boolean column per signal that contradicts this receipt's decided status."""
    flags = pd.DataFrame(index=frame.index)
    for name, _, hit, statuses, _ in SIGNALS:
        flags[name] = hit(frame) & frame.status.isin(statuses)
    return flags


ADOPTED_COMPARE_KEY = ["rcept_no", "metric"]
ADOPTED_LATER_COLUMNS = ADOPTED_COMPARE_KEY + [
    "fs_div", "currency", "start", "end", "amount", "source_rcept_no",
    "original_available_date", "value_available_date", "source_period_role",
]


def compare_adopted_values(candidates, queue, post_hoc):
    """Compare the saved adoption with the selected post-hoc CFS fact for the exact same period."""
    adopted = candidates.loc[candidates.adopted, ADOPTED_COMPARE_KEY + [
        "value", "currency", "start", "end", "evidence_location",
    ]].rename(columns={"value": "adopted_amount"})
    adopted = adopted.merge(queue[["rcept_no", "available_date"]], on="rcept_no", validate="many_to_one")
    later = post_hoc[ADOPTED_LATER_COLUMNS].rename(columns={
        "currency": "later_currency", "start": "later_start", "end": "later_end", "amount": "later_amount",
    })
    audit = adopted.merge(later, on=ADOPTED_COMPARE_KEY, how="left", validate="one_to_one")
    for column in ("start", "end", "later_start", "later_end", "available_date",
                   "original_available_date", "value_available_date"):
        audit[column] = pd.to_datetime(audit[column], errors="raise")
    has_later = audit.source_rcept_no.notna()
    same_start = audit.start.eq(audit.later_start) | (
        audit.metric.eq(EQUITY) & audit.start.isna() & audit.later_start.isna())
    original = pd.to_numeric(audit.adopted_amount, errors="coerce")
    subsequent = pd.to_numeric(audit.later_amount, errors="coerce")
    comparable = (has_later & audit.fs_div.eq("CFS") & audit.currency.fillna("").ne("")
                  & audit.currency.eq(audit.later_currency) & same_start
                  & audit.end.eq(audit.later_end) & audit.source_rcept_no.ne(audit.rcept_no)
                  & audit.original_available_date.eq(audit.available_date)
                  & audit.value_available_date.gt(audit.available_date)
                  & np.isfinite(original) & np.isfinite(subsequent))
    audit["difference"] = (subsequent - original).where(comparable)
    audit["relative_difference"] = (audit.difference / original.abs()).where(comparable & original.ne(0))
    opposite = (original.lt(0) & subsequent.gt(0)) | (original.gt(0) & subsequent.lt(0))
    audit["comparison"] = np.select(
        [~has_later, ~comparable, audit.difference.eq(0), opposite],
        ["no_later_value", "not_comparable", "exact_match", "opposite_sign"],
        default="amount_differs",
    )
    return audit.sort_values(ADOPTED_COMPARE_KEY).reset_index(drop=True)


def read_adopted_audit(candidates, queue):
    post_hoc = pd.read_parquet(BASE / "final_missing/post_hoc_values.parquet", columns=ADOPTED_LATER_COLUMNS)
    return compare_adopted_values(candidates, queue, post_hoc)


def adopted_value_checks(audit):
    return pd.DataFrame({
        "check": ["adopted_values_with_opposite_sign_in_later_filing"],
        "count": [int(audit.comparison.eq("opposite_sign").sum())],
        "expected": [0],
    })


def adopted_validation_rows(audit):
    rows = []
    for status in ("no_later_value", "not_comparable", "exact_match", "amount_differs", "opposite_sign"):
        hit = audit[audit.comparison.eq(status)]
        eligible = audit[audit.comparison.isin(["exact_match", "amount_differs", "opposite_sign"])] if status in {
            "exact_match", "amount_differs", "opposite_sign",
        } else audit
        per_receipt = hit.groupby("rcept_no").size().div(eligible.groupby("rcept_no").size())
        row = table_row(CONFIRMED_PRESENT, f"adopted_later_{status}",
                        "post_hoc_adopted_value_comparison", status == "opposite_sign",
                        eligible.rcept_no.nunique(), len(eligible), hit.rcept_no.nunique(), len(hit), per_receipt.sum())
        rows.append({**row, "metric_kind": "adopted_value_comparison"})
    return pd.DataFrame(rows)


def validation_table(frame, later=None):
    """Automatic contradiction rates per decided status. Receipts are the primary unit; pair rates carry the
    receipt clusters and a receipt-weighted rate (each receipt has weight 1 split over its pairs). No pooled rows."""
    rows = []
    for status, group in frame.groupby("status"):
        for name, evaluable_column, hit, statuses, role in SIGNALS:
            evaluable = group if evaluable_column is None else group[group[evaluable_column].notna()]
            hits = evaluable[hit(evaluable)]
            pair_column = {"later_receipt_comparative_cfs": "later_pairs",
                           "later_comparative_equals_original_ofs": "later_explained_pairs"}.get(name)
            hit_pairs = int(hits[pair_column].sum() if pair_column else hits.pairs.sum())
            weight = float((hits[pair_column] / hits.pairs).sum() if pair_column else len(hits))
            rows.append(table_row(status, name, role, status in statuses, len(evaluable), int(evaluable.pairs.sum()),
                                  len(hits), hit_pairs, weight))
        flags = contradiction_flags(group)
        any_hit = group[flags.any(axis=1)]
        rows.append(table_row(status, "any_contradiction", ROLE, True, len(group), int(group.pairs.sum()),
                              len(any_hit), int(any_hit.pairs.sum()), float(len(any_hit))))
    return pd.DataFrame(rows)


def table_row(status, signal, role, contradiction, n_receipts, n_pairs, hit_receipts, hit_pairs, weight):
    return {"status": status, "signal": signal, "signal_role": role, "metric_kind": AUTO_KIND,
            "sample_type": "population", "kind": "contradiction" if contradiction else "informational",
            "evaluable_receipts": n_receipts, "evaluable_pairs": n_pairs,
            "receipts": hit_receipts, "pairs": hit_pairs, "receipt_clusters": hit_receipts,
            "rate_receipts": round(hit_receipts / n_receipts, 6) if n_receipts else None,
            "rate_pairs": round(hit_pairs / n_pairs, 6) if n_pairs else None,
            "rate_receipt_weighted": round(weight / n_receipts, 6) if n_receipts else None}


def prepare_review_frame(frame, audit):
    frame = frame.merge(audit[["rcept_no", "fiscal_year", "report_code", "decisive_evidence_types", "reason",
                               "decisive_evidence_ids"]], on="rcept_no")
    flags = contradiction_flags(frame)
    frame["contradicted"] = flags.any(axis=1)
    frame["contradicting_signals"] = flags.apply(lambda r: "|".join(k for k, v in r.items() if v), axis=1)
    frame["year_bucket"] = pd.cut(frame.fiscal_year, [0, 2014, 2019, 3000], labels=["<=2014", "2015-2019", ">=2020"]).astype(str)
    frame["stratum"] = frame.year_bucket + "|" + frame.report_code.astype(str)
    return frame


def draw_samples(frame, per_status=SAMPLE_PER_STATUS, seed=SEED, risk_cap=RISK_CAP):
    """(random sample, risk sample), long format with ``sample_type``; the two are never pooled.

    random: per decided status, uniform within strata (year bucket x report_code), one per stratum per round,
    contradiction ignored. risk: every receipt with an automatic contradiction, or a seeded subset of ``risk_cap``."""
    rng = np.random.default_rng(seed)
    picked = []
    for status, part in frame.groupby("status"):
        queues = [g.sample(frac=1, random_state=int(rng.integers(1 << 30))).rcept_no.tolist()
                  for _, g in sorted(part.groupby("stratum"))]
        chosen = []
        while len(chosen) < min(per_status, len(part)):
            for q in queues:
                if q and len(chosen) < per_status:
                    chosen.append(q.pop())
        picked.append(part[part.rcept_no.isin(chosen)])
    random_sample = (pd.concat(picked, ignore_index=True) if picked else frame.iloc[0:0]).assign(sample_type="random")
    risk = frame[frame.contradicted]
    note = "all"
    if len(risk) > risk_cap:
        risk = risk.sample(n=risk_cap, random_state=seed)
        note = f"seeded_subset_of_{int(frame.contradicted.sum())}_cap_{risk_cap}"
    return random_sample, risk.assign(sample_type="risk", cap_note=note)


def blind_and_key(samples, audit, queue, evidence, roots, seed=SEED):
    """Blind sheet (one row per receipt, no automatic status or evidence) and the separate key."""
    both = pd.concat(samples, ignore_index=True)
    ids = both.rcept_no.drop_duplicates().tolist()
    order = np.random.default_rng(seed + 1).permutation(len(ids))
    review_id = {ids[i]: f"RV{rank + 1:04d}" for rank, i in enumerate(order)}
    q = queue.set_index("rcept_no")
    by_id = evidence.set_index("evidence_id") if len(evidence) else evidence
    blind, key = [], []
    for rcept in sorted(review_id, key=review_id.get):
        row = q.loc[rcept]
        paths = archive_paths(rcept, roots)
        blind.append({"review_id": review_id[rcept], "rcept_no": rcept, "corp_code": row.corp_code,
                      "stock_code": row.stock_code, "report_period_end": str(pd.Timestamp(row.report_period_end).date()),
                      "report_code": row.report_code, "available_date": str(pd.Timestamp(row.available_date).date()),
                      "metrics_to_assess": "|".join(row.metrics),
                      "document_archive": str(paths.get("document") or ""), "xbrl_archive": str(paths.get("xbrl") or ""),
                      "reviewer_cfs_status": "", **{c: "" for c in REVIEW_METRIC_COLUMNS.values()}, "reviewer_note": ""})
    meta = audit.set_index("rcept_no")
    for row in both.itertuples(index=False):
        ids_used = [int(i) for i in str(row.decisive_evidence_ids).split("|") if i != ""]
        used = by_id.loc[[i for i in ids_used if i in by_id.index]] if len(by_id) else by_id
        key.append({"review_id": review_id[row.rcept_no], "rcept_no": row.rcept_no, "sample_type": row.sample_type,
                    "auto_status": row.status, "confidence_level": meta.loc[row.rcept_no, "confidence_level"],
                    "reason": row.reason, "stratum": row.stratum, "contradicting_signals": row.contradicting_signals,
                    "deciding_evidence_types": row.decisive_evidence_types,
                    "deciding_evidence_location": " || ".join(used.evidence_location.head(3)) if len(used) else "",
                    "deciding_evidence_text": " || ".join(used.evidence_text.head(3)) if len(used) else ""})
    return pd.DataFrame(blind), pd.DataFrame(key)


EXPECTED_REVIEW = {CONFIRMED_PRESENT: "present", CONFIRMED_ABSENT: "absent", SCOPE_CHANGED: "scope_change"}


def score_review(sheet, key, pairs):
    """Manual accuracy per sample_type x status. cannot_tell and blank rows are reported separately; the random
    and the risk sample are never combined."""
    sheet = sheet.fillna("").astype(str)
    data = key.merge(sheet[["review_id", "reviewer_cfs_status"] + list(REVIEW_METRIC_COLUMNS.values())], on="review_id")
    data = data[data.reviewer_cfs_status.str.strip().ne("")]
    n_pairs = pairs.groupby("rcept_no").size()
    rows = []
    for (sample_type, status), group in data.groupby(["sample_type", "auto_status"]):
        tell = group[group.reviewer_cfs_status.ne("cannot_tell")]
        agree = tell[tell.reviewer_cfs_status.eq(EXPECTED_REVIEW.get(status, "__none__"))] if status in EXPECTED_REVIEW else tell.iloc[0:0]
        rows.append({"level": "receipt", "sample_type": sample_type, "status": status, "reviewed": len(group),
                     "cannot_tell": len(group) - len(tell), "assessed": len(tell),
                     "agree": len(agree) if status in EXPECTED_REVIEW else None,
                     "disagree": len(tell) - len(agree) if status in EXPECTED_REVIEW else None,
                     "agreement_rate": round(len(agree) / len(tell), 6) if len(tell) and status in EXPECTED_REVIEW else None,
                     "reviewer_present": int(tell.reviewer_cfs_status.eq("present").sum()),
                     "reviewer_absent": int(tell.reviewer_cfs_status.eq("absent").sum()),
                     "reviewer_scope_change": int(tell.reviewer_cfs_status.eq("scope_change").sum()),
                     "receipts": len(tell), "pairs": int(pd.to_numeric(tell.rcept_no.map(n_pairs)).fillna(0).sum()),
                     "receipt_clusters": len(tell), "rate_receipt_weighted": None})
    expected_pairs = pairs.assign(expected=np.select(
        [pairs.account_value_status.eq("present_in_original_cfs"),
         pairs.account_value_status.eq("not_found_in_original") | pairs.receipt_cfs_status.eq(CONFIRMED_ABSENT)],
        ["present", "absent"], default=""))
    account = []
    for metric, column in REVIEW_METRIC_COLUMNS.items():
        part = data.assign(metric=metric, reviewer_value=data[column]).merge(
            expected_pairs[["rcept_no", "metric", "expected"]], on=["rcept_no", "metric"])
        account.append(part[part.reviewer_value.str.strip().ne("")])
    account = pd.concat(account, ignore_index=True) if account else data.iloc[0:0]
    for (sample_type, status), group in account.groupby(["sample_type", "auto_status"]):
        tell = group[group.reviewer_value.ne("cannot_tell")]
        scored = tell[tell.expected.ne("")]
        agree = scored[scored.reviewer_value.eq(scored.expected)]
        per_receipt = pd.DataFrame({"hit": scored.reviewer_value.eq(scored.expected).values, "rcept_no": scored.rcept_no.values})
        weights = (per_receipt.groupby("rcept_no").hit.mean()) if len(per_receipt) else pd.Series(dtype=float)
        rows.append({"level": "account", "sample_type": sample_type, "status": status, "reviewed": len(group),
                     "cannot_tell": len(group) - len(tell), "assessed": len(scored), "agree": len(agree),
                     "disagree": len(scored) - len(agree),
                     "agreement_rate": round(len(agree) / len(scored), 6) if len(scored) else None,
                     "reviewer_present": int(tell.reviewer_value.eq("present").sum()),
                     "reviewer_absent": int(tell.reviewer_value.eq("absent").sum()), "reviewer_scope_change": None,
                     "receipts": scored.rcept_no.nunique(), "pairs": len(scored),
                     "receipt_clusters": scored.rcept_no.nunique(),
                     "rate_receipt_weighted": round(float(weights.mean()), 6) if len(weights) else None})
    return pd.DataFrame(rows)


# CLI ----------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["queue", "scan", "decide", "plan", "validate", "score_review", "verify", "audit_adopted"])
    parser.add_argument("--classification", type=Path, default=CLASSIFICATION)
    parser.add_argument("--scope", type=Path, default=SCOPE)
    parser.add_argument("--receipts", type=Path, default=RECEIPTS)
    parser.add_argument("--overlay", type=Path, default=OVERLAY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--scan-dir", type=Path, default=SCAN_DIR)
    parser.add_argument("--json-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--known-archives", type=Path, nargs="*", default=None)
    parser.add_argument("--review-sheet", type=Path, default=None, help="score_review: filled blind sheet")
    parser.add_argument("--sample", type=int, default=0, help="smoke test on about N receipts")
    parser.add_argument("--limit", type=int, default=0, help="scan: stop after N new receipts")
    parser.add_argument("--force", action="store_true", help="scan: discard the checkpoint and rescan")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    full_queue = args.output / "cfs_preparation_queue.parquet"
    if args.sample:  # smoke tests never overwrite the full-run outputs or checkpoint
        sample_root = PRIVATE / "sample"
        args.output = sample_root if args.output == OUTPUT else args.output
        args.tables = sample_root / "tables" if args.tables == TABLES else args.tables
        args.scan_dir = sample_root / "scan" if args.scan_dir == SCAN_DIR else args.scan_dir
    required = [args.classification] if args.stage == "queue" else [full_queue]
    if args.stage in ("decide", "validate", "verify"):
        required += [args.scope, args.receipts]
    for path in required + [args.overlay]:
        print(f"{'ok' if Path(path).is_file() else 'MISSING'} {path}", flush=True)
    if args.dry_run:
        print(f"dry run: stage {args.stage} would write {args.output}, {args.tables} and {args.scan_dir}")
        return 0
    missing = [str(p) for p in required if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    roots = args.known_archives if args.known_archives is not None else known_archive_roots()

    if args.stage == "queue":
        queue, _ = build_queue(pd.read_parquet(args.classification))
        queue = sample_receipts(queue, args.sample)
        write(queue, args.output / "cfs_preparation_queue.parquet")
        write(queue_stats(queue), args.tables / "cfs_preparation_summary.csv")
        print(queue_stats(queue).to_string(index=False), flush=True)
        return 0
    queue = sample_receipts(pd.read_parquet(full_queue), args.sample)
    if args.stage == "scan":
        scanned, remaining = scan(queue, args.scan_dir, roots, args.json_dir, limit=args.limit, force=args.force)
        print(f"scanned now={scanned} remaining={remaining}", flush=True)
        return INCOMPLETE if remaining else 0
    if args.stage == "plan":
        audit = read_optional(args.output / "cfs_preparation_audit.parquet")
        if audit is None:
            raise SystemExit("run the decide stage first")
        targets = collection_targets(audit, roots)
        write(targets, args.output / "cfs_additional_collection_targets.parquet")
        print(f"targets={len(targets)} receipts={targets.rcept_no.nunique()} "
              f"new requests={int(targets.estimated_requests.sum())}", flush=True)
        return 0
    private = PRIVATE / "sample" if args.sample else PRIVATE
    if args.stage == "score_review":
        sheet_path = args.review_sheet or args.tables / "cfs_preparation_review_blind.csv"
        key = read_optional(private / "review_key.parquet")
        pairs = read_optional(args.output / "cfs_preparation_pairs.parquet")
        if key is None or pairs is None or not Path(sheet_path).is_file():
            raise SystemExit(f"need the review key, the pair file and the filled sheet {sheet_path}")
        table = score_review(pd.read_csv(sheet_path, dtype=str, encoding="utf-8-sig"), key, pairs)
        write(table, args.tables / "cfs_preparation_review_scores.csv")
        print(table.to_string(index=False), flush=True)
        return 0
    if args.stage == "audit_adopted":
        candidates = pd.read_parquet(args.output / "cfs_parser_recovery_candidates.parquet")
        pairs = pd.read_parquet(args.output / "cfs_preparation_pairs.parquet")
        comparison = read_adopted_audit(candidates, queue)
        saved = pairs.loc[pairs.recovered, ADOPTED_COMPARE_KEY]
        if set(saved.itertuples(index=False, name=None)) != set(
            comparison[ADOPTED_COMPARE_KEY].itertuples(index=False, name=None)
        ) or len(saved) != len(comparison):
            raise ValueError("Saved recovered pairs disagree with adopted candidates")
        checks = adopted_value_checks(comparison)
        rows = adopted_validation_rows(comparison)
        write(comparison, args.tables / "cfs_adopted_later_values.csv")
        write(rows, args.tables / "cfs_adopted_later_validation.csv")
        print(rows[["signal", "receipts", "pairs"]].to_string(index=False), flush=True)
        print(checks.to_string(index=False), flush=True)
        return int(checks["count"].ne(checks.expected).any())
    if args.stage == "validate":
        audit = read_optional(args.output / "cfs_preparation_audit.parquet")
        evidence = read_optional(args.output / "cfs_preparation_evidence.parquet")
        if audit is None or evidence is None:
            raise SystemExit("run the decide stage first")
        hoc = BASE / "final_missing"
        later = later_comparative_pairs(read_optional(hoc / "post_hoc_values.parquet", ["rcept_no", "metric"]),
                                        read_optional(hoc / "structural_later_cfs_review.parquet", ["rcept_no", "metric"]))
        queue_pairs = set(zip(pair_table(queue).rcept_no, pair_table(queue).metric))
        later = later & queue_pairs
        post_hoc = read_optional(hoc / "post_hoc_values.parquet",
                                 ["rcept_no", "metric", "currency", "start", "end", "amount"])
        ofs = pd.read_parquet(args.scope.parent / "repaired_filing_facts.parquet",
                              filters=[("fs_div", "=", "OFS"), ("period_role", "=", "current")],
                              columns=["rcept_no", "metric", "currency", "start", "end", "amount"])
        ofs = ofs[ofs.rcept_no.isin(set(queue.rcept_no))]
        explained = later_equal_to_original_ofs(post_hoc[post_hoc.rcept_no.isin(set(queue.rcept_no))]
                                                if post_hoc is not None else None, ofs) & later
        later = later - explained  # only unexplained later values remain a contradiction possibility
        scope = pd.read_parquet(args.scope, columns=["rcept_no", "status"])
        receipts = pd.read_parquet(args.receipts, columns=["rcept_no", "corp_code", "report_period_end", "available_date"])
        pairs = pd.read_parquet(args.output / "cfs_preparation_pairs.parquet")
        frame = signal_frame(queue, audit, evidence, pairs, api_cache_signal(queue, args.json_dir), later, scope, receipts,
                             explained)
        candidates = pd.read_parquet(args.output / "cfs_parser_recovery_candidates.parquet")
        comparison = read_adopted_audit(candidates, queue)
        table = pd.concat([validation_table(frame), adopted_validation_rows(comparison)], ignore_index=True)
        write(table, args.tables / "cfs_preparation_validation.csv")
        samples = draw_samples(prepare_review_frame(frame, audit))
        blind, key = blind_and_key(samples, audit, queue, evidence, roots)
        write(blind, args.tables / "cfs_preparation_review_blind.csv")
        write(key, private / "review_key.parquet")
        print(table.to_string(index=False), flush=True)
        print(key.groupby(["sample_type", "auto_status"]).size().to_string(), flush=True)
        return 0
    stamps = input_stamps([args.classification, args.scope, args.receipts, args.overlay])
    evidence, candidates = load_scan(args.scan_dir, queue)
    results = decide(queue, evidence, candidates, pd.read_parquet(args.scope, columns=["rcept_no", "status"]),
                     pd.read_parquet(args.receipts, columns=["rcept_no", "corp_code", "report_period_end", "available_date"]),
                     overlay_cfs_pairs(args.overlay))
    if args.stage == "decide":
        write(results["audit"], args.output / "cfs_preparation_audit.parquet")
        write(results["pairs"], args.output / "cfs_preparation_pairs.parquet")
        write(results["evidence"], args.output / "cfs_preparation_evidence.parquet")
        write(results["target_missing"], args.output / "cfs_present_target_missing.parquet")
        write(results["candidates"], args.output / "cfs_parser_recovery_candidates.parquet")
        write(results["summary"], args.tables / "cfs_preparation_summary.csv")
        write(results["by_year"], args.tables / "cfs_preparation_by_year.csv")
        write(results["by_metric"], args.tables / "cfs_preparation_by_metric.csv")
        print(results["summary"][results["summary"].section.isin(["status", "pair_status", "recovery"])]
              .to_string(index=False), flush=True)
        return 0
    after = input_stamps([Path(k) for k in stamps])
    changed = sum(1 for k, v in stamps.items() if after.get(k) != v)
    comparison = read_adopted_audit(results["candidates"], queue)
    checks = verify_checks(queue, results, overlay_cfs_pairs(args.overlay), sample=bool(args.sample), unchanged=changed,
                           adopted_audit=comparison)
    write(checks, args.tables / "cfs_preparation_checks.csv")
    print(checks.to_string(index=False), flush=True)
    return 1 if (checks["count"] != checks["expected"]).any() else 0


if __name__ == "__main__":
    sys.exit(main())
