"""Targeted re-parse of the residual parser-error queue with narrowly extended label rules.

Only receipts whose missing pairs are still parser errors in the integrated snapshot (the residual queue) are parsed again from the
original ZIP copies recorded in the parser v2 checkpoint; nothing is collected again. The parser modules
and the full-diagnosis checkpoint are left untouched: the extension wraps ``filing_facts.label_metric`` for
the duration of one receipt and only adds a mapping where the original rule returns none.

A value is adopted only when the original document confirms it:
- parent net income or parent equity: owner + non-controlling = total in the same statement;
- revenue or operating income: another value of the same statement equals the integrated snapshot,
  which confirms the period columns and the unit scale;
- the period is a confirmed fiscal duration, the currency is the statement currency, no source disagrees.
Everything else stays on hold with its reason. The integrated snapshot is never rewritten; adopted
values are written as a separate overlay that the research panel reads.
"""

import argparse
from contextlib import contextmanager
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
import sys

import pandas as pd

from src.preprocessing import filing_facts as ff
from src.preprocessing.filing_facts import (
    EQUITY, INCOME, NCI_EQUITY, NCI_INCOME, OPERATING, QUARTER, REVENUE, TOTAL_EQUITY, TOTAL_INCOME,
)
from src.preprocessing.filing_repair_coverage import initial_releases, read_receipts
from src.preprocessing.filing_repair_rules import corroborated, fiscal_starts, quarter_duration, reconcile
from src.preprocessing.research_panel import residual_queue

ROOT = Path(__file__).resolve().parents[2]
STAGE = "11_filing_financial_repair"
PANEL_DIR = ROOT / "data/processed/filing_and_valuation" / STAGE / "research_panel"
SNAPSHOT = ROOT / "data/processed/filing_and_valuation" / STAGE / "parser_v2/snapshot"
PAIRS = ROOT / "data/processed/filing_and_valuation" / STAGE / "parser_v2/pair_diagnostics.parquet"
CHECKPOINT = ROOT / "private" / STAGE / "parser_v2/task11-parser-v2-191af23173/checkpoint.sqlite3"
OUTPUT = PANEL_DIR / "residual_parser_overlay.parquet"
REVIEW = PANEL_DIR / "residual_parser_review.parquet"
TABLES = ROOT / "outputs" / STAGE / "tables/research_panel"
METHOD = "residual_label_rule_v1"
TARGETS = {REVENUE, OPERATING, INCOME, EQUITY}
COMPONENTS = {INCOME: (TOTAL_INCOME, NCI_INCOME), EQUITY: (TOTAL_EQUITY, NCI_EQUITY)}

# Label variants seen in the residual queue; each rewrites to a form the original rule already accepts.
ROMAN_LOWER_L = re.compile(r"^(?:[lI]{1,4}|[lI]?[VX][lI]{0,3})[.)]\s*")
OWNER_SHARE = re.compile(r"(?<!비)지배지분")
LOSS_SUFFIX = re.compile(r"\(순(손실|이익|손익)\)$")
REVENUE_ALIASES = re.compile(r"^(?:영업수익\(매출(?:액)?\)|매출(?:액)?\(영업수익\))$")


def label_variants(text, balance):
    """Rewrites tried in order after the original rule fails; each is a definition-preserving alias."""
    label = ff.compact(text)
    stripped = ROMAN_LOWER_L.sub("", label)
    variants = [stripped]
    owner = OWNER_SHARE.sub("지배기업지분" if balance else "지배기업", stripped)
    variants.append(owner)
    variants.append(owner.replace("귀속될", "귀속되는"))
    variants.append(LOSS_SUFFIX.sub(r"(\1)", variants[-1]))
    if REVENUE_ALIASES.fullmatch(stripped):
        variants.append("영업수익")
    seen, result = {label}, []
    for item in variants:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


@contextmanager
def extended_labels(record):
    """Temporarily add the alias rewrites to the parser; record which labels needed them."""
    original = ff.label_metric

    def patched(text, scope, balance=False, income_attribution=False, *, attribution=None,
                allow_operating_revenue=True):
        metric = original(text, scope, balance, income_attribution, attribution=attribution,
                          allow_operating_revenue=allow_operating_revenue)
        if metric is not None:
            return metric
        for variant in label_variants(text, balance):
            metric = original(variant, scope, balance, income_attribution, attribution=attribution,
                              allow_operating_revenue=allow_operating_revenue)
            if metric is not None:
                record.add(ff.compact(text))
                return metric
        return None

    ff.label_metric = patched
    try:
        yield
    finally:
        ff.label_metric = original


def parse_receipt(number, end, sources, corp):
    """Facts for one receipt with the extension, plus the labels that only the extension mapped."""
    extended, facts = set(), []
    diagnostics = {"xbrl": ff.ParserDiagnostics(), "document": ff.ParserDiagnostics()}
    errors = []
    with extended_labels(extended):
        if sources.get("xbrl"):
            try:
                facts += ff.xbrl_facts(sources["xbrl"], corp, end, diagnostics=diagnostics["xbrl"],
                                       include_components=True)
            except Exception as error:  # a broken copy is reported, never guessed around
                errors.append(f"xbrl:{type(error).__name__}")
        if sources.get("document"):
            try:
                facts += ff.document_facts(sources["document"], number, end, diagnostics=diagnostics["document"],
                                           include_components=True)
            except Exception as error:
                errors.append(f"document:{type(error).__name__}")
    return facts, extended, diagnostics["document"].statement_currencies, errors


def is_extended(fact, extended):
    return ff.compact(fact.account_name or "") in extended


def identity_check(fact, accepted):
    """Owner + non-controlling = total for the same receipt, period and currency, each read from the original."""
    total_name, nci_name = COMPONENTS[fact.metric]
    total = accepted.get((fact.fs_div, total_name, fact.start, fact.end, fact.currency))
    nci = accepted.get((fact.fs_div, nci_name, fact.start, fact.end, fact.currency))
    if total is None or nci is None:
        return "identity_components_missing"
    tolerance = (fact.precision_unit + total.precision_unit + nci.precision_unit) / 2
    return "verified" if abs(fact.amount + nci.amount - total.amount) <= tolerance else "identity_mismatch"


def cross_source_check(fact, current):
    """The XBRL instance and the document both report this value for the same key."""
    sources = {item.source for item in current if item.key == fact.key and corroborated(item, fact)}
    return {"xbrl", "document"} <= sources


def statement_anchor_check(fact, accepted, existing):
    """Another value from the same statement equals the integrated snapshot (periods and scale confirmed)."""
    peers = [item for item in accepted.values() if item.statement == fact.statement and item is not fact]
    matched = conflicted = False
    for item in peers:
        for value in existing.get((item.metric, item.start, item.currency), ()):
            if abs(item.amount - value[0]) <= (item.precision_unit + value[1]) / 2:
                matched = True
            else:
                conflicted = True
    if conflicted:
        return "statement_disagrees_with_snapshot"
    return "verified" if matched else "no_statement_anchor"


def period_reason(fact, quarter):
    """Why a parsed period is not a standard fiscal duration; such values stay on hold."""
    if fact.start is None:
        return "period_not_confirmed"
    months = (fact.end.year - fact.start.year) * 12 + fact.end.month - fact.start.month + 1
    if quarter == 4 and months < 12:
        return "short_fiscal_year_transition"
    return "period_not_confirmed"


def existing_values(snapshot_facts):
    """(metric, start, currency) -> [(amount, precision)] from the integrated CFS current facts."""
    result = {}
    for row in snapshot_facts.itertuples(index=False):
        start = None if pd.isna(row.start) else pd.Timestamp(row.start).date()
        try:
            amount, precision = ff.Decimal(str(row.amount)), ff.Decimal(str(row.precision_unit or "1"))
        except ArithmeticError:
            continue
        result.setdefault((row.metric, start, row.currency), []).append((amount, precision))
    return result


def evaluate(queue_rows, facts, extended, currencies, errors, snapshot_facts):
    """One review row per queued (receipt, metric) with the adopted fact when every check passes."""
    first = queue_rows.iloc[0]
    end = pd.Timestamp(first.report_period_end).date()
    quarter = QUARTER.get(str(first.report_code))
    current = [fact for fact in facts if fact.end == end and fact.fs_div == "CFS"]
    accepted, conflicts = reconcile(current, currencies, end)
    blocked = {key[:2] for key, _, _ in conflicts}
    starts = fiscal_starts(current, end, quarter) if quarter else {}
    fiscal_start = starts.get("CFS")
    if fiscal_start is None and len(snapshot_facts):
        known = snapshot_facts.loc[snapshot_facts.duration.isin(["ytd", "annual", "quarter_and_ytd"]), "start"]
        known = {pd.Timestamp(value).date() for value in known.dropna()}
        fiscal_start = next(iter(known)) if len(known) == 1 else None
    existing = existing_values(snapshot_facts)
    rows, adopted = [], []
    for item in queue_rows.itertuples(index=False):
        metric = item.metric
        base = {"rcept_no": item.rcept_no, "metric": metric, "category": item.category, "reason": item.reason,
                "is_research_anchor": bool(item.is_research_anchor), "errors": "|".join(errors)}
        candidates = [fact for key, fact in accepted.items() if key[1] == metric]
        if ("CFS", metric) in blocked:
            rows.append(base | {"status": "held", "hold_reason": "source_value_conflict"})
            continue
        if not candidates:
            reason = "no_value_in_original"
            if metric in COMPONENTS:
                total_name, nci_name = COMPONENTS[metric]
                present = {key[1] for key in accepted}
                if total_name in present and nci_name not in present:
                    # Only the total is reported; owner = total would assume a zero NCI, so it is not adopted.
                    reason = "only_total_reported_nci_not_presented"
            rows.append(base | {"status": "held", "hold_reason": reason})
            continue
        for fact in candidates:
            duration = quarter_duration(fact, quarter, fiscal_start) if quarter else None
            if duration == "ytd" and quarter == 1:
                duration = "quarter_and_ytd"
            if not duration:
                check = period_reason(fact, quarter)
            elif metric in COMPONENTS:
                check = identity_check(fact, accepted)
            else:
                check = statement_anchor_check(fact, accepted, existing)
            if check in {"identity_components_missing", "no_statement_anchor"} and cross_source_check(fact, current):
                check = "verified"
                verification = "xbrl_document_agree"
            else:
                verification = {INCOME: "owner_plus_nci_equals_total", EQUITY: "owner_plus_nci_equals_total"}.get(
                    metric, "statement_matches_snapshot")
            if check == "verified" and existing.get((metric, fact.start, fact.currency)):
                check = "already_in_snapshot"
            row = base | {"status": "adopted" if check == "verified" else "held",
                          "hold_reason": "" if check == "verified" else check,
                          "start": str(fact.start or ""), "end": str(fact.end), "duration": duration or "",
                          "currency": fact.currency, "amount": str(fact.amount),
                          "precision_unit": str(fact.precision_unit), "account_name": fact.account_name,
                          "source": fact.source, "verification": verification if check == "verified" else "",
                          "label_rule": "extended" if is_extended(fact, extended) else "original",
                          "statement": fact.statement}
            rows.append(row)
            if check == "verified":
                adopted.append({"rcept_no": item.rcept_no, "metric": metric, "fs_div": "CFS",
                                "currency": fact.currency, "start": fact.start, "end": fact.end,
                                "amount": str(fact.amount), "duration": duration, "period_role": "current",
                                "report_period_end": end, "precision_unit": str(fact.precision_unit),
                                "recovery_method": METHOD, "account_name": fact.account_name,
                                "source_reference": fact.reference})
    return rows, adopted


def checkpoint_sources(path, receipts):
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        result = {}
        for number in receipts:
            found = connection.execute("select payload from results where rcept_no=?", (number,)).fetchone()
            payload = json.loads(found[0]) if found else {}
            result[number] = {kind: item["path"] for kind, item in payload.get("sources", {}).items()
                              if item and Path(item["path"]).is_file()}
        return result
    finally:
        connection.close()


def snapshot_current(path, receipts):
    facts = pd.read_parquet(path, columns=["rcept_no", "metric", "fs_div", "currency", "start", "end", "amount",
                                           "duration", "period_role", "report_period_end", "precision_unit"],
                            filters=[("rcept_no", "in", sorted(receipts)), ("fs_div", "=", "CFS"),
                                     ("period_role", "=", "current")])
    for column in ("start", "end", "report_period_end"):
        facts[column] = pd.to_datetime(facts[column], errors="coerce")
    return facts.loc[facts.end.eq(facts.report_period_end)]


def run(queue, sources, snapshot_facts, receipts_meta, *, limit=None):
    work = queue.loc[queue.category.eq("parser_error")].merge(receipts_meta, on="rcept_no", how="left")
    reviews, overlay = [], []
    groups = list(work.groupby("rcept_no", sort=True))
    for i, (number, rows) in enumerate(groups[:limit] if limit else groups):
        end = pd.Timestamp(rows.report_period_end.iloc[0]).date()
        corp = str(rows.corp_code.iloc[0])
        found = sources.get(number, {})
        if not found:
            reviews += [{"rcept_no": number, "metric": m, "status": "held", "hold_reason": "original_not_available"}
                        for m in rows.metric]
            continue
        facts, extended, currencies, errors = parse_receipt(number, end, found, corp)
        review, adopted = evaluate(rows, facts, extended, currencies, errors,
                                   snapshot_facts.loc[snapshot_facts.rcept_no.eq(number)])
        reviews += review
        overlay += adopted
        if (i + 1) % 100 == 0:
            print(f"parsed {i + 1}/{len(groups)} receipts, adopted {len(overlay)}", flush=True)
    return pd.DataFrame(reviews), pd.DataFrame(overlay)


def summary(review):
    rows = []
    if review.empty:
        return pd.DataFrame(columns=["section", "reason", "metric", "status", "hold_reason", "pairs"])
    pair = review.sort_values("status").drop_duplicates(["rcept_no", "metric"])  # "adopted" sorts first
    for keys, group in pair.groupby(["reason", "metric", "status", "hold_reason"], dropna=False):
        rows.append(dict(zip(["reason", "metric", "status", "hold_reason"], keys)) | {"pairs": len(group)})
    return pd.DataFrame(rows).assign(section="residual_parser_fix")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIRS, help="parser v2 pair diagnostics")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="parser v2 full-diagnosis checkpoint, opened read-only for source paths")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--limit", type=int, help="parse only the first N receipts (smoke test)")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if path.suffix == ".csv":
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    else:
        frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    inputs = {"pairs": args.pairs, "facts": args.snapshot / "repaired_filing_facts.parquet",
              "gaps": args.snapshot / "unresolved_facts.parquet",
              "receipts": args.snapshot / "repaired_filing_receipts.parquet", "checkpoint": args.checkpoint}
    for name, path in inputs.items():
        print(f"{name:10s} {'ok' if path.is_file() else 'MISSING'} {path}", flush=True)
    missing = [name for name, path in inputs.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    _, anchors = initial_releases(read_receipts(inputs["receipts"]))
    queue = residual_queue(pd.read_parquet(inputs["pairs"]),
                           pd.read_parquet(inputs["gaps"], columns=["rcept_no", "metric"]), anchors[["rcept_no"]])
    receipts = sorted(queue.loc[queue.category.eq("parser_error"), "rcept_no"].unique())
    print(f"parser-error pairs={int(queue.category.eq('parser_error').sum())} receipts={len(receipts)}", flush=True)
    if args.dry_run:
        print(f"dry run: would write {args.output}, {args.review} and {args.tables / 'residual_parser_fix.csv'}")
        return 0
    meta = pd.read_parquet(inputs["receipts"], columns=["rcept_no", "report_code"],
                           filters=[("rcept_no", "in", receipts)])
    queue_columns = ["rcept_no", "corp_code", "report_period_end", "metric", "category", "reason", "is_research_anchor"]
    review, overlay = run(queue[queue_columns], checkpoint_sources(args.checkpoint, receipts),
                          snapshot_current(inputs["facts"], receipts), meta, limit=args.limit)
    if overlay.empty:
        overlay = pd.DataFrame(columns=["rcept_no", "metric", "fs_div", "currency", "start", "end", "amount", "duration",
                                        "period_role", "report_period_end", "precision_unit", "recovery_method"])
    if overlay.duplicated(["rcept_no", "metric", "start", "end", "currency"]).any():
        raise SystemExit("duplicate overlay facts")
    write(overlay, args.output)
    write(review, args.review)
    table = summary(review)
    write(table, args.tables / "residual_parser_fix.csv")
    adopted = review.loc[review.status.eq("adopted")].drop_duplicates(["rcept_no", "metric"])
    print(f"adopted pairs={len(adopted)} overlay facts={len(overlay)}", flush=True)
    print(table.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
