"""Replay receipt-linked operating income facts and retain their publication dates."""

from __future__ import annotations

import argparse
import io
import csv
import gzip
import hashlib
import json
import re
import zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from lxml import etree

from . import filing_facts as parser
from .dart_additional_facts import date_matches
from .dart_archive_repair_rules import decimal
from .filing_history_originals import (
    basis_claims, dated_cover, embedded_statements, legacy_tables, load_attachment,
    proof_of_operating_definition, statement_basis_declarations,
)


METRICS = {parser.OPERATING, parser.REVENUE}
INTERIM = {1: r"1분기|첫분기|3개월", 2: r"반기|상반기|2분기|6개월", 3: r"3분기|9개월"}
ANNUAL_LABEL = re.compile(r"제?(\d+)기(?:\(당기\)|\(전기\)|\(전전기\))?")
ORDINAL = re.compile(r"제(\d+)기")
RECEIPT = re.compile(r"\d{14}")
COMPANY = re.compile(r"\d{8}")
VERSION_FIELDS = [
    "corp_code", "rcept_no", "scope", "period_end", "ordering_end", "fiscal_quarter", "receipt_date",
    "available_on", "max_input_available_date", "version_verified", "currency", "operating_income_q",
    "revenue_q", "history_source", "source_ref", "prior_rcept_no", "source_period_end",
    "prior_source_ref", "prior_source_available_on", "recovery_only", "is_comparative", "invalid_from",
    "operating_income_method", "revenue_method",
    "revenue_recovery_only", "revenue_invalid_from", "revenue_source_ref",
    "revenue_prior_rcept_no", "revenue_prior_source_ref", "revenue_prior_source_available_on",
    "basis_provenance",
]
UNLABELED = "UNLABELED"


@lru_cache(maxsize=4096)
def _month_start(end: date, months: int) -> date:
    return (pd.Period(end, freq="M") - months + 1).start_time.date()


@lru_cache(maxsize=4096)
def _month_end(end: date, offset: int = 0) -> date:
    return (pd.Period(end, freq="M") + offset).end_time.date()


@dataclass(frozen=True)
class Filing:
    corp_code: str
    rcept_no: str
    report_code: str
    receipt_date: date
    available_on: date
    period_end: date
    fiscal_year: int | None = None

    @property
    def quarter(self):
        return parser.QUARTER[self.report_code]

    def verified(self):
        return (bool(COMPANY.fullmatch(self.corp_code)) and bool(RECEIPT.fullmatch(self.rcept_no))
                and self.report_code in parser.QUARTER and self.period_end == _month_end(self.period_end)
                and self.period_end < self.receipt_date < self.available_on
                and self.receipt_date.strftime("%Y%m%d") == self.rcept_no[:8])


@dataclass(frozen=True)
class IncomeObservation:
    filing: Filing
    scope: str
    metric: str
    start: date
    end: date
    amount: Decimal
    precision: Decimal
    currency: str
    definition: str
    accounting_basis: str
    source: str
    reference: str
    definition_verified: bool = False
    target_quarter: int | None = None
    comparison_lag: int | None = None
    basis_provenance: str = ""

    @property
    def comparative(self):
        return self.end < self.filing.period_end

    @property
    def quarter(self):
        return self.target_quarter if self.target_quarter is not None else self.filing.quarter


def _definition(metric, account_id, account_name):
    prefix, concept = parser.account_concept(account_id)
    if prefix in {"dart", "ifrs", "ifrs-full"} and parser.CODES.get(concept) == metric:
        return f"standard:{metric}"
    label = parser.normalized_label(account_name)
    aliases = {
        parser.OPERATING: {"영업이익", "영업이익(손실)", "영업손익", "영업손실",
                           "영업이익(영업손실)", "영업이익(손익)"},
        parser.REVENUE: {"매출액", "매출", "수익(매출액)", "수익(매출)"},
    }
    return f"standard:{metric}" if label in aliases[metric] else f"label:{label}" if label else ""


def _fact_observations(facts, filing, source_ref, audit, bases=None, proof=None, earlier_annual_ends=()):
    proof = proof or {}
    for fact in facts:
        if fact.metric not in METRICS or not fact.start:
            continue
        if fact.currency != "KRW":
            audit["currency_mismatch"] += 1
            continue
        end = fact.end
        quarter = filing.quarter
        target_quarter = comparison_lag = None
        # API and statement comparisons may name earlier years. Keep the exact disclosed dates.
        if end not in [_month_end(filing.period_end, -12 * lag) for lag in range(3)]:
            close = _month_end(filing.period_end, 3 * (4 - quarter))
            earlier = {_month_end(close, -12 * lag): lag for lag in (1, 2)}
            if (quarter == 4 or end not in earlier_annual_ends or end not in earlier
                    or fact.start != _month_start(end, 12)):
                audit["comparison_period_mismatch"] += 1
                continue
            quarter = target_quarter = 4
            comparison_lag = earlier[end]
            audit["interim_annual_comparative_observed"] += 1
        if fact.start not in {_month_start(end, 3), _month_start(end, 3 * quarter)}:
            audit["duration_mismatch"] += 1
            continue
        definition = _definition(fact.metric, fact.account_id, fact.account_name)
        basis = (bases or {}).get(fact.fs_div, "")
        if not basis and fact.source == "xbrl" and parser.account_concept(fact.account_id)[0] in {
            "dart", "ifrs", "ifrs-full"
        }:
            basis = "K-IFRS"
        yield IncomeObservation(
            filing, fact.fs_div, fact.metric, fact.start, end, fact.amount, fact.precision_unit,
            fact.currency, definition, basis, fact.source, f"{source_ref}#{fact.reference}",
            fact in proof or fact.reference in proof, target_quarter=target_quarter, comparison_lag=comparison_lag,
        )


def _archive_status(observations, facts, statement_recognized):
    if observations:
        return "parsed"
    if any(fact.metric in METRICS for fact in facts):
        return "account_period_or_currency_unverified"
    return "account_not_disclosed" if statement_recognized else "statement_parse_unverified"


def original_unit_review_required(metric, amount):
    """Flag extreme statement cells for review rather than assuming a replacement scale."""
    return ((metric == parser.OPERATING and abs(amount) >= 10**14)
            or (metric == parser.REVENUE and abs(amount) >= 10**15))


def document_observations(path, *, corp_code, rcept_no, report_code, receipt_date, available_on,
                          period_end=None, source_ref=None, use_scoped_basis_declarations=False,
                          earlier_annual_ends=()):
    """Read a local filing ZIP by receipt, verifying the issuer and exact covered period."""
    status = Counter()
    audit = parser.ParserDiagnostics()
    path = io.BytesIO(path) if isinstance(path, bytes) else Path(path)
    try:
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == f"{rcept_no}.xml"]
            if len(members) != 1:
                return [], Counter(document_receipt_mismatch=1)
            member = members[0]
            root = parser.xml(archive.read(member), recover=True)
            if root is None or root.tag != "DOCUMENT":
                return [], Counter(xml_structure_unrecognized=1)
            companies = set(root.xpath("./COMPANY-NAME/@AREGCIK | ./DOCUMENT-HEADER/COMPANY-NAME/@AREGCIK"))
            if companies != {corp_code}:
                return [], Counter(document_issuer_unverified=1)
            end = dated_cover(root, "PERIODTO")
            start = dated_cover(root, "PERIODFROM")
            if (end is None or start is None or start > end
                    or (period_end is not None and end != pd.Timestamp(period_end).date())):
                return [], Counter(document_period_unverified=1)
            filing = Filing(corp_code, rcept_no, report_code, pd.Timestamp(receipt_date).date(),
                            pd.Timestamp(available_on).date(), end)
            if not filing.verified():
                return [], Counter(filing_clock_or_period_unverified=1)
            code = root.xpath("string((./DOCUMENT-NAME | ./DOCUMENT-HEADER/DOCUMENT-NAME)/@ACODE)")
            starts = {_month_start(end, filing.quarter * 3)}
            if filing.quarter < 4:
                starts.add(_month_start(end, 3))
            # Legacy covers can use the generic quarterly code for a verified half-year or Q3 filing.
            generic_interim = code == "11013" and report_code in {"11012", "11014"}
            if code and code != report_code and not generic_interim:
                return [], Counter(document_report_type_mismatch=1)
            if start not in starts:
                return [], Counter(document_duration_unverified=1)
            attachments = {}
            if filing.quarter == 4:
                for name in archive.namelist():
                    attachment = load_attachment(archive, name, corp_code, end, parser)
                    if attachment:
                        attachments[name] = attachment
        facts = parser.statement_sections(root, member, end, audit)
        facts.extend(legacy_tables(root, member, end, parser, audit))
        facts.extend(embedded_statements(root, member, end, parser, audit))
        claims = basis_claims(root, parser)
        for name, (attachment, scope) in attachments.items():
            facts.extend(embedded_statements(attachment, name, end, parser, audit, scope))
            claims.extend(basis_claims(attachment, parser))
        # Some legacy DART captions say millions while the monetary cells have
        # the digits of full-won values. Never infer a replacement scale from size.
        review = {(fact.statement, fact.fs_div) for fact in facts if fact.currency == "KRW"
                  and fact.precision_unit > 1 and original_unit_review_required(fact.metric, fact.amount)}
        if review:
            status["document_statement_unit_needs_review"] += len(review)
            facts = [fact for fact in facts if (fact.statement, fact.fs_div) not in review]
        if generic_interim and start == _month_start(end, 3):
            cumulative_start = _month_start(end, filing.quarter * 3)
            if not any(fact.start == cumulative_start and fact.end == end for fact in facts):
                return [], Counter(document_report_type_mismatch=1)
        bases = defaultdict(set)
        for scope, basis, _ in claims:
            bases[scope].add(basis)
        # The scope-specific statement controls when the document also describes a different entity.
        explicit = {scope: next(iter(values)) for scope in ("CFS", "OFS")
                    if len(values := bases[scope] or bases[None]) == 1}
        if use_scoped_basis_declarations:
            missing_basis = {fact.fs_div for fact in facts if fact.metric == parser.OPERATING
                             and fact.fs_div not in explicit and not bases[fact.fs_div]}
            if missing_basis:
                sources = [(member, root, None), *((name, *attachment) for name, attachment in attachments.items())]
                declarations = defaultdict(set)
                audit_bases = defaultdict(set)
                for scope, basis, _, strength in statement_basis_declarations(sources, parser):
                    if scope in missing_basis:
                        declarations[scope].add(basis)
                        if strength == 3:
                            audit_bases[scope].add(basis)
                for scope, claims in declarations.items():
                    # A verified same-period, same-scope audit report can resolve
                    # ambiguous general wording in the body of the filing.
                    values = audit_bases[scope] if bases[None] else claims
                    if len(values) == 1:
                        explicit[scope] = next(iter(values))
                        status["scope_specific_basis_declaration"] += 1
        roots = {member: root} | {name: data[0] for name, data in attachments.items()}
        needs_proof = [fact for fact in facts if fact.end.year == 2012 and fact.metric == parser.OPERATING]
        proof = proof_of_operating_definition(needs_proof, roots, parser, by_fact=True) if needs_proof else {}
        reference = source_ref or getattr(path, "name", rcept_no)
        obs = list(_fact_observations(facts, filing, reference, status, explicit, proof, earlier_annual_ends))
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError, zipfile.BadZipFile, etree.XMLSyntaxError):
        return [], Counter(unusable_archive=1)
    status.update(audit.reasons)
    statement_recognized = any(kind == "IS" for _, kind in audit.statement_currencies)
    status[_archive_status(obs, facts, statement_recognized)] += 1
    return obs, status


def xbrl_observations(path, filing, source_ref):
    audit = parser.ParserDiagnostics()
    status = Counter()
    try:
        facts = parser.xbrl_facts(path, filing.corp_code, filing.period_end, diagnostics=audit)
        obs = list(_fact_observations(facts, filing, source_ref, status))
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError, zipfile.BadZipFile, etree.XMLSyntaxError):
        return [], Counter(unusable_archive=1)
    status.update(audit.reasons)
    statement_recognized = any(kind == "IS" for _, _, kind, *_ in audit.account_mapping)
    status[_archive_status(obs, facts, statement_recognized)] += 1
    return obs, status


def _term(label):
    match = ORDINAL.search(parser.compact(label))
    return int(match[1]) if match else None


def _period_label(label, quarter):
    clean = parser.compact(label)
    if quarter == 4:
        return bool(ANNUAL_LABEL.fullmatch(clean))
    return bool(re.search(INTERIM[quarter], clean))


def _comparison_proof(filing, dates, periods, lag, months):
    end = _month_end(filing.period_end, -12 * lag)
    start = _month_start(end, months)
    if dates:
        return (start, end) if dates == [start, end] else None
    key = (filing.corp_code, filing.report_code, end)
    # The title/type of a separate listed receipt corroborates the earlier fiscal period.
    if any(old.available_on < filing.available_on
           and (old.fiscal_year is None or filing.fiscal_year is None
                or old.fiscal_year == filing.fiscal_year - lag) for old in periods.get(key, ())):
        return start, end
    return None


def _same_api_amount(row, left, right):
    amount = decimal(row.get(left))
    return amount is not None and amount.is_finite() and amount == decimal(row.get(right))


def _api_intervals(row, filing, periods, full_statement, audit):
    q = filing.quarter
    end = filing.period_end
    current_label = str(row.get("thstrm_nm") or "")
    current_date_text = str(row.get("thstrm_dt") or "")
    current_dates = date_matches(current_date_text)
    if current_date_text and not current_dates:
        audit["current_period_unverified"] += 1
        return
    current_lengths = {}
    if current_dates:
        for months in {3, q * 3}:
            if current_dates == [_month_start(end, months), end]:
                current_lengths["thstrm_amount"] = months
        if full_statement and current_lengths:
            current_lengths["thstrm_add_amount"] = q * 3
            if q in (2, 3):
                current_lengths["thstrm_amount"] = 3
    elif full_statement and _period_label(current_label, q):
        current_lengths = {"thstrm_amount": q * 3 if q == 4 else 3, "thstrm_add_amount": q * 3}
    # Some interim API responses repeat the cumulative amount in the three-month field.
    if (full_statement and q in (2, 3) and current_lengths.get("thstrm_amount") == 3
            and current_dates != [_month_start(end, 3), end]
            and _same_api_amount(row, "thstrm_amount", "thstrm_add_amount")):
        del current_lengths["thstrm_amount"]
        audit["api_interim_direct_amount_duplicates_ytd"] += 1
    for field, months in current_lengths.items():
        yield field, _month_start(end, months), end

    current_term = _term(current_label)
    fields = {
        "frmtrm_amount": (1, "frmtrm", (q * 3,) if q == 4 else (3, q * 3)),
        "frmtrm_q_amount": (1, "frmtrm_q", (3,)),
        "frmtrm_add_amount": (1, "frmtrm_q", (q * 3,)),
        "bfefrmtrm_amount": (2, "bfefrmtrm", (q * 3,) if q == 4 else (3, q * 3)),
    }
    for field, (lag, prefix, durations) in fields.items():
        if row.get(field) in (None, "") or not current_lengths:
            continue
        label = str(row.get(f"{prefix}_nm") or "")
        date_text = str(row.get(f"{prefix}_dt") or "")
        dates = date_matches(date_text)
        if date_text and not dates:
            audit["comparison_period_unverified"] += 1
            continue
        if field == "frmtrm_add_amount" and not label:
            label = str(row.get("frmtrm_nm") or "")
        prior_term = _term(label)
        if current_term is not None and prior_term is not None and current_term - prior_term != lag:
            audit["comparison_term_mismatch"] += 1
            continue
        if not dates and (not full_statement or not _period_label(label, q)
                          or q < 4 and field in {"frmtrm_amount", "bfefrmtrm_amount"}):
            audit["comparison_duration_unverified"] += 1
            continue
        prior_end = _month_end(end, -12 * lag)
        if (full_statement and q in (2, 3) and field == "frmtrm_q_amount"
                and dates != [_month_start(prior_end, 3), prior_end]
                and _same_api_amount(row, field, "frmtrm_add_amount")):
            audit["api_interim_direct_amount_duplicates_ytd"] += 1
            continue
        matched = {_comparison_proof(filing, dates, periods, lag, months) for months in durations} - {None}
        if len(matched) != 1:
            audit["comparison_period_unverified"] += 1
            continue
        start, prior_end = matched.pop()
        yield field, start, prior_end


def _api_observations(rows, filing, scope, periods, source_ref, full_statement, audit, *, first_row=0):
    for loc, row in enumerate(rows, start=first_row):
        if (str(row.get("corp_code")) != filing.corp_code or str(row.get("rcept_no")) != filing.rcept_no
                or str(row.get("reprt_code")) != filing.report_code or row.get("fs_div") not in {None, "", scope}
                or filing.fiscal_year is not None and str(row.get("bsns_year")) != str(filing.fiscal_year)):
            audit["api_receipt_mismatch"] += 1
            continue
        if (row.get("currency") != "KRW" or row.get("account_detail") not in {None, "", "-"}
                or row.get("sj_div") not in {"IS", "CIS"}):
            continue
        account = row.get("account_id") or ""
        label = row.get("account_nm") or ""
        metric = parser.statement_metric(account, label, scope, row["sj_div"])
        if metric not in METRICS:
            continue
        definition = _definition(metric, account, label)
        basis = "K-IFRS" if parser.account_concept(account)[0] in {"dart", "ifrs", "ifrs-full"} and full_statement else ""
        for field, start, end in _api_intervals(row, filing, periods, full_statement, audit):
            amount = decimal(row.get(field))
            if amount is None or not amount.is_finite():
                continue
            yield IncomeObservation(
                filing, scope, metric, start, end, amount, Decimal(1), "KRW", definition, basis, "api",
                f"{source_ref}#list[{loc}].{field}",
            )


def _reporting_year(filing):
    """Calendar year in which the fiscal year of the reporting filing ends."""
    return _month_end(filing.period_end, 3 * (4 - filing.quarter)).year


def _new_definition_only(*observations):
    # FY2013+ filings present both their current and comparative periods under the post-2012 definition.
    return all(_reporting_year(obs.filing) >= 2013 for obs in observations)


def _provenance(*observations):
    return ";".join(sorted({obs.basis_provenance or ("printed" if obs.accounting_basis else "none")
                            for obs in observations}))


def resolve_empty_bases(observations, audit=None):
    """Give operating-income observations that print no accounting basis a verifiable one.

    An accounting basis cannot change inside an issuer's fiscal year, so an empty label may take
    (1) the single label printed by the same receipt and scope, else (2) the single label of the same
    issuer, scope and reporting fiscal year when that year is not a K-GAAP/K-IFRS transition year.
    Anything else stays unlabeled but may only be differenced against other unlabeled operands of the
    same issuer, scope, fiscal year and lag; transition years and conflicting labels remain excluded.
    """
    audit = audit if audit is not None else Counter()
    receipt_labels, year_labels, corp_labels = defaultdict(set), defaultdict(set), defaultdict(set)
    for obs in observations:
        if obs.accounting_basis and obs.accounting_basis != UNLABELED:
            year = _reporting_year(obs.filing)
            receipt_labels[obs.filing.rcept_no, obs.scope].add(obs.accounting_basis)
            year_labels[obs.filing.corp_code, obs.scope, year].add(obs.accounting_basis)
            corp_labels[obs.filing.corp_code, year].add(obs.accounting_basis)
    resolved = []
    for obs in observations:
        if (obs.metric != parser.OPERATING or obs.accounting_basis not in ("", UNLABELED)
                or obs.currency != "KRW"):
            resolved.append(obs)
            continue
        corp, year = obs.filing.corp_code, _reporting_year(obs.filing)
        same_receipt = receipt_labels.get((obs.filing.rcept_no, obs.scope), set())
        same_year = year_labels.get((corp, obs.scope, year), set())
        transition = len(corp_labels.get((corp, year), set())) > 1
        if len(same_receipt) == 1:
            basis, source = next(iter(same_receipt)), "same_receipt_scope"
        elif same_receipt:
            audit["empty_basis_receipt_label_conflict"] += 1
            basis, source = "", ""
        elif len(same_year) == 1 and not transition:
            basis, source = next(iter(same_year)), "same_issuer_scope_fiscal_year"
        elif same_year or transition:
            audit["empty_basis_transition_or_conflicting_year"] += 1
            basis, source = "", ""
        else:
            basis, source = UNLABELED, "unlabeled_fiscal_year_chain"
        if basis:
            audit[f"empty_basis_{source}"] += 1
            obs = replace(obs, accounting_basis=basis, basis_provenance=source)
        resolved.append(obs)
    return resolved


def _basis_compatible(left, right):
    return left == right or {left, right} == {"K-IFRS", UNLABELED}


def _close(left, right):
    return abs(left.amount - right.amount) <= max(left.precision, right.precision) / 2


def _fy2012_q4_definition_paths(current, by_interval, amendments, available, standard_prior):
    """Definition-consistent FY2012 Q4 = annual minus 9M, when the original 9M cannot be proven comparable.

    The FY2012 annual report uses the post-2012 operating-income definition while its own interim reports
    may not. A 9M operand is accepted only (1) as the FY2013 Q3 comparative, which uses the new definition,
    or (3) as the original 9M once the FY2013 comparatives reproduce the original FY2012 quarters, which
    shows that the definition did not change for this issuer. Disagreeing paths are excluded.
    """
    if not (current.metric == parser.OPERATING and not current.comparative and current.quarter == 4
            and current.end.year == 2012 and current.start == _month_start(current.end, 12)
            and current.accounting_basis in ("K-IFRS", UNLABELED)):
        return None, "not_fy2012_annual"
    base = _interval_key(current)[:4]
    nine = by_interval.get((*base, current.start, _month_end(current.end, -3)), ())

    def usable(obs, on):
        return not any(cutoff <= on for end in {obs.end, obs.filing.period_end}
                       if (cutoff := _amendment_cutoff(current.filing.corp_code, end, obs.filing.available_on,
                                                       amendments)) is not None)

    results = []
    for obs in nine:
        if (_lag(obs) == 1 and _reporting_year(obs.filing) >= 2013 and obs.definition == current.definition
                and _basis_compatible(obs.accounting_basis, current.accounting_basis)):
            on = max(available, obs.filing.available_on)
            if usable(current, on) and usable(obs, on):
                results.append((current.amount - obs.amount, on, obs, (obs,), "cumulative_difference_restated_9m"))
    if standard_prior is not None:
        slots = [(_month_start(_month_end(current.start, 3 * q - 1), 3), _month_end(current.start, 3 * q - 1))
                 for q in (1, 2, 3)] + [(current.start, _month_end(current.start, 5)),
                                        (current.start, _month_end(current.start, 8))]
        pairs, disagree = {}, False
        for start, end in slots:
            rows = by_interval.get((*base, start, end), ())
            old = [obs for obs in rows if _lag(obs) == 0 and _reporting_year(obs.filing) == 2012]
            new = [obs for obs in rows if _lag(obs) == 1 and _reporting_year(obs.filing) >= 2013
                   and obs.definition == current.definition]
            matched = []
            for restated in new:
                if any(_close(restated, original) for original in old):
                    matched.append(restated)
                if old and not any(_close(restated, original) for original in old):
                    disagree = True
            if matched:
                pairs[start, end] = min(matched, key=lambda obs: (obs.filing.available_on, obs.reference))
        quarters = [pairs.get(slot) for slot in slots[:3]]
        covers = []
        if pairs.get(slots[4]):
            covers.append([pairs[slots[4]]])
        if all(quarters):
            covers.append(quarters)
        if pairs.get(slots[3]) and quarters[2]:
            covers.append([pairs[slots[3]], quarters[2]])
        if not disagree and covers and standard_prior.accounting_basis == current.accounting_basis:
            best = min(covers, key=lambda group: max(obs.filing.available_on for obs in group))
            on = max(available, *(obs.filing.available_on for obs in best))
            if all(usable(obs, on) for obs in (current, standard_prior, *best)):
                results.append((current.amount - standard_prior.amount, on, standard_prior, tuple(best),
                                "cumulative_difference_definition_invariant"))
    if not results:
        return None, "no_definition_consistent_nine_month"
    if len({round(result[0]) for result in results}) > 1:
        return None, "definition_consistent_paths_conflict"
    return min(results, key=lambda result: (result[1], result[4])), ""


def _consistent(observations):
    best = min(observations, key=lambda row: (row.precision, not row.accounting_basis, row.reference))
    known_bases = {row.accounting_basis for row in observations if row.accounting_basis}
    if len(known_bases) <= 1 and all(
        abs(best.amount - row.amount) <= max(best.precision, row.precision) / 2 for row in observations
    ):
        return best
    return None


def _interval_key(obs):
    return obs.filing.corp_code, obs.scope, obs.metric, obs.currency, obs.start, obs.end


def _lag(obs):
    if obs.comparison_lag is not None:
        return obs.comparison_lag
    return obs.filing.period_end.year - obs.end.year


def _amendment_cutoff(corp_code, period_end, before, amendments):
    key = (corp_code, period_end)
    dates = amendments.get(key, ())
    index = bisect_right(dates, before)
    return dates[index] if index < len(dates) else None


def quarter_versions(observations, *, amendments=None):
    """Create direct, comparative and cumulative-difference vintages with separate source and target dates."""
    amendments = amendments or {}
    audit = Counter()
    observations = resolve_empty_bases(observations, audit)
    groups = defaultdict(list)
    for obs in observations:
        groups[(*_interval_key(obs), obs.filing.rcept_no)].append(obs)
    accepted = []
    for group in groups.values():
        if (best := _consistent(group)) is None:
            audit["conflicting_receipt_values"] += 1
        else:
            accepted.append(best)
    by_interval = defaultdict(list)
    for obs in accepted:
        by_interval[_interval_key(obs)].append(obs)

    candidates = defaultdict(list)
    for current in accepted:
        filing = current.filing
        prior = None
        method = "comparative_direct" if current.comparative else "direct"
        amount = current.amount
        available = filing.available_on
        invalid_dates = []
        if current.comparative:
            invalid_dates.extend(_amendment_cutoff(filing.corp_code, end, available, amendments)
                                 for end in (current.end, filing.period_end))
        if current.start != _month_start(current.end, 3):
            previous_end = _month_end(current.end, -3)
            prior_key = (*_interval_key(current)[:4], current.start, previous_end)
            same_definition = [obs for obs in by_interval.get(prior_key, ())
                               if current.definition and obs.definition == current.definition
                               and current.accounting_basis and obs.accounting_basis == current.accounting_basis
                               and _lag(obs) == _lag(current) and obs.filing.available_on <= available]
            # A comparative operand can be invalidated by a correction to its source or target quarter.
            eligible = [
                obs for obs in same_definition
                if not any(
                    cutoff <= available
                    for period_end in {obs.end, obs.filing.period_end}
                    if (cutoff := _amendment_cutoff(filing.corp_code, period_end, obs.filing.available_on,
                                                    amendments)) is not None
                )
            ]
            standard = None
            if eligible:
                latest = max(obs.filing.available_on for obs in eligible)
                prior = _consistent([obs for obs in eligible if obs.filing.available_on == latest])
                if prior is None:
                    audit["cumulative_operand_conflict"] += 1
                    continue
                standard = prior
            needs_review = (current.metric == parser.OPERATING and current.accounting_basis in ("K-IFRS", UNLABELED)
                            and current.end.year == 2012 and current.quarter == 4
                            and not (standard and current.definition_verified and standard.definition_verified)
                            and not (standard and _new_definition_only(current, standard)))
            if standard is None or needs_review:
                cross, reason = _fy2012_q4_definition_paths(current, by_interval, amendments, available, standard)
                if cross is None:
                    audit["operating_income_policy_review_2012" if standard else "cumulative_operand_unverified"] += 1
                    if reason == "definition_consistent_paths_conflict":
                        audit[reason] += 1
                    continue
                amount, available, prior, evidence, method = cross
                audit[f"fy2012_q4_{method}"] += 1
                proof = json.dumps({"operands": [dict(receipt=obs.filing.rcept_no, reference=obs.reference,
                                                      start=obs.start.isoformat(), end=obs.end.isoformat(),
                                                      amount_krw=str(obs.amount))
                                                 for obs in (current, prior, *evidence)]}, ensure_ascii=False)
                invalid_dates.extend(
                    _amendment_cutoff(filing.corp_code, end, available, amendments)
                    for end in (current.end, prior.end, prior.filing.period_end, filing.period_end,
                                *(o.filing.period_end for o in evidence)))
                key = (filing.corp_code, current.scope, current.end, filing.rcept_no, available, current.metric)
                invalid = min((day for day in invalid_dates if day is not None), default=None)
                candidates[key].append((current, prior, method, amount, invalid, proof))
                continue
            amount -= prior.amount
            if current.accounting_basis == UNLABELED:
                # Without a printed basis, the subtraction must reproduce the same receipt's printed quarter.
                printed = [obs for obs in by_interval.get((*_interval_key(current)[:4], _month_start(current.end, 3),
                                                           current.end), ())
                           if obs.filing.rcept_no == filing.rcept_no]
                if any(abs(obs.amount - amount) > max(obs.precision, current.precision, prior.precision) / 2
                       for obs in printed):
                    audit["unlabeled_difference_printed_mismatch"] += 1
                    continue
            method = "comparative_cumulative_difference" if current.comparative else "cumulative_difference"
            invalid_dates.extend(_amendment_cutoff(filing.corp_code, end, available, amendments)
                                 for end in (current.end, prior.end, prior.filing.period_end, filing.period_end))
        key = (filing.corp_code, current.scope, current.end, filing.rcept_no, available, current.metric)
        invalid = min((day for day in invalid_dates if day is not None), default=None)
        candidates[key].append((current, prior, method, amount, invalid, None))

    output = {}
    for key, rows in candidates.items():
        direct = [row for row in rows if row[1] is None]
        if len(direct) == 1 and any(
            prior is not None and current.quarter == 2 and direct[0][0].source == "document"
            and direct[0][0].definition == current.definition
            and direct[0][0].accounting_basis == current.accounting_basis
            and direct[0][3] == prior.amount and direct[0][3] != amount
            for current, prior, _, amount, _, _ in rows
        ):
            # Some originals print Q1 again in the Q2 cell. The two ways of
            # reading this receipt disagree, so leave it for independent evidence.
            audit["direct_quarter_repeats_prior_against_cumulative"] += 1
            continue
        # Prefer the printed quarter to a subtraction for the same receipt and target quarter.
        selected = direct or rows
        if len({row[3] for row in selected}) != 1:
            audit["conflicting_quarter_values"] += 1
            continue
        current, prior, method, amount, invalid, proof = min(selected, key=lambda row: row[0].reference)
        filing = current.filing
        corp, scope, end, receipt, available, metric = key
        result = output.setdefault(key[:-1], {})
        if not result or metric == parser.OPERATING:
            result.update(
                corp_code=corp, rcept_no=receipt, scope=scope, period_end=end, ordering_end=end,
                fiscal_quarter=current.quarter, receipt_date=filing.receipt_date, available_on=available,
                max_input_available_date=available, version_verified=True, currency=current.currency,
                history_source=f"{current.source}_{method}", source_ref=current.reference,
                source_period_end=filing.period_end, prior_rcept_no=prior.filing.rcept_no if prior else None,
                prior_source_ref=prior.reference if prior else None,
                prior_source_available_on=prior.filing.available_on if prior else None,
                recovery_only=current.comparative or prior is not None, is_comparative=current.comparative,
                invalid_from=invalid, basis_provenance=_provenance(*(o for o in (current, prior) if o)),
                interval_evidence=proof,
            )
        result[f"{metric}_q"] = float(amount)
        result[f"{metric}_method"] = method
        if metric == parser.REVENUE:
            result.update(
                revenue_recovery_only=current.comparative or prior is not None, revenue_invalid_from=invalid,
                revenue_source_ref=current.reference, revenue_prior_rcept_no=prior.filing.rcept_no if prior else None,
                revenue_prior_source_ref=prior.reference if prior else None,
                revenue_prior_source_available_on=prior.filing.available_on if prior else None,
            )
        audit[method] += 1

    versions = pd.DataFrame(output.values(), columns=[*VERSION_FIELDS, "interval_evidence"])
    for field in ("period_end", "ordering_end", "receipt_date", "available_on", "max_input_available_date",
                  "source_period_end", "prior_source_available_on", "invalid_from",
                  "revenue_prior_source_available_on", "revenue_invalid_from"):
        versions[field] = pd.to_datetime(versions[field]).astype("datetime64[ns]")
    return versions, audit


def _present(path):
    # LFS pointers must not be passed to the receipt parsers.
    return path.is_file() and path.stat().st_size > 160


def _clock_tables(root, target_paths):
    base = root / "data/processed"
    timing = base / "09_pre_eda_financial_readiness/followup/filing_timing.parquet"
    ledger = base / "filing_and_valuation/10_filing_financials/filing_receipts_full.parquet"
    parts = []
    if _present(timing):
        table = pd.read_parquet(timing, columns=[
            "corp_code", "rcept_no", "source_reprt_code", "source_bsns_year", "receipt_date", "available_on",
            "reported_period_month", "verified_report_period_end", "receipt_date_disagrees", "is_amendment",
        ])
        table = table.loc[~table.receipt_date_disagrees.fillna(True)].copy()
        table["period_end"] = table.verified_report_period_end.combine_first(
            table.reported_period_month + pd.offsets.MonthEnd(0))
        parts.append(table.rename(columns={"source_reprt_code": "report_code", "source_bsns_year": "fiscal_year"}))
    if _present(ledger):
        table = pd.read_parquet(ledger, columns=[
            "corp_code", "rcept_no", "report_code", "receipt_date", "available_date", "report_period_end",
            "correction_tag",
        ]).rename(columns={"available_date": "available_on", "report_period_end": "period_end"})
        table["is_amendment"] = table.correction_tag.fillna("").ne("")
        parts.append(table)
    for path in target_paths:
        if _present(path):
            fields = ["corp_code", "receipt", "reprt_code", "receipt_date", "available_on", "period_end", "bsns_year"]
            parts.append(pd.read_parquet(path, columns=fields).rename(columns={
                "receipt": "rcept_no", "reprt_code": "report_code", "bsns_year": "fiscal_year",
            }))
    return parts


def _receipt_metadata(root, target_paths, corp_codes):
    parts = _clock_tables(root, target_paths)
    if not parts:
        return {}, {}, {}
    fields = ["corp_code", "rcept_no", "report_code", "receipt_date", "available_on", "period_end"]
    table = pd.concat(parts, ignore_index=True).reindex(columns=[*fields, "fiscal_year", "is_amendment"])
    if corp_codes is not None:
        table = table.loc[table.corp_code.isin(corp_codes)].copy()
    for field in fields[3:]:
        table[field] = pd.to_datetime(table[field], errors="coerce").dt.date
    table = table.loc[table.report_code.isin(parser.QUARTER)].dropna(subset=fields).drop_duplicates()
    table["is_amendment"] = table.is_amendment.eq(True)
    unique = table[fields].drop_duplicates()
    conflict = set(unique.loc[unique.rcept_no.duplicated(keep=False), "rcept_no"])
    years = table.loc[table.fiscal_year.notna(), ["rcept_no", "fiscal_year"]].drop_duplicates()
    conflict.update(years.loc[years.rcept_no.duplicated(keep=False), "rcept_no"])
    years = years.loc[~years.rcept_no.isin(conflict)].set_index("rcept_no").fiscal_year.to_dict()
    by_period, amendment_dates = defaultdict(list), defaultdict(set)
    amended = set(table.loc[table.is_amendment, "rcept_no"])
    filings = {}
    for row in unique.loc[~unique.rcept_no.isin(conflict)].itertuples(index=False, name=None):
        fiscal_year = years.get(row[1])
        filing = Filing(*row, int(fiscal_year) if fiscal_year is not None else None)
        if not filing.verified():
            continue
        filings[filing.rcept_no] = filing
        by_period[filing.corp_code, filing.report_code, filing.period_end].append(filing)
        if filing.rcept_no in amended:
            amendment_dates[filing.corp_code, filing.period_end].add(filing.available_on)
    return filings, by_period, {key: sorted(values) for key, values in amendment_dates.items()}


def _receipt_responses(run, filings, periods, audit):
    index = run / "raw_response_index.csv"
    if not _present(index):
        audit["missing_api_index"] += 1
        return
    with index.open(encoding="utf-8-sig", newline="") as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            receipt = row["returned_receipts"]
            if row["state"] != "listed_receipt_match" or receipt not in filings:
                audit["api_response_ineligible"] += 1
                continue
            groups[row["archive"]].append(row)
    for name, entries in groups.items():
        path = run / name
        if not _present(path):
            audit["missing_api_archive"] += 1
            continue
        with zipfile.ZipFile(path) as archive:
            for entry in entries:
                request = dict(item.split("=", 1) for item in entry["request_key"].split("&"))
                filing = filings[entry["returned_receipts"]]
                scope = request.get("fs_div")
                if (scope not in {"CFS", "OFS"} or request.get("corp_code") != filing.corp_code
                        or request.get("reprt_code") != filing.report_code or filing.fiscal_year is not None
                        and request.get("bsns_year") != str(filing.fiscal_year)):
                    audit["api_request_filing_mismatch"] += 1
                    continue
                raw = gzip.decompress(archive.read(entry["member"]))
                if hashlib.sha256(raw).hexdigest() != entry["response_sha256"]:
                    audit["api_response_digest_mismatch"] += 1
                    continue
                rows = json.loads(raw).get("list") or []
                yield from _api_observations(rows, filing, scope, periods,
                                             f"{run.name}/{name}/{entry['member']}", True, audit)
                audit["api_responses_read"] += 1


def _source_account_rows(path, filings, periods, audit):
    required = ["corp_code", "rcept_no", "reprt_code", "bsns_year", "requested_scope", "fs_div",
                "receipt_status", "sj_div", "account_id", "account_nm", "account_detail", "currency",
                "thstrm_nm", "thstrm_amount", "thstrm_add_amount", "frmtrm_nm", "frmtrm_amount",
                "frmtrm_q_nm", "frmtrm_q_amount", "frmtrm_add_amount", "bfefrmtrm_nm", "bfefrmtrm_amount"]
    names = set(pq.ParquetFile(path).schema_arrow.names)
    if not set(required).issubset(names):
        audit["api_source_columns_missing"] += 1
        return
    columns = required + [f for f in ("thstrm_dt", "frmtrm_dt", "frmtrm_q_dt", "bfefrmtrm_dt") if f in names]
    rows = pd.read_parquet(path, columns=columns, filters=[
        ("receipt_status", "=", "listed_receipt_match"), ("currency", "=", "KRW"), ("sj_div", "in", ["IS", "CIS"]),
    ])
    rows = rows.loc[rows.rcept_no.isin(filings)].astype(object).where(lambda d: pd.notna(d), None)
    for (receipt, scope), section in rows.groupby(["rcept_no", "requested_scope"], sort=False):
        if scope in {"CFS", "OFS"}:
            yield from _api_observations(section.to_dict("records"), filings[receipt], scope, periods,
                                         f"{path.parent.name}/{path.name}/{receipt}/{scope}", True, audit)
    audit["api_source_accounts_read"] += len(rows)


def _multi_accounts(paths, filings, periods, audit):
    for path in paths:
        if not _present(path):
            continue
        try:
            rows = json.loads(path.read_bytes()).get("list") or []
        except (UnicodeError, ValueError, OSError):
            audit["api_json_unusable"] += 1
            continue
        for location, row in enumerate(rows):
            filing = filings.get(str(row.get("rcept_no")))
            scope = row.get("fs_div")
            if filing and scope in {"CFS", "OFS"}:
                yield from _api_observations([row], filing, scope, periods, path.name, False, audit,
                                             first_row=location)
        audit["api_multi_responses_read"] += 1


def _cached_full_statements(folder, filings, periods, audit):
    for path in sorted(folder.glob("fnlttSinglAcntAll.json__*.json")):
        if not _present(path):
            continue
        try:
            rows = json.loads(path.read_bytes()).get("list") or []
        except (UnicodeError, ValueError, OSError):
            audit["api_cache_unusable"] += 1
            continue
        if not rows:
            audit["api_cache_empty"] += 1
            continue
        core = {(row.get("rcept_no"), row.get("corp_code"), row.get("reprt_code"), row.get("bsns_year"))
                for row in rows}
        if len(core) != 1:
            audit["api_cache_identity_ambiguous"] += 1
            continue
        receipt, corp, code, year = core.pop()
        filing = filings.get(receipt)
        if not filing or not all(isinstance(value, str) for value in (corp, code, year)):
            audit["api_cache_receipt_unverified"] += 1
            continue
        # The cache basename authenticates the original request scope even when the
        # response omits fs_div. The sorted request key is the STEP 18 cache format.
        scopes = []
        for scope in ("CFS", "OFS"):
            query = f"bsns_year={year}&corp_code={corp}&fs_div={scope}&reprt_code={code}"
            token = hashlib.sha256(query.encode("utf-8")).hexdigest()
            if path.name in {f"fnlttSinglAcntAll.json__{key}.json" for key in (query, token)}:
                scopes.append(scope)
        if len(scopes) != 1:
            audit["api_cache_scope_unverified"] += 1
            continue
        yield from _api_observations(rows, filing, scopes[0], periods,
                                     f"{folder.parent.name}/{folder.name}/{path.name}", True, audit)
        audit["api_cache_responses_read"] += 1


def _bulk_observations(path, filings, audit, *, receipt_subset=None):
    """Read rows already linked to number-preserving receipts by the bulk ledger audit."""
    required = [
        "corp_code", "rcept_no", "reprt_code", "receipt_date", "available_on", "fs_div", "currency",
        "normalized_account", "normalized_amount", "period_start", "period_end", "source_sha256",
        "source_document", "source_location", "parser_version", "validation_status", "value_role",
        "account_id", "account_nm", "sj_div", "period_type",
    ]
    if not set(required).issubset(pq.ParquetFile(path).schema_arrow.names):
        audit["bulk_provenance_columns_missing"] += 1
        return
    rows = pd.read_parquet(path, columns=required, filters=[
        ("parser_version", "in", ["opendart-bulk-ledger-1", "opendart-bulk-pl-2"]),
        ("validation_status", "=", "parsed"),
        ("currency", "=", "KRW"), ("value_role", "in", ["current", "prior", "prior2"]),
        ("normalized_account", "in", list(METRICS)), ("sj_div", "in", ["IS", "CIS"]),
    ])
    verified_receipts = filings.keys() if receipt_subset is None else filings.keys() & receipt_subset
    rows = rows.loc[rows.rcept_no.isin(verified_receipts) & rows.fs_div.isin(["CFS", "OFS"])]
    rows = rows.dropna(subset=["source_sha256", "source_location", "source_document", "period_start", "period_end"])
    periods = {(filing.corp_code, filing.period_end, filing.quarter) for filing in filings.values()
               if filing.verified()}
    for row in rows.itertuples(index=False):
        filing = filings[row.rcept_no]
        end, start = row.period_end, row.period_start
        lag = {"current": 0, "prior": 1, "prior2": 2}[row.value_role]
        target = 4 if lag and row.period_type == "year" else filing.quarter
        expected = _month_end(filing.period_end, 3 * (target - filing.quarter) - 12 * lag)
        if (not filing.verified() or row.corp_code != filing.corp_code or row.reprt_code != filing.report_code
                or end != expected or row.receipt_date != filing.receipt_date or row.available_on != filing.available_on
                or not re.fullmatch(r"[0-9a-f]{64}", row.source_sha256)
                or start not in {_month_start(end, 3), _month_start(end, 3 * target)}):
            audit["bulk_receipt_context_mismatch"] += 1
            continue
        if lag and (row.parser_version != "opendart-bulk-pl-2" or (row.corp_code, end, target) not in periods
                    or (row.period_type == "year" and start != _month_start(end, 12))
                    or (lag == 2 and row.period_type != "year")):
            audit["bulk_comparative_context_unverified"] += 1
            continue
        amount = decimal(row.normalized_amount)
        if amount is None or not amount.is_finite():
            continue
        account, label = row.account_id or "", row.account_nm or ""
        if not isinstance(account, str) or not isinstance(label, str):
            continue
        if parser.statement_metric(account, label, row.fs_div, row.sj_div) != row.normalized_account:
            audit["bulk_account_definition_unverified"] += 1
            continue
        definition = _definition(row.normalized_account, account, label)
        basis = "K-IFRS" if parser.account_concept(account)[0] in {"dart", "ifrs", "ifrs-full"} else ""
        audit["bulk_receipt_rows_read"] += 1
        audit[f"bulk_{row.value_role}_rows_read"] += 1
        yield IncomeObservation(
            filing, row.fs_div, row.normalized_account, start, end, amount, Decimal(1), row.currency, definition,
            basis, "bulk", f"{row.source_document}#{row.source_location}@{row.source_sha256}",
            target_quarter=target if lag else None, comparison_lag=lag if lag else None,
        )


def _filing_fact_observations(path, filings, audit, *, receipt_from=None, receipt_before=None):
    """Read verified statement facts from the materialized STEP 10 receipt ledger."""
    columns = ["corp_code", "rcept_no", "report_code", "receipt_date", "available_date", "report_period_end",
               "fiscal_quarter", "fs_div", "metric", "start", "end", "currency", "amount", "precision_unit",
               "source", "reference", "period_role", "source_check"]
    filters = [
        ("metric", "in", sorted(METRICS)), ("currency", "=", "KRW"), ("fs_div", "in", ["CFS", "OFS"]),
        ("source", "in", ["xbrl", "document"]),
        ("source_check", "in", ["matched_document", "xbrl_only", "document_only",
                                "document_resolves_xbrl_ambiguity"]),
    ]
    if receipt_from:
        filters.append(("receipt_date", ">=", receipt_from))
    if receipt_before:
        filters.append(("receipt_date", "<", receipt_before))
    rows = pd.read_parquet(path, columns=columns, filters=filters)
    for row in rows.itertuples(index=False):
        filing = filings.get(row.rcept_no)
        audit["filing_fact_rows_read"] += 1
        if (not filing or row.corp_code != filing.corp_code or row.report_code != filing.report_code
                or row.fiscal_quarter != filing.quarter or row.receipt_date != filing.receipt_date.isoformat()
                or row.available_date != filing.available_on.isoformat()
                or row.report_period_end != filing.period_end.isoformat() or not row.reference):
            audit["filing_fact_receipt_unverified"] += 1
            continue
        try:
            start, end = date.fromisoformat(row.start), date.fromisoformat(row.end)
        except (TypeError, ValueError):
            audit["filing_fact_period_unverified"] += 1
            continue
        role = "current" if end == filing.period_end else "comparative"
        if row.period_role != role or end not in {_month_end(filing.period_end, -12 * lag) for lag in range(3)}:
            audit["filing_fact_period_unverified"] += 1
            continue
        if start != _month_start(end, 3):
            # The materialized ledger lacks the account taxonomy and basis required for differencing.
            audit["filing_fact_not_direct_quarter"] += 1
            continue
        amount, precision = decimal(row.amount), decimal(row.precision_unit)
        if (amount is None or precision is None or not amount.is_finite() or not precision.is_finite()
                or precision <= 0):
            audit["filing_fact_amount_unverified"] += 1
            continue
        audit["filing_fact_direct_accepted"] += 1
        yield IncomeObservation(
            filing, row.fs_div, row.metric, start, end, amount, precision, row.currency, "", "", "filing_ledger",
            f"{path.as_posix()}#{row.rcept_no}/{row.source}/{row.reference}",
        )


def _archive_job(job):
    path, filing, kind, reference = job
    if kind == "xbrl":
        return xbrl_observations(path, filing, reference)
    return document_observations(
        path, corp_code=filing.corp_code, rcept_no=filing.rcept_no, report_code=filing.report_code,
        receipt_date=filing.receipt_date, available_on=filing.available_on, period_end=filing.period_end,
        source_ref=reference,
    )


def read_local_observations(root, *, corp_codes=None, api_runs=(), api_accounts=(), api_json_caches=(), linked_bulk=(),
                            filing_facts=(), filing_facts_receipt_from=None, filing_facts_receipt_before=None,
                            archive_roots=(), receipt_targets=(), archive_receipt_from=None,
                            archive_receipt_before=None, workers=5):
    """Read only materialized files and return interval observations plus the receipt audit."""
    root = Path(root)
    api_runs = tuple(map(Path, api_runs))
    api_accounts = tuple(map(Path, api_accounts))
    targets = [*map(Path, receipt_targets), *(p / "receipt_targets.parquet" for p in api_runs)]
    filings, periods, amendments = _receipt_metadata(root, targets, corp_codes)
    api_audit = Counter(verified_receipts=len(filings))
    observations = []
    for run in api_runs:
        observations.extend(_receipt_responses(run, filings, periods, api_audit))
    for path in api_accounts:
        if _present(path):
            observations.extend(_source_account_rows(path, filings, periods, api_audit))
        else:
            api_audit["missing_api_source_accounts"] += 1
    for folder in map(Path, api_json_caches):
        observations.extend(_cached_full_statements(folder, filings, periods, api_audit))
    bulk_audit = Counter()
    for path in map(Path, linked_bulk):
        if _present(path):
            observations.extend(_bulk_observations(path, filings, bulk_audit))
        else:
            bulk_audit["missing_bulk_receipt_accounts"] += 1
    filing_audit = Counter()
    for path in map(Path, filing_facts):
        if _present(path):
            observations.extend(_filing_fact_observations(
                path, filings, filing_audit, receipt_from=filing_facts_receipt_from,
                receipt_before=filing_facts_receipt_before,
            ))
        else:
            filing_audit["missing_filing_facts_ledger"] += 1
    raw = root / "data/raw/dart/_raw"
    observations.extend(_multi_accounts(sorted(raw.glob("fnlttMultiAcnt*.json")), filings, periods, api_audit))
    archive_roots = [
        root / "data/raw/30_integrated_financial_features/receipts",
        raw / "pit",
        *map(Path, archive_roots),
    ]
    archive_audit = Counter()
    jobs, fingerprints = [], set()
    for folder in archive_roots:
        for path in sorted(folder.rglob("*.zip")):
            receipt = path.name.split(".")[0]
            if not RECEIPT.fullmatch(receipt):
                continue
            if archive_receipt_from and receipt[:8] < archive_receipt_from:
                continue
            if archive_receipt_before and receipt[:8] >= archive_receipt_before:
                continue
            filing = filings.get(receipt)
            if not filing or not _present(path):
                archive_audit["archive_receipt_or_body_missing"] += 1
                continue
            kind = "xbrl" if "xbrl" in path.parent.name.lower() or ".xbrl." in path.name else "document"
            reference = str(path.resolve().relative_to(root.resolve())) if path.resolve().is_relative_to(root.resolve()) else path.name
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            key = (receipt, kind, digest)
            if key not in fingerprints:
                fingerprints.add(key)
                jobs.append((path, filing, kind, reference))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for obs, counters in pool.map(_archive_job, jobs):
            observations.extend(obs)
            archive_audit.update(counters)
    return observations, amendments, {"api": api_audit, "archive": archive_audit, "bulk": bulk_audit,
                                      "filing_ledger": filing_audit}


def recover_history(root, **sources):
    """Return quarterly PIT vintages and a source/check/count audit table."""
    observations, amendments, audit = read_local_observations(root, **sources)
    versions, audit["quarterization"] = quarter_versions(observations, amendments=amendments)
    return versions, pd.DataFrame(
        [(source, check, count) for source, counts in audit.items() for check, count in sorted(counts.items())],
        columns=["source", "check", "count"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--api-run", type=Path, action="append", default=[])
    cli.add_argument("--api-accounts", type=Path, action="append", default=[])
    cli.add_argument("--api-json-cache", type=Path, action="append", default=[])
    cli.add_argument("--linked-bulk", type=Path, action="append", default=[])
    cli.add_argument("--filing-facts", type=Path, action="append", default=[])
    cli.add_argument("--filing-facts-receipt-from", help="Inclusive ledger receipt date in YYYY-MM-DD format")
    cli.add_argument("--filing-facts-receipt-before", help="Exclusive ledger receipt date in YYYY-MM-DD format")
    cli.add_argument("--archive-root", type=Path, action="append", default=[])
    cli.add_argument("--receipt-targets", type=Path, action="append", default=[])
    cli.add_argument("--archive-receipt-from", help="Inclusive DART receipt date in YYYYMMDD format")
    cli.add_argument("--archive-receipt-before", help="Exclusive DART receipt date in YYYYMMDD format")
    cli.add_argument("--corp-file", type=Path, help="Read only the corp_code column of this Parquet")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--audit", type=Path, required=True)
    args = cli.parse_args()
    corp_codes = None if args.corp_file is None else set(pd.read_parquet(args.corp_file, columns=["corp_code"]).corp_code)
    versions, audit = recover_history(
        args.root, corp_codes=corp_codes, api_runs=args.api_run, api_accounts=args.api_accounts,
        api_json_caches=args.api_json_cache,
        linked_bulk=args.linked_bulk, archive_roots=args.archive_root, receipt_targets=args.receipt_targets,
        filing_facts=args.filing_facts, filing_facts_receipt_from=args.filing_facts_receipt_from,
        filing_facts_receipt_before=args.filing_facts_receipt_before,
        archive_receipt_from=args.archive_receipt_from, archive_receipt_before=args.archive_receipt_before,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(args.output.suffix + ".tmp")
    versions.to_parquet(staging, index=False)
    audit.to_csv(args.audit, index=False)
    staging.replace(args.output)
    print(f"Recovered {len(versions):,} quarterly vintages")


if __name__ == "__main__":
    main()
