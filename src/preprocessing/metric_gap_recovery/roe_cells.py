"""Extract parent-attributable net income and equity cells from every saved account source."""

import glob
from pathlib import Path

import duckdb
import pandas as pd

STAGE = Path("data/processed/30_integrated_financial_features")
SCOPE_EVIDENCE = Path("private/statement_scope_evidence_20261212")
FACTS = Path("data/processed/filing_and_valuation/10_filing_financials/filing_facts_full.parquet")
KINDS = {
    "parent_net_income": ("CFS", "ni"), "separate_net_income": ("OFS", "ni"),
    "parent_equity": ("CFS", "eq"), "separate_equity": ("OFS", "eq"),
    # Reported total less non-controlling interest from the same filing is the parent amount.
    "consolidated_net_income": ("CFS", "ni_total"), "noncontrolling_net_income": ("CFS", "ni_nci"),
    "consolidated_equity": ("CFS", "eq_total"), "noncontrolling_equity": ("CFS", "eq_nci"),
}


def normalized_sources(stage=STAGE, scope_evidence=SCOPE_EVIDENCE):
    prior = stage / "per_reproduction"
    bundle = stage / "opendart_final_inputs"
    paths = [bundle / "base_pit_api_accounts.parquet", bundle / "collection/pit_api_accounts.parquet",
             bundle / "relinked_accounts/relinked_pit_api_accounts.parquet",
             prior / "collection/exact_receipt_accounts.parquet", prior / "cash_metrics/bulk_receipt_accounts.parquet",
             *sorted((prior / "collection/local_recovered").glob("*.parquet")),
             *sorted((prior / "replayed_accounts").glob("*.parquet")),
             *sorted(scope_evidence.glob("scope_*accounts.parquet"))]
    return [str(path) for path in paths if path.is_file()]


def extract_cells(db, paths, facts=FACTS):
    """Return one row per (corp, scope, kind, start, end, filing) with the amount as saved."""
    names = ",".join(f"'{name}'" for name in KINDS)
    db.read_parquet(paths, union_by_name=True).create_view("roe_normalized")
    db.read_parquet(str(facts)).create_view("roe_facts")
    mapping = "case " + " ".join(f"when {{c}}='{k}' then '{v[1]}'" for k, v in KINDS.items()) + " end"
    scope_map = "case " + " ".join(f"when {{c}}='{k}' then '{v[0]}'" for k, v in KINDS.items()) + " end"
    sql = f"""
    select corp_code, {scope_map.format(c='normalized_account')} scope, {mapping.format(c='normalized_account')} kind,
           period_start::date start, period_end::date "end", try_cast(normalized_amount as double) amount,
           rcept_no, available_on::date known_on, 'normalized_account' source
    from roe_normalized
    where normalized_account in ({names}) and validation_status='parsed' and currency='KRW'
      and value_role='current' and fs_div={scope_map.format(c='normalized_account')}
    union all
    select corp_code, fs_div scope, {mapping.format(c='metric')} kind, try_cast(start as date), try_cast("end" as date),
           try_cast(amount as double), rcept_no, try_cast(available_date as date), 'step10_facts'
    from roe_facts
    where metric in ({names}) and currency='KRW' and fs_div={scope_map.format(c='metric')}
    """
    cells = db.sql(sql).df()
    cells = cells.dropna(subset=["corp_code", "scope", "kind", "end", "amount", "known_on"])
    cells["start"] = pd.to_datetime(cells.start)
    cells["end"] = pd.to_datetime(cells.end)
    cells["known_on"] = pd.to_datetime(cells.known_on)
    return cells.drop_duplicates()
