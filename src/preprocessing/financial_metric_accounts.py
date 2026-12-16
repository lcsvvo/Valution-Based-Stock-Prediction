"""Quarterly input preparation for the read-only financial metric calculation."""

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.analysis.comparability_synchrony import _symmetric_yoy
from .dart_additional_parse import LONG_SCHEMA
from .financial_gap_pit_inputs import api_current_cells, fill_balanced_totals, read_balanced_totals
from .financial_metric_comparatives import fill_ocf_growth
from .financial_metric_ttm import INCOME, fill_verified_ttm
from .filing_facts import TOTAL_INCOME
from .valuation_research_cashflow import RECEIPT, account_panel, quarterize, read_cash_accounts
from .valuation_research_history import verified_rows


OWNER_EQUITY = "owner_equity"
INTEREST_DEBT = "total_interest_bearing_debt"
HISTORY_FIELDS = [*RECEIPT, "stock_code", "ordering_end", "fiscal_quarter", "currency", "version_verified",
                  "max_input_available_date", "revenue_q", "operating_income_q", "net_income_q",
                  "net_income_definition", "equity", "equity_definition",
                  "verified_assets", "verified_liabilities"]
FILING_DATES = ("period_end", "receipt_date", "available_on", "ordering_end", "max_input_available_date")
EXTRA = {key: ("IS", "CIS") for key in ("revenue", "operating_income", "parent_net_income", TOTAL_INCOME,
                                       "separate_net_income", "gross_profit", "cost_of_sales")}
EXTRA |= {"parent_equity": ("BS",), "separate_equity": ("BS",), INTEREST_DEBT: ("BS",)}
RAW_FIELDS = ["corp_code", "rcept_no", "requested_scope", "receipt_status", "response_sha256",
              "reprt_code", "bsns_year", "fs_div", "sj_div", "account_id", "account_nm",
              "account_detail", "currency", "thstrm_nm", "thstrm_amount", "thstrm_add_amount"]
API_KEYS = ["corp_code", "receipt", "scope"]


def dates_ns(frame, fields):
    for field in fields:
        frame[field] = pd.to_datetime(frame[field]).astype("datetime64[ns]")
    return frame


def read_history(paths):
    frames = []
    for path in paths:
        existing = pq.ParquetFile(path).schema_arrow.names
        required = set(HISTORY_FIELDS) - {"stock_code", "verified_assets", "verified_liabilities"}
        if not required.issubset(existing):
            raise ValueError(f"Incomplete PIT history schema in {path.name}")
        columns = [field for field in HISTORY_FIELDS if field in existing]
        frames.append(pd.read_parquet(path, columns=columns).reindex(columns=HISTORY_FIELDS))
    result = dates_ns(pd.concat(frames, ignore_index=True), FILING_DATES)
    # Preserve unresolved versions, including versions with missing ordering dates.
    return result.drop_duplicates()


def normalize_saved_api(source, target_queue, normalized):
    """Use only receipt-matched archived responses and the verified filing metadata."""
    fields = [*API_KEYS, "receipt_date", "available_on", "period_end", "reprt_code", "bsns_year"]
    queue = pd.read_parquet(target_queue, columns=fields).dropna().drop_duplicates()
    dates_ns(queue, FILING_DATES[:3])
    queue = queue.loc[~queue.duplicated(API_KEYS, keep=False)]
    lookup = {(row.corp_code, row.receipt, row.scope): row for row in queue.itertuples(index=False)}
    groups = ["corp_code", "rcept_no", "requested_scope", "response_sha256"]
    columns = [*RAW_FIELDS[:2], *RAW_FIELDS[5:]]
    cfg = {"threads": 4, "memory_limit": "1GB", "temp_directory": str(normalized.parent / "duckdb_spill")}
    # External sorting keeps one certified response contiguous, even when the
    # collected universe is too large to load into pandas at once.
    with duckdb.connect(config=cfg) as db, pq.ParquetWriter(normalized, LONG_SCHEMA, compression="zstd") as writer:
        reader = (db.read_parquet(str(source)).filter("receipt_status = 'listed_receipt_match'")
                  .project(",".join(RAW_FIELDS)).order(",".join(groups)).to_arrow_reader(batch_size=40_000))
        batch = []
        carry = None
        for block in reader:
            frame = block.to_pandas()
            frame = pd.concat([carry, frame], ignore_index=True) if carry is not None else frame
            if frame.empty:
                continue
            last = frame[groups].eq(frame[groups].iloc[-1]).all(axis=1)
            carry = frame.loc[last]
            batch.extend(api_block_cells(frame.loc[~last], groups, columns, lookup))
            if len(batch) >= 10_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=LONG_SCHEMA))
                batch.clear()
        if carry is not None:
            batch.extend(api_block_cells(carry, groups, columns, lookup))
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=LONG_SCHEMA))


def api_block_cells(frame, groups, columns, lookup):
    for (corp, receipt, scope, checksum), part in frame.groupby(groups, sort=False):
        filing = lookup.get((corp, receipt, scope))
        if filing is not None:
            records = part[columns].astype(object).where(pd.notna(part[columns]), None).to_dict("records")
            yield from api_current_cells(records, filing, checksum)


def prepare_history(db, history, source_paths, calendar, bulk_path=None, supplemental_paths=(), *, additional_paths=(),
                    confirmed_balance_dates=None):
    if source_paths:
        facts, _, conflicts = read_cash_accounts(db, source_paths, calendar, extra_accounts=EXTRA)
        balances = read_balanced_totals(db, source_paths, calendar, confirmed_dates=confirmed_balance_dates)
        history = fill_balanced_totals(history, balances, RECEIPT, ("verified_assets", "verified_liabilities"))
    else:
        facts = pd.DataFrame(columns=[*RECEIPT, "metric", "period_start", "period_type", "amount"])
        for field in (*FILING_DATES[:3], "period_start"):
            facts[field] = pd.to_datetime(facts[field])
        conflicts = 0
    facts["trusted"] = True
    secondary = [([bulk_path], False)] if bulk_path is not None else []
    secondary.extend((paths, True) for paths in (supplemental_paths, additional_paths) if paths)
    reported_sources = []
    if source_paths:
        reported_sources.append(read_balanced_totals(db, source_paths, calendar, reported=True,
                                                    confirmed_dates=confirmed_balance_dates))
    for paths, trusted_source in secondary:
        additions, _, addition_conflicts = read_cash_accounts(db, paths, calendar, extra_accounts=EXTRA)
        key = [*RECEIPT, "metric", "period_start", "period_type"]
        # Keep the existing sources' account cells before adding new evidence.
        additions = additions.loc[~pd.MultiIndex.from_frame(additions[key]).isin(pd.MultiIndex.from_frame(facts[key]))]
        if not additions.empty:
            facts = pd.concat([facts, additions.assign(trusted=trusted_source)], ignore_index=True)
        balances = read_balanced_totals(db, paths, calendar, confirmed_dates=confirmed_balance_dates)
        history = fill_balanced_totals(history, balances, RECEIPT, ("verified_assets", "verified_liabilities"))
        reported_sources.append(read_balanced_totals(db, paths, calendar, reported=True,
                                                    confirmed_dates=confirmed_balance_dates))
        conflicts += addition_conflicts
    if supplemental_paths or additional_paths:
        balance_sources = [*source_paths, *[path for paths, _ in secondary for path in paths]]
        balances = read_balanced_totals(db, balance_sources, calendar, confirmed_dates=confirmed_balance_dates)
        history = fill_balanced_totals(history, balances, RECEIPT, ("verified_assets", "verified_liabilities"))
    if reported_sources:
        reported = pd.concat(reported_sources, ignore_index=True).groupby(RECEIPT, as_index=False, sort=False).first()
        history = history.merge(reported, on=RECEIPT, how="left", validate="many_to_one")
    scope = facts.scope
    net = ((scope.eq("CFS") & facts.metric.eq("parent_net_income"))
           | (scope.eq("OFS") & facts.metric.eq("separate_net_income")))
    owner = ((scope.eq("CFS") & facts.metric.eq("parent_equity"))
             | (scope.eq("OFS") & facts.metric.eq("separate_equity")))
    excluded = facts.metric.isin(("parent_net_income", "separate_net_income", "parent_equity", "separate_equity"))
    facts = facts.loc[~excluded | net | owner].copy()
    facts.loc[net.loc[facts.index], "metric"] = "net_income"
    facts.loc[owner.loc[facts.index], "metric"] = OWNER_EQUITY
    dates_ns(facts, (*FILING_DATES[:3], "period_start"))
    # Unverified versions remain in the history used by verified_rows, so they
    # continue to block stale predecessors at dates on which they are known.
    eligible = history.loc[history.version_verified.fillna(False)
                           & history.period_end.dt.is_month_end & history.fiscal_quarter.isin([1, 2, 3, 4])].copy()
    eligible["quarter"] = eligible.period_end.dt.to_period("Q-DEC")
    wide = account_panel(eligible, facts, extra_flows=INCOME, extra_balances=(OWNER_EQUITY, INTEREST_DEBT))
    trusted_names = [f"{basis}_{metric}" for basis in ("direct", "ytd") for metric in INCOME]
    trusted = account_panel(eligible, facts.loc[facts.trusted & facts.metric.isin(INCOME)], extra_flows=INCOME)
    trusted = trusted.reindex(columns=[*RECEIPT, *trusted_names]).rename(
        columns={name: f"trusted_{name}" for name in trusted_names})
    prepared = history.merge(wide.drop(columns="fiscal_quarter"), on=RECEIPT, how="left", validate="many_to_one")
    prepared = prepared.merge(trusted, on=RECEIPT, how="left", validate="many_to_one")
    cfs = prepared.scope.eq("CFS")
    income_ok = (cfs & prepared.net_income_definition.eq("parent_attributable_net_income")
                 | prepared.scope.eq("OFS") & prepared.net_income_definition.eq("separate_net_income"))
    equity_ok = (cfs & prepared.equity_definition.eq("parent_attributable_equity")
                 | prepared.scope.eq("OFS") & prepared.equity_definition.eq("separate_total_equity"))
    for metric, observed in {
        "revenue": prepared.revenue_q,
        "operating_income": prepared.operating_income_q,
        "net_income": prepared.net_income_q.where(income_ok),
        OWNER_EQUITY: prepared.equity.where(equity_ok),
    }.items():
        name = f"direct_{metric}"
        prepared[name] = pd.to_numeric(observed, errors="coerce").combine_first(
            prepared.get(name, pd.Series(np.nan, index=prepared.index)))
        if metric in INCOME:
            prepared[f"verified_{name}"] = pd.to_numeric(observed, errors="coerce")
            prepared[f"trusted_{name}"] = prepared[f"verified_{name}"].combine_first(prepared[f"trusted_{name}"])
    for basis in ("direct", "ytd", "trusted_direct", "trusted_ytd"):
        cost = f"{basis}_cost_of_sales"
        if cost in prepared:
            prepared[cost] = prepared[cost].where(prepared[cost].ge(0))
    debt = f"direct_{INTEREST_DEBT}"
    if debt not in prepared:
        prepared[debt] = np.nan
    return prepared, conflicts, len(facts)


def fiscal_snapshot(prepared, asof, comparatives=None, prior_ytd=None):
    """Reconstruct TTM and the comparable prior fiscal quarter known at asof."""
    known = verified_rows(prepared, asof)
    if known.empty:
        return known
    trusted = [name for name in INCOME if f"trusted_direct_{name}" in known]
    timeline = quarterize(known, extra_flows=INCOME, trusted_flows=trusted)
    if prior_ytd is not None and not prior_ytd.empty:
        invalid = prior_ytd.reported_prior_invalid_from
        eligible = prior_ytd.loc[prior_ytd.available_on.le(asof) & (invalid.isna() | invalid.gt(asof))]
        context = ["corp_code", "scope", "rcept_no", "period_end", "available_on"]
        timeline = timeline.merge(eligible.drop(columns="reported_prior_invalid_from"),
                                  on=context, how="left", validate="one_to_one")
    timeline = fill_verified_ttm(timeline)
    group = ["corp_code", "scope", "period_end", "fiscal_quarter"]
    fields = ["verified_assets", "verified_liabilities", f"direct_{OWNER_EQUITY}", f"direct_{INTEREST_DEBT}",
              "revenue_q", "operating_income_q", "net_income_q", "available_on", "rcept_no",
              "operating_cash_flow_ttm", "ttm_inputs_available_on"]
    if "reported_assets" in timeline:
        fields.append("reported_assets")
    prior = timeline[[*group, *fields]].copy()
    prior["period_end"] = (prior.period_end.dt.to_period("M") + 12).dt.to_timestamp(how="end").dt.normalize()
    prior = prior.rename(columns={name: f"prior_{name}" for name in fields})
    timeline = timeline.merge(prior, on=group, how="left", validate="one_to_one")
    values = np.column_stack([timeline.prior_operating_cash_flow_ttm, np.full((len(timeline), 3), np.nan),
                              timeline.operating_cash_flow_ttm])
    growth = pd.Series(_symmetric_yoy(values, np.ones((len(timeline), 5), dtype=int)).ravel(),
                       index=timeline.index)
    filled_growth = timeline.ocf_ttm_symmetric_yoy.isna() & growth.notna()
    timeline["ocf_ttm_symmetric_yoy"] = timeline.ocf_ttm_symmetric_yoy.combine_first(growth)
    latest_input = timeline[["ttm_inputs_available_on", "prior_ttm_inputs_available_on"]].max(axis=1)
    timeline["ttm_inputs_available_on"] = timeline.ttm_inputs_available_on.where(~filled_growth, latest_input)
    return fill_ocf_growth(timeline, comparatives, asof)
