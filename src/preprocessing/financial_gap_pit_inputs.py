"""Admit exact-receipt source accounts into the existing STEP 26 inputs."""

import gzip
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .dart_account_aliases import CAPEX_PURCHASES
from .dart_additional_facts import date_matches, duration_role, valuation_account
from .dart_additional_parse import LONG_SCHEMA
from .dart_archive_repair_rules import decimal
from .filing_facts import ASSETS, LIABILITIES, OF_EQUITY, QUARTER, TOTAL_EQUITY


def api_current_cells(records, filing, source_sha):
    """Interpret only current-period amounts documented by the full-statement API."""
    received, available, end = filing.receipt_date, filing.available_on, filing.period_end
    quarter = QUARTER[filing.reprt_code]
    if (not end.is_month_end or not end < received < available
            or received.strftime("%Y%m%d") != filing.receipt[:8]):
        return
    if any(str(row.get("rcept_no")) != filing.receipt
           or str(row.get("corp_code")) != filing.corp_code
           or str(row.get("reprt_code")) != filing.reprt_code
           or str(row.get("bsns_year")) != str(int(filing.bsns_year))
           or row.get("fs_div") not in (None, "", filing.scope) for row in records):
        return
    first = end + pd.Timedelta(days=1)
    quarter_start = (first - pd.DateOffset(months=3)).date()
    fiscal_start = (first - pd.DateOffset(months=3 * quarter)).date()
    end = end.date()
    identity = dict(corp_code=filing.corp_code, rcept_no=filing.receipt, fs_div=filing.scope,
                    receipt_date=received.date(), available_on=available.date(), period_end=end,
                    bsns_year=int(filing.bsns_year), reprt_code=filing.reprt_code, currency="KRW", scale=1,
                    source_document="fnlttSinglAcntAll.json", source_sha256=source_sha, source_unit="KRW",
                    parser_version="opendartreader-current-1", value_role="current", validation_status="parsed")
    for index, row in enumerate(records):
        stmt = row.get("sj_div")
        if (stmt not in {"BS", "IS", "CIS", "CF"} or row.get("currency") != "KRW"
                or not row.get("thstrm_nm")):
            continue
        explicit = row.get("thstrm_dt") or ""
        explicit_dates = date_matches(str(explicit))
        if explicit and (not explicit_dates or explicit_dates[-1] != end):
            continue
        account, name = row.get("account_id") or "", row.get("account_nm") or ""
        metric = valuation_account(account, name, filing.scope, stmt)
        if not metric:
            continue
        if stmt == "BS":
            values = [("thstrm_amount", None)]
        elif stmt == "CF" or quarter == 4:
            values = [("thstrm_amount", fiscal_start)]
        else:
            values = [("thstrm_amount", quarter_start), ("thstrm_add_amount", fiscal_start)]
        for field, start in values:
            raw = row.get(field)
            amount = decimal(raw)
            if amount is None or not amount.is_finite():
                continue
            if stmt == "CF" and metric in CAPEX_PURCHASES:
                amount = -abs(amount)
            period, _ = duration_role(start, end, end, [])
            yield identity | dict(sj_div=stmt, account_id=account, account_nm=name, normalized_account=metric,
                                  period_start=start, period_type=period, account_detail=row.get("account_detail"),
                                  source_location=f"list[{index}].{field}", raw_amount=str(raw),
                                  normalized_amount=str(amount))


def export_pit_api_accounts(db, output):
    queue = output / "receipt_targets.parquet"
    if not queue.is_file():
        return
    metadata = pd.read_parquet(queue)
    keys = ["corp_code", "receipt", "scope"]
    context = [*keys, "receipt_date", "available_on", "period_end", "reprt_code", "bsns_year"]
    metadata = metadata[context].dropna().drop_duplicates()
    lookup = {(row.corp_code, row.receipt, row.scope): row
              for row in metadata.loc[~metadata.duplicated(keys, keep=False)].itertuples(index=False)}
    target = output / "pit_api_accounts.parquet"
    staging = target.with_suffix(".tmp")
    batch = []
    with pq.ParquetWriter(staging, LONG_SCHEMA, compression="zstd") as writer:
        selected = db.execute("""
            SELECT request_key, returned_receipts, response_sha256, raw_gzip FROM attempts
            WHERE state='listed_receipt_match' AND raw_gzip IS NOT NULL
              AND id IN (SELECT max(id) FROM attempts GROUP BY request_key) ORDER BY id
        """)
        for key, receipt, digest, raw in selected:
            params = dict(k.split("=", 1) for k in key.split("&"))
            match = lookup.get((params["corp_code"], receipt, params["fs_div"]))
            if match:
                rows = json.loads(gzip.decompress(raw))["list"]
                batch.extend(api_current_cells(rows, match, digest))
            if len(batch) >= 10_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=LONG_SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=LONG_SCHEMA))
    staging.replace(target)


def read_balanced_totals(db, paths, calendar, *, reported=False, reconstruct_debt=False, confirmed_dates=None):
    """Read balanced totals or directly reported balance-sheet inputs for ROA and leverage."""
    db.read_parquet([str(path) for path in paths], union_by_name=True).create_view(
        "gap_balance_inputs", replace=True)
    projection = ("* exclude(assets, liabilities, equity), case when assets>0 then assets end as reported_assets, "
                  "case when liabilities>=0 and equity>0 then liabilities/equity end as reported_debt_ratio"
                  if reported else "* exclude(equity)")
    condition = ("assets>0 or (liabilities>=0 and equity>0)" if reported else
                 "assets>0 and liabilities>=0 and assets=liabilities+equity")
    eligible_accounts = f"'{ASSETS}','{LIABILITIES}'"
    subtotal_fields = ""
    if reconstruct_debt:
        eligible_accounts += ",'current_liabilities','noncurrent_liabilities'"
        subtotal_fields = """, max(amount) filter (where account='current_liabilities') as current_liabilities,
            max(amount) filter (where account='noncurrent_liabilities') as noncurrent_liabilities"""
        projection = ("* exclude(assets, liabilities, equity, current_liabilities, noncurrent_liabilities), "
                      "liabilities / equity as reported_debt_ratio")
        condition = "liabilities>=0 and equity>0"
    selection = "totals"
    if reconstruct_debt:
        selection = """(select corp_code,rcept_no,scope,period_end,receipt_date,available_on,
            assets,coalesce(liabilities, current_liabilities+noncurrent_liabilities) as liabilities,
            coalesce(equity,assets-coalesce(liabilities,current_liabilities+noncurrent_liabilities)) as equity,
            current_liabilities,noncurrent_liabilities,
            case when liabilities is not null and equity is not null then 'reported_totals'
                 when liabilities is null and equity is not null then 'liability_subtotals'
                 when liabilities is not null then 'equity_from_accounting_identity'
                 else 'liability_subtotals_and_accounting_identity' end as debt_basis
            from totals where liabilities is not null or (current_liabilities>=0 and noncurrent_liabilities>=0))"""
    balances = db.sql(f"""
        with amounts as (
            select corp_code,rcept_no,fs_div as scope,period_end,receipt_date,available_on,
                normalized_account as account,try_cast(normalized_amount as decimal(38,6)) as amount
            from gap_balance_inputs
            where fs_div in ('CFS','OFS') and sj_div='BS' and period_type='instant'
                and value_role='current' and currency='KRW' and source_unit is not null
                and validation_status='parsed' and period_end<receipt_date and receipt_date<available_on
                and (normalized_account in ({eligible_accounts})
                    or fs_div='CFS' and normalized_account='{TOTAL_EQUITY}'
                    or fs_div='OFS' and normalized_account='{OF_EQUITY}')
        ), unique_amounts as (
            select * exclude(amount), min(amount) as amount from amounts
            where amount is not null group by all having min(amount)=max(amount)
        ), totals as (
            select corp_code,rcept_no,scope,period_end,receipt_date,available_on,
                max(amount) filter (where account='{ASSETS}') as assets,
                max(amount) filter (where account='{LIABILITIES}') as liabilities,
                max(amount) filter (where account in ('{TOTAL_EQUITY}','{OF_EQUITY}')) as equity {subtotal_fields}
            from unique_amounts group by all
        )
        select {projection} from {selection} where {condition}
    """).df()
    for name in ("period_end", "receipt_date", "available_on"):
        balances[name] = pd.to_datetime(balances[name])
    day = pd.to_datetime(balances.rcept_no.str[:8], format="%Y%m%d", errors="coerce")
    receipt_day = balances.receipt_date
    known = day.eq(receipt_day)
    if confirmed_dates is not None:
        clock = ["corp_code", "rcept_no", "period_end", "receipt_date", "available_on"]
        certified = pd.MultiIndex.from_frame(balances[clock]).isin(confirmed_dates)
        known |= receipt_day.ge(day) & certified
    next_session = calendar.searchsorted(receipt_day, side="right")
    safe = known & (next_session < len(calendar))
    matches = balances.loc[safe].copy()
    return matches.loc[matches.available_on.eq(calendar[next_session[safe.to_numpy()]])]


def fill_balanced_totals(base, balances, keys, fields):
    """Preserve present values and reject a patch that disagrees with either existing total."""
    patch = balances.rename(columns={"assets": "_gap_assets", "liabilities": "_gap_liabilities"})
    rows = base.merge(patch[[*keys, "_gap_assets", "_gap_liabilities"]], on=keys, how="left",
                      validate="many_to_one")
    rows.index = base.index
    safe = rows["_gap_assets"].notna()
    for name, incoming in zip(fields, ("_gap_assets", "_gap_liabilities"), strict=True):
        safe &= rows[name].isna() | rows[name].eq(rows[incoming]).fillna(False)
    if "dt" in rows:
        safe &= rows.financial_timing_ok & rows.financial_available_on.le(rows.dt)
    elif "version_verified" in rows:
        safe &= rows.version_verified.fillna(False)
    for name, incoming in zip(fields, ("_gap_assets", "_gap_liabilities"), strict=True):
        rows[name] = rows[name].combine_first(rows.pop(incoming).where(safe))
    return rows
