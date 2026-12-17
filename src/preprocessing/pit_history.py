"""Receipt-by-receipt financial states. A value-less version is also an event."""
from pathlib import Path
import hashlib

import duckdb
import numpy as np
import pandas as pd

from src.preprocessing.pit_originals import DATA, FIN_DIR, FROZEN, PRICE, RAW, STEP09, read_document

CORE = ["revenue_q", "operating_income_q", "net_income_q", "equity"]
RATIOS = ["quarter_pbr", "quarter_roe"]
VALUES = CORE + RATIOS
HISTORY = DATA / "issuer_quarter_versions.parquet"


def materialized(directory, filename):
    source = directory / filename
    tracked = FIN_DIR / filename
    with tracked.open("rb") as f:
        prefix = f.read(180)
    if prefix.startswith(b"version https://git-lfs"):
        expected = prefix.decode().split("sha256:")[1].splitlines()[0]
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Git LFS digest mismatch: {filename}")
    return source.as_posix()


def current_facts(con, directory):
    facts = materialized(directory, "filing_facts_full.parquet")
    extra = (DATA / "collected_document_facts.parquet").as_posix()
    # Only actual end-date contexts. Never promote a YTD amount to a three-month amount.
    return con.sql(f"""
        with observations as (
          select rcept_no, corp_code, fs_div, metric, try_cast(start as date) as start_day,
                 cast("end" as date) as end_day, currency, try_cast(amount as double) as amount,
                 false as collected
          from '{facts}'
          where period_role='current' and "end"=report_period_end and source_check<>'document_key_ambiguous'
            and receipt_date between '2014-01-01' and '2023-12-31' and "end">='2014-01-01'
          union all
          select rcept_no,corp_code,fs_div,metric,start,"end",currency,amount::double,true from '{extra}'
        ), classified as (
          select *, case when metric in ('parent_equity','separate_equity') and start_day is null then 'equity'
            when start_day=(end_day+interval 1 day-interval 3 month)::date and day(start_day)=1
            then case metric when 'revenue' then 'revenue_q' when 'operating_income' then 'operating_income_q'
                 when 'parent_net_income' then 'net_income_q' when 'separate_net_income' then 'net_income_q' end
            end as account
          from observations where isfinite(amount) and
           (metric in ('operating_income','revenue') or fs_div='CFS' and metric like 'parent_%'
            or fs_div='OFS' and metric like 'separate_%')
        )
        select rcept_no,corp_code,fs_div,end_day,account,
          case when count(distinct currency)=1 and min(currency)='KRW' and count(distinct amount)=1
               then min(amount) end as amount, bool_and(collected) as only_collected
        from classified group by all
    """).df()


def receipt_history(con, directory):
    timings = pd.read_parquet(STEP09 / "filing_timing.parquet")
    t = timings.loc[timings.receipt_date.between("2014", "2023-12-31"), [
        "corp_code", "stock_code", "rcept_no", "receipt_date", "available_on", "receipt_version",
        "original_receipt", "reported_period_month", "verified_report_period_end", "source_reprt_code",
        "receipt_identifier_date", "receipt_date_disagrees"]].copy()
    ledger = pd.read_parquet(materialized(directory, "filing_receipts_full.parquet"))
    ledger = ledger.loc[ledger.receipt_date.astype(str).between("2014-01-01", "2023-12-31"),
                        ["corp_code", "rcept_no", "ticker", "receipt_date", "available_date",
                         "report_code", "report_period_end"]]
    if not ledger.rcept_no.isin(t.rcept_no).all():
        raise ValueError("STEP 10 receipt missing from timing census")
    t = t.merge(ledger, on=["corp_code", "rcept_no"], how="left", validate="1:1", suffixes=("", "_ledger"))
    session = pd.DatetimeIndex(con.sql(f"select distinct dt from '{PRICE.as_posix()}' order by dt").df().dt)
    observed = t[["receipt_date", "receipt_identifier_date"]].max(axis=1)
    index = session.searchsorted(observed, side="right")
    next_day = pd.Series(session.take(index.clip(max=len(session)-1)), index=t.index).where(index < len(session))
    if (next_day.notna() & t.available_on.ne(next_day)).any():
        raise ValueError("Receipt availability differs from actual KRX calendar")
    t = t[t.available_on.isin(session)].copy()
    for col in ["report_period_end", "available_date", "receipt_date_ledger"]:
        t[col] = pd.to_datetime(t[col])
    docs = pd.read_parquet(DATA / "original_evidence.parquet")
    doc = docs[docs.kind.eq("document")]
    recovered = []
    for path in (RAW / "amendments" / "document").glob("*.zip"):
        record = read_document(path)
        if record:
            recovered.append(dict(rcept_no=path.stem, **record))
    doc = pd.concat([doc, pd.DataFrame(recovered)], ignore_index=True).rename(columns={"doc_corp": "corp_code"})
    t = t.merge(doc[["corp_code","rcept_no","cover_end","issued_common","treasury_common","outstanding_common"]],
                on=["rcept_no","corp_code"], how="left", validate="1:1")
    cover_end = pd.to_datetime(t.cover_end, format="%Y%m%d")
    facts = current_facts(con, directory)
    fact_end = facts.groupby("rcept_no").end_day.agg(["min","max"])
    fact_end = fact_end["min"].where(fact_end["min"].eq(fact_end["max"]))
    t["context_end"] = t.rcept_no.map(fact_end)
    ends = pd.concat([t.context_end, cover_end, t.verified_report_period_end, t.report_period_end], axis=1)
    agrees = ends.nunique(axis=1).eq(1)
    actual = cover_end.combine_first(t.verified_report_period_end).combine_first(t.context_end)
    t["period_end"] = actual.combine_first(t.report_period_end)
    # Label month orders uncovered versions and prevents stale carry even without values.
    t["ordering_end"] = t.period_end.combine_first(t.reported_period_month + pd.offsets.MonthEnd(0))
    t = t[t.ordering_end.ge("2014") | t.ordering_end.isna()].copy()
    actual = actual.reindex(t.index)
    agrees = agrees.reindex(t.index)
    base = pd.read_parquet(FROZEN)
    frozen = base.set_index("rcept_no")
    def field(col):
        return t.rcept_no.map(frozen[col])
    ledger_ok = (t.ticker.eq(t.stock_code) & t.receipt_date_ledger.eq(t.receipt_date)
                 & t.available_date.eq(t.available_on) & t.source_reprt_code.eq(t.report_code))
    original = t.set_index("rcept_no")
    orig_ok = (t.original_receipt.map(original.corp_code).eq(t.corp_code)
               & t.original_receipt.map(original.ordering_end).eq(t.ordering_end)
               & t.original_receipt.map(original.receipt_version).eq("original")
               & t.original_receipt.map(original.source_reprt_code).eq(t.source_reprt_code)
               & t.original_receipt.map(original.receipt_date).le(t.receipt_date))
    t["version_verified"] = (ledger_ok & agrees & actual.notna() & ~t.receipt_date_disagrees
                             & t.ordering_end.lt(t.receipt_date) & orig_ok
                             & t.period_end.dt.to_period("M").eq(t.reported_period_month.dt.to_period("M"))
                             & t.receipt_version.isin(["original","amendment"])).fillna(False)
    frozen_ok = (t.version_verified & field("timing_verified").eq(True) & field("corp_code").eq(t.corp_code)
                 & field("ticker").eq(t.stock_code) & field("report_period_end").eq(t.period_end)
                 & field("receipt_date").eq(t.receipt_date) & field("available_date").eq(t.available_on)
                 & field("max_input_available_date").notna() & field("max_input_available_date").le(t.available_on)
                 & field("scope_evidence_publication_date").le(t.receipt_date)
                 & field("financial_statement_scope").eq(field("scope")) & field("currency").eq("KRW"))
    frozen_ok &= ((field("scope").eq("CFS") & field("net_income_definition").eq("parent_attributable_net_income")
                   & field("equity_definition").eq("parent_attributable_equity"))
                  | (field("scope").eq("OFS") & field("net_income_definition").eq("separate_net_income")
                     & field("equity_definition").eq("separate_total_equity")))
    cfs = set(facts.loc[facts.fs_div.eq("CFS") & facts.amount.notna(), "rcept_no"])
    t["scope"] = field("scope").where(frozen_ok)
    direct_scope = t.version_verified & actual.notna() & t.rcept_no.isin(cfs) & t.scope.isna()
    # An unverified or conflicting STEP 16 scope cannot be upgraded through a parser fallback.
    direct_scope &= ~t.rcept_no.isin(frozen.index) | field("scope").eq("CFS")
    t.loc[direct_scope, "scope"] = "CFS"
    t["frozen_max_input_available_date"] = field("max_input_available_date").where(frozen_ok)
    t["max_input_available_date"] = t.frozen_max_input_available_date
    t["fiscal_quarter"] = t.report_code.map({"11013":1,"11012":2,"11014":3,"11011":4}).astype("Int64")
    t["net_income_definition"] = t.scope.map({"CFS":"parent_attributable_net_income","OFS":"separate_net_income"})
    t["equity_definition"] = t.scope.map({"CFS":"parent_attributable_equity","OFS":"separate_total_equity"})
    facts = facts.dropna(subset=["account"]).set_index(["rcept_no","corp_code","fs_div","end_day","account"])
    t["new_document_value"] = False
    for metric in CORE:
        key = pd.MultiIndex.from_arrays([t.rcept_no, t.corp_code, t.scope, t.period_end, [metric]*len(t)])
        exact = pd.Series(facts.amount.reindex(key).to_numpy(), index=t.index)
        adopted = exact.notna() & facts.only_collected.reindex(key).eq(True).to_numpy()
        inherited = field(metric).where(frozen_ok & field(metric+"_currency").eq("KRW"))
        if metric != "equity":
            # A fiscal-year subtraction must not consume a pre-development comparative period.
            months_since_start = (t.period_end.dt.year - 2014) * 12 + t.period_end.dt.month
            inherited = inherited.where(months_since_start.ge(t.fiscal_quarter * 3))
        t[metric] = inherited.combine_first(exact)
        t[metric+"_source"] = np.select([inherited.notna(), adopted, exact.notna()],
                                         ["step16_exact_receipt", "collected_document", "step10_exact_context"], default="")
        t["new_document_value"] |= inherited.isna() & adopted
    any_core = t[CORE].notna().any(axis=1)
    t["max_input_available_date"] = t.max_input_available_date.where(~any_core, t.available_on)
    eq = field("equity")
    expected = {"pbr":field("market_cap_krw").where(field("market_cap_krw").gt(0))/eq.where(eq.gt(0)),
                "roe":field("net_income_ttm")/((eq+field("opening_equity"))/2).replace(0,np.nan)}
    for ratio in ("pbr","roe"):
        valid = frozen_ok & field(ratio+"_currency").eq("KRW") & field(ratio).notna()
        valid &= field("market_cap_state").eq("valid") if ratio == "pbr" else t.period_end.ge("2015-01-01")
        if not np.isclose(field(ratio)[valid], expected[ratio][valid], rtol=1e-10, atol=0).all():
            raise ValueError("Frozen ratio mismatch: "+ratio)
        t["quarter_"+ratio] = field(ratio).where(valid)
    share_ok = cover_end.reindex(t.index).eq(t.period_end) & t.equity.notna() & t.outstanding_common.gt(0)
    t["quarter_bps_krw"] = t.equity.div(t.outstanding_common).where(share_ok)
    t["value_verified"] = t[CORE].notna().any(axis=1)
    t["currency"] = "KRW"
    t["currency"] = t.currency.where(t.value_verified | t[RATIOS].notna().any(axis=1))
    cols = ["corp_code","stock_code","rcept_no","original_receipt","receipt_version","receipt_date","available_on",
            "reported_period_month","ordering_end","period_end","report_code","fiscal_quarter","version_verified",
            "max_input_available_date","frozen_max_input_available_date","scope","currency","net_income_definition","equity_definition",*VALUES,
            *[m+"_source" for m in CORE],"issued_common","treasury_common","outstanding_common","quarter_bps_krw",
            "value_verified","new_document_value"]
    return t[cols].sort_values(["corp_code","ordering_end","available_on","rcept_no"])


def latest_events(history):
    h = history.sort_values(["corp_code","available_on","ordering_end","rcept_no"]).copy()
    h["unknown_end"] = h.ordering_end.isna()
    seen = h.groupby("corp_code").ordering_end.cummax()
    h["rank_end"] = h.ordering_end.fillna(seen.groupby(h.corp_code).ffill()).fillna(pd.Timestamp("2014-01-01"))
    day = ["corp_code","available_on"]
    h = h[h.rank_end.eq(h.groupby("corp_code").rank_end.cummax())]
    h = h[h.rank_end.eq(h.groupby(day).rank_end.transform("max"))].copy()
    ambiguous = h.duplicated(day, keep=False) | h.unknown_end
    h["ambiguous_version"] = ambiguous
    h.loc[ambiguous, [*VALUES,"quarter_bps_krw","scope","max_input_available_date"]] = None
    for field in [c for c in h.columns if c.endswith("_source")]:
        h.loc[ambiguous, field] = None
    h.loc[ambiguous, ["value_verified","new_document_value"]] = False
    h.loc[ambiguous, "rcept_no"] = None
    return h.drop_duplicates(day, keep="last")


def main(directory):
    if HISTORY.exists():
        raise FileExistsError(HISTORY)
    con = duckdb.connect()
    h = receipt_history(con, directory)
    if h.rcept_no.duplicated().any() or (h.value_verified & ~h.version_verified).any():
        raise ValueError("Duplicate receipt or unsupported amount")
    h.to_parquet(HISTORY, index=False)
    print("receipts", len(h), "with values", h.value_verified.sum(), "collected facts used", h.new_document_value.sum())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--financial-dir", type=Path, default=FIN_DIR)
    main(parser.parse_args().financial_dir)
