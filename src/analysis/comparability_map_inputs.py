"""Dated security/issuer coverage, partial evaluation inputs, and shared edge validation."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from src.preprocessing.stock_master_listing import _name_key

from .comparability_pit import TIMING, receipt_availability, register_replayed_events
from .comparability_validation import DAILY, FINAL_PANEL, PIT, RECEIPTS


SECURITIES = Path("data/processed/05_data_collection/run_20261206_012336/historical_securities")
DISCLOSURES = Path("data/raw/dart_disclosure/list")
RAW_PRICE = Path("data/raw/daily.parquet")
INDUSTRY = Path("data/processed/industry/industry_panel_v2.parquet")
KIND_EVENTS = Path("data/processed/05_data_collection/run_20261204_190320_742594/prior/share_listing_events.parquet")
KRX_EXITS = Path("data/raw/krx/delisting/krx_delisted_20130101_20261204.csv")
CODE_REUSE = Path("data/processed/universe/reused_code_delistings.csv")
EDGE_FIELDS = ("src_id", "dst_id", "relation", "weight", "as_of", "available_on", "scope", "n_obs", "lag",
               "validation_status", "edge_status", "metric")
STATUSES = {"computed", "no_relation_under_rule", "insufficient_input", "not_evaluated"}


def validate_map_edges(frame, *, decision_day=None):
    """Enforce direction, feature time and missingness while leaving cutoffs to callers."""
    if missing := set(EDGE_FIELDS).difference(frame.columns):
        raise ValueError(f"Missing edge fields: {sorted(missing)}")
    positions = ["src_id", "dst_id", "relation", "metric", "as_of", "scope", "lag"]
    if frame.duplicated(positions).any():
        raise ValueError("Duplicate relation observation")
    src, dst = frame["src_id"], frame["dst_id"]
    undirected = frame["relation"].eq("earnings_synchrony")
    directed = frame["relation"].eq("price_contagion")
    observed = frame["edge_status"].isin(["computed", "no_relation_under_rule"])
    computed = frame["edge_status"].eq("computed")
    lag, n_obs, weight = (pd.to_numeric(frame[col], errors="coerce") for col in ["lag", "n_obs", "weight"])
    as_of, available = (pd.to_datetime(frame[col], errors="coerce") for col in ["as_of", "available_on"])
    valid = (
        src.astype("string").str.fullmatch(r"DART:[0-9]{8}", na=False)
        & dst.astype("string").str.fullmatch(r"DART:[0-9]{8}", na=False) & src.ne(dst)
        & frame["metric"].astype("string").str.strip().fillna("").ne("")
        & frame["validation_status"].isin(["verified", "partial", "unverified"])
        & frame["edge_status"].isin(STATUSES) & as_of.notna()
        & (undirected & src.lt(dst) & frame["scope"].isin(["CFS", "OFS"]) & frame["lag"].isna()
           | directed & lag.gt(0) & lag.mod(1).eq(0) & frame["scope"].isna())
        & (~computed | np.isfinite(weight)) & (computed | frame["weight"].isna())
        & (~observed | (available.notna() & n_obs.gt(0) & n_obs.mod(1).eq(0)))
        & (frame["available_on"].isna() | available.ge(as_of))
    )
    if decision_day is not None:
        valid &= ~observed | available.le(pd.Timestamp(decision_day))
    if not valid.fillna(False).all():
        raise ValueError("Invalid edge identity, direction, observation state or availability")


def _evaluation_disclosures(root):
    snapshots = []
    for path in sorted((root / DISCLOSURES).glob("*.json")):
        if not 2024 <= int(path.name[:4]) <= 2026:
            continue
        with path.open(encoding="utf-8") as stream:
            snapshots.extend(json.load(stream))
    frame = pd.DataFrame(snapshots, columns=["rcept_no", "rcept_dt", "corp_code", "stock_code", "corp_name", "corp_cls"])
    frame = frame.drop_duplicates().loc[lambda d: d["stock_code"].astype("string").str.fullmatch(r"[A-Z0-9]{6}", na=False)
                                       & d["corp_code"].astype("string").str.fullmatch(r"[0-9]{8}", na=False)]
    frame = frame.loc[~frame.duplicated("rcept_no", keep=False)].copy()
    frame["receipt_date"] = pd.to_datetime(frame.pop("rcept_dt"), format="%Y%m%d", errors="coerce")
    frame["name"] = _name_key(frame["corp_name"])
    frame["market"] = frame["corp_cls"].map({"Y": "KOSPI", "K": "KOSDAQ"})
    return frame.loc[frame["market"].notna() & frame["name"].ne("")]


def _register_evaluation(con, root):
    con.read_parquet(str(root / RAW_PRICE)).create_view("vendor")
    con.read_parquet(str(root / INDUSTRY)).create_view("sector_source")
    con.read_parquet([str(path) for path in sorted((root / SECURITIES).glob("*.parquet")) if
                      re.fullmatch(r"(kospi|kosdaq)_(2023_12|202[4-6]_\d{2})\.parquet", path.name)]).create_view("basic")
    names = con.sql("select security_name as name from basic union select short_name from basic").df().dropna()
    names["normal_name"] = _name_key(names["name"])
    con.register("normalized_names", names)
    con.execute("""create temp table security as
        with calendar as (select dt, row_number() over (order by dt) as session from (select distinct date::date as dt from basic)),
        accepted as (
            select b.market, b.stock_code as code,c.dt,c.session,b.isin,try_strptime(b.listing_date,'%Y%m%d')::date as listing_date,
                   b.security_name,b.short_name,b.share_class,b.security_group,full_name.normal_name as normal_full,
                   short_name.normal_name as normal_short
            from basic b join calendar c on b.date=c.dt
            left join normalized_names full_name on b.security_name=full_name.name
            left join normalized_names short_name on b.short_name=short_name.name
            where not b.flag_join_excluded and not b.flag_duplicate_key and not b.flag_date_mismatch and b.isin is not null
            qualify count(*) over (partition by b.market,b.stock_code,b.date)=1
        ), spells as (
            select *, session-row_number() over (partition by market,code,isin,listing_date,security_name,short_name,
                                                  share_class,security_group order by dt) as span from accepted
        ) select * from spells""")
    calendar = con.sql("select distinct dt from security order by dt").df()["dt"]
    filings = _evaluation_disclosures(root)
    filings["available_on"] = receipt_availability(filings, calendar)
    con.register("evaluation_disclosures", filings)
    # Require a DART/exchange name and code match on the conservative session, and carry only within the same listing/name.
    con.execute("""create temp table issuer_anchors as
        with matched as (
            select s.market,s.code,s.isin,s.listing_date,s.security_name,s.short_name,s.dt,s.span,
                   min(f.corp_code) as corp_code, count(distinct f.corp_code)>1 as conflict
            from evaluation_disclosures f join security s on f.market=s.market and f.stock_code=s.code and f.available_on=s.dt
            where s.share_class='보통주' and s.security_group='주권' and s.listing_date<=f.receipt_date
              and (f.name=s.normal_short or f.name=s.normal_full) group by all
        ), history as (
            select *, min(corp_code) over w <> max(corp_code) over w or bool_or(conflict) over w as ambiguous
            from matched window w as (partition by market,code,isin,listing_date,security_name,short_name,span order by dt
                rows between unbounded preceding and current row)
        ) select * exclude(corp_code,conflict), case when not ambiguous then corp_code end as corp_code
        from history""")
    con.read_parquet(str(root / RECEIPTS)).create_view("receipt_ledger")
    receipt = con.sql("""
        select corp_code,ticker,rcept_no,try_cast(receipt_date as date) as receipt_date,
               try_cast(report_period_end as date) as ordering_end
        from receipt_ledger where try_cast(receipt_date as date) >= date '2023-12-01'
        qualify count(*) over(partition by rcept_no)=1
    """).df()
    receipt["available_on"] = receipt_availability(receipt, calendar)
    evidence = filings.set_index("rcept_no")
    receipt["source_receipt_matched"] = (
        receipt["corp_code"].eq(receipt["rcept_no"].map(evidence["corp_code"]))
        & receipt["ticker"].eq(receipt["rcept_no"].map(evidence["stock_code"]))
        & receipt["receipt_date"].eq(receipt["rcept_no"].map(evidence["receipt_date"]))
    )
    register_replayed_events(con, receipt)
    con.read_parquet(str(root / FINAL_PANEL)).create_view("selected_financials")
    con.execute("""create temp table dated_industry as
        with calendar as (select distinct dt from security), vintages as (
            select distinct market, date::date as snapshot from sector_source where date>=date '2023-09-01'
        ) select v.*,min(c.dt) as assumed_available_on
        from vintages v left join calendar c on c.dt>v.snapshot group by all""")


def _evaluation_year(con, year):
    return con.sql(f"""
        with price as (
            select try_cast("거래일" as date) as dt,"종목코드" as code,"시장" as market,"종가(원)" as vendor_close
            from vendor where try_cast("거래일" as date)>=date '{year}-01-01' and try_cast("거래일" as date)<date '{year+1}-01-01'
        ), securities as (
            select p.*,s.isin,s.listing_date,s.security_name,s.short_name,s.share_class,s.security_group,s.span
            from price p left join security s using(market,code,dt)
        ), issuers as (
            select p.*,a.corp_code,a.dt as issuer_available_on
            from securities p asof left join issuer_anchors a on p.market=a.market and p.code=a.code and p.isin=a.isin
              and p.listing_date=a.listing_date and p.span=a.span and p.share_class='보통주' and p.security_group='주권'
              and p.security_name is not distinct from a.security_name and p.short_name is not distinct from a.short_name and p.dt>=a.dt
        ), receipts as (
            select i.*,e.selected_receipt,e.available_on as financial_available_on,e.public_period,e.blocked,e.source_receipt_matched
            from issuers i asof left join replayed_events e on i.corp_code=e.corp_code and i.dt>=e.available_on
        ), industry as (
            select r.*,d.snapshot as industry_date,d.assumed_available_on as industry_available_on
            from receipts r asof left join dated_industry d on r.market=d.market and r.dt>=d.assumed_available_on
        ) select i.* exclude (security_name,short_name), t.taxonomy_version,t.industry_raw,
              false as industry_publication_verified, 'partially_verified_source_inventory' as input_status,
              f.scope,f.revenue_q,f.operating_income_q,f.net_income_q,f.equity
          from industry i left join security s on i.market=s.market and i.code=s.code and i.industry_date=s.dt
              and i.isin=s.isin and i.listing_date=s.listing_date and i.share_class=s.share_class and i.span=s.span
              and i.security_name is not distinct from s.security_name and i.short_name is not distinct from s.short_name
          left join sector_source t on s.market=t.market and s.code=t.stock_code and t.date=s.dt
              and t.industry_raw_dup is null and i.listing_date<=i.industry_date
          left join selected_financials f on i.corp_code=f.corp_code and i.code=f.ticker and i.selected_receipt=f.rcept_no
              and i.public_period=f.report_period_end and i.financial_available_on=f.available_date
              and i.source_receipt_matched and f.timing_verified and f.max_input_available_date<=f.available_date
    """)


def run_evaluation_inventory(root: Path, *, destination=None):
    """Build local preliminary inputs from existing sources. Stored rows are not STEP 18 signal inputs."""
    rows = []
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="evaluation-pit-") as spill, duckdb.connect(
        config={"threads": 2, "memory_limit": "1700MB", "temp_directory": spill}
    ) as con:
        con.execute("set enable_progress_bar=false")
        _register_evaluation(con, root)
        for year in range(2024, 2027):
            con.execute("drop table if exists evaluation_partial")
            _evaluation_year(con, year).create("evaluation_partial")
            frame = con.sql("""
                select market, count(*) as price_rows, count(distinct (dt,code)) as distinct_price_keys,
                       count_if(isin is not null) as matched_security, count_if(corp_code is not null) as dated_issuer,
                       count_if(selected_receipt is not null) as latest_archived_ledger_receipt,
                       count_if(selected_receipt is not null and source_receipt_matched) as matched_raw_disclosure_receipt,
                       count_if(scope in ('CFS','OFS')) as selected_verified_financial_scope,
                       count_if(coalesce(revenue_q,operating_income_q,net_income_q,equity) is not null) as any_selected_core_value,
                       count_if(industry_raw is not null) as snapshot_industry_label,
                       count_if(corp_code is not null and scope in ('CFS','OFS') and industry_raw is not null) as all_three_inputs,
                       count_if(issuer_available_on>dt or financial_available_on>dt or industry_available_on>dt) as future_join,
                       min(dt) as first_day,max(dt) as last_day
                from evaluation_partial group by market order by market
            """).df()
            rows.append(frame.assign(year=year, status="partially_verified_source_inventory"))
            if (frame["price_rows"].ne(frame["distinct_price_keys"]) | frame["future_join"].ne(0)).any():
                raise ValueError("Evaluation input duplicate or future-dated join")
            if destination is not None:
                con.table("evaluation_partial").write_parquet(str(destination / f"{year}.parquet"), compression="zstd")
    return {"evaluation_map_input_inventory": pd.concat(rows, ignore_index=True).convert_dtypes()}


def run_map_identity_inventory(root: Path):
    """Check map linkage using only an available legal issuer and separate unlinked high-impact A cases."""
    price_path = root / DAILY / "*.parquet"
    with duckdb.connect(config={"threads": 2, "memory_limit": "900MB"}) as con:
        con.read_parquet(str(price_path)).create_view("p")
        con.read_parquet(str(root / PIT / "step09_unlinked_candidates.parquet")).create_view("unlinked_a")
        con.read_parquet(str(root / PIT / "issuer_quarter_versions.parquet")).create_view("h")
        annual = con.sql("""
            with legal_history as (select corp_code,min(available_on) as first_usable from h
                                    where version_verified and value_verified group by corp_code),
            eligible as (select *, regexp_full_match(corp_code,'[0-9]{8}') and issuer_available_on<=dt as dated
                         from p where price_signal_eligible)
            select year(e.dt) as year,e.market,e.issuer_link_status,count(*) as signal_opportunities,
                   count_if(e.dated) as legal_id_available, count_if(e.dated and h.first_usable<=e.dt) as with_public_financial_history,
                   count_if(a.code is not null) as published_a_unlinked_cohort,
                   count_if(a.code is not null and e.dated) as public_cohort_restored_before_this_work
            from eligible e left join legal_history h on e.corp_code=h.corp_code
            left join unlinked_a a on e.code=a.code and e.dt=a.dt
            group by all order by 1,2,3
        """).df()
        queue = con.sql("""
            select p.market,p.code,p.isin,p.listing_date,p.spell_id,p.issuer_link_status,
                   min(p.dt) as first_signal_day,max(p.dt) as last_signal_day,count(*) as unresolved_a_days
            from unlinked_a a join p on a.code=p.code and a.dt=p.dt
            where p.corp_code is null group by all order by unresolved_a_days desc
        """).df()
        con.read_parquet(str(root / TIMING)).create_view("step09_timing")
        con.read_parquet(str(root / PIT / "issuer_evidence.parquet")).create_view("issuer_evidence")
        con.read_parquet(str(root / PIT / "original_evidence.parquet")).create_view("original_evidence")
        con.register("missing_signal_spells", queue)
        source = con.sql("""
            with latest as (select * from step09_timing where receipt_version='original' and not receipt_date_disagrees)
            select q.market,q.code,q.isin,q.listing_date,q.spell_id,q.issuer_link_status,
                   count(distinct a.corp_code) as candidate_corporations,
                   count(distinct a.rcept_no) as exact_pre_signal_archived_proofs,
                   count(distinct d.rcept_no) as raw_originals_without_exact_full_key_proof
            from missing_signal_spells q left join issuer_evidence a on q.market=a.market and q.code=a.code
                and q.isin=a.isin and q.listing_date=a.listing_date and q.spell_id=a.spell_id and a.dt<=q.last_signal_day
            left join latest f on f.stock_code=q.code and f.available_on between q.listing_date and q.last_signal_day
            left join original_evidence d on d.rcept_no=f.rcept_no and d.doc_corp=f.corp_code and a.rcept_no is null
            group by all""").df()
        queue = queue.merge(source, on=["market", "code", "isin", "listing_date", "spell_id", "issuer_link_status"],
                            how="left", validate="one_to_one")
        queue["followup_status"] = np.select(
            [queue["candidate_corporations"].gt(1), queue["exact_pre_signal_archived_proofs"].gt(0),
             queue["raw_originals_without_exact_full_key_proof"].gt(0)],
            ["conflicting_corporation_evidence", "check_link_restriction_and_effective_day", "requires_full_security_spell_confirmation"],
            default="requires_dated_original_issuer_proof")
        queue, events = _priority_events(root, queue)
        sources = [str(path) for path in sorted((root / SECURITIES).glob("*.parquet")) if
                   re.fullmatch(r"(kospi|kosdaq)_(201[4-9]|202[0-3])_\d{2}\.parquet", path.name)]
        con.read_parquet(sources).create_view("development_basic")
        checked = con.sql("""
            with missing as (
                select p.dt,p.market,p.code,p.isin,p.listing_date,p.spell_id,s.security_name,s.short_name
                from p join unlinked_a using(code,dt) join development_basic s
                  on p.code=s.stock_code and p.dt=s.date and p.market=s.market and p.isin=s.isin
                  and p.listing_date=try_strptime(s.listing_date,'%Y%m%d')
                  and s.share_class='보통주' and s.security_group='주권' and not s.flag_join_excluded and not s.flag_duplicate_key
                where p.corp_code is null and p.safe_security_id
            ) select m.dt,m.market,m.code,m.isin,m.listing_date,m.spell_id,
                count(distinct e.corp_code) as corp_count,max(e.dt) as latest_dated_original,
                max(e.dt) filter(where e.security_name=m.security_name and e.short_name=m.short_name) as latest_matching_original
            from missing m join issuer_evidence e on m.code=e.code and m.market=e.market and m.isin=e.isin
                and m.listing_date=e.listing_date and m.spell_id=e.spell_id and e.dt<=m.dt and e.receipt_date<e.dt group by all
        """).df()
        older_only = checked.loc[checked["corp_count"].eq(1) & checked["latest_matching_original"].lt(checked["latest_dated_original"])]
        exact_latest = checked.loc[checked["corp_count"].eq(1) & checked["latest_matching_original"].eq(checked["latest_dated_original"])]
        for flagged, status in [(older_only, "only_older_original_matches_traded_name"),
                                (exact_latest, "unique_latest_original_and_exact_traded_name")]:
            events.loc[len(events)] = ["exact_signal_day_audit", status,
                                       flagged.drop_duplicates(["market", "code", "isin", "listing_date", "spell_id"]).shape[0], len(flagged)]
        rationale = queue.groupby(["issuer_link_status", "followup_status"], dropna=False).agg(
            security_spells=("code", "size"), unresolved_a_days=("unresolved_a_days", "sum")).reset_index()
        rationale = pd.concat([rationale, events], ignore_index=True)
        rationale["state"] = "official_source_required"
    return {"development_map_identity": annual, "identity_priority_status": rationale}, queue


def _priority_events(root, queue):
    """Annotate source-dated lifecycle events without treating event names as issuer proof."""
    kind = pd.read_parquet(root / KIND_EVENTS, columns=["stock_code", "market", "announced_listing_date", "listing_type", "reason"])
    kind["listing_date"] = pd.to_datetime(kind["announced_listing_date"], errors="coerce", format="mixed").dt.normalize()
    kind["category"] = np.select([kind["reason"].str.contains("이전상장", na=False),
                                  kind["listing_type"].eq("재상장"), kind["reason"].str.contains("합병|분할|상호변경", na=False),
                                  kind["listing_type"].eq("신규상장")],
                                 ["market_transfer_at_listing", "relisting_at_listing", "merger_split_or_rename_at_listing",
                                  "new_listing_at_listing"], default="other_listing_event")
    events = kind.rename(columns={"stock_code": "code"})
    by_listing = events.groupby(["market", "code", "listing_date"])["category"].agg(set)
    listings = pd.MultiIndex.from_frame(queue[["market", "code", "listing_date"]].assign(
        listing_date=pd.to_datetime(queue["listing_date"]).astype("datetime64[ns]")))

    exits = pd.read_csv(root / KRX_EXITS, dtype=str, usecols=["종목코드", "시장구분", "상장일", "폐지일"])
    exit_market = exits["시장구분"].replace({"유가증권": "KOSPI", "코스닥": "KOSDAQ"})
    exit_start = pd.to_datetime(exits["상장일"], errors="coerce", format="mixed").astype("datetime64[ns]")
    exit_lookup = pd.MultiIndex.from_arrays([exit_market, exits["종목코드"].str.strip(), exit_start])
    reuse = pd.read_csv(root / CODE_REUSE, dtype={"code": str})
    marks = {category: np.fromiter((isinstance(group, set) and category in group for group in by_listing.reindex(listings)),
                                   dtype=bool) for category in events["category"].unique()}
    marks["exchange_delisting_for_same_listing"] = listings.isin(exit_lookup)
    marks["known_historical_code_reuse"] = queue["code"].isin(reuse["code"])
    marks["preferred_or_multiple_security_scope"] = queue["issuer_link_status"].str.contains("preferred", na=False)
    added_rows = []
    for category, flag in marks.items():
        queue[category] = flag
        added_rows.append({"issuer_link_status": "source_event_context", "followup_status": category,
                           "security_spells": int(np.count_nonzero(flag)),
                           "unresolved_a_days": int(queue.loc[flag, "unresolved_a_days"].sum())})
    return queue, pd.DataFrame(added_rows)


def plot_map_readiness(formula, evaluation):
    """Show development formula support and evaluation availability from the aggregate tables."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    focus = formula.loc[formula["check"].eq("complete_issuers") & formula["quarters"].eq(16)]
    for scope, color in [("CFS", "#234a72"), ("OFS", "#b96b2c")]:
        for method, label, linestyle, symbol in [("symmetric_op", "symmetric", "-", "o"),
                                                 ("prior_assets", "prior assets", "--", "x")]:
            sample = focus.loc[focus["scope"].eq(scope) & focus["formula"].eq(method)]
            left.plot(sample["anchor_year"], sample["value"], marker=symbol, linestyle=linestyle,
                      color=color, label=f"{scope} · {label}")
    left.set(title="16-quarter operating earnings", xlabel="Year-end anchor", ylabel="Eligible issuers",
             xticks=sorted(focus["anchor_year"].dropna().unique()))
    coverage = evaluation.groupby("year")[["price_rows", "matched_security", "dated_issuer", "all_three_inputs"]].sum()
    for key, label in [("matched_security", "Exact security"), ("dated_issuer", "Dated DART ID"),
                       ("all_three_inputs", "ID, receipt and industry snapshot")]:
        right.plot(coverage.index, 100 * coverage[key].div(coverage["price_rows"]), "o-", label=label)
    right.set(title="Evaluation source coverage", xlabel="Trading year", ylabel="Vendor price rows (%)",
              xticks=coverage.index, ylim=(0, 105))
    for ax in (left, right):
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    return fig
