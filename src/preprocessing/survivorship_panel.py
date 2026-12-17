"""Month-end feature inputs and maturity-aware return labels."""

import duckdb
import numpy as np
import pandas as pd

from src.analysis.multi_horizon_abc import HORIZONS
from src.analysis.valuation_core import inputs as core
from .stock_master_listing import _name_key
from .survivorship_sources import IDENTITY, KEY, SPELL, dated, normalize_code, unique

PIT_VALUES = ["revenue_q", "operating_income_q", "net_income_q", "equity", "revenue_yoy", "roe_verified_ratio",
              "debt_to_equity", "per"]
MARKET_VALUES = ["market_cap_krw", "turnover_ratio", "momentum_20d", "momentum_60d", "momentum_120d", "beta_252d"]
MODELS = ("M1", "M2", "M3", "M4")
SCORE_KEY = ["dt", "corp_code", "market", "taxonomy_version", "industry_raw", "scope"]
STEP26_FIELDS = list(dict.fromkeys([*core.PANEL_FIELDS, *PIT_VALUES, *[c for c in MARKET_VALUES if c != "turnover_ratio"],
                                  "share_class", "turnover_proxy"]))


def market_features(rows, index):
    """Compute features from consecutive verified observations on the market-session axis."""
    days = index.sort_values("pos").copy()
    days["index_return"] = days.groupby("market").close.pct_change()
    rows = rows.merge(days[["market", "pos", "index_return"]], on=["market", "pos"], validate="many_to_one")
    rows = rows.sort_values([*SPELL, "pos"])
    groups = rows.groupby(SPELL, sort=False).indices
    r = rows.adjusted_price_return.to_numpy(dtype=float, na_value=np.nan)
    dates = rows.pos.to_numpy()
    m = rows.index_return.to_numpy(dtype=float, na_value=np.nan)
    results = {field: np.full(len(rows), np.nan) for field in MARKET_VALUES if field.startswith(("momentum", "beta"))}
    for positions in groups.values():
        returns = pd.Series(r[positions]).where(lambda values: values.gt(-1) & np.isfinite(values))
        market = pd.Series(m[positions]).where(returns.notna())
        pos = pd.Series(dates[positions])
        for n in (20, 60, 120):
            contiguous = pos.sub(pos.shift(n - 1)).eq(n - 1)
            results[f"momentum_{n}d"][positions] = np.expm1(np.log1p(returns).rolling(n).sum()).where(contiguous)
        contiguous = pos.sub(pos.shift(251)).eq(251)
        variance = market.rolling(252).var()
        results["beta_252d"][positions] = returns.rolling(252).cov(market).div(variance.where(variance.gt(0))).where(contiguous)
    return rows.assign(**results).drop(columns="index_return")


def verified_history(path, from_26):
    fields = ["corp_code", "stock_code", "rcept_no", "period_end", "available_on", "receipt_date", "max_input_available_date",
              "scope", "currency", "version_verified", "revenue_q", "operating_income_q", "net_income_q", "equity",
              "original_receipt", "receipt_version", "fiscal_quarter", "ordering_end", "net_income_definition",
              "equity_definition"]
    history = pd.concat([pd.read_parquet(path, columns=fields), *[
        pd.read_parquet(source, columns=fields) for source in from_26]], ignore_index=True)
    history = dated(history, "period_end", "available_on", "receipt_date", "max_input_available_date", "ordering_end")
    valid = (history.version_verified.eq(True) & history.currency.eq("KRW") & history.scope.isin(["CFS", "OFS"])
             & history.period_end.lt(history.receipt_date) & history.receipt_date.le(history.available_on)
             & history.max_input_available_date.notna())
    history = history.loc[valid].copy()
    history["usable_on"] = history.available_on.where(history.available_on.ge(history.max_input_available_date),
                                                       history.max_input_available_date)
    return unique(history, ["corp_code", "period_end", "scope", "rcept_no"])


def filing_issuer_evidence(history, proof_path, quote_files):
    docs = pd.read_parquet(proof_path, columns=["rcept_no", "doc_corp", "historical_name", "sha256", "kind"])
    docs = docs.loc[docs.kind.eq("document")].dropna(subset=["rcept_no", "doc_corp", "historical_name", "sha256"])
    receipts = history.loc[history.rcept_no.eq(history.original_receipt) & history.receipt_date.lt(history.available_on),
                           ["stock_code", "corp_code", "rcept_no", "receipt_date", "available_on"]].drop_duplicates()
    receipts = receipts.merge(docs, left_on=["rcept_no", "corp_code"], right_on=["rcept_no", "doc_corp"])
    receipts = receipts.assign(code=normalize_code(receipts.stock_code))
    with duckdb.connect(config={"threads": 4, "preserve_insertion_order": False}) as db:
        db.register("receipts", receipts)
        db.read_parquet([str(p) for p in quote_files]).create_view("securities")
        matched = db.sql("""
            select s.market, s.code, s.isin, s.listing_date, s.dt as issuer_available_on,
                   s.security_name, r.historical_name, r.corp_code, r.rcept_no as issuer_receipt
            from securities s join receipts r on s.code = r.code and s.dt = r.available_on
            where s.listing_date <= r.receipt_date
        """).df()
    named = _name_key(matched.security_name).str.removesuffix("보통주").eq(_name_key(matched.historical_name))
    matched = dated(matched.loc[named & _name_key(matched.historical_name).ne("")].copy(), "issuer_available_on", "listing_date")
    distinct = matched.groupby(IDENTITY).corp_code.transform("nunique")
    return matched.loc[distinct.eq(1)].sort_values("issuer_available_on").drop_duplicates(IDENTITY)


def pit_snapshots(anchors, history):
    """Select the latest verified quarter and preserve receipt, scope and maximum input date."""
    anchors = anchors[[*KEY, "corp_code"]].dropna(subset=["corp_code"])
    anchors = anchors.reset_index(drop=True).reset_index(names="signal_id")
    with duckdb.connect() as db:
        db.register("anchors", anchors)
        db.register("history", history)
        return db.sql("""
            select a.* exclude(signal_id), h.rcept_no as receipt, h.original_receipt, h.receipt_version,
                   h.period_end, h.receipt_date, h.scope, h.currency, h.usable_on as financial_available_on,
                   h.max_input_available_date as source_input_available_on,
                   h.revenue_q, h.operating_income_q, h.net_income_q, h.equity,
                   case when prior.revenue_q > 0 then h.revenue_q / prior.revenue_q - 1 end as revenue_yoy,
                   prior.rcept_no as revenue_prior_receipt,
                   earnings.net_income_ttm,
                   case when prior.equity > 0 and h.equity > 0 and prior.equity_definition = h.equity_definition
                        then earnings.net_income_ttm / ((prior.equity + h.equity) / 2) end as roe_verified_ratio
            from anchors a join lateral (
                select * from history h
                where a.corp_code = h.corp_code and h.usable_on <= a.dt and h.period_end < a.dt
                order by h.period_end desc, (h.scope='CFS') desc, h.usable_on desc, h.receipt_date desc,
                         h.rcept_no desc limit 1
            ) h on true left join lateral (
                select prior.revenue_q, prior.rcept_no, prior.equity, prior.equity_definition from history prior
                where prior.corp_code = h.corp_code and prior.scope = h.scope and prior.usable_on <= a.dt
                and date_trunc('month', prior.period_end) = date_trunc('month', h.period_end - interval 1 year)
                and prior.fiscal_quarter = h.fiscal_quarter
                order by prior.period_end desc, prior.usable_on desc, prior.receipt_date desc, prior.rcept_no desc limit 1
            ) prior on true
            left join lateral (
                select case when count(*) = 4 and count(distinct fiscal_quarter) = 4 and count(net_income_q) = 4
                                 and date_diff('month', min(period_end), max(period_end)) = 9
                            then sum(net_income_q) end as net_income_ttm
                from (
                    select distinct on (date_trunc('month', t.period_end)) t.period_end, t.fiscal_quarter, t.net_income_q
                    from history t
                    where t.corp_code = h.corp_code and t.scope = h.scope
                      and t.net_income_definition = h.net_income_definition
                      and t.equity_definition = h.equity_definition and h.net_income_definition is not null
                      and t.usable_on <= a.dt and t.period_end <= h.period_end
                      and date_diff('month', t.period_end, h.period_end) between 0 and 9
                    order by date_trunc('month', t.period_end), t.usable_on desc, t.rcept_no desc
                ) t
            ) earnings on true
        """).df()


def month_panel(path, valuation, issuer_path, daily, history, ends, documents):
    baseline = dated(pd.read_parquet(path, columns=STEP26_FIELDS), "dt", "listing_date", "financial_available_on",
                     "issuer_available_on", "industry_available_on", "period_end", "receipt_date",
                     "source_input_available_on")
    baseline = baseline.loc[baseline.share_class.eq("보통주") & baseline[SPELL].notna().all(axis=1)].copy()
    baseline["in_step26"] = True
    baseline["turnover_ratio"] = baseline.turnover_proxy
    baseline["pit_source"] = np.where(baseline.valid_financial.eq(True), "STEP26", "unverified")
    anchors = daily.loc[daily.dt.isin(ends), [*KEY, "close", "volume", "price_observed", "krx_price_agrees", "security_name",
                        "observed_eligible", "trading_status", *MARKET_VALUES]].copy()
    issuer_fields = [*KEY, "corp_code", "issuer_available_on", "issuer_verified"]
    issuer = dated(pd.read_parquet(issuer_path, columns=issuer_fields), "dt", "listing_date", "issuer_available_on")
    issuer = issuer.loc[issuer.issuer_verified.eq(True) & issuer.issuer_available_on.le(issuer.dt)].dropna(subset=KEY)
    anchors = anchors.merge(unique(issuer, KEY), on=KEY, how="left", validate="one_to_one")
    fallback = documents[[*IDENTITY, "issuer_available_on", "historical_name", "corp_code", "issuer_receipt"]]
    anchors = anchors.merge(fallback, on=IDENTITY, how="left", suffixes=("", "_filing"), validate="many_to_one")
    corroborated = (_name_key(anchors.security_name).str.removesuffix("보통주").eq(_name_key(anchors.historical_name))
                    & anchors.issuer_available_on_filing.le(anchors.dt) & anchors.corp_code.isna())
    anchors.loc[corroborated, "corp_code"] = anchors.loc[corroborated, "corp_code_filing"]
    anchors.loc[corroborated, "issuer_available_on"] = anchors.loc[corroborated, "issuer_available_on_filing"]
    anchors.loc[corroborated, "issuer_verified"] = True
    anchors["issuer_receipt"] = anchors.issuer_receipt.where(corroborated)
    anchors = anchors.drop(columns=["corp_code_filing", "issuer_available_on_filing", "historical_name"])
    membership = baseline[KEY].assign(in_step26=True)
    anchors = anchors.merge(membership, on=KEY, how="left", validate="one_to_one")
    added = anchors.loc[anchors.in_step26.isna()].drop(columns="in_step26").copy()
    snapshots = dated(pit_snapshots(added, history), "dt", "listing_date", "period_end", "receipt_date",
                      "financial_available_on", "source_input_available_on")
    added = added.merge(snapshots.drop(columns="corp_code"), on=KEY, how="left", validate="one_to_one")
    added["in_step26"] = False
    added["share_class"] = "보통주"
    added["valid_financial"] = added.receipt.notna()
    added["per"] = added.market_cap_krw.div(added.net_income_ttm.where(added.net_income_ttm.ne(0)))
    added["pit_source"] = np.where(added.valid_financial, "verified_receipt_replay", "unverified")
    base = baseline.merge(anchors[[*KEY, "trading_status"]], on=KEY, how="left", validate="one_to_one")
    panels = pd.concat([base, added], ignore_index=True)
    panels["split"] = core.split(panels.dt)
    panels["eligible_key"] = (panels.observed_eligible.eq(True) & panels.price_observed.eq(True)
                              & panels.krx_price_agrees.eq(True) & panels.volume.gt(0) & panels.close.gt(0)
                              & panels.trading_status.ne("liquidation"))
    panels["financial_pit"] = (panels.valid_financial.eq(True) & panels.issuer_verified.eq(True)
                               & panels.issuer_available_on.le(panels.dt) & panels.financial_available_on.le(panels.dt)
                               & panels.source_input_available_on.le(panels.dt) & panels.period_end.lt(panels.dt)
                               & panels.receipt_date.le(panels.financial_available_on))
    panels["earnings_yield"] = (1 / panels.per).where(panels.financial_pit & panels.per.ne(0) & np.isfinite(panels.per))
    fields = ["date", "market", "stock_code", "isin", "listing_date", "close", "PBR", "BPS", "share_class"]
    values = pd.read_parquet(valuation, columns=fields, filters=[("date", "in", [d.strftime("%Y%m%d") for d in ends])])
    values = dated(values.rename(columns={"date": "dt", "stock_code": "code", "PBR": "krx_pbr", "BPS": "krx_bps"}),
                   "dt", "listing_date")
    values["code"] = normalize_code(values.code)
    for field in ("close", "krx_pbr", "krx_bps"):
        values[field] = pd.to_numeric(values[field], errors="coerce").astype("Float64")
    keys = ["dt", *IDENTITY, "close"]
    values = unique(values.loc[values.share_class.eq("보통주"), [*keys, "krx_pbr", "krx_bps"]].dropna(subset=keys), keys)
    return panels.merge(values, on=keys, how="left", validate="many_to_one")


def attach_baseline_scores(panel, scores):
    """Carry the existing peer valuations for verified, exact baseline signal keys."""
    fields = [*SCORE_KEY, "model", "valuation_ready", "pool", "relative_discount"]
    scores = core._dates(pd.read_parquet(scores, columns=fields))
    candidates = scores.loc[scores.pool.eq("native") & scores.valuation_ready.eq(True),
                            [*SCORE_KEY, "model", "relative_discount"]].dropna()
    candidates = unique(candidates, [*SCORE_KEY, "model"])
    wide = candidates.pivot(index=SCORE_KEY, columns="model", values="relative_discount").reindex(columns=MODELS).reset_index()
    merged = panel.merge(wide, on=SCORE_KEY, how="left", validate="many_to_one")
    merged[list(MODELS)] = merged[list(MODELS)].where(merged.in_step26, axis=0)
    return merged, scores.loc[scores.pool.eq("native")]


def fill_pr103(panel, path):
    fields = ["per", "debt_to_equity", "roe_verified_ratio", "revenue_q", "revenue_yoy", "operating_income_q"]
    if path is None:
        return panel.assign(pr103_fields="")
    match = [*KEY, "corp_code", "receipt", "scope", "period_end", "receipt_date", "close"]
    timing = ["issuer_available_on", "financial_available_on", "source_input_available_on"]
    sample = pd.read_parquet(path, columns=[*match, *timing, *fields, "valid_financial", "issuer_verified", "currency"])
    sample = dated(sample, "dt", "listing_date", "period_end", "receipt_date", *timing)
    matched = sample[[*match, *timing]].notna().all(axis=1)
    matched &= (sample.valid_financial.eq(True) & sample.issuer_verified.eq(True) & sample.currency.eq("KRW")
                & sample[timing].le(sample.dt, axis=0).all(axis=1) & sample.period_end.lt(sample.receipt_date)
                & sample.receipt_date.le(sample.financial_available_on))
    recovered = unique(sample.loc[matched, [*match, *fields]], match)
    data = panel.merge(recovered, on=match, how="left", suffixes=("", "_pr103"), validate="many_to_one")
    data["pr103_fields"] = ""
    for field in fields:
        source = data.pop(f"{field}_pr103")
        fill = data[field].isna() & source.notna() & np.isfinite(source) & data.financial_pit
        data.loc[fill, "pr103_fields"] += f"{field};"
        data.loc[fill, field] = source.loc[fill]
    data["earnings_yield"] = (1 / data.per).where(data.financial_pit & data.per.ne(0) & np.isfinite(data.per))
    return data


def return_labels(panel, index, daily_files, outcomes, label_input):
    """Apply PR #105's entry, calendar, horizon and split rules before classifying exits."""
    keep = panel.loc[panel.dt.lt(core.FINAL) & panel.eligible_key].copy()
    # The price path is keyed by the listing spell even when the issuer remains unverified.
    # Map that path to the signal's issuer only after PR #105 has applied its price checks.
    cutoff = pd.Timestamp("2023-12-31")
    observed = index.loc[index.dt.lt(core.FINAL)]
    fields = [*KEY, "close", "volume", "observed_eligible", "krx_price_agrees", "price_observed",
              "adjusted_price_return", "trading_status"]
    label_input.mkdir(parents=True, exist_ok=True)
    staged = {}
    with duckdb.connect(config={"threads": 4, "preserve_insertion_order": False}) as db:
        for year, path in zip(range(2014, 2024), daily_files, strict=True):
            for market in ("KOSPI", "KOSDAQ"):
                staged[year, market] = destination = label_input / f"{year}_{market}.parquet"
                db.read_parquet(str(path)).create_view("prices", replace=True)
                db.sql(f"select {', '.join(fields)}, '' as corp_code from prices where market = ?",
                       params=[market]).write_parquet(str(destination))
    results = []
    for (year, market), signals in keep.groupby([keep.dt.dt.year, "market"]):
        # At most 121 trading sessions are needed after December's signal. The next partition suffices.
        paths = [staged[y, market] for y in range(year, min(year + 2, 2024))]
        results.append(core.forward_labels(signals.assign(corp_code=""), observed, paths, horizons=tuple(HORIZONS),
                                           start=pd.Timestamp("2014-01-01"), observed_through=cutoff,
                                           purge_splits=True, diagnose_halts=True))
    labels = pd.concat(results, ignore_index=True)
    labels = labels.drop(columns="corp_code").merge(keep[[*KEY, "corp_code"]], on=KEY, validate="many_to_one")
    exits = outcomes.loc[outcomes.scenario.eq("base")].dropna(subset=SPELL)
    terminal = exits[[*SPELL, "exit_id", "delisting_date", "reason_type", "status"]].rename(columns={"status": "settlement_status"})
    labels = labels.merge(terminal, on=SPELL,
                          how="left", validate="many_to_one")
    horizon_exit = labels.delisting_date.le(labels.label_end) & labels.delisting_date.gt(labels.dt)
    observed_window = labels.label_status.isin(["entry_unverified", "official_halt", "path_unverified"])
    labels.loc[horizon_exit & observed_window, "label_status"] = "confirmed_delisting_" + labels.loc[
        horizon_exit & observed_window, "reason_type"]
    return labels


def terminal_labels(labels, outcomes, daily_files, actions):
    """Value an evidenced sale or explicit scenario only across a verified unbroken share basis."""
    candidates = labels.loc[labels.label_status.str.startswith("confirmed_delisting_") & labels.entry_status.eq("verified")]
    candidates = candidates.merge(outcomes.loc[outcomes.proceeds_krw.notna(),
        ["exit_id", "scenario", "status", "proceeds_krw", "value_date", "is_assumed"]], on="exit_id")
    candidates = candidates.loc[candidates.value_date.gt(candidates.entry_date)
                                & candidates.value_date.le(candidates.label_end)]
    candidates = candidates.reset_index(drop=True).reset_index(names="scenario_id")
    action_types = ["split_consolidation", "capital_reduction", "bonus_issue", "rights_issue", "demerger", "merger"]
    capital = actions.loc[actions.kind.isin(action_types), ["market", "code", "announced_on"]]
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB", "preserve_insertion_order": False}) as db:
        db.register("candidates", candidates)
        db.register("capital", capital)
        db.read_parquet([str(p) for p in daily_files]).create_view("prices")
        matched = db.sql("""
            select c.scenario_id, first(p.close order by p.pos) as entry_price,
                   first(p.dt order by p.pos) as first_date,
                   count(p.dt) as rows, max(p.pos) - min(p.pos) + 1 as window_sessions,
                   count(p.adjusted_price_return) filter (where p.dt > c.entry_date) as verified_returns,
                   count(p.listed_shares) as share_rows, count(distinct p.listed_shares) as share_counts
            from candidates c join prices p using (market, code, isin, listing_date, spell)
            where p.dt between c.entry_date and c.value_date
              and (p.dt < c.value_date or p.trading_status <> 'liquidation')
              and p.price_observed and p.krx_price_agrees
              and not exists (select 1 from capital a where a.market=c.market and a.code=c.code
                              and a.announced_on>c.entry_date and a.announced_on<=c.value_date)
            group by c.scenario_id
        """).df()
    rows = candidates.merge(matched, on="scenario_id", how="left", validate="one_to_one")
    evidence = (pd.to_datetime(rows.first_date).eq(rows.entry_date) & rows.entry_price.gt(0)
                & rows.rows.eq(rows.window_sessions) & rows.verified_returns.eq(rows.rows - 1)
                & rows.share_counts.eq(1) & rows.share_rows.eq(rows.rows))
    rows["scenario_status"] = np.where(evidence, "valued", "share_basis_or_path_unverified")
    rows["forward_return"] = rows.proceeds_krw.div(rows.entry_price).sub(1).where(evidence)
    # With confirmed entry, a zero-proceeds price-return assumption is independent of the final share count.
    zero = (rows.scenario.eq("zero") & rows.is_assumed.eq(True) & rows.proceeds_krw.eq(0)
            & ~rows.label_status.eq("confirmed_delisting_transfer"))
    rows.loc[zero, "scenario_status"] = "valued"
    rows.loc[zero, "forward_return"] = -1.0
    rows["market_adjusted_return"] = rows.forward_return - rows.market_return
    return rows[[*KEY, "horizon", "entry_date", "label_end", "exit_id", "scenario", "status", "scenario_status",
                 "value_date", "is_assumed", "proceeds_krw", "forward_return", "market_adjusted_return"]]


def apply_verified_terminal_labels(labels, scenarios):
    selected = scenarios.loc[scenarios.scenario.eq("base") & scenarios.scenario_status.eq("valued")
                             & ~scenarios.is_assumed.eq(True),
                             [*KEY, "horizon", "status", "value_date", "forward_return", "market_adjusted_return"]].rename(
                                 columns={"status": "terminal_evidence"})
    result = labels.merge(selected, on=[*KEY, "horizon"], how="left", suffixes=("", "_terminal"), validate="one_to_one")
    confirmed = result.forward_return_terminal.notna() & result.forward_return.isna()
    result.loc[confirmed, "label_status"] = "verified_terminal_" + result.loc[confirmed, "terminal_evidence"].str.lower()
    for column in ("forward_return", "market_adjusted_return"):
        result.loc[confirmed, column] = result.loc[confirmed, f"{column}_terminal"]
    return result.drop(columns=["forward_return_terminal", "market_adjusted_return_terminal"])
