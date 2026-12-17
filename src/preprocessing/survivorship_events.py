"""Dated capital actions and separate observed/assumed delisting outcomes."""

import numpy as np
import pandas as pd

from src.backtest_support.delisting import SCENARIOS, load_outcomes, terminal_value
from src.paper_investment.bridge_events import SPLIT_REASONS, resolve_ratio

from .survivorship_prices import EPISODE
from .survivorship_sources import KEY, SPELL, dated, normalize_code, unique


def listing_actions(paths, years, registry):
    fields = ["market", "stock_code", "announced_listing_date", "reason", "source_batch", "source_row"]
    events = pd.concat([pd.read_parquet(paths[year, "corporate_actions"], columns=fields) for year in years],
                       ignore_index=True).rename(columns={"stock_code": "code", "announced_listing_date": "announced_on"})
    events = dated(events, "announced_on").reset_index(names="event_id")
    events["code"] = normalize_code(events.code)
    search = events.merge(registry[[*SPELL, "first_observed", "last_observed"]], on=["market", "code"])
    search = search.loc[search.announced_on.between(search.first_observed, search.last_observed)]
    events = events.merge(unique(search[["event_id", *SPELL[2:]]], ["event_id"]), on="event_id", how="left")
    rules = {"split_consolidation": SPLIT_REASONS, "capital_reduction": "감자", "bonus_issue": "무상증자",
             "rights_issue": "유상증자", "demerger": "인적분할|물적분할", "merger": "합병", "market_transfer": "이전상장"}
    events["kind"] = np.select([events.reason.str.contains(regex, na=False).to_numpy(bool) for regex in rules.values()],
                               list(rules), default="other_listing")
    events["status"] = np.where(events.spell.isna(), "identity_unverified", "notice_only")
    return events


def verify_splits(events, daily):
    splits = events.loc[events.kind.eq("split_consolidation") & events.spell.notna()]
    key_set = splits[SPELL].drop_duplicates()
    quotes = daily.loc[daily.observed_eligible.fillna(False) & daily.krx_price_agrees.fillna(False),
                       [*KEY, "close", "listed_shares", "reference_krw", "adjusted_price_return", "pos"]]
    quotes = quotes.merge(key_set, on=SPELL).rename(columns={"close": "krx_close", "listed_shares": "krx_listed_shares",
                                                             "reference_krw": "base"})
    groups = {key: frame.sort_values("dt") for key, frame in quotes.groupby(SPELL)}
    nearby = {key: frame for key, frame in events.groupby(["market", "code"])}
    answers = []
    for event in splits.itertuples(index=False):
        prices = groups.get(tuple(getattr(event, field) for field in SPELL))
        if prices is None:
            continue
        i = prices.dt.searchsorted(event.announced_on)
        if not 0 < i < len(prices) - 1:
            continue
        old, trade, follow = (prices.iloc[j] for j in (i - 1, i, i + 1))
        if (trade["dt"] != event.announced_on or follow.pos - trade.pos != 1 or follow.pos - old.pos > 30):
            continue
        notices = nearby[event.market, event.code]
        conflicts = notices.announced_on.gt(old["dt"]) & notices.announced_on.le(follow["dt"])
        if conflicts.sum() != 1:
            continue
        result = resolve_ratio(old, trade, follow, consolidation="병합" in event.reason)
        if result:
            answers.append((event.event_id, *result, trade["dt"], follow["dt"]))
    verified = pd.DataFrame(answers, columns=["event_id", "ratio", "ratio_evidence", "effective_on", "confirmed_on"])
    verified = dated(verified, "effective_on", "confirmed_on")
    result = events.merge(verified, on="event_id", how="left", validate="one_to_one")
    result.loc[result.kind.eq("split_consolidation") & result.ratio.isna() & result.spell.notna(), "status"] = "ratio_unverified"
    result.loc[result.ratio.notna(), "status"] = "market_evidence_verified"
    return result


def cash_dividends(paths, years):
    fields = ["stock_code", "isin", "share_class", "cash_dividend_per_share", "record_date", "cash_payment_date",
              "ex_dividend_date", "ex_dividend_evidence", "mapping_status", "payment_date_status"]
    rows = pd.concat([pd.read_parquet(paths[year, "dividends"], columns=fields) for year in years], ignore_index=True)
    rows = rows.loc[rows.share_class.eq("common") & rows.mapping_status.eq("matched")].copy()
    rows["kind"] = "cash_dividend"
    rows["status"] = np.where(rows.ex_dividend_evidence.notna() & rows.ex_dividend_date.notna(),
                              "ex_date_verified", "ex_date_unverified")
    return rows


def delisting_outcomes(exits, path, terminal_quotes):
    outcomes = load_outcomes(path).rename(columns={"stock_code": "code", "delist_date": "delisting_date"})
    keys = ["market", "code", "delisting_date"]
    outcomes = unique(outcomes, keys)
    # Refuse non-unique official episodes even if the outcomes CSV has only one row for the code/date.
    eligible = unique(exits, keys).dropna(subset=SPELL)
    linked = eligible[["exit_id", *EPISODE, *[c for c in SPELL if c not in EPISODE], "reason_type", "liq_start", "liq_end"]].merge(
        outcomes, on=keys, how="left", validate="one_to_one", suffixes=("", "_source"))
    quotes = terminal_quotes.set_index(KEY)
    records = []
    for row in linked.to_dict("records"):
        if pd.isna(row["episode"]):
            continue
        record = dict(row, stock_code=row["code"], delist_date=row["delisting_date"])
        for scenario in SCENARIOS:
            value = terminal_value(record, scenario)
            basis = "assumption" if value.is_assumed else value.status
            amount = value.value
            value_date = value.value_date
            confirmed_cash = (scenario == "base" and row["recovery_status"] == "CONFIRMED_CASH"
                              and row["settlement_date_known"] is True and pd.notna(row["settlement_date"])
                              and row["settlement_date"] >= row["delisting_date"]
                              and pd.notna(row["recovery_actual_source"]) and pd.notna(row["recovery_actual"])
                              and row["recovery_actual"] >= 0)
            if confirmed_cash:
                amount, basis, value_date = row["recovery_actual"], "CONFIRMED_CASH", row["settlement_date"]
            if value.status == "CONFIRMED_TRADE" and not value.is_assumed:
                trade_key = (value.value_date, *(row[name] for name in SPELL))
                date_ok = (pd.notna(row["liq_start"]) and pd.notna(row["liq_end"]) and pd.notna(value.value_date)
                           and row["liq_start"] <= value.value_date <= row["liq_end"])
                if not (date_ok and trade_key in quotes.index and quotes.close.at[trade_key] == amount):
                    amount, basis = None, "liquidation_trade_unverified"
            records.append(dict(exit_id=row["exit_id"], scenario=scenario, status=basis, proceeds_krw=amount,
                                value_date=value_date, is_assumed=value.is_assumed, successor_code=value.link_to_code,
                                evidence=row["recovery_actual_source"] if confirmed_cash else value.note))
    result = pd.DataFrame(records, columns=["exit_id", "scenario", "status", "proceeds_krw", "value_date",
                                           "is_assumed", "successor_code", "evidence"])
    unresolved = exits.loc[~exits.exit_id.isin(result.exit_id), ["exit_id"]].assign(
        scenario="base", status="unresolved", is_assumed=False)
    result = pd.concat([result, unresolved], ignore_index=True)
    result = dated(result, "value_date")
    return exits.merge(result, on="exit_id", validate="one_to_many")
