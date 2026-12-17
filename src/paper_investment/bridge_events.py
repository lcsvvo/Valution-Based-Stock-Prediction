"""Map dated STEP 77 corporate-action evidence to the engine's listing identities."""

import numpy as np
import pandas as pd

from src.backtest_support.delisting import terminal_value

from .inputs import FIELDS

KEY = ["market", "code", "isin", "listing_date"]
TRANSFER = ["security_id", "market", "code"]
WINDOW = [*TRANSFER, "liq_start", "liq_end", "last_trade", "delist_on"]
SUPPLEMENT = ["dt", *TRANSFER, "liq_close", "liq_volume"]


def dated(frame, *columns):
    return frame.assign(**{name: pd.to_datetime(frame[name], errors="raise").astype("datetime64[ns]")
                           for name in columns})


def new_event(kind, identity, day):
    return dict(effective_on=day, available_on=day, security_id=identity, kind=kind)


SPLIT_REASONS = r"액면\s*분할|주식\s*분할|주식\s*병합|액면\s*병합"
RATIOS = np.array([1/100, 1/50, 1/25, 1/20, 1/10, 1/5, 1/4, 1/3, 1/2,
                   2, 3, 4, 5, 10, 20, 25, 50, 100])
RATIO_TOLERANCE = .015
QUOTE_FIELDS = [*KEY, "spell", "dt", "krx_close", "base", "volume", "krx_price_agrees",
                "krx_listed_shares", "adjusted_price_return"]


def normalized_code(values):
    return values.astype("string").str.strip().str.upper().str.zfill(6)


def spell_match(exits, spells, sessions, *, master=False):
    """Match unique time-consistent episodes, keeping ambiguous candidates unresolved."""
    keys = ["market", "code"] if master else ["market", "code", "isin"]
    search = exits.reset_index(drop=True).reset_index(names="exit_row").merge(spells, on=keys, suffixes=("_source", ""))
    search = search.loc[search["first"].le(search.delisting_date)]
    if master:
        # KRX's dated code record must meet a single verified spell ending immediately before it.
        positions = sessions.searchsorted(search.delisting_date)
        last = sessions.searchsorted(search["last"])
        search = search.loc[search["last"].lt(search.delisting_date) & (positions - last <= 5)]
    else:
        exact = search.listing_date.eq(search.listing_date_source)
        viable = search["last"].le(search.delisting_date)
        close_episode = sessions.searchsorted(search.delisting_date) - sessions.searchsorted(search["last"]) <= 5
        search = search.loc[exact | (viable & close_episode)].copy()
        search["exact"] = search.listing_date.eq(search.listing_date_source)
        search = search.loc[search.exact.eq(search.groupby("exit_row").exact.transform("max"))]
    ambiguous = set(search.loc[search.duplicated("exit_row", keep=False), "exit_row"])
    unique = search.loc[~search.exit_row.isin(ambiguous)]
    reused = unique.base_id.duplicated(keep=False)
    return unique.loc[~reused], len(ambiguous) + int(reused.sum())


def nearest_ratio(value):
    if pd.isna(value) or not np.isfinite(value) or value <= 0:
        return None
    distance = abs(value / RATIOS - 1)
    best = distance.argmin()
    return float(RATIOS[best]) if distance[best] <= RATIO_TOLERANCE else None


def resolve_ratio(previous, traded, follow, *, consolidation):
    """Confirm a common share ratio with independently observed shares and price bases."""
    old_shares, new_shares, stable_shares = (row.krx_listed_shares for row in (previous, traded, follow))
    if any(pd.isna(x) or not np.isfinite(x) or x <= 0 for x in (old_shares, new_shares, stable_shares)):
        return None
    if stable_shares != new_shares:
        return None
    adj = traded.adjusted_price_return
    if pd.notna(adj):
        estimate = (1 + adj) * previous.krx_close / traded.krx_close
        source = "adjusted_return"
    elif pd.notna(traded.base) and traded.base > 0:
        estimate = previous.krx_close / traded.base
        source = "basis_and_listed_shares"
    else:
        return None
    ratio = nearest_ratio(estimate)
    if ratio is None or (ratio < 1) != consolidation or abs(new_shares / old_shares / ratio - 1) > RATIO_TOLERANCE:
        return None
    move = ratio * traded.krx_close / previous.krx_close - 1
    after = follow.krx_close / traded.krx_close - 1
    if abs(move) > .31 or abs(after) > .31 or pd.isna(follow.adjusted_price_return):
        return None
    if abs(after - follow.adjusted_price_return) > .005:
        return None
    return ratio, source


def split_events(paths, spells, sessions, aliases):
    years = sorted(sessions.dt.year.unique())
    actions = pd.concat([
        pd.read_parquet(paths[y, "corporate_actions"],
                        columns=["market", "stock_code", "announced_listing_date", "reason"])
        for y in years
    ], ignore_index=True).rename(columns={"stock_code": "code", "announced_listing_date": "day"})
    actions = dated(actions, "day")
    actions["code"] = normalized_code(actions.code)
    actions = actions.loc[actions.day.between(sessions.min(), sessions.max())].drop_duplicates()
    selected = actions.loc[actions.reason.str.contains(SPLIT_REASONS, regex=True, na=False)]
    keys = ["market", "code", "day"]
    split = selected[keys].drop_duplicates()
    candidates = split.merge(spells, on=["market", "code"])
    candidates = candidates.loc[candidates.day.between(candidates["first"], candidates["last"])]
    candidates = candidates.loc[~candidates.duplicated(keys, keep=False)].copy()
    candidates["base_id"] = candidates.base_id.replace(aliases)
    relevant = candidates[["market", "code"]].drop_duplicates()
    observed = []
    for year in years:
        quotes = pd.read_parquet(paths[year, "daily"], columns=QUOTE_FIELDS)
        quotes = quotes.loc[quotes.krx_price_agrees.eq(True) & quotes.krx_close.gt(0) & quotes.volume.gt(0)]
        quotes = quotes.merge(relevant, on=["market", "code"], validate="many_to_one")
        observed.append(dated(quotes, "dt", "listing_date"))
    quote_key = [*KEY, "spell"]
    by_security = {k: g.sort_values("dt") for k, g in pd.concat(observed).groupby(quote_key, observed=True)}
    by_symbol = {k: g for k, g in actions.groupby(["market", "code"], observed=True)}
    matched_reasons = selected.merge(candidates[keys], on=keys)
    action_types = matched_reasons.groupby(keys, observed=True).reason.agg(
        lambda reasons: reasons.iat[0] if len(reasons) == 1 else "복수 유형")
    audited_types = action_types.value_counts()
    audit = {f"original_freeze_type_{reason}": int(count) for reason, count in audited_types.items()}
    other = actions.loc[actions.reason.str.contains(r"무상증자|감자", na=False)
                        & ~actions.reason.str.contains(SPLIT_REASONS, na=False)]
    audit["other_capital_actions_not_converted"] = len(other[keys].drop_duplicates())
    audit["unmatched_split_dates"] = len(split) - len(candidates)
    audit["split_formula_available"] = 0
    audit["split_formula_confirmed"] = 0
    audit["split_basis_shares_confirmed"] = 0
    events = []
    unresolved_ids = set()
    first_unresolved = {}
    active_until = {}
    for row in candidates.sort_values("day").itertuples(index=False):
        sid, day = row.base_id, row.day
        effective = sessions.iloc[sessions.searchsorted(day)]
        quotes = by_security.get(tuple(getattr(row, field) for field in quote_key))
        result = None
        if quotes is not None:
            position = quotes.dt.searchsorted(effective)
            if position > 0 and position + 1 < len(quotes):
                previous, traded, follow = (quotes.iloc[j] for j in (position - 1, position, position + 1))
                first, second, third = (item["dt"] for item in (previous, traded, follow))
                audit["split_formula_available"] += int(pd.notna(traded.adjusted_price_return))
                others = by_symbol[(row.market, row.code)]
                conflicting = others.loc[others.day.gt(first) & others.day.le(third)]
                # Simultaneous issuance or nearby changes make a share-count ratio ambiguous.
                if (len(conflicting) == 1 and conflicting.day.iat[0] == day
                        and sessions.searchsorted(third) - sessions.searchsorted(first) <= 30
                        and sessions.searchsorted(third) - sessions.searchsorted(effective) <= 5
                        and active_until.get(sid, pd.Timestamp.min) < effective):
                    consolidation = "병합" in conflicting.reason.iat[0]
                    result = resolve_ratio(previous, traded, follow, consolidation=consolidation)
        events.append(new_event("freeze", sid, effective))
        if result is None:
            unresolved_ids.add(sid)
            first_unresolved.setdefault(sid, effective)
            continue
        ratio, source = result
        audit["split_formula_confirmed" if source == "adjusted_return" else "split_basis_shares_confirmed"] += 1
        active_until[sid] = third
        split_event = new_event("split", sid, effective)
        events.append(dict(split_event, available_on=third, ratio=ratio))
        if sid not in unresolved_ids:
            events.append(new_event("resume", sid, third))
    audit["split_ratio_unconfirmed"] = len(candidates) - audit["split_formula_confirmed"] - audit["split_basis_shares_confirmed"]
    events = [event for event in events if event["kind"] != "resume"
              or event["effective_on"] < first_unresolved.get(event["security_id"], pd.Timestamp.max)]
    return events, audit


def build_events(paths, spells, sessions):
    start, end = sessions.min(), sessions.max()
    years = sorted(sessions.dt.year.unique())
    exit_fields = [*KEY, "dt", "delisting_date", "close_krw", "volume_shares"]
    exits = pd.concat([
        pd.read_parquet(paths[y, "delisted_price_supplement"],
                        columns=[{"code": "stock_code"}.get(c, c) for c in exit_fields],
                        filters=[("delisting_date", ">=", start), ("delisting_date", "<=", end)])
        for y in years
    ], ignore_index=True).rename(columns={"stock_code": "code"})
    exits = dated(exits, "dt", "listing_date", "delisting_date")
    exits = exits.loc[exits.dt.between(start, end) & exits.delisting_date.between(start, end)].copy()
    exits["code"] = normalized_code(exits.code)
    exit_keys = exits[[*KEY, "delisting_date"]].drop_duplicates().reset_index(drop=True)
    ambiguous_exit_keys = exit_keys.duplicated(KEY, keep=False)
    unique = exit_keys.loc[~ambiguous_exit_keys].dropna().reset_index(drop=True)
    confirmed, ambiguous_main = spell_match(unique, spells, sessions)
    mapping = confirmed[["exit_row", "base_id", "first", "last"]]
    matched = unique.reset_index(names="exit_row").merge(mapping, on="exit_row", how="left", validate="one_to_one")
    primary_matches = int(matched.base_id.notna().sum())
    evidence = exits.groupby(KEY, as_index=False, observed=True).dt.agg(source_first="min", source_last="max")
    matched = matched.merge(evidence, on=KEY, validate="one_to_one")
    supplement_only = matched.base_id.isna()
    matched.loc[supplement_only, "base_id"] = (
        matched.loc[supplement_only, "isin"].astype("string") + ":"
        + matched.loc[supplement_only, "listing_date"].dt.strftime("%Y%m%d") + ":krx-exit"
    )
    matched["first"] = matched["first"].fillna(matched.source_first)
    matched["last"] = matched["last"].fillna(matched.source_last)
    matched = matched.loc[matched["first"].le(matched.delisting_date)]
    outcomes = pd.concat([pd.read_parquet(paths[y, "delisting_settlement"]) for y in years], ignore_index=True)
    outcomes = dated(outcomes, "delist_date", "link_date", "liq_start", "liq_end",
                     "last_normal_trade_date", "last_trade_date", "settlement_date")
    outcomes = outcomes.loc[outcomes.delist_date.between(start, end) & ~outcomes.is_preferred.eq(True)]
    outcomes = outcomes.rename(columns={"stock_code": "code", "delist_date": "delisting_date"})
    terminal_key = ["market", "code", "delisting_date"]
    if outcomes.duplicated(terminal_key).any():
        raise ValueError("Ambiguous dated delisting outcome")
    verified = matched.merge(outcomes, on=terminal_key, how="left", validate="many_to_one")
    master = pd.read_parquet(paths["delisting_master"], columns=["market", "stock_code", "delisting_date", "reason"],
                             filters=[("delisting_date", ">=", start), ("delisting_date", "<=", end)])
    master = dated(master.rename(columns={"stock_code": "code"}), "delisting_date")
    master["code"] = normalized_code(master.code)
    # A technical delisting for a market transfer is not proof of a terminal event.
    master = master.loc[~master.reason.str.contains(r"이전상장|시장\s*이전", na=False), terminal_key].drop_duplicates()
    master = master.merge(exit_keys[terminal_key].drop_duplicates().assign(in_supplement=True),
                          on=terminal_key, how="left").loc[lambda x: x.in_supplement.isna(), terminal_key]
    linked_master, ambiguous_master = spell_match(master, spells, sessions, master=True)
    verified = pd.concat([verified, linked_master.merge(outcomes, on=terminal_key, how="left", validate="many_to_one")],
                         ignore_index=True)


    # A market transfer only links two episodes when dated KRX evidence and the ISIN both agree.
    aliases = {}
    transfer_ids = set()
    linked = verified.loc[verified.recovery_status.eq("LINKED_TRANSFER")]
    for row in linked.itertuples(index=False):
        other = spells.loc[spells["isin"].eq(row.isin) & spells.code.eq(row.link_to_code)
                           & spells.market.ne(row.market) & spells["first"].le(row.link_date)
                           & spells["last"].ge(row.link_date)]
        # The two market episodes must not produce multiple simultaneous quote rows.
        other = other.loc[other["first"].gt(row.last)]
        if len(other) == 1 and other.base_id.iat[0] != row.base_id:
            previous = aliases.get(row.base_id, row.base_id)
            successor = other.base_id.iat[0]
            if successor in aliases and aliases[successor] != previous:
                raise ValueError("A transfer has conflicting predecessor identities")
            aliases[successor] = previous
            transfer_ids.add(row.base_id)

    quotes = exits.merge(matched[[*KEY, "delisting_date", "base_id"]],
                         on=[*KEY, "delisting_date"], how="inner", validate="many_to_one")
    quotes = quotes.loc[quotes.dt.isin(sessions) & quotes.dt.lt(quotes.delisting_date)]
    quotes = quotes.loc[quotes.close_krw.gt(0) & quotes.volume_shares.gt(0)]
    output, window_rows = [], []
    unknown_settlement = unresolved_transfer = unsupported_cash_exchange = 0
    for _, row in verified.iterrows():
        base_id = row.base_id
        sid = aliases.get(base_id, base_id)
        delist = row.delisting_date
        transfer = base_id in transfer_ids
        is_transfer = row.recovery_status == "LINKED_TRANSFER" if pd.notna(row.recovery_status) else False
        if is_transfer and not transfer:
            unresolved_transfer += 1
        if not transfer:
            output.append(new_event("delist", sid, delist))
            # CONFIRMED_TRADE in the STEP 77 legacy table means first liquidation trade,
            # never a separately verified cash payment or share delivery.
            unknown_settlement += 1
            unsupported_cash_exchange += int(row.treatment_type in (
                "MERGER", "VOLUNTARY", "SPAC_OR_FUND_LIQUIDATION") if pd.notna(row.treatment_type) else False)
        lo, hi = row.liq_start, row.liq_end
        if not transfer and pd.notna(lo) and pd.notna(hi) and start <= lo <= hi < delist:
            output.append(new_event("liquidation", sid, lo))
            if row.recovery_status == "CONFIRMED_TRADE":
                value = terminal_value(row.rename({"code": "stock_code", "delisting_date": "delist_date"}))
                if value.is_assumed:
                    raise ValueError("A liquidation quote must not use an assumed price")
        else:
            lo = hi = pd.NaT
        last = row.last_normal_trade_date if pd.notna(lo) else row.last_trade_date
        window_rows.append(dict(security_id=sid, market=row.market, code=row.code, liq_start=lo,
                                liq_end=hi, last_trade=last, delist_on=delist))

    split_output, split_audit = split_events(paths, spells, sessions, aliases)
    output.extend(split_output)
    events = pd.DataFrame(output).reindex(columns=FIELDS["events"])
    events = dated(events, "effective_on", "available_on")
    if (events.duplicated(["security_id", "effective_on", "kind"]).any()
            or not events.available_on.between(start, end).all()
            or not events.effective_on.between(start, end).all()):
        raise ValueError("Corporate action dates or keys do not reconcile")
    windows = dated(pd.DataFrame(window_rows, columns=WINDOW), "liq_start", "liq_end", "last_trade", "delist_on")
    if windows.duplicated(TRANSFER).any():
        raise ValueError("Multiple exit windows for one listing/security key")
    supp = quotes[["dt", "market", "code", "base_id", "close_krw", "volume_shares"]].drop_duplicates()
    supp = supp.rename(columns={"close_krw": "liq_close", "volume_shares": "liq_volume"})
    supp["security_id"] = supp.base_id.replace(aliases)
    supp = supp[SUPPLEMENT]
    if supp.duplicated(["dt", *TRANSFER]).any():
        raise ValueError("Conflicting KRX supplemental quotes")
    audit = {"unmatched_or_ambiguous_exit_keys": len(exit_keys) - len(matched),
             "supplement_ambiguous_main_links": ambiguous_main,
             "master_ambiguous_main_links": ambiguous_master,
             "master_only_matches": len(linked_master),
             "supplement_not_in_primary": len(matched) - primary_matches,
             **split_audit,
             "settlement_unconfirmed": unknown_settlement,
             "cash_or_exchange_terms_unconfirmed": unsupported_cash_exchange,
             "matched_market_transfers": len(transfer_ids),
             "unmatched_market_transfers": unresolved_transfer,
             "delistings_matching_primary_market_identity": primary_matches,
             "supplement_only_exit_keys": int(matched.base_id.str.endswith(":krx-exit").sum()),
             "supplemental_krx_quotes": len(supp)}
    for kind in ("liquidation", "delist", "freeze", "split", "resume", "cash", "exchange"):
        audit[f"events_{kind}"] = int(events.kind.eq(kind).sum())
    return events.sort_values(["effective_on", "security_id", "kind"]), supp, windows, aliases, audit
