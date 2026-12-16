"""Cash, integer fills and auditable share lots for the STEP 45 simulation."""

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal

import pandas as pd


ZERO = Decimal(0)
ONE = Decimal(1)
EVENT_ORDER = {key: i for i, key in enumerate(
    ("freeze", "freeze_held", "split", "resume", "liquidation", "delist", "cash", "exchange")
)}


def decimal(value):
    return Decimal(str(value)) if pd.notna(value) else ZERO


@dataclass
class Lot:
    lot_id: str
    security_id: str
    buy_date: pd.Timestamp
    last_trade: pd.Timestamp
    shares: Decimal = ZERO
    basis: Decimal = ZERO
    mark: Decimal = ZERO
    mark_date: pd.Timestamp | None = None
    buy_gross: Decimal = ZERO
    sell_gross: Decimal = ZERO
    cost: Decimal = ZERO
    realized: Decimal = ZERO
    dividends: Decimal = ZERO
    exit_date: pd.Timestamp | None = None
    venue: str = ""
    company_name: str | None = None

    @property
    def value(self):
        return self.shares * self.mark


@dataclass
class Account:
    model: str
    cash: Decimal
    fee_rate: Decimal
    positions: dict = field(default_factory=dict)
    lots: list = field(default_factory=list)
    trades: list = field(default_factory=list)
    orders: list = field(default_factory=list)
    holdings: list = field(default_factory=list)
    daily: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    frozen: dict = field(default_factory=dict)
    retired: set = field(default_factory=set)
    liquidating: set = field(default_factory=set)
    untradeable: dict = field(default_factory=dict)
    dividends_due: dict = field(default_factory=lambda: defaultdict(list))
    current_signal: pd.Timestamp | None = None
    current_rebalance: int = 0
    targets: set = field(default_factory=set)

    @property
    def nav(self):
        return self.cash + sum((lot.value for lot in self.positions.values()), ZERO)

    def status(self, key, quote, side):
        if key in self.retired:
            return "delisted_unsettled"
        if key in self.frozen:
            return "corporate_action_unresolved"
        if side == "buy" and key in self.liquidating:
            return "liquidation_sell_only"
        if quote is None or not pd.notna(quote.price) or quote.price <= 0:
            return "verified_raw_price_unavailable"
        if not quote.can_trade:
            return "verified_halt_or_no_positive_volume"
        return ""

    def log_order(self, day, key, side, quantity, filled, reason, quote=None):
        lot = self.positions.get(key)
        self.orders.append(dict(model=self.model, trade_date=day, signal_date=self.current_signal,
                                rebalance_id=self.current_rebalance, security_id=key, side=side,
                                ordered_quantity=quantity, filled_quantity=filled, unexecuted_quantity=quantity-filled,
                                reason=reason, verified_price=quote.price if quote else None,
                                shares_after=float(lot.shares) if lot else 0., cash_after_krw=float(self.cash),
                                nav_after_krw=float(self.nav)))

    def execute(self, day, key, side, quantity, quote, requested, origin):
        amount = decimal(quote.price) * quantity
        fee = amount * self.fee_rate
        if side == "buy":
            if key not in self.positions:
                lot = Lot(f"{self.model}-{len(self.lots)+1:05d}", key, day, day,
                          venue=quote.market if pd.notna(quote.market) else "",
                          company_name=quote.vendor_name if pd.notna(quote.vendor_name) else None)
                self.positions[key] = lot
                self.lots.append(lot)
            lot = self.positions[key]
            self.cash -= amount + fee
            lot.shares += quantity
            lot.basis += amount
            lot.buy_gross += amount
        else:
            lot = self.positions[key]
            if quantity > lot.shares:
                raise ArithmeticError("Cannot sell more shares than held")
            assigned = lot.basis if quantity == lot.shares else lot.basis * quantity / lot.shares
            lot.basis -= assigned
            lot.shares -= quantity
            lot.realized += amount - assigned
            lot.sell_gross += amount
            self.cash += amount - fee
        lot.cost += fee
        lot.mark, lot.mark_date, lot.last_trade = decimal(quote.price), day, day
        if not lot.shares:
            lot.exit_date = day
            del self.positions[key]
            self.untradeable.pop(key, None)
        if self.cash < ZERO or lot.shares < ZERO:
            raise ArithmeticError("Negative cash or position in simulated account")
        event = "liquidation_sale" if origin == "verified_liquidation" else (
            "target_resize" if key in self.targets and (side == "sell" or lot.buy_date < day) else side
        )
        self.trades.append(dict(model=self.model, trade_date=day, signal_date=self.current_signal,
                                rebalance_id=self.current_rebalance, security_id=key, lot_id=lot.lot_id,
                                side=side, trade_type=event, raw_trade_price=float(quote.price),
                                price_source=getattr(quote, "price_source", None),
                                ordered_quantity=int(requested), filled_quantity=int(quantity),
                                trade_notional_krw=float(amount), transaction_cost_krw=float(fee),
                                shares_after=float(lot.shares), cash_after_krw=float(self.cash),
                                nav_after_krw=float(self.nav), exchange_volume=float(quote.trade_volume),
                                partially_filled=quantity < requested, unexecuted_reason=""))

    def mark(self, day, quotes):
        for key, lot in self.positions.items():
            quote = quotes.get(key)
            if key in self.retired or key in self.frozen:
                continue
            if quote is not None and quote.can_trade:
                lot.mark, lot.mark_date = decimal(quote.price), day
                if self.untradeable.pop(key, None):
                    self.audit.append(dict(model=self.model, dt=day, security_id=key, event="verified_trading_resumed",
                                           lot_id=lot.lot_id, last_verified_mark=day, mark_krw=float(lot.mark)))
            else:
                halted = quote is not None and pd.notna(quote.halt_confirmed) and bool(quote.halt_confirmed)
                status = "quote_missing" if quote is None else "verified_halt" if halted else "no_executable_quote"
                if status != self.untradeable.get(key):
                    self.untradeable[key] = status
                    self.audit.append(dict(model=self.model, dt=day, security_id=key, event=status,
                                           lot_id=lot.lot_id, last_verified_mark=lot.mark_date,
                                           mark_krw=float(lot.mark), held_before=float(lot.shares)))

    def event(self, day, event):
        key, kind = event.security_id, event.kind
        lot = self.positions.get(key)
        affected = lot.shares if lot is not None else ZERO
        recorded = affected or kind in ("freeze", "split", "resume", "liquidation", "delist")
        if kind in ("freeze", "freeze_held"):
            if kind == "freeze" or lot is not None:
                self.frozen[key] = kind
        elif kind == "resume":
            if self.frozen.get(key) != "freeze_held":
                self.frozen.pop(key, None)
        elif kind == "split":
            ratio = decimal(event.ratio)
            if ratio <= 0:
                raise ValueError("Invalid verified split ratio")
            if lot is not None:
                lot.shares = lot.shares * ratio
                lot.mark /= ratio
        elif kind == "liquidation":
            self.liquidating.add(key)
        elif kind == "delist":
            self.retired.add(key)
            self.liquidating.discard(key)
        elif kind == "cash" and lot is not None:
            value = lot.shares * decimal(event.cash_per_share)
            self.cash += value
            lot.realized += value - lot.basis
            lot.basis, lot.shares, lot.exit_date = ZERO, ZERO, day
            del self.positions[key]
        elif kind == "exchange" and lot is not None:
            raise ValueError("A verified stock entitlement needs a linked noncash ledger event")
        if recorded:
            self.audit.append(dict(model=self.model, dt=day, security_id=key, event=kind,
                                   source_effective_on=event.effective_on, source_available_on=event.available_on,
                                   lot_id=lot.lot_id if lot else None, held_before=float(affected),
                                   shares_after=float(lot.shares) if lot else 0., ratio=getattr(event, "ratio", None),
                                   mark_krw=float(lot.mark) if lot else None,
                                   unresolved_krw=float(lot.value) if lot and (key in self.retired or key in self.frozen) else 0.))

    def liquidate(self, day, quotes):
        # A liquidation window is executed only on an observed positive-volume
        # quote after its effective date. Otherwise the shares remain on the books.
        for key in sorted(self.liquidating & self.positions.keys()):
            lot, quote = self.positions[key], quotes.get(key)
            qty = int(lot.shares)
            if qty and quote is not None and quote.liquidation_quote and not self.status(key, quote, "sell"):
                filled = min(qty, int(quote.trade_volume))
                if filled:
                    self.execute(day, key, "sell", filled, quote, qty, "verified_liquidation")
                    if qty > filled:
                        self.log_order(day, key, "sell", qty, filled, "observed_volume_ceiling", quote)

    def rebalance(self, day, signal, sequence, target, quotes, formation_prices):
        self.current_signal, self.current_rebalance, self.targets = signal, sequence, set(target)
        before = self.nav
        locked = sum((lot.value for key, lot in self.positions.items()
                      if self.status(key, quotes.get(key), "sell") and key not in self.targets), ZERO)
        budget = (before - locked) / len(target) if target else ZERO
        desired = {}
        for key in target:
            quote = quotes.get(key)
            # A stale signal price can quantify the requested order for the
            # exception ledger. Only the execution-session quote can fill it.
            reference = decimal(quote.price) if quote and pd.notna(quote.price) else formation_prices[key]
            desired[key] = int(budget / reference) if reference > 0 else 0
            if not desired[key]:
                self.log_order(day, key, "buy", 0, 0, "zero_target_integer_shares", quote)
        for key in sorted(self.positions.keys() | desired.keys()):
            lot = self.positions.get(key)
            current = int(lot.shares) if lot else 0
            requested = current - desired.get(key, 0)
            if requested <= 0:
                continue
            quote = quotes.get(key)
            reason = "liquidation_window_only" if key in self.liquidating else self.status(key, quote, "sell")
            if reason:
                self.log_order(day, key, "sell", requested, 0, reason, quote)
                continue
            filled = min(requested, int(quote.trade_volume))
            if filled:
                self.execute(day, key, "sell", filled, quote, requested, "regular_rebalance")
            if filled < requested:
                self.log_order(day, key, "sell", requested, filled, "observed_volume_ceiling", quote)
        eligible = []
        for key in target:
            lot = self.positions.get(key)
            qty = desired[key] - (int(lot.shares) if lot else 0)
            if qty <= 0:
                continue
            quote = quotes.get(key)
            reason = self.status(key, quote, "buy")
            if reason:
                self.log_order(day, key, "buy", qty, 0, reason, quote)
                continue
            size = min(qty, int(quote.trade_volume))
            unit = decimal(quote.price) * (ONE + self.fee_rate)
            eligible.append((key, qty, size, unit, quote))
        required = sum((size * unit for _, _, size, unit, _ in eligible), ZERO)
        cash = self.cash
        for key, qty, size, unit, quote in eligible:
            scaled = size if required <= cash else int(size * cash / required)
            filled = min(scaled, int(self.cash / unit))
            if filled:
                self.execute(day, key, "buy", filled, quote, qty, "regular_rebalance")
            if filled < qty:
                reason = "cash_proportional_scaling" if filled < size else "observed_volume_ceiling"
                self.log_order(day, key, "buy", qty, filled, reason, quote)
        return before

    def pay(self, day):
        for lot, value, record in self.dividends_due.pop(day, []):
            self.cash += value
            lot.dividends += value
            self.audit.append(dict(model=self.model, dt=day, security_id=lot.security_id, event="cash_dividend",
                                   lot_id=lot.lot_id, amount_krw=float(value), record_date=record.record_date,
                                   source_payment_date=record.cash_payment_date,
                                   eligibility_method=record.eligibility_method))

    def register_dividends(self, day, records, sessions):
        for entry in records:
            lot = self.positions.get(entry.security_id)
            if lot is None or lot.shares <= 0:
                continue
            payment = sessions.searchsorted(entry.cash_payment_date)
            value = lot.shares * decimal(entry.cash_per_share)
            if payment < len(sessions):
                self.dividends_due[sessions[payment]].append((lot, value, entry))
            else:
                self.audit.append(dict(model=self.model, dt=day, security_id=lot.security_id,
                                       event="dividend_due_after_cutoff", lot_id=lot.lot_id,
                                       amount_krw=float(value), record_date=entry.record_date,
                                       source_payment_date=entry.cash_payment_date,
                                       eligibility_method=entry.eligibility_method))

    def snapshot(self, day, before, first_trade, *, event="daily", session_number=None):
        equity = sum((lot.value for lot in self.positions.values()), ZERO)
        unresolved = sum((lot.value for key, lot in self.positions.items()
                          if key in self.retired or key in self.frozen), ZERO)
        stale = sum((lot.value for lot in self.positions.values() if lot.mark_date != day), ZERO)
        nav = self.cash + equity
        recent = self.trades[first_trade:]
        marker = dict(model=self.model, dt=day, signal_date=self.current_signal,
                      rebalance_id=self.current_rebalance, event=event)
        if event == "daily":
            self.daily.append(dict(**marker, cash_krw=float(self.cash), market_value_krw=float(equity),
                                   nav_krw=float(nav), unresolved_mark_krw=float(unresolved),
                                   stale_mark_krw=float(stale), zero_recovery_nav_krw=float(nav - unresolved),
                                   pre_trade_nav_krw=float(before), holdings=len(self.positions),
                                   cash_weight=float(self.cash / nav) if nav else None,
                                   turnover=sum(r["trade_notional_krw"] for r in recent) / (2 * float(before)) if before else 0.,
                                   cost_krw=sum(r["transaction_cost_krw"] for r in recent)))
            return
        target_weight = 1 / len(self.targets) if self.targets else 0.
        bought = len({r["security_id"] for r in recent if r["side"] == "buy"})
        for key, lot in sorted(self.positions.items()):
            self.holdings.append(dict(**marker, security_id=key, lot_id=lot.lot_id,
                                      share_quantity=int(lot.shares), fractional_entitlement=float(lot.shares % ONE),
                                      evaluation_price=float(lot.mark), market_value_krw=float(lot.value),
                                      last_verified_mark=lot.mark_date, age_days=(day-lot.mark_date).days,
                                      weight=float(lot.value / nav) if nav else None,
                                      target_weight=target_weight if key in self.targets else 0.,
                                      cash_krw=float(self.cash), cash_weight=float(self.cash/nav) if nav else None,
                                      nav_krw=float(nav), selected_count=len(self.targets), buy_filled_count=bought,
                                      actual_holdings=len(self.positions), session_number=session_number,
                                      valuation_state="unresolved_delisting" if key in self.retired else
                                      "unresolved_action" if key in self.frozen else
                                      "stale" if lot.mark_date != day else "observed"))

    def contribution(self, final_day):
        rows = []
        for lot in self.lots:
            unrealized = lot.value - lot.basis
            gross = lot.realized + unrealized + lot.dividends
            rows.append(dict(model=self.model, security_id=lot.security_id, lot_id=lot.lot_id,
                             entry_date=lot.buy_date, exit_date=lot.exit_date, evaluation_date=final_day,
                             total_buy_krw=float(lot.buy_gross), total_sales_krw=float(lot.sell_gross),
                             realized_pnl_krw=float(lot.realized), unrealized_pnl_krw=float(unrealized),
                             cash_dividends_krw=float(lot.dividends), cost_krw=float(lot.cost),
                             ending_value_krw=float(lot.value), net_pnl_krw=float(gross - lot.cost),
                             lot_net_return=float((gross - lot.cost) / lot.buy_gross) if lot.buy_gross else None))
        return rows


def simulate(inputs, config):
    rule = config["execution"]
    if rule["initial_krw"] != 100_000_000 or rule["price"] != "next_exchange_session_raw_close":
        raise ValueError("The trading ledger requires the sealed capital and execution price")
    accounts = {key: Account(key, Decimal(rule["initial_krw"]), Decimal(rule["commission_each_side"]))
                for key in config["models"]}
    schedule = {execution: (i, signal) for i, (signal, execution) in enumerate(inputs.executions.items(), 1)}
    if not schedule:
        raise ValueError("No OOS portfolio has a real execution date")
    sessions = inputs.sessions[inputs.sessions >= min(schedule)]
    decisions = {(day, model): rows.sort_values(["market", "selection_rank"])
                 for (day, model), rows in inputs.selected.groupby(["dt", "model"])}
    active = set(inputs.selected.security_id)
    quotes = inputs.quotes.loc[inputs.quotes.security_id.isin(active)].sort_values("dt")
    by_day = iter(quotes.groupby("dt", sort=True))
    quote_day, quote_frame = next(by_day, (None, None))
    events = inputs.events.loc[inputs.events.security_id.isin(active)].copy()
    events["usable_on"] = events[["effective_on", "available_on"]].max(axis=1).clip(lower=sessions.min())
    events["event_priority"] = events.kind.map(EVENT_ORDER)
    events = events.sort_values(["usable_on", "effective_on", "event_priority", "security_id"])
    event_iter = iter(events.itertuples(index=False))
    pending = next(event_iter, None)
    dividends = {day: list(rows.itertuples(index=False))
                 for day, rows in inputs.dividends.loc[inputs.dividends.security_id.isin(active)].groupby("entitlement_on")}
    for position, day in enumerate(sessions, 1):
        while quote_day is not None and quote_day < day:
            quote_day, quote_frame = next(by_day, (None, None))
        today = ({row.security_id: row for row in quote_frame.itertuples(index=False)}
                 if quote_day == day else {})
        current = []
        while pending is not None and pending.usable_on <= day:
            current.append(pending)
            pending = next(event_iter, None)
        for model, account in accounts.items():
            start = len(account.trades)
            account.pay(day)
            for event in current:
                account.event(day, event)
            account.mark(day, today)
            before = account.nav
            account.liquidate(day, today)
            if day in schedule:
                sequence, signal = schedule[day]
                selected = decisions.get((signal, model))
                target = selected.security_id.tolist() if selected is not None else []
                if len(target) != len(set(target)):
                    raise ValueError("One security has two market targets on the same date")
                formation = ({row.security_id: decimal(row.close) for row in selected.itertuples(index=False)}
                             if selected is not None else {})
                account.rebalance(day, signal, sequence, target, today, formation)
                account.snapshot(day, before, start, event="rebalance", session_number=position)
            account.register_dividends(day, dividends.get(day, ()), sessions)
            account.snapshot(day, before, start)
            if day == sessions[-1]:
                account.snapshot(day, before, start, event="final_mark", session_number=position)
    blocks = {name: pd.DataFrame([row for account in accounts.values() for row in getattr(account, name)])
              for name in ("daily", "trades", "orders", "holdings", "audit")}
    blocks["lots"] = pd.DataFrame([row for account in accounts.values() for row in account.contribution(sessions[-1])])
    for name, account in accounts.items():
        realized = blocks["lots"].loc[blocks["lots"].model.eq(name), "net_pnl_krw"].sum()
        if abs(float(account.nav - Decimal(rule["initial_krw"])) - realized) > .01:
            raise ArithmeticError(f"Portfolio and company P&L disagree for model {name}")
    return blocks
