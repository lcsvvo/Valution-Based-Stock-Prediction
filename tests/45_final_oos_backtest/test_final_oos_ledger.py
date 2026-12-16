from decimal import Decimal
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.analysis.final_oos_backtest import CONFIG, COST_AMENDMENT, sha_config
from src.analysis.final_oos_backtest_ledger import Account
from src.analysis.final_oos_backtest_report import benchmark, company_identity
from src.paper_investment import bridge_events


DAY = pd.Timestamp("2024-02-01")
CAPITAL = Decimal(100_000_000)
FEE = Decimal(".0025")


def quote(price, *, tradable=True, liquidation=False, volume=1_000_000):
    return SimpleNamespace(price=price, can_trade=tradable, liquidation_quote=liquidation, trade_volume=volume,
                           halt_confirmed=not tradable, market="KOSPI", vendor_name="fixture")


def event(key, kind, **details):
    return SimpleNamespace(security_id=key, kind=kind, effective_on=DAY, available_on=DAY, **details)


def test_pre_oos_hash_and_fixed_model_weights():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert sha_config(CONFIG) == COST_AMENDMENT["config_sha256"]
    assert list(config["models"]) == list("ABCDE")
    assert config["models"]["D"]["weights"] == ["3/10", "1/5", "1/2"]
    assert config["execution"]["initial_krw"] == 100_000_000
    assert config["execution"]["commission_each_side"] == "0.0015"


def test_integer_equal_weight_fills_are_cash_bounded_and_pay_cost():
    account = Account("B", CAPITAL, FEE)
    quotes = {"01": quote(25_000), "02": quote(31_000)}
    account.rebalance(DAY, DAY-pd.Timedelta(days=1), 1, ["01", "02"], quotes,
                      {"01": Decimal(25_000), "02": Decimal(31_000)})
    assert len(account.trades) == 2 and all(isinstance(row["filled_quantity"], int) for row in account.trades)
    assert account.cash >= 0
    for row in account.trades:
        assert row["transaction_cost_krw"] == pytest.approx(row["trade_notional_krw"] * .0025)
        assert row["trade_date"] > row["signal_date"]
    assert account.nav == CAPITAL - sum(Decimal(str(row["transaction_cost_krw"])) for row in account.trades)


def test_halt_and_unknown_price_cannot_fill_or_be_deemed_liquidated():
    account = Account("B", CAPITAL, FEE)
    account.rebalance(DAY, DAY-pd.Timedelta(days=1), 1, ["01", "02"],
                      {"01": quote(25_000, tradable=False)}, {"01": Decimal(25_000), "02": Decimal(5_000)})
    assert not account.trades and account.cash == CAPITAL
    assert {row["reason"] for row in account.orders} == {
        "verified_halt_or_no_positive_volume", "verified_raw_price_unavailable"
    }
    account.execute(DAY, "01", "buy", 10, quote(25_000), 10, "regular_rebalance")
    account.event(DAY, event("01", "delist"))
    account.mark(DAY+pd.Timedelta(days=1), {"01": quote(1)})
    assert account.positions["01"].value == 250_000
    assert account.status("01", quote(25_000), "sell") == "delisted_unsettled"


def test_verified_liquidation_waits_for_actual_window_quote_and_volume():
    account = Account("D", CAPITAL, FEE)
    account.execute(DAY, "01", "buy", 20, quote(5000), 20, "regular_rebalance")
    account.event(DAY, event("01", "liquidation"))
    account.liquidate(DAY, {"01": quote(180)})
    assert account.positions["01"].shares == 20
    account.liquidate(DAY, {"01": quote(160, liquidation=True, volume=12)})
    assert account.positions["01"].shares == 8
    assert account.trades[-1]["raw_trade_price"] == 160
    assert account.trades[-1]["trade_type"] == "liquidation_sale"
    assert account.orders[-1]["unexecuted_quantity"] == 8


def test_verified_split_preserves_total_value_and_cost_basis():
    account = Account("C", CAPITAL, FEE)
    account.execute(DAY, "01", "buy", 12, quote(1000), 12, "regular_rebalance")
    basis, before = account.positions["01"].basis, account.nav
    account.event(DAY, event("01", "freeze"))
    account.event(DAY, event("01", "split", ratio=2))
    assert account.positions["01"].shares == 24
    assert account.positions["01"].mark == 500
    assert account.positions["01"].basis == basis
    assert account.nav == before
    account.event(DAY, event("01", "resume"))
    assert not account.status("01", quote(500), "sell")


def test_dated_dividend_credits_the_original_holding_even_after_sale():
    account = Account("D", CAPITAL, FEE)
    account.execute(DAY, "01", "buy", 10, quote(1000), 10, "regular_rebalance")
    days = pd.date_range(DAY, periods=5)
    dividend = SimpleNamespace(security_id="01", cash_payment_date=days[-1], record_date=days[2],
                               cash_per_share=25, eligibility_method="fixture")
    account.register_dividends(DAY, [dividend], days)
    account.execute(days[1], "01", "sell", 10, quote(1100), 10, "regular_rebalance")
    cash = account.cash
    account.pay(days[2])
    assert account.cash == cash
    account.pay(days[-1])
    assert account.cash == cash + 250 and account.lots[0].dividends == 250
    assert account.contribution(days[-1])[0]["net_pnl_krw"] == pytest.approx(float(account.cash - CAPITAL))


def test_benchmark_month_reset_uses_previous_close_and_one_capital():
    dates = pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-04", "2024-03-05"])
    data = pd.DataFrame({"dt": list(dates)*2, "market": ["KOSPI"]*4+["KOSDAQ"]*4,
                         "close": [100,110,110,121,100,100,110,110]})
    nav = benchmark(data, dates, 100).query("model=='MIX'")
    assert nav.nav_krw.tolist() == pytest.approx([100., 105., 110.25, 115.5])


def test_delisting_spell_matches_a_unique_isin_and_actual_date():
    spells = pd.DataFrame({"market":["KOSPI"]*2, "code":["000001"]*2, "isin":["X","Y"],
                           "listing_date":pd.to_datetime(["2014-01-02", "2023-01-03"]),
                           "first":pd.to_datetime(["2024-01-02", "2024-01-02"]),
                           "last":pd.to_datetime(["2024-01-29", "2024-01-29"]), "base_id":["prior","current"]})
    exits = pd.DataFrame({"market":["KOSPI"], "code":["000001"], "isin":["Y"],
                          "listing_date":pd.to_datetime(["2023-01-03"]), "delisting_date":pd.to_datetime(["2024-01-30"])})
    matched, ambiguous = bridge_events.spell_match(exits, spells, pd.Series(pd.date_range("2024-01-20", "2024-01-31")))
    assert not ambiguous and matched.base_id.tolist() == ["current"]


def test_company_identity_keeps_leading_zero_and_never_uses_future_name():
    signals = pd.DataFrame({"dt": pd.to_datetime(["2024-01-31", "2024-02-29"]), "company_name": ["old", "future"],
                            "code": "000012", "isin": "fixture", "corp_code": "00123456", "market": "KOSPI",
                            "industry": "industry", "listing_date": pd.Timestamp("2010-01-01"), "spell": "1",
                            "security_id": pd.Series(["listing","listing"], dtype="string"), "name_source": "dated"})
    quotes = signals[["dt","security_id","code","isin","market","listing_date","spell"]].assign(vendor_name="dated quote")
    retrieved = company_identity(pd.DataFrame({"security_id": ["listing"], "trade_date": [DAY]}),
                                 SimpleNamespace(signals=signals, quotes=quotes), "trade_date").iloc[0]
    assert retrieved.code == "000012" and retrieved.company_name == "old" and retrieved.corp_code == "00123456"
