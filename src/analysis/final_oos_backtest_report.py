"""Tabular research outputs and the audit workbook for STEP 45."""

import numpy as np
import pandas as pd
import xlsxwriter

from . import vqcm_ablation_evaluation as comparisons
from . import vqcm_baseline_metrics as metrics
from . import vqm_weight_optimization as reference
from .final_oos_backtest_data import KEY, MODELS, REASONS
from .relative_rim_validation.report import _nw_t


NAMES = {"A": "저PBR", "B": "저변동성", "C": "VQM 변수 균등", "D": "VQM 30/20/50",
         "E": "저변동성 → VM", "KOSPI": "KOSPI 가격지수", "KOSDAQ": "KOSDAQ 가격지수",
         "MIX": "KOSPI·KOSDAQ 월별 50/50"}
IDENTITY = ["company_name", "code", "isin", "corp_code", "market", "industry", "listing_date", "spell"]
FACTS = ["dt", "month", "security_id", *IDENTITY, "name_source", "close", "market_cap_krw", "krx_pbr", "bps",
         "m1", "revenue_yoy", "operating_margin", "turnover", "momentum_60d", "volatility",
         "low_pbr_rank", "m1_rank", "revenue_yoy_rank", "operating_margin_rank", "turnover_rank",
         "momentum_60d_rank", "volatility_rank", "V_score", "Q_score", "M_score", "low_volatility_cohort",
         "market_volatility_percentile"]
VALUE = ["value_score_contribution", "quality_score_contribution", "market_score_contribution"]
SELECTION = ["model", "score", "selection_rank", "candidate_count", "candidate_percentile", "stage_one_pass",
             "final_selected", "selection_reason"]
FINANCIALS = ["krx_pbr", "m1", "revenue_yoy", "operating_margin", "turnover", "volatility"]
EXCEL_LABELS = {
    "model": "모형", "model_name": "모형명", "dt": "기준일", "start": "투자 시작일", "end": "최종 평가일",
    "company_name": "기업명", "code": "종목코드", "corp_code": "법인코드", "isin": "ISIN", "market": "시장",
    "industry": "업종", "listing_date": "상장일", "spell": "상장구간", "security_id": "증권 식별자",
    "lot_id": "보유기간 ID", "signal_date": "신호일", "execution_date": "리밸런싱일", "trade_date": "거래일",
    "rebalance_id": "리밸런싱 ID", "selection_rank": "선정 순위", "score": "최종 점수",
    "selection_reason": "선정 근거", "krx_pbr": "KRX PBR", "bps": "BPS (원)", "m1": "M1 상대가치",
    "trade_type": "거래 구분", "fill_status": "체결 상태", "side": "매수·매도", "raw_trade_price": "원종가 (원)",
    "ordered_quantity": "주문 수량", "filled_quantity": "체결 수량", "share_quantity": "정수 보유수량",
    "trade_notional_krw": "거래금액 (원)", "transaction_cost_krw": "거래비용 (원)", "net_return": "순수익률",
    "market_value_krw": "보유 평가액 (원)", "nav_krw": "순자산 (원)", "net_pnl_krw": "순손익 (원)",
    "final_nav_krw": "최종 자산 (원)", "initial_krw": "초기 자산 (원)", "unresolved_mark_krw": "미해결 평가액 (원)",
}


def predictability(inputs, labels):
    meta = inputs.signals[["month", "market", "low_volatility_cohort"]].join(
        labels.market_adjusted_return.rename("actual_return")
    )
    minimum = inputs.settings["evaluation"]["min_securities"]
    parts = []
    for market in ("pooled", "KOSPI", "KOSDAQ"):
        chosen = meta if market == "pooled" else meta.loc[meta.market.eq(market)]
        parts.append(reference.monthly_metrics(chosen, inputs.scores.loc[chosen.index, list("ABCD")], minimum)
                     .assign(market=market, scope="all_S9"))
        cohort = chosen.loc[chosen.low_volatility_cohort]
        parts.append(reference.monthly_metrics(cohort, inputs.scores.loc[cohort.index, ["B", "E"]], minimum)
                     .assign(market=market, scope="low_volatility_S9"))
    monthly = pd.concat(parts, ignore_index=True)
    reports, pairs = [], []
    for keys, rows in monthly.groupby(["market", "scope", "model_id"], sort=False):
        ic = rows.rank_ic.dropna()
        lo, hi = metrics.ic_interval(ic, inputs.settings)
        reports.append(dict(zip(["market", "scope", "model"], keys, strict=True), **reference.series_summary(ic),
                            formed_signals=rows.formed_rows.sum(), label_rows=rows.labeled_rows.sum(),
                            evaluated_rows=rows.evaluated_rows.sum(), top_20=rows.q5_return.mean(),
                            bottom_20=rows.q1_return.mean(), top_minus_bottom=rows.spread.mean(),
                            bootstrap_ci_low=lo, bootstrap_ci_high=hi, t_nw2=_nw_t(ic, lags=2)))
    for (market, scope), rows in monthly.groupby(["market", "scope"], sort=False):
        by = dict(tuple(rows.groupby("model_id")))
        match = [("D", m) for m in "ABC"] if scope == "all_S9" else [("E", "B")]
        for left, right in match:
            pairs.append(dict(metric="rank_ic", market=market, scope=scope, left=left, right=right,
                              **comparisons.pair_months(by[left], by[right], inputs.settings)))
    return pd.DataFrame(reports), monthly, pairs


def selected_returns(selection, actual, settings):
    rows = selection.merge(actual[[*KEY, "market_adjusted_return"]], on=KEY,
                           how="left", validate="many_to_one")
    rows["actual_h60_market_adjusted_return"] = rows.pop("market_adjusted_return")
    group = rows.groupby(["model", "month"], sort=True)
    monthly = group.agg(formed=("security_id", "size"), observed=("actual_h60_market_adjusted_return", "count"),
                        mean_selected_h60=("actual_h60_market_adjusted_return", "mean")).reset_index()
    if monthly.pivot(index="month", columns="model", values="formed").nunique(axis=1).ne(1).any():
        raise ValueError("Realized outcome merge changed selection support")
    pairs = []
    wide = monthly.pivot(index="month", columns="model", values="mean_selected_h60")
    for left, right in [("D", "A"), ("D", "B"), ("D", "C"), ("E", "B"), ("E", "D")]:
        shared = wide[[left, right]].dropna()
        delta = shared[left] - shared[right]
        lo, hi = metrics.ic_interval(delta, settings)
        pairs.append(dict(metric="selected_h60_return", scope="same_market_month_quota", market="pooled",
                          left=left, right=right, left_mean_return=shared[left].mean(),
                          right_mean_return=shared[right].mean(), delta=delta.mean(), months=len(delta),
                          bootstrap_ci_low=lo, bootstrap_ci_high=hi, t_nw2=_nw_t(delta, lags=2)))
    return rows, monthly, pairs


def company_identity(frame, inputs, date_col):
    """Combine the latest available formation identity with a dated quote name."""
    if frame.empty:
        return frame.reindex(columns=[*frame.columns, *[c for c in IDENTITY if c not in frame]])
    dated = frame.copy()
    dated[date_col] = pd.to_datetime(dated[date_col]).astype("datetime64[ns]")
    dated["security_id"] = dated.security_id.astype("string")
    timeline = (inputs.signals[["dt", "security_id", *IDENTITY, "name_source"]]
                .drop_duplicates(["dt", "security_id"]).rename(columns={"dt": "identity_signal_date"}))
    timeline["identity_signal_date"] = timeline.identity_signal_date.astype("datetime64[ns]")
    timeline["security_id"] = timeline.security_id.astype("string")
    static = pd.merge_asof(dated.sort_values([date_col, "security_id"]),
                           timeline.sort_values(["identity_signal_date", "security_id"]),
                           left_on=date_col, right_on="identity_signal_date", by="security_id", direction="backward")
    relevant = inputs.quotes.dt.isin(dated[date_col].unique()) & inputs.quotes.security_id.isin(dated.security_id.unique())
    quotes = inputs.quotes.loc[relevant, ["dt", "security_id", "vendor_name", "code", "isin",
                                         "market", "listing_date", "spell"]]
    quotes = quotes.rename(columns={"dt": date_col, **{field: f"dated_{field}" for field in
                                                       ("code", "isin", "market", "listing_date", "spell")}})
    quotes[date_col] = quotes[date_col].astype("datetime64[ns]")
    quotes["security_id"] = quotes.security_id.astype("string")
    static = static.merge(quotes, on=[date_col, "security_id"], how="left", validate="many_to_one")
    for field in ("code", "isin", "market", "listing_date", "spell"):
        static[field] = static.pop(f"dated_{field}").combine_first(static[field])
    rename = static.vendor_name.notna() & static.vendor_name.ne(static.company_name)
    static.loc[rename, "name_source"] = "dated_execution_quote"
    static["company_name"] = static.pop("vendor_name").combine_first(static.company_name)
    return static


def period_returns(daily, initial):
    out = []
    for frequency in ("M", "Y"):
        reports = []
        for model, rows in daily.groupby("model"):
            rows = rows.sort_values("dt")
            closes = rows.groupby(rows.dt.dt.to_period(frequency)).tail(1).copy()
            prior = closes.nav_krw.shift(fill_value=initial)
            gross = closes.no_cost_nav_krw.shift(fill_value=initial)
            closes["period"] = closes.dt.dt.to_period(frequency).astype(str)
            closes["net_return"] = closes.nav_krw / prior - 1
            closes["pre_cost_same_fills_return"] = closes.no_cost_nav_krw / gross - 1
            closes["label"] = closes.period + np.where(closes.period.eq("2026"), " YTD", "")
            reports.append(closes[["model", "period", "label", "dt", "nav_krw", "net_return", "pre_cost_same_fills_return"]])
        out.append(pd.concat(reports, ignore_index=True))
    return out


def benchmark(index, dates, initial):
    price = index.pivot(index="dt", columns="market", values="close").loc[dates, ["KOSPI", "KOSDAQ"]].rename_axis("dt")
    relative = price / price.iloc[0]
    monthly = relative.index.to_period("M")
    starts = relative.shift().fillna(1.).groupby(monthly).transform("first")
    changes = (relative / starts).mean(axis=1)
    begin = changes.groupby(monthly).last().cumprod().shift(fill_value=1.)
    absolute = changes * begin.reindex(monthly).to_numpy()
    nav = relative.assign(MIX=absolute).mul(initial).reset_index().melt(id_vars=["dt"], var_name="model",
                                                                         value_name="nav_krw")
    return nav


def daily_stats(rows, initial, annual):
    rows = rows.sort_values("dt")
    nav = rows.nav_krw.to_numpy()
    prior = np.r_[initial, nav[:-1]]
    ret = nav / prior - 1
    duration = (rows.dt.iloc[-1] - rows.dt.iloc[0]).days
    end = nav[-1]
    volatility = np.std(ret, ddof=1) if len(ret) > 1 else np.nan
    drawdown = nav / np.maximum.accumulate(np.r_[initial, nav])[1:] - 1
    return dict(start=rows.dt.iloc[0], end=rows.dt.iloc[-1], evaluated_sessions=len(rows), initial_krw=initial,
                final_nav_krw=end, pnl_krw=end - initial, net_return=end / initial - 1,
                annual_return=(end / initial) ** (365.25 / duration) - 1 if duration else np.nan,
                annual_volatility=volatility * np.sqrt(annual), mdd=float(drawdown.min()),
                sharpe_zero_rf=np.mean(ret) * np.sqrt(annual) / volatility if volatility > 0 else np.nan)


def monthly_portfolio_pairs(monthly, settings):
    wide = monthly.pivot(index="period", columns="model", values="net_return")
    rows = []
    for left, right in [("D", "A"), ("D", "B"), ("D", "C"), ("E", "B")]:
        both = wide[[left, right]].dropna()
        delta = both[left] - both[right]
        lo, hi = metrics.ic_interval(delta, settings)
        rows.append(dict(metric="monthly_nav_return", scope="real_price_cost_adjusted", market="portfolio",
                         left=left, right=right, left_mean_return=both[left].mean(), right_mean_return=both[right].mean(),
                         delta=delta.mean(), months=len(delta), bootstrap_ci_low=lo, bootstrap_ci_high=hi,
                         t_nw2=_nw_t(delta, lags=2)))
    return rows


def portfolio_performance(inputs, ledger, config, ic, selected_monthly):
    scope = config["reporting"]
    initial, annual = config["execution"]["initial_krw"], scope["annual_sessions"]
    daily = ledger["daily"].sort_values(["model", "dt"]).copy()
    daily["cumulative_cost_krw"] = daily.groupby("model").cost_krw.cumsum()
    daily["no_cost_nav_krw"] = daily.nav_krw + daily.cumulative_cost_krw
    daily["drawdown"] = daily.nav_krw / daily.groupby("model").nav_krw.transform(
        lambda p: np.maximum.accumulate(np.r_[initial, p])[1:]
    ) - 1
    baseline = benchmark(inputs.index, pd.DatetimeIndex(daily.dt.unique()).sort_values(), initial)
    baseline["no_cost_nav_krw"] = baseline.nav_krw
    benchmarks = pd.DataFrame([dict(model=m, benchmark=NAMES[m], **daily_stats(rows, initial, annual))
                               for m, rows in baseline.groupby("model")])
    kospi = benchmarks.loc[benchmarks.model.eq("KOSPI"), "net_return"].item()
    ic_summary = ic.query("market == 'pooled' and (scope == 'all_S9' or model == 'E')").set_index("model")
    outcome = selected_monthly.groupby("model").agg(h60_selected=("formed", "sum"), h60_labels=("observed", "sum"),
                                                  h60_selected_mean=("mean_selected_h60", "mean"))
    reports = []
    for model, days in daily.groupby("model"):
        data = daily_stats(days, initial, annual)
        last = days.iloc[-1]
        rebal = days.loc[days.signal_date.ne(days.signal_date.shift())]
        selected = outcome.loc[model]
        reports.append(dict(model=model, model_name=NAMES[model], **data, benchmark="KOSPI_price_index",
                            excess_vs_kospi=data["net_return"] - kospi,
                            pre_cost_same_fills_return=last.no_cost_nav_krw / initial - 1,
                            cost_krw=days.cost_krw.sum(), mean_rebalance_turnover=rebal.turnover.mean(),
                            mean_holdings=days.holdings.mean(), mean_cash_weight=days.cash_weight.mean(),
                            unresolved_mark_krw=last.unresolved_mark_krw, stale_mark_krw=last.stale_mark_krw,
                            zero_recovery_nav_krw=last.zero_recovery_nav_krw,
                            rank_ic=ic_summary.loc[model,"mean_rank_ic"], rank_ic_scope=ic_summary.loc[model,"scope"],
                            rank_ic_months=ic_summary.loc[model,"valid_ic_months"],
                            selected_mean_h60_return=selected.h60_selected_mean,
                            selected_h60_labels=int(selected.h60_labels), selected_signals=int(selected.h60_selected),
                            selected_h60_observation_rate=selected.h60_labels / selected.h60_selected))
    baseline["drawdown"] = baseline.nav_krw / baseline.groupby("model").nav_krw.cummax() - 1
    synthesis = pd.concat([daily, baseline], ignore_index=True)
    monthly, annual_returns = period_returns(synthesis, initial)
    return pd.DataFrame(reports), benchmarks, synthesis, monthly, annual_returns


def company_summaries(inputs, ledger, selection):
    tx = company_identity(ledger["trades"], inputs, "trade_date")
    holdings = company_identity(ledger["holdings"], inputs, "dt")
    exceptions = company_identity(ledger["orders"], inputs, "trade_date")
    lots = company_identity(ledger["lots"], inputs, "entry_date")
    values = ["total_buy_krw", "total_sales_krw", "realized_pnl_krw", "unrealized_pnl_krw",
              "cash_dividends_krw", "cost_krw", "ending_value_krw", "net_pnl_krw"]
    companies = (lots.groupby(["model", "security_id"], as_index=False).agg(
        **{name: (name, "sum") for name in values}, first_buy=("entry_date", "min"),
        last_exit=("exit_date", "max"), holding_lots=("lot_id", "size")))
    companies = company_identity(companies.assign(as_of=inputs.sessions.max()), inputs, "as_of")
    bank = tx.loc[tx.side.eq("buy")].groupby(["model", "security_id"], as_index=False).agg(
        buy_fills=("trade_date", "size"), buy_execution_months=("rebalance_id", "nunique"))
    counts = (selection.groupby(["model", "security_id"], as_index=False).agg(
        selection_months=("dt", "nunique"), average_rank=("selection_rank", "mean"))
        .merge(bank, on=["model", "security_id"], how="left", validate="one_to_one"))
    counts = company_identity(counts.assign(as_of=inputs.sessions.max()), inputs, "as_of")
    counts[["buy_fills", "buy_execution_months"]] = counts[["buy_fills", "buy_execution_months"]].fillna(0).astype(int)
    counts["share_of_formation_months"] = counts.selection_months / selection.dt.nunique()
    frequent = counts.sort_values(["model", "selection_months", "average_rank", "code"],
                                  ascending=[True, False, True, True]).groupby("model").head(10)
    top = pd.concat([companies.loc[companies.net_pnl_krw.gt(0)].sort_values(
        ["model", "net_pnl_krw"], ascending=[True, False]).groupby("model").head(5).assign(contribution="profit"),
        companies.loc[companies.net_pnl_krw.lt(0)].sort_values(
            ["model", "net_pnl_krw"]).groupby("model").head(5).assign(contribution="loss")], ignore_index=True)
    lot_date = tx.groupby(["model", "trade_date", "security_id"]).lot_id.first()
    first, last_signal = min(inputs.executions), max(inputs.executions)

    def portfolio_at(day):
        execution = inputs.executions[day]
        look = selection.loc[selection.dt.eq(day), ["model", "dt", "security_id", *IDENTITY, "score",
                                                  "selection_rank", "selection_reason", *FINANCIALS]].copy()
        buys = tx.loc[tx.trade_date.eq(execution) & tx.side.eq("buy"), [
            "model", "security_id", "raw_trade_price", "filled_quantity", "trade_notional_krw", "transaction_cost_krw", "lot_id"
        ]]
        book = holdings.loc[holdings.dt.eq(execution) & holdings.event.eq("rebalance"),
                            ["model", "security_id", "share_quantity", "evaluation_price", "market_value_krw", "weight",
                             "target_weight", "valuation_state"]]
        look = look.merge(buys, on=["model", "security_id"], how="left", validate="one_to_one").merge(
            book, on=["model", "security_id"], how="outer", validate="one_to_one"
        )
        look["dt"] = look.dt.fillna(day)
        look["execution_date"] = execution
        missing = look.company_name.isna()
        if missing.any():
            carrier = holdings.loc[holdings.dt.eq(execution) & holdings.event.eq("rebalance"),
                                   ["model", "security_id", *IDENTITY]].set_index(["model", "security_id"])
            for column in IDENTITY:
                keyed = look.set_index(["model", "security_id"]).index
                look[column] = look[column].combine_first(pd.Series(keyed.map(carrier[column]), index=look.index))
        look["selected_on_signal"] = look.selection_rank.notna()
        return look

    first_portfolio = portfolio_at(first)
    last = pd.concat([portfolio_at(last_signal).assign(snapshot="last_rebalance"),
                      holdings.loc[holdings.event.eq("final_mark")].assign(snapshot="final_mark")],
                     ignore_index=True)
    same = selection.loc[selection.model.isin(["B", "D"]), ["dt", "market", "security_id", "model", "score", "selection_rank"]]
    b = same.loc[same.model.eq("B")].drop(columns="model")
    d = same.loc[same.model.eq("D")].drop(columns="model")
    differences = b.merge(d, on=["dt", "market", "security_id"], how="outer", suffixes=("_B", "_D"),
                          indicator=True, validate="one_to_one")
    differences["selection_group"] = differences.pop("_merge").map({"both": "both", "left_only": "B_only", "right_only": "D_only"})
    one = selection.drop_duplicates(["dt", "market", "security_id"])
    differences = differences.merge(one[["dt", "market", "security_id", *[c for c in IDENTITY if c!="market"],
                                         *FINANCIALS, "V_score", "Q_score", "M_score", "actual_h60_market_adjusted_return"]],
                                    on=["dt", "market", "security_id"], how="left", validate="one_to_one")
    for model in ("B", "D"):
        differences[f"lot_{model}"] = [lot_date.get((model, inputs.executions.get(dt), key))
                                       for dt, key in differences[["dt", "security_id"]].itertuples(index=False, name=None)]
        match = lots.set_index("lot_id").lot_net_return
        differences[f"matched_trade_lot_return_{model}"] = differences[f"lot_{model}"].map(match)
    selected_first = differences.loc[differences.dt.eq(first)]
    top_d = selected_first.dropna(subset="score_D").nlargest(3, "score_D").assign(case="D_first_top", model="D")
    b_only = selected_first.loc[selected_first.selection_group.eq("B_only")].nlargest(3, "score_B").assign(case="B_only", model="B")
    d_only = selected_first.loc[selected_first.selection_group.eq("D_only")].nlargest(3, "score_D").assign(case="D_only", model="D")
    cases = pd.concat([top_d, b_only, d_only], ignore_index=True)
    cases["lot_id"] = cases.lot_D.where(cases.model.eq("D"), cases.lot_B)
    reasons = cases.groupby(["model", "security_id"]).case.agg("|".join)
    cases = cases.drop(columns="case").merge(reasons.rename("case"), on=["model", "security_id"], validate="many_to_one")
    cases = cases.drop_duplicates(["model", "security_id"]).merge(
        lots[["lot_id", "entry_date", "exit_date", "evaluation_date", "total_buy_krw", "ending_value_krw",
              "net_pnl_krw", "lot_net_return"]], on="lot_id", how="left", validate="many_to_one"
    )
    cases["selection_reason"] = cases.model.map(REASONS)
    key = ["model", "trade_date", "security_id", "side"]
    short = exceptions.loc[exceptions.filled_quantity.gt(0), [*key, "reason"]].drop_duplicates(key)
    tx = tx.drop(columns="unexecuted_reason").merge(short.rename(columns={"reason":"unexecuted_reason"}),
                                                   on=key, how="left", validate="many_to_one")
    tx["fill_status"] = np.where(tx.partially_filled, "partial", "filled")
    missed = exceptions.loc[exceptions.filled_quantity.eq(0)].rename(columns={"reason":"unexecuted_reason"}).copy()
    missed = missed.assign(trade_type="order_lapsed", trade_notional_krw=0., transaction_cost_krw=0.,
                           partially_filled=False, fill_status="unfilled")
    tx = pd.concat([tx, missed.reindex(columns=tx.columns)], ignore_index=True).sort_values(
        ["trade_date","model","rebalance_id","security_id","side"], ignore_index=True
    )
    return dict(transaction_ledger=tx, monthly_portfolio_holdings=holdings,
                unexecuted_orders=exceptions, company_profit_loss_contribution=companies,
                company_profit_loss_lots=lots, first_portfolio_companies=first_portfolio,
                final_portfolio_companies=last, frequently_selected_companies=frequent,
                top_profit_loss_companies=top, low_vol_vs_vqm_companies=differences, company_case_studies=cases)


def workbook(tables, destination):
    sheets = [
        ("최종성과", "final_portfolio_performance"), ("모델설명", "final_model_specification"),
        ("최초투자기업", "first_portfolio_companies"), ("최종보유기업", "final_portfolio_companies"),
        ("월별선정기업", "monthly_selected_companies"), ("전체매매내역", "transaction_ledger"),
        ("기업별선정근거", "company_selection_explanations"), ("기업별투자손익", "company_profit_loss_contribution"),
        ("반복선정TOP10", "frequently_selected_companies"), ("수익손실TOP5", "top_profit_loss_companies"),
        ("저변동성_vs_VQM", "low_vol_vs_vqm_companies"), ("일별자산가치", "daily_portfolio_nav"),
        ("월별수익률", "monthly_portfolio_returns"), ("데이터예외사항", "excel_exceptions"),
    ]
    with xlsxwriter.Workbook(destination, {"constant_memory": True, "strings_to_formulas": False,
                                          "strings_to_urls": False}) as excel:
        header = excel.add_format({"bold": True, "bg_color": "#19395C", "font_color": "white", "text_wrap": True})
        date = excel.add_format({"num_format": "yyyy-mm-dd"})
        percent = excel.add_format({"num_format": "0.00%;[Red]-0.00%"})
        money = excel.add_format({"num_format": '#,##0.00;[Red]-#,##0.00'})
        measure = excel.add_format({"num_format": "0.0000"})
        percent_fields = {"net_return", "pre_cost_same_fills_return", "annual_return", "annual_volatility", "mdd",
                          "cash_weight", "mean_cash_weight", "weight", "target_weight", "mean_rebalance_turnover",
                          "candidate_percentile", "market_volatility_percentile", "selected_h60_observation_rate",
                          "selected_mean_h60_return", "lot_net_return", "excess_vs_kospi", "turnover",
                          "actual_h60_market_adjusted_return", "share_of_formation_months"}
        for name, source in sheets:
            frame = tables[source]
            sheet = excel.add_worksheet(name)
            if len(frame) > 1_048_575:
                raise ValueError(f"Sheet exceeds Excel limits: {name}")
            sheet.freeze_panes(1, int("model" in frame))
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            sheet.set_row(0, 32)
            formats = []
            for n, column in enumerate(frame.columns):
                sheet.write_string(0, n, EXCEL_LABELS.get(column, column), header)
                width = 30 if column in ("company_name", "selection_reason", "industry") else min(25, max(12, len(column)))
                sheet.set_column(n, n, width)
                formats.append(percent if column in percent_fields else money if column.endswith("_krw") else measure)
            for index, row in enumerate(frame.itertuples(index=False, name=None), start=1):
                for n, value in enumerate(row):
                    if pd.isna(value):
                        continue
                    if isinstance(value, pd.Timestamp):
                        sheet.write_datetime(index, n, value.to_pydatetime(), date)
                    elif isinstance(value, (float, np.floating)):
                        if np.isfinite(value):
                            sheet.write_number(index, n, float(value), formats[n])
                    elif isinstance(value, (np.bool_, bool)):
                        sheet.write_boolean(index, n, bool(value))
                    elif isinstance(value, (int, np.integer)):
                        sheet.write_number(index, n, int(value), formats[n] if frame.columns[n].endswith("_krw") else None)
                    else:
                        sheet.write_string(index, n, str(value))
