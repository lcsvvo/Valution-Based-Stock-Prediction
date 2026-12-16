"""Evaluate the sealed STEP 45 models and actual-company investment ledger."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow
import scipy
import xlsxwriter

from . import final_oos_backtest_data as data
from . import final_oos_backtest_report as report
from .final_oos_backtest_ledger import simulate
from .vqcm_feature_selection import sha256 as file_sha256


ROOT = data.ROOT
CONFIG = ROOT / "config/45_final_oos_backtest.json"
SEALED_SHA256 = "516c738aa8eacf51442d2bf946ffb94483461e0e560148c4a5573584ad609168"
GATE = "540778468"
# Cost-only amendment after the seal: the professor-recommended 0.15% on each buy and sell replaces the
# 0.25% fallback. Models, weights, formation and every other execution rule are unchanged.
COST_AMENDMENT = dict(config_sha256="214cbe646a045ef3d321ea6b06663e918a4dbab12190c183c26b0d50dd436432",
                      commission_each_side="0.0015", previous_commission_each_side="0.0025",
                      reason="professor_recommended_transaction_cost")
DESIGN_URL = "https://github.com/lcsvvo/Valution-Based-Stock-Prediction/pull/142"


def sha_config(file):
    return sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def model_specification(config):
    rows = []
    for m, model in config["models"].items():
        raw = model.get("weights", ["", "", ""])
        rows.append(dict(model=m, name=report.NAMES[m], score=model["score"], value_weight=raw[0],
                         quality_weight=raw[1], market_weight=raw[2], role=model.get("role","comparison"),
                         rank_ic_scope=model.get("scope","all_S9"), formation=config["formation"]["schedule"],
                         selection_reason=data.REASONS[m], sample=config["sample"],
                         tie_rule=config["formation"]["ties"], next_session_price=config["execution"]["price"],
                         commission_each_side=float(config["execution"]["commission_each_side"]),
                         initial_cash_krw=config["execution"]["initial_krw"]))
    return pd.DataFrame(rows)


def financial_audits(tables, audit):
    fee = tables["final_model_specification"].commission_each_side.iloc[0]
    nav = tables["daily_portfolio_nav"].query("model in ['A','B','C','D','E']")
    tx = tables["transaction_ledger"].query("filled_quantity > 0")
    selected = tables["company_selection_explanations"]
    companies = tables["company_profit_loss_contribution"]
    final = tables["final_portfolio_performance"].set_index("model")
    qty = tx.ordered_quantity
    stats = {
        "negative_cash": nav.cash_krw.lt(0).sum(),
        "nav_does_not_reconcile": (~np.isclose(nav.nav_krw, nav.cash_krw + nav.market_value_krw, atol=.01, rtol=0)).sum(),
        "transaction_not_after_signal": tx.trade_date.le(tx.signal_date).sum(),
        "invalid_trade_quantity": ((tx.filled_quantity <= 0) | (tx.filled_quantity > qty)
                                   | (tx.filled_quantity % 1 != 0)).sum(),
        "invalid_transaction_cost": (~np.isclose(tx.transaction_cost_krw, tx.trade_notional_krw * fee,
                                                  atol=.001, rtol=0)).sum(),
        "trade_exceeds_daily_volume": tx.filled_quantity.gt(tx.exchange_volume).sum(),
        "negative_trade_balance": (tx.cash_after_krw.lt(0) | tx.shares_after.lt(0)).sum(),
        "invalid_security_code": (~selected.code.astype("string").str.fullmatch(r"[0-9A-Z]{6}").fillna(False)).sum(),
        "company_pnl_does_not_reconcile": (~np.isclose(companies.groupby("model").net_pnl_krw.sum(), final.pnl_krw,
                                                       atol=.01, rtol=0)).sum(),
        "candidate_count_mismatch": selected.groupby(["dt", "market", "model"]).size().unstack().nunique(axis=1).gt(1).sum(),
        "conditional_selection_outside_cohort": (~selected.loc[selected.model.eq("E"), "low_volatility_cohort"]).sum(),
        "cost_and_nav_do_not_reconcile": (~np.isclose(tx.groupby("model").transaction_cost_krw.sum(), final.cost_krw,
                                                      atol=.01, rtol=0)).sum(),
        "final_value_after_available_session": tx.trade_date.gt(nav.dt.max()).sum(),
        "trade_selection_identity_unlinked": (~tx.security_id.isin(selected.security_id)).sum(),
    }
    if any(stats.values()):
        raise ArithmeticError(f"Trading audit failed: {stats}")
    audit.extend(dict(check=check, scope="ledger", records=len(tx), violations=int(count)) for check,count in stats.items())
    for name in ("transaction_ledger","monthly_portfolio_holdings"):
        table = tables[name]
        audit.append(dict(check="company_name_missing", scope=name, records=len(table),
                          violations=int(table.company_name.isna().sum())))


def publish_tables(config, inputs, labels, ledger):
    prediction, monthly, ic_pairs = report.predictability(inputs, labels)
    selection, selected_monthly, select_pairs = report.selected_returns(inputs.selected, labels, inputs.settings)
    final, benchmark, daily, monthly_returns, annual = report.portfolio_performance(
        inputs, ledger, config, prediction, selected_monthly
    )
    companies = report.company_summaries(inputs, ledger, selection)
    nav_end = inputs.sessions.max()
    total_cost = ledger["trades"].groupby(["model", "side"], as_index=False).agg(
        fills=("security_id","size"), total_notional_krw=("trade_notional_krw","sum"),
        total_cost_krw=("transaction_cost_krw","sum"))
    attributed = report.company_identity(ledger["audit"], inputs, "dt")
    corporate = attributed.loc[attributed.event.isin(["freeze", "freeze_held", "split", "resume",
                                                      "cash", "cash_dividend", "dividend_due_after_cutoff", "exchange"])]
    delist = attributed.loc[attributed.event.isin(["liquidation", "delist", "quote_missing",
                                                   "verified_halt", "no_executable_quote", "verified_trading_resumed"])]
    faults = companies["unexecuted_orders"].copy()
    fault_scope = faults.reason.str.contains("halt|delisted|liquidation|corporate_action", na=False)
    outstanding = companies["monthly_portfolio_holdings"].query(
        "event == 'final_mark' and valuation_state != 'observed'"
    )
    delisting = pd.concat([delist.assign(exception_type="dated_event"),
                           faults.loc[fault_scope].assign(exception_type="unexecuted_order"),
                           outstanding.assign(exception_type="final_unresolved_or_stale_holding")], ignore_index=True)
    chosen = selection[[*report.FACTS, *report.VALUE, *report.SELECTION, "actual_h60_market_adjusted_return"]].copy()
    chosen.loc[chosen.model.ne("D"), report.VALUE] = np.nan
    chosen.insert(1, "execution_date", chosen.dt.map(inputs.executions))
    chosen["actual_h60_label_observed"] = chosen.actual_h60_market_adjusted_return.notna()
    short_chosen = [*report.IDENTITY, "model", "dt", "month", "execution_date", "security_id", "score",
                    "selection_rank", "candidate_count", "candidate_percentile", "stage_one_pass",
                    "actual_h60_label_observed", "actual_h60_market_adjusted_return", "selection_reason"]
    marks = companies["monthly_portfolio_holdings"]
    exposure = pd.concat([
        marks.groupby(["model", "dt", "event", dimension], dropna=False, as_index=False).agg(
            holdings=("security_id", "size"), market_value_krw=("market_value_krw", "sum"), weight=("weight", "sum")
        ).rename(columns={dimension:"group"}).assign(dimension=dimension)
        for dimension in ("market", "industry")
    ], ignore_index=True)
    tables = dict(
        oos_prediction_performance=prediction, oos_monthly_rank_ic=monthly,
        oos_paired_comparison=pd.DataFrame([*ic_pairs, *select_pairs, *report.monthly_portfolio_pairs(monthly_returns, inputs.settings)]),
        oos_selected_h60_monthly=selected_monthly,
        final_portfolio_performance=final, daily_portfolio_nav=daily, monthly_portfolio_returns=monthly_returns,
        annual_portfolio_returns=annual, benchmark_performance=benchmark,
        monthly_selected_companies=chosen[short_chosen], company_selection_explanations=chosen,
        transaction_cost_summary=total_cost, corporate_action_audit=corporate,
        delisting_and_suspension_audit=delisting, final_model_specification=model_specification(config),
        monthly_portfolio_exposures=exposure,
        **companies,
    )
    financial_audits(tables, inputs.audit)
    tables["data_leakage_audit"] = pd.DataFrame(inputs.audit)
    excel_events = pd.concat([faults.assign(exception_type="order"), corporate.assign(exception_type="corporate_action"),
                              delist.assign(exception_type="delisting"),
                              outstanding.assign(exception_type="final_unresolved_or_stale_holding")], ignore_index=True)
    tables["excel_exceptions"] = excel_events.reindex(columns=[
        "exception_type", "model", "dt", "trade_date", "company_name", "code", "isin", "market",
        "industry", "lot_id", "reason", "event", "valuation_state", "ordered_quantity", "filled_quantity",
        "unexecuted_quantity", "last_verified_mark", "source_effective_on", "source_payment_date",
        "amount_krw", "unresolved_krw", "market_value_krw"
    ])
    if nav_end != daily.dt.max():
        raise ValueError("The portfolio period differs from the common observed price horizon")
    return tables


def run(config_path=CONFIG, *, root=ROOT, output_root=ROOT, font=None, figures=True):
    config_sha = sha_config(config_path)
    if config_sha not in (SEALED_SHA256, COST_AMENDMENT["config_sha256"]):
        raise ValueError("STEP 45 configuration differs from the pre-OOS seal and the cost amendment")
    unlocked = datetime.now(timezone.utc).isoformat()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = data.load(root, config)
    print(f"공통 S9 {len(inputs.signals):,}개 신호 · 5개 모델 선정 {len(inputs.selected):,}행", flush=True)
    with TemporaryDirectory(prefix=".step45_labels_", dir=output_root) as path:
        labels, label_cutoff = data.build_labels(inputs, Path(path))
    print(f"완성된 실제 h60 라벨 {labels.market_adjusted_return.count():,}개", flush=True)
    ledger = simulate(inputs, config)
    print(f"실제 일별 가격 모의 장부 {len(ledger['trades']):,}개 체결", flush=True)
    tables = publish_tables(config, inputs, labels, ledger)
    target = output_root / "outputs" / config["stage_id"]
    (target / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name != "excel_exceptions":
            table.to_csv(target / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    report.workbook(tables, target / "final_portfolio_report.xlsx")
    names = []
    if figures:
        from .final_oos_backtest_figures import write_figures

        draft44 = pd.read_csv(root / config["step44_results"] / "tables/final_model_candidates.csv")
        names = write_figures(tables, draft44, target / "figures", font)
    artifacts = [target / "final_portfolio_report.xlsx", *(target/"tables").glob("*.csv"),
                 *(target/"figures"/name for name in names)]
    code = sorted((ROOT / "src/analysis").glob("final_oos_backtest*.py"))
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    ).stdout.strip() or None
    complete = labels.loc[labels.market_adjusted_return.notna()]
    manifest = dict(
        stage=config["stage_id"], base_commit=config["source_commit"], seal_commit=GATE, seal_pr=DESIGN_URL,
        config_sha256=config_sha, sealed_config_sha256=SEALED_SHA256,
        cost_amendment=COST_AMENDMENT if config_sha != SEALED_SHA256 else None, oos_opened_utc=unlocked,
        git_head=head,
        formation_start=str(inputs.signals.dt.min().date()), formation_end=str(inputs.signals.dt.max().date()),
        first_trade=str(tables["final_portfolio_performance"].start.min().date()),
        last_valuation=str(inputs.sessions.max().date()), last_verified_label_source_date=str(label_cutoff.date()),
        first_observed_label_signal=str(complete.dt.min().date()), last_observed_label_signal=str(complete.dt.max().date()),
        last_observed_label_end=str(complete.label_end.max().date()), oos_s9_signals=len(inputs.signals),
        evaluated_labels=len(complete), inputs=inputs.hashes, model_specification=config["models"],
        formation_rule=config["formation"], execution_rule=config["execution"], reporting=config["reporting"],
        seed=inputs.settings["seed"],
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         scipy=scipy.__version__, duckdb=duckdb.__version__, pyarrow=pyarrow.__version__,
                         matplotlib=matplotlib.__version__, xlsxwriter=xlsxwriter.__version__),
        source_sha256={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in code},
        output_sha256={p.relative_to(target).as_posix(): file_sha256(p) for p in sorted(artifacts)},
        table_rows={name: len(frame) for name, frame in tables.items() if name != "excel_exceptions"},
        figures=names,
    )
    (target / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n",
                                             encoding="utf-8", newline="\n")
    print(f"{len(manifest['table_rows'])}개 결과표 · {len(names)}개 그림 · 14개 시트 엑셀 저장", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run(args.config, root=args.input_root.resolve(), output_root=args.output_root.resolve(),
        font=args.font, figures=not args.no_figures)


if __name__ == "__main__":
    main()
