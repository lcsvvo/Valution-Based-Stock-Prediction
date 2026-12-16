"""Synthetic contracts for PR #88. No repository price or performance data is read."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.analysis.m1_m4_quarterly import (
    DAILY_COLUMNS, FIRST_YEAR, LAST_YEAR, MARKET_COLUMNS, MARKETS, MODELS, PANEL_COLUMNS, SCORE_COLUMNS,
    link_outcome, quarter_metrics,
)
from src.analysis.run_m1_m4_quarterly import STEP26, run
from src.preprocessing.valuation_research_inputs import digest


def identity(i):
    return dict(market=MARKETS[i % 2], code=f"{i:06}", corp_code=f"{i:08}",
                isin=f"KR{i:010}", listing_date=pd.Timestamp("2010-01-04"), spell=f"spell-{i}")


def price_rows(days, i, adjusted):
    rows, close = [], 100.0
    for pos, (day, change) in enumerate(zip(days, adjusted)):
        close *= 1 + change
        rows.append(dict(dt=day, **identity(i), pos=pos, close=close, volume=300,
                         adjusted_price_return_1d=change, price_observed=True, krx_price_agrees=True,
                         consecutive_price=True, trading_status="krx_positive_trade",
                         adjustment_missing_reason=None, halt_confirmed=False,
                         corporate_action=False, changed_listed_shares=False))
    return pd.DataFrame(rows, columns=DAILY_COLUMNS)


def test_price_path_quality_and_verified_liquidation():
    days = pd.DatetimeIndex(["2015-03-31", "2015-04-01", "2015-06-30"])
    market = pd.Series([100, 101, 102], index=days)
    anchor = SimpleNamespace(dt=days[0], close=100, **identity(0))
    no_exits = pd.DataFrame({"delist_date": pd.Series(dtype="datetime64[ns]")})
    path = price_rows(days, 0, [0, 0.04, 0.06])

    complete = link_outcome(anchor, path, market, days[-1], no_exits)
    assert complete["market_adjusted_return"] == pytest.approx(1.04 * 1.06 - 1.02)
    assert link_outcome(anchor, path.drop(index=1), market, days[-1], no_exits)["outcome_status"] == (
        "missing_security_session"
    )
    halted = path.copy()
    halted.loc[1, "halt_confirmed"] = True
    assert link_outcome(anchor, halted, market, days[-1], no_exits)["outcome_status"] == "trading_halt"
    assert link_outcome(anchor, path, market, pd.Timestamp("2024-03-28"), no_exits)["outcome_status"] == (
        "cross_development_boundary"
    )

    action = path.copy()
    action.loc[1:, "close"] /= 2
    action.loc[1, ["corporate_action", "changed_listed_shares"]] = True
    result = link_outcome(anchor, action, market, days[-1], no_exits)
    assert result["verified_action_days"] == 1
    assert result["stock_return"] == pytest.approx(complete["stock_return"])
    with_official_base = action.assign(official_base_krw=[100.0, 55.0, 52.0])
    assert link_outcome(anchor, with_official_base, market, days[-1], no_exits)["outcome_status"] == (
        "corporate_action_adjustment_unverified"
    )
    action.loc[1, "adjusted_price_return_1d"] = np.nan
    assert link_outcome(anchor, action, market, days[-1], no_exits)["outcome_status"] == (
        "corporate_action_adjustment_unverified"
    )

    jump = price_rows(days, 0, [0, -0.20, 0])
    assert link_outcome(anchor, jump, market, days[-1], no_exits)["outcome_status"] == "unexplained_price_limit"
    exits = pd.DataFrame([dict(stock_code=anchor.code, episode=1, delist_date=pd.Timestamp("2015-05-01"),
                               recovery_status="CONFIRMED_TRADE", settlement_date=days[1], recovery_actual=80.0,
                               recovery_actual_source="synthetic documented trade", first_obs_date=days[0],
                               treatment_type="DISTRESS_WITH_LIQUIDATION_TRADING", liq_start=days[1], liq_end=days[1])])
    sale = link_outcome(anchor, jump.iloc[:2], market, days[-1], exits)
    assert sale["outcome_status"] == "verified_liquidation_sale"
    assert sale["market_adjusted_return"] == pytest.approx(-0.22)
    exits.loc[0, "recovery_actual"] = 79.0
    assert link_outcome(anchor, jump, market, days[-1], exits)["outcome_status"] == "liquidation_sale_unreconciled"
    exits.loc[0, ["recovery_status", "treatment_type", "check_source_hint"]] = [
        "UNRESOLVED_MERGER", "MERGER", "synthetic missing evidence"]
    assert link_outcome(anchor, jump, market, days[-1], exits)["outcome_status"] == "merger_consideration_unverified"


def test_rank_ic_and_tail_boundary_ties():
    r = np.arange(12) / 100
    data = pd.DataFrame(dict(market_adjusted_return=r, low_pbr=-r, M1=r, M2=r, M3=r, M4=r))
    data.loc[9:, "M2"] = 1
    result = quarter_metrics(data).set_index("model")
    assert result.loc["low_pbr", "rank_ic"] == pytest.approx(-1)
    assert result.loc["M1", "top_minus_bottom"] == pytest.approx(0.10)
    assert result.loc["M2", "n_top"] == 0
    assert pd.isna(result.loc["M2", "top_minus_bottom"])


def write_development_inputs(root):
    files = []
    days = pd.date_range("2014-01-31", "2023-12-31", freq="ME")
    quarter_ends = days[days.month.isin((3, 6, 9, 12))]
    daily = []
    for i in range(14):
        path = price_rows(days, i, [0] + [(i - 4) * 0.004] * (len(days) - 1))
        # A missing price path affects linked returns, while its initial valuation stays ready.
        if i == 13:
            path = path.loc[path.dt.ne(pd.Timestamp("2015-04-30"))]
        daily.append(path)
    daily = pd.concat(daily, ignore_index=True)
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        year_days = [day for day in days if day.year == year]
        quarter_days = [day for day in quarter_ends if day.year == year]
        panel, scores, pairs = [], [], []
        for day in quarter_days:
            for i in range(14):
                close = daily.loc[daily.dt.eq(day) & daily.code.eq(f"{i:06}"), "close"].item()
                context = dict(scope="CFS", taxonomy_version="v1", industry_raw="synthetic")
                panel.append(dict(dt=day, **identity(i), **context, close=close, quarter_end_anchor=True,
                                  strict_value=True, peer_base=True, industry_timing_ok=True, pbr_verified=1/(i + 1),
                                  peer_eligibility_reason="eligible", industry_publication_verified=False,
                                  industry_lag_eligible=True, size_band="large"))
                key = dict(dt=day, corp_code=f"{i:08}", market=identity(i)["market"], **context)
                for peer in range(i % 2, 14, 2):
                    if i != peer:
                        pairs.append(dict(**key, peer_corp_code=f"{peer:08}", m4_candidate=True,
                                          both_strict_value=True))
                for model in MODELS:
                    for pool in ("native", "m1_m4_common"):
                        if i == 12 and model == "M4" and pool == "native":
                            continue
                        discount = (i if model != "M1" else 13 - i) / 20
                        scores.append(dict(**key, model=model, pool=pool, valuation_ready=True,
                                           estimated_price=close/(1-discount), relative_discount=discount,
                                           candidate_count=6, strict_value_candidate_count=6,
                                           strict_value_peer_count=6 if model == "M1" or (i == 0 and model == "M2") else 5))
        markets = pd.DataFrame([dict(dt=day, market=market, pos=days.get_loc(day), close=100 + days.get_loc(day))
                                for market in MARKETS for day in year_days], columns=MARKET_COLUMNS)
        frames = {
            "valuation_pit_panel": pd.DataFrame(panel, columns=PANEL_COLUMNS),
            "peer_scores": pd.DataFrame(scores, columns=SCORE_COLUMNS),
            "peer_candidates": pd.DataFrame(pairs),
            "market_features": markets,
            "security_trading_eligibility": daily.loc[daily.dt.dt.year.eq(year)],
            "financial_history_pit": pd.DataFrame({"corp_code": ["00000000"]}),
        }
        for artifact, frame in frames.items():
            path = root / f"development/year={year}/{artifact}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if artifact == "security_trading_eligibility":
                column = table.schema.get_field_index("dt")
                table = table.set_column(column, "dt", table["dt"].cast(pa.date32()))
            pq.write_table(table, path)
            files.append(dict(path=path.relative_to(root).as_posix(), rows=len(frame), sha256=digest(path)))
    return dict(stage=STEP26, config=dict(development=[FIRST_YEAR, LAST_YEAR]), files=files)


def test_partitioned_run_writes_only_verified_synthetic_tables(tmp_path):
    source = tmp_path / "input"
    manifest_path = tmp_path / "step26.json"
    manifest = write_development_inputs(source)
    manifest_path.write_text(json.dumps(manifest))
    exits = tmp_path / "exits.csv"
    exits.write_text("stock_code,market,delist_date,settlement_date\n000011,KOSPI,2018-05-01,\n")
    # Use a nonmatching exit so the empty-path and model failures remain independent.
    output = tmp_path / "results"
    args = SimpleNamespace(input=source, manifest=manifest_path, output=output, delisting=exits,
                           lfs_objects=[], step77_root=None, block_quarters=4, bootstrap_reps=999, seed=88)
    tables = run(args)
    q = tables["quarterly_metrics"]
    native = q.loc[q["sample"].eq("native") & q.model.eq("M1")].set_index("quarter")
    assert native.loc[pd.Period("2015Q1"), "n_firms"] == 12
    assert native.loc[pd.Period("2023Q4"), "n_firms"] == 0
    assert native.loc[pd.Period("2014Q1"), "rank_ic"] == pytest.approx(-1)
    contrast = tables["paired_comparisons"].query("sample == 'native' and metric == 'rank_ic' and model == 'M2'").iloc[0]
    assert contrast.n_paired_quarters == 39
    assert contrast.ci_low == pytest.approx(2)
    compared = tables["paired_comparisons"].query("sample == 'common_equal_peer_count'")
    assert set(compared.comparator) == {"M2", "M3"}
    matching = q.query("sample == 'common_equal_peer_count' and model == 'M4'").set_index("quarter")
    assert matching.loc[pd.Period("2014Q1"), "n_firms"] == 13
    assert set(tables["sample_attrition"].reason) >= {
        "missing_model_row", "missing_security_session", "cross_development_boundary", "unequal_peer_counts"
    }
    assert len(list((output / "tables").glob("*.csv"))) == len(tables)
    assert (output / "figures" / "paired_model_differences_95ci.png").is_file()

    manifest["files"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    args.output = tmp_path / "failed"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run(args)
    assert not args.output.exists()
