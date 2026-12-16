import numpy as np
import pandas as pd
import pytest

from src.analysis import vqcm_ablation_evaluation as evaluation
from src.analysis import vqm_weight_optimization as stage


def test_grid_covers_the_integer_simplex_and_exact_benchmarks():
    grid = stage.weight_grid(10)
    integer = [tuple(row) for row in (grid.iloc[:66].to_numpy() * 10).round().astype(int)]
    expect = {(v, q, m) for v in range(11) for q in range(11) for m in range(11) if v + q + m == 10}
    assert len(grid) == 68 and grid.index.is_unique and len(integer) == len(set(integer)) == 66
    assert set(integer) == expect
    assert grid.ge(0).all(axis=None) and np.allclose(grid.sum(axis=1), 1.)
    assert tuple(grid.loc["VQM_VE"]) == (2 / 7, 2 / 7, 3 / 7)
    assert tuple(grid.loc["VQM_GE"]) == (1 / 3,) * 3


def test_grid_refuses_internal_validation_rows():
    meta = pd.DataFrame({"month": pd.to_datetime(["2021-05-01", "2022-01-01"])})
    with pytest.raises(ValueError, match="training OOF"):
        stage.search_weights(meta, None, None, stage.weight_grid(10), 20)


def test_optimization_retains_zero_weight_candidates_and_breaks_exact_ties():
    index = range(24)
    aligned = np.arange(24, dtype=float)
    meta = pd.DataFrame({"month": pd.Timestamp("2018-03-01"), "actual_return": aligned}, index=index)
    group = pd.DataFrame({"V": aligned[::-1], "Q": aligned[::-1], "M": aligned}, index=index)
    weights = stage.weight_grid(10)
    references = pd.DataFrame(index=index)
    ranked, monthly, best, positive = stage.search_weights(meta, group, references, weights, 20)
    assert len(ranked) == 68 and best == "G_2_2_6" and positive == "G_2_2_6"
    assert monthly[stage.MARKET_ID].item() == pytest.approx(1.)
    assert ranked.loc[ranked.model_id.eq("G_10_0_0"), "mean_rank_ic"].item() == pytest.approx(-1.)


def test_frozen_weights_and_exact_equal_reference():
    groups = pd.DataFrame({"V": [.6, .9], "Q": [.3, .5], "M": [.1, .2]})
    reference = pd.DataFrame({"VQM_VE": [.1123, .1234]})
    weights = stage.weight_grid(10).loc[["G_3_2_5", "VQM_VE"]]
    result = stage.apply_weights(groups, reference, weights)
    assert result["G_3_2_5"].tolist() == pytest.approx([.29, .47])
    assert result.VQM_VE.equals(reference.VQM_VE)


def test_low_volatility_is_defined_before_the_common_sample_and_labels():
    full = pd.DataFrame({"month": pd.Timestamp("2020-01-01"), "market": "KOSPI",
                         "volatility": np.arange(25.), "low_pbr": -np.arange(1., 26.),
                         "S9": [False] * 3 + [True] * 22, stage.data.Y: np.nan})
    before = evaluation.conditional_masks(full)["low_volatility"]
    assert full.index[before & full.S9].tolist() == [3, 4]
    full[stage.data.Y] = np.arange(25.)
    assert before.equals(evaluation.conditional_masks(full)["low_volatility"])


def test_equal_market_lot_sizes_keep_missing_label_and_tie_order():
    frame = pd.DataFrame({
        "month": pd.Timestamp("2023-02-01"), "market": ["KOSPI"] * 6 + ["KOSDAQ"] * 6,
        "code": [f"{i:06d}" for i in range(12)][::-1], "isin": "id", "listing_date": pd.Timestamp("2012-01-01"),
        "spell": 0, "low_volatility_cohort": [True] * 5 + [False] + [False] * 5 + [True],
        "score": 1., "vm": 1.,
    })
    allocation = stage.select_same_count(frame, {"A": "score", "B": "score", "E": "vm"}, 5, 1)
    selected = allocation.loc[allocation.selected]
    counts = selected.groupby(["market", "model"]).size()
    assert counts.eq(1).all() and len(counts) == 6
    assert selected.query("model == 'A'").index.tolist() == [11, 5]
    assert selected.query("model == 'E'").index.tolist() == [11, 4]
    returns = pd.Series(np.arange(12, dtype=float), index=frame.index)
    returns.at[4] = np.nan
    evaluated = stage.selection_months(allocation, returns)
    row = evaluated.query("market == 'KOSPI' and model == 'E'").iloc[0]
    assert (row.selected_rows, row.selected_labels, row.missing_selected_labels) == (1, 0, 1)
    assert pd.isna(row.mean_selected_return)
