from itertools import combinations
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import vqcm_ablation as stage
from src.analysis import vqcm_ablation_evaluation as evaluate
from src.analysis import vqcm_ablation_training as train


def configuration():
    return json.loads(stage.CONFIG.read_text(encoding="utf-8"))


def test_all_nonempty_combinations_and_one_group_additions():
    expected = {"".join(group) for n in range(1, 5) for group in combinations("VQCM", n)}
    assert set(train.GROUPS) == expected
    assert set(train.GROUPS.values()) == {f"A{number:02d}" for number in range(1, 16)}
    edges = train.marginal_edges()
    assert len(edges) == len(set(edges)) == 28
    assert all(set(smaller) | {extra} == set(larger) and extra not in smaller for smaller, larger, extra in edges)
    groups = configuration()["groups"]
    cfg = json.loads((stage.ROOT / configuration()["step42_config"]).read_text(encoding="utf-8"))
    assert train.fields_for("VQCM", groups) == cfg["features_9"]
    assert "rim" not in train.fields_for("VQCM", groups)
    assert "delisted_history" not in train.fields_for("VQCM", groups)


def test_variable_and_group_equal_scores_are_distinct_with_unequal_counts():
    groups = configuration()["groups"]
    ranks = pd.DataFrame({"low_pbr": [1., 0.], "m1": [1., 0.],
                          "turnover": [0., 1.], "momentum_60d": [0., 1.], "volatility": [0., 1.]})
    eq, ve = train.rank_scores(ranks, groups, "VM")
    assert np.allclose(eq, [.5, .5])
    assert np.allclose(ve, [.4, .6])
    eq, ve = train.rank_scores(ranks, groups, "V")
    pd.testing.assert_series_equal(eq, ve)


def test_sg9_needs_f9_value_and_conditionals_ignore_actual():
    groups = configuration()["groups"]
    features = train.fields_for("VQCM", groups)
    frame = pd.DataFrame(1., columns=features, index=range(25))
    frame["S9"] = True
    frame.loc[0, ["low_pbr", "m1"]] = np.nan
    frame.loc[0, "S9"] = False
    frame["SG"] = True
    frame["rim"] = 1.
    assert stage.sample_masks(frame, groups)["SG9"].sum() == 24
    signal = pd.DataFrame({"market": "KOSPI", "month": pd.Timestamp("2022-03-01"),
                           "low_pbr": -np.arange(1., 26), "volatility": np.arange(1., 26), train.Y: np.nan})
    original = evaluate.conditional_masks(signal)
    signal[train.Y] = np.arange(25.)
    for name, mask in evaluate.conditional_masks(signal).items():
        assert original[name].equals(mask)
        assert np.flatnonzero(mask).tolist() == [0, 1, 2, 3, 4]


def test_same_key_required_even_if_month_and_sample_count_match():
    panel = pd.DataFrame({"S9": True}, index=[1, 2, 3])
    first = pd.DataFrame({"prediction_kind": "validation", "actual_return": [.2, .5]}, index=[1, 2])
    swapped = first.set_axis([1, 3])
    with pytest.raises(ValueError, match="Common S9 keys"):
        stage.validate_frame(panel, first, swapped, "A04_EN")


def test_historical_forecast_digest_binds_order_keys_targets_and_scores():
    frame = pd.DataFrame({name: [f"{name}-a", f"{name}-b"] for name in stage.data.LISTING_KEY})
    frame["actual_return"] = [.01, np.nan]
    frame["prediction"] = [-.02, .03]
    reference = train.forecast_digest(frame)
    assert train.forecast_digest(frame.assign(prediction=frame.prediction + 1e-14)) == reference
    assert train.forecast_digest(frame.iloc[::-1]) != reference
    assert train.forecast_digest(frame.assign(actual_return=[.01, .0])) != reference
    assert train.forecast_digest(frame.assign(prediction=[-.02, .04])) != reference
    changed_key = frame.copy()
    changed_key.loc[0, stage.data.LISTING_KEY[0]] = "elsewhere"
    assert train.forecast_digest(changed_key) != reference


def test_marginal_pair_subtracts_reduced_from_full_and_rejects_unequal_support():
    settings = json.loads((stage.ROOT / configuration()["step42_config"]).read_text(encoding="utf-8"))
    left = pd.DataFrame({"month": pd.date_range("2022-01-01", periods=6, freq="MS"),
                         "rank_ic": [.3, .4, .5, .2, .1, .3],
                         "formed_rows": 30, "labeled_rows": 24, "spread": .2})
    right = left.assign(rank_ic=lambda x: x.rank_ic - .1)
    effect = evaluate.pair_months(left, right, settings)
    assert effect["delta"] == pytest.approx(.1)
    assert effect["months"] == 6 and effect["label_rows"] == 144
    assert effect["bootstrap_ci_low"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="different formation"):
        evaluate.pair_months(left, right.assign(labeled_rows=23), settings)


def test_holm_keeps_nan_and_assigns_monotone_corrected_values():
    p = pd.Series([.04, np.nan, .01, .03], index=["x", "na", "y", "z"])
    observed = evaluate.holm(p)
    assert observed.loc[["y", "z", "x"]].tolist() == pytest.approx([.03, .06, .06])
    assert pd.isna(observed.loc["na"])
