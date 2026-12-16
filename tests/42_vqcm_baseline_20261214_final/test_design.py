import json

import numpy as np
import pandas as pd

from src.analysis.vqcm_baseline import ROOT
from src.analysis.vqcm_baseline_data import Y, market_percentiles, sample_flags
from src.analysis.vqcm_baseline_final import evaluate_on, experiment_dictionary
from src.analysis.vqcm_baseline_metrics import baseline_predictions, paired_delta
from src.analysis.vqcm_baseline_models import LGBM, Preprocessor


def config():
    return json.loads((ROOT / "config/42_vqcm_baseline_20261214_final.json").read_text(encoding="utf-8"))


def test_final_experiments_and_nested_sample_membership():
    settings = config()
    design = experiment_dictionary(settings)
    assert len(design) == 12 and design.model_id.is_unique
    assert design.groupby("experiment_id").algorithm.nunique().eq(2).all()
    eight, nine, ten = (settings[f"features_{n}"] for n in (8, 9, 10))
    assert set(nine) - set(eight) == {"fcf_yield"}
    assert set(ten) - set(nine) == {"rim"}
    assert "delisted_history" not in ten
    frame = pd.DataFrame(1., index=range(5), columns=ten)
    frame.loc[1, "rim"] = np.nan
    frame.loc[2, ["rim", "fcf_yield"]] = np.nan
    frame.loc[3, "turnover"] = np.nan
    frame.loc[4, ["ocf_yield", "fcf_yield"]] = np.nan
    groups = {"V": ["low_pbr", "m1", "rim"], "Q": ["revenue_yoy", "operating_margin"],
              "C": ["ocf_yield", "fcf_yield"], "M": ["turnover", "momentum_60d", "volatility"]}
    flags = sample_flags(frame, nine, ten, groups)
    assert flags.S2.tolist() == [True, False, False, False, False]
    assert flags.S1.tolist() == [True, True, False, False, False]
    assert flags.S3.tolist() == [True, True, True, True, False]
    assert frame[eight].notna().all(axis=1).tolist() == [True, True, True, False, False]
    assert design.loc[design.model_id.eq("E3_EN"), "common_evaluations"].item() == "S9"
    assert design.loc[design.model_id.eq("E6_LGBM"), "common_evaluations"].item() == "S10"


def test_rank_baselines_use_signal_universe_and_distinct_weightings():
    frame = pd.DataFrame({
        "dt": pd.Timestamp("2020-01-31"), "market": "KOSPI", "split": "development",
        "S9": True, Y: [.1, np.nan, .3],
        "low_pbr": [1., 3., 2.], "m1": [1., 3., 2.], "rim": [1., 3., 2.],
        "turnover": [3., 1., 2.], "volatility": [3., 1., 2.], "momentum_60d": [3., 1., 2.],
        "q": [3., 1., 2.], "c": [1., 3., 2.],
    })
    groups = dict(V=["low_pbr", "m1", "rim"], Q=["q"], C=["c"], M=["turnover", "volatility", "momentum_60d"])
    fields = [name for group in groups.values() for name in group]
    orientation = {name: {"direction": -1 if name in groups["M"] else 1} for name in fields}
    ranks = market_percentiles(frame, fields)
    scores = baseline_predictions(frame, ranks, groups, orientation, sample_features={"S9": fields})
    group = scores.loc[scores.model_id.eq("B8")]
    variable = scores.loc[scores.model_id.eq("B8_variable")]
    assert group.loc[1, "prediction"] > group.loc[2, "prediction"]
    assert group.loc[1, "prediction"] != variable.loc[1, "prediction"]
    assert pd.isna(group.loc[1, "actual_return"])
    assert np.isclose(ranks.loc[1, "low_pbr"], 5 / 6)


def test_raw_rim_does_not_clip_rim_or_learn_from_evaluation():
    training = pd.DataFrame({"rim": [1., 2., 3.], "other": [4., 5., 6.]})
    validation = pd.DataFrame({"rim": [1e6], "other": [1e5]})
    raw = Preprocessor("raw_rim", LGBM, False, [.01, .99]).fit(training).transform(validation)
    bounded = Preprocessor("winsorized", LGBM, False, [.01, .99]).fit(training).transform(validation)
    assert raw.rim.item() == 1e6
    assert bounded.rim.item() < 3
    assert raw.other.item() == bounded.other.item() < 6


def test_common_predictions_and_return_error_use_same_observed_keys():
    panel = pd.DataFrame({"S9": [True, False, True]}, index=[1, 2, 3])
    left = pd.DataFrame({"prediction": [.1, .9, .3], "actual_return": [.2, .4, .6], "return_units": True},
                        index=[1, 2, 3])
    right = pd.DataFrame({"prediction": [.3, .2], "actual_return": [.2, .6], "return_units": True}, index=[1, 3])
    common = evaluate_on(left, panel, "S9")
    assert common.index.equals(right.index)
    settings = config()
    settings["evaluation"]["min_securities"] = 2
    result = paired_delta(common, right, pd.Series(pd.Timestamp("2021-01-01"), index=panel.index), settings)
    assert result["paired_rows"] == 2 and result["delta"] > 1.99
    assert np.isclose(result["left_mae"], .2)


def test_annual_rim_evidence_matches_scope_period_and_publication(monkeypatch):
    from src.analysis import vqcm_baseline_rim_exclusion as audit

    annual = pd.Timestamp("2021-12-31")
    field = config()["rim"]["column"]
    cases = pd.DataFrame({
        "dt": pd.to_datetime(["2022-03-17", "2022-03-31", "2022-04-29"]),
        "market": "KOSPI", "code": "001", f"{field}_roe_receipt": "receipt",
        f"{field}_period_end": annual, "roe_amount_replay_matches": True,
        "accounting_scope": ["CFS", "CFS", "OFS"], "roe_numerator": 2e14,
    })
    facts = pd.DataFrame({
        "ticker": ["001"], "rcept_no": ["receipt"], "report_period_end": ["2021-12-31"],
        "fiscal_start": ["2021-01-01"], "start": ["2021-01-01"], "end": ["2021-12-31"],
        "amount": ["100000000000"], "precision_unit": ["1"], "available_date": ["2022-03-18"],
        "source": ["xbrl"], "source_check": ["xbrl_only"],
    })
    monkeypatch.setattr(audit, "sha256", lambda _: audit.AMOUNTS_SHA256)
    monkeypatch.setattr(audit.pd, "read_parquet", lambda *args, **kwargs: facts.copy())
    result, hashes = audit.verified_annual_discrepancies(cases, ROOT, config())
    assert result.dt.tolist() == [pd.Timestamp("2022-03-31")]
    assert result.confirmed_numerator_discrepancy.tolist() == [True]
    assert hashes[audit.AMOUNTS] == audit.AMOUNTS_SHA256
