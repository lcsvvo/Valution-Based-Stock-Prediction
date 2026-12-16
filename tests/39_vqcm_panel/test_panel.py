from types import SimpleNamespace

import pandas as pd

from src.preprocessing.vqcm_panel import LABEL_KEY, fnguide_reference, join_variable, labels


def security_months():
    return pd.DataFrame({
        "dt": pd.to_datetime(["2020-01-31"] * 2),
        "market": ["KOSPI", "KOSPI"],
        "code": ["FIX001", "FIX002"],
        "isin": ["FIXTURE-A", "FIXTURE-B"],
        "listing_date": pd.to_datetime(["2012-01-02", "2015-07-03"]),
        "spell": ["spell-1", "spell-2"],
    })


def test_ambiguous_variable_does_not_block_unique_variable():
    panel = security_months()
    source = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    source["duplicate"] = [1.0, 2.0, 3.0]
    source["unique"] = [4.0, 5.0, None]
    assert join_variable(panel, source, "duplicate")[1] == "join_key_not_one_to_one"
    joined, reason = join_variable(panel, source, "unique")
    assert reason is None
    assert joined.unique.tolist() == [4.0, 5.0]


def test_labels_preserve_delisting_scenario_and_require_matching_spell(tmp_path):
    panel = security_months()
    raw = panel[LABEL_KEY].assign(
        horizon=60,
        label_status="confirmed_delisting_distress",
        label_end=pd.Timestamp("2020-05-06"),
        value_date=pd.NaT,
        market_adjusted_return_assumed_25pct=-0.75,
    )
    raw.loc[1, "spell"] = "other-spell"
    path = tmp_path / "labels.parquet"
    raw.to_parquet(path, index=False)
    audit = []
    output, outcomes = labels(panel, SimpleNamespace(find=lambda _: path), audit)
    scenario = "label_h60_market_adjusted_return_assumed_25pct"
    assert output.loc[0, "label_h60_label_status"] == "confirmed_delisting_distress"
    assert output.loc[0, scenario] == -0.75
    assert output.loc[0, f"{scenario}_available_on"] == pd.Timestamp("2020-05-06")
    assert pd.isna(output.loc[1, scenario])
    assert scenario in outcomes


def test_fnguide_reference_adds_only_price_matched_positive_values(tmp_path):
    panel = security_months().assign(
        close=[1000.0, 2000.0], v_pbr_krx=[None, None], v_pbr_krx_src=pd.NA,
        v_pbr_krx_available_on=pd.NaT,
    )
    professor = pd.DataFrame({
        "거래일": panel.dt,
        "시장": panel.market,
        "종목코드": panel.code,
        "종가(원)": [1000.0, 1999.0],
        "PBR(배)": [1.5, 2.0],
    })
    path = tmp_path / "daily.parquet"
    professor.to_parquet(path, index=False)
    fnguide_reference(panel, SimpleNamespace(find=lambda _: path), [])
    assert panel.v_pbr_krx.isna().all()
    assert panel.pbr_krx_fnguide_reference.iloc[0] == 1.5
    assert panel.pbr_krx_fnguide_reference_src.iloc[0] == "FnGuide.data/raw/daily.parquet.PBR"
    assert panel.pbr_krx_fnguide_reference_available_on.isna().all()
    assert pd.isna(panel.pbr_krx_fnguide_reference.iloc[1])
