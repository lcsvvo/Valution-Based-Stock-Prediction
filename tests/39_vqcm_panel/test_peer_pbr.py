import numpy as np
import pandas as pd

from src.analysis.relative_rim_validation.peers import value_month


def test_vector_peer_detail_uses_observed_krx_pbr():
    day = pd.Timestamp("2020-01-31")
    cross = pd.DataFrame(dict(
        dt=[day] * 4, market=["KOSPI"] * 4, code=["000001", "000002", "000003", "000004"],
        taxonomy_version=["v1"] * 4, industry_raw=["A"] * 4, industry_timing_ok=[True] * 4,
        bps_krw=[100., 100., 100., np.nan], close=[100., 100., 100., 100.],
        pbr_for_peers=[2., 3., np.nan, 7.], roe=[1., 2., 3., 4.],
        revenue_yoy=[1., 2., 3., 4.], debt_to_equity=[1., 2., 3., 4.],
    ))
    settings = dict(min_peers=2, top_peers=10, min_common_yoy=12, financial_rank_weight=.5)
    vector, selected = value_month(cross, None, settings, keep_peers=False, vector_peer_details=True)
    legacy, _ = value_month(cross, None, settings, keep_peers=True, collect_peers=False)
    pd.testing.assert_frame_equal(vector, legacy, check_exact=True)
    industry = selected.loc[selected.code.eq("000001") & selected.model.eq("industry")]
    assert industry.peer_pbr.tolist() == [3., 7.]
    assert industry.peer_rank.tolist() == [1, 2]
    assert vector.relval_industry_fair_price.iloc[0] == 500.
    assert pd.isna(vector.relval_industry_fair_price.iloc[2])
