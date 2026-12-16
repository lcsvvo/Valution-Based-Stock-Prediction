import numpy as np
import pandas as pd
import pytest

from src.analysis.relative_rim_validation.inputs import add_pit_legacy_versions, add_scoped_versions
from src.analysis.relative_rim_validation.peers import operating_vectors, value_month
from src.analysis.step38_recovery_diagnostics import quarterly_pit_coverage
from src.analysis.step38_full_local_recovery import extend_history
from src.preprocessing.quarterly_history_additions import version_rows


def _receipt(corp, quarter, scope, value, *, date=None, receipt=None, phase=0, verified=True, recovery=False):
    period = quarter.end_time.normalize() if quarter is not None else pd.NaT
    filed = pd.Timestamp(date) if date else period + pd.Timedelta(days=20)
    available = filed + pd.Timedelta(days=1)
    return {
        "corp_code": corp, "period_end": period, "ordering_end": period, "scope": scope,
        "fiscal_quarter": (quarter.quarter - 1 + phase) % 4 + 1 if quarter is not None else np.nan,
        "currency": "KRW", "version_verified": verified, "receipt_date": filed,
        "rcept_no": receipt or filed.strftime("%Y%m%d") + "000001",
        "available_on": available, "max_input_available_date": available,
        "operating_income_q": value, "revenue_q": value, "recovery_only": recovery,
        "history_source": "test",
    }


def _quarters(last="2023Q3"):
    return pd.period_range(end=last, periods=16, freq="Q-DEC")


def test_phase_two_fills_gaps_without_replacing_pit_amounts_or_window_end():
    issuer = "00000001"
    quarters = _quarters()
    base = [_receipt(issuer, quarter, "CFS", i + 10, recovery=True) for i, quarter in enumerate(quarters) if i != 1]
    base[-1]["recovery_only"] = False
    patch = [
        dict(_receipt(issuer, quarters[1], "CFS", 11), phase2_gap_fill=True),
        dict(_receipt(issuer, quarters[2], "CFS", 999, date="2023-11-10"), phase2_gap_fill=True),
        dict(_receipt(issuer, quarters[-1] + 1, "CFS", 999), phase2_gap_fill=True),
    ]
    sample = pd.DataFrame({"corp_code": [issuer], "scope": ["CFS"]})
    actual, detail = operating_vectors(pd.DataFrame([*base, *patch]), sample, pd.Timestamp("2024-01-31"),
                                       window_quarters=16, scoped_history=True, diagnostics=True)
    expected = operating_vectors(pd.DataFrame([*base, _receipt(issuer, quarters[1], "CFS", 11)]), sample,
                                 pd.Timestamp("2024-01-31"), window_quarters=16, scoped_history=True)
    np.testing.assert_array_equal(actual, expected)
    assert detail["operating_history_end"][0] == np.datetime64("2023-09-30")
    assert np.isfinite(actual).sum() == 12


def test_complete_scope_survives_unassigned_and_valueless_receipts():
    quarters = _quarters()
    rows = [_receipt("00000001", quarter, "OFS", i + 10, phase=1) for i, quarter in enumerate(quarters)]
    rows += [_receipt("00000001", quarter, "CFS", i + 10) for i, quarter in enumerate(quarters[1:])]
    rows += [
        _receipt("00000001", None, None, np.nan, date="2023-11-01", verified=False),
        _receipt("00000001", quarters[-1], "OFS", np.nan, date="2023-11-02", phase=1),
    ]
    cross = pd.DataFrame({"corp_code": ["00000001"], "scope": ["CFS"]})
    vectors, diagnostics = operating_vectors(
        pd.DataFrame(rows), cross, pd.Timestamp("2024-01-31"),
        window_quarters=16, scoped_history=True, diagnostics=True,
    )
    assert np.isfinite(vectors).sum() == 12
    assert diagnostics["operating_history_scope"].tolist() == ["OFS"]
    assert diagnostics["operating_cfs_valid_quarters"].tolist() == [15]
    assert diagnostics["operating_history_end"][0] == np.datetime64("2023-09-30")


@pytest.mark.parametrize("append", [add_scoped_versions, add_pit_legacy_versions])
def test_supplement_cannot_backdate_a_missing_amount(append):
    quarter = pd.Period("2023Q2", freq="Q-DEC")
    row = _receipt("00000001", quarter, "CFS", np.nan)
    later = {
        **row, "operating_income_q": 21.0, "available_on": pd.Timestamp("2023-09-01"),
        "max_input_available_date": pd.Timestamp("2023-09-01"),
    }
    history = append(pd.DataFrame([row]), pd.DataFrame([later]), "late_evidence")
    assert history.loc[history.available_on.lt("2023-09-01"), "operating_income_q"].isna().all()
    assert history.loc[history.operating_income_q.notna(), "available_on"].item() == pd.Timestamp("2023-09-01")


def test_peer_history_windows_require_the_same_actual_endpoint():
    day = pd.Timestamp("2024-01-31")
    companies = [f"{i:08d}" for i in range(1, 8)]
    rows = []
    for code in companies:
        last = "2023Q4" if code == companies[-1] else "2023Q3"
        rows.extend(_receipt(code, quarter, "CFS", (i + 5) ** 2) for i, quarter in enumerate(_quarters(last)))
    cross = pd.DataFrame({
        "dt": day, "corp_code": companies, "code": companies, "scope": "CFS", "market": "KOSPI",
        "taxonomy_version": "KOSPI_v1", "industry_raw": "industry", "industry_timing_ok": True,
        "roe": [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, np.nan], "revenue_yoy": 0.2, "debt_to_equity": 1.5,
        "close": np.arange(100.0, 107.0), "bps_krw": 80.0,
    })
    settings = {"min_common_yoy": 12, "top_peers": 10, "min_peers": 5, "financial_rank_weight": 0.5}
    kwargs = dict(window_quarters=16, scoped_history=True, history_diagnostics=True)
    result, _ = value_month(cross, pd.DataFrame(rows), settings, keep_peers=False, **kwargs)
    detailed, _ = value_month(cross, pd.DataFrame(rows), settings, **kwargs)
    pd.testing.assert_frame_equal(result, detailed, check_exact=True)
    assert result["operating_yoy_observations"].tolist() == [12] * 7
    assert result["operating_peer_history_candidates"].tolist() == [5] * 6 + [0]
    assert result["relval_synchrony_reason"].tolist() == ["computed"] * 6 + ["peers_below_minimum"]


def test_recovery_yields_to_direct_amount_when_both_are_available():
    quarters = _quarters()
    rows = [_receipt("00000001", quarter, "CFS", i + 10) for i, quarter in enumerate(quarters)]
    comparative = _receipt("00000001", quarters[5], "CFS", 170, date="2023-10-22", recovery=True)
    corrected = _receipt("00000001", quarters[-1], "CFS", 70, date="2023-10-23")
    cross = pd.DataFrame({"corp_code": ["00000001"], "scope": ["CFS"]})
    day = pd.Timestamp("2024-01-31")
    expected = operating_vectors(pd.DataFrame([*rows, corrected]), cross, day, window_quarters=16,
                                 scoped_history=True)
    actual = operating_vectors(pd.DataFrame([*rows, comparative, corrected]), cross, day, window_quarters=16,
                               scoped_history=True)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0, -1] == pytest.approx(2 * (70 - 21) / (70 + 21))


def test_current_cumulative_difference_can_set_the_filing_period():
    corp = "00000001"
    quarters = _quarters("2023Q4")
    rows = [_receipt(corp, quarter, "CFS", i + 10) for i, quarter in enumerate(quarters[:-1])]
    row = _receipt(corp, quarters[-1], "CFS", 25, recovery=True)
    cross = pd.DataFrame({"corp_code": [corp], "scope": ["CFS"]})
    for comparative, expected in ((False, "2023-12-31"), (True, "2023-09-30")):
        history = pd.DataFrame([*rows, {**row, "is_comparative": comparative}])
        _, details = operating_vectors(history, cross, pd.Timestamp("2024-01-31"),
                                       window_quarters=16, scoped_history=True, diagnostics=True)
        assert details["operating_history_end"][0] == np.datetime64(expected)


def test_recovery_expires_on_the_next_contradicting_receipt_availability():
    quarters = _quarters()
    missing = quarters[3]
    rows = [_receipt("00000001", quarter, "CFS", i + 10)
            for i, quarter in enumerate(quarters) if quarter != missing]
    supplementary = _receipt("00000001", missing, "CFS", 13, date="2023-11-02", recovery=True)
    supplementary["invalid_from"] = pd.Timestamp("2023-12-29")
    history = pd.DataFrame([*rows, supplementary])
    cross = pd.DataFrame({"corp_code": ["00000001"], "scope": ["CFS"]})
    before = operating_vectors(history, cross, pd.Timestamp("2023-12-28"), window_quarters=16, scoped_history=True)
    after = operating_vectors(history, cross, pd.Timestamp("2023-12-29"), window_quarters=16, scoped_history=True)
    assert np.isfinite(before).sum() == 12
    assert np.isfinite(after).sum() == 11


def test_overlapping_scope_histories_do_not_count_as_sixteen_quarters():
    corp = "00000001"
    quarters = _quarters()[-8:]
    history = pd.DataFrame([_receipt(corp, quarter, scope, 10 + i)
                            for scope in ("CFS", "OFS") for i, quarter in enumerate(quarters)])
    cross = pd.DataFrame({"corp_code": [corp], "scope": ["CFS"]})
    _, details = operating_vectors(history, cross, pd.Timestamp("2024-01-31"), window_quarters=16,
                                   scoped_history=True, diagnostics=True)
    assert details["operating_union_valid_quarters"].tolist() == [8]
    assert details["operating_history_reason"].tolist() == ["quarterly_history_incomplete"]


def test_team_adapter_preserves_receipt_ids_and_same_day_scopes(tmp_path):
    corp = "00000001"
    quarter = pd.Period("2023Q2", freq="Q-DEC")
    cfs = _receipt(corp, quarter, "CFS", 12)
    ofs = _receipt(corp, quarter, "OFS", 8)
    rows = pd.DataFrame([{
        **row, "metric": "operating_income_q", "amount_krw": row["operating_income_q"],
        "max_input_available_on": row["max_input_available_date"], "source": "quarterly_collector",
    } for row in (cfs, ofs)])
    path = tmp_path / "supplement.parquet"
    rows.to_parquet(path, index=False)
    versions = version_rows(path, scoped_history=True)
    assert versions.set_index("scope").operating_income_q.to_dict() == {"CFS": 12, "OFS": 8}
    assert versions.rcept_no.tolist() == [cfs["rcept_no"], ofs["rcept_no"]]
    assert version_rows(path).scope.tolist() == ["CFS"]


def test_latest_printed_comparative_supersedes_older_original_only_from_its_availability():
    quarters = _quarters()
    rows = [_receipt("00000001", quarter, "CFS", i + 10) for i, quarter in enumerate(quarters)]
    restated = dict(_receipt("00000001", quarters[5], "CFS", 170, date="2023-10-22", recovery=True),
                    history_source="document_comparative_direct", invalid_from=pd.Timestamp("2024-06-01"))
    derived = dict(_receipt("00000001", quarters[5], "CFS", 500, date="2023-10-25", recovery=True),
                   history_source="document_comparative_cumulative_difference", prior_rcept_no="1")
    cross = pd.DataFrame({"corp_code": ["00000001"], "scope": ["CFS"]})
    run = lambda day, policy, extra=(): operating_vectors(
        pd.DataFrame([*rows, restated, derived, *extra]), cross, pd.Timestamp(day), window_quarters=16,
        scoped_history=True, version_policy=policy)
    base = run("2023-10-20", "direct_first")
    np.testing.assert_array_equal(run("2023-10-20", "latest_printed"), base)  # before availability
    later = run("2024-01-31", "latest_printed")
    default = run("2024-01-31", "direct_first")
    assert not np.array_equal(later, default, equal_nan=True)  # printed 170 replaces the original, 500 never wins
    assert np.isfinite(run("2024-06-02", "latest_printed")).sum() == 12  # invalid_from drops the comparative, original returns


def test_derived_amount_never_supersedes_printed_one():
    quarters = _quarters()
    rows = [_receipt("00000001", quarter, "CFS", i + 10) for i, quarter in enumerate(quarters)]
    derived = dict(_receipt("00000001", quarters[5], "CFS", 500, date="2023-10-25", recovery=True),
                   operating_income_method="comparative_cumulative_difference")
    cross = pd.DataFrame({"corp_code": ["00000001"], "scope": ["CFS"]})
    day = pd.Timestamp("2024-01-31")
    kwargs = dict(window_quarters=16, scoped_history=True, version_policy="latest_printed")
    np.testing.assert_array_equal(operating_vectors(pd.DataFrame([*rows, derived]), cross, day, **kwargs),
                                  operating_vectors(pd.DataFrame(rows), cross, day, **kwargs))


def test_integrated_history_uses_verified_printed_comparative_at_its_pit_date():
    corp = "00000001"
    quarters = _quarters()
    original = [_receipt(corp, quarter, "CFS", i + 10) for i, quarter in enumerate(quarters)]
    restated = dict(
        _receipt(corp, quarters[7], "CFS", 170, date="2023-10-24", recovery=True),
        is_comparative=True, operating_income_method="comparative_direct",
        source_period_end=quarters[-1].end_time.normalize(), invalid_from=pd.Timestamp("2024-06-03"),
        revenue_q=np.nan,
    )
    derived = dict(
        _receipt(corp, quarters[7], "CFS", 500, date="2023-10-25", recovery=True),
        is_comparative=True, operating_income_method="comparative_cumulative_difference", revenue_q=np.nan,
    )
    same_receipt_conflict = dict(original[7], operating_income_q=999, operating_income_method="direct",
                                 revenue_q=np.nan)
    later_period = dict(_receipt(corp, quarters[-1] + 1, "CFS", 80, date="2024-01-22"),
                        operating_income_method="direct", revenue_q=np.nan)
    evidence = pd.DataFrame([restated, derived, same_receipt_conflict, later_period])
    history, _, _ = extend_history(pd.DataFrame(original), [("replayed_originals", evidence)])
    admitted = history.iloc[len(original):]
    assert admitted.loc[admitted.rcept_no.eq(restated["rcept_no"]), "phase2_gap_fill"].item()
    assert not admitted.rcept_no.eq(same_receipt_conflict["rcept_no"]).any()

    sample = pd.DataFrame({"corp_code": [corp], "scope": ["CFS"]})

    def growth(day, policy):
        values, details = operating_vectors(history, sample, pd.Timestamp(day), window_quarters=16,
                                            scoped_history=True, diagnostics=True, version_policy=policy)
        assert details["operating_history_end"][0] == np.datetime64("2023-09-30")
        assert np.isfinite(values).sum() == 12
        return values[0, 3]

    original_growth = 2 * (17 - 13) / (17 + 13)
    restated_growth = 2 * (170 - 13) / (170 + 13)
    assert growth("2023-10-24", "latest_printed") == pytest.approx(original_growth)
    assert growth("2023-10-25", "latest_printed") == pytest.approx(restated_growth)
    assert growth("2024-01-31", "latest_printed") == pytest.approx(restated_growth)
    assert growth("2024-01-31", "direct_first") == pytest.approx(original_growth)
    assert growth("2024-06-03", "latest_printed") == pytest.approx(original_growth)


def test_quarter_coverage_uses_fiscal_year_end_and_preserves_unclassified_denominators():
    corp = "00000001"
    quarters = _quarters("2016Q3")
    history = pd.DataFrame([_receipt(corp, quarter, "CFS", i + 10, phase=3)
                            for i, quarter in enumerate(quarters)])
    sample = pd.DataFrame({"dt": pd.Timestamp("2017-01-31"), "corp_code": [corp, corp, "00000002", None]})
    coverage = quarterly_pit_coverage(history, sample)
    totals = coverage.groupby(["period_basis", "scope"])["needed_slots"].sum()
    assert totals.to_dict() == {("calendar", "either"): 64, ("fiscal", "CFS"): 64, ("fiscal", "OFS"): 64}
    fiscal_cfs = coverage.loc[coverage.scope.eq("CFS")]
    assert fiscal_cfs.loc[fiscal_cfs.year.eq(2017) & fiscal_cfs.quarter.eq(2), "usable_slots"].item() == 2
    assert fiscal_cfs.loc[fiscal_cfs.status.eq("unverified_anchor"), "needed_slots"].item() == 16
    assert fiscal_cfs.loc[fiscal_cfs.status.eq("unlinked_issuer"), "needed_slots"].item() == 16
    fiscal_ofs = coverage.loc[coverage.scope.eq("OFS") & coverage.status.eq("unknown_fiscal_phase")]
    assert fiscal_ofs.year.isna().all()
    assert fiscal_ofs.needed_slots.item() == 32
    assert fiscal_ofs.usable_slots.item() == 0
