"""Point-in-time earnings synchrony for the 2014–2023 development period."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.priority_eda import _pair_correlations


PIT_DIR = Path("data/processed/18_price_financial_pit")
ANCHOR_YEARS = range(2020, 2024)
WINDOWS = (12, 16, 20)
MIN_SHARED_QUARTERS = min(WINDOWS)
METRICS = ("revenue_q", "operating_income_q")
SCOPES = {"CFS": 1, "OFS": 2}
VERSION_KEYS = ["corp_code", "ordering_end"]
VERSION_COLUMNS = [
    *VERSION_KEYS, "period_end", "fiscal_quarter", "receipt_date", "available_on", "version_verified",
    "max_input_available_date", "scope", "currency", *METRICS,
]


def _anchor_universe(path):
    day = pd.read_parquet(path, columns=["dt"])["dt"].max()
    columns = [
        "corp_code", "price_signal_eligible", "issuer_link_confirmed_asof",
        "issuer_available_on", "common_sector", "industry_date", "industry_available_date",
        "industry_publication_verified", "taxonomy_version", "market",
    ]
    rows = pd.read_parquet(path, columns=columns, filters=[("dt", "==", day)])
    sample = rows.loc[
        rows["price_signal_eligible"] & rows["issuer_link_confirmed_asof"]
        & rows["corp_code"].notna() & rows["issuer_available_on"].le(day)
    ].copy()
    historical_map = (
        sample["taxonomy_version"].eq(sample["market"] + "_v1")
        & sample["industry_date"].lt(sample["industry_available_date"])
        & sample["industry_available_date"].le(day)
    )
    sample["sector"] = sample["common_sector"].where(historical_map)
    sample["sector_verified"] = sample["sector"].where(sample["industry_publication_verified"].eq(True))
    sectors = sample.groupby("corp_code")[["sector", "sector_verified"]]
    labels = sectors.first().where(sectors.nunique().eq(1))
    labels["sector_verified"] = labels["sector_verified"].where(labels["sector_verified"].eq(labels["sector"]))
    return day, labels


def _latest_calendar_quarters(versions, issuers, anchor, quarters):
    candidates = versions.loc[versions["corp_code"].isin(issuers) & versions["available_on"].le(anchor)]
    # An unassigned receipt cannot prove that the issuer's history is complete.
    unknown_issuers = candidates.loc[candidates["ordering_end"].isna(), "corp_code"]
    candidates = candidates.loc[
        ~candidates["corp_code"].isin(unknown_issuers)
        & candidates["ordering_end"].between(quarters[0].start_time, quarters[-1].end_time)
    ]
    # Rank on the reported ordering period before applying any validity tests.
    latest_day = candidates.groupby(VERSION_KEYS)["available_on"].transform("max")
    latest = candidates.loc[candidates["available_on"].eq(latest_day)].copy()
    usable = (
        ~latest.duplicated(VERSION_KEYS, keep=False) & latest["version_verified"]
        & latest["period_end"].eq(latest["ordering_end"])
        & latest["fiscal_quarter"].eq(latest["period_end"].dt.quarter)
        & latest["period_end"].dt.is_quarter_end
        & latest["period_end"].lt(latest["receipt_date"])
        & latest["receipt_date"].lt(latest["available_on"])
        & latest["max_input_available_date"].le(latest["available_on"])
        & latest["currency"].eq("KRW") & latest["scope"].isin(SCOPES)
    )
    result = latest.loc[usable].copy()
    result["quarter"] = result["period_end"].dt.to_period("Q-DEC")
    return result


def verified_period_versions(versions):
    """Receipt and report-period evidence, independent of account availability."""
    receipt = versions["rcept_no"].astype("string")
    return (
        versions["version_verified"].eq(True).fillna(False)
        & receipt.str.fullmatch(r"[0-9]{14}").fillna(False)
        & receipt.str[:8].eq(versions["receipt_date"].dt.strftime("%Y%m%d")).fillna(False)
        & versions["period_end"].eq(versions["ordering_end"])
        & versions["period_end"].lt(versions["receipt_date"])
        & versions["receipt_date"].lt(versions["available_on"])
        & versions["fiscal_quarter"].isin([1, 2, 3, 4])
    )


VERSION_POLICIES = ("direct_first", "latest_printed")
PROVENANCE_COLUMNS = ("history_source", "operating_income_method", "revenue_method", "prior_rcept_no")


def derived_amount(frame, field):
    """True where the amount came from differencing instead of a printed cell (annual minus 9M, YTD minus YTD)."""
    method = frame.get({"operating_income_q": "operating_income_method", "revenue_q": "revenue_method"}.get(field, ""))
    source = frame.get("history_source")
    derived = pd.Series(False, index=frame.index)
    for text in (method, source):
        if text is not None:
            derived |= text.astype("string").str.contains("difference|^interval_", regex=True).fillna(False).to_numpy()
    prior = frame.get("prior_rcept_no")
    if prior is not None:
        derived |= prior.notna().to_numpy()
    return derived


def scoped_calendar_versions(versions, issuers, as_of, last_completed, field, version_policy="direct_first"):
    """Select verified account vintages independently within each issuer and scope.

    direct_first keeps non-recovery rows before the newest date. latest_printed ranks printed amounts (originals and
    printed comparatives) above differenced ones and takes the newest printed vintage, so restated comparatives
    supersede older originals from their own availability date.
    """
    if version_policy not in VERSION_POLICIES:
        raise ValueError(f"Unknown version_policy {version_policy!r}")
    columns = [*VERSION_COLUMNS, "rcept_no", "recovery_only", "is_comparative", "invalid_from", "phase2_gap_fill",
               *PROVENANCE_COLUMNS]
    known = versions[[column for column in columns if column in versions]].loc[
        versions["corp_code"].isin(issuers)
        & versions["available_on"].le(as_of)
        & versions["period_end"].le(last_completed.end_time)
    ]
    known = known.loc[verified_period_versions(known)]
    recovery = known.get("recovery_only", pd.Series(False, index=known.index)).eq(True).fillna(False)
    # A current filing establishes its actual period even if its quarter value came from subtraction.
    comparative = known.get("is_comparative", recovery)
    comparative = comparative.where(comparative.notna(), recovery)
    gap_fill = known.get("phase2_gap_fill", pd.Series(False, index=known.index)).eq(True).fillna(False)
    anchors = known.loc[comparative.eq(False) & ~gap_fill].groupby("corp_code", observed=True)["period_end"].max().reindex(issuers)
    invalid_from = known.get("invalid_from", pd.Series(pd.NaT, index=known.index, dtype="datetime64[ns]"))
    candidates = known.loc[
        known["period_end"].dt.is_quarter_end
        & known["max_input_available_date"].le(known["available_on"])
        & known["currency"].eq("KRW")
        & known["scope"].isin(SCOPES)
        & np.isfinite(known[field].astype(float))
        & (invalid_from.isna() | invalid_from.gt(as_of))
    ].copy()
    keys = ["corp_code", "period_end", "scope"]
    latest_printed = version_policy == "latest_printed"
    if latest_printed:
        candidates["_recovery"] = derived_amount(candidates, field).to_numpy()
    if "phase2_gap_fill" in candidates:
        patch = candidates.phase2_gap_fill.eq(True).fillna(False)
        incumbent = pd.MultiIndex.from_frame(candidates.loc[~patch, keys])
        blocked = patch & pd.MultiIndex.from_frame(candidates[keys]).isin(incumbent)
        if latest_printed:
            method = candidates.get({"operating_income_q": "operating_income_method", "revenue_q": "revenue_method"}[field],
                                    pd.Series(pd.NA, index=candidates.index))
            printed = method.isin(["direct", "comparative_direct"]) & ~candidates["_recovery"]
            blocked &= ~printed
        candidates = candidates.loc[~blocked].copy()
    if not latest_printed:
        candidates["_recovery"] = recovery.loc[candidates.index].to_numpy()
    prefer_direct = candidates.groupby(keys, sort=False, observed=True)["_recovery"].transform("min")
    candidates = candidates.loc[candidates["_recovery"].eq(prefer_direct)]
    for date in ("available_on", "receipt_date"):
        newest = candidates.groupby(keys, sort=False, observed=True)[date].transform("max")
        candidates = candidates.loc[candidates[date].eq(newest)]
    # Reject disagreement on the same latest publication date within a scope while keeping exact echoes.
    candidates = candidates.drop_duplicates([*keys, field, "fiscal_quarter"])
    result = candidates.drop_duplicates(keys, keep=False).copy()
    result["quarter"] = result["period_end"].dt.to_period("Q-DEC")
    return result, anchors


def _quarter_matrix(rows, field, issuers, quarters):
    return rows.pivot(index="corp_code", columns="quarter", values=field).reindex(
        index=issuers, columns=quarters,
    )


def _symmetric_yoy(values, scopes):
    """Scale same-scope YoY changes by mean absolute endpoint size and keep zero-to-zero at zero."""
    current, previous = values[:, 4:], values[:, :-4]
    same_scope = (scopes[:, 4:] > 0) & (scopes[:, 4:] == scopes[:, :-4])
    comparable = np.isfinite(current) & np.isfinite(previous) & same_scope
    scale = (np.abs(current) + np.abs(previous)) / 2
    growth = np.full(current.shape, np.nan)
    growth[comparable & (scale == 0)] = 0
    return np.divide(current - previous, scale, out=growth, where=comparable & (scale > 0))


def _group_correlations(growth, members, width):
    """Use only quarters observed for both issuers and at least twelve matched changes."""
    values = growth[members, -width:]
    positions = np.triu_indices(len(members), k=1)
    available = np.isfinite(values)
    mask = available.astype(float)
    counts = (mask @ mask.T)[positions].astype("int16")
    corr = _pair_correlations(values, available, positions, counts)
    corr[counts < MIN_SHARED_QUARTERS] = np.nan
    left, right = (members[pos] for pos in positions)
    keys = left * len(growth) + right
    return keys, left, right, corr, counts


def _correlation_summaries(rows, context, correlations, selection):
    sample = correlations[selection & np.isfinite(correlations)]
    eligible_pairs = int(selection.sum())
    rows.append({**context, "check": "defined_pairs", "numerator": len(sample), "denominator": eligible_pairs,
                 "estimate": len(sample) / eligible_pairs if eligible_pairs else np.nan})
    quantiles = np.quantile(sample, [0.10, 0.50, 0.90]) if len(sample) else [np.nan] * 3
    for check, value in zip(("p10_pearson", "median_pearson", "p90_pearson"), quantiles):
        rows.append({**context, "check": check, "denominator": len(sample), "estimate": value})
    positive = int((sample > 0).sum())
    rows.append({**context, "check": "positive_pearson_share", "numerator": positive, "denominator": len(sample),
                 "estimate": positive / len(sample) if len(sample) else np.nan})


def _rank_summaries(rows, context, results, identical, quarters):
    # Distributions on each native window have different possible pairs. The intersection
    # holds issuer pair and the latest report quarter fixed while the window length varies.
    common = pd.concat(results, axis=1, join="inner").dropna()
    if len(common) < 2:
        correlations = pd.DataFrame(np.nan, index=WINDOWS, columns=WINDOWS)
    else:
        correlations = common.rank().corr()
    for width in WINDOWS:
        nested_values = common[width].to_numpy()
        shared_values = identical[width].reindex(common.index).to_numpy()
        for cohort, values, number in (
            ("common_20q_pairs", nested_values, width),
            ("identical_calendar_12q", shared_values, MIN_SHARED_QUARTERS),
        ):
            _correlation_summaries(rows, {**context, "cohort": cohort, "window_quarters": width,
                                          "shared_quarter_min": number, "window_start_quarter": str(quarters[-number])},
                                   values, np.ones(len(values), dtype=bool))
    for shorter, longer in ((12, 16), (12, 20), (16, 20)):
        rows.append({**context, "cohort": "common_20q_pairs", "check": "spearman_on_common_pairs", "window_quarters": shorter,
                     "window_start_quarter": str(quarters[-shorter]),
                     "reference_window_quarters": longer, "denominator": len(common),
                     "estimate": correlations.loc[shorter, longer]})
        first = identical[shorter].reindex(common.index).to_numpy()
        second = identical[longer].reindex(common.index).to_numpy()
        matches = int(np.isclose(first, second, rtol=1e-10, atol=1e-12).sum())
        rows.append({**context, "cohort": "identical_calendar_12q", "check": "identical_calendar_pearson_agreement",
                     "window_quarters": shorter, "reference_window_quarters": longer,
                     "shared_quarter_min": MIN_SHARED_QUARTERS, "window_start_quarter": str(quarters[-MIN_SHARED_QUARTERS]),
                     "numerator": matches, "denominator": len(common),
                     "estimate": matches / len(common) if len(common) else np.nan})


def _sensitivity_summaries(rows, context, correlation, counts, selection, original=None):
    _correlation_summaries(rows, context, correlation, selection)
    defined = selection & np.isfinite(correlation)
    rows.append({**context, "check": "median_shared_quarters", "denominator": int(defined.sum()),
                 "estimate": np.median(counts[defined]) if defined.any() else np.nan})
    if original is not None:
        matched = defined & np.isfinite(original)
        difference = np.abs(correlation[matched] - original[matched])
        rows.append({**context, "check": "median_absolute_change_from_full_window", "denominator": len(difference),
                     "estimate": np.median(difference) if len(difference) else np.nan})


def _industry_groups(sector, verified, left, right):
    both_mapped = (sector[left] != "") & (sector[right] != "")
    both_verified = (verified[left] != "") & (verified[right] != "")
    return {
        "all": np.ones(len(left), dtype=bool),
        "same_sector_verified": both_verified & (verified[left] == verified[right]),
        "different_sector_verified": both_verified & (verified[left] != verified[right]),
        "same_sector_snapshot": both_mapped & ~both_verified & (sector[left] == sector[right]),
        "different_sector_snapshot": both_mapped & ~both_verified & (sector[left] != sector[right]),
        "sector_unmapped": ~both_mapped,
    }


def summarize_earnings_synchrony(root: Path) -> pd.DataFrame:
    """Aggregate native and matched-cohort windows, anchored at each year's last trading day."""
    pit = root / PIT_DIR
    versions = pd.read_parquet(pit / "issuer_quarter_versions.parquet", columns=VERSION_COLUMNS)
    summaries = []
    for year in ANCHOR_YEARS:
        anchor, universe = _anchor_universe(pit / "price_financial.parquet" / f"{year}.parquet")
        period_end = pd.Period(f"{year}Q3", freq="Q-DEC")
        quarters = pd.period_range(end=period_end, periods=max(WINDOWS) + 4, freq="Q-DEC")
        issuers = universe.index
        history = _latest_calendar_quarters(versions, issuers, anchor, quarters)
        scope_labels = _quarter_matrix(history, "scope", issuers, quarters)
        conditions = [scope_labels.eq(label).fillna(False).to_numpy(dtype=bool) for label in SCOPES]
        scope = np.select(conditions, list(SCOPES.values()), default=0)
        levels = {field: _quarter_matrix(history, field, issuers, quarters).to_numpy(dtype=float) for field in METRICS}
        growth = {field: _symmetric_yoy(array, scope) for field, array in levels.items()}
        sector, verified_sector = (universe[col].fillna("").to_numpy(dtype=str) for col in universe)
        base = {"anchor_date": anchor.date(), "last_earnings_quarter": str(period_end)}
        coverage = {**base, "scope_policy": "as_of_universe", "scope": "all", "peer_group": "all", "metric": "joint"}
        for check, numerator in (("mapped_sector_issuers", np.count_nonzero(sector != "")),
                                 ("publication_verified_sector_issuers", np.count_nonzero(verified_sector != ""))):
            summaries.append({**coverage, "check": check, "numerator": numerator, "denominator": len(issuers),
                              "estimate": numerator / len(issuers) if len(issuers) else np.nan})

        rank_results = {(name, field): {} for name in SCOPES for field in METRICS}
        identical_results = {(name, field): {} for name in SCOPES for field in METRICS}
        for width in WINDOWS:
            window = {**base, "window_quarters": width, "window_start_quarter": str(quarters[-width])}
            scope_window = scope[:, -(width + 4):]
            known_quarter = scope_window > 0
            known_scope = known_quarter.all(axis=1)
            same_scope = {name: (scope_window == code).all(axis=1) for name, code in SCOPES.items()}
            stable = np.logical_or.reduce(list(same_scope.values()))
            available = {field: np.isfinite(array[:, -(width + 4):]) for field, array in levels.items()}
            complete = {field: mask.all(axis=1) for field, mask in available.items()}
            complete["joint"] = np.logical_and.reduce(list(complete.values()))

            coverage = {**window, "scope_policy": "as_of_coverage", "scope": "all", "peer_group": "all"}
            missing_scope = int((~known_quarter).sum())
            summaries.append({**coverage, "check": "quarter_levels_without_usable_scope", "metric": "joint",
                              "numerator": missing_scope, "denominator": known_quarter.size,
                              "estimate": missing_scope / known_quarter.size if known_quarter.size else np.nan})
            known_count = int(known_quarter.sum())
            for field, valid in available.items():
                missing = int((known_quarter & ~valid).sum())
                summaries.append({**coverage, "check": "quarter_levels_missing_with_usable_scope", "metric": field,
                                  "numerator": missing, "denominator": known_count,
                                  "estimate": missing / known_count if known_count else np.nan})

            for field, valid in complete.items():
                for name, mask in {"all": stable, "CFS": same_scope["CFS"], "OFS": same_scope["OFS"],
                                   "switch": known_scope & ~stable}.items():
                    count = int(np.count_nonzero(valid & mask))
                    policy = "switch_diagnostic" if name == "switch" else "fixed_scope"
                    summaries.append({**window, "check": "contiguous_issuers", "scope_policy": policy, "scope": name,
                                      "peer_group": "all", "metric": field, "numerator": count,
                                      "denominator": len(issuers), "estimate": count / len(issuers) if len(issuers) else np.nan})

            # Compare identical sequences in the diagnostic, including the YoY base periods.
            switched = np.flatnonzero(known_scope & ~stable & complete["joint"])
            sequences = {}
            for issuer in switched:
                sequences.setdefault(tuple(scope_window[issuer]), []).append(issuer)
            crossing = (scope_window[switched, 4:] != scope_window[switched, :-4])
            crossing_count = int(crossing.sum())
            summaries.append({**window, "scope_policy": "switch_diagnostic", "scope": "matched_sequence",
                              "metric": "joint", "peer_group": "all", "check": "cross_scope_yoy_excluded",
                              "numerator": crossing_count, "denominator": crossing.size,
                              "estimate": crossing_count / crossing.size if crossing.size else np.nan})

            for field, changes in growth.items():
                current_all, prior_all = levels[field][:, 4:], levels[field][:, :-4]
                endpoints = {
                    "negative": (current_all < 0) | (prior_all < 0),
                    "zero": (current_all == 0) | (prior_all == 0),
                }
                for name, scope_match in same_scope.items():
                    context = {**window, "scope_policy": "fixed_scope", "metric": field, "scope": name,
                               "cohort": "window_complete", "shared_quarter_min": width}
                    members = np.flatnonzero(scope_match & complete["joint"])
                    keys, left, right, correlation, _ = _group_correlations(changes, members, width)
                    groups = _industry_groups(sector, verified_sector, left, right)
                    for peer_group, selection in groups.items():
                        _correlation_summaries(summaries, {**context, "peer_group": peer_group}, correlation, selection)
                    rank_results[name, field][width] = pd.Series(correlation, index=keys)
                    _, _, _, common_calendar, _ = _group_correlations(changes, members, MIN_SHARED_QUARTERS)
                    identical_results[name, field][width] = pd.Series(common_calendar, index=keys)

                    for endpoint, mask in endpoints.items():
                        affected = mask[members, -width:]
                        count = int(affected.sum())
                        summaries.append({**context, "check": f"{endpoint}_endpoint_changes", "peer_group": "all",
                                          "numerator": count, "denominator": affected.size,
                                          "estimate": count / affected.size if affected.size else np.nan})
                        _, _, _, altered, counts = _group_correlations(np.where(mask, np.nan, changes), members, width)
                        _sensitivity_summaries(summaries, {**context, "peer_group": "all",
                            "sensitivity": f"omit_{endpoint}_endpoint_quarters", "shared_quarter_min": MIN_SHARED_QUARTERS},
                            altered, counts, np.isfinite(correlation), original=correlation)

                    metric_members = np.flatnonzero(scope_match)
                    _, _, _, metric_corr, metric_counts = _group_correlations(changes, metric_members, width)
                    for variant, selection in (
                        ("metric_only_complete", metric_counts == width),
                        ("metric_only_partial", (metric_counts >= MIN_SHARED_QUARTERS) & (metric_counts < width)),
                    ):
                        _sensitivity_summaries(summaries, {**context, "peer_group": "all", "cohort": "metric_specific",
                            "sensitivity": variant, "shared_quarter_min": width if variant == "metric_only_complete" else MIN_SHARED_QUARTERS},
                            metric_corr, metric_counts, selection)

                diagnostic_correlations = [
                    _group_correlations(changes, np.asarray(group), width)[3]
                    for group in sequences.values() if len(group) >= 2
                ]
                correlation = np.concatenate(diagnostic_correlations) if diagnostic_correlations else np.array([])
                context = {**window, "scope_policy": "switch_diagnostic", "scope": "matched_sequence", "metric": field,
                           "peer_group": "all", "shared_quarter_min": MIN_SHARED_QUARTERS}
                _correlation_summaries(summaries, context, correlation, np.ones(len(correlation), dtype=bool))

        for (name, field), results in rank_results.items():
            _rank_summaries(summaries, {**base, "scope_policy": "fixed_scope", "scope": name,
                                       "metric": field, "peer_group": "all"}, results,
                            identical_results[name, field], quarters)

    return pd.DataFrame(summaries).convert_dtypes()


def plot_synchrony_diagnostics(summary: pd.DataFrame):
    """Show Pearson distributions and rank stability in separate panels."""
    import matplotlib.pyplot as plt

    pairs = summary.loc[summary["cohort"].eq("common_20q_pairs") & summary["peer_group"].eq("all")]
    last_anchor = pairs["anchor_date"].max()
    quantiles = ["p10_pearson", "median_pearson", "p90_pearson"]
    latest = pairs.loc[pairs["anchor_date"].eq(last_anchor) & pairs["check"].isin(quantiles)]
    rank = pairs.loc[
        pairs["check"].eq("spearman_on_common_pairs") & pairs["window_quarters"].eq(16)
        & pairs["reference_window_quarters"].eq(20)
    ].assign(year=lambda frame: pd.to_datetime(frame["anchor_date"]).dt.year).sort_values("year")

    colors = {"CFS": "#224C77", "OFS": "#B45729"}
    fig, (revenue, operating, stability) = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, metric, title in zip((revenue, operating), METRICS, ("Sales", "Operating income")):
        for scope, offset in (("CFS", -0.20), ("OFS", 0.20)):
            rows = latest.loc[latest["metric"].eq(metric) & latest["scope"].eq(scope)]
            sample = rows.pivot(index="window_quarters", columns="check", values="estimate").reindex(
                index=WINDOWS, columns=quantiles,
            ).to_numpy(dtype=float, na_value=np.nan)
            low, middle, high = sample.T
            count = rows.loc[rows["check"].eq("median_pearson"), "denominator"].max()
            label = f"{scope} ({count:,.0f} pairs)" if pd.notna(count) else scope
            ax.errorbar(np.asarray(WINDOWS) + offset, middle, yerr=[middle - low, high - middle],
                        fmt="o", color=colors[scope], markersize=5, capsize=3, label=label)
        ax.axhline(0, color="#787D85", linewidth=0.8, zorder=0)
        ax.set(xticks=WINDOWS, ylim=(-1, 1), xlabel="Window (quarters)", ylabel="Pearson correlation",
               title=f"{title} · {pd.Timestamp(last_anchor).year}")
        ax.legend(loc="lower left", frameon=False)

    for scope, color in colors.items():
        for metric, title, style in zip(METRICS, ("Sales", "Operating income"), ("o-", "s--")):
            rows = rank.loc[rank["scope"].eq(scope) & rank["metric"].eq(metric)]
            stability.plot(rows["year"], rows["estimate"].to_numpy(dtype=float, na_value=np.nan), style,
                           color=color, markersize=4, label=f"{scope} {title}")
    minimum = rank["estimate"].min()
    lower_limit = max(-1, np.floor((minimum - 0.05) * 10) / 10) if pd.notna(minimum) else -1
    stability.set(xticks=sorted(rank["year"].unique()), ylim=(lower_limit, 1.02), xlabel="Year-end anchor",
                  ylabel="Spearman rank correlation", title="16- vs 20-quarter pair ranks")
    stability.legend(loc="lower right", frameon=False, fontsize=8)
    for ax in (revenue, operating, stability):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Earnings synchrony and pair-rank stability across window lengths")
    fig.supxlabel("Left panels show median and P10–P90 on fixed 20-quarter pairs  ·  STEP 18 uses KRX and OpenDART", fontsize=9)
    return fig
