"""Evaluate STEP 36 value signals against the existing STEP 34 60-session labels."""

import hashlib
from pathlib import Path
import platform

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import pyarrow

from .market_regime_comparison import classify


ROOT = Path(__file__).resolve().parents[2]
EDA = ROOT / "outputs/market_regime_eda/tables"
PROCESSED = ROOT / "data/processed"
OUT = ROOT / "outputs/vqm_regime_analysis"
YEARS = range(2014, 2024)
PERIODS = ("development", "internal_validation")
TRAIN_END = pd.Timestamp("2022-01-01")
FIRST_OOS = pd.Timestamp("2024-01-01")
SPLIT_END = dict(zip(PERIODS, (TRAIN_END, FIRST_OOS)))
MARKETS = ("KOSPI", "KOSDAQ")
REGIMES = ("bull", "bear", "sideways", "recovery")
METHODS = ("adaptive", "fixed")
SAMPLES = {
    "pbr_available": ("low_pbr",),
    "positive_per_matched": ("low_pbr", "low_per", "earnings_yield"),
    "signed_ep_matched": ("low_pbr", "earnings_yield"),
}
REGIME_NAMES = dict(zip(REGIMES, ("Bull", "Bear", "Sideways / mixed", "Recovery")))
COLORS = dict(zip(REGIMES, ("#0072B2", "#D55E00", "#8A9099", "#009E73")))
REGIME_KEY = ["dt", "market"]
KEY = [*REGIME_KEY, "code", "isin", "listing_date", "spell"]
THRESHOLDS = ["bull_threshold", "bear_threshold", "drawdown_threshold", "recovery_threshold"]
LABEL = "market_adjusted_return"
MIN_SECURITIES = 20
COUNT_FIELDS = ["valid_signal_security_months", "valid_label_security_months",
                "evaluated_security_months", "negative_ep_labeled_security_months"]
METRICS = ["rank_ic", "top_20_return", "bottom_20_return", "top_minus_bottom_return"]
GROUPS = ["method", "split", "regime", "sample", "signal"]


def yearly_paths(stage, filename):
    return [PROCESSED / stage / "development" / f"year={year}" / filename for year in YEARS]


def read_years(paths, columns):
    return pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)


def development_split(dates):
    return np.where(dates.lt(TRAIN_END), PERIODS[0], PERIODS[1])


def market_regimes(index, daily, cached_months, frozen):
    """Use the cached classifier inputs and the actual market month-end dates."""
    index = index.sort_values(REGIME_KEY)
    month_ends = index.groupby([index.dt.dt.to_period("M"), "market"]).tail(1)
    features = ["return_20d", "return_60d", "ma60_gap", "recent_drawdown"]
    cached = cached_months[[*REGIME_KEY, "close", *features, "regime_fixed", "regime_adaptive"]].rename(
        columns={"close": "eda_close", "regime_adaptive": "cached_adaptive"})
    monthly = month_ends.merge(cached, on=REGIME_KEY, how="left", validate="one_to_one")
    observed = monthly.eda_close.notna()
    if observed.sum() != len(cached) or not np.allclose(
        monthly.loc[observed, "close"], monthly.loc[observed, "eda_close"], rtol=0, atol=1e-8
    ):
        raise ValueError("Cached EDA month ends do not match the STEP 26 index")
    monthly["split"] = development_split(monthly.dt)
    monthly["regime_eda_full_train"] = monthly.cached_adaptive.where(monthly.dt.lt(TRAIN_END))
    monthly["regime_adaptive"] = pd.Series(pd.NA, index=monthly.index, dtype="string")
    monthly["threshold_as_of"] = pd.NaT
    monthly["threshold_history_days"] = 0
    monthly[THRESHOLDS] = np.nan
    for market, group in daily.sort_values("dt").groupby("market"):
        history = group.loc[group.dt.lt(TRAIN_END)]
        eligible = monthly.loc[observed & monthly.market.eq(market)]
        for i, signal_date in eligible.dt.items():
            if signal_date < TRAIN_END:
                past = history.loc[history.dt.lt(signal_date)]
                if past.empty:
                    continue
                r60 = past.return_60d.quantile([.75, .25])
                values = [r60.iloc[0], r60.iloc[1], past.recent_drawdown.quantile(.25),
                          past.return_20d.quantile(.75)]
            else:
                past = history
                values = frozen.loc[market, THRESHOLDS].to_list()
            monthly.loc[i, "threshold_as_of"] = past.dt.max()
            monthly.loc[i, "threshold_history_days"] = len(past)
            monthly.loc[i, THRESHOLDS] = values
            monthly.loc[i, "regime_adaptive"] = classify(monthly.loc[[i]], *values)[0]
    validation = monthly.dt.ge(TRAIN_END) & observed
    if not monthly.loc[validation, "regime_adaptive"].eq(monthly.loc[validation, "cached_adaptive"]).all():
        raise ValueError("Frozen thresholds do not reproduce the cached validation regimes")
    return monthly.drop(columns=["eda_close", "cached_adaptive"]).reset_index(drop=True)


def signal_panel(panel_paths, regimes, extra_columns=()):
    """Return the STEP 36 trading-eligible universe with a valid market month end."""
    panel = read_years(panel_paths, list(dict.fromkeys([*KEY, "signal_tradable", "krx_pbr", *extra_columns])))
    if panel[KEY].isna().any().any():
        raise ValueError("Incomplete STEP 36 security and listing-spell join key")
    panel = panel.loc[panel.signal_tradable].copy()
    if panel.duplicated(KEY).any():
        raise ValueError("Duplicate STEP 36 security and listing-spell join key")
    if not pd.MultiIndex.from_frame(panel[REGIME_KEY]).isin(pd.MultiIndex.from_frame(regimes[REGIME_KEY])).all():
        raise ValueError("STEP 36 includes dates outside the STEP 26 market month ends")
    return panel.assign(low_pbr=-panel.krx_pbr.where(panel.krx_pbr.gt(0) & np.isfinite(panel.krx_pbr)))


def actual_returns(label_path):
    """Read actual 60-session STEP 34 returns with the published entry and split rules."""
    labels = pd.read_parquet(label_path, columns=[
        *KEY, "entry_status", "entry_date", "label_end", "split", LABEL,
    ], filters=[("horizon", "=", 60)])
    if labels[KEY].isna().any().any():
        raise ValueError("Incomplete STEP 34 security and listing-spell join key")
    actual = labels.loc[np.isfinite(labels[LABEL])].copy()
    limits = actual.split.map(SPLIT_END)
    valid = (actual.dt.lt(FIRST_OOS) & actual.split.eq(development_split(actual.dt))
             & actual.entry_status.eq("verified") & actual.dt.lt(actual.entry_date)
             & actual.entry_date.lt(actual.label_end) & actual.label_end.lt(limits))
    if not valid.all():
        raise ValueError("STEP 34 actual labels violate the existing split or entry rule")
    return actual[[*KEY, LABEL]]


def security_sample(panel_paths, label_path, regimes):
    panel = signal_panel(panel_paths, regimes, ("per", "earnings_yield"))
    panel = panel.merge(actual_returns(label_path), on=KEY, how="left", validate="one_to_one")
    return panel.assign(
        low_per=-panel.per.where(panel.per.gt(0) & np.isfinite(panel.per)),
        earnings_yield=panel.earnings_yield.where(np.isfinite(panel.earnings_yield)),
    )


def tail_return(score, actual, size, *, top):
    """Split the cutoff weight evenly among securities with the same signal."""
    first = score.rank(method="min", ascending=not top)
    last = score.rank(method="max", ascending=not top)
    weights = (size + 1 - first).clip(lower=0).div(last - first + 1).clip(upper=1)
    return float(weights.dot(actual) / size)


def monthly_metrics(panel, regimes):
    scheduled = regimes.melt(
        id_vars=[*REGIME_KEY, "split"],
        value_vars=[f"regime_{method}" for method in METHODS],
        var_name="method", value_name="regime",
    ).dropna(subset="regime")
    scheduled["method"] = scheduled.method.str.removeprefix("regime_")
    scheduled["month"] = scheduled.dt.dt.strftime("%Y-%m")
    parts = []
    for sample, signals in SAMPLES.items():
        eligible = panel.dropna(subset=list(signals))
        rows = []
        for (dt, market), group in eligible.groupby(REGIME_KEY):
            actual = group.dropna(subset=LABEL)
            returns = actual[LABEL]
            target_rank = returns.rank()
            for signal in signals:
                score = actual[signal]
                ic = top = bottom = np.nan
                if len(actual) >= MIN_SECURITIES and score.nunique() > 1:
                    if target_rank.nunique() > 1:
                        ic = score.rank().corr(target_rank)
                    size = len(actual) // 5
                    top = tail_return(score, returns, size, top=True)
                    bottom = tail_return(score, returns, size, top=False)
                rows.append(dict(dt=dt, market=market, signal=signal,
                                 valid_signal_security_months=len(group),
                                 valid_label_security_months=len(actual),
                                 evaluated_security_months=len(actual) if pd.notna(ic) else 0,
                                 negative_ep_labeled_security_months=int(actual.earnings_yield.lt(0).sum()),
                                 rank_ic=ic, top_20_return=top, bottom_20_return=bottom,
                                 top_minus_bottom_return=top - bottom))
        results = pd.DataFrame(rows, columns=[*REGIME_KEY, "signal", *COUNT_FIELDS, *METRICS])
        results["dt"] = pd.to_datetime(results.dt)
        grid = scheduled.merge(pd.DataFrame({"signal": signals}), how="cross")
        parts.append(grid.merge(results, on=[*REGIME_KEY, "signal"], how="left", validate="many_to_one")
                     .assign(sample=sample))
    by_market = pd.concat(parts, ignore_index=True)
    by_market[COUNT_FIELDS] = by_market[COUNT_FIELDS].fillna(0).astype(int)
    by_market["regime_market_months"] = 1
    by_market["evaluated_market_months"] = by_market.rank_ic.notna().astype(int)
    combined = by_market.groupby([*GROUPS, "month"], as_index=False).agg(
        dt=("dt", "max"),
        **{field: (field, "sum") for field in [*COUNT_FIELDS, "regime_market_months", "evaluated_market_months"]},
        **{field: (field, "mean") for field in METRICS},
    ).assign(market="ALL")
    fields = ["dt", "month", "market", *GROUPS, *COUNT_FIELDS, "regime_market_months",
              "evaluated_market_months", *METRICS]
    return pd.concat([by_market, combined], ignore_index=True)[fields].sort_values(
        ["method", "split", "market", "month", "regime", "sample", "signal"])


def summaries(monthly):
    index_fields = [*GROUPS, "market"]
    grid = pd.MultiIndex.from_tuples([
        (method, period, regime, sample, signal, market)
        for method in METHODS for period in PERIODS for regime in REGIMES
        for sample, signals in SAMPLES.items() for signal in signals for market in (*MARKETS, "ALL")
    ], names=index_fields)
    coverage = ["regime_market_months", "evaluated_market_months", *COUNT_FIELDS]
    result = monthly.groupby(index_fields).agg(
        regime_months=("month", "size"),
        signal_months=("valid_signal_security_months", lambda s: s.gt(0).sum()),
        label_months=("valid_label_security_months", lambda s: s.gt(0).sum()),
        evaluated_months=("rank_ic", "count"),
        portfolio_months=("top_20_return", "count"),
        **{field: (field, "sum") for field in coverage},
        **{f"mean_{field}": (field, "mean") for field in METRICS},
    ).reindex(grid).reset_index()
    counts = ["regime_months", "signal_months", "label_months", "evaluated_months", "portfolio_months", *coverage]
    result[counts] = result[counts].fillna(0).astype(int)
    estimates = result[[*index_fields, "evaluated_months", "portfolio_months", *[f"mean_{m}" for m in METRICS]]]
    pbr = estimates["sample"].eq("pbr_available")
    return estimates.loc[pbr], estimates.loc[~pbr], result[[*index_fields, *counts]]


def plot_regimes(index, monthly, destination):
    figure = plt.figure(figsize=(11, 6.6))
    layout = figure.add_gridspec(2, 1, hspace=.30)
    for slot, market in zip(layout, MARKETS):
        panel = slot.subgridspec(2, 1, height_ratios=(5, .90), hspace=.04)
        axis = figure.add_subplot(panel[0])
        band = figure.add_subplot(panel[1], sharex=axis)
        series = index.loc[index.market.eq(market)].sort_values("dt")
        axis.plot(series.dt, 100 * series.close / series.close.iloc[0], color="#25364A", lw=1)
        for method, level in (("adaptive", 1), ("fixed", 0)):
            rows = monthly.loc[monthly.market.eq(market)].dropna(subset=f"regime_{method}")
            starts = rows.dt.dt.to_period("M").dt.start_time
            ends = starts + pd.offsets.MonthBegin()
            for start, end, regime in zip(starts, ends, rows[f"regime_{method}"]):
                band.axvspan(start, end, ymin=.08 + level * .50, ymax=.43 + level * .50,
                             color=COLORS[regime], linewidth=0)
        for chart in (axis, band):
            chart.axvline(TRAIN_END, color="#5D6772", linestyle="--", lw=1)
        axis.set_title(market, loc="left", fontweight="bold")
        axis.set_ylabel("Index (first session = 100)")
        axis.grid(axis="y", alpha=.16)
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
        band.set_ylim(-.5, 1.5)
        band.set_yticks([0, 1], ["Fixed", "Quantiles"], fontsize=8)
        band.tick_params(axis="y", length=0)
        for spine in band.spines.values():
            spine.set_visible(False)
        band.set_xlim(pd.Timestamp("2014-01-01"), FIRST_OOS)
        band.set_xticks([pd.Timestamp(year, 1, 1) for year in YEARS], [str(year) for year in YEARS])
        band.tick_params(axis="x", length=0, labelbottom=market == MARKETS[-1])
    figure.suptitle("Month-end market regimes and index levels, 2014–2023", fontweight="bold")
    figure.legend(handles=[Line2D([], [], color="#5D6772", linestyle="--", label="Internal validation starts"),
                           *[Patch(color=COLORS[r], label=REGIME_NAMES[r]) for r in REGIMES]],
                  loc="lower center", ncol=5, frameon=False, fontsize=9)
    figure.subplots_adjust(left=.12, right=.98, top=.89, bottom=.13)
    figure.savefig(destination, dpi=300, facecolor="white")
    plt.close(figure)


def plot_pbr_ic(pbr, destination):
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.8), sharex=True, sharey=True)
    for row, period in enumerate(PERIODS):
        for col, market in enumerate((*MARKETS, "ALL")):
            axis = axes[row, col]
            block = pbr.loc[pbr.split.eq(period) & pbr.market.eq(market)]
            for method, offset, color, marker in (
                ("adaptive", -.14, "#0072B2", "o"), ("fixed", .14, "#B34D00", "s")
            ):
                scores = block.loc[block.method.eq(method)].set_index("regime").reindex(REGIMES)
                x = np.arange(len(REGIMES)) + offset
                axis.scatter(x, scores.mean_rank_ic, c=color, marker=marker, s=26, zorder=3)
                for pos, ic, n in zip(x, scores.mean_rank_ic, scores.evaluated_months):
                    if pd.notna(ic):
                        axis.annotate(str(n), (pos, ic), xytext=(0, 7), textcoords="offset points",
                                      ha="center", fontsize=8, color=color)
            axis.axhline(0, color="#87909A", lw=.8)
            axis.grid(axis="y", alpha=.17)
            axis.set_xlim(-.48, 3.48)
            axis.set_xticks(range(len(REGIMES)), ["Bull", "Bear", "Mixed", "Recovery"])
            if row == 0:
                axis.set_title("Combined" if market == "ALL" else market, fontweight="bold")
            if col == 0:
                axis.set_ylabel(("Train, 2014–2021" if row == 0 else "Validation, 2022–2023")
                                + "\nMean monthly Rank IC")
    axes[0, 0].margins(y=.23)
    figure.suptitle("Low PBR Rank IC by market regime", fontweight="bold")
    figure.legend([Line2D([], [], color=c, marker=m, linestyle="none") for c, m in
                   (("#0072B2", "o"), ("#B34D00", "s"))], ["Market quantiles", "Fixed thresholds"],
                  loc="lower center", bbox_to_anchor=(.5, .045), ncol=2, frameon=False)
    figure.text(.5, .035, "Labels show evaluated calendar months.", ha="center", fontsize=9)
    figure.subplots_adjust(left=.10, right=.98, top=.87, bottom=.16, hspace=.23, wspace=.20)
    figure.savefig(destination, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    index_paths = yearly_paths("26_valuation_research_preprocessing", "market_features.parquet")
    panel_paths = yearly_paths("36_delisted_dart_api_recovery", "month_panel.parquet")
    label_path = PROCESSED / "34_relaxed_analysis_panel/development_return_labels.parquet"
    daily_path, monthly_path, threshold_path = [
        EDA / f"market_regime_{name}.csv" for name in ("daily_comparison", "monthly_comparison", "thresholds")
    ]
    index = read_years(index_paths, [*REGIME_KEY, "close"])
    daily = pd.read_csv(daily_path, parse_dates=["dt"])
    cached_months = pd.read_csv(monthly_path, parse_dates=["dt"])
    frozen = pd.read_csv(threshold_path).set_index("market")
    regimes = market_regimes(index, daily, cached_months, frozen)
    panel = security_sample(panel_paths, label_path, regimes)
    monthly = monthly_metrics(panel, regimes)
    pbr, indicators, coverage = summaries(monthly)
    tables, figures = OUT / "tables", OUT / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("month_end_regimes", regimes),
        ("pbr_predictability_by_regime", pbr),
        ("value_signal_comparison", indicators),
        ("monthly_rank_ic", monthly),
        ("regime_sample_counts", coverage),
    ):
        frame.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8")
    plot_regimes(index, regimes, figures / "market_regimes.png")
    plot_pbr_ic(pbr, figures / "pbr_rank_ic_by_regime.png")
    paths = [*index_paths, *panel_paths, label_path, daily_path, monthly_path, threshold_path]
    source_hashes = hashlib.sha256()
    for path in sorted(paths):
        source_hashes.update(path.relative_to(ROOT).as_posix().encode())
        with path.open("rb") as source:
            source_hashes.update(hashlib.file_digest(source, "sha256").digest())
    print(f"Generated {len(monthly):,} monthly result rows in {OUT.relative_to(ROOT)}")
    print("Input inventory SHA-256:", source_hashes.hexdigest())
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
          f"PyArrow {pyarrow.__version__}, Matplotlib {matplotlib.__version__}")


if __name__ == "__main__":
    main()
