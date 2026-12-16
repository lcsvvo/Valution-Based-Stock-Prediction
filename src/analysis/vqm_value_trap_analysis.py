"""Evaluate single signals and sequential PBR sorts on the development samples."""

import hashlib
import platform

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pyarrow

from . import vqm_regime_analysis as prior


OUT = prior.ROOT / "outputs/vqm_value_trap_analysis"
REGIME_PATH = prior.OUT / "tables/month_end_regimes.csv"
LABEL_PATH = prior.PROCESSED / "34_relaxed_analysis_panel/development_return_labels.parquet"
PANEL_PATHS = prior.yearly_paths("36_delisted_dart_api_recovery", "month_panel.parquet")
FINANCIAL = ["roe_verified_ratio", "revenue_yoy", "debt_to_equity"]
VARIABLES = (*FINANCIAL, "momentum_60d", "turnover_ratio")
COMMON = ("low_pbr", *VARIABLES)
SCORES = (*COMMON, "low_debt_to_equity")
MARKETS = (*prior.MARKETS, "ALL")
PERIOD_NAMES = dict(zip(prior.PERIODS, ("Training, 2014–2021", "Validation, 2022–2023")))
NAMES = dict(zip(SCORES, ("Low PBR", "ROE", "Revenue growth", "Debt / equity", "60-day momentum",
                         "Turnover", "Low debt / equity")))
QUINTILES = range(1, 6)
RETURN_COLUMNS = [f"q{q}_return" for q in QUINTILES]
MIN_CELL_SECURITIES = 5
MIN_REGIME_GRID_MONTHS = 12
COUNTS = ["formed_security_months", "valid_security_months", "evaluated_security_months"]
MONTH_KEYS = ["dt", "market", "split"]
A_KEYS = ["sample", "variable"]
B_KEYS = ["method", "regime", "variable", "pbr_quintile", "variable_quintile"]
C_KEYS = ["method", "regime", "variable"]
A_METRICS = ["rank_ic", *RETURN_COLUMNS, "q5_minus_q1"]
C_METRICS = ["rank_ic", "low_pbr_baseline", "low_return", "high_return",
             "low_minus_baseline", "high_minus_baseline", "raw_high_minus_low", "comparison_spread",
             *RETURN_COLUMNS, "middle_minus_tails"]
B_GRID = pd.MultiIndex.from_product([QUINTILES, QUINTILES], names=B_KEYS[-2:])


def load_signals(regimes):
    fields = [*VARIABLES, "financial_pit", "finance_available_on"]
    panel = prior.signal_panel(PANEL_PATHS, regimes, fields)
    pit = panel.financial_pit.eq(True) & panel.finance_available_on.le(panel.dt)
    panel[FINANCIAL] = panel[FINANCIAL].where(pit, axis=0)
    panel[list(VARIABLES)] = panel[list(VARIABLES)].where(np.isfinite(panel[list(VARIABLES)]))
    return panel.assign(low_debt_to_equity=-panel.debt_to_equity)


def quintiles(score):
    """Keep ties together at their average rank and leave unavailable bins empty."""
    valid = score.dropna()
    if len(valid) < prior.MIN_SECURITIES or valid.nunique() < len(QUINTILES):
        return pd.Series(np.nan, index=score.index)
    ranks = (valid.rank(method="average") - .5) / len(valid)
    return (np.floor(5 * ranks) + 1).reindex(score.index)


def form_month(panel):
    """Form every portfolio with the information available on the signal date."""
    common = panel[list(COMMON)].notna().all(axis=1)
    single = {}
    for sample, universe in (("available", panel), ("common", panel.loc[common])):
        for variable in SCORES:
            score = universe[variable].dropna()
            single[sample, variable] = (score, quintiles(score))
    pbr = quintiles(-panel.low_pbr)
    nested = {variable: panel[variable].groupby(pbr).transform(quintiles) for variable in VARIABLES}
    return single, pbr, nested


def rank_ic(score, actual):
    if len(actual) < prior.MIN_SECURITIES or score.nunique() < 2 or actual.nunique() < 2:
        return np.nan
    return float(score.rank().corr(actual.rank()))


def group_returns(keys, actual, grid):
    grouped = actual.rename("outcome").groupby(keys).agg(["size", "count", "mean"]).reindex(grid)
    grouped[["size", "count"]] = grouped[["size", "count"]].fillna(0).astype(int)
    evaluated = grouped["count"].ge(MIN_CELL_SECURITIES)
    return pd.DataFrame({
        "formed_security_months": grouped["size"],
        "valid_security_months": grouped["count"],
        "evaluated_security_months": grouped["count"].where(evaluated, 0),
        "mean_return": grouped["mean"].where(evaluated),
    })


def analyze_single(score, buckets, actual):
    matched = actual.reindex(score.index).dropna()
    ic = rank_ic(score.loc[matched.index], matched)
    groups = group_returns(buckets, actual.reindex(score.index), QUINTILES)
    returns = groups.mean_return
    return dict(formed_security_months=len(score), valid_security_months=len(matched),
                evaluated_security_months=len(matched) if pd.notna(ic) else 0, rank_ic=ic,
                q5_minus_q1=returns.loc[5] - returns.loc[1],
                **dict(zip(RETURN_COLUMNS, returns)))


def analyze_low_pbr(score, actual, groups, variable):
    matched = actual.reindex(score.index).dropna()
    ic = rank_ic(score.loc[matched.index], matched)
    returns = groups.mean_return
    low, high = returns.loc[1], returns.loc[5]
    paired = pd.notna(low) and pd.notna(high)
    baseline = matched.mean() if paired else np.nan
    if not paired:
        low = high = np.nan
    spread = high - low
    profile = returns if returns.notna().all() else returns * np.nan
    middle = profile.loc[2:4].mean() - (profile.loc[1] + profile.loc[5]) / 2
    return dict(formed_security_months=len(score), valid_security_months=len(matched),
                evaluated_security_months=len(matched) if pd.notna(ic) else 0, rank_ic=ic,
                low_pbr_baseline=baseline, low_return=low, high_return=high,
                low_minus_baseline=low - baseline, high_minus_baseline=high - baseline,
                raw_high_minus_low=spread,
                comparison_spread=-spread if variable == "debt_to_equity" else spread,
                middle_minus_tails=middle, **dict(zip(RETURN_COLUMNS, profile)))


def monthly_by_market(panel, labels):
    single_rows, double_rows, low_pbr_rows = [], [], []
    labels_by_security = labels.set_index(prior.KEY, verify_integrity=True)[prior.LABEL]
    for (day, market), group in panel.groupby(prior.REGIME_KEY, sort=True):
        part = prior.PERIODS[0] if day < prior.TRAIN_END else prior.PERIODS[1]
        single, pbr, nested = form_month(group)
        actual = labels_by_security.reindex(pd.MultiIndex.from_frame(group[prior.KEY]))
        actual.index = group.index
        for (sample, variable), (score, buckets) in single.items():
            single_rows.append(dict(dt=day, market=market, split=part, sample=sample, variable=variable,
                                    **analyze_single(score, buckets, actual)))
        for variable, second in nested.items():
            results = group_returns([pbr, second], actual, B_GRID)
            double_rows.append(results.reset_index().assign(dt=day, market=market, split=part,
                                                             variable=variable))
            score = group.loc[pbr.eq(1), variable].dropna()
            low_pbr_rows.append(dict(dt=day, market=market, split=part, variable=variable,
                                     **analyze_low_pbr(score, actual, results.loc[1], variable)))
    return pd.DataFrame(single_rows), pd.concat(double_rows, ignore_index=True), pd.DataFrame(low_pbr_rows)


def with_regimes(table, regimes, methods=prior.METHODS):
    def attach(method):
        field = f"regime_{method}"
        classified = regimes[[*prior.REGIME_KEY, field]].dropna().rename(columns={field: "regime"})
        return table.merge(classified, on=prior.REGIME_KEY, how="inner", validate="many_to_one").assign(method=method)
    return pd.concat([attach(method) for method in methods], ignore_index=True)


def with_combined(table, keys, metrics):
    table = table.assign(month=table.dt.dt.strftime("%Y-%m"))
    combined = table.groupby(["month", "split", *keys], as_index=False).agg(
        dt=("dt", "max"), **{col: (col, "sum") for col in COUNTS}, **{col: (col, "mean") for col in metrics},
    ).assign(market="ALL")
    return pd.concat([table, combined], ignore_index=True)


def summarize(monthly, keys, metrics, coverage, *, ic=False):
    stats = {f"mean_{col}": (col, "mean") for col in metrics}
    if ic:
        stats.update(rank_ic_sd=("rank_ic", "std"),
                     positive_rank_ic_share=("rank_ic", lambda values: values.dropna().gt(0).mean()))
    return monthly.groupby(["split", "market", *keys], as_index=False).agg(
        **{col: (col, "sum") for col in COUNTS},
        **{name: (metric, "count") for name, metric in coverage.items()}, **stats,
    )


def summarize_double(monthly):
    result = summarize(monthly, B_KEYS, ["mean_return"], {"evaluated_months": "mean_return"})
    return result.rename(columns={"mean_mean_return": "mean_return"})


def supported_regime_grids(double, regimes):
    classified = with_regimes(double, regimes, ("adaptive",))
    reference = summarize_double(with_combined(classified, B_KEYS, ["mean_return"]))
    keys = ["split", "market", "method", "regime", "variable"]
    smallest_cell = reference.groupby(keys).evaluated_months.transform("min")
    return reference.loc[smallest_cell.ge(MIN_REGIME_GRID_MONTHS)]


def period_comparison(single, conditional):
    fields = ["market", "variable", "method", "regime", "sample"]
    a = single.assign(analysis="single", method="all", regime="all",
                      mean_return_spread=single.mean_q5_minus_q1)
    c = conditional.assign(analysis="low_pbr", sample="same_variable",
                           mean_return_spread=conditional.mean_comparison_spread)
    metrics = ["mean_rank_ic", "rank_ic_months", "mean_return_spread", "spread_months"]
    rows = pd.concat([a, c], ignore_index=True).set_index(["analysis", *fields, "split"])[metrics]
    train = rows.xs(prior.PERIODS[0], level="split").add_prefix("train_")
    validation = rows.xs(prior.PERIODS[1], level="split").add_prefix("validation_")
    return train.join(validation, how="outer").reset_index()


def evaluate(panel, labels, regimes):
    a, b, c = monthly_by_market(panel, labels)
    single_months = with_combined(a, A_KEYS, A_METRICS)
    double_months = with_combined(b.assign(method="all", regime="all"), B_KEYS, ["mean_return"])
    conditional_months = with_combined(pd.concat([
        c.assign(method="all", regime="all"), with_regimes(c, regimes),
    ], ignore_index=True), C_KEYS, C_METRICS)

    single = summarize(single_months, A_KEYS, A_METRICS,
                       {"rank_ic_months": "rank_ic", "spread_months": "q5_minus_q1"}, ic=True)
    double = pd.concat([summarize_double(double_months), supported_regime_grids(b, regimes)], ignore_index=True)
    conditional = summarize(conditional_months, C_KEYS, C_METRICS, {
        "rank_ic_months": "rank_ic", "spread_months": "comparison_spread", "profile_months": "middle_minus_tails",
    })
    conditional["spread_orientation"] = np.where(
        conditional.variable.eq("debt_to_equity"), "low_minus_high", "high_minus_low")
    counts = [*COUNTS, "evaluated_months"]
    double_index = ["split", "market", *B_KEYS]

    # The monthly table has one schema. Its return columns apply to the displayed analysis.
    monthly = pd.concat([single_months.assign(analysis="single", method="all", regime="all"),
                         double_months.assign(analysis="double", sample="sequential"),
                         conditional_months.assign(analysis="low_pbr", sample="same_variable")],
                        ignore_index=True)
    for field in B_KEYS[-2:]:
        monthly[field] = monthly[field].astype("Int64")
    monthly = monthly.sort_values(["analysis", "split", "market", "month", *B_KEYS, "sample"])
    return {
        "single_signal_predictability": single.loc[single["sample"].eq("available")],
        "common_sample_predictability": single.loc[single["sample"].eq("common")],
        "double_sort_returns": double[[*double_index, "mean_return"]],
        "double_sort_sample_counts": double[[*double_index, *counts]],
        "low_pbr_comparison": conditional.loc[conditional.method.eq("all")],
        "regime_combination_effects": conditional.loc[conditional.method.ne("all")],
        "train_validation_comparison": period_comparison(single, conditional),
        "monthly_evaluation": monthly,
    }


def finish_figure(fig, destination):
    fig.savefig(destination, dpi=300, facecolor="white")
    plt.close(fig)


def dot_series(axis, values, fields, offset, color, marker, metric):
    axis.scatter(values.reindex(fields)[metric], np.arange(len(fields)) + offset,
                 color=color, marker=marker, s=27, zorder=3)


def dot_axis(axis, variables):
    axis.axvline(0, color="#8895A1", linewidth=.9)
    axis.grid(axis="x", alpha=.22)
    axis.set_yticks(range(len(variables)), [NAMES[var] for var in variables])


def dot_legend(fig, styles):
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
               for label, color, marker in styles]
    fig.legend(handles=handles, loc="lower center", ncol=len(styles), frameon=False, fontsize=9)


def plot_single(tables, directory):
    result = pd.concat([tables["single_signal_predictability"], tables["common_sample_predictability"]])
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.3), sharex=True, sharey=True)
    styles = (("Available", "#0072B2", "o"), ("Common", "#AE5200", "s"))
    for row, part in enumerate(prior.PERIODS):
        for col, market in enumerate(MARKETS):
            axis = axes[row, col]
            subset = result.loc[result.split.eq(part) & result.market.eq(market)]
            for offset, (label, color, marker) in zip((-.13, .13), styles):
                values = subset.loc[subset["sample"].eq(label.lower())].set_index("variable")
                dot_series(axis, values, SCORES, offset, color, marker, "mean_rank_ic")
            dot_axis(axis, SCORES)
            if row == 0:
                axis.set_title("Combined" if market == "ALL" else market)
            if col == 0:
                axis.set_ylabel(PERIOD_NAMES[part])
            if row == 1:
                axis.set_xlabel("Mean monthly Rank IC")
    axes[0, 0].invert_yaxis()
    fig.suptitle("Single-signal predictability", fontweight="bold")
    dot_legend(fig, styles)
    fig.subplots_adjust(left=.21, bottom=.15, right=.98, top=.88, hspace=.23, wspace=.16)
    finish_figure(fig, directory / "single_signal_rank_ic.png")


def plot_double(tables, directory):
    keys = ["split", "market", *B_KEYS]
    data = tables["double_sort_returns"].merge(tables["double_sort_sample_counts"], on=keys,
                                               validate="one_to_one")
    data = data.loc[data.method.eq("all") & data.market.eq("ALL")]
    bound = 100 * data.mean_return.abs().max()
    valid = data.valid_security_months.where(data.valid_security_months.gt(0))
    count_norm = LogNorm(vmin=valid.min(), vmax=valid.max())
    return_norm = Normalize(vmin=-bound, vmax=bound)
    for variable in VARIABLES:
        fig, axes = plt.subplots(2, 2, figsize=(9.1, 7.4), layout="constrained")
        subset = data.loc[data.variable.eq(variable)]
        formats = (("mean_return", return_norm, "RdBu", "Market-adjusted return (%)"),
                   ("valid_security_months", count_norm, "Blues", "Labeled security-months (log color)"))
        for i, (metric, norm, cmap, label) in enumerate(formats):
            for j, period in enumerate(prior.PERIODS):
                values = subset.loc[subset.split.eq(period)].set_index(B_KEYS[-2:])[metric].reindex(B_GRID)
                matrix = values.to_numpy(dtype=float).reshape(5, 5)
                if i == 0:
                    matrix = 100 * matrix
                masked = np.ma.masked_invalid(matrix) if i == 0 else np.ma.masked_less_equal(matrix, 0)
                axis = axes[i, j]
                heatmap = axis.imshow(masked, cmap=cmap, norm=norm)
                axis.set_facecolor("#EFF1F2")
                for (row, col), value in np.ndenumerate(matrix):
                    if not np.isfinite(value):
                        axis.text(col, row, "–", ha="center", va="center", color="#535D68", fontsize=9)
                        continue
                    tone = norm(value) if i == 0 or value > 0 else 0
                    light = (tone < .20 or tone > .80) if i == 0 else tone > .65
                    axis.text(col, row, f"{value:+.2f}" if i == 0 else f"{value:,.0f}", ha="center",
                              va="center", color="white" if light else "#172B40", fontsize=8.5)
                axis.set_xticks(range(5), QUINTILES)
                axis.set_yticks(range(5), QUINTILES)
                axis.set_xlabel(f"{NAMES[variable]} quintile (low to high)")
                if j == 0:
                    axis.set_ylabel("PBR quintile (low to high)")
                if i == 0:
                    axis.set_title(PERIOD_NAMES[period])
            fig.colorbar(heatmap, ax=axes[i], shrink=.86, label=label)
        fig.suptitle(f"PBR × {NAMES[variable]} | KOSPI and KOSDAQ combined", fontweight="bold")
        finish_figure(fig, directory / f"pbr_x_{variable}.png")


def plot_low_pbr(summary, directory):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True)
    styles = (("Training, 2014–2021", "#0072B2", "o"), ("Validation, 2022–2023", "#AE5200", "s"))
    for axis, market in zip(axes, MARKETS):
        for offset, part, (_, color, marker) in zip((-.13, .13), prior.PERIODS, styles):
            values = summary.loc[summary.split.eq(part) & summary.market.eq(market)].set_index("variable")
            dot_series(axis, values.assign(spread_pp=100 * values.mean_comparison_spread),
                       VARIABLES, offset, color, marker, "spread_pp")
        dot_axis(axis, VARIABLES)
        axis.set_title("Combined" if market == "ALL" else market)
        axis.set_xlabel("60-day spread (percentage points)")
    axes[0].invert_yaxis()
    fig.suptitle("Within low PBR | High minus low, reversed for debt / equity", fontweight="bold")
    dot_legend(fig, styles)
    fig.subplots_adjust(left=.18, bottom=.22, right=.98, top=.84, wspace=.16)
    finish_figure(fig, directory / "low_pbr_return_spreads.png")


def plot_regime(summary, directory):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7), sharex=True, sharey=True)
    styles = [(prior.REGIME_NAMES[reg], prior.COLORS[reg], marker)
              for reg, marker in zip(prior.REGIMES, ("o", "s", "^", "D"))]
    for row, part in enumerate(prior.PERIODS):
        for col, method in enumerate(prior.METHODS):
            axis = axes[row, col]
            subset = summary.loc[summary.market.eq("ALL") & summary.split.eq(part) & summary.method.eq(method)]
            for offset, regime, (_, color, marker) in zip(np.linspace(-.26, .26, 4), prior.REGIMES, styles):
                values = subset.loc[subset.regime.eq(regime)].set_index("variable")
                dot_series(axis, values.assign(spread_pp=100 * values.mean_comparison_spread),
                           VARIABLES, offset, color, marker, "spread_pp")
            dot_axis(axis, VARIABLES)
            if row == 0:
                axis.set_title("Market quantiles" if method == "adaptive" else "Fixed thresholds")
            if col == 0:
                axis.set_ylabel(PERIOD_NAMES[part])
            if row == 1:
                axis.set_xlabel("60-day spread (percentage points)")
    axes[0, 0].invert_yaxis()
    fig.suptitle("Within low PBR by regime | High minus low, reversed for debt / equity", fontweight="bold")
    dot_legend(fig, styles)
    fig.subplots_adjust(left=.23, bottom=.15, right=.98, top=.88, hspace=.23, wspace=.16)
    finish_figure(fig, directory / "regime_return_spreads.png")


def main():
    plt.switch_backend("Agg")
    regimes = pd.read_csv(REGIME_PATH, parse_dates=["dt"], usecols=[
        *prior.REGIME_KEY, *(f"regime_{method}" for method in prior.METHODS),
    ])
    if regimes.duplicated(prior.REGIME_KEY).any():
        raise ValueError("Duplicate market and month-end date in PR #116 regimes")
    tables = evaluate(load_signals(regimes), prior.actual_returns(LABEL_PATH), regimes)
    table_dir, figure_dir = OUT / "tables", OUT / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for title, table in tables.items():
        table.to_csv(table_dir / f"{title}.csv", index=False, encoding="utf-8")
    plot_single(tables, figure_dir)
    plot_double(tables, figure_dir)
    plot_low_pbr(tables["low_pbr_comparison"], figure_dir)
    plot_regime(tables["regime_combination_effects"], figure_dir)
    inventory = hashlib.sha256()
    for path in sorted([*PANEL_PATHS, LABEL_PATH, REGIME_PATH]):
        inventory.update(path.relative_to(prior.ROOT).as_posix().encode())
        with path.open("rb") as file:
            inventory.update(hashlib.file_digest(file, "sha256").digest())
    print(f"Generated {len(tables['monthly_evaluation']):,} monthly rows, {len(tables)} tables and 8 figures")
    print(f"Input inventory SHA-256: {inventory.hexdigest()}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
          f"PyArrow {pyarrow.__version__}, Matplotlib {matplotlib.__version__}")


if __name__ == "__main__":
    main()
