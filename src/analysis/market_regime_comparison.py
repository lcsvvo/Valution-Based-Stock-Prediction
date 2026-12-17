from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path("outputs/market_regime_eda/tables")

def classify(g, up, down, drawdown, recovery):

    r20 = g["return_20d"]
    r60 = g["return_60d"]
    ma = g["ma60_gap"]
    dd = g["recent_drawdown"]

    recovery_cond = (
        (dd <= drawdown)
        & (r20 >= recovery)
        & (ma > 0)
    )

    up_cond = (
        (r60 >= up)
        & (ma > 0)
    )

    down_cond = (
        (r60 <= down)
        & (ma < 0)
    )

    return np.select(
        [recovery_cond, up_cond, down_cond],
        ["recovery", "bull", "bear"],
        default="sideways"
    )

def distribution(data, column):

    counts = pd.crosstab(
        [data["market"], data["period"]],
        data[column]
    )

    ratios = counts.div(counts.sum(axis=1), axis=0) * 100

    return counts, ratios.round(2)

def main():
    df = pd.read_csv(
        OUT / "market_daily_features.csv",
        parse_dates=["dt"]
    )

    df = df.sort_values(["market", "dt"]).reset_index(drop=True)

    df = df[df["dt"].dt.year <= 2023].copy()

    df["period"] = np.where(
        df["dt"].dt.year <= 2021,
        "train",
        "validation"
    )

    # Recent drawdown history, excluding today
    df["recent_drawdown"] = (
        df.groupby("market")["drawdown_120d"]
        .transform(lambda x: x.shift(1).rolling(20).min())
    )

    required = [
        "return_20d",
        "return_60d",
        "ma60_gap",
        "recent_drawdown"
    ]

    df = df.dropna(subset=required).copy()

    thresholds = []

    # Method A: fixed thresholds
    df["regime_fixed"] = classify(
        df,
        up=0.05,
        down=-0.05,
        drawdown=-0.10,
        recovery=0.03
    )

    # Method B: market-specific thresholds
    df["regime_adaptive"] = ""

    for market, g in df.groupby("market"):

        train = g[g["period"] == "train"]

        up = train["return_60d"].quantile(0.75)
        down = train["return_60d"].quantile(0.25)
        drawdown = train["recent_drawdown"].quantile(0.25)
        recovery = train["return_20d"].quantile(0.75)

        thresholds.append({
            "market": market,
            "bull_threshold": up,
            "bear_threshold": down,
            "drawdown_threshold": drawdown,
            "recovery_threshold": recovery
        })

        df.loc[g.index, "regime_adaptive"] = classify(
            g, up, down, drawdown, recovery
        )

    thresholds = pd.DataFrame(thresholds)

    # Month-end regimes for stock prediction
    df["month"] = df["dt"].dt.to_period("M").astype(str)

    monthly = (
        df.groupby(["market", "month"])
        .tail(1)
        .copy()
    )

    print("\n[ADAPTIVE THRESHOLDS]")
    print(thresholds.to_string(index=False))

    for method in ["fixed", "adaptive"]:

        column = f"regime_{method}"

        counts, ratios = distribution(df, column)
        monthly_counts, monthly_ratios = distribution(
            monthly, column
        )

        print(f"\n[{method.upper()} DAILY COUNTS]")
        print(counts)

        print(f"\n[{method.upper()} DAILY RATIOS %]")
        print(ratios)

        print(f"\n[{method.upper()} MONTHLY COUNTS]")
        print(monthly_counts)

        counts.to_csv(OUT / f"{method}_daily_counts.csv")
        ratios.to_csv(OUT / f"{method}_daily_ratios.csv")

        monthly_counts.to_csv(
            OUT / f"{method}_monthly_counts.csv"
        )

        monthly_ratios.to_csv(
            OUT / f"{method}_monthly_ratios.csv"
        )

        # Regime transition frequency
        transitions = []

        for (market, period), g in df.groupby(
            ["market", "period"]
        ):
            changes = (
                g[column].ne(g[column].shift()).sum() - 1
            )

            transitions.append({
                "market": market,
                "period": period,
                "days": len(g),
                "transitions": changes,
                "average_run_days": len(g) / (changes + 1)
            })

        transitions = pd.DataFrame(transitions)

        print(f"\n[{method.upper()} STABILITY]")
        print(transitions.to_string(index=False))

        transitions.to_csv(
            OUT / f"{method}_stability.csv",
            index=False
        )

    agreement = (
        df["regime_fixed"] == df["regime_adaptive"]
    ).mean()

    print(f"\nMethod agreement: {agreement:.2%}")

    df.to_csv(
        OUT / "market_regime_daily_comparison.csv",
        index=False
    )

    monthly.to_csv(
        OUT / "market_regime_monthly_comparison.csv",
        index=False
    )

    thresholds.to_csv(
        OUT / "market_regime_thresholds.csv",
        index=False
    )

    print("\nSTEP 2 COMPLETE")


if __name__ == "__main__":
    main()
