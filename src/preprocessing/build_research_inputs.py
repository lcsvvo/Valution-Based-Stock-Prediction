"""Build price and quarterly research inputs from the two DataGuide exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DAILY = {
    "거래일": "date", "종목코드": "ticker", "기준가(원)": "base",
    "시가(원)": "open", "종가(원)": "close", "거래량(주)": "volume",
    "시가총액(상장예정주식수 포함)(백만원)": "market_cap_million",
}
QUARTERLY = {
    "종목코드": "ticker", "회계연도": "fiscal_year", "회계분기": "fiscal_quarter",
    "결산월": "closing_month", "매출액(천원)": "sales",
    "영업이익(천원)": "operating_income", "총자산(천원)": "assets",
    "총자본(천원)": "equity", "BPS(원)": "bps", "ROE(당기순이익)(%)": "roe_pct",
    "ROA(영업이익)(%)": "roa_pct", "영업이익률(%)": "operating_margin_pct",
    "부채비율(%)": "debt_ratio_pct",
}
SPLIT_CUTOFF = pd.Timestamp("2024-01-01")
LIMIT_CHANGE = pd.Timestamp("2015-06-15")


def validate_keys(frame, key):
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"Missing or duplicate keys: {key}")


def daily_flags(frame):
    frame = frame.rename(columns=DAILY)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    validate_keys(frame, ["ticker", "date"])
    frame = frame.sort_values(["date", "ticker"], ignore_index=True)
    calendar = frame["date"].drop_duplicates()
    previous_date = pd.Series(calendar.shift().array, index=calendar.array)
    frame["split"] = pd.Categorical(np.where(frame["date"].lt(SPLIT_CUTOFF), "development", "holdout"))
    by_ticker = frame.groupby("ticker", sort=False, observed=True)
    adjacent = by_ticker["date"].shift().eq(frame["date"].map(previous_date))
    previous_close = by_ticker["close"].shift().where(adjacent)
    previous_volume = by_ticker["volume"].shift().where(adjacent)
    has_price = frame["close"].gt(0)
    active = has_price & frame["volume"].gt(0)
    previous_active = previous_close.gt(0) & previous_volume.gt(0)
    band = np.where(frame["date"].lt(LIMIT_CHANGE), 0.15, 0.30)

    frame["previous_close"] = previous_close
    frame["base_return"] = frame["close"].where(has_price).div(frame["base"].where(frame["base"].gt(0))).sub(1)
    frame["raw_return"] = frame["close"].where(has_price).div(previous_close.where(previous_close.gt(0))).sub(1)
    frame["base_change"] = frame["base"].gt(0) & previous_close.gt(0) & frame["base"].ne(previous_close)
    frame["base_limit_review"] = frame["base_return"].abs().gt(band + 1e-10)
    frame["raw_limit_review"] = frame["raw_return"].abs().gt(band + 1e-10)
    frame["zero_volume_with_price"] = has_price & frame["volume"].eq(0)
    frame["after_inactive_row"] = active & adjacent & ~previous_active
    frame["no_price_market_date"] = ~has_price.groupby(frame["date"]).transform("any")
    first_price = frame["date"].where(has_price).groupby(frame["ticker"], observed=True).transform("min")
    frame["before_first_price"] = frame["date"].lt(first_price)
    frame["valid_cap"] = frame["market_cap_million"].where(frame["market_cap_million"].gt(0))
    frame["review_pass"] = (
        active & previous_active & frame["base"].gt(0)
        & ~frame["base_change"] & ~frame["base_limit_review"]
    )
    # Observed one-day price return for the initial price network, before market/industry controls.
    frame["network_return"] = frame["raw_return"].where(frame["review_pass"])
    return frame


def quarterly_features(frame):
    frame = frame.rename(columns=QUARTERLY)
    key = ["ticker", "fiscal_year", "fiscal_quarter"]
    validate_keys(frame, key)
    if not frame["fiscal_quarter"].between(1, 4).all():
        raise ValueError("Fiscal quarter must be between 1 and 4")
    frame = frame.sort_values(key, ignore_index=True)
    prior = frame[key + ["closing_month", "sales", "operating_income", "assets"]].copy()
    prior["fiscal_year"] += 1
    prior = prior.rename(columns={name: f"prior_{name}" for name in ["closing_month", "sales", "operating_income", "assets"]})
    frame = frame.merge(prior, how="left", on=key, validate="one_to_one")
    comparable = frame["closing_month"].eq(12) & frame["prior_closing_month"].eq(12)
    frame["sales_yoy"] = frame["sales"].where(comparable & frame["sales"].ge(0)).div(
        frame["prior_sales"].where(frame["prior_sales"].gt(0))
    ).sub(1)
    frame["op_income_yoy_over_prior_assets"] = frame["operating_income"].sub(frame["prior_operating_income"]).where(
        comparable
    ).div(frame["prior_assets"].where(frame["prior_assets"].gt(0)))
    frame["positive_bps"] = frame["bps"].gt(0)
    frame["available_on"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    return frame


def run(daily_path, quarterly_path, out, read=pd.read_parquet):
    out.mkdir(parents=True, exist_ok=True)
    partitions = out / "daily"
    partitions.mkdir(exist_ok=True)
    daily = daily_flags(read(daily_path, columns=list(DAILY)))
    quarterly = quarterly_features(read(quarterly_path, columns=list(QUARTERLY)))
    metrics = {
        "daily_rows": len(daily),
        "daily_tickers": daily["ticker"].nunique(),
        "first_price_not_yet_observed": int(daily["before_first_price"].sum()),
        "zero_volume_with_price": int(daily["zero_volume_with_price"].sum()),
        "base_change_review": int(daily["base_change"].sum()),
        "base_limit_review": int(daily["base_limit_review"].sum()),
        "raw_limit_review": int(daily["raw_limit_review"].sum()),
        "network_return_present": int(daily["network_return"].notna().sum()),
        "network_return_development": int(daily.loc[daily["split"].eq("development"), "network_return"].count()),
        "quarterly_rows": len(quarterly),
        "sales_yoy_present": int(quarterly["sales_yoy"].count()),
        "op_income_change_present": int(quarterly["op_income_yoy_over_prior_assets"].count()),
        "both_changes_present": int(quarterly[["sales_yoy", "op_income_yoy_over_prior_assets"]].notna().all(axis=1).sum()),
        "verified_release_dates": int(quarterly["available_on"].count()),
    }
    pd.Series(metrics, name="count").rename_axis("metric").to_csv(out / "summary.csv")
    daily.loc[daily["no_price_market_date"], ["date"]].drop_duplicates().to_csv(out / "dates_without_prices.csv", index=False)
    for year, rows in daily.groupby(daily["date"].dt.year, sort=True):
        rows.to_csv(partitions / f"daily_{year}.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
    quarterly.to_csv(out / "quarterly_features.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=Path("data/raw/daily.parquet"))
    parser.add_argument("--quarterly", type=Path, default=Path("data/raw/quarterly.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/contagion"))
    args = parser.parse_args()
    run(args.daily, args.quarterly, args.out)
