"""Explore dated liquidity and security eligibility on the shared price mapping."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from platform import python_version
import json

import matplotlib
import numpy as np
import pandas as pd
import pyarrow


PRICE = Path("data/processed/10_price_mapping/price_panel.parquet")
STATUS = Path("data/processed/09_pre_eda_financial_readiness/followup/research_input.parquet")
OUTPUT = Path("outputs/07_investment_universe_eda")
YEARS = range(2014, 2024)
KEY = ["dt", "code"]
DAY = ["dt", "market"]
SPELL = ["market", "code", "isin", "listing_date", "spell_id", "security_group", "share_class"]
SCENARIOS = {"no_cut": 0, "bottom_10": 0.10, "bottom_20": 0.20}
FIELDS = list(dict.fromkeys(SPELL + KEY + [
    "safe_security_id", "in_universe", "tradable", "volume", "r", "price_signal_eligible",
    "official_halt_start_confirmed", "halt_restricted_notice_known", "confirmed_halt_and_zero_volume",
    "all_session_turnover_usable_eod", "market_cap_usable_eod", "krx_turnover_krw", "krx_market_cap_krw",
    "reported_delisting_reason_on_date", "issuer_link_confirmed_asof",
]))
REQUIRED = {
    PRICE: "dd151f21d7312302f09c9a1a4f10111a1c2279b50f6221f6dacd7e68daad36c2",
    STATUS: "6d1a6805092e1db012cb8d660de9899a9b4733cd9469e777951a3919702b13ee",
}
FLAGS = [*SCENARIOS, "relative_size"]


def positive(values: pd.Series) -> pd.Series:
    return values.gt(0).fillna(False) & np.isfinite(values).fillna(False)


def liquidity_filters(frame: pd.DataFrame) -> pd.DataFrame:
    """Return same-market/session flags with the same verified-turnover denominator."""
    common = frame.share_class.eq("보통주") & frame.security_group.eq("주권")
    known_halt = (frame.halt_restricted_notice_known.fillna(False)
                  | frame.official_halt_start_confirmed.fillna(False)
                  | frame.confirmed_halt_and_zero_volume.fillna(False))
    in_scope = (common & frame.safe_security_id.fillna(False) & frame.in_universe.fillna(False)
                & frame.dt.ge(frame.listing_date).fillna(False))
    tradable = in_scope & ~known_halt & frame.tradable.fillna(False) & positive(frame.volume)
    valid_return = tradable & frame.price_signal_eligible.fillna(False) & np.isfinite(frame.r).fillna(False)
    usable_turnover = frame.all_session_turnover_usable_eod.fillna(False) & positive(frame.krx_turnover_krw)
    usable_cap = frame.market_cap_usable_eod.fillna(False) & positive(frame.krx_market_cap_krw)
    eligible = valid_return & usable_turnover
    flags = pd.DataFrame({
        "common_domestic": common, "known_halt": known_halt, "in_scope": in_scope, "tradable_day": tradable,
        "usable_return": valid_return, "usable_turnover": usable_turnover, "usable_cap": usable_cap,
        "no_cut": eligible,
    }, index=frame.index)
    pool = frame.loc[eligible, DAY + ["krx_turnover_krw"]]
    for name, cut in SCENARIOS.items():
        if cut:
            threshold = pool.groupby(DAY, observed=True).krx_turnover_krw.transform("quantile", q=cut)
            retained = pool.krx_turnover_krw.ge(threshold)
            flags[name] = retained.reindex(frame.index, fill_value=False)
    cap = frame.loc[eligible & usable_cap, DAY + ["krx_market_cap_krw"]]
    cap_rank = cap.groupby(DAY, observed=True).krx_market_cap_krw.rank(method="average", pct=True)
    size = np.ceil(cap_rank * 5).astype("int8").map(lambda n: f"Q{n}")
    flags["relative_size"] = size.reindex(frame.index).fillna("unknown").astype("category")
    return flags


def read_year(inputs: Path, year: int) -> pd.DataFrame:
    filters = [("dt", ">=", pd.Timestamp(year, 1, 1)), ("dt", "<", pd.Timestamp(year + 1, 1, 1))]
    prices = pd.read_parquet(inputs / PRICE, columns=FIELDS, filters=filters)
    # The common mapping does not export the STEP 09 resume marker.
    status = pd.read_parquet(inputs / STATUS, columns=KEY + ["resume_notice_flag"], filters=filters)
    if (prices.empty or not prices.dt.dt.year.eq(year).all() or prices.duplicated(KEY).any()
            or status.duplicated(KEY).any() or len(status) != len(prices)):
        raise ValueError(f"Unexpected dates or security-day keys in {year}")
    prices = prices.merge(status, on=KEY, validate="one_to_one", how="inner")
    if len(prices) != len(status):
        raise ValueError(f"Resume marker keys do not match the price panel in {year}")
    return prices


def coverage(frame: pd.DataFrame) -> pd.DataFrame:
    reasons = [
        ("class_unclassified", frame.share_class.isna() | frame.security_group.isna()),
        ("outside_domestic_common", ~frame.common_domestic),
        ("unsafe_identity", ~frame.safe_security_id.fillna(False)),
        ("outside_active_listing", ~frame.in_scope),
        ("known_halt", frame.known_halt),
        ("not_tradable", ~frame.tradable_day),
        ("return_unavailable", ~frame.usable_return),
        ("verified_turnover_unavailable", ~frame.usable_turnover),
    ]
    frame = frame.assign(reason=np.select(
        [mask.to_numpy(dtype=bool, na_value=False) for _, mask in reasons],
        [reason for reason, _ in reasons], default="eligible_no_cut"))
    event_flags = frame.assign(
        reported_exit_on_day=frame.reported_delisting_reason_on_date.notna(),
        positive_volume=positive(frame.volume), finite_price_return=np.isfinite(frame.r).fillna(False),
        confirmed_issuer=frame.issuer_link_confirmed_asof.fillna(False),
    )
    groups = ["market", "share_class", "security_group"]
    overall = event_flags.groupby(groups, dropna=False, observed=True)
    counts = overall[["positive_volume", "finite_price_return", "known_halt", "resume_notice_flag",
                      "reported_exit_on_day", "tradable_day", "usable_return", "usable_turnover", "usable_cap",
                      "confirmed_issuer", "no_cut"]].sum()
    counts["rows"] = overall.size()
    counts.columns = [f"count_{c}" for c in counts.columns]
    excluded = frame.groupby(groups + ["reason"], dropna=False, observed=True).size().unstack(fill_value=0)
    if not excluded.sum(axis=1).eq(counts.count_rows).all():
        raise AssertionError("Exclusions must reconcile to the input")
    return counts.join(excluded.add_prefix("first_reason_")).reset_index()


def distributions(frame: pd.DataFrame) -> pd.DataFrame:
    features = {"volume_shares": ("volume", "tradable_day"),
                "turnover_krw": ("krx_turnover_krw", "no_cut"),
                "market_cap_krw": ("krx_market_cap_krw", "usable_cap")}
    rows = []
    for metric, (column, eligibility) in features.items():
        eligible = frame.no_cut if metric == "market_cap_krw" else frame.tradable_day
        for market, pool in frame.loc[eligible].groupby("market", observed=True):
            values = pool.loc[pool[eligibility], column].dropna()
            quantiles = values.quantile([.05, .25, .5, .75, .95])
            rows.append({"market": market, "metric": metric, "reference_rows": len(pool), "valid_rows": len(values),
                         "p05": quantiles[.05], "p25": quantiles[.25], "median": quantiles[.5],
                         "p75": quantiles[.75], "p95": quantiles[.95]})
    return pd.DataFrame(rows)


def filters_by_group(base: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    rows = []
    cells = base[fields].drop_duplicates()
    for name in SCENARIOS:
        pool = base.loc[base[name]]
        grouped = pool.groupby(fields, observed=True, dropna=False)
        counts = grouped.agg(observations=("code", "size"), securities=("isin", "nunique"),
                             security_spells=("spell_key", "nunique"), active_days=("dt", "nunique"),
                             dated_issuer_rows=("issuer_link_confirmed_asof", "sum"))
        counts = cells.merge(counts.reset_index(), on=fields, how="left", validate="one_to_one")
        count_columns = ["observations", "securities", "security_spells", "active_days", "dated_issuer_rows"]
        counts[count_columns] = counts[count_columns].fillna(0).astype("int64")
        rows.append(counts.assign(scenario=name))
    result = pd.concat(rows, ignore_index=True)
    denominator = result.loc[result.scenario.eq("no_cut"), fields + ["observations"]]
    result = result.merge(denominator.rename(columns={"observations": "reference_observations"}),
                          on=fields, validate="many_to_one")
    result["retention"] = result.observations / result.reference_observations
    return result


def periods(frame: pd.DataFrame) -> pd.DataFrame:
    pool = frame.loc[frame.safe_security_id.fillna(False), SPELL + [
        "dt", "known_halt", "resume_notice_flag", "reported_delisting_reason_on_date", "tradable_day",
        "usable_return", *SCENARIOS,
    ]].copy()
    pool["reported_exit_on_day"] = pool.reported_delisting_reason_on_date.notna()
    count_fields = ["known_halt", "resume_notice_flag", "reported_exit_on_day", "tradable_day", "usable_return"]
    result = pool.groupby(SPELL, observed=True, dropna=False).agg(
        first_observed=("dt", "min"), last_observed=("dt", "max"), observed_days=("dt", "size"),
        **{f"{name}_days": (name, "sum") for name in count_fields})
    for name in SCENARIOS:
        kept = pool.loc[pool[name]]
        endpoints = kept.groupby(SPELL, observed=True, dropna=False).agg(
            **{f"{name}_first": ("dt", "min"), f"{name}_last": ("dt", "max"), f"{name}_days": ("dt", "size")})
        result = result.join(endpoints)
        result[f"{name}_days"] = result[f"{name}_days"].fillna(0).astype("int64")
    return result.reset_index()


def run(inputs: Path, destination: Path, main_commit: str) -> dict[str, pd.DataFrame]:
    hashes = {}
    for rel, expected in REQUIRED.items():
        with (inputs / rel).open("rb") as file:
            hashes[str(rel.as_posix())] = file_digest(file, "sha256").hexdigest()
        if hashes[rel.as_posix()] != expected:
            raise ValueError(f"The official input hash does not match: {rel}")
    coverage_parts, distribution_parts, period_parts, masks, checks = [], [], [], [], []
    for year in YEARS:
        frame = read_year(inputs, year)
        flags = liquidity_filters(frame)
        frame = frame.join(flags)
        if ((frame.bottom_20 & ~frame.bottom_10).any() or (frame.bottom_10 & ~frame.no_cut).any()
                or (frame.no_cut & (frame.known_halt | ~frame.in_scope | ~frame.usable_return)).any()):
            raise AssertionError(f"Filters or trade checks fail in {year}")
        if (frame.loc[frame.safe_security_id.fillna(False)].duplicated(["market", "isin", "dt"]).any()
                or frame.loc[frame.no_cut].duplicated(["isin", "dt"]).any()):
            raise AssertionError(f"Overlapping safe security identifiers in {year}")
        checks.append({"year": year, "input_rows": len(frame), "eligible_rows": int(frame.no_cut.sum()),
                       "duplicate_security_day": 0, "outside_period_rows": 0, "status_unmatched_rows": 0,
                       "invalid_inclusion_rows": 0, "non_nested_rows": 0})
        coverage_parts.append(coverage(frame).assign(year=year))
        distribution_parts.append(distributions(frame).assign(year=year))
        period_parts.append(periods(frame))
        result = frame.loc[frame.no_cut, ["dt", "market", "code", "isin", "listing_date", "spell_id",
                            "issuer_link_confirmed_asof", *FLAGS]].copy()
        masks.append(result.assign(year=year))
        print(f"{year}: {len(frame):,} input / {len(result):,} eligible security-days", flush=True)
    base = pd.concat(masks, ignore_index=True)
    base["spell_key"] = base.groupby(["market", "code", "isin", "listing_date", "spell_id"],
                                     observed=True, dropna=False).ngroup()
    base["total"] = "all"
    filter_table = pd.concat([
        filters_by_group(base, keys).assign(scope=scope)
        for scope, keys in [("all", ["total"]), ("year", ["year"]), ("market", ["market"]),
                            ("year_market", ["year", "market"])]
    ], ignore_index=True).drop(columns="total")
    composition = filters_by_group(base, ["year", "market", "relative_size"])
    composition["composition_fraction"] = composition.observations / composition.groupby(
        ["year", "market", "scenario"]).observations.transform("sum")
    chunks = pd.concat(period_parts, ignore_index=True)
    aggregators = {name: ("min" if "first" in name else "max" if "last" in name else "sum")
                   for name in chunks.columns if name not in SPELL}
    timeline = chunks.groupby(SPELL, observed=True, dropna=False).agg(aggregators).reset_index()
    if (timeline.bottom_20_days.gt(timeline.bottom_10_days).any()
            or timeline.bottom_10_days.gt(timeline.no_cut_days).any()
            or timeline.no_cut_days.gt(timeline.observed_days).any()):
        raise AssertionError("Security-spell counts do not reconcile")
    tables = {"availability": pd.concat(coverage_parts, ignore_index=True),
              "liquidity_distribution": pd.concat(distribution_parts, ignore_index=True),
              "filter_comparison": filter_table, "size_composition": composition,
              "security_periods": timeline, "validation": pd.DataFrame(checks)}
    check = tables["validation"]
    if len(base) != int(check.eligible_rows.sum()) or int(tables["availability"].count_rows.sum()) != check.input_rows.sum():
        raise AssertionError("Total coverage or eligible counts do not match")
    table_path = destination / "tables"
    table_path.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name == "availability":
            reason_columns = table.columns[table.columns.str.startswith("first_reason_")]
            table[reason_columns] = table[reason_columns].fillna(0).astype("int64")
        table.to_csv(table_path / f"{name}.csv", index=False, encoding="utf-8", date_format="%Y-%m-%d")
    with Path(__file__).open("rb") as file:
        code_hash = file_digest(file, "sha256").hexdigest()
    manifest = {"base_commit": main_commit, "input_sha256": hashes, "code_sha256": code_hash, "python": python_version(),
                "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
                "matplotlib": matplotlib.__version__, "years": list(YEARS), "cuts": SCENARIOS}
    (destination / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def plot(tables: dict[str, pd.DataFrame], destination: Path) -> list:
    """Write the same three figures returned to the notebook."""
    import matplotlib.pyplot as plt

    output = destination / "figures"
    output.mkdir(parents=True, exist_ok=True)
    colors = {"KOSPI": "#176B87", "KOSDAQ": "#B44928"}
    figures = []

    distribution = tables["liquidity_distribution"]
    fig, axes = plt.subplots(ncols=3, figsize=(12, 3.7), layout="constrained")
    for ax, (metric, title) in zip(axes, [
        ("volume_shares", "Volume (shares)"), ("turnover_krw", "Turnover (KRW)"),
        ("market_cap_krw", "Market capitalization (KRW)"),
    ]):
        for market, values in distribution.loc[distribution.metric.eq(metric)].groupby("market"):
            ax.plot(values.year, values["median"], color=colors[market], label=market)
            ax.fill_between(values.year, values.p25, values.p75, color=colors[market], alpha=.16)
        ax.set(title=title, yscale="log", xlabel="Year")
        ax.grid(axis="y", alpha=.15)
    axes[0].legend(frameon=False)
    fig.suptitle("Liquidity by market · median and interquartile range")
    figures.append(("liquidity_by_market", fig))

    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    group = tables["filter_comparison"]
    for (market, scenario), values in group.loc[group.scope.eq("year_market") & group.scenario.ne("no_cut")].groupby(
            ["market", "scenario"]):
        cut = scenario.split("_")[-1]
        ax.plot(values.year, 100 * values.retention, color=colors[market], linestyle="-" if cut == "10" else "--",
                marker="o", markersize=3, label=f"{market} · exclude {cut}%")
    ax.set(xlabel="Year", ylabel="Security-days retained (%)", title="Turnover filters vs. common baseline")
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y", alpha=.2)
    figures.append(("turnover_filter_retention", fig))

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    size = tables["size_composition"].groupby(["relative_size", "scenario"], observed=True).observations.sum().unstack()
    proportions = size.div(size.sum(axis=0), axis=1).mul(100)
    proportions.reindex(columns=list(SCENARIOS)).plot.bar(ax=ax, color=["#7B8A9C", "#176B87", "#B44928"], width=.8)
    ax.set(xlabel="Within-market-day size quintile (Q1 = smallest)", ylabel="Share of security-days (%)",
           title="Market-cap composition after turnover filtering")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["No cut", "Exclude 10%", "Exclude 20%"], frameon=False)
    ax.grid(axis="y", alpha=.2)
    figures.append(("size_composition", fig))
    for name, fig in figures:
        fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    return [fig for _, fig in figures]
