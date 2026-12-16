"""Compare STEP 10 and STEP 11 with receipt-version and decision-date coverage."""

from collections import Counter
from contextlib import closing
from datetime import timedelta
import json
from decimal import Decimal
from itertools import groupby
from pathlib import Path
import sqlite3
from zipfile import is_zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.preprocessing.filing_availability import next_session
from src.preprocessing.filing_facts import EQUITY, INCOME, METRICS, OF_EQUITY, OF_INCOME, OPERATING, REVENUE


ROOT = Path(__file__).resolve().parents[2]
RECEIPT_COLUMNS = (
    "rcept_no", "ticker", "corp_code", "report_period_end", "receipt_date", "available_date",
    "correction_tag", "collection_status", "repair_status", "missing_accounts", "verification_issues",
)
FACT_COLUMNS = (
    "rcept_no", "metric", "fs_div", "currency", "start", "end", "amount", "duration",
    "period_role", "report_period_end", "precision_unit", "recovery_method",
)
PAIR_KEY = ["rcept_no", "metric"]
CUTOFF = pd.Timestamp("2024-01-01")
COVERAGE_START = pd.Timestamp("2014-01-01")
COVERAGE_END = pd.Timestamp("2027-01-01")
MARKET_CAP = "시가총액(상장예정주식수 포함)(백만원)"
INDUSTRY = "data/processed/industry/industry_panel_v2.parquet"
UNMAPPED = "outputs/10_filing_financials/tables/unmapped_requests.csv"
QUARTERS = {"quarter", "quarter_and_ytd"}


def read_projected(path, columns):
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, usecols=lambda name: name in columns)
    schema = pq.ParquetFile(path).schema_arrow.names
    return pd.read_parquet(path, columns=[name for name in columns if name in schema])


def read_receipts(path):
    receipts = read_projected(path, RECEIPT_COLUMNS)
    if not receipts.rcept_no.str.fullmatch(r"[0-9]{14}").fillna(False).all():
        raise ValueError("receipt keys must contain 14 digits")
    if receipts.rcept_no.duplicated().any():
        raise ValueError("duplicate receipt key")
    for column in ("report_period_end", "receipt_date", "available_date"):
        receipts[column] = pd.to_datetime(receipts[column], errors="coerce")
    return receipts


def read_current(path):
    path = Path(path)
    available = pq.ParquetFile(path).schema_arrow.names
    facts = pd.read_parquet(
        path, columns=[name for name in FACT_COLUMNS if name in available],
        filters=[("period_role", "=", "current"), ("metric", "in", [*METRICS, OF_EQUITY, OF_INCOME])],
    )
    for column in ("start", "end", "report_period_end"):
        facts[column] = pd.to_datetime(facts[column], errors="coerce")
    return facts.loc[facts.end.eq(facts.report_period_end) & facts.amount.notna()].copy()


def current_coverage(facts):
    """Return unique CFS receipt and account pairs, independent of period-duration multiplicity."""
    return facts.loc[facts.fs_div.eq("CFS") & facts.metric.isin(METRICS), PAIR_KEY].drop_duplicates()


def sqlite_baseline(path):
    """Read the immutable STEP 10 snapshot, including precise current CFS presence."""
    statuses, presence, conflicts, fact_count = Counter(), set(), 0, 0
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for receipt, status, raw_record, raw_facts in connection.execute(
            "SELECT receipt, status, record, facts FROM filing"
        ):
            record, facts = json.loads(raw_record), json.loads(raw_facts)
            if receipt != record["rcept_no"] or status != record["collection_status"]:
                raise ValueError(f"inconsistent SQLite receipt record: {receipt}")
            statuses[status] += 1
            if record.get("verification_issues"):
                conflicts += 1
            fact_count += len(facts)
            presence.update(
                (receipt, fact["metric"]) for fact in facts
                if fact["fs_div"] == "CFS" and fact["period_role"] == "current"
                and fact["metric"] in METRICS and fact.get("amount") not in (None, "")
                and fact.get("end") == record.get("report_period_end")
            )
    return statuses, presence, conflicts, fact_count


def presence_grid(receipts, base, repaired, pr33):
    grid = receipts[["rcept_no", "ticker", "report_period_end", "available_date"]].merge(
        pd.DataFrame({"metric": METRICS}), how="cross"
    )
    for column, pairs in (("baseline_present", base), ("repaired_present", repaired), ("pr33_candidate", pr33)):
        grid = grid.merge(pairs.assign(**{column: True}), on=PAIR_KEY, how="left", validate="one_to_one")
        grid[column] = grid[column].eq(True)
    grid["recovered"] = grid.repaired_present & ~grid.baseline_present
    return grid


def industry_at_period(periods, path):
    if inventory_file(path)[0] != "parquet":
        return pd.DataFrame(index=periods.index).assign(industry="unknown", size="unknown")
    panel = pd.read_parquet(path, columns=["date", "stock_code", "common_sector", "market_cap"])
    panel = panel.rename(columns={"stock_code": "ticker", "common_sector": "industry"})
    panel["date"] = pd.to_datetime(panel.date).astype(periods.report_period_end.dtype)
    panel = panel.sort_values(["date", "ticker"]).drop_duplicates(["date", "ticker"], keep=False)
    panel = panel.loc[panel.market_cap.gt(0)].copy()
    ranks = panel.groupby("date").market_cap.rank(pct=True)
    panel["size"] = pd.cut(ranks, [0, .25, .5, .75, 1], labels=["Q1_small", "Q2", "Q3", "Q4_large"])
    left = periods[["ticker", "report_period_end"]].assign(row=np.arange(len(periods)))
    left = left.dropna(subset=["report_period_end"]).sort_values(["report_period_end", "ticker"])
    match = pd.merge_asof(
        left, panel, left_on="report_period_end", right_on="date", by="ticker",
        direction="backward", tolerance=pd.Timedelta(days=100),
    ).set_index("row").reindex(range(len(periods)))
    match.index = periods.index
    return match[["industry", "size"]].astype("string").fillna("unknown")


def split_for(dates):
    return pd.Series(np.select(
        [
            dates.ge(COVERAGE_START) & dates.lt(CUTOFF),
            dates.ge(CUTOFF) & dates.lt(COVERAGE_END),
        ],
        ["development", "evaluation"],
        default="outside_or_unknown",
    ), index=dates.index)


def coverage_rows(grid, scope):
    rows = []
    flags = ["baseline_present", "pr33_candidate", "repaired_present", "recovered"]
    for dimension in ("metric", "year", "split", "industry", "size"):
        for (label, metric), group in grid.groupby([dimension, "metric"] if dimension != "metric" else ["metric", "metric"]):
            counts = group[flags].sum()
            prior_gap = group.pr33_candidate & ~group.baseline_present
            overlap = int((prior_gap & group.recovered).sum())
            additional = int((~group.pr33_candidate & group.recovered).sum())
            after_pr33 = len(group) - int(counts.baseline_present) - int(prior_gap.sum())
            rows.append({
                "denominator": scope, "group_by": dimension, "group": label, "metric": metric,
                "target_pairs": len(group), "baseline_missing": len(group) - int(counts.baseline_present),
                "pr33_candidate_missing": int(prior_gap.sum()),
                "recovered_overlap_pr33": overlap, "recovered_outside_pr33": additional,
                "missing_after_pr33_candidates": after_pr33,
                "additional_recovery_share": additional / after_pr33 if after_pr33 else None,
                "recovered": int(counts.recovered), "repaired_missing": len(group) - int(counts.repaired_present),
                "baseline_missing_share": 1 - counts.baseline_present / len(group),
                "repaired_missing_share": 1 - counts.repaired_present / len(group),
            })
    return rows


def initial_releases(receipts):
    valid = receipts.loc[
        receipts.report_period_end.lt(receipts.receipt_date)
        & receipts.receipt_date.lt(receipts.available_date)
        & receipts.rcept_no.str[:8].eq(receipts.receipt_date.dt.strftime("%Y%m%d"))
    ].copy()
    keys = ["ticker", "corp_code", "report_period_end"]
    originals = valid.loc[valid.correction_tag.fillna("").eq("")].copy()
    first = originals.groupby(keys).receipt_date.transform("min")
    anchors = originals.loc[originals.receipt_date.eq(first)].drop_duplicates(keys, keep=False)
    return valid, anchors


def market_data(path, decisions):
    trades, caps = set(), []
    if not Path(path).is_file():
        return pd.DatetimeIndex([]), pd.DataFrame(columns=["ticker", "available_date", "market_cap"])
    lookup = pd.MultiIndex.from_frame(decisions[["ticker", "available_date"]].drop_duplicates())
    ticker, trade_date = "종목코드", "거래일"
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=250_000, columns=[ticker, trade_date, MARKET_CAP]):
        values = batch.to_pandas().rename(columns={ticker: "ticker", trade_date: "available_date", MARKET_CAP: "market_cap"})
        values["available_date"] = pd.to_datetime(values.available_date)
        trades.update(values.available_date.unique())
        needed = pd.MultiIndex.from_frame(values[["ticker", "available_date"]]).isin(lookup)
        caps.append(values.loc[needed])
    caps = pd.concat(caps, ignore_index=True).drop_duplicates().drop_duplicates(["ticker", "available_date"], keep=False)
    return pd.DatetimeIndex(sorted(trades)), caps


def receipt_facts(current):
    """Keep amounts as signed numbers only for availability checks and simulate each receipt independently."""
    local = current.copy()
    local["amount"] = pd.to_numeric(local.amount, errors="coerce")
    local = local[np.isfinite(local.amount)]
    local["metric"] = local.metric.replace({OF_EQUITY: EQUITY, OF_INCOME: INCOME})
    columns = ["rcept_no", "fs_div", "metric", "currency", "start", "end", "duration", "amount"]
    return {
        receipt: list(group.itertuples(index=False, name=None))
        for receipt, group in local[columns].drop_duplicates().groupby("rcept_no", sort=False)
    }


def single_amount(facts, scope, metric, currency, durations):
    values = {(start, end, amount) for _, div, name, cur, start, end, duration, amount in facts
              if (div, name, cur) == (scope, metric, currency) and duration in durations}
    return next(iter(values)) if len(values) == 1 else None


def reporting_quarter(facts, preceding, scope, metric, currency):
    direct = single_amount(facts, scope, metric, currency, QUARTERS)
    if direct is not None:
        return direct
    cumulative = single_amount(facts, scope, metric, currency, {"ytd", "annual"})
    earlier = single_amount(preceding, scope, metric, currency, {"ytd", "quarter_and_ytd"})
    if not (cumulative and earlier and pd.notna(cumulative[0]) and cumulative[0] == earlier[0]):
        return None
    start, end = earlier[1] + timedelta(days=1), cumulative[1]
    if not 75 <= (end - start).days <= 105:
        return None
    return start, end, cumulative[2] - earlier[2]


def continuous_quarters(four, scope, metric, currency, preceding=()):
    periods = [reporting_quarter(facts, previous, scope, metric, currency)
               for facts, previous in zip(four, (preceding, *four[:3]))]
    if len(periods) != 4 or any(period is None for period in periods):
        return None
    if any(pd.isna(start) or not 75 <= (end - start).days <= 105 for start, end, _ in periods):
        return None
    if any(a[1] + timedelta(days=1) != b[0] for a, b in zip(periods, periods[1:])):
        return None
    return periods[0][0], sum(period[2] for period in periods)


def research_conditions(current, earlier, equity_at_start, *, scope, market_cap):
    currencies = {cur for _, div, _, cur, *_ in current if div == scope}
    selected = next(iter(currencies)) if len(currencies) == 1 else None
    present = {metric for _, div, metric, currency, *_ in current if (div, currency) == (scope, selected)}
    four = [*earlier[-3:], current] if len(earlier) >= 3 else []
    preceding = earlier[-4] if len(earlier) >= 4 else ()
    windows = {
        metric: continuous_quarters(four, scope, metric, selected, preceding) if four else None
        for metric in (REVENUE, OPERATING, INCOME)
    }
    ttm = windows[INCOME]
    annual = single_amount(current, scope, INCOME, selected, {"annual"})
    if ttm is None and annual and pd.notna(annual[0]) and 350 <= (annual[1] - annual[0]).days <= 380:
        ttm = annual[0], annual[2]
    end_equity = single_amount(current, scope, EQUITY, selected, {"instant"})
    opening = equity_at_start(ttm[0] - timedelta(days=1), scope, selected) if ttm else None
    same_market_currency = pd.notna(market_cap) and market_cap > 0 and selected == "KRW"
    return {
        "four_metrics_same_scope_currency": set(METRICS) <= present,
        "comparable_krw_revenue_and_operating_income": selected == "KRW" and {REVENUE, OPERATING} <= present,
        "four_continuous_revenue_quarters": windows[REVENUE] is not None,
        "four_continuous_operating_income_quarters": windows[OPERATING] is not None,
        "four_continuous_net_income_quarters": windows[INCOME] is not None,
        "pbr_inputs": bool(same_market_currency and end_equity and end_equity[2] > 0),
        "roe_inputs": bool(ttm and opening and opening[2] > 0 and end_equity and end_equity[2] > 0),
        "per_inputs": bool(same_market_currency and ttm and ttm[1] > 0),
        # TTM revenue only from four continuous same-scope quarters; financial income lines are not revenue.
        "psr_inputs": bool(same_market_currency and windows[REVENUE] and windows[REVENUE][1] > 0),
    }


def research_comparison(valid, anchors, current):
    by_receipt = receipt_facts(current)
    anchor_lookup = {row.rcept_no: row for row in anchors.itertuples(index=False)}
    output = []
    for _, issuer in valid.groupby(["ticker", "corp_code"], sort=False):
        issuer = issuer.sort_values(["available_date", "receipt_date", "rcept_no"])
        selected = {}
        events = issuer.itertuples(index=False)
        for _, events_on_day in groupby(events, key=lambda row: row.available_date):
            event = list(events_on_day)
            latest = {}
            for row in event:
                key = row.report_period_end
                stored = latest.get(key)
                if stored is None or stored[0] < row.receipt_date:
                    latest[key] = row.receipt_date, row.rcept_no
                elif stored[0] == row.receipt_date:
                    latest[key] = row.receipt_date, None
            selected.update((period, receipt) for period, (_, receipt) in latest.items())
            for row in event:
                item = anchor_lookup.get(row.rcept_no)
                if item is None:
                    continue
                scope = "OFS" if getattr(item, "repair_status", "") == "complete_ofs_only" else "CFS"
                period = item.report_period_end
                prior = sorted(end for end in selected if end < period)[-4:]
                metrics = research_conditions(
                    by_receipt.get(row.rcept_no, []), [by_receipt.get(selected[end], []) for end in prior],
                    lambda end, scope, currency: single_amount(
                        by_receipt.get(selected.get(end), []), scope, EQUITY, currency, {"instant"}
                    ), scope=scope, market_cap=item.market_cap,
                )
                output.append({"rcept_no": row.rcept_no, **metrics})
    return pd.DataFrame(output)


def research_rows(decisions, first, second, review=None):
    features = [column for column in first if column != "rcept_no"]
    rows = []
    if not features:
        return pd.DataFrame()
    # Count issuer-quarter observations. Available dates define the development/evaluation split.
    matched = decisions.merge(first, on="rcept_no", validate="one_to_one")
    matched = matched.merge(second, on="rcept_no", suffixes=("_before", "_after"), validate="one_to_one")
    matched["all"] = "all"
    for dimension in ("all", "split", "industry", "size"):
        for label, group in matched.groupby(dimension):
            for feature in features:
                before, after = int(group[feature + "_before"].sum()), int(group[feature + "_after"].sum())
                rows.append({
                    "group_by": dimension, "group": label, "check": feature, "company_quarters": len(group),
                    "baseline_available": before, "repaired_available": after,
                    "baseline_share": before / len(group), "repaired_share": after / len(group),
                })
    if review is not None:
        for label, column in (("A_review_sample", "a_days"), ("B_peer_review_sample", "b_peer_days")):
            identifiers = set(review.loc[review[column].gt(0), "rcept_no"])
            group = matched[matched.rcept_no.isin(identifiers)]
            if group.empty:
                continue
            for feature in features:
                before, after = int(group[feature + "_before"].sum()), int(group[feature + "_after"].sum())
                rows.append({"group_by": "pr33_review_sample", "group": label, "check": feature,
                             "company_quarters": len(group), "baseline_available": before, "repaired_available": after,
                             "baseline_share": before / len(group), "repaired_share": after / len(group)})
    return pd.DataFrame(rows)


def vendor_comparison(path, current, receipts):
    """Compare December-year-end vendor data without promoting vendor figures to research inputs."""
    fields = {"매출액(천원)": REVENUE, "영업이익(천원)": OPERATING,
              "당기순이익(천원)": INCOME, "총자본(천원)": EQUITY}
    vendor = pd.read_parquet(path, columns=["종목코드", "회계연도", "회계분기", "결산월", *fields])
    vendor = vendor.loc[pd.to_numeric(vendor["결산월"], errors="coerce").eq(12)].rename(columns={"종목코드": "ticker", **fields})
    vendor["report_period_end"] = (
        pd.to_datetime({"year": pd.to_numeric(vendor["회계연도"], errors="coerce"),
                        "month": pd.to_numeric(vendor["회계분기"], errors="coerce") * 3, "day": 1}, errors="coerce")
        + pd.offsets.MonthEnd()
    )
    keys = ["ticker", "report_period_end"]
    vendor = vendor.drop_duplicates(keys, keep=False).melt(id_vars=keys, value_vars=METRICS, var_name="metric",
                                                         value_name="vendor_amount")
    observed = current.loc[current.currency.eq("KRW") & current.fs_div.eq("CFS") & (
        current.duration.isin(QUARTERS) | (current.duration.eq("instant") & current.metric.eq(EQUITY))
    )].merge(receipts[["rcept_no", "ticker"]], on="rcept_no", validate="many_to_one")
    merged = observed.merge(vendor.dropna(subset=["vendor_amount"]), on=[*keys, "metric"], validate="many_to_one")
    merged["official_amount"] = pd.to_numeric(merged.amount, errors="coerce")
    merged["within_rounding"] = (merged.official_amount - merged.vendor_amount * 1000).abs().le(
        (pd.to_numeric(merged.precision_unit, errors="coerce") + 1000) / 2
    )
    result = merged.groupby("metric").within_rounding.agg(["size", "sum"]).reset_index()
    return result.rename(columns={"size": "compared_facts", "sum": "within_combined_rounding"})


def inventory_file(path):
    path = Path(path)
    if not path.is_file():
        return "missing", None
    with path.open("rb") as handle:
        magic = handle.read(64)
    if magic.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return "lfs_pointer", path.stat().st_size
    if magic.startswith(b"PAR1"):
        return "parquet", path.stat().st_size
    if magic.startswith(b"SQLite format 3"):
        return "sqlite", path.stat().st_size
    return "file", path.stat().st_size


def archive_inventory(cache, receipts):
    by_name = {path.stem for path in Path(cache).rglob("*.zip") if is_zipfile(path)}
    incomplete = receipts.loc[~receipts.collection_status.eq("complete"), "rcept_no"]
    return {
        "check": "archive_inventory", "source": Path(cache).name, "unique_valid_zip_names": len(by_name),
        "baseline_receipts": int(receipts.rcept_no.isin(by_name).sum()),
        "incomplete_receipts": int(incomplete.isin(by_name).sum()),
    }


def write_coverage_reports(output, baseline_receipts, baseline_facts, repaired_receipts, repaired_facts, *,
                           provenance=None, pr33=None, baseline_db=None, root=ROOT, raw_dir=None, archive_paths=()):
    """Write compact coverage tables and independently compare available STEP 10 inputs."""
    output, root = Path(output), Path(root)
    output.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir) if raw_dir is not None else root / "data/raw"
    base_receipts, after_receipts = read_receipts(baseline_receipts), read_receipts(repaired_receipts)
    base, after = read_current(baseline_facts), read_current(repaired_facts)
    base_pairs, after_pairs = current_coverage(base), current_coverage(after)
    write_provenance_checks(output, baseline_facts, repaired_facts, after, provenance, after_receipts, pr33)
    base_set, after_set = map(set, (base_pairs.itertuples(index=False, name=None), after_pairs.itertuples(index=False, name=None)))
    if base_set - after_set:
        raise ValueError("a STEP 10 CFS receipt-account pair disappeared after repair")
    if not set(base_receipts.rcept_no) <= set(after_receipts.rcept_no):
        raise ValueError("a STEP 10 receipt disappeared after repair")
    pr33_facts = read_current(pr33) if pr33 is not None else None
    pr33_pairs = current_coverage(pr33_facts) if pr33_facts is not None else base_pairs.head(0)
    grid = presence_grid(after_receipts, base_pairs, after_pairs, pr33_pairs)
    grid["year"] = grid.report_period_end.dt.year.astype("Int64").astype("string").fillna("unknown")
    grid["split"] = split_for(grid.available_date)
    grid = grid.join(industry_at_period(grid, root / INDUSTRY))
    fixed = grid[grid.rcept_no.isin(base_receipts.rcept_no)]
    rows = coverage_rows(fixed, "fixed_step10") + coverage_rows(grid, "expanded")
    for field, frame, phase in (
        ("collection_status", base_receipts, "baseline"), ("repair_status", after_receipts, "repaired"),
    ):
        if field in frame:
            rows.extend({"denominator": phase, "group_by": "receipt_status", "group": status,
                         "target_pairs": count} for status, count in frame[field].value_counts().items())
    if provenance is not None and Path(provenance).is_file():
        methods = read_projected(provenance, [*PAIR_KEY, "fs_div", "end", "report_period_end", "recovery_method"])
        matched = methods.loc[methods.fs_div.eq("CFS") & methods.end.eq(methods.report_period_end)].merge(
            grid.loc[grid.recovered, PAIR_KEY], on=PAIR_KEY
        )
        order = {"direct_xbrl": 0, "direct_document": 1, "alternative_official_source": 2,
                 "financial_statement_api": 3, "major_accounts_api": 4, "accounting_identity": 5}
        matched["priority"] = matched.recovery_method.map(order).fillna(5)
        matched = matched.sort_values(PAIR_KEY + ["priority"]).drop_duplicates(PAIR_KEY)
        rows.extend({"denominator": "expanded", "group_by": "recovery_method", "group": method, "metric": metric,
                     "recovered": count} for (method, metric), count in matched.groupby(["recovery_method", "metric"]).size().items())
    pd.DataFrame(rows).to_csv(output / "recovery_coverage.csv", index=False, encoding="utf-8-sig")

    checks = [{"check": "collection_status", "source": "parquet", "group": status, "count": count}
              for status, count in base_receipts.collection_status.value_counts().items()]
    checks.extend({"check": "missing_cfs_account", "source": "parquet", "group": metric, "count": int(count)}
                  for metric, count in fixed.groupby("metric").baseline_present.apply(lambda present: (~present).sum()).items())
    checks.append({"check": "collection_status", "source": "parquet", "group": "pending", "count": 0})
    if "verification_issues" in base_receipts:
        checks.append({"check": "receipts_with_parser_or_source_conflict", "source": "parquet",
                       "count": int(base_receipts.verification_issues.fillna("").ne("").sum())})
    if baseline_db is not None and inventory_file(baseline_db)[0] == "sqlite":
        status, db_pairs, db_conflicts, fact_rows = sqlite_baseline(baseline_db)
        checks.extend({"check": "collection_status", "source": "sqlite", "group": group, "count": count}
                      for group, count in status.items())
        checks.extend([
            {"check": "receipts_with_parser_or_source_conflict", "source": "sqlite", "count": db_conflicts},
            {"check": "full_fact_rows", "source": "sqlite", "count": fact_rows},
            {"check": "cfs_presence_key_difference", "source": "sqlite_vs_parquet",
             "count": len(base_set.symmetric_difference(db_pairs))},
        ])
    if (root / UNMAPPED).is_file():
        unmapped = pd.read_csv(root / UNMAPPED, usecols=["reason"])
        checks.extend({"check": "unmapped_request", "source": "step10_csv", "group": reason, "count": count}
                      for reason, count in unmapped.reason.value_counts().items())
    if pr33_facts is not None:
        checks.extend([
            {"check": "current_candidate_rows", "source": "pr33_parquet", "count": len(pr33_facts)},
            {"check": "candidate_receipts", "source": "pr33_parquet", "count": pr33_facts.rcept_no.nunique()},
            {"check": "receipts_outside_baseline", "source": "pr33_parquet",
             "count": pr33_facts.loc[~pr33_facts.rcept_no.isin(base_receipts.rcept_no), "rcept_no"].nunique()},
            {"check": "baseline_missing_pairs_observed", "source": "pr33_parquet",
             "count": int((fixed.pr33_candidate & ~fixed.baseline_present).sum())},
        ])
    pd.DataFrame(checks).to_csv(output / "baseline_coverage.csv", index=False, encoding="utf-8-sig")

    files = {"baseline_receipts": baseline_receipts, "baseline_facts": baseline_facts,
             "baseline_sqlite": baseline_db, "pr33_facts": pr33, "daily": raw / "daily.parquet",
             "quarterly": raw / "quarterly.parquet", "dart_filings": raw / "dart/filings.parquet",
             "dart_major_accounts": raw / "dart/fin_multi.parquet",
             "disclosure_dates": root / "data/processed/financial_disclosure_dates.parquet"}
    inventory = [{"check": "input", "source": name, "format": kind, "bytes": size}
                 for name, path in files.items() if path is not None for kind, size in [inventory_file(path)]]
    inventory.extend(archive_inventory(path, base_receipts) for path in archive_paths)
    pd.DataFrame(inventory).to_csv(output / "source_inventory.csv", index=False, encoding="utf-8-sig")

    valid_after, _ = initial_releases(after_receipts)
    valid, anchors = initial_releases(base_receipts)
    sessions, caps = market_data(raw / "daily.parquet", anchors)
    if len(sessions) and provenance is not None:
        write_timing_checks(output / "verification_checks.csv", provenance, sessions)
    if len(sessions):
        anchors = anchors.loc[next_session(anchors.receipt_date, sessions).eq(anchors.available_date)]
    if anchors.empty:
        return
    anchors = anchors.merge(caps, on=["ticker", "available_date"], how="left", validate="many_to_one")
    anchors["split"] = split_for(anchors.available_date)
    anchors = anchors.loc[anchors.split.ne("outside_or_unknown")].reset_index(drop=True)
    anchors = anchors.join(industry_at_period(anchors, root / INDUSTRY))
    repaired_anchors = anchors.drop(columns=["repair_status"], errors="ignore")
    if "repair_status" in after_receipts:
        repaired_anchors = repaired_anchors.merge(after_receipts[["rcept_no", "repair_status"]], on="rcept_no")
    first, second = research_comparison(valid, anchors, base), research_comparison(valid_after, repaired_anchors, after)
    candidate_review = Path(pr33).with_name("candidate_gap_review.csv") if pr33 else None
    review = pd.read_csv(candidate_review, dtype={"rcept_no": str}) if candidate_review and candidate_review.is_file() else None
    research_rows(anchors, first, second, review).to_csv(output / "research_coverage.csv", index=False, encoding="utf-8-sig")
    if inventory_file(raw / "quarterly.parquet")[0] == "parquet":
        vendor_comparison(raw / "quarterly.parquet", after, after_receipts).to_csv(
            output / "quarterly_comparison.csv", index=False, encoding="utf-8-sig"
        )

def write_provenance_checks(output, baseline_facts, repaired_facts, after, provenance, receipts, pr33):
    """Verify exact baseline preservation and compare candidate rows on full fiscal keys."""
    original = pq.ParquetFile(baseline_facts)
    combined = pq.ParquetFile(repaired_facts)
    names = original.schema_arrow.names
    unchanged = 0
    for left, right in zip(original.iter_batches(batch_size=100_000),
                           combined.iter_batches(batch_size=100_000, columns=names)):
        if left.num_rows < right.num_rows:
            right = right.slice(0, left.num_rows)
        if not left.equals(right, check_metadata=False):
            raise ValueError(f"baseline facts changed after row {unchanged}")
        unchanged += left.num_rows
    if unchanged != original.metadata.num_rows:
        raise ValueError("baseline facts are truncated")
    if provenance is None:
        return
    fresh = pd.read_parquet(provenance)
    if combined.metadata.num_rows != unchanged + len(fresh):
        raise ValueError("combined row count does not match original and recovery provenance")
    key = ["rcept_no", "fs_div", "metric", "currency", "start", "end"]
    if fresh.duplicated(key).any():
        raise ValueError("duplicate recovery keys")
    if len(fresh):
        received = pd.to_datetime(fresh.receipt_date)
        available = pd.to_datetime(fresh.available_date)
        ends = pd.to_datetime(fresh.end)
        if not (ends.lt(received) & received.lt(available) & fresh.rcept_no.str[:8].eq(received.dt.strftime("%Y%m%d"))).all():
            raise ValueError("invalid receipt or valuation availability date in recovery additions")
        by_receipt = receipts.set_index("rcept_no").available_date
        if not available.eq(pd.to_datetime(fresh.rcept_no.map(by_receipt))).all():
            raise ValueError("receipt and fact availability dates differ")
    rows = [
        {"check": "step10_fact_rows_identical", "scope": "all", "count": unchanged},
        {"check": "step11_facts_unique_and_dated", "scope": "all", "count": len(fresh)},
    ]
    if pr33 is not None:
        new = read_current(provenance)
        candidate = read_current(pr33)
        locks = {}
        candidate_receipts = set(candidate.rcept_no)
        for frame, status in [(after[after.rcept_no.isin(candidate_receipts) & after.recovery_method.isna()], "agrees_with_step10"),
                              (new, "independently_recovered")]:
            for values in frame[key + ["amount", "precision_unit"]].astype("string").fillna("").itertuples(index=False, name=None):
                locks.setdefault(values[:-2], []).append((Decimal(str(values[-2])),
                                                          Decimal(str(values[-1] or "0")), status))
        cases = Counter()
        for values in candidate[key + ["amount", "precision_unit"]].astype("string").fillna("").itertuples(index=False, name=None):
            values_key = values[:-2]
            candidates = locks.get(values_key, ())
            matching = [status for value, precision, status in candidates
                        if abs(value - Decimal(str(values[-2]))) <= (precision + Decimal(str(values[-1]))) / 2]
            status = matching[0] if matching else "amount_conflict" if candidates else "no_independent_same_key"
            cases[status, values_key[2]] += 1
        rows.extend({"check": f"pr33_{status}", "scope": metric, "count": count}
                    for (status, metric), count in sorted(cases.items()))
    pd.DataFrame(rows).to_csv(Path(output) / "verification_checks.csv", index=False, encoding="utf-8-sig")



def write_timing_checks(path, provenance, sessions):
    """Check each accepted row against KRX sessions and accounting component dates."""
    columns = ["rcept_no", "receipt_date", "available_date", "calculation_formula", "component_evidence"]
    fresh = pd.read_parquet(provenance, columns=columns)
    received = pd.to_datetime(fresh.receipt_date)
    actual = pd.to_datetime(fresh.available_date)
    if not next_session(received, sessions).eq(actual).all():
        raise ValueError("a recovered fact is not assigned to the next KRX trading date")
    component_count = 0
    for row in fresh.loc[fresh.calculation_formula.fillna("").ne("")].itertuples(index=False):
        pieces = json.loads(row.component_evidence)
        if len(pieces) != 2:
            raise ValueError(f"calculation lacks two disclosed inputs: {row.rcept_no}")
        for piece in pieces:
            if piece["rcept_no"] != row.rcept_no and (
                not piece.get("available_date") or not piece.get("receipt_date")
                or piece["available_date"] > row.available_date
                or piece["receipt_date"] >= row.receipt_date
            ):
                raise ValueError(f"calculation uses a later component: {row.rcept_no}")
            component_count += 1
    rows = [{"check": "next_krx_session_verified", "scope": "all", "count": len(fresh)},
            {"check": "accounting_components_available_by_decision_date", "scope": "all", "count": component_count}]
    original = pd.read_csv(path)
    original = original.loc[~original.check.isin({row["check"] for row in rows})]
    pd.concat([original, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
