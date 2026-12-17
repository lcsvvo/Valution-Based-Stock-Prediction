"""Recovery rules for the issuer-quarter research panel: TTM bridge, 2024 industry crosswalk, listing state.

- TTM bridge: trailing twelve months = current fiscal YTD + prior fiscal-year annual - prior-year same YTD.
  Every term uses the row's single scope and currency, standard fiscal durations and receipts available
  by the decision date. A current annual value is the TTM itself. Nothing is interpolated.
- Industry crosswalk: a 2024 KRX label is mapped to a common sector only when the official v1 label of the
  same name agrees with the firms that carried it at the label's first date, or, for a new name, when at
  least ``min_firms`` firms moved from one v1 sector with purity >= ``purity``. One-to-many labels stay
  unresolved. A mapping is used only on dates on or after the label's first date.
- Listing state: a missing market cap is classified from past prices only (never filled from later dates).
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.preprocessing.filing_facts import INCOME, OF_INCOME, OPERATING, REVENUE
from src.preprocessing.filing_repair_coverage import MARKET_CAP, single_amount

FLOW_METRICS = (REVENUE, OPERATING, INCOME, OF_INCOME)
CUMULATIVE = {"ytd", "quarter_and_ytd", "annual"}
YTD = {"ytd", "quarter_and_ytd"}
NEW_TAXONOMIES = ("KOSDAQ_v2", "KOSDAQ_v3", "KOSPI_v2")


def is_year(start, end):
    return pd.notna(start) and 350 <= (end - start).days <= 380


def read_comparatives(path, receipts=None):
    """Comparative-period flow facts per receipt, in the receipt_facts tuple layout."""
    filters = [("period_role", "=", "comparative"), ("metric", "in", list(FLOW_METRICS)),
               ("duration", "=", "comparative_duration")]
    if receipts is not None:
        filters.append(("rcept_no", "in", sorted(receipts)))
    names = pq.ParquetFile(path).schema_arrow.names
    columns = [c for c in ("rcept_no", "fs_div", "metric", "currency", "start", "end", "duration", "amount")
               if c in names]
    facts = pd.read_parquet(path, columns=columns, filters=filters)
    facts["amount"] = pd.to_numeric(facts.amount, errors="coerce")
    facts = facts[np.isfinite(facts.amount)]
    for column in ("start", "end"):
        facts[column] = pd.to_datetime(facts[column], errors="coerce")
    facts["metric"] = facts.metric.replace({OF_INCOME: INCOME})
    facts = facts.dropna(subset=["start", "end"]).drop_duplicates()
    return {receipt: list(group.itertuples(index=False, name=None))
            for receipt, group in facts.groupby("rcept_no", sort=False)}


def comparative_amount(facts, scope, metric, currency, start, end):
    values = {amount for _, div, name, cur, s, e, _, amount in facts
              if (div, name, cur, s, e) == (scope, metric, currency, start, end)}
    return next(iter(values)) if len(values) == 1 else None


def bridge_ttm(current, prior_annual, prior_ytd, comparatives, *, scope, metric, currency, prior_end):
    """(ttm_start, value, source) or None.

    current: the anchor receipt's facts; prior_annual: the receipt selected for the prior fiscal year end;
    prior_ytd: the receipt selected for the same quarter one year earlier; comparatives: comparative facts
    of the anchor receipt; prior_end: month-end one year before the anchor period end.
    """
    if not currency:
        return None
    cumulative = single_amount(current, scope, metric, currency, CUMULATIVE)
    if not cumulative or pd.isna(cumulative[0]):
        return None
    start, end, value = cumulative
    if is_year(start, end):
        return start, value, "annual"
    annual = single_amount(prior_annual, scope, metric, currency, {"annual"})
    if not annual or not is_year(annual[0], annual[1]) or annual[1] != start - timedelta(days=1):
        return None
    earlier = single_amount(prior_ytd, scope, metric, currency, YTD)
    source = "ytd_bridge_prior_report"
    if not (earlier and earlier[0] == annual[0] and earlier[1] == prior_end):
        amount = comparative_amount(comparatives, scope, metric, currency, annual[0], prior_end)
        if amount is None:
            return None
        earlier, source = (annual[0], prior_end, amount), "ytd_bridge_comparative"
    ttm_start = prior_end + timedelta(days=1)
    if not is_year(ttm_start, end) or (end - start).days - (prior_end - annual[0]).days not in range(-5, 6):
        return None
    return ttm_start, value + annual[2] - earlier[2], source


def ttm_gap(selected, end, quarter_before, *, window_basis_switch, has_current):
    """Why a TTM value could not be formed for one metric after both methods were tried."""
    if window_basis_switch:
        return "scope_inconsistent"
    if not has_current:
        return "current_value_missing"
    needed = [quarter_before(end, k) for k in (1, 2, 3)]
    earliest = min(selected) if selected else None
    if earliest is None or earliest > needed[-1]:
        return "history_short"
    if any(period not in selected for period in needed):
        return "middle_quarter_missing"
    return "quarter_value_missing"


# Industry crosswalk -----------------------------------------------------------------------------------

def industry_crosswalk(panel, v1_map, *, purity=0.9, min_firms=5):
    """One row per (market, taxonomy_version, industry_raw) of the 2024 taxonomies with its decision."""
    panel = panel[["date", "market", "stock_code", "industry_raw", "taxonomy_version", "common_sector"]].copy()
    panel["date"] = pd.to_datetime(panel.date)
    mapped = panel.dropna(subset=["common_sector"]).sort_values("date")
    names = v1_map.assign(industry_raw=v1_map.industry_raw.astype(str))
    same_market = dict(zip(zip(names.market, names.industry_raw), names.common_sector))
    any_market = names.groupby("industry_raw").common_sector.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
    new = panel[panel.taxonomy_version.isin(NEW_TAXONOMIES)]
    rows = []
    for (market, version, label), group in new.groupby(["market", "taxonomy_version", "industry_raw"]):
        first = group.date.min()
        firms = group.loc[group.date.eq(first), "stock_code"].unique()
        history = mapped[mapped.stock_code.isin(firms) & mapped.date.lt(first)]
        last = history.groupby("stock_code").common_sector.last()
        counts = last.value_counts()
        n = int(counts.sum())
        top = counts.index[0] if n else None
        share = float(counts.iloc[0] / n) if n else None
        name_sector = same_market.get((market, label)) or any_market.get(label)
        if name_sector is not None:
            agree = n > 0 and top == name_sector and share >= purity
            decision = "official_name_confirmed" if agree else "official_name_contradicted"
        elif n >= min_firms and share >= purity:
            decision = "boundary_majority"
        elif n < min_firms:
            decision = "too_few_firms"
        else:
            decision = "one_to_many"
        resolved = decision in {"official_name_confirmed", "boundary_majority"}
        rows.append({"market": market, "taxonomy_version": version, "industry_raw": label,
                     "first_date": first.date(), "firms_at_first_date": len(firms), "firms_with_v1": n,
                     "top_v1_sector": top, "purity": share, "official_name_sector": name_sector,
                     "v1_distribution": "; ".join(f"{k}:{v}" for k, v in counts.items()),
                     "decision": decision, "common_sector": top if resolved else None})
    return pd.DataFrame(rows)


def apply_crosswalk(rows, crosswalk):
    """Common sector for rows labelled in a 2024 taxonomy, only on or after the label's first date."""
    if rows.empty or crosswalk.empty:
        return pd.Series(pd.NA, index=rows.index, dtype="string")
    table = crosswalk.assign(first_date=pd.to_datetime(crosswalk.first_date))
    keyed = rows[["market", "taxonomy_version", "industry_raw", "date"]].merge(
        table[["market", "taxonomy_version", "industry_raw", "first_date", "common_sector"]],
        on=["market", "taxonomy_version", "industry_raw"], how="left")
    keyed.index = rows.index
    valid = keyed.common_sector.notna() & keyed.date.ge(keyed.first_date)
    return keyed.common_sector.where(valid).astype("string")


# Market cap state ---------------------------------------------------------------------------------------

def first_valid_cap(daily_path, tickers):
    """First trade date with a positive market cap per ticker (used only against later decision dates)."""
    ticker, trade_date = "종목코드", "거래일"
    frame = pd.read_parquet(daily_path, columns=[ticker, trade_date, MARKET_CAP],
                            filters=[(ticker, "in", sorted(set(tickers)))])
    frame = frame[pd.to_numeric(frame[MARKET_CAP], errors="coerce").gt(0)]
    return pd.to_datetime(frame.groupby(ticker)[trade_date].min())


def cap_state(panel, first_valid):
    """valid / not_yet_traded (no positive cap on or before the decision date) / unavailable_on_date."""
    valid = panel.market_cap_krw.notna() & panel.market_cap_krw.gt(0)
    first = panel.ticker.map(first_valid)
    never_before = first.isna() | first.gt(panel.available_date)
    return pd.Series(np.select([valid, never_before], ["valid", "not_yet_traded"], "unavailable_on_date"),
                     index=panel.index)
