"""Point-in-time TTM net income and equity lookups for parent-attributable ROE."""

import numpy as np
import pandas as pd

NAT = "NA"


def month_end(period, offset=0):
    """Month end `offset` months after the given month-end timestamps."""
    return (pd.DatetimeIndex(period).to_period("M") + offset).to_timestamp(how="end").normalize()


def span_start(end, months):
    """First day of the `months`-month window that ends in the month of `end`."""
    return (pd.DatetimeIndex(end).to_period("M") - (months - 1)).to_timestamp(how="start")


def resolve_cells(cells):
    """Add derived parent cells (total less non-controlling) and drop contradictory same-day values."""
    base = ["corp_code", "scope", "start", "end", "known_on"]
    cells = cells.copy()
    cells["derived"] = False
    out = [cells.loc[cells.kind.isin(["ni", "eq"])]]
    for kind, total, nci in (("ni", "ni_total", "ni_nci"), ("eq", "eq_total", "eq_nci")):
        a = cells.loc[cells.kind.eq(total), [*base, "amount"]].drop_duplicates(base, keep=False)
        b = cells.loc[cells.kind.eq(nci), [*base, "amount"]].drop_duplicates(base, keep=False)
        merged = a.merge(b, on=base, suffixes=("", "_nci"))
        merged["amount"] = merged.amount - merged.amount_nci
        merged = merged.drop(columns="amount_nci").assign(kind=kind, rcept_no=None, source="derived_total_less_nci",
                                                           derived=True)
        out.append(merged)
    cells = pd.concat(out, ignore_index=True)
    group = cells.groupby([*base, "kind"]).amount
    spread = group.transform("max") - group.transform("min")
    cells = cells.loc[~(spread.fillna(0).abs() > 1)]
    # A reported parent cell outranks a derived one from the same filing day.
    cells = cells.sort_values("derived").drop_duplicates([*base, "kind"], keep="first")
    return cells


class CellIndex:
    """As-of lookup of the latest cell version known on or before a date."""

    def __init__(self, cells, version="latest"):
        self.kinds = {}
        if version == "first":
            # Keep the value as first reported; later restatements of the same cell are ignored.
            keys = ["corp_code", "scope", "kind", "start", "end"]
            cells = cells.sort_values("known_on").drop_duplicates(keys, keep="first")
        for kind, part in cells.groupby("kind"):
            part = part.assign(key=self._key(part.corp_code, part.scope, part.start, part.end),
                               known_on=part.known_on.astype("datetime64[ns]"))
            self.kinds[kind] = part.sort_values("known_on")[["key", "known_on", "amount", "derived"]]
        self.cells = cells

    @staticmethod
    def _key(corp, scope, start, end):
        size = len(corp)
        if start is None:
            start = pd.Series([pd.NaT] * size)
        start = pd.Series(pd.to_datetime(np.asarray(start))).dt.strftime("%Y%m%d").fillna(NAT).astype(str).to_numpy()
        end = pd.Series(pd.to_datetime(np.asarray(end))).dt.strftime("%Y%m%d").astype(str).to_numpy()
        corp, scope = np.asarray(corp).astype(str), np.asarray(scope).astype(str)
        return np.char.add(np.char.add(np.char.add(np.char.add(np.char.add(corp, "|"), scope), "|"), start), np.char.add("|", end))

    def get(self, kind, corp, scope, start, end, asof):
        query = pd.DataFrame({"key": self._key(corp, scope, start, end), "asof": pd.to_datetime(np.asarray(asof)).astype("datetime64[ns]")})
        query["row"] = np.arange(len(query))
        known = self.kinds[kind]
        known = known.loc[known.key.isin(query.key.unique())]
        query = query.loc[query.key.isin(known.key.unique())].sort_values("asof")
        result = pd.DataFrame({"amount": np.nan, "derived": False, "known_on": pd.NaT}, index=np.arange(len(asof)))
        if query.empty:
            return result
        joined = pd.merge_asof(query, known, left_on="asof", right_on="known_on", by="key", direction="backward")
        joined = joined.set_index("row")
        result.loc[joined.index, "amount"] = joined.amount.to_numpy()
        result.loc[joined.index, "derived"] = joined.derived.fillna(False).to_numpy()
        result.loc[joined.index, "known_on"] = joined.known_on.to_numpy()
        return result


def fiscal_months(period, fye_month):
    """Months elapsed in the fiscal year at period end (1..12)."""
    return ((pd.DatetimeIndex(period).month - fye_month - 1) % 12) + 1


class Ttm:
    """Net income TTM from cumulative, annual and quarterly cells known at `asof`."""

    def __init__(self, index, corp, scope, period, fye, asof):
        self.i, self.corp, self.scope, self.asof = index, np.asarray(corp), np.asarray(scope), np.asarray(asof)
        self.period = pd.DatetimeIndex(period)
        self.fye = np.asarray(fye)
        self.m = fiscal_months(self.period, self.fye)
        self.used_derived = np.zeros(len(self.period), dtype=bool)

    def cell(self, end, months):
        r = self.i.get("ni", self.corp, self.scope, span_start(end, months), end, self.asof)
        self.used_derived |= r.derived.to_numpy(bool) & r.amount.notna().to_numpy()
        return r.amount.to_numpy()

    def cumulative(self, end, m):
        """Fiscal year-to-date through `end`, where `m` months of the year have elapsed."""
        end = pd.DatetimeIndex(end)
        out = np.full(len(end), np.nan)
        for months in (3, 6, 9, 12):
            sel = m == months
            if not sel.any():
                continue
            part = self._subset(sel)
            direct = part.cell(end[sel], months)
            via_quarters = np.zeros(sel.sum())
            for step in range(0, months, 3):
                via_quarters = via_quarters + part.cell(month_end(end[sel], -step), 3)
            via_prior = np.full(sel.sum(), np.nan)
            if months > 3:
                prior = part.cell(month_end(end[sel], -3), months - 3)
                via_prior = prior + part.cell(end[sel], 3)
            out[sel] = pd.Series(direct).combine_first(pd.Series(via_prior)).combine_first(pd.Series(via_quarters)).to_numpy()
            self.used_derived |= self._merge(sel, part)
        return out

    def _subset(self, sel):
        part = Ttm.__new__(Ttm)
        part.i, part.corp, part.scope, part.asof = self.i, self.corp[sel], self.scope[sel], self.asof[sel]
        part.period, part.fye, part.m = self.period[sel], self.fye[sel], self.m[sel]
        part.used_derived = np.zeros(sel.sum(), dtype=bool)
        return part

    def _merge(self, sel, part):
        flags = np.zeros(len(sel), dtype=bool)
        flags[sel] = part.used_derived
        return flags

    def quarter(self, end, m):
        """Single-quarter flow ending at `end`; Q4 and later quarters fall back to cumulative differences."""
        end = pd.DatetimeIndex(end)
        direct = self.cell(end, 3)
        cum = self.cumulative(end, m)
        prior_m = m - 3
        prior = np.where(prior_m > 0, self.cumulative(month_end(end, -3), np.where(prior_m > 0, prior_m, 3)), 0.0)
        diff = cum - prior
        return pd.Series(direct).combine_first(pd.Series(diff)).to_numpy()

    def compute(self):
        """Return TTM and the method that produced it."""
        p, m = self.period, self.m
        annual = np.where(m == 12, self.cumulative(p, m), np.nan)
        ytd_now = self.cumulative(p, m)
        prior_end = month_end(p, -m)
        full_prior = self.cell(prior_end, 12)
        full_prior = pd.Series(full_prior).combine_first(
            pd.Series(self.cumulative(prior_end, np.full(len(p), 12)))).to_numpy()
        ytd_prior = self.cumulative(month_end(p, -12), m)
        bridge = ytd_now + full_prior - ytd_prior
        quarters = sum(self.quarter(month_end(p, -3 * k), ((m - 3 * k - 1) % 12) + 1) for k in range(4))
        series = {"annual": annual, "ytd_bridge": np.where(m == 12, np.nan, bridge), "four_quarters": quarters}
        ttm = np.full(len(p), np.nan)
        method = np.full(len(p), "", dtype=object)
        for name, values in series.items():
            take = np.isnan(ttm) & ~np.isnan(values)
            ttm[take] = values[take]
            method[take] = name
        agree = np.isclose(series["ytd_bridge"], series["four_quarters"], rtol=1e-3, atol=1, equal_nan=False)
        both = ~np.isnan(series["ytd_bridge"]) & ~np.isnan(series["four_quarters"])
        return ttm, method, both & ~agree


def equity(index, corp, scope, end, asof):
    r = index.get("eq", corp, scope, None, end, asof)
    return r.amount.to_numpy(), r.derived.to_numpy(bool)
