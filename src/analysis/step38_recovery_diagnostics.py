"""Quarter-level operating-income availability in STEP 38's fixed PIT windows."""

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import _quarter_matrix, scoped_calendar_versions


WINDOW_QUARTERS = 16
FIELD = "operating_income_q"
PROJECTIONS = (("calendar", "either"), ("fiscal", "CFS"), ("fiscal", "OFS"))
KEYS = ["period_basis", "scope", "status", "year", "quarter"]
COUNTS = ["needed_slots", "usable_slots"]


def _count_periods(year, quarter, usable, weights, basis, scope):
    needed = np.broadcast_to(weights[:, None], usable.shape)
    slots = pd.DataFrame({"year": year.ravel(), "quarter": quarter.ravel(),
                          "needed_slots": needed.ravel(), "usable_slots": (usable * needed).ravel()})
    return (slots.groupby(["year", "quarter"], as_index=False, sort=False)[COUNTS].sum()
            .assign(period_basis=basis, scope=scope, status="classified"))


def quarterly_pit_coverage(history, sample, *, version_policy="direct_first"):
    """Count required and usable stock-month quarter slots for signals dated 2014–2017.

    Calendar counts allow either scope per slot. Each fiscal count uses one scope and
    names the fiscal year by its year-end. A fiscal phase is assigned only when all
    observed quarters of that scope imply one offset. Unclassified counts use null
    year and quarter so their missing slots remain visible in each denominator.
    """
    months = sample.loc[sample.dt.dt.year.between(2014, 2017), ["dt", "corp_code"]]
    classified = []
    unclassified = []
    for day, month in months.groupby("dt", sort=True):
        frequencies = month.corp_code.value_counts(sort=False)
        issuers = pd.Index(frequencies.index)
        last_completed = day.to_period("Q-DEC") - 1
        selected, anchors = scoped_calendar_versions(history, issuers, day, last_completed, FIELD,
                                                     version_policy=version_policy)
        weights = frequencies.to_numpy()
        aligned = anchors.dt.is_quarter_end.to_numpy()
        anchor_statuses = {
            "unlinked_issuer": len(month) - weights.sum(),
            "unverified_anchor": weights[anchors.isna()].sum(),
            "off_calendar_anchor": weights[anchors.notna() & ~aligned].sum(),
        }
        for status, count in anchor_statuses.items():
            if count:
                for basis, scope in PROJECTIONS:
                    unclassified.append((basis, scope, status, None, None, count * WINDOW_QUARTERS, 0))
        if not aligned.any():
            continue
        anchors = anchors.loc[aligned].dt.to_period("Q-DEC")
        issuers, weights = issuers[aligned], weights[aligned]
        quarters = pd.period_range(anchors.min() - WINDOW_QUARTERS + 1, last_completed, freq="Q-DEC")
        positions = quarters.get_indexer(anchors)[:, None] - np.arange(WINDOW_QUARTERS - 1, -1, -1)
        calendar_year = quarters.year.to_numpy()[positions]
        calendar_quarter = quarters.quarter.to_numpy()[positions]
        either = np.zeros(positions.shape, dtype=bool)

        for scope in ("CFS", "OFS"):
            fiscal = _quarter_matrix(selected.loc[selected.scope.eq(scope)], "fiscal_quarter", issuers, quarters)
            fiscal = np.take_along_axis(fiscal.to_numpy(float, na_value=np.nan), positions, axis=1)
            usable = np.isfinite(fiscal)
            either |= usable
            phase = (fiscal - calendar_quarter) % 4
            first = np.min(phase, axis=1, where=usable, initial=np.inf)
            last = np.max(phase, axis=1, where=usable, initial=-np.inf)
            coherent = first == last
            known = usable.any(axis=1)
            for status, mask in (("unknown_fiscal_phase", ~known), ("mixed_fiscal_phase", known & ~coherent)):
                if mask.any():
                    needed = weights[mask].sum() * WINDOW_QUARTERS
                    available = weights[mask] @ usable[mask].sum(axis=1)
                    unclassified.append(("fiscal", scope, status, None, None, needed, available))
            fiscal_quarter = (calendar_quarter[coherent] + first[coherent, None].astype(int) - 1) % 4 + 1
            fiscal_year = calendar_year[coherent] + (calendar_quarter[coherent] > fiscal_quarter)
            classified.append(_count_periods(fiscal_year, fiscal_quarter, usable[coherent], weights[coherent],
                                             "fiscal", scope))
        classified.append(_count_periods(calendar_year, calendar_quarter, either, weights, "calendar", "either"))

    classified.append(pd.DataFrame(unclassified, columns=[*KEYS, *COUNTS]))
    counts = pd.concat(classified, ignore_index=True).groupby(KEYS, as_index=False, dropna=False)[COUNTS].sum()
    counts[["year", "quarter"]] = counts[["year", "quarter"]].astype("Int64")
    return counts.assign(missing_rate=1 - counts.usable_slots / counts.needed_slots)
