"""Calendar-aligned, PIT earnings synchrony with pair-specific overlap."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .comparability_synchrony import (
    SCOPES, _latest_calendar_quarters, _quarter_matrix, _symmetric_yoy, scoped_calendar_versions,
)
from .earnings_synchrony_map import METRICS


@dataclass(frozen=True)
class Specification:
    window_quarters: int
    min_obs: int
    complete: bool
    shrinkage: float = 0

    def __post_init__(self):
        width = self.window_quarters - 4
        if not 4 <= self.min_obs <= width <= 16 or self.shrinkage < 0:
            raise ValueError("Invalid calendar width, observation threshold or shrinkage")
        if self.complete and self.min_obs != width:
            raise ValueError("A complete window requires every YoY quarter")


def snapshot_growth(versions, issuers, as_of, end_quarter, *, window_quarters=20, with_levels=False):
    """Rank receipt versions before validity checks using the original STEP 13 selector."""
    quarters = pd.period_range(end=end_quarter, periods=window_quarters, freq="Q-DEC")
    if "invalid_from" in versions:
        versions = versions.loc[versions.invalid_from.isna() | versions.invalid_from.gt(as_of)]
    history = _latest_calendar_quarters(versions, issuers, as_of, quarters)
    if history.available_on.gt(as_of).any():
        raise ValueError("Financial evidence after the map cutoff")
    labels = _quarter_matrix(history, "scope", issuers, quarters)
    scopes = np.select(
        [labels.eq(scope).fillna(False).to_numpy(bool) for scope in SCOPES],
        list(SCOPES.values()), default=0,
    )
    values = {field: _quarter_matrix(history, field, issuers, quarters).to_numpy(float, na_value=np.nan)
              for field in METRICS}
    for scope, code in SCOPES.items():
        same_scope = np.where(scopes == code, code, 0)
        for field, metric in METRICS.items():
            growth = _symmetric_yoy(values[field], same_scope)
            item = (scope, metric, quarters, growth)
            yield (*item, np.where(same_scope > 0, values[field], np.nan)) if with_levels else item


def scoped_operating_growth(versions, issuers, as_of, end_quarter, window_quarters, version_policy="direct_first"):
    """Build two independent consecutive trajectories ending at each issuer's latest PIT filing period."""
    field = "operating_income_q"
    rows, anchors = scoped_calendar_versions(versions, issuers, as_of, end_quarter, field, version_policy=version_policy)
    aligned = anchors.where(anchors.dt.is_quarter_end).dt.to_period("Q-DEC")
    earliest = aligned.min() if aligned.notna().any() else end_quarter
    quarters = pd.period_range(start=earliest - window_quarters + 1, end=end_quarter, freq="Q-DEC")
    endpoints = quarters.get_indexer(aligned)
    positions = np.maximum(endpoints[:, None] - np.arange(window_quarters - 1, -1, -1), 0)
    eligible = (endpoints >= 0)[:, None]
    calendar_quarters = quarters.quarter.to_numpy()[positions]
    trajectories = {}
    for scope, code in SCOPES.items():
        scoped = rows.loc[rows["scope"].eq(scope)]
        levels = _quarter_matrix(scoped, field, issuers, quarters).to_numpy(float, na_value=np.nan)
        fiscal = _quarter_matrix(scoped, "fiscal_quarter", issuers, quarters).to_numpy(float, na_value=np.nan)
        levels = np.where(eligible, np.take_along_axis(levels, positions, axis=1), np.nan)
        fiscal = np.take_along_axis(fiscal, positions, axis=1)
        phase = np.where(np.isfinite(levels), (fiscal - calendar_quarters) % 4, np.nan)
        low = np.min(phase, axis=1, where=np.isfinite(phase), initial=np.inf)
        high = np.max(phase, axis=1, where=np.isfinite(phase), initial=-np.inf)
        mixed = low < high
        growth = _symmetric_yoy(levels, np.where(np.isfinite(phase) & ~mixed[:, None], code, 0))
        trajectories[scope] = (growth, np.isfinite(levels), mixed)
    return trajectories, anchors


def pairwise_pearson(values, left, right, *, minimum=4, block_rows=32768):
    """Center on common calendar quarters in bounded blocks, including for near-constant series."""
    n = len(left)
    widths = values.shape[1]
    if widths > 16 or n != len(right):
        raise ValueError("Pair indices or calendar width are invalid")
    bits = 1 << np.arange(widths, dtype=np.uint16)
    counts = np.zeros(n, dtype=np.uint8)
    masks = np.zeros(n, dtype=np.uint16)
    correlations = np.full(n, np.nan)
    for start in range(0, n, block_rows):
        sl = slice(start, start + block_rows)
        x, y = values[left[sl]], values[right[sl]]
        common = np.isfinite(x) & np.isfinite(y)
        observed = common.sum(axis=1)
        counts[sl] = observed
        masks[sl] = common.astype(np.uint16) @ bits
        r = correlations[sl]
        enough = observed >= minimum
        if not enough.any():
            continue
        common, x, y = common[enough], x[enough], y[enough]
        count = observed[enough]
        x0, y0 = np.where(common, x, 0), np.where(common, y, 0)
        dx = np.where(common, x0 - x0.sum(axis=1)[:, None] / count[:, None], 0)
        dy = np.where(common, y0 - y0.sum(axis=1)[:, None] / count[:, None], 0)
        # Equal floating-point values can center to a nonzero roundoff residual.
        nonconstant = ((np.max(x, axis=1, where=common, initial=-np.inf)
                        > np.min(x, axis=1, where=common, initial=np.inf))
                       & (np.max(y, axis=1, where=common, initial=-np.inf)
                          > np.min(y, axis=1, where=common, initial=np.inf)))
        scale = np.linalg.norm(dx, axis=1) * np.linalg.norm(dy, axis=1)
        defined = nonconstant & (scale > 0)
        r[enough] = np.divide(np.einsum("ij,ij->i", dx, dy), scale,
                              out=np.full(len(scale), np.nan), where=defined).clip(-1, 1)
    return counts, masks, correlations


def fisher_interval(r, n):
    """Nominal diagnostic only. Serial dependence can invalidate the IID interval."""
    r, n = np.broadcast_arrays(np.asarray(r, float), np.asarray(n, float))
    z = np.arctanh(np.clip(r, -1 + np.finfo(float).eps, 1 - np.finfo(float).eps))
    half = 1.959963984540054 / np.sqrt(np.where(n > 3, n - 3, np.nan))
    lo, hi = np.tanh(z - half), np.tanh(z + half)
    return np.where(r == -1, -1, lo), np.where(r == 1, 1, hi)


def shrink(r, n, strength):
    return r * (n / (n + strength))


@dataclass
class PairUniverse:
    left: np.ndarray
    right: np.ndarray
    correlations: dict
    width: int

    @classmethod
    def compute(cls, growth, specs):
        required = min(spec.min_obs for spec in specs.values())
        keep = np.flatnonzero(np.isfinite(growth).sum(axis=1) >= required)
        left, right = (keep[i] for i in np.triu_indices(len(keep), k=1))
        widths = {spec.window_quarters - 4 for spec in specs.values()}
        correlations = {
            width: pairwise_pearson(growth[:, -width:], left, right, minimum=required)
            for width in sorted(widths)
        }
        return cls(left, right, correlations, growth.shape[1])

    def model(self, spec):
        width = spec.window_quarters - 4
        n, mask, raw = self.correlations[width]
        eligible = n >= spec.min_obs
        valid = eligible & np.isfinite(raw)
        weight = shrink(raw, n, spec.shrinkage) if spec.shrinkage else raw
        return eligible, valid, n, mask, raw, weight


def quarter_labels(mask, quarters):
    """Encode each observed pattern once with human-readable calendar quarters."""
    patterns, ids = np.unique(mask, return_inverse=True)
    quarters = tuple(map(str, quarters))
    labels = [
        [",".join(q for i, q in enumerate(quarters) if bool(int(pattern) & (1 << i)) == present)
         for pattern in patterns]
        for present in (True, False)
    ]
    return tuple(pd.Categorical.from_codes(ids, categories=strings) for strings in labels)


def edge_frame(pairs, spec, issuers, model, scope, metric, as_of, quarters):
    eligible, valid, n, mask, raw, weight = pairs.model(spec)
    i, j = pairs.left[eligible], pairs.right[eligible]
    width = spec.window_quarters - 4
    n, raw, mask = n[eligible], raw[eligible], mask[eligible]
    lo, hi = fisher_interval(raw, n)
    common, missing = quarter_labels(mask, quarters[-width:])
    return pd.DataFrame({
        "as_of": as_of, "available_on": as_of + pd.Timedelta(days=1),
        "src_id": issuers[i], "dst_id": issuers[j],
        "financial_scope": scope, "metric": metric, "model_type": model,
        "window_quarters": spec.window_quarters, "window_start": str(quarters[-spec.window_quarters]),
        "window_end": str(quarters[-1]), "n_obs": n, "common_quarters": common,
        "missing_quarters": missing, "coverage_ratio": n / width,
        "weight": weight[eligible], "r_raw": raw,
        "r_shrunk": weight[eligible] if spec.shrinkage else np.nan,
        "ci_lower": lo, "ci_upper": hi, "shrinkage_parameter": spec.shrinkage,
        "edge_status": np.where(valid[eligible], "computed", "insufficient_input"),
        "exclusion_reason": pd.Series(np.where(valid[eligible], None, "constant_series"), dtype="string"),
    })
