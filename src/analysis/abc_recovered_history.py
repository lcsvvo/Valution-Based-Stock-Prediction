"""Rerun the frozen KRX A/B/C comparison on the STEP 38 recovered quarterly history.

The C rule is unchanged (20 calendar quarters by default, 16 as an alternative; revenue and operating-income symmetric YoY, 12 common
observations, positive synchrony, top 10 and at least 5 peers). Only the quarterly vintages differ: each
issuer, scope and account is selected with the STEP 38 PIT selector, which keeps connected and separate
statements apart, prefers directly printed amounts and drops amounts after their invalidation date.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import multi_horizon_abc as abc
from . import relative_valuation_peers as rvp
from .comparability_synchrony import SCOPES, _quarter_matrix, _symmetric_yoy, scoped_calendar_versions
from .earnings_synchrony_map import METRICS

WINDOW = 20
# Revenue carries its own recovery and invalidation flags in the STEP 38 history.
ACCOUNT_FLAGS = {"revenue_q": {"recovery_only": "revenue_recovery_only", "invalid_from": "revenue_invalid_from"}}


def account_versions(versions, field):
    flags = {target: source for target, source in ACCOUNT_FLAGS.get(field, {}).items() if source in versions}
    if not flags:
        return versions
    return versions.assign(**{target: versions[source] for target, source in flags.items()})


def last_due_quarter(as_of):
    """Latest quarter whose statutory filing deadline (45 days, 90 days for Q4) has passed by as_of."""
    quarter = pd.Timestamp(as_of).to_period("Q-DEC") - 1
    while quarter.end_time.normalize() + pd.Timedelta(days=90 if quarter.quarter == 4 else 45) > pd.Timestamp(as_of):
        quarter -= 1
    return quarter


def _scope_growth(versions, issuers, as_of, end_quarter, window=WINDOW):
    if window < WINDOW:
        # Without the four spare YoY slots of the 20-quarter rule, a quarter still inside its filing period
        # would empty every 16-quarter trajectory, so the window ends at the last quarter already due.
        end_quarter = min(end_quarter, last_due_quarter(as_of))
    quarters = pd.period_range(end=end_quarter, periods=window, freq="Q-DEC")
    growth = {}
    for field, metric in METRICS.items():
        rows, _ = scoped_calendar_versions(account_versions(versions, field), issuers, as_of, end_quarter, field)
        rows = rows.loc[rows.quarter.between(quarters[0], quarters[-1])]
        for scope, code in SCOPES.items():
            values = _quarter_matrix(rows.loc[rows.scope.eq(scope)], field, issuers, quarters).to_numpy(
                float, na_value=np.nan)
            growth[scope, metric] = _symmetric_yoy(values, np.where(np.isfinite(values), code, 0))
    return quarters, growth


def scoped_snapshot_growth(versions, issuers, as_of, end_quarter, window=WINDOW):
    """Yield same-scope symmetric YoY vectors over the fixed 20-quarter calendar used by STEP 19."""
    issuers = pd.Index(issuers)
    quarters, growth = _scope_growth(versions, issuers, as_of, end_quarter, window)
    for (scope, metric), values in growth.items():
        yield scope, metric, quarters, values


def complete_scope_growth(versions, issuers, as_of, end_quarter, window=WINDOW):
    """Use, for every issuer, the statement scope whose own history yields more YoY observations.

    Each trajectory stays within one scope, but that scope need not match the pool scope of the valuation
    panel. The issuer's scope is the one maximising the smaller of its revenue and operating-income YoY
    counts, with consolidated statements kept on ties, as in the STEP 38 operating-income histories.
    """
    issuers = pd.Index(issuers)
    quarters, growth = _scope_growth(versions, issuers, as_of, end_quarter, window)
    counts = {scope: np.minimum(*(np.isfinite(growth[scope, metric]).sum(axis=1) for metric in METRICS.values()))
              for scope in SCOPES}
    separate = counts["OFS"] > counts["CFS"]
    for metric in METRICS.values():
        chosen = np.where(separate[:, None], growth["OFS", metric], growth["CFS", metric])
        for scope in SCOPES:
            yield scope, metric, quarters, chosen


SCOPE_RULES = {"panel": scoped_snapshot_growth, "complete": complete_scope_growth}


def run(config, output, scope_rule="panel", window=WINDOW):
    # 16 quarters leave exactly 12 YoY positions, so the unchanged 12-observation rule needs every quarter.
    rule = SCOPE_RULES[scope_rule]
    rvp.snapshot_growth = lambda *args: rule(*args, window=window)
    abc.run(config, output)


TEAM_SPLITS = (("development", "2014-01-01", "2022-01-01"), ("internal_validation", "2022-01-01", "2024-01-01"))
TEAM_MIN_FIRMS = 20


def _newey_west_t(values, lags=2):
    """Newey-West t of a monthly mean; 60-session labels overlap about two following month-ends."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    e = x - x.mean()
    v = e @ e / len(x)
    for lag in range(1, min(lags, len(x) - 1) + 1):
        v += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / len(x)
    return x.mean() / np.sqrt(v / len(x)) if v > 0 else np.nan


def team_rank_ic(scores, labels_path, signals=("A", "B", "C")):
    """Monthly pooled Spearman IC on STEP 34 observed 60-session labels, as in the STEP 38 predictive table.

    Labels must be observed and end inside the split they start in; a month needs 20 firms. ``native`` ranks
    each signal on its own rows, ``common`` only on rows where every signal is defined. Differences are the
    mean of monthly IC differences on the common rows, with Newey-West t (2 lags).
    """
    keys = ["dt", "market", "code"]
    filters = [[("split", "==", split), ("dt", ">=", pd.Timestamp(start)), ("dt", "<", pd.Timestamp(end)),
                ("label_end", "<", pd.Timestamp(end)), ("horizon", "==", 60), ("label_status", "==", "observed")]
               for split, start, end in TEAM_SPLITS]
    labels = pd.read_parquet(labels_path, columns=[*keys, "split", "market_adjusted_return"], filters=filters)
    frame = scores[[*keys, *signals]].astype({s: float for s in signals}).merge(labels, on=keys, validate="one_to_one")
    rows, monthly = [], {}
    for split, group in frame.groupby("split"):
        for sample, eligible in (("native", group), ("common", group.dropna(subset=list(signals)))):
            for signal in signals:
                ic = {}
                for dt, month in eligible.groupby("dt"):
                    pair = month[[signal, "market_adjusted_return"]].dropna()
                    if len(pair) >= TEAM_MIN_FIRMS:
                        value = pair[signal].rank().corr(pair.market_adjusted_return.rank())
                        if np.isfinite(value):
                            ic[dt] = value
                ic = pd.Series(ic, dtype=float)
                monthly[split, sample, signal] = ic
                rows.append(dict(split=split, sample=sample, comparison=signal, months=len(ic),
                                 issuer_months=int(eligible[signal].notna().sum()), mean_rank_ic=ic.mean(),
                                 newey_west_t=_newey_west_t(ic)))
        for left, right in (("C", "B"), ("C", "A")):
            diff = (monthly[split, "common", left] - monthly[split, "common", right]).dropna()
            rows.append(dict(split=split, sample="common", comparison=f"{left}-{right}", months=len(diff),
                             issuer_months=np.nan, mean_rank_ic=diff.mean(), newey_west_t=_newey_west_t(diff)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope-rule", choices=tuple(SCOPE_RULES), default="panel",
                        help="panel: history scope equals the panel scope; complete: scope with the fuller history")
    parser.add_argument("--window", type=int, choices=(16, 20), default=WINDOW)
    args = parser.parse_args()
    run(args.config, args.output, args.scope_rule, args.window)


if __name__ == "__main__":
    main()
