"""Frozen four-model peer valuation and paired monthly evaluation."""

from itertools import combinations

import numpy as np
import pandas as pd

from src.analysis.relative_valuation_outcomes import _paired_block
from src.analysis.relative_valuation_peers import _edge_tables, _ranking, window_growth

from .inputs import FINAL, INTERNAL, KEY, LABEL, POOL, SPLITS, YEARS, split

MODELS = ("A", "B", "C", "D")
FINANCE = ["roe_verified_ratio", "debt_to_equity"]
CONTRASTS = (("B", "A"), ("C", "B"), ("D", "C"), ("D", "A"))
METRICS = ("rank_ic", "top_20", "spread")
RULES = {
    "window_quarters": 20, "min_common_yoy": 12, "revenue_weight": 0.5,
    "top_peers": 10, "min_peers": 5, "minimum_monthly_issuers": 20,
    "minimum_training_months": 24, "minimum_training_rows": 300,
    "training_end_exclusive": "2022-01-01", "bootstrap_block_months": 4,
    "bootstrap_reps": 1999, "bootstrap_minimum_months": 12, "bootstrap_seed": 242419,
}


def fit_financials(panel):
    """Fit historical log-PBR on ROE and debt/equity with monthly fixed effects."""
    eligible = panel.a_eligible & panel.dt.lt(INTERNAL)
    eligible &= np.isfinite(panel[FINANCE]).all(axis=1)
    train = panel.loc[eligible, ["dt", "pbr_verified", *FINANCE]].copy()
    train["log_pbr"] = np.log(train.pbr_verified)
    fields = [*FINANCE, "log_pbr"]
    demeaned = train[fields] - train.groupby("dt")[fields].transform("mean")
    coefficients = {}
    audit = []
    for day in sorted(panel.dt.unique()):
        cutoff = min(day, INTERNAL)
        if cutoff not in coefficients:
            valid = train.dt.lt(cutoff)
            x = demeaned.loc[valid, FINANCE].to_numpy()
            y = demeaned.loc[valid, "log_pbr"].to_numpy()
            months = train.loc[valid, "dt"].nunique()
            beta = np.full(2, np.nan)
            if months >= RULES["minimum_training_months"] and len(y) >= RULES["minimum_training_rows"]:
                solution, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
                if rank == len(FINANCE):
                    beta = solution
            coefficients[cutoff] = (beta, int(valid.sum()), months, train.loc[valid, "dt"].max())
        beta, rows, months, latest = coefficients[cutoff]
        if pd.notna(latest) and not latest < day:
            raise ValueError("Financial adjustment includes current or future PBR observations")
        audit.append(dict(dt=day, training_end_exclusive=cutoff, last_training_month=latest,
                          training_rows=rows, training_months=months, beta_roe=beta[0], beta_debt=beta[1]))
    return pd.DataFrame(audit)


def values(panel, history, final_history=None, fits=None, *, include_matched=True, peer_diagnostics=False):
    """Score A/B/C once, with optional historical D adjustment and size matching."""
    panel = panel.loc[panel.a_eligible].copy()
    panel["A"] = -np.log(panel.pbr_verified)
    parts = []
    memberships = []
    include_d = fits is not None
    if include_d:
        beta_by_day = fits.set_index("dt")[["beta_roe", "beta_debt"]]
    extended_history = history if final_history is None else pd.concat([history, final_history], ignore_index=True)
    for day, month in panel.loc[panel.sector_dated].groupby("dt"):
        month = month.sort_values("corp_code")
        vintage = history if day < FINAL else extended_history
        growth, _ = window_growth(vintage, month, day, RULES)
        if include_d:
            beta = beta_by_day.loc[day].to_numpy()
        for _, group in month.groupby(POOL, observed=True, sort=False):
            keys = group.corp_code.to_numpy(str)
            multiples = group.pbr_verified.to_numpy(float)
            if include_d:
                financials = group[FINANCE].to_numpy(float)
                complete = np.isfinite(financials).all(axis=1)
            if include_matched:
                log_cap = np.log(group.market_cap_krw.where(group.market_cap_krw.gt(0))).to_numpy()
            vectors = growth["vectors"][group.scope.iat[0]]
            positions = group.corp_code.map(growth["positions"]).to_numpy(int)
            history_ready = np.logical_and.reduce([
                np.isfinite(values[positions]).sum(axis=1) >= RULES["min_common_yoy"]
                for values in vectors.values()
            ])
            (sales, n_sales, _), (operating, n_operating, _) = _edge_tables(group, growth, RULES)
            sync = RULES["revenue_weight"] * sales + (1 - RULES["revenue_weight"]) * operating
            for i, key in enumerate(keys):
                others = np.flatnonzero(np.arange(len(keys)) != i)
                pair_ready = np.isfinite(sync[i, others])
                candidates = others[pair_ready & (sync[i, others] > 0)]
                c = _ranking(keys, candidates, sync[i, candidates], True)[:RULES["top_peers"]]
                if len(c) and (min(n_sales[i, c].min(), n_operating[i, c].min()) < RULES["min_common_yoy"]):
                    raise ValueError("Selected peers have too few common YoY quarters")
                minimum = RULES["min_peers"]
                b_fair = float(np.median(multiples[others])) if len(others) >= minimum else np.nan
                c_fair = float(np.median(multiples[c])) if len(c) >= minimum else np.nan
                d_fair = np.nan
                d_status = "disabled"
                if include_d:
                    if len(c) < minimum:
                        d_status = "model_c_fewer_than_five"
                    elif not np.isfinite(beta).all():
                        d_status = "insufficient_past_regression_data"
                    elif not complete[i] or not complete[c].all():
                        d_status = "target_or_same_peer_finance_missing"
                    else:
                        log_fair = np.median(np.log(multiples[c]) + (financials[i] - financials[c]) @ beta)
                        if np.log(np.finfo(float).tiny) < log_fair < np.log(np.finfo(float).max):
                            d_fair = float(np.exp(log_fair))
                        d_status = "ready" if np.isfinite(d_fair) else "adjusted_multiple_out_of_range"

                matched = np.array([], dtype=int)
                if include_matched and len(c) >= minimum and np.isfinite(log_cap[i]):
                    sized = others[np.isfinite(log_cap[others])]
                    if len(sized) >= len(c):
                        matched = _ranking(keys, sized, np.abs(log_cap[i] - log_cap[sized]), False)[:len(c)]
                b_same = float(np.median(multiples[matched])) if len(matched) else np.nan
                parts.append(dict(dt=day, corp_code=key, B_peer_count=len(others), C_peer_count=len(c),
                                  B_matched_peer_count=len(matched), sync_defined_peers=int(pair_ready.sum()),
                                  sync_positive_peers=len(candidates), B_pbr=b_fair, C_pbr=c_fair, D_pbr=d_fair,
                                  B_matched_pbr=b_same, D_status=d_status, history_ready=history_ready[i]))
                for model, peer_set in (("C", c), ("B_matched", matched)):
                    if len(peer_set) < minimum:
                        continue
                    memberships.extend(dict(dt=day, corp_code=key, model=model, peer=keys[j], rank=rank,
                        peer_pbr=multiples[j], synchrony=sync[i, j] if model == "C" else np.nan,
                        common_sales=int(n_sales[i, j]) if model == "C" else np.nan,
                        common_operating=int(n_operating[i, j]) if model == "C" else np.nan,
                        **(dict(sales_synchrony=sales[i, j], operating_synchrony=operating[i, j])
                           if peer_diagnostics else {}))
                        for rank, j in enumerate(peer_set, 1))
    columns = [*KEY, "B_peer_count", "C_peer_count", "B_matched_peer_count", "sync_defined_peers",
               "sync_positive_peers", "B_pbr", "C_pbr", "D_pbr", "B_matched_pbr", "D_status", "history_ready"]
    merged = panel.merge(pd.DataFrame(parts, columns=columns), on=KEY, how="left", validate="one_to_one")
    for score in ("B", "C", "D", "B_matched"):
        price = merged[f"{score}_pbr"].astype(float) * merged.bps_verified_krw
        price = price.where(np.isfinite(price) & price.gt(0))
        merged[f"{score}_fair_price"] = price
        discount = 1 - merged.close / price
        merged[score] = discount.where(np.isfinite(discount))
    merged["D_status"] = merged.D_status.fillna("dated_industry_missing")
    peer_columns = [*KEY, "model", "peer", "rank", "peer_pbr", "synchrony", "common_sales", "common_operating"]
    if peer_diagnostics:
        peer_columns.extend(["sales_synchrony", "operating_synchrony"])
    peers = pd.DataFrame(memberships, columns=peer_columns)
    if (peers.corp_code.eq(peers.peer).any() or peers.duplicated([*KEY, "model", "peer"]).any()
            or (peers.loc[peers.model.eq("C"), "synchrony"] <= 0).any()
            or not merged.loc[merged.B_matched.notna(), "B_matched_peer_count"].eq(
                merged.loc[merged.B_matched.notna(), "C_peer_count"]).all()
            or (merged.D.notna() & merged.C.isna()).any()):
        raise ValueError("Peer membership, positive synchrony, or matched peer count violated")
    return merged, peers


def quintile_order(group, score):
    """Return the existing issuer tie order and floor-sized extreme quintiles."""
    return group.sort_values([score, "corp_code"]), len(group) // 5


def _quintiles(group, score, label=LABEL):
    sorted_rows, tail = quintile_order(group, score)
    target = sorted_rows[label].to_numpy()
    middle = np.array_split(target[tail:-tail], 3)
    returns = [target[:tail].mean(), *[x.mean() for x in middle], target[-tail:].mean()]
    return returns, set(sorted_rows.corp_code.iloc[-tail:])


def evaluate(scores, *, model_names=MODELS, sample_models=None, label=LABEL, rank_only=()):
    """Compare signals within each common sample using the original monthly metrics."""
    legacy = sample_models is None
    if legacy:
        sample_models = {"common": model_names, "matched_count": model_names}
    monthly, correlations = [], []
    for sample, names in sample_models.items():
        fields = dict(zip(names, names))
        if legacy and sample == "matched_count" and "B" in fields:
            fields["B"] = "B_matched"
        required = list(fields.values()) if not legacy or sample == "common" else [*names, "B_matched"]
        flag = "matched_label" if sample == "matched_count" else sample + "_label"
        scores[flag] = scores[required].notna().all(axis=1) & scores[label].notna()
        count = scores.loc[scores[flag]].groupby("dt").size()
        ready = count[count.ge(RULES["minimum_monthly_issuers"])].index
        scores[sample + "_evaluated"] = scores[flag] & scores.dt.isin(ready)
        for day, group in scores.loc[scores[sample + "_evaluated"]].groupby("dt"):
            actual = group[label].rank()
            selected = {}
            signals = {}
            period = group.split.iat[0]
            for model, field in fields.items():
                signal = group[field].rank()
                rank_ic = signal.corr(actual) if signal.nunique() > 1 and actual.nunique() > 1 else np.nan
                result = dict(sample=sample, split=period, dt=day, year=day.year, model=model,
                              issuer_months=len(group), rank_ic=rank_ic)
                if sample not in rank_only:
                    quintiles, top = _quintiles(group, field, label)
                    selected[model], signals[model] = top, signal
                    result.update(top_20=quintiles[-1], spread=quintiles[-1]-quintiles[0],
                                  **{f"q{i}": q for i, q in enumerate(quintiles, 1)})
                monthly.append(result)
            if legacy:
                for left, right in combinations(names, 2):
                    union = selected[left] | selected[right]
                    correlations.append(dict(sample=sample, split=period, dt=day, left=left, right=right,
                                             issuer_months=len(group), rank_spearman=signals[left].corr(signals[right]),
                                             top20_jaccard=len(selected[left] & selected[right]) / len(union)))
    monthly = pd.DataFrame(monthly, columns=["sample", "split", "dt", "year", "model", "issuer_months",
                                            *METRICS, *(f"q{i}" for i in range(1, 6))])
    if monthly.empty:
        if legacy:
            raise ValueError("No common monthly observations meet the frozen comparison rules")
        monthly["dt"] = pd.to_datetime(monthly.dt)
    return monthly, pd.DataFrame(correlations)


def aggregate(monthly, *, annual=False):
    measures = [*METRICS, *(f"q{i}" for i in range(1, 6))]
    keys = ["sample", "split", *(["year"] if annual else []), "model"]
    data = monthly.groupby(keys).agg(issuer_months=("issuer_months", "sum"), months=("dt", "nunique"),
        ic_months=("rank_ic", "count"),
        positive_ic_share=("rank_ic", lambda s: s.dropna().gt(0).mean()),
        ic_sd=("rank_ic", "std"), ic_p10=("rank_ic", lambda s: s.quantile(.1)),
        ic_median=("rank_ic", "median"), ic_p90=("rank_ic", lambda s: s.quantile(.9)),
        **{field: (field, "mean") for field in measures})
    calendar = [(split(pd.Series([pd.Timestamp(y, 1, 1)]))[0], y) for y in YEARS] if annual else [
        (part,) for part in SPLITS]
    full_index = pd.MultiIndex.from_tuples([(sample, *time, m)
        for sample in ("common", "matched_count") for time in calendar for m in MODELS], names=keys)
    data = data.reindex(full_index).reset_index()
    for col in ("issuer_months", "months", "ic_months"):
        data[col] = data[col].fillna(0).astype(int)
    return data


def inference(monthly, panel, *, periods=SPLITS, model_names=MODELS, contrasts=CONTRASTS,
              samples=("common", "matched_count"), metrics=METRICS,
              block_months=RULES["bootstrap_block_months"], minimum_months=RULES["bootstrap_minimum_months"]):
    rows = []
    for sample in samples:
        for period in periods:
            days = panel.loc[panel.split.eq(period), "dt"]
            months = (pd.PeriodIndex([], freq="M") if days.empty
                      else pd.period_range(days.min(), days.max(), freq="M"))
            subset = monthly.loc[monthly["sample"].eq(sample) & monthly.split.eq(period)].copy()
            subset["month"] = subset.dt.dt.to_period("M")
            rng = np.random.default_rng(RULES["bootstrap_seed"])
            for metric in metrics:
                wide = subset.pivot(index="month", columns="model", values=metric)
                wide = wide.reindex(index=months, columns=model_names)
                for left, right in contrasts:
                    delta = wide[left] - wide[right]
                    result = _paired_block(delta.to_numpy(dtype=float), block_months,
                                           RULES["bootstrap_reps"], rng, minimum_months)
                    # Preserve the point estimate even if too few paired months support inference.
                    result["estimate"] = delta.mean()
                    rows.append(dict(sample=sample, split=period, comparison=f"{left}-{right}", metric=metric,
                        block_months=block_months, p_holm_rank_ic=np.nan, **result))
    data = pd.DataFrame(rows)
    for _, group in data.loc[data.metric.eq("rank_ic")].groupby(["sample", "split"]):
        ordered = group.p_value.dropna().sort_values()
        adjusted = np.maximum.accumulate((len(contrasts) - np.arange(len(ordered))) * ordered.to_numpy()).clip(0, 1)
        data.loc[ordered.index, "p_holm_rank_ic"] = adjusted
    return data
