"""Recover missing STEP 38 features from receipt-linked quarterly accounts."""

import numpy as np
import pandas as pd

from src.analysis.comparability_synchrony import scoped_calendar_versions
from src.preprocessing.metric_gap_recovery.combine import MAX_FILING_AGE_MONTHS


FIELDS = ["dt", "market", "code"]
ACCOUNT_FILE = "data/processed/30_integrated_financial_features/opendart_final_inputs/collection/pit_api_accounts.parquet"


def _fresh(end, signal):
    age = (signal.dt.year - end.dt.year) * 12 + signal.dt.month - end.dt.month
    return end.lt(signal) & age.between(0, MAX_FILING_AGE_MONTHS)


def debt_versions(path):
    """Match total liabilities and total equity in one receipt and statement scope."""
    keys = ["corp_code", "fs_div", "period_end", "rcept_no", "receipt_date", "available_on"]
    columns = [*keys, "normalized_account", "normalized_amount", "account_detail"]
    rows = pd.read_parquet(path, columns=columns, filters=[
        ("normalized_account", "in", ["total_liabilities", "consolidated_equity", "separate_equity"]),
        ("value_role", "==", "current"), ("period_type", "==", "instant"), ("currency", "==", "KRW"),
        ("sj_div", "==", "BS"), ("fs_div", "in", ["CFS", "OFS"]), ("validation_status", "==", "parsed"),
    ])
    for c in ("period_end", "receipt_date", "available_on"):
        rows[c] = pd.to_datetime(rows[c]).astype("datetime64[ns]")
    receipt = rows.rcept_no.astype("string")
    clean = (rows.account_detail.fillna("").astype("string").str.strip().isin(["", "-"])
             & rows.period_end.lt(rows.receipt_date) & rows.receipt_date.lt(rows.available_on)
             & receipt.str.fullmatch(r"\d{14}", na=False) & receipt.str[:8].eq(rows.receipt_date.dt.strftime("%Y%m%d")))
    rows = rows.loc[clean].copy()
    rows["normalized_amount"] = pd.to_numeric(rows.normalized_amount, errors="coerce")
    rows = rows.loc[np.isfinite(rows.normalized_amount)]
    rows = rows.drop_duplicates([*keys, "normalized_account", "normalized_amount"])
    rows = rows.drop_duplicates([*keys, "normalized_account"], keep=False)
    wide = rows.pivot(index=keys, columns="normalized_account", values="normalized_amount").reset_index()
    wide = wide.reindex(columns=[*keys, "total_liabilities", "consolidated_equity", "separate_equity"])
    equity = wide.consolidated_equity.where(wide.fs_div.eq("CFS"), wide.separate_equity)
    valid = wide.total_liabilities.ge(0) & equity.gt(0)
    wide["value"] = wide.total_liabilities / equity.where(valid)
    return wide[[*keys, "value"]].rename(columns={"fs_div": "source_scope"})


def _missing(sample, field):
    return sample.loc[sample[field].isna() & sample.corp_code.notna(), [*FIELDS, "corp_code", "scope"]]


def debt_additions(sample, versions):
    targets = _missing(sample, "debt_to_equity")
    out = targets.merge(versions, on="corp_code", how="inner", validate="many_to_many")
    valid = ((out.scope.isna() | out.scope.eq(out.source_scope)) & _fresh(out.period_end, out.dt)
             & out.available_on.le(out.dt))
    out = out.loc[valid].copy()
    order = ["period_end", "source_scope", "available_on", "receipt_date"]
    out = out.sort_values(order, ascending=[False, True, False, False], kind="stable")
    rank = out.drop_duplicates(FIELDS)[[*FIELDS, *order]]
    selected = out.merge(rank, on=[*FIELDS, *order], how="inner", validate="many_to_one")
    selected = selected.drop_duplicates([*FIELDS, "value"]).drop_duplicates(FIELDS, keep=False)
    selected = selected.loc[selected.value.notna()]
    return selected[[*FIELDS, "corp_code", "source_scope", "period_end", "available_on", "rcept_no", "value"]]


def revenue_additions(sample, history, panel):
    """Use exactly matched calendar and fiscal quarters of one PIT statement scope."""
    targets = _missing(sample, "revenue_yoy").merge(panel[FIELDS + ["period_end"]], on=FIELDS, how="left",
                                                    validate="one_to_one").rename(columns={"period_end": "expected_end"})
    targets["expected_end"] = pd.to_datetime(targets.expected_end).astype("datetime64[ns]")
    versions = history.loc[history.corp_code.isin(targets.corp_code)].copy()
    if "source_ref" in versions:
        raw = versions.source_ref.notna()
        if "revenue_source_ref" in versions:
            proven = raw & versions.revenue_source_ref.notna()
            for field in ("recovery_only", "invalid_from"):
                versions.loc[proven, field] = versions.loc[proven, f"revenue_{field}"]
            raw = raw & ~proven
        versions.loc[raw, "revenue_q"] = np.nan
    out = []
    for day, rows in targets.groupby("dt", sort=True):
        end = day.to_period("Q-DEC") - 1
        eligible, anchors = scoped_calendar_versions(versions, pd.Index(rows.corp_code.unique()), day, end, "revenue_q")
        rows = rows.assign(period_end=rows.expected_end.fillna(rows.corp_code.map(anchors)))
        rows = rows.loc[rows.period_end.dt.is_quarter_end & _fresh(rows.period_end, rows.dt)]
        fields = ["corp_code", "period_end", "scope", "fiscal_quarter", "available_on", "rcept_no", "revenue_q"]
        current = eligible[fields].rename(columns={"scope": "source_scope"})
        values = rows.merge(current, on=["corp_code", "period_end"], validate="many_to_many")
        values = values.loc[(values.scope.isna() | values.scope.eq(values.source_scope)) & values.revenue_q.ge(0)]
        values["prior_end"] = values.period_end - pd.offsets.QuarterEnd(4)
        keys = ["corp_code", "source_scope", "fiscal_quarter"]
        prior = current.rename(columns={"period_end": "prior_end", "available_on": "prior_available_on",
                                        "rcept_no": "prior_rcept_no", "revenue_q": "prior_revenue"})
        values = values.merge(prior, on=[*keys, "prior_end"], how="inner", validate="many_to_one")
        values = values.loc[values.prior_revenue.gt(0)].sort_values("source_scope", kind="stable")
        values["value"] = values.revenue_q / values.prior_revenue - 1
        values["available_on"] = values[["available_on", "prior_available_on"]].max(axis=1)
        out.append(values.drop_duplicates(FIELDS))
    keep = [*FIELDS, "corp_code", "source_scope", "period_end", "available_on", "rcept_no", "prior_rcept_no", "value"]
    return pd.concat(out, ignore_index=True)[keep] if out else pd.DataFrame(columns=keep)


def apply_additions(sample, additions):
    out = sample.copy()
    audit = []
    for field, evidence in additions.items():
        if evidence.duplicated(FIELDS).any() or not evidence.available_on.le(evidence.dt).all():
            raise ValueError(f"Duplicate or future financial evidence: {field}")
        linked = out[FIELDS].merge(evidence[FIELDS + ["value"]], on=FIELDS, how="left", validate="one_to_one")
        before = int(out[field].notna().sum())
        use = out[field].isna() & linked.value.notna().to_numpy()
        out.loc[use, field] = linked.loc[use.to_numpy(), "value"].to_numpy()
        audit.append(dict(feature=field, source="receipt_linked_quarters", rows=len(out), baseline=before,
                          source_present=len(evidence), only_source=len(evidence), accepted=int(use.sum()),
                          blocked=0, final=int(out[field].notna().sum())))
    columns = ["roe", "revenue_yoy", "debt_to_equity"]
    audit.append(dict(feature="all_three", source="receipt_linked_quarters", rows=len(out),
                      baseline=int(sample[columns].notna().all(axis=1).sum()), final=int(out[columns].notna().all(axis=1).sum())))
    return out, pd.DataFrame(audit)
