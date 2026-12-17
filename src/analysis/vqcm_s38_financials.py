"""Restore dated STEP 38 financial values on the unchanged STEP 39 spell."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.financial_metrics_three_month import LEDGER, REGISTRY, base_candidate, read_receipts
from src.preprocessing.vqcm_panel import ACCOUNTING_BASE, KEY, RIM, dates, within

FIELDS = {"roe": "q_roe", "revenue_yoy": "q_rev_yoy", "debt_to_equity": "q_debt_eq"}
S30_FIELDS = {"roe": "roe_verified_ratio", "revenue_yoy": "revenue_yoy", "debt_to_equity": "debt_to_equity"}
PROOF = ["corp_code", "source_scope", "receipt", "available_on", "period_end"]
SAVED = Path("outputs/39_vqcm_panel/20261213_w4_s38_exact/s38_financial_evidence.parquet")
REPLAY = Path("private")
DEBT_SCOPE_BASIS = {"CFS": "cfs_preferred", "OFS": "ofs_no_cfs_usable"}


def collect_s30(inputs):
    from pyarrow.parquet import ParquetFile

    paths, expected = inputs.partitions(ACCOUNTING_BASE)
    if len(paths) != expected or expected != 13:
        raise FileNotFoundError("The STEP 30 financial panel is incomplete")
    prefixes = ("financial_recovery_", "residual_financial_", "residual_cached_",
                "debt_to_equity_evidence_", "verified_replay_source_")
    fields = {*KEY, "corp_code", "scope", "receipt", "period_end", "financial_available_on",
              "financial_timing_ok", "source_input_available_on", *S30_FIELDS.values(),
              *(f"{name}_source" for name in S30_FIELDS.values())}
    parts = []
    for path in paths:
        selected = [name for name in ParquetFile(path).schema_arrow.names
                    if name in fields or name.startswith(prefixes)]
        parts.append(pd.read_parquet(path, columns=selected))
    return dates(pd.concat(parts, ignore_index=True), ["dt"])


def official_receipts(inputs):
    """Official ledger receipts, adding filings whose recorded receipt day is after the number day.

    read_receipts keeps only receipts whose ledger day equals the number's first eight digits.
    A later recorded day only delays availability, so those receipts are kept with the
    later receipt day and the ledger's next-trading-day availability.
    """
    ledger, registry = inputs.find(LEDGER.as_posix()), inputs.find(REGISTRY.as_posix())
    strict = read_receipts(ledger, registry)
    cols = ["rcept_no", "corp_code", "stock_code", "corp_name", "corp_cls", "period_year", "period_month",
            "rcept_dt", "available_date"]
    rows = pd.read_parquet(ledger, filters=[("rcept_dt_source", "=", "actual")], columns=cols)
    rows = rows.rename(columns={"rcept_no": "receipt", "stock_code": "code", "rcept_dt": "receipt_date"})
    rows["period_month"] = pd.to_datetime(dict(year=rows.period_year, month=rows.period_month, day=1),
                                          errors="coerce").dt.to_period("M")
    rows["receipt_date"] = pd.to_datetime(rows.receipt_date).astype("datetime64[ns]")
    rows["available_date"] = pd.to_datetime(rows.available_date).astype("datetime64[ns]")
    number_day = pd.to_datetime(rows.receipt.str[:8], format="%Y%m%d", errors="coerce")
    delay = (rows.receipt_date - number_day).dt.days
    rows = rows.loc[delay.between(1, 7) & rows.available_date.gt(rows.receipt_date)
                    & ~rows.receipt.isin(strict.index)]
    rows["market"] = rows.corp_cls.map({"Y": "KOSPI", "K": "KOSDAQ"})
    rows = rows[["receipt", *strict.columns.drop("exact_period_end")]].drop_duplicates()
    rows = rows.loc[~rows.receipt.duplicated(keep=False)].set_index("receipt")
    rows["exact_period_end"] = pd.NaT
    return pd.concat([strict, rows])


def residual_candidates(raw, field, original):
    """S30 residual recoveries that STEP 38 used, with the residual filing as the dated proof.

    The S30 timing flag covers the baseline filing only, so these values are not in the
    baseline candidate. The residual receipt, scope, period end and every dependency date
    are kept here and checked against the official ledger in verified_candidates.
    """
    prefix = "residual_financial_"
    recovered = raw.get(f"{prefix}recovered", pd.Series(False, index=raw.index)).eq(True)
    dependencies = [f"{prefix}{name}" for name in ("financial_available_on", "calculation_available_on",
                                                    "prior_comparison_available_on") if f"{prefix}{name}" in raw]
    available = raw[dependencies].apply(pd.to_datetime).max(axis=1)
    out = pd.DataFrame({
        **{key: raw[key] for key in KEY},
        "corp_code": raw[f"{prefix}corp_code"], "source_scope": raw[f"{prefix}scope"],
        "receipt": raw[f"{prefix}receipt"], "available_on": available,
        "period_end": pd.to_datetime(raw[f"{prefix}period_end"]),
        "feature": field, "value": pd.to_numeric(raw[original], errors="coerce"),
        "origin": "S30.residual_financial_recovered",
    })
    return out.loc[recovered & out.value.notna() & out.receipt.notna()]


def rim_statement_scope(inputs, gap_base, rim):
    """Return CFS/OFS for S31 ROE from the S32 row with the same filing, period and value.

    S31 stores no statement scope. Its ROE is the S30 baseline or the S32 recovery,
    so the scope is taken only when the S32 row repeats the receipt, period end and value.
    """
    values = ["roe_verified_ratio_recovered", "roe_verified_ratio_baseline", "roe_verified_ratio_filled"]
    source = inputs.parquet(f"{gap_base}/roe/roe_panel.parquet", [*KEY, "rcept_no", "period_end", "scope_used", *values])
    source = dates(source, ["dt", "period_end"])
    linked = rim[KEY].merge(source, on=KEY, how="left", validate="many_to_one")
    same_value = np.column_stack([np.isclose(rim.value.to_numpy(float), linked[name].to_numpy(float),
                                             rtol=1e-12, atol=0) for name in values]).any(axis=1)
    same = (linked.rcept_no.astype("string").eq(rim.receipt.astype("string")).fillna(False).to_numpy()
            & linked.period_end.eq(pd.to_datetime(rim.period_end)).to_numpy()
            & same_value & linked.scope_used.isin(["CFS", "OFS"]).to_numpy())
    return pd.Series(linked.scope_used.where(same).to_numpy(), index=rim.index, dtype="string")


def saved_candidates(inputs, fixed):
    candidates = []
    raw = collect_s30(inputs)
    for field, original in S30_FIELDS.items():
        filing = base_candidate(raw, original).rename(columns={"scope": "source_scope"})
        dated = pd.concat([raw[KEY], filing], axis=1).dropna(subset=["value"])
        dated["feature"] = field
        dated["origin"] = "S30." + dated.source
        candidates.append(dated[KEY + PROOF + ["feature", "value", "origin"]])
        candidates.append(residual_candidates(raw, field, original))
    rim = inputs.parquet(RIM, [*KEY, "roe", "available_on", "period_end", "rcept_no", "roe_source"])
    rim = dates(rim, ["dt"]).merge(fixed[KEY + ["corp_code", "scope"]], on=KEY, validate="one_to_one")
    rim = rim.rename(columns={"roe": "value", "rcept_no": "receipt", "scope": "source_scope"})
    gap_base = "data/processed/32_metric_gap_recovery"
    rim["source_scope"] = rim.source_scope.fillna(rim_statement_scope(inputs, gap_base, rim))
    rim = rim.assign(feature="roe", origin="S31." + rim.roe_source)
    candidates.append(rim[KEY + PROOF + ["feature", "value", "origin"]])
    for field, filename, value in (
        ("roe", "roe/roe_panel.parquet", "roe_verified_ratio_recovered"),
        ("debt_to_equity", "debt/debt_panel.parquet", "debt_to_equity_recovered"),
    ):
        scope_name = "scope_used" if field == "roe" else "scope"
        keys = KEY if field == "roe" else ["dt", "code"]
        columns = [*keys, scope_name, "period_end", "available_on", "rcept_no", value]
        extra = ["issuer_timing_ok", "roe_tier"] if field == "roe" else ["scope_basis", "liabilities", "equity"]
        evidence = inputs.parquet(f"{gap_base}/{filename}", [*columns, "corp_code", *extra])
        dates(evidence, ["dt"])
        if field == "roe":
            evidence = evidence.loc[evidence.issuer_timing_ok.eq(True) & evidence.roe_tier.eq("T1_strict")]
            evidence = evidence.merge(fixed[KEY + ["corp_code"]], on=KEY, validate="one_to_one")
            evidence["scope_documented"] = False
        else:
            evidence = evidence.merge(fixed[KEY + ["corp_code"]], on=["dt", "code", "corp_code"],
                                      validate="many_to_many")
            # S32 records why one statement was chosen for this ratio (CFS preferred,
            # OFS only when no usable CFS), and the ratio is that statement's liabilities/equity.
            evidence["scope_documented"] = (
                evidence.scope_basis.isin(list(DEBT_SCOPE_BASIS.values()))
                & evidence.scope.eq(evidence.scope_basis.map({v: k for k, v in DEBT_SCOPE_BASIS.items()}))
                & np.isclose(evidence.liabilities / evidence.equity, evidence[value], rtol=1e-12, atol=0))
        evidence = evidence.rename(columns={scope_name: "source_scope", "rcept_no": "receipt", value: "value"})
        evidence = evidence.assign(feature=field, origin=f"S32.{filename}")
        candidates.append(evidence[KEY + PROOF + ["feature", "value", "origin", "scope_documented"]])

    sources = {
        "38_earnings_synchrony_recovery/verified_analysis": {"financial_feature_evidence": None},
        "step38_2017_recovery/m4": {"roe_evidence": "roe", "debt_evidence": "debt_to_equity",
                                   "revenue_evidence": "revenue_yoy"},
        "step38_bulk_scope_recovery": {"bulk_revenue_yoy_evidence": "revenue_yoy"},
        "step38_full_local_recovery": {"revenue_evidence": "revenue_yoy"},
        "step38_recovery_verified_final": {"revenue_evidence": "revenue_yoy", "roe_evidence": "roe"},
        "step38_feature_scoped_verified": {"roe_evidence": "roe", "debt_evidence": "debt_to_equity",
                                           "revenue_evidence": "revenue_yoy"},
        "step38_2014_roe_exact_verified": {"roe_increment": "roe"},
    }
    for folder, names in sources.items():
        for name, field in names.items():
            p = REPLAY / folder / f"{name}.parquet"
            path = inputs.find(p.as_posix())
            if path is None:
                raise FileNotFoundError(p)
            data = pd.read_parquet(path).rename(columns={"rcept_no": "receipt"})
            if field is not None:
                data["feature"] = field
            data["origin"] = f"S38.{folder}/{name}"
            candidates.append(data[KEY + PROOF + ["feature", "value", "origin"]])
    candidates = pd.concat(candidates, ignore_index=True)
    candidates["scope_documented"] = candidates.scope_documented.astype("boolean").fillna(False).astype(bool)
    return dates(candidates, ["dt", "available_on", "period_end"])


def verified_candidates(inputs, frozen):
    fixed = dates(pd.read_parquet(frozen), ["dt"])
    reference = fixed.melt(id_vars=[*KEY, "corp_code", "scope"], value_vars=list(FIELDS),
                           var_name="feature", value_name="s38_value").dropna(subset=["s38_value"])
    reference = reference.rename(columns={"corp_code": "s38_corp", "scope": "s38_scope"})
    evidence = saved_candidates(inputs, fixed)
    candidates = evidence.merge(reference, on=KEY + ["feature"], validate="many_to_one")
    official = official_receipts(inputs)
    known = official.reindex(candidates.receipt).set_axis(candidates.index)
    value_ok = np.isclose(candidates.value, candidates.s38_value, rtol=1e-12, atol=0)
    candidates["available_on"] = pd.concat([candidates.available_on, known.available_date], axis=1).max(axis=1)
    date_ok = candidates.available_on.le(candidates.dt) & within(candidates.dt, candidates.period_end, 6)
    filing_ok = (candidates.corp_code.eq(known.corp_code) & candidates.corp_code.eq(candidates.s38_corp)
                 & candidates.period_end.dt.to_period("M").eq(known.period_month)
                 & (known.exact_period_end.isna() | candidates.period_end.eq(known.exact_period_end))
                 & candidates.period_end.lt(known.receipt_date))
    # STEP 38 stores one statement scope per row. A ratio may come from the other
    # statement when its own source documents that choice and reproduces the value.
    scope_ok = (candidates.source_scope.isin(["CFS", "OFS"])
                & (~candidates.s38_scope.isin(["CFS", "OFS"]) | candidates.source_scope.eq(candidates.s38_scope)
                   | candidates.scope_documented))
    valid = candidates.loc[value_ok & date_ok & filing_ok & scope_ok].copy()
    valid = valid.sort_values(["period_end", "available_on", "receipt", "origin"], ascending=[False, True, True, True])
    unique = valid.drop_duplicates(KEY + ["feature"])
    return unique[KEY + PROOF + ["feature", "s38_value", "origin"]].rename(columns={"s38_value": "value"})


def apply(panel, proof, delisted, *, peer_issuer=False):
    counts, used = {}, []
    issuer = panel.peer_corp_code if peer_issuer else panel.corp_code
    issuer_date = panel.peer_issuer_available_on if peer_issuer else panel.issuer_available_on
    verified = issuer.notna() if peer_issuer else panel.issuer_verified.eq(True)
    for original, name in FIELDS.items():
        match = panel[KEY].merge(proof.loc[proof.feature.eq(original)], on=KEY, how="left", validate="one_to_one")
        valid = (match.corp_code.eq(issuer) & verified
                 & issuer_date.le(panel.dt) & match.available_on.le(panel.dt)
                 & within(panel.dt, match.period_end, 6))
        if original == "roe":
            valid &= ~delisted
        fill = panel[name].isna() & match.value.notna() & valid
        panel.loc[fill, name] = match.loc[fill, "value"]
        for suffix, field in (("src", "origin"), ("available_on", "available_on"), ("period_end", "period_end"),
                               ("receipt", "receipt"), ("scope", "source_scope"), ("corp_code", "corp_code")):
            panel.loc[fill, f"{name}_{suffix}"] = match.loc[fill, field]
        counts[name] = int(fill.sum())
        used.append(match.loc[fill, KEY + PROOF + ["feature", "value", "origin"]])
    return counts, pd.concat(used, ignore_index=True)
