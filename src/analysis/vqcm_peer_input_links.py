"""Attach dated issuer and financial inputs that were bypassed by STEP 39."""

import numpy as np
import pandas as pd

from src.preprocessing.vqcm_panel import ACCOUNTING_BASE, KEY, S36, SPELL, dates, within

ISSUER_LINKS = "data/processed/38_earnings_synchrony_recovery/issuer_link_evidence.parquet"
RECEIPT_LINKS = "data/processed/38_earnings_synchrony_recovery/dated_issuer_receipt_links.parquet"
ISSUER_FIELDS = ["corp_code", "issuer_available_on", "issuer_receipt", "issuer_source"]
FINANCIAL = {"roe_verified_ratio": "q_roe", "revenue_yoy": "q_rev_yoy", "debt_to_equity": "q_debt_eq"}


def materialized_partitions(inputs, pattern, fields):
    paths, expected = inputs.partitions(pattern)
    if expected != 13 or len(paths) != expected:
        raise FileNotFoundError(f"Expected all 13 partitions: {pattern}")
    return pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)


def official_ledger_links(base, inputs):
    """First official periodic filing of the STEP 38 issuer under the same stock code in the spell."""
    from src.preprocessing.financial_metrics_three_month import LEDGER, REGISTRY, read_receipts

    ledger = read_receipts(inputs.find(LEDGER.as_posix()), inputs.find(REGISTRY.as_posix())).reset_index()
    ledger = ledger[["receipt", "corp_code", "code", "receipt_date", "available_date"]].dropna()
    targets = base.loc[base.s38_corp.notna(), [*KEY, "listing_date", "s38_corp"]].rename_axis("row").reset_index()
    pairs = targets.merge(ledger.rename(columns={"corp_code": "s38_corp"}), on=["s38_corp", "code"])
    pairs = pairs.loc[pairs.receipt_date.ge(pairs.listing_date) & pairs.available_date.le(pairs.dt)]
    first = pairs.sort_values(["available_date", "receipt"]).drop_duplicates("row").set_index("row")
    return pd.DataFrame({
        "corp_code": first.s38_corp.reindex(base.index).astype("string"),
        "issuer_available_on": pd.to_datetime(first.available_date.reindex(base.index)),
        "issuer_receipt": first.receipt.reindex(base.index),
        "issuer_source": pd.Series("periodic_filing_same_code_in_spell", index=first.index).reindex(base.index),
    })


def link_issuers(panel, inputs, fixed):
    """Assign a separate peer-calculation identifier using dated evidence."""
    identity = list(dict.fromkeys([*KEY, *SPELL]))
    known = panel.issuer_verified.eq(True) & panel.issuer_available_on.le(panel.dt)
    for field in ISSUER_FIELDS:
        panel[f"peer_{field}"] = panel[field].where(known)
    original = fixed[KEY + ["corp_code"]].rename(columns={"corp_code": "s38_corp"})
    base = panel[identity].merge(original, on=KEY, how="left", validate="one_to_one", indicator=True)
    scope_fields = ["issuer_timing_ok", "issuer_evidence_verified", "issuer_verified"]
    per_fields = ["per_linked_corp_code", "per_linked_issuer_available_on",
                  "per_linked_issuer_receipt", "per_linked_issuer_source"]
    step30 = materialized_partitions(
        inputs, ACCOUNTING_BASE,
        identity + ISSUER_FIELDS + scope_fields + per_fields + ["per_linked_official_receipt_confirmed"])
    step30 = dates(step30, ["dt", "listing_date", "issuer_available_on", "per_linked_issuer_available_on"])
    trusted = (step30.issuer_timing_ok.eq(True)
               & (step30.issuer_verified.eq(True) | step30.issuer_evidence_verified.eq(True)))
    links = base.merge(step30.loc[trusted, identity + ISSUER_FIELDS], on=identity,
                       how="left", validate="one_to_one")
    official_per = step30.per_linked_official_receipt_confirmed.eq(True)
    per_candidates = step30.loc[official_per, identity + per_fields].rename(
        columns=dict(zip(per_fields, ISSUER_FIELDS, strict=True)))
    per_links = base.merge(per_candidates, on=identity, how="left", validate="one_to_one")

    s38_path = inputs.find(ISSUER_LINKS)
    if s38_path is None:
        raise FileNotFoundError(ISSUER_LINKS)
    # The archived STEP 38 issuer evidence was built against the S36 ISIN/listing
    # date on the same security-month. On the frozen sample it must also agree with STEP 38.
    s38 = dates(pd.read_parquet(s38_path, columns=KEY + ISSUER_FIELDS),
                ["dt", "issuer_available_on"])
    s38 = base.merge(s38, on=KEY, how="left", validate="one_to_one")
    receipts_path = inputs.find(RECEIPT_LINKS)
    if receipts_path is None:
        raise FileNotFoundError(RECEIPT_LINKS)
    receipts = dates(pd.read_parquet(receipts_path, columns=[*identity, *ISSUER_FIELDS, "receipt_date"]),
                     ["dt", "listing_date", "issuer_available_on", "receipt_date"])
    number = receipts.issuer_receipt.astype("string")
    receipt_ok = (number.str.fullmatch(r"[0-9]{14}", na=False)
                  & number.str[:8].eq(receipts.receipt_date.dt.strftime("%Y%m%d"))
                  & receipts.receipt_date.ge(receipts.listing_date)
                  & receipts.receipt_date.lt(receipts.issuer_available_on))
    checked_replay = base.merge(receipts.loc[receipt_ok, identity + ISSUER_FIELDS], on=identity,
                                how="left", validate="one_to_one")
    ledger = official_ledger_links(base, inputs)
    recovered = pd.Series(False, index=panel.index)
    for source, evidence in (("S38", s38), ("S30", links), ("S30.verified_per_link", per_links),
                             ("dated_receipt", checked_replay), ("official_ledger", ledger)):
        agrees = evidence.corp_code.eq(base.s38_corp)
        if source == "S38":
            agrees |= base._merge.eq("left_only")
        valid = (panel.peer_corp_code.isna() & agrees
                 & evidence.corp_code.astype("string").str.fullmatch(r"[0-9]{8}", na=False)
                 & evidence.issuer_available_on.between(panel.listing_date, panel.dt))
        for field in ISSUER_FIELDS:
            values = evidence[field]
            if field == "issuer_source":
                values = source + "." + values.astype("string").fillna("dated_issuer_evidence")
            panel[f"peer_{field}"] = panel[f"peer_{field}"].where(~valid, values)
        recovered |= valid
    # The same dated corporate link can be reused inside the same listing spell
    # once it was available. A second contemporary issuer blocks the link.
    proof = panel[SPELL + [f"peer_{field}" for field in ISSUER_FIELDS]].dropna(
        subset=["peer_corp_code", "peer_issuer_available_on"])
    proof = proof.sort_values("peer_issuer_available_on").drop_duplicates(SPELL + ["peer_corp_code"])
    targets = base.loc[panel.peer_corp_code.isna() & base.s38_corp.notna()].rename_axis("panel_row").reset_index()
    history = targets.merge(proof, on=SPELL, how="inner", validate="many_to_many")
    history = history.loc[history.peer_issuer_available_on.between(history.listing_date, history.dt)]
    unique = history.drop_duplicates("panel_row", keep=False)
    unique = unique.loc[unique.peer_corp_code.eq(unique.s38_corp)].set_index("panel_row")
    for field in ISSUER_FIELDS:
        column = f"peer_{field}"
        panel.loc[unique.index, column] = unique[column]
    recovered.loc[unique.index] = True
    return panel.loc[recovered, KEY + [f"peer_{field}" for field in ISSUER_FIELDS]]


def link_step36_financials(panel, inputs, fixed, delisted):
    identity = list(dict.fromkeys([*KEY, *SPELL]))
    fields = [*identity, "corp_code", "issuer_verified", "issuer_available_on", "financial_pit",
              "finance_available_on", "finance_period_end", "finance_scope", "receipt",
              "period_end", "scope", *FINANCIAL, *(f"source_{metric}" for metric in FINANCIAL)]
    step36 = materialized_partitions(inputs, S36, fields)
    step36 = dates(step36, ["dt", "listing_date", "issuer_available_on", "finance_available_on",
                           "finance_period_end", "period_end"])
    source = panel[identity].merge(step36, on=identity, how="left", validate="one_to_one")
    frozen = panel[KEY].merge(fixed[KEY + ["roe", "revenue_yoy", "debt_to_equity"]],
                              on=KEY, how="left", validate="one_to_one", indicator=True)
    valid = (source.financial_pit.eq(True) & source.issuer_verified.eq(True)
             & source.issuer_available_on.between(panel.listing_date, panel.dt)
             & source.corp_code.eq(panel.peer_corp_code)
             & source.finance_available_on.le(panel.dt)
             & within(panel.dt, source.finance_period_end, 6)
             & source.finance_scope.isin(["CFS", "OFS"]))
    # A baseline receipt is attached only when it belongs to the same financial
    # period and statement scope. Recovered S36 values have their own dated source.
    receipt = source.receipt.where(source.period_end.eq(source.finance_period_end)
                                   & source.scope.eq(source.finance_scope))
    evidence = []
    for original, name in FINANCIAL.items():
        origin = source[f"source_{original}"]
        archive_field = "roe" if original == "roe_verified_ratio" else original
        allowed = frozen._merge.eq("left_only") | source[original].eq(frozen[archive_field])
        fill = valid & allowed & panel[name].isna() & np.isfinite(source[original]) & origin.notna()
        if original == "roe_verified_ratio":
            fill &= ~delisted
        panel[name] = panel[name].where(~fill, source[original])
        lineage = dict(src="S36." + origin, available_on=source.finance_available_on,
                       period_end=source.finance_period_end, scope=source.finance_scope,
                       corp_code=source.corp_code, receipt=receipt.where(origin.eq("STEP26_33_PIT")))
        for suffix, value in lineage.items():
            field = f"{name}_{suffix}"
            panel[field] = panel[field].where(~fill, value)
        evidence.append(panel.loc[fill, KEY].assign(
            feature=name, value=source.loc[fill, original],
            **{suffix: value[fill] for suffix, value in lineage.items()},
        ))
    return pd.concat(evidence, ignore_index=True)
