"""Recover missing issuer identifiers from existing dated security-month proof."""

import pandas as pd


KEYS = ["dt", "market", "code"]
SPELL = ["isin", "listing_date"]
LINK = ["corp_code", "issuer_available_on", "issuer_receipt", "issuer_source"]
REPLAY_SOURCES = ["dated_ticker_within_verified_isin_spell", "exact_name_within_verified_isin_spell",
                  "historical_name_within_verified_isin_spell"]


def confirmed_issuer_links(security_months, *, checked_panels=(), receipt_replays=()):
    """Return unambiguous proof for missing IDs on the original dates and listing spells."""
    fields = [*KEYS, *SPELL]
    targets = security_months.loc[security_months.corp_code.isna(), fields].dropna()
    if targets.duplicated(KEYS).any():
        raise ValueError("Issuer recovery requires unique security-month targets")
    for column in ("dt", "listing_date"):
        targets[column] = pd.to_datetime(targets[column]).astype("datetime64[ns]")
    candidate_sources = []
    extra = ["safe_security_id", "issuer_link_confirmed_asof"]
    for path in checked_panels:
        year = int(path.stem)
        dates = targets.loc[targets.dt.dt.year.eq(year), "dt"].drop_duplicates().tolist()
        if not dates:
            continue
        records = pd.read_parquet(path, columns=[*fields, *LINK, *extra], filters=[("dt", "in", dates)])
        official = records.issuer_source.eq("step09_approved") & records.issuer_link_confirmed_asof.eq(True)
        receipt = records.issuer_source.isin(["local", "collected"])
        records = records.loc[records.safe_security_id.eq(True) & (official | receipt)].copy()
        records["receipt_date"] = pd.to_datetime(records.issuer_receipt.str[:8], format="%Y%m%d", errors="coerce")
        records["require_receipt"] = ~records.index.isin(official.index[official])
        records["issuer_source"] = "STEP18_" + records.issuer_source
        candidate_sources.append(records[[*fields, *LINK, "receipt_date", "require_receipt"]])
    for path in receipt_replays:
        records = pd.read_parquet(path, columns=[*fields, *LINK, "receipt_date"])
        records = records.loc[records.issuer_source.isin(REPLAY_SOURCES)].assign(require_receipt=True)
        candidate_sources.append(records)
    if not candidate_sources:
        return pd.DataFrame(columns=[*KEYS, *LINK])
    records = pd.concat(candidate_sources, ignore_index=True)
    for column in ("dt", "listing_date", "receipt_date", "issuer_available_on"):
        records[column] = pd.to_datetime(records[column]).astype("datetime64[ns]")
    receipt = records.issuer_receipt.astype("string")
    clock = (receipt.str.fullmatch(r"[0-9]{14}", na=False)
             & receipt.str[:8].eq(records.receipt_date.dt.strftime("%Y%m%d")).fillna(False)
             & records.listing_date.le(records.receipt_date)
             & records.receipt_date.lt(records.issuer_available_on))
    valid = (records.corp_code.astype("string").str.fullmatch(r"[0-9]{8}", na=False)
             & records.issuer_available_on.between(records.listing_date, records.dt)
             & (~records.require_receipt | clock))
    matches = targets.merge(records.loc[valid], on=fields, validate="1:m")
    unambiguous = matches.groupby(KEYS, observed=True).corp_code.transform("nunique").eq(1)
    return (matches.loc[unambiguous].sort_values(["issuer_available_on", "issuer_source", "issuer_receipt"])
            .drop_duplicates(KEYS)[[*KEYS, *LINK]].reset_index(drop=True))
