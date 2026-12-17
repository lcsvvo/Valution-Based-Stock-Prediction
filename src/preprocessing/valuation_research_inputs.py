"""Read verified local input bodies and apply exact-key, null-only supplements."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis.relative_valuation_inputs import _timing, positive_finite

from .valuation_research_market import KEY

FILING = ["corp_code", "receipt", "scope", "period_end", "receipt_date", "financial_available_on"]
HISTORY = ["corp_code", "rcept_no", "scope", "period_end", "receipt_date", "available_on"]
RECOVER = ["assets", "liabilities", "revenue_q", "operating_income_q", "revenue_yoy"]
SENSITIVE = {"raw_return", "network_return", "total_return", "realized_total_public_date",
             "base_return", "adjusted_price_return", "prev_close"}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Inputs:
    def __init__(self, roots=()):
        self.roots = tuple(map(Path, roots))
        self.rows = []
        self.consumed = {}

    def get(self, family, path, label=None, *, required=True, expected=None, key=(), used=True):
        path = Path(path)
        label = label or path.name
        original = path
        availability, rows, schema, dates = "missing", None, None, {}
        if path.is_file():
            with path.open("rb") as stream:
                marker = stream.read(128)
            if marker.startswith(b"version https://git-lfs.github.com/spec/"):
                availability = "lfs_pointer_only"
                pointer = re.search(rb"oid sha256:([a-f0-9]{64})", marker)[1].decode()
                if expected and expected != pointer:
                    raise ValueError(f"LFS pointer disagrees with published input {family}/{label}")
                expected = pointer
                for root in self.roots:
                    body = root / pointer[:2] / pointer[2:4] / pointer
                    if body.is_file():
                        path = body
                        break
            if path != original or availability != "lfs_pointer_only":
                availability = "local_file"
                if original.suffix == ".parquet":
                    parquet = pq.ParquetFile(path)
                    rows = parquet.metadata.num_rows
                    schema = json.dumps({f.name: str(f.type) for f in parquet.schema_arrow}, ensure_ascii=False)
                    for idx, name in enumerate(parquet.schema.names):
                        if name not in {"dt", "date", "period_end", "report_period_end", "available_on",
                                        "available_date", "financial_available_on", "receipt_date"}:
                            continue
                        stats = [parquet.metadata.row_group(i).column(idx).statistics
                                 for i in range(parquet.num_row_groups)]
                        pairs = [(s.min, s.max) for s in stats if s is not None and s.has_min_max]
                        if pairs:
                            dates[name] = [str(min(a for a, _ in pairs)), str(max(b for _, b in pairs))]
        checksum = digest(path) if availability == "local_file" else None
        if expected and checksum and checksum != expected:
            raise ValueError(f"Checksum mismatch for {family}/{label}")
        self.rows.append(dict(source=family, path=label, availability=availability, used=used and checksum is not None,
                              bytes=path.stat().st_size if path.exists() else None, rows=rows, columns=schema,
                              dates=json.dumps(dates), declared_key=",".join(key), sha256=checksum,
                              expected_sha256=expected))
        if used and checksum:
            self.consumed[path.resolve()] = checksum
        if required and not checksum:
            raise FileNotFoundError(f"{family}/{label}: {availability}")
        return path if checksum else None

    def verify_unchanged(self):
        return sum(digest(path) != checksum for path, checksum in self.consumed.items())


def fill_exact(base, supplement, keys, fields, available, label):
    """Use original values preferentially and retain the status of each filled field."""
    result = base.copy()
    if supplement is None:
        for field in fields:
            result[f"{field}_{label}"] = False
        return result
    cols = [*keys, *fields, "max_recovery_input_available_on"]
    patch = supplement[cols].dropna(subset=keys)
    if patch.duplicated(keys).any():
        raise ValueError(f"Duplicate {label} match keys")
    result = result.merge(patch, on=keys, how="left", suffixes=("", "_patch"), validate="many_to_one")
    timely = result.max_recovery_input_available_on.le(result[available])
    for field in fields:
        incoming = result.pop(f"{field}_patch")
        applied = result[field].isna() & incoming.notna() & timely
        result[f"{field}_{label}"] = applied
        result[field] = result[field].where(~applied, incoming)
    result[f"{label}_available_on"] = result.pop("max_recovery_input_available_on").where(timely)
    return result


def eval_history(verified):
    """Adapt STEP 77 verified rows to the STEP 19 receipt replay selector."""
    rows = verified.rename(columns={"ticker": "stock_code", "report_period_end": "period_end",
                                    "available_date": "available_on", "timing_verified": "version_verified",
                                    "report_code": "report_code"}).copy()
    rows["ordering_end"] = rows.period_end
    # STEP 77 publishes the vintage present in its verified input. Frozen vendor
    # values remain available for audit, but cannot stand in for a verified quarter.
    for field in ("revenue_q", "operating_income_q", "net_income_q"):
        rows[field] = rows[field].where(rows[f"{field}_method"].isin(["reported",
                                                                     "same_fiscal_year_ytd_difference"]))
    rows["history_source"] = "STEP77_verified_quarterly"
    return rows


def link_evaluation_versions(history, pit_file):
    """Carry an original/amendment tag only when STEP 77 supplies an exact match."""
    source = pd.read_parquet(pit_file, columns=[*FILING, "original_receipt", "receipt_version"])
    matched = source.dropna(subset=FILING).drop_duplicates()
    matched = matched.loc[~matched.duplicated(FILING, keep=False)]
    matched = matched.rename(columns={"receipt": "rcept_no", "financial_available_on": "available_on"})
    history = history.copy()
    for field in ("period_end", "receipt_date", "available_on"):
        history[field] = pd.to_datetime(history[field])
        matched[field] = pd.to_datetime(matched[field])
    return history.merge(matched, on=HISTORY, how="left", validate="many_to_one")


def read_receipt_ledger(path):
    fields = ["corp_code", "rcept_no", "receipt_date", "report_period_end", "available_date", "correction_tag"]
    rows = pd.read_parquet(path, columns=fields).rename(columns={
        "rcept_no": "receipt", "report_period_end": "period_end", "available_date": "financial_available_on"})
    for field in ("receipt_date", "period_end", "financial_available_on"):
        rows[field] = pd.to_datetime(rows[field], errors="coerce")
    return rows.dropna(subset=["corp_code", "receipt", "period_end", "financial_available_on"]).drop_duplicates()


def check_evaluation_receipts(panel, ledger):
    """Reconcile evaluation month-end receipts against the exact local metadata ledger."""
    keys = [key for key in FILING if key != "scope"]
    selected = panel.loc[panel.financial_timing_ok, ["dt", *keys]].copy()
    metadata = ledger.drop_duplicates(keys, keep=False)
    match = selected.merge(metadata, on=keys, how="left", validate="many_to_one", indicator=True)
    amendments = ledger.loc[ledger.correction_tag.eq("기재정정"),
                            ["corp_code", "period_end", "financial_available_on"]]
    matched = selected.merge(amendments, on=["corp_code", "period_end"], suffixes=("", "_amendment"))
    stale = (matched.financial_available_on_amendment.gt(matched.financial_available_on)
             & matched.financial_available_on_amendment.le(matched.dt))
    return dict(ledger_receipt_unmatched=int(match._merge.ne("both").sum()),
                dated_content_amendment_after_selected_receipt=int(stale.sum()),
                tagged_original=int(match.correction_tag.eq("").sum()),
                selected_amendment=int(match.correction_tag.fillna("").ne("").sum()))


def prepare_panel(rows, settings, balanced_totals=None):
    for field in ("dt", "listing_date", "issuer_available_on", "receipt_date", "period_end",
                  "financial_available_on", "source_input_available_on", "industry_date", "industry_available_on"):
        rows[field] = pd.to_datetime(rows[field])
    issuer, financial, sector = _timing(rows)
    financial &= rows.currency.eq("KRW").fillna(False)
    rows["issuer_timing_ok"], rows["financial_timing_ok"], rows["industry_timing_ok"] = issuer, financial, sector
    if balanced_totals is not None:
        from .financial_gap_pit_inputs import fill_balanced_totals

        rows = fill_balanced_totals(rows, balanced_totals, FILING, ("assets", "liabilities"))
    ordinary_trade = rows.observed_eligible.fillna(False) & rows.price_observed.fillna(False)
    ordinary_trade &= rows.krx_price_agrees.fillna(False) & positive_finite(rows.close)
    unambiguous = ~rows.loc[issuer & ordinary_trade].duplicated(["dt", "corp_code"], keep=False)
    identity = pd.Series(False, index=rows.index)
    identity.loc[unambiguous.index] = unambiguous
    rows["peer_base"] = identity & ordinary_trade & financial
    rows["strict_industry"] = sector & rows.industry_publication_verified.fillna(False)
    rows["industry_lag_eligible"] = sector & (
        rows.industry_available_on + pd.Timedelta(days=settings["industry_extra_lag_days"])).le(rows.dt)
    rows["strict_value"] = positive_finite(rows.bps_verified_krw) & positive_finite(rows.pbr_verified)
    rows["strict_value"] &= np.isclose(rows.pbr_verified, rows.close / rows.bps_verified_krw,
                                       rtol=1e-9, atol=1e-9)
    total_equity = rows.assets - rows.liabilities
    rows["debt_to_equity"] = (rows.liabilities / total_equity.where(positive_finite(total_equity))).where(
        financial & rows.liabilities.ge(0) & np.isfinite(rows.liabilities))
    rows["financial_features"] = (financial & np.isfinite(rows[["roe_verified_ratio", "revenue_yoy",
                                                                "debt_to_equity"]]).all(axis=1))
    # Ratios use the verified KRX market cap and a KRW consolidated or separate
    # earnings series already reconciled by STEP 77.
    rows["per"] = (rows.market_cap_krw / rows.net_income_ttm.where(positive_finite(rows.net_income_ttm))).where(
        financial & (rows.scope.eq("OFS") | rows.family_classes.eq(1)))
    rows["quarter_end_anchor"] = rows.dt.dt.month.isin([3, 6, 9, 12])
    rows["size_band"] = "unverified_market_cap"
    band = rows.groupby(["dt", "market"]).market_cap_krw.rank(pct=True)
    rows.loc[band.le(1/3), "size_band"] = "small"
    rows.loc[band.gt(1/3) & band.le(2/3), "size_band"] = "mid"
    rows.loc[band.gt(2/3), "size_band"] = "large"
    rows["peer_eligibility_reason"] = np.select(
        [~ordinary_trade, ~issuer, ~identity, ~financial, ~sector],
        ["trade_or_price_unverified", "issuer_or_spell_unverified", "ambiguous_issuer",
         "filing_timing_scope_unverified", "dated_industry_missing"], default="dated_industry_input")
    return rows
