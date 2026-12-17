"""Input inventory, point-in-time repair, and the original STEP 25 return definition."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lxml import etree

from src.analysis.comparability_synchrony import VERSION_COLUMNS
from src.analysis.relative_valuation_inputs import _timing
from src.preprocessing.dart_additional_facts import parse_document
from src.preprocessing.dart_additional_fallback import parse as parse_xbrl
from src.preprocessing.dart_archive_repair_rules import ASSETS, LIABILITIES
from src.preprocessing.pit_originals import read_document
from src.preprocessing.valuation_research_inputs import Inputs, digest

KEY = ["dt", "corp_code"]
SECURITY = ["market", "code", "isin", "listing_date", "spell"]
SIGNAL_KEY = [*KEY, *SECURITY]
POOL = ["market", "taxonomy_version", "industry_raw", "scope"]
END = "label_end_60d"
LABEL = "market_adjusted_return_60d"
STATUS = "label_status_60d"
LABEL_FIELDS = ["entry_date", END, STATUS, "forward_return_60d", "market_return_60d", LABEL]
INTERNAL = pd.Timestamp("2022-01-01")
FINAL = pd.Timestamp("2024-01-01")
SPLITS = ("development", "internal_validation", "final_oos")
SPLIT_END = dict(zip(SPLITS, (INTERNAL, FINAL, pd.Timestamp("2027-01-01"))))
YEARS = range(2014, 2027)
FAMILIES = (
    "valuation_pit_panel", "financial_history_pit", "security_trading_eligibility",
    "market_features", "peer_scores", "peer_candidates",
)
PANEL_FIELDS = list(dict.fromkeys([
    *SIGNAL_KEY, *POOL, "currency", "receipt", "period_end", "receipt_date", "financial_available_on",
    "source_input_available_on", "issuer_available_on", "industry_date", "industry_available_on",
    "issuer_verified", "valid_financial", "price_observed", "observed_eligible", "krx_price_agrees",
    "industry_publication_verified", "industry_lag_eligible", "close", "volume", "market_cap_krw",
    "pbr_verified", "bps_verified_krw", "roe_verified_ratio", "debt_to_equity", "assets", "liabilities",
    "bps_fnguide_proxy_krw", "bps_missing_reason", "bps_local_document_recovered",
    "strict_value", "peer_base", "op_yoy_observations", "peer_eligibility_reason",
]))
HISTORY_FIELDS = ["rcept_no", "fiscal_year", "report_code", "verified_assets", "verified_liabilities",
                  *VERSION_COLUMNS]


def split(day):
    return np.select([day.lt(INTERNAL), day.lt(FINAL)], SPLITS[:2], default=SPLITS[2])


def _dates(rows):
    for field in {"dt", "listing_date", "ordering_end", "period_end", "receipt_date", "available_on",
                  "max_input_available_date", "issuer_available_on", "industry_date", "industry_available_on",
                  "financial_available_on", "source_input_available_on", "entry_date", END}.intersection(rows):
        rows[field] = pd.to_datetime(rows[field])
    for field in {"corp_code", "market", "code", "isin", "spell", "rcept_no", "receipt"}.intersection(rows):
        rows[field] = rows[field].astype("string")
    return rows


def inventory(root, manifest, inputs):
    paths = {}
    metadata = []
    expected = {row["path"]: row for row in manifest["files"]}
    for year in YEARS:
        for family in FAMILIES:
            phase = "development" if year < 2024 else "evaluation"
            relative = f"{phase}/year={year}/{family}.parquet"
            source = root / relative
            record = expected[relative]
            audit_only = family == "security_trading_eligibility" or (
                year < 2024 and family in {"financial_history_pit", "peer_candidates"})
            path = inputs.get("STEP26", source, relative, expected=record["sha256"])
            arrow = pq.ParquetFile(path)
            if arrow.metadata.num_rows != record["rows"]:
                raise ValueError(f"Parquet row count differs from the STEP 26 manifest: {path}")
            extra = inputs.rows[-1]
            metadata.append(dict(source="STEP26", year=year, family=family, absolute_path=str(path),
                                 bytes=extra["bytes"], rows=arrow.metadata.num_rows,
                                 columns=len(arrow.schema_arrow), sha256=extra["sha256"],
                                 dates=extra["dates"], mode="inventory_only" if audit_only else "used"))
            paths[year, family] = path
    return paths, metadata


def load_panel(paths, *, years=YEARS):
    parts = []
    for year in years:
        rows = _dates(pd.read_parquet(paths[year, "valuation_pit_panel"], columns=PANEL_FIELDS))
        if not rows.dt.dt.year.eq(year).all() or rows.duplicated(["dt", "market", "code"]).any():
            raise ValueError(f"Invalid security-month key for {year}")
        parts.append(rows)
    panel = pd.concat(parts, ignore_index=True)
    panel["split"] = split(panel.dt)
    issuer, finance, sector = _timing(panel)
    trade = (panel.observed_eligible.eq(True) & panel.price_observed.eq(True) & panel.krx_price_agrees.eq(True)
             & np.isfinite(panel.close) & panel.close.gt(0) & panel.volume.gt(0))
    unique = ~panel.loc[issuer & trade].duplicated(KEY, keep=False)
    sole = unique.reindex(panel.index, fill_value=False)
    finance &= panel.currency.eq("KRW").fillna(False)
    has_bps = panel.bps_verified_krw.gt(0) & np.isfinite(panel.bps_verified_krw)
    has_pbr = panel.pbr_verified.gt(0) & np.isfinite(panel.pbr_verified)
    consistent = pd.Series(np.isclose(panel.pbr_verified, panel.close / panel.bps_verified_krw.where(has_bps),
                                      rtol=1e-9, atol=1e-9), index=panel.index)
    panel["eligible_key"] = issuer & trade & sole
    panel["finance_pit"] = finance
    panel["sector_dated"] = sector
    panel["positive_book"] = has_bps & has_pbr & consistent & panel.strict_value
    panel["a_eligible"] = panel.eligible_key & finance & panel.positive_book
    panel["finance_input_source"] = np.where(np.isfinite(panel.debt_to_equity), "STEP26", "missing")
    panel["archive_status"] = "not_required"
    if panel.loc[panel.eligible_key].duplicated(KEY).any():
        raise ValueError("The analysis universe must have one security per issuer-month")
    return panel


def historical_versions(paths, legacy_path, inputs, expected_history):
    legacy_path = inputs.get("STEP19", legacy_path, expected=expected_history)
    legacy = _dates(pd.read_parquet(legacy_path, columns=VERSION_COLUMNS))
    if legacy.available_on.ge(FINAL).any():
        raise ValueError("The original STEP 19 receipt replay contains a final-period release")
    final_receipts = _dates(pd.concat([
        pd.read_parquet(paths[y, "financial_history_pit"], columns=HISTORY_FIELDS)
        for y in YEARS if y >= 2024
    ], ignore_index=True))
    if not final_receipts.available_on.ge(FINAL).all():
        raise ValueError("Final-period financial partitions overlap the frozen development vintage")
    return legacy, final_receipts


def _valid_exact_balances(core, scope, date, summary=None):
    if summary is not None and summary["scopes"].get(scope, {}).get("conflicting"):
        return None
    totals = [
        {float(row["normalized_amount"]) for row in core
         if row["validation_status"] == "eligible" and row["normalized_account"] == account
         and row["currency"] == "KRW" and row["period_start"] is None and row["period_end"] == date
         and row["fs_div"] == scope}
        for account in (ASSETS, LIABILITIES)
    ]
    if any(len(values) != 1 for values in totals):
        return None
    asset, liability = [next(iter(values)) for values in totals]
    if not np.isfinite([asset, liability]).all() or not asset > liability >= 0:
        return None
    return asset, liability


def recover_balance(panel, history, archive_root, archive_checksums):
    """Recover totals only from the exact accepted disclosure and accounting scope."""
    keys = ["corp_code", "receipt", "scope", "period_end", "receipt_date", "financial_available_on"]
    relevant = panel.a_eligible & panel.dt.ge(FINAL) & panel.debt_to_equity.isna()
    requests = panel.loc[relevant, [*keys, "code"]].drop_duplicates(keys)
    metadata = history.rename(columns={"rcept_no": "receipt", "available_on": "financial_available_on"})
    metadata = metadata.loc[metadata.version_verified.eq(True) &
                            metadata.max_input_available_date.le(metadata.financial_available_on)]
    metadata = metadata[[*keys, "fiscal_year", "report_code", "verified_assets", "verified_liabilities"]]
    metadata = metadata.drop_duplicates().drop_duplicates(keys, keep=False)
    requests = requests.merge(metadata, on=keys, how="left", validate="one_to_one")

    def read(row):
        identity = {key: getattr(row, key) for key in keys}
        if pd.isna(row.report_code) or pd.isna(row.fiscal_year):
            return identity | {"archive_status": "unmatched_verified_receipt"}
        date = row.period_end.date()
        meta = dict(rcept_no=row.receipt, corp_code=row.corp_code, stock_code=row.code,
                    receipt_date=row.receipt_date.date().isoformat(), period_end=date.isoformat(),
                    available_on=row.financial_available_on.date().isoformat(),
                    fiscal_year=int(row.fiscal_year), report_code=str(row.report_code), scopes=[row.scope])
        evidence = []
        # STEP 26 has already verified the clock for this selected original.
        if np.isfinite([row.verified_assets, row.verified_liabilities]).all():
            if row.verified_assets > row.verified_liabilities >= 0:
                evidence.append(("STEP26_history", (row.verified_assets, row.verified_liabilities), "", ""))
        for kind in ("document", "xbrl"):
            relative = f"{kind}/{row.receipt}.zip"
            path = archive_root / relative
            expected = archive_checksums.get(relative)
            if not expected or not path.is_file():
                continue
            checksum = digest(path)
            if checksum != expected:
                raise ValueError(f"Filing archive checksum mismatch: {relative}")
            try:
                if kind == "document":
                    cover = read_document(path)
                    if not cover or cover["doc_corp"] != row.corp_code or cover["cover_end"] != date.strftime("%Y%m%d"):
                        continue
                    _, core, summary = parse_document(path, meta, checksum)
                    if summary["scopes"].get(row.scope, {}).get("conflicting"):
                        return identity | {"archive_status": "document_balance_conflict"}
                    pair = _valid_exact_balances(core, row.scope, date, summary)
                else:
                    core, _, _ = parse_xbrl(path, meta, checksum, "original_available")
                    if any(fact["validation_status"] == "balance_conflict" and fact["fs_div"] == row.scope
                           and fact["period_end"] == date for fact in core):
                        return identity | {"archive_status": "xbrl_balance_conflict"}
                    pair = _valid_exact_balances(core, row.scope, date)
                if pair:
                    evidence.append((kind, pair, str(path), checksum))
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, BadZipFile, etree.XMLSyntaxError):
                continue
        if not evidence:
            return identity | {"archive_status": "no_verified_balance_totals"}
        source, (asset, liability), path, checksum = evidence[0]
        if any(not np.allclose((asset, liability), pair, rtol=1e-6, atol=1) for _, pair, _, _ in evidence[1:]):
            return identity | {"archive_status": "source_balance_disagreement"}
        return identity | dict(archive_status=f"recovered_{source}", recovered_assets=asset,
                               recovered_liabilities=liability, evidence_path=path, evidence_sha256=checksum)

    with ThreadPoolExecutor(max_workers=4) as pool:
        proofs = pd.DataFrame(pool.map(read, requests.itertuples(index=False)))
    if proofs.empty:
        return panel, proofs
    for field in ("recovered_assets", "recovered_liabilities"):
        if field not in proofs:
            proofs[field] = np.nan
    merged = panel.drop(columns="archive_status").merge(proofs[[*keys, "archive_status", "recovered_assets",
                         "recovered_liabilities"]], on=keys, how="left", validate="many_to_one")
    merged["archive_status"] = merged.archive_status.fillna("not_required")
    apply = relevant & merged.archive_status.str.startswith("recovered_")
    for field in ("assets", "liabilities"):
        candidate = merged[f"recovered_{field}"]
        agree = merged[field].isna() | np.isclose(merged[field], candidate, rtol=1e-6, atol=1)
        merged.loc[apply & ~agree, "archive_status"] = "panel_balance_conflict"
        apply &= agree
    merged.loc[apply, "debt_to_equity"] = (merged.recovered_liabilities /
        (merged.recovered_assets - merged.recovered_liabilities).where(apply))
    merged.loc[apply, "finance_input_source"] = merged.loc[apply, "archive_status"]
    return merged.drop(columns=["recovered_assets", "recovered_liabilities"]), proofs


def market_calendar(paths, *, years=YEARS):
    index = _dates(pd.concat([pd.read_parquet(paths[y, "market_features"],
                             columns=["dt", "market", "close", "pos"]) for y in years], ignore_index=True))
    index = index.sort_values(["market", "dt"])
    markets = [g for _, g in index.groupby("market")]
    if (set(index.market) != {"KOSDAQ", "KOSPI"} or index.duplicated(["market", "dt"]).any() or
            not np.array_equal(markets[0].dt, markets[1].dt) or not np.array_equal(markets[0].pos, markets[1].pos)
            or not np.all(np.diff(markets[0].pos) == 1) or not index.close.gt(0).all()):
        raise ValueError("KRX calendars, session positions or market closes do not reconcile")
    return index


def existing_labels(path, panel, index, inputs, expected):
    source = inputs.get("STEP25", path, expected=expected)
    labels = _dates(pd.read_parquet(source, columns=[*SIGNAL_KEY, *LABEL_FIELDS, "price_match", "close"]))
    if labels.dt.ge(FINAL).any() or labels.duplicated(KEY).any():
        raise ValueError("STEP25 cached labels violate their permitted date range or issuer-month key")
    labeled = labels[labels[LABEL].notna()]
    limits = pd.to_datetime(np.where(labeled.dt.lt(INTERNAL), INTERNAL, FINAL))
    if not (labeled[END].lt(limits) & labeled[STATUS].eq("observed") & labeled.price_match).all():
        raise ValueError("Invalid or unpurged original STEP25 labels")
    validate_labels(labeled, index)
    result = panel[SIGNAL_KEY + ["close"]].merge(labels.drop(columns="price_match"),
        on=SIGNAL_KEY+["close"], how="left", validate="one_to_one")
    result[STATUS] = result[STATUS].fillna("step25_exact_key_missing")
    return result.drop(columns="close")


def validate_labels(rows, index):
    validate_forward_labels(rows.rename(columns={
        END: "label_end", LABEL: "market_adjusted_return",
        "market_return_60d": "market_return", "forward_return_60d": "forward_return",
    }), index, 60)


def validate_forward_labels(rows, index, horizon):
    calendar = index.set_index(["market", "dt"])
    dates = [pd.MultiIndex.from_arrays([rows.market, rows[field]]) for field in ("dt", "entry_date", "label_end")]
    anchor, entry, end = [calendar.pos.reindex(key).to_numpy() for key in dates]
    expected_market = calendar.close.reindex(dates[2]).to_numpy() / calendar.close.reindex(dates[1]).to_numpy() - 1
    if (not ((entry == anchor + 1) & (end == entry + horizon)).all()
            or not np.allclose(rows.market_return, expected_market, rtol=1e-8, atol=1e-10)
            or not np.allclose(rows.market_adjusted_return, rows.forward_return - rows.market_return, atol=1e-12)):
        raise ValueError("Market-session horizon, KRX market return or excess-return arithmetic differs from STEP25")


def forward_labels(panel, index, daily_files, *, horizons, start, observed_through=None,
                   purge_splits=False, diagnose_halts=False):
    """Compute next-close to +H-session STEP77 labels for one shared set of signal rows."""
    horizons = tuple(horizons)
    if (not horizons or any(type(h) is not int or h <= 0 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("Expected distinct positive integer horizons")
    cutoff = index.dt.max() if observed_through is None else pd.Timestamp(observed_through)
    anchors = panel.loc[panel.eligible_key & panel.dt.between(start, cutoff), [*SIGNAL_KEY, "close"]]
    anchors = anchors.merge(index[["dt", "market", "pos"]], on=["dt", "market"], how="left", validate="many_to_one")
    if anchors.pos.isna().any():
        raise ValueError("A signal session is absent from the market calendar")

    fields = [
        *SIGNAL_KEY, "horizon", "entry_date", "label_end", "entry_status", "label_status",
        "forward_return", "market_return", "market_adjusted_return",
    ]
    if anchors.empty:
        return anchors.reindex(columns=fields)
    security = ", ".join(SECURITY)
    windows = ", ".join(f"h{h} as (w rows between 2 following and {h + 1} following)" for h in horizons)
    returns = ", ".join(
        f"case when count(r) over h{h} = {h} and max(pos) over h{h} = pos + {h + 1} "
        f"then exp(sum(ln(1+r)) over h{h})-1 end as r{h}" for h in horizons
    )
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB", "preserve_insertion_order": False}) as db:
        db.register("signal", anchors)
        db.register("sessions", index.loc[index.dt.le(cutoff), ["dt", "market", "pos"]])
        daily_input = db.read_parquet([str(p) for p in daily_files])
        daily_input.create_view("daily_input")
        halt_windows = diagnose_halts and "trading_status" in daily_input.columns
        halt = ", d.trading_status = 'official_halt' as halted" if halt_windows else ""
        halt_output = ""
        if halt_windows:
            returns += ", lead(halted) over w as entry_halted, " + ", ".join(
                f"min(pos) filter (where halted) over h{h} as first_halt{h}" for h in horizons
            )
            halt_output = ", w.entry_halted, " + ", ".join(f"w.first_halt{h}" for h in horizons)
        db.execute(f"""
            create temp view daily as
            select d.dt, {', '.join('d.' + k for k in SECURITY)}, d.corp_code, i.pos, d.close,
                d.observed_eligible and d.krx_price_agrees and d.volume > 0 and d.close > 0 as tradable,
                case when d.price_observed and d.krx_price_agrees and isfinite(d.adjusted_price_return)
                     and d.adjusted_price_return > -1 then d.adjusted_price_return end as r{halt}
            from daily_input d join sessions i on d.market = i.market and d.dt = i.dt
            semi join (select distinct {security} from signal) s
              on {' and '.join(f'd.{k} = s.{k}' for k in SECURITY)}
        """)
        if db.sql(f"select 1 from daily group by {security}, pos having count(*) > 1 limit 1").fetchall():
            raise ValueError("Duplicate listing-spell trading session in STEP77")
        paths = db.sql(f"""
            with windows as (
                select *, lead(pos) over w as entry_pos, lead(tradable) over w as entry_tradable,
                    {returns}
                from daily
                window w as (partition by {security} order by pos), {windows}
            )
            select {', '.join('s.' + k for k in SIGNAL_KEY)}, w.pos as verified_pos,
                   w.entry_pos, w.entry_tradable, {', '.join(f'w.r{h}' for h in horizons)}{halt_output}
            from signal s left join windows w
            on {' and '.join(f's.{k} = w.{k}' for k in SIGNAL_KEY)} and s.close = w.close
        """).df()
    rows = anchors.merge(_dates(paths), on=SIGNAL_KEY, validate="one_to_one")
    market_dates = index.set_index(["market", "pos"]).dt
    market_close = index.set_index(["market", "pos"]).close

    entry = rows.pos + 1
    entry_keys = pd.MultiIndex.from_arrays([rows.market, entry])
    rows["entry_date"] = market_dates.reindex(entry_keys).to_numpy()
    entry_available = rows.entry_date.le(cutoff)
    entry_ok = (rows.verified_pos.eq(rows.pos) & rows.entry_tradable.eq(True) & rows.entry_pos.eq(entry)).fillna(False)
    rows["entry_status"] = np.select([~entry_available, ~entry_ok.to_numpy(bool)],
                                      ["entry_not_yet_observed", "entry_unverified"], default="verified")
    entry_close = market_close.reindex(entry_keys).to_numpy()
    pieces = []
    if purge_splits:
        limits = pd.Series(split(rows.dt), index=rows.index).map(SPLIT_END)

    for h in horizons:
        result = rows[[*SIGNAL_KEY, "entry_date", "entry_status"]].copy()
        end_keys = pd.MultiIndex.from_arrays([rows.market, entry + h])
        result["horizon"] = h
        result["label_end"] = market_dates.reindex(end_keys).to_numpy()
        beyond_data = ~result.label_end.le(cutoff)
        crossing = pd.Series(False, index=rows.index)
        if purge_splits:
            # If the complete calendar reaches the boundary and +H is still absent,
            # its date must also fall outside this split.
            calendar_through = max(index.dt.max(), cutoff)
            crossing = result.label_end.ge(limits) | (result.label_end.isna() & limits.le(calendar_through + pd.Timedelta(days=1)))
        prices = market_close.reindex(end_keys).to_numpy() / entry_close - 1
        path_return = rows[f"r{h}"]
        result["label_status"] = np.select(
            [crossing, beyond_data, ~entry_ok.to_numpy(bool), ~np.isfinite(path_return)],
            ["split_boundary", "end_beyond_data", "entry_unverified", "path_unverified"],
            default="observed",
        )
        if halt_windows:
            halt_at_entry = rows.entry_pos.eq(entry) & rows.entry_halted.eq(True)
            halt_during_path = rows[f"first_halt{h}"].le(entry + h)
            confirmed_halt = ((result.label_status.eq("entry_unverified") & halt_at_entry)
                              | (result.label_status.eq("path_unverified") & halt_during_path))
            result.loc[confirmed_halt.fillna(False), "label_status"] = "official_halt"
        result["market_return"] = pd.Series(prices, index=rows.index).where(~(beyond_data | crossing))
        result["forward_return"] = path_return.where(result.label_status.eq("observed"))
        result["market_adjusted_return"] = result.forward_return - result.market_return
        validate_forward_labels(result.loc[result.market_adjusted_return.notna()], index, h)
        pieces.append(result[fields])
    return pd.concat(pieces, ignore_index=True)


def final_labels(panel, index, daily_files, *, start=None):
    """Return the original STEP25-compatible 60-session fields for existing callers."""
    start = FINAL if start is None else start
    return forward_labels(panel, index, daily_files, horizons=(60,), start=start).rename(columns={
        "label_end": END, "label_status": STATUS, "forward_return": "forward_return_60d",
        "market_return": "market_return_60d", "market_adjusted_return": LABEL,
    })[SIGNAL_KEY + LABEL_FIELDS]
