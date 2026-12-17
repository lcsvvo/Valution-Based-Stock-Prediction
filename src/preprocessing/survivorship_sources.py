"""STEP 33 source resolution and dated security/quote joins."""

from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from .valuation_research_inputs import Inputs

STAGE = "33_survivorship_bias_recovery"
MARKETS = ("KOSPI", "KOSDAQ")
EQUITY_GROUPS = ("주권", "외국주권", "부동산투자회사", "선박투자회사", "투자회사")
IDENTITY = ["market", "code", "isin", "listing_date"]
SPELL = [*IDENTITY, "spell"]
KEY = ["dt", *SPELL]
SYMBOL_DAY = ["dt", "market", "code"]
STEP05 = Path("data/processed/05_data_collection")
QUOTES = STEP05 / "run_20261204_190320_742594"
SECURITIES = STEP05 / "run_20261206_012336/historical_securities"
STEP26 = Path("data/processed/26_valuation_research_preprocessing")
STEP77 = Path("data/processed/final_preprocessing")
KRX_PBR = Path("data/processed/krx_bps_pbr_yearly")
STEP18 = Path("data/processed/18_price_financial_pit")


def dated(rows, *fields):
    for field in fields:
        rows[field] = pd.to_datetime(rows[field].astype("string"), format="mixed").astype("datetime64[ns]")
    return rows


def normalize_code(values):
    return values.astype("string").str.strip().str.upper().str.replace(r"^A(?=\d{6}$)", "", regex=True).str.zfill(6)


def source_inventory(root, raw, years, pr103=None):
    git_dir = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      cwd=root, text=True).strip()
    inputs = Inputs([Path(git_dir) / "lfs/objects"])
    paths = {}

    def get(key, family, relative, *, base=root, required=True, used=True, declared_key=()):
        paths[key] = inputs.get(family, base / relative, str(relative).replace("\\", "/"),
                                required=required, used=used, key=declared_key)

    get("vendor", "vendor_daily", Path("daily.parquet"), base=raw, declared_key=("시장", "종목코드", "거래일"))
    get("vendor_quarterly", "vendor_quarterly", Path("quarterly.parquet"), base=raw, used=False,
        declared_key=("시장", "종목코드", "회계연도", "회계분기"))
    get("official", "KRX_20037", Path("data/raw/krx/delisting/krx_delisted_20130101_20261204.csv"),
        declared_key=("시장구분", "종목코드", "상장일", "폐지일"))
    get("prior_exits", "STEP05_prior", QUOTES / "prior/delistings.parquet")
    get("mapped", "STEP10", Path("data/processed/10_price_mapping/price_panel.parquet"), declared_key=KEY)
    get("step19", "STEP19", STEP18 / "issuer_quarter_versions.parquet", declared_key=("corp_code", "rcept_no", "scope"))
    get("filing_identity", "STEP18_document_proof", STEP18 / "original_evidence.parquet", declared_key=("rcept_no", "doc_corp"))
    get("dividends", "STEP16", Path("data/processed/16_corporate_actions/cash_dividends.parquet"), used=False)
    get("settlement", "delisting_outcomes", Path("data/processed/delisting/delisting_outcomes.csv"),
        declared_key=("stock_code", "episode"))
    for year in years:
        phase = "development" if year <= 2023 else "evaluation"
        for family in ("daily", "delisted_price_supplement"):
            get((year, family), "STEP77", STEP77 / phase / family / f"{year}.parquet", declared_key=KEY)
        for family in ("listing_history", "issuer_mapping", "corporate_actions", "dividends"):
            get((year, family), "STEP77_reference", STEP77 / "reference" / family / f"{year}.parquet")
        for family in ("valuation_pit_panel", "market_features", "peer_scores", "financial_history_pit"):
            get((year, family), "STEP26", STEP26 / phase / f"year={year}" / f"{family}.parquet",
                used=family != "peer_scores" or year < 2024)
        get((year, "step18"), "STEP18", STEP18 / "price_financial.parquet" / f"{year}.parquet", required=False)
        get((year, "valuation"), "KRX_PBR_BPS", KRX_PBR / f"krx_bps_pbr_{year}.parquet", declared_key=SYMBOL_DAY)
        if pr103 is not None:
            get((year, "pr103"), "PR103_PER_recovery", Path(phase) / f"year={year}/valuation_pit_panel.parquet",
                base=pr103, declared_key=KEY)
        for month in range(1, 13):
            for market in MARKETS:
                name = f"{market.lower()}_{year}_{month:02d}.parquet"
                get((year, month, market, "securities"), "STEP05_identity", SECURITIES / name, declared_key=SYMBOL_DAY)
                get((year, month, market, "quotes"), "STEP05_quotes", QUOTES / "krx_quotes" / name, declared_key=SYMBOL_DAY)
    return paths, inputs


def unique(rows, fields):
    rows = rows.drop_duplicates()
    return rows.loc[~rows.duplicated(fields, keep=False)]


def official_exits(path, cutoff, prior=None, *, keep_other_securities=False):
    fields = {"종목코드": "code", "종목명": "security_name", "시장구분": "market", "주식종류": "share_class",
              "증권구분": "security_group",
              "상장일": "listing_date", "폐지일": "delisting_date", "폐지사유": "reason",
              "정리매매기간_시작일": "liq_start", "정리매매기간_종료일": "liq_end",
              "이전상장후_종목코드": "successor_code"}
    rows = pd.read_csv(path, dtype="string", encoding="utf-8-sig", usecols=list(fields)).rename(columns=fields)
    rows = dated(rows, "listing_date", "delisting_date", "liq_start", "liq_end")
    rows["code"] = normalize_code(rows.code)
    rows["successor_code"] = normalize_code(rows.successor_code)
    rows = rows.loc[rows.market.isin(MARKETS) & rows.share_class.eq("보통주")
                    & rows.delisting_date.between("2014-01-01", cutoff)].drop_duplicates().copy()
    rows["listing_source"] = "KRX_20037"
    if keep_other_securities:
        return rows
    rows = rows.loc[rows.security_group.isin(EQUITY_GROUPS)].copy()
    rows["reason_source"] = pd.Series("KRX_20037", index=rows.index, dtype="string").where(rows.reason.notna())
    if prior is not None:
        notes = pd.read_parquet(prior, columns=["market", "stock_code", "delisting_date", "reason"])
        notes = dated(notes.rename(columns={"stock_code": "code", "reason": "prior_reason"}), "delisting_date")
        notes["code"] = normalize_code(notes.code)
        keys = ["market", "code", "delisting_date"]
        unambiguous = unique(rows[keys + ["listing_date"]], keys)[keys]
        notes = unique(notes.dropna(subset=["prior_reason"]), keys).merge(unambiguous, on=keys, validate="one_to_one")
        rows = rows.merge(notes, on=keys, how="left", validate="many_to_one")
        filled = rows.reason.fillna("").str.strip().eq("") & rows.prior_reason.notna()
        rows.loc[filled, "reason_source"] = "STEP05_prior"
        rows.loc[filled, "reason"] = rows.loc[filled, "prior_reason"]
        rows = rows.drop(columns="prior_reason")
    return classify_exits(rows)


def classify_exits(rows):
    rules = {
        "transfer": r"이전\s*상장|시장\s*이전|코스닥시장\s*상장$|유가증권시장\s*상장$",
        "spac": r"상장예비심사|스팩|SPAC",
        "merger_exchange": r"합병|완전\s*자회사|주식\s*교환|주식\s*이전",
        "voluntary": r"자진|자발|신청에\s*의한",
        "distress": r"부도|파산|자본.*잠식|감사의견|감사보고서|사업보고서|실질심사|횡령|배임|미달|미제출|영업정지|퇴출",
        "unknown": r"^\s*$",
    }
    rows["reason_type"] = np.select([rows.reason.fillna("").str.contains(regex, case=False).to_numpy(bool)
                                     for regex in rules.values()], list(rules), default="other")
    rows["code_change_reported"] = rows.successor_code.astype("string").ne(rows.code.astype("string")).where(
        rows.successor_code.notna())
    rows["merger_exchange_reported"] = rows.reason_type.eq("merger_exchange")
    rows["transfer_reported"] = rows.reason_type.eq("transfer")
    rows["demerger_reported"] = rows.reason.str.contains(r"인적분할|물적분할", na=False)
    return rows


def krx_month(security_path, quote_path):
    securities = pd.read_parquet(security_path, columns=["date", "market", "stock_code", "isin", "listing_date",
                                                        "security_name", "share_class", "flag_join_excluded"])
    securities = securities.loc[~securities.pop("flag_join_excluded").fillna(True) & securities.share_class.eq("보통주")]
    securities = dated(securities.rename(columns={"date": "dt", "stock_code": "code"}), "dt", "listing_date")
    securities = securities.loc[securities["isin"].notna() & securities.listing_date.le(securities.dt)]
    quotes = pd.read_parquet(quote_path, columns=["date", "market", "stock_code", "close", "volume", "turnover_krw",
                                                 "listed_shares", "market_cap_krw", "flag_join_excluded", "price_basis",
                                                 "raw_cmpprevdd_prc", "raw_fluc_rt"])
    quotes = quotes.loc[~quotes.pop("flag_join_excluded").fillna(True) & quotes.pop("price_basis").eq("krx_unadjusted")]
    quotes = dated(quotes.rename(columns={"date": "dt", "stock_code": "code"}), "dt")
    for field in ("raw_cmpprevdd_prc", "raw_fluc_rt"):
        quotes[field] = pd.to_numeric(quotes[field], errors="coerce")
    quotes["reference_krw"] = quotes.close - quotes.pop("raw_cmpprevdd_prc")
    quotes["krx_reported_return"] = quotes.pop("raw_fluc_rt") / 100
    return unique(securities, SYMBOL_DAY).merge(unique(quotes, SYMBOL_DAY), on=SYMBOL_DAY,
                                                 how="left", validate="one_to_one")
