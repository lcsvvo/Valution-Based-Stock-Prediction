"""Publish the six requested measures against the existing STEP 30 monthly panel."""

import argparse
import json
from pathlib import Path
import sqlite3
import tempfile

import duckdb
import numpy as np
import pandas as pd

from .collect_financial_gaps import TERMINAL, request_key
from .financial_gap_pit_inputs import read_balanced_totals
from .financial_metric_accounts import read_history
from .financial_metric_calculation import FILING, KEY, LINEAGE, METRICS, finite
from .run_financial_metric_calculation import FINAL_RECOVERY_METRICS as TARGETS
from .valuation_research_inputs import digest


REVIEW = ("roa", "ocf_yield")
CORE = [name for name in TARGETS if name not in REVIEW]
BASELINE_COLUMNS = {"roa": "roa_operating_ttm_review", "ocf_yield": "ocf_yield_ttm_review"}
LABELS = {"ocf_yield": "OCF Yield", "roe_verified_ratio": "귀속 ROE", "roa": "영업이익 ROA",
          "operating_margin_q": "영업이익률", "revenue_yoy": "매출 증가율", "debt_to_equity": "부채비율"}
RATIO_RTOL, RATIO_ATOL = 0.001, 1e-6


def same_filing(left, right):
    fields = list(FILING)
    return left[fields].notna().all(axis=1) & left[fields].eq(right[fields]).fillna(False).all(axis=1)


def conflict_details(metric, panel, existing, proposal, candidate, mask):
    rows = panel.loc[mask]
    matched = candidate.loc[mask]
    result = matched[[*FILING, *LINEAGE]].copy()
    result["metric"] = metric
    result["existing_value"] = existing.loc[mask]
    result["candidate_value"] = proposal.loc[mask]
    result["selected_value"] = result.existing_value
    result["existing_panel_receipt"] = rows.receipt
    result["selection"] = "retain_existing_verified_value"
    result["evidence"] = "different_same_filing_calculation_inputs_unresolved"
    if metric == "ocf_yield":
        market = finite(rows.market_cap_krw).where(rows.market_cap_krw.gt(0))
        result["existing_ocf_ttm"] = finite(rows.operating_cash_flow_ttm)
        result["candidate_ocf_ttm"] = finite(matched.operating_cash_flow_ttm)
        result["market_cap_krw"] = market
        agrees = np.isclose(result.existing_value, result.existing_ocf_ttm / market, rtol=1e-9, atol=1e-12)
        result["evidence"] = result.evidence.mask(agrees, "different_ocf_ttm_same_market_cap")
    if metric in ("roa", "roe_verified_ratio"):
        account = "operating_income" if metric == "roa" else "net_income"
        alternate = matched.ttm_reconstructed_accounts.astype("string").fillna("").str.split("|")
        result["evidence"] = result.evidence.mask(alternate.map(lambda names: account in names),
                                                  "candidate_ttm_uses_verified_annual_or_ytd")
    if metric == "revenue_yoy" and "revenue_yoy_method" in rows:
        result["existing_reported_method"] = rows.revenue_yoy_method
    return result.reset_index()


def debt_evidence(step26, history_paths, source_paths):
    clocks = [pd.read_parquet(path, columns=["dt"]).dt for path in step26.glob("*/*/market_features.parquet")]
    calendar = pd.DatetimeIndex(pd.concat(clocks).dropna().drop_duplicates().sort_values())
    columns = {"rcept_no": "receipt", "available_on": "financial_available_on"}
    history = read_history(history_paths).rename(columns=columns)
    qualified = history.version_verified.eq(True) & history.currency.eq("KRW") & history.verified_assets.gt(0)
    liabilities = finite(history.verified_liabilities)
    equity = finite(history.verified_assets) - liabilities
    history = history.loc[qualified & liabilities.ge(0) & equity.gt(0), FILING].assign(
        reported_debt_ratio=liabilities / equity, debt_basis="step26_verified_balance")
    history = history.drop_duplicates()
    parts = [history.loc[~history.duplicated(FILING, keep=False)]]
    with duckdb.connect(config={"threads": 4}) as db:
        for paths in source_paths:
            parts.append(read_balanced_totals(db, paths, calendar, reconstruct_debt=True).rename(columns=columns))
    return pd.concat(parts, ignore_index=True).drop_duplicates(FILING).set_index(FILING)


def add_debt_evidence(panel, debt):
    alternative = panel.reindex(columns=[f"per_linked_{name}" for name in FILING]).set_axis(FILING, axis=1)
    direct = debt.reindex(pd.MultiIndex.from_frame(panel[FILING])).set_axis(panel.index)
    reported = debt.reindex(pd.MultiIndex.from_frame(alternative)).set_axis(panel.index)
    day = pd.Series(panel.index.get_level_values("dt"), index=panel.index)
    columns = ["per_linked_official_receipt_confirmed", "per_linked_verified_statement_scope"]
    verified = panel.issuer_timing_ok.eq(True) & panel.financial_timing_ok.eq(True) & panel.financial_available_on.le(day)
    secondary = (panel.reindex(columns=columns).eq(True).all(axis=1)
                 & panel.per_linked_currency.eq("KRW") & panel.per_linked_issuer_available_on.le(day)
                 & alternative.scope.isin(["CFS", "OFS"])
                 & alternative.period_end.lt(alternative.receipt_date)
                 & alternative.receipt_date.lt(alternative.financial_available_on)
                 & alternative.financial_available_on.le(day)
                 & (panel.corp_code.isna() | panel.corp_code.eq(alternative.corp_code))
                 & (panel.scope.isna() | panel.scope.eq(alternative.scope))
                 & (~verified | same_filing(panel, alternative))).fillna(False)
    direct = direct.where(verified, axis=0)
    secondary = secondary & direct.reported_debt_ratio.isna() & reported.reported_debt_ratio.notna()
    return (direct.combine_first(reported.where(secondary, axis=0)),
            panel[FILING].where(~secondary, alternative, axis=0), secondary)


def publish_year(panel, previous, candidate, balance_evidence=None):
    """Keep the previous valid observations and use verified inputs on their decision date."""
    panel = panel.set_index(KEY)
    if not panel.index.is_unique:
        raise ValueError("Duplicate decision keys in STEP 30")
    active = panel.observed_eligible.fillna(False)
    for frame in (previous, candidate):
        if not frame.index.is_unique or set(panel.index[active]) != set(frame.index):
            raise ValueError("The eligible STEP 30 and calculation samples do not match")
    previous = previous.reindex(panel.index)
    candidate = candidate.reindex(panel.index)
    exact = same_filing(panel, candidate)
    unresolved = ~(panel.issuer_timing_ok.eq(True) & panel.financial_timing_ok.eq(True))
    linked = (unresolved & candidate.filing_recovered.eq(True) & candidate.corp_code.notna()
              & (panel.corp_code.isna() | panel.corp_code.eq(candidate.corp_code)).fillna(False)
              & (panel.scope.isna() | panel.scope.eq(candidate.scope)).fillna(False))
    day = pd.Series(panel.index.get_level_values("dt"), index=panel.index)
    receipt_day = pd.to_datetime(candidate.receipt.str[:8], format="%Y%m%d", errors="coerce")
    safe = (active & (exact | linked) & candidate.pit_verified.eq(True)
            & candidate.scope.isin(["CFS", "OFS"]) & candidate.period_end.lt(candidate.receipt_date)
            & receipt_day.eq(candidate.receipt_date)
            & candidate.receipt_date.lt(candidate.financial_available_on) & candidate.financial_available_on.le(day))
    for name in LINEAGE:
        if name.endswith("_available_on"):
            safe &= candidate[name].isna() | candidate[name].le(day)
    safe = safe.fillna(False)
    older_exact = (same_filing(panel, previous) | (linked & same_filing(candidate, previous))) & active
    published = {}
    audit, conflicts = {}, []
    filled = pd.Series(False, index=panel.index)
    if balance_evidence is not None:
        extra_debt, debt_filing, debt_secondary = add_debt_evidence(panel, balance_evidence)
    for metric in TARGETS:
        column = BASELINE_COLUMNS.get(metric, metric)
        prior = finite(previous[metric]).where(older_exact)
        baseline = finite(panel[metric]) if metric in panel else pd.Series(np.nan, index=panel.index)
        baseline = baseline.combine_first(prior)
        proposal = finite(candidate[metric]).where(safe)
        market = finite(panel.market_cap_krw)
        if metric == "ocf_yield":
            proposal = (finite(candidate.operating_cash_flow_ttm) / market.where(market.gt(0))).where(safe)
            proposal = finite(proposal)
        value = baseline.combine_first(proposal)
        recovered = baseline.isna() & proposal.notna()
        reason = candidate[f"{metric}_missing_reason"].astype("string")
        if metric == "ocf_yield":
            reason = reason.mask(~market.gt(0), "missing_or_nonpositive_market_cap")
            reason = reason.mask(market.gt(0) & proposal.isna() & safe, "missing_ocf_ttm")
        reason = reason.mask(~safe & reason.ne("unverified_issuer_or_filing").fillna(True),
                             "unverified_or_unlinked_monthly_filing")
        reason = reason.fillna("missing_or_conflicting_verified_inputs")
        differs = baseline.notna() & proposal.notna() & ~np.isclose(baseline, proposal, rtol=RATIO_RTOL, atol=RATIO_ATOL)
        if differs.any():
            conflicts.append(conflict_details(metric, panel, baseline, proposal, candidate, differs))
        source = pd.Series(pd.NA, index=panel.index, dtype="string").mask(recovered, "dart_integrated_accounts")
        if "relinked_metrics" in candidate:
            relinked = ("|" + candidate.relinked_metrics.fillna("") + "|").str.contains(f"|{metric}|", regex=False)
            source = source.mask(recovered & relinked, "dart_relinked_actual_receipt")
        balance_recovered = pd.Series(False, index=panel.index)
        if metric == "debt_to_equity" and balance_evidence is not None:
            balance_recovered = value.isna() & active & extra_debt.reported_debt_ratio.notna()
            value = value.combine_first(extra_debt.reported_debt_ratio.where(balance_recovered))
            source = source.mask(balance_recovered, "same_statement_balance_totals")
            for field in FILING:
                published[f"debt_to_equity_evidence_{field}"] = debt_filing[field].where(balance_recovered)
            published["debt_to_equity_basis"] = extra_debt.debt_basis.where(balance_recovered)
            published["debt_to_equity_per_link_reused"] = balance_recovered & debt_secondary
        published[column] = value.where(active) if metric in REVIEW else value
        published[f"{column}_source"] = source.mask(baseline.notna() & active, "existing_verified_panel")
        audit[metric] = pd.DataFrame({"before": baseline.notna(), "after": value.notna(),
                                      "recovered": recovered | balance_recovered, "balance_recovered": balance_recovered,
                                      "lost": baseline.notna() & value.isna(), "changed": baseline.notna() & value.ne(baseline),
                                      "candidate_disagrees": differs, "reason": reason.where(value.isna()),
                                      "relinked_recovered": source.eq("dart_relinked_actual_receipt").fillna(False)})
        filled |= recovered
    for name in dict.fromkeys([*FILING, *LINEAGE]):
        published[f"financial_recovery_{name}"] = candidate[name].where(filled)
    latest = panel.assign(**published)
    if (filled & ~safe).any() or any(frame[["lost", "changed"]].any(axis=None) for frame in audit.values()):
        raise ValueError("Recovery changed a baseline value or admitted untimely evidence")
    stats = pd.concat(audit, names=["metric"]).reset_index().set_index(KEY)
    stats = stats.loc[stats.index.isin(panel.index[active])]
    industry = panel.industry_raw.where(panel.industry_timing_ok.eq(True)).fillna("unclassified")
    return latest.reset_index(), stats.assign(industry=industry.reindex(stats.index).array), conflicts


def summarize(stats, groups):
    table = stats.groupby(groups, dropna=False, sort=True).agg(
        sample=("before", "size"), available_before=("before", "sum"), available_after=("after", "sum"),
        recovered=("recovered", "sum"), lost=("lost", "sum"), changed=("changed", "sum"),
        candidate_disagrees=("candidate_disagrees", "sum"), relinked_recovered=("relinked_recovered", "sum"),
        balance_recovered=("balance_recovered", "sum")).reset_index()
    for stage in ("before", "after"):
        table[f"available_{stage}_pct"] = 100 * table[f"available_{stage}"] / table["sample"]
        table[f"missing_{stage}_pct"] = 100 - table[f"available_{stage}_pct"]
    return table


def common_sample(rows):
    """Report confirmed metrics and an explicit STEP 30 VQM input specification."""
    pbr = finite(rows.pbr_with_supplement).combine_first(finite(rows.pbr_verified))
    value_momentum = pbr.gt(0) & finite(rows.earnings_yield_ttm).notna() & finite(rows.momentum_252d_skip20).notna()
    core = rows[CORE].apply(finite).notna().all(axis=1)
    result = {}
    for name, base in (("confirmed_four", core), ("vqm_step30", core & value_momentum)):
        for suffix, extra in (("core", pd.Series(True, index=rows.index)),
                              ("with_roa", finite(rows[BASELINE_COLUMNS["roa"]]).notna()),
                              ("with_ocf_yield", finite(rows[BASELINE_COLUMNS["ocf_yield"]]).notna()),
                              ("with_both", rows[list(BASELINE_COLUMNS.values())].apply(finite).notna().all(axis=1))):
            result[f"{name}_{suffix}"] = int((base & extra).sum())
    return result


def collection_audit(collection):
    queue = pd.read_parquet(collection / "request_queue.parquet")
    request_ids = {request_key(row) for row in queue.itertuples(index=False)}
    if len(request_ids) != len(queue):
        raise ValueError("Duplicate collection requests")
    checkpoint = collection / "checkpoint.sqlite3"
    if not checkpoint.is_file():
        summary = json.loads((collection / "collection_summary.json").read_text(encoding="utf8"))
        if (summary["requests"] != len(request_ids) or sum(summary["states"].values()) != len(request_ids)
                or set(summary["states"]) - TERMINAL):
            raise ValueError("Published collection summary does not match the saved request queue")
        return summary
    uri = checkpoint.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.execute("BEGIN")
        states = dict(db.execute("SELECT request_key, state FROM attempts WHERE id IN "
                                 "(SELECT max(id) FROM attempts GROUP BY request_key)"))
        calls, last = db.execute("SELECT sum(network_calls), max(attempted_at) FROM attempts").fetchone()
    counts = pd.Series([states.get(key, "unprocessed") for key in request_ids]).value_counts().to_dict()
    pending = sum(value for key, value in counts.items() if key not in TERMINAL)
    return dict(requests=len(queue), network_calls=calls, last_attempt=last, states=counts, pending=pending)


def account_overlap(new, source_paths, step26_history=()):
    """Compare finite normalized cells at the same receipt, account, scope and duration."""
    context = ("corp_code,rcept_no,fs_div,period_end,receipt_date,available_on,currency,"
               "normalized_account,period_type,period_start")
    tracked = ("revenue", "operating_income", "consolidated_net_income", "parent_net_income", "separate_net_income",
               "total_assets", "total_liabilities", "consolidated_equity", "parent_equity", "separate_equity",
               "operating_cash_flow")
    with duckdb.connect(config={"threads": 4}) as db:
        def load(name, paths):
            db.read_parquet([str(path) for path in paths], union_by_name=True).create_view(name, replace=True)
            db.execute(f"""create or replace temp table {name}_cells as
                select distinct {context},try_cast(normalized_amount as decimal(38,6)) amount
                from {name} where validation_status='parsed' and value_role='current'
                and normalized_account in {tracked} and amount is not null""")

        load("api", new)
        labels = {**source_paths, "all_existing": list(dict.fromkeys(p for paths in source_paths.values() for p in paths))}
        if step26_history:
            labels["step26_verified_pit_history"] = []
            db.read_parquet([str(path) for path in step26_history], union_by_name=True).create_view("step26_history")
            db.execute("""create temp table history_cells as
                select distinct corp_code,rcept_no,scope as fs_div,period_end::date period_end,
                    receipt_date::date receipt_date,available_on::date available_on,currency,normalized_account,
                    case when balance then 'instant' else 'quarter' end as period_type,
                    case when not balance then (period_end+interval 1 day-interval 3 month)::date end as period_start,
                    try_cast(amount as decimal(38,6)) as amount
                from step26_history s,
                lateral (values ('revenue',revenue_q,false),('operating_income',operating_income_q,false),
                    ('total_assets',verified_assets,true),('total_liabilities',verified_liabilities,true),
                    (case when scope='CFS' then 'parent_net_income' else 'separate_net_income' end,
                     case when (scope='CFS' and net_income_definition='parent_attributable_net_income') or
                               (scope='OFS' and net_income_definition='separate_net_income') then net_income_q end,false),
                    (case when scope='CFS' then 'parent_equity' else 'separate_equity' end,
                     case when (scope='CFS' and equity_definition='parent_attributable_equity') or
                               (scope='OFS' and equity_definition='separate_total_equity') then equity end,true)
                ) x(normalized_account,amount,balance)
                where s.version_verified and currency='KRW' and scope in ('CFS','OFS') and isfinite(x.amount)""")
        equality = " and ".join(f"api.{col} is not distinct from old.{col}" for col in context.split(","))
        results = []
        for label, paths in labels.items():
            old_table = "history_cells"
            if paths:
                load("existing", paths)
                old_table = "existing_cells"
                if label == "all_existing" and step26_history:
                    db.execute("insert into existing_cells select * from history_cells")
            results.append(db.sql(f"""with compared as (
                select api.*, case when exists (select 1 from {old_table} old where {equality} and api.amount=old.amount)
                    then 'same_value' when exists (select 1 from {old_table} old where {equality})
                    then 'different_value_same_context' else 'new_context' end as overlap
                from api_cells api)
                select normalized_account, overlap,count(*) cells,
                       count(distinct (corp_code,rcept_no,fs_div)) statement_scopes
                from compared group by all order by normalized_account,overlap""").df().assign(existing_source=label))
    return pd.concat(results, ignore_index=True)


def combine_relinked_candidates(primary, relinked):
    """Accept extra candidates only on the same verified filing and fill primary gaps."""
    if not relinked.index.is_unique or not relinked.index.isin(primary.index).all():
        raise ValueError("Unexpected decision keys in relinked candidates")
    day = pd.Series(relinked.index.get_level_values("dt"), index=relinked.index)
    part = primary.reindex(relinked.index)
    safe = (same_filing(part, relinked) & relinked.pit_verified.eq(True)
            & relinked.financial_available_on.le(day))
    for field in LINEAGE:
        if field.endswith("_available_on"):
            safe &= relinked[field].isna() | relinked[field].le(day)
    fields = {metric: metric for metric in TARGETS} | {"ocf_yield": "operating_cash_flow_ttm"}
    used = pd.Series(False, index=relinked.index)
    tag = pd.Series("", dtype="string", index=relinked.index)
    for metric, field in fields.items():
        apply = safe & part[field].isna() & relinked[field].notna()
        primary.loc[apply.index[apply], field] = relinked.loc[apply, field]
        tag = tag.mask(apply, tag + metric + "|")
        used |= apply
    for field in LINEAGE:
        received = relinked.loc[used, field].dropna()
        primary.loc[received.index, field] = received
    primary["relinked_metrics"] = tag.str.rstrip("|").reindex(primary.index)
    return primary


def write_report(path, comparison, residual, common, collection, overlap):
    top = residual.groupby(["metric", "reason"], as_index=False)["count"].sum().sort_values("count", ascending=False)
    top = top.drop_duplicates("metric").set_index("metric")
    all_overlap = overlap.loc[overlap.existing_source.eq("all_existing")].groupby("overlap").cells.sum()
    lines = ["# OpenDART 재무지표 최종 보완", "",
             "STEP 30의 분석 적격 기업·월을 동일 분모로 비교했다. 공시 접수번호·회계기간·재무제표 범위와 "
             "사용 가능한 날짜가 맞는 계정에서 값을 계산했고 기존 유효값을 보존했다.", "",
             "| 지표 | 전체 표본 | 복구 전 결측률 | 복구 후 결측률 | 추가 확보 건수 | 가장 빈번한 잔여 결측 사유 |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for metric in TARGETS:
        row = comparison.loc[metric]
        reason = str(top.loc[metric, "reason"]) if metric in top.index else "없음"
        lines.append(f"| {LABELS[metric]} | {int(row['sample']):,} | {row.missing_before_pct:.2f}% | "
                     f"{row.missing_after_pct:.2f}% | {int(row.recovered):,} | `{reason}` |")
    lines.extend(["", "## 정합성 확인", "",
                  f"- 수집 요청 {collection['requests']:,}건, 접수번호 일치 {collection['states'].get('listed_receipt_match',0):,}건, "
                  f"불일치 {collection['states'].get('receipt_mismatch',0):,}건, 자료 없음 {collection['states'].get('no_data',0):,}건, "
                  f"미처리 {collection['pending']:,}건",
                  f"- 반환된 실제 접수번호로 재검증한 불일치 응답 {collection.get('verified_relinked_receipt_scopes', 0):,}건. "
                  f"해당 공시가 공개된 이후 {int(comparison.relinked_recovered.sum()):,}개 지표 결측을 추가 확보함",
                  f"- STEP 30의 검증 공시 연결과 같은 재무상태표 내 합계를 재사용해 부채비율 "
                  f"{int(comparison.balance_recovered.sum()):,}건을 추가 확보함",
                  f"- 기존 계정과 금액까지 같은 정규화 셀 {int(all_overlap.get('same_value',0)):,}개, "
                  f"같은 계정 키에 금액 차이 {int(all_overlap.get('different_value_same_context',0)):,}개, "
                  f"새 계정 키 {int(all_overlap.get('new_context',0)):,}개",
                  f"- 기존 유효값 변경 {int(comparison.changed.sum()):,}건, 신규 결측 {int(comparison.lost.sum()):,}건. "
                  f"허용 오차를 넘는 후보가 나온 기존 값 {int(comparison.candidate_disagrees.sum()):,}건은 보존함. "
                  "비율 비교에는 상대 0.1%와 절대 0.000001의 허용 오차를 적용함",
                  "- 통합 전후 기업·월 키 일치, 신규 값의 시점·회계 범위, 잔여 결측 사유 합계를 확인함", "",
                  "## 모델 후보 공통 표본", "",
                  "확정 네 지표에 양수 PBR·이익수익률 TTM·12개월에서 최근 20거래일을 뺀 모멘텀을 요구하는 "
                  "STEP 30 VQM 비교 사양이다. ROA와 OCF Yield는 검토용 열로 저장했다.", "",
                  "| 구간 | 기본 VQM | + ROA | + OCF Yield | + 두 지표 |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in common.loc[common.year.isna()].itertuples():
        lines.append(f"| {row.phase} | {row.vqm_step30_core:,} | {row.vqm_step30_with_roa:,} | "
                     f"{row.vqm_step30_with_ocf_yield:,} | {row.vqm_step30_with_both:,} |")
    (path / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run(args):
    collection = collection_audit(args.collection)
    if collection["pending"]:
        raise ValueError(f"Collection has {collection['pending']:,} pending requests")
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Select new output and report folders to preserve existing results")
    candidate_file = args.candidates / "financial_metrics.parquet"
    previous_file = args.previous / "financial_metrics.parquet"
    previous = pd.read_parquet(previous_file, columns=[*KEY, *FILING, *TARGETS]).set_index(KEY)
    candidate_columns = list(dict.fromkeys([
        *KEY, *FILING, *TARGETS, *LINEAGE, "pit_verified", "filing_recovered", "operating_cash_flow_ttm",
        *(f"{name}_missing_reason" for name in TARGETS)]))
    candidates = pd.read_parquet(candidate_file, columns=candidate_columns).set_index(KEY)
    if not previous.index.is_unique or not candidates.index.is_unique:
        raise ValueError("Duplicate decision keys in financial metrics")
    panels = sorted(args.step30.glob("*/*/valuation_pit_panel.parquet"))
    expected = set(pd.DatetimeIndex(previous.index.get_level_values("dt")).year)
    if not panels or {int(path.parent.name.split("=")[-1]) for path in panels} != expected:
        raise ValueError("The STEP 30 annual panels do not cover the comparison months")
    inputs = [candidate_file, previous_file, *panels]
    normalized = [args.collection / "pit_api_accounts.parquet"]
    if args.relinked_candidates is not None:
        alternate_file = args.relinked_candidates / "financial_metrics.parquet"
        alternate = pd.read_parquet(alternate_file, columns=candidate_columns).set_index(KEY)
        candidates = combine_relinked_candidates(candidates, alternate)
        targets = args.relinked_accounts / "relinked_receipt_targets.parquet"
        collection["verified_relinked_receipt_scopes"] = len(pd.read_parquet(targets, columns=["corp_code"]))
        normalized.append(args.relinked_accounts / "relinked_pit_api_accounts.parquet")
        inputs.extend([alternate_file, targets])
    existing = {"base_api_and_local_accounts": [args.base_pit or args.base_collection / "pit_api_accounts.parquet",
                                                args.base_collection / "exact_receipt_accounts.parquet",
                                                *sorted((args.base_collection / "local_recovered").glob("*.parquet"))],
                "pr103_bulk_zip": [args.bulk_input or args.previous / "bulk_receipt_accounts.parquet"],
                "step30_per_replayed": sorted(args.step30_accounts.glob("*.parquet"))}
    step26_history = sorted(args.step26.glob("*/*/financial_history_pit.parquet"))
    if not step26_history:
        raise FileNotFoundError(f"No verified financial history at {args.step26}")
    balance_evidence = debt_evidence(args.step26, step26_history, [*existing.values(), normalized])
    for directory in (args.output.parent, args.report.parent):
        directory.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=args.output.parent) as data_tmp,
          tempfile.TemporaryDirectory(dir=args.report.parent) as report_tmp):
        data = Path(data_tmp) / "data"
        tables = Path(report_tmp) / "report" / "tables"
        tables.mkdir(parents=True)
        parts, common, disagreements = [], [], []
        for path in panels:
            phase, year = path.parent.parent.name, int(path.parent.name.split("=")[-1])
            panel = pd.read_parquet(path)
            subsets = [frame.loc[frame.index.get_level_values("dt").year == year] for frame in (previous, candidates)]
            latest, stats, differences = publish_year(panel, *subsets, balance_evidence)
            active = latest.observed_eligible.eq(True)
            output = data / path.relative_to(args.step30)
            output.parent.mkdir(parents=True, exist_ok=True)
            latest.to_parquet(output, index=False, compression="zstd")
            parts.append(stats.assign(phase=phase, year=year).reset_index())
            disagreements.extend(differences)
            common.append(dict(phase=phase, year=year, sample=int(active.sum()),
                               **common_sample(latest.loc[latest.observed_eligible.eq(True)])))
        stats = pd.concat(parts, ignore_index=True)
        comparison = pd.concat([summarize(stats, ["metric"]).assign(group="all", phase="all"),
                                summarize(stats, ["phase", "metric"]).assign(group="phase")], ignore_index=True)
        detail = pd.concat([summarize(stats, ["phase", "year", "metric"]).assign(group="year", industry="all"),
                            summarize(stats, ["phase", "year", "industry", "metric"]).assign(group="year_industry"),
                            summarize(stats, ["industry", "metric"]).assign(group="industry", phase="all")],
                           ignore_index=True)
        residual = stats.dropna(subset="reason").groupby(["phase", "year", "metric", "reason"]).size().rename("count").reset_index()
        after = comparison.loc[comparison.group.eq("all")].set_index("metric")
        if not residual.groupby("metric")["count"].sum().reindex(after.index, fill_value=0).eq(
                after["sample"] - after.available_after).all():
            raise ValueError("Residual counts do not match the missing cells")
        common = pd.DataFrame(common)
        fields = list(common.columns[2:])
        common = pd.concat([common, common.groupby("phase", as_index=False)[fields].sum(),
                            pd.DataFrame([dict(phase="all", **common[fields].sum().to_dict())])], ignore_index=True)
        overlap = account_overlap(normalized, existing, step26_history)
        results = {"comparison": comparison, "coverage_by_year_industry": detail, "remaining_missing": residual,
                   "common_sample": common, "account_overlap": overlap,
                   "conflicting_observations": (pd.concat(disagreements, ignore_index=True) if disagreements else
                   pd.DataFrame(columns=[*KEY, "metric", "existing_value", "candidate_value", "selected_value", "evidence"]))}
        for file, frame in results.items():
            frame.to_csv(tables / f"{file}.csv", index=False, encoding="utf-8-sig")
        definitions = pd.DataFrame([dict(metric=name, output=BASELINE_COLUMNS.get(name, name),
                                         formula=METRICS[name][1], gate=METRICS[name][2],
                                         unit="decimal_ratio", status="review" if name in REVIEW else "confirmed")
                                    for name in TARGETS])
        definitions.to_csv(tables / "metric_definitions.csv", index=False, encoding="utf-8-sig")
        manifest = dict(collection=collection, candidates=args.candidates.name, previous=args.previous.name,
                        sample=int(after["sample"].iloc[0]), primary_panel=str(args.step30),
                        inputs={str(path): digest(path) for path in [*inputs, *normalized, *step26_history,
                                *(p for paths in existing.values() for p in paths)]},
                        code_sha256=digest(Path(__file__)),
                        validation=dict(unique_decision_keys=True, recovery_pit_and_scope=True,
                                        no_existing_values_changed=True, residual_reconciled=True))
        for destination in (data, tables.parent):
            (destination / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        write_report(tables.parent, after, residual, common, collection, overlap)
        data.replace(args.output)
        tables.parent.replace(args.report)
    print(after[["sample", "missing_before_pct", "missing_after_pct", "recovered"]].to_string())
    print(common.tail(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("step30", "previous", "candidates", "collection", "base-collection", "step30-accounts", "output", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--base-pit", type=Path)
    parser.add_argument("--bulk-input", type=Path)
    parser.add_argument("--relinked-candidates", type=Path)
    parser.add_argument("--relinked-accounts", type=Path)
    parser.add_argument("--step26", type=Path, default=Path("data/processed/26_valuation_research_preprocessing"))
    args = parser.parse_args()
    if (args.relinked_candidates is None) != (args.relinked_accounts is None):
        parser.error("Provide both relinked input paths")
    run(args)


if __name__ == "__main__":
    main()
