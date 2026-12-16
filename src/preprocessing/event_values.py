"""Corporate action evidence and holding-value calculation, without portfolio simulation."""
from __future__ import annotations
import numpy as np
import pandas as pd


def resume_price_evidence(daily, events):
    """Find actual last volume-positive close inside the same price spell.

    A halted day's adjusted quote is not a traded pre-halt price. Keep both sensitivities.
    """
    p=events.copy(); p['dt']=pd.to_datetime(p['dt']).astype('datetime64[ns]')
    p['_row']=np.arange(len(p))
    traded=daily[daily.volume.gt(0)&daily.close.gt(0)].copy()
    traded['dt']=pd.to_datetime(traded['dt']).astype('datetime64[ns]')
    traded=traded.rename(columns={'dt':'last_positive_volume_date','close':'last_positive_volume_close'})
    out=pd.merge_asof(p.sort_values('dt'),traded[['code','spell_id','last_positive_volume_date','last_positive_volume_close']].sort_values('last_positive_volume_date'),
                      left_on='dt',right_on='last_positive_volume_date',by=['code','spell_id'],direction='backward',allow_exact_matches=False)
    out['unchanged_original_holding_return']=out.close/out.last_positive_volume_close-1
    known=out.last_positive_volume_close.notna()
    out['halted_quote_changed']=pd.Series(pd.NA,index=out.index,dtype='boolean')
    out.loc[known,'halted_quote_changed']=~np.isclose(out.loc[known,'prev_close'],out.loc[known,'last_positive_volume_close'])
    return out.sort_values('_row').drop(columns='_row').reset_index(drop=True)


_RESUME_REASONS = (
    ('spac_merger_review', r'SPAC.*합병'),
    ('listing_review_or_delist_risk', r'상장적격성|상장폐지'),
    ('disclosure_or_media_inquiry', r'풍문|보도|감사의견'),
    ('investor_protection', '투자자보호'),
    ('capital_action_notice', r'감자|주식의병합|분할'),
    ('statutory_rehabilitation', '회생절차'),
    ('backdoor_listing_review', '우회상장'),
    ('halt_period_unspecified', '기간미상'),
    ('resumption_only_notice', '해제공시'),
)


def _official_event_rows(evidence):
    """Keep traceable, verified components from live official documents."""
    rows = evidence[
        evidence.official.eq(True)
        & evidence.component_terms_verified.eq(True)
        & ~evidence['superseded'].eq(True)
        & evidence.source_url.fillna('').str.startswith('https://')
    ].copy()
    if rows.evidence_id.isna().any() or rows.evidence_id.duplicated().any():
        raise ValueError('Official event evidence requires unique evidence IDs')
    for col in ['event_date', 'resume_date', 'delist_date_actual']:
        rows[col] = pd.to_datetime(rows[col], errors='coerce').dt.normalize()
    return rows


def _resume_notice_links(resume, halt_history):
    """Independently bind recorded halt notices by episode and release by code/date."""
    history = halt_history[['stock_code', 'episode_id', 'start_rcept_no', 'end_rcept_no',
                            'resume_dt_est']].rename(columns={'stock_code': 'code'})
    history = history[history.code.notna()].copy()
    history['resume_dt_est'] = pd.to_datetime(history.resume_dt_est).dt.normalize()
    for col in ['start_rcept_no', 'end_rcept_no']:
        receipts = history[col].astype('string')
        history[col] = receipts.where(receipts.str.fullmatch(r'[0-9]{14}'))
    start = history[['code', 'episode_id', 'start_rcept_no', 'resume_dt_est']]
    start = start.rename(columns={'episode_id': 'halt_episode_id'})
    out = resume.merge(start, on=['code', 'halt_episode_id'], how='left', validate='many_to_one')
    stale = out.resume_dt_est.notna() & out.resume_dt_est.ne(out.event_date)
    out['halt_start_notice_receipt'] = out.start_rcept_no.mask(stale)
    out['stale_halt_episode_link'] = stale

    close = history.loc[history.end_rcept_no.notna() & history.resume_dt_est.notna(),
                        ['code', 'resume_dt_est', 'end_rcept_no']].drop_duplicates()
    close = close.rename(columns={'resume_dt_est': 'event_date', 'end_rcept_no': 'resume_notice_receipt'})
    close = close.loc[~close.duplicated(['code', 'event_date'], keep=False)]
    out = out.merge(close, on=['code', 'event_date'], how='left', validate='one_to_one')
    out['halt_notice_match_status'] = np.select(
        [out.resume_notice_receipt.notna(), out.halt_start_notice_receipt.notna()],
        ['same_day_end_notice', 'start_notice_only'],
        default='no_unique_notice_link')
    return out


def append_event_evidence_review(events, resumes, evidence, halt_history):
    """Layer factual evidence and eligibility over the preserved event audit table.

    A halt notice describes the halt. Holder terms require separate evidence.
    Official terms may be retrospective. Complete terms still require a matching
    holder and original quantity. This audit leaves actual cash and P&L untouched.
    """
    out = events.copy()
    resume = resumes[['code', 'dt', 'halt_episode_id', 'halt_reason', 'in_universe',
                      'last_positive_volume_date',
                      'last_positive_volume_close', 'halted_quote_changed']].copy()
    resume['event_date'] = pd.to_datetime(resume.pop('dt')).dt.normalize()
    resume['last_positive_volume_date'] = pd.to_datetime(resume.last_positive_volume_date)
    keys = ['code', 'event_date']
    if resume[keys].isna().any().any() or resume.duplicated(keys).any():
        raise ValueError('Resumption rows require unique code and date keys')
    resume = _resume_notice_links(resume, halt_history)
    official = _official_event_rows(evidence)
    eligible = official[official.resume_date.notna()].copy()
    candidates = eligible.rename(columns={'event_date': 'evidence_date', 'resume_date': 'event_date'})
    linked = resume.merge(candidates, on=keys, how='inner', validate='one_to_many')
    in_holding_window = (linked.evidence_date.gt(linked.last_positive_volume_date)
                         & linked.evidence_date.le(linked.event_date))
    partial = (linked[linked.scope.eq('holding_action') & in_holding_window]
               .groupby(keys).size().rename('partial_evidence_count'))
    complete_terms = linked[linked.scope.eq('holding_resolution') & linked.terms_complete.eq(True)
                            & linked.evidence_date.eq(linked.event_date)
                            & linked.holder_group.fillna('').str.strip().ne('')]
    complete = complete_terms.groupby(keys).size().rename('complete_evidence_count')
    ids = linked.groupby(keys).evidence_id.agg(lambda values: '|'.join(sorted(values)))
    resume = resume.join(ids.rename('official_resume_evidence_ids'), on=keys)
    resume = resume.join(partial, on=keys).join(complete, on=keys)
    reason = resume.halt_reason.mask(resume.stale_halt_episode_link).fillna('')
    release_only = reason.eq('') & resume.resume_notice_receipt.notna()
    reason = reason.mask(release_only, '해제공시').str.replace(r'\s+', '', regex=True)
    resume['halt_reason_group'] = np.select(
        [reason.str.contains(pattern) for _, pattern in _RESUME_REASONS] + [reason.eq('')],
        [label for label, _ in _RESUME_REASONS] + ['missing_notice_link'],
        default='other_halt_reason')
    last_close = pd.to_numeric(resume.last_positive_volume_close, errors='coerce')
    known_last = (np.isfinite(last_close) & last_close.gt(0)
                  & resume.last_positive_volume_date.lt(resume.event_date))
    resume['pre_halt_price_status'] = np.select(
        [~known_last, resume.halted_quote_changed.eq(True).fillna(False).to_numpy(dtype=bool),
         resume.halted_quote_changed.eq(False).fillna(False).to_numpy(dtype=bool)],
        ['last_trade_unavailable', 'halt_quote_changed', 'halt_quote_unchanged'],
        default='halt_quote_comparison_unavailable')
    resume['holder_evidence_status'] = np.select(
        [resume.complete_evidence_count.gt(1), resume.complete_evidence_count.eq(1),
         resume.partial_evidence_count.gt(0), resume.official_resume_evidence_ids.notna()],
        ['multiple_complete_rows_require_review', 'complete_terms_for_named_holder_group',
         'partial_in_window_holder_terms', 'official_context_only'],
        default='no_reviewed_official_evidence')
    resume['holder_return_use'] = np.select(
        [~resume.in_universe.eq(True), ~known_last,
         resume.holder_evidence_status.eq('complete_terms_for_named_holder_group')],
        ['outside_research_universe', 'pre_halt_comparison_unavailable',
         'conditional_holder_group_and_quantity_required'],
        default='sensitivity_only')
    audit_cols = ['halt_reason_group', 'pre_halt_price_status', 'holder_evidence_status',
                  'holder_return_use', 'official_resume_evidence_ids', 'halt_start_notice_receipt',
                  'resume_notice_receipt', 'halt_notice_match_status', 'stale_halt_episode_link']
    lookup = resume.set_index(keys)[audit_cols]
    is_resume = out.scope.eq('resume')
    event_keys = pd.MultiIndex.from_arrays([
        out.loc[is_resume, 'code'], pd.to_datetime(out.loc[is_resume, 'event_date']).dt.normalize()])
    if event_keys.has_duplicates or not event_keys.isin(lookup.index).all() or len(event_keys) != len(lookup):
        raise ValueError('Saved and calculated resumption event keys differ')
    out[audit_cols] = pd.NA
    out.loc[is_resume, audit_cols] = lookup.reindex(event_keys).to_numpy()
    term_cols = ['holder_share_ratio', 'cash_per_original', 'cost_per_original',
                 'rounding_rule', 'holder_group', 'source_url']
    unique_terms = complete_terms.set_index(keys)
    unique_terms = unique_terms[~unique_terms.index.duplicated(keep=False)]
    matched = event_keys.isin(unique_terms.index)
    matched_rows = out.index[is_resume][matched]
    if len(matched_rows):
        out.loc[matched_rows, 'actual_status'] = 'official_ordinary_holder_terms_quantity_required'
        out.loc[matched_rows, term_cols] = unique_terms.reindex(index=event_keys[matched], columns=term_cols).to_numpy()
    is_gap = out.scope.eq('historical_gap_review')
    delist = official[official.scope.eq('delisting') & official.delist_date_actual.notna()]
    if delist.code.duplicated().any():
        raise ValueError('Official delisting date is ambiguous for a reviewed historical gap')
    out['official_gap_delist_date'] = pd.NaT
    out.loc[is_gap, 'official_gap_delist_date'] = out.loc[is_gap, 'code'].map(
        delist.set_index('code').delist_date_actual)
    out['delisting_value_use'] = pd.NA
    actual = out.scope.eq('delisting')
    out.loc[actual, 'delisting_value_use'] = np.select(
        [out.loc[actual, 'actual_cash'].notna(),
         out.loc[actual, 'legacy_status'].eq('LINKED_TRANSFER'),
         out.loc[actual, 'observed_trade_price'].notna()],
        ['verified_cash', 'transfer_requires_verified_successor', 'observed_sale_price_sensitivity'],
        default='cash_and_sale_price_unavailable')
    out.loc[is_gap, 'delisting_value_use'] = 'unresolved_holder_claims'
    return out


def holding_scenarios(pre_close, close, base, actions: pd.DataFrame | None = None, *, initial_shares: float | None = None):
    """Action cash/cost expressed PER ORIGINAL SHARE. Ratios multiply; cash does not.

    Aggregate listed shares (incl. newly issued third-party shares) are never a holder's ratio.
    The caller supplies complete, officially checked terms for this holding interval.
    Ordinary dividends are excluded: confirmed_action_return is not a total return.
    """
    if not all(np.isfinite(x) and x > 0 for x in [pre_close, close, base]):
        raise ValueError("positive finite prices required")
    result = dict(reference_price_return=close / base - 1, unchanged_shares_return=close / pre_close - 1,
                  confirmed_action_return=np.nan, is_total_return=False, status="unresolved")
    if actions is None or actions.empty:
        return result
    cols = {"event_id", "effective_date", "holder_share_ratio", "cash_per_original", "cost_per_original", "source_url", "terms_verified"}
    if not cols.issubset(actions):
        raise ValueError("complete official action terms required")
    if actions.event_id.duplicated().any():
        raise ValueError("duplicate corporate action: share/cash would be counted twice")
    a = actions.sort_values("effective_date")
    numeric = a[["holder_share_ratio", "cash_per_original", "cost_per_original"]].to_numpy(float)
    if (not a.terms_verified.eq(True).all() or a.source_url.fillna("").eq("").any()
            or pd.to_datetime(a.effective_date, errors="coerce").isna().any()
            or not np.isfinite(numeric).all() or (numeric < 0).any()):
        return result
    ratio = a.holder_share_ratio.prod()
    rounding = a.get('rounding_rule', pd.Series('fractional', index=a.index))
    if not rounding.isin(['fractional','floor']).all():
        raise ValueError('unsupported fractional-share settlement rule')
    if rounding.eq('floor').any():
        if initial_shares is None:
            return {**result, 'status':'initial_quantity_required_for_fractional_share_rule'}
        if not np.isfinite(initial_shares) or initial_shares <= 0 or initial_shares != int(initial_shares):
            raise ValueError('positive integer original share quantity required')
        qty = initial_shares
        for (_, row), rule in zip(a.iterrows(), rounding):
            qty *= row.holder_share_ratio
            if rule == 'floor': qty = np.floor(qty + 1e-12)
        ratio = qty / initial_shares
    result.update(confirmed_action_return=(close * ratio + a.cash_per_original.sum() - a.cost_per_original.sum()) / pre_close - 1,
                  status="official_terms", holder_share_ratio=ratio)
    return result


def join_classification_asof(panel, snapshots, value_cols, *, available_col="available_date", identity_col="corp_code"):
    """Snapshot/KRICS join keyed by entity; never fills backwards before actual availability."""
    keys = ["code", identity_col]
    p, f = panel.copy(), snapshots.copy()
    if p[keys + ["dt"]].isna().any().any() or f[keys + [available_col]].isna().any().any():
        raise ValueError("identity and availability required")
    if f.duplicated(keys + [available_col]).any():
        raise ValueError("ambiguous classification at one availability date")
    p["_row"] = np.arange(len(p)); p["dt"] = pd.to_datetime(p.dt).astype("datetime64[ns]")
    f[available_col] = pd.to_datetime(f[available_col]).astype("datetime64[ns]")
    return (pd.merge_asof(p.sort_values("dt"), f[keys + [available_col] + value_cols].sort_values(available_col),
                         left_on="dt", right_on=available_col, by=keys, direction="backward")
            .sort_values("_row").drop(columns="_row").reset_index(drop=True))
