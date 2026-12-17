"""STEP 37 result tables (long format) and figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import peers, rim_check  # noqa: E402

KEYS = ["dt", "market", "code"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REL = {f"rel_{m}": f"relval_{m}_undervaluation" for m in peers.MODELS}
RIM = {"rim_nogrowth": "undervaluation_nogrowth", "rim_persist": "undervaluation_persist",
       "rim_growth": "undervaluation_growth"}
# STEP 37 RIM supplements, evaluated next to the PR #111 signals (predictive table only).
RIM_EXTRA = {"rim_nogrowth_unfloored": "value_price_ratio_nogrowth", "rim_persist_unfloored": "value_price_ratio_persist",
             "rim_growth_stable": "rim_growth_stable", "rim_nogrowth_bps_fixed": "undervaluation_nogrowth_bps_fixed",
             "rim_persist_bps_fixed": "undervaluation_persist_bps_fixed",
             "rim_growth_bps_fixed": "undervaluation_growth_bps_fixed"}
LABEL = dict(rel_industry="상대-업종", rel_financial="상대-재무유사", rel_synchrony="상대-실적동조",
             rel_combined="상대-결합", rim_nogrowth="RIM-무성장", rim_persist="RIM-지속성",
             rim_growth="RIM-일정성장", low_pbr="저PBR(-log PBR)", rim_nogrowth_unfloored="RIM-무성장(하한 전 V/P)",
             rim_persist_unfloored="RIM-지속성(하한 전 V/P)", rim_growth_stable="RIM-일정성장(Ke-g>0.1%p)", rim_nogrowth_bps_fixed="RIM-무성장(BPS 보정)",
             rim_persist_bps_fixed="RIM-지속성(BPS 보정)", rim_growth_bps_fixed="RIM-일정성장(BPS 보정)")
MIN_FIRMS = 20  # STEP 28: a month enters the rank tests with at least 20 firms


def _signals(rel):
    s = rel[KEYS + ["size_band"]].copy()
    for k, c in {**REL, **RIM}.items():
        s[k] = rel[c].astype(float)
    s["low_pbr"] = -np.log(rel.target_pbr.where(rel.target_pbr > 0))
    for k, c in RIM_EXTRA.items():
        if c in rel:
            s[k] = rel[c].astype(float)
    return s


def coverage(sig):
    rows = []
    scopes = [("all", pd.Series("all", index=sig.index)), ("year", sig.dt.dt.year.astype(str)),
              ("market", sig.market), ("size_band", sig.size_band.astype(str))]
    for name in [*REL, *RIM]:
        ok = sig[name].notna()
        for scope, key in scopes:
            g = pd.DataFrame({"key": key, "ok": ok}).groupby("key").ok
            n, c = g.size(), g.sum()
            for k in n.index:
                rows.append(dict(signal=name, scope=scope, key=k, rows=int(n[k]), computed=int(c[k]),
                                 missing_rate=1 - c[k] / n[k], share_of_rows=n[k] / len(sig),
                                 share_of_computed=c[k] / max(ok.sum(), 1)))
    return pd.DataFrame(rows)


def reasons(rel):
    rows = []
    for m in peers.MODELS:
        col = rel[f"relval_{m}_reason"].fillna("not_in_sample")
        for scope, key in (("all", pd.Series("all", index=rel.index)), ("year", rel.dt.dt.year.astype(str))):
            t = pd.crosstab(key, col)
            for k in t.index:
                for r in t.columns:
                    if t.loc[k, r]:
                        rows.append(dict(model=m, scope=scope, key=k, reason=r, rows=int(t.loc[k, r])))
    return pd.DataFrame(rows)


def distribution(sig, rel):
    rows = []
    q = [.01, .05, .25, .5, .75, .95, .99]
    sig = sig.copy()
    for m in peers.MODELS:
        if f"relval_{m}_log_value_price" in rel:
            sig[f"rel_{m}_vp"] = rel[f"relval_{m}_log_value_price"].astype(float)
    extra = [c for c in sig if c.endswith("_vp") or c in ("rim_nogrowth_unfloored", "rim_persist_unfloored")]
    for name in [*REL, *RIM, *extra]:
        for scope, key in (("all", pd.Series("all", index=sig.index)), ("year", sig.dt.dt.year.astype(str)),
                           ("market", sig.market)):
            for k, x in sig[name].groupby(key):
                x = x.dropna()
                if x.empty:
                    continue
                r = dict(signal=name, scope=scope, key=k, n=len(x), share_negative=float((x < 0).mean()),
                         min=x.min(), max=x.max(), **{f"p{int(p * 100):02d}": x.quantile(p) for p in q})
                if name.startswith("rel_"):
                    m = name[4:].removesuffix("_vp")
                    idx = x.index
                    r["peer_count_median"] = rel.loc[idx, f"relval_{m}_peer_count"].median()
                    r["peer_pbr_median_median"] = rel.loc[idx, f"relval_{m}_peer_pbr_median"].median()
                rows.append(r)
    return pd.DataFrame(rows)


def peer_summary(rel, plist):
    rows = []
    year = rel.dt.dt.year
    for m in peers.MODELS:
        ok = rel[f"relval_{m}_undervaluation"].notna()
        for y, g in rel.loc[ok].groupby(year[ok]):
            pc = g[f"relval_{m}_peer_count"]
            rows += [dict(model=m, year=y, metric="targets", value=len(g)),
                     dict(model=m, year=y, metric="peer_count_mean", value=pc.mean()),
                     dict(model=m, year=y, metric="peer_count_min", value=pc.min()),
                     dict(model=m, year=y, metric="share_top_peers_reached_10", value=(pc >= 10).mean()),
                     dict(model=m, year=y, metric="candidate_count_median",
                          value=g[f"relval_{m}_candidate_count"].median())]
    if not plist.empty:
        py = plist.dt.dt.year
        for (m, y), g in plist.groupby(["model", py]):
            rows += [dict(model=m, year=y, metric="financial_distance_median", value=g.financial_distance.median()),
                     dict(model=m, year=y, metric="operating_correlation_median",
                          value=g.operating_correlation.median())]
        sets = plist.groupby(["dt", "code", "model"]).peer_code.agg(frozenset).unstack("model")
        for a, b in (("financial", "synchrony"), ("financial", "combined"), ("synchrony", "combined")):
            both = sets[[a, b]].dropna()
            jac = [len(x & y) / len(x | y) for x, y in zip(both[a], both[b])]
            rows.append(dict(model=f"{a}|{b}", year="all", metric="peer_set_jaccard_mean",
                             value=float(np.mean(jac)) if jac else np.nan))
            rows.append(dict(model=f"{a}|{b}", year="all", metric="paired_targets", value=len(jac)))
    return pd.DataFrame(rows)


def _monthly_spearman(frame, a, b):
    out = []
    for _, g in frame.groupby("dt"):
        g = g[[a, b]].dropna()
        if len(g) >= MIN_FIRMS:
            out.append(g[a].rank().corr(g[b].rank()))
    return np.array(out, float)


def _top_jaccard(frame, a, b):
    out = []
    for _, g in frame.groupby("dt"):
        g = g[["code", a, b]].dropna()
        if len(g) < MIN_FIRMS:
            continue
        k = int(np.floor(.2 * len(g)))
        x, y = set(g.nlargest(k, a).code), set(g.nlargest(k, b).code)
        out.append(len(x & y) / len(x | y))
    return float(np.mean(out)) if out else np.nan


def sensitivity(rel, sens):
    f = rel[KEYS + ["relval_financial_undervaluation", "relval_industry_undervaluation"]].merge(sens, on=KEYS)
    rows = []
    for variant, base, note in (
            ("financial_step26_zscore", "relval_financial_undervaluation", "STEP 26 평균·표준편차 표준화"),
            ("financial_roe_growth_only", "relval_financial_undervaluation", "ROE·매출 증가율 2개 변수"),
            ("industry_market_wide", "relval_industry_undervaluation", "업종 대신 시장 전체를 비교집단으로 사용")):
        both = f[[variant, base]].notna().all(axis=1)
        diff = (f.loc[both, variant] - f.loc[both, base]).abs()
        rs = _monthly_spearman(f, variant, base)
        rows.append(dict(variant=variant, primary=base, note=note, rows_variant=int(f[variant].notna().sum()),
                         rows_primary=int(f[base].notna().sum()), paired=int(both.sum()),
                         monthly_spearman_mean=float(np.nanmean(rs)), monthly_spearman_min=float(np.nanmin(rs)),
                         top20_jaccard_mean=_top_jaccard(f, variant, base), abs_diff_median=float(diff.median())))
    return pd.DataFrame(rows)


def _nw_t(x, lags=2):
    """Newey-West t of the mean; 60-session labels overlap about two following month-ends."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def predictive(sig, labels):
    lab = labels.loc[labels.horizon.eq(60) & labels.label_status.eq("observed"),
                     ["dt", "market", "code", "split", "market_adjusted_return"]]
    f = sig.merge(lab, on=KEYS, how="inner", validate="one_to_one")
    names = [*REL, *RIM, "low_pbr"]
    extra = [k for k in RIM_EXTRA if k in f]
    f["common"] = f[names].notna().all(axis=1)
    rows = []
    for split, s in f.groupby("split"):
        for sample in ("native", "common"):
            base = s.loc[s.common] if sample == "common" else s
            for name in names + extra:
                ic, spread, firms = [], [], []
                for _, g in base.groupby("dt"):
                    g = g[[name, "market_adjusted_return"]].dropna()
                    if len(g) < MIN_FIRMS:
                        continue
                    ic.append(g[name].rank().corr(g.market_adjusted_return.rank()))
                    k = int(np.floor(.2 * len(g)))
                    o = g.sort_values(name, kind="mergesort")
                    spread.append(o.market_adjusted_return.iloc[-k:].mean() - o.market_adjusted_return.iloc[:k].mean())
                    firms.append(len(g))
                ic = np.array(ic)
                rows.append(dict(split=split, sample=sample, signal=name, months=len(ic),
                                 firms_per_month_mean=float(np.mean(firms)) if firms else np.nan,
                                 mean_rank_ic=float(np.mean(ic)) if len(ic) else np.nan, nw_t=_nw_t(ic),
                                 share_positive_ic=float((ic > 0).mean()) if len(ic) else np.nan,
                                 top_minus_bottom_20=float(np.mean(spread)) if spread else np.nan))
    return pd.DataFrame(rows)


def signal_correlation(sig):
    names = [*REL, *RIM, "low_pbr"]
    common = sig.loc[sig[names].notna().all(axis=1)]
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rs = _monthly_spearman(common, a, b)
            rows.append(dict(signal_a=a, signal_b=b, months=len(rs), monthly_spearman_mean=float(np.nanmean(rs)),
                             top20_jaccard_mean=_top_jaccard(common, a, b), common_rows=len(common)))
    return pd.DataFrame(rows)


def integrity(rel, plist, orig, cur, sample):
    rows = []

    def add(scope, check, n, bad, note=""):
        rows.append(dict(scope=scope, check=check, rows=int(n), violations=int(bad), note=note))

    add("relative", "key_duplicates", len(rel), rel.duplicated(KEYS).sum())
    add("relative", "bps_corrected_to_krx_ge_10x", len(sample), sample.bps_corrected_to_krx.sum(),
        "STEP 31 공시 BPS가 같은 날 KRX 공표 BPS와 10배 이상 차이 → KRX BPS 사용(STEP 31 파일은 유지)")
    for col, flag in (("roe", "roe_pit_ok"), ("revenue_yoy", "revenue_pit_ok"), ("debt_to_equity", "debt_pit_ok"),
                      ("industry", "industry_pit_ok")):
        add("relative", f"pit_unproven_{col}_excluded", len(sample), (~sample[flag]).sum(),
            "가용일 근거가 없거나 관측일 이후인 값은 결측 처리하고 사용하지 않음")
    for m in peers.MODELS:
        u = rel[f"relval_{m}_undervaluation"]
        fair = rel[f"relval_{m}_fair_price"]
        add("relative", f"{m}_nonfinite_or_nonpositive_fair", fair.notna().sum(),
            (np.isinf(u) | fair.le(0)).sum())
        add("relative", f"{m}_formula_fair_equals_bps_x_median", fair.notna().sum(),
            (~np.isclose(fair, rel.bps_krw * rel[f"relval_{m}_peer_pbr_median"], rtol=1e-12, equal_nan=True)).sum())
        add("relative", f"{m}_peer_count_below_min", fair.notna().sum(), rel.loc[fair.notna(), f"relval_{m}_peer_count"].lt(5).sum())
    if not plist.empty:
        add("relative", "self_peer", len(plist), plist.code.eq(plist.peer_code).sum())
        add("relative", "duplicate_peer_in_list", len(plist), plist.duplicated(["dt", "code", "model", "peer_code"]).sum())
        pool = rel[["dt", "code", "market", "taxonomy_version", "industry_raw"]]
        j = plist.merge(pool, on=["dt", "market", "code"]).merge(
            pool.rename(columns={"code": "peer_code", "market": "peer_market", "taxonomy_version": "pt",
                                 "industry_raw": "pi"}), on=["dt", "peer_code"], how="left")
        add("relative", "peer_outside_industry_or_month", len(j),
            (j.pi.ne(j.industry_raw) | j.pt.ne(j.taxonomy_version) | j.peer_market.ne(j.market)).sum())
        med = plist.groupby(["dt", "market", "code", "model"]).peer_pbr.median().rename("med").reset_index()
        for m in ("financial", "synchrony", "combined"):
            x = med.loc[med.model.eq(m)].merge(rel[KEYS + [f"relval_{m}_peer_pbr_median"]], on=KEYS)
            add("relative", f"{m}_median_from_peer_list", len(x),
                (~np.isclose(x.med, x[f"relval_{m}_peer_pbr_median"], rtol=1e-12)).sum())
        syn = plist.loc[plist.model.isin(["synchrony", "combined"])]
        add("relative", "synchrony_peer_nonpositive_corr", len(syn), syn.operating_correlation.le(0).sum())
    # M1 independent check: median PBR of every other valid issuer in the same month and industry.
    v = rel.loc[rel.target_pbr.notna() & rel.industry_raw.notna() & rel.industry_timing_ok]
    bad = 0
    for _, g in v.groupby(["dt", "market", "taxonomy_version", "industry_raw"]):
        p = g.target_pbr.to_numpy()
        for i, (idx, have) in enumerate(zip(g.index, g.relval_industry_peer_pbr_median.to_numpy())):
            others = np.delete(p, i)
            want = np.median(others) if len(others) >= 5 else np.nan
            bad += not (np.isclose(want, have, rtol=1e-12) or (np.isnan(want) and np.isnan(have)))
    add("relative", "industry_median_brute_force", len(v), bad)
    for name, d in (("rim_pr111", orig), ("rim_current", cur)):
        fc = rim_check.formula_checks(d, name)
        for r in fc.itertuples():
            add(name, f"{r.check}:{r.model}", r.computed, r.mismatches)
        roe_rows = d.roe.notna()
        add(name, "roe_available_after_dt", roe_rows.sum(), (roe_rows & d.available_on.gt(d.dt)).sum())
        age = (d.dt.dt.year - d.period_end.dt.year) * 12 + d.dt.dt.month - d.period_end.dt.month
        rec = d.roe.notna() & d.roe_source.eq("step32_recovered")
        add(name, "recovered_roe_age_over_6m", rec.sum(), (rec & age.gt(6)).sum(),
            "복구 ROE의 결산월-관측월 차이 6개월 상한")
    no_date = sample.roe.isna() & cur.set_index(KEYS).loc[pd.MultiIndex.from_frame(sample[KEYS]), "roe"].notna().to_numpy()
    add("rim_current", "roe_without_any_availability_date", cur.roe.notna().sum(), no_date.sum(),
        "STEP 30 기준선 ROE 중 공시 가용일 열이 모두 비어 PIT를 입증할 수 없는 행")
    return pd.DataFrame(rows)


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def figures(cov, dist, pred, fig_dir):
    plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    paths = []
    # 1. coverage by year
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yr = cov.loc[cov.scope.eq("year")]
    for i, name in enumerate([*REL, *RIM]):
        x = yr.loc[yr.signal.eq(name)]
        ax.plot(x.key.astype(int), 1 - x.missing_rate, color=SERIES[i], lw=2, marker="o", ms=4, label=LABEL[name])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("연도별 산출률 (STEP 31 표본 대비)", color=INK, loc="left")
    _style(ax)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.32))
    fig.tight_layout()
    paths.append(fig_dir / "coverage_by_year.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    # 2. relative undervaluation median and IQR by year
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yr = dist.loc[dist.scope.eq("year") & dist.signal.isin(list(REL))]
    for i, name in enumerate(REL):
        x = yr.loc[yr.signal.eq(name)]
        y = x.key.astype(int) + (i - 1.5) * .12
        ax.vlines(y, x.p25, x.p75, color=SERIES[i], lw=2)
        ax.plot(y, x.p50, "o", color=SERIES[i], ms=6, label=LABEL[name], mec="white", mew=1)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_title("상대 저평가율 중앙값과 사분위 범위 (1 − 종가/적정주가)", color=INK, loc="left")
    _style(ax)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.28))
    fig.tight_layout()
    paths.append(fig_dir / "relative_undervaluation_by_year.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    # 3. mean rank IC, common sample
    fig, ax = plt.subplots(figsize=(9, 4.8))
    p = pred.loc[pred["sample"].eq("common")]
    names = [*REL, *RIM, "low_pbr"]
    for j, split in enumerate(("development", "internal_validation")):
        x = p.loc[p.split.eq(split)].set_index("signal").reindex(names)
        ax.bar(np.arange(len(names)) + (j - .5) * .38, x.mean_rank_ic, width=.36, color=SERIES[j],
               label={"development": "개발 2014–2021", "internal_validation": "내부 검증 2022–2023"}[split],
               edgecolor="white", lw=1)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_xticks(np.arange(len(names)), [LABEL[n] for n in names], rotation=30, ha="right", fontsize=8)
    ax.set_title("월평균 Rank IC, 60거래일 시장조정수익률 (공통 표본)", color=INK, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(fig_dir / "rank_ic_common_sample.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def write_all(rel, plist, sens, orig, cur, sample, labels, tables, fig_dir, rim_sup=None):
    if rim_sup is not None:
        cols = ["value_price_ratio_nogrowth", "value_price_ratio_persist"] + [
            c for c in rim_sup if c.startswith("undervaluation_") and c.endswith("_bps_fixed")]
        rel = rel.merge(rim_sup[KEYS + cols], on=KEYS,
                        how="left", validate="one_to_one")
        rel["rim_growth_stable"] = rel.undervaluation_growth.where(~rim_sup.set_index(KEYS).growth_unstable.reindex(
            pd.MultiIndex.from_frame(rel[KEYS])).fillna(False).to_numpy())
    sig = _signals(rel)
    out = {
        "coverage.csv": coverage(sig),
        "missing_reasons.csv": reasons(rel),
        "undervaluation_distribution.csv": distribution(sig, rel),
        "peer_selection_summary.csv": peer_summary(rel, plist),
        **({"sensitivity.csv": sensitivity(rel, sens)} if sens is not None else {}),
        "predictive_rank_ic.csv": predictive(sig, labels),
        "signal_correlation.csv": signal_correlation(sig),
        "integrity_checks.csv": integrity(rel, plist, orig, cur, sample),
        "rim_growth_difference_rows.csv": rim_check.growth_difference(orig, cur),
        "rim_growth_spread_sensitivity.csv": pd.concat(
            [rim_check.spread_sensitivity(orig).assign(version="rim_pr111"),
             rim_check.spread_sensitivity(cur).assign(version="rim_current")], ignore_index=True),
    }
    for name, t in out.items():
        t.to_csv(tables / name, index=False, encoding="utf-8-sig")
    figures(out["coverage.csv"], out["undervaluation_distribution.csv"], out["predictive_rank_ic.csv"], fig_dir)
    return {k: len(v) for k, v in out.items()}
