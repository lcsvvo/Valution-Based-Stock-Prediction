"""Compare fixed valuation signals on the published STEP 43 and 45 S9 samples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import final_oos_backtest_data as oos
from . import vqcm_ablation_training as training
from . import vqcm_feature_selection as features
from .relative_rim_validation.report import _nw_t
from .vqcm_feature_selection_figures import korean_font, plt, save


ROOT = Path(__file__).resolve().parents[2]
STAGE = "46_valuation_incremental_rank_ic"
STEP43 = ROOT / "outputs/43_vqcm_ablation"
STEP45 = ROOT / "outputs/45_final_oos_backtest"
RECOVERY = ROOT / "outputs/vqm_recovery_validation/tables/h60.csv"
INTERNAL = "internal_validation"
OOS = "independent_evaluation"
BASE_MODELS = ("V", "M", "VM", "QM", "VQM")
PBR = "QM + low PBR"
M1 = "QM + M1"
MODELS = (*BASE_MODELS, PBR, M1)
CONTRASTS = (("QM", "M"), ("VM", "M"), ("VQM", "QM"), (PBR, "QM"), (M1, "QM"))
PERIODS = {INTERNAL: "내부 검증 (2022–2023)", OOS: "독립 평가 (2024–2026)"}
COLORS = {INTERNAL: "#286596", OOS: "#AD5227"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_months(path):
    return pd.read_csv(path, parse_dates=["month"], float_precision="round_trip")


def eligible_signals(settings, core, turnover, start, stop, *, oos_period=False):
    paths, specs = settings["inputs"], settings["features"]
    label = settings["label"]["column"]
    columns = [*oos.KEY, "corp_code", "signal_tradable", "is_spac"]
    columns += ["partial_month", "close"] if oos_period else [*features.LABEL_FIELDS, label]
    # ROA is required by the existing PIT helper and does not enter S9.
    selected = {name: specs[name] for name in [*core, "roa"]}
    for name in core:
        if name == "turnover":
            continue
        spec = specs[name]
        field = spec["column"]
        columns += [field, f"{field}_available_on"]
        if spec["group"] in features.PANEL_ACCOUNTING:
            columns.append(f"{field}_period_end")
        if spec["group"] == "C":
            columns.extend(f"{field}_{part}" for part in ("receipt", "scope", "corp_code"))
    dates = [("dt", ">=", start), ("dt", "<", stop)]
    raw = pd.read_parquet(ROOT / paths["panel"], columns=columns, filters=dates)
    raw = raw.loc[~raw.is_spac.eq(True)]
    if oos_period:
        raw = raw.loc[~raw.partial_month.eq(True)]
    return features.trading_features(raw, selected, ROOT / paths["roa"], turnover, dates)[0]


def monthly_scores(eligible, core, variants, directions):
    ranks = oos.baseline.market_percentiles(eligible, list(directions)).mul(directions)
    signals = eligible.loc[eligible[core].notna().all(axis=1)].sort_values(oos.KEY)
    ranks = ranks.loc[signals.index]
    scores = pd.DataFrame({model: ranks[members].mean(axis=1, skipna=False)
                           for model, members in variants.items()})
    if scores.isna().any(axis=None):
        raise ValueError("A complete S9 signal has no score")
    signals = signals.reset_index(drop=True)
    signals["month"] = signals.dt.dt.to_period("M").dt.to_timestamp()
    return signals, scores.reset_index(drop=True)


def evaluate_months(signals, actual, scores, minimum):
    meta = signals[["month"]].assign(actual_return=actual)
    return oos.weights.monthly_metrics(meta, scores, minimum)


def internal_months(step41, core, single, directions, minimum):
    start, stop = map(pd.Timestamp, step41["splits"][INTERNAL])
    turnover = [ROOT / step41["inputs"]["turnover"].format(year=year)
                for year in range(start.year, stop.year)]
    eligible = eligible_signals(step41, core, turnover, start, stop)
    signals, scores = monthly_scores(eligible, core, single, directions)
    actual = features.observed_returns(signals, step41)
    new = evaluate_months(signals, actual, scores, minimum)
    ids = {f"{training.GROUPS[name]}_VE": name for name in BASE_MODELS}
    old = read_months(STEP43 / "tables/group_combination_rank_ic_monthly.csv")
    old = old.query("prediction_kind == 'validation' and market == 'pooled' and "
                    "sample_id == 'S9' and evaluation_scope == 'all'")
    old = old.loc[old.model_id.isin(ids)].assign(model_id=lambda frame: frame.model_id.map(ids))
    return pd.concat([old.assign(monthly_source="STEP43"), new.assign(monthly_source="computed")],
                     ignore_index=True)


def independent_months(step41, core, variants, directions, minimum, settings):
    paths = oos.source_paths(ROOT)
    start = pd.Timestamp(settings["oos_start"])
    prices, index, sessions = oos.raw_close_inputs(paths, start)
    turnover = [paths[year, "turnover"] for year in sessions.year.unique()]
    eligible = eligible_signals(step41, core, turnover, start, sessions.max() + pd.Timedelta(days=1),
                                oos_period=True)
    share_classes = pd.concat([pd.read_parquet(p, columns=[*oos.KEY, "share_class"]) for p in turnover])
    vendor = prices.loc[prices.dt.isin(eligible.dt.unique()), [*oos.KEY, "share_class"]]
    eligible = eligible.merge(share_classes, on=oos.KEY, how="left", validate="one_to_one").merge(
        vendor.rename(columns={"share_class": "vendor_class"}), on=oos.KEY, how="left", validate="one_to_one"
    )
    common = eligible.share_class.astype("string").fillna(eligible.vendor_class.astype("string")).eq("보통주")
    signals, scores = monthly_scores(eligible.loc[common], core, variants, directions)
    inputs = SimpleNamespace(paths=paths, index=index, sessions=sessions, audit=[],
                             signals=signals.assign(eligible_key=True))
    with TemporaryDirectory(prefix="valuation-h60-") as temp:
        labels, cutoff = oos.build_labels(inputs, Path(temp))
    manifest = read_json(STEP45 / "run_manifest.json")
    if cutoff.date().isoformat() != manifest["last_verified_label_source_date"]:
        raise ValueError("OOS label cutoff differs from STEP 45")
    new = evaluate_months(signals, labels.market_adjusted_return, scores, minimum)
    old = read_months(STEP45 / "tables/oos_monthly_rank_ic.csv")
    old = old.query("market == 'pooled' and scope == 'all_S9' and model_id == 'C'")
    return pd.concat([new.assign(monthly_source="recovered_for_monthly_comparisons"),
                      old.assign(model_id="VQM", monthly_source="STEP45")], ignore_index=True)


def summarize(months, config):
    published = pd.read_csv(RECOVERY, float_precision="round_trip").set_index("model").rename(
        index={"C": "VQM", "C_no_m1": PBR, "C_no_low_pbr": M1}
    )
    old_pairs = pd.read_csv(STEP43 / "tables/paired_model_comparison.csv", float_precision="round_trip")
    old_pairs = old_pairs.query("comparison == 'group_addition' and market == 'pooled' and "
                                "evaluation_scope == 'all' and method == 'VE'").set_index(["after", "before"])
    metrics = ["delta", "bootstrap_ci_low", "bootstrap_ci_high", "t_nw2", "nw_p_exploratory"]
    models, contrasts, monthly = [], [], []
    for period, frame in months.items():
        by = {name: part.sort_values("month") for name, part in frame.groupby("model_id", sort=False)}
        baseline = by["QM"].set_index("month")
        for name in MODELS:
            part = by[name].set_index("month")
            counts = ["formed_rows", "labeled_rows"]
            if not part[counts].equals(baseline[counts]) or not part.rank_ic.notna().equals(baseline.rank_ic.notna()):
                raise ValueError(f"Published sample differs for {period} / {name}")
            mean = part.rank_ic.mean()
            source = part.monthly_source.iloc[0]
            n_labels, n_months = int(part.labeled_rows.sum()), int(part.rank_ic.count())
            if period == OOS:
                original = published.loc[name]
                if not np.isclose(mean, original.rank_ic, atol=1e-13, rtol=0):
                    raise ValueError(f"PR #143 Rank IC differs for {name}: {mean} vs {original.rank_ic}")
                mean, source = original.rank_ic, "PR143"
            models.append(dict(period=period, model=name, mean_rank_ic=mean, formed_rows=int(part.formed_rows.sum()),
                               label_rows=n_labels, valid_months=n_months, source=source))
        wide = frame.pivot(index="month", columns="model_id", values="rank_ic").reindex(columns=MODELS)
        for left, right in CONTRASTS:
            a, b = wide[left], wide[right]
            delta = a - b
            key = f"{left} - {right}"
            wide[key] = delta
            source = "computed"
            if period == INTERNAL and (left, right) in old_pairs.index:
                row = old_pairs.loc[(left, right), metrics].to_dict()
                source = "STEP43"
            elif period == OOS and (left, right) == ("VQM", "QM"):
                qm = published.loc["QM"]
                t_value = _nw_t(delta.dropna(), lags=config["evaluation"]["newey_west_lags"])
                row = dict(zip(metrics, [-qm.delta_vs_c, -qm.ci_high, -qm.ci_low, t_value, qm.p], strict=True))
                source = "PR143_reversed"
            else:
                stats = oos.ablation.pair_months(by[left], by[right], config)
                row = {metric: stats[metric] for metric in metrics}
            if not np.isclose(delta.mean(), row["delta"], atol=1e-13, rtol=0):
                raise ValueError(f"Monthly and aggregate changes differ for {period} / {key}")
            contrasts.append(dict(period=period, comparison=key, primary=(left, right) == ("VQM", "QM"),
                                  label_rows=int(baseline.loc[delta.notna(), "labeled_rows"].sum()),
                                  valid_months=int(delta.count()), source=source, **row))
        monthly.append(baseline[["formed_rows", "labeled_rows"]].join(wide).assign(period=period).reset_index())
    pairs = pd.DataFrame(contrasts)
    pairs["p_holm"] = pairs.groupby("period").nw_p_exploratory.transform(oos.ablation.holm)
    return pd.DataFrame(models), pairs, pd.concat(monthly, ignore_index=True)


def write_figures(models, pairs, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": korean_font(None), "font.size": 12, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(9, 5))
        for period, rows in models.groupby("period", sort=False):
            y = rows.set_index("model").loc[["M", "QM", "VQM"], "mean_rank_ic"]
            ax.plot(y.index, y, "o-", lw=2, color=COLORS[period], label=PERIODS[period])
            for model, value in y.items():
                ax.annotate(f"{value:.4f}", (model, value), xytext=(0, 10),
                            textcoords="offset points", ha="center", color=COLORS[period])
        ax.set(title="시장 반응에 기업의 질과 가치평가를 추가한 결과", ylabel="월평균 Rank IC", ylim=(0, 0.205))
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, loc="lower right")
        save(fig, destination, "01_group_rank_ic.png")

        keys = ["VQM - QM", f"{PBR} - QM", f"{M1} - QM"]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for (period, rows), offset in zip(pairs.groupby("period", sort=False), (-.14, .14), strict=True):
            rows = rows.set_index("comparison").loc[keys]
            positions = np.arange(len(keys)) + offset
            ax.hlines(positions, rows.bootstrap_ci_low, rows.bootstrap_ci_high, color=COLORS[period], lw=2)
            ax.scatter(rows.delta, positions, color=COLORS[period], label=PERIODS[period], zorder=3)
        ax.axvline(0, color="#646464", lw=1, ls="--")
        ax.set_yticks(range(len(keys)), ["가치평가 전체", "저PBR", "업종 상대가치 M1"])
        ax.set(title="QM에 가치평가를 더했을 때의 Rank IC 변화", xlabel="월평균 Rank IC 차이와 95% 블록 부트스트랩 구간")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.18)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.19), ncols=2)
        save(fig, destination, "02_valuation_incremental_effects.png")


def run(destination=ROOT / "outputs" / STAGE):
    settings = read_json(ROOT / "config/45_final_oos_backtest.json")
    _, step43, step42, step41, _ = oos.read_config(ROOT, settings)
    panel = settings["panel"]
    if features.sha256(ROOT / panel["path"]) != panel["sha256"]:
        raise ValueError("The input is not the published STEP 39 panel")
    core = step42["features_9"]
    minimum = step42["evaluation"]["min_securities"]
    directions = settings["signal_directions"]
    single = {PBR: ["low_pbr", *training.fields_for("QM", step43["groups"])],
              M1: ["m1", *training.fields_for("QM", step43["groups"])]}
    variants = {name: training.fields_for(name, step43["groups"]) for name in BASE_MODELS if name != "VQM"}
    months = {
        INTERNAL: internal_months(step41, core, single, directions, minimum),
        OOS: independent_months(step41, core, {**variants, **single}, directions, minimum, settings),
    }
    models, pairs, monthly = summarize(months, step42)
    tables = destination / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, frame in (("model_rank_ic", models), ("incremental_effects", pairs), ("monthly_rank_ic", monthly)):
        frame.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    write_figures(models, pairs, destination / "figures")


if __name__ == "__main__":
    run()
