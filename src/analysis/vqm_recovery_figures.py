"""Draw the evidence missing from the original VQM follow-up figures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ["A", "M1", "V", "VQ", "VM", "QM", "C", "D", "B"]
FIELDS = ["low_pbr", "m1", "revenue_yoy", "operating_margin", "turnover", "momentum_60d", "volatility"]
LABELS = dict(zip(FIELDS, ["Low PBR", "Industry M1", "Sales YoY", "Operating margin",
                           "Turnover preference", "Momentum reversal", "Low volatility"], strict=True))
COLORS = {"C": "#147c72", "V": "#454d69", "VQ": "#935024", "VM": "#5f6096", "D": "#ab5541"}
OUT = Path("outputs/vqm_recovery_validation")


def render(stage):
    dest = stage / "figures"
    dest.mkdir(exist_ok=True)

    def read(name):
        return pd.read_csv(stage / "tables" / f"{name}.csv", dtype={"code": str})

    def save(fig, name):
        fig.savefig(dest / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    formation = read("formation").query("sample=='S9' and reference=='S9'").set_index("model")
    recovery = read("recovery").query("sample=='S9'")
    fig, (screen, depths) = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    screen.bar(MODELS, formation.loc[MODELS, "precision"]*100,
               color=[COLORS.get(model, "#8e98a5") for model in MODELS])
    screen.axhline(formation.loc["universe", "precision"]*100, color="#333333", linestyle="--", label="S9 eligible")
    screen.set(ylabel="Initial positive discount (%)", ylim=(0, 105), title="Formation · 1,590 picks per score")
    screen.legend(frameon=False, loc="lower left")
    labels = ["0–10%", "10–20%", "20–30%", "30–50%", "50%+"]
    for model, marker in zip(["V", "VQ", "VM", "C"], ["s", "^", "D", "o"], strict=True):
        rows = recovery.loc[recovery.model.eq(model)].set_index("scope").reindex(labels)
        # Use disjoint categories without implying a continuous interpolated effect.
        depths.scatter(labels, rows.level3_mean*100, label=model, marker=marker, color=COLORS[model], s=54)
    depths.set(xlabel="Initial industry discount", ylabel="Narrowing and positive excess return (%)",
               ylim=(0, 100), title="Joint recovery by initial discount")
    depths.legend(frameon=False, ncol=4)
    fig.suptitle("S9 · Jan 2024–Oct 2026 selection, three subsequent month-ends for outcomes")
    save(fig, "01_formation_and_recovery_depth")

    contrasts = read("recovery_contrasts")
    pairs = [("C", "V"), ("C", "A"), ("C", "M1"), ("VQ", "V"), ("VM", "V"), ("C", "VQ"), ("C", "VM")]
    filtered = contrasts.query("sample=='S9' and scope=='discounted' and excluded_top_c==0 and method=='nearest_2p5pp'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained", sharey=True)
    for endpoint, title, ax in zip(["level2", "level3"],
                                   ["Discount narrowing", "Narrowing and positive excess return"], axes, strict=True):
        rows = filtered.loc[filtered.metric.eq(endpoint)].set_index(["model", "reference"]).reindex(pairs)
        for i, ((left, right), row) in enumerate(rows.iterrows()):
            if pd.notna(row.ci_low):
                ax.hlines(i, row.ci_low*100, row.ci_high*100, color=COLORS.get(left, "#454d69"), linewidth=2)
                ax.scatter(row.delta*100, i, color=COLORS.get(left, "#454d69"), marker="o" if i else "D", zorder=3)
                ax.annotate(f"{int(row.months)}m", (row.ci_high*100, i), xytext=(4, 4),
                            textcoords="offset points", fontsize=8)
        ax.axvline(0, color="#333333", linewidth=.8)
        ax.set(xlabel="Difference in observed success (percentage points)", title=title)
        ax.margins(x=.22)
    axes[0].set_yticks(range(len(pairs)), [f"{a} − {b}" for a, b in pairs])
    axes[0].invert_yaxis()
    fig.suptitle("Matched market, industry and month · initial discount gap ≤ 2.5 pp · 95% block intervals")
    save(fig, "02_paired_recovery")

    decom = read("decomposition").query("pattern=='all'").set_index(["model", "estimand", "component"]).sort_index()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, estimand, fields, legend in [
        (left, "pbr_and_peer", ["firm_attribution", "peer_attribution", "discount_narrowing"],
         ["Firm PBR", "Peer PBR", "Narrowing"]),
        (right, "same_share_basis", ["price_attribution", "bps_attribution", "peer_attribution",
                                     "pbr_rounding_attribution", "discount_narrowing"],
         ["Firm price", "BPS", "Peer PBR", "Rounding/basis", "Narrowing"]),
    ]:
        parts = np.arange(len(fields))
        for i, model in enumerate(["V", "VQ", "VM", "C"]):
            rows = decom.loc[model, estimand].reindex(fields)
            ax.bar(parts+(i-1.5)*.18, rows["mean"]*100, width=.17, color=COLORS[model],
                   label=f"{model} · n={int(rows.n.iloc[0]):,}")
        ax.set_xticks(parts, legend, rotation=24, ha="right")
        ax.axhline(0, color="#333333", linewidth=.8)
        ax.set_ylabel("Mean contribution to narrowing (pp)")
        ax.legend(frameon=False, fontsize=8)
    left.set_title("Verified relative PBR")
    right.set_title("Verified fixed share basis")
    fig.suptitle("Three-month discount change among initially discounted S9 picks")
    save(fig, "03_discount_attribution")

    margin = read("margin")
    fig, (ax, effects) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    rows = margin.query("kind=='within_depth' and model=='V'")
    for group, color, marker in [("positive", "#147c72", "o"), ("nonpositive", "#8f4732", "s")]:
        levels = rows.loc[rows.group.eq(group)].set_index("depth").reindex(labels)
        ax.scatter(labels, levels.level3_mean*100, label=f"{group} margin", color=color, marker=marker)
    ax.set(xlabel="Initial discount", ylabel="Joint recovery (%)", title="V picks by operating margin sign", ylim=(0, 100))
    ax.legend(frameon=False)
    rows = margin.query("kind=='matched_positive_minus_nonpositive' and metric=='level3'").dropna(subset=["ci_low"])
    for i, row in enumerate(rows.itertuples(index=False)):
        effects.hlines(i, row.ci_low*100, row.ci_high*100, color="#335877")
        effects.scatter(row.delta*100, i, color="#335877")
    effects.set_yticks(range(len(rows)), rows.model)
    effects.axvline(0, color="#333333", linewidth=.8)
    effects.set(xlabel="Positive minus nonpositive margin (pp)", title="Matched difference · 95% interval")
    fig.suptitle("Operating margin and three-month recovery · point-in-time S9")
    save(fig, "04_operating_margin")

    pnl = read("concentration").query("model in ['V','B','C','D']")
    fig, (positive, signed) = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
    for model, rows in pnl.groupby("model"):
        rows = rows.sort_values("rank")
        color = COLORS.get(model, "#8c572a")
        positive.plot(rows["rank"], rows.gain_share.cumsum()*100, color=color, label=model)
        signed.plot(rows["rank"], rows.net_share.cumsum()*100, color=color, label=model)
    for ax, label in [(positive, "Share of positive P&L (%)"), (signed, "Share of full net P&L (%)")]:
        ax.set(xlabel="Security rank by net P&L", ylabel=label, xscale="log")
        ax.axhline(100, linewidth=.8, linestyle="--", color="#333333")
        ax.legend(frameon=False)
    fig.suptitle("Trading ledger · February 2024–November 2026")
    save(fig, "05_pnl_pareto")

    shap = read("shap_plot_inputs")
    overall = read("shap_summary").query("group=='all'").set_index("feature")
    order = overall.reindex(FIELDS).sort_values("mean_abs").index.to_list()
    points = shap.loc[shap["plot"].eq("distribution")]
    global_scale = plt.Normalize(0, 1)
    fig, (ax, importance) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for i, feature in enumerate(order):
        x = points[f"shap_{feature}"]
        rank = points[f"rank_{feature}"]
        bins = pd.cut(x, bins=44, labels=False, include_lowest=True)
        pos = x.groupby(bins).cumcount()
        sizes = x.groupby(bins).transform("size")
        offset = (pos-(sizes-1)/2)/max(sizes.max(), 1)*.72
        cloud = ax.scatter(x, i+offset, c=rank.abs(), norm=global_scale, cmap="viridis",
                           s=8, linewidth=0, alpha=.75, rasterized=True)
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.set_yticks(np.arange(len(order)), [LABELS[f] for f in order])
    ax.set(xlabel="Exact SHAP (score units)", title="Beeswarm · 4,000 S9 rows")
    fig.colorbar(cloud, ax=ax, label="Rank magnitude")
    summary = read("shap_summary").pivot(index="feature", columns="group", values="mean_abs")
    for group, off, color in [("all", -.16, "#56657b"), ("selected", .16, "#147c72")]:
        importance.barh(np.arange(len(order))+off, summary.loc[order, group], height=.31,
                        label=group, color=color)
    importance.set_yticks(np.arange(len(order)), [LABELS[f] for f in order])
    importance.set(xlabel="Mean absolute SHAP (score units)", title="Global score-formation importance")
    importance.legend(frameon=False)
    fig.suptitle("Equal-weight VQM score · interventional SHAP with 2014–2021 development background")
    save(fig, "06_shap_beeswarm")

    first = shap.loc[shap["plot"].eq("first_selections")].sort_values("code")
    base = overall.base_score.iloc[0]
    fig, axes = plt.subplots(1, len(first), figsize=(12, 4.6), layout="constrained", sharex=True, squeeze=False)
    for (_, row), ax in zip(first.iterrows(), axes.ravel(), strict=True):
        contributions = row[[f"shap_{f}" for f in order]].to_numpy(float)[::-1]
        steps = np.r_[base, base+contributions.cumsum()]
        positions = np.arange(len(order))
        widths = np.abs(contributions)
        ax.barh(positions, widths, left=np.minimum(steps[:-1], steps[1:]),
                color=np.where(contributions >= 0, "#147c72", "#a25237"), height=.65)
        for i, point in enumerate(steps[1:-1]):
            ax.plot([point, point], [i+.32, i+.68], color="#626b77", linewidth=.8)
        ax.axvline(base, color="#626b77", linestyle="--", linewidth=.9, label=f"Base {base:.3f}")
        ax.axvline(row.score, color="#1c1f27", linewidth=1, label=f"Score {row.score:.3f}")
        ax.set_yticks(positions, [LABELS[f] for f in order[::-1]])
        ax.invert_yaxis()
        ax.set(xlabel="VQM score", title=f"Security {row.code}")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Exact SHAP waterfall · actual first-period C selections")
    save(fig, "07_shap_waterfall")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    render(parser.parse_args().output)
