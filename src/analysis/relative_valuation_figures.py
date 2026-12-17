"""Plots for permitted input and model-coverage EDA."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .relative_valuation_peers import MODELS, window_growth

COLORS = dict(zip(MODELS, ["#356c9b","#788d45","#b2663a","#634f84"]))


def _save(fig, directory, filename):
    directory.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory/f"{filename}.png",dpi=135)
    plt.close(fig)


def _coverage(tables, directory):
    coverage = tables["input_coverage"]
    yearly = coverage.drop(columns="month").groupby("year").sum(numeric_only=True)
    modes = tables["model_coverage"].query("industry_evidence == 'dated_snapshot_only' and pool == 'native'")
    counts = modes.pivot(index="year",columns="model",values="priced")
    reasons = tables["missingness"].groupby("peer_eligibility_reason").rows.sum().sort_values()
    names = reasons.index.str.replace("_"," ",regex=False)
    fig, ax = plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.3,1]})
    for model in counts:
        ax[0].plot(counts.index,counts[model],marker="o",label=model,color=COLORS[model])
    ax[0].plot(yearly.index,yearly.verified_sector_valuation,"--",color="#444444",label="Official publication gate")
    ax[0].axvline(2021.5,ls=":",color="0.5")
    ax[0].set(title="Month-end valuations by model",ylabel="Firm-months",xlabel="Year")
    ax[0].legend(frameon=False)
    ax[1].barh(names,reasons.values,color="#496d88")
    ax[1].set(title="First input eligibility outcome",xlabel="Vendor security-months")
    _save(fig,directory,"01_readiness")


def _distributions(valuation,tables,directory):
    shown = valuation.loc[valuation.pool.eq("native") & valuation.industry_evidence.eq("dated_snapshot_only")
                          & valuation.discount.notna()].copy()
    fig, axes = plt.subplots(1,2,figsize=(10.4,4.3))
    datasets = [shown.loc[shown.model.eq(model),"discount"].to_numpy()*100 for model in MODELS]
    box = axes[0].boxplot(datasets, tick_labels=MODELS,showfliers=False,patch_artist=True)
    for box_patch,model in zip(box["boxes"],MODELS):
        box_patch.set_facecolor(COLORS[model])
    axes[0].axhline(0,color="0.5",lw=.7)
    axes[0].set(title="Discount distributions · native samples",ylabel="% of estimated fair price")
    risk = tables["value_risk"].query("pool == 'native' and industry_evidence == 'dated_snapshot_only'")
    risk = risk.groupby(["model","risk_class"],as_index=False).valuations.sum()
    risk = risk.pivot(index="model",columns="risk_class",values="valuations").fillna(0)
    risk = risk.div(risk.sum(axis=1),axis=0)*100
    risk.plot.bar(ax=axes[1],legend=True,rot=25,color=["#a8b9c6","#71936b","#b66b50"][:len(risk.columns)])
    axes[1].set(title="Observed risk evidence",ylabel="% of available firm-months")
    axes[1].legend([name.replace("_"," ") for name in risk.columns],frameon=False,fontsize=8)
    _save(fig,directory,"02_discounts_risk")


def _case(valuation,tables,history,destination,reports,config):
    candidates = valuation.loc[valuation.industry_evidence.eq("dated_snapshot_only")
                              & valuation.estimated_price.notna()].copy()
    baseline = candidates.loc[candidates.model.eq("M1")]
    common = pd.concat([baseline,candidates.loc[candidates.pool.eq("common_candidates")]])
    shared = common.groupby(["dt","corp_code"]).model.nunique()
    possible = shared.loc[shared.eq(len(MODELS))]
    if possible.empty:
        native = candidates.loc[candidates.pool.eq("native") & candidates.model.isin(["M1","M3"])]
        pair = native.groupby(["dt","corp_code"]).model.nunique()
        possible = pair.loc[pair.eq(2)]
        panel = candidates.loc[candidates.pool.eq("native")]
        rule = "first_month_then_corporate_identifier_with_M1_M3"
    else:
        panel = common
        rule = "most_joint_valuations_month_then_earliest_month_and_corporate_identifier"
    if possible.empty:
        return
    if rule.startswith("most"):
        totals = possible.groupby(level=0).size()
        reference_day = totals.loc[totals.eq(totals.max())].index.min()
        day, identifier = min(key for key in possible.index if key[0]==reference_day)
    else:
        day,identifier = min(possible.index)
    month = panel.loc[panel.dt.eq(day) & panel.corp_code.eq(identifier)].sort_values("model")
    year_file = destination/"peers"/f"{day.year}.parquet"
    peers = pd.read_parquet(year_file,filters=[("dt","==",day),("corp_code","==",identifier)])
    comparison = month[["model","pool"]]
    peers = peers.merge(comparison,on=["model","pool"],how="inner",validate="many_to_one")
    overlaps = tables.get("peer_overlap",pd.DataFrame())
    anonymized = pd.DataFrame(dict(sample_month=day,selection_rule=rule,model=month.model.values,
        peers=month.peer_count.values,price_index=month.estimated_price.values/month.close.values*100))
    anonymized.to_csv(reports/"tables"/"case_description.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(10.0,4.5))
    ax[0].bar(["Observed",*month.model],[100,*anonymized.price_index],color=["#66747b",*[COLORS[m] for m in month.model]])
    ax[0].set(title="Reference month-end pricing case",ylabel="Observed close = 100")
    if not overlaps.empty:
        ag = overlaps.loc[overlaps.pool.eq("native") & overlaps.industry_evidence.eq("dated_snapshot_only")].copy()
        ag["models"] = ag.model_a+" / "+ag.model_b
        pivot = ag.pivot(index="models",columns="split",values="median_jaccard")
        pivot.plot.barh(ax=ax[1],legend=True)
        ax[1].legend(frameon=False,fontsize=8)
    ax[1].set(title="Overlap of valid native peer lists",xlabel="Median Jaccard",xlim=(0,1))
    _save(fig,reports/"figures","03_case_prices_and_overlap")

    directed = peers.loc[peers.model.eq("M3")].sort_values("rank")
    if directed.empty:
        return
    codes = [identifier,*directed.issuer_peer]
    private_snapshot = pd.read_parquet(destination/"monthly_inputs"/f"{day.year}.parquet",
                                      filters=[("dt","==",day)])
    actors = private_snapshot.loc[private_snapshot.corp_code.isin(codes)
                                  & private_snapshot.valuation_dated_snapshot]
    local_growth, periods = window_growth(history,actors,day,config)
    scope = month.scope.iat[0]
    aliases = ["Target",*[f"Peer {n}" for n in range(1,len(codes))]]
    actor_roe = actors.set_index("corp_code").roe_verified_ratio
    fig,ax = plt.subplots(figsize=(8.0,6.4))
    angles = 2*np.pi*np.arange(len(directed))/len(directed)
    for k,(angle,row) in enumerate(zip(angles,directed.itertuples()),1):
        position = (np.cos(angle),np.sin(angle))
        ax.plot([0,position[0]],[0,position[1]],color="#557991",alpha=.55,lw=.8+2.7*row.synchrony)
        roe = actor_roe.get(row.issuer_peer,np.nan)
        detail = f" / ROE {roe:.1%}" if np.isfinite(roe) else ""
        ax.text(1.16*position[0],1.16*position[1],
                f"Peer {k}\nPBR {row.peer_pbr:.2f}{detail}\nr {row.synchrony:.2f}",
                ha="center",va="center",fontsize=8)
        ax.scatter(*position,s=65,c=COLORS["M3"],zorder=4)
    ax.scatter(0,0,s=140,c="#356c9b",zorder=5)
    ax.text(0,-.17,f"Target · PBR {month.pbr.iat[0]:.2f}",va="top",ha="center")
    ax.set(xlim=(-1.65,1.65),ylim=(-1.40,1.40),title=f"Positive earnings synchrony peers · {day:%Y-%m}")
    ax.axis("off")
    _save(fig,reports/"figures","04_synchrony_network")

    fig,axes = plt.subplots(2,1,figsize=(11.2,6.4),sharex=True)
    quarter_labels = periods[scope].astype(str).tolist()
    for ax,(metric,values) in zip(axes,local_growth["vectors"][scope].items()):
        for idx,key in enumerate(codes):
            series = values[local_growth["positions"][key]]*100
            ax.plot(quarter_labels,series,color="#264a66" if idx==0 else plt.cm.tab10((idx-1)%10),
                    lw=2 if idx==0 else 1,alpha=1 if idx==0 else .57,label=aliases[idx])
        ax.axhline(0,color="0.5",lw=.6)
        ax.set(title=metric.replace("_"," ").title(),ylabel="Symmetric YoY (%)")
    axes[-1].tick_params(axis="x",rotation=40)
    axes[0].legend(ncol=5,fontsize=8,frameon=False)
    _save(fig,reports/"figures","05_historical_earnings_patterns")


def build_figures(valuation,tables,history,destination,reports,config):
    if valuation.empty:
        return
    font = Path("C:/Windows/Fonts/malgun.ttf")
    if font.is_file():
        matplotlib.font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = matplotlib.font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
    directory = reports/"figures"
    _coverage(tables,directory)
    _distributions(valuation,tables,directory)
    _case(valuation,tables,history,destination,reports,config)
