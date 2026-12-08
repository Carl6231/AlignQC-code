"""Build manuscript figures from retained results; no alignment or QC is rerun.

Run with the existing analysis environment. Archived development and frozen v0.6
validation are labelled separately. Printed statistics feed manuscript checking.
"""
from pathlib import Path
import json
import shutil
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
# one palette for every figure, matched to the blue-teal-gold ramp of the section-stack renderings
BLUE, GREEN, RED, GOLD, GRAY = "#2B5C8A", "#2A9D8F", "#D1495B", "#E9A23B", "#98A2AE"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.facecolor": "white"})


def read(path):
    return pd.read_csv(ROOT / path)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def title(ax, letter, text):
    ax.set_title(textwrap.fill(text, 34), loc="left", pad=9)
    ax.text(-.13, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=11)


def box(ax, x, y, w, h, text, color="#edf3f8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.01,rounding_size=.012",
                              facecolor=color, edgecolor="#90a0ad", lw=.7))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=8)


def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#52616c", lw=1))


def method():
    """Procedure drawn with real Allen sections (region colours are for display only); glyphs are schematic."""
    from ga_assets import Brain, flat_section, rotate
    brain = Brain()
    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    ax.set(xlim=(0, 100), ylim=(0, 38), aspect="equal"); ax.axis("off")
    ink, soft, navy = "#1f2a33", "#66758A", "#1F3F63"
    xs = [9.5, 29.5, 50.0, 70.5, 90.5]
    heads = ["Aligner output", "Expression evidence", "Pose search", "Evidence rules", "Recorded decision"]
    notes = ["two sections: expression\nand aligned coordinates", "percentile against random\nlocations; local rank",
             "rotation, translation,\nreflection: all scored", "handedness if gap ≥ 0.1;\nmove if gain ≥ 0.1",
             "optional mounting\nassumption is stated"]
    for k, (x, h, n) in enumerate(zip(xs, heads, notes)):
        ax.text(x, 34.8, f"{k + 1}  {h}", fontsize=7.0, weight="bold", color=ink, ha="center", va="center")
        ax.text(x, 4.2, n, fontsize=5.6, color=soft, ha="center", va="center", linespacing=1.2)
        if k:
            ax.annotate("", (x - 9.0, 20), (x - 11.6, 20), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.4, mutation_scale=11))
    a, b = 29, 30                                            # neighbouring sections; b is misplaced by the aligner
    shift = brain.xy["before"][a].mean(0)
    flat_section(ax, brain.xy["before"][a] - shift, brain.colour[a], (xs[0], 20), 1.25, s=.42)
    flat_section(ax, brain.xy["before"][b] - shift, brain.colour[b], (xs[0], 20), 1.25, s=.42, alpha=.55, zorder=3.2, halo=False)
    rng = np.random.default_rng(3)
    counts, edges = np.histogram(rng.normal(.5, .1, 700), bins=13, range=(.15, .95))
    bx, bw, bh, by = xs[1] - 6.5, 13.0, 11.0, 14.0
    for c, e in zip(counts, edges[:-1]):
        ax.add_patch(plt.Rectangle((bx + (e - .15) / .8 * bw, by), bw / 13 * .84, c / counts.max() * bh, fc="#B8C0CA", ec="none"))
    xo = bx + (.24 - .15) / .8 * bw
    ax.plot([xo, xo], [by, by + bh * .95], color=RED, lw=1.6, solid_capstyle="round")
    ax.scatter([xo], [by + bh * .95], s=12, color=RED, zorder=5)
    ax.text(xo, by + bh + 2.0, "submitted", fontsize=5.2, color=RED, ha="center")
    ax.text(bx + bw * .56, by - 1.9, "random", fontsize=5.2, color=soft, ha="center")
    base = brain.xy["ref"][b]
    for k, (deg, mirror, score, colour) in enumerate([(180, False, .30, "#B8C0CA"), (90, False, .22, "#B8C0CA"), (0, True, .48, "#B8C0CA"), (0, False, .95, GREEN)]):
        x, y = xs[2] - 4.6 + (k % 2) * 9.2, 25.2 - (k // 2) * 10.4
        flat_section(ax, rotate(base, deg, mirror), brain.colour[b], (x, y), .52, s=.09)
        ax.add_patch(plt.Rectangle((x - 2.6, y - 4.9), 5.2, .9, fc="#E3E8EE", ec="none"))
        ax.add_patch(plt.Rectangle((x - 2.6, y - 4.9), 5.2 * score, .9, fc=colour, ec="none"))
    gx, gw, gy = xs[3] - 8.0, 16.0, 24.0
    ax.add_patch(plt.Rectangle((gx, gy - 1.0), gw, 2.0, fc="#E3E8EE", ec="none"))
    ax.add_patch(plt.Rectangle((gx, gy - 1.0), gw * .78, 2.0, fc=GREEN, ec="none"))
    ax.plot([gx + gw * .5] * 2, [gy - 2.2, gy + 2.2], color=ink, lw=1.0, ls=(0, (2, 1.5)))
    ax.text(gx + gw * .5, gy + 3.5, "margin", fontsize=5.2, color=ink, ha="center")
    twin = brain.xy["ref"][26]
    flat_section(ax, twin, brain.colour[26], (xs[3] - 4.6, 13.4), .46, s=.07)
    flat_section(ax, rotate(twin, 0, True), brain.colour[26], (xs[3] + 4.6, 13.4), .46, s=.07)
    ax.text(xs[3], 13.4, "?", fontsize=9, color=ink, ha="center", va="center", weight="bold")
    for k, (label, colour, text) in enumerate([("keep", BLUE, "white"), ("suggest", GOLD, ink), ("correct", GREEN, "white"), ("not assessable", GRAY, ink)]):
        y = 28.0 - k * 5.0
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((xs[4] - 7.2, y - 1.8), 14.4, 3.6, boxstyle="round,pad=0,rounding_size=1.5", fc=colour, ec="none"))
        ax.text(xs[4], y - .05, label, fontsize=6.4, weight="bold", color=text, ha="center", va="center")
    save(fig,"Figure_1_method")


def development():
    dl=read("results/v0.5_legacy/13_eval_v0.4/dlpfc.csv")
    al=read("results/v0.5_legacy/13_eval_v0.4/allen.csv")
    a=read("results/v0.5_legacy/18_calibration_v0.5/audits.csv")
    a=a[a.dataset.ne("mHypothalamus")].copy()
    assert len(dl)==72 and len(al)==66 and len(a)==1317
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.8))
    for ax,d,col,label,note in [(axes[0,0],dl,"rel_quality_before","Relative layer agreement","DLPFC: 12 pairs, 3 donors"),
                                (axes[0,1],al,"error_before","Raw CCF reference deviation (µm)","Allen: 11 pairs, 1 animal")]:
        for flag,color,lab in [(False,BLUE,"proper input"),(True,RED,"reflected input")]:
            g=d[d.mirrored_before.eq(flag)]
            ax.scatter(g.pair_score,g[col],s=14,color=color,label=lab,alpha=.8,linewidths=.3,edgecolors="white")
        ax.set(xlabel="Pair score",ylabel=label)
        if col=="error_before":ax.set_yscale("log")
        ypos,align=(.06,"bottom") if col=="error_before" else (.96,"top")
        ax.text(.04,ypos,f"n={len(d)} method outputs\nSpearman ρ={spearmanr(d.pair_score,d[col]).statistic:.3f}",transform=ax.transAxes,va=align,fontsize=7)
        title(ax,"a" if col=="rel_quality_before" else "b",note)
    axes[0,0].legend(loc="lower right",frameon=False)
    ax=axes[1,0];called=a.chirality.ne("unverifiable");wrong=called&((a.chirality=="as aligned")==a.mirrored)
    for mask,c,label in [(~called,GRAY,"unverifiable"),(called&~wrong,BLUE,"call agrees with reference"),(wrong,RED,"discordant call")]:
        ax.scatter(a.loc[mask,"self_symmetry"],a.loc[mask,"chirality_gap"].abs(),s=7 if c!=RED else 30,color=c,label=label,alpha=.6)
    ax.axhline(.1,color="#444",lw=.7,ls="--");ax.set(xlabel="Self-symmetry score",ylabel="Absolute handedness score gap")
    ax.legend(frameon=False,loc="upper right",fontsize=6.2)
    title(ax,"c",f"Archived decisions: {called.sum()} calls, {wrong.sum()} discordant")
    better=np.where(a.truth_higher_is_better,a.truth_after>a.truth_before+.02,a.truth_after<a.truth_before-50)
    worse=np.where(a.truth_higher_is_better,a.truth_after<a.truth_before-.02,a.truth_after>a.truth_before+50)
    groups=[("Gross: expression",a.change.eq("gross")&~a.mounting_prior_applied),
            ("Gross: mounting prior",a.change.eq("gross")&a.mounting_prior_applied),
            ("Fine: suggestion only",a.change.eq("fine"))]
    totals=[];ax=axes[1,1]
    for y,(label,m) in enumerate(groups):
        vals=[int((m&better).sum()),int((m&~better&~worse).sum()),int((m&worse).sum())]
        totals.append(dict(policy=label,n=int(m.sum()),improved=vals[0],within=vals[1],worsened=vals[2]))
        left=0
        for v,c in zip(vals,[GREEN,GRAY,RED]):
            ax.barh(y,v,left=left,color=c,height=.6)
            if v>=8:ax.text(left+v/2,y,str(v),ha="center",va="center",fontsize=7,color="white")
            left+=v
        ax.text(left+3,y,f"n={left}",va="center",fontsize=7)
    ax.set(yticks=range(3),yticklabels=[x[0] for x in groups],xlabel="Method outputs",xlim=(0,250));ax.invert_yaxis()
    title(ax,"d","Improved / within tolerance / worsened")
    fig.suptitle("Archived development analyses   1,317 outputs after excluding centred hypothalamus layouts",fontsize=9,y=.995)
    fig.subplots_adjust(left=.10,right=.98,top=.90,bottom=.09,wspace=.53,hspace=.65)
    save(fig,"Figure_2_development")
    return dict(n=1317,called=int(called.sum()),wrong=int(wrong.sum()),corrections=totals,
                dlpfc_rho=float(spearmanr(dl.pair_score,dl.rel_quality_before).statistic),
                allen_raw_rho=float(spearmanr(al.pair_score,al.error_before).statistic),
                allen_symmetry_rho=float(spearmanr(al.pair_score,al.sym_error_before).statistic))


def baselines():
    s=pd.read_csv(ROOT/"results/34_baselines/scores.csv",dtype={"A":str,"B":str})
    n=pd.read_csv(ROOT/"results/34_baselines/naive/naive.csv",dtype={"A":str,"B":str})
    s=s[s.dataset.ne("mHypothalamus")];n=n[n.dataset.ne("mHypothalamus")]
    m=s.merge(n,on=["dataset","aligner","A","B"],validate="one_to_one")
    assert len(m)==len(s)==len(n)==1317
    graph=m.dataset.isin(["AllenMERFISH","Zhuang-ABCA-1","Zhuang-ABCA-3"])
    assert np.allclose(-m.loc[graph,"truth"],m.loc[graph,"truth_before"])
    methods={"alignqc":"PoiseST", "expr_sim":"Expression cosine", "gene_corr":"Gene correlation",
             "overlap":"Tissue overlap", "outline":"Outline fit", "consensus":"Aligner consensus"}
    aurocs={k:float(roc_auc_score(m.failed_before,-m[k])) for k in methods}
    fig=plt.figure(figsize=(7.1,4.5));gs=fig.add_gridspec(2,2,width_ratios=[1,1.1])
    ax=fig.add_subplot(gs[:,0]);ys=np.arange(len(methods))
    ax.barh(ys,list(aurocs.values()),color=[BLUE,GRAY,GRAY,GRAY,GRAY,GOLD],height=.6)
    for y,v in enumerate(aurocs.values()):ax.text(v+.01,y,f"{v:.3f}",va="center",fontsize=8)
    ax.set(yticks=ys,yticklabels=list(methods.values()),xlim=(0,1.02),xlabel="AUROC for raw-reference failure");ax.invert_yaxis()
    ax.axvline(.5,color="#777",lw=.6,ls="--");title(ax,"a","Detection: common endpoint")
    policies=[("PoiseST",m.qc_after,m.change.eq("gross")),
              ("Raw cosine",m.naive_truth.where(m.gain>1e-9,m.truth_before),m.gain>1e-9)]
    stats=[];ax=fig.add_subplot(gs[0,1]);bx=fig.add_subplot(gs[1,1])
    for y,(label,after,moved) in enumerate(policies):
        better=moved&np.where(m.truth_higher_is_better,after>m.truth_before+.02,after<m.truth_before-50)
        worse=moved&np.where(m.truth_higher_is_better,after<m.truth_before-.02,after>m.truth_before+50)
        failed=np.where(m.truth_higher_is_better,after<m.fail_thr,after>m.fail_thr)
        vals=[int(better.sum()),int(worse.sum())]
        stats.append(dict(policy=label,moved=int(moved.sum()),improved=vals[0],worsened=vals[1],failures_after=int(failed.sum())))
        ax.barh(y-.16,vals[0],height=.3,color=GREEN);ax.barh(y+.16,vals[1],height=.3,color=RED)
        for yy,v in [(y-.16,vals[0]),(y+.16,vals[1])]:ax.text(v+4,yy,str(v),va="center",fontsize=8)
        bx.bar(y,int(failed.sum()),color=BLUE if y==0 else GRAY,width=.5)
        bx.text(y,int(failed.sum())+7,str(int(failed.sum())),ha="center",fontsize=8)
    ax.set(yticks=[0,1],yticklabels=[x[0] for x in policies],xlim=(0,340),xlabel="Improved (green) / worsened (red)");ax.invert_yaxis()
    title(ax,"b","Same pose search, different decisions")
    bx.axhline(int(m.failed_before.sum()),color="#444",ls="--",lw=.8)
    bx.set(xticks=[0,1],xticklabels=[x[0] for x in policies],ylabel="Failures remaining",ylim=(0,380))
    bx.text(.98,.80,f"Before: {int(m.failed_before.sum())}",transform=bx.transAxes,ha="right",fontsize=7)
    title(bx,"c","Orientation-sensitive reference endpoint")
    fig.suptitle("Archived development comparison   1,317 matched outputs",fontsize=10,y=.99)
    fig.subplots_adjust(left=.20,right=.97,top=.86,bottom=.13,wspace=.67,hspace=.75)
    save(fig,"Figure_3_baselines")
    return dict(n=len(m),failures_before=int(m.failed_before.sum()),auroc=aurocs,correction=stats,
                original_endpoint_auroc={k:float(roc_auc_score(s.failed,-s[k])) for k in methods},
                endpoint_disagreements=int((m.failed!=m.failed_before).sum()))


def landmarks():
    s=read("results/30_vizgen_external_v0.6_fixed/summary.csv")
    l=read("results/30_vizgen_external_v0.6_fixed/landmark_errors.csv")
    n=read("results/30_vizgen_native_stalign_rawdensity_v0.6/summary.csv")
    main=s[~s.negative_control].copy()
    labels=["FGW\nproper","FGW\nmirror","STalign\npublished","STalign\n180°","STalign\nmirror","STalign\n+800 µm"]
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.8));x=np.arange(6)
    for k,(col,c,lab) in enumerate([("median_tre_before_um",GRAY,"Input"),("median_tre_expression_um",BLUE,"Expression"),
                                   ("median_tre_conditional_prior_um",GOLD,"Conditional prior")]):
        ax[0,0].bar(x+(k-1)*.25,main[col],width=.24,color=c,label=lab)
    ax[0,0].set(yscale="log",ylim=(80,10000),xticks=x,xticklabels=labels,ylabel="Median landmark TRE (µm)")
    ax[0,0].legend(frameon=False,ncol=3,fontsize=6,loc="upper center",bbox_to_anchor=(.5,1.03))
    title(ax[0,0],"a","One external pair, 13 author landmarks")
    g=l[l.case.eq("fgw_so2")]
    for r in g.itertuples():ax[0,1].plot([0,1],[r.tre_before_um,r.tre_expression_um],color="#b9c8d4",lw=.8,marker="o",ms=2)
    ax[0,1].plot([0,1],[g.tre_before_um.median(),g.tre_expression_um.median()],color=BLUE,lw=2,marker="o",ms=4)
    ax[0,1].set(yscale="log",xticks=[0,1],xticklabels=["FGW input","Expression correction"],ylabel="Individual landmark TRE (µm)")
    title(ax[0,1],"b","Proper-fit FGW: median 4,714 → 174 µm")
    for a,col,letter,lab in [(ax[1,0],"mean_native_matching_probability","c","Native STalign mean WM"),
                            (ax[1,1],"current_score","d","PoiseST pose percentile")]:
        a.scatter(n[col],n.median_tre_before_um,color=BLUE,s=23)
        for r in n.itertuples():
            angle=r.case[-3:]
            offset=(3,-9) if col=="current_score" and angle=="045" else (3,3)
            a.annotate(angle+"°",(getattr(r,col),r.median_tre_before_um),xytext=offset,textcoords="offset points",fontsize=6)
        rho=spearmanr(n[col],-n.median_tre_before_um).statistic
        a.set(xlabel=lab,ylabel="Median landmark TRE (µm)",ylim=(0,4800))
        a.text(.97,.93,f"ρ with −TRE = {rho:.3f}",transform=a.transAxes,ha="right",fontsize=7)
        title(a,letter,"STalign's own score tracks landmark error across eight starts" if col!="current_score" else "PoiseST percentile tracks it without access to the aligner")
    fig.suptitle("Frozen v0.6 validation   Raw-density STalign comparison",fontsize=10,y=.995)
    fig.subplots_adjust(left=.10,right=.97,top=.90,bottom=.10,wspace=.47,hspace=.65)
    save(fig,"Figure_5_landmarks")
    return dict(negative_controls=int(s.negative_control.sum()),negative_automatic=int(s.loc[s.negative_control,"automatic_conditional_prior"].sum()),
                native_rho=float(spearmanr(n.mean_native_matching_probability,-n.median_tre_before_um).statistic),
                pose_rho=float(spearmanr(n.current_score,-n.median_tre_before_um).statistic))


def holdout():
    d=read("results/33_holdout_decisions_v0.6.csv");e=read("results/26_ablation_Zhuang-ABCA-2_v0.6/edges.csv")
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.5))
    choices=[("fgw_correct","expression","Proper\nexpression"),("fgw_o2","expression","Reflection\nexpression"),
             ("fgw_o2","combined","Reflection\ncombined")]
    for y,(fit,policy,label) in enumerate(choices):
        r=d[(d.dataset=="Zhuang-ABCA-2")&(d.aligner==fit)&(d.policy==policy)].iloc[0]
        left=0
        for col,c in [("n_improved_gt50um",GREEN),("n_within50um",GRAY),("n_worsened_gt50um",RED)]:
            v=int(r[col]);ax[0,0].barh(y,v,left=left,color=c,height=.55)
            if v>=3:ax[0,0].text(left+v/2,y,str(v),va="center",ha="center",fontsize=8,color="white")
            left+=v
        ax[0,0].text(left+1,y,f"{int(r.n_automatic)}/156",va="center",fontsize=7)
    ax[0,0].set(yticks=range(3),yticklabels=[q[2] for q in choices],xlim=(0,45),xlabel="Improved / within 50 µm / worsened");ax[0,0].invert_yaxis()
    title(ax[0,0],"a","ABCA-2: automatic decisions")
    a=ax[0,1]
    for k,(fit,color,marker,label) in enumerate([("fgw_correct",BLUE,"o","Proper fit"),("fgw_o2",GOLD,"s","Reflection-permitting fit")]):
        g=e[e.aligner==fit];auto=g.automatic_correction
        a.scatter(g.loc[~auto,"deviation_raw_um"],g.loc[~auto,"deviation_combined_um"],color="#c9cfd6",s=6,alpha=.6,
                  label="Input kept" if k==0 else None,zorder=1)
        a.scatter(g.loc[auto,"deviation_raw_um"],g.loc[auto,"deviation_combined_um"],color=color,marker=marker,s=24,
                  edgecolors="white",lw=.4,label=f"{label}: {int(auto.sum())} moves",zorder=3)
    a.plot([10,10000],[10,10000],color="#555",lw=.7,ls="--",zorder=2);a.axhline(500,color=RED,lw=.7,ls=":",zorder=2)
    a.set(xscale="log",yscale="log",xlim=(40,10000),ylim=(40,10000),xlabel="Input reference deviation (µm)",ylabel="After automatic policy (µm)")
    a.legend(frameon=False,fontsize=6.5,loc="upper left",handletextpad=.3)
    title(a,"b","ABCA-2, combined policy: every pair before and after")
    ax[1,0].axis("off")
    r=e[(e.aligner=="fgw_o2")&e.section_a.eq("ABCA-2.010")&e.section_b.eq("ABCA-2.013")]
    if len(r)!=1:r=e[(e.aligner=="fgw_o2")&(e.deviation_combined_um-e.deviation_raw_um>50)&e.automatic_correction]
    assert len(r)==1;r=r.iloc[0]
    a=ax[1,1];a.bar([0,1],[r.deviation_raw_um,r.deviation_combined_um],color=[GRAY,RED],width=.5)
    for x,v in enumerate([r.deviation_raw_um,r.deviation_combined_um]):a.text(x,v+60,f"{v:,.0f}",ha="center",fontsize=9)
    a.set(xticks=[0,1],xticklabels=["Input","Prior-triggered move"],ylim=(0,3000),ylabel="Reference deviation (µm)")
    a.text(.5,.94,"ABCA-2.010 → ABCA-2.013",transform=a.transAxes,ha="center",fontsize=8)
    title(a,"c","Corrected handedness can worsen the pose")
    fig.suptitle("Frozen v0.6   ABCA-2: 54 sections, one animal; ABCA-4: 0 automatic moves in 3 pairs",fontsize=9,y=.995)
    fig.subplots_adjust(left=.13,right=.97,top=.88,bottom=.105,wspace=.52,hspace=.74)
    save(fig,"Figure_7_holdout_decisions")


def graphs():
    a=read("results/26_ablation_Zhuang-ABCA-2_v0.6/summary.csv")
    b=read("results/26_ablation_Zhuang-ABCA-4_v0.6/summary.csv")
    policies=["chain_raw","raw_uniform","geometry_uniform","mounting_uniform","expression_uniform","combined_uniform","combined_weighted","combined_weighted_alternatives"]
    labels=["Raw chain","Raw uniform graph","Geometry-only","Mounting only","Expression only","Combined, uniform","Combined, weighted","Weighted + alternatives"]
    fig,ax=plt.subplots(2,2,figsize=(7.1,6.0))
    groups=[(a,"fgw_correct","Proper fit",BLUE,"o"),(a,"fgw_o2","Reflection-permitting fit",GOLD,"s")]
    means=[];axis=ax[0,0]
    for data,fit,label,color,marker in groups:
        g=data[data.aligner==fit].set_index("policy").loc[policies]
        axis.plot(g.mean_reference_deviation_um,range(8),marker+"-",ms=3.5,lw=1.0,color=color,label=f"{label}: mean")
        axis.scatter(g.median_reference_deviation_um,range(8),s=16,marker=marker,facecolors="white",edgecolors=color,lw=.9,zorder=3,label=f"{label}: median")
        means.append(g.mean_reference_deviation_um)
    axis.axhspan(4.5,5.5,color="#EAF2F8",zorder=0)
    axis.set(yticks=range(8),yticklabels=labels,xlabel="Section reference deviation (µm)");axis.invert_yaxis();axis.grid(axis="x",lw=.3,color="#ddd")
    axis.legend(frameon=False,fontsize=5.8,loc="lower left",bbox_to_anchor=(-.02,1.0),ncol=2,handletextpad=.4,columnspacing=1.0,borderaxespad=.2)
    title(axis,"a","ABCA-2, 54 sections: every graph policy under two fits")
    ax[0,1].axis("off")
    axis=ax[1,0]
    g=b[b.aligner=="fgw_correct"].set_index("policy").loc[policies]
    axis.plot(g.mean_reference_deviation_um,range(8),"o-",ms=3.5,lw=1.0,color=GREEN,label="Mean")
    axis.scatter(g.median_reference_deviation_um,range(8),s=16,marker="o",facecolors="white",edgecolors=GREEN,lw=.9,zorder=3,label="Median")
    axis.axhspan(4.5,5.5,color="#EAF2F8",zorder=0)
    axis.set(yticks=range(8),yticklabels=labels,xlabel="Section reference deviation (µm)");axis.invert_yaxis();axis.grid(axis="x",lw=.3,color="#ddd")
    axis.legend(frameon=False,fontsize=6,loc="center right")
    title(axis,"b","ABCA-4, 3 sections");means.append(g.mean_reference_deviation_um)
    axis=ax[1,1]
    names=["ABCA-2\nproper","ABCA-2\nreflection","ABCA-4"]
    for k,(key,color,lab) in enumerate([("combined_weighted",RED,"Add confidence weights"),("combined_weighted_alternatives",GRAY,"Add weights and alternatives")]):
        values=[m[key]-m["combined_uniform"] for m in means]
        bars=axis.bar(np.arange(3)+(k-.5)*.36,values,.34,color=color,label=lab)
        for x,v in zip(np.arange(3)+(k-.5)*.36,values):axis.text(x,v+(4 if v>=0 else -4),f"{v:+.0f}",ha="center",va="bottom" if v>=0 else "top",fontsize=6.5)
    axis.axhline(0,color="#555",lw=.7)
    axis.set(xticks=range(3),xticklabels=names,ylabel="Change in mean deviation (µm)",ylim=(-60,215))
    axis.text(.98,.70,"above zero = worse than\nthe uniform graph",transform=axis.transAxes,fontsize=6,va="top",ha="right",color="#555")
    axis.legend(frameon=False,fontsize=6.3,loc="upper right",borderaxespad=0)
    title(axis,"c","Confidence weights and alternatives under v0.6")
    fig.suptitle("Matched graph policies   Same edges, anchor and reflection-aware solver within each comparison",fontsize=9,y=.995)
    fig.subplots_adjust(left=.23,right=.97,top=.89,bottom=.10,wspace=1.17,hspace=.65)
    save(fig,"Figure_8_graph_ablation")


def supplementary():
    # This archived qualitative example is retained intact, with its provenance in the caption.
    for ext in ("png","pdf"):
        src=ROOT/"docs/figures"/("pdf" if ext=="pdf" else "")/f"fig3_planted_errors.{ext}"
        shutil.copyfile(src,OUT/f"Figure_S1_planted_errors.{ext}")
    f=read("results/v0.5_legacy/17_flysta3d_v0.4/control.csv")
    p=read("results/v0.5_legacy/17_flysta3d_v0.4/pairs.csv")
    o=read("results/36_openst/pairs.csv")
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.2))
    changes=p.change.value_counts().reindex(["none","fine","gross_uncertain","gross"],fill_value=0)
    ax[0,0].barh(range(4),changes,color=[GRAY,GOLD,RED,BLUE]);ax[0,0].set(yticks=range(4),yticklabels=["No better pose found","Fine suggestion","Uncertain gross suggestion","Gross correction"],xlabel="Section pairs",xlim=(0,300));ax[0,0].invert_yaxis()
    for y,v in enumerate(changes):ax[0,0].text(v+3,y,str(v),va="center",fontsize=8)
    title(ax[0,0],"a","Flysta3D: 512 pairs, 29 embryos")
    for r in f.itertuples():ax[0,1].plot([0,1,2],[r.published,r.alignqc,r.random_mean],color="#b1bec8",lw=.7,marker="o",ms=2)
    ax[0,1].plot(range(3),f[["published","alignqc","random_mean"]].mean(),color=BLUE,lw=2,marker="o",ms=4)
    ax[0,1].set(xticks=range(3),xticklabels=["Published","Corrected","Random move"],ylabel="Tissue-label agreement",ylim=(.1,.75))
    title(ax[0,1],"b","12 selected corrections in 9 embryos")
    x=np.arange(len(o));colors=o.change.map({"none":GRAY,"fine":GOLD,"gross_uncertain":RED,"gross":BLUE})
    ax[1,0].scatter(x,o.pair_score,c=colors,s=18);ax[1,0].set(xlabel="Consecutive pair index",ylabel="Pair score",ylim=(.4,1));ax[1,0].axhline(.5,color="#777",ls=":",lw=.7)
    title(ax[1,0],"c","Open-ST: 18 pairs, no automatic move")
    ax[1,1].plot(x,o.agree_published,"o-",color=GRAY,ms=3,lw=.7)
    for i,r in o.iterrows():
        if r.change!="none":
            ax[1,1].annotate("",(i,r.agree_corrected),(i,r.agree_published),arrowprops=dict(arrowstyle="->",color=colors[i],lw=1.2))
    ax[1,1].set(xlabel="Consecutive pair index",ylabel="Cell-type agreement",ylim=(.35,.65));title(ax[1,1],"d","Candidate effects, not applied changes")
    fig.suptitle("Archived applications   Labels are evaluation proxies; neighbouring pairs are dependent",fontsize=9,y=.99)
    fig.subplots_adjust(left=.24,right=.97,top=.87,bottom=.11,wspace=.67,hspace=.68)
    save(fig,"Figure_S2_published_atlases")
    v=read("results/35_robustness/variants.csv")
    fig,ax=plt.subplots(1,2,figsize=(7.1,4.2));ys=np.arange(len(v))
    ax[0].plot(v.auroc,ys,"o",color=BLUE,ms=4);ax[0].axvline(v.auroc.iloc[0],color=GRAY,ls="--",lw=.7)
    ax[0].set(yticks=ys,yticklabels=v.variant,xlim=(.85,.875),xlabel="Failure-detection AUROC");ax[0].invert_yaxis();title(ax[0],"a","Archived parameter sensitivity")
    for i,r in v.iterrows():
        if pd.isna(r.gross):ax[1].text(4,i,"Pair score only",va="center",fontsize=7);continue
        ax[1].barh(i-.15,r.gross_better,height=.28,color=GREEN);ax[1].barh(i+.15,r.gross_worse,height=.28,color=RED)
        ax[1].text(r.gross_better+1,i-.15,str(int(r.gross_better)),va="center",fontsize=7)
        ax[1].text(r.gross_worse+1,i+.15,str(int(r.gross_worse)),va="center",fontsize=7)
    ax[1].set(yticks=ys,yticklabels=[],xlim=(0,78),xlabel="Improved (green) / worsened (red)");ax[1].invert_yaxis();title(ax[1],"b","Gross-correction outcomes")
    fig.suptitle("282 archived outputs: 72 DLPFC + 66 Allen pairs + 144 Allen graph edges",fontsize=9)
    fig.subplots_adjust(left=.23,right=.97,top=.84,bottom=.14,wspace=.35)
    save(fig,"Figure_S3_robustness")
    return dict(fly_counts=changes.to_dict(),fly_means=f[["published","alignqc","random_mean"]].mean().to_dict(),
                openst_counts=o.change.value_counts().to_dict(),robustness_min=float(v.auroc.min()),robustness_max=float(v.auroc.max()))


if __name__=="__main__":
    method(); stats={"development":development(),"baselines":baselines(),"landmarks":landmarks()}
    holdout(); graphs();stats["applications"]=supplementary()
    print(json.dumps(stats,indent=2))
