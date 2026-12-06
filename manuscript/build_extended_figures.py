"""Detailed dataset and reviewer figures from retained or explicitly labelled results.

Run after build_figures.py, analysis/37_reviewer_comparisons.py and
analysis/38_held_gene_sensitivity.py. No alignment or embedding is recomputed here.
"""
from pathlib import Path
import string
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from scipy.interpolate import LinearNDInterpolator
from sklearn.metrics import roc_auc_score, roc_curve

from build_figures import ROOT, OUT, read, save, title, BLUE, GREEN, RED, GOLD, GRAY

LEG = "results/v0.5_legacy/"
ALG = ["paste_1.4.0", "fgw_correct", "paste2"]
ALABEL = ["PASTE 1.4.0", "FGW solver", "PASTE2"]
SIX = ALABEL+["moscot", "STalign", "SLAT"]
POL = ["chain_raw", "chain_qc", "graph_robust", "graph_qc"]
PLAB = ["Raw chain", "Corrected chain", "Legacy raw graph", "Legacy QC graph"]
PCOL = [GRAY, GREEN, GOLD, BLUE]
DATASETS = ["DLPFC", "Allen pairs", "AllenMERFISH", "Zhuang-ABCA-1", "Zhuang-ABCA-3"]
DLABEL = ["DLPFC", "Allen pairs", "Allen graph", "ABCA-1 graph", "ABCA-3 graph"]
CASES = ["fgw_so2", "fgw_o2", "published_stalign_identity", "published_stalign_rotation180",
         "published_stalign_mirror", "published_stalign_translation800"]
CLAB = ["FGW proper", "FGW reflected", "Published STalign", "STalign +180°", "STalign mirrored", "STalign +800 µm"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def grid(r, c, heading, size=None):
    fig, axs=plt.subplots(r,c,figsize=size or (7.8,2.65*r+0.35),squeeze=False,layout="constrained")
    fig.suptitle(heading,fontsize=10)
    return fig,axs.ravel()


def heat(ax, values, rows, cols, *, vmin=0, vmax=1, cmap="Blues", fmt=".2f", fs=6.5):
    values=np.asarray(values,dtype=float)
    im=ax.imshow(np.ma.masked_invalid(values),aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set(yticks=range(len(rows)),yticklabels=rows,xticks=range(len(cols)),xticklabels=cols)
    if fmt:
        for i in range(len(rows)):
            for j in range(len(cols)):
                v=values[i,j]
                rgb=im.cmap(im.norm(v))[:3] if np.isfinite(v) else (1,1,1)
                ink="black" if np.dot(rgb,[.2126,.7152,.0722])>.55 else "white"
                ax.text(j,i,format(v,fmt) if np.isfinite(v) else "NA",ha="center",va="center",fontsize=fs,color=ink)
    return im


def paired(ax, before, after, labels=None, ylabel="", log=False):
    before,after=np.asarray(before,float),np.asarray(after,float)
    for i,(a,b) in enumerate(zip(before,after)):
        ax.plot([0,1],[a,b],"o-",color=GRAY,lw=.7,ms=3,alpha=.7)
        if labels is not None:ax.annotate(labels[i],(1,b),xytext=(4,0),textcoords="offset points",fontsize=6,va="center")
    ax.set(xticks=[0,1],xticklabels=["Before","After"],ylabel=ylabel,xlim=(-.15,1.35))
    if log:ax.set_yscale("log")


def legacy_sections(ds):
    return read(LEG+f"16_graph_{ds}_v0.4b/sections.csv")


def main_reconstruction():
    fig,ax=grid(2,2,"Archived reconstruction outcomes across three brain series")
    for a,ds,letter in zip(ax[:3],["AllenMERFISH","Zhuang-ABCA-1","Zhuang-ABCA-3"],"abc"):
        d=legacy_sections(ds)
        vals=np.array([[d[f"{alg}|{p}"].median() for p in POL] for alg in ALG])
        for j,(lab,c) in enumerate(zip(PLAB,PCOL)):
            x=np.arange(3)+(j-1.5)*.10;a.plot(x,vals[:,j],"o",color=c,label=lab,ms=5)
        a.set(xticks=range(3),xticklabels=ALABEL,yscale="log",ylabel="Median section deviation (µm)")
        title(a,letter,f"{ds.replace('Zhuang-','')}: {len(d)} sections")
    ax[0].legend(frameon=False,fontsize=6)
    rows=[];matrix=[]
    for ds in ["AllenMERFISH","Zhuang-ABCA-1","Zhuang-ABCA-3"]:
        d=legacy_sections(ds)
        for alg,label in zip(ALG,ALABEL):
            rows.append(f"{ds.replace('Zhuang-','')} / {label}")
            matrix.append([np.log2(d[f"{alg}|chain_raw"].median()/d[f"{alg}|{p}"].median()) for p in POL[1:]])
    im=heat(ax[3],matrix,rows,["QC chain","Raw graph","QC graph"],vmin=-2.5,vmax=3,cmap="RdBu",fmt=".1f",fs=6)
    title(ax[3],"d","Log2 reduction relative to raw chain")
    fig.colorbar(im,ax=ax[3],shrink=.65,label="Positive = lower deviation")
    save(fig,"Figure_10_legacy_reconstruction")


def main_biology():
    r=read(LEG+"21b_regions_AllenMERFISH/metrics.csv").set_index("reconstruction")
    b=read(LEG+"21_bio_AllenMERFISH/metrics.csv").set_index("reconstruction")
    fig,ax=grid(2,3,"Allen: identical expression, different placement and biological readouts",(9,6))
    items=[(r,"division_accuracy","CCF division agreement"),(r,"structure_accuracy","CCF structure agreement"),
           (r,"division_marker_recall","Division top-10 marker recall"),(r,"structure_marker_recall","Structure top-10 marker recall"),
           (b,"ARI_domains_vs_truth","Domain ARI versus reference"),(b,"median_crossI","Median cross-section Moran I")]
    for a,(d,col,label),letter in zip(ax,items,"abcdef"):
        for j,(p,c,lab) in enumerate(zip(POL,PCOL,PLAB)):
            a.bar(np.arange(3)+(j-1.5)*.19,[d.loc[f"{alg}|{p}",col] for alg in ALG],.18,color=c,label=lab)
        a.set(xticks=range(3),xticklabels=["PASTE","FGW","PASTE2"],ylabel=label,ylim=(0,1 if col!="median_crossI" else .5))
        if "rigid_oracle" in d.index:a.axhline(d.loc["rigid_oracle",col],color="#333",ls="--",lw=.8)
        if col=="ARI_domains_vs_truth":a.axhline(d.loc["2D_only (no cross-section smoothing)",col],color="#333",ls=":",lw=.8)
        title(a,letter,label)
    handles,labels=ax[0].get_legend_handles_labels();fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=7)
    save(fig,"Figure_11_allen_biology")


def main_fly():
    d=read(LEG+"21c_flysta_bio/embryos.csv").sort_values("embryo");labels=d.embryo.str.split('_').str[0]
    fig,ax=grid(2,3,"Flysta3D: downstream readouts in all nine embryos with selected corrections",(9,6))
    items=[("tissue_agree_affected_pub","tissue_agree_affected_cor","Affected-pair tissue agreement"),
           ("tissue_agree_all_pub","tissue_agree_all_cor","Whole-embryo tissue agreement"),
           ("median_gene_r_pub","median_gene_r_cor","Median gene continuity"),
           ("centroid_jump_affected_pub","centroid_jump_affected_cor","Tissue-centroid jump (source units)")]
    for a,(before,after,lab),letter in zip(ax[:4],items,"abcd"):
        paired(a,d[before],d[after],ylabel=lab);title(a,letter,lab)
    ax[4].barh(range(len(d)),d.genes_improved/d.n_genes,color=BLUE)
    ax[4].axvline(.5,color=GRAY,ls="--",lw=.7);ax[4].set(yticks=range(len(d)),yticklabels=labels,xlabel="Fraction of genes with increased continuity",xlim=(0,1))
    for i,r in enumerate(d.itertuples()):ax[4].text(.98,i,f"{r.genes_improved}/{r.n_genes}",ha="right",va="center",fontsize=6)
    title(ax[4],"e","Every evaluated embryo is retained")
    delta=np.column_stack([d[after]-d[before] for before,after,_ in items]);delta[:,3]*=-1
    im=heat(ax[5],np.sign(delta),labels,["Affected\ntissue","All\ntissue","Gene\ncontinuity","Centroid\ncontinuity"],vmin=-1,vmax=1,cmap="RdBu",fmt="+.0f")
    title(ax[5],"f","Direction of change: +1 means improvement")
    save(fig,"Figure_12_flysta_biology")


def main_xenium():
    d=read(LEG+"20_xenium/alignqc.csv").set_index("aligner").reindex(ALG+["moscot","stalign","slat"])
    m=read(LEG+"20_xenium/agreement_raw.csv").set_index("Unnamed: 0").loc[d.index,d.index]
    fig,ax=grid(2,2,"Xenium breast cancer: consensus, expression support and withheld candidates")
    im=heat(ax[0],m,SIX,["PASTE","FGW","PASTE2","moscot","STalign","SLAT"],vmin=0,vmax=1500,fmt=".0f",fs=6)
    title(ax[0],"a","Distance between aligner placements (µm)");fig.colorbar(im,ax=ax[0],shrink=.65)
    ax[1].barh(range(6),d.pair_score,color=[GRAY]*4+[BLUE,GRAY]);ax[1].set(yticks=range(6),yticklabels=SIX,xlim=(0,1),xlabel="Pair score")
    title(ax[1],"b","Expression support differs from consensus")
    ax[2].barh(range(6),d.improvement,color=GOLD);ax[2].axvline(.1,color=RED,ls="--",lw=.8)
    ax[2].set(yticks=range(6),yticklabels=SIX,xlabel="Candidate pose-score gain",xlim=(0,.12));title(ax[2],"c","Five uncertain gross candidates")
    heat(ax[3],np.column_stack([d.chirality_gap.abs(),d.self_symmetry]),SIX,["Absolute gap","Self-symmetry"],vmin=0,vmax=1,fmt=".3f",fs=8)
    title(ax[3],"d","No handedness call and no automatic move")
    save(fig,"Figure_13_xenium")


def main_fairness():
    d=read("results/37_reviewer_comparisons/policies.csv").set_index("policy")
    f=read("results/37_reviewer_comparisons/held_collection.csv")
    fig,ax=grid(2,2,"Intervention-count and threshold controls address the simple-baseline comparison")
    names=["AlignQC combined","Cosine top 207","Cosine top 207 gross","Cosine in-sample upper bound"]
    labels=["AlignQC: 207 moves","Cosine: 207 moves","Cosine gross: 207","Cosine oracle threshold"]
    for j,(col,c) in enumerate([("improved",GREEN),("worsened",RED)]):
        vals=d.loc[names,col];ax[0].barh(np.arange(4)+(j-.5)*.3,vals,.28,color=c,label=col)
        for i,v in enumerate(vals):ax[0].text(v+2,i+(j-.5)*.3,str(v),va="center",fontsize=7)
    ax[0].set(yticks=range(4),yticklabels=labels,xlim=(0,300),xlabel="Outputs");ax[0].invert_yaxis();ax[0].legend(frameon=False,loc="upper right",fontsize=6);title(ax[0],"a","Same number of moves, different outcomes")
    names2=["AlignQC expression-triggered subset","Cosine top 102"]
    for i,name in enumerate(names2):
        for j,(col,c) in enumerate([("improved",GREEN),("worsened",RED)]):
            v=d.loc[name,col];ax[1].barh(i+(j-.5)*.3,v,.28,color=c);ax[1].text(v+1,i+(j-.5)*.3,str(int(v)),va="center",fontsize=7)
    ax[1].set(yticks=[0,1],yticklabels=["Expression-triggered\nAlignQC subset","Cosine top 102"],xlim=(0,115),xlabel="Outputs");ax[1].invert_yaxis();title(ax[1],"b","Removing prior-triggered acceptances")
    g=f[~f.gross_only].pivot(index="collection",columns="policy",values="worsened")
    x=np.arange(len(g))
    for j,(col,c) in enumerate([("AlignQC archived combined",BLUE),("Cosine held-collection threshold",GOLD)]):
        ax[2].bar(x+(j-.5)*.32,g[col],.30,color=c,label="AlignQC" if j==0 else "Cosine threshold")
    ax[2].set(xticks=x,xticklabels=[s.replace('Zhuang-','') for s in g.index],ylabel="Worsened outputs");ax[2].legend(frameon=False,fontsize=6);title(ax[2],"c","Threshold trained on other collections")
    vals=[100,int(f[(~f.gross_only)&f.policy.eq("Cosine held-collection threshold")].failures_after.sum()),int(f[f.gross_only&f.policy.eq("Cosine held-collection threshold")].failures_after.sum())]
    ax[3].bar(range(3),vals,color=[BLUE,GOLD,GRAY]);ax[3].axhline(295,color=RED,ls="--",lw=.7)
    for i,v in enumerate(vals):ax[3].text(i,v+5,str(v),ha="center",fontsize=8)
    ax[3].set(xticks=range(3),xticklabels=["AlignQC","Cosine\nheld collection","Cosine gross\nheld collection"],ylabel="Failures remaining",ylim=(0,335));title(ax[3],"d","Common reference endpoint; 295 before")
    save(fig,"Figure_4_fair_baselines")


def main_gene_holdout():
    from matplotlib.ticker import FuncFormatter
    d=read("results/38_held_gene_sensitivity/summary.csv")
    fig,ax=grid(2,2,"Gene-split sensitivity: fixed rules, one known pair, three partitions in both directions")
    rng=np.random.default_rng(0)
    names=["FGW\nproper","FGW\nreflected","Published\nSTalign","STalign\n+180°","STalign\nmirrored","STalign\n+800 µm"]
    shades=[BLUE,GRAY,GRAY,GREEN,GOLD,RED]
    for i,case in enumerate(CASES):
        g=d[d.case==case];before=g.median_tre_before_um.iloc[0]
        x=i+np.linspace(-.2,.2,len(g))
        moved=g.automatic.to_numpy(bool)
        ax[0].vlines(x[moved],g.median_tre_after_um[moved],before,color="#c9cfd6",lw=.7,zorder=1)
        ax[0].scatter(x[moved],g.median_tre_after_um[moved],color=BLUE,s=20,edgecolors="white",lw=.4,zorder=3,label="After an accepted move" if i==0 else None)
        ax[0].scatter(x[~moved],g.median_tre_after_um[~moved],facecolors="white",edgecolors=GRAY,s=18,lw=.9,zorder=3,label="Input kept" if i==1 else None)
        ax[0].plot([i-.3,i+.3],[before]*2,color="#3d4852",lw=1.6,zorder=2,label="Input placement" if i==0 else None)
    ax[0].set(xticks=range(6),xticklabels=names,yscale="log",ylabel="Median landmark error (µm)",ylim=(100,9000))
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    ax[0].tick_params(axis="x",labelsize=6)
    handles,labels=ax[0].get_legend_handles_labels();order=[labels.index(k) for k in ("Input placement","After an accepted move","Input kept")]
    ax[0].legend([handles[k] for k in order],[labels[k] for k in order],frameon=False,fontsize=6.5,loc="upper right",ncol=3,
                 columnspacing=.8,handletextpad=.3,bbox_to_anchor=(1,1.14),borderaxespad=0)
    title(ax[0],"a","Pose chosen with half of the genes, six runs per placement")
    a=d[d.automatic]
    for axis,before,after,label,head,letter in [(ax[1],"held_percentile_before","held_percentile_after","Percentile vs random locations\n(unused genes)","Unused genes support the accepted moves","b"),
                                               (ax[2],"held_cosine_before","held_cosine_after","Expression cosine similarity\n(unused genes)","The same moves by raw cosine similarity","c")]:
        for i,case in enumerate(CASES):
            g=a[a.case==case]
            if not len(g):continue
            j=rng.uniform(-.05,.05,len(g))
            for k,(_,r) in enumerate(g.iterrows()):
                axis.plot([j[k],1+j[k]],[r[before],r[after]],color=shades[i],alpha=.45,lw=.9,zorder=2)
            axis.scatter(j,g[before],facecolors="white",edgecolors=shades[i],s=16,lw=.9,zorder=3)
            axis.scatter(1+j,g[after],color=shades[i],s=18,edgecolors="white",lw=.4,zorder=4,label=f"{CLAB[i]} ({len(g)})")
        axis.set(xticks=[0,1],xticklabels=["Before","After"],xlim=(-.35,1.35),ylabel=label)
        title(axis,letter,head)
    ax[1].set_ylim(.3,1.02);ax[2].set_ylim(0,None)
    ax[1].legend(frameon=False,fontsize=6.3,loc="lower right",title=f"{len(a)} accepted moves, by input",title_fontsize=6.5,handletextpad=.2)
    ax[3].axis("off")
    save(fig,"Figure_6_held_genes")


def benchmark_details():
    for ds,num in [("dlpfc",4),("allen",5)]:
        d=read(LEG+f"13_eval_v0.4/{ds}.csv")
        methods=list(d.aligner.drop_duplicates());fig,ax=grid(2,3,f"Archived {ds.upper()} benchmark: all six methods and all section pairs",(9,6.8))
        for a,name,label,letter in zip(ax,methods,SIX,"abcdef"):
            g=d[d.aligner==name];x=np.arange(len(g))
            before=g.rel_quality_before if ds=="dlpfc" else g.error_before
            after=g.rel_quality_after if ds=="dlpfc" else g.error_after
            automatic=np.where(g.change.eq("gross"),after,before)
            a.plot(x,before,"o-",color=GRAY,ms=3,lw=.7,label="Input")
            a.plot(x,automatic,"s-",color=BLUE,ms=3,lw=.7,label="Automatic policy")
            if ds=="allen":a.set_yscale("log");a.axhline(500,color=RED,lw=.5,ls=":")
            else:a.axhline(.7,color=RED,lw=.5,ls=":")
            a.set(xlabel="Pair index",ylabel="Relative layer agreement" if ds=="dlpfc" else "Raw reference deviation (µm)")
            title(a,letter,f"{label}: n={len(g)}")
        ax[0].legend(frameon=False,fontsize=6)
        save(fig,f"Figure_S{num}_{ds}_methods")


def dataset_decisions():
    d=read(LEG+"18_calibration_v0.5/audits.csv");d=d[d.dataset.ne("mHypothalamus")]
    fig,ax=grid(2,3,"Development decisions separated by dataset; all 1,317 outputs")
    for a,ds,lab,letter in zip(ax[:5],DATASETS,DLABEL,"abcde"):
        g=d[d.dataset==ds];called=g.chirality.ne("unverifiable");wrong=called&((g.chirality=="as aligned")==g.mirrored)
        a.scatter(g.self_symmetry,abs(g.chirality_gap),c=np.where(wrong,RED,np.where(called,BLUE,GRAY)),s=10,alpha=.65)
        a.axhline(.1,color=RED,lw=.7,ls="--");a.set(xlabel="Self-symmetry",ylabel="Absolute handedness gap",ylim=(0,.45))
        title(a,letter,f"{lab}: {called.sum()} calls / {len(g)}, {wrong.sum()} discordant")
    rows=[]
    for ds in DATASETS:
        g=d[d.dataset==ds];m=g.change.eq("gross")
        b=np.where(g.truth_higher_is_better,g.truth_after>g.truth_before+.02,g.truth_after<g.truth_before-50)
        w=np.where(g.truth_higher_is_better,g.truth_after<g.truth_before-.02,g.truth_after>g.truth_before+50)
        rows.append([m.sum(),(m&b).sum(),(m&w).sum(),g.change.eq("fine").sum()])
    heat(ax[5],rows,DLABEL,["Accept","Better","Worse","Fine"],vmin=0,vmax=150,fmt=".0f");title(ax[5],"f","Separate decision denominators")
    save(fig,"Figure_S6_dataset_decisions")


def dataset_detection():
    d=read("results/37_reviewer_comparisons/detection.csv")
    methods=["alignqc","expr_sim","gene_corr","overlap","outline","consensus"]
    mat=d.pivot(index="dataset",columns="score",values="auroc").reindex(DATASETS)[methods]
    fig,ax=grid(1,2,"Detection depends on dataset and the reference endpoint",(9,4.3))
    im=heat(ax[0],mat,DLABEL,["AlignQC","Cosine","Gene r","Overlap","Outline","Consensus"],vmin=.4,vmax=1,fmt=".2f");title(ax[0],"a","Within-dataset AUROC, raw endpoint")
    n=read("results/34_baselines/naive/naive.csv");n=n[n.dataset.ne("mHypothalamus")]
    s=read("results/34_baselines/scores.csv");s=s[s.dataset.ne("mHypothalamus")]
    # Match by full identities, preserving graph and benchmark endpoint conventions.
    for t in (s,n):
        for col in ("A","B"):t[col]=t[col].astype(str)
    m=s.merge(n[["dataset","aligner","A","B","failed_before"]],on=["dataset","aligner","A","B"],validate="one_to_one")
    for method,c in [("alignqc",BLUE),("expr_sim",GRAY),("consensus",GOLD)]:
        x,y,_=roc_curve(m.failed_before,-m[method]);ax[1].plot(x,y,label={'alignqc':'AlignQC','expr_sim':'Cosine','consensus':'Consensus'}[method],color=c)
    ax[1].plot([0,1],[0,1],ls="--",color=GRAY,lw=.6);ax[1].set(xlabel="False-positive rate",ylabel="True-positive rate");ax[1].legend(frameon=False);title(ax[1],"b","Matched pooled outputs (descriptive)")
    save(fig,"Figure_S7_detection_by_dataset")


def threshold_details():
    b=read("results/37_reviewer_comparisons/budgets.csv")
    f=read("results/37_reviewer_comparisons/held_collection.csv")
    a=read(LEG+"18_calibration_v0.5/audits.csv");a=a[a.dataset.ne("mHypothalamus")]
    fig,ax=grid(2,2,"Intervention budgets and decision margins: retrospective sensitivity")
    for flag,c in [(False,GRAY),(True,GOLD)]:
        g=b[b.gross_only.eq(flag)].drop_duplicates('moved');lab="Cosine gross only" if flag else "Cosine all"
        ax[0].plot(g.moved,g.improved,color=c,label=lab);ax[1].plot(g.moved,g.worsened,color=c,label=lab)
    for x,y,aax in [(207,204,ax[0]),(207,2,ax[1]),(102,99,ax[0]),(102,2,ax[1])]:aax.scatter(x,y,color=BLUE,s=30,zorder=5)
    for j in (0,1):ax[j].set(xlabel="Accepted moves",ylabel="Improved outputs" if j==0 else "Worsened outputs");ax[j].legend(frameon=False,fontsize=6)
    title(ax[0],"a","Blue: combined and expression-triggered QC")
    title(ax[1],"b","Harm at matched intervention counts")
    margins=[.02,.05,.075,.1,.15,.2,.3];called=[];wrong=[];moves=[];improved=[];worsened=[]
    cand=a.change.isin(["gross","gross_uncertain"])&~a.mounting_prior_applied
    better=np.where(a.truth_higher_is_better,a.truth_after>a.truth_before+.02,a.truth_after<a.truth_before-50)
    worse=np.where(a.truth_higher_is_better,a.truth_after<a.truth_before-.02,a.truth_after>a.truth_before+50)
    for v in margins:
        c=abs(a.chirality_gap)>=v;called.append(c.sum());wrong.append((c&((a.chirality_gap>0)==a.mirrored)).sum())
        q=cand&(a.improvement>=v);moves.append(q.sum());improved.append((q&better).sum());worsened.append((q&worse).sum())
    ax[2].plot(margins,called,'o-',color=BLUE,label="Calls");ax[2].plot(margins,wrong,'o-',color=RED,label="Discordant")
    ax[2].set(xlabel="Handedness margin",ylabel="Outputs");ax[2].legend(frameon=False);title(ax[2],"c","Fixed candidate scores, 1,317 outputs")
    ax[3].plot(margins,improved,'o-',color=GREEN,label="Improved");ax[3].plot(margins,worsened,'o-',color=RED,label="Worsened")
    ax[3].set(xlabel="Acceptance margin",ylabel="Expression candidate outcomes");ax[3].legend(frameon=False);title(ax[3],"d","Candidates retained; search is not repeated")
    for j in (2,3):ax[j].axvline(.1,color=GRAY,ls="--",lw=.7)
    save(fig,"Figure_S8_budget_and_margins")


def all_section_traces():
    for ds,num in [("AllenMERFISH",9),("Zhuang-ABCA-1",10),("Zhuang-ABCA-3",11)]:
        d=legacy_sections(ds);fig,ax=grid(3,1,f"{ds}: every section under every archived reconstruction policy",(8,8))
        for a,alg,label,letter in zip(ax,ALG,ALABEL,"abc"):
            for p,c,lab in zip(POL,PCOL,PLAB):a.plot(d.idx,d[f"{alg}|{p}"],"o-",color=c,ms=2,lw=.8,label=lab)
            a.plot(d.idx,d.floor_um,ls="--",color="black",lw=.7,label="Best rigid fit")
            a.set(yscale="log",xlabel="Section index",ylabel="Reference deviation (µm)");title(a,letter,label)
        ax[0].legend(frameon=False,ncol=3,fontsize=6)
        save(fig,f"Figure_S{num}_{ds.replace('-','_')}_sections")


def recall_table(name):
    d=read(LEG+f"21b_regions_AllenMERFISH/markers_{name}.csv").set_index("Unnamed: 0")
    def genes(s):return set(v.strip() for v in s.split(',')) if isinstance(s,str) else set()
    out=pd.DataFrame(index=d.index)
    for col in d.columns:
        out[col]=[len(genes(a)&genes(b))/len(genes(a)) if genes(a) else np.nan for a,b in zip(d.truth,d[col])]
    return out


def marker_details():
    d=recall_table("division");cols=[f"{a}|{p}" for a in ALG for p in POL]
    fig,ax=grid(1,1,"All 23 Allen divisions: reference top-10 marker recovery",(9,8))
    labels=[f"{a}\n{p}" for a in ["PASTE","FGW","PASTE2"] for p in ["chain","QC chain","graph","QC graph"]]
    im=heat(ax[0],d[cols],d.index,labels,vmin=0,vmax=1,fmt=".1f",fs=6)
    fig.colorbar(im,ax=ax[0],shrink=.6,label="Reference marker recall")
    save(fig,"Figure_S12_all_division_markers")
    d=recall_table("structure");g=read(LEG+"21_bio_AllenMERFISH/genes.csv")
    fig,ax=grid(2,3,"Fine structures and all measured genes: reconstruction sensitivity",(9,6.5))
    for i,(alg,lab) in enumerate(zip(ALG,ALABEL)):
        raw=d[f"{alg}|chain_raw"];qc=d[f"{alg}|graph_qc"]
        ax[i].scatter(raw,qc,s=9,alpha=.6,color=BLUE);ax[i].plot([0,1],[0,1],color=GRAY,ls="--",lw=.7)
        ax[i].set(xlabel="Raw-chain marker recall",ylabel="QC-graph marker recall",xlim=(-.03,1.03),ylim=(-.03,1.03));title(ax[i],string.ascii_lowercase[i],f"{lab}: all {len(d)} structures")
        a=ax[3+i];a.scatter(g[f"{alg}|chain_raw"],g[f"{alg}|graph_qc"],s=7,alpha=.5,color=GREEN)
        lo=min(a.get_xlim()[0],a.get_ylim()[0]);hi=max(a.get_xlim()[1],a.get_ylim()[1]);a.plot([lo,hi],[lo,hi],color=GRAY,ls="--",lw=.7)
        a.set(xlabel="Raw-chain cross-section Moran I",ylabel="QC-graph cross-section Moran I");title(a,string.ascii_lowercase[3+i],f"{lab}: all {len(g)} genes")
    save(fig,"Figure_S13_structures_and_genes")


def fly_details():
    p=read(LEG+"17_flysta3d_v0.4/pairs.csv");c=read(LEG+"17_flysta3d_v0.4/control.csv")
    fig,ax=grid(2,2,"Flysta3D: all 29 embryos and all 12 selected correction controls",(9,8))
    m=pd.crosstab(p.embryo,p.change).reindex(columns=["none","fine","gross_uncertain","gross"],fill_value=0).sort_index()
    left=np.zeros(len(m))
    for col,color in zip(m.columns,[GRAY,GOLD,RED,BLUE]):ax[0].barh(range(len(m)),m[col],left=left,color=color,label=col);left+=m[col]
    ax[0].set(yticks=range(len(m)),yticklabels=[s.split('_')[0] for s in m.index],xlabel="Consecutive pairs");ax[0].tick_params(axis='y',labelsize=5.5);ax[0].legend(frameon=False,fontsize=5.5);title(ax[0],"a","All analysed embryos; descriptive counts")
    x=np.arange(len(c));labels=[f"{r.embryo.split('_')[0]} / {int(r.z_A)}" for r in c.itertuples()]
    for col,color,lab in [("published",GRAY,"Published"),("alignqc",BLUE,"Corrected"),("random_mean",GOLD,"Random mean")]:ax[1].plot(c[col],x,"o",color=color,ms=4,label=lab)
    ax[1].set(yticks=x,yticklabels=labels,xlabel="Tissue-label agreement");ax[1].legend(frameon=False,fontsize=6);title(ax[1],"b","Every selected pair and random control")
    for change,color in zip(["none","fine","gross_uncertain","gross"],[GRAY,GOLD,RED,BLUE]):
        g=p[p.change==change];ax[2].scatter(g.pair_score,g.tissue_agree_published,s=8,color=color,alpha=.5,label=change)
    ax[2].set(xlabel="Pair score",ylabel="Published tissue agreement");title(ax[2],"c","All 512 pairs; tissue labels are proxies")
    q=read(LEG+"21c_flysta_bio/pairs.csv");counts=q.model.value_counts()
    ax[3].bar(counts.index,counts.values,color=[BLUE,GOLD,GRAY][:len(counts)])
    ax[3].set(ylabel="Selected cases");title(ax[3],"d","Propagation model in downstream follow-up")
    save(fig,"Figure_S14_all_flysta_cases")
    files=sorted((ROOT/LEG/"21c_flysta_bio").glob("genes_*.csv"))
    assert len(files)==9
    fig,ax=grid(3,3,"Gene continuity in every selected Flysta3D embryo",(9,8.5))
    for a,file,letter in zip(ax,files,string.ascii_lowercase):
        g=pd.read_csv(file);a.scatter(g.r_published,g.r_corrected,s=5,alpha=.45,color=BLUE)
        lo=min(g.r_published.min(),g.r_corrected.min());hi=max(g.r_published.max(),g.r_corrected.max())
        a.plot([lo,hi],[lo,hi],ls="--",color=GRAY,lw=.6);a.set(xlabel="Published gene correlation",ylabel="Corrected gene correlation")
        title(a,letter,file.name.removeprefix('genes_').split('_')[0]+f": {len(g)} genes")
    save(fig,"Figure_S15_flysta_gene_continuity")


def openst_details():
    d=read("results/36_openst/pairs.csv");x=np.arange(len(d))
    fig,ax=grid(2,2,"Open-ST: every consecutive pair in the published lymph-node reconstruction")
    for col,color,lab in [("pair_score",BLUE,"Pair score"),("current_score",GREEN,"Pose score")]:ax[0].plot(x,d[col],"o-",color=color,ms=3,label=lab)
    ax[0].set(xlabel="Pair index",ylabel="Score",ylim=(0,1));ax[0].legend(frameon=False);title(ax[0],"a","18 pairs, no automatic gross correction")
    ax[1].plot(x,d.chirality_gap.abs(),"o-",color=BLUE);ax[1].axhline(.1,color=RED,ls="--",lw=.7);ax[1].set(xlabel="Pair index",ylabel="Absolute handedness gap");title(ax[1],"b","Handedness evidence is reported separately")
    ax[2].plot(x,d.improvement,"o-",color=GOLD);ax[2].axhline(.1,color=RED,ls="--",lw=.7);ax[2].set(xlabel="Pair index",ylabel="Candidate gain");title(ax[2],"c","Candidates remain below acceptance margin")
    ax[3].plot(x,d.agree_published,"o-",color=GRAY,label="Published")
    ax[3].plot(x,d.agree_corrected,"x--",color=GOLD,label="Candidate, not adopted")
    ax[3].set(xlabel="Pair index",ylabel="Cell-type agreement");ax[3].legend(frameon=False,fontsize=6);title(ax[3],"d","Withholding avoids the harmful candidate")
    save(fig,"Figure_S16_openst_all_pairs")


def negative_controls():
    d=read("results/27_development_controls_151673_v0.6.0.dev0_full_svd.csv")
    v=read("results/30_vizgen_external_v0.6_fixed/summary.csv");v=v[v.negative_control]
    fig,ax=grid(2,2,"Explicit abstention controls and planted development errors",(9,7))
    for a,g,letter in [(ax[0],d,"a"),(ax[1],v,"b")]:
        for offset,col,c in [(-.15,"current_score",GRAY),(.15,"selected_score",BLUE)]:a.barh(np.arange(len(g))+offset,g[col],.28,color=c,label=col.replace('_',' '))
        labels=g.case.str.replace('_',' ')
        if letter=='a':labels=labels+np.where(g.case.eq('shuffled_expression'),' '+g.seed.astype(str),'')
        a.set(yticks=range(len(g)),yticklabels=labels,xlabel="Pose score",xlim=(0,1));a.legend(frameon=False,fontsize=6);title(a,letter,"Development controls" if letter=="a" else "Seven external negative controls")
    good=d[~d.negative_control];ax[2].plot(range(len(good)),good.error_before,"o-",color=GRAY,label="Input")
    ax[2].plot(range(len(good)),good.error_after_automatic_policy,"o-",color=BLUE,label="Automatic policy")
    ax[2].set(xticks=range(len(good)),xticklabels=good.case.str.replace('_','\n'),ylabel="Median displacement (normalized units)");ax[2].legend(frameon=False,fontsize=6);title(ax[2],"c","Units are scaled spacing, not micrometres")
    ax[3].axis('off');lines=[f"{r.case.replace('_',' ')}: {r.reason if pd.notna(r.reason) else r.change}" for r in v.itertuples()]
    ax[3].text(.02,.95,"\n".join(lines),va='top',fontsize=8,linespacing=1.8)
    title(ax[3],"d","No automatic move in any negative control")
    assert not v.automatic_expression.any() and not v.automatic_conditional_prior.any()
    save(fig,"Figure_S17_negative_controls")


def vizgen_spatial():
    s=read("results/30_vizgen_external_v0.6_fixed/summary.csv").set_index('case')
    raw=ROOT/'data/STalign_Vizgen/raw'
    pa,pb=[np.asarray(np.load(raw/f'Merfish_S2_R{r}_points.npy',allow_pickle=True).item()['all'],float) for r in (2,3)]
    cells=pd.read_csv(raw/'STalign_S2R3_to_S2R2.csv.gz',usecols=['center_x','center_y','STalign_x','STalign_y'])
    pub=LinearNDInterpolator(cells[['center_x','center_y']],cells[['STalign_x','STalign_y']])(pb)
    with np.load(ROOT/'results/30_vizgen_external_v0.6_fixed/placements/published_stalign_identity.npz') as z:
        published_bins=z['aligned_before'].copy()
    def fit(x,y):
        U,_,Vt=np.linalg.svd(np.einsum('ni,nj->ij',x-x.mean(0),y-y.mean(0)))
        R=Vt.T@U.T;return R,y.mean(0)-x.mean(0)@R.T
    for cases,num in [(CASES[:3],18),(CASES[3:],19)]:
        fig,ax=grid(3,3,"Vizgen: reference grey, moving blue; paired manual landmarks linked",(8.5,8.5))
        for i,case in enumerate(cases):
            z=np.load(ROOT/f"results/30_vizgen_external_v0.6_fixed/placements/{case}.npz")
            R,t=fit(z['native_b'] if case.startswith('fgw_') else published_bins,z['aligned_before'])
            before=(pb if case.startswith('fgw_') else pub)@R.T+t
            landmarks=[before,before@z['R_expression'].T+z['t_expression'],before@z['R_conditional'].T+z['t_conditional']]
            coords=[z['native_a'],z['aligned_before'],z['aligned_expression'],z['aligned_conditional_prior']]
            allxy=np.vstack(coords);lo=allxy.min(0)-300;hi=allxy.max(0)+300
            for j,(key,metric,label) in enumerate([('aligned_before','median_tre_before_um','Input'),('aligned_expression','median_tre_expression_um','Expression'),('aligned_conditional_prior','median_tre_conditional_prior_um','Conditional prior')]):
                a=ax[3*i+j];a.scatter(z['native_a'][:,0],z['native_a'][:,1],s=.3,color='#c6c9cb',rasterized=True)
                a.scatter(z[key][:,0],z[key][:,1],s=.3,color=BLUE,alpha=.45,rasterized=True)
                lm=landmarks[j];assert np.isclose(np.median(np.linalg.norm(lm-pa,axis=1)),s.loc[case,metric],atol=1e-5)
                for p,q in zip(pa,lm):a.plot([p[0],q[0]],[p[1],q[1]],color='#555555',lw=.5,alpha=.65)
                a.scatter(pa[:,0],pa[:,1],s=14,facecolors='none',edgecolors=RED,lw=.7)
                a.scatter(lm[:,0],lm[:,1],s=12,color='black',marker='x',lw=.6)
                a.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xticks=[],yticks=[])
                a.plot([lo[0]+300,lo[0]+2300],[lo[1]+350]*2,color='black',lw=1);a.text(lo[0]+300,lo[1]+450,'2 mm',fontsize=6)
                title(a,string.ascii_lowercase[3*i+j],f"{CLAB[CASES.index(case)]}\n{label}: TRE {s.loc[case,metric]:.0f} µm")
            z.close()
        save(fig,f"Figure_S{num}_vizgen_spatial")


def native_details():
    raw=read("results/30_vizgen_native_stalign_rawdensity_v0.6/summary.csv")
    unit=read("results/30_vizgen_native_stalign_v0.6/summary.csv")
    pts=read("results/30_vizgen_native_stalign_rawdensity_v0.6/landmark_errors.csv")
    fig,ax=grid(2,2,"Native STalign: all eight starts and the input-scaling sensitivity",(8.5,6.5))
    x=np.arange(8);labs=raw.case.str[-3:]
    ax[0].plot(x,raw.median_tre_before_um,'o-',color=GRAY,label='Input');ax[0].plot(x,raw.median_tre_expression_um,'s-',color=BLUE,label='Expression policy')
    ax[0].set(xticks=x,xticklabels=labs,yscale='log',xlabel='Initial rotation (degrees)',ylabel='Median landmark TRE (µm)');ax[0].legend(frameon=False,fontsize=6);title(ax[0],'a','Raw-density inputs; residual errors retained')
    for i,case in enumerate(raw.case):
        g=pts[pts.case.eq(case)];ax[1].scatter(np.full(len(g),i),g.tre_expression_um,s=8,color=BLUE,alpha=.5)
    ax[1].set(xticks=x,xticklabels=labs,yscale='log',xlabel='Initial rotation (degrees)',ylabel='Individual landmark TRE after policy (µm)');title(ax[1],'b','Every landmark, not independent animals')
    for d,color,label in [(raw,BLUE,'Raw density (primary)'),(unit,GOLD,'Unit maximum (sensitivity)')]:
        ax[2].scatter(d.mean_native_matching_probability,d.median_tre_before_um,color=color,s=23,label=label)
    ax[2].set(xlabel='Native matching score',ylabel='Median landmark TRE (µm)');ax[2].legend(frameon=False,fontsize=6);title(ax[2],'c','Scaling changes the native-score relation')
    cols=['mean_native_matching_probability','mean_expression_cosine','current_score'];vals=[]
    for d in [raw,unit]:vals.append([spearmanr(d[col],-d.median_tre_before_um).statistic for col in cols])
    heat(ax[3],vals,['Raw density','Unit maximum'],['Native WM','Cosine','Pose score'],vmin=-1,vmax=1,cmap='RdBu',fmt='.2f');title(ax[3],'d','Descriptive correlations with negative TRE')
    save(fig,'Figure_S20_native_stalign')


def holdout_details():
    d=read('results/26_ablation_Zhuang-ABCA-2_v0.6/edges.csv')
    fig,ax=grid(2,3,'ABCA-2: every edge and its section separation, fixed v0.6 rules',(9,6))
    for i,fit in enumerate(['fgw_correct','fgw_o2']):
        g=d[d.aligner.eq(fit)]
        for j,col in enumerate(['deviation_raw_um','deviation_combined_um']):
            m=np.full((54,54),np.nan)
            for r in g.itertuples():m[r.i,r.j]=np.log10(max(getattr(r,col),1.))
            im=ax[3*i+j].imshow(np.ma.masked_invalid(m),vmin=1.5,vmax=4,cmap='viridis',origin='lower',aspect='equal')
            ax[3*i+j].set(xlabel='Moving section index',ylabel='Reference section index');title(ax[3*i+j],string.ascii_lowercase[3*i+j],('Proper' if i==0 else 'Reflection')+': '+('input' if j==0 else 'automatic policy'))
            fig.colorbar(im,ax=ax[3*i+j],shrink=.6,label='Log10 deviation (µm)')
        a=ax[3*i+2];a.scatter(g.section_separation_um,g.deviation_raw_um-g.deviation_combined_um,c=np.where(g.automatic_correction,BLUE,GRAY),s=10,alpha=.65)
        a.axhline(0,color=GRAY,ls='--',lw=.6);a.set(xlabel='Registered section separation (µm)',ylabel='Reduction in reference deviation (µm)');title(a,string.ascii_lowercase[3*i+2],'Accepted and retained pairs are both shown')
    save(fig,'Figure_S21_holdout_edges')
    fig,ax=grid(3,2,'Every held-out section: matched graphs, reference floor and anchor sensitivity',(9,9))
    choices=[('Zhuang-ABCA-2','fgw_correct'),('Zhuang-ABCA-2','fgw_o2'),('Zhuang-ABCA-4','fgw_correct')]
    pol=['chain_raw','raw_uniform','combined_uniform','combined_weighted','combined_weighted_alternatives'];cols=[GRAY,GOLD,BLUE,GREEN,RED]
    for i,(ds,fit) in enumerate(choices):
        g=read(f'results/26_ablation_{ds}_v0.6/sections.csv');g=g[g.aligner.eq(fit)].copy()
        if 'is_anchor' not in g:
            # The earlier three-section export predates this column; step 26 uses N//2.
            assert ds=='Zhuang-ABCA-4' and sorted(g.idx.unique())==[0,1,2]
            g['is_anchor']=g.idx.eq(1)
        for p,c in zip(pol,cols):
            r=g[g.policy.eq(p)];ax[2*i].plot(r.idx,r.reference_deviation_um,'o-',ms=2,lw=.8,color=c,label=p.replace('_',' '))
        r=g[g.policy.eq('combined_uniform')];ax[2*i].plot(r.idx,r.rigid_floor_um,color='black',ls='--',lw=.7,label='Rigid floor')
        ax[2*i].set(xlabel='Section index',ylabel='Reference deviation (µm)',yscale='log');title(ax[2*i],string.ascii_lowercase[2*i],ds.replace('Zhuang-','')+' / '+('proper' if fit=='fgw_correct' else 'reflection'))
        stats=[]
        for p in pol:
            r=g[g.policy.eq(p)];stats.append([r.reference_deviation_um.mean(),r.loc[~r.is_anchor,'reference_deviation_um'].mean()])
        heat(ax[2*i+1],stats,[p.replace('combined_','QC ').replace('_',' ') for p in pol],['With anchor','Without anchor'],vmin=0,vmax=np.max(stats),fmt='.0f');title(ax[2*i+1],string.ascii_lowercase[2*i+1],'Mean deviation: anchor included / excluded')
    ax[0].legend(frameon=False,fontsize=5.5,ncol=2)
    save(fig,'Figure_S22_holdout_sections')


def hypothalamus():
    d=legacy_sections('mHypothalamus');s=read('results/26_ablation_mHypothalamus_135genes_800_v0.6/summary.csv')
    fig,ax=grid(2,2,'Hypothalamus technical comparison: separately centred layouts, not anatomical truth')
    for a,alg,lab,letter in zip(ax[:3],ALG,ALABEL,'abc'):
        for p,c,label in zip(POL,PCOL,PLAB):a.plot(d.idx,d[f'{alg}|{p}']/7.954,'o-',ms=2,color=c,label=label,lw=.8)
        a.set_yscale('symlog',linthresh=1);a.set(xlabel='Section index',ylabel='Deviation from centred layout (µm)');title(a,letter,'Archived '+lab)
    ax[0].legend(frameon=False,fontsize=5.5)
    pol=['chain_raw','raw_uniform','combined_uniform','combined_weighted','combined_weighted_alternatives']
    m=s.pivot(index='policy',columns='aligner',values='mean_reference_deviation_um').reindex(pol)
    heat(ax[3],m,[p.replace('_',' ') for p in pol],['Proper','Reflection'],vmin=0,vmax=m.max().max(),fmt='.0f');title(ax[3],'d','Fixed v0.6: technical layout deviation')
    save(fig,'Figure_S23_hypothalamus_layout')


def runtime_details():
    v=read('results/35_robustness/variants.csv');r=read('results/35_robustness/runtime.csv')
    fig,ax=grid(1,2,'Archived parameter sensitivity by dataset and recorded CPU runtime',(9,5.5))
    cols=[c for c in v if c.startswith('auroc|')]
    im=heat(ax[0],v[cols],v.variant,[c.split('|')[1].replace('AllenMERFISH','Allen graph') for c in cols],vmin=.7,vmax=1,fmt='.3f');title(ax[0],'a','All recorded parameter settings')
    ax[1].barh(range(len(r)),r.confidence_s,color=BLUE,label='Spot evidence')
    ax[1].barh(range(len(r)),r.audit_s,left=r.confidence_s,color=GREEN,label='Pose audit')
    ax[1].set(yticks=range(len(r)),yticklabels=r.dataset,xlabel='Median CPU seconds per pair');ax[1].legend(frameon=False)
    for i,row in enumerate(r.itertuples()):ax[1].text(row.confidence_s+row.audit_s+.2,i,f'{row.spots_median:.0f} spots',va='center',fontsize=6)
    ax[1].set_xlim(0,14);title(ax[1],'b','Measured input sizes; no scaling extrapolation')
    save(fig,'Figure_S24_runtime_sensitivity')


def gene_split_details():
    d=read('results/38_held_gene_sensitivity/summary.csv');p=read('results/38_held_gene_sensitivity/landmark_errors.csv')
    fig,ax=grid(2,3,'Gene-split sensitivity: every partition, placement and landmark',(9,6.5))
    for a,case,lab,letter in zip(ax,CASES,CLAB,'abcdef'):
        g=p[p.case.eq(case)]
        for (seed,half),h in g.groupby(['split_seed','training_half']):
            x=seed*2+half;a.scatter(np.full(len(h),x),h.tre_after_um,s=6,color=BLUE,alpha=.45)
        a.set(xticks=range(6),xticklabels=['0A','0B','1A','1B','2A','2B'],yscale='log',xlabel='Seed / training half',ylabel='Landmark TRE after policy (µm)');title(a,letter,lab)
    save(fig,'Figure_S25_held_gene_details')


def coverage():
    fig,ax=grid(1,1,'Evidence coverage and the biological sampling units',(9,6.8));ax=ax[0];ax.axis('off')
    rows=[['DLPFC Visium','3 donors / 12 sections','72 outputs','Layers; oracle','Development'],
          ['Allen MERFISH','1 animal / 50 graph sections','66 outputs + 432 edges; v0.6: 144','CCF; brain regions','Development; v0.6 biology'],
          ['ABCA-1','1 animal / 66 sections','576 edges','Registered CCF','Development'],
          ['ABCA-3','1 animal / 21 sections','171 edges','Registered CCF','Development'],
          ['Vizgen S2R2/S2R3','1 cross-animal pair','13 landmarks; 8 native starts','Manual landmarks','Fixed v0.6'],
          ['ABCA-2','1 animal / 54 of 66 sections','156 pairs per fit','Registered CCF','v0.6; frozen CRC transfer'],
          ['ABCA-4','1 animal / 3 sections','3 pairs per fit','Registered CCF','Fixed v0.6'],
          ['Flysta3D','29 embryos; v0.6: selected 9','512 pairs; 12 selected candidates','Tissue / gene proxies','Archive; v0.6 biology'],
          ['Open-ST lymph node','1 published series / 19 sections','18 consecutive pairs','Cell-type proxy','Archived application'],
          ['Xenium breast cancer','2 sections','6 aligner outputs','Expression / consensus','Descriptive'],
          ['Mouse hypothalamus','1 source animal / 12 sections','90 archived comparisons','Centred layouts only','Excluded from accuracy'],
          ['Gene-split follow-up','Same Vizgen pair','36 repeated evaluations','Disjoint genes + landmarks','Sensitivity, not new cohort']]
    table=ax.table(cellText=rows,colLabels=['Data','Biological sampling','Analysis outputs','Reference information','Role'],loc='center',cellLoc='left',colWidths=[.19,.23,.25,.20,.20])
    table.auto_set_font_size(False);table.set_fontsize(7);table.scale(1,2.35)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#dddddd')
        if r==0:cell.set_facecolor('#e8eff5');cell.set_text_props(weight='bold')
        elif r in (5,6,7):cell.set_facecolor('#edf5f0')
    save(fig,'Figure_S26_evidence_coverage')


def planted_components():
    order=['rot5','rot15','rot45','rot90','rot180','mirror','shift200','shift500','tear0','tear1','tear2']
    fig,ax=grid(2,2,'Planted-error stress tests: component scores, tissue context and input aligner',(9,7))
    names=['02_paste','02b_fgw','02c_paste2']
    for i,(folder,label) in enumerate(zip(names,ALABEL)):
        d=read(LEG+f'03_benchmark_v0.2/{folder}/spot_auroc.csv')
        d=d[d.label.eq('geometric')]
        m=d.groupby(['condition','type']).auroc_combined.median().unstack().reindex(order)
        heat(ax[i],m,order,[c.replace('adjacent_10um','Adjacent').replace('distant_300um','300 µm').replace('cross_donor','Cross donor') for c in m.columns],vmin=.4,vmax=1,fmt='.2f')
        title(ax[i],string.ascii_lowercase[i],f'DLPFC from {label} inputs')
    d=read(LEG+'08_allen_benchmark_v0.2/simulated.csv')
    cols=['auroc_conf_sm','auroc_local_rank','auroc_combined'];m=d.groupby('condition')[cols].median().reindex(order)
    heat(ax[3],m,order,['Global','Local','Combined'],vmin=.4,vmax=1,fmt='.2f');title(ax[3],'d','Allen: component sensitivity differs')
    save(fig,'Figure_S27_planted_components')


def dlpfc_sampling():
    d=read(LEG+'13_eval_v0.4/dlpfc.csv');s=read(LEG+'01_data/dlpfc_summary.csv')
    fig,ax=grid(2,2,'DLPFC sampling context: donors, section distance and annotation availability')
    for i,(typ,label) in enumerate([('adjacent_10um','Adjacent, 10 µm'),('distant_300um','Separated by 300 µm'),('cross_donor','Different donors')]):
        g=d[d.type.eq(typ)];ax[i].scatter(g.pair_score,g.rel_quality_before,s=18,color=BLUE,alpha=.7)
        ax[i].axhline(.7,color=RED,ls=':',lw=.7);ax[i].set(xlabel='Pair score',ylabel='Relative layer agreement',xlim=(.4,1),ylim=(0,1.1))
        title(ax[i],string.ascii_lowercase[i],f'{label}: {len(g)} method outputs')
    x=np.arange(len(s));ax[3].bar(x,s.n_spots,color=GRAY,label='All spots');ax[3].bar(x,s.n_labelled,color=BLUE,label='Layer-labelled spots')
    ax[3].set(xticks=x,xticklabels=s['sample'].astype(str).str[-3:],ylabel='Spots',xlabel='Section ID suffix');ax[3].legend(frameon=False,fontsize=6)
    title(ax[3],'d',f'{s.donor.nunique()} donors, {len(s)} sections; metadata retained')
    save(fig,'Figure_S28_dlpfc_sampling')


if __name__=='__main__':
    for function in [main_reconstruction,main_biology,main_fly,main_xenium,main_fairness,main_gene_holdout,
                     benchmark_details,dataset_decisions,dataset_detection,threshold_details,all_section_traces,
                     marker_details,fly_details,openst_details,negative_controls,vizgen_spatial,native_details,
                     holdout_details,hypothalamus,runtime_details,gene_split_details,coverage,planted_components,dlpfc_sampling]:
        function();print(function.__name__,flush=True)
