"""Plot current-version biological readouts and every retained sensitivity result."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

A = ROOT / "results/41_allen_biology_v06"
F = ROOT / "results/42_flysta_biology_v06"
POLICIES = ["chain_raw","raw_uniform","geometry_uniform","mounting_uniform","expression_uniform",
            "combined_uniform","combined_weighted","combined_weighted_alternatives"]
LABELS = ["Raw chain","Raw graph","Geometry","Mounting","Expression QC","Combined QC","Weighted QC","QC + alternatives"]


def paired(ax, table, before, after, color):
    for row in table.itertuples():
        ax.plot([0,1],[getattr(row,before),getattr(row,after)],"o-",color=color,alpha=.65,ms=3,lw=.7)
    ax.set(xticks=[0,1],xticklabels=["Published","v0.6"],xlim=(-.2,1.2))


def build():
    metrics = pd.read_csv(A/"metrics.csv")
    regions = pd.read_csv(A/"regions.csv")
    markers = pd.read_csv(A/"markers.csv")
    sections = pd.read_csv(A/"sections.csv")
    embryos = pd.read_csv(F/"embryos.csv")
    genes = pd.read_csv(F/"genes.csv")
    tissue = pd.read_csv(F/"tissue_genes.csv")
    assert embryos.groupby("branch").size().to_dict()=={"all_genes":9,"held_genes":9}
    assert set(metrics.loc[metrics.aligner.eq("fgw_correct"),"policy"])==set(POLICIES)
    fixed = metrics[metrics.aligner.eq("fgw_correct")].set_index("policy")
    shown = ["chain_raw","raw_uniform","expression_uniform"]
    fig, ax = plt.subplots(3,2,figsize=(7.1,7.3))
    for a, suffix, caption in [(ax[0,0],"accuracy","Atlas assignment agreement"),
                               (ax[0,1],"marker_recall","Reference top-10 marker recovery")]:
        for level,offset,color in [("division",-.16,BLUE),("structure",.16,GOLD)]:
            values=fixed.loc[shown,f"{level}_{suffix}"].to_numpy()*100
            a.barh(np.arange(3)+offset,values,height=.28,color=color,label=level.title())
            for i,v in enumerate(values):a.text(v+.8,i+offset,f"{v:.1f}",va="center",fontsize=6.5)
        a.set(yticks=range(3),yticklabels=["Raw chain","Raw graph","Expression QC graph"],xlim=(0,100),ylim=(2.5,-.5),xlabel="Percent")
        title(a,"a" if suffix=="accuracy" else "b",caption)
    pal=markers[markers.level.eq("division")&markers.region.eq("PAL")]
    ref=pal[pal.aligner.eq("reference")&pal.policy.eq("registered")].sort_values("rank").gene.tolist()
    pal=pal[pal.aligner.eq("fgw_correct")]
    rank=np.full((len(ref),len(shown)),np.nan)
    for j,policy in enumerate(shown):
        lookup=pal[pal.policy.eq(policy)].set_index("gene")["rank"]
        for i,gene in enumerate(ref):
            if gene in lookup:rank[i,j]=lookup[gene]
    found=np.isfinite(rank)
    for j in range(len(shown)):
        for i in range(len(ref)):
            if found[i,j]:ax[1,0].scatter(j,i,s=34,color=GREEN,zorder=3)
            else:ax[1,0].scatter(j,i,s=34,facecolors="white",edgecolors="#B8C0CA",lw=1.0,zorder=3)
        ax[1,0].text(j,len(ref)+.35,f"{int(found[:,j].sum())}/{len(ref)}",ha="center",va="center",fontsize=8,weight="bold",
                     color=GREEN if found[:,j].all() else "#55657A")
    ax[1,0].set(yticks=range(len(ref)),yticklabels=ref,xticks=range(3),xticklabels=["Raw\nchain","Raw\ngraph","Expression\nQC graph"],
                xlim=(-.6,2.6),ylim=(len(ref)+1.1,-.7))
    ax[1,0].tick_params(axis="y",labelsize=5.8,length=0);ax[1,0].tick_params(axis="x",length=0)
    for side in ("left","bottom"):ax[1,0].spines[side].set_visible(False)
    title(ax[1,0],"c","Ten reference pallidum markers: recovered (filled) or absent")
    allgenes=embryos[embryos.branch.eq("all_genes")]
    held=embryos[embryos.branch.eq("held_genes")]
    paired(ax[1,1],allgenes,"tissue_agree_affected_pub","tissue_agree_affected_cor",BLUE)
    ax[1,1].set(ylabel="Tissue-label agreement",ylim=(0,1))
    title(ax[1,1],"d","Nine selected embryos: fixed pair neighbourhoods")
    paired(ax[2,0],allgenes,"median_gene_r_pub","median_gene_r_cor",BLUE)
    ax[2,0].set(ylabel="Median gene continuity")
    title(ax[2,0],"e","Full-gene scoring: nine embryo readouts")
    paired(ax[2,1],held,"median_gene_r_pub","median_gene_r_cor",GREEN)
    ax[2,1].set(ylabel="Median held-gene continuity")
    title(ax[2,1],"f","Half-gene scoring: evaluate unused genes")
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.54,.965),ncol=2,frameon=False,fontsize=7)
    fig.suptitle("Fixed v0.6 biological readouts   One Allen animal and nine selected embryos",fontsize=9.5,y=.995)
    fig.subplots_adjust(left=.19,right=.98,bottom=.06,top=.87,wspace=.92,hspace=.87)
    save(fig,"Figure_15_biology_v06")

    fig,ax=plt.subplots(3,2,figsize=(7.1,8.6),gridspec_kw={"height_ratios":[1.6,1,1.1]})
    for col,level in enumerate(("division","structure")):
        r=regions[regions.aligner.eq("fgw_correct")&regions.level.eq(level)]
        pivot=r.pivot(index="region",columns="policy",values="marker_recall").reindex(columns=POLICIES)
        if level=="division":
            im=ax[0,col].imshow(pivot,aspect="auto",vmin=0,vmax=1,cmap="Blues")
            ax[0,col].set(yticks=range(len(pivot)),yticklabels=pivot.index,xticks=range(8),xticklabels=LABELS)
            ax[0,col].tick_params(axis="x",rotation=75,labelsize=5.5)
            ax[0,col].tick_params(axis="y",labelsize=5)
            cb=fig.colorbar(im,cax=ax[0,col].inset_axes([1.02,0,.035,1]),ticks=[0,.5,1])
            cb.ax.tick_params(labelsize=5)
            cb.set_label("Marker recall",fontsize=6)
        else:
            ax[0,col].scatter(pivot.raw_uniform,pivot.expression_uniform,s=11,color=BLUE,alpha=.55)
            ax[0,col].plot([0,1],[0,1],"--",color=GRAY,lw=.6)
            ax[0,col].set(xlabel="Raw graph marker recall",ylabel="Expression QC marker recall",xlim=(-.04,1.04),ylim=(-.04,1.04))
        title(ax[0,col],"ab"[col],f"All {len(pivot)} {level}s")
        for policy,color in [("chain_raw",GRAY),("raw_uniform",GOLD),("expression_uniform",BLUE),("combined_weighted",GREEN)]:
            g=sections[sections.aligner.eq("fgw_correct")&sections.level.eq(level)&sections.policy.eq(policy)]
            ax[1,col].plot(np.arange(len(g)),g.accuracy,color=color,lw=.8,label=LABELS[POLICIES.index(policy)])
        ax[1,col].set(xlabel="Section index (all 50 retained)",ylabel="Atlas assignment agreement",ylim=(0,1))
        ax[1,col].legend(frameon=False,fontsize=5.5,loc="upper left",bbox_to_anchor=(0,-.42),ncol=2)
        title(ax[1,col],"cd"[col],f"Every section: {level} assignments")
        for suffix,offset,color,label in [("accuracy",-.15,BLUE,"Assignments"),("marker_recall",.15,GOLD,"Markers")]:
            ax[2,col].barh(np.arange(8)+offset,fixed.loc[POLICIES,f"{level}_{suffix}"],height=.27,color=color,label=label)
        ax[2,col].set(yticks=range(8),yticklabels=LABELS,xlim=(0,1),ylim=(7.6,-.6),xlabel="Agreement / recall")
        ax[2,col].tick_params(axis="y",labelsize=5.5)
        title(ax[2,col],"ef"[col],f"All matched policies: {level}")
        ax[2,col].legend(frameon=False,fontsize=5.5,loc="upper center",bbox_to_anchor=(.5,-.28),ncol=2)
    fig.suptitle("Allen v0.6   All regions, sections and graph policies",fontsize=10,y=.995)
    fig.subplots_adjust(left=.14,right=.98,top=.93,bottom=.12,hspace=1.15,wspace=.8)
    save(fig,"Figure_S33_allen_biology_v06")

    fig,ax=plt.subplots(3,3,figsize=(7.1,6.4))
    for i,(embryo,g) in enumerate(genes.groupby("embryo")):
        a=ax.flat[i]
        for branch,color,label in [("all_genes",BLUE,"Full genes"),("held_genes",GREEN,"Held genes")]:
            h=g[g.branch.eq(branch)]
            a.scatter(h.r_published,h.r_corrected,s=3,alpha=.4,color=color,marker="o" if branch=="all_genes" else "^",label=f"{label}: {len(h)}")
        bounds=[min(g.r_published.min(),g.r_corrected.min())-.02,max(g.r_published.max(),g.r_corrected.max())+.02]
        a.plot(bounds,bounds,"--",color=GRAY,lw=.6)
        a.set(xlim=bounds,ylim=bounds,xlabel="Published continuity",ylabel="After v0.6")
        a.legend(frameon=False,fontsize=5)
        title(a,chr(97+i),embryo.split("_")[0])
    fig.suptitle("Every evaluated gene in every selected embryo   Fixed evaluation pairs",fontsize=10,y=.995)
    fig.subplots_adjust(left=.09,right=.98,top=.90,bottom=.08,hspace=.7,wspace=.5)
    save(fig,"Figure_S34_flysta_genes_v06")

    pairs=tissue.pivot(index=["embryo","branch","tissue","gene"],columns="placement",values="correlation")
    pairs["delta"]=pairs.corrected-pairs.published
    values=pairs.groupby(["embryo","branch","tissue"]).delta.median().reset_index()
    tissues=sorted(values.tissue.unique())
    embryos_order=sorted(values.embryo.unique())
    limit=max(.01,float(np.max(np.abs(values.delta))))
    fig,ax=plt.subplots(1,2,figsize=(7.1,max(4.4,len(tissues)*.19+1.8)))
    cmap=plt.get_cmap("RdBu_r").copy();cmap.set_bad("#d9d9d9")
    for a,branch,letter in zip(ax,("all_genes","held_genes"),("a","b")):
        data=values[values.branch.eq(branch)].pivot(index="tissue",columns="embryo",values="delta").reindex(index=tissues,columns=embryos_order)
        im=a.imshow(data,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(0,-limit,limit))
        a.set(yticks=range(len(tissues)),yticklabels=tissues,xticks=range(9),xticklabels=[e.split("_")[0] for e in embryos_order])
        a.tick_params(axis="x",rotation=75,labelsize=6)
        a.tick_params(axis="y",labelsize=6)
        title(a,letter,"All measured genes" if branch=="all_genes" else "Genes withheld from scoring")
    fig.colorbar(im,ax=ax.ravel().tolist(),fraction=.025,pad=.025,label="Median change in tissue-specific gene continuity")
    fig.suptitle("All evaluable tissues   Target tissue labels never guide pose correction",fontsize=9.5,y=.995)
    fig.text(.2,.04,"Grey: tissue absent or fewer than 100 target cells; white: no change",fontsize=6.5)
    fig.subplots_adjust(left=.2,right=.86,top=.88,bottom=.2,wspace=.9)
    save(fig,"Figure_S35_flysta_tissues_v06")

    graph=ROOT/"results/26_ablation_AllenMERFISH_v0.6_fgw"
    edges=pd.read_csv(graph/"edges.csv")
    trajectory=pd.read_csv(graph/"sections.csv")
    summary=pd.read_csv(graph/"summary.csv").set_index("policy")
    accepted=edges.expression_change.eq("gross")
    delta=edges.deviation_raw_um-edges.deviation_expression_um
    fig,ax=plt.subplots(3,2,figsize=(7.1,7.6))
    for mask,color,label in [(~accepted,GRAY,"Retained"),(accepted,BLUE,"Accepted")]:
        ax[0,0].scatter(edges.loc[mask,"deviation_raw_um"],edges.loc[mask,"deviation_expression_um"],s=9,color=color,label=label,alpha=.7)
    harmed=accepted&(delta < -50)
    ax[0,0].scatter(edges.loc[harmed,"deviation_raw_um"],edges.loc[harmed,"deviation_expression_um"],marker="x",color=RED,s=30)
    lim=[min(edges.deviation_raw_um.min(),edges.deviation_expression_um.min())*.8,max(edges.deviation_raw_um.max(),edges.deviation_expression_um.max())*1.2]
    ax[0,0].plot(lim,lim,"--",color=GRAY,lw=.6)
    ax[0,0].set(xscale="log",yscale="log",xlim=lim,ylim=lim,xlabel="Input reference deviation (µm)",ylabel="After expression policy (µm)")
    ax[0,0].legend(frameon=False,fontsize=6)
    title(ax[0,0],"a","All 144 raw FGW edges")
    ax[0,1].scatter(edges.improvement,delta,s=9,color=BLUE,alpha=.6)
    ax[0,1].axhline(0,color=GRAY,lw=.6)
    ax[0,1].axvline(.1,color=RED,ls="--",lw=.7)
    ax[0,1].set(xlabel="Selected-pose score gain",ylabel="Input minus final deviation (µm)")
    ax[0,1].set_yscale("symlog",linthresh=100)
    title(ax[0,1],"b","Gain and reference improvement")
    counts=[int((accepted&(delta>50)).sum()),int((accepted&(delta.abs()<=50)).sum()),int(harmed.sum()),int((~accepted).sum())]
    ax[1,0].barh(range(4),counts,color=[GREEN,GOLD,RED,GRAY])
    for j,value in enumerate(counts):ax[1,0].text(value+1,j,str(value),va="center",fontsize=7)
    ax[1,0].set(yticks=range(4),yticklabels=["Improved","Within 50 µm","Worsened","Retained"],ylim=(3.5,-.5),xlim=(0,max(counts)*1.2),xlabel="Edge outputs")
    title(ax[1,0],"c","Every edge outcome")
    for col,offset,color,label in [("median_reference_deviation_um",-.15,BLUE,"Median"),("mean_reference_deviation_um",.15,GOLD,"Mean")]:
        ax[1,1].scatter(summary.loc[POLICIES,col],np.arange(8)+offset,color=color,label=label,s=12,marker="o" if label=="Median" else "s")
    ax[1,1].set(yticks=range(8),yticklabels=LABELS,xscale="log",xlabel="Section reference deviation (µm)",ylim=(7.6,-.6))
    ax[1,1].tick_params(axis="y",labelsize=5.5)
    ax[1,1].legend(frameon=False,fontsize=5.5)
    title(ax[1,1],"d","All matched graph policies")
    pivot=trajectory.pivot(index="idx",columns="policy",values="reference_deviation_um")
    for policy,color in [("chain_raw",GRAY),("raw_uniform",GOLD),("expression_uniform",BLUE)]:
        ax[2,0].plot(pivot.index,pivot[policy],color=color,lw=.9,label=LABELS[POLICIES.index(policy)])
    ax[2,0].set(xlabel="Section index",ylabel="Reference deviation (µm)",yscale="log")
    ax[2,0].legend(frameon=False,fontsize=5.5)
    title(ax[2,0],"e","All 50 sections, common anchor")
    ax[2,1].scatter(pivot.expression_uniform,pivot.combined_weighted,color=BLUE,s=10,alpha=.7)
    limits=[max(1.,min(pivot.expression_uniform.min(),pivot.combined_weighted.min())*.8),max(pivot.expression_uniform.max(),pivot.combined_weighted.max())*1.2]
    ax[2,1].plot(limits,limits,"--",color=GRAY,lw=.6)
    ax[2,1].set(xscale="log",yscale="log",xlim=limits,ylim=limits,xlabel="Uniform corrected graph (µm)",ylabel="Weighted corrected graph (µm)")
    title(ax[2,1],"f","Weighting is a separate comparison")
    fig.suptitle("Allen v0.6   Fresh FGW inputs, fixed audit rules and matched graph solver",fontsize=9.5,y=.995)
    fig.subplots_adjust(left=.16,right=.98,top=.91,bottom=.07,wspace=.95,hspace=.85)
    save(fig,"Figure_S36_allen_geometry_v06")


if __name__=="__main__":
    build()
