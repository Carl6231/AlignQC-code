"""Plot the completed frozen ABCA-2 transfer; no alignment or calibration is rerun."""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

FITS = ["fgw_correct", "fgw_o2"]
LABELS = {"fgw_correct": "Proper fit", "fgw_o2": "Reflection-permitting fit"}
COLORS = {"fgw_correct": BLUE, "fgw_o2": GOLD}
MARKERS = {"fgw_correct": "o", "fgw_o2": "s"}
D = ROOT / "results/40_conformal_abca2"


def build():
    S = pd.read_csv(D / "summary.csv")
    E = pd.read_csv(D / "evaluated_decisions.csv")
    C = pd.read_csv(D / "coverage.csv")
    P = E[E.policy.eq("crc_full_precision")].copy()
    K = pd.read_csv(D / "evaluated_candidates.csv")
    frozen = json.loads((D / "frozen_calibration.json").read_text())
    assert P.groupby("aligner").size().to_dict() == dict.fromkeys(FITS, 156)
    fig, ax = plt.subplots(3, 2, figsize=(7.1, 7.0))
    policies = ["crc_full_precision", "symmetry_pose_set", "crc_and_singleton"]
    names = ["Frozen CRC", "Singleton set", "CRC + singleton"]
    for fit, offset in zip(FITS, [-.14, .14]):
        g = S[S.aligner.eq(fit)].set_index("policy").loc[policies]
        for a, col in [(ax[0,0], "harm_per_output"), (ax[0,1], "harm_per_accepted")]:
            a.scatter(100*g[col], np.arange(3)+offset, color=COLORS[fit], marker=MARKERS[fit], s=24,
                      label=LABELS[fit], zorder=3)
        for j, row in enumerate(g.itertuples()):
            ax[0,0].text(100*row.harm_per_output+.12, j+offset, f"{row.worsened}/{row.n}", va="center", fontsize=6.5)
            ax[0,1].text(100*row.harm_per_accepted+.35, j+offset, f"{row.worsened}/{row.moves}", va="center", fontsize=6.5)
    for a in ax[0]:
        a.set(yticks=range(3), yticklabels=names, ylim=(2.5,-.5))
    ax[0,0].axvline(1, color=RED, ls="--", lw=.8)
    ax[0,0].set(xlabel="Harm / all outputs (%)", xlim=(-.2,4.5))
    ax[0,1].set(xlabel="Harm / accepted moves (%)", xlim=(-.7,19))
    title(ax[0,0],"a","Observed harm; CRC target = 1%")
    title(ax[0,1],"b","Error among accepted moves")

    rows, labels = [], []
    for fit in FITS:
        for policy, label in [("crc_fixed_0.1", "0.1"),("crc_full_precision", "Frozen")]:
            rows.append(S[S.aligner.eq(fit)&S.policy.eq(policy)].iloc[0])
            labels.append(("Proper" if fit==FITS[0] else "Reflection")+" / "+label)
    vals = pd.DataFrame(rows)
    left = np.zeros(4)
    for col, color, label in [("improved",GREEN,"Improved"),("within_tolerance",GRAY,"Within 50 µm"),("worsened",RED,"Worsened")]:
        ax[1,0].barh(range(4), vals[col], left=left, color=color, height=.65, label=label)
        left += vals[col].to_numpy()
    for i, row in enumerate(rows):
        ax[1,0].text(row.moves+.5,i,f"{int(row.improved)} / {int(row.worsened)}",va="center",fontsize=7)
    ax[1,0].set(yticks=range(4),yticklabels=labels,xlabel="Accepted moves\nGreen: improved; red: worsened",xlim=(0,35),ylim=(3.6,-.6))
    title(ax[1,0],"c","Same candidate search, two margins")

    bins = ["all", "<0.8", "0.8-0.9", ">=0.9"]
    for fit, offset in zip(FITS,[-.13,.13]):
        g = C[C.aligner.eq(fit)]
        for j, name in enumerate(bins):
            h = g if name=="all" else g[g.symmetry_bin.eq(name)]
            if len(h):
                ax[1,1].scatter(h.covered.mean(),j+offset,color=COLORS[fit],marker=MARKERS[fit],s=24)
    ax[1,1].text(.73,3,"No test outputs",va="center",fontsize=7,color=GRAY)
    ax[1,1].axvline(.9,color=RED,ls="--",lw=.8)
    ax[1,1].set(yticks=range(4),yticklabels=["All: 156 / 156","<0.8: 119 / 118","0.8–0.9: 37 / 38","≥0.9: 0 / 0"],
                xlabel="Candidate coverage",xlim=(.7,1.02),ylim=(3.6,-.6))
    title(ax[1,1],"d","Reference-closest candidate coverage")

    for fit in FITS:
        g = P[P.aligner.eq(fit)&P.accepted]
        ax[2,0].scatter(g.deviation_before_um,g.deviation_after_um,s=18,color=COLORS[fit],marker=MARKERS[fit],alpha=.8)
    bad = P[P.accepted & (P.deviation_after_um>P.deviation_before_um+50)]
    ax[2,0].scatter(bad.deviation_before_um,bad.deviation_after_um,marker="x",s=45,color=RED,zorder=5)
    ax[2,0].plot([80,9000],[80,9000],"--",color=GRAY,lw=.7)
    ax[2,0].set(xscale="log",yscale="log",xlabel="Before: reference deviation (µm)",ylabel="After frozen CRC (µm)",xlim=(80,9000),ylim=(80,9000))
    title(ax[2,0],"e","Every accepted move; red = harmful")
    for fit in FITS:
        values=np.sort(C.loc[C.aligner.eq(fit),"oracle_deviation_um"].to_numpy())
        ax[2,1].step(values,np.arange(1,len(values)+1)/len(values),where="post",color=COLORS[fit],lw=1.2)
    ax[2,1].axvline(500,color=RED,ls="--",lw=.8)
    ax[2,1].set(xscale="log",xlabel="Closest candidate deviation (µm)",ylabel="Fraction of the 156 outputs",ylim=(0,1.05))
    ax[2,1].set_xticks([100,200,500],["100","200","500"])
    ax[2,1].set_xticks([],minor=True)
    title(ax[2,1],"f","Set coverage and residual error differ")
    handles, labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.955),ncol=2,frameon=False,fontsize=7)
    fig.suptitle("Frozen conformal transfer to ABCA-2   One animal, 156 pairs per fit",fontsize=10,y=.995)
    fig.subplots_adjust(left=.17,right=.98,top=.86,bottom=.08,wspace=.95,hspace=.85)
    save(fig,"Figure_14_external_conformal")

    fig, ax = plt.subplots(2,2,figsize=(7.1,6.2))
    for j, fit in enumerate(FITS):
        g=P[P.aligner.eq(fit)].sort_values(["A","B"])
        ax[0,j].scatter(g.deviation_before_um,g.deviation_after_um,color=GRAY,s=10,alpha=.6,label="Retained")
        moved=g[g.accepted]
        ax[0,j].scatter(moved.deviation_before_um,moved.deviation_after_um,color=COLORS[fit],s=17,label="Accepted")
        harmful=moved[moved.deviation_after_um>moved.deviation_before_um+50]
        ax[0,j].scatter(harmful.deviation_before_um,harmful.deviation_after_um,marker="x",color=RED,s=40,label="Harmful")
        low=min(g.deviation_before_um.min(),g.deviation_after_um.min())*.75
        high=max(g.deviation_before_um.max(),g.deviation_after_um.max())*1.2
        ax[0,j].plot([low,high],[low,high],"--",color=GRAY,lw=.7)
        ax[0,j].set(xscale="log",yscale="log",xlim=(low,high),ylim=(low,high),xlabel="Input reference deviation (µm)",ylabel="After frozen CRC (µm)")
        ax[0,j].axhline(500,color=RED,ls=":",lw=.6)
        title(ax[0,j],chr(97+j),LABELS[fit]+": all 156 pairs")
        ax[1,j].plot(range(156),g.deviation_before_um,color=GRAY,lw=.6,label="Input")
        ax[1,j].plot(range(156),g.deviation_after_um,color=COLORS[fit],lw=.8,label="Frozen CRC")
        ax[1,j].axhline(500,color=RED,ls=":",lw=.7)
        ax[1,j].set(yscale="log",xlabel="Pair index\n(ordered by reference, moving section)",ylabel="Reference deviation (µm)")
        title(ax[1,j],chr(99+j),"All retained and changed pairs")
        ax[1,j].legend(fontsize=6,frameon=False)
    ax[0,0].legend(fontsize=6,frameon=False)
    fig.suptitle("All 156 ABCA-2 pairs under each fitting constraint",fontsize=10)
    fig.subplots_adjust(left=.12,right=.98,top=.88,bottom=.09,wspace=.45,hspace=.55)
    save(fig,"Figure_S31_external_conformal_edges")

    fig, ax = plt.subplots(2,2,figsize=(7.1,6.2))
    assert len(bad)==1
    case=bad.iloc[0]
    retained=[D/"harmful_case_input.png",D/"harmful_case_crc.png"]
    try:
        sys.path.insert(0,str(ROOT/"analysis"));sys.path.insert(0,str(ROOT/"src"))
        import common3d as c3
        from alignqc import place_pose
        c3.ROOT=ROOT
        sec=c3.sections("Zhuang-ABCA-2",min_bins=0)
        i,j=int(case.A),int(case.B)
        A,B=c3.load("Zhuang-ABCA-2",sec,i),c3.load("Zhuang-ABCA-2",sec,j)
        with np.load(ROOT/f"results/28_raw_Zhuang-ABCA-2_v0.6/edges/{case.aligner}__{i:03d}_{j:03d}.npz") as z:
            xb=c3.apply((z["R_raw"],z["t_raw"]),B.obsm["spatial"])
        GA=c3.fit_rigid(A.obsm["spatial"],A.obsm["spatial_ref"],False)
        row=K[K.aligner.eq(case.aligner)&K.A.eq(i)&K.B.eq(j)&K.cand.eq(int(case.selected_cand))].iloc[0]
        positions=[c3.apply(GA,xb),c3.apply(GA,place_pose(xb,(bool(row.mirror),row.deg,row.dx,row.dy)))]
        ref=B.obsm["spatial_ref"]
        xy=np.vstack([ref]+positions);centre=(xy.max(0)+xy.min(0))/2;span=np.max(np.ptp(xy,axis=0))*1.12
        for k,(x,loss,label) in enumerate(zip(positions,[case.deviation_before_um,case.deviation_after_um],["FGW proper input","Frozen CRC placement"])):
            ax[0,k].scatter(*ref.T,s=1,color="#b4b8bd",label="CCF reference")
            ax[0,k].scatter(*x.T,s=1,color=BLUE,alpha=.6,label="Moving section")
            ax[0,k].set(xlim=(centre[0]-span/2,centre[0]+span/2),ylim=(centre[1]-span/2,centre[1]+span/2),aspect="equal")
            ax[0,k].axis("off")
            y=centre[1]-span*.49;x0=centre[0]-span*.43
            ax[0,k].plot([x0,x0+2000],[y,y],color="black",lw=1.5)
            ax[0,k].text(x0+1000,y+span*.012,"2 mm",ha="center",fontsize=6.5)
            title(ax[0,k],chr(97+k),f"{label}: {loss:,.0f} µm")
    except (ImportError,FileNotFoundError):
        # Raw ABCA-2 bins are not distributed with the repository: show the retained renderings of the same two placements.
        for k,(image,loss,label) in enumerate(zip(retained,[case.deviation_before_um,case.deviation_after_um],["FGW proper input","Frozen CRC placement"])):
            ax[0,k].imshow(plt.imread(image));ax[0,k].axis("off")
            ax[0,k].scatter([],[],s=1,color="#b4b8bd",label="CCF reference");ax[0,k].scatter([],[],s=1,color=BLUE,alpha=.6,label="Moving section")
            title(ax[0,k],chr(97+k),f"{label}: {loss:,.0f} µm")
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.945),markerscale=4,ncol=2,fontsize=6,frameon=False)
    for fit in FITS:
        g=P[P.aligner.eq(fit)&np.isfinite(P.gain)]
        vals=[]
        for r in g.itertuples():
            value=K[K.aligner.eq(fit)&K.A.eq(r.A)&K.B.eq(r.B)&K.cand.eq(r.best_cand)].reference_deviation_um.iloc[0]
            vals.append(r.deviation_before_um-value)
        ax[1,0].scatter(g.gain,vals,color=COLORS[fit],marker=MARKERS[fit],s=14,alpha=.7,label=LABELS[fit])
    ax[1,0].axvline(frozen['crc_margin'],color=RED,ls="--",lw=.8)
    ax[1,0].axhline(0,color=GRAY,lw=.7)
    ax[1,0].set(xlabel="Best noncurrent candidate's score gain",ylabel="Input minus candidate deviation (µm)")
    ax[1,0].set_yscale("symlog",linthresh=100)
    title(ax[1,0],"c","Score gain does not certify a move")
    bins=["<0.8","0.8-0.9",">=0.9"]
    cal=np.array([frozen['symmetry_bins'][b]['n_calibration'] for b in bins])
    for offset,vals,color,label in [(-.25,cal,GRAY,"Development outputs"),
                                  (0,np.array([(C.aligner.eq(FITS[0])&C.symmetry_bin.eq(b)).sum() for b in bins]),BLUE,"ABCA-2 proper"),
                                  (.25,np.array([(C.aligner.eq(FITS[1])&C.symmetry_bin.eq(b)).sum() for b in bins]),GOLD,"ABCA-2 reflection")]:
        ax[1,1].bar(np.arange(3)+offset,vals/vals.sum(),width=.24,color=color,label=label)
        for x,n,y in zip(np.arange(3)+offset,vals,vals/vals.sum()):ax[1,1].text(x,y+.015,str(n),ha="center",fontsize=6)
    ax[1,1].set(xticks=range(3),xticklabels=["<0.8","0.8–0.9","≥0.9"],xlabel="Tissue self-symmetry bin",ylabel="Fraction of outputs",ylim=(0,.95))
    ax[1,1].legend(fontsize=6,frameon=False,loc="upper right")
    title(ax[1,1],"d","The highest-symmetry bin is untested")
    fig.suptitle("Retained limitations   Harmful pair ABCA-2.010 → .013; identical spatial axes",fontsize=10)
    fig.subplots_adjust(left=.12,right=.98,top=.87,bottom=.09,wspace=.46,hspace=.55)
    save(fig,"Figure_S32_external_conformal_limits")


if __name__=="__main__":
    build()
