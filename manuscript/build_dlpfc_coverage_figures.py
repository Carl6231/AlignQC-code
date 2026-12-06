"""Plot retained DLPFC coverage diagnostics; no alignment or calibration is rerun."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

DATA = ROOT / "results/44_dlpfc_coverage"
POLICIES = ["published_cross_domain", "subject_disjoint_pooled",
            "subject_disjoint_dlpfc", "subject_disjoint_dlpfc_pair_type"]
NAMES = ["A  Other domains", "B  Pooled / disjoint", "C  DLPFC / disjoint", "D  DLPFC + pair type"]
COLORS = [GRAY, BLUE, GREEN, GOLD]
TYPES = ["adjacent_10um", "distant_300um", "cross_donor"]
TYPE_NAMES = ["Adjacent\n10 µm", "Separated\n300 µm", "Cross-donor"]
TYPE_COLORS = [BLUE, GOLD, RED]
METHODS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
METHOD_NAMES = ["PASTE", "FGW", "PASTE2", "moscot", "STalign", "SLAT"]


def layout(heading, size=(9, 8.3)):
    fig, axes = plt.subplots(3, 2, figsize=size)
    fig.suptitle(heading, fontsize=10, y=.995)
    fig.subplots_adjust(left=.17, right=.97, top=.90, bottom=.08, wspace=.65, hspace=.9)
    return fig, axes.ravel()


def build():
    D = pd.read_csv(DATA / "output_diagnostics.csv", dtype={"A": str, "B": str})
    E = pd.read_csv(DATA / "calibration_outputs.csv", dtype={"A": str, "B": str})
    S = pd.read_csv(DATA / "calibration_summary.csv")
    P = pd.read_csv(DATA / "pair_summary.csv", dtype={"A": str, "B": str})
    G = D[D.scorer.eq("reference")]
    assert len(G) == 72 and G.covered.sum() == 54
    assert G.loc[~G.covered, "opposite_handedness"].all()
    fig, ax = layout("DLPFC misses reflect score–label disagreement and finite candidate search", (9, 9.0))

    matrix = G.pivot(index=["A", "B"], columns="aligner", values="covered").reindex(columns=METHODS)
    ax[0].imshow(matrix.astype(int), cmap=ListedColormap([RED, "#c3ddd2"]), vmin=0, vmax=1, aspect="auto")
    ax[0].set(yticks=range(len(matrix)), yticklabels=[f"{a} → {b}" for a, b in matrix.index],
              xticks=range(6), xticklabels=METHOD_NAMES)
    ax[0].tick_params(axis="y", labelsize=6.4)
    ax[0].tick_params(axis="x", labelrotation=45, labelsize=6.5)
    title(ax[0], "a", "All 72 outputs; red = missed label optimum")

    for j, (scorer, color, label) in enumerate([("reference", BLUE, "AlignQC"), ("raw", GRAY, "Cosine")]):
        g = S[S.scorer.eq(scorer)&S.policy.eq(POLICIES[0])&S.scope.eq("pair_type")].set_index("group").loc[TYPES]
        x = np.arange(3)+(j-.5)*.28
        ax[1].bar(x, 100*g.coverage, width=.26, color=color, label=label)
        for xi, r in zip(x, g.itertuples()):
            ax[1].text(xi, 100*r.coverage+2, f"{r.covered}/{r.n}", ha="center", fontsize=6.5)
    ax[1].axhline(90, color=RED, ls="--", lw=.7)
    ax[1].set(xticks=range(3), xticklabels=TYPE_NAMES, ylim=(0, 116), ylabel="Candidate coverage (%)")
    ax[1].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=2)
    title(ax[1], "b", "Failure concentrates in harder pair types")

    for kind, color, label in zip(TYPES, TYPE_COLORS, TYPE_NAMES):
        g = G[G.pair_type.eq(kind)]
        ax[2].scatter(g.nc, g.label_regret, s=21, color=color, alpha=.7, label=label.replace("\n", " "))
    ax[2].axvline(G.published_q.iloc[0], color=GRAY, ls="--", lw=.8)
    ax[2].axhline(.02, color=GRAY, ls=":", lw=.7)
    ax[2].set(xlim=(-.012, .28), ylim=(-.025, .61), xlabel="Best score − label-best candidate score",
              ylabel="Relative layer-quality loss\nat top score")
    ax[2].text(.02, .95, "18/18 misses switch handedness\n2/18 fall within the 0.02 label tolerance",
               transform=ax[2].transAxes, va="top", fontsize=6.7)
    ax[2].legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2)
    title(ax[2], "c", "A large score gap need not match labels")

    case = G[G.A.eq("151508")&G.B.eq("151509")].set_index("aligner").loc[METHODS]
    for offset, column, color, label in [(-.16, "top_relative_quality", BLUE, "Score-best"),
                                        (.16, "candidate_relative_quality", GREEN, "Label-best searched")]:
        ax[3].bar(np.arange(6)+offset, case[column], width=.3, color=color, label=label)
    ax[3].axhline(.7, color=RED, ls="--", lw=.7)
    ax[3].set(xticks=range(6), xticklabels=METHOD_NAMES, ylim=(0, 1.03), ylabel="Layer agreement / label oracle")
    ax[3].tick_params(axis="x", labelrotation=45, labelsize=6.5)
    ax[3].legend(frameon=False, fontsize=6.3, loc="upper left")
    title(ax[3], "d", "151508 → 151509: one donor, 300 µm")

    for kind, color in zip(TYPES, TYPE_COLORS):
        g = G[G.pair_type.eq(kind)]
        ax[4].scatter(g.input_relative_quality, g.candidate_relative_quality, color=color, s=18, alpha=.7)
    ax[4].plot([0, 1.1], [0, 1.1], "--", color=GRAY, lw=.8)
    ax[4].axhline(.7, color=RED, ls=":", lw=.7)
    ax[4].set(xlim=(0, 1.1), ylim=(0, 1.1), xlabel="Exact input: relative layer quality",
              ylabel="Best searched candidate:\nrelative layer quality")
    ax[4].text(.04, .16, "6/72 candidate optima below 0.7\n17/72 inputs exceed candidate optimum by >0.02",
               transform=ax[4].transAxes, va="top", fontsize=6.4,
               bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    title(ax[4], "e", "Coverage does not ensure a good placement")

    old = pd.read_csv(ROOT / "results/39_conformal/alignments.csv")
    old = old[old.scorer.eq("reference")&old.dataset.ne("mHypothalamus")]
    for mask, color, label in [(old.dataset.ne("DLPFC"), GRAY, "Other domains: 1,245 outputs"),
                               (old.dataset.eq("DLPFC"), BLUE, "DLPFC: 72 outputs")]:
        values = np.sort(old.loc[mask, "nc"])
        ax[5].step(np.r_[0, values], np.r_[0, np.arange(1, len(values)+1)/len(values)],
                   where="post", color=color, lw=1.3, label=label)
    ax[5].axhline(.9, color=RED, ls="--", lw=.7)
    ax[5].axvline(G.published_q.iloc[0], color=GRAY, ls=":", lw=.8)
    ax[5].set(xlim=(-.005, .3), ylim=(0, 1.04), xlabel="Nonconformity: score gap", ylabel="Cumulative fraction of outputs")
    ax[5].legend(frameon=False, fontsize=6.2, loc="lower right")
    title(ax[5], "f", "Calibration sources have different gaps")
    save(fig, "Figure_S39_dlpfc_coverage_diagnosis")

    fig, ax = layout("Source calibration widens DLPFC pose sets but leaves donor-specific failure")
    all_rows = S[S.scope.eq("all")]
    for scorer, color, marker, offset in [("reference", BLUE, "o", -.12), ("raw", GRAY, "s", .12)]:
        g = all_rows[all_rows.scorer.eq(scorer)].set_index("policy").loc[POLICIES]
        ax[0].scatter(g.coverage*100, np.arange(4)+offset, color=color, marker=marker, s=25,
                      label="AlignQC" if scorer == "reference" else "Cosine")
        ax[1].scatter(g.mean_size, np.arange(4)+offset, color=color, marker=marker, s=25)
        if scorer == "reference":
            for i, r in enumerate(g.itertuples()):
                ax[0].text(103, i, f"{r.covered}/{r.n}", ha="right", va="center", fontsize=7)
    for a in ax[:2]:
        a.set(yticks=range(4), yticklabels=NAMES, ylim=(3.55, -.55))
        a.tick_params(axis="y", labelsize=6.8)
    ax[0].axvline(90, color=RED, ls="--", lw=.7)
    ax[0].set(xlim=(65, 105), xlabel="Coverage across all 72 outputs (%)")
    ax[0].legend(frameon=False, fontsize=6.7, loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2)
    ax[1].set(xlim=(.7, 3.1), xlabel="Mean candidates retained")
    title(ax[0], "a", "Same outputs under four calibration policies")
    title(ax[1], "b", "Higher coverage retains more alternatives")

    ref = E[E.scorer.eq("reference")]
    subjects = ["DLPFC-Br5292", "DLPFC-Br5595", "DLPFC-Br8100"]
    cross_pairs = [("151508", "151670"), ("151670", "151674"), ("151674", "151508")]
    for i, (policy, color) in enumerate(zip(POLICIES, COLORS)):
        g = ref[ref.policy.eq(policy)]
        values = [g[g.held_subjects.eq(s)].covered.mean()*100 for s in subjects]
        ax[2].scatter(values, np.arange(3)+(i-1.5)*.15, s=22, color=color, label=NAMES[i])
        values = [g[g.A.eq(a)&g.B.eq(b)].covered.mean()*100 for a, b in cross_pairs]
        ax[3].scatter(values, np.arange(3)+(i-1.5)*.15, s=22, color=color)
    for a in ax[2:4]:
        a.axvline(90, color=RED, ls="--", lw=.7)
        a.set(xlim=(-4, 106), ylim=(2.6, -.6), xlabel="AlignQC candidate coverage (%)")
    ax[2].set(yticks=range(3), yticklabels=["Br5292 (18)", "Br5595 (18)", "Br8100 (18)"])
    ax[3].set(yticks=range(3), yticklabels=[f"{a} → {b}" for a, b in cross_pairs])
    ax[3].tick_params(axis="y", labelsize=6.5)
    ax[2].legend(frameon=False, fontsize=6.1, loc="upper center", bbox_to_anchor=(.5, -.29), ncol=2)
    title(ax[2], "c", "Within-donor tests; all incident rows excluded")
    title(ax[3], "d", "Cross-donor tests; both donors excluded")

    g = all_rows[all_rows.scorer.eq("reference")].set_index("policy").loc[POLICIES]
    for i, (r, color) in enumerate(zip(g.itertuples(), COLORS)):
        ax[4].scatter(100*r.ambiguous/r.n, 100*r.coverage, s=35, color=color)
        ax[4].text(100*r.ambiguous/r.n+1.6, 100*r.coverage+(1 if i%2 else -2.5), chr(65+i), fontsize=8)
    ax[4].axhline(90, color=RED, ls="--", lw=.7)
    ax[4].set(xlim=(-3, 55), ylim=(68, 101), xlabel="Ambiguous outputs (%)", ylabel="Candidate coverage (%)")
    ax[4].text(.04, .96, "D: no cross-donor calibration rows\nAll candidates retained for 18/72 outputs",
               transform=ax[4].transAxes, va="top", fontsize=6.5)
    title(ax[4], "e", "Empty strata inflate coverage by abstaining")

    for i, r in enumerate(g.itertuples()):
        ax[5].barh(i-.15, r.singleton_improved, color=GREEN, height=.28)
        ax[5].barh(i+.15, r.singleton_worsened, color=RED, height=.28)
        ax[5].text(14.6, i, f"{r.singleton_improved} / {r.singleton_worsened}", ha="right", va="center", fontsize=7)
    ax[5].set(yticks=range(4), yticklabels=["A", "B", "C", "D"], ylim=(3.55, -.55), xlim=(0, 15),
              xlabel="Improved (green) / worsened (red)")
    title(ax[5], "f", "If every noncurrent singleton were applied")
    save(fig, "Figure_S40_dlpfc_source_calibration")


if __name__ == "__main__":
    build()
