"""Plot retained subject-bootstrap and subject-disjoint calibration results."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

DATA = ROOT / "results/43_cluster_dependence"
SUBJECTS = ["Allen-C57BL6J-638850", "DLPFC-Br5292", "DLPFC-Br5595",
            "DLPFC-Br8100", "Zhuang-ABCA-1", "Zhuang-ABCA-3"]
LABELS = ["Allen", "Br5292", "Br5595", "Br8100", "ABCA-1", "ABCA-3"]
SCHEMES = [("full_connected_blocks", "4 blocks / 1,317 outputs", BLUE, "o"),
           ("within_subject_clusters", "6 subjects / 1,299 outputs", GREEN, "s")]
SET_POLICIES = [("raw", "pooled", "Cosine pooled", GRAY, "s"),
                ("reference", "pooled", "PoiseST pooled", BLUE, "o"),
                ("reference", "symmetry bins", "PoiseST stratified", GREEN, "^")]


def panels(heading, size=(8.2, 8.1)):
    fig, axes = plt.subplots(3, 2, figsize=size)
    fig.suptitle(heading, fontsize=10, y=.99)
    fig.subplots_adjust(left=.15, right=.96, top=.90, bottom=.08, wspace=.65, hspace=.9)
    return fig, axes.ravel()


def interval(ax, row, y, color, marker, scale=1):
    ax.plot(np.array([row.lower, row.upper])*scale, [y, y], color=color, lw=1.5)
    ax.scatter(row.estimate*scale, y, color=color, marker=marker, s=26, zorder=3)


def subjects_axis(ax, xlabel, xlim):
    ax.set(yticks=range(6), yticklabels=LABELS, ylim=(5.65, -.65), xlabel=xlabel, xlim=xlim)
    ax.grid(axis="x", color="#e5e5e5", lw=.4)
    ax.set_axisbelow(True)


def build():
    tables = {name: pd.read_csv(DATA/f"{name}.csv") for name in
              ["assignments", "intervals", "groups", "estimates", "subject_deletion",
               "bootstrap_distribution", "loso_risk", "loso_pose_sets", "loso_bins"]}
    assignments, ci, groups, estimates, deletion, draws, risk, sets, bins = tables.values()
    assert len(assignments)==1317 and assignments.block.nunique()==4
    assert (~assignments.within_subject).sum()==18 and len(deletion)==6
    assert risk.groupby("scorer").n.sum().to_dict()=={"raw":1299, "reference":1299}
    assert np.allclose(draws.groupby("scheme").probability.sum(), 1)
    assert ci.valid_bootstrap_probability.eq(1).all()
    deletion = deletion.set_index("omitted_subject").loc[SUBJECTS]
    points = estimates.set_index("scheme")
    fig, ax = panels("Biological sampling limits uncertainty and calibration transfer")

    counts = [498, 72, 576, 171]
    ax[0].barh(range(4), counts, color=[BLUE, GOLD, BLUE, BLUE], height=.55)
    for y, value in enumerate(counts):
        ax[0].text(value+10, y, str(value), va="center", fontsize=8)
    ax[0].set(yticks=range(4), yticklabels=["Allen", "DLPFC\n3 donors", "ABCA-1", "ABCA-3"],
              xlim=(0, 680), ylim=(3.6, -.6), xlabel="Outputs in each connected block")
    title(ax[0], "a", "Six subjects form four disjoint blocks")
    for j, (scheme, label, color, marker) in enumerate(SCHEMES):
        data = ci[ci.scheme.eq(scheme)].set_index("metric")
        for y, metric in enumerate(["harm_reduction_per_accepted", "net_benefit_gain_per_output"]):
            interval(ax[1], data.loc[metric], y+(j-.5)*.24, color, marker, 100)
        ax[1].plot([], [], color=color, marker=marker, label=label, lw=1)
    ax[1].axvline(0, color=GRAY, ls=":", lw=.8)
    ax[1].set(yticks=[0, 1], yticklabels=["Harm / move\nreduction", "Net / output\ngain"],
              xlim=(-1, 29), ylim=(1.55, -.55), xlabel="Advantage (percentage points)")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.48, -.31), fontsize=6.8)
    title(ax[1], "b", "Matched moves: 95% bootstrap intervals")
    for j, (scheme, label, color, marker) in enumerate(SCHEMES):
        row = ci[ci.scheme.eq(scheme)&ci.metric.eq("auroc_delta")].iloc[0]
        interval(ax[2], row, j, color, marker)
        ax[2].text(.098, j+.22, f"{row.estimate:.3f} [{row.lower:.3f}, {row.upper:.3f}]",
                   ha="right", va="top", fontsize=7)
    ax[2].axvline(0, color=GRAY, ls=":", lw=.8)
    ax[2].set(yticks=[0, 1], yticklabels=["4 blocks", "6 subjects"], ylim=(1.65, -.6),
              xlim=(-.025, .10), xlabel="AUROC difference: PoiseST − cosine")
    title(ax[2], "c", "Detection advantage remains uncertain")
    values = deletion.net_benefit_gain_per_output*100
    ax[3].barh(range(6), values, color=[GOLD]+[BLUE]*5, height=.55)
    for y, value in enumerate(values):
        ax[3].text(value+.25, y, f"{value:.2f}", va="center", fontsize=7)
    ax[3].axvline(points.loc[SCHEMES[0][0], "net_benefit_gain_per_output"]*100,
                  color=GRAY, ls="--", lw=.8)
    subjects_axis(ax[3], "Net benefit gain per output (pp)", (0, 19))
    title(ax[3], "d", "Omit each subject: Allen drives the gain")
    for scorer, color, marker, offset in [("reference", BLUE, "o", -.13), ("raw", GRAY, "s", .13)]:
        data = risk[risk.scorer.eq(scorer)].set_index("held_out").loc[SUBJECTS]
        ax[4].scatter(data.harm_rate*100, np.arange(6)+offset, color=color, marker=marker, s=23,
                      label="PoiseST CRC" if scorer=="reference" else "Cosine CRC")
        if scorer=="reference":
            for y, row in enumerate(data.itertuples()):
                ax[4].text(7.3, y, f"{row.worsened}/{row.n}", ha="right", va="center", fontsize=7)
    ax[4].axvline(1, color=RED, ls="--", lw=.8)
    subjects_axis(ax[4], "Harmful moves / all outputs (%)", (-.25, 7.6))
    ax[4].set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax[4].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.29), ncol=2, fontsize=6.8)
    title(ax[4], "e", "Subject-held-out CRC: 1% nominal target")
    for j, (scorer, policy, label, color, marker) in enumerate(SET_POLICIES):
        data = sets[sets.scorer.eq(scorer)&sets.policy.eq(policy)].set_index("held_out").loc[SUBJECTS]
        ax[5].scatter(data.coverage*100, np.arange(6)+(j-1)*.21, color=color, marker=marker, s=24, label=label)
    ax[5].axvline(90, color=RED, ls="--", lw=.8)
    subjects_axis(ax[5], "Closest-candidate coverage (%)", (50, 103))
    ax[5].legend(frameon=False, loc="upper center", bbox_to_anchor=(.47, -.29), fontsize=6.5, ncol=2)
    title(ax[5], "f", "Candidate sets: 90% nominal coverage")
    save(fig, "Figure_16_subject_dependence")

    fig, ax = panels("Dependence structure, risk denominators and the complete bootstrap distribution")
    dlpfc = assignments[assignments.dataset.eq("DLPFC")]
    donors = SUBJECTS[1:4]
    matrix = pd.crosstab(dlpfc.subject_a, dlpfc.subject_b).reindex(index=donors, columns=donors, fill_value=0)
    ax[0].imshow(matrix, cmap="Blues", vmin=0, vmax=20)
    for i in range(3):
        for j in range(3):
            ax[0].text(j, i, str(matrix.iloc[i,j]), ha="center", va="center",
                       color="white" if i==j else "#222", fontsize=9)
    ax[0].set(xticks=range(3), xticklabels=LABELS[1:4], yticks=range(3), yticklabels=LABELS[1:4],
              xlabel="Moving-section donor", ylabel="Reference-section donor")
    title(ax[0], "a", "DLPFC: 18 outputs cross donor boundaries")
    for a, metric, limit, letter, heading in [
            (ax[1], "harm_rate", (0, 12), "b", "Harm per output: 95% intervals"),
            (ax[2], "conditional_harm", (0, 42), "c", "Harm per accepted move: 95% intervals")]:
        for j, (scheme, label, color, marker) in enumerate(SCHEMES):
            data = ci[ci.scheme.eq(scheme)].set_index("metric")
            for y, method in enumerate(["alignqc", "cosine"]):
                interval(a, data.loc[f"{metric}_{method}"], y+(j-.5)*.25, color, marker, 100)
        a.set(yticks=[0, 1], yticklabels=["PoiseST", "Cosine"], ylim=(1.5, -.5), xlim=limit, xlabel="Harmful moves (%)")
        title(a, letter, heading)
    grouped = groups[groups.scheme.eq("full_connected_blocks")].copy()
    for y, row in enumerate(grouped.itertuples()):
        for method, offset, alpha in [("alignqc", -.18, 1), ("cosine", .18, .5)]:
            good, bad = getattr(row, f"improved_{method}"), getattr(row, f"worsened_{method}")
            ax[3].barh(y+offset, good, height=.28, color=GREEN, alpha=alpha)
            ax[3].barh(y+offset, -bad, height=.28, color=RED, alpha=alpha)
            ax[3].text(265, y+offset, f"{good} / {bad}", ha="right", va="center", fontsize=6.5)
    ax[3].axvline(0, color=GRAY, lw=.7)
    ax[3].set(yticks=range(4), yticklabels=["Allen", "DLPFC", "ABCA-1", "ABCA-3"], ylim=(3.6, -.6),
              xlim=(-55, 275), xlabel="Worsened (left) / improved (right)")
    title(ax[3], "d", "Within-block budgets: QC above, cosine below")
    for a, metric, scale, letter, label in [
            (ax[4], "net_benefit_gain_per_output", 100, "e", "Net benefit gain per output (pp)"),
            (ax[5], "auroc_delta", 1, "f", "AUROC difference: PoiseST − cosine")]:
        for scheme, caption, color, marker in SCHEMES:
            data = draws[draws.scheme.eq(scheme)].groupby(metric).probability.sum().sort_index()
            a.step(data.index.to_numpy()*scale, data.cumsum(), where="post", color=color, lw=1.3, label=caption)
        a.axvline(0, color=GRAY, ls=":", lw=.8)
        a.set(xlabel=label, ylabel="Cumulative probability", ylim=(0, 1.03))
        title(a, letter, "Every weighted resample retained")
    fig.legend(*ax[4].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.53, .005), fontsize=8)
    save(fig, "Figure_S37_cluster_bootstrap")

    fig, ax = panels("Subject-disjoint calibration: thresholds, accepted harm and missing support", (8.2, 8.5))
    for scorer, color, marker, offset in [("reference", BLUE, "o", -.23), ("raw", GRAY, "s", .23)]:
        data = risk[risk.scorer.eq(scorer)].set_index("held_out").loc[SUBJECTS]
        label = "PoiseST CRC" if scorer=="reference" else "Cosine CRC"
        ax[0].scatter(data.margin, np.arange(6)+offset, color=color, marker=marker, s=24, label=label)
        ax[1].scatter(data.harm_among_moves*100, np.arange(6)+offset, color=color, marker=marker, s=24)
        for y, row in enumerate(data.itertuples()):
            ax[1].text(63, y+offset, f"{row.worsened}/{row.moves}", color=color, ha="right", va="center", fontsize=6.5)
            ax[3].barh(y+offset, -row.worsened, height=.25, color=RED, alpha=1 if scorer=="reference" else .45)
            ax[3].barh(y+offset, row.improved, height=.25, color=GREEN, alpha=1 if scorer=="reference" else .45)
            ax[3].text(126, y+offset, f"{row.improved}/{row.worsened}", ha="right", va="center", fontsize=6.5)
    subjects_axis(ax[0], "Fitted margin", (0, .26))
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.3), ncol=2, fontsize=6.8)
    title(ax[0], "a", "CRC thresholds are refitted in each fold")
    subjects_axis(ax[1], "Harmful moves / accepted moves (%)", (-2, 65))
    title(ax[1], "b", "Conditional harm has no 1% target")
    for j, (scorer, policy, label, color, marker) in enumerate(SET_POLICIES):
        data = sets[sets.scorer.eq(scorer)&sets.policy.eq(policy)].set_index("held_out").loc[SUBJECTS]
        ax[2].scatter(data.mean_size, np.arange(6)+(j-1)*.21, color=color, marker=marker, s=24, label=label)
    subjects_axis(ax[2], "Mean number of retained candidates", (.7, 4.5))
    ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(.48, -.30), fontsize=6.5, ncol=2)
    title(ax[2], "c", "Allen coverage increases with larger sets")
    subjects_axis(ax[3], "Worsened (left) / improved (right)", (-23, 130))
    ax[3].axvline(0, color=GRAY, lw=.7)
    title(ax[3], "d", "CRC outcomes: QC above, cosine below")
    strata = ["<0.8", "0.8-0.9", ">=0.9"]
    for a, field, letter, heading in [(ax[4], "n_calibration", "e", "Symmetry support: calibration / test n"),
                                     (ax[5], "q", "f", "Symmetry thresholds: empty group keeps all")]:
        matrix = bins.pivot(index="held_out", columns="symmetry_bin", values=field).reindex(index=SUBJECTS, columns=strata)
        display = matrix.to_numpy(float)
        colors = np.where(np.isnan(display), 0, np.where(np.isinf(display), 2, 1))
        from matplotlib.colors import ListedColormap
        a.imshow(colors, cmap=ListedColormap(["#e7e7e7", "#e8f2f8", "#fff1c9"]), vmin=0, vmax=2, aspect="auto")
        for i, subject in enumerate(SUBJECTS):
            for j, stratum in enumerate(strata):
                row = bins[bins.held_out.eq(subject)&bins.symmetry_bin.eq(stratum)]
                text = "No test"
                if len(row):
                    row = row.iloc[0]
                    text = (f"{row.n_calibration}/{row.n_test}" if field=="n_calibration" else
                            "∞ (all)" if np.isinf(row.q) else f"{row.q:.3f}")
                a.text(j, i, text, ha="center", va="center", fontsize=7)
        a.set(yticks=range(6), yticklabels=LABELS, xticks=range(3), xticklabels=["<0.8", "0.8–0.9", "≥0.9"], xlabel="Self-symmetry stratum")
        title(a, letter, heading)
    save(fig, "Figure_S38_subject_calibration")


if __name__=="__main__":
    build()
