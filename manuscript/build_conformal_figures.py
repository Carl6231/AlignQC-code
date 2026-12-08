"""Plot the integrated exploratory calibration and collection-held-out sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

D = ROOT / "results/39_conformal"
NAMES = ["DLPFC", "Allen", "Zhuang-ABCA-1", "Zhuang-ABCA-3"]
LABELS = ["DLPFC", "Allen (both sets)", "ABCA-1", "ABCA-3"]


def build():
    P = pd.read_csv(D / "grouped_pose_sets.csv")
    R = pd.read_csv(D / "grouped_risk.csv")
    B = pd.read_csv(D / "grouped_bins.csv")
    S = pd.read_csv(D / "split.csv")
    C = pd.read_csv(D / "crc_split.csv")
    C["harm_among_moves"] = C.worsened / C.moves.replace(0, np.nan)
    ys = np.arange(4)
    fig, ax = plt.subplots(3, 2, figsize=(7.1, 7.7))
    for policy, scorer, col, off, label in [
            ("pooled", "reference", BLUE, -.23, "PoiseST score"),
            ("pooled", "raw", GRAY, 0, "Raw cosine"),
            ("symmetry bins", "reference", GREEN, .23, "PoiseST, symmetry bins")]:
        v = P[P.alpha.eq(.1) & P.policy.eq(policy) & P.scorer.eq(scorer)].set_index("held_out").loc[NAMES]
        ax[0, 0].scatter(v.coverage, ys + off, color=col, s=18, label=label)
        ax[0, 1].scatter(v.mean_size, ys + off, color=col, s=18)
    for a in ax[0]:
        a.set_yticks(ys, LABELS); a.invert_yaxis()
    ax[0, 0].axvline(.9, color=RED, ls="--", lw=.7)
    ax[0, 0].set(xlim=(.5, 1.03), xlabel="Reference-closest candidate coverage")
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, loc="upper center", bbox_to_anchor=(.54, .655), ncol=3)
    ax[0, 1].set(xlabel="Mean number of candidate poses", xlim=(.8, 4.6))
    title(ax[0, 0], "a", "Entire collection held out; nominal 90%")
    title(ax[0, 1], "b", "Larger sets restore coverage; sparse-bin fallback")
    for sc, col, label in [("reference", BLUE, "PoiseST"), ("raw", GRAY, "Raw cosine")]:
        v = S[S.alpha.eq(.1) & S.scorer.eq(sc)]
        ax[1, 0].scatter(v.mean_size, v.coverage, s=4, color=col, alpha=.4)
        ax[1, 0].scatter(v.mean_size.mean(), v.coverage.mean(), s=35, color=col, edgecolor="k",
                         lw=.6, label=f"{label}: {v.coverage.mean():.3f}, size {v.mean_size.mean():.2f}")
    ax[1, 0].axhline(.9, color=RED, ls="--", lw=.7)
    ax[1, 0].set(xlabel="Mean set size", ylabel="Coverage")
    ax[1, 0].legend(fontsize=6, loc="lower right")
    title(ax[1, 0], "c", "200 random row splits; dependent outputs")
    for i, sc in enumerate(["reference", "raw"]):
        v = C[C.alpha.eq(.01) & C.scorer.eq(sc)]
        for offset, metric, col in [(-.17, "improved", GREEN), (.17, "worsened", RED)]:
            value = v[metric].mean()
            ax[1, 1].bar(i + offset, value, .32, color=col)
            ax[1, 1].text(i + offset, value + 1, f"{value:.1f}", ha="center", fontsize=7)
    ax[1, 1].set(xticks=[0, 1], xticklabels=["PoiseST", "Raw cosine"], ylabel="Moves per test half", ylim=(0, 66))
    ax[1, 1].text(.02, .94, "Green: improved; red: worsened", transform=ax[1, 1].transAxes, fontsize=6)
    title(ax[1, 1], "d", "Row-split risk calibration; nominal 1% per output")
    for sc, col, off in [("reference", BLUE, -.17), ("raw", GRAY, .17)]:
        v = R[R.alpha.eq(.01) & R.scorer.eq(sc)].set_index("held_out").loc[NAMES]
        ax[2, 0].barh(ys + off, 100 * v.harm_rate, .3, color=col)
        ax[2, 1].barh(ys + off, 100 * v.harm_among_moves, .3, color=col)
    for a in ax[2]:
        a.set_yticks(ys, LABELS); a.invert_yaxis()
    ax[2, 0].axvline(1, color=RED, ls="--", lw=.7)
    ax[2, 0].set(xlabel="Harmful moves / all outputs (%)", xlim=(0, 7.5))
    ax[2, 1].set(xlabel="Harmful moves / accepted moves (%)", xlim=(0, 37))
    title(ax[2, 0], "e", "Collection-held-out risk; nominal 1%")
    title(ax[2, 1], "f", "Conditional error uses a different denominator")
    fig.suptitle("Exploratory candidate sets and harm calibration   1,317 development outputs", fontsize=10)
    fig.subplots_adjust(left=.16, right=.98, top=.91, bottom=.08, wspace=.75, hspace=.85)
    save(fig, "Figure_9_conformal")

    fig, ax = plt.subplots(2, 3, figsize=(7.1, 6.2))
    for j, alpha in enumerate([.01, .02, .05]):
        for sc, col, off in [("reference", BLUE, -.17), ("raw", GRAY, .17)]:
            v = R[R.alpha.eq(alpha) & R.scorer.eq(sc)].set_index("held_out").loc[NAMES]
            ax[0, j].barh(ys + off, 100 * v.harm_rate, .3, color=col, label="PoiseST" if sc == "reference" else "Raw cosine")
            ax[1, j].barh(ys + off, 100 * v.harm_among_moves, .3, color=col)
            for y, (_, row) in enumerate(v.iterrows()):
                ax[1, j].text(100 * row.harm_among_moves + 1, y + off,
                              f"{int(row.worsened)}/{int(row.moves)}", va="center", fontsize=5.5)
        for a in ax[:, j]:
            a.set_yticks(ys, ["DLPFC", "Allen", "ABCA-1", "ABCA-3"]); a.invert_yaxis()
        ax[0, j].axvline(100 * alpha, color=RED, ls="--", lw=.7)
        ax[0, j].set(xlabel="Harm / all outputs (%)", xlim=(0, 26))
        ax[1, j].set(xlabel="Harm / accepted moves (%)", xlim=(0, 88))
        title(ax[0, j], chr(97+j), f"Nominal per-output risk {100*alpha:.0f}%")
        title(ax[1, j], chr(100+j), "Conditional error; counts labelled")
    ax[0, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle("Every collection and all three risk targets; Allen pairs and graph kept together", fontsize=10)
    fig.subplots_adjust(left=.11, right=.98, top=.88, bottom=.09, wspace=.65, hspace=.75)
    save(fig, "Figure_S29_calibration_risks")

    fig, ax = plt.subplots(2, 2, figsize=(7.1, 6.2))
    bins = ["<0.8", "0.8-0.9", ">=0.9"]
    b = B[B.alpha.eq(.1)]
    for j, value in enumerate(["n_calibration", "q"]):
        mat = b.pivot(index="held_out", columns="symmetry_bin", values=value).reindex(index=NAMES, columns=bins)
        arr = mat.to_numpy(float)
        finite = arr[np.isfinite(arr)]
        vmax = max(finite.max(), .01)
        shown = np.where(np.isinf(arr), vmax, arr)
        ax[0, j].imshow(shown, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax[0, j].set(xticks=range(3), xticklabels=bins, yticks=ys, yticklabels=LABELS, xlabel="Test tissue self-symmetry bin")
        for r in range(4):
            for c in range(3):
                z = arr[r, c]
                label = "No test rows" if np.isnan(z) else "All candidates" if np.isinf(z) else str(int(z)) if j == 0 else f"{z:.3f}"
                ax[0, j].text(c, r, label, ha="center", va="center", fontsize=6,
                              color="white" if not np.isnan(z) and shown[r, c] > .6*vmax else "black")
    title(ax[0, 0], "a", "Calibration rows available in each test bin")
    title(ax[0, 1], "b", "90% set threshold; empty-bin fallback explicit")
    for sc, col, label in [("reference", BLUE, "PoiseST"), ("raw", GRAY, "Raw cosine")]:
        v = C[C.scorer.eq(sc)].groupby("alpha").agg(harm=("harm_rate", "mean"),
                                                   conditional=("harm_among_moves", "mean"))
        ax[1, 0].plot(100*v.index, 100*v.harm, "o-", color=col, label=label)
        ax[1, 1].plot(100*v.index, 100*v.conditional, "o-", color=col, label=label)
    ax[1, 0].plot([1, 5], [1, 5], "--", color=RED, lw=.8)
    ax[1, 0].set(xlabel="Nominal risk per output (%)", ylabel="Harm / all outputs (%)")
    ax[1, 1].set(xlabel="Nominal risk per output (%)", ylabel="Harm / accepted moves (%)")
    ax[1, 0].legend(fontsize=6)
    title(ax[1, 0], "c", "Random row splits: unconditional risk")
    title(ax[1, 1], "d", "Same splits: conditional error fraction")
    fig.suptitle("Calibration support and risk denominators; row splits do not supply new animals", fontsize=10)
    fig.subplots_adjust(left=.16, right=.98, top=.86, bottom=.1, wspace=.75, hspace=.75)
    save(fig, "Figure_S30_calibration_support")


if __name__ == "__main__":
    build()
