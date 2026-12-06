"""Step 25: supplementary figures S1-S4 from the result tables.

    python scripts/25_supp_figures.py [ROOT]

S1 per-section reconstruction error, every series x aligner (4 x 3 small multiples)
S2 recall of region marker genes per CCF division for every Allen reconstruction (heatmap)
S3 handedness evidence by dataset: chirality gap vs self-symmetry, one panel per dataset
S4 Flysta3D: each of the 12 gross corrections, published vs corrected vs random moves
Writes results/25_supp/figS<N>_*.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "25_supp"
OUT.mkdir(parents=True, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CRIT, NEUTRAL, SURF = "#d03b3b", "#c3c2b7", "#f0efec"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MM = 1 / 25.4
METH = {"chain_raw": ("Chained (standard)", C[1]), "chain_qc": ("Chained + AlignQC", C[2]),
        "graph_robust": ("Robust graph, no AlignQC", C[3]), "graph_qc": ("AlignQC-graph", C[0])}
ALABEL = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE (correct solver)", "paste2": "PASTE2"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.titlelocation": "left", "savefig.dpi": 300})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


def s1():
    sets = [("Allen brain, 50 coronal sections", "16_graph_AllenMERFISH_v0.4b", 1.0),
            ("Zhuang ABCA-3, 21 sagittal sections", "16_graph_Zhuang-ABCA-3_v0.4b", 1.0),
            ("Zhuang ABCA-1, 66 coronal sections", "16_graph_Zhuang-ABCA-1_v0.4b", 1.0),
            ("Hypothalamus, 12 sections", "16_graph_mHypothalamus_v0.4b", 7.954)]
    fig, axes = plt.subplots(4, 3, figsize=(180 * MM, 200 * MM), sharey="row")
    for r, (ttl, f, u) in enumerate(sets):
        t = pd.read_csv(RES / f / "sections.csv")
        x = (t.z_um - t.z_um.min()) / 1000
        for c, alg in enumerate(ALABEL):
            ax = axes[r, c]
            for m, (lab, col) in METH.items():
                ax.plot(x, np.maximum(t[f"{alg}|{m}"] / u, 1.0), color=col, lw=1.2 if m == "graph_qc" else 0.8, marker="o", ms=1.5,
                        label=lab, zorder=3 if m == "graph_qc" else 2)
            if t.floor_um.median() / u > 1:
                ax.plot(x, t.floor_um / u, color=INK2, lw=0.7, ls=(0, (2, 2)), label="Best rigid fit")
            ax.set_yscale("log")
            if u != 1.0:
                ax.set_ylim(1, 5000)
            grid(ax)
            if r == 0:
                ax.set_title(ALABEL[alg], fontsize=7, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{ttl}\nsection error (µm)", fontsize=6)
            if r == 3:
                ax.set_xlabel("Section position (mm)")
    h = [Line2D([], [], color=col, lw=1.2, label=lab) for lab, col in METH.values()]
    h.append(Line2D([], [], color=INK2, lw=0.7, ls=(0, (2, 2)), label="Best rigid fit"))
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "figS1_section_errors")


def s2():
    mk = pd.read_csv(RES / "21b_regions_AllenMERFISH" / "markers_division.csv", index_col=0)
    keep = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB",
            "lfbs", "mfbs", "cbf", "cm", "scwm", "VL", "V3", "V4", "eps"]
    keep = [k for k in keep if k in mk.index]
    cols = [c for c in mk.columns if c != "truth"]

    def recall(a, b):
        if not isinstance(b, str):
            return 0.0
        A = {g.strip() for g in a.split(",")}
        return len(A & {g.strip() for g in b.split(",")}) / len(A)
    M = np.array([[recall(mk.loc[r, "truth"], mk.loc[r, c]) for c in cols] for r in keep])
    fig, ax = plt.subplots(figsize=(180 * MM, 110 * MM))
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("r", ["#c0302f", "#f3b3a6", SURF, "#9ec5f4", "#184f95"]),
              vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5,
                    color="white" if M[i, j] < 0.2 or M[i, j] > 0.8 else INK)
    lab = []
    for c in cols:
        if c == "rigid_oracle":
            lab.append("Best rigid\nplacement")
        else:
            a, m = c.split("|")
            lab.append(f"{ALABEL[a].replace(' (correct solver)', '*')}\n{METH[m][0].replace(', no AlignQC', '').replace(' (standard)', '')}")
    ax.set_xticks(range(len(cols)), lab, fontsize=5, rotation=90)
    ax.set_yticks(range(len(keep)), keep, fontsize=6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Recall of the true top-10 marker genes of each CCF division after atlas annotation "
                 "(* correct-solver PASTE objective)", fontsize=7)
    fig.tight_layout()
    save(fig, "figS2_marker_recall")


def s3():
    a = pd.read_csv(RES / "18_calibration_v0.5" / "audits.csv")
    wrong = ((a.chirality == "as aligned") & a.mirrored) | ((a.chirality == "mirrored fits better") & ~a.mirrored)
    called = a.chirality != "unverifiable"
    names = {"DLPFC": "DLPFC (Visium)", "Allen pairs": "Allen pairs (MERFISH)", "AllenMERFISH": "Allen graph edges",
             "Zhuang-ABCA-3": "Zhuang sagittal", "Zhuang-ABCA-1": "Zhuang coronal", "mHypothalamus": "Hypothalamus"}
    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 110 * MM), sharex=True, sharey=True)
    for ax, (ds, nm) in zip(axes.ravel(), names.items()):
        m = a.dataset == ds
        for sel, col, s_, lab in ((m & ~called, NEUTRAL, 6, "abstained"), (m & called & ~wrong, C[0], 6, "called, correct")):
            ax.scatter(a.self_symmetry[sel], a.chirality_gap.abs()[sel], s=s_, color=col, lw=0, alpha=0.8, label=lab)
        w = m & wrong
        ax.scatter(a.self_symmetry[w], a.chirality_gap.abs()[w], s=30, facecolor="none", edgecolor=CRIT, lw=1.1,
                   label="called, wrong")
        mir = m & a.mirrored
        ax.scatter(a.self_symmetry[mir], a.chirality_gap.abs()[mir], s=10, marker="x", color=INK, lw=0.5,
                   label="input mirrored (truth)")
        ax.axhline(0.1, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(f"{nm}: {int(m.sum())} alignments, {int((m & called).sum())} called", fontsize=6.5)
        grid(ax, "both")
    for ax in axes[1]:
        ax.set_xlabel("Self-symmetry")
    for ax in axes[:, 0]:
        ax.set_ylabel("|Chirality gap|")
    axes[0, 0].legend(loc="upper right", fontsize=5.5)
    fig.tight_layout()
    save(fig, "figS3_handedness_by_dataset")


def s4():
    c = pd.read_csv(RES / "17_flysta3d_v0.4" / "control.csv")
    c["lab"] = [f"{e.split('_')[0]}  {int(a)}→{int(b)}" for e, a, b in zip(c.embryo, c.z_A, c.z_B)]
    c = c.sort_values("alignqc")
    fig, ax = plt.subplots(figsize=(120 * MM, 85 * MM))
    y = np.arange(len(c))
    for k, r in enumerate(c.itertuples()):
        ax.plot([r.published, r.alignqc], [k, k], color=GRID, lw=2, zorder=1)
    ax.scatter(c.random_mean, y, marker="|", s=60, color=INK2, label="random move, same size (mean)", zorder=2)
    ax.scatter(c.published, y, color=NEUTRAL, s=18, label="published", zorder=3)
    ax.scatter(c.alignqc, y, color=C[0], s=18, label="AlignQC corrected", zorder=4)
    for k, r in enumerate(c.itertuples()):
        ax.text(0.66, k, f"P = {r.random_p:.3f}" if r.random_p > 0 else "P < 0.005", va="center", fontsize=5.5, color=INK2)
    ax.set_yticks(y, c.lab, fontsize=5.5)
    ax.set_xlim(0.15, 0.72)
    ax.set_xlabel("Tissue-label agreement with the neighbouring section")
    ax.set_title("Flysta3D: the 12 gross corrections (P: corrected vs 200 random moves)", fontsize=6.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=5.5)
    grid(ax, "x")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "figS4_flysta3d_corrections")


if __name__ == "__main__":
    for f in (s1, s2, s3, s4):
        f()
    print("STEP 25 DONE")
