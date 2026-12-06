"""Step 24: main figures with tissue maps, 3D renderings and schematics (Figs 1, 2, 3, 6, 7, 8, 9).

    python scripts/24_figures_spatial.py [ROOT]

Uses results/23_panel_data (step 23) and the result tables. Writes results/24_figures/fig<N>_*.{pdf,png}.
Numbering of the upgraded set:
  1 problem  2 method  3 planted errors  4 six aligners (step 22)  5 calibration (step 22)
  6 3D reconstruction  7 biological consequences  8 published atlas audit  9 Xenium without truth
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.spatial import cKDTree

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PD = RES / "23_panel_data"
OUT = RES / "24_figures"
OUT.mkdir(parents=True, exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GOOD, CRIT, NEUTRAL, SURF = "#0ca30c", "#d03b3b", "#c3c2b7", "#f0efec"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MM = 1 / 25.4
CONF = LinearSegmentedColormap.from_list("conf", ["#c0302f", "#e34948", "#f3b3a6", SURF, "#9ec5f4", "#2a78d6", "#184f95"])
METH = {"chain_raw": ("Chained (standard)", C[1]), "chain_qc": ("Chained + AlignQC", C[2]),
        "graph_robust": ("Robust graph, no AlignQC", C[3]), "graph_qc": ("AlignQC-graph", C[0])}
ALABEL = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE*", "paste2": "PASTE2", "moscot": "moscot",
          "stalign": "STalign", "slat": "SLAT"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "axes.titlelocation": "left"})


def panel(ax, letter, x=-0.1, y=1.04, fig=None):
    if fig is not None:
        fig.text(x, y, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")
    else:
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def off(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scalebar(ax, x0, y0, length, label, flip=False):
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + length / 2, y0 + (-1 if flip else 1) * length * 0.12, label, ha="center",
            va="top" if flip else "bottom", fontsize=5.5)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


# ---------------------------------------------------------------- data
AL = np.load(PD / "allen3d.npz", allow_pickle=True)
DIVN = list(AL["division_names"])
DIVC = np.array([c if c not in ("#FFFFFF", "#000000") else "#e3e2dc" for c in AL["division_colors"]])
DIVC[[i for i, n in enumerate(DIVN) if n in ("cbf", "cm", "eps", "fiber tracts-unassigned", "lfbs", "mfbs", "scwm")]] = "#d6d5ce"
HLC = DIVC.copy()
HLC[DIVN.index("CB")] = "#d4b800"
MAJOR = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
FULL = {"Isocortex": "Isocortex", "OLF": "Olfactory areas", "HPF": "Hippocampal formation", "CTXsp": "Cortical subplate",
        "STR": "Striatum", "PAL": "Pallidum", "TH": "Thalamus", "HY": "Hypothalamus", "MB": "Midbrain", "P": "Pons",
        "MY": "Medulla", "CB": "Cerebellum"}
TRUTH_XY = AL["xy|truth"]
SECT = AL["section"]
ZPOS = AL["z"]
DIV = AL["division"]


def division_legend(ax_or_fig, loc="lower center", bbox=(0.5, 0.0), ncol=6, fig=False):
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc=DIVC[DIVN.index(d)], mec="none", label=FULL[d]) for d in MAJOR]
    h.append(Line2D([], [], marker="o", ls="", ms=4, mfc="#d6d5ce", mec="none", label="Fibre tracts / ventricles"))
    tgt = ax_or_fig
    tgt.legend(handles=h, loc=loc, bbox_to_anchor=bbox, ncol=ncol, handletextpad=0.1, columnspacing=0.9,
               fontsize=5.5)


HL = ["HPF", "STR", "TH", "CB", "HY"]


def brain3d(ax, xy, title, box=None):
    """Point cloud (x = anterior-posterior, y = medial-lateral, z = dorsal up); five structures in CCF colours,
    the rest as a faint grey shell."""
    X, Y, Z = ZPOS / 1000, xy[:, 0] / 1000, -xy[:, 1] / 1000
    keep = np.ones(len(X), bool)
    if box is not None:
        keep = (Y > box[0]) & (Y < box[1]) & (Z > box[2]) & (Z < box[3])
    hl = np.isin(DIV, [DIVN.index(d) for d in HL])
    rest = np.flatnonzero(keep & ~hl)[::5]
    ax.scatter(X[rest], Y[rest], Z[rest], s=0.12, c="#cfcec7", lw=0, alpha=0.25, depthshade=False, rasterized=True)
    sel = np.flatnonzero(keep & hl)
    ax.scatter(X[sel], Y[sel], Z[sel], s=0.35, c=HLC[DIV[sel]], lw=0, alpha=0.95, depthshade=False, rasterized=True)
    ax.set_box_aspect((12, 10.5, 7.5))
    ax.set_xlim(0.5, 12.5)
    ax.set_ylim(0, 11)
    ax.set_zlim(-9.5, -1.5)
    ax.view_init(elev=24, azim=-62)
    ax.set_axis_off()
    ax.text2D(0.5, 0.93, title, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)


def hl_legend(fig, x, y, ncol=6):
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc=HLC[DIVN.index(d)], mec="none", label=FULL[d]) for d in HL]
    h.append(Line2D([], [], marker="o", ls="", ms=4, mfc="#cfcec7", mec="none", label="rest of brain"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(x, y), ncol=ncol, handletextpad=0.1, columnspacing=0.9,
               fontsize=5.5)


def reslice(ax, xy, title, offset=1300.0, half=100.0):
    mid = np.median(TRUTH_XY[:, 0])
    sel = np.abs(xy[:, 0] - (mid + offset)) < half
    ax.scatter(ZPOS[sel] / 1000, -xy[sel, 1] / 1000, s=1.6, c=DIVC[DIV[sel]], lw=0, marker="s", rasterized=True)
    ax.set_xlim(0.4, 12.6)
    ax.set_ylim(-9.3, -1.6)
    ax.set_aspect("equal")
    off(ax)
    ax.set_title(title, fontsize=6.5, loc="center")


# ================================================================ Fig 2 method
def box(ax, x, y, w, h, text, fc="white", ec=INK2, fs=6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.7))


# ================================================================ Fig 1 problem
def schematic_stack(ax):
    """Serial sections -> aligner -> 3D atlas -> AlignQC: confidence for every section."""
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 40)
    off(ax)
    for k in range(5):
        x0, y0 = 2 + k * 3.0, 9 + k * 2.2
        ax.add_patch(Polygon([[x0, y0], [x0 + 11, y0], [x0 + 15, y0 + 9], [x0 + 4, y0 + 9]], closed=True,
                             fc=["#cde2fb", "#9ec5f4"][k % 2], ec=INK2, lw=0.5))
    ax.text(13, 3, "Serial sections\n(expression + slide coordinates)", ha="center", va="center", fontsize=6)
    arrow(ax, (31, 20), (38, 20))
    box(ax, 39, 14, 13, 12, "Aligner\nPASTE, moscot,\nSTalign, SLAT…", fs=5.5)
    arrow(ax, (53.5, 20), (60, 20))
    for k in range(5):
        x0, y0 = 62 + k * 1.2, 10 + k * 3.2
        ax.add_patch(Polygon([[x0, y0], [x0 + 11, y0], [x0 + 15, y0 + 5], [x0 + 4, y0 + 5]], closed=True,
                             fc="#cde2fb", ec=INK2, lw=0.5))
    ax.text(70, 3, "3D atlas", ha="center", va="center", fontsize=6)
    ax.text(82, 21, "?", fontsize=15, color=CRIT, fontweight="bold", ha="center", va="center")
    ax.text(70, 36.5, "Today: no aligner says whether a placement is right", ha="center", fontsize=6, color=CRIT)
    arrow(ax, (86, 20), (93, 20))
    box(ax, 94, 14, 12, 12, "AlignQC\n(label-free)", fc="#e6f0fc", ec=C[0], fs=6)
    arrow(ax, (107.5, 20), (112, 20))
    cols = [C[0], C[0], CRIT, C[0], C[0]]
    for k in range(5):
        x0, y0 = 113 + k * 1.2, 10 + k * 3.2
        ax.add_patch(Polygon([[x0, y0], [x0 + 11, y0], [x0 + 15, y0 + 5], [x0 + 4, y0 + 5]], closed=True,
                             fc="#cde2fb" if cols[k] == C[0] else "#f3b3a6", ec=cols[k], lw=0.6))
    ax.text(121, 3, "confidence for every section;\nerrors (red) corrected", ha="center", va="center", fontsize=6)


def fig1():
    E = np.load(PD / "allen_edges.npz", allow_pickle=True)
    FIG = plt.figure(figsize=(180 * MM, 202 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[150, 52])
    ax0 = fig.add_axes([0.02, 0.79, 0.96, 0.19])
    schematic_stack(ax0)
    panel(None, "a", fig=fig, x=0.0, y=0.965)
    names = list(E["aligners"])
    desc = {"paste_1.4.0": "solver failure", "fgw_correct": "180° flip", "paste2": "mirror image"}
    for k, n in enumerate(names):
        info = E[f"{n}|info"]
        fig.text(0.04 + k * 0.325, 0.735, f"{ALABEL[n]}: {desc.get(n, '')}  (error {info[2] / 1000:.1f} mm)",
                 fontsize=6.5, fontweight="bold")
        for r, (key, ttl) in enumerate((("B_raw", "aligner output"), ("B_truth", "truth"))):
            ax = fig.add_axes([0.03 + k * 0.325 + r * 0.155, 0.47, 0.15, 0.25])
            A, B = E[f"{n}|A"], E[f"{n}|{key}"]
            ax.scatter(A[:, 0], -A[:, 1], s=0.5, c="#d6d5ce", lw=0, rasterized=True)
            ax.scatter(B[:, 0], -B[:, 1], s=0.5, c=DIVC[E[f"{n}|divB"]], lw=0, alpha=0.85, rasterized=True)
            cx, cy = A[:, 0].mean(), -A[:, 1].mean()
            ax.set_xlim(cx - 5600, cx + 5600)
            ax.set_ylim(cy - 5600, cy + 5600)
            ax.set_aspect("equal")
            off(ax)
            ax.text(0.5, 0.02, ttl, transform=ax.transAxes, ha="center", fontsize=6, color=INK2)
            if k == 0 and r == 0:
                scalebar(ax, cx - 5300, cy + 4800, 2000, "2 mm")
    panel(None, "b", fig=fig, x=0.0, y=0.735)
    fig.text(0.04, 0.755, "Section B (CCF division colours) placed on its neighbour A (grey); Allen brain MERFISH",
             fontsize=6, color=INK2)
    keys = [("truth", "Truth (CCF registration)"), ("paste_1.4.0|chain_raw", "PASTE 1.4.0, chained"),
            ("fgw_correct|chain_raw", "PASTE*, chained")]
    for k, (key, ttl) in enumerate(keys):
        ax = fig.add_axes([-0.01 + k * 0.33, 0.03, 0.36, 0.44], projection="3d")
        brain3d(ax, AL[f"xy|{key}"], ttl, box=(-2, 13, -11, 0))
    panel(None, "c", fig=fig, x=0.0, y=0.445)
    fig.text(0.04, 0.445, "Whole-brain reconstructions from 50 sections; five structures shown in CCF colours",
             fontsize=6, color=INK2)
    hl_legend(fig, 0.2, 0.0)
    ev = {"DLPFC": pd.read_csv(RES / "13_eval_v0.4" / "dlpfc.csv"), "Allen": pd.read_csv(RES / "13_eval_v0.4" / "allen.csv")}
    order = ["PASTE 1.4.0", "PASTE objective (correct solver)", "PASTE2", "moscot", "STalign", "SLAT"]
    short = ["PASTE 1.4.0", "PASTE*", "PASTE2", "moscot", "STalign", "SLAT"]
    d1 = bot.add_axes([0.08, 0.2, 0.38, 0.62])
    fail = {"DLPFC": ev["DLPFC"].rel_quality_before < 0.7, "Allen": ev["Allen"].sym_error_before > 500}
    for j, (ds, col) in enumerate((("DLPFC", C[0]), ("Allen", C[1]))):
        t = ev[ds]
        v = [fail[ds][t.aligner == a].sum() for a in order]
        n = [(t.aligner == a).sum() for a in order]
        d1.bar(np.arange(6) + (j - 0.5) * 0.38, v, width=0.36, color=col, label=f"{ds} ({len(t)} alignments)")
        for k in range(6):
            d1.text(k + (j - 0.5) * 0.38, v[k] + 0.2, f"{v[k]}/{n[k]}", ha="center", fontsize=5, color=INK2)
    d1.set_xticks(range(6), short, fontsize=6)
    d1.set_ylabel("Failed alignments")
    d1.set_title("Every aligner fails on real benchmarks", loc="left", fontsize=6.5)
    d1.legend(loc="upper right", fontsize=5.5)
    grid(d1)
    panel(None, "d", fig=bot, x=0.0, y=0.9)
    e1 = bot.add_axes([0.58, 0.2, 0.4, 0.62])
    allv = pd.concat([ev["DLPFC"], ev["Allen"]])
    cats = [("none", "verified / unchanged", NEUTRAL), ("fine", "fine adjustment suggested", "#9ec5f4"),
            ("gross_uncertain", "gross change suggested", "#eda100"), ("gross", "gross error corrected", C[0])]
    left = np.zeros(6)
    for key, lab, col in cats:
        v = np.array([((allv.aligner == a) & (allv.change == key)).sum() / (allv.aligner == a).sum() for a in order])
        e1.barh(np.arange(6), v, left=left, color=col, height=0.62, label=lab, edgecolor="white", lw=0.8)
        left += v
    e1.set_yticks(range(6), short, fontsize=6)
    e1.invert_yaxis()
    e1.set_xlim(0, 1)
    e1.set_xlabel("Fraction of the aligner's 23 alignments")
    e1.set_title("What AlignQC reports for each aligner", loc="left", fontsize=6.5, pad=26)
    e1.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2, fontsize=5, handlelength=1, columnspacing=0.7)
    e1.spines["left"].set_visible(False)
    e1.tick_params(axis="y", length=0)
    panel(None, "e", fig=bot, x=0.5, y=0.9)
    save(FIG, "fig1_problem")


def fig2():
    FIG = plt.figure(figsize=(180 * MM, 208 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[160, 48])
    ax = fig.add_axes([0.01, 0.70, 0.98, 0.27])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    off(ax)
    box(ax, 0.5, 11, 13, 9, "Any alignment\nsections A, B\n+ coordinates", fc="#f9f9f7")
    arrow(ax, (14.5, 15.5), (17.5, 15.5))
    box(ax, 18, 11, 13, 9, "Joint expression\nembedding\n(PCA + smoothing)", fc="#f9f9f7")
    arrow(ax, (32, 17.5), (35.5, 23))
    arrow(ax, (32, 13.5), (35.5, 8))
    box(ax, 36, 19, 20, 9, "Spot confidence\nvs 300 random placements\n+ local block matching", fc="#e6f0fc", ec=C[0])
    box(ax, 36, 2, 20, 9, "Pose audit\nrotation × translation ×\nhandedness search", fc="#e6f0fc", ec=C[0])
    arrow(ax, (57, 23.5), (61.5, 23.5))
    arrow(ax, (57, 6.5), (61.5, 6.5))
    box(ax, 62, 19, 15, 9, "Confidence map\nand pair score", fc="white")
    box(ax, 62, 2, 15, 9, "Decision\n(effect-size margins,\nmounting prior)", fc="white")
    arrow(ax, (78, 23.5), (82, 18))
    arrow(ax, (78, 6.5), (82, 12))
    box(ax, 82.5, 6, 17, 18, "Outputs\n• verified\n• gross error → corrected\n• uncertain → suggested\n• handedness unverifiable\n• weights for 3D graphs",
        fc="#f9f9f7", fs=5.5)
    ax.text(0.5, 29.5, "AlignQC: label-free, works on the output of any aligner", fontsize=6.5, color=INK2, va="top")
    panel(None, "a", fig=fig, x=0.0, y=0.965)
    # b: confidence maps, Allen edge before/after
    E = np.load(PD / "allen_edges.npz", allow_pickle=True)
    n = "fgw_correct"
    for k, (key, ck, ttl) in enumerate((("B_raw", "conf_raw", "PASTE* output (180° flip)"),
                                        ("B_qc", "conf_qc", "after AlignQC correction"))):
        a_ = fig.add_axes([0.02 + k * 0.2, 0.36, 0.19, 0.29])
        A, B = E[f"{n}|A"], E[f"{n}|{key}"]
        a_.scatter(A[:, 0], -A[:, 1], s=0.5, c="#e3e2dc", lw=0, rasterized=True)
        im = a_.scatter(B[:, 0], -B[:, 1], s=0.7, c=E[f"{n}|{ck}"], cmap=CONF, vmin=0, vmax=1, lw=0, rasterized=True)
        cx, cy = A[:, 0].mean(), -A[:, 1].mean()
        a_.set_xlim(cx - 5800, cx + 5800)
        a_.set_ylim(cy - 5800, cy + 5800)
        a_.set_aspect("equal")
        off(a_)
        a_.set_title(f"{ttl}\nmean confidence {np.nanmean(E[f'{n}|{ck}']):.2f}", fontsize=6, loc="left")
    cax = fig.add_axes([0.06, 0.345, 0.3, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_ticklabels(["0 (worse than random)", "0.5 (chance)", "1"])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_visible(False)
    panel(None, "b", fig=fig, x=0.0, y=0.655)
    # c: pose landscapes
    L = np.load(PD / "landscape.npz")
    ang = L["angles"]
    sets = [("dlpfc", "Human DLPFC (Visium)"), ("zhuang", "Mouse brain, sagittal"), ("allen", "Mouse brain, coronal")]
    for k, (key, ttl) in enumerate(sets):
        a_ = fig.add_axes([0.47 + k * 0.175, 0.39, 0.15, 0.24])
        y = L[key]
        a_.plot(ang, y[0], color=C[0], lw=1.2, label="as aligned")
        a_.plot(ang, y[1], color=C[1], lw=1.2, label="mirrored")
        gap = y[0].max() - y[1].max()
        a_.annotate("", xy=(5, y[1].max()), xytext=(5, y[0].max()), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
        a_.text(14, (y[0].max() + y[1].max()) / 2, f"gap {gap:.2f}", fontsize=5.5, va="center")
        a_.set_xticks([0, 90, 180, 270, 360])
        a_.set_xlim(0, 360)
        a_.set_ylim(0, 1.02)
        a_.set_xlabel("Rotation (°)")
        if k == 0:
            a_.set_ylabel("Pose score")
            a_.legend(loc="upper right", fontsize=5.5, handlelength=1.2)
        else:
            a_.set_yticklabels([])
        verdict = "handedness called" if abs(gap) >= 0.1 else "unverifiable: abstain"
        a_.set_title(f"{ttl}\n{verdict}", fontsize=6, loc="left", color=INK if abs(gap) >= 0.1 else CRIT)
        grid(a_)
    panel(None, "c", fig=fig, x=0.43, y=0.655)
    # d: decision rules strip
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.25])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 25)
    off(ax)
    rules = [("Current pose is the best pose", "verified", "#e6f0fc", C[0]),
             ("Gross change (mirror, >20°,\n>500 µm) raises score ≥ 0.1", "corrected\nautomatically", "#e7f5e7", GOOD),
             ("Gross change, smaller gain", "suggested;\ncompeting edge in 3D graph", "#fdf3dc", "#c98500"),
             ("|chirality gap| < 0.1\nor self-symmetry ≥ 0.9", "handedness\nunverifiable", "#fbe4e1", CRIT),
             ("Unverifiable and the aligner reflected\nthe slide coordinates", "reflection undone\n(mounting prior)", "#e7f5e7", GOOD)]
    for k, (cond, act, fc, ec) in enumerate(rules):
        x = 0.5 + k * 19.9
        ax.add_patch(FancyBboxPatch((x, 9), 18.6, 12, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
        ax.text(x + 9.3, 17.6, cond, ha="center", va="center", fontsize=5.1)
        ax.text(x + 9.3, 11.8, act, ha="center", va="center", fontsize=5.4, fontweight="bold", color=INK)
    ax.text(0.5, 4.5, "Decision rules use effect sizes calibrated on 1,407 real alignments; bootstrap P values are reported but do not decide.",
            fontsize=6, color=INK2)
    panel(None, "d", fig=fig, x=0.0, y=0.285)
    E2 = np.load(PD / "allen_edges.npz", allow_pickle=True)
    for k, n in enumerate(E2["aligners"]):
        h = bot.add_axes([0.06 + k * 0.155, 0.22, 0.13, 0.6])
        for key, col, lab in (("conf_raw", CRIT, "aligner output"), ("conf_qc", C[0], "after AlignQC")):
            v = E2[f"{n}|{key}"]
            v = v[np.isfinite(v)]
            h.hist(v, bins=np.linspace(0, 1, 21), color=col, alpha=0.55, density=True, label=lab)
        h.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        h.set_title(ALABEL[n], fontsize=6)
        h.set_xlabel("Spot confidence", fontsize=6)
        h.set_yticks([])
        if k == 0:
            h.set_ylabel("Density")
            h.legend(loc="upper left", fontsize=5, handlelength=1)
    panel(None, "e", fig=bot, x=0.0, y=0.92)
    bot.text(0.06, 0.92, "Spot confidence of the three failed Allen alignments in Fig. 1b, before and after correction", fontsize=6,
             color=INK2)
    s_ = bot.add_axes([0.58, 0.05, 0.4, 0.85])
    s_.set_xlim(-1300, 1300)
    s_.set_ylim(-1150, 1150)
    s_.set_aspect("equal")
    off(s_)
    rr = np.random.default_rng(3)
    pts = rr.normal(0, 520, (500, 2))
    s_.scatter(pts[:, 0], pts[:, 1], s=1.5, c="#d6d5ce", lw=0)
    s_.add_patch(plt.Circle((0, 0), 300, fc="#e6f0fc", ec=C[0], lw=0.9))
    s_.scatter([0], [0], s=14, c=C[0], zorder=3)
    for rad in (200, 450, 800):
        for a_ in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            s_.scatter(rad * np.cos(a_), rad * np.sin(a_), s=3, c=C[1], lw=0, zorder=3)
    s_.add_patch(plt.Circle((450 * np.cos(np.pi / 6), 450 * np.sin(np.pi / 6)), 300, fc="none", ec=C[1], lw=0.6, ls=(0, (2, 1.5))))
    s_.text(0, -1080, "local check: the 300 µm patch around a spot is scored at 84 offsets\n(orange, 100–1,000 µm); local rank = fraction of offsets that fit worse",
            ha="center", fontsize=5.5, color=INK2)
    s_.text(-1250, 1050, "f", fontsize=9, fontweight="bold", va="top")
    save(FIG, "fig2_method")


# ================================================================ Fig 3 planted errors (upgraded)
def fig3():
    D = np.load(PD / "dlpfc_planted.npz", allow_pickle=True)
    s = pd.read_csv(RES / "03_benchmark_v0.2" / "02b_fgw" / "spot_auroc.csv")
    s = s[s.label == "geometric"].dropna(subset=["auroc_combined"])
    p = pd.read_csv(RES / "03_benchmark_v0.2" / "02b_fgw" / "pair_scores.csv")
    FIG = plt.figure(figsize=(180 * MM, 178 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[128, 50])
    layers = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
    lcol = dict(zip(layers, BLUES))
    xa, la = D["xa"], D["la"]
    conds = [("reference", "Correct alignment"), ("rot45", "Rotated 45°"), ("rot180", "Rotated 180°"),
             ("mirror", "Mirrored"), ("tear", "Local tear (300 µm)")]
    ax = fig.add_axes([0.0, 0.56, 0.17, 0.37])
    ax.scatter(xa[:, 0], -xa[:, 1], s=1.2, c=[lcol.get(l, "#e3e2dc") for l in la], lw=0, rasterized=True)
    ax.set_aspect("equal")
    off(ax)
    ax.set_title("Reference section A\n(manual layers, eval. only)", fontsize=6, loc="left")
    h = [Line2D([], [], marker="s", ls="", ms=4, mfc=lcol[l], mec="none", label=l.replace("Layer", "L")) for l in layers]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=5.5, handletextpad=0.1,
              columnspacing=0.6)
    for k, (key, ttl) in enumerate(conds):
        a_ = fig.add_axes([0.19 + k * 0.163, 0.56, 0.155, 0.37])
        x, cf = D[f"x|{key}"], D[f"conf|{key}"]
        a_.scatter(xa[:, 0], -xa[:, 1], s=0.8, c="#e3e2dc", lw=0, rasterized=True)
        im = a_.scatter(x[:, 0], -x[:, 1], s=1.0, c=cf, cmap=CONF, vmin=0, vmax=1, lw=0, rasterized=True)
        if key == "tear":
            pt = D["patch"]
            cx_, cy_ = x[pt, 0].mean(), -x[pt, 1].mean()
            rr = np.max(np.hypot(x[pt, 0] - cx_, -x[pt, 1] - cy_)) * 1.05
            a_.add_patch(plt.Circle((cx_, cy_), rr, fc="none", ec=INK, lw=0.7, ls=(0, (2, 1.5))))
        a_.set_aspect("equal")
        a_.set_xlim(xa[:, 0].min() - 400, xa[:, 0].max() + 400)
        a_.set_ylim(-xa[:, 1].max() - 400, -xa[:, 1].min() + 400)
        off(a_)
        a_.set_title(f"{ttl}\nmean confidence {np.nanmean(cf):.2f}", fontsize=6, loc="left")
    cax = fig.add_axes([0.42, 0.535, 0.3, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_ticklabels(["0", "0.5 (chance)", "1"])
    cb.set_label("Spot confidence of section B (label-free)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_visible(False)
    panel(None, "a", fig=fig, x=0.0, y=0.95)
    # b: AUROC heatmap (condition x pair type) + dots
    order = ["rot180", "rot90", "rot45", "rot15", "rot5", "mirror", "tear0", "tear1", "tear2"]
    names = {"rot180": "Rotation 180°", "rot90": "Rotation 90°", "rot45": "Rotation 45°", "rot15": "Rotation 15°",
             "rot5": "Rotation 5°", "mirror": "Mirror", "tear0": "Tear 1", "tear1": "Tear 2", "tear2": "Tear 3"}
    types = [("adjacent_10um", "Adjacent\n(10 µm)"), ("distant_300um", "300 µm\napart"), ("cross_donor", "Different\ndonor")]
    M = np.array([[s[(s.condition == o) & (s.type == t)].auroc_combined.median() for t, _ in types] for o in order])
    b = fig.add_axes([0.1, 0.08, 0.2, 0.36])
    hm = b.imshow(M, cmap=LinearSegmentedColormap.from_list("b", [SURF] + BLUES[1:]), vmin=0.5, vmax=1, aspect="auto")
    for i in range(len(order)):
        for j in range(3):
            b.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.85 else INK)
    b.set_yticks(range(len(order)), [names[o] for o in order])
    b.set_xticks(range(3), [t[1] for t in types], fontsize=5.5)
    b.tick_params(length=0)
    for sp in b.spines.values():
        sp.set_visible(False)
    b.set_title("Median spot-level AUROC", fontsize=6.5)
    panel(b, "b", x=-0.62, y=1.04)
    # c: pair-level confidence vs rotation
    c = fig.add_axes([0.42, 0.08, 0.25, 0.36])
    ang = {"reference": 0, "rot5": 5, "rot15": 15, "rot45": 45, "rot90": 90, "rot180": 180}
    q = p[p.condition.isin(ang)].copy()
    q["deg"] = q.condition.map(ang)
    for t, (ty, lab), col in zip(range(3), types, C[:3]):
        for _, g in q[q.type == ty].groupby(["A", "B"]):
            g = g.sort_values("deg")
            c.plot(g.deg, g.mean_conf, color=col, lw=0.5, alpha=0.45)
        m = q[q.type == ty].groupby("deg").mean_conf.median()
        c.plot(m.index, m.values, color=col, lw=1.8, marker="o", ms=2.5, label=lab.replace("\n", " "))
    c.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    c.set_xscale("symlog", linthresh=5)
    c.set_xticks([0, 5, 15, 45, 90, 180], ["0", "5", "15", "45", "90", "180"])
    c.set_xlabel("Planted rotation (°)")
    c.set_ylabel("Mean spot confidence of pair")
    c.legend(loc="lower left")
    grid(c)
    panel(c, "c", x=-0.3, y=1.04)
    # d: confidence vs layer error for tear
    d = fig.add_axes([0.76, 0.08, 0.22, 0.36])
    for key, col, lab in (("reference", C[0], "correct"), ("rot45", C[1], "rotated 45°"), ("rot180", C[7], "rotated 180°")):
        v = D[f"conf|{key}"]
        v = v[np.isfinite(v)]
        d.hist(v, bins=np.linspace(0, 1, 26), histtype="step", color=col, lw=1.2, density=True, label=lab)
    d.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    d.set_xlabel("Spot confidence")
    d.set_ylabel("Density")
    d.set_title("Spot confidence distribution (pair in a)", fontsize=6)
    d.legend(loc="upper left")
    grid(d)
    panel(d, "d", x=-0.3, y=1.04)
    sa = pd.read_csv(RES / "03_benchmark_v0.2" / "02b_fgw" / "spot_auroc.csv")
    sa = sa[(sa.label == "geometric") & (sa.type == "adjacent_10um")]
    conds = ["rot180", "rot90", "rot45", "rot15", "rot5", "mirror", "tear0", "tear1", "tear2"]
    nm = ["180°", "90°", "45°", "15°", "5°", "mirror", "tear 1", "tear 2", "tear 3"]
    ab = bot.add_axes([0.07, 0.22, 0.52, 0.62])
    for j, (col_, lab, cc_) in enumerate((("auroc_conf_sm", "global confidence", C[2]), ("auroc_local_rank", "local rank", C[1]),
                                          ("auroc_combined", "combined (AlignQC)", C[0]))):
        v = [sa[sa.condition == c_][col_].median() for c_ in conds]
        ab.bar(np.arange(len(conds)) + (j - 1) * 0.27, v, width=0.25, color=cc_, label=lab)
    ab.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ab.set_ylim(0.4, 1.0)
    ab.set_xticks(range(len(conds)), nm, fontsize=6)
    ab.set_ylabel("Median spot AUROC\n(adjacent pairs)")
    ab.set_title("Ablation: global and local checks are complementary", loc="left", fontsize=6.5, pad=14)
    ab.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=5.5)
    grid(ab)
    panel(None, "e", fig=bot, x=0.0, y=0.92)
    for k, (key, ttl) in enumerate((("conf|tear", "global confidence"), ("lrank|tear", "local rank"))):
        mp = bot.add_axes([0.66 + k * 0.17, 0.08, 0.16, 0.78])
        x = D["x|tear"]
        mp.scatter(x[:, 0], -x[:, 1], s=0.9, c=D[key], cmap=CONF, vmin=0, vmax=1, lw=0, rasterized=True)
        pt = D["patch"]
        cx_, cy_ = x[pt, 0].mean(), -x[pt, 1].mean()
        rr_ = np.max(np.hypot(x[pt, 0] - cx_, -x[pt, 1] - cy_)) * 1.05
        mp.add_patch(plt.Circle((cx_, cy_), rr_, fc="none", ec=INK, lw=0.7, ls=(0, (2, 1.5))))
        mp.set_aspect("equal")
        off(mp)
        inside = np.nanmean(D[key][pt])
        mp.set_title(f"Tear: {ttl}\ninside patch {inside:.2f}", fontsize=6, loc="left")
    panel(None, "f", fig=bot, x=0.63, y=0.92)
    save(FIG, "fig3_planted_errors")


# ================================================================ Fig 6 3D reconstruction
def fig6():
    FIG = plt.figure(figsize=(180 * MM, 207 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[155, 52])
    keys = [("truth", "Truth"), ("paste_1.4.0|chain_raw", "Chained (standard)"),
            ("paste_1.4.0|graph_robust", "Robust graph, no AlignQC"), ("paste_1.4.0|graph_qc", "AlignQC-graph")]
    secs = pd.read_csv(RES / "16_graph_AllenMERFISH_v0.4b" / "sections.csv")
    for k, (key, ttl) in enumerate(keys):
        ax = fig.add_axes([-0.01 + k * 0.25, 0.64, 0.27, 0.33], projection="3d")
        sub = "" if key == "truth" else f"\nmedian error {secs[key].median():,.0f} µm"
        brain3d(ax, AL[f"xy|{key}"], ttl + sub, box=(-2, 13, -11, 0))
    fig.text(0.03, 0.975, "Allen brain: 50 coronal sections reconstructed from PASTE 1.4.0 alignments", fontsize=6, color=INK2)
    panel(None, "a", fig=fig, x=0.0, y=0.965)
    hl_legend(fig, 0.15, 0.615)
    a = fig.add_axes([0.07, 0.37, 0.52, 0.2])
    for m, (lab, col) in METH.items():
        a.plot(secs.z_um / 1000, secs[f"paste_1.4.0|{m}"], color=col, lw=1.4 if m == "graph_qc" else 0.9, marker="o",
               ms=1.8, label=lab, zorder=3 if m == "graph_qc" else 2)
    a.plot(secs.z_um / 1000, secs.floor_um, color=INK2, lw=0.8, ls=(0, (2, 2)), label="Best rigid fit")
    a.set_yscale("log")
    a.set_ylim(15, 1e5)
    a.set_xlabel("Section position, anterior → posterior (mm)")
    a.set_ylabel("Section error (µm)")
    a.legend(loc="upper left", ncol=3, columnspacing=1, fontsize=5.5)
    grid(a)
    panel(a, "b", x=-0.11, y=1.0)
    for k, (key, ttl) in enumerate(keys):
        ax = fig.add_axes([0.02 + k * 0.152, 0.09, 0.145, 0.17])
        reslice(ax, AL[f"xy|{key}"], ttl)
    fig.text(0.03, 0.29, "Virtual sagittal section through each reconstruction (1.3 mm lateral of the midline), CCF colours",
             fontsize=6, color=INK2)
    panel(None, "c", fig=fig, x=0.0, y=0.285)
    h = [Line2D([], [], marker="s", ls="", ms=3.5, mfc=DIVC[DIVN.index(d)], mec="none", label=d) for d in MAJOR]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=12, handletextpad=0.05,
               columnspacing=0.55, fontsize=5.2)
    sets = [("Allen", "16_graph_AllenMERFISH_v0.4b", 1.0), ("Zhuang sag.", "16_graph_Zhuang-ABCA-3_v0.4b", 1.0),
            ("Zhuang cor.", "16_graph_Zhuang-ABCA-1_v0.4b", 1.0), ("Hypothal.", "16_graph_mHypothalamus_v0.4b", 7.954)]
    algs = ["paste_1.4.0", "fgw_correct", "paste2"]
    meths = ["chain_raw", "chain_qc", "graph_robust", "graph_qc"]
    M = np.array([[pd.read_csv(RES / f / "sections.csv")[f"{al_}|{m}"].median() / u for m in meths]
                  for _, f, u in sets for al_ in algs])
    rows = [f"{s_[0]} · {ALABEL[al_]}" for s_ in sets for al_ in algs]
    h_ = fig.add_axes([0.80, 0.09, 0.18, 0.48])
    h_.imshow(np.log10(M), cmap=LinearSegmentedColormap.from_list("e", ["#184f95", "#6da7ec", SURF, "#f3b3a6", "#c0302f"]),
              vmin=1.3, vmax=4, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            h_.text(j, i, f"{v:.0f}" if v < 1e4 else f"{v / 1000:.0f}k", ha="center", va="center", fontsize=5,
                    color="white" if (np.log10(v) < 1.9 or np.log10(v) > 3.4) else INK)
    h_.set_yticks(range(len(rows)), rows, fontsize=5.5)
    h_.set_xticks(range(4), ["Chained", "Chained\n+QC", "Robust\ngraph", "AlignQC\ngraph"], fontsize=5.3)
    h_.tick_params(length=0)
    for sp in h_.spines.values():
        sp.set_visible(False)
    h_.set_title("Median section error (µm),\nall series", fontsize=6.5, loc="left")
    panel(h_, "d", x=-0.95, y=1.06)
    e6 = bot.add_axes([0.07, 0.22, 0.25, 0.65])
    for m, (lab, col) in METH.items():
        r_ = []
        for _, f, u in sets:
            t = pd.read_csv(RES / f / "sections.csv")
            for al_ in algs:
                r_.append((t[f"{al_}|{m}"] / u) / np.maximum(t.floor_um / u, 1e-9) if t.floor_um.median() / u > 1 else t[f"{al_}|{m}"] / u / 30)
        v = np.sort(np.concatenate(r_))
        e6.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.4 if m == "graph_qc" else 0.9, label=lab)
    e6.set_xscale("log")
    e6.set_xlim(0.5, 300)
    e6.set_xlabel("Section error / best rigid error")
    e6.set_ylabel("Cumulative fraction of sections")
    e6.set_title("All series and aligners", loc="left", fontsize=6.5)
    grid(e6, "both")
    panel(None, "e", fig=bot, x=0.0, y=0.92)
    edg = pd.read_csv(RES / "16_graph_AllenMERFISH_v0.4b" / "edges.csv")
    f6 = bot.add_axes([0.42, 0.22, 0.25, 0.65])
    for al_, col in zip(algs, (C[1], C[6], C[2])):
        g_ = edg[edg.aligner == al_]
        f6.scatter(g_.score_raw, g_.err_raw, s=4, color=col, alpha=0.6, lw=0, rasterized=True, label=ALABEL[al_])
    f6.legend(loc="upper right", fontsize=5, markerscale=2)
    f6.set_yscale("log")
    f6.set_xlabel("AlignQC score of the edge (label-free)")
    f6.set_ylabel("Edge error vs truth (µm)")
    from scipy.stats import spearmanr as _sp
    f6.set_title(f"Allen: {len(edg)} pairwise edges, ρ = {_sp(edg.score_raw, edg.err_raw)[0]:.2f}", loc="left", fontsize=6.5)
    grid(f6, "both")
    panel(None, "f", fig=bot, x=0.36, y=0.92)
    g6 = bot.add_axes([0.77, 0.22, 0.2, 0.65])
    sgrid = np.linspace(0, 1, 200)
    g6.plot(sgrid, np.clip((sgrid - 0.5) / 0.4, 0.05, 1) ** 2, color=C[0], lw=1.5)
    hv, he = np.histogram(edg.score_qc, bins=30, range=(0, 1))
    g6.bar(he[:-1], hv / hv.max() * 0.9, width=he[1] - he[0], align="edge", color=NEUTRAL, alpha=0.6, label="edges (scaled)")
    g6.legend(loc="upper left", fontsize=5)
    g6.set_xlabel("Edge confidence score")
    g6.set_ylabel("Edge weight in the graph")
    g6.set_title("Confidence → weight", loc="left", fontsize=6.5)
    grid(g6, "both")
    panel(None, "g", fig=bot, x=0.71, y=0.92)
    save(FIG, "fig6_reconstruction")


# ================================================================ Fig 7 biological consequences
def annotate(xy):
    lab = np.empty(len(xy), dtype=np.int16)
    for n in np.unique(SECT):
        i = np.flatnonzero(SECT == n)
        d, j = cKDTree(TRUTH_XY[i]).query(xy[i], distance_upper_bound=150)
        ok = np.isfinite(d)
        l = np.full(len(i), -1, dtype=np.int16)
        l[ok] = DIV[i[j[ok]]]
        lab[i] = l
    return lab


def fig7():
    FIG = plt.figure(figsize=(180 * MM, 200 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[150, 50])
    keys = [("paste_1.4.0|chain_raw", "chained"), ("paste_1.4.0|graph_robust", "robust graph"),
            ("paste_1.4.0|graph_qc", "AlignQC-graph")]
    sec_id = 30
    i = np.flatnonzero(SECT == sec_id)
    ax = fig.add_axes([0.01, 0.66, 0.23, 0.28])
    ax.scatter(TRUTH_XY[i, 0], -TRUTH_XY[i, 1], s=1.6, c=DIVC[DIV[i]], lw=0, marker="s", rasterized=True)
    ax.set_aspect("equal")
    off(ax)
    ax.set_title(f"True CCF divisions\n(section at {ZPOS[i[0]] / 1000:.1f} mm)", fontsize=6, loc="left")
    acc = {}
    for k, (key, ttl) in enumerate(keys):
        lab = annotate(AL[f"xy|{key}"])
        acc[key] = lab
        a_ = fig.add_axes([0.255 + k * 0.245, 0.66, 0.23, 0.28])
        cc = np.array([DIVC[l] if l >= 0 else "#ffffff" for l in lab[i]])
        a_.scatter(TRUTH_XY[i, 0], -TRUTH_XY[i, 1], s=1.6, c=cc, lw=0, marker="s", rasterized=True)
        wrong = lab[i] != DIV[i]
        a_.scatter(TRUTH_XY[i[wrong], 0], -TRUTH_XY[i[wrong], 1], s=0.3, c=INK, lw=0, rasterized=True)
        a_.set_aspect("equal")
        off(a_)
        a_.set_title(f"Atlas annotation after {ttl}\n{100 * wrong.mean():.0f}% of bins mislabelled (black dots)",
                     fontsize=6, loc="left")
    panel(None, "a", fig=fig, x=0.0, y=0.95)
    h = [Line2D([], [], marker="s", ls="", ms=3.5, mfc=DIVC[DIVN.index(d)], mec="none", label=FULL[d]) for d in MAJOR]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.585), ncol=6, handletextpad=0.05,
               columnspacing=0.8, fontsize=5.5)
    rows = [("paste_1.4.0|chain_raw", "Chained"), ("paste_1.4.0|graph_robust", "Robust graph"),
            ("paste_1.4.0|graph_qc", "AlignQC-graph"), ("fgw_correct|chain_raw", "PASTE*, chained")]
    for key, _ in rows:
        if key not in acc:
            acc[key] = annotate(AL[f"xy|{key}"])
    M = np.array([[np.mean(acc[key][DIV == DIVN.index(d)] == DIVN.index(d)) for d in MAJOR] for key, _ in rows])
    b = fig.add_axes([0.1, 0.33, 0.5, 0.18])
    b.imshow(M, cmap=LinearSegmentedColormap.from_list("acc", ["#c0302f", "#f3b3a6", SURF, "#9ec5f4", "#184f95"]),
             vmin=0, vmax=1, aspect="auto")
    for r in range(M.shape[0]):
        for j in range(M.shape[1]):
            b.text(j, r, f"{M[r, j]:.2f}", ha="center", va="center", fontsize=5.3,
                   color="white" if M[r, j] < 0.2 or M[r, j] > 0.8 else INK)
    b.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=6)
    b.set_xticks(range(len(MAJOR)), MAJOR, fontsize=5.8)
    b.tick_params(length=0)
    for sp in b.spines.values():
        sp.set_visible(False)
    b.set_title("Bins of each division given the correct label (all 50 sections)", fontsize=6.5, loc="left")
    panel(b, "b", x=-0.17, y=1.08)
    q = pd.read_csv(RES / "21b_regions_AllenMERFISH" / "metrics.csv").set_index("reconstruction")
    groups = ["paste_1.4.0", "fgw_correct", "paste2"]
    ms = ["chain_raw", "graph_robust", "graph_qc"]
    for ci, (metric, ttl) in enumerate((("division_accuracy", "Correct division, all bins"),
                                        ("division_marker_recall", "Top-10 marker genes recovered"))):
        ax = fig.add_axes([0.08 + ci * 0.28, 0.07, 0.23, 0.17])
        w = 0.26
        for k, al_ in enumerate(groups):
            for j, m in enumerate(ms):
                ax.bar(k + (j - 1) * w, q.loc[f"{al_}|{m}", metric], width=w * 0.9, color=METH[m][1])
        orc = q.loc["rigid_oracle", metric]
        ax.axhline(orc, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(2.5, orc + 0.02, "best rigid", ha="right", va="bottom", fontsize=5.5, color=INK2)
        ax.set_xticks(range(3), [ALABEL[g] for g in groups], fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_title(ttl, fontsize=6.5, loc="left")
        grid(ax)
        if ci == 0:
            ax.set_ylabel("Fraction")
            panel(ax, "c", x=-0.3, y=1.08)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=METH[m][1], label=METH[m][0]) for m in ms], loc="lower left",
               bbox_to_anchor=(0.07, -0.005), ncol=3, handlelength=1, fontsize=5.5)
    mk = pd.read_csv(RES / "21b_regions_AllenMERFISH" / "markers_division.csv", index_col=0)
    truth = [g.strip() for g in mk.loc["PAL", "truth"].split(",")]
    d = fig.add_axes([0.67, 0.06, 0.32, 0.46])
    off(d)
    d.set_title("Pallidum: top-10 marker genes", fontsize=6.5, loc="left")
    cols = [("truth", "Truth"), ("paste_1.4.0|graph_robust", "Robust\ngraph"), ("paste_1.4.0|graph_qc", "AlignQC-\ngraph")]
    for j, (key, lab) in enumerate(cols):
        genes = [g.strip() for g in str(mk.loc["PAL", key]).split(",")]
        x0 = 0.02 + j * 0.33
        d.text(x0, 0.97, lab, fontsize=6, fontweight="bold", va="top", transform=d.transAxes)
        for r_, g in enumerate(genes[:10]):
            ok = g in truth
            y0 = 0.81 - r_ * 0.068
            if j and not ok:
                d.add_patch(Rectangle((x0 - 0.01, y0 - 0.052), 0.3, 0.058, transform=d.transAxes, fc="#fbe4e1", ec="none"))
            d.text(x0, y0, g if len(g) < 12 else g[:10] + "…", fontsize=6, va="top", transform=d.transAxes,
                   color=INK if ok or j == 0 else CRIT)
    d.text(0.02, 0.0, "Shaded: not a true pallidal marker. The robust graph\nmixes in striatal genes (Isl1, Bcl11b, Sp9, Penk, Drd1).",
           fontsize=5.5, color=INK2, transform=d.transAxes, va="bottom")
    panel(d, "d", x=-0.04, y=1.03)
    secs7 = pd.read_csv(RES / "16_graph_AllenMERFISH_v0.4b" / "sections.csv")
    e7 = bot.add_axes([0.08, 0.22, 0.36, 0.65])
    for key, (lab, col) in [("paste_1.4.0|chain_raw", METH["chain_raw"]), ("paste_1.4.0|graph_robust", METH["graph_robust"]),
                            ("paste_1.4.0|graph_qc", METH["graph_qc"]), ("fgw_correct|chain_raw", ("PASTE* chained", C[6]))]:
        lab_ = acc[key]
        mis = [np.mean(lab_[SECT == n] != DIV[SECT == n]) for n in range(len(secs7))]
        e7.scatter(secs7[key], mis, s=7, color=col, alpha=0.8, lw=0, label=lab)
    e7.set_xscale("log")
    e7.set_xlabel("Section error (µm)")
    e7.set_ylabel("Bins mislabelled")
    e7.set_title("Section error predicts annotation error", loc="left", fontsize=6.5)
    e7.legend(loc="lower right", fontsize=5, markerscale=1.5)
    grid(e7, "both")
    panel(None, "e", fig=bot, x=0.0, y=0.92)
    f7 = bot.add_axes([0.56, 0.22, 0.4, 0.65])
    ms7 = ["chain_raw", "graph_robust", "graph_qc"]
    for j, m in enumerate(ms7):
        for k, (metric, lab) in enumerate((("structure_accuracy", "structure label"), ("structure_marker_recall", "structure markers"))):
            v = [q.loc[f"{al_}|{m}", metric] for al_ in groups]
            f7.scatter(np.full(3, k * 4 + j) + np.linspace(-0.18, 0.18, 3), v, s=16, color=METH[m][1], lw=0, zorder=3)
        for k, metric in enumerate(("structure_accuracy", "structure_marker_recall")):
            f7.hlines(q.loc["rigid_oracle", metric], k * 4 - 0.4, k * 4 + 2.4, color=INK2, lw=0.7, ls=(0, (2, 2)))
    f7.set_xlim(-0.6, 7)
    f7.set_ylim(0, 1)
    f7.set_xticks([1, 5], ["Correct structure (139)", "Structure marker genes"], fontsize=6)
    f7.set_ylabel("Fraction")
    f7.set_title("Finer anatomy: 139 CCF structures (dots: three aligners; dashed: best rigid)", loc="left", fontsize=6.5)
    f7.legend(handles=[Line2D([], [], marker="o", ls="", color=METH[m][1], ms=4, label=METH[m][0]) for m in ms7],
              loc="lower right", fontsize=5)
    grid(f7)
    panel(None, "f", fig=bot, x=0.5, y=0.92)
    save(FIG, "fig7_biology")


# ================================================================ Fig 8 Flysta3D
def fig8():
    emb = "16.57h_E16-18h_a_new"
    F = np.load(PD / f"flysta_{emb}.npz", allow_pickle=True)
    t = F["tissue"]
    show = {"CNS": C[1], "midgut": C[2], "fat body": C[6], "muscle": C[0]}
    z = F["z"]
    zc = float(F["corrected_z"][0])
    zs = np.unique(z)
    za = zs[np.searchsorted(zs, zc) - 1]
    zn = zs[np.searchsorted(zs, zc) + 1]
    top = ["epidermis", "CNS", "muscle", "midgut", "foregut", "fat body", "salivary gland"]
    tcol = dict(zip(top, C[:7]))
    cc = np.array([tcol.get(x, "#d6d5ce") for x in t])
    FIG = plt.figure(figsize=(180 * MM, 198 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[150, 48])
    allxy = np.vstack([F["xy_pub"][np.isin(z, [za, zc, zn])], F["xy_cor"][np.isin(z, [za, zc, zn])]])
    lo, hi = allxy.min(0) - 10, allxy.max(0) + 10
    for r, (key, ttl) in enumerate((("xy_pub", "Published"), ("xy_cor", "AlignQC"))):
        xy = F[key]
        for k, zz in enumerate((za, zc, zn)):
            ax = fig.add_axes([0.06 + k * 0.145, 0.735 - r * 0.215, 0.14, 0.2])
            m = z == zz
            ax.scatter(xy[m, 0], xy[m, 1], s=0.9, c=cc[m], lw=0, rasterized=True)
            if zz != za:
                hx, hy = _hull(xy[z == za])
                ax.plot(hx, hy, color=INK2, lw=0.6, ls=(0, (2, 1.5)))
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            off(ax)
            if zz == zc:
                for sp in ("top", "bottom", "left", "right"):
                    ax.spines[sp].set_visible(True)
                    ax.spines[sp].set_color(CRIT if r == 0 else C[0])
                    ax.spines[sp].set_linewidth(0.9)
            if r == 0:
                ax.set_title(f"section {zz:.0f}" + (" (flagged)" if zz == zc else ""), fontsize=6, loc="center",
                             color=CRIT if zz == zc else INK)
            if k == 0:
                ax.text(-0.08, 0.5, ttl, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=6.5)
    fig.text(0.03, 0.97, f"Drosophila embryo {emb.split('_')[0]} (Flysta3D, Stereo-seq): consecutive sections",
             fontsize=6, color=INK2)
    panel(None, "a", fig=fig, x=0.0, y=0.965)
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc=tcol[x], mec="none", label=x) for x in top]
    h.append(Line2D([], [], marker="o", ls="", ms=4, mfc="#d6d5ce", mec="none", label="other"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.04, 0.47), ncol=4, fontsize=5.5, handletextpad=0.1,
               columnspacing=0.8)
    ia, ib = np.flatnonzero(z == za), np.flatnonzero(z == zc)
    for k, (key, ttl) in enumerate((("xy_pub", "Published"), ("xy_cor", "AlignQC-corrected"))):
        xy = F[key]
        _, j = cKDTree(xy[ia]).query(xy[ib])
        agree = t[ia][j] == t[ib]
        ax = fig.add_axes([0.53 + k * 0.235, 0.53, 0.22, 0.36])
        ax.scatter(xy[ia, 0], xy[ia, 1], s=1.0, c="#e3e2dc", lw=0, rasterized=True)
        ax.scatter(xy[ib[agree], 0], xy[ib[agree], 1], s=1.4, c=C[0], lw=0, rasterized=True)
        ax.scatter(xy[ib[~agree], 0], xy[ib[~agree], 1], s=1.4, c=CRIT, lw=0, rasterized=True)
        ax.set_aspect("equal")
        off(ax)
        ax.set_title(f"{ttl}\n{100 * agree.mean():.0f}% of cells match the tissue below", fontsize=6, loc="left")
    fig.text(0.53, 0.968, f"Section {zc:.0f} on section {za:.0f} (grey): does each cell sit on its own tissue type?",
             fontsize=6, color=INK2)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, mfc=C[0], mec="none", label="same tissue"),
                        Line2D([], [], marker="o", ls="", ms=4, mfc=CRIT, mec="none", label="different tissue")],
               loc="lower left", bbox_to_anchor=(0.6, 0.47), ncol=2, fontsize=5.5, handletextpad=0.1)
    panel(None, "b", fig=fig, x=0.5, y=0.965)
    p = pd.read_csv(RES / "17_flysta3d_v0.4" / "pairs.csv")
    ctl = pd.read_csv(RES / "17_flysta3d_v0.4" / "control.csv")
    e = pd.read_csv(RES / "21c_flysta_bio" / "embryos.csv")
    a = fig.add_axes([0.11, 0.08, 0.16, 0.3])
    cat = pd.Series(np.select([p.change == "gross", p.change == "gross_uncertain", p.change == "fine"],
                              ["Gross error", "Uncertain", "Fine adj."], "Verified"))
    order = ["Verified", "Fine adj.", "Uncertain", "Gross error"]
    v = cat.value_counts().reindex(order).fillna(0)
    a.barh(range(4), v.values, color=[NEUTRAL, NEUTRAL, NEUTRAL, CRIT], height=0.6)
    for k, x in enumerate(v.values):
        a.text(x + 5, k, f"{int(x)}", va="center", fontsize=6)
    a.set_yticks(range(4), order)
    a.invert_yaxis()
    a.set_xlabel("Section pairs")
    a.set_title(f"{len(p)} published pairs, {p.embryo.nunique()} embryos", fontsize=6.5, loc="left")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    panel(a, "c", x=-0.62, y=1.06)
    b = fig.add_axes([0.39, 0.08, 0.22, 0.3])
    for r in ctl.itertuples():
        b.plot([0, 1, 2], [r.published, r.alignqc, r.random_mean], color=C[0], lw=0.6, alpha=0.6, marker="o", ms=2)
    b.plot([0, 1, 2], [ctl.published.median(), ctl.alignqc.median(), ctl.random_mean.median()], color=INK, lw=1.6, marker="o", ms=4)
    b.set_xticks([0, 1, 2], ["Published", "AlignQC", "Random\nmove"])
    b.set_ylabel("Tissue agreement,\nneighbouring sections")
    b.set_title("12 gross corrections (P = 0.00024)", fontsize=6.5, loc="left")
    b.set_xlim(-0.3, 2.3)
    grid(b)
    panel(b, "d", x=-0.42, y=1.06)
    c = fig.add_axes([0.73, 0.08, 0.19, 0.3])
    e = e.sort_values("median_gene_r_pub")
    for k, r in enumerate(e.itertuples()):
        c.plot([r.median_gene_r_pub, r.median_gene_r_cor], [k, k], color=GRID, lw=1.5, zorder=1)
        c.scatter(r.median_gene_r_pub, k, color=NEUTRAL, s=14, zorder=2, lw=0)
        c.scatter(r.median_gene_r_cor, k, color=C[0], s=14, zorder=3, lw=0)
        c.text(1.03, k, f"{r.genes_improved}/{r.n_genes}", va="center", fontsize=5.2, color=INK2, transform=c.get_yaxis_transform())
    c.text(1.03, len(e) - 0.4, "genes up", fontsize=5.2, color=INK2, va="bottom", transform=c.get_yaxis_transform())
    c.set_yticks(range(len(e)), [s_.split("_")[0] for s_ in e.embryo], fontsize=5.5)
    c.set_xlim(0, 0.08)
    c.set_xlabel("Median cross-section gene corr.")
    c.set_title("Gene continuity (9/9 embryos up)", fontsize=6.5, loc="left")
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=NEUTRAL, ms=4, label="Published"),
                      Line2D([], [], marker="o", ls="", color=C[0], ms=4, label="Corrected")], loc="lower right", fontsize=5.5)
    grid(c, "x")
    panel(c, "e", x=-0.4, y=1.06)
    p8 = pd.read_csv(RES / "17_flysta3d_v0.4" / "pairs.csv")
    embs = sorted(p8.embryo.unique(), key=lambda e_: float(e_.split("h_")[0]))
    f8 = bot.add_axes([0.07, 0.3, 0.9, 0.55])
    cats = [("none", "verified", NEUTRAL), ("fine", "fine adjustment", "#9ec5f4"), ("gross_uncertain", "uncertain", "#eda100"),
            ("gross", "gross error", CRIT)]
    bottom_ = np.zeros(len(embs))
    for key, lab, col in cats:
        v = np.array([((p8.embryo == e_) & (p8.change == key)).sum() for e_ in embs])
        f8.bar(np.arange(len(embs)), v, bottom=bottom_, color=col, width=0.75, label=lab, edgecolor="white", lw=0.5)
        bottom_ += v
    f8.set_xticks(range(len(embs)), [e_.split("_")[0] for e_ in embs], rotation=90, fontsize=5)
    f8.set_ylabel("Section pairs")
    f8.set_title("Audit of all 29 published embryos, ordered by developmental time", loc="left", fontsize=6.5)
    f8.legend(loc="upper left", ncol=4, fontsize=5.5)
    grid(f8)
    panel(None, "f", fig=bot, x=0.0, y=0.92)
    save(FIG, "fig8_published_atlas")


def _hull(xy):
    from scipy.spatial import ConvexHull
    h = ConvexHull(xy)
    v = np.r_[h.vertices, h.vertices[:1]]
    return xy[v, 0], xy[v, 1]


# ================================================================ Fig 9 Xenium
def fig9():
    Xn = np.load(PD / "xenium.npz", allow_pickle=True)
    q = pd.read_csv(RES / "20_xenium" / "alignqc.csv").set_index("aligner")
    order = ["stalign", "paste2", "moscot", "slat", "fgw_correct", "paste_1.4.0"]
    lab = [ALABEL[n] for n in order]
    FIG = plt.figure(figsize=(180 * MM, 162 * MM))
    fig, bot = FIG.subfigures(2, 1, height_ratios=[112, 50])
    xa = Xn["xa"]
    for k, n in enumerate(order):
        ax = fig.add_axes([0.005 + k * 0.165, 0.55, 0.16, 0.3])
        xb, cf = Xn[f"xb|{n}"], Xn[f"conf|{n}"]
        ax.scatter(xa[:, 0], xa[:, 1], s=0.35, c="#e3e2dc", lw=0, rasterized=True)
        ax.add_patch(Rectangle((xa[:, 0].min(), xa[:, 1].min()), np.ptp(xa[:, 0]), np.ptp(xa[:, 1]), fc="none", ec=INK2,
                               lw=0.5, ls=(0, (2, 2))))
        im = ax.scatter(xb[:, 0], xb[:, 1], s=0.5, c=cf, cmap=CONF, vmin=0, vmax=1, lw=0, rasterized=True)
        ax.set_xlim(-1600, 9000)
        ax.set_ylim(-1600, 8600)
        ax.set_aspect("equal")
        off(ax)
        r = q.loc[n]
        verdict = "verified" if r.change == "none" else "flagged"
        ax.set_title(f"{ALABEL[n]}\nscore {r.pair_score:.2f} · {verdict}", fontsize=6, loc="center",
                     color=C[0] if verdict == "verified" else INK)
        if k == 0:
            scalebar(ax, 200, -1300, 2000, "2 mm")
    cax = fig.add_axes([0.35, 0.49, 0.3, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_ticklabels(["0", "0.5 (chance)", "1"])
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_visible(False)
    fig.text(0.5, 0.51, "Spot confidence of Rep2 placed on Rep1 (grey; dashed box = extent of Rep1)", fontsize=6, ha="center")
    fig.text(0.03, 0.955, "Two adjacent sections of a human breast cancer (10x Xenium); no ground truth exists",
             fontsize=6, color=INK2)
    panel(None, "a", fig=fig, x=0.0, y=0.95)
    chk = {}
    for line in (RES / "20_xenium" / "check.txt").read_text().splitlines()[1:7]:
        f = line.split()
        chk[f[0]] = dict(zip(["change", "o0", "o1", "l0", "l1", "s0", "s1"], f[1:]))
    ag = pd.read_csv(RES / "20_xenium" / "agreement_raw.csv", index_col=0)
    hm = fig.add_axes([0.08, 0.1, 0.22, 0.28])
    M = ag.loc[order, order].to_numpy() / 1000
    hm.imshow(M, cmap=LinearSegmentedColormap.from_list("d", [SURF] + BLUES[1:]), vmin=0, vmax=1.6)
    for i in range(6):
        for j in range(6):
            hm.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.3, color="white" if M[i, j] > 1 else INK)
    hm.set_xticks(range(6), lab, rotation=45, ha="right", fontsize=5.5)
    hm.set_yticks(range(6), lab, fontsize=5.5)
    hm.tick_params(length=0)
    for sp in hm.spines.values():
        sp.set_visible(False)
    hm.set_title("Distance between placements (mm)", fontsize=6.5, loc="left")
    panel(hm, "b", x=-0.45, y=1.08)
    b = fig.add_axes([0.45, 0.1, 0.2, 0.28])
    for k, n in enumerate(order):
        b.barh(k, q.loc[n, "pair_score"], color=C[0] if n == "stalign" else NEUTRAL, height=0.6)
        b.text(q.loc[n, "pair_score"] + 0.005, k, f"{q.loc[n, 'pair_score']:.2f}", va="center", fontsize=6)
    b.set_yticks(range(6), lab, fontsize=6)
    b.invert_yaxis()
    b.set_xlim(0.4, 0.82)
    b.set_xlabel("AlignQC pair score (label-free)")
    b.set_title("AlignQC ranks STalign first", fontsize=6.5, loc="left")
    grid(b, "x")
    panel(b, "c", x=-0.42, y=1.08)
    c = fig.add_axes([0.78, 0.1, 0.2, 0.28])
    for k, n in enumerate(order):
        l0, l1 = float(chk[n]["l0"]), float(chk[n]["l1"])
        if abs(l1 - l0) > 0.01:
            c.annotate("", xy=(l1, k), xytext=(l0, k), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.7))
        c.scatter(l1, k, facecolor="white", edgecolor=INK, s=14, zorder=3, lw=0.8)
        c.scatter(l0, k, color=C[0] if n == "stalign" else C[1], s=14, zorder=4, lw=0)
    c.axvline(1 / 12, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    c.set_yticks(range(6), lab, fontsize=6)
    c.invert_yaxis()
    c.set_xlim(0.05, 0.42)
    c.set_xlabel("Cell-state agreement with Rep1")
    c.set_title("Independent check", fontsize=6.5, loc="left")
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=C[1], ms=4, label="as aligned"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4, label="AlignQC suggestion")],
             loc="upper left", fontsize=5.2)
    c.set_xlabel("Cell-state agreement with Rep1\n(not used by AlignQC)")
    grid(c, "x")
    panel(c, "d", x=-0.42, y=1.08)
    e9 = bot.add_axes([0.08, 0.22, 0.4, 0.65])
    vals = [Xn[f"conf|{n}"][np.isfinite(Xn[f"conf|{n}"])] for n in order]
    vp = e9.violinplot(vals, positions=range(6), showmedians=True, widths=0.8)
    for k, b_ in enumerate(vp["bodies"]):
        b_.set_facecolor(C[0] if order[k] == "stalign" else NEUTRAL)
        b_.set_alpha(0.7)
    for part in ("cmedians", "cbars", "cmins", "cmaxes"):
        vp[part].set_color(INK2)
        vp[part].set_linewidth(0.7)
    e9.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    e9.set_xticks(range(6), lab, fontsize=6)
    e9.set_ylabel("Spot confidence")
    e9.set_title("Spot confidence of overlapping Rep2 bins", loc="left", fontsize=6.5)
    grid(e9)
    panel(None, "e", fig=bot, x=0.0, y=0.92)
    f9 = bot.add_axes([0.6, 0.22, 0.36, 0.65])
    for n in order:
        o0, o1, l0, l1 = (float(chk[n][k]) for k in ("o0", "o1", "l0", "l1"))
        col = C[0] if n == "stalign" else C[1]
        f9.annotate("", xy=(o1, l1), xytext=(o0, l0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.6))
        f9.scatter(o0, l0, s=18, color=col, zorder=3, lw=0)
        if n in ("stalign", "paste2"):
            f9.text(o0 + 0.004, l0 + 0.006, ALABEL[n], fontsize=5.5, color=INK2)
    f9.text(0.995, 0.128, "PASTE, PASTE*,\nmoscot, SLAT", fontsize=5.5, color=INK2, ha="right", va="bottom")
    f9.set_xlabel("Fraction of Rep2 overlapping Rep1")
    f9.set_ylabel("Cell-state agreement")
    f9.set_title("Full overlap is not agreement (arrows: AlignQC suggestion)", loc="left", fontsize=6.5)
    grid(f9, "both")
    panel(None, "f", fig=bot, x=0.53, y=0.92)
    save(FIG, "fig9_xenium")


if __name__ == "__main__":
    which = sys.argv[2:] if len(sys.argv) > 2 else ["1", "2", "3", "6", "7", "8", "9"]
    for w in which:
        globals()[f"fig{w}"]()
    print("STEP 24 DONE")
