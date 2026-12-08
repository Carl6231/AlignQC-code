"""Compose the manuscript figures: 8 main and 27 supplementary multi-panel figures.

Every panel is drawn by the existing figure functions (build_*_figures.py) from the retained result tables.
This script only changes where the panels go: it intercepts figure creation, routes each panel to a composite
figure according to PLAN, re-letters the panels and lays them out on a common 12-column grid with one style.
It writes figures/Figure_<n>.{png,pdf}, figures/Figure_S<n>.{png,pdf} and figures/panel_map.csv, which
records where every former panel went (used by remap_manuscript.py).

    python manuscript/compose_figures.py
"""
import re
import string
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import Bbox, ScaledTranslation

import build_figures as bf
import build_extended_figures as be
import build_biology_v06_figures as bb
import build_cluster_figures as bc
import build_conformal_figures as bk
import build_dlpfc_coverage_figures as bd
import build_holdout_conformal_figures as bh
import build_v06_rerun_figures as bv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
WIDTH = 9.0          # canvas width in inches; placed at 180 mm in the manuscript
COLS = 12
SCALE = 0.76
UNLETTERED = {"Image_planted_errors", "Figure_S26_evidence_coverage"}   # keep their own internal labels         # natural panel height -> canvas height
INK = "#1f2a33"

STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
         "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
         "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
         "axes.titleweight": "bold", "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
         "ytick.major.size": 2.5, "lines.solid_capstyle": "round", "legend.frameon": False,
         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "figure.dpi": 100, "figure.max_open_warning": 0}

# function -> names of the figures it draws, in drawing order
SOURCES = [
    (bf.method, ["Figure_1_method"]), (bf.development, ["Figure_2_development"]), (bf.baselines, ["Figure_3_baselines"]),
    (bf.landmarks, ["Figure_5_landmarks"]), (bf.holdout, ["Figure_7_holdout_decisions"]),
    (bf.graphs, ["Figure_8_graph_ablation"]), (bf.supplementary, ["Figure_S2_published_atlases", "Figure_S3_robustness"]),
    (be.main_reconstruction, ["Figure_10_legacy_reconstruction"]), (be.main_biology, ["Figure_11_allen_biology"]),
    (be.main_fly, ["Figure_12_flysta_biology"]), (be.main_xenium, ["Figure_13_xenium"]),
    (be.main_fairness, ["Figure_4_fair_baselines"]), (be.main_gene_holdout, ["Figure_6_held_genes"]),
    (be.benchmark_details, ["Figure_S4_dlpfc_methods", "Figure_S5_allen_methods"]),
    (be.dataset_decisions, ["Figure_S6_dataset_decisions"]), (be.dataset_detection, ["Figure_S7_detection_by_dataset"]),
    (be.threshold_details, ["Figure_S8_budget_and_margins"]),
    (be.all_section_traces, ["Figure_S9_AllenMERFISH_sections", "Figure_S10_Zhuang_ABCA_1_sections",
                             "Figure_S11_Zhuang_ABCA_3_sections"]),
    (be.marker_details, ["Figure_S12_all_division_markers", "Figure_S13_structures_and_genes"]),
    (be.fly_details, ["Figure_S14_all_flysta_cases", "Figure_S15_flysta_gene_continuity"]),
    (be.openst_details, ["Figure_S16_openst_all_pairs"]), (be.negative_controls, ["Figure_S17_negative_controls"]),
    (be.vizgen_spatial, ["Figure_S18_vizgen_spatial", "Figure_S19_vizgen_spatial"]),
    (be.native_details, ["Figure_S20_native_stalign"]),
    (be.holdout_details, ["Figure_S21_holdout_edges", "Figure_S22_holdout_sections"]),
    (be.hypothalamus, ["Figure_S23_hypothalamus_layout"]), (be.runtime_details, ["Figure_S24_runtime_sensitivity"]),
    (be.gene_split_details, ["Figure_S25_held_gene_details"]), (be.coverage, ["Figure_S26_evidence_coverage"]),
    (be.planted_components, ["Figure_S27_planted_components"]), (be.dlpfc_sampling, ["Figure_S28_dlpfc_sampling"]),
    (bk.build, ["Figure_9_conformal", "Figure_S29_calibration_risks", "Figure_S30_calibration_support"]),
    (bh.build, ["Figure_14_external_conformal", "Figure_S31_external_conformal_edges",
                "Figure_S32_external_conformal_limits"]),
    (bb.build, ["Figure_15_biology_v06", "Figure_S33_allen_biology_v06", "Figure_S34_flysta_genes_v06",
                "Figure_S35_flysta_tissues_v06", "Figure_S36_allen_geometry_v06"]),
    (bc.build, ["Figure_16_subject_dependence", "Figure_S37_cluster_bootstrap", "Figure_S38_subject_calibration"]),
    (bd.build, ["Figure_S39_dlpfc_coverage_diagnosis", "Figure_S40_dlpfc_source_calibration"]),
    (bv.build, ["Figure_S41_v06_development_rerun"]),
]

def draw_decks(axes):
    """Fig. 4a: the same eight Allen sections as aligned, after expression-based correction, and at the reference."""
    from ga_assets import Brain, tilted_deck
    brain, ax = Brain(), axes[0]
    chosen = [20, 24, 26, 29, 30, 33, 35, 38]
    ax.set(xlim=(0, 150), ylim=(0, 22), aspect="equal")
    ax.axis("off")
    for k, (variant, label, colour) in enumerate([("before", "Before correction: three sections misplaced", "#D1495B"),
                                                  ("after", "After expression-based correction", "#2A9D8F"),
                                                  ("ref", "Registered reference", "#55657A")]):
        x0 = 6 + k * 50
        tilted_deck(ax, brain, variant, chosen, (x0 - .5, 12.6), 5.75, 1.5, s=.56)
        ax.text(x0 + 19.6, 1.2, label, fontsize=7.2, color=colour, ha="center", va="center", weight="bold")
    title(ax, "a", "Eight of the 50 Allen sections, coloured by brain region, under three placements")


SERIES_COLOURS = ["#355c96", "#238fa7", "#5dc6ad", "#e6b45d"]      # section order, as in results/46_slice_stacks


def draw_brain_series(axes):
    """Fig. 1: the five mouse-brain section series. The stacks come from the retained step-46 overview image;
    its labels are cut away and written again in the figure font."""
    ax = axes[0]
    image = plt.imread(ROOT / "results/46_slice_stacks/brain_series_overview.png")
    hgt = image.shape[0]
    image = image[int(.275 * hgt):int(.737 * hgt)]
    ax.imshow(image, interpolation="lanczos", extent=(0, 1, 0, image.shape[0] / image.shape[1]))
    ax.axis("off")
    top = image.shape[0] / image.shape[1]
    series = (("Allen MERFISH", 50, "development", True), ("ABCA-2", 54, "held out", True), ("ABCA-4", 3, "held out", True),
              ("ABCA-1", 66, "development", False), ("ABCA-3", 21, "development", False))
    for x, (name, n, role, corrected) in zip((.1075, .3036, .5, .696, .8925), series):
        ax.text(x, top + .004, f"{name}\n{n} sections, {role}", ha="center", va="bottom", fontsize=7, linespacing=1.15)
        ax.text(x, -.004, "after expression-based correction" if corrected else "registered reference", ha="center", va="top",
                fontsize=6.2, color="#55657A")
    ax.set(xlim=(0, 1), ylim=(-.035, top + .05))
    title(ax, "a", "Five MERFISH mouse-brain section series, coloured by section order")


def section_outline(xy):
    """Boundary segments of the sampled bins of one section; long bridges across tissue gaps are dropped."""
    from scipy.spatial import Delaunay, cKDTree
    distance = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    triangles = Delaunay(xy).simplices
    lengths = np.linalg.norm(xy[triangles] - xy[np.roll(triangles, 1, axis=1)], axis=2)
    triangles = triangles[lengths.max(1) <= 2.6 * distance]
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    return xy[edges[counts == 1]]


STACK_PANELS = [(4.3, 1.55), (2.05, 1.55)]                 # image sizes of the whole scene and of the stack alone, in canvas inches
STACK_ZOOM = 1.0


def draw_stack3d(axes):
    """Fig. 5: all 50 Allen sections in three dimensions under the three placements of the deck panel. The views share
    one camera and one scale: the first shows the whole scene, the other two the part of it that holds the stack. Each
    view is rendered off screen and placed as an image; the grey footprint is the stack projected onto the floor."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from ga_assets import Brain
    brain = Brain()
    flip = np.array([1, -1])                                # Brain() points image y down; the stack views use y up
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("sections", SERIES_COLOURS)
    every = np.vstack([p for v in ("before", "after", "ref") for p in brain.xy[v]]) * flip
    lo, hi = every.min(0), every.max(0)
    z = brain.depth - brain.depth.min()
    floor = -.16 * z.max()
    above = {v: int(sum(1000 * np.median(np.linalg.norm(a - b, axis=1)) > 500 for a, b in zip(brain.xy[v], brain.xy["ref"])))
             for v in ("before", "after")}
    table = pd.read_csv(ROOT / "results/26_ablation_AllenMERFISH_v0.6_fgw/sections.csv")
    table = table[table.aligner.eq("fgw_correct")]
    for v, policy in (("before", "raw_uniform"), ("after", "expression_uniform")):
        assert above[v] == int((table[table.policy.eq(policy)].reference_deviation_um > 500).sum()), (v, above[v])
    images = {}
    for variant in ("before", "after", "ref"):
        fig = Figure(figsize=(8.0, 5.0), dpi=420)
        FigureCanvasAgg(fig)
        fig.patch.set_alpha(0)
        view = fig.add_axes([0, 0, 1, 1], projection="3d")
        view.patch.set_alpha(0)
        for i, (xy, zi) in enumerate(zip(brain.xy[variant], z)):
            xy = xy * flip
            colour = cmap(i / (brain.n - 1))
            view.scatter(xy[:, 0], xy[:, 1], np.full(len(xy), floor), s=1.6, color="#d5dbe1", alpha=.22, linewidths=0, depthshade=False)
            view.scatter(xy[:, 0], xy[:, 1], np.full(len(xy), zi), s=1.6, color=colour, alpha=.36, linewidths=0, depthshade=False)
            boundary = section_outline(xy)
            segments = np.concatenate([boundary, np.full((*boundary.shape[:2], 1), zi)], axis=2)
            view.add_collection3d(Line3DCollection(segments, colors=[colour], linewidths=.75, alpha=.85))
        pad = (hi - lo) * .03
        view.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]), zlim=(floor, 1.04 * z.max()))
        view.set_box_aspect((*(hi - lo), z.max() - floor), zoom=STACK_ZOOM)
        view.view_init(elev=23, azim=-56)
        view.set_proj_type("ortho")
        view.set_axis_off()
        fig.canvas.draw()
        images[variant] = np.asarray(fig.canvas.buffer_rgba()).copy()

    def extent(names):
        mask = np.any([images[v][..., 3] > 8 for v in names], axis=0)
        rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        assert rows[0] > 0 and cols[0] > 0 and rows[-1] < mask.shape[0] - 1 and cols[-1] < mask.shape[1] - 1, "scene is cut by the canvas"
        return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    r0, r1, c0, c1 = extent(("before", "after", "ref"))
    _, _, s0, s1 = extent(("after", "ref"))
    wide, narrow = (w / h for w, h in STACK_PANELS)          # width over height of the whole scene and of the stack alone
    height = max(1.05 * (r1 - r0), 1.03 * (c1 - c0) / wide, 1.06 * (s1 - s0) / narrow)

    def window(image, centre, width):
        top, left = int(round((r0 + r1) / 2 - height / 2)), int(round(centre - width / 2))
        canvas = np.zeros((int(round(height)), int(round(width)), 4), np.uint8)
        rows = slice(max(top, 0), min(top + canvas.shape[0], image.shape[0]))
        cols = slice(max(left, 0), min(left + canvas.shape[1], image.shape[1]))
        canvas[rows.start - top:rows.stop - top, cols.start - left:cols.stop - left] = image[rows, cols]
        alpha = canvas[..., 3:] / 255
        return (canvas[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)

    spec = (("before", f"Aligner edges: {above['before']} of {brain.n} sections above 500 µm", "a", (c0 + c1) / 2, height * wide),
            ("after", f"After correction: {above['after']} of {brain.n}", "b", (s0 + s1) / 2, height * narrow),
            ("ref", "Registered reference", "c", (s0 + s1) / 2, height * narrow))
    for ax, (variant, label, letter, centre, width) in zip(axes, spec):
        ax.imshow(window(images[variant], centre, width), interpolation="lanczos")
        ax.axis("off")
        title(ax, letter, label)


def draw_region_calls(axes):
    """Fig. 6: one section, coloured by the atlas region read at each bin's reconstructed position."""
    from ga_assets import Brain, flat_section, region_calls
    brain, i = Brain(), 30
    spec = [("ref", "Atlas regions of one section"), ("before", "Regions read at the aligned position"),
            ("after", "Regions read after correction")]
    for ax, (variant, label), letter in zip(axes, spec, "abc"):
        colours, agree = (brain.colour[i], 1.0) if variant == "ref" else region_calls(brain, variant, i)
        flat_section(ax, brain.xy["ref"][i], colours, (0, 0), 1.0, s=5.5, halo=False)
        ax.set(xlim=(-6.6, 6.6), ylim=(-5.2, 5.2), aspect="equal")
        ax.axis("off")
        if variant != "ref":
            ax.text(0, -5.0, f"{100 * agree:.0f}% of bins receive their own region", fontsize=7, ha="center", va="center",
                    color="#D1495B" if agree < .5 else "#2A9D8F", weight="bold")
        title(ax, letter, label)


TOOLS = {"02_paste": "PASTE 1.4.0", "paste_1.4.0": "PASTE 1.4.0", "02b_fgw": "FGW", "fgw_correct": "FGW", "02c_paste2": "PASTE2",
         "paste2": "PASTE2", "02d_moscot": "moscot", "moscot": "moscot", "02e_stalign": "STalign", "stalign": "STalign",
         "02f_slat": "SLAT", "slat": "SLAT"}


def draw_problem(axes):
    """Fig. 1: how often real alignments fail, why similarity alone does not reveal it, and one failed pair."""
    from ga_assets import Brain, flat_section
    d = pd.read_csv(ROOT / "results/47_v06_development_comparison/expression/frame.csv", low_memory=False)
    d["tool"] = d.aligner.map(TOOLS)
    assert len(d) == 1317 and d.tool.notna().all() and int(d.failed_before.sum()) == 295
    ax = axes[0]
    g = d.groupby("tool").failed_before.agg(["sum", "count"]).loc[["PASTE 1.4.0", "FGW", "PASTE2", "moscot", "STalign", "SLAT"]]
    rate = 100 * g["sum"] / g["count"]
    ax.bar(range(6), rate, color=bf.RED, width=.62)
    for k, (r, n, m) in enumerate(zip(rate, g["sum"], g["count"])):
        ax.text(k, r + 1.0, f"{int(n)}/{int(m)}", ha="center", fontsize=6.3)
    ax.set(xticks=range(6), xticklabels=["PASTE\n1.4.0", "FGW", "PASTE2", "moscot", "STalign", "SLAT"], ylabel="Failed alignments (%)", ylim=(0, 36))
    ax.tick_params(axis="x", labelsize=6.3)
    ax.text(.98, .96, "295 of 1,317 overall (22%)", transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=bf.RED, weight="bold")
    title(ax, "a", "Reference-defined failures occur with all six aligners")
    ax = axes[1]
    ok, bad = d.loc[~d.failed_before, "expr_sim"], d.loc[d.failed_before, "expr_sim"]
    bins = np.linspace(-.5, .9, 36)
    ax.hist(ok, bins=bins, density=True, color=bf.BLUE, alpha=.55, label=f"Acceptable ({len(ok):,})")
    ax.hist(bad, bins=bins, density=True, color=bf.RED, alpha=.55, label=f"Failed ({len(bad)})")
    cut = float(np.quantile(bad, .9))
    flagged = 100 * float((ok <= cut).mean())
    ax.axvline(cut, color=INK, lw=.8, ls="--")
    ax.text(.03, .97, f"a cut-off that catches 90% of\nfailures also flags {flagged:.0f}% of\nacceptable alignments", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.3, color=INK, linespacing=1.2)
    ax.set(xlabel="Expression cosine similarity of the alignment", ylabel="Density", xlim=(-.5, .9))
    ax.legend(fontsize=6.3, loc="center left", bbox_to_anchor=(0, .52))
    title(ax, "b", "Expression similarity distributions overlap")
    ax = axes[2]
    brain = Brain()
    a, b = 29, 30
    for k, (variant, label, colour) in enumerate([("before", "as aligned", bf.RED), ("after", "after PoiseST", bf.GREEN)]):
        shift = brain.xy[variant][a].mean(0)
        flat_section(ax, brain.xy[variant][a] - shift, brain.colour[a], (k * 14.5, 0), 1.0, s=1.5)
        flat_section(ax, brain.xy[variant][b] - shift, brain.colour[b], (k * 14.5, 0), 1.0, s=1.5, alpha=.55, zorder=3.2, halo=False)
        ax.text(k * 14.5, -6.3, label, fontsize=7.2, ha="center", va="center", color=colour, weight="bold")
    ax.annotate("", (8.6, 0), (5.9, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=12))
    ax.set(xlim=(-7, 21.5), ylim=(-7.4, 5.6), aspect="equal")
    ax.axis("off")
    title(ax, "c", "One failed pair: neighbouring sections overlaid")


def draw_trace(axes):
    """Fig. 4: deviation of every Allen section from its registered position before and after correction."""
    from ga_assets import Brain
    brain, ax = Brain(), axes[0]
    before, after = [1000 * np.array([np.median(np.linalg.norm(brain.xy[v][i] - brain.xy["ref"][i], axis=1)) for i in range(brain.n)])
                     for v in ("before", "after")]
    table = pd.read_csv(ROOT / "results/26_ablation_AllenMERFISH_v0.6_fgw/sections.csv")
    table = table[table.aligner.eq("fgw_correct")]
    for values, policy in ((before, "raw_uniform"), (after, "expression_uniform")):
        np.testing.assert_allclose(values, table[table.policy.eq(policy)].sort_values("idx").reference_deviation_um, rtol=1e-3)
    x = np.arange(1, brain.n + 1)
    ax.vlines(x, np.minimum(before, after), np.maximum(before, after), color="#CBD2DA", lw=1.0, zorder=1)
    ax.scatter(x, before, s=17, color=bf.RED, zorder=3, label=f"Before correction: {int((before > 500).sum())} sections above 500 µm")
    ax.scatter(x, after, s=17, color=bf.GREEN, zorder=4, label=f"After correction: {int((after > 500).sum())}")
    ax.axhline(500, color=INK, lw=.7, ls=":")
    ax.set(yscale="log", xlabel="Section (posterior to anterior)", ylabel="Deviation from registered position (µm)", xlim=(0, brain.n + 1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    title(ax, "a", "All 50 Allen sections: reference deviation before and after correction")


def draw_division(axes):
    """Fig. 6: reference marker genes recovered in each brain division, raw chain versus expression-corrected graph."""
    r = pd.read_csv(ROOT / "results/41_allen_biology_v06/regions.csv")
    r = r[r.level.eq("division")]
    order = r[r.aligner.eq("reference") & r.policy.eq("registered")].sort_values("reference_bins", ascending=False).region.tolist()
    assert len(order) == len(set(order)) == 23
    get = lambda policy: r[r.aligner.eq("fgw_correct") & r.policy.eq(policy)].set_index("region").marker_hits.reindex(order)
    raw, qc = get("chain_raw"), get("expression_uniform")
    ax = axes[0]
    x = np.arange(len(order))
    ax.vlines(x, np.minimum(raw, qc), np.maximum(raw, qc), color="#CBD2DA", lw=1.6, zorder=1)
    ax.scatter(x, raw, s=24, color=bf.GRAY, zorder=3, label="Raw chain")
    ax.scatter(x, qc, s=24, color=bf.GREEN, zorder=4, label="Expression-corrected graph")
    gained, lost = int((qc > raw).sum()), int((qc < raw).sum())
    ax.text(.995, .97, f"more markers recovered in {gained} of {len(order)} divisions, fewer in {lost}", transform=ax.transAxes, ha="right",
            va="top", fontsize=6.6, color=INK)
    ax.set(xticks=x, xticklabels=order, ylabel="Reference top-10 markers recovered", ylim=(-.6, 10.9), xlim=(-.7, len(order) - .3))
    ax.set_xticklabels([o.replace("fiber tracts-unassigned", "fibre, other").replace("brain-unassigned", "brain, other") for o in order])
    ax.tick_params(axis="x", labelsize=6)
    ax.legend(fontsize=6.5, loc="lower left", ncol=2)
    title(ax, "a", "Marker genes recovered in each of the 23 brain divisions")


def draw_budget(axes):
    """Fig. 2: cosine correction at every intervention budget against the two AlignQC branches."""
    b = pd.read_csv(ROOT / "results/37_reviewer_comparisons/budgets.csv")
    b = b[~b.gross_only].sort_values("budget")
    points = []
    for branch, label, marker in (("expression", "PoiseST, expression only", "o"), ("mounting_prior", "PoiseST, with mounting assumption", "D")):
        t = pd.read_csv(ROOT / f"results/47_v06_development_comparison/{branch}/policies.csv").iloc[0]
        points.append((int(t.moved), int(t.worsened), int(t.failures_after), label, marker))
    assert [p[:3] for p in points] == [(108, 4, 202), (207, 2, 100)]
    for ax, column, ylabel, head, letter in ((axes[0], "worsened", "Alignments made worse", "Development outputs: worsenings at matched intervention counts", "a"),
                                            (axes[1], "failures_after", "Failures remaining", "Development outputs: failures remaining", "b")):
        ax.plot(b.moved, b[column], color=bf.GRAY, lw=1.6, label="Cosine-ranked moves", zorder=2)
        for moved, worse, left, label, marker in points:
            value = worse if column == "worsened" else left
            ax.scatter([moved], [value], s=46, color=bf.GREEN, marker=marker, zorder=4, edgecolors="white", lw=.6, label=label)
            cosine = float(np.interp(moved, b.moved, b[column]))
            ax.plot([moved, moved], [value, cosine], color=bf.GREEN, lw=.9, ls=":", zorder=3)
        if column == "failures_after":
            ax.axhline(295, color=INK, lw=.7, ls="--")
            ax.text(515, 299, "before any move: 295", fontsize=6.3, ha="right", va="bottom")
        ax.set(xlabel="Number of alignments moved", ylabel=ylabel, xlim=(0, 520))
        if column == "worsened":                    # one key for the pair of panels
            ax.legend(fontsize=6.3, loc="upper left")
        title(ax, letter, head)


def draw_pose_sets(axes):
    """Fig. 5: schematic of a candidate-pose set, drawn with real sections."""
    from ga_assets import Brain, flat_section, rotate
    brain, ax = Brain(), axes[0]
    ax.set(xlim=(0, 150), ylim=(-2.4, 26), aspect="equal")
    ax.axis("off")
    base, colours = brain.xy["ref"][30], brain.colour[30]
    cases = [("Score separation: one pose is kept", [(0, False, .95, True), (180, False, .30, False), (0, True, .42, False)], bf.GREEN),
             ("Ambiguous: several poses are kept", [(0, False, .93, True), (0, True, .90, True), (180, False, .30, False)], bf.GOLD),
             ("Acting needs more than a small set", [(0, False, .62, True), (180, False, .58, False)], bf.RED)]
    for k, (head, poses, colour) in enumerate(cases):
        x0 = 6 + k * 50
        ax.text(x0 + 19, 24.2, head, fontsize=7.4, weight="bold", color=INK, ha="center", va="center")
        for j, (deg, mirror, score, kept) in enumerate(poses):
            x = x0 + 5 + j * 14.5
            flat_section(ax, rotate(base, deg, mirror), colours, (x, 13.6), .98, s=.33, alpha=1.0 if kept else .28)
            ax.add_patch(plt.Rectangle((x - 5, 5.6), 10, 1.3, fc="#E3E8EE", ec="none"))
            ax.add_patch(plt.Rectangle((x - 5, 5.6), 10 * score, 1.3, fc=colour if kept else "#B8C0CA", ec="none"))
            ax.text(x, 3.2, "kept" if kept else "dropped", fontsize=6, color=INK if kept else "#8A95A3", ha="center", va="center")
    ax.text(125, -.3, "a single pose is kept, but its gain is below\nthe calibrated margin: no move", fontsize=5.8,
            color="#55657A", ha="center", va="center", linespacing=1.2)
    title(ax, "a", "Schematic: candidate-pose sets report ambiguity; a separate calibrated margin decides whether to move")


def draw_deletion(axes):
    """Fig. 7: net-benefit gain over cosine when each subject is omitted, for the two v0.6 branches."""
    ax = axes[0]
    names = ["Allen", "Br5292", "Br5595", "Br8100", "ABCA-1", "ABCA-3"]
    for k, (branch, label, colour) in enumerate((("expression", "Expression only", bf.BLUE), ("mounting_prior", "With mounting assumption", bf.GOLD))):
        t = pd.read_csv(ROOT / f"results/47_v06_development_comparison/{branch}/subject_deletion.csv")
        assert len(t) == 6
        values = 100 * t.net_benefit_gain_per_output.to_numpy()
        ax.bar(np.arange(6) + (k - .5) * .38, values, .36, color=colour, label=label)
        for x, v in zip(np.arange(6) + (k - .5) * .38, values):
            ax.text(x, v + .25, f"{v:.1f}", ha="center", fontsize=5.8)
    ax.set(xticks=range(6), xticklabels=names, xlabel="Subject omitted", ylabel="Net-benefit gain over cosine (pp)", ylim=(0, 19))
    ax.tick_params(axis="x", labelsize=6.3)
    ax.legend(fontsize=6.3, loc="upper left")
    title(ax, "a", "Without Allen, both v0.6 branches give the same small gain")


def placement_count_band(ax, counts_by_placement, *, markerscale=None):
    """Place counts and policy keys above the plotted observations."""
    for x, counts in enumerate(counts_by_placement):
        ax.annotate("→".join(map(str, counts)), (x, 1), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=5.8, annotation_clip=False)
    ax.annotate("Pairs above 500 µm", (1, 1), xycoords=ax.transAxes, xytext=(0, 13),
                textcoords="offset points", ha="right", va="bottom", fontsize=5.6,
                color="#555", annotation_clip=False)
    if markerscale is not None:
        anchor = ax.transAxes + ScaledTranslation(0, 13 / 72, ax.figure.dpi_scale_trans)
        ax.legend(fontsize=6.2, loc="lower left", bbox_to_anchor=(0, 1), bbox_transform=anchor,
                  ncol=3, columnspacing=.7, handletextpad=.2, markerscale=markerscale, borderaxespad=0)


def draw_more_landmarks(axes):
    """Fig. 4g,h: the fixed rules on every section pair of two landmark collections (step 50)."""
    t = pd.read_csv(ROOT / "results/50_external_landmarks_all_pairs_v0.6/summary.csv")
    order = ["fgw_so2", "fgw_o2", "landmark_rigid_identity", "landmark_rigid_rotation180", "landmark_rigid_mirror", "landmark_rigid_translation800"]
    names = ["FGW\nproper", "FGW\nreflected", "Landmark\nfit", "Fit\n+180°", "Fit\nmirrored", "Fit\n+800 µm"]
    heads = {"mob_st1k": "Mouse olfactory bulb (ST1K): all 66 section pairs", "heart_visium": "Human developing heart (Visium): all 6 section pairs"}
    columns = (("median_tre_before_um", bf.GRAY, "Input"), ("median_tre_expression_um", bf.BLUE, "Expression"),
               ("median_tre_conditional_prior_um", bf.GOLD, "Conditional prior"))
    upper_error = float(t[[column for column, _, _ in columns]].max().max()) * 1.25
    rng = np.random.default_rng(0)
    for ax, (dataset, head), letter in zip(axes, heads.items(), "ab"):
        d = t[t.dataset.eq(dataset)]
        assert len(d) == 6 * d.pair.nunique()
        counts_by_placement = []
        for x, case in enumerate(order):
            g = d[d.case.eq(case)]
            counts = []
            for k, (column, colour, label) in enumerate(columns):
                v = g[column].to_numpy()
                ax.scatter(x + (k - 1) * .27 + rng.uniform(-.09, .09, len(v)), v, s=4 if len(v) > 10 else 9, color=colour, alpha=.55,
                           linewidths=0, label=label if x == 0 else None, zorder=2)
                ax.plot([x + (k - 1) * .27 - .11, x + (k - 1) * .27 + .11], [np.median(v)] * 2, color="#222", lw=1.1, zorder=3)
                counts.append(int((v > 500).sum()))
            counts_by_placement.append(counts)
        ax.axhline(500, color=bf.RED, lw=.7, ls=":", zorder=1)
        ax.set(xticks=range(6), xticklabels=names, yscale="log", ylabel="Median landmark error (µm)",
               ylim=(45, upper_error), xlim=(-.55, 5.55))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.tick_params(axis="x", labelsize=6)
        placement_count_band(ax, counts_by_placement, markerscale=2.2 if letter == "a" else None)
        title(ax, letter, head)


OPERATING = {"heart_visium": "Human heart (Visium)", "mob_st1k": "Mouse olfactory bulb (ST1K)", "allen_merfish": "Mouse brain (MERFISH bins)"}


def operating_table():
    t = pd.read_csv(ROOT / "results/52_operating_range_v0.6/summary.csv")
    t["pose_repaired"] = (t.repaired_rotation180_expression + t.repaired_translation800_expression) / 2
    return t


def draw_operating(axes):
    """Fig. 7: how many spots and genes the fixed rules need (step 52, planted 180-degree and 800-um errors)."""
    t = operating_table()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("repair", ["#F3E3E5", "#F6F1E4", "#CFE3EE", bf.BLUE])
    for ax, (dataset, head), letter in zip(axes, OPERATING.items(), "abc"):
        g = t[t.dataset.eq(dataset) & t.axis.eq("grid")]
        m = g.pivot(index="genes_requested", columns="spot_fraction", values="pose_repaired").sort_index(ascending=False).sort_index(axis=1)
        spots = g.groupby("spot_fraction").n_spots_moving_median.first().sort_index()
        im = ax.imshow(100 * m.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for (r, c), v in np.ndenumerate(100 * m.to_numpy()):
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v > 80 else INK)
        ax.set(xticks=range(m.shape[1]), xticklabels=[f"{v:,.0f}" for v in spots], yticks=range(m.shape[0]),
               yticklabels=[f"{v:,}" for v in m.index], xlabel="Spots per section", ylabel="Genes")
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        title(ax, letter, f"{head}: 180° and 800-µm errors repaired (%)")


def draw_operating_detail(axes):
    """Supplementary: outcomes, handedness, depth and safety across the operating range (step 52)."""
    t = operating_table()
    outcomes = [("repaired_expression", bf.GREEN, "Repaired"), ("suggested_expression", bf.GOLD, "Suggested, not moved"),
                ("abstained_expression", bf.GRAY, "Not assessable"), ("missed_expression", "#55657A", "No better pose found"),
                ("wrong_move_expression", bf.RED, "Moved, still misplaced")]
    letters = iter(string.ascii_lowercase)
    for row, (dataset, head) in enumerate(OPERATING.items()):
        tissue = head.split(" (")[0]
        g = t[t.dataset.eq(dataset)]
        grid = g[g.axis.eq("grid")]
        top = grid[grid.genes_requested.eq(grid.genes_requested.max())].sort_values("n_spots_moving_median")
        low = grid[grid.genes_requested.eq(20)].sort_values("n_spots_moving_median")
        labels = [f"{v:,.0f}" for v in top.n_spots_moving_median]
        ax = axes[4 * row]
        bottom = np.zeros(len(top))
        for column, colour, label in outcomes:
            ax.bar(range(len(top)), 100 * top[column], bottom=bottom, color=colour, width=.72, label=label)
            bottom += 100 * top[column].to_numpy()
        ax.set(xticks=range(len(top)), xticklabels=labels, xlabel="Spots per section", ylabel="Planted errors (%)", ylim=(0, 205 if row == 0 else 100),
               yticks=range(0, 101, 25))
        if row == 0:
            ax.legend(fontsize=5.6, loc="upper left", borderpad=.1, labelspacing=.22, handlelength=1, ncol=1)
        title(ax, next(letters), f"{tissue}: all planted errors")
        ax = axes[4 * row + 1]
        for column, colour, label, style in (("repaired_mirror_expression", bf.BLUE, "Expression only", "-"),
                                             ("repaired_mirror_conditional_prior", bf.GOLD, "With mounting assumption", "-")):
            ax.plot(range(len(top)), 100 * top[column], style, marker="o", ms=3.5, color=colour, label=label)
        ax.set(xticks=range(len(top)), xticklabels=labels, xlabel="Spots per section", ylabel="Mirrored inputs repaired (%)", ylim=(-4, 104))
        if row == 0:
            ax.legend(fontsize=6, loc="lower right")
        title(ax, next(letters), f"{tissue}: mirrored inputs")
        ax = axes[4 * row + 2]
        depth = pd.concat([top[top.spot_fraction.eq(1)], g[g.axis.eq("depth")]]).sort_values("median_counts_per_spot")
        ax.plot(depth.median_counts_per_spot, 100 * depth.pose_repaired, marker="o", ms=3.5, color=bf.BLUE, label="180° and 800 µm repaired")
        ax.plot(depth.median_counts_per_spot, 100 * depth.n_genes_median / depth.n_genes_median.max(), marker="s", ms=3, color=bf.GRAY, ls="--",
                label="Genes passing the rule")
        ax.set(xscale="log", xlabel="Median counts per spot after thinning", ylabel="Per cent", ylim=(-4, 104))
        if row == 0:
            ax.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1, .03))
        title(ax, next(letters), f"{tissue}: sequencing depth")
        ax = axes[4 * row + 3]
        for frame, colour, label in ((top, bf.RED, f"{int(top.genes_requested.iloc[0]):,} genes"), (low, "#E7A0AA", "20 genes")):
            ax.plot(range(len(frame)), 100 * frame.harmed_expression, marker="o", ms=3.5, color=colour, label=f"Made wrong, {label}")
        ax.plot(range(len(top)), 100 * top.correct_abstained_expression, marker="s", ms=3, color=bf.GRAY, ls="--", label="Not assessable")
        ax.set(xticks=range(len(top)), xticklabels=labels, xlabel="Spots per section", ylabel="Correct inputs (%)", ylim=(-4, 104))
        ax.legend(fontsize=6, loc="upper right")
        title(ax, next(letters), f"{tissue}: correct inputs")


def draw_slideseq(axes):
    """Fig. 3: an independent whole brain from another laboratory and technology (Slide-seq, steps 51, 28, 26)."""
    base = ROOT / "results/26_ablation_Slideseq-Macosko_v0.6"
    e, sec = pd.read_csv(base / "edges.csv"), pd.read_csv(base / "sections.csv")
    ax = axes[0]
    for k, (fit, colour, marker, label) in enumerate((("fgw_correct", bf.BLUE, "o", "Proper fit"), ("fgw_o2", bf.GOLD, "s", "Reflection-permitting fit"))):
        g = e[e.aligner.eq(fit)]
        moved = g.expression_change.eq("gross")
        ax.scatter(g.loc[~moved, "deviation_raw_um"], g.loc[~moved, "deviation_expression_um"], color="#c9cfd6", s=5, alpha=.6, linewidths=0,
                   label="Input kept" if k == 0 else None, zorder=1)
        ax.scatter(g.loc[moved, "deviation_raw_um"], g.loc[moved, "deviation_expression_um"], color=colour, marker=marker, s=13, alpha=.8,
                   edgecolors="white", linewidths=.3, label=f"{label}: {int(moved.sum())} moves", zorder=3)
    ax.plot([40, 20000], [40, 20000], color="#555", lw=.7, ls="--", zorder=2)
    ax.axhline(500, color=bf.RED, lw=.7, ls=":", zorder=2)
    ax.set(xscale="log", yscale="log", xlim=(40, 20000), ylim=(40, 20000), xlabel="Input reference deviation (µm)",
           ylabel="After expression-only decision (µm)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=6, loc="upper left", handletextpad=.2)
    n = len(e) // 2
    title(ax, "a", f"Slide-seq brain from another laboratory: {n} section pairs, two fits")
    ax = axes[1]
    g = sec[sec.aligner.eq("fgw_correct")]
    lines = (("raw_uniform", bf.RED, "Aligner edges"), ("expression_uniform", bf.GREEN, "After expression-only correction"))
    for policy, colour, label in lines:
        r = g[g.policy.eq(policy)].sort_values("idx")
        ax.plot(r.z_um / 1000, r.reference_deviation_um, "-o", ms=2, lw=.9, color=colour,
                label=f"{label}: {int((r.reference_deviation_um > 500).sum())} of {len(r)} above 500 µm")
    r = g[g.policy.eq("raw_uniform")].sort_values("idx")
    ax.plot(r.z_um / 1000, r.rigid_floor_um, color="#555", lw=.7, ls="--", label="Best rigid fit of each section")
    ax.axhline(500, color=bf.RED, lw=.7, ls=":")
    ax.set(yscale="log", xlabel="Position along the anterior–posterior axis (mm)", ylabel="Section deviation from\nregistered position (µm)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(top=90000)                                # room for the key above the curves
    ax.legend(fontsize=6, loc="upper left", ncol=1)
    title(ax, "b", f"Same graph solver, all {g.idx.nunique()} sections: reconstruction before and after correction")


DOWN = ROOT / "results/54_downstream_3d_v0.6"
BRAINS = {"AllenMERFISH": "MERFISH brain", "Slideseq-Macosko": "Slide-seq brain"}
STACK_STYLE = {"aligner": (bf.RED, "Aligner graph"), "corrected": (bf.GREEN, "After PoiseST"), "registered": (bf.GRAY, "Registered reference")}


def grouped_stacks(ax, column, scale=1., fmt="{:.0f}", ylabel=""):
    t = pd.read_csv(DOWN / "summary.csv").set_index(["dataset", "stack"])
    for b, dataset in enumerate(BRAINS):
        for k, (stack, (colour, label)) in enumerate(STACK_STYLE.items()):
            v = t.loc[(dataset, stack), column] * scale
            ax.bar(b + (k - 1) * .27, v, width=.25, color=colour, label=label if b == 0 else None)
            ax.text(b + (k - 1) * .27, v, fmt.format(v), ha="center", va="bottom", fontsize=6.2)
    ax.set(xticks=range(len(BRAINS)), xticklabels=list(BRAINS.values()), ylabel=ylabel)
    ax.margins(y=.14)


def draw_downstream(axes):
    """Fig. 6: common three-dimensional analyses under the aligner, corrected and registered stacks (step 54)."""
    grouped_stacks(axes[0], "never_neighbour_fraction", 100, "{:.1f}", "Joins between structures with\n<5 joins in the reference (%)")
    axes[0].legend(fontsize=6, loc="upper right")
    title(axes[0], "a", "Correction reduces reference-rare anatomical joins")
    grouped_stacks(axes[1], "n_structure_pairs_never_in_registered", 1, "{:,.0f}", "Structure pairs with >=5 joins here\nand <5 in the reference")
    title(axes[1], "b", "Structure-pair disagreement with the reference")
    grouped_stacks(axes[2], "top50_axis_genes_shared_with_registered", 1, "{:.0f}", "Top-50 axis genes shared\nwith the reference")
    axes[2].axhline(50, color="#555", lw=.6, ls=":")
    title(axes[2], "c", "Genes called variable along the cutting axis")


def draw_downstream_detail(axes):
    """Supplementary: section-level and gene-level detail of the three-dimensional analyses (step 54)."""
    letters = iter(string.ascii_lowercase)
    summary = pd.read_csv(DOWN / "summary.csv").set_index(["dataset", "stack"])
    for row, (dataset, name) in enumerate(BRAINS.items()):
        pairs = pd.read_csv(DOWN / f"{dataset}__section_pairs.csv")
        genes = pd.read_csv(DOWN / f"{dataset}__genes.csv", index_col=0)
        ax = axes[3 * row]
        for stack, (colour, label) in STACK_STYLE.items():
            g = pairs[pairs["stack"].eq(stack)].sort_values("pair")
            ax.plot(g.pair + 1, 100 * g.cross_division_fraction, color=colour, lw=1, marker="o", ms=2, label=label)
        ax.set(xlabel="Section pair along the cutting axis", ylabel="Neighbours in different\natlas divisions (%)", ylim=(-3, 128),
               yticks=range(0, 101, 20))
        if row == 0:
            ax.legend(fontsize=6, loc="upper center", ncol=3, columnspacing=.8, handlelength=1.2)
        title(ax, next(letters), f"{name}: neighbours across consecutive sections")
        ax = axes[3 * row + 1]
        top = set(genes.geary_axis_registered.nlargest(50).index)
        for stack in ("aligner", "corrected"):
            colour, label = STACK_STYLE[stack]
            ax.scatter(genes.geary_axis_registered, genes[f"geary_axis_{stack}"], s=5, color=colour, alpha=.55, linewidths=0,
                       label=f"{label}: ρ = {summary.loc[(dataset, stack), 'gene_rank_correlation_with_registered']:.3f}")
        lim = (0, max(1.25, float(genes.max().max()) * 1.03))
        ax.plot(lim, lim, color="#555", lw=.7, ls="--")
        ax.set(xlim=lim, ylim=lim, xlabel="Change along the axis, registered stack", ylabel="Change along the axis,\nother stack (Geary's C)")
        ax.legend(fontsize=6, loc="lower right", markerscale=2)
        title(ax, next(letters), f"{name}: every gene, through-plane change")
        ax = axes[3 * row + 2]
        values = [summary.loc[(dataset, "aligner"), "domain_ari_2d_baseline"]] + [summary.loc[(dataset, s), "domain_ari_mean"] for s in STACK_STYLE]
        low = [values[0]] + [summary.loc[(dataset, s), "domain_ari_min"] for s in STACK_STYLE]
        high = [values[0]] + [summary.loc[(dataset, s), "domain_ari_max"] for s in STACK_STYLE]
        colours = ["#D9DEE4"] + [STACK_STYLE[s][0] for s in STACK_STYLE]
        ax.bar(range(4), values, color=colours, width=.66, yerr=[np.subtract(values, low), np.subtract(high, values)],
               error_kw=dict(lw=.8, capsize=2, ecolor="#333"))
        for x, v in enumerate(values):
            ax.text(x, high[x], f"{v:.3f}", ha="center", va="bottom", fontsize=6.2)
        ax.set(xticks=range(4), xticklabels=["Within\nsections", "Aligner\ngraph", "After\nPoiseST", "Registered"], ylabel="Agreement of 3D domains\nwith atlas divisions (ARI)")
        ax.margins(y=.16)
        title(ax, next(letters), f"{name}: three-dimensional domains change little")


def draw_new_aligners(axes):
    """Fig. 2: three aligners that played no part in development, under the unchanged rules (step 53)."""
    t = pd.read_csv(ROOT / "results/53_new_aligners/evaluation_v0.6/summary.csv")
    t = t[t.dataset.eq("all") & t.aligner.ne("all three")]
    names = ["CAST", "STAligner", "Spateo"]
    e, m = (t[t.branch.eq(b)].set_index("aligner").loc[names] for b in ("expression", "mounting_prior"))
    ax = axes[0]
    series = (("Aligner output", e.failures_before, bf.GRAY), ("Expression only", e.failures_after, bf.BLUE),
              ("With mounting assumption", m.failures_after, bf.GOLD))
    for k, (label, values, colour) in enumerate(series):
        ax.bar(np.arange(3) + (k - 1) * .27, values, width=.25, color=colour, label=label)
        for x, v in enumerate(values):
            ax.text(x + (k - 1) * .27, v, f"{int(v)}", ha="center", va="bottom", fontsize=6.4)
    ax.set(xticks=range(3), xticklabels=[f"{n}\n{int(e.scored[n])} outputs" for n in names], ylabel="Grossly wrong placements")
    ax.margins(y=.18)
    ax.legend(fontsize=6, loc="upper right")
    title(ax, "a", "Reference-defined failures with three additional aligners")
    ax = axes[1]
    rows = [(f"{n}\n{label}", frame.loc[n]) for n in names for label, frame in (("expression", e), ("mounting", m))]
    for y, (label, r) in enumerate(rows):
        left = 0
        for value, colour in ((r.improved, bf.GREEN), (r.moved - r.improved - r.worsened, bf.GRAY), (r.worsened, bf.RED)):
            ax.barh(y, value, left=left, color=colour, height=.62)
            left += value
        ax.text(left + .2, y, f"{int(r.improved)} improved, {int(r.worsened)} worsened", va="center", fontsize=6)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlabel="Automatic moves (improved / within margin / worsened)")
    ax.tick_params(axis="y", labelsize=6)
    ax.invert_yaxis()
    ax.margins(x=.42)
    title(ax, "b", "The unchanged rules on their outputs")


def draw_baseline_new(axes):
    """Fig. 2: AlignQC and similarity-driven correction on the placements added after development (step 55)."""
    t = pd.read_csv(ROOT / "results/55_similarity_baseline_new_data_v0.6/summary.csv")
    t = t[t.collection.eq("all")].set_index("policy")
    order = ["AlignQC, expression only", "Similarity, same number of moves", "Similarity, development threshold", "Similarity, any gain",
             "AlignQC, mounting assumption"]
    labels = ["PoiseST\nexpression only", "Similarity\nsame number of moves", "Similarity\nfrozen threshold", "Similarity\nany gain",
              "PoiseST\nmounting assumption"]
    ax = axes[0]
    for y, policy in enumerate(order):
        r, left = t.loc[policy], 0
        for value, colour, label in ((r.improved, bf.GREEN, "Improved"), (r.within, bf.GRAY, "Within margin"), (r.worsened, bf.RED, "Worsened")):
            ax.barh(y, value, left=left, color=colour, height=.6, label=label if y == 0 else None)
            left += value
        ax.text(left + 12, y, f"{int(r.improved)} improved, {int(r.worsened)} worsened; {int(r.harmed)} acceptable made grossly wrong; "
                              f"{int(r.gross_after)} gross errors left", va="center", fontsize=6.2)
    n, gross = int(t.n.iloc[0]), int(t.gross_before.iloc[0])
    ax.set(yticks=range(len(order)), yticklabels=labels, xlabel="Placements moved", xlim=(0, 2350))
    ax.set_xticks(range(0, 1001, 250))
    ax.tick_params(axis="y", labelsize=6.4)
    ax.invert_yaxis()
    ax.legend(fontsize=6, loc="lower right", ncol=3, columnspacing=.8, handlelength=1)
    title(ax, "a", f"After development: {n:,} placements of the Slide-seq brain and landmark collections, {gross} grossly wrong")


def draw_tradeoff(axes):
    """Fig. S17: repair-harm trade-off, unapplied candidates (step 57) and robustness of the later comparison (step 58)."""
    base = ROOT / "results/57_tradeoff_unapplied_v0.6"
    C, P, T, U, R = (pd.read_csv(base / f"{n}.csv") for n in ("curves", "points", "transfer", "unapplied", "remaining"))
    colour = {"AlignQC candidates": bf.BLUE, "Similarity-driven": bf.GOLD}
    names = {"development": "Development (1,317 outputs)", "later": "After development (1,026 placements)"}

    def frontier(c, x):
        c = c.groupby(x).repaired.max().sort_index().cummax()
        return c.index.to_numpy(), c.to_numpy()

    def curve(ax, name, x, xmax, letter, label, head):
        for method, col in colour.items():
            c = C[C.set.eq(name) & C.method.eq(method)]
            xs, ys = frontier(c, x)
            keep = xs <= xmax
            ax.step(np.r_[xs[keep], xmax], np.r_[ys[keep], ys[keep][-1]], where="post", color=col, lw=1.6,
                    label="PoiseST candidates" if method == "AlignQC candidates" else method)
        for rule, col, marker in (("AlignQC frozen rule", bf.BLUE, "o"), ("Similarity, frozen", bf.GOLD, "s")):
            p = P[P.set.eq(name) & P.rule.str.startswith(rule)].iloc[0]
            if p[x] <= xmax:
                ax.scatter(p[x], p.repaired, s=38, color=col, marker=marker, edgecolor="black", linewidth=.7, zorder=4,
                           label="Frozen rule" if marker == "o" else "Frozen threshold")
        ax.set(xlabel=label, ylabel="Gross errors repaired", xlim=(-.02 * xmax - .3, xmax), ylim=(0, None))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(fontsize=5.8, loc="lower right", handlelength=1.4)
        title(ax, letter, f"{names[name]}: {head}")

    curve(axes[0], "development", "harmed", 16, "a", "Acceptable outputs made grossly wrong", "repairs against harm")
    curve(axes[1], "later", "harmed", 16, "b", "Acceptable placements made grossly wrong", "repairs against harm")
    curve(axes[2], "later", "worsened", 60, "c", "Placements worsened", "repairs against any worsening")

    ax = axes[3]
    T = T.assign(label=T.method.map({"AlignQC candidates": "PoiseST", "Similarity-driven": "Similarity"}) + "\n" +
                 T.development_harm_budget.map({0: "none harmed", 1: "one harmed"}))
    xs = np.arange(len(T))
    ax.bar(xs - .2, T.later_repaired, .4, color=bf.GREEN, label="Repaired")
    ax.bar(xs + .2, T.later_worsened, .4, color=bf.RED, label="Worsened")
    for x, r in zip(xs, T.itertuples()):
        ax.text(x - .2, r.later_repaired + 6, str(r.later_repaired), ha="center", fontsize=6)
        ax.text(x + .2, r.later_worsened + 6, str(r.later_worsened), ha="center", fontsize=6)
    ax.set(xticks=xs, ylabel="Placements after development", ylim=(0, T.later_repaired.max() * 1.22))
    ax.set_xticklabels(T.label, fontsize=5.8)
    ax.legend(fontsize=5.8, loc="upper right", ncol=2, handlelength=1)
    title(ax, "d", "Thresholds chosen on development for a harm budget")

    ax = axes[4]
    U = U.assign(label=U.set.map({"development": "Development", "later": "After development"}) + "\n" +
                 U.candidate_class.map({"fine": "fine changes", "gross_uncertain": "uncertain gross"}))
    for y, r in enumerate(U.itertuples()):
        left = 0
        for value, col, lab in ((r.improved, bf.GREEN, "Improved"), (r.moved - r.improved - r.worsened, bf.GRAY, "Within margin"), (r.worsened, bf.RED, "Worsened")):
            ax.barh(y, value, left=left, color=col, height=.6, label=lab if y == 0 else None)
            left += value
        ax.text(left + 8, y, f"{r.harmed} made grossly wrong", va="center", fontsize=6)
    ax.set(yticks=range(len(U)), xlabel="Candidates not applied by the frozen rule", xlim=(0, U.moved.max() * 1.55))
    ax.set_yticklabels(U.label, fontsize=5.8)
    ax.invert_yaxis()
    ax.legend(fontsize=5.8, loc="lower right", handlelength=1)
    title(ax, "e", "If the unapplied candidates were applied")

    ax = axes[5]
    R = R.assign(state=R.state.replace({"uncertain gross change, not applied (pose not stored)": "uncertain gross change, not applied"}))
    R = R.groupby(["set", "state"], as_index=False).sum(numeric_only=True)
    order = ["no better pose found", "fine change, not applied", "uncertain gross change, not applied", "moved, still gross", "not assessable"]
    short = ["No better\npose found", "Fine change,\nnot applied", "Uncertain gross,\nnot applied", "Moved,\nstill gross", "Not\nassessable"]
    for k, (name, col) in enumerate((("development", bf.GRAY), ("later", bf.BLUE))):
        r = R[R.set.eq(name)].set_index("state").reindex(order).fillna(0)
        xs = np.arange(len(order)) + (k - .5) * .38
        ax.bar(xs, r.n, .36, color=col, label="Development" if k == 0 else "After development")
        ax.bar(xs, r.candidate_would_repair, .36, color="none", edgecolor="black", hatch="////", linewidth=.5,
               label="Candidate would repair" if k == 1 else None)
        for x, n in zip(xs, r.n):
            ax.text(x, n + 2, str(int(n)), ha="center", fontsize=5.8)
    ax.set(xticks=range(len(order)), ylabel="Gross errors left by the frozen rule", ylim=(0, R.n.max() * 1.2))
    ax.set_xticklabels(short, fontsize=5.6)
    ax.legend(fontsize=5.8, loc="upper right", handlelength=1.2)
    title(ax, "f", "Why gross errors remained")

    base = ROOT / "results/58_later_data_robustness_v0.6"
    S, B = pd.read_csv(base / "threshold_sensitivity.csv"), pd.read_csv(base / "section_bootstrap.csv")
    style = {"AlignQC, expression only": (bf.BLUE, "o", "PoiseST, expression only"), "Similarity, same number of moves": (bf.GOLD, "s", "Similarity, same number of moves"),
             "Similarity, development threshold": (bf.RED, "^", "Similarity, frozen threshold")}
    for ax, column, letter, label, text in ((axes[6], "gross_after", "g", "Gross errors left", "Errors left, by definition of a gross error"),
                                            (axes[7], "harmed", "h", "Acceptable placements made\ngrossly wrong", "Harm, by definition of a gross error")):
        for policy, (col, marker, name) in style.items():
            r = S[S.policy.eq(policy)]
            ax.plot(r.gross_threshold_um, r[column], color=col, marker=marker, ms=4, lw=1.4, label=name)
        ax.set(xlabel="Gross-error threshold (µm)", ylabel=label, xticks=sorted(S.gross_threshold_um.unique()), ylim=(-.04 * S[column].max(), None))
        ax.legend(fontsize=5.6, loc="upper right" if column == "gross_after" else "upper left", handlelength=1.6)
        title(ax, letter, text)
    ax = axes[8]
    measures = ["improved", "repaired", "worsened", "harmed", "gross_after"]
    names = ["Improved", "Repaired", "Worsened", "Made grossly\nwrong", "Gross errors\nleft"]
    for k, (contrast, col, marker, name) in enumerate((("AlignQC, expression only minus Similarity, same number of moves", bf.GOLD, "s", "against same number of moves"),
                                                      ("AlignQC, expression only minus Similarity, development threshold", bf.RED, "^", "against frozen threshold"))):
        r = B[B.quantity.eq(contrast)].set_index("measure").loc[measures]
        ys = np.arange(len(measures)) + (k - .5) * .3
        ax.errorbar(r.observed, ys, xerr=[r.observed - r.lo, r.hi - r.observed], fmt=marker, color=col, ms=4, lw=1.2, capsize=2, label=name)
    ax.axvline(0, color="black", lw=.6, ls="--")
    ax.set(yticks=range(len(measures)), xlabel="PoiseST minus similarity (placements)")
    ax.set_yticklabels(names, fontsize=5.8)
    ax.set_ylim(len(measures) - .5, -1.6)
    ax.legend(fontsize=5.6, loc="upper right", handlelength=1.2)
    title(ax, "i", "Differences when sections are resampled")


def draw_barseq(axes):
    """Fig. S25: locked test on eight BARseq cortex brains (step 60)."""
    base = ROOT / "results/60_barseq_locked_test_v0.6"
    P, C, B = (pd.read_csv(base / f"{n}.csv") for n in ("placements", "counts", "bootstrap"))
    ax = axes[0]
    moved = P.expression_change.eq("gross")
    after = np.where(moved, P.candidate, P.before)
    for k, marker, name in ((1, "o", "consecutive"), (2, "^", "two apart")):
        m = P.k.eq(k)
        ax.scatter(P.before[m & ~moved], after[m & ~moved], s=5, color=bf.GRAY, marker=marker, alpha=.5, linewidth=0, label=f"Kept, {name}")
        ax.scatter(P.before[m & moved], after[m & moved], s=16, color=bf.BLUE, marker=marker, edgecolor="black", linewidth=.3, label=f"Moved, {name}", zorder=3)
    lim = (70, 6000)
    ax.plot(lim, lim, color="black", lw=.6, ls="--")
    ax.axhline(500, color="black", lw=.6, ls=":")
    ax.axvline(500, color="black", lw=.6, ls=":")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Reference deviation of the FGW placement (µm)", ylabel="After the expression-only decision (µm)")
    ax.legend(fontsize=5.6, loc="lower right", handlelength=1)
    title(ax, "a", "916 placements in eight animals")
    order = ["AlignQC, expression only", "v0.7-fine (candidate)", "Similarity, same number of moves", "Similarity, development threshold"]
    labels = ["PoiseST\nexpression only", "PoiseST with fine\nchanges (candidate)", "Similarity\nsame number of moves", "Similarity\nfrozen threshold"]
    for ax, name, letter, text in ((axes[1], "primary: consecutive sections", "b", "Consecutive sections"), (axes[2], "secondary: two sections apart", "c", "Sections two apart")):
        c = C[C.pair_set.eq(name) & C.gross_threshold_um.eq(500) & C.brain.isna()].set_index("policy")
        for y, policy in enumerate(order):
            r, left = c.loc[policy], 0
            for value, col, lab in ((r.improved, bf.GREEN, "Improved"), (r.moved - r.improved - r.worsened, bf.GRAY, "Within margin"), (r.worsened, bf.RED, "Worsened")):
                ax.barh(y, value, left=left, color=col, height=.6, label=lab if y == 0 else None)
                left += value
            ax.text(left + 1.5, y, f"{int(r.repaired)} repaired, {int(r.harmed)} made\ngrossly wrong, {int(r.gross_after)} left", va="center", fontsize=5.6)
        any_gain = c.loc["Similarity, any gain"]
        ax.set(yticks=range(len(order)), xlabel="Placements moved", xlim=(0, 95))
        ax.set_yticklabels(labels, fontsize=5.8)
        ax.invert_yaxis()
        ax.legend(fontsize=5.6, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, handlelength=1, columnspacing=.9, borderaxespad=.1)
        title(ax, letter, f"{text}: {int(c.n.iloc[0])} placements, {int(c.gross_before.iloc[0])} grossly wrong")
    ax = axes[3]
    measures = ["improved", "repaired", "worsened", "harmed"]
    names = ["Improved", "Repaired", "Worsened", "Made grossly\nwrong"]
    b = B[B.bootstrap.eq("animals") & B.pair_set.eq("primary: consecutive sections")]
    for k, (contrast, col, marker, name) in enumerate((("AlignQC, expression only minus Similarity, development threshold", bf.RED, "^", "PoiseST minus similarity threshold"),
                                                      ("AlignQC, expression only minus Similarity, same number of moves", bf.GOLD, "s", "PoiseST minus similarity, same moves"),
                                                      ("v0.7-fine (candidate) minus AlignQC, expression only", bf.GREEN, "o", "Fine-change candidate minus PoiseST"))):
        r = b[b.quantity.eq(contrast)].set_index("measure").loc[measures]
        ys = np.arange(len(measures)) + (k - 1) * .25
        ax.errorbar(r.observed_per_1000, ys, xerr=[r.observed_per_1000 - r.lo, r.hi - r.observed_per_1000], fmt=marker, color=col, ms=4, lw=1.2, capsize=2, label=name)
    ax.plot([0, 0], [-.5, len(measures) - .5], color="black", lw=.6, ls="--")
    ax.set(yticks=range(len(measures)), xlabel="Difference per 1,000 placements\n(consecutive sections; animals resampled)")
    ax.set_yticklabels(names, fontsize=5.8)
    ax.set_ylim(len(measures) - .5, -1.9)
    ax.legend(fontsize=5.6, loc="upper right", handlelength=1.2)
    title(ax, "d", "Differences between policies")


def draw_spinal_cord(axes):
    """Fig. S26: the frozen rules and the hold-rule candidate on mouse spinal cord sections (step 68)."""
    from matplotlib.lines import Line2D
    base = ROOT / "results/68_hold_rule_stage2"
    P, C = pd.read_csv(base / "evaluation/placements.csv"), pd.read_csv(base / "evaluation/counts.csv")
    O = pd.read_csv(base / "posthoc/section_orientation.csv")
    assert len(P) == 780 and int(P.withheld.sum()) == 115 and len(O) == 61
    ax = axes[0]
    order = ["fgw_so2", "fgw_o2", "landmark_rigid_identity", "landmark_rigid_rotation180", "landmark_rigid_mirror", "landmark_rigid_translation800"]
    names = ["FGW\nproper", "FGW\nreflected", "Reference\nfit", "Fit\n+180°", "Fit\nmirrored", "Fit\n+800 µm"]
    columns = (("before_as_given", bf.GRAY, "Input"), ("expression_as_given", bf.BLUE, "Expression"), ("prior_as_given", bf.GOLD, "Conditional prior"))
    upper_error = float(P[[column for column, _, _ in columns]].max().max()) * 1.25
    rng = np.random.default_rng(0)
    counts_by_placement = []
    for x, case in enumerate(order):
        g = P[P.case.eq(case)]
        assert len(g) == 130
        counts = []
        for k, (column, colour, label) in enumerate(columns):
            v = g[column].to_numpy()
            ax.scatter(x + (k - 1) * .27 + rng.uniform(-.09, .09, len(v)), v, s=3, color=colour, alpha=.5, linewidths=0,
                       label=label if x == 0 else None, zorder=2)
            ax.plot([x + (k - 1) * .27 - .11, x + (k - 1) * .27 + .11], [np.median(v)] * 2, color="#222", lw=1.1, zorder=3)
            counts.append(int((v > 500).sum()))
        counts_by_placement.append(counts)
    ax.axhline(500, color=bf.RED, lw=.7, ls=":", zorder=1)
    ax.set(xticks=range(6), xticklabels=names, yscale="log", ylabel="Median error against the registered reference (µm)",
           ylim=(15, upper_error), xlim=(-.55, 5.55))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis="x", labelsize=6)
    placement_count_band(ax, counts_by_placement, markerscale=2.6)
    title(ax, "a", "Mouse lumbar spinal cord (Visium): 130 section pairs of 12 mice")

    ax = axes[1]
    W = P[P.withheld]
    fits = W.case.isin(["fgw_so2", "fgw_o2"]).to_numpy()
    for kind, colour in (("as_given", bf.RED), ("side_tolerant", bf.BLUE)):
        for chosen, marker, size in ((~fits, "o", 9), (fits, "^", 15)):
            ax.scatter(W[f"before_{kind}"][chosen], W[f"expression_{kind}"][chosen], s=size, color=colour, marker=marker, alpha=.7, linewidth=0, zorder=3)
    lim = (40, 1700)
    ax.plot(lim, lim, color="black", lw=.6, ls="--")
    ax.axhline(500, color="black", lw=.6, ls=":")
    ax.axvline(500, color="black", lw=.6, ls=":")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Error of the mirrored input (µm)", ylabel="After the expression-only move (µm)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles = [Line2D([], [], marker="o", ls="", color=bf.RED, ms=4, label="Against the reference as released"),
               Line2D([], [], marker="o", ls="", color=bf.BLUE, ms=4, label="Left and right exchangeable"),
               Line2D([], [], marker="o", ls="", color=bf.GRAY, ms=3.5, label=f"Planted mirror ({int((~fits).sum())})"),
               Line2D([], [], marker="^", ls="", color=bf.GRAY, ms=4.5, label=f"Reflected FGW fit ({int(fits.sum())})")]
    ax.legend(handles=handles, fontsize=5.6, loc="lower right", handlelength=1, handletextpad=.3)
    title(ax, "b", f"The {len(W)} moves made in mirrored placements of unverifiable handedness")

    ax = axes[2]
    c = C[C.split.eq("all") & C.margin_um.eq(100)].assign(policy=lambda t: t.policy.str.strip()).set_index(["error", "policy"])
    rows = [("as_given", "v0.6 expression only", "Expression only\n(frozen rule)", True),
            ("as_given", "v0.7 hold, expression only", "Expression only with\nhold rule (candidate)", True),
            ("as_given", "v0.6 with mounting assumption", "With mounting\nassumption (frozen)", True),
            ("as_given", "moves withheld by the hold rule", "Withheld moves, against\nthe reference as released", False),
            ("side_tolerant", "moves withheld by the hold rule", "Withheld moves, left and\nright exchangeable", False)]
    for y, (error, policy, _, full) in enumerate(rows):
        r, left = c.loc[(error, policy)], 0
        for value, col, lab in ((r.improved, bf.GREEN, "Improved"), (r.moved - r.improved - r.worsened, bf.GRAY, "Within margin"), (r.worsened, bf.RED, "Worsened")):
            ax.barh(y, value, left=left, color=col, height=.6, label=lab if y == 0 else None)
            left += value
        ax.text(left + 12, y, f"{int(r.repaired)} repaired, {int(r.harmed)} made\ngrossly wrong" + (f", {int(r.gross_after)} left" if full else ""), va="center", fontsize=5.6)
    ax.axhline(2.5, color="black", lw=.5, ls=":")
    ax.set(yticks=range(len(rows)), xlabel="Placements moved", xlim=(0, 900))
    ax.set_yticklabels([r[2] for r in rows], fontsize=5.8)
    ax.invert_yaxis()
    ax.legend(fontsize=5.6, loc="lower right", handlelength=1)
    first = c.loc[("as_given", "v0.6 expression only")]
    title(ax, "c", f"{int(first.n)} placements, {int(first.gross_before)} grossly wrong: outcome of each policy")

    ax = axes[3]
    suspect = sorted(P[P.case.eq("landmark_rigid_identity") & P.automatic_expression].reference.unique())
    o = O.sort_values("dorsal_ventral_agreement").reset_index(drop=True)
    marked = o.id.isin(suspect)
    ax.scatter(o.index[~marked] + 1, o.dorsal_ventral_agreement[~marked], s=10, color=bf.GRAY, linewidth=0)
    ax.scatter(o.index[marked] + 1, o.dorsal_ventral_agreement[marked], s=22, color=bf.RED, edgecolor="black", linewidth=.3, zorder=3)
    for r in o[marked].itertuples():
        ax.annotate(f"mouse {r.mouse}, {r.dorsal_ventral_agreement:.2f}".replace("-", "−"), (r.Index + 1, r.dorsal_ventral_agreement), xytext=(6, 7),
                    textcoords="offset points", fontsize=5.8, va="center")
    outside = P.automatic_expression & ~P.in_state
    worse = outside & (P.expression_as_given - P.before_as_given > 100)
    involved = P.reference.isin(suspect) | P.moving.isin(suspect)
    ax.axhline(0, color="black", lw=.6, ls="--")
    ax.text(.97, .1, f"{int((worse & involved).sum())} of the {int(worse.sum())} worsened moves outside the mirrored\nstate involve one of these two sections",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8)
    ax.set(xlabel="Sections, ordered", ylabel="Agreement of the dorsal–ventral gene pattern with the other 60 sections (r)", ylim=(-1, 1), xlim=(0, len(o) + 1))
    title(ax, "d", "Released orientation of each section against the other sections (after the test)")


def draw_origin(axes):
    """Graph contrasts and biological readouts as section origins are redrawn (Fig. 5j,k and Fig. S25)."""
    G = pd.read_csv(ROOT / "results/67_origin_sensitivity_of_contrasts/draws.csv")
    rows = [("AllenMERFISH", "fgw_correct", "Allen MERFISH\nproper"), ("Zhuang-ABCA-2", "fgw_correct", "ABCA-2\nproper"), ("Zhuang-ABCA-2", "fgw_o2", "ABCA-2\nreflection permitted"),
            ("Slideseq-Macosko", "fgw_correct", "Slide-seq\nproper"), ("Slideseq-Macosko", "fgw_o2", "Slide-seq\nreflection permitted")]
    rng = np.random.default_rng(0)
    panels = ((axes[0], "expression_uniform", "raw_uniform", "above_500", "Sections above 500 µm,\ncorrected minus raw graph", "a", "Correction contrast when section origins are redrawn"),
              (axes[1], "combined_weighted", "combined_uniform", "mean_um", "Mean section deviation (µm),\nweighted minus uniform graph", "b", "Weighting contrast when section origins are redrawn"))
    for ax, first, second, column, xlabel, letter, text in panels:
        for y, (dataset, fit, _) in enumerate(rows):
            g = G[G.dataset.eq(dataset) & G.fit.eq(fit)].pivot_table(index=["solver", "draw"], columns="edge_policy", values=column)
            delta = g[first] - g[second]
            drawn = delta.loc["legacy"].drop(-1)
            assert len(drawn) == 30
            ax.scatter(drawn, y + rng.uniform(-.2, .2, len(drawn)), s=9, color=bf.GRAY, alpha=.75, linewidth=0, label="30 redrawn origins, v0.6 solver" if y == 0 else None)
            ax.scatter(delta.loc[("legacy", -1)], y, s=34, marker="D", color=bf.BLUE, edgecolor="black", linewidth=.4, zorder=3, label="Original coordinates, v0.6 solver" if y == 0 else None)
            ax.scatter(delta.loc[("centred", -1)], y, s=30, marker="s", color=bf.GOLD, edgecolor="black", linewidth=.4, zorder=3, label="Centroid-centred solver" if y == 0 else None)
        ax.axvline(0, color="black", lw=.6, ls="--")
        ax.set(yticks=range(len(rows)), xlabel=xlabel, ylim=(len(rows) - .5, -.5))
        ax.set_yticklabels([r[2] for r in rows], fontsize=5.8)
        ax.legend(fontsize=6.2, loc="lower left", bbox_to_anchor=(0, 1.015),
                  borderaxespad=0, handlelength=1.2, ncol=2, columnspacing=.9)
        title(ax, letter, text)
    F = pd.read_csv(ROOT / "results/figure5_origin_sensitivity/draws.csv")
    readouts = (("division_accuracy", 100, "CCF division agreement (%)", "c", "Division agreement"), ("structure_accuracy", 100, "CCF structure agreement (%)", "d", "Structure agreement"),
                ("pal_marker_hits", 1, "Pallidum markers recovered (of 10)", "e", "Marker recovery"), ("never_neighbour_fraction", 100, "Joins rare in the reference (%)", "f", "Rare joins, MERFISH"),
                ("top50_axis_genes_shared_with_registered", 1, "Axis genes recovered (of 50)", "g", "Axis genes, MERFISH"))
    for ax, (column, scale, ylabel, letter, text) in zip(axes[2:], readouts):
        f = F.pivot_table(index=["solver", "draw"], columns="edge_policy", values=column)[["raw_uniform", "expression_uniform"]] * scale
        drawn = f.loc["v0.6"].drop(-1)
        assert len(drawn) == 30
        for values in drawn.to_numpy():
            ax.plot([0, 1], values, color=bf.GRAY, lw=.5, alpha=.7)
        ax.plot([0, 1], f.loc[("centred", -1)].to_numpy(), color=bf.GOLD, lw=1.4, ls="--", marker="s", ms=3.5, label="Centred solver")
        ax.plot([0, 1], f.loc[("v0.6", -1)].to_numpy(), color=bf.BLUE, lw=1.6, marker="D", ms=3.5, label="Original coordinates")
        ax.plot([], [], color=bf.GRAY, lw=.8, label="30 redrawn origins")
        ax.set(xticks=[0, 1], xlim=(-.3, 1.3), ylabel=ylabel)
        ax.set_xticklabels(["Raw\ngraph", "Corrected\ngraph"], fontsize=5.8)
        if letter == "c":
            ax.legend(fontsize=5.2, loc="lower right", handlelength=1.2)
        title(ax, letter, text)
    F = pd.read_csv(ROOT / "results/figure5_origin_sensitivity_slideseq/draws.csv")
    readouts = (("never_neighbour_fraction", 100, "Joins rare in the reference (%)", "h", "Rare joins, Slide-seq"),
                ("top50_axis_genes_shared_with_registered", 1, "Axis genes recovered (of 50)", "i", "Axis genes, Slide-seq"))
    for ax, (column, scale, ylabel, letter, text) in zip(axes[7:], readouts):
        f = F.pivot_table(index=["solver", "draw"], columns="edge_policy", values=column)[["raw_uniform", "expression_uniform"]] * scale
        drawn = f.loc["v0.6"].drop(-1)
        assert len(drawn) == 30
        for values in drawn.to_numpy():
            ax.plot([0, 1], values, color=bf.GRAY, lw=.5, alpha=.7)
        ax.plot([0, 1], f.loc[("centred", -1)].to_numpy(), color=bf.GOLD, lw=1.4, ls="--", marker="s", ms=3.5)
        ax.plot([0, 1], f.loc[("v0.6", -1)].to_numpy(), color=bf.BLUE, lw=1.6, marker="D", ms=3.5)
        ax.set(xticks=[0, 1], xlim=(-.3, 1.3), ylabel=ylabel)
        ax.set_xticklabels(["Raw\ngraph", "Corrected\ngraph"], fontsize=5.8)
        title(ax, letter, text)


SERIES = [("AllenMERFISH", "fgw_correct", "Allen MERFISH"), ("Zhuang-ABCA-1", "fgw_correct", "ABCA-1"), ("Zhuang-ABCA-3", "fgw_correct", "ABCA-3"),
          ("Zhuang-ABCA-2", "fgw_correct", "ABCA-2"), ("Zhuang-ABCA-2", "fgw_o2", "ABCA-2, reflection permitted"),
          ("Slideseq-Macosko", "fgw_correct", "Slide-seq"), ("Slideseq-Macosko", "fgw_o2", "Slide-seq, reflection permitted")]
ROUND2 = ROOT / "results/exploration/antigravity_round2/tables"


def draw_stack_diagnostics(axes):
    """Fig. S28: where the residual stack error lies and what other solvers do with the same edges (exploration tables)."""
    S = pd.read_csv(ROUND2 / "per_section_errors.csv").query("policy == 'combined_uniform'")
    colours = {"AllenMERFISH": bf.BLUE, "Zhuang-ABCA-1": bf.GRAY, "Zhuang-ABCA-3": bf.GREEN, "Zhuang-ABCA-2": bf.GOLD, "Slideseq-Macosko": bf.RED}
    labels = [name + ("" if dataset in ("Zhuang-ABCA-2", "Slideseq-Macosko") else "*") for dataset, _, name in SERIES]

    ax = axes[0]
    for y, (dataset, fit, _) in enumerate(SERIES):
        s = S[S.dataset.eq(dataset) & S.aligner.eq(fit)]
        graph, floor = 100 * s.v06_um.gt(500).mean(), 100 * s.rigid_floor_um.gt(500).mean()
        ax.plot([floor, graph], [y, y], color=bf.GRAY, lw=1)
        ax.scatter(floor, y, s=26, marker="s", color="white", edgecolor="black", linewidth=.7, zorder=3, label="Least-squares rigid fit of each section" if y == 0 else None)
        ax.scatter(graph, y, s=28, color=bf.BLUE, edgecolor="black", linewidth=.4, zorder=3, label="v0.6 corrected graph" if y == 0 else None)
        ax.text(graph + 2.5, y, f"{int(s.v06_um.gt(500).sum())}/{len(s)}", va="center", fontsize=5.6)
    ax.set(yticks=range(len(SERIES)), xlabel="Sections above 500 µm (%)", xlim=(-4, 82), ylim=(len(SERIES) - .5, -2.6))
    ax.set_yticklabels(labels, fontsize=5.8)
    ax.legend(fontsize=5.6, loc="upper right", handlelength=1)
    title(ax, "a", "Residual error and the rigid fit to the reference")

    ax = axes[1]
    edges = [0, .25, .5, .75, 1.0]
    for dataset, fit, name in SERIES:
        if fit != "fgw_correct":
            continue
        s = S[S.dataset.eq(dataset) & S.aligner.eq(fit)]
        ax.scatter(s.rel_dist_from_anchor, s.excess_over_floor_um.clip(lower=1), s=5, color=colours[dataset], alpha=.35, linewidth=0)
        bins = np.clip(np.digitize(s.rel_dist_from_anchor, edges[1:-1]), 0, 3)
        ax.plot([.125, .375, .625, .875], s.excess_over_floor_um.groupby(bins).median().reindex(range(4)), color=colours[dataset], lw=1.4, marker="o", ms=3,
                label=name + ("" if dataset in ("Zhuang-ABCA-2", "Slideseq-Macosko") else "*"))
    ax.axhline(500, color="black", lw=.6, ls=":")
    ax.set(yscale="log", ylim=(8, 6000), xlabel="Distance from the anchor section\n(fraction of the longer side of the stack)", ylabel="Error above the rigid fit (µm)")
    ax.legend(fontsize=5.4, loc="lower right", handlelength=1.2, ncol=2)
    title(ax, "b", "Error above the fit by distance from the anchor")

    ax = axes[2]
    B = pd.read_csv(ROUND2 / "solver_baselines.csv").query("policy == 'combined_uniform'")
    solvers = (("legacy_centred_b7e6585", "Centroid-centred", "s", bf.GOLD), ("gnc_cauchy", "GNC, Cauchy", "o", bf.GRAY),
               ("gnc_gm", "GNC, Geman–McClure", "^", bf.RED), ("gnc_gm_centred", "GNC, Geman–McClure, centred", "D", bf.GREEN))
    for y, (dataset, fit, _) in enumerate(SERIES):
        b = B[B.dataset.eq(dataset) & B.aligner.eq(fit)].set_index("solver").gt500
        for k, (solver, name, marker, colour) in enumerate(solvers):
            ax.scatter(b[solver] - b["v0.6_legacy"], y + (k - 1.5) * .17, s=20, marker=marker, color=colour, edgecolor="black", linewidth=.35, zorder=3,
                       label=name if y == 0 else None)
    ax.plot([0, 0], [-.5, len(SERIES) - .5], color="black", lw=.6, ls="--")
    ax.plot([-7, 13], [2.5, 2.5], color=bf.GRAY, lw=.5)
    ax.set(yticks=range(len(SERIES)), xticks=range(-6, 13, 3), xlabel="Sections above 500 µm,\nother solver minus v0.6", ylim=(len(SERIES) - .5, -.6), xlim=(-7, 13))
    ax.set_yticklabels(labels, fontsize=5.8)
    ax.legend(fontsize=5.2, loc="lower right", bbox_to_anchor=(1, 1.0), handlelength=1, ncol=2, columnspacing=.8, borderaxespad=.1)
    title(ax, "c", "Other solvers on the same edges")

    ax = axes[3]
    E = pd.read_csv(ROUND2 / "edge_bias_by_span.csv").query("policy == 'combined_uniform' and aligner == 'fgw_correct'")
    for dataset, fit, name in SERIES:
        if fit != "fgw_correct":
            continue
        e = E[E.dataset.eq(dataset)].sort_values("span")
        ax.plot(e.span, 100 * e.deviation_gt500 / e.n_edges, color=colours[dataset], lw=1.4, marker="o", ms=3.5,
                label=name + ("" if dataset in ("Zhuang-ABCA-2", "Slideseq-Macosko") else "*"))
    ax.set(xticks=[1, 2, 3], xlim=(.7, 3.3), ylim=(-1, 27), xlabel="Sections spanned by the edge", ylabel="Corrected edges above 500 µm (%)")
    ax.legend(fontsize=5.4, loc="upper left", handlelength=1.2)
    title(ax, "d", "Edge failures by span")


def draw_candidates(axes):
    """Fig. S29: partial overlap under the frozen settings and candidate changes that were not adopted (step 64 and improvement round)."""
    P = pd.concat([pd.read_csv(ROOT / f"results/improvement_round/partial-overlap-{name}.csv") for name in ("landmark", "brain")], ignore_index=True)
    P = P.assign(gross_before=P.before_um.gt(500), gross_after=P.after_um.gt(500))
    tissues = (("mob_st1k", "Olfactory bulb"), ("heart_visium", "Heart"), ("Zhuang-ABCA-2", "ABCA-2"), ("Zhuang-ABCA-4", "ABCA-4"))
    cases = (("partial_shift", "Planted displacement\nrepaired", bf.GREEN, lambda p: p.gross_before & ~p.gross_after),
             ("partial_aligned", "Correct input, one section\ncropped: made grossly wrong", bf.RED, lambda p: ~p.gross_before & p.gross_after),
             ("two_crops_aligned", "Correct input, both sections\ncropped: made grossly wrong", bf.GOLD, lambda p: ~p.gross_before & p.gross_after))

    ax = axes[0]
    frozen = P[P.method.eq("v06")]
    for k, (case, name, colour, outcome) in enumerate(cases):
        for x, (dataset, _) in enumerate(tissues):
            p = frozen[frozen.case.eq(case) & frozen.dataset.eq(dataset)]
            if p.empty:
                continue
            count = int(outcome(p).sum())
            ax.bar(x + (k - 1) * .27, 100 * count / len(p), .25, color=colour, edgecolor="black", linewidth=.4, label=name if x == 2 else None)
            ax.text(x + (k - 1) * .27, 100 * count / len(p) + 2, f"{count}/{len(p)}", ha="center", fontsize=5.4)
    ax.set(xticks=range(len(tissues)), ylim=(0, 138), yticks=[0, 25, 50, 75, 100], ylabel="Placements (%)")
    ax.set_xticklabels([name for _, name in tissues], fontsize=6)
    ax.legend(fontsize=5.3, loc="upper center", ncol=3, handlelength=1, columnspacing=.8)
    title(ax, "a", "Frozen settings on constructed partial overlap")

    ax = axes[1]
    methods = (("v06", "Frozen settings"), ("fft_forward", "Correlation search"), ("fft_bidirectional", "Correlation search,\nboth directions"),
               ("overlap_centered_fft", "Correlation search,\ncentred in the overlap"))
    for y, (method, _) in enumerate(methods):
        p = P[P.method.eq(method)]
        repaired, harmed = int((p.gross_before & ~p.gross_after).sum()), int((~p.gross_before & p.gross_after).sum())
        assert int(p.gross_before.sum()) == 20 and int((~p.gross_before).sum()) == 27
        ax.barh(y - .19, repaired, .36, color=bf.GREEN, edgecolor="black", linewidth=.4, label="Planted displacements repaired (of 20)" if y == 0 else None)
        ax.barh(y + .19, harmed, .36, color=bf.RED, edgecolor="black", linewidth=.4, label="Correct inputs made grossly wrong (of 27)" if y == 0 else None)
        ax.text(repaired + .4, y - .19, str(repaired), va="center", fontsize=5.6)
        ax.text(harmed + .4, y + .19, str(harmed), va="center", fontsize=5.6)
    ax.set(yticks=range(len(methods)), xticks=range(0, 21, 5), ylim=(len(methods) - .4, -1.5), xlim=(0, 22), xlabel="Placements")
    ax.set_yticklabels([name for _, name in methods], fontsize=5.8)
    ax.legend(fontsize=5.4, loc="upper right", handlelength=1)
    title(ax, "b", "Candidate searches on the same inputs")

    ax = axes[2]
    C = pd.read_csv(ROOT / "results/64_branch_comparison/counts.csv").query("dataset == 'mob_st1k'").set_index("configuration")
    options = (("R0", "Frozen v0.6"), ("C-hold", "Hold rule"), ("C-grid", "25-µm grid"), ("X-fft", "Correlation search"),
               ("X-bidirectional", "Both directions"), ("X-all", "Correlation search, both\ndirections and hold rule"))
    for y, (key, _) in enumerate(options):
        ax.barh(y, C.loc[key, "worsened"], .55, color=bf.RED, edgecolor="black", linewidth=.4)
        ax.text(C.loc[key, "worsened"] + .4, y, f"{C.loc[key, 'worsened']} worsened; {C.loc[key, 'repaired']} repaired", va="center", fontsize=5.6)
    ax.set(yticks=range(len(options)), ylim=(len(options) - .4, -.6), xlim=(0, 40), xlabel="Moves that worsened a placement\n(396 olfactory bulb placements)")
    ax.set_yticklabels([name for _, name in options], fontsize=5.8)
    title(ax, "c", "Candidate options on inspected placements")


DRAWN = {"Draw_brain_series": (draw_brain_series, [(9.0, 2.6)]), "Draw_stack3d": (draw_stack3d, [(4.5, 2.15), (2.25, 2.15), (2.25, 2.15)]),
         "Draw_stack_diagnostics": (draw_stack_diagnostics, [(4.5, 3.2)] * 4), "Draw_candidates": (draw_candidates, [(4.5, 3.0), (4.5, 3.0), (4.5, 3.0)]),
         "Draw_origin": (draw_origin, [(4.5, 3.0)] * 2 + [(2.6, 2.7)] * 4 + [(3.2, 2.7)] * 3), "Draw_spinal_cord": (draw_spinal_cord, [(4.5, 3.4)] * 4), "Draw_barseq": (draw_barseq, [(4.5, 3.4)] * 4), "Draw_tradeoff": (draw_tradeoff, [(3.4, 2.9)] * 9),
         "Draw_new_aligners": (draw_new_aligners, [(4.4, 2.9)] * 2), "Draw_baseline_new": (draw_baseline_new, [(9.0, 2.6)]), "Draw_downstream": (draw_downstream, [(3.2, 2.9)] * 3), "Draw_downstream_detail": (draw_downstream_detail, [(3.4, 2.8)] * 6),
         "Draw_slideseq": (draw_slideseq, [(3.6, 3.0), (5.4, 3.0)]), "Draw_operating": (draw_operating, [(3.2, 3.1)] * 3), "Draw_operating_detail": (draw_operating_detail, [(2.6, 2.5)] * 12),
         "Draw_more_landmarks": (draw_more_landmarks, [(4.5, 3.0)] * 2), "Draw_budget": (draw_budget, [(4.5, 3.0)] * 2), "Draw_pose_sets": (draw_pose_sets, [(9.0, 2.4)]),
         "Draw_deletion": (draw_deletion, [(4.5, 3.0)]), "Draw_problem": (draw_problem, [(3.6, 3.2)] * 3), "Draw_trace": (draw_trace, [(9.0, 3.0)]),
         "Draw_division": (draw_division, [(9.0, 3.0)]), "Draw_allen_decks": (draw_decks, [(9.0, 2.2)]), "Draw_region_calls": (draw_region_calls, [(3.6, 3.3)] * 3)}

IMAGES = {
    "Image_planted_errors": ("docs/figures/fig3_planted_errors.png", None, None),
}

# composite -> ordered entries (source name, panel indices or None for all, options)
PLAN = {'Figure_1': [('Figure_1_method', None, {'span': 12, 'h': 3.0}),
              ('Draw_problem', None, {'span': 4, 'h': 2.9}),
              ('Draw_brain_series', None, {'span': 12, 'h': 2.3})],
 'Figure_2': [('Figure_S41_v06_development_rerun', [0, 2], {'span': 6, 'h': 2.8}),
              ('Draw_budget', None, {'span': 4, 'h': 2.5}),
              ('Figure_S41_v06_development_rerun', [3], {'span': 4, 'h': 2.5}),
              ('Draw_new_aligners', None, {'span': 6, 'h': 2.5}),
              ('Figure_16_subject_dependence', [0], {'span': 4, 'h': 2.5}),
              ('Draw_deletion', None, {'span': 8, 'h': 2.5})],
 'Figure_3': [('Draw_baseline_new', None, {'span': 12, 'h': 2.5}),
              ('Draw_tradeoff', [0, 1, 2], {'span': 4, 'h': 2.4}),
              ('Draw_tradeoff', [4, 5], {'span': 4, 'h': 2.6}),
              ('Draw_barseq', [0], {'span': 4, 'h': 2.6}),
              ('Draw_barseq', [1, 2, 3], {'span': 4, 'h': 2.6})],
 'Figure_4': [('Figure_S18_vizgen_spatial', [0, 1], {'span': 4, 'h': 2.6}),
              ('Figure_5_landmarks', [0], {'span': 4, 'h': 2.6}),
              ('Figure_5_landmarks', [2, 3], {'span': 3, 'h': 2.5}),
              ('Figure_6_held_genes', [0], {'span': 6, 'h': 2.5}),
              ('Draw_more_landmarks', None, {'span': 6, 'h': 2.6}),
              ('Figure_7_holdout_decisions', [0, 1], {'span': 4, 'h': 2.6}),
              ('Draw_slideseq', [0], {'span': 4, 'h': 2.6})],
 'Figure_5': [('Draw_stack3d', [0], {'span': 6, 'h': 2.15}),
              ('Draw_stack3d', [1, 2], {'span': 3, 'h': 2.15}),
              ('Draw_allen_decks', None, {'span': 12, 'h': 1.9}),
              ('Draw_trace', None, {'span': 6, 'h': 2.4}),
              ('Draw_slideseq', [1], {'span': 6, 'h': 2.4}),
              ('Figure_8_graph_ablation', [0, 3], {'span': 4, 'h': 2.5}),
              ('Draw_stack_diagnostics', [0], {'span': 4, 'h': 2.5}),
              ('Draw_origin', [0, 1], {'span': 6, 'h': 2.4})],
 'Figure_6': [('Draw_region_calls', None, {'span': 4, 'h': 2.15}),
              ('Figure_15_biology_v06', [0, 2], {'span': 4, 'h': 2.5}),
              ('Draw_downstream', [0], {'span': 4, 'h': 2.5}),
              ('Draw_downstream', [2], {'span': 4, 'h': 2.5}),
              ('Draw_division', None, {'span': 8, 'h': 2.5}),
              ('Figure_15_biology_v06', [3, 4, 5], {'span': 4, 'h': 2.5})],
 'Figure_7': [('Figure_S18_vizgen_spatial', [3, 4, 5], {'span': 3, 'h': 2.4}),
              ('Figure_7_holdout_decisions', [3], {'span': 3, 'h': 2.4}),
              ('Draw_operating_detail', [1, 5, 9], {'span': 4, 'h': 2.4}),
              ('Draw_spinal_cord', None, {'span': 6, 'h': 2.8})],
 'Figure_8': [('Draw_pose_sets', None, {'span': 12, 'h': 2.4}),
              ('Figure_14_external_conformal', [0, 1], {'span': 4, 'h': 2.6}),
              ('Figure_16_subject_dependence', [4], {'span': 4, 'h': 2.6}),
              ('Draw_operating', None, {'span': 4, 'h': 2.8}),
              ('Draw_operating_detail', [7], {'span': 4, 'h': 2.6}),
              ('Draw_candidates', [0], {'span': 8, 'h': 2.6})],
 'Figure_S1': [('Figure_S26_evidence_coverage', None, {'h': 3.7}),
               ('Image_planted_errors', None, {'span': 12, 'h': 6.6})],
 'Figure_S2': [('Figure_S27_planted_components', None, {'span': 3}),
               ('Figure_S28_dlpfc_sampling', None, {'span': 3}),
               ('Figure_S3_robustness', None, {'span': 3}),
               ('Figure_S24_runtime_sensitivity', None, {'span': 3}),
               ('Figure_S6_dataset_decisions', None, {'span': 3})],
 'Figure_S3': [('Figure_S4_dlpfc_methods', None, {'span': 3}),
               ('Figure_S5_allen_methods', None, {'span': 3}),
               ('Figure_S7_detection_by_dataset', None, {'span': 3}),
               ('Figure_S8_budget_and_margins', None, {'span': 3}),
               ('Figure_3_baselines', [2], {'span': 4}),
               ('Figure_4_fair_baselines', [0, 1], {'span': 4}),
               ('Figure_S41_v06_development_rerun', [1], {'span': 6})],
 'Figure_S4': [('Figure_S9_AllenMERFISH_sections', None, {'span': 4}),
               ('Figure_S10_Zhuang_ABCA_1_sections', None, {'span': 4}),
               ('Figure_S11_Zhuang_ABCA_3_sections', None, {'span': 4}),
               ('Figure_10_legacy_reconstruction', None, {'span': 3}),
               ('Figure_8_graph_ablation', [2], {'span': 4}),
               ('Figure_S23_hypothalamus_layout', None, {'span': 4})],
 'Figure_S5': [('Figure_11_allen_biology', None, {'span': 3}),
               ('Figure_S12_all_division_markers', None, {'span': 12, 'h': 4.3}),
               ('Figure_S13_structures_and_genes', None, {'span': 3})],
 'Figure_S6': [('Figure_S33_allen_biology_v06', None, {}), ('Figure_S36_allen_geometry_v06', None, {})],
 'Figure_S7': [('Figure_S2_published_atlases', None, {'span': 3}),
               ('Figure_12_flysta_biology', None, {'span': 3}),
               ('Figure_S14_all_flysta_cases', None, {'span': 3}),
               ('Figure_S15_flysta_gene_continuity', None, {'span': 3, 'h': 2.0})],
 'Figure_S8': [('Figure_S34_flysta_genes_v06', None, {'span': 4, 'h': 2.3}),
               ('Figure_S35_flysta_tissues_v06', None, {'span': 6})],
 'Figure_S9': [('Figure_S16_openst_all_pairs', None, {}),
               ('Figure_S17_negative_controls', None, {}),
               ('Figure_13_xenium', None, {'span': 3})],
 'Figure_S10': [('Figure_S18_vizgen_spatial', [6, 7, 8], {'span': 2, 'h': 2.0}),
                ('Figure_S19_vizgen_spatial', None, {'span': 2, 'h': 2.0}),
                ('Figure_S20_native_stalign', None, {'span': 3}),
                ('Figure_S25_held_gene_details', None, {'span': 3}),
                ('Figure_6_held_genes', [2], {'span': 3})],
 'Figure_S11': [('Figure_S21_holdout_edges', None, {}), ('Figure_S22_holdout_sections', None, {})],
 'Figure_S12': [('Figure_S29_calibration_risks', None, {'span': 3}),
                ('Figure_S30_calibration_support', None, {'span': 3}),
                ('Figure_S31_external_conformal_edges', None, {'span': 3}),
                ('Figure_S32_external_conformal_limits', None, {'span': 3}),
                ('Figure_9_conformal', [2, 5], {'span': 3}),
                ('Figure_14_external_conformal', [5], {'span': 3})],
 'Figure_S13': [('Figure_S37_cluster_bootstrap', None, {}),
                ('Figure_16_subject_dependence', [1, 3], {}),
                ('Figure_S38_subject_calibration', [0, 2, 4, 5], {}),
                ('Figure_S39_dlpfc_coverage_diagnosis', None, {})],
 'Figure_S14': [('Figure_S40_dlpfc_source_calibration', None, {})],
 'Figure_S15': [('Draw_operating_detail', [0, 4, 8], {'span': 3, 'h': 2.2}),
                ('Draw_operating_detail', [2, 6, 10], {'span': 3, 'h': 2.2}),
                ('Draw_operating_detail', [3, 11], {'span': 3, 'h': 2.2})],
 'Figure_S16': [('Draw_downstream_detail', None, {'span': 4, 'h': 2.5})],
 'Figure_S17': [('Figure_2_development', None, {'span': 6, 'h': 2.8})],
 'Figure_S18': [('Figure_3_baselines', [0, 1], {'span': 6, 'h': 2.7}),
                ('Figure_4_fair_baselines', [2, 3], {'span': 6, 'h': 2.7})],
 'Figure_S19': [('Figure_S18_vizgen_spatial', [2], {'span': 4, 'h': 2.6}),
                ('Figure_5_landmarks', [1], {'span': 4, 'h': 2.6}),
                ('Figure_6_held_genes', [1], {'span': 4, 'h': 2.6})],
 'Figure_S20': [('Figure_S41_v06_development_rerun', [4, 5], {'span': 6, 'h': 3.0})],
 'Figure_S21': [('Figure_15_biology_v06', [1], {'span': 6, 'h': 2.8}),
                ('Draw_downstream', [1], {'span': 6, 'h': 2.8})],
 'Figure_S22': [('Figure_9_conformal', [0, 1, 3, 4], {'span': 6, 'h': 2.7}),
                ('Figure_14_external_conformal', [2, 3, 4], {'span': 4, 'h': 2.7})],
 'Figure_S23': [('Figure_16_subject_dependence', [2, 5], {'span': 6, 'h': 2.7}),
                ('Figure_S38_subject_calibration', [1, 3], {'span': 6, 'h': 2.7})],
 'Figure_S24': [('Draw_tradeoff', [3, 6, 7, 8], {'span': 6, 'h': 2.6})],
 'Figure_S25': [('Draw_origin', [2, 3, 4, 5], {'span': 3, 'h': 2.5}),
                ('Draw_origin', [6, 7, 8], {'span': 4, 'h': 2.5})],
 'Figure_S26': [('Draw_stack_diagnostics', [1, 2, 3], {'span': 4, 'h': 2.8})],
 'Figure_S27': [('Draw_candidates', [1, 2], {'span': 6, 'h': 2.8})]}


def retitle(pattern):
    """A shorter title that keeps the landmark error the drawing function computed."""
    def apply(p):
        p.title_text = pattern.format(int(re.search(r"TRE (\d+)", p.title_text).group(1)))
    return apply


def tweak_starts(head):
    """The eight STalign starts, shown at a quarter of the canvas width: move the labels apart."""
    def apply(p):
        p.title_text = head
        offsets = {"135°": (-2, 5), "090°": (5, -3), "045°": (3, -9)}
        for t in p.ax.texts:
            if t.get_text().startswith("ρ with"):
                t.set(position=(.04, .04), ha="left", va="bottom", fontsize=6.5)
            elif t.get_text() in offsets:
                t.xyann = offsets[t.get_text()]
    return apply


def tweak_every_pair(p):
    for axis in (p.ax.xaxis, p.ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles, labels = p.ax.get_legend_handles_labels()
    p.ax.legend(handles, labels, fontsize=5.8, loc="upper left", handletextpad=.3, borderaxespad=.2)
    p.legend_fixed = True


def tweak_handedness(p):
    for t in p.ax.texts:
        t.set_fontsize(6.2 if "→" in t.get_text() else 7)


# adjustments to archive panels that a main figure shows narrower than they were drawn: (source, index) -> function
TWEAKS = {("Figure_5_landmarks", 2): tweak_starts("STalign's own score tracks landmark error"),
          ("Figure_5_landmarks", 3): tweak_starts("PoiseST percentile tracks it without the aligner"),
          ("Figure_7_holdout_decisions", 1): tweak_every_pair,
          ("Figure_7_holdout_decisions", 3): tweak_handedness,
          ("Figure_S18_vizgen_spatial", 0): retitle("Vizgen pair as aligned by FGW: landmark error {:,} µm"),
          ("Figure_S18_vizgen_spatial", 1): retitle("After expression-based correction: landmark error {:,} µm"),
          ("Figure_S18_vizgen_spatial", 3): retitle("Reflected FGW placement: landmark error {:,} µm"),
          ("Figure_S18_vizgen_spatial", 4): retitle("After the expression-only decision: {:,} µm"),
          ("Figure_S18_vizgen_spatial", 5): retitle("With the mounting assumption: {:,} µm")}


class Panel:
    def __init__(self, ax, source, index, w, h):
        self.ax, self.source, self.index, self.w, self.h = ax, source, index, w, h
        self.old_letter, self.letter_artist, self.title_text = None, None, None
        self.span = self.height = self.cell = None


class State:
    queue, source, count = [], None, 0
    panels = {}        # axes -> Panel
    masters = {}       # composite -> figure
    legends = {}       # source -> [(args, kwargs, first axis)]
    notes = {}         # source -> [text]


def route(source, index):
    for composite, entries in PLAN.items():
        for name, indices, _ in entries:
            if name == source and (indices is None or index in indices):
                return composite
    for composite, entries in PLAN.items():          # blank helper axes of a split source: park them with its first use
        if any(name == source for name, _, _ in entries):
            return composite
    raise KeyError(f"panel {index} of {source} is not placed in PLAN")


def master(composite):
    if composite not in State.masters:
        State.masters[composite] = ORIGINAL["figure"](figsize=(WIDTH, 8))
    return State.masters[composite]


def new_axes(w, h):
    index = State.count
    State.count += 1
    ax = master(route(State.source, index)).add_axes([.1, .1, .3, .3])
    State.panels[ax] = Panel(ax, State.source, index, w, h)
    return ax


class Proxy:
    """Stands in for the figure a drawing function believes it owns."""

    def __init__(self, figsize):
        self.figsize = figsize or (7.1, 5)
        self.first = None

    def subplots_adjust(self, *a, **k): pass
    def tight_layout(self, *a, **k): pass
    def suptitle(self, *a, **k): pass
    def align_ylabels(self, *a, **k): pass

    def legend(self, *args, **kwargs):
        State.legends.setdefault(State.source, []).append((args, kwargs))

    def text(self, x, y, s, **kwargs):
        State.notes.setdefault(State.source, []).append(s)

    def colorbar(self, mappable, cax=None, ax=None, **kwargs):
        for key in ("shrink", "fraction", "pad", "aspect", "location"):
            kwargs.pop(key, None)
        if cax is None:
            host = ax if not isinstance(ax, (list, tuple, np.ndarray)) else list(np.ravel(ax))[-1]
            cax = host.inset_axes([1.03, .12, .035, .76])
        bar = cax.figure.colorbar(mappable, cax=cax, **kwargs)
        bar.ax.tick_params(labelsize=6, length=2)
        bar.outline.set_linewidth(.4)
        return bar

    def add_gridspec(self, nrows, ncols, **kwargs):
        return GridSpec(nrows, ncols, **kwargs)

    def add_subplot(self, spec):
        grid = spec.get_gridspec()
        widths = np.array(grid.get_width_ratios() or [1] * grid.ncols, float)
        heights = np.array(grid.get_height_ratios() or [1] * grid.nrows, float)
        w = self.figsize[0] * widths[spec.colspan].sum() / widths.sum()
        h = self.figsize[1] * heights[spec.rowspan].sum() / heights.sum()
        return new_axes(w, min(h, self.figsize[1] * .62))


def start_source():
    State.source = State.queue.pop(0)
    State.count = 0


def subplots(nrows=1, ncols=1, figsize=None, squeeze=True, gridspec_kw=None, **kwargs):
    start_source()
    proxy = Proxy(figsize)
    kw = gridspec_kw or {}
    heights = np.array(kw.get("height_ratios", [1] * nrows), float)
    widths = np.array(kw.get("width_ratios", [1] * ncols), float)
    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            axes[i, j] = new_axes(proxy.figsize[0] * widths[j] / widths.sum(),
                                  proxy.figsize[1] * heights[i] / heights.sum())
    if squeeze:
        axes = axes.item() if axes.size == 1 else axes.squeeze()
    return proxy, axes


def figure(figsize=None, **kwargs):
    start_source()
    return Proxy(figsize)


def save(fig, name):
    assert name == State.source, (name, State.source)


def title(ax, letter, text):
    panel = State.panels.get(ax)
    if panel is None:
        ax.set_title(text, loc="left", pad=7)
    else:
        panel.old_letter, panel.letter_artist, panel.title_text = letter, True, " ".join(text.split("\n"))


ORIGINAL = {"figure": plt.figure, "subplots": plt.subplots}


def draw_everything():
    plt.subplots, plt.figure = subplots, figure
    for module in (bf, be, bb, bc, bk, bd, bh, bv):
        module.save, module.title = save, title
    bf.shutil.copyfile = lambda *a, **k: None      # Figure S1 is embedded as an image panel instead
    for function, names in SOURCES:
        State.queue = list(names)
        function()
        assert not State.queue, (function.__name__, State.queue)
    for name, (function, sizes) in DRAWN.items():
        State.source, State.count = name, 0
        function([new_axes(w, h) for w, h in sizes])
    for name, (path, crop, heading) in IMAGES.items():
        State.source, State.count = name, 0
        image = plt.imread(ROOT / path)
        if crop:
            hgt, wid = image.shape[:2]
            image = image[int(crop[1] * hgt):int(crop[3] * hgt), int(crop[0] * wid):int(crop[2] * wid)]
        ax = new_axes(WIDTH, 3)
        ax.imshow(image, interpolation="lanczos")
        ax.axis("off")
        State.panels[ax].aspect = image.shape[0] / image.shape[1]
        if heading:
            title(ax, "a", heading)
        else:
            State.panels[ax].old_letter = "a–f"
    plt.subplots, plt.figure = ORIGINAL["subplots"], ORIGINAL["figure"]


def is_blank(ax):
    return not (ax.axison or ax.images or ax.collections or ax.lines or ax.patches or ax.texts or ax.child_axes or ax.tables)


def default_span(w):
    return 12 if w > 6.5 else 4 if w >= 2.9 else 3


def tight(ax, twins, renderer):
    boxes = [a.get_tightbbox(renderer) for a in [ax] + twins]
    return Bbox.union([b for b in boxes if b is not None])


def compose(composite, records):
    fig = State.masters[composite]
    ordered = []
    for name, indices, options in PLAN[composite]:
        chosen = [p for p in State.panels.values() if p.source == name and (indices is None or p.index in indices)]
        chosen = [p for p in sorted(chosen, key=lambda p: p.index) if not is_blank(p.ax)]
        assert chosen, (composite, name)
        for p in chosen:
            p.span = options.get("span", default_span(p.w))
            p.height = options.get("h", float(np.clip(p.h * SCALE, 1.9, 6.0)))
            if "h" not in options and p.span <= 3:
                p.height = min(p.height, 2.4)
            p.fresh = p is chosen[0] and options.get("new_row", False)
            if (p.source, p.index) in TWEAKS:
                TWEAKS[(p.source, p.index)](p)
        for args, kwargs in State.legends.get(name, []):
            if indices is None or 0 in indices:
                host = chosen[0].ax
                old = host.get_legend()
                handles, labels = (args + (None, None))[:2] if args else host.get_legend_handles_labels()
                legend = host.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=6,
                                     ncol=min(len(labels), 2), frameon=False, borderaxespad=.2,
                                     handlelength=1.4, columnspacing=1.0, markerscale=kwargs.get("markerscale", 1))
                if old is not None:
                    host.add_artist(old)
                chosen[0].raised = legend
        for p in chosen:
            legend = p.ax.get_legend()
            if legend is not None and legend is not getattr(p, "raised", None) and legend.get_bbox_to_anchor() is p.ax.bbox \
                    and not getattr(p, "legend_fixed", False):
                legend._loc = 0
        for note in State.notes.get(name, []):
            chosen[-1].ax.text(0, -.24, note, transform=chosen[-1].ax.transAxes, fontsize=6, va="top")
        ordered += chosen
    # remove panels of this figure that were blank
    for p in [p for p in State.panels.values() if p.ax.figure is fig and p not in ordered]:
        assert is_blank(p.ax), (composite, p.source, p.index)
        p.ax.remove()
    # letters
    assert len(ordered) <= 26, (composite, len(ordered))
    letters, used = {}, iter(string.ascii_lowercase)
    for p in ordered:
        if p.source in UNLETTERED:
            p.letter = ""
            records.append(dict(old_figure=p.source, old_panel=p.old_letter or "", old_index=p.index,
                                new_figure=composite, new_panel=""))
            continue
        key = (p.source, p.old_letter if p.letter_artist is not None else f"#{p.index}")
        if key not in letters:
            letters[key] = next(used)
        p.letter = letters[key]
        records.append(dict(old_figure=p.source, old_panel=p.old_letter or "", old_index=p.index,
                            new_figure=composite, new_panel=p.letter))
    # rows
    rows, row, used_cols = [], [], 0
    for p in ordered:
        if row and (used_cols + p.span > COLS or p.fresh):
            rows.append(row)
            row, used_cols = [], 0
        row.append(p)
        used_cols += p.span
    rows.append(row)
    if len(rows) > 1 and len(rows[-1]) == 1 and rows[-1][0].span <= 4 and len(rows[-2]) >= 3 \
            and len({p.span for p in rows[-2]}) == 1 and rows[-2][0].span == rows[-1][0].span \
            and not getattr(rows[-1][0], "aspect", None):
        rows[-1].insert(0, rows[-2].pop())
    for r in rows:
        filled = sum(p.span for p in r)
        if filled < COLS and (filled >= 8 or len(r) > 1):
            target = COLS
            extra = target - filled
            for k in range(extra):
                r[k % len(r)].span += 1
    heights = [max(p.height for p in r) for r in rows]
    total = sum(heights) + .1
    fig.set_size_inches(WIDTH, total)
    unit = WIDTH / COLS
    y = total - .05
    for r, hgt in zip(rows, heights):
        x = 0
        for p in r:
            p.cell = (x, y - hgt, x + p.span * unit, y)
            p.row = r
            x += p.span * unit
        y -= hgt
    twins = {p.ax: [] for p in ordered}
    for extra in fig.axes:
        if extra not in State.panels:
            for p in ordered:
                if extra in p.ax.get_shared_x_axes().get_siblings(p.ax) or extra in p.ax.get_shared_y_axes().get_siblings(p.ax):
                    twins[p.ax].append(extra)

    def place(p, box):
        rect = [box[0] / WIDTH, box[1] / total, (box[2] - box[0]) / WIDTH, (box[3] - box[1]) / total]
        for a in [p.ax] + twins[p.ax]:
            a.set_position(rect)
        p.box = box

    pad = .07
    for p in ordered:
        x0, y0, x1, y1 = p.cell
        p.head = 0.0
        if p.source not in UNLETTERED:
            fig.text((x0 + pad) / WIDTH, (y1 - pad) / total, p.letter, weight="bold", fontsize=11, va="top", ha="left")
            p.head = .2
            if p.title_text:
                wrapped = textwrap.fill(p.title_text, max(14, int((x1 - x0 - .42) / .062)))
                fig.text((x0 + pad + .2) / WIDTH, (y1 - pad - .015) / total, wrapped, weight="bold", fontsize=8.2,
                         va="top", ha="left", linespacing=1.15)
                p.head = .09 + .135 * (wrapped.count("\n") + 1)
        for a in [p.ax] + twins[p.ax]:
            label = " ".join(a.get_ylabel().split())
            limit = max(18, int((y1 - y0 - p.head - .75) / .058))
            if len(label) > limit:
                a.set_ylabel(textwrap.fill(label, int(len(label) / 2) + 6), linespacing=1.05)
            label = " ".join(a.get_xlabel().split()) if len(a.get_xlabel()) > max(18, int((x1 - x0 - .9) / .058)) else ""
            limit = max(18, int((x1 - x0 - .9) / .058))
            if len(label) > limit:
                a.set_xlabel(textwrap.fill(label, int(len(label) / 2) + 6), linespacing=1.05)
        for a in [p.ax] + twins[p.ax]:
            for axis in (a.xaxis, a.yaxis):
                if axis.get_scale() == "log":
                    lo, hi = sorted(axis.get_view_interval())
                    if lo > 0 and hi / lo >= 8:
                        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for table in p.ax.tables:
            table._bbox = [0, 0, 1, 1]
            table.auto_set_font_size(False)
            table.set_fontsize(6.5)
        if p.ax.axison and not len(p.ax.get_xticks()) and not len(p.ax.get_yticks()):
            for spine in p.ax.spines.values():
                spine.set_visible(False)
        place(p, (x0 + .62, y0 + .5, x1 - .14, y1 - .3 - p.head))
    for _ in range(6):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if _ == 2:
            for p in ordered:
                for a in [p.ax] + twins[p.ax]:
                    labels = [t for t in a.get_xticklabels() if t.get_text() and t.get_visible()]
                    boxes = sorted((t.get_window_extent(renderer) for t in labels), key=lambda b: b.x0)
                    if any(b0.x1 > b1.x0 - 1 for b0, b1 in zip(boxes, boxes[1:])) and not any(t.get_rotation() for t in labels):
                        plt.setp(labels, rotation=35, ha="right", rotation_mode="anchor")
            fig.canvas.draw()
        for p in ordered:
            if p.ax.tables:
                x0, y0, x1, y1 = p.cell
                place(p, (x0 + .12, y0 + .12, x1 - .12, y1 - .12 - p.head))
                continue
            tb = tight(p.ax, twins[p.ax], renderer)
            bx0, by0, bx1, by1 = [v / fig.dpi for v in (tb.x0, tb.y0, tb.x1, tb.y1)]
            x0, y0, x1, y1 = p.cell
            a0, b0, a1, b1 = p.box
            if getattr(p, "aspect", None) or p.ax.get_aspect() != "auto":
                # equal-aspect panels: keep them inside the cell, do not stretch
                actual = p.ax.get_position()
                a0, a1 = a0 + max(0, x0 + pad - bx0), a1 - max(0, bx1 - (x1 - pad))
                b0, b1 = b0 + max(0, y0 + pad - by0), b1 - max(0, by1 - (y1 - pad - p.head))
                if _ == 0:
                    a0, b0, a1, b1 = x0 + .1, y0 + .1, x1 - .1, y1 - .1 - p.head
            else:
                a0 += (x0 + pad) - bx0
                a1 -= bx1 - (x1 - pad)
                b0 += (y0 + pad) - by0
                b1 -= by1 - (y1 - pad - p.head - .04)
            a1 = max(a1, a0 + .35 * (x1 - x0))
            b1 = max(b1, b0 + .3 * (y1 - y0))
            place(p, (a0, b0, a1, b1))
    # align plot areas within a row
    for r in rows:
        free = [p for p in r if p.ax.get_aspect() == "auto" and not getattr(p, "aspect", None)]
        if len(free) > 1:
            low, high = max(p.box[1] for p in free), min(p.box[3] for p in free)
            for p in free:
                if abs(p.height - max(q.height for q in r)) < .05:
                    place(p, (p.box[0], low, p.box[2], high))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{composite}.{ext}", dpi=300)
    plt.close(fig)
    return len(ordered), total


def compose_only(composites):
    """Draw and compose the named composites alone and leave every other figure file untouched. They must consist of
    panels drawn in this file (DRAWN); their rows replace those of the same composites in panel_map.csv."""
    plt.rcParams.update(STYLE)
    OUT.mkdir(exist_ok=True)
    records, drawn = [], set()
    for composite in composites:
        for name, _, _ in PLAN[composite]:
            if name in drawn:
                continue
            drawn.add(name)
            if name not in DRAWN or any(name == other for c, entries in PLAN.items() if c not in composites for other, _, _ in entries):
                raise SystemExit(f"{composite}: panel source {name} is not confined to the requested figures; run the complete build")
            function, sizes = DRAWN[name]
            State.source, State.count = name, 0
            function([new_axes(w, h) for w, h in sizes])
    for composite in composites:
        n, height = compose(composite, records)
        print(f"{composite}: {n} panels, {WIDTH:.1f} x {height:.1f} in", flush=True)
    old = pd.read_csv(OUT / "panel_map.csv", keep_default_na=False)
    table = pd.concat([old[~old.new_figure.isin(composites)], pd.DataFrame(records)], ignore_index=True)
    rank = {name: k for k, name in enumerate(PLAN)}
    table = table.iloc[np.argsort(table.new_figure.map(rank).to_numpy(), kind="stable")]
    table.to_csv(OUT / "panel_map.csv", index=False)


def main():
    import sys
    if "--only" in sys.argv:
        return compose_only(sys.argv[sys.argv.index("--only") + 1:])
    plt.rcParams.update(STYLE)
    draw_everything()
    OUT.mkdir(exist_ok=True)
    records = []
    for composite in PLAN:
        n, height = compose(composite, records)
        print(f"{composite}: {n} panels, {WIDTH:.1f} x {height:.1f} in", flush=True)
    table = pd.DataFrame(records)
    placed = set(zip(table.old_figure, table.old_index))
    missing = [(p.source, p.index) for p in State.panels.values()
               if (p.source, p.index) not in placed and not is_blank(p.ax)]
    assert not missing, missing
    table.to_csv(OUT / "panel_map.csv", index=False)


if __name__ == "__main__":
    main()
