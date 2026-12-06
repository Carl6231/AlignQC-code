"""Graphical abstract (square, white background).

Every tissue image is a real Allen MERFISH section coloured by CCF division (colours are for display only and
are never used by AlignQC). Band 1, the problem: sections at the positions given by an aligner (FGW edges,
uniform graph) and the fraction of benchmarked alignments that failed. Band 2, the checks: candidate poses are
the same real section turned and mirrored; the null histogram, score bars and gauge are schematic. Band 3, what
is new: outcome of accepting any similarity gain versus AlignQC, unresolved handedness, and the decision counts
(step 47, v0.6 expression-only branch). Band 4: the corrected sections and results reported in the manuscript.
Assets: analysis/tools/export_graphical_abstract_assets.py.

    python manuscript/build_graphical_abstract.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from ga_assets import Brain

OUT = Path(__file__).resolve().parent / "figures"
INK, SOFT, RED, TEAL, NAVY, BLUE, GOLD, GREY = "#111827", "#66758A", "#D1495B", "#2A9D8F", "#1F3F63", "#2B5C8A", "#E9A23B", "#B8C0CA"
TINT = "#F1F6FA"
SECTIONS = [20, 24, 26, 29, 30, 33, 35, 38]        # three of these eight are misplaced by the aligner
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42})


def plate(ax, brain, xy, colour, centre, scale, squash=.46, rise=.20, s=1.0, alpha=1.0, clip=None, z=3.0, flat=False):
    p = xy * scale
    X = centre[0] + p[:, 0] * (1 if flat else squash)
    Y = centre[1] + p[:, 1] + (0 if flat else p[:, 0] * rise)
    layers = [ax.scatter(X + .22 * scale / 2, Y - .22 * scale / 2, s=s * 2.4, c=NAVY, lw=0, marker="s", rasterized=True, zorder=z, alpha=.10 * alpha),
              ax.scatter(X, Y, s=s * 3.0, c="white", lw=0, marker="s", rasterized=True, zorder=z + .002, alpha=alpha),
              ax.scatter(X, Y, s=s, c=colour, lw=0, marker="s", rasterized=True, zorder=z + .004, alpha=alpha)]
    if clip is not None:
        for layer in layers:
            layer.set_clip_path(clip)


def deck(ax, brain, variant, indices, origin, gap, scale, s, alpha=1.0, clip=None, z=3.0):
    for k, i in enumerate(indices):
        plate(ax, brain, brain.xy[variant][i], brain.colour[i], (origin[0] + k * gap, origin[1]), scale, s=s, alpha=alpha,
              clip=clip, z=z + k * .01)


def band(ax, y0, y1, number, head):
    ax.add_patch(FancyBboxPatch((1.5, y0), 97, y1 - y0, boxstyle="round,pad=0,rounding_size=1.8", fc=TINT, ec="none", zorder=1))
    ax.add_patch(Circle((4.6, y1 - 2.9), 1.7, fc=NAVY, ec="none", zorder=4))
    ax.text(4.6, y1 - 2.95, str(number), color="white", fontsize=9.5, weight="bold", ha="center", va="center", zorder=5)
    ax.text(7.4, y1 - 2.95, head, color=INK, fontsize=10.2, weight="bold", va="center", zorder=5)


def arrow(ax, a, b, colour=INK, lw=2.6, scale=20):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=colour, zorder=10, shrinkA=0, shrinkB=0))


def rotate(xy, degrees, mirror=False):
    t = np.deg2rad(degrees)
    out = xy * ([-1, 1] if mirror else [1, 1])
    return out @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T


def build():
    brain = Brain()
    error = [np.median(np.linalg.norm(brain.xy["before"][i] - brain.xy["ref"][i], axis=1)) for i in SECTIONS]
    fixed = [np.median(np.linalg.norm(brain.xy["after"][i] - brain.xy["ref"][i], axis=1)) for i in SECTIONS]
    assert sum(e > 2 for e in error) == 3 and max(fixed) < .6, (error, fixed)
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
    ax.axis("off")
    ax.text(2.5, 96.9, "AlignQC", fontsize=20, weight="bold", color=NAVY, va="center")
    ax.text(23.5, 96.6, "audits expression support for aligned sections and conditionally corrects global pose errors",
            fontsize=7.9, color=SOFT, va="center")

    def head(x, y, text):
        ax.text(x, y, text, fontsize=8.8, weight="bold", color=INK, ha="center", va="center", zorder=5)

    def note(x, y, text):
        ax.text(x, y, text, fontsize=6.7, color=SOFT, ha="center", va="center", linespacing=1.25, zorder=5)

    # ---- band 1: the problem
    band(ax, 72.0, 93.5, 1, "The problem: a returned alignment can still contain pose errors")
    for k, name in enumerate(["PASTE", "PASTE2", "moscot", "STalign", "SLAT", "FGW"]):
        x, y = 3.6 + (k % 3) * 7.5, 84.6 - (k // 3) * 3.5
        ax.add_patch(FancyBboxPatch((x, y - 1.3), 6.9, 2.6, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec=GREY, lw=.7, zorder=3))
        ax.text(x + 3.45, y - .05, name, fontsize=5.9, color=SOFT, ha="center", va="center", zorder=4)
    ax.text(8.6, 76.0, "22%", fontsize=21, weight="bold", color=RED, ha="center", va="center", zorder=5)
    ax.text(15.2, 76.1, "of 1,317 development outputs\nmet the failure criteria", fontsize=6.7, color=INK, va="center", linespacing=1.25, zorder=5)
    gap, y1, scale = 7.9, 81.6, 1.36
    x1 = 37.5
    deck(ax, brain, "before", SECTIONS, (x1, y1), gap, scale, s=.70, alpha=.36)
    focus, zoom = 4, 1.2
    centre, radius = (x1 + focus * gap + .4, y1), 9.0
    ax.add_patch(Circle(centre, radius, fc="white", ec="none", zorder=6))
    lens = Circle(centre, radius, transform=ax.transData)
    assert error[focus] > 2 and error[focus - 1] < 2 and error[focus + 1] < 2
    deck(ax, brain, "before", SECTIONS[focus - 1:focus + 2], (centre[0] - 6.4, y1), 6.4, scale * zoom, s=.70 * zoom ** 2, clip=lens, z=7)
    ax.add_patch(Circle(centre, radius, fc="none", ec=NAVY, lw=3.0, zorder=12))
    hx, hy = centre[0] + radius * .72, centre[1] - radius * .72
    ax.plot([hx, hx + 3.6], [hy, hy - 3.6], color=NAVY, lw=5.5, solid_capstyle="round", zorder=12)
    ax.text(97, 90.3, "the section in the lens is upside down", fontsize=6.9, color=RED, ha="right", va="center", zorder=13)

    # ---- band 2: three checks
    band(ax, 49.5, 70.5, 2, "AlignQC asks three questions, using expression only")
    cols = [18.0, 51.0, 84.0]
    for x, text in zip(cols, ["Better than chance?", "Is there a better pose?", "Enough evidence to act?"]):
        head(x, 63.4, text)
    for x, text in zip(cols, ["expression here vs at random positions", "turn · shift · mirror, score every candidate", "act only beyond a fixed margin"]):
        note(x, 51.6, text)
    i, j = SECTIONS[focus - 1], SECTIONS[focus]
    plate(ax, brain, brain.xy["before"][i], brain.colour[i], (11.0, 57.6), .80, s=.26, flat=True, z=3)
    plate(ax, brain, brain.xy["before"][j], brain.colour[j], (11.0, 57.6), .80, s=.26, flat=True, alpha=.55, z=3.2)
    rng = np.random.default_rng(3)
    counts, edges = np.histogram(rng.normal(.5, .1, 700), bins=13, range=(.15, .95))
    bx, bw, bh, by = 19.0, 9.0, 6.0, 54.7
    for c, e in zip(counts, edges[:-1]):
        ax.add_patch(plt.Rectangle((bx + (e - .15) / .8 * bw, by), bw / 13 * .84, c / counts.max() * bh, fc=GREY, ec="none", zorder=3))
    xo = bx + (.24 - .15) / .8 * bw
    ax.plot([xo, xo], [by, by + bh * .92], color=RED, lw=2.0, solid_capstyle="round", zorder=4)
    ax.scatter([xo], [by + bh * .92], s=16, color=RED, zorder=5)
    ax.text(bx + bw * .56, by - 1.0, "random", fontsize=5.4, color=SOFT, ha="center", va="center")
    ax.text(xo, by + bh + 1.0, "here", fontsize=5.4, color=RED, ha="center", va="center")
    base = brain.xy["ref"][j]
    poses = [(180, False, .30, GREY, "as placed"), (90, False, .22, GREY, ""), (0, True, .48, GREY, ""), (0, False, .95, TEAL, "best")]
    for k, (deg, mirror, score, colour, label) in enumerate(poses):
        x = 39.0 + k * 8.0
        plate(ax, brain, rotate(base, deg, mirror), brain.colour[j], (x, 58.2), .58, s=.14, flat=True, z=3)
        ax.add_patch(FancyBboxPatch((x - 2.4, 54.0), 4.8, 1.2, boxstyle="round,pad=0,rounding_size=.55", fc="#E3E8EE", ec="none", zorder=3))
        ax.add_patch(FancyBboxPatch((x - 2.4, 54.0), 4.8 * score, 1.2, boxstyle="round,pad=0,rounding_size=.55", fc=colour, ec="none", zorder=4))
        if label:
            ax.text(x, 61.6, label, fontsize=5.4, color=TEAL if label == "best" else RED, ha="center", va="center",
                    weight="bold" if label == "best" else "normal")
    gx, gw, gy = 73.0, 22.0, 57.6                                   # gauge: score gain against the fixed margin
    ax.add_patch(FancyBboxPatch((gx, gy - 1.1), gw, 2.2, boxstyle="round,pad=0,rounding_size=1.0", fc="#E3E8EE", ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((gx, gy - 1.1), gw * .78, 2.2, boxstyle="round,pad=0,rounding_size=1.0", fc=TEAL, ec="none", zorder=4))
    ax.plot([gx + gw * .5] * 2, [gy - 2.3, gy + 2.3], color=INK, lw=1.2, ls=(0, (2, 1.5)), zorder=5)
    ax.text(gx + gw * .5, gy + 3.3, "margin", fontsize=5.4, color=INK, ha="center", va="center")
    ax.text(gx + gw * .25, gy - 2.9, "leave it", fontsize=5.4, color=SOFT, ha="center", va="center")
    ax.text(gx + gw * .78, gy - 2.9, "correct", fontsize=5.4, color=TEAL, ha="center", va="center", weight="bold")

    # ---- band 3: what is new
    band(ax, 27.0, 48.0, 3, "Decision design: pose search and automatic adoption are separate")
    for x, text in zip(cols, ["Observed development outcomes", "Reports unresolved alternatives", "Most placements stay put"]):
        head(x, 40.9, text)
    for row, (label, good, bad, colour) in enumerate([("Any gain in\nsimilarity", 264, 283, GREY), ("AlignQC", 99, 4, TEAL)]):
        y, left, width = 36.6 - row * 3.9, 13.6, 16.0
        ax.text(left - .9, y, label, fontsize=5.9, color=INK, ha="right", va="center", linespacing=1.05,
                weight="bold" if label == "AlignQC" else "normal")
        w = width * good / (good + bad)
        ax.add_patch(plt.Rectangle((left, y - 1.2), w, 2.4, fc=colour, ec="none", zorder=3))
        ax.add_patch(plt.Rectangle((left + w, y - 1.2), width - w, 2.4, fc=RED, ec="none", zorder=3))
        ax.text(left + .7, y, f"{good} better", fontsize=5.6, color="white" if label == "AlignQC" else INK, va="center", zorder=4, weight="bold")
        ax.text(left + width + .7, y, f"{bad} worse", fontsize=5.6, color=RED, va="center", zorder=4, weight="bold")
    note(18.0, 29.2, "same 1,317 outputs; different numbers of moves")
    twin = brain.xy["ref"][26]
    plate(ax, brain, twin, brain.colour[26], (44.6, 35.0), .62, s=.16, flat=True, z=3)
    plate(ax, brain, rotate(twin, 0, True), brain.colour[26], (57.4, 35.0), .62, s=.16, flat=True, z=3)
    ax.text(51.0, 35.0, "or", fontsize=8, color=INK, ha="center", va="center", style="italic")
    ax.text(57.4, 38.6, "mirrored", fontsize=5.4, color=SOFT, ha="center", va="center")
    note(51.0, 29.6, "a near-symmetric brain looks the same flipped:\nhandedness left open in 514 of 1,317")
    for k, (label, colour, ink) in enumerate([("keep", BLUE, "white"), ("suggest", GOLD, INK), ("correct", TEAL, "white"), ("abstain", GREY, INK)]):
        x = 72.3 + k * 5.95
        ax.add_patch(FancyBboxPatch((x, 35.6), 5.6, 2.5, boxstyle="round,pad=0,rounding_size=1.1", fc=colour, ec="none", zorder=3))
        ax.text(x + 2.8, 36.8, label, fontsize=5.6, weight="bold", color=ink, ha="center", va="center", zorder=4)
    left, width = 72.3, 23.45
    for n, colour in [(931, BLUE), (272, GOLD), (108, TEAL), (6, GREY)]:   # v0.6 expression-only decisions
        w = width * n / 1317
        ax.add_patch(plt.Rectangle((left, 32.2), w, 1.9, fc=colour, ec="white", lw=.5, zorder=4))
        if n > 50:
            ax.text(left + w / 2, 30.9, f"{n:,}", fontsize=5.6, color=SOFT, ha="center", va="center", zorder=5)
        left += w
    note(84.0, 28.9, "only 108 of 1,317 moved automatically")

    # ---- band 4: outcome
    band(ax, 3.4, 25.5, 4, "Result: improved reference agreement in the evaluated specimens")
    deck(ax, brain, "after", SECTIONS, (6.6, 12.9), 4.3, 1.08, s=.42)
    note(21.6, 5.4, "the same eight sections, corrected")
    arrow(ax, (39.6, 12.9), (42.6, 12.9), lw=2.0, scale=14)
    deck(ax, brain, "after", list(range(brain.n)), (47.0, 12.9), .36, 1.08, s=.42)
    note(55.8, 5.4, "all 50 sections, reassembled")
    stats = [("4,714", "174 µm", "error at expert landmarks"), ("49%", "75%", "atlas agreement, matched graphs"),
             ("6", "10 of 10", "reference markers, chain to corrected graph"), ("", "1/156; 1/18", "CRC worsening: all outputs; accepted moves")]
    for k, (before, after, label) in enumerate(stats):
        y = 20.6 - k * 4.35
        if before:
            ax.text(80.2, y, before, fontsize=9.2, color=SOFT, ha="right", va="center", weight="bold")
            arrow(ax, (81.0, y), (83.6, y), colour=TEAL, lw=1.6, scale=10)
        ax.text(84.4 if before else 82.3, y, after, fontsize=10.2, color=TEAL, ha="left" if before else "center", va="center", weight="bold")
        ax.text(82.3, y - 1.95, label, fontsize=5.6, color=SOFT, ha="center", va="center")
    for y in (70.9, 48.4, 25.9):
        arrow(ax, (50, y + .9), (50, y - .1), lw=2.2, scale=13)
    ax.text(50, 1.6, "Colours show brain regions for display only. Unresolved symmetry and limited biological sampling restrict automatic use.",
            fontsize=5.6, color=SOFT, ha="center", va="center")
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Graphical_abstract.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build()
