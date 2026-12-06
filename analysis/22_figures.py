"""Step 22: publication figures (main text, Figs 3-8) from the result tables.

    python scripts/22_figures.py [ROOT]

Reads only files under ROOT/results (and the Xenium placements). Writes ROOT/results/22_figures/fig<N>.{pdf,png}.
Style: 180 mm wide, 7 pt sans, thin marks, one hue per role (validated categorical order), legends always
present for >= 2 series.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "22_figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GOOD, CRIT, NEUTRAL = "#0ca30c", "#d03b3b", "#c3c2b7"
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
    "axes.titleweight": "normal", "axes.titlelocation": "left"})
ALIGNERS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]
ALABEL = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE (correct solver)", "paste2": "PASTE2",
          "moscot": "moscot", "stalign": "STalign", "slat": "SLAT",
          "PASTE 1.4.0": "PASTE 1.4.0", "PASTE objective (correct solver)": "PASTE (correct solver)",
          "PASTE2": "PASTE2", "STalign": "STalign", "SLAT": "SLAT"}
MARK = dict(zip(["PASTE 1.4.0", "PASTE (correct solver)", "PASTE2", "moscot", "STalign", "SLAT"],
                ["o", "s", "^", "D", "v", "P"]))
METH = {"chain_raw": ("Chained (standard)", C[1]), "chain_qc": ("Chained + AlignQC", C[2]),
        "graph_robust": ("Robust graph, no AlignQC", C[3]), "graph_qc": ("AlignQC-graph", C[0])}


def panel(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


# ================================================================ Fig 3 planted errors
def fig3():
    s = pd.read_csv(RES / "03_benchmark_v0.2" / "02b_fgw" / "spot_auroc.csv")
    s = s[s.label == "geometric"].dropna(subset=["auroc_combined"])
    order = ["rot180", "rot90", "rot45", "rot15", "rot5", "mirror", "tear0", "tear1", "tear2"]
    names = {"rot180": "Rotation 180°", "rot90": "Rotation 90°", "rot45": "Rotation 45°", "rot15": "Rotation 15°",
             "rot5": "Rotation 5°", "mirror": "Mirror", "tear0": "Local tear 1", "tear1": "Local tear 2",
             "tear2": "Local tear 3"}
    types = [("adjacent_10um", "Adjacent (10 µm)", C[0]), ("distant_300um", "300 µm apart", C[1]),
             ("cross_donor", "Different donor", C[2])]
    p = pd.read_csv(RES / "03_benchmark_v0.2" / "02b_fgw" / "pair_scores.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(180 * MM, 62 * MM), gridspec_kw={"width_ratios": [1.35, 1]})
    for k, cond in enumerate(order):
        for t, (ty, lab, col) in enumerate(types):
            v = s[(s.condition == cond) & (s.type == ty)].auroc_combined
            yy = k + (t - 1) * 0.22
            a.scatter(v, np.full(len(v), yy), s=9, color=col, alpha=0.75, lw=0, label=lab if k == 0 else None)
            if len(v):
                a.plot([v.median()] * 2, [yy - 0.09, yy + 0.09], color=INK, lw=1.0)
    a.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    a.text(0.495, -0.75, "chance", color=MUTED, fontsize=6, ha="right")
    a.set_yticks(range(len(order)), [names[o] for o in order])
    a.invert_yaxis()
    a.set_xlim(0.3, 1.0)
    a.set_xlabel("Spot-level AUROC for misplaced spots")
    grid(a, "x")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.0)
    panel(a, "a", x=-0.27)
    ang = {"reference": 0, "rot5": 5, "rot15": 15, "rot45": 45, "rot90": 90, "rot180": 180}
    q = p[p.condition.isin(ang)].copy()
    q["deg"] = q.condition.map(ang)
    for t, (ty, lab, col) in enumerate(types):
        for (A, B), g in q[q.type == ty].groupby(["A", "B"]):
            g = g.sort_values("deg")
            b.plot(g.deg, g.mean_conf, color=col, lw=0.6, alpha=0.5)
        m = q[q.type == ty].groupby("deg").mean_conf.median()
        b.plot(m.index, m.values, color=col, lw=2.0, label=lab, marker="o", ms=3)
    b.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    b.set_xticks([0, 5, 15, 45, 90, 180])
    b.set_xscale("symlog", linthresh=5)
    b.set_xticks([0, 5, 15, 45, 90, 180], ["0", "5", "15", "45", "90", "180"])
    b.set_xlabel("Planted rotation (degrees)")
    b.set_ylabel("Mean spot confidence")
    b.set_ylim(0.25, 1.0)
    b.set_title("Pair-level confidence, 12 DLPFC pairs")
    grid(b)
    b.legend(loc="lower left")
    panel(b, "b")
    fig.tight_layout()
    save(fig, "fig3_planted_errors")


# ================================================================ Fig 4 six aligners
def fig4():
    d = pd.read_csv(RES / "13_eval_v0.4" / "dlpfc.csv")
    al = pd.read_csv(RES / "13_eval_v0.4" / "allen.csv")
    for t in (d, al):
        t["lab"] = t.aligner.map(ALABEL)
    fig = plt.figure(figsize=(180 * MM, 125 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.75, wspace=0.42, top=0.94, bottom=0.08, left=0.08, right=0.98)
    a, b, c = (fig.add_subplot(gs[0, k]) for k in range(3))
    axes = (a, b, c)
    for lab, mk in MARK.items():
        g = d[d.lab == lab]
        a.scatter(g.pair_score, g.rel_quality_before, marker=mk, s=14, facecolor="none", edgecolor=C[0], lw=0.8)
        g = al[al.lab == lab]
        b.scatter(g.pair_score, g.sym_error_before, marker=mk, s=14, facecolor="none", edgecolor=C[0], lw=0.8)
    a.axhline(0.7, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    a.set_xlabel("AlignQC pair score")
    a.set_ylabel("Layer agreement relative to oracle")
    a.set_title("DLPFC (Visium), 72 alignments")
    a.text(0.97, 0.05, "ρ = 0.73", transform=a.transAxes, ha="right")
    b.set_yscale("log")
    b.axhline(500, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    b.set_xlabel("AlignQC pair score")
    b.set_ylabel("Error vs CCF, symmetry-aware (µm)")
    b.set_title("Allen brain (MERFISH), 66 alignments")
    b.text(0.97, 0.92, "ρ = −0.82", transform=b.transAxes, ha="right")
    for ax in (a, b):
        grid(ax, "both")
    handles = [Line2D([], [], marker=m, ls="", mfc="none", mec=C[0], ms=4, label=l) for l, m in MARK.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, handletextpad=0.1, columnspacing=1.2,
               bbox_to_anchor=(0.36, 0.445))
    fail_d = (d.rel_quality_before < 0.7).astype(int)
    fail_a = (al.sym_error_before > 500).astype(int)
    for y, sc, lab, col in ((fail_d, -d.pair_score, "DLPFC", C[0]), (fail_a, -al.pair_score, "Allen brain", C[1])):
        fpr, tpr, _ = roc_curve(y, sc)
        c.plot(fpr, tpr, color=col, lw=1.6, label=f"{lab}: {roc_auc_score(y, sc):.2f} ({y.sum()} failed)")
    c.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    c.set_xlabel("False-positive rate")
    c.set_ylabel("True-positive rate")
    c.set_title("Detecting failed alignments")
    c.set_aspect("equal")
    c.legend(loc="lower right", bbox_to_anchor=(1.02, 0.12), title="AUROC", title_fontsize=6)
    grid(c, "both")
    for ax, l in zip(axes, "abc"):
        panel(ax, l)
    # d: pair scores per aligner, failures marked
    dd = fig.add_subplot(gs[1, 0:2])
    labs = list(MARK)
    for k, lab in enumerate(labs):
        for off_, (t, fail, col) in enumerate(((d, d.rel_quality_before < 0.7, C[0]), (al, al.sym_error_before > 500, C[1]))):
            g = t[t.lab == lab]
            f = fail[t.lab == lab]
            x = k + (off_ - 0.5) * 0.36 + np.random.default_rng(k * 2 + off_).uniform(-0.08, 0.08, len(g))
            dd.scatter(x[~f.values], g.pair_score[~f.values], s=12, color=col, lw=0, alpha=0.8)
            dd.scatter(x[f.values], g.pair_score[f.values], s=22, facecolor="white", edgecolor=CRIT, lw=1.0, zorder=3)
    dd.set_xticks(range(len(labs)), [l.replace(" (correct solver)", "\n(correct solver)") for l in labs])
    dd.set_ylabel("AlignQC pair score")
    dd.set_title("Failures of every aligner receive low scores", loc="left", pad=14)
    dd.legend(handles=[Line2D([], [], marker="o", ls="", color=C[0], ms=4, label="DLPFC"),
                       Line2D([], [], marker="o", ls="", color=C[1], ms=4, label="Allen brain"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=CRIT, ms=4.5, label="failed (truth)")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
    grid(dd)
    panel(dd, "d", x=-0.07)
    # e: gross corrections, truth before vs after
    e = fig.add_subplot(gs[1, 2])
    g = al[al.change == "gross"]
    for r in g.itertuples():
        e.plot([0, 1], [r.sym_error_before, r.sym_error_after], color=C[1], lw=0.7, alpha=0.8, marker="o", ms=2.5)
    e.set_yscale("log")
    e.set_xticks([0, 1], ["Aligner\noutput", "After\nAlignQC"])
    e.set_xlim(-0.3, 1.3)
    e.set_ylabel("Error vs CCF (µm)")
    e.set_title(f"Allen: {len(g)} gross corrections,\nall improved", loc="left")
    grid(e)
    panel(e, "e", x=-0.35)
    save(fig, "fig4_six_aligners")


# ================================================================ Fig 5 calibration
def fig5():
    a_ = pd.read_csv(RES / "18_calibration_v0.5" / "audits.csv")
    wrong = ((a_.chirality == "as aligned") & a_.mirrored) | ((a_.chirality == "mirrored fits better") & ~a_.mirrored)
    called = a_.chirality != "unverifiable"
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.25, 0.9], height_ratios=[1, 0.95], hspace=0.8, wspace=0.62,
                          top=0.94, bottom=0.08, left=0.08, right=0.98)
    a, b, c = (fig.add_subplot(gs[0, k]) for k in range(3))
    m0, m1, m2 = ~called, called & ~wrong, wrong
    a.scatter(a_.self_symmetry[m0], a_.chirality_gap.abs()[m0], s=5, color=NEUTRAL, lw=0, label=f"Abstained ({m0.sum()})")
    a.scatter(a_.self_symmetry[m1], a_.chirality_gap.abs()[m1], s=5, color=C[0], lw=0, alpha=0.7,
              label=f"Called, correct ({m1.sum()})")
    a.scatter(a_.self_symmetry[m2], a_.chirality_gap.abs()[m2], s=30, facecolor="none", edgecolor=CRIT, lw=1.2,
              label=f"Called, wrong ({m2.sum()})")
    a.axhline(0.1, color=INK2, lw=0.7, ls=(0, (3, 2)))
    a.text(0.99, 0.11, "margin 0.1", color=INK2, fontsize=6, ha="right", va="bottom", transform=a.get_yaxis_transform())
    a.set_xlabel("Self-symmetry of the section")
    a.set_ylabel("|Chirality gap|")
    a.set_title(f"Handedness calls ({len(a_)} alignments)")
    a.legend(loc="upper right", handletextpad=0.1, markerscale=1.5)
    grid(a, "both")
    better = np.where(a_.truth_higher_is_better, a_.truth_after > a_.truth_before + 0.02, a_.truth_after < a_.truth_before - 50)
    worse = np.where(a_.truth_higher_is_better, a_.truth_after < a_.truth_before - 0.02, a_.truth_after > a_.truth_before + 50)
    rows = [("Gross, mounting prior\n(applied)", (a_.change == "gross") & a_.mounting_prior_applied),
            ("Gross, expression\n(applied)", (a_.change == "gross") & ~a_.mounting_prior_applied),
            ("Fine\n(suggested only)", a_.change == "fine")]
    for k, (lab, sel) in enumerate(rows):
        n = sel.sum()
        nb, nw = int((sel & better).sum()), int((sel & worse).sum())
        nn = n - nb - nw
        left = 0
        for val, col, txt in ((nb, GOOD, "closer to truth"), (nn, NEUTRAL, "no clear change"), (nw, CRIT, "further")):
            b.barh(k, val / n, left=left, color=col, height=0.55, edgecolor="white", lw=1)
            if val / n > 0.06:
                b.text(left + val / n / 2, k, f"{val}", ha="center", va="center", color="white" if col != NEUTRAL else INK, fontsize=6)
            left += val / n
        b.text(1.02, k, f"n = {n}", va="center", fontsize=6, color=INK2)
    b.set_yticks(range(len(rows)), [r[0] for r in rows])
    b.invert_yaxis()
    b.set_xlim(0, 1)
    b.set_xlabel("Fraction of corrections")
    b.set_title("Outcome of pose corrections")
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GOOD, label="Closer to truth"),
                      plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, label="No clear change"),
                      plt.Rectangle((0, 0), 1, 1, color=CRIT, label="Further from truth")],
             loc="lower left", bbox_to_anchor=(0, -0.42), ncol=3, handlelength=1, columnspacing=0.8)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    rules = [("|gap|\n≥ 0.1", called), ("P <\n0.05", a_.chirality_p < 0.05), ("P <\n0.01", a_.chirality_p < 0.01),
             ("P <\n0.001", a_.chirality_p < 0.001)]
    for k, (lab, sel) in enumerate(rules):
        call = np.where(a_.chirality_gap > 0, "as aligned", "mirrored fits better")
        w = sel & (((call == "as aligned") & a_.mirrored) | ((call == "mirrored fits better") & ~a_.mirrored))
        rate = w.sum() / sel.sum() * 100
        c.bar(k, rate, color=C[0] if k == 0 else NEUTRAL, width=0.6)
        c.text(k, rate + 0.06, f"{int(w.sum())}/{int(sel.sum())}", ha="center", va="bottom", fontsize=6)
    c.set_xticks(range(len(rules)), [r[0] for r in rules], rotation=0)
    c.set_ylabel("Wrong handedness calls (%)")
    c.set_title("Effect size vs P value rule")
    c.set_ylim(0, 2.6)
    grid(c)
    for ax, l in zip((a, b, c), "abc"):
        panel(ax, l, x=-0.2 if l != "b" else -0.42)
    # d: reliability of a proposed pose change as a function of the score improvement
    dd = fig.add_subplot(gs[1, 0:2])
    sel_ = (a_.change != "none") & ~a_.mounting_prior_applied
    ch = a_[sel_].copy()
    ch["better"] = better[sel_]
    ch["worse"] = worse[sel_]
    edges = [0.02, 0.05, 0.1, 0.2, 0.4, 1.0]
    ch["bin"] = pd.cut(ch.improvement, edges, include_lowest=True)
    gg = ch.groupby("bin", observed=False)
    fb = gg.better.mean().values
    fw = gg.worse.mean().values
    nn = gg.size().values
    x = np.arange(len(nn))
    dd.bar(x - 0.18, fb, width=0.34, color=GOOD, label="moved closer to truth")
    dd.bar(x + 0.18, fw, width=0.34, color=CRIT, label="moved further")
    for k in range(len(nn)):
        dd.text(k, max(fb[k], fw[k]) + 0.03, f"n={nn[k]}", ha="center", fontsize=5.5, color=INK2)
    dd.axvline(1.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
    dd.text(1.47, 0.97, "suggested only ←", fontsize=5.5, color=INK2, va="top", ha="right")
    dd.text(1.53, 0.97, "→ applied (if gross)", fontsize=5.5, color=INK2, va="top", ha="left")
    dd.set_xticks(x, [f"{edges[k]}–{edges[k + 1]}" for k in range(len(nn))], fontsize=5.5)
    dd.set_xlabel("Score gain of the best alternative pose (label-free)")
    dd.set_ylabel("Fraction of proposed changes")
    dd.set_ylim(0, 1.08)
    dd.set_title("Reliability of a proposed change rises with its score gain (mounting-prior cases excluded)", loc="left", pad=14)
    dd.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=2, fontsize=5.5)
    grid(dd)
    panel(dd, "d", x=-0.1)
    # e: by dataset
    e = fig.add_subplot(gs[1, 2])
    names = {"DLPFC": "DLPFC", "Allen pairs": "Allen pairs", "AllenMERFISH": "Allen graph", "Zhuang-ABCA-3": "Zhuang sag.",
             "Zhuang-ABCA-1": "Zhuang cor.", "mHypothalamus": "Hypothal."}
    rows_ = []
    for ds, nm in names.items():
        m = a_.dataset == ds
        cal = m & called
        gr = m & (a_.change == "gross")
        rows_.append([cal.sum() / m.sum(), 1 - (wrong & m).sum() / max(cal.sum(), 1),
                      (gr & better).sum() / max(gr.sum(), 1) if gr.sum() else np.nan, m.sum(), gr.sum()])
    M = np.array(rows_)
    show = M[:, :3]
    e.imshow(show, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("q", ["#f3b3a6", "#f0efec", "#9ec5f4", "#184f95"]),
             vmin=0, vmax=1, aspect="auto")
    for i in range(show.shape[0]):
        for j in range(3):
            v = show[i, j]
            txt = "–" if np.isnan(v) else f"{v:.2f}"
            e.text(j, i, txt, ha="center", va="center", fontsize=5.5, color="white" if (not np.isnan(v) and v > 0.8) else INK)
    e.set_yticks(range(len(names)), [f"{n} ({int(M[i, 3])})" for i, n in enumerate(names.values())], fontsize=5.5)
    e.set_xticks(range(3), ["called", "calls\ncorrect", "gross\nimproved"], fontsize=5.5)
    e.tick_params(length=0)
    for sp in e.spines.values():
        sp.set_visible(False)
    e.set_title("By dataset (n alignments)", loc="left")
    panel(e, "e", x=-0.9)
    save(fig, "fig5_calibration")


# ================================================================ Fig 6 3D reconstruction + biology
def fig6():
    fig = plt.figure(figsize=(180 * MM, 130 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1.15], hspace=0.55, wspace=0.75)
    a = fig.add_subplot(gs[0, 0:2])
    b = fig.add_subplot(gs[0, 2])
    c1 = fig.add_subplot(gs[1, 0])
    c2 = fig.add_subplot(gs[1, 1], sharey=c1)
    d = fig.add_subplot(gs[1, 2])
    al = pd.read_csv(RES / "16_graph_AllenMERFISH_v0.4b" / "sections.csv")
    for m, (lab, col) in METH.items():
        a.plot(al.z_um / 1000, al[f"paste_1.4.0|{m}"], color=col, lw=1.4 if m == "graph_qc" else 0.9,
               marker="o", ms=2.2, label=lab, zorder=3 if m == "graph_qc" else 2)
    a.plot(al.z_um / 1000, al.floor_um, color=INK2, lw=0.8, ls=(0, (2, 2)), label="Best rigid fit (floor)")
    a.set_yscale("log")
    a.set_ylim(15, 1e5)
    a.set_xlabel("Section position along the anterior–posterior axis (mm)")
    a.set_ylabel("Median error of section (µm)")
    a.set_title("Allen brain, 50 sections, PASTE 1.4.0 alignments as edges")
    a.legend(loc="upper left", ncol=3, columnspacing=1.0)
    grid(a)
    sets = [("Allen", "16_graph_AllenMERFISH_v0.4b", 1.0), ("Zhuang sag.", "16_graph_Zhuang-ABCA-3_v0.4b", 1.0),
            ("Zhuang cor.", "16_graph_Zhuang-ABCA-1_v0.4b", 1.0), ("Hypothal.", "16_graph_mHypothalamus_v0.4b", 7.954)]
    rows = []
    for ds, f, u in sets:
        t = pd.read_csv(RES / f / "sections.csv")
        for alg in ["paste_1.4.0", "fgw_correct", "paste2"]:
            rows.append((f"{ds} · {ALABEL[alg].replace(' (correct solver)', '*')}",
                         {m: t[f"{alg}|{m}"].median() / u for m in METH}, t.floor_um.median() / u))
    for k, (lab, v, fl) in enumerate(rows):
        b.plot([min(v.values()), max(v.values())], [k, k], color=GRID, lw=1.0, zorder=1)
        for m, (ml, col) in METH.items():
            b.scatter(v[m], k, color=col, s=16 if m == "graph_qc" else 10, zorder=3 if m == "graph_qc" else 2, lw=0)
        if fl > 1:
            b.scatter(fl, k, marker="|", color=INK2, s=30, zorder=2)
    b.set_xscale("log")
    b.set_xlim(8, 3e4)
    b.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=5.5)
    b.invert_yaxis()
    b.set_xlabel("Median section error (µm)")
    b.set_title("All series (| = floor; * = correct solver)", fontsize=6.5)
    grid(b, "x")
    q = pd.read_csv(RES / "21b_regions_AllenMERFISH" / "metrics.csv").set_index("reconstruction")
    groups = ["paste_1.4.0", "fgw_correct", "paste2"]
    ms = ["chain_raw", "graph_robust", "graph_qc"]
    w = 0.26
    for ax, metric, ttl in ((c1, "division_accuracy", "Bins given the correct\nbrain division (23)"),
                            (c2, "division_marker_recall", "Top-10 region marker\ngenes recovered")):
        for k, alg in enumerate(groups):
            for j, m in enumerate(ms):
                ax.bar(k + (j - 1) * w, q.loc[f"{alg}|{m}", metric], width=w * 0.9, color=METH[m][1])
        orc = q.loc["rigid_oracle", metric]
        ax.axhline(orc, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(2.45, orc + 0.015, "best rigid", ha="right", va="bottom", fontsize=5.5, color=INK2)
        ax.set_xticks(range(3), [ALABEL[g].replace(" (correct solver)", "*") for g in groups], fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_title(ttl)
        grid(ax)
    c1.set_ylabel("Fraction")
    plt.setp(c2.get_yticklabels(), visible=False)
    c1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=METH[m][1], label=METH[m][0]) for m in ms],
              loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, handlelength=1, columnspacing=1.0)
    mk = pd.read_csv(RES / "21b_regions_AllenMERFISH" / "markers_division.csv", index_col=0)
    truth = [g.strip() for g in mk.loc["PAL", "truth"].split(",")]
    cols = [("truth", "Truth"), ("paste_1.4.0|graph_robust", "Robust\ngraph"), ("paste_1.4.0|graph_qc", "AlignQC-\ngraph")]
    d.axis("off")
    d.set_title("Pallidum: top-10 marker genes\n(PASTE 1.4.0 alignments)")
    for j, (key, lab) in enumerate(cols):
        genes = [g.strip() for g in str(mk.loc["PAL", key]).split(",")]
        x0 = 0.0 + j * 0.36
        d.text(x0, 1.0, lab, fontsize=6, fontweight="bold", va="top", transform=d.transAxes)
        for i, g in enumerate(genes[:10]):
            ok = g in truth
            d.text(x0, 0.82 - i * 0.068, g if len(g) < 11 else g[:9] + "…", fontsize=6, va="top", transform=d.transAxes,
                   color=INK if ok or j == 0 else CRIT)
    d.text(0.0, -0.04, "Red: not among the true pallidal markers;\nmost are striatal (Isl1, Bcl11b, Sp9, Penk, Drd1).",
           fontsize=5.5, color=INK2, transform=d.transAxes, va="bottom")
    for ax, l, x in ((a, "a", -0.07), (b, "b", -0.62), (c1, "c", -0.3), (d, "d", -0.08)):
        panel(ax, l, x=x)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.12)
    save(fig, "fig6_reconstruction_biology")


# ================================================================ Fig 7 Flysta3D
def fig7():
    p = pd.read_csv(RES / "17_flysta3d_v0.4" / "pairs.csv")
    ctl = pd.read_csv(RES / "17_flysta3d_v0.4" / "control.csv")
    e = pd.read_csv(RES / "21c_flysta_bio" / "embryos.csv")
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM), gridspec_kw={"width_ratios": [0.9, 1.1, 1.1]})
    a, b, c = axes
    cat = pd.Series(np.select([p.change == "gross", p.change == "gross_uncertain", p.change == "fine"],
                              ["Gross error\n(corrected)", "Uncertain", "Fine adjustment\nsuggested"], "Verified"))
    order = ["Verified", "Fine adjustment\nsuggested", "Uncertain", "Gross error\n(corrected)"]
    v = cat.value_counts().reindex(order).fillna(0)
    a.barh(range(len(v)), v.values, color=[NEUTRAL, NEUTRAL, NEUTRAL, CRIT], height=0.6)
    for k, x in enumerate(v.values):
        a.text(x + 5, k, f"{int(x)}", va="center", fontsize=6)
    a.set_yticks(range(len(v)), v.index)
    a.invert_yaxis()
    a.set_xlabel("Section pairs")
    a.set_title(f"{len(p)} published pairs, {p.embryo.nunique()} embryos")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    xs = [0, 1, 2]
    for r in ctl.itertuples():
        b.plot(xs, [r.published, r.alignqc, r.random_mean], color=C[0], lw=0.6, alpha=0.6, marker="o", ms=2)
    med = [ctl.published.median(), ctl.alignqc.median(), ctl.random_mean.median()]
    b.plot(xs, med, color=INK, lw=1.6, marker="o", ms=4)
    b.set_xticks(xs, ["Published", "AlignQC\ncorrected", "Random move\n(same size)"])
    b.set_ylabel("Tissue-label agreement\nbetween neighbouring sections")
    b.set_title(f"{len(ctl)} gross corrections (labels unseen)")
    b.text(0.5, 0.02, "12/12 improved; Wilcoxon P = 0.00024\nblack = median", transform=b.transAxes, ha="center",
           va="bottom", fontsize=5.5, color=INK2)
    b.set_xlim(-0.3, 2.3)
    b.set_ylim(0.1, 0.62)
    grid(b)
    e = e.sort_values("median_gene_r_pub")
    for k, r in enumerate(e.itertuples()):
        c.plot([r.median_gene_r_pub, r.median_gene_r_cor], [k, k], color=GRID, lw=1.5, zorder=1)
        c.scatter(r.median_gene_r_pub, k, color=NEUTRAL, s=16, zorder=2, lw=0)
        c.scatter(r.median_gene_r_cor, k, color=C[0], s=16, zorder=3, lw=0)
        c.text(1.03, k, f"{r.genes_improved}/{r.n_genes}", va="center", fontsize=5.5, color=INK2,
               transform=c.get_yaxis_transform())
    c.text(1.03, len(e) - 0.4, "genes\nimproved", fontsize=5.5, color=INK2, va="bottom", transform=c.get_yaxis_transform())
    c.set_yticks(range(len(e)), [s.split("_")[0] for s in e.embryo], fontsize=5.5)
    c.set_xlim(0, 0.08)
    c.set_xlabel("Median cross-section gene correlation")
    c.set_ylabel("Embryo (developmental time)")
    c.set_title("Gene continuity at corrected sections")
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=NEUTRAL, ms=4, label="Published"),
                      Line2D([], [], marker="o", ls="", color=C[0], ms=4, label="AlignQC corrected")],
             loc="lower right")
    grid(c, "x")
    for ax, l, x in ((a, "a", -0.45), (b, "b", -0.3), (c, "c", -0.3)):
        panel(ax, l, x=x)
    fig.tight_layout()
    fig.subplots_adjust(right=0.93)
    save(fig, "fig7_flysta3d_audit")


# ================================================================ Fig 8 Xenium
def fig8():
    X = RES / "20_xenium"
    q = pd.read_csv(X / "alignqc.csv").set_index("aligner")
    order = ["stalign", "paste2", "moscot", "slat", "fgw_correct", "paste_1.4.0"]
    fig = plt.figure(figsize=(180 * MM, 105 * MM))
    top = fig.add_gridspec(1, 6, left=0.03, right=0.99, top=0.88, bottom=0.55, wspace=0.08)
    bot = fig.add_gridspec(1, 2, left=0.16, right=0.98, top=0.42, bottom=0.1, wspace=0.55)
    for k, name in enumerate(order):
        ax = fig.add_subplot(top[0, k])
        z = np.load(X / f"{name}.npz")
        ax.scatter(z["xa"][:, 0], z["xa"][:, 1], s=0.5, color=NEUTRAL, lw=0, rasterized=True)
        ax.scatter(z["xb"][:, 0], z["xb"][:, 1], s=0.5, color=C[0] if name == "stalign" else C[1], lw=0, alpha=0.35,
                   rasterized=True)
        ax.set_xlim(-1500, 9000)
        ax.set_ylim(-1500, 9000)
        ax.set_aspect("equal")
        ax.axis("off")
        r = q.loc[name]
        verdict = "verified" if r.change == "none" else "flagged"
        nm = ALABEL[name].replace(" (correct solver)", "*")
        ax.set_title(f"{nm}\nscore {r.pair_score:.2f}, {verdict}", fontsize=6, loc="center")
        if k == 0:
            panel(ax, "a", x=-0.05, y=1.12)
            ax.plot([500, 2500], [-1200, -1200], color=INK, lw=1)
            ax.text(1500, -1000, "2 mm", ha="center", va="bottom", fontsize=5.5)
    fig.text(0.5, 0.955, "Rep2 (colour) placed on Rep1 (grey) by six aligners; * = PASTE objective, correct solver",
             ha="center", fontsize=6.5, color=INK2)
    chk = {}
    for line in (X / "check.txt").read_text().splitlines()[1:7]:
        f = line.split()
        chk[f[0]] = dict(zip(["change", "o0", "o1", "l0", "l1", "s0", "s1"], f[1:]))
    b = fig.add_subplot(bot[0, 0])
    c = fig.add_subplot(bot[0, 1])
    for k, name in enumerate(order):
        col = C[0] if name == "stalign" else C[1]
        b.barh(k, q.loc[name, "pair_score"], color=col, height=0.6)
        b.text(q.loc[name, "pair_score"] + 0.005, k, f"{q.loc[name, 'pair_score']:.2f}", va="center", fontsize=6)
        l0, l1 = float(chk[name]["l0"]), float(chk[name]["l1"])
        if abs(l1 - l0) > 0.01:
            c.annotate("", xy=(l1, k), xytext=(l0, k), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.7))
        c.scatter(l1, k, facecolor="white", edgecolor=INK, s=16, zorder=3, lw=0.8)
        c.scatter(l0, k, color=col, s=16, zorder=4, lw=0)
    for ax in (b, c):
        ax.set_yticks(range(len(order)), [ALABEL[n].replace(" (correct solver)", "*") for n in order])
        ax.invert_yaxis()
    b.set_xlim(0.4, 0.8)
    b.set_xlabel("AlignQC pair score (label-free)")
    b.set_title("AlignQC ranks the placements")
    grid(b, "x")
    c.axvline(1 / 12, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    c.text(1 / 12 + 0.004, 5.45, "chance", color=MUTED, fontsize=5.5)
    c.set_xlim(0.05, 0.42)
    c.set_xlabel("Cell-state agreement with Rep1 (not used by AlignQC)")
    c.set_title("Independent check")
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=C[1], ms=4, label="As aligned"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4, label="After AlignQC suggestion")],
             loc="lower right")
    grid(c, "x")
    panel(b, "b", x=-0.42)
    panel(c, "c", x=-0.42)
    save(fig, "fig8_xenium")


if __name__ == "__main__":
    for f in (fig3, fig4, fig5, fig6, fig7, fig8):
        f()
    print("STEP 22 DONE")
