"""Plot the complete v0.6 rerun of the development comparison (step 47) and graph ablations (step 26)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_figures import ROOT, BLUE, GREEN, RED, GOLD, GRAY, save, title

DEV = ROOT / "results/47_v06_development_comparison"
BRANCHES = [("expression", "Expression only", 108), ("mounting_prior", "With mounting assumption", 207)]
DATASETS = ["DLPFC", "Allen pairs", "AllenMERFISH", "Zhuang-ABCA-1", "Zhuang-ABCA-3"]
DATASET_LABELS = ["DLPFC", "Allen pairs", "Allen graph", "ABCA-1", "ABCA-3"]
ALIGNERS = [("paste_1.4.0", "PASTE 1.4.0"), ("fgw_correct", "FGW"), ("paste2", "PASTE2")]
POLICIES = [("chain_raw", "Raw chain", GRAY), ("expression_uniform", "Expression moves, uniform graph", GOLD),
            ("mounting_uniform", "Assumption moves, uniform graph", GREEN),
            ("combined_uniform", "Both, uniform graph", BLUE), ("combined_weighted", "Both, weighted graph", RED)]


def policy_row(table, name):
    return table[table.policy.eq(name)].iloc[0]


def build():
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 9.2))
    fig.suptitle("Complete v0.6 rerun of the development comparison and graph ablations", fontsize=10, y=.99)
    fig.subplots_adjust(left=.11, right=.97, top=.92, bottom=.07, wspace=.42, hspace=.75)
    a, b, c, d, e, f = axes.ravel()
    tables = {k: pd.read_csv(DEV / k / "policies.csv") for k, _, _ in BRANCHES}
    frames = {k: pd.read_csv(DEV / k / "frame.csv", low_memory=False) for k, _, _ in BRANCHES}
    intervals = {k: pd.read_csv(DEV / k / "intervals.csv") for k, _, _ in BRANCHES}

    # a: improvements and worsenings at matched counts
    rows = []
    for key, label, n in BRANCHES:
        t = tables[key]
        qc = t[t.policy.str.startswith("AlignQC v0.6") & t.moved.eq(n)].iloc[0]
        cs = policy_row(t, f"Cosine top {n}")
        assert qc.moved == cs.moved == n
        rows += [(f"PoiseST\n{n} moves", qc), (f"Cosine\n{n} moves", cs)]
    x = np.arange(len(rows))
    a.bar(x - .2, [r.improved for _, r in rows], .4, color=BLUE, label="Improved")
    a.bar(x + .2, [r.worsened for _, r in rows], .4, color=RED, label="Worsened")
    for i, (_, r) in enumerate(rows):
        a.text(i - .2, r.improved + 3, int(r.improved), ha="center", fontsize=7)
        a.text(i + .2, r.worsened + 3, int(r.worsened), ha="center", fontsize=7)
    a.axvline(1.5, color="#c9c9c9", lw=.6, ls=":")
    a.set(xticks=x, xticklabels=[n for n, _ in rows], ylabel="Outputs", ylim=(0, 245))
    a.text(.5, 232, "Expression only", ha="center", fontsize=7)
    a.text(2.5, 232, "With mounting assumption", ha="center", fontsize=7)
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .9))
    title(a, "a", "Outcomes at matched intervention counts")

    # b: failures remaining
    before = int(tables["expression"].failures_before.iloc[0])
    vals = [("Submitted", before, GRAY)]
    for key, label, n in BRANCHES:
        t = tables[key]
        qc = t[t.policy.str.startswith("AlignQC v0.6") & t.moved.eq(n)].iloc[0]
        vals += [(f"PoiseST\n{n}", int(qc.failures_after), BLUE), (f"Cosine\n{n}", int(policy_row(t, f"Cosine top {n}").failures_after), GOLD)]
    b.bar(range(len(vals)), [v for _, v, _ in vals], .6, color=[c_ for _, _, c_ in vals])
    for i, (_, v, _) in enumerate(vals):
        b.text(i, v + 5, v, ha="center", fontsize=7)
    b.set(xticks=range(len(vals)), xticklabels=[n for n, _, _ in vals], ylabel="Failures among 1,317 outputs", ylim=(0, 340))
    title(b, "b", "Failures remaining under the common endpoint")

    # c: source of automatic moves by dataset
    w = .38
    for j, (key, label, n) in enumerate(BRANCHES):
        fr = frames[key]
        expr = [int((fr.dataset.eq(s) & fr.correction_source.eq("expression")).sum()) for s in DATASETS]
        prior = [int((fr.dataset.eq(s) & fr.correction_source.eq("mounting_prior")).sum()) for s in DATASETS]
        assert sum(expr) + sum(prior) == n
        pos = np.arange(len(DATASETS)) + (j - .5) * w
        c.bar(pos, expr, w * .92, color=BLUE, alpha=.55 if j == 0 else 1, label=f"{label}: expression-triggered")
        if sum(prior):
            c.bar(pos, prior, w * .92, bottom=expr, color=GREEN, label=f"{label}: assumption-triggered")
        for p_, e_, r_ in zip(pos, expr, prior):
            c.text(p_, e_ + r_ + 2, e_ + r_, ha="center", fontsize=6.5)
    c.set(xticks=range(len(DATASETS)), xticklabels=DATASET_LABELS, ylabel="Automatic moves", ylim=(0, 270))
    c.tick_params(axis="x", labelsize=6.5)
    c.legend(frameon=False, fontsize=6, loc="upper left")
    title(c, "c", "Automatic moves by collection and trigger")

    # d: cluster-bootstrap contrasts at matched counts, positive values favour AlignQC
    metrics = [("net_benefit_gain_per_output", "Net-benefit gain"), ("harm_reduction_per_output", "Harm reduction")]
    y, ticks, labels = 0, [], []
    for key, label, n in BRANCHES:
        for metric, mlabel in metrics:
            for scheme, color, marker in (("full_connected_blocks", BLUE, "o"), ("within_subject_clusters", GREEN, "s")):
                r = intervals[key][intervals[key].scheme.eq(scheme) & intervals[key].metric.eq(metric)].iloc[0]
                d.plot([100 * r.lower, 100 * r.upper], [y, y], color=color, lw=1.5)
                d.scatter(100 * r.estimate, y, color=color, marker=marker, s=24, zorder=3,
                          label={"o": "4 connected blocks", "s": "6 within-subject clusters"}[marker] if y < 2 else None)
                y += 1
            ticks.append(y - 1.5); labels.append(f"{mlabel}\n{label.lower()}")
            y += .6
    d.axvline(0, color="#555555", lw=.6, ls="--")
    d.set(yticks=ticks, yticklabels=labels, ylim=(y - .2, -.8), xlabel="Difference favouring PoiseST (percentage points)")
    d.tick_params(axis="y", labelsize=6.5)
    d.legend(frameon=False, loc="lower right", fontsize=6.5)
    title(d, "d", "Subject-level bootstrap intervals include zero")

    # e: Allen graph ablation
    allen = pd.read_csv(ROOT / "results/26_ablation_AllenMERFISH_v0.6/summary.csv")
    w = .16
    for j, (policy, label, color) in enumerate(POLICIES):
        v = [int(allen[allen.aligner.eq(k) & allen.policy.eq(policy)].sections_gt500um.iloc[0]) for k, _ in ALIGNERS]
        pos = np.arange(3) + (j - 2) * w
        e.bar(pos, v, w * .92, color=color, label=label)
        for p_, v_ in zip(pos, v):
            e.text(p_, v_ + .6, v_, ha="center", fontsize=6)
    e.set(xticks=range(3), xticklabels=[n for _, n in ALIGNERS], ylabel="Sections above 500 µm (of 50)", ylim=(0, 66))
    e.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.2, borderaxespad=0)
    title(e, "e", "Allen series: matched v0.6 graph policies")

    # f: ABCA-1 and ABCA-3
    series = [("Zhuang-ABCA-1", "ABCA-1", 66), ("Zhuang-ABCA-3", "ABCA-3", 21)]
    pols = [("chain_raw", "Raw chain", GRAY), ("combined_uniform", "Both, uniform graph", BLUE),
            ("combined_weighted", "Both, weighted graph", RED), ("combined_weighted_alternatives", "Weighted with alternatives", GOLD)]
    groups = [(s, lab, n, k, kn) for s, lab, n in series for k, kn in ALIGNERS]
    w = .2
    for j, (policy, label, color) in enumerate(pols):
        v = []
        for s, lab, n, k, kn in groups:
            t = pd.read_csv(ROOT / f"results/26_ablation_{s}_v0.6/summary.csv")
            row = t[t.aligner.eq(k) & t.policy.eq(policy)].iloc[0]
            assert row.n_sections == n
            v.append(100 * row.sections_gt500um / n)
        f.bar(np.arange(len(groups)) + (j - 1.5) * w, v, w * .92, color=color, label=label)
    f.axvline(2.5, color="#c9c9c9", lw=.6, ls=":")
    f.set(xticks=range(len(groups)), xticklabels=[f"{kn}\n{lab}" for _, lab, _, _, kn in groups],
          ylabel="Sections above 500 µm (%)", ylim=(0, 135))
    f.tick_params(axis="x", labelsize=5.8)
    f.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.2, borderaxespad=0)
    title(f, "f", "ABCA-1 and ABCA-3: little change under any policy")
    save(fig, "Figure_S41_v06_development_rerun")


if __name__ == "__main__":
    build()
