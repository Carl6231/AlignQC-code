"""Step 34: AlignQC against simpler label-free ways of judging an alignment, head to head.

    python analysis/34_simple_baselines.py [n_workers]        compute (cached per task) + statistics
    python analysis/34_simple_baselines.py plot               figure only, from the cached tables

Every real alignment with a known truth is scored by AlignQC and by five simpler, label-free checks that a
user could compute today for any aligner (same inputs: the two sections' expression and the aligned positions):
  expr_sim     mean cosine similarity between each B spot and the A expression underneath
               (AlignQC's raw similarity without its random-placement reference)
  gene_corr    mean over genes of the Pearson correlation between B spots and the nearest A spot
               (log-normalised, smoothed 150 um; the usual "expression correlation of adjacent sections")
  overlap      fraction of B spots with A tissue within 250 um
  outline      negative symmetric median nearest-neighbour distance between the two point clouds (shape fit)
  consensus    negative median distance of B's placement to the median placement of the other aligners
               on the same pair (agreement between aligners)
  combined     logistic regression on all five, trained on the truth of the OTHER datasets
               (leave-one-dataset-out; a supervised upper bound for combining simple checks)
Alignments: DLPFC 72 and Allen 66 pairs (six aligners; step 13), and every pose-graph edge (step 16 v0.4b:
Allen 432, Zhuang sagittal 171, Zhuang coronal 576, hypothalamus 90; three aligners).
Truth: DLPFC relative quality (failure < 0.7); others median error in um (failure > 500 um, symmetry-aware
for the Allen pairs as in step 13). Metrics per dataset and pooled (one threshold for all data): Spearman
with truth, failure AUROC, detection rate at 5% false alarms; 95% bootstrap intervals (1000 resamples) and
paired bootstrap of AlignQC minus each baseline.
Outputs: results/34_baselines/{parts/, scores.csv, metrics.csv, delta.csv, summary.txt, fig10_baselines.*}
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from alignqc import shared_embedding  # noqa: E402
from alignqc.core import _profiles, _sim, _smooth, _unit  # noqa: E402

ROOT = c3.ROOT
OUT = ROOT / "results" / "34_baselines"
PARTS = OUT / "parts"
DL_SETS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
AL_SETS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]
GRAPHS = ["AllenMERFISH", "Zhuang-ABCA-3", "Zhuang-ABCA-1", "mHypothalamus"]
GV = "v0.4b"
DSNAME = {"DLPFC": "DLPFC pairs", "Allen pairs": "Allen pairs", "AllenMERFISH": "Allen 3D edges",
          "Zhuang-ABCA-3": "Zhuang sagittal edges", "Zhuang-ABCA-1": "Zhuang coronal edges",
          "mHypothalamus": "Hypothalamus edges"}
BASE = ["expr_sim", "gene_corr", "overlap", "outline", "consensus"]
METHODS = ["alignqc"] + BASE + ["combined"]


# ------------------------------------------------------------------ the simple checks
def gene_matrix(A, B, na, nb, smooth_um=150.0):
    X = ad.concat([A, B], join="inner", merge="same")
    sc.pp.normalize_total(X, target_sum=1e4)
    sc.pp.log1p(X)
    M = X.X.toarray() if sparse.issparse(X.X) else np.asarray(X.X)
    M = M[:, (M > 0).mean(0) >= 0.05].astype(np.float32)
    return _smooth(M[: A.n_obs], na, smooth_um), _smooth(M[A.n_obs:], nb, smooth_um)


def simple_scores(za, zb, ga, gb, xa, xb, radius=250.0):
    tree = cKDTree(xa)
    sim = _sim(_unit(zb), _profiles(za, tree, xb, 100.0, radius))
    d, j = tree.query(xb)
    hit = d <= radius
    if hit.sum() >= 20:
        x, y = gb[hit], ga[j[hit]]
        x, y = x - x.mean(0), y - y.mean(0)
        den = np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))
        ok = den > 1e-9
        gcorr = float(np.mean((x * y).sum(0)[ok] / den[ok]))
    else:
        gcorr = np.nan
    da = cKDTree(xb).query(xa)[0]
    return {"expr_sim": float(np.nanmean(sim)) if np.isfinite(sim).any() else np.nan, "gene_corr": gcorr,
            "overlap": float(hit.mean()), "outline": -0.5 * (np.median(d) + np.median(da))}


def consensus(xbs):
    """xbs: {aligner: B positions in a common frame} -> {aligner: -median distance to the others' median}."""
    out = {}
    for k, x in xbs.items():
        others = [v for kk, v in xbs.items() if kk != k]
        out[k] = -float(np.median(np.linalg.norm(x - np.median(np.stack(others), 0), axis=1))) if others else np.nan
    return out


def job(task):
    f = PARTS / ("__".join(str(t) for t in task) + ".csv")
    if f.exists():
        return
    rows = []
    if task[0] == "dlpfc":
        _, a_id, b_id = task
        H5 = ROOT / "data" / "DLPFC" / "h5ad"
        hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        files = {k: ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz" for k in DL_SETS}
        ds, u = "DLPFC", 1.0
    elif task[0] == "allen":
        _, a_id, b_id = task
        BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
        A, B = ad.read_h5ad(BINS / f"{a_id}.h5ad"), ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        files = {k: ROOT / "results" / "07_allen_align" / "aligned" / k / f"{a_id}__{b_id}.npz" for k in AL_SETS}
        ds, u = "Allen pairs", 1.0
    else:
        _, ds, i, j = task
        sec = c3.sections(ds)
        A, B = c3.load(ds, sec, i), c3.load(ds, sec, j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        u = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0
        a_id, b_id = i, j
        files = {k: ROOT / "results" / f"16_graph_{ds}_{GV}" / "edges" / f"{k}__{i:03d}_{j:03d}.npz" for k in c3.ALIGNERS}
    files = {k: v for k, v in files.items() if v.exists()}
    za, zb = shared_embedding(A, B, na, nb)
    ga, gb = gene_matrix(A, B, na, nb)
    common = {}
    for k, fz in files.items():
        z = np.load(fz)
        if task[0] == "edge":
            xa, xb = na, c3.apply((z["R_raw"], z["t_raw"]), nb)
            common[k] = xb
        else:
            xa, xb = z["xa"], z["xb"]
            common[k] = c3.apply(c3.fit_rigid(xa, na, allow_reflection=True), xb)  # into A's slide frame
        rows.append({"dataset": ds, "aligner": k, "A": a_id, "B": b_id, "units_per_um": u,
                     **simple_scores(za, zb, ga, gb, xa, xb)})
    cons = consensus(common)
    for r in rows:
        r["consensus"] = cons[r["aligner"]] / u
        r["outline"] /= u
    pd.DataFrame(rows).to_csv(f, index=False)
    print(task, "done", flush=True)


# ------------------------------------------------------------------ truth and AlignQC scores
def truth_table():
    t = []
    e13 = ROOT / "results" / "13_eval_v0.4"
    dl = pd.read_csv(e13 / "dlpfc.csv", dtype={"A": str, "B": str})
    t.append(pd.DataFrame({"dataset": "DLPFC", "aligner": dl.set, "A": dl.A, "B": dl.B, "alignqc": dl.pair_score,
                           "truth": dl.rel_quality_before, "failed": dl.rel_quality_before < 0.7}))
    al = pd.read_csv(e13 / "allen.csv", dtype={"A": str, "B": str})
    t.append(pd.DataFrame({"dataset": "Allen pairs", "aligner": al.set, "A": al.A, "B": al.B, "alignqc": al.pair_score,
                           "truth": -al.sym_error_before, "failed": al.sym_error_before > 500}))
    for ds in GRAPHS:
        ed = pd.read_csv(ROOT / "results" / f"16_graph_{ds}_{GV}" / "edges.csv")
        u = 7.954 if ds == "mHypothalamus" else 1.0
        sec = c3.sections(ds)
        if "units_per_um" in sec:
            u = float(sec["units_per_um"].iloc[0])
        t.append(pd.DataFrame({"dataset": ds, "aligner": ed.aligner, "A": ed.i.astype(str), "B": ed.j.astype(str),
                               "alignqc": ed.pair_score, "truth": -ed.err_raw / u, "failed": ed.err_raw / u > 500}))
    return pd.concat(t, ignore_index=True)


# ------------------------------------------------------------------ statistics
def auroc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(-np.asarray(s)).rank().to_numpy()  # low score -> failed
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tpr_at(y, s, fpr=0.05):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    thr = np.quantile(np.asarray(s)[~y], fpr)  # flag the lowest 5% of good alignments
    return float(np.mean(np.asarray(s)[y] < thr))


def spearman(s, t):
    return pd.Series(np.asarray(s)).rank().corr(pd.Series(np.asarray(t)).rank())


STATS = {"spearman": lambda d, m: spearman(d[m], d.truth), "auroc": lambda d, m: auroc(d.failed, d[m]),
         "tpr5": lambda d, m: tpr_at(d.failed, d[m])}


def worst_fill(d):
    d = d.copy()
    for m in BASE:
        d[m] = d[m].fillna(d[m].min() - 1e-6)  # no overlap = least trustworthy
    return d


def combined_lodo(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = pd.Series(np.nan, index=d.index)
    for ds in d.dataset.unique():
        tr, te = d.dataset != ds, d.dataset == ds
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(d.loc[tr, BASE], ~d.loc[tr, "failed"])
        out[te] = m.predict_proba(d.loc[te, BASE])[:, 1]
    return out


def metrics(d, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows, deltas = [], []
    groups = [(DSNAME[k], d[d.dataset == k]) for k in DSNAME] + [("All (one threshold)", d)]
    for g, s in groups:
        idx = [rng.integers(0, len(s), len(s)) for _ in range(n_boot)]
        for st, fn in STATS.items():
            boot = {m: np.array([fn(s.iloc[i], m) for i in idx]) for m in METHODS}
            for m in METHODS:
                rows.append({"group": g, "n": len(s), "failed": int(s.failed.sum()), "stat": st, "method": m,
                             "value": fn(s, m), "lo": np.nanpercentile(boot[m], 2.5), "hi": np.nanpercentile(boot[m], 97.5)})
                if m != "alignqc":
                    dd = boot["alignqc"] - boot[m]
                    deltas.append({"group": g, "stat": st, "method": m, "delta": fn(s, "alignqc") - fn(s, m),
                                   "lo": np.nanpercentile(dd, 2.5), "hi": np.nanpercentile(dd, 97.5),
                                   "p_le0": float(np.mean(dd[np.isfinite(dd)] <= 0))})
    return pd.DataFrame(rows), pd.DataFrame(deltas)


def run_stats():
    d = pd.concat([pd.read_csv(f, dtype={"A": str, "B": str}) for f in sorted(PARTS.glob("*.csv"))], ignore_index=True)
    t = truth_table()
    t["A"], t["B"] = t.A.astype(str), t.B.astype(str)
    d = t.merge(d.drop(columns="units_per_um"), on=["dataset", "aligner", "A", "B"], how="inner")
    d = worst_fill(d)
    d["combined"] = combined_lodo(d)
    d.to_csv(OUT / "scores.csv", index=False)
    M, D = metrics(d)
    M.to_csv(OUT / "metrics.csv", index=False)
    D.to_csv(OUT / "delta.csv", index=False)
    pd.set_option("display.width", 250)
    L = [f"Step 34: AlignQC vs simple checks on {len(d)} real alignments ({int(d.failed.sum())} failed)"]
    for st in STATS:
        w = M[M.stat == st].pivot(index="group", columns="method", values="value")[METHODS]
        L.append(f"\n{st}:\n" + w.round(3).to_string())
    L.append("\nAlignQC minus baseline (95% bootstrap CI), AUROC:")
    for r in D[D.stat == "auroc"].itertuples():
        L.append(f"  {r.group:24s} {r.method:10s} {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  P(<=0) {r.p_le0:.3f}")
    text = "\n".join(L)
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return d, M, D


# ------------------------------------------------------------------ figure
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    CRIT, GOOD, NEUTRAL, SURF = "#d03b3b", "#1baf7a", "#c3c2b7", "#f0efec"
    MM = 1 / 25.4
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
        "axes.titlelocation": "left", "savefig.dpi": 300})
    LAB = {"alignqc": "AlignQC", "expr_sim": "Expression similarity", "gene_corr": "Gene correlation",
           "overlap": "Tissue overlap", "outline": "Outline fit", "consensus": "Aligner consensus",
           "combined": "All five, trained on truth"}
    COL = {"alignqc": C[0], "expr_sim": C[1], "gene_corr": C[3], "overlap": C[4], "outline": C[6],
           "consensus": C[2], "combined": INK2}
    M = pd.read_csv(OUT / "metrics.csv")
    D = pd.read_csv(OUT / "delta.csv")
    d = pd.read_csv(OUT / "scores.csv")
    groups = [DSNAME[k] for k in DSNAME] + ["All (one threshold)"]
    short = {"DLPFC pairs": "DLPFC", "Allen pairs": "Allen pairs", "Allen 3D edges": "Allen 3D",
             "Zhuang sagittal edges": "Zhuang sag.", "Zhuang coronal edges": "Zhuang cor.",
             "Hypothalamus edges": "Hypothal.", "All (one threshold)": "All pooled"}
    cmap = LinearSegmentedColormap.from_list("d", ["#c0302f", "#f3b3a6", SURF, "#9ec5f4", "#184f95"])
    nv = pd.read_csv(OUT / "naive" / "naive.csv") if (OUT / "naive" / "naive.csv").exists() else None

    fig = plt.figure(figsize=(180 * MM, 165 * MM))
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 0.95], hspace=0.06)
    axa, axb, axc = top.subplots(1, 3, gridspec_kw={"width_ratios": [1.6, 0.85, 0.75], "wspace": 0.12})
    top.subplots_adjust(left=0.19, right=0.97, bottom=0.2, top=0.88)
    nM = len(METHODS)

    W = M[M.stat == "auroc"].pivot(index="method", columns="group", values="value").loc[METHODS, groups]
    axa.imshow(W.values, cmap=cmap, vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(nM):
        for j in range(len(groups)):
            v = W.values[i, j]
            axa.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                     color="white" if v > 0.93 or v < 0.38 else INK, fontweight="bold" if i == 0 else "normal")
    for j, i in enumerate(np.nanargmax(W.values, 0)):
        axa.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
    axa.axvline(len(groups) - 1.5, color="white", lw=2.5)
    axa.axhline(nM - 1.5, color="white", lw=2.5)
    axa.set_xticks(range(len(groups)), [short[g] for g in groups], fontsize=5.5, rotation=40, ha="right",
                   rotation_mode="anchor")
    axa.set_yticks(range(nM), [LAB[m] for m in METHODS], fontsize=6)
    axa.tick_params(length=0)
    for sp in axa.spines.values():
        sp.set_visible(False)
    axa.set_title(f"a  Failure detection, AUROC ({len(d)} alignments, {int(d.failed.sum())} failed)", fontsize=7)

    P = M[(M.group == "All (one threshold)") & (M.stat == "auroc")].set_index("method").loc[METHODS]
    y = np.arange(nM)
    for k, m in enumerate(METHODS):
        axb.plot([P.lo[m], P.hi[m]], [k, k], color=COL[m], lw=1.6, solid_capstyle="round")
        axb.scatter(P.value[m], k, s=26 if m == "alignqc" else 16, color=COL[m], zorder=3, edgecolor="white", lw=0.5)
        if m != "alignqc":
            r = D[(D.group == "All (one threshold)") & (D.stat == "auroc") & (D.method == m)].iloc[0]
            sig = r.lo > 0 or r.hi < 0
            axb.text(0.36, k, f"{-r.delta:+.2f}{'*' if sig else ''}", va="center", fontsize=5.5,
                     color=INK if sig else MUTED)
    axb.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    axb.set_ylim(nM - 0.5, -0.5)
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    axb.set_xlim(0.35, 1.0)
    axb.set_xlabel("AUROC, all data pooled\n(left: baseline − AlignQC; * CI excludes 0)", fontsize=6)
    axb.grid(axis="x", color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.set_title("b  One threshold, all data", fontsize=7)

    T = M[(M.group == "All (one threshold)") & (M.stat == "tpr5")].set_index("method").loc[METHODS]
    axc.barh(y, T.value, color=[COL[m] for m in METHODS], height=0.6)
    axc.errorbar(T.value, y, xerr=[T.value - T.lo, T.hi - T.value], fmt="none", ecolor=INK, lw=0.6, capsize=1.5)
    for k, m in enumerate(METHODS):
        axc.text(T.hi[m] + 0.03, k, f"{100 * T.value[m]:.0f}%", va="center", fontsize=5.5)
    axc.set_ylim(nM - 0.5, -0.5)
    axc.set_yticks([])
    axc.spines["left"].set_visible(False)
    axc.set_xlim(0, 0.75)
    axc.set_xlabel("Failures caught at\n5% false alarms")
    axc.grid(axis="x", color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    axc.set_title("c  Sensitivity", fontsize=7)

    axd, axe, axf = bot.subplots(1, 3, gridspec_kw={"width_ratios": [1.05, 1.2, 0.95], "wspace": 0.55})
    bot.subplots_adjust(left=0.19, right=0.86, bottom=0.3, top=0.9)
    if nv is not None:
        hi = nv.truth_higher_is_better.astype(bool)

        def res(after, moved):
            b = np.where(hi, after > nv.truth_before + 0.02, after < nv.truth_before - 50) & moved
            w = np.where(hi, after < nv.truth_before - 0.02, after > nv.truth_before + 50) & moved
            fa = np.where(hi, after < nv.fail_thr, after > nv.fail_thr)
            return b, w, fa
        mv_any = nv.gain > 1e-9
        pol = [("AlignQC", nv.qc_after, nv.change == "gross", C[0]),
               ("Raw similarity +\nsame search", np.where(mv_any, nv.naive_truth, nv.truth_before), mv_any, C[1]),
               ("…threshold tuned\non the truth", np.where(nv.naive_tuned_move, nv.naive_truth, nv.truth_before),
                nv.naive_tuned_move.astype(bool), MUTED)]
        out = [res(a_, m_) for _, a_, m_, _ in pol]
        yy = np.arange(len(pol))
        for k, ((nm, _, mv, col), (b, w, fa)) in enumerate(zip(pol, out)):
            axd.barh(k, b.sum(), color=GOOD, height=0.55)
            axd.barh(k, -w.sum(), color=CRIT, height=0.55)
            axd.text(b.sum() + 8, k, f"{int(b.sum())}", va="center", fontsize=5.5, color=INK)
            axd.text(-w.sum() - 8, k, f"{int(w.sum())}", va="center", ha="right", fontsize=5.5, color=INK)
        axd.axvline(0, color=INK2, lw=0.6)
        axd.set_yticks(yy, [p[0] for p in pol], fontsize=6)
        axd.set_ylim(len(pol) - 0.5, -0.6)
        lim = max(max(o[0].sum(), o[1].sum()) for o in out) * 1.35
        axd.set_xlim(-lim, lim)
        axd.set_xticks([-300, -150, 0, 150, 300])
        axd.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(int(v))}"))
        axd.set_xlabel("Alignments made worse | better")
        axd.set_title("d  Fixing: same search, two scorers", fontsize=7)
        axd.grid(axis="x", color=GRID, lw=0.5)
        axd.set_axisbelow(True)

        dsn = {"DLPFC": "DLPFC", "Allen pairs": "Allen pairs", "AllenMERFISH": "Allen 3D", "Zhuang-ABCA-3": "Zhuang sag.",
               "Zhuang-ABCA-1": "Zhuang cor.", "mHypothalamus": "Hypothal."}
        f0 = nv.failed_before.astype(bool)
        x = np.arange(len(dsn))
        wbar = 0.2
        axe.bar(x - 1.5 * wbar, [f0[nv.dataset == k].sum() for k in dsn], wbar, color=NEUTRAL,
                label=f"before ({int(f0.sum())})")
        for k, ((nm, _, _, col), (_, _, fa)) in enumerate(zip(pol, out)):
            axe.bar(x + (k - 0.5) * wbar, [fa[nv.dataset == q].sum() for q in dsn], wbar, color=col,
                    label=f"{nm.replace(chr(10), ' ')} ({int(fa.sum())})")
        axe.set_xticks(x, list(dsn.values()), fontsize=5.5, rotation=40, ha="right", rotation_mode="anchor")
        axe.set_ylabel("Failed alignments")
        axe.set_title("e  Failures left after correction", fontsize=7)
        axe.grid(axis="y", color=GRID, lw=0.5)
        axe.set_axisbelow(True)
        axe.legend(loc="upper right", fontsize=5.2, handlelength=1, borderaxespad=0)
        axe.set_ylim(0, 1.6 * max(f0[nv.dataset == k].sum() for k in dsn))

    caps = ["Flags bad alignments", "Score means the same\nin every dataset", "Says where (per spot)",
            "Proposes a fix that helps", "Checks left/right", "Needs no second aligner"]
    have = {"alignqc": [1, 1, 1, 1, 1, 1], "expr_sim": [1, 0, 1, 0, 0, 1], "gene_corr": [1, 0, 0, 0, 0, 1],
            "overlap": [0.5, 1, 1, 0, 0, 1], "outline": [0, 0, 0, 0, 0, 1], "consensus": [1, 0, 1, 0, 0, 0]}
    ms = list(have)
    for i, m in enumerate(ms):
        for j, v in enumerate(have[m]):
            axf.scatter(i, j, s=30, marker="o", facecolor=COL[m] if v == 1 else "white",
                        edgecolor=COL[m] if v else AXIS, lw=0.8, hatch="//////" if v == 0.5 else None)
    axf.set_xticks(range(len(ms)), [LAB[m] for m in ms], rotation=90, fontsize=5.5)
    axf.set_yticks(range(len(caps)), caps, fontsize=5.5)
    axf.set_ylim(len(caps) - 0.5, -0.5)
    axf.set_xlim(-0.6, len(ms) - 0.4)
    axf.tick_params(length=0)
    for sp in axf.spines.values():
        sp.set_visible(False)
    axf.yaxis.tick_right()
    axf.set_title("f  What each check offers", fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig10_baselines.{ext}", dpi=300)
    print("wrote fig10_baselines", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("plot", "stats"):
        if sys.argv[1] == "stats":
            run_stats()
        plot()
        sys.exit(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = [("dlpfc", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype=str).itertuples()]
    tasks += [("allen", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "07_allen_align" / "pair_list.csv", dtype=str).itertuples()]
    for ds in GRAPHS:
        ed = pd.read_csv(ROOT / "results" / f"16_graph_{ds}_{GV}" / "edges.csv")
        tasks += [("edge", ds, int(i), int(j)) for i, j in ed[["i", "j"]].drop_duplicates().itertuples(index=False)]
    print(len(tasks), "tasks", flush=True)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(job, tasks):
            pass
    run_stats()
    plot()
    print("STEP 34 DONE", flush=True)
