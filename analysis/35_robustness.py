"""Step 35: are AlignQC's results robust to its parameters? And how long does it take?

    python analysis/35_robustness.py [n_workers]     compute (cached per task) + statistics + figure
    python analysis/35_robustness.py stats           statistics + figure from the cache

One parameter is changed at a time from the default (v0.5):
  sigma      Gaussian width of the A profile, 50 / 100 / 200 um (search radius 2.5 sigma)
  n_null     random placements in the reference, 100 / 300 / 1000
  smooth     in-slide smoothing of the embedding, 75 / 150 / 300 um
  n_pcs      joint PCA components, 15 / 30 / 50
  patch      local-check patch size, 200 / 300 / 450 um (pair score only)
  angles     coarse rotation grid of the pose search, every 15 / 30 deg
Alignments: the 138 benchmark alignments (DLPFC 72, Allen pairs 66; six aligners) and 144 Allen 3D graph edges
(v0.4b; 48 per aligner, random, seed 0).
Per variant: failure-detection AUROC and Spearman of the pair score; automatic gross corrections (audit() with
the mounting prior) improved / worsened; handedness calls and wrong calls.
Decision margins (chirality 0.1, gross 0.1) are swept separately on the 1,407 cached step-18 audits.
Runtime: wall time of spot_confidence and audit() at the default, with the number of spots (one CPU core).
Outputs: results/35_robustness/{parts/, rows.csv, variants.csv, margins.csv, runtime.csv, summary.txt, figS5_robustness.*}
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from alignqc import audit, shared_embedding, spot_confidence  # noqa: E402

ROOT = c3.ROOT
OUT = ROOT / "results" / "35_robustness"
PARTS = OUT / "parts"
DL_SETS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
AL_SETS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]
DEFAULT = dict(sigma=100.0, n_null=300, smooth=150.0, n_pcs=30, patch=300.0, angle_step=15)
VARIANTS = [("default", {})] + [(f"{k}={v}", {k: v}) for k, vals in
                                 [("sigma", [50.0, 200.0]), ("n_null", [100, 1000]), ("smooth", [75.0, 300.0]),
                                  ("n_pcs", [15, 50]), ("patch", [200.0, 450.0]), ("angle_step", [30])]
                                 for v in vals]


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return agree.mean()


def midline_mirror(ref):
    t = cKDTree(ref)
    ms = np.arange(np.percentile(ref[:, 0], 30), np.percentile(ref[:, 0], 70), 20)

    def flip(m):
        r = ref.copy()
        r[:, 0] = 2 * m - r[:, 0]
        return r
    m = ms[np.argmin([np.median(t.query(flip(m))[0]) for m in ms])]
    return flip(m)


def evaluate(A, B, na, nb, cases, truth_fn):
    """cases: list of (aligner, xa, xb, truth_ctx). Returns rows for every variant."""
    rows, emb = [], {}
    for vname, ch in VARIANTS:
        p = {**DEFAULT, **ch}
        key = (p["smooth"], p["n_pcs"])
        if key not in emb:
            emb[key] = shared_embedding(A, B, na, nb, n_pcs=p["n_pcs"], smooth_um=p["smooth"])
        za, zb = emb[key]
        for name, xa, xb, ctx in cases:
            meta = {k: v for k, v in ctx.items() if not isinstance(v, (np.ndarray, np.bool_, bool))}
            t0 = time.process_time()
            r = spot_confidence(za, zb, xa, xb, nb, sigma=p["sigma"], radius=2.5 * p["sigma"], n_null=p["n_null"],
                                smooth_um=p["smooth"], patch_um=p["patch"])
            t1 = time.process_time()
            row = {"aligner": name, "variant": vname, "n_spots": len(xb),
                   "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2}
            if "patch" in ch:  # the local patch does not enter the audit
                rows.append({**row, **meta})
                continue
            t2 = time.process_time()
            a = audit(za, zb, xa, xb, nb, sigma=p["sigma"], radius=2.5 * p["sigma"], n_null=p["n_null"],
                      angles=tuple(range(0, 360, p["angle_step"])))
            t3 = time.process_time()
            before, after, mir = truth_fn(xb, a["best_pose_xb"], ctx)
            rows.append({**row, **meta,
                         "change": a["change"], "chirality": a["chirality"], "mounting_prior": a["mounting_prior_applied"],
                         "truth_before": before, "truth_after": after, "mirrored": mir,
                         "t_confidence_s": t1 - t0, "t_audit_s": t3 - t2})
    return rows


def job(task):
    f = PARTS / ("__".join(str(t) for t in task) + ".csv")
    if f.exists():
        return
    kind = task[0]
    if kind == "dlpfc":
        _, a_id, b_id = task
        H5 = ROOT / "data" / "DLPFC" / "h5ad"
        hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        qo = pd.read_csv(ROOT / "results" / "05_oracle" / "oracle.csv", dtype={"A": str, "B": str}) \
            .set_index(["A", "B"]).loc[(a_id, b_id), "Q_oracle"]
        cases = []
        for k in DL_SETS:
            fz = ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz"
            if fz.exists():
                z = np.load(fz)
                cases.append((k, z["xa"], z["xb"], {"dataset": "DLPFC", "A": a_id, "B": b_id, "xa": z["xa"],
                                                    "mir0": c3.handed(na, z["xa"]) != c3.handed(nb, z["xb"])}))

        def truth(xb, xb1, ctx):
            return q_layers(ctx["xa"], la, xb, lb) / qo, q_layers(ctx["xa"], la, xb1, lb) / qo, ctx["mir0"]
    elif kind == "allen":
        _, a_id, b_id = task
        BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
        A, B = ad.read_h5ad(BINS / f"{a_id}.h5ad"), ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        cases = []
        for k in AL_SETS:
            fz = ROOT / "results" / "07_allen_align" / "aligned" / k / f"{a_id}__{b_id}.npz"
            if fz.exists():
                z = np.load(fz)
                cases.append((k, z["xa"], z["xb"], {"dataset": "Allen pairs", "A": a_id, "B": b_id, "ref": z["xb_ref"],
                                                    "mir": midline_mirror(z["xb_ref"])}))

        def truth(xb, xb1, ctx):
            def e(x):
                return min(np.median(np.linalg.norm(x - ctx["ref"], axis=1)), np.median(np.linalg.norm(x - ctx["mir"], axis=1)))
            return e(xb), e(xb1), c3.handed(nb, xb) != c3.handed(nb, ctx["ref"])
    else:
        _, name, i, j = task
        ds = "AllenMERFISH"
        sec = c3.sections(ds)
        A, B = c3.load(ds, sec, i), c3.load(ds, sec, j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        z = np.load(ROOT / "results" / f"16_graph_{ds}_v0.4b" / "edges" / f"{name}__{i:03d}_{j:03d}.npz")
        xb = c3.apply((z["R_raw"], z["t_raw"]), nb)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
        ref = B.obsm["spatial_ref"]
        cases = [(name, na, xb, {"dataset": "Allen 3D edges", "A": str(i), "B": str(j)})]

        def truth(xb_, xb1, ctx):
            x0, x1 = c3.apply(GA, xb_), c3.apply(GA, xb1)
            return (np.median(np.linalg.norm(x0 - ref, axis=1)), np.median(np.linalg.norm(x1 - ref, axis=1)),
                    c3.handed(nb, x0) != c3.handed(nb, ref))
    rows = evaluate(A, B, na, nb, cases, truth)
    pd.DataFrame(rows).drop(columns=["xa", "ref", "mir", "mir0"], errors="ignore").to_csv(f, index=False)
    print(task, "done", flush=True)


def auroc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    r = pd.Series(-np.asarray(s)).rank().to_numpy()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def stats():
    d = pd.concat([pd.read_csv(f, dtype={"A": str, "B": str}) for f in sorted(PARTS.glob("*.csv"))], ignore_index=True)
    hi = d.dataset == "DLPFC"
    d["failed"] = np.where(hi, d.truth_before < 0.7, d.truth_before > 500)
    # failure status is a property of the alignment: take it from the default rows
    base = d[d.variant == "default"].set_index(["dataset", "aligner", "A", "B"])
    key = list(zip(d.dataset, d.aligner, d.A, d.B))
    d["failed"] = base.loc[key, "failed"].to_numpy()
    d["truth0"] = base.loc[key, "truth_before"].to_numpy()
    d.to_csv(OUT / "rows.csv", index=False)
    V = []
    for v, g in d.groupby("variant", sort=False):
        r = {"variant": v, "n": len(g), "auroc": auroc(g.failed, g.pair_score),
             "spearman": pd.Series(np.where(g.dataset == "DLPFC", g.truth0, -g.truth0)).rank()
             .corr(g.pair_score.reset_index(drop=True).rank())}
        for ds, gg in g.groupby("dataset"):
            r[f"auroc|{ds}"] = auroc(gg.failed, gg.pair_score)
        if g.change.notna().any():
            h = g.dataset == "DLPFC"
            gr = g.change == "gross"
            better = np.where(h, g.truth_after > g.truth_before + 0.02, g.truth_after < g.truth_before - 50)
            worse = np.where(h, g.truth_after < g.truth_before - 0.02, g.truth_after > g.truth_before + 50)
            called = g.chirality != "unverifiable"
            wrong = called & ((g.chirality == "as aligned") == g.mirrored.astype(bool))
            r.update(gross=int(gr.sum()), gross_better=int((gr & better).sum()), gross_worse=int((gr & worse).sum()),
                     chir_called=int(called.sum()), chir_wrong=int(wrong.sum()))
        V.append(r)
    V = pd.DataFrame(V)
    V.to_csv(OUT / "variants.csv", index=False)

    a = pd.read_csv(ROOT / "results" / "18_calibration_v0.5" / "audits.csv")
    better = np.where(a.truth_higher_is_better, a.truth_after > a.truth_before + 0.02, a.truth_after < a.truth_before - 50)
    worse = np.where(a.truth_higher_is_better, a.truth_after < a.truth_before - 0.02, a.truth_after > a.truth_before + 50)
    gross_pose = a.change.isin(["gross", "gross_uncertain"]) & ~a.mounting_prior_applied
    Mg = []
    for m in [0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]:
        c = a.chirality_gap.abs() >= m
        w = c & ((a.chirality_gap > 0) == a.mirrored)
        g = gross_pose & (a.improvement >= m)
        Mg.append({"margin": m, "chir_called": int(c.sum()), "chir_wrong": int(w.sum()),
                   "gross_applied": int(g.sum()), "gross_better": int((g & better).sum()), "gross_worse": int((g & worse).sum())})
    Mg = pd.DataFrame(Mg)
    Mg.to_csv(OUT / "margins.csv", index=False)

    t = d[d.variant == "default"]
    R = t.groupby("dataset").agg(alignments=("n_spots", "size"), spots_median=("n_spots", "median"),
                                 confidence_s=("t_confidence_s", "median"), audit_s=("t_audit_s", "median"),
                                 audit_s_max=("t_audit_s", "max"))
    R.to_csv(OUT / "runtime.csv")
    pd.set_option("display.width", 250)
    text = ("Step 35: parameter robustness (one parameter at a time) on "
            f"{d[d.variant == 'default'].shape[0]} alignments\n" + V.round(3).to_string(index=False)
            + "\n\nDecision margins on the 1,407 step-18 audits (gross: expression-evidence proposals only)\n"
            + Mg.to_string(index=False) + "\n\nRuntime at default (CPU seconds, one core)\n" + R.round(1).to_string())
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    plot(V, Mg)


def plot(V, Mg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    INK, INK2, GRID, AXIS, CRIT, GOOD = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#d03b3b", "#1baf7a"
    MM = 1 / 25.4
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
        "axes.titlelocation": "left", "savefig.dpi": 300})
    lab = {"default": "default", "sigma=50.0": "σ 50 µm", "sigma=200.0": "σ 200 µm", "n_null=100": "100 random",
           "n_null=1000": "1000 random", "smooth=75.0": "smooth 75 µm", "smooth=300.0": "smooth 300 µm",
           "n_pcs=15": "15 PCs", "n_pcs=50": "50 PCs", "patch=200.0": "patch 200 µm", "patch=450.0": "patch 450 µm",
           "angle_step=30": "30° grid"}
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 62 * MM), gridspec_kw={"width_ratios": [1, 1, 1.1, 1.1],
                                                                              "wspace": 0.95})
    y = np.arange(len(V))[::-1]
    names = [lab.get(v, v) for v in V.variant]
    ax = axes[0]
    ax.scatter(V.auroc, y, color=[C[0] if v == "default" else INK2 for v in V.variant], s=14, zorder=3)
    ax.axvline(V.auroc[V.variant == "default"].iloc[0], color=C[0], lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y, names, fontsize=5.8)
    ax.set_xlim(0.75, 1.0)
    ax.set_xlabel("Failure AUROC (pair score)")
    ax.set_title("a  Detection", fontsize=7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax = axes[1]
    W = V.dropna(subset=["gross"])
    yw = y[V.gross.notna().to_numpy()]
    ax.barh(yw, W.gross_better, color=GOOD, height=0.6, label="improved")
    ax.barh(yw, -W.gross_worse, color=CRIT, height=0.6, label="worsened")
    for yy, b, w in zip(yw, W.gross_better, W.gross_worse):
        ax.text(b + 1, yy, f"{int(b)}", va="center", fontsize=5.5)
        ax.text(-w - 1, yy, f"{int(w)}", va="center", ha="right", fontsize=5.5)
    for yy in y[V.gross.isna().to_numpy()]:
        ax.text(2, yy, "pair score only", va="center", fontsize=5.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y, [])
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_xlim(-12, W.gross_better.max() * 1.3)
    ax.set_xlabel("Gross corrections")
    ax.set_title("b  Correction", fontsize=7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax = axes[2]
    ax.plot(Mg.margin, Mg.chir_wrong / Mg.chir_called.clip(lower=1) * 100, color=CRIT, marker="o", ms=2.5, label="wrong calls, %")
    ax2 = ax.twinx()
    ax2.plot(Mg.margin, Mg.chir_called, color=C[0], marker="o", ms=2.5)
    ax2.set_ylabel("Handedness calls", color=C[0])
    ax2.spines["right"].set_visible(True)
    ax.set_ylabel("Wrong calls (%)", color=CRIT)
    ax.axvline(0.1, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("Chirality margin")
    ax.set_title("c  Handedness margin", fontsize=7)
    ax = axes[3]
    ax.plot(Mg.margin, Mg.gross_better, color=GOOD, marker="o", ms=2.5, label="improved")
    ax.plot(Mg.margin, Mg.gross_worse, color=CRIT, marker="o", ms=2.5, label="worsened")
    ax.axvline(0.1, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("Gross-correction margin")
    ax.set_ylabel("Gross corrections")
    ax.legend(loc="upper right")
    ax.set_title("d  Correction margin", fontsize=7)
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"figS5_robustness.{e}", dpi=300, bbox_inches="tight")
    print("wrote figS5_robustness", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats()
        sys.exit(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    tasks = [("dlpfc", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype=str).itertuples()]
    tasks += [("allen", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "07_allen_align" / "pair_list.csv", dtype=str).itertuples()]
    ed = pd.read_csv(ROOT / "results" / "16_graph_AllenMERFISH_v0.4b" / "edges.csv")
    ed = ed.groupby("aligner", group_keys=False).apply(lambda g: g.sample(48, random_state=0))
    tasks += [("edge", r.aligner, int(r.i), int(r.j)) for r in ed.itertuples()]
    print(len(tasks), "tasks", flush=True)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(job, tasks, chunksize=1):
            pass
    stats()
    print("STEP 35 DONE", flush=True)
