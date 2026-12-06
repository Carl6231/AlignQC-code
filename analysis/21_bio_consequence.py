"""Step 21: do alignment errors change biological conclusions? (3D downstream analysis)

    python scripts/21_bio_consequence.py <AllenMERFISH | Zhuang-ABCA-3 | Zhuang-ABCA-1 | mHypothalamus>

The 3D reconstructions of step 16 (v0.4b edges; chain_raw, chain_qc, graph_robust, graph_qc for three
aligners) are rebuilt from the saved edge transforms and compared with the truth reconstruction
(CCF / acquisition coordinates), on two standard 3D analyses. Expression is identical in every
reconstruction; only the placement of sections differs, so every difference in conclusions comes
from alignment.

  A. 3D spatially variable genes. Graph = in-plane neighbours (same for all reconstructions) +
     cross-section neighbours (nearest bins in the adjacent sections, from the reconstruction).
     Per gene: cross-section Moran's I (continuity of the pattern across sections) and 3D Moran's I
     (in-plane and cross-section edges weighted equally). Compared with the truth: Spearman over genes
     and recall of the truth's top-50 genes.
  B. 3D spatial domains. Joint PCA, smoothing over the 3D graph, k-means (k = 20). Adjusted Rand
     index against the domains found on the truth reconstruction; a 2D-only baseline (no
     cross-section smoothing) shows what 3D integration should add.
  C. Virtual reslice (orthogonal view through all sections) of the two most 3D-continuous genes.

Outputs: results/21_bio_<dataset>/{metrics.csv, genes.csv, summary.txt, fig_reslice.png}
"""
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
DATASET = sys.argv[1] if len(sys.argv) > 1 else "AllenMERFISH"
sys.argv = [sys.argv[0], DATASET]
import common3d as c3  # noqa: E402
from alignqc import __version__ as VERSION

g16 = importlib.import_module("16_pose_graph")
GRAPH = c3.ROOT / "results" / f"16_graph_{DATASET}_{VERSION}b"
OUT = c3.ROOT / "results" / f"21_bio_{DATASET}_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
TOP, K_DOM, SEED = 50, 20, 0

sec = c3.sections(DATASET)
N, anchor = len(sec), len(sec) // 2
UNIT = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0  # coordinate units per um
R_NB = 150.0 * UNIT
secs = [c3.load(DATASET, sec, n) for n in range(N)]
print(f"{DATASET}: {N} sections, {sum(s.n_obs for s in secs)} bins", flush=True)

# ---------------- reconstructions (same construction as step 16)
G = c3.fit_rigid(secs[anchor].obsm["spatial"], secs[anchor].obsm["spatial_ref"], allow_reflection=False)
ed = pd.read_csv(GRAPH / "edges.csv")
recon = {"truth": [s.obsm["spatial_ref"] for s in secs]}
for name in c3.ALIGNERS:
    T = {}
    for e in ed[ed["aligner"] == name].itertuples():
        z = np.load(GRAPH / "edges" / f"{name}__{e.i:03d}_{e.j:03d}.npz")
        for k in ("raw", "qc", "alt"):
            T[(e.i, e.j, k)] = (z[f"R_{k}"], z[f"t_{k}"])
    g = ed[ed["aligner"] == name]
    P = {"chain_raw": g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "raw")] for i in range(N - 1)}),
         "chain_qc": g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "qc")] for i in range(N - 1)})}
    e_raw = [(int(e.i), int(e.j), *T[(e.i, e.j, "raw")], 1.0) for e in g.itertuples()]
    e_qc = [(int(e.i), int(e.j), *T[(e.i, e.j, "qc")], g16.weight(e.score_qc)) for e in g.itertuples()]
    e_qc += [(int(e.i), int(e.j), *T[(e.i, e.j, "alt")], g16.weight(e.score_alt)) for e in g.itertuples()
             if e.change == "gross_uncertain"]
    P["graph_robust"] = g16.solve_graph(N, anchor, G, e_raw, P["chain_raw"])
    P["graph_qc"] = g16.solve_graph(N, anchor, G, e_qc, P["chain_qc"])
    for m in g16.METHODS:
        recon[f"{name}|{m}"] = [c3.apply(P[m][n], s.obsm["spatial"]) for n, s in enumerate(secs)]

# ---------------- expression (identical for every reconstruction)
X = ad.concat(secs, join="inner", merge="same")
symbols = X.var["gene_symbol"].astype(str).to_numpy() if "gene_symbol" in X.var else X.var_names.to_numpy()
sc.pp.normalize_total(X, target_sum=1e4)
sc.pp.log1p(X)
E = X.X.toarray() if sparse.issparse(X.X) else np.asarray(X.X)
E = np.nan_to_num(E)
off = np.cumsum([0] + [s.n_obs for s in secs])
n_tot = off[-1]
Ec = E - E.mean(0)
den = (Ec ** 2).sum(0) + 1e-12
Zs = (E - E.mean(0)) / (E.std(0) + 1e-8)
PC = PCA(n_components=30, random_state=SEED).fit_transform(np.clip(Zs, -10, 10))


def row_norm(rows, cols, n):
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    d = np.asarray(W.sum(1)).ravel()
    return sparse.diags(np.where(d > 0, 1 / np.maximum(d, 1e-12), 0)) @ W, d > 0


def in_plane():
    r, c = [], []
    for n, s in enumerate(secs):
        x = s.obsm["spatial"]
        d, j = cKDTree(x).query(x, k=7, distance_upper_bound=R_NB)
        for col in range(1, 7):
            ok = np.isfinite(d[:, col])
            r.append(off[n] + np.flatnonzero(ok))
            c.append(off[n] + j[ok, col])
    return row_norm(np.concatenate(r), np.concatenate(c), n_tot)


def cross(xs):
    r, c = [], []
    for n in range(N):
        for m in (n - 1, n + 1):
            if 0 <= m < N:
                d, j = cKDTree(xs[m]).query(xs[n], k=3, distance_upper_bound=R_NB)
                ok = np.isfinite(d)
                rr, cc = np.nonzero(ok)
                r.append(off[n] + rr)
                c.append(off[m] + j[rr, cc])
    return row_norm(np.concatenate(r), np.concatenate(c), n_tot)


def moran(W, has):
    """Moran's I per gene for a row-standardised W (rows without edges excluded)."""
    num = (Ec * (W @ Ec)).sum(0)
    return n_tot / max(has.sum(), 1) * num / den


def smooth(Win, Wx, hasx, Z, steps=2):
    for _ in range(steps):
        cr = Wx @ Z
        Z = np.where(hasx[:, None], 0.5 * Z + 0.25 * (Win @ Z) + 0.25 * cr, 0.75 * Z + 0.25 * (Win @ Z))
    return Z


Win, has_in = in_plane()
ZERO = sparse.csr_matrix((n_tot, n_tot))
dom2d = KMeans(K_DOM, n_init=4, random_state=SEED).fit_predict(smooth(Win, ZERO, np.zeros(n_tot, bool), PC))

res, genes = {}, {}
for key, xs in recon.items():
    Wx, has_x = cross(xs)
    I_x = moran(Wx, has_x)
    W3 = 0.5 * Win + 0.5 * Wx
    W3 = sparse.diags(np.where(has_x, 1.0, 2.0)) @ W3  # rows without cross edges: in-plane only
    I_3 = moran(W3, has_in)
    dom = KMeans(K_DOM, n_init=4, random_state=SEED).fit_predict(smooth(Win, Wx, has_x, PC))
    res[key] = {"I_x": I_x, "I_3": I_3, "dom": dom, "cross_cov": has_x.mean()}
    genes[key] = I_x
    print(key, f"cross coverage {has_x.mean():.3f}", flush=True)

t = res["truth"]
top_x, top_3 = set(np.argsort(-t["I_x"])[:TOP]), set(np.argsort(-t["I_3"])[:TOP])
err = pd.read_csv(GRAPH / "sections.csv")
rows = []
for key, r in res.items():
    rows.append({"reconstruction": key,
                 "median_error": 0.0 if key == "truth" else float(err[key].median()) / UNIT,
                 "cross_coverage": r["cross_cov"],
                 "rho_crossI": spearmanr(t["I_x"], r["I_x"])[0],
                 "recall_top50_crossI": len(top_x & set(np.argsort(-r["I_x"])[:TOP])) / TOP,
                 "rho_3dI": spearmanr(t["I_3"], r["I_3"])[0],
                 "recall_top50_3dI": len(top_3 & set(np.argsort(-r["I_3"])[:TOP])) / TOP,
                 "median_crossI": float(np.median(r["I_x"])),
                 "ARI_domains_vs_truth": adjusted_rand_score(t["dom"], r["dom"])})
rows.append({"reconstruction": "2D_only (no cross-section smoothing)",
             "ARI_domains_vs_truth": adjusted_rand_score(t["dom"], dom2d)})
q = pd.DataFrame(rows)
q.to_csv(OUT / "metrics.csv", index=False)
gdf = pd.DataFrame({k: v for k, v in genes.items()}, index=symbols)
gdf.to_csv(OUT / "genes.csv")

# genes the truth calls 3D-continuous but the worst reconstruction loses (and spurious gains)
worst = q.iloc[1:-1].sort_values("recall_top50_crossI").iloc[0]["reconstruction"]
lost = [symbols[g] for g in sorted(top_x - set(np.argsort(-res[worst]["I_x"])[:TOP]), key=lambda g: -t["I_x"][g])]
pd.set_option("display.width", 220)
text = (f"Step 21 {DATASET}: {N} sections, {n_tot} bins, {E.shape[1]} genes; top {TOP} genes; k = {K_DOM} domains\n"
        + q.round(3).to_string(index=False)
        + f"\n\ntruth top-{TOP} 3D-continuous genes (cross-section Moran's I): "
        + ", ".join(symbols[g] for g in np.argsort(-t["I_x"])[:TOP])
        + f"\n\nworst reconstruction {worst}: lost {len(lost)} of them: " + ", ".join(lost))
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

# ---------------- virtual reslice: bins near the middle line of the truth, viewed across sections
name = max(c3.ALIGNERS, key=lambda a: float(err[f"{a}|chain_raw"].median()))
show = ["truth", f"{name}|chain_raw", f"{name}|graph_robust", f"{name}|graph_qc"]
gsel = list(np.argsort(-t["I_x"])[:2])
z = np.concatenate([np.full(s.n_obs, sec.z_um[n]) for n, s in enumerate(secs)])
allx = np.vstack(recon["truth"])
mid = np.median(allx[:, 0])
fig, axes = plt.subplots(len(gsel), len(show), figsize=(3.6 * len(show), 3.0 * len(gsel)), squeeze=False)
for a, gi in enumerate(gsel):
    for b, key in enumerate(show):
        x = np.vstack(recon[key])
        sel = np.abs(x[:, 0] - mid) < 100 * UNIT
        ax = axes[a, b]
        ax.scatter(z[sel] / 1000, x[sel, 1] / UNIT / 1000, c=E[sel, gi], s=4, cmap="magma", linewidths=0)
        ax.set_title(f"{symbols[gi]} | {key}\nmedian error {q.set_index('reconstruction').loc[key, 'median_error']:.0f} um",
                     fontsize=8)
        ax.set_xlabel("section position (mm)", fontsize=7)
        ax.set_ylabel("in-plane (mm)", fontsize=7)
        ax.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(OUT / "fig_reslice.png", dpi=150)
print("STEP 21 DONE", flush=True)
