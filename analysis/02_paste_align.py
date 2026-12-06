"""Step 02: reference PASTE alignments of DLPFC slice pairs.

Pairs per donor: sections 1-2 and 3-4 (10 um apart), 2-3 (300 um apart);
plus 3 cross-donor pairs (same section position, different donors).
Genes: 3000 HVGs (scanpy 'seurat' flavour on log-normalised data, batch_key=sample),
shared by all pairs; PASTE itself is run on the raw counts of these genes.
PASTE: pairwise_align, alpha=0.1, KL dissimilarity, numpy backend (paper defaults).

Outputs in results/02_paste/:
  hvg.txt, pairs.csv (runtime, objective, layer accuracy),
  pairs/<A>_<B>.npz (aligned coordinates in um, sparse mapping pi),
  overlay_<A>_<B>.png
Re-running skips pairs that are already done.
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paste as pst
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
OUT = ROOT / "results" / "02_paste"
(OUT / "pairs").mkdir(parents=True, exist_ok=True)
SEED = 0

DONORS = {"Br5292": ["151507", "151508", "151509", "151510"],
          "Br5595": ["151669", "151670", "151671", "151672"],
          "Br8100": ["151673", "151674", "151675", "151676"]}
PAIRS = []
for donor, s in DONORS.items():
    PAIRS += [(s[0], s[1], "adjacent_10um"), (s[1], s[2], "distant_300um"), (s[2], s[3], "adjacent_10um")]
PAIRS += [("151508", "151670", "cross_donor"), ("151670", "151674", "cross_donor"), ("151674", "151508", "cross_donor")]
LAYER_COLORS = {"Layer1": "#1f77b4", "Layer2": "#ff7f0e", "Layer3": "#2ca02c", "Layer4": "#d62728",
                "Layer5": "#9467bd", "Layer6": "#8c564b", "WM": "#7f7f7f"}

samples = sorted({p for pair in PAIRS for p in pair[:2]})
adatas = {s: ad.read_h5ad(H5AD / f"{s}.h5ad") for s in samples}
print("loaded", {s: a.n_obs for s, a in adatas.items()}, flush=True)

hvg_file = OUT / "hvg.txt"
if hvg_file.exists():
    hvg = hvg_file.read_text().split()
else:
    allx = ad.concat([adatas[s] for s in samples], join="inner", label="batch", keys=samples)
    sc.pp.filter_genes(allx, min_cells=50)
    sc.pp.normalize_total(allx, target_sum=1e4)
    sc.pp.log1p(allx)
    sc.pp.highly_variable_genes(allx, flavor="seurat", n_top_genes=3000, batch_key="batch")
    hvg = list(allx.var_names[allx.var["highly_variable"]])
    hvg_file.write_text("\n".join(hvg))
print("HVGs:", len(hvg), flush=True)


def layer_accuracy(pi, la, lb):
    """PASTE's accuracy: mapping mass between spots with the same (known) layer label."""
    la, lb = np.asarray(la, dtype=object), np.asarray(lb, dtype=object)
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    sub = pi[np.ix_(ok_a, ok_b)]
    same = la[ok_a][:, None] == lb[ok_b][None, :]
    return float((sub * same).sum() / sub.sum())


def nn_layer_accuracy(xa, xb, la, lb):
    """Fraction of B spots whose nearest A spot (aligned coords) has the same layer."""
    d, j = cKDTree(xa).query(xb)
    la, lb = np.asarray(la, dtype=object), np.asarray(lb, dtype=object)
    ok = pd.notna(lb) & pd.notna(la[j])
    return float(np.mean(lb[ok] == la[j][ok]))


rows = []
for a_id, b_id, kind in PAIRS:
    f = OUT / "pairs" / f"{a_id}_{b_id}.npz"
    A, B = adatas[a_id][:, hvg].copy(), adatas[b_id][:, hvg].copy()
    um_a, um_b = A.uns["microns_per_pixel"], B.uns["microns_per_pixel"]
    A.obsm["spatial"] = A.obsm["spatial"] * um_a  # work in micrometres
    B.obsm["spatial"] = B.obsm["spatial"] * um_b
    if f.exists():
        z = np.load(f, allow_pickle=True)
        pi = sparse.coo_matrix((z["pi_data"], (z["pi_row"], z["pi_col"])), shape=tuple(z["pi_shape"])).toarray()
        xa, xb, runtime, obj = z["xa"], z["xb"], float(z["runtime_s"]), float(z["objective"])
        print(f"{a_id}-{b_id}: already done", flush=True)
    else:
        np.random.seed(SEED)
        t0 = time.time()
        pi, obj = pst.pairwise_align(A, B, alpha=0.1, dissimilarity="kl", return_obj=True, verbose=False)
        runtime = time.time() - t0
        new = pst.stack_slices_pairwise([A, B], [pi])
        xa, xb = new[0].obsm["spatial"], new[1].obsm["spatial"]
        keep = pi > 1e-9
        r, c = np.nonzero(keep)
        np.savez_compressed(f, xa=xa, xb=xb, obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                            pi_data=pi[keep].astype(np.float32), pi_row=r.astype(np.int32),
                            pi_col=c.astype(np.int32), pi_shape=np.array(pi.shape),
                            runtime_s=runtime, objective=float(obj), alpha=0.1, n_genes=len(hvg))
        print(f"{a_id}-{b_id} ({kind}): {runtime:.0f} s", flush=True)
    la, lb = A.obs["layer"].values, B.obs["layer"].values
    rows.append({"A": a_id, "B": b_id, "type": kind, "n_A": A.n_obs, "n_B": B.n_obs,
                 "runtime_s": round(runtime, 1), "objective": obj,
                 "pi_layer_accuracy": round(layer_accuracy(pi, la, lb), 4),
                 "nn_layer_accuracy": round(nn_layer_accuracy(xa, xb, la, lb), 4)})
    pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (xy, lab, title) in zip(axes[:2], [(xa, la, a_id), (xb, lb, b_id)]):
        ax.scatter(xy[:, 0], xy[:, 1], s=4, linewidths=0,
                   c=pd.Series(lab).map(LAYER_COLORS).astype(object).fillna("#dddddd").values)
        ax.set_title(title)
    axes[2].scatter(xa[:, 0], xa[:, 1], s=4, c="#1f77b4", alpha=0.4, linewidths=0, label=a_id)
    axes[2].scatter(xb[:, 0], xb[:, 1], s=4, c="#d62728", alpha=0.4, linewidths=0, label=b_id)
    axes[2].legend(markerscale=4)
    axes[2].set_title(f"overlay ({kind})")
    for ax in axes:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"overlay_{a_id}_{b_id}.png", dpi=110)
    plt.close(fig)

print(pd.DataFrame(rows).to_string(index=False), flush=True)
if len(rows) != len(PAIRS):
    sys.exit("not all pairs finished")
print("STEP 02 DONE", flush=True)
