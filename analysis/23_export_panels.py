"""Step 23: export compact data for the spatial / 3D figure panels (rendered by 24_figures_spatial.py).

Writes results/23_panel_data/*.npz:
  allen3d.npz         Allen brain bins: truth + PASTE 1.4.0 reconstructions (chain_raw, graph_robust, graph_qc)
                      and correct-solver chain_raw; z; CCF division label + official CCF colours
  allen_edges.npz     one failed edge per aligner (Fig. 1): A and B in the truth frame (raw, AlignQC, truth),
                      division labels, spot confidence of the raw placement
  landscape.npz       pose-score landscapes (rotation x handedness) for three section pairs
  dlpfc_planted.npz   DLPFC 151673 -> 151674 with planted errors: coordinates, layers, spot confidence
  flysta_<emb>.npz    published vs AlignQC-corrected embryo: x, y, z, tissue, two genes
  xenium.npz          Xenium placements by six aligners, k-means cell states, spot confidence per aligner
"""
import importlib
import sys
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], "AllenMERFISH"]
import common3d as c3  # noqa: E402
from alignqc import __version__ as VERSION, place_pose, pose_audit, shared_embedding, spot_confidence  # noqa: E402
from alignqc.core import _pose_scorer  # noqa: E402

g16 = importlib.import_module("16_pose_graph")
ROOT = c3.ROOT
OUT = ROOT / "results" / f"23_panel_data_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Allen-CCF-2020/20230630/views/"
RAW = ROOT / "data" / "AllenMERFISH" / "raw"


def get(name):
    f = RAW / name
    if not f.exists():
        urllib.request.urlretrieve(S3 + name, f)
    return pd.read_csv(f).set_index("parcellation_index")


# ================================================================ Allen 3D + edges
def allen():
    terms, colors = get("parcellation_to_parcellation_term_membership_acronym.csv"), \
        get("parcellation_to_parcellation_term_membership_color.csv")
    meta = pd.read_csv(RAW / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y"],
                       dtype={"cell_label": str}).set_index("cell_label")
    rec = pd.read_csv(RAW / "reconstructed_coordinates.csv", usecols=["cell_label", "parcellation_index"],
                      dtype={"cell_label": str}).set_index("cell_label")
    cells = meta.join(rec, how="inner")
    cells["bin_key"] = (cells["brain_section_label"] + "|" + np.floor(cells["x"] * 1000 / 100).astype(int).astype(str)
                        + "|" + np.floor(cells["y"] * 1000 / 100).astype(int).astype(str))
    cells["division"] = cells["parcellation_index"].map(terms["division"]).fillna("unassigned").astype(str)
    lab = cells.groupby("bin_key")["division"].agg(lambda s: s.value_counts().index[0])
    pal = (pd.DataFrame({"division": terms["division"], "color": colors["division_color"]}).dropna()
           .drop_duplicates("division").set_index("division")["color"])
    del meta, rec, cells
    sec = c3.sections("AllenMERFISH")
    N, anchor = len(sec), len(sec) // 2
    secs = [c3.load("AllenMERFISH", sec, n) for n in range(N)]
    G = c3.fit_rigid(secs[anchor].obsm["spatial"], secs[anchor].obsm["spatial_ref"], allow_reflection=False)
    graph = ROOT / "results" / f"16_graph_AllenMERFISH_{VERSION}b"
    ed = pd.read_csv(graph / "edges.csv")
    recon = {"truth": [s.obsm["spatial_ref"] for s in secs]}
    for name in ("paste_1.4.0", "fgw_correct"):
        T = {}
        for e in ed[ed["aligner"] == name].itertuples():
            z = np.load(graph / "edges" / f"{name}__{e.i:03d}_{e.j:03d}.npz")
            for k in ("raw", "qc", "alt"):
                T[(e.i, e.j, k)] = (z[f"R_{k}"], z[f"t_{k}"])
        g = ed[ed["aligner"] == name]
        P = {"chain_raw": g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "raw")] for i in range(N - 1)})}
        if name == "paste_1.4.0":
            P["chain_qc"] = g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "qc")] for i in range(N - 1)})
            e_raw = [(int(e.i), int(e.j), *T[(e.i, e.j, "raw")], 1.0) for e in g.itertuples()]
            e_qc = [(int(e.i), int(e.j), *T[(e.i, e.j, "qc")], g16.weight(e.score_qc)) for e in g.itertuples()]
            e_qc += [(int(e.i), int(e.j), *T[(e.i, e.j, "alt")], g16.weight(e.score_alt)) for e in g.itertuples()
                     if e.change == "gross_uncertain"]
            P["graph_robust"] = g16.solve_graph(N, anchor, G, e_raw, P["chain_raw"])
            P["graph_qc"] = g16.solve_graph(N, anchor, G, e_qc, P["chain_qc"])
            del P["chain_qc"]
        for m, PP in P.items():
            recon[f"{name}|{m}"] = [c3.apply(PP[n], s.obsm["spatial"]) for n, s in enumerate(secs)]
    divs = np.concatenate([lab.reindex(s.obs_names).fillna("unassigned").to_numpy() for s in secs]).astype(str)
    names = np.array(sorted(set(divs)))
    out = {"z": np.concatenate([np.full(s.n_obs, sec.z_um[n]) for n, s in enumerate(secs)]).astype(np.float32),
           "section": np.concatenate([np.full(s.n_obs, n) for n, s in enumerate(secs)]).astype(np.int16),
           "division": np.searchsorted(names, divs).astype(np.int16), "division_names": names,
           "division_colors": np.array([pal.get(n, "#cccccc") for n in names]),
           "keys": np.array(list(recon))}
    for k, v in recon.items():
        out["xy|" + k] = np.vstack(v).astype(np.float32)
    np.savez_compressed(OUT / "allen3d.npz", **out)
    print("allen3d done", flush=True)

    # ---- one failed, AlignQC-corrected neighbour edge per aligner (Fig. 1 / Fig. 2)
    picks = []
    for name in c3.ALIGNERS:
        g = ed[(ed.aligner == name) & (ed.k == 1) & (ed.err_qc < 400) & (ed.err_raw > 1000)]
        if len(g):
            picks.append(g.sort_values("err_raw", ascending=False).iloc[len(g) // 3])
    eo = {}
    for r in picks:
        A, B = secs[int(r.i)], secs[int(r.j)]
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        z = np.load(graph / "edges" / f"{r.aligner}__{int(r.i):03d}_{int(r.j):03d}.npz")
        raw, qc = (z["R_raw"], z["t_raw"]), (z["R_qc"], z["t_qc"])
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
        za, zb = shared_embedding(A, B, na, nb)
        conf_raw = spot_confidence(za, zb, na, c3.apply(raw, nb), nb)["confidence_sm"]
        conf_qc = spot_confidence(za, zb, na, c3.apply(qc, nb), nb)["confidence_sm"]
        key = r.aligner
        eo[f"{key}|A"] = c3.apply(GA, na).astype(np.float32)
        eo[f"{key}|B_raw"] = c3.apply(c3.compose(GA, raw), nb).astype(np.float32)
        eo[f"{key}|B_qc"] = c3.apply(c3.compose(GA, qc), nb).astype(np.float32)
        eo[f"{key}|B_truth"] = B.obsm["spatial_ref"].astype(np.float32)
        eo[f"{key}|divA"] = np.searchsorted(names, lab.reindex(A.obs_names).fillna("unassigned").to_numpy().astype(str))
        eo[f"{key}|divB"] = np.searchsorted(names, lab.reindex(B.obs_names).fillna("unassigned").to_numpy().astype(str))
        eo[f"{key}|conf_raw"], eo[f"{key}|conf_qc"] = conf_raw.astype(np.float32), conf_qc.astype(np.float32)
        eo[f"{key}|info"] = np.array([r.i, r.j, r.err_raw, r.err_qc, r.score_raw, r.score_qc])
        print("edge", key, r.i, r.j, round(r.err_raw), round(r.err_qc), flush=True)
    eo["aligners"] = np.array([r.aligner for r in picks])
    np.savez_compressed(OUT / "allen_edges.npz", **eo)

    # ---- landscape for a symmetric coronal pair (truth placement)
    A, B = secs[anchor], secs[anchor + 1]
    return A, B


def landscape(za, zb, xa, xb, step=5):
    sc_ = _pose_scorer(za, zb, xa, 100.0, 250.0, 300, np.random.default_rng(0))
    ang = np.arange(0, 360, step)
    return ang, np.array([[sc_(place_pose(xb, (m, float(d), 0.0, 0.0))) for d in ang] for m in (False, True)])


def landscapes(allenA, allenB):
    out = {}
    # Allen coronal (left-right symmetric), truth placement
    na, nb = allenA.obsm["spatial"], allenB.obsm["spatial"]
    za, zb = shared_embedding(allenA, allenB, na, nb)
    out["allen"] = landscape(za, zb, allenA.obsm["spatial_ref"], allenB.obsm["spatial_ref"])[1]
    # Zhuang sagittal (asymmetric), truth placement
    sz = c3.sections("Zhuang-ABCA-3")
    m = len(sz) // 2
    A, B = c3.load("Zhuang-ABCA-3", sz, m), c3.load("Zhuang-ABCA-3", sz, m + 1)
    za, zb = shared_embedding(A, B, A.obsm["spatial"], B.obsm["spatial"])
    out["zhuang"] = landscape(za, zb, A.obsm["spatial_ref"], B.obsm["spatial_ref"])[1]
    # DLPFC 151673 -> 151674 (correct-solver alignment)
    A, B, xa, xb, na, nb, la, lb = dlpfc_pair()
    za, zb = shared_embedding(A.copy(), B.copy(), na, nb)
    ang, out["dlpfc"] = landscape(za, zb, xa, xb)
    np.savez_compressed(OUT / "landscape.npz", angles=ang, **out)
    print("landscape done", flush=True)


def dlpfc_pair():
    hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
    z = np.load(ROOT / "results" / "02b_fgw" / "pairs" / "151673_151674.npz", allow_pickle=True)
    H = ROOT / "data" / "DLPFC" / "h5ad"
    A = ad.read_h5ad(H / "151673.h5ad")[:, hvg]
    B = ad.read_h5ad(H / "151674.h5ad")[:, hvg]
    na = A.obsm["spatial"] * A.uns["microns_per_pixel"]
    nb = B.obsm["spatial"] * B.uns["microns_per_pixel"]
    return A, B, z["xa"], z["xb"], na, nb, np.asarray(A.obs["layer"]).astype(str), np.asarray(B.obs["layer"]).astype(str)


def dlpfc_planted():
    A, B, xa, xb, na, nb, la, lb = dlpfc_pair()
    za, zb = shared_embedding(A.copy(), B.copy(), na, nb)
    c = xb.mean(0)

    def rot(x, d):
        t = np.deg2rad(d)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return (x - c) @ R.T + c

    mir = xb.copy()
    mir[:, 0] = 2 * c[0] - mir[:, 0]
    rng = np.random.default_rng(1)
    centre = nb[rng.integers(len(nb))]
    patch = np.linalg.norm(nb - centre, axis=1) <= np.quantile(np.linalg.norm(nb - centre, axis=1), 0.15)
    tear = xb.copy()
    tear[patch] += np.array([300.0, 0.0])
    conds = {"reference": xb, "rot45": rot(xb, 45), "rot180": rot(xb, 180), "mirror": mir, "tear": tear}
    out = {"xa": xa, "la": la, "lb": lb, "patch": patch}
    for k, x in conds.items():
        r = spot_confidence(za, zb, xa, x, nb)
        out[f"x|{k}"], out[f"conf|{k}"], out[f"lrank|{k}"] = x, r["confidence_sm"], r["local_rank"]
    np.savez_compressed(OUT / "dlpfc_planted.npz", **out)
    print("dlpfc done", flush=True)


def flysta(emb, genes):
    pairs17 = pd.read_csv(ROOT / "results" / "17_flysta3d_v0.4" / "pairs.csv")
    a = ad.read_h5ad(ROOT / "data" / "Flysta3D" / "raw" / f"{emb}_final_modified.h5ad")
    a.X = a.layers["counts_X"]
    al = np.asarray(a.obsm["align_spatial"], float)
    raw = np.asarray(a.obsm["raw_spatial"], float)
    z = al[:, 2]
    zs = np.unique(z)
    nn = np.median([np.median(cKDTree(raw[z == v]).query(raw[z == v], k=2)[0][:, 1]) for v in zs if (z == v).sum() > 10])
    s = 100.0 / nn
    cor = al[:, :2].copy()
    for r in pairs17[(pairs17.embryo == emb) & (pairs17.change == "gross")].sort_values("z_B").itertuples():
        ia, ib = np.flatnonzero(z == r.z_A), np.flatnonzero(z == r.z_B)

        def sub(i):
            b = ad.AnnData(X=a.X[i].copy(), var=a.var[[]].copy())
            b.obs_names = a.obs_names[i]
            return b
        emA, emB = shared_embedding(sub(ia), sub(ib), raw[ia] * s, raw[ib] * s)
        p = pose_audit(emA, emB, cor[ia] * s, cor[ib] * s)
        if p["change"] == "gross":
            cor[ib] = p["best_pose_xb"] / s
    X = a[:, genes].copy()
    X.X = sparse.csr_matrix(a[:, genes].X)
    tot = np.asarray(a.X.sum(1)).ravel()
    E = np.log1p(np.asarray(X.X.todense()) / np.maximum(tot, 1)[:, None] * 1e4)
    np.savez_compressed(OUT / f"flysta_{emb}.npz", xy_pub=al[:, :2].astype(np.float32), xy_cor=cor.astype(np.float32),
                        z=z.astype(np.float32), tissue=a.obs["Annotation_2_tissue"].astype(str).to_numpy(),
                        genes=np.array(genes), expr=E.astype(np.float32),
                        corrected_z=np.array(pairs17[(pairs17.embryo == emb) & (pairs17.change == "gross")].z_B))
    print("flysta done", emb, flush=True)


def xenium():
    X = ROOT / "results" / "20_xenium"
    A = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep1.h5ad")
    B = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep2.h5ad")
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    za, zb = shared_embedding(A, B, na, nb, smooth_um=0.0001)
    lab = KMeans(12, n_init=10, random_state=0).fit_predict(np.vstack([za, zb]))
    zas, zbs = shared_embedding(A, B, na, nb)
    out = {"xa": na, "nb": nb, "la": lab[: len(na)], "lb": lab[len(na):]}
    for name in ["stalign", "paste2", "moscot", "slat", "fgw_correct", "paste_1.4.0"]:
        xb = np.load(X / f"{name}.npz")["xb"]
        out[f"xb|{name}"] = xb
        out[f"conf|{name}"] = spot_confidence(zas, zbs, na, xb, nb)["confidence_sm"]
    np.savez_compressed(OUT / "xenium.npz", **out)
    print("xenium done", flush=True)


if __name__ == "__main__":
    A, B = allen()
    landscapes(A, B)
    dlpfc_planted()
    flysta("16.57h_E16-18h_a_new", ["Adh", "Men"])
    flysta("17.61h_E14-16h_f_all", ["Lcp65Ag2", "Cpr65Av"])
    xenium()
    print("STEP 23 DONE", flush=True)
