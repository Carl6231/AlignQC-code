"""Step 17: audit a published 3D atlas - Flysta3D v2 (Stereo-seq Drosophila embryos; Wang et al.).

Each embryo file holds every section's slide coordinates (obsm['raw_spatial']) and the published 3D
reconstruction (obsm['align_spatial'] = x, y, z). For every pair of consecutive sections, AlignQC
scores the published placement of section B on section A and runs the pose audit (label-free).
Coordinates are first rescaled so that the median nearest-neighbour spacing is 100 units, the spacing
at which AlignQC was developed (Visium spots, 100 um bins); all AlignQC settings are unchanged.
Quasi-truth for flagged pairs: tissue annotation agreement (Annotation_2_tissue) between each B cell
and its nearest A cell, before and after taking AlignQC's correction.
Outputs: results/17_flysta3d_<version>/{pairs.csv, summary.txt}
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poisest import __version__ as VERSION, pose_audit, shared_embedding, spot_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Flysta3D" / "raw"
OUT = ROOT / "results" / f"17_flysta3d_{VERSION}"
for d in (RAW, OUT):
    d.mkdir(parents=True, exist_ok=True)
URL = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000398/"
EMBRYOS = """00.00h_E0-1h_a_new 01.60h_E2-2.5h_b_new 01.89h_E4-8h_i_new 03.22h_E1-2h_d_all 03.27h_E2-2.5h_a_new
03.72h_E4-8h_f_new 04.56h_E4-8h_h_new 04.78h_E0-1h_c_new 06.41h_E8-10h_c_new 07.33h_E3.5-4h_d_new
07.62h_E8-10h_b_new 08.84h_E4-8h_g_new 09.08h_E4-8h_e_new 10.26h_E3.5-4h_g_new 12.94h_E10-12h_f_new
13.26h_E10-12h_e_new 13.79h_E10-12h_d_new 15.75h_E12-14h_a_all 15.77h_E12-14h_b_new 16.32h_E12-14h_c_new
16.53h_E16-18h_b_new 16.57h_E16-18h_a_new 16.63h_E16-18h_e_new 16.88h_E14-16h_d_new 17.34h_E14-16h_c_all
17.61h_E14-16h_f_all 18.39h_E2.5-3h_d_new 18.97h_E2.5-3h_c_new 19.84h_E18-20h_d_new 20.54h_E20-22h_a_all""".split()


def fetch(name):
    f = RAW / name
    if not f.exists():
        part = f.with_suffix(".part")
        with requests.get(URL + name, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(part, "wb") as out:
                for chunk in r.iter_content(8 << 20):
                    out.write(chunk)
        part.replace(f)
    return f


def tissue_agree(xa, la, xb, lb):
    _, j = cKDTree(xa).query(xb)
    return float(np.mean(la[j] == lb))


f_out = OUT / "pairs.csv"
res = pd.read_csv(f_out) if f_out.exists() else pd.DataFrame()
done = set(res.get("embryo", []))
for emb in EMBRYOS:
    if emb in done:
        continue
    a = ad.read_h5ad(fetch(f"{emb}_final_modified.h5ad"))
    a.X = a.layers["counts_X"]
    al = np.asarray(a.obsm["align_spatial"], float)
    raw = np.asarray(a.obsm["raw_spatial"], float)
    z = al[:, 2]
    zs = np.unique(z)
    nn = np.median([np.median(cKDTree(raw[z == v]).query(raw[z == v], k=2)[0][:, 1]) for v in zs
                    if (z == v).sum() > 10])  # within-section spacing (sections overlap on the slide frame)
    s = 100.0 / nn
    lab = a.obs["Annotation_2_tissue"].astype(str).to_numpy()
    rows = []
    for za_, zb_ in zip(zs[:-1], zs[1:]):
        ia, ib = np.flatnonzero(z == za_), np.flatnonzero(z == zb_)
        if min(len(ia), len(ib)) < 200:
            continue
        A = ad.AnnData(X=a.X[ia].copy(), var=a.var[[]].copy())
        B = ad.AnnData(X=a.X[ib].copy(), var=a.var[[]].copy())
        A.obs_names, B.obs_names = a.obs_names[ia], a.obs_names[ib]
        xa, xb = al[ia, :2] * s, al[ib, :2] * s
        na, nb = raw[ia] * s, raw[ib] * s
        emA, emB = shared_embedding(A, B, na, nb)
        r = spot_confidence(emA, emB, xa, xb, nb)
        p = pose_audit(emA, emB, xa, xb)
        row = {"embryo": emb, "z_A": za_, "z_B": zb_, "n_A": len(ia), "n_B": len(ib), "nn_spacing": nn,
               "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2,
               "audit_current": p["current_score"], "verdict": p["verdict"], "change": p["change"],
               "chirality": p["chirality"], "chirality_gap": p["chirality_gap"], "self_symmetry": p["self_symmetry"],
               "best_pose": str((p["best_pose"][0], round(p["best_pose"][1], 1), round(p["best_pose"][2] / s, 1),
                                 round(p["best_pose"][3] / s, 1))),
               "tissue_agree_published": tissue_agree(xa, lab[ia], xb, lab[ib]),
               "tissue_agree_corrected": tissue_agree(xa, lab[ia], p["best_pose_xb"], lab[ib])}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
    res.to_csv(f_out, index=False)

L = [f"AlignQC {VERSION} audit of the published Flysta3D reconstructions: {res.embryo.nunique()} embryos, "
     f"{len(res)} consecutive section pairs"]
L.append(f"verdicts: {res.verdict.value_counts().to_dict()}; change types: {res.change.value_counts().to_dict()}")
L.append(f"chirality calls: {res.chirality.value_counts().to_dict()}; self symmetry "
         f"{res.self_symmetry.min():.2f}-{res.self_symmetry.max():.2f}")
L.append(f"pair score: median {res.pair_score.median():.3f}, 5th percentile {res.pair_score.quantile(0.05):.3f}")
g = res[res.change == "gross"]
if len(g):
    L.append(f"\ngross corrections suggested for {len(g)} pairs in {g.embryo.nunique()} embryos; tissue agreement "
             f"published -> corrected: median {g.tissue_agree_published.median():.3f} -> {g.tissue_agree_corrected.median():.3f}; "
             f"improved {int((g.tissue_agree_corrected > g.tissue_agree_published).sum())}/{len(g)}")
    L.append(g[["embryo", "z_A", "z_B", "pair_score", "best_pose", "chirality", "tissue_agree_published",
                "tissue_agree_corrected"]].round(3).to_string(index=False))
low = res.nsmallest(10, "pair_score")
L.append("\nlowest-scoring pairs:\n" + low[["embryo", "z_A", "z_B", "pair_score", "verdict", "change",
                                           "tissue_agree_published", "tissue_agree_corrected"]].round(3).to_string(index=False))
text = "\n".join(L)
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
print("STEP 17 DONE", flush=True)
