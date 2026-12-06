"""Step 05: best achievable rigid alignment of each pair, found with the manual labels (oracle).

Sections 300 um apart or from different donors can differ so much that no rigid pose
makes their layers agree; raw layer agreement then says little about the aligner.
Here the labels themselves are used to search rotations (-45..45 deg) and translations
(+-1200 um) of slice B around the correctly-solved PASTE pose (results/02b_fgw), maximising

    Q = #(labelled B spots with an A spot within 150 um that has the same layer) / #(labelled B spots)

Q rewards both overlap and agreement. Each aligner's own Q is computed the same way, and
relative quality = Q_aligner / Q_oracle (results/05_oracle/oracle.csv, quality_by_aligner.csv).
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
OUT = ROOT / "results" / "05_oracle"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["02_paste", "02b_fgw", "02c_paste2"]
MATCH_UM = 150.0


def quality(tree_a, la, xb, lb):
    d, j = tree_a.query(xb, distance_upper_bound=MATCH_UM)
    hit = np.isfinite(d)
    agree = np.zeros(len(xb), bool)
    agree[hit] = la[j[hit]] == lb[hit]
    return agree.mean()


def transform(xb, c, deg, t):
    r = np.deg2rad(deg)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    return (xb - c) @ R.T + c + t


pairs = pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype={"A": str, "B": str})[["A", "B", "type"]]
labels = {}
oracle_rows, q_rows = [], []
for _, pr in pairs.iterrows():
    a_id, b_id = pr["A"], pr["B"]
    for s in (a_id, b_id):
        if s not in labels:
            labels[s] = np.asarray(ad.read_h5ad(H5AD / f"{s}.h5ad", backed="r").obs["layer"], dtype=object)
    z = np.load(ROOT / "results" / "02b_fgw" / "pairs" / f"{a_id}_{b_id}.npz")
    la, lb = labels[a_id], labels[b_id]
    oka, okb = pd.notna(la), pd.notna(lb)
    xa, xb = z["xa"][oka], z["xb"][okb]
    la_, lb_ = la[oka], lb[okb]
    tree = cKDTree(xa)
    c = xb.mean(0)
    best = (-1, 0, np.zeros(2))
    for deg in np.arange(-45, 46, 3):
        for tx in np.arange(-1200, 1201, 100):
            for ty in np.arange(-1200, 1201, 100):
                t = np.array([tx, ty], float)
                q = quality(tree, la_, transform(xb, c, deg, t), lb_)
                if q > best[0]:
                    best = (q, deg, t)
    q0, d0, t0 = best
    for deg in np.arange(d0 - 3, d0 + 3.01, 1):
        for tx in np.arange(t0[0] - 100, t0[0] + 101, 25):
            for ty in np.arange(t0[1] - 100, t0[1] + 101, 25):
                t = np.array([tx, ty], float)
                q = quality(tree, la_, transform(xb, c, deg, t), lb_)
                if q > best[0]:
                    best = (q, deg, t)
    oracle_rows.append({"A": a_id, "B": b_id, "type": pr["type"], "Q_oracle": round(best[0], 4),
                        "oracle_rot_deg": best[1], "oracle_shift_x": best[2][0], "oracle_shift_y": best[2][1]})
    print(oracle_rows[-1], flush=True)
    for key in SETS:
        f = ROOT / "results" / key / "pairs" / f"{a_id}_{b_id}.npz"
        if not f.exists():
            continue
        zz = np.load(f)
        q = quality(cKDTree(zz["xa"][oka]), la_, zz["xb"][okb], lb_)
        q_rows.append({"set": key, "A": a_id, "B": b_id, "type": pr["type"], "Q": round(q, 4),
                       "Q_oracle": round(best[0], 4), "relative_quality": round(q / best[0], 4)})

pd.DataFrame(oracle_rows).to_csv(OUT / "oracle.csv", index=False)
qdf = pd.DataFrame(q_rows)
qdf.to_csv(OUT / "quality_by_aligner.csv", index=False)
pd.set_option("display.width", 200)
print(qdf.sort_values("relative_quality").to_string(index=False))
print("STEP 05 DONE")
