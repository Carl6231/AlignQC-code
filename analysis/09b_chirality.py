"""Step 09b: ground-truth chirality of every alignment before and after the v0.3 pose audit.

An alignment is mirrored if the rigid map from slice B's native slide coordinates to its aligned
coordinates has the opposite handedness to the map that slice A received (DLPFC: all sections are
mounted the same way up) or to B's true map (Allen: native -> CCF-registered position).
The audit flips handedness when it adopts a mirrored pose.
Outputs: results/09_pose_audit_<version>/{dlpfc_chirality.csv, allen_chirality.csv, chirality_summary.txt}
"""
from pathlib import Path

import sys

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / f"09_pose_audit_{VERSION}"


def handed(src, dst):
    """+1 if the best rigid map src -> dst is a proper rotation, -1 if it needs a reflection."""
    U, _, Vt = np.linalg.svd((src - src.mean(0)).T @ (dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


def add_after(df):
    applied = (df["verdict"] == "better pose found") & df["best_pose"].str.contains("mirror")
    df["audit_flipped"] = applied
    df["mirrored_after"] = df["mirrored_before"] ^ applied
    return df


# DLPFC
H5 = ROOT / "data" / "DLPFC" / "h5ad"
KEY = {"PASTE 1.4.0": "02_paste", "FGW correct": "02b_fgw", "PASTE2": "02c_paste2"}
native = {}
dl = pd.read_csv(OUT / "dlpfc.csv", dtype={"A": str, "B": str})
mb = []
for _, r in dl.iterrows():
    for s in (r["A"], r["B"]):
        if s not in native:
            a = ad.read_h5ad(H5 / f"{s}.h5ad", backed="r")
            native[s] = np.asarray(a.obsm["spatial"]) * a.uns["microns_per_pixel"]
    z = np.load(ROOT / "results" / KEY[r["aligner"]] / "pairs" / f"{r['A']}_{r['B']}.npz")
    mb.append(handed(native[r["A"]], z["xa"]) != handed(native[r["B"]], z["xb"]))
dl["mirrored_before"] = mb
dl = add_after(dl)
dl.to_csv(OUT / "dlpfc_chirality.csv", index=False)

# Allen MERFISH
BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
al = pd.read_csv(OUT / "allen.csv")
mb = []
for _, r in al.iterrows():
    nat = np.asarray(ad.read_h5ad(BINS / f"{r['B']}.h5ad", backed="r").obsm["spatial"])
    z = np.load(ROOT / "results" / "07_allen_align" / "aligned" / r["aligner"] / f"{r['A']}__{r['B']}.npz")
    mb.append(handed(nat, z["xb"]) != handed(nat, z["xb_ref"]))
al["mirrored_before"] = mb
al = add_after(al)
al.to_csv(OUT / "allen_chirality.csv", index=False)

lines = []
for name, d in [("DLPFC", dl), ("Allen", al)]:
    lines.append(f"\n{name}: {len(d)} alignments; mirrored before audit {int(d['mirrored_before'].sum())}, "
                 f"after audit {int(d['mirrored_after'].sum())}")
    lines.append(pd.crosstab([d["aligner"], d["mirrored_before"]], d["chirality"]).to_string())
    lines.append("audit flipped handedness: correct %d, wrong %d"
                 % ((d["audit_flipped"] & d["mirrored_before"]).sum(), (d["audit_flipped"] & ~d["mirrored_before"]).sum()))
text = "\n".join(lines)
print(text, flush=True)
(OUT / "chirality_summary.txt").write_text(text + "\n")
print("STEP 09b DONE", flush=True)
