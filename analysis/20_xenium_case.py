"""Step 20: case study without ground truth - 10x Xenium human breast cancer, serial sections rep2 -> rep1.

Six aligners place rep2 (B) onto rep1 (A) from slide coordinates (PASTE 1.4.0, correct-solver PASTE
objective and PASTE2 here; moscot, STalign and SLAT on the server, results/20_xenium/<name>.npz).
AlignQC (label-free) scores each placement and audits its pose. Without a truth, we ask whether the
aligners agree with each other before and after AlignQC's corrections (median distance between the
placements of the same B bins).
Outputs: results/20_xenium/{alignqc.csv, agreement_raw.csv, agreement_corrected.csv, summary.txt, fig_xenium.png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from alignqc import __version__ as VERSION, pose_audit, shared_embedding, spot_confidence  # noqa: E402

ROOT = c3.ROOT
OUT = ROOT / "results" / "20_xenium"
OUT.mkdir(parents=True, exist_ok=True)
A = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep1.h5ad")
B = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep2.h5ad")
na, nb = A.obsm["spatial"], B.obsm["spatial"]
place = {}
for name in c3.ALIGNERS:
    f = OUT / f"{name}.npz"
    if not f.exists():
        T = c3.align_rigid(name, A, B)
        np.savez_compressed(f, xa=na, xb=c3.apply(T, nb))
for name in list(c3.ALIGNERS) + ["moscot", "stalign", "slat"]:
    f = OUT / f"{name}.npz"
    if f.exists():
        place[name] = np.load(f)["xb"]
za, zb = shared_embedding(A, B, na, nb)
rows, corrected = [], {}
for name, xb in place.items():
    r = spot_confidence(za, zb, na, xb, nb)
    p = pose_audit(za, zb, na, xb)
    corrected[name] = p["best_pose_xb"] if p["change"] == "gross" else xb
    rows.append({"aligner": name, "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2,
                 "current_score": p["current_score"], "verdict": p["verdict"], "change": p["change"],
                 "improvement": p["improvement"], "chirality": p["chirality"], "chirality_gap": p["chirality_gap"],
                 "self_symmetry": p["self_symmetry"], "reflected": c3.handed(nb, xb) < 0,
                 "best_pose": str(tuple(np.round(p["best_pose"][1:], 1)) + (("mirror",) if p["best_pose"][0] else ()))})
    print(rows[-1], flush=True)
q = pd.DataFrame(rows)
q.to_csv(OUT / "alignqc.csv", index=False)


def agreement(P):
    names = list(P)
    return pd.DataFrame([[np.median(np.linalg.norm(P[a] - P[b], axis=1)) for b in names] for a in names],
                        index=names, columns=names)


ag0, ag1 = agreement(place), agreement(corrected)
ag0.to_csv(OUT / "agreement_raw.csv")
ag1.to_csv(OUT / "agreement_corrected.csv")
pd.set_option("display.width", 200)
text = (f"AlignQC {VERSION}, Xenium breast cancer rep2 -> rep1 ({A.n_obs} / {B.n_obs} bins of 100 um)\n"
        + q.round(3).to_string(index=False)
        + "\n\nmedian distance between placements (um), aligner output:\n" + ag0.round(0).to_string()
        + "\n\nafter AlignQC gross corrections:\n" + ag1.round(0).to_string())
print(text)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

fig, axes = plt.subplots(2, len(place), figsize=(3.2 * len(place), 6.4))
for k, name in enumerate(place):
    for row, P in enumerate((place, corrected)):
        ax = axes[row, k]
        ax.scatter(*na.T, s=1, c="lightgrey", linewidths=0)
        ax.scatter(*P[name].T, s=1, c="tab:red", alpha=0.4, linewidths=0)
        ax.set_aspect("equal")
        ax.axis("off")
        s = q.set_index("aligner").loc[name]
        ax.set_title(f"{name}\n{'as aligned' if row == 0 else 'after AlignQC'}"
                     + (f"  score {s.pair_score:.2f}" if row == 0 else f"  {s.change}"), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_xenium.png", dpi=130)
print("STEP 20 DONE")
