"""Step 17c: control for the Flysta3D audit. Does AlignQC's correction raise tissue-label agreement more
than a random pose change of the same size?

For every pair where AlignQC suggests a gross correction, 200 random poses with the same rotation angle
(random sign) and the same shift length (random direction) are applied to the published placement of
section B; the tissue agreement of the AlignQC pose is compared with this null.
Outputs: results/17_flysta3d_<version>/control.csv, control.txt
"""
import ast
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poisest import __version__ as VERSION, place_pose  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Flysta3D" / "raw"
OUT = ROOT / "results" / f"17_flysta3d_{VERSION}"
res = pd.read_csv(OUT / "pairs.csv")
g = res[res["change"] == "gross"]
rng = np.random.default_rng(0)
rows = []
for emb, sub in g.groupby("embryo"):
    a = ad.read_h5ad(RAW / f"{emb}_final_modified.h5ad")
    al = np.asarray(a.obsm["align_spatial"], float)
    lab = a.obs["Annotation_2_tissue"].astype(str).to_numpy()
    for r in sub.itertuples():
        ia, ib = np.flatnonzero(al[:, 2] == r.z_A), np.flatnonzero(al[:, 2] == r.z_B)
        xa, xb = al[ia, :2], al[ib, :2]
        tree = cKDTree(xa)

        def agree(x):
            return float(np.mean(lab[ia][tree.query(x)[1]] == lab[ib]))
        mirror, deg, dx, dy = ast.literal_eval(r.best_pose)
        shift = np.hypot(dx, dy)
        corrected = agree(place_pose(xb, (mirror, deg, dx, dy)))
        null = []
        for _ in range(200):
            t = rng.uniform(0, 2 * np.pi)
            null.append(agree(place_pose(xb, (mirror, deg * rng.choice([-1, 1]), shift * np.cos(t), shift * np.sin(t)))))
        null = np.array(null)
        rows.append({"embryo": emb, "z_A": r.z_A, "z_B": r.z_B, "published": agree(xb), "alignqc": corrected,
                     "random_mean": null.mean(), "random_p": float(np.mean(null >= corrected))})
c = pd.DataFrame(rows)
c.to_csv(OUT / "control.csv", index=False)
informative = c[c["published"] < 0.99]  # early embryos with a single tissue label carry no information
st = wilcoxon(informative["alignqc"], informative["random_mean"], alternative="greater")
L = [f"{len(c)} gross corrections ({len(informative)} informative): tissue agreement medians - published "
     f"{informative.published.median():.3f}, AlignQC {informative.alignqc.median():.3f}, random same-size "
     f"{informative.random_mean.median():.3f}",
     f"AlignQC > random mean in {int((informative.alignqc > informative.random_mean).sum())}/{len(informative)}; "
     f"Wilcoxon one-sided p = {st.pvalue:.2g}; per-pair random p < 0.05 in {int((informative.random_p < 0.05).sum())}"]
text = "\n".join(L)
print(text)
print(c.round(3).to_string(index=False))
(OUT / "control.txt").write_text(text + "\n" + c.round(3).to_string(index=False) + "\n", encoding="utf-8")
