"""Step 14: whole-brain 3D reconstruction from pairwise alignments, with and without AlignQC.

Allen MERFISH C57BL6J-638850: the 50 coronal sections with >= 1500 bins (z 0.8-12.2 mm), in order.
Each section is aligned onto its neighbour towards the middle (anchor) section, using native slide
coordinates for both (as in a real experiment). Chaining the pairwise rigid transforms places every
section in the anchor's frame; the anchor is placed on the CCF truth with its best proper rigid fit.
A single bad pair therefore displaces every section beyond it.

Reconstructions per aligner (PASTE 1.4.0, PASTE objective with correct solver, PASTE2):
  raw            the aligner's transforms
  qc_gross       AlignQC v0.3.1 pose audit, gross corrections applied (mirror, > 20 deg or > 500 um)
  qc_mounting    as qc_gross, plus the serial-section mounting prior: where expression cannot
                 verify left/right, a reflection introduced by the aligner is removed
Truth: per-section median distance of 100 um bins to their CCF-registered positions; floor = each
section's own best rigid fit to the truth.
Also scored per link (each pairwise alignment on its own): B placed through the link into A's frame,
then A's best proper rigid fit to the truth applied -> median error of B and whether B is mirrored.

Usage: python scripts/14_allen_3d.py [AllenMERFISH | Zhuang-ABCA-3 | Zhuang-ABCA-1]
For the Zhuang datasets the section coordinates are already close to the atlas frame, so every section
is first given a random proper rigid pose (rotation 0-360 deg, shift up to 2 mm; seed = section index),
as on a real slide.
Outputs: results/14_allen_3d_<version>/ (Allen) or results/14_3d_<dataset>_<version>/:
  transforms/, pairs.csv, links.csv, sections.csv, summary.txt, fig_3d.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
import paste as pst
from paste.helper import kl_divergence_backend
from paste2 import PASTE2, projection
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION, audit, place_pose, shared_embedding, spot_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = sys.argv[1] if len(sys.argv) > 1 else "AllenMERFISH"
ALLEN = DATASET == "AllenMERFISH"
BINS = ROOT / "data" / DATASET / "bins100"
OUT = ROOT / "results" / (f"14_allen_3d_{VERSION}" if ALLEN else f"14_3d_{DATASET}_{VERSION}")
SECTIONS = ROOT / "results" / ("06_allen_data" if ALLEN else f"15_{DATASET}") / "sections.csv"
(OUT / "transforms").mkdir(parents=True, exist_ok=True)
MIN_BINS = 1500

allsec = pd.read_csv(SECTIONS).sort_values("z_um").reset_index(drop=True)
big = np.flatnonzero(allsec["n_bins"].to_numpy() >= MIN_BINS)
stop = next((k for k in range(big[0], len(allsec)) if allsec["n_bins"][k] < MIN_BINS), len(allsec))
sec = allsec.iloc[big[0]:stop].reset_index(drop=True)  # contiguous run of large sections
N = len(sec)
ANCHOR = N // 2
print(f"{N} sections, z {sec.z_um.min():.0f}-{sec.z_um.max():.0f} um; anchor {sec.section[ANCHOR]}", flush=True)


def load(i):
    a = ad.read_h5ad(BINS / f"{sec.section[i]}.h5ad")
    if not ALLEN:  # random proper rigid pose on the slide
        rng = np.random.default_rng(i)
        t = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        x = a.obsm["spatial"]
        a.obsm["spatial"] = (x - x.mean(0)) @ R.T + x.mean(0) + rng.uniform(-2000, 2000, 2)
    keep = ~np.asarray(a.var_names.str.contains("blank", case=False))
    if "gene_symbol" in a.var:
        keep &= ~a.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
    return a[:, keep].copy()


def coarse(a, prefix):
    nat = a.obsm["spatial"]
    k = pd.Series(list(zip(np.floor(nat[:, 0] / 200).astype(int), np.floor(nat[:, 1] / 200).astype(int))))
    codes, uniq = pd.factorize(k)
    P = sparse.csr_matrix((np.ones(a.n_obs), (codes, np.arange(a.n_obs))), shape=(len(uniq), a.n_obs))
    n = np.asarray(P.sum(1)).ravel()
    c = ad.AnnData(X=sparse.csr_matrix(P @ a.X), var=a.var[[]].copy())
    c.obsm["spatial"] = np.asarray(P @ nat) / n[:, None]
    c.obs_names = [f"{prefix}{i}" for i in range(c.n_obs)]
    return c


def fit_rigid(src, dst, allow_reflection):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.eye(2)
    if not allow_reflection:
        D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def apply(T, x):
    return x @ T[0].T + T[1]


def compose(outer, inner):
    """outer o inner."""
    return outer[0] @ inner[0], inner[1] @ outer[0].T + outer[1]


def kabsch_from_pi(xa, xb, pi):
    wa, wb = pi.sum(1), pi.sum(0)
    ca, cb = wa @ xa / wa.sum(), wb @ xb / wb.sum()
    U, _, Vt = np.linalg.svd((xb - cb).T @ pi.T @ (xa - ca))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return R, ca - cb @ R.T


def run_paste(A, B):
    pi = pst.pairwise_align(A, B, alpha=0.1, dissimilarity="kl", verbose=False)
    new = pst.stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


def run_fgw(A, B):
    XA, XB = A.X.toarray().astype(np.float64), B.X.toarray().astype(np.float64)
    M = kl_divergence_backend(XA + 0.01, XB + 0.01)
    xa, xb = A.obsm["spatial"], B.obsm["spatial"]
    p, q = np.full(A.n_obs, 1 / A.n_obs), np.full(B.n_obs, 1 / B.n_obs)
    pi = ot.gromov.fused_gromov_wasserstein(M, ot.dist(xa, xa, metric="euclidean"), ot.dist(xb, xb, metric="euclidean"),
                                            p, q, loss_fun="square_loss", alpha=0.1, max_iter=1000,
                                            numItermaxEmd=10_000_000)
    R, t = kabsch_from_pi(xa, xb, pi)
    return xa, xb @ R.T + t


def run_paste2(A, B):
    pi = PASTE2.partial_pairwise_align(A, B, s=0.8, alpha=0.1, dissimilarity="kl", verbose=False)
    new = projection.partial_stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


ALIGNERS = {"paste_1.4.0": run_paste, "fgw_correct": run_fgw, "paste2": run_paste2}
LABEL = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE objective (correct solver)", "paste2": "PASTE2"}
VARIANTS = ["raw", "qc_gross", "qc_mounting"]

# ---------------------------------------------------------------- pairwise transforms + audit
# step j links section j to its neighbour towards the anchor
links = [(j, j - 1) for j in range(ANCHOR + 1, N)] + [(j, j + 1) for j in range(ANCHOR - 1, -1, -1)]
cache = {}
f_pairs = OUT / "pairs.csv"
prs = pd.read_csv(f_pairs) if f_pairs.exists() else pd.DataFrame()
done = set(zip(prs.get("aligner", []), prs.get("B_idx", [])))
T = {}  # (aligner, variant, j) -> transform of section j into its neighbour's native frame


def get(i):
    if i not in cache:
        if len(cache) > 4:
            cache.pop(next(iter(cache)))
        cache[i] = load(i)
    return cache[i]


for j, i in links:
    A, B = get(i), get(j)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    za = zb = None
    for name, fn in ALIGNERS.items():
        f = OUT / "transforms" / f"{name}__{j:02d}.npz"
        if f.exists() and (name, j) in done:
            z = np.load(f)
            for v in VARIANTS:
                T[(name, v, j)] = (z[f"R_{v}"], z[f"t_{v}"])
            continue
        if za is None:
            za, zb = shared_embedding(A, B, na, nb)
            Ac, Bc = coarse(A, "a"), coarse(B, "b")
        t0 = time.time()
        try:
            a_out, b_out = fn(Ac.copy(), Bc.copy())
        except Exception as e:
            print(f"{name} {sec.section[j]} -> {sec.section[i]} FAILED: {e}", flush=True)
            a_out, b_out = Ac.obsm["spatial"], Bc.obsm["spatial"]  # failure = leave B where it is
        runtime = time.time() - t0
        Ra = fit_rigid(a_out, Ac.obsm["spatial"], allow_reflection=True)
        Rb = fit_rigid(Bc.obsm["spatial"], b_out, allow_reflection=True)
        raw = compose(Ra, Rb)
        xb = apply(raw, nb)
        r = spot_confidence(za, zb, na, xb, nb)
        a = audit(za, zb, na, xb, nb, native_a=na)
        gross = (fit_rigid(nb, place_pose(xb, a["expression_pose"]), True)
                 if a["expression_change"] == "gross" else raw)
        reflected = np.linalg.det(raw[0]) < 0
        mount = fit_rigid(nb, a["best_pose_xb"], True) if a["automatic_correction"] else raw
        tr = {"raw": raw, "qc_gross": gross, "qc_mounting": mount}
        np.savez(f, **{f"R_{v}": tr[v][0] for v in VARIANTS}, **{f"t_{v}": tr[v][1] for v in VARIANTS})
        for v in VARIANTS:
            T[(name, v, j)] = tr[v]
        row = {"aligner": name, "B_idx": j, "A_idx": i, "B": sec.section[j], "A": sec.section[i],
               "dz_um": abs(sec.z_um[j] - sec.z_um[i]), "runtime_s": round(runtime, 1),
               "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2,
               "reflected": reflected, "verdict": a["verdict"], "change": a["expression_change"], "chirality": a["chirality"],
               "mounting_prior_applied": a["mounting_prior_applied"], "assessable": a["assessable"],
               "chirality_gap": a["chirality_gap"], "self_symmetry": a["self_symmetry"]}
        prs = pd.concat([prs, pd.DataFrame([row])], ignore_index=True)
        prs.to_csv(f_pairs, index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

# ---------------------------------------------------------------- each link on its own against the truth
def handed(src, dst):
    U, _, Vt = np.linalg.svd((src - src.mean(0)).T @ (dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


lrows = []
for j, i in links:
    A, B = get(i), get(j)
    GA = fit_rigid(A.obsm["spatial"], A.obsm["spatial_ref"], allow_reflection=False)
    nb, ref = B.obsm["spatial"], B.obsm["spatial_ref"]
    true_hand = handed(nb, ref)
    for name in ALIGNERS:
        row = {"aligner": name, "B_idx": j, "A_idx": i}
        for v in VARIANTS:
            x = apply(compose(GA, T[(name, v, j)]), nb)
            row[f"err_{v}"] = np.median(np.linalg.norm(x - ref, axis=1))
            row[f"mirrored_{v}"] = handed(nb, x) != true_hand
        lrows.append(row)
ln = prs.merge(pd.DataFrame(lrows), on=["aligner", "B_idx", "A_idx"])
ln.to_csv(OUT / "links.csv", index=False)

# ---------------------------------------------------------------- chain and score against the truth
anchor = load(ANCHOR)
G = fit_rigid(anchor.obsm["spatial"], anchor.obsm["spatial_ref"], allow_reflection=False)
rows = []
for i in range(N):
    s = load(i)
    nat, ref = s.obsm["spatial"], s.obsm["spatial_ref"]
    floor = np.median(np.linalg.norm(apply(fit_rigid(nat, ref, False), nat) - ref, axis=1))
    row = {"idx": i, "section": sec.section[i], "z_um": sec.z_um[i], "floor_um": floor}
    path = list(range(i, ANCHOR, -1)) if i > ANCHOR else list(range(i, ANCHOR))
    for name in ALIGNERS:
        for v in VARIANTS:
            C = G
            for j in reversed(path):  # compose from the anchor outwards
                C = compose(C, T[(name, v, j)])
            row[f"{name}|{v}"] = np.median(np.linalg.norm(apply(C, nat) - ref, axis=1))
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "sections.csv", index=False)

L = [f"AlignQC {VERSION}: 3D reconstruction of {N} sections (anchor {sec.section[ANCHOR]}), "
     f"median error per section (um) against the CCF truth; floor (own best rigid fit) median {df.floor_um.median():.0f} um"]
for name in ALIGNERS:
    g = prs[prs["aligner"] == name]
    L.append(f"\n{LABEL[name]}: {len(g)} pairs; reflections introduced {int(g['reflected'].sum())}; "
             f"gross corrections {int((g['change'] == 'gross').sum())}; chirality calls {g['chirality'].value_counts().to_dict()}")
    for v in VARIANTS:
        e = df[f"{name}|{v}"]
        L.append(f"  {v:12s} median {e.median():7.0f} um; mean {e.mean():7.0f}; sections > 500 um: {int((e > 500).sum())}/{N}")
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
r = spearmanr(ln["pair_score"], ln["err_raw"])
L.append(f"\nPer link ({len(ln)} pairwise alignments): Spearman(pair score, error) = {r.statistic:.3f} (p = {r.pvalue:.1g})")
bad = ln["err_raw"] > 500
if 0 < bad.sum() < len(ln):
    L.append(f"  error > 500 um: {int(bad.sum())}/{len(ln)}; AUROC(low pair score -> error > 500 um) = "
             f"{roc_auc_score(bad, -ln['pair_score']):.3f}")
for v in VARIANTS:
    L.append(f"  {v:12s} median link error {ln[f'err_{v}'].median():6.0f} um; links > 500 um {int((ln[f'err_{v}'] > 500).sum())}; "
             f"mirrored {int(ln[f'mirrored_{v}'].sum())}")
L.append("  chirality call vs truth (mirrored as aligned):\n    "
         + pd.crosstab(ln["mirrored_raw"], ln["chirality"]).to_string().replace("\n", "\n    "))
L.append(f"  |chirality gap| {ln['chirality_gap'].abs().min():.3f}-{ln['chirality_gap'].abs().max():.3f}; "
         f"self symmetry {ln['self_symmetry'].min():.2f}-{ln['self_symmetry'].max():.2f}")
text = "\n".join(L)
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

fig, axes = plt.subplots(1, len(ALIGNERS), figsize=(6 * len(ALIGNERS), 4.5), sharey=True)
for ax, name in zip(axes, ALIGNERS):
    for v, st in zip(VARIANTS, ["-", "-", "--"]):
        ax.plot(df["z_um"] / 1000, df[f"{name}|{v}"], st, marker="o", ms=3, label=v)
    ax.plot(df["z_um"] / 1000, df["floor_um"], ":", color="grey", label="rigid floor")
    g = prs[prs["aligner"] == name]
    low = g[g["pair_score"] < g["pair_score"].quantile(0.2)]
    ax.scatter(sec.z_um[low["B_idx"]].values / 1000, np.full(len(low), 60), marker="v", color="red", s=20,
               label="lowest-scoring pairs (AlignQC)")
    ax.axvline(sec.z_um[ANCHOR] / 1000, color="k", lw=0.5)
    ax.set_yscale("log")
    ax.set_title(LABEL[name], fontsize=10)
    ax.set_xlabel("section position (mm)")
axes[0].set_ylabel("median error of reconstructed section (um)")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_3d.png", dpi=150)
print("STEP 14 DONE", flush=True)
