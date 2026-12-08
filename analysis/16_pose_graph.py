"""Step 16: confidence-weighted pose-graph 3D reconstruction (AlignQC-graph) vs sequential chaining.

    python scripts/16_pose_graph.py <AllenMERFISH | Zhuang-ABCA-3 | Zhuang-ABCA-1> [n_workers]

Edges: every section j is aligned onto sections i = j-1, j-2, j-3 (one aligner at a time; slide
coordinates as input). Each edge is audited by AlignQC (pose audit; gross corrections; where
expression cannot verify left/right, reflections introduced by the aligner are removed = mounting prior)
and scored (mean global confidence of the adopted pose).

Reconstructions (all anchored on the middle section, placed on the truth by its best proper rigid fit):
  chain_raw      neighbour edges only, aligner output as is (standard practice)
  chain_qc       neighbour edges only, AlignQC-corrected
  graph_robust   all edges, aligner output, uniform weights, explicit handedness synchronization
                 followed by robust (Cauchy) least squares over section poses
  graph_qc       all edges, AlignQC-corrected, weights from AlignQC confidence, same robust solver;
                 for 'gross_uncertain' edges both the aligner's pose and AlignQC's suggestion enter as
                 competing edges, and cycle consistency across the graph decides between them
Truth: per-section median error (um) of the reconstructed bins against the CCF positions.
Outputs: results/16_graph_<dataset>_<version>/{edges/, edges.csv, sections.csv, summary.txt, fig_graph.png}
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from poisest import __version__ as VERSION, audit, place_pose, shared_embedding, spot_confidence  # noqa: E402
from poisest.graph import angle, chain, rot, wrap, solve_graph, weight  # noqa: E402

DATASET = sys.argv[1] if len(sys.argv) > 1 else "AllenMERFISH"
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
K = 3
OUT = c3.ROOT / "results" / f"16_graph_{DATASET}_{VERSION}b"
METHODS = ["chain_raw", "chain_qc", "graph_robust", "graph_qc"]


def edge_job(args):
    name, i, j = args
    f = OUT / "edges" / f"{name}__{i:03d}_{j:03d}.npz"
    if f.exists():
        return None
    sec = c3.sections(DATASET)
    A, B = c3.load(DATASET, sec, i), c3.load(DATASET, sec, j)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    t0 = time.time()
    raw = c3.align_rigid(name, A, B)
    runtime = time.time() - t0
    za, zb = shared_embedding(A, B, na, nb)
    xb = c3.apply(raw, nb)
    r = spot_confidence(za, zb, na, xb, nb)
    a = audit(za, zb, na, xb, nb, native_a=na)
    qc, s_qc = raw, a["current_score"]
    if a["change"] == "gross":
        qc = c3.fit_rigid(nb, a["best_pose_xb"], True)
        s_qc = a["best_mirrored_score"] if a["best_pose"][0] else a["best_unmirrored_score"]
    reflected = np.linalg.det(raw[0]) < 0
    # weak evidence for a large change: keep both hypotheses; the pose graph decides by consistency
    alt, s_alt = qc, s_qc
    if a["change"] == "gross_uncertain":
        p = a["best_mirrored_pose"] if (a["best_mirrored_score"] > a["best_unmirrored_score"]) else a["best_unmirrored_pose"]
        if not (p[0] and a["chirality"] == "unverifiable" and np.linalg.det(raw[0]) > 0):  # mounting prior
            alt = c3.fit_rigid(nb, place_pose(xb, p), True)
            s_alt = max(a["best_mirrored_score"], a["best_unmirrored_score"])
    # truth of the edge itself: B through the edge into A's frame, then A's best proper fit to the truth
    GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
    ref = B.obsm["spatial_ref"]
    err = {v: float(np.median(np.linalg.norm(c3.apply(c3.compose(GA, T), nb) - ref, axis=1))) for v, T in
           (("raw", raw), ("qc", qc))}
    np.savez(f, R_raw=raw[0], t_raw=raw[1], R_qc=qc[0], t_qc=qc[1], R_alt=alt[0], t_alt=alt[1])
    row = {"aligner": name, "i": i, "j": j, "k": j - i, "runtime_s": round(runtime, 1),
           "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2,
           "score_raw": a["current_score"], "score_qc": s_qc, "score_alt": s_alt, "reflected": reflected, "change": a["change"],
           "chirality": a["chirality"], "chirality_gap": a["chirality_gap"], "err_raw": err["raw"], "err_qc": err["qc"]}
    pd.DataFrame([row]).to_csv(OUT / "edges" / f"{name}__{i:03d}_{j:03d}.csv", index=False)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


if __name__ == "__main__":
    (OUT / "edges").mkdir(parents=True, exist_ok=True)
    sec = c3.sections(DATASET)
    N = len(sec)
    anchor = N // 2
    jobs = [(name, j - k, j) for name in c3.ALIGNERS for k in range(1, K + 1) for j in range(k, N)]
    print(f"{DATASET}: {N} sections, {len(jobs)} edges, {WORKERS} workers", flush=True)
    with Pool(WORKERS) as pool:
        for _ in pool.imap_unordered(edge_job, jobs):
            pass
    ed = pd.concat([pd.read_csv(f) for f in sorted((OUT / "edges").glob("*.csv"))], ignore_index=True)
    ed.to_csv(OUT / "edges.csv", index=False)

    secs = [c3.load(DATASET, sec, n) for n in range(N)]
    G = c3.fit_rigid(secs[anchor].obsm["spatial"], secs[anchor].obsm["spatial_ref"], allow_reflection=False)
    rows = [{"idx": n, "section": sec.section[n], "z_um": sec.z_um[n],
             "floor_um": np.median(np.linalg.norm(c3.apply(c3.fit_rigid(s.obsm["spatial"], s.obsm["spatial_ref"], False),
                                                           s.obsm["spatial"]) - s.obsm["spatial_ref"], axis=1))}
            for n, s in enumerate(secs)]
    for name in c3.ALIGNERS:
        T = {}
        for _, e in ed[ed["aligner"] == name].iterrows():
            z = np.load(OUT / "edges" / f"{name}__{e['i']:03d}_{e['j']:03d}.npz")
            T[(e["i"], e["j"], "raw")] = (z["R_raw"], z["t_raw"])
            T[(e["i"], e["j"], "qc")] = (z["R_qc"], z["t_qc"])
            T[(e["i"], e["j"], "alt")] = (z["R_alt"], z["t_alt"])
        g = ed[ed["aligner"] == name]
        poses = {"chain_raw": chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "raw")] for i in range(N - 1)}),
                 "chain_qc": chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "qc")] for i in range(N - 1)})}
        e_raw = [(int(e.i), int(e.j), *T[(e.i, e.j, "raw")], 1.0) for e in g.itertuples()]
        e_qc = [(int(e.i), int(e.j), *T[(e.i, e.j, "qc")], weight(e.score_qc)) for e in g.itertuples()]
        e_qc += [(int(e.i), int(e.j), *T[(e.i, e.j, "alt")], weight(e.score_alt)) for e in g.itertuples()
                 if e.change == "gross_uncertain"]  # competing hypothesis for weakly supported large changes
        poses["graph_robust"] = solve_graph(N, anchor, G, e_raw, poses["chain_raw"])
        poses["graph_qc"] = solve_graph(N, anchor, G, e_qc, poses["chain_qc"])
        for n, s in enumerate(secs):
            for m in METHODS:
                x = c3.apply(poses[m][n], s.obsm["spatial"])
                rows[n][f"{name}|{m}"] = np.median(np.linalg.norm(x - s.obsm["spatial_ref"], axis=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sections.csv", index=False)

    L = [f"AlignQC {VERSION} pose graph, {DATASET}: {N} sections, edges k = 1..{K}; floor median {df.floor_um.median():.0f} um",
         "per-section median error (um): median | mean | sections > 500 um"]
    for name in c3.ALIGNERS:
        g = ed[ed["aligner"] == name]
        L.append(f"\n{c3.LABEL[name]}: {len(g)} edges, bad edges (> 500 um) raw {int((g.err_raw > 500).sum())}, "
                 f"after AlignQC {int((g.err_qc > 500).sum())}")
        for m in METHODS:
            e = df[f"{name}|{m}"]
            L.append(f"  {m:13s} {e.median():7.0f} | {e.mean():7.0f} | {int((e > 500).sum())}/{N}")
    text = "\n".join(L)
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(c3.ALIGNERS), figsize=(6 * len(c3.ALIGNERS), 4.5), sharey=True)
    for ax, name in zip(axes, c3.ALIGNERS):
        for m, st in zip(METHODS, ["-", "-", "--", "-"]):
            ax.plot(df["z_um"] / 1000, df[f"{name}|{m}"], st, marker="o", ms=3, label=m)
        ax.plot(df["z_um"] / 1000, df["floor_um"], ":", color="grey", label="rigid floor")
        ax.set_yscale("log")
        ax.set_title(c3.LABEL[name], fontsize=10)
        ax.set_xlabel("section position (mm)")
    axes[0].set_ylabel("median error of reconstructed section (um)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_graph.png", dpi=150)
    print("STEP 16 DONE", flush=True)
