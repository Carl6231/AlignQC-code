"""Step 67: do the stack-level contrasts reported in the manuscript depend on the arbitrary origin of each section?

Descriptive; follows step 66, which showed that the frozen v0.6 stack solver returns different placements when the
native frame of each section is moved (the physical problem is unchanged). The manuscript does not report a single
solver result but contrasts between edge policies solved by the same solver: raw edges against corrected edges
(Fig. 4b, 4c) and uniform against confidence weights (Fig. 4d). Here each of the four policies that the stored edge
caches allow is solved in the frames as used, in 30 random frames (the same draws for every policy, uniform within
+-3,000 um per axis and section) and once in centred coordinates, and every contrast is tabulated: the value as used,
its range over the random frames, in how many frames its sign agrees with the sign as used, and its value with the
origin-independent centred solver. No aligner or audit is rerun and nothing is tuned.

Inputs are those of steps 65 and 66 (loader of commit b7e6585): Allen MERFISH and the Slide-seq brain from full bins
(they reproduce the stored step-26 tables), Zhuang-ABCA-2 / -4 recovered from 600 viewer bins per section (within
about 100 um of the stored tables per section), so the ABCA values 'as used' differ slightly from the manuscript.

    python analysis/67_origin_sensitivity_of_contrasts.py --data-root D:/lizhenhan/AlignQC \
        --loader ../AlignQC_cmp_antigravity/analysis/exploration/step0_gnc_pose_graph.py \
        --output results/67_origin_sensitivity_of_contrasts
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3  # noqa: E402
from alignqc.graph import chain, solve_graph, weight  # noqa: E402

POLICIES = (("raw_uniform", "raw", False), ("expression_uniform", "expression", False), ("combined_uniform", "combined", False),
            ("combined_weighted", "combined", True))
CONTRASTS = (("expression_uniform", "raw_uniform"), ("combined_uniform", "raw_uniform"), ("combined_weighted", "combined_uniform"))
METRICS = ("above_500", "mean_um", "median_um")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--loader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=30)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    spec = importlib.util.spec_from_file_location("stack_loader", args.loader.resolve())
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    rows = []
    for st in loader.load_cached_stacks(args.data_root):
        N, anchor = st["N"], st["anchor"]
        e = pd.read_csv(st["gdir"] / "edges.csv")
        e = e[e.aligner == st["aligner"]]
        tr = {}
        for r in e.itertuples():
            with np.load(st["gdir"] / "edges" / f"{st['aligner']}__{r.i:03d}_{r.j:03d}.npz") as z:
                tr[(r.i, r.j)] = {v: (z[f"R_{v}"], z[f"t_{v}"]) for v in ("raw", "expression", "combined")}
        rng = np.random.default_rng(66)  # the draws of step 66
        for draw in range(-1, args.draws):  # -1: the frames as they were used in the study
            s = np.zeros((N, 2)) if draw < 0 else rng.uniform(-3000.0, 3000.0, (N, 2))
            nat = [st["nat"][n] + s[n] for n in range(N)]
            G = (st["G"][0], st["G"][1] - s[anchor] @ st["G"][0].T)
            moved = {k: {v: (A, b + s[k[0]] - s[k[1]] @ A.T) for v, (A, b) in t.items()} for k, t in tr.items()}
            init = chain(N, anchor, G, {k: v["raw"] for k, v in moved.items() if k[1] == k[0] + 1})
            centroids = [x.mean(0) for x in nat]
            for policy, variant, weighted in POLICIES:
                edges = [(int(r.i), int(r.j), *moved[(r.i, r.j)][variant], weight(getattr(r, f"score_{variant}")) if weighted else 1.0)
                         for r in e.itertuples()]
                for solver in ("legacy", "centred") if draw < 1 else ("legacy",):
                    poses = solve_graph(N, anchor, G, edges, init, centroids=centroids if solver == "centred" else None)
                    dev = np.array([np.median(np.linalg.norm(c3.apply(poses[n], nat[n]) - st["ref"][n], axis=1)) for n in range(N)])
                    rows.append(dict(dataset=st["dataset"], fit=st["aligner"], n_sections=N, edge_policy=policy, solver=solver, draw=draw,
                                     median_um=float(np.median(dev)), mean_um=float(dev.mean()), above_500=int((dev > 500).sum())))
        print(st["dataset"], st["aligner"], "done", flush=True)
    D = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    D.round(2).to_csv(out / "draws.csv", index=False)
    table, lines = [], []
    for (ds, fit), g in D.groupby(["dataset", "fit"], sort=False):
        cen = g[g.solver == "centred"]
        for policy, _, _ in POLICIES:
            c = cen[cen.edge_policy == policy]
            if c.above_500.nunique() != 1 or np.ptp(c.mean_um) > 1e-6:
                lines.append(f"WARNING: centred solver not identical across frames: {ds} {fit} {policy}")
        for b, a in CONTRASTS:
            for metric in METRICS:
                def value(solver, draw):
                    q = g[(g.solver == solver) & (g.draw == draw)].set_index("edge_policy")[metric]
                    return float(q[b] - q[a])
                used = value("legacy", -1)
                rnd = np.array([value("legacy", d) for d in range(args.draws)])
                same = int((np.sign(rnd) == np.sign(used)).sum()) if used != 0 else int((rnd == 0).sum())
                table.append(dict(dataset=ds, fit=fit, n_sections=int(g.n_sections.iloc[0]), contrast=f"{b} minus {a}", metric=metric,
                                  as_used=round(used, 1), random_min=round(float(rnd.min()), 1), random_median=round(float(np.median(rnd)), 1),
                                  random_max=round(float(rnd.max()), 1), frames_with_the_sign_as_used=same, n_frames=len(rnd),
                                  centred=round(value("centred", -1), 1)))
    T = pd.DataFrame(table)
    T.to_csv(out / "contrasts.csv", index=False)
    level = (D[D.solver == "legacy"].assign(kind=lambda x: np.where(x.draw < 0, "as_used", "random"))
             .groupby(["dataset", "fit", "edge_policy", "kind"], sort=False)[["above_500", "mean_um", "median_um"]]
             .agg(["min", "median", "max"]).round(1))
    level.to_csv(out / "levels.csv")
    text = "\n".join(lines + ["Negative = the first policy of the contrast has the lower (better) value.", "", T.to_string(index=False)]) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
