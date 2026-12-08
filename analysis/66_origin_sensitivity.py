"""Step 66: how much does the frozen stack solver depend on where the origin of each section's native coordinates lies?

Descriptive; added after step 65, where centring changed the reconstruction of every stack (better for the Allen
brain, worse for the Slide-seq brain). The origin of a section's slide coordinates is arbitrary. Here every section's
native frame is moved by its own random offset (uniform within +-3,000 um per axis), the stored step-26 edges and the
anchor pose are rewritten for the moved frames (the same physical problem), and the frozen v0.6 solver is run again.
A solver that does not depend on the origin returns identical placements for every draw; the centred solver does
(checked here on the first draw).

    python analysis/66_origin_sensitivity.py --data-root D:/lizhenhan/AlignQC \
        --loader ../AlignQC_cmp_antigravity/analysis/exploration/step0_gnc_pose_graph.py --output results/66_origin_sensitivity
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
from poisest.graph import chain, solve_graph  # noqa: E402

POLICIES = (("expression_uniform", "expression"), ("combined_uniform", "combined"))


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
        if st["N"] < 10:
            continue
        N, anchor = st["N"], st["anchor"]
        e = pd.read_csv(st["gdir"] / "edges.csv")
        e = e[e.aligner == st["aligner"]]
        tr = {}
        for r in e.itertuples():
            with np.load(st["gdir"] / "edges" / f"{st['aligner']}__{r.i:03d}_{r.j:03d}.npz") as z:
                tr[(r.i, r.j)] = {v: (z[f"R_{v}"], z[f"t_{v}"]) for v in ("raw", "expression", "combined")}
        rng = np.random.default_rng(66)
        for draw in range(-1, args.draws):  # -1: the frames as they were used in the study
            s = np.zeros((N, 2)) if draw < 0 else rng.uniform(-3000.0, 3000.0, (N, 2))
            nat = [st["nat"][n] + s[n] for n in range(N)]
            G = (st["G"][0], st["G"][1] - s[anchor] @ st["G"][0].T)
            moved = {k: {v: (A, b + s[k[0]] - s[k[1]] @ A.T) for v, (A, b) in t.items()} for k, t in tr.items()}
            init = chain(N, anchor, G, {k: v["raw"] for k, v in moved.items() if k[1] == k[0] + 1})
            centroids = [x.mean(0) for x in nat]
            for policy, variant in POLICIES:
                edges = [(int(r.i), int(r.j), *moved[(r.i, r.j)][variant], 1.0) for r in e.itertuples()]
                for solver in ("legacy", "centred") if draw < 1 else ("legacy",):
                    poses = solve_graph(N, anchor, G, edges, init, centroids=centroids if solver == "centred" else None)
                    dev = np.array([np.median(np.linalg.norm(c3.apply(poses[n], nat[n]) - st["ref"][n], axis=1)) for n in range(N)])
                    rows.append(dict(dataset=st["dataset"], fit=st["aligner"], edge_policy=policy, solver=solver, draw=draw,
                                     median_um=float(np.median(dev)), mean_um=float(dev.mean()), above_500=int((dev > 500).sum()),
                                     above_1000=int((dev > 1000).sum())))
        print(st["dataset"], st["aligner"], "done", flush=True)
    D = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    D.round(2).to_csv(out / "draws.csv", index=False)
    table = []
    for (ds, fit, pol), g in D.groupby(["dataset", "fit", "edge_policy"], sort=False):
        used = g[(g.solver == "legacy") & (g.draw == -1)].iloc[0]
        cen = g[g.solver == "centred"]
        rnd = g[(g.solver == "legacy") & (g.draw >= 0)]
        table.append(dict(dataset=ds, fit=fit, edge_policy=pol, n_draws=len(rnd), above_500_as_used=int(used.above_500),
                          above_500_centred=int(cen.above_500.iloc[0]), centred_identical_across_frames=bool(cen.above_500.nunique() == 1 and np.ptp(cen.median_um) < 1e-6),
                          above_500_random_min=int(rnd.above_500.min()), above_500_random_median=float(rnd.above_500.median()),
                          above_500_random_max=int(rnd.above_500.max()), median_um_as_used=round(float(used.median_um), 1),
                          median_um_centred=round(float(cen.median_um.iloc[0]), 1), median_um_random_min=round(float(rnd.median_um.min()), 1),
                          median_um_random_median=round(float(rnd.median_um.median()), 1), median_um_random_max=round(float(rnd.median_um.max()), 1)))
    T = pd.DataFrame(table)
    T.to_csv(out / "summary.csv", index=False)
    text = T.to_string(index=False)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
