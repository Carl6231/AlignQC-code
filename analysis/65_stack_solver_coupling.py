"""Step 65: stack solver in centred coordinates, with and without rotation-coupled translation weights.

Design and reading were fixed beforehand (docs/PLAN_branch_comparison.md, second addendum). No aligner or audit is
rerun: the stored step-26 edges of each stack are solved again with

  legacy    solve_graph with default arguments (frozen v0.6)
  centred   centroids=...                          (the centring of explore/antigravity-step0-gnc, b7e6585)
  coupled   centroids=..., couple_rotation=True    (this branch)

The stacks are loaded with the loader of commit b7e6585 (--loader), so every solver sees the inputs that branch used:
Allen MERFISH from the tracked full-bin cache, Zhuang-ABCA-2 / -4 recovered from 600 viewer bins per section, and the
Slide-seq brain from the full 100-um bins under --data-root. Checks: 'legacy' must equal the stored step-26 section
deviations where the inputs are exact, and 'centred' must equal that branch's own 'legacy_centered' rows (--theirs).

    python analysis/65_stack_solver_coupling.py --data-root D:/lizhenhan/AlignQC \
        --loader ../AlignQC_cmp_antigravity/analysis/exploration/step0_gnc_pose_graph.py \
        --theirs results/64_branch_comparison/stack_solver_b7e6585/sections_detail.csv \
        --output results/65_stack_solver_coupling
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
from poisest.graph import chain, solve_graph, weight  # noqa: E402

SOLVERS = {"legacy": {}, "centred": dict(centred=True), "coupled": dict(centred=True, couple_rotation=True)}
POLICIES = (("raw_uniform", "raw", False), ("expression_uniform", "expression", False), ("combined_uniform", "combined", False),
            ("combined_weighted", "combined", True))
PRIMARY = ("expression_uniform", "combined_uniform")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--loader", type=Path, required=True)
    parser.add_argument("--theirs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    spec = importlib.util.spec_from_file_location("stack_loader", args.loader.resolve())
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)  # alignqc is already imported from this branch; the loader reuses it
    rows = []
    for st in loader.load_cached_stacks(args.data_root):
        e = pd.read_csv(st["gdir"] / "edges.csv")
        e = e[e.aligner == st["aligner"]]
        tr = {}
        for r in e.itertuples():
            with np.load(st["gdir"] / "edges" / f"{st['aligner']}__{r.i:03d}_{r.j:03d}.npz") as z:
                tr[(r.i, r.j)] = {v: (z[f"R_{v}"], z[f"t_{v}"]) for v in ("raw", "expression", "combined")}
        init = chain(st["N"], st["anchor"], st["G"], {k: v["raw"] for k, v in tr.items() if k[1] == k[0] + 1})
        centroids = [x.mean(0) for x in st["nat"]]
        for policy, variant, weighted in POLICIES:
            edges = [(int(r.i), int(r.j), *tr[(r.i, r.j)][variant], weight(getattr(r, f"score_{variant}")) if weighted else 1.0)
                     for r in e.itertuples()]
            for name, cfg in SOLVERS.items():
                poses = solve_graph(st["N"], st["anchor"], st["G"], edges, init, centroids=centroids if cfg.get("centred") else None,
                                    couple_rotation=cfg.get("couple_rotation", False))
                for i in range(st["N"]):
                    dev = float(np.median(np.linalg.norm(c3.apply(poses[i], st["nat"][i]) - st["ref"][i], axis=1)))
                    rows.append(dict(dataset=st["dataset"], aligner=st["aligner"], coord_source=st["coord_source"], edge_policy=policy,
                                     solver=name, idx=i, deviation_um=dev))
    D = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    D.round(3).to_csv(out / "sections_detail.csv", index=False)
    lines = []
    theirs = pd.read_csv(args.theirs).replace({"solver": {"legacy_centered": "centred"}})
    m = D.merge(theirs, on=["dataset", "aligner", "edge_policy", "solver", "idx"], suffixes=("", "_b7e6585"))
    for name, g in m.groupby("solver"):
        lines.append(f"check: '{name}' against the rows of b7e6585: {len(g)} sections, largest difference {np.abs(g.deviation_um - g.deviation_um_b7e6585).max():.3f} um")
    floors = {}
    for ds, folder in (("Slideseq-Macosko", "26_ablation_Slideseq-Macosko_v0.6"), ("AllenMERFISH", "26_ablation_AllenMERFISH_v0.6_fgw"),
                       ("Zhuang-ABCA-2", "26_ablation_Zhuang-ABCA-2_v0.6"), ("Zhuang-ABCA-4", "26_ablation_Zhuang-ABCA-4_v0.6")):
        s = pd.read_csv(ROOT / "results" / folder / "sections.csv")
        floors[ds] = s[s.policy.eq("raw_uniform")].drop_duplicates("idx").sort_values("idx").rigid_floor_um.to_numpy()
        for (alg, pol), g in s[s.policy.isin([p[0] for p in POLICIES])].groupby(["aligner", "policy"]):
            mine = D[(D.dataset == ds) & (D.aligner == alg) & (D.edge_policy == pol) & (D.solver == "legacy")].sort_values("idx").deviation_um.to_numpy()
            if len(mine) == len(g):
                lines.append(f"check: legacy against stored step 26, {ds} {alg} {pol}: largest section difference "
                             f"{np.abs(mine - g.sort_values('idx').reference_deviation_um.to_numpy()).max():.2f} um")
    rng = np.random.default_rng(0)
    table = []
    for (ds, alg, pol), g in D.groupby(["dataset", "aligner", "edge_policy"], sort=False):
        base = g[g.solver.eq("legacy")].sort_values("idx").deviation_um.to_numpy()
        for name in SOLVERS:
            x = g[g.solver.eq(name)].sort_values("idx").deviation_um.to_numpy()
            diff = x - base
            boot = np.median(diff[rng.integers(0, len(diff), (5000, len(diff)))], axis=1)
            table.append(dict(dataset=ds, fit=alg, edge_policy=pol, solver=name, n=len(x), median_um=round(float(np.median(x)), 1),
                              mean_um=round(float(x.mean()), 1), above_500=int((x > 500).sum()), above_1000=int((x > 1000).sum()),
                              better_by_50=int((diff < -50).sum()), worse_by_50=int((diff > 50).sum()),
                              paired_median_um=round(float(np.median(diff)), 1), paired_lo=round(float(np.quantile(boot, .025)), 1),
                              paired_hi=round(float(np.quantile(boot, .975)), 1),
                              median_above_floor_um=round(float(np.median(x - floors[ds])), 1), above_floor_by_500=int((x - floors[ds] > 500).sum())))
    T = pd.DataFrame(table)
    T.to_csv(out / "summary.csv", index=False)
    for name in ("centred", "coupled"):
        cells = T[T.dataset.eq("Slideseq-Macosko") & T.edge_policy.isin(PRIMARY)]
        a = cells[cells.solver.eq(name)].reset_index(drop=True)
        b = cells[cells.solver.eq("legacy")].reset_index(drop=True)
        up, down = int((a.above_500 > b.above_500).sum()), int((a.above_500 < b.above_500).sum())
        neg, pos = int((a.paired_median_um < 0).sum()), int((a.paired_median_um > 0).sum())
        reading = ("supported" if up == 0 and down >= 2 and neg >= 3 else "contradicted" if up >= 2 or pos >= 3 else "mixed")
        lines.append(f"reading, Slide-seq brain, {name} against legacy: sections above 500 um up in {up} and down in {down} of 4 cells; "
                     f"median paired difference below zero in {neg}, above zero in {pos} -> {reading}")
    text = "\n".join(lines) + "\n\n" + T.to_string(index=False) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
