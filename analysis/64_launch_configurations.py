"""Step 64, launcher: every configuration of docs/PLAN_branch_comparison.md on the same inputs, one process each.

Each process gets PYTHONPATH = <checkout>/src of the revision under test. Landmark and controlled cases are run by
analysis/exploration/compare_versions.py of the Codex checkout (commit 565aefe), unchanged; the DLPFC outputs and the
timing by analysis/64_branch_comparison.py of this checkout. The landmark utility expects
<landmark-root>/data/external_landmarks/eggplant/original/{mob,human-developmental-heart}/curated; where the data are
laid out differently, point --landmark-root at a folder of directory links instead of changing the utility.

    python analysis/64_launch_configurations.py --main D:/lizhenhan/AlignQC --codex D:/lizhenhan/AlignQC_cmp_codex \
        --revision <commit of this checkout> --dlpfc-root D:/lizhenhan --landmark-root <mirror> --slideseq-root D:/lizhenhan/AlignQC
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MINE = Path(__file__).resolve().parents[1]
OUT = MINE / "results" / "64_branch_comparison"


def run(job):
    name, cmd, env, log = job
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(name, "exit", code, flush=True)
    return code


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", type=Path, required=True, help="checkout of main (frozen v0.6)")
    p.add_argument("--codex", type=Path, required=True, help="checkout of codex/alignqc-feasibility at 565aefe")
    p.add_argument("--revision", required=True, help="commit of this checkout, written into the tables")
    p.add_argument("--dlpfc-root", type=Path, required=True)
    p.add_argument("--landmark-root", type=Path, required=True)
    p.add_argument("--slideseq-root", type=Path, required=True)
    p.add_argument("--processes", type=int, default=8)
    p.add_argument("--only", nargs="+", choices=["landmarks", "dlpfc", "speed"], default=["landmarks", "dlpfc", "speed"])
    a = p.parse_args(argv)
    hold, grid = {"hold_unverifiable_reflection": True}, {"grid_um": 25}
    protect, fft, both = {"protect_ambiguous_reflection": True}, {"fft_search": True}, {"bidirectional": True}
    configs = [("R0", "main (frozen v0.6)", "6a7f651", a.main, {}),
               ("C-default", "claude/verified-fixes", a.revision, MINE, {}), ("C-hold", "claude/verified-fixes", a.revision, MINE, hold),
               ("C-grid", "claude/verified-fixes", a.revision, MINE, grid), ("C-hold+grid", "claude/verified-fixes", a.revision, MINE, {**hold, **grid}),
               ("X-default", "codex/alignqc-feasibility", "565aefe", a.codex, {}), ("X-protect", "codex/alignqc-feasibility", "565aefe", a.codex, protect),
               ("X-fft", "codex/alignqc-feasibility", "565aefe", a.codex, fft), ("X-bidirectional", "codex/alignqc-feasibility", "565aefe", a.codex, both),
               ("X-all", "codex/alignqc-feasibility", "565aefe", a.codex, {**protect, **fft, **both})]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "configurations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "branch", "revision", "options"])
        w.writerows([label, branch, rev, json.dumps(opts)] for label, branch, rev, _, opts in configs)
    py, step = sys.executable, str(MINE / "analysis" / "64_branch_comparison.py")
    harness = str(a.codex / "analysis" / "exploration" / "compare_versions.py")
    jobs = []
    for label, _, rev, src, opts in configs:
        env = dict(os.environ, PYTHONPATH=str(src / "src"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        tail = ["--label", label, "--revision", rev, "--options", json.dumps(opts)]
        if "landmarks" in a.only:
            jobs.append((f"landmarks {label}", [py, harness, "run", "--data-root", str(a.landmark_root), "--output",
                                                str(OUT / "landmarks" / f"{label}.csv"), *tail], env, OUT / "logs" / f"landmarks_{label}.log"))
        if "dlpfc" in a.only:
            jobs.append((f"dlpfc {label}", [py, step, "dlpfc", "--data-root", str(a.dlpfc_root), "--output", str(OUT / "dlpfc" / f"{label}.csv"), *tail],
                         env, OUT / "logs" / f"dlpfc_{label}.log"))
    with ThreadPoolExecutor(a.processes) as pool:
        codes = list(pool.map(run, jobs))
    if "speed" in a.only:  # one after another; the frozen version first and again at the end to show the drift of the machine
        timed = [("R0", a.main, "6a7f651", {}, {}), ("X-default", a.codex, "565aefe", {}, {}), ("C-default", MINE, a.revision, {}, {}),
                 ("X-fft", a.codex, "565aefe", fft, {}), ("X-bidirectional", a.codex, "565aefe", both, {}),
                 ("X-all", a.codex, "565aefe", {**protect, **fft, **both}, {}), ("C-grid", MINE, a.revision, {"search_grid_um": 25}, grid),
                 ("R0-repeat", a.main, "6a7f651", {}, {})]
        for label, src, rev, aud, conf in timed:
            env = dict(os.environ, PYTHONPATH=str(src / "src"), OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
            codes.append(run((f"speed {label}", [py, step, "speed", "--data-root", str(a.slideseq_root), "--output", str(OUT / "speed" / f"{label}.csv"),
                                                 "--label", label, "--revision", rev, "--beads", "20000", "--audit-options", json.dumps(aud),
                                                 "--confidence-options", json.dumps(conf)], env, OUT / "logs" / f"speed_{label}.log")))
    print("ALL DONE; failures:", sum(c != 0 for c in codes), flush=True)


if __name__ == "__main__":
    main()
