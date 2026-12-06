"""Step 12: run further aligners on the DLPFC and Allen pairs, each in its own environment (step 11; SLAT: env s).

    python scripts/12_more_aligners.py [moscot] [stalign] [slat]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# short path on Windows: some wheels (orbax test data) exceed the 260-character path limit
ENV_ROOT = ROOT / "e" if sys.platform == "win32" else ROOT / "envs"
WORKER = ROOT / "scripts" / "workers" / "align_worker.py"
RUNS = [(e, m) for e, m in [("m", "moscot"), ("t", "stalign"), ("s", "slat")] if m in (sys.argv[1:] or ["moscot", "stalign"])]
codes = {}
for env, method in RUNS:
    py = ENV_ROOT / env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    for dataset in ("allen", "dlpfc"):
        print(f"\n===== {method} / {dataset} =====", flush=True)
        codes[(method, dataset)] = subprocess.run([str(py), "-u", str(WORKER), method, dataset], cwd=ROOT).returncode
print("\nexit codes:", codes, flush=True)
print("STEP 12 DONE", flush=True)
