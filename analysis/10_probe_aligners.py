"""Step 10 (probe): can more published aligners be installed next to the pinned stqc environment?

For each candidate, `pip install --dry-run` reports what pip would install or change, without
touching the environment. Output: results/10_probe/probe.txt
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "10_probe"
OUT.mkdir(parents=True, exist_ok=True)
PINNED = {"numpy", "scipy", "pandas", "anndata", "scanpy", "scikit-learn", "pot", "paste-bio", "paste2", "h5py"}
CANDIDATES = ["moscot", "STalign", "spateo-release", "SPACEL", "scSLAT", "gpsa", "STAligner", "torch"]
lines = [f"python {sys.version.split()[0]} at {sys.executable}"]
for pkg in CANDIDATES:
    rep = OUT / f"{pkg}.json"
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--report", str(rep), pkg],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        lines.append(f"\n{pkg}: NOT RESOLVABLE\n" + (r.stderr or r.stdout)[-1500:])
        continue
    inst = json.loads(rep.read_text(encoding="utf-8")).get("install", [])
    items = [(i["metadata"]["name"], i["metadata"]["version"]) for i in inst]
    touched = [f"{n}=={v}" for n, v in items if n.lower() in PINNED]
    size = sum(i.get("download_info", {}).get("archive_info", {}).get("size", 0) or 0 for i in inst)
    lines.append(f"\n{pkg}: would install {len(items)} packages"
                 + (f" (~{size / 1e6:.0f} MB)" if size else "")
                 + f"; changes pinned: {touched or 'none'}\n  " + ", ".join(f"{n}=={v}" for n, v in items))
    print(lines[-1], flush=True)
text = "\n".join(lines)
print(text, flush=True)
(OUT / "probe.txt").write_text(text + "\n", encoding="utf-8")
print("STEP 10 PROBE DONE", flush=True)
