"""Step 11: separate Python environments for further aligners, so the pinned stqc environment is untouched.

m: moscot 0.5.2 (JAX, CPU)
t: torch 2.15.0 (default PyPI wheel, used on CPU) + STalign (GitHub main; pure-torch fallback if the C++ engine cannot compile)
Each is a venv built from the running Python 3.11 (Windows: e/<name>; Linux server: envs/<name>,
run there with PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple);
exact versions are frozen to env/<name>_lock.txt.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# short path on Windows: some wheels (orbax test data) exceed the 260-character path limit
ENV_ROOT = ROOT / "e" if sys.platform == "win32" else ROOT / "envs"
ENVS = {
    "m": ["moscot==0.5.2", "anndata", "h5py"],
    "t": ["torch==2.15.0", "anndata", "h5py", "matplotlib", "pynrrd", "requests",
                "https://github.com/JEFworks-Lab/STalign/archive/refs/heads/main.zip"],
}
CHECK = {"m": "import moscot, jax; print('moscot', moscot.__version__, 'jax', jax.__version__)",
         "t": "import torch, STalign; from STalign import STalign as S; print('torch', torch.__version__, "
                    "'STalign ok', hasattr(S, 'LDDMM'))"}


def run(cmd, tries=1, timeout=None):
    for k in range(tries):
        print(">", " ".join(cmd), flush=True)
        try:
            subprocess.run(cmd, check=True, timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            print(f"  timed out after {timeout} s (attempt {k + 1}/{tries})", flush=True)
    raise SystemExit(f"failed: {' '.join(cmd)}")


for name, pkgs in ENVS.items():
    env = ENV_ROOT / name
    py = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.exists():
        run([sys.executable, "-m", "venv", str(env)])
    run([str(py), "-m", "pip", "install", "--progress-bar", "off", "--upgrade", "pip"])
    run([str(py), "-m", "pip", "install", "--progress-bar", "off", *pkgs], tries=3, timeout=1800)
    run([str(py), "-c", CHECK[name]])
    lock = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    (ROOT / "env" / f"{name}_lock.txt").write_text(lock, encoding="utf-8")
    print(f"{name}: ready ({len(lock.splitlines())} packages)", flush=True)
print("STEP 11 DONE", flush=True)
