"""Step 11b: environments for CAST, STAligner and Spateo (step 53), separate from the pinned stqc environment.

These are the commands that produced the environments used on the Windows workstation (Python 3.11, CPU only);
exact versions are frozen in env/cast_lock.txt, env/spateo_lock.txt, env/staligner_lock.txt and
env/staligner_conda_explicit.txt. The extra steps are compatibility fixes that were needed there:
  cast       DGL 2.2.1 needs torchdata 0.7.1, pydantic and NumPy < 2 with torch 2.3.0
  spateo     spateo-release 1.1.1 needs statsmodels 0.14.x (0.15 removed an import it uses)
  staligner  annoy and hnswlib have no Windows wheels, so they come from conda-forge; torch 2.10.0 is the newest
             release with torch_sparse / torch_scatter Windows wheels; NumPy is reinstalled from PyPI because the
             conda-forge MKL build failed to load in this mixed environment

    python analysis/11b_setup_new_aligner_envs.py --root D:/lizhenhan/e --conda D:/miniconda3/Scripts/conda.exe
"""
import argparse
import subprocess
import sys
from pathlib import Path

CAST = "git+https://github.com/wanglab-broad/CAST.git"
STALIGNER = "git+https://github.com/zhoux85/STAligner.git"
PYG = "https://data.pyg.org/whl/torch-2.10.0+cpu.html"


def run(*command):
    print(">", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True)


def venv(root, name):
    py = root / name / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.exists():
        run(sys.executable, "-m", "venv", root / name)
    run(py, "-m", "pip", "install", "--upgrade", "pip")
    return py


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--conda", type=Path, required=True)
    args = parser.parse_args(argv)
    py = venv(args.root, "c")
    run(py, "-m", "pip", "install", "torch==2.3.0", "dgl==2.2.1", CAST)
    run(py, "-m", "pip", "install", "--no-deps", "torchdata==0.7.1")
    run(py, "-m", "pip", "install", "numpy<2", "pydantic", "pyyaml")
    run(py, "-c", "import os; os.environ['DGLBACKEND']='pytorch'; import CAST; print('CAST ok')")
    py = venv(args.root, "p")
    run(py, "-m", "pip", "install", "spateo-release", "anndata", "h5py", "statsmodels>=0.14.5,<0.15")
    run(py, "-c", "import spateo; print('spateo ok')")
    env = args.root / "a2"
    if not (env / "python.exe").exists() and not (env / "bin/python").exists():
        run(args.conda, "create", "-y", "-p", env, "-c", "conda-forge", "--override-channels", "python=3.11", "python-annoy", "hnswlib", "pip")
    py = env / ("python.exe" if sys.platform == "win32" else "bin/python")
    run(py, "-m", "pip", "install", "torch==2.10.0", "torch_geometric", "anndata", "h5py", "scanpy", "scikit-learn", STALIGNER)
    run(py, "-m", "pip", "install", "--only-binary=:all:", "torch_sparse", "torch_scatter", "-f", PYG)
    run(py, "-m", "pip", "install", "--force-reinstall", "--no-deps", "numpy==2.4.6")
    run(py, "-c", "import numpy as np, STAligner; np.linalg.svd(np.eye(3)); print('STAligner ok')")
    print("STEP 11B DONE", flush=True)


if __name__ == "__main__":
    main()
