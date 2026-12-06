"""Step 00: verify the analysis environment and run a tiny PASTE smoke test."""
import platform
import sys

import numpy as np

print("python", sys.version.split()[0], platform.platform())
for name in ["numpy", "scipy", "pandas", "anndata", "scanpy", "ot", "paste", "pyreadr", "sklearn", "matplotlib"]:
    mod = __import__(name)
    print(f"{name:12s} {getattr(mod, '__version__', 'ok')}")

import anndata as ad
import paste as pst

rng = np.random.default_rng(0)
n, g = 60, 30
coords = rng.uniform(0, 100, size=(n, 2))
expr = rng.poisson(5, size=(n, g)).astype(float) + 1
a = ad.AnnData(expr.copy(), obsm={"spatial": coords.copy()})
b = ad.AnnData(expr.copy(), obsm={"spatial": coords.copy()})
a.var_names = b.var_names = [f"g{i}" for i in range(g)]
a.obs_names = [f"a{i}" for i in range(n)]
b.obs_names = [f"b{i}" for i in range(n)]
pi = pst.pairwise_align(a, b, alpha=0.1, verbose=False)
diag = float(np.trace(pi) / pi.sum())
print(f"PASTE smoke test: mapping mass on identity = {diag:.3f}")
if not np.isclose(pi.sum(), 1.0, atol=1e-6):
    sys.exit("ENV CHECK FAILED: PASTE mapping does not sum to 1")
print("ENV CHECK PASSED")
