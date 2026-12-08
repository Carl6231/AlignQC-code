"""Small synthetic serial sections with known truth, for tests and the tutorial (no downloads needed)."""
import numpy as np


def _field(xy, rng, n_waves=4, scale=1500.0):
    """Smooth random spatial pattern (sum of random plane waves) evaluated at xy."""
    k = rng.normal(0, 1.0 / scale, (n_waves, 2))
    ph = rng.uniform(0, 2 * np.pi, n_waves)
    return np.sin(xy @ k.T + ph).sum(1)


def tissue(rng, size=(3000.0, 2200.0), spacing=100.0):
    """An asymmetric tissue outline (rounded blob with a notch) on a hexagonal-ish grid, in um."""
    xs = np.arange(0, size[0], spacing)
    ys = np.arange(0, size[1], spacing * 0.866)
    X, Y = np.meshgrid(xs, ys)
    X = X + (np.arange(len(ys))[:, None] % 2) * spacing / 2
    xy = np.c_[X.ravel(), Y.ravel()]
    c = np.array(size) / 2
    r = np.hypot((xy[:, 0] - c[0]) / (size[0] / 2), (xy[:, 1] - c[1]) / (size[1] / 2))
    keep = r < 1.0
    notch = (xy[:, 0] > c[0] + size[0] * 0.15) & (xy[:, 1] > c[1] + size[1] * 0.1)  # breaks left/right symmetry
    return xy[keep & ~notch]


def rigid(xy, deg, shift, mirror=False, center=None):
    c = xy.mean(0) if center is None else center
    y = xy - c
    if mirror:
        y[:, 0] = -y[:, 0]
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return y @ R.T + c + np.asarray(shift, float)


def make_pair(n_genes=60, seed=0, depth=8.0):
    """Two adjacent sections cut from one synthetic tissue block.

    Returns a dict with
      counts_a, counts_b   Poisson counts (spots x genes)
      genes                gene names
      native_a, native_b   slide coordinates (B is mounted with its own rotation and offset)
      truth_b              B's true coordinates in A's slide frame (the perfect alignment)
    Each gene follows a smooth spatial pattern shared by both sections; B samples slightly different
    positions (a neighbouring section) and is mounted with a random proper rigid pose.
    """
    rng = np.random.default_rng(seed)
    base_a = tissue(rng)
    base_b = base_a + rng.normal(0, 25, base_a.shape)  # neighbouring section: nearly the same layout
    keep_b = rng.random(len(base_b)) > 0.05
    base_b = base_b[keep_b]
    fields = [(_field, np.random.default_rng(seed * 1000 + g)) for g in range(n_genes)]

    def counts(xy):
        lam = np.empty((len(xy), n_genes))
        for g, (f, r) in enumerate(fields):
            lam[:, g] = np.exp(0.9 * f(xy, np.random.default_rng(seed * 1000 + g)) / 2)
        lam *= depth
        return rng.poisson(lam)
    ca, cb = counts(base_a), counts(base_b)
    native_b = rigid(base_b, rng.uniform(0, 360), rng.uniform(-3000, 3000, 2))
    return {"counts_a": ca, "counts_b": cb, "genes": np.array([f"gene{g}" for g in range(n_genes)]),
            "native_a": base_a, "native_b": native_b, "truth_b": base_b}


def as_anndata(pair):
    """The two sections as AnnData objects (requires anndata)."""
    import anndata as ad
    import pandas as pd
    out = []
    for c, xy, tag in ((pair["counts_a"], pair["native_a"], "a"), (pair["counts_b"], pair["native_b"], "b")):
        a = ad.AnnData(X=c.astype(np.float32), var=pd.DataFrame(index=pair["genes"]))
        a.obs_names = [f"{tag}{i}" for i in range(len(c))]
        a.obsm["spatial"] = xy
        out.append(a)
    return out
