"""PoiseST - label-free, per-spot evidence for an existing alignment of two ST slices.

After alignment every spot of slice B lies on top of some tissue of slice A.
Three annotation-free signals are computed for every B spot:

1. confidence (global check)
   fraction of random A locations whose expression profile matches the spot worse than
   the A profile directly underneath it. Low = little expression support relative to those locations.

2. shift_gain (local check, block matching)
   the small patch of B around the spot (its physical neighbours) is compared with A at
   the aligned position and at nearby offsets (100-1000 um, 12 directions). If the patch
   fits clearly better somewhere nearby, the spot is probably displaced; the best offset
   is returned as a suggested correction.

3. local_rank (local check, v0.2)
   the global check compares against random places on the whole slide, so a spot that is
   off by one cortical layer still beats white matter and scores high. The local check asks
   whether the aligned position is the best fit among positions 200-1000 um away.

4. pose audit (v0.3, pair level)
   the whole of slice B is tried at other global poses (rotations every 15 deg, with and
   without mirroring, each refined by a pattern search down to 1 deg / 25 um). Verdicts:
     - no better pose found, or a better-scoring pose exists (returned as a correction,
       labelled 'gross' (mirror, > 20 deg or > 500 um) or 'fine');
     - chirality unverifiable: the best mirrored pose fits about as well as the best unmirrored
       one (gap < 0.1), e.g. bilaterally symmetric coronal brain sections. Expression alone
       cannot tell left from right there; the correction then keeps the aligner's handedness and
       orientation has to come from the histology image or fiducials. self_symmetry reports how
       well B's own mirror image fits B (near 1 = symmetric tissue).

No annotations are used, so any aligner's output can be scored.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

__version__ = "0.6.1"


def _expression(X):
    """AnnData, DataFrame or array -> (dense float matrix, gene names or None)."""
    if hasattr(X, "X") and hasattr(X, "var_names"):  # AnnData
        M, g = X.X, np.asarray(X.var_names)
    elif hasattr(X, "columns"):  # pandas DataFrame
        M, g = X.to_numpy(), np.asarray(X.columns)
    else:
        M, g = X, None
    M = M.toarray() if sparse.issparse(M) else np.asarray(M)
    return M.astype(np.float64), g


def shared_embedding(A, B, native_a, native_b, n_pcs=30, smooth_um=150.0, seed=0):
    """Joint PCA of log-normalised expression of A and B (genes in common), then average each spot with its
    physical neighbours on its own slide (within `smooth_um`) to reduce noise.
    A, B: AnnData objects, DataFrames (spots x genes) or count arrays with the same gene order.
    Equivalent to scanpy normalize_total(1e4) + log1p on the inner-joined genes (tested), without the dependency."""
    Ma, ga = _expression(A)
    Mb, gb = _expression(B)
    if ga is not None and gb is not None:
        sb = set(gb)
        common = [g for g in ga if g in sb]
        ia, ib = {g: k for k, g in enumerate(ga)}, {g: k for k, g in enumerate(gb)}
        Ma, Mb = Ma[:, [ia[g] for g in common]], Mb[:, [ib[g] for g in common]]
    elif Ma.shape[1] != Mb.shape[1]:
        raise ValueError("expression matrices without gene names must have the same columns")
    if Ma.shape[1] == 0:
        raise ValueError("the two sections have no shared genes")
    M = np.vstack([Ma, Mb])
    M = np.log1p(M / np.maximum(M.sum(1, keepdims=True), 1e-12) * 1e4)
    M = (M - M.mean(0)) / (M.std(0) + 1e-8)
    n_components = min(n_pcs, *M.shape)
    Z = (np.zeros((len(M), n_components)) if not np.any(np.ptp(M, axis=0) > 1e-12)
         else PCA(n_components=n_components, svd_solver="full", random_state=seed).fit_transform(np.clip(M, -10, 10)))
    za, zb = Z[: len(Ma)], Z[len(Ma):]
    return _smooth(za, native_a, smooth_um), _smooth(zb, native_b, smooth_um)


def _neighbour_matrix(xy, radius):
    """Row-stochastic sparse matrix averaging each point over its neighbours within radius (incl. itself)."""
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    n = len(xy)
    r = np.r_[pairs[:, 0], pairs[:, 1], np.arange(n)]
    c = np.r_[pairs[:, 1], pairs[:, 0], np.arange(n)]
    W = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return W


def _smooth(z, xy, radius):
    W = _neighbour_matrix(xy, radius)
    return np.asarray(W @ z) / np.asarray(W.sum(1))


def _profiles(za, tree_a, positions, sigma, radius):
    """Gaussian-weighted A expression profile at arbitrary positions (NaN if no A tissue nearby)."""
    hits = cKDTree(positions).sparse_distance_matrix(tree_a, radius, output_type="ndarray")
    w = np.exp(-hits["v"] ** 2 / (2 * sigma ** 2))
    W = sparse.csr_matrix((w, (hits["i"], hits["j"])), shape=(len(positions), tree_a.n))
    s = np.asarray(W.sum(1)).ravel()
    out = np.full((len(positions), za.shape[1]), np.nan)
    ok = s > 0
    out[ok] = np.asarray(W[ok] @ za) / s[ok, None]
    return out


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _sim(ub, prof):
    s = (ub * _unit(np.nan_to_num(prof))).sum(1)
    s[np.isnan(prof[:, 0])] = np.nan
    return s


def spot_confidence(za, zb, xa, xb, native_b, sigma=100.0, radius=250.0, n_null=300, smooth_um=150.0,
                    patch_um=300.0, radii=(100, 200, 300, 450, 600, 800, 1000), n_dir=12, min_local_um=200.0,
                    seed=0):
    """Score B spots placed at aligned coordinates `xb` on top of A (`xa`). Returns a dict:
      similarity     cosine(B spot, A profile underneath)
      confidence     global check: percentile of `similarity` among random A locations (NaN off tissue)
      confidence_sm  confidence averaged over each spot's physical neighbours on B
      local_rank     local check: fraction of nearby positions (200-1000 um away) where the spot's
                     patch fits worse than at its aligned position (1 = locally best fit)
      local_z        (patch fit here - mean fit nearby) / sd of fit nearby
      shift_gain     how much better the patch fits at the best nearby offset (>= 0)
      best_offset    that offset (um): a suggested correction
      has_overlap    whether any A spot lies within `radius` um
    """
    rng = np.random.default_rng(seed)
    tree_a = cKDTree(xa)
    ub = _unit(zb)

    sim = _sim(ub, _profiles(za, tree_a, xb, sigma, radius))
    has = np.isfinite(sim)
    null_pos = xa[rng.choice(len(xa), size=min(n_null, len(xa)), replace=False)]
    null_sim = np.einsum("ik,jk->ij", ub, _unit(_profiles(za, tree_a, null_pos, sigma, radius)))
    conf = (null_sim < np.nan_to_num(sim, nan=np.inf)[:, None]).mean(1)
    conf[~has] = np.nan

    Ws = _neighbour_matrix(native_b, smooth_um)
    m = np.isfinite(conf)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf_sm = np.asarray(Ws @ np.where(m, conf, 0)).ravel() / np.asarray(Ws @ m.astype(float)).ravel()

    # ---- local check: block matching of each spot's patch against A at nearby offsets
    ang = np.linspace(0, 2 * np.pi, n_dir, endpoint=False)
    offsets = np.vstack([[0.0, 0.0]] + [[r * np.cos(a), r * np.sin(a)] for r in radii for a in ang])
    dist = np.linalg.norm(offsets, axis=1)
    Wp = _neighbour_matrix(native_b, patch_um)
    patch = np.empty((len(offsets), len(xb)))
    for k, off in enumerate(offsets):
        s = sim if k == 0 else _sim(ub, _profiles(za, tree_a, xb + off, sigma, radius))
        ok = np.isfinite(s)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.asarray(Wp @ ok.astype(float)).ravel() / np.asarray(Wp.sum(1)).ravel()
            patch[k] = np.asarray(Wp @ np.where(ok, s, 0)).ravel() / np.asarray(Wp @ ok.astype(float)).ravel()
        patch[k][frac < 0.8] = np.nan  # patch must lie mostly on A tissue
    filled = np.where(np.isnan(patch), -np.inf, patch)
    best = filled.argmax(0)
    gain = filled.max(0) - patch[0]
    gain[~np.isfinite(gain)] = np.nan
    gain = np.clip(gain, 0, None)

    far = patch[dist >= min_local_um]
    n_valid = np.isfinite(far).sum(0)
    local_mean, local_sd = np.full(len(xb), np.nan), np.full(len(xb), np.nan)
    observed = n_valid > 0
    local_mean[observed] = np.nanmean(far[:, observed], 0)
    local_sd[observed] = np.nanstd(far[:, observed], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        local_rank = (far < patch[0]).sum(0) / n_valid
        local_z = (patch[0] - local_mean) / (local_sd + 1e-6)
    bad = (n_valid < 10) | np.isnan(patch[0])
    local_rank[bad] = np.nan
    local_z[bad] = np.nan
    return {"similarity": sim, "confidence": conf, "confidence_sm": conf_sm, "local_rank": local_rank,
            "local_z": local_z, "shift_gain": gain, "best_offset": offsets[best], "has_overlap": has}


def _rot(x, deg, c):
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return np.einsum("...i,ji->...j", x - c, R) + c


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _pose_scorer(za, zb, xa, sigma, radius, n_null, rng):
    """Pose score for B at positions x: mean global confidence, spots off A's tissue count as 0."""
    tree_a = cKDTree(xa)
    ub = _unit(zb)
    null_pos = xa[rng.choice(len(xa), size=min(n_null, len(xa)), replace=False)]
    # Direct bounded cosine products avoid spurious BLAS float-status errors on Accelerate.
    null_sim = np.einsum("ik,jk->ij", ub, _unit(_profiles(za, tree_a, null_pos, sigma, radius)))

    def score(x, per_spot=False):
        s = _sim(ub, _profiles(za, tree_a, x, sigma, radius))
        conf = (null_sim < np.nan_to_num(s, nan=np.inf)[:, None]).mean(1)
        conf[np.isnan(s)] = 0.0
        return conf if per_spot else float(conf.mean())
    return score


def _pose_search(score, xb, mirror, angles, n_starts, steps, include_identity):
    """Best pose of one handedness: coarse rotations, then pattern search from the top starts."""
    c = xb.mean(0)
    cache = {}

    def f(p):
        key = (p[0], round(p[1] % 360.0, 3), round(p[2], 1), round(p[3], 1))
        if key not in cache:
            y = xb.copy()
            if p[0]:
                y[:, 0] = 2 * c[0] - y[:, 0]
            cache[key] = score(_rot(y, p[1], c) + np.array([p[2], p[3]]))
        return cache[key]

    def refine(p):
        s = f(p)
        for dd, du in steps:
            for _ in range(50):
                moves = [(p[0], p[1] + a, p[2] + b, p[3] + e) for a, b, e in
                         ((dd, 0, 0), (-dd, 0, 0), (0, du, 0), (0, -du, 0), (0, 0, du), (0, 0, -du))]
                sc_, q = max((f(q), q) for q in moves)
                if sc_ <= s + 1e-9:
                    break
                s, p = sc_, q
        return s, (p[0], float(_wrap(p[1])), float(p[2]), float(p[3]))

    coarse = sorted(((f((mirror, float(d), 0.0, 0.0)), float(d)) for d in angles), reverse=True)
    starts = [(mirror, d, 0.0, 0.0) for _, d in coarse[:n_starts]]
    if include_identity:
        starts.append((mirror, 0.0, 0.0, 0.0))
    return max(refine(p) for p in starts)


def place_pose(xb, pose):
    """Apply pose (mirror, deg, dx, dy) to B: optional mirror about the vertical line through B's
    centroid, rotation by deg about the centroid, then translation."""
    mirror, deg, dx, dy = pose
    c = xb.mean(0)
    y = xb.copy()
    if mirror:
        y[:, 0] = 2 * c[0] - y[:, 0]
    return _rot(y, deg, c) + np.array([dx, dy])


def _unassessable(xb, reason, self_symmetry):
    identity = (False, 0.0, 0.0, 0.0)
    out = {"verdict": "not assessable", "change": "none", "assessable": False,
           "reason": reason, "expression_informative": False,
           "chirality": "unverifiable", "best_pose": identity, "best_pose_xb": xb.copy(),
           "best_unmirrored_pose": identity, "best_mirrored_pose": (True, 0.0, 0.0, 0.0),
           "n_blocks": 0, "chirality_ci": (np.nan, np.nan), "improvement_ci": (np.nan, np.nan),
           "best_mirrored_improvement_ci": (np.nan, np.nan), "automatic_correction": False}
    for key in ("current_score", "best_unmirrored_score", "best_mirrored_score", "chirality_gap",
                "chirality_p", "improvement", "improvement_p", "unrestricted_improvement",
                "best_mirrored_improvement", "best_mirrored_improvement_p", "current_overlap",
                "best_unmirrored_overlap", "best_mirrored_overlap", "selected_overlap", "selected_score"):
        out[key] = np.nan
    if self_symmetry:
        out["self_symmetry"] = np.nan
    return out


def pose_audit(za, zb, xa, xb, angles=tuple(range(0, 360, 15)), n_starts=3,
               steps=((5, 100), (2, 50), (1, 25)), margin=0.02, chirality_margin=0.1, gross_margin=0.1,
               self_symmetry=True, sigma=100.0, radius=250.0, n_null=300, seed=0, block_um=500.0, n_boot=1000,
               min_pose_score=0.5, min_overlap=0.5):
    """Try slice B at other global poses around its centroid and compare their fit (v0.3.1).

    For each handedness (as aligned / mirrored): rotations every 15 deg, then a pattern search
    (5 deg/100 um -> 2 deg/50 um -> 1 deg/25 um) from the 3 best rotations and from the current pose.
    Chirality is called only if the two handedness families differ by >= chirality_margin;
    otherwise it is 'unverifiable' and the correction keeps the aligner's handedness.
    self_symmetry: best score of B's own mirror image laid on B, relative to B on itself
    (close to 1 = bilaterally symmetric tissue, so left/right cannot be read from expression).
    v0.4: a gross change (mirror, > 20 deg or > 500 um) is labelled 'gross' (apply automatically) only if it
    raises the score by >= gross_margin (0.1, the same effect size as for chirality); otherwise
    'gross_uncertain' (report, do not apply). Also adds uncertainty estimates: spatial block bootstrap (block_um squares of B,
    n_boot resamples) of the per-spot score differences, giving 95% intervals and one-sided p-values for
    the chirality gap and for the improvement of the best pose over the current one.
    Development safeguards: constant expression, degenerate geometry, insufficient
    overlap, and a best admissible score no better than the random-reference midpoint
    produce an abstention. The score and overlap cutoffs are explicit screening rules,
    not externally calibrated probabilities of correct registration. 'No better pose
    found' does not certify a placement. Bootstrap intervals describe the returned
    candidate at fixed poses; they do not account for the preceding pose search.
    """
    za, zb, xa, xb = (np.asarray(v, dtype=float) for v in (za, zb, xa, xb))
    if (za.ndim != 2 or zb.ndim != 2 or za.shape[1] != zb.shape[1] or za.shape[1] == 0
            or xa.shape != (len(za), 2) or xb.shape != (len(zb), 2)
            or not len(za) or not len(zb) or not all(np.isfinite(v).all() for v in (za, zb, xa, xb))):
        raise ValueError("finite embeddings and matching nonempty (n, 2) coordinates are required")
    if (n_null < 1 or n_boot < 1 or n_starts < 1 or len(angles) == 0
            or sigma <= 0 or radius <= 0 or block_um <= 0
            or not 0 <= min_pose_score <= 1 or not 0 <= min_overlap <= 1):
        raise ValueError("invalid search, bootstrap, neighbourhood or screening parameters")
    if any(np.linalg.matrix_rank(x - x.mean(0)) < 2 for x in (xa, xb)):
        return _unassessable(xb, "degenerate_geometry", self_symmetry)
    if any(np.max(np.ptp(_unit(z), axis=0)) <= 1e-8 for z in (za, zb)):
        return _unassessable(xb, "uninformative_expression", self_symmetry)
    rng = np.random.default_rng(seed)
    score = _pose_scorer(za, zb, xa, sigma, radius, n_null, rng)
    current = score(xb)
    s0, p0 = _pose_search(score, xb, False, angles, n_starts, steps, True)
    s1, p1 = _pose_search(score, xb, True, angles, n_starts, steps, False)
    gap = s0 - s1
    chirality = "unverifiable" if abs(gap) < chirality_margin else ("as aligned" if gap > 0 else "mirrored fits better")
    s_best, p_best = (s1, p1) if chirality == "mirrored fits better" else (s0, p0)
    if s_best > current + margin:
        verdict = "better pose found"
        gross = p_best[0] or abs(p_best[1]) > 20 or np.hypot(p_best[2], p_best[3]) > 500
        change = ("gross" if s_best - current >= gross_margin else "gross_uncertain") if gross else "fine"
    else:
        verdict, change, p_best = "no better pose found", "none", (False, 0.0, 0.0, 0.0)
    c_cur, c0, c1 = score(xb, True), score(place_pose(xb, p0), True), score(place_pose(xb, p1), True)
    tree = cKDTree(xa)
    overlap = lambda x: float(np.mean(tree.query(x)[0] <= radius))
    o_cur, o0, o1 = overlap(xb), overlap(place_pose(xb, p0)), overlap(place_pose(xb, p1))
    candidate_overlap = o1 if p_best[0] else o0
    reason = ("insufficient_overlap" if candidate_overlap < min_overlap or candidate_overlap == 0 else
              "insufficient_expression_support" if s_best <= min_pose_score else "")
    if reason:
        verdict, change, p_best = "not assessable", "none", (False, 0.0, 0.0, 0.0)
        chirality = "unverifiable"
    c_selected = c_cur if change == "none" else (c1 if p_best[0] else c0)
    _, bid = np.unique(np.floor((xb - xb.min(0)) / block_um).astype(int), axis=0, return_inverse=True)
    bid = bid.ravel()
    nbk = bid.max() + 1
    cnt = np.bincount(bid, minlength=nbk).astype(float)
    pick = np.random.default_rng(seed + 1).integers(0, nbk, (n_boot, nbk))

    def boot(d):
        sums = np.bincount(bid, d, nbk)
        return sums[pick].sum(1) / cnt[pick].sum(1)
    bg = boot(c0 - c1)
    bi = boot(c_selected - c_cur)
    bm = boot(c1 - c_cur)
    unc = {"n_blocks": int(nbk), "chirality_ci": tuple(np.percentile(bg, [2.5, 97.5])),
           "chirality_p": float(np.mean(bg <= 0) if gap > 0 else np.mean(bg >= 0)),
           "improvement": float(c_selected.mean()) - current,
           "improvement_ci": tuple(np.percentile(bi, [2.5, 97.5])),
           "improvement_p": float(np.mean(bi <= 0)), "unrestricted_improvement": max(s0, s1) - current,
           "best_mirrored_improvement": s1 - current,
           "best_mirrored_improvement_ci": tuple(np.percentile(bm, [2.5, 97.5])),
           "best_mirrored_improvement_p": float(np.mean(bm <= 0))}
    out = {**unc, "current_score": current, "best_unmirrored_score": s0, "best_unmirrored_pose": p0,
           "best_mirrored_score": s1, "best_mirrored_pose": p1, "chirality_gap": gap,
           "verdict": verdict, "change": change, "chirality": chirality, "best_pose": p_best,
           "best_pose_xb": place_pose(xb, p_best), "assessable": not bool(reason), "reason": reason,
           "expression_informative": True, "automatic_correction": change == "gross",
           "current_overlap": o_cur, "best_unmirrored_overlap": o0, "best_mirrored_overlap": o1,
           "selected_overlap": o_cur if change == "none" else (o1 if p_best[0] else o0),
           "selected_score": float(c_selected.mean())}
    if self_symmetry:
        self_score = _pose_scorer(zb, zb, xb, sigma, radius, n_null, rng)
        ident = self_score(xb)
        sm, _ = _pose_search(self_score, xb, True, angles, n_starts, steps, False)
        out["self_symmetry"] = sm / ident if ident > 0 else np.nan
    return out


def _handed(src, dst):
    cross = np.einsum("ni,nj->ij", src - src.mean(0), dst - dst.mean(0))
    U, _, Vt = np.linalg.svd(cross)
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


def audit(za, zb, xa, xb, native_b, mounting_prior=True, native_a=None, **kw):
    """pose_audit plus the optional serial-section mounting prior.

    Relative handedness of the two placements with respect to their native slides
    is observable without labels. When expression cannot verify left/right (chirality
    'unverifiable') and the placement is mirrored, the mirror is removed: B is placed at the best pose
    of the opposite handedness (sections are normally mounted the same way up). Returns the
    Pass native_a when A has also been transformed: the prior concerns the relative
    handedness of A and B, not the arbitrary handedness of their common frame. If
    native_a is omitted, A is assumed not to have been reflected. The prior is never
    applied to an uninformative or insufficiently overlapping mirrored candidate.
    """
    xa, xb = np.asarray(xa, dtype=float), np.asarray(xb, dtype=float)
    p = pose_audit(za, zb, xa, xb, **kw)
    p["expression_change"] = p["change"]
    p["expression_pose"] = p["best_pose"]
    p["expression_score"] = p["selected_score"]
    native_b = np.asarray(native_b, dtype=float)
    if native_b.shape != np.shape(xb) or not np.isfinite(native_b).all():
        raise ValueError("native_b must match xb and contain finite coordinates")
    if native_a is not None:
        native_a = np.asarray(native_a, dtype=float)
        if native_a.shape != np.shape(xa) or not np.isfinite(native_a).all():
            raise ValueError("native_a must match xa and contain finite coordinates")
    observable = all(np.linalg.matrix_rank(x - x.mean(0)) == 2 for x in (native_b, xb, xa))
    if native_a is not None:
        observable &= np.linalg.matrix_rank(native_a - native_a.mean(0)) == 2
    p["handedness_observable"] = bool(observable)
    p["reflected_input"] = bool(_handed(native_b, xb) != (_handed(native_a, xa) if native_a is not None else 1)) if observable else None
    p["mounting_prior_applied"] = False
    p["correction_source"] = "expression" if p["automatic_correction"] else "none"
    if (mounting_prior and p["chirality"] == "unverifiable" and p["reflected_input"]
            and p["expression_informative"]
            and p["best_mirrored_score"] > kw.get("min_pose_score", 0.5)
            and p["best_mirrored_overlap"] >= kw.get("min_overlap", 0.5)):
        pose = p["best_mirrored_pose"]
        p.update(best_pose=pose, best_pose_xb=place_pose(xb, pose), change="gross", verdict="mounting prior correction",
                 mounting_prior_applied=True, automatic_correction=True, correction_source="mounting_prior",
                 assessable=True, reason="", selected_score=p["best_mirrored_score"],
                 selected_overlap=p["best_mirrored_overlap"], improvement=p["best_mirrored_improvement"],
                 improvement_ci=p["best_mirrored_improvement_ci"], improvement_p=p["best_mirrored_improvement_p"])
    return p
