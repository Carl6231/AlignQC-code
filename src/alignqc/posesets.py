"""Conformal pose sets: a calibrated set of plausible global poses instead of a single answer.

For an aligned pair, `pose_candidates` searches both handedness families and returns the distinct local
optima found by a finite multistart search. Near-identity poses share a current-pose cluster; the exact input
is inserted if that cluster is absent. A pose set keeps the candidates whose score is within
a threshold q of the best one. q is calibrated with split conformal prediction on alignments with known truth:
for each calibration alignment the nonconformity is the score gap between the best candidate and the candidate
closest to the truth, and q is the ceil((n + 1)(1 - alpha))-th smallest gap. If test alignments are
exchangeable with the calibration alignments, the set contains the truth-closest candidate with probability
>= 1 - alpha. Decisions follow from the set: one member at the current pose -> keep; one member elsewhere ->
correct; several members -> ambiguous. These labels describe the candidate set, not anatomical correctness
or automatic-move authorization. The high-level API's corrected_xb follows its separate v0.6 policy.

The guarantee is marginal and needs exchangeability. Repeated aligners and shared sections do not become
independent biological samples after a random row split. The shipped thresholds are exploratory estimates
from development data, not validated guarantees for new animals or platforms.
"""
import numpy as np
from scipy.spatial import cKDTree

from .core import _pose_scorer, _profiles, _rot, _sim, _unit, _wrap, place_pose


def raw_scorer(za, zb, xa, sigma=100.0, radius=250.0):
    """Pose score without the random-placement reference: mean cosine similarity, off-tissue spots count 0."""
    tree, ub = cKDTree(xa), _unit(zb)

    def score(x):
        return float(np.nan_to_num(_sim(ub, _profiles(za, tree, x, sigma, radius)), nan=0.0).mean())
    return score


def _same(p, q, deg_tol, shift_tol):
    return (p[0] == q[0] and abs(_wrap(p[1] - q[1])) < deg_tol
            and np.hypot(p[2] - q[2], p[3] - q[3]) < shift_tol)


def pose_candidates(za, zb, xa, xb, scorer="reference", angles=tuple(range(0, 360, 15)), n_starts=4,
                    steps=((5, 100), (2, 50), (1, 25)), sigma=100.0, radius=250.0, n_null=300, seed=0,
                    deg_tol=15.0, shift_tol=300.0):
    """Distinct local optima of the pose score over rotation, translation and handedness.

    scorer: 'reference' (AlignQC: percentile against random placements) or 'raw' (plain similarity).
    Returns a list of dicts {pose, score, is_current}, best first. pose = (mirror, deg, dx, dy) as in place_pose.
    A near-identity representative counts as current (same handedness, <15 degrees, <300 units by default).
    The exact identity pose is inserted only if no such current-pose cluster was found."""
    za, zb, xa, xb = (np.asarray(v, float) for v in (za, zb, xa, xb))
    score = (_pose_scorer(za, zb, xa, sigma, radius, n_null, np.random.default_rng(seed)) if scorer == "reference"
             else raw_scorer(za, zb, xa, sigma, radius))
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
        return s, (bool(p[0]), float(_wrap(p[1])), float(p[2]), float(p[3]))

    found = [(f((False, 0.0, 0.0, 0.0)), (False, 0.0, 0.0, 0.0))]
    found.append(refine((False, 0.0, 0.0, 0.0)))
    for mirror in (False, True):
        prof = np.array([f((mirror, float(d), 0.0, 0.0)) for d in angles])
        peaks = [k for k in range(len(angles)) if prof[k] >= prof[k - 1] and prof[k] >= prof[(k + 1) % len(angles)]]
        for k in sorted(peaks, key=lambda k: -prof[k])[:n_starts]:
            found.append(refine((mirror, float(angles[k]), 0.0, 0.0)))
    found.sort(key=lambda t: -t[0])
    out = []
    for s, p in found:
        if not any(_same(p, o["pose"], deg_tol, shift_tol) for o in out):
            out.append({"pose": p, "score": float(s)})
    ident = (False, 0.0, 0.0, 0.0)
    for o in out:
        o["is_current"] = _same(o["pose"], ident, deg_tol, shift_tol)
    if not any(o["is_current"] for o in out):  # keep the current placement as an explicit option
        out.append({"pose": ident, "score": float(found[0][0] if found[0][1] == ident else f(ident)), "is_current": True})
        out.sort(key=lambda o: -o["score"])
    return out


def conformal_threshold(nonconformity, alpha=0.1):
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score (inf if n is too small)."""
    v = np.sort(np.asarray(nonconformity, float))
    k = int(np.ceil((len(v) + 1) * (1 - alpha)))
    return float(v[k - 1]) if 1 <= k <= len(v) else float("inf")


def pose_set(candidates, q):
    """Candidates whose score is within q of the best, and the resulting decision."""
    best = max(o["score"] for o in candidates)
    members = [o for o in candidates if best - o["score"] <= q + 1e-12]
    if len(members) == 1:
        decision = "keep" if members[0]["is_current"] else "correct"
    else:
        decision = "ambiguous"
    return members, decision


def apply_decision(xb, members, decision):
    """Coordinates after a pose-set decision: moved only for 'correct'."""
    return place_pose(np.asarray(xb, float), members[0]["pose"]) if decision == "correct" else np.asarray(xb, float).copy()


def risk_controlled_margin(gains, harmful, alpha=0.01, grid=None):
    """Conformal risk control (Angelopoulos et al. 2024) for automatic correction.

    A correction is applied when the best candidate is not the current pose and its score gain over the current
    pose is >= margin. For calibration alignments, gains[i] is that gain (or -inf if the best pose is the current
    one) and harmful[i] says whether applying the move would worsen the alignment. The loss of alignment i at
    margin m is 1[gains[i] >= m and harmful[i]], which is non-increasing in m and bounded by 1. The returned
    margin is the smallest m with (sum of losses + 1) / (n + 1) <= alpha, which guarantees that the expected
    fraction of all evaluated exchangeable new alignments that receive a harmful move is at most alpha.
    This does not control the error fraction conditional on accepting a move. Empirical dependent-row
    splits do not establish exchangeability for new animals or platforms.
    """
    g = np.asarray(gains, float)
    h = np.asarray(harmful, bool)
    n = len(g)
    if grid is None:
        grid = np.unique(np.r_[0.0, g[np.isfinite(g)], np.inf])
    for m in np.sort(grid):
        if ((np.sum((g >= m) & h) + 1.0) / (n + 1.0)) <= alpha:
            return float(m)
    return float("inf")


# Calibrated on 1,317 real alignments with truth (DLPFC, Allen pairs, Allen / Zhuang graph edges; six aligners),
# analysis step 39. Pose-set thresholds at alpha = 0.1 per label-free tissue-symmetry bin (Mondrian conformal);
# risk-controlled correction margins for an expected harmful-correction rate alpha. Under dataset shift the
# guarantees are not established (archived dataset-held-out harm rates 0-3% at alpha = 1%); recalibrate on your own
# data with conformal_threshold / risk_controlled_margin when truth is available.
CALIBRATED_Q = {"<0.8": 0.0, "0.8-0.9": 0.0053, ">=0.9": 0.024}
CRC_MARGIN = {0.01: 0.0872, 0.02: 0.068, 0.05: 0.0273}


def q_for_symmetry(self_symmetry, table=None):
    """Calibrated pose-set threshold for a pair with the given self_symmetry (from audit)."""
    t = table or CALIBRATED_Q
    if self_symmetry is None or not np.isfinite(self_symmetry):
        return t[">=0.9"]  # unknown symmetry: the most conservative (largest) threshold
    return t["<0.8"] if self_symmetry < 0.8 else t["0.8-0.9"] if self_symmetry < 0.9 else t[">=0.9"]
