"""Robust 2D pose graphs with explicit reflection synchronization.

An edge maps section j into section i: x_i = x_j @ A.T + b.
Reflections are discrete variables; they cannot be converted to rotation angles.
The same solver is used for raw, prior-only and expression-corrected edges.
"""
import numpy as np


def angle(R):
    """Extract a proper rotation angle, rejecting reflections and affine maps."""
    R = np.asarray(R, dtype=float)
    if (R.shape != (2, 2) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(2), atol=1e-6, rtol=0)
            or np.linalg.det(R) < 0):
        raise ValueError("angle requires a proper orthogonal rotation, not a reflection")
    return np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])


def rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def chain(N, anchor, G, transforms):
    """Chain neighbour maps into an anchor frame, preserving reflections."""
    def compose(outer, inner):
        R, t = outer
        A, b = inner
        return R @ A, b @ R.T + t

    poses = {anchor: G}
    for j in range(anchor + 1, N):
        poses[j] = compose(poses[j - 1], transforms[(j - 1, j)])
    for i in range(anchor - 1, -1, -1):
        R, t = transforms[(i, i + 1)]
        poses[i] = compose(poses[i + 1], (R.T, -t @ R))
    return poses


def weight(score):
    """The original heuristic confidence weight, with its explicit nonzero floor."""
    return float(np.clip((score - 0.5) / 0.4, 0.05, 1.0) ** 2) if np.isfinite(score) else 0.05 ** 2


def _connected(N, edges):
    neighbours = [[] for _ in range(N)]
    for i, j, *_ in edges:
        neighbours[i].append(j)
        neighbours[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for j in neighbours[stack.pop()]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == N


def _handedness(N, anchor, anchor_sign, edges):
    """Spectral Z2 synchronization, with a connected spanning-tree fallback.

    This is an approximate discrete optimization, not a claim of global optimality.
    Edges inconsistent with the selected signs are reported and omitted.
    """
    signed = [(i, j, int(np.sign(np.linalg.det(A))), w) for i, j, A, _, w in edges]
    # A maximum-weight spanning tree supplies a connected, feasible assignment.
    tree = np.zeros(N, dtype=int)
    tree[anchor] = anchor_sign
    for _ in range(N - 1):
        candidates = [(w, i, j, s) for i, j, s, w in signed if bool(tree[i]) != bool(tree[j])]
        if not candidates:
            raise ValueError("pose graph must be connected to the anchor")
        _, i, j, s = max(candidates)
        if tree[i]:
            tree[j] = s * tree[i]
        else:
            tree[i] = s * tree[j]
    M = np.zeros((N, N))
    for i, j, s, w in signed:
        M[i, j] += w * s
        M[j, i] += w * s
    spectral = np.where(np.linalg.eigh(M)[1][:, -1] >= 0, 1, -1)
    spectral *= anchor_sign * spectral[anchor]
    candidates = [tree.copy(), spectral.copy()]
    for start in (tree, spectral):
        h = start.copy()
        for _ in range(50):
            changed = False
            for n in range(N):
                if n != anchor and h[n] * (M[n] @ h) < -1e-12:
                    h[n] *= -1
                    changed = True
            if not changed:
                break
        candidates.append(h)
    feasible = []
    for h in candidates:
        keep = [k for k, (i, j, s, _) in enumerate(signed) if h[j] == h[i] * s]
        if _connected(N, [edges[k] for k in keep]):
            feasible.append((sum(signed[k][3] for k in keep), h, keep))
    _, h, keep = max(feasible, key=lambda x: x[0])
    return h, keep


def _solve_proper_graph(N, anchor, G, edges, init, sig_rot, sig_t, iters):
    """Original spectral/Cauchy rotation and translation solver, on proper edges."""
    if N == 1:
        return {anchor: (G[0].copy(), G[1].copy())}
    M = np.zeros((N, N), dtype=complex)
    for i, j, A, b, w in edges:
        M[j, i] += w * np.exp(1j * angle(A))
        M[i, j] += w * np.exp(-1j * angle(A))
    th = np.angle(np.linalg.eigh(M)[1][:, -1])
    th = wrap(th - th[anchor] + angle(G[0]))
    free = [n for n in range(N) if n != anchor]
    col = {n: c for c, n in enumerate(free)}
    for _ in range(iters):
        H = np.zeros((len(free), len(free)))
        g = np.zeros(len(free))
        for i, j, A, b, w in edges:
            e = wrap(th[j] - th[i] - angle(A))
            W = w / (1 + (e / sig_rot) ** 2)
            for n, s in ((j, 1.0), (i, -1.0)):
                if n in col:
                    g[col[n]] += W * s * e
                    for m, s2 in ((j, 1.0), (i, -1.0)):
                        if m in col:
                            H[col[n], col[m]] += W * s * s2
        d = np.linalg.solve(H, -g)
        for n in free:
            th[n] += d[col[n]]
        if np.abs(d).max() < 1e-7:
            break
    t = np.array([init[n][1] for n in range(N)], dtype=float)
    t[anchor] = G[1]
    for it in range(iters):
        H = np.zeros((len(free), len(free)))
        rhs = np.zeros((len(free), 2))
        for i, j, A, b, w in edges:
            d_ij = b @ rot(th[i]).T
            W = w / (1 + (np.linalg.norm(t[j] - t[i] - d_ij) / sig_t) ** 2) if it else w
            if j in col:
                H[col[j], col[j]] += W
                rhs[col[j]] += W * (d_ij + (t[anchor] if i == anchor else 0))
            if i in col:
                H[col[i], col[i]] += W
                rhs[col[i]] -= W * (d_ij - (t[anchor] if j == anchor else 0))
            if i in col and j in col:
                H[col[i], col[j]] -= W
                H[col[j], col[i]] -= W
        new = np.linalg.solve(H, rhs)
        step = max(np.abs(new[col[n]] - t[n]).max() for n in free)
        for n in free:
            t[n] = new[col[n]]
        if step < 1e-3:
            break
    th[anchor] = angle(G[0])
    return {n: (rot(th[n]), t[n]) for n in range(N)}


def solve_graph(N, anchor, G, edges, init, sig_rot=np.deg2rad(10), sig_t=300.0,
                iters=50, return_diagnostics=False):
    """Fit an O(2) pose graph without silently projecting mirrors to rotations.

    Synchronize section handedness, solve a proper-rotation graph in the resulting
    local frames, then restore the handedness of each section. No expression,
    atlas coordinates (other than the shared anchor), or mounting prior is used.
    """
    if (not isinstance(N, (int, np.integer)) or not isinstance(anchor, (int, np.integer))
            or not isinstance(iters, (int, np.integer)) or N < 1 or not 0 <= anchor < N
            or not np.isfinite([sig_rot, sig_t]).all() or sig_rot <= 0 or sig_t <= 0 or iters < 1):
        raise ValueError("invalid graph size, anchor, scale or iteration count")
    G = tuple(np.asarray(v, dtype=float) for v in G)
    edges = list(edges)
    if any(int(i) != i or int(j) != j for i, j, *_ in edges):
        raise ValueError("edge endpoints must be integer section indices")
    edges = [(int(i), int(j), np.asarray(A, dtype=float), np.asarray(b, dtype=float), float(w))
             for i, j, A, b, w in edges]
    for R, t in [G] + [(A, b) for _, _, A, b, _ in edges]:
        if (R.shape != (2, 2) or t.shape != (2,) or not np.isfinite(R).all()
                or not np.isfinite(t).all()
                or not np.allclose(R.T @ R, np.eye(2), atol=1e-6, rtol=0)):
            raise ValueError("poses must be finite orthogonal 2D transforms")
    if any(not (0 <= i < N and 0 <= j < N) or i == j or not np.isfinite(w) or w <= 0
           for i, j, _, _, w in edges):
        raise ValueError("invalid edge endpoints or nonpositive/nonfinite weight")
    if not _connected(N, edges):
        raise ValueError("pose graph must be connected to the anchor")
    if set(init) != set(range(N)) or any(np.shape(init[n][1]) != (2,)
                                       or not np.isfinite(init[n][1]).all() for n in range(N)):
        raise ValueError("one finite initial translation is required per section")
    h, keep = _handedness(N, anchor, int(np.sign(np.linalg.det(G[0]))), edges)
    kept = set(keep)
    F = [np.diag([float(s), 1.0]) for s in h]
    proper = [(i, j, F[i] @ A @ F[j], b @ F[i], w)
              for k, (i, j, A, b, w) in enumerate(edges) if k in kept]
    P = _solve_proper_graph(N, anchor, (G[0] @ F[anchor], G[1]), proper, init,
                            sig_rot, sig_t, iters)
    poses = {n: (P[n][0] @ F[n], P[n][1]) for n in range(N)}
    diagnostics = {"handedness": h.tolist(), "n_edges": len(edges), "n_edges_used": len(keep),
                   "parity_inconsistent_edges": sorted(set(range(len(edges))) - kept),
                   "parity_inconsistent_weight": sum(e[4] for k, e in enumerate(edges) if k not in kept)}
    return (poses, diagnostics) if return_diagnostics else poses
