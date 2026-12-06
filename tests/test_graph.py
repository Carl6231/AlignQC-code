import unittest

import numpy as np

from alignqc.graph import angle, rot, solve_graph


def relative(P, i, j):
    Ri, ti = P[i]
    Rj, tj = P[j]
    return Ri.T @ Rj, (tj - ti) @ Ri


class PoseGraphTests(unittest.TestCase):
    def fixture(self, signs):
        rng = np.random.default_rng(42)
        P = {i: (rot(t) @ np.diag([h, 1.0]), rng.normal(size=2) * 700)
             for i, (h, t) in enumerate(zip(signs, rng.uniform(-3, 3, len(signs))))}
        edges = [(i, j, *relative(P, i, j), 1.0)
                 for j in range(1, len(P)) for i in range(max(0, j - 3), j)]
        init = {i: (np.eye(2), np.zeros(2)) for i in P}
        return P, edges, init

    def assert_poses(self, got, expected):
        for n in expected:
            np.testing.assert_allclose(got[n][0], expected[n][0], atol=1e-7)
            np.testing.assert_allclose(got[n][1], expected[n][1], atol=1e-5)

    def test_recovers_rotations_and_reflections_in_the_same_solver(self):
        for signs in ([1] * 7, [1, -1, -1, 1, -1, 1, 1], [-1, 1, -1, 1, 1, -1, 1]):
            with self.subTest(signs=signs):
                P, edges, init = self.fixture(signs)
                got, info = solve_graph(len(P), 3, P[3], edges, init, return_diagnostics=True)
                self.assert_poses(got, P)
                self.assertEqual(info["handedness"], signs)
                self.assertEqual(info["parity_inconsistent_edges"], [])

    def test_global_change_of_frame_preserves_solution(self):
        P, edges, init = self.fixture([1, -1, 1, -1, 1])
        R, t = rot(0.75) @ np.diag([-1.0, 1.0]), np.array([170.0, -430.0])
        transformed = {n: (R @ A, b @ R.T + t) for n, (A, b) in P.items()}
        got = solve_graph(len(P), 2, transformed[2], list(reversed(edges)), init)
        self.assert_poses(got, transformed)

    def test_inconsistent_low_weight_reflection_is_reported(self):
        P, edges, init = self.fixture([1, -1, 1, -1, 1])
        A, b = relative(P, 0, 4)
        edges.append((0, 4, A @ np.diag([-1.0, 1.0]), b, 0.01))
        got, info = solve_graph(len(P), 2, P[2], edges, init, return_diagnostics=True)
        self.assert_poses(got, P)
        self.assertEqual(info["parity_inconsistent_edges"], [len(edges) - 1])
        self.assertAlmostEqual(info["parity_inconsistent_weight"], 0.01)

    def test_reflection_cannot_be_silently_read_as_an_angle(self):
        for a in (0, 0.4, 1.7):
            with self.assertRaises(ValueError):
                angle(rot(a) @ np.diag([-1.0, 1.0]))

    def test_disconnected_graph_and_affine_edges_are_rejected(self):
        P, edges, init = self.fixture([1, -1, 1])
        with self.assertRaisesRegex(ValueError, "connected"):
            solve_graph(3, 0, P[0], edges[:1], init)
        i, j, A, b, w = edges[0]
        with self.assertRaisesRegex(ValueError, "orthogonal"):
            solve_graph(3, 0, P[0], [(i, j, A * 2, b, w)] + edges[1:], init)

    def test_single_section_keeps_its_anchor(self):
        P = {0: (rot(0.5) @ np.diag([-1.0, 1.0]), np.array([10.0, 20.0]))}
        self.assert_poses(solve_graph(1, 0, P[0], [], P), P)


if __name__ == "__main__":
    unittest.main()
