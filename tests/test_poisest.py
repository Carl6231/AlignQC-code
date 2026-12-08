import numpy as np
import pytest

import poisest
from poisest.synthetic import make_pair, rigid


@pytest.fixture(scope="module")
def pair():
    return make_pair(seed=0)


def run(p, xb):
    return poisest.check_pair(p["counts_a"], p["counts_b"], p["native_a"], xb,
                              native_a=p["native_a"], native_b=p["native_b"])


def err(x, p):
    return float(np.median(np.linalg.norm(x - p["truth_b"], axis=1)))


def test_correct_alignment_is_kept(pair):
    r = run(pair, pair["truth_b"])
    assert r.pair_score > 0.85
    assert r.change in ("none", "fine")
    assert not r.apply_correction
    assert np.allclose(r.corrected_xb, pair["truth_b"])


@pytest.mark.parametrize("move", [dict(deg=180, shift=(0, 0)), dict(deg=0, shift=(0, 0), mirror=True),
                                  dict(deg=60, shift=(400, -300))])
def test_gross_error_is_flagged_and_corrected(pair, move):
    bad = rigid(pair["truth_b"], **move)
    r = run(pair, bad)
    good = run(pair, pair["truth_b"])
    assert r.pair_score < good.pair_score - 0.2
    assert r.apply_correction and r.change == "gross"
    assert err(r.corrected_xb, pair) < 100 < err(bad, pair)


def test_mirror_is_detected(pair):
    r = run(pair, rigid(pair["truth_b"], 0, (0, 0), mirror=True))
    assert r.chirality == "mirrored fits better"


def test_units_are_handled(pair):
    """Same answer when all coordinates are given in other units (pixels at 0.5 um / px)."""
    k = 2.0
    bad = rigid(pair["truth_b"], 180, (0, 0))
    r = poisest.check_pair(pair["counts_a"], pair["counts_b"], pair["native_a"] * k, bad * k,
                           native_a=pair["native_a"] * k, native_b=pair["native_b"] * k)
    assert r.apply_correction
    assert err(r.corrected_xb / k, pair) < 100


def test_spot_table(pair):
    r = run(pair, pair["truth_b"])
    assert len(r.spots) == len(pair["truth_b"])
    assert {"confidence", "local_rank", "suggested_dx", "suggested_dy"} <= set(r.spots.columns)
    assert np.nanmedian(r.spots["confidence"]) > 0.8


def test_series(pair):
    pytest.importorskip("anndata")
    from poisest.synthetic import as_anndata
    A, B = as_anndata(pair)
    tab, reps = poisest.check_series([A, B], [pair["native_a"], pair["truth_b"]])
    assert len(tab) == 1 and tab.pair_score[0] > 0.85


def test_embedding_matches_scanpy(pair):
    """The dependency-free embedding reproduces the scanpy-based one used in the manuscript."""
    sc = pytest.importorskip("scanpy")
    ad = pytest.importorskip("anndata")
    from sklearn.decomposition import PCA
    from poisest.core import _smooth
    from poisest.synthetic import as_anndata
    A, B = as_anndata(pair)
    X = ad.concat([A, B], join="inner")
    sc.pp.normalize_total(X, target_sum=1e4)
    sc.pp.log1p(X)
    M = np.asarray(X.X)
    M = (M - M.mean(0)) / (M.std(0) + 1e-8)
    Z = PCA(n_components=30, svd_solver="full", random_state=0).fit_transform(np.clip(M, -10, 10))
    za0 = _smooth(Z[: A.n_obs], pair["native_a"], 150.0)
    za, _ = poisest.shared_embedding(A, B, pair["native_a"], pair["native_b"])
    assert np.allclose(np.abs(za), np.abs(za0), atol=1e-3)


def test_pose_set_finds_and_calibrates(pair):
    from poisest.posesets import conformal_threshold, pose_candidates, pose_set
    za, zb = poisest.shared_embedding(pair["counts_a"], pair["counts_b"], pair["native_a"], pair["native_b"])
    bad = rigid(pair["truth_b"], 180, (0, 0))
    cands = pose_candidates(za, zb, pair["native_a"], bad)
    assert any(c["is_current"] for c in cands)
    members, decision = pose_set(cands, q=0.05)
    assert decision == "correct"
    assert err(place_pose_(bad, members[0]["pose"]), pair) < 100
    members, decision = pose_set(cands, q=1.0)
    assert decision == "ambiguous" and len(members) == len(cands)
    assert conformal_threshold([0.0, 0.1, 0.2, 0.3], alpha=0.5) == 0.2
    assert conformal_threshold([0.0, 0.1], alpha=0.1) == float("inf")


def place_pose_(x, pose):
    return poisest.place_pose(x, pose)


def test_check_pair_pose_sets(pair):
    r = poisest.check_pair(pair["counts_a"], pair["counts_b"], pair["native_a"], rigid(pair["truth_b"], 180, (0, 0)),
                           native_a=pair["native_a"], native_b=pair["native_b"], pose_sets=True)
    assert r.pose_set_decision == "correct" and len(r.pose_set) == 1
    assert "pose set" in r.summary()
