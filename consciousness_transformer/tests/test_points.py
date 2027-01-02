"""The mended points (scripts/build_points.py), as the mind sees them. Skipped where the file is not there: it is not ours to publish."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_points import APART, EVEN, HOW, kept, mended, part_of_speech, rules_out, seen, unit, unseen          # noqa: E402

FILE = ROOT.parent / "naomi_points.npz"
there = pytest.mark.skipif(not FILE.exists(), reason="no naomi_points.npz")


@pytest.fixture(scope="module")
def points():
    z = np.load(FILE)
    names = [str(m) for m in z["meanings"]]
    return {m: i for i, m in enumerate(names)}, unit(seen(z["place"])), z["rules_out"], part_of_speech(names), z


def test_the_same_scale_as_the_mind():
    from naomi.words_near import EVEN as its
    assert its == EVEN
    x = np.array([[0.0, -2.5, 40.0]], np.float32)
    assert np.allclose(unseen(seen(x)), x, rtol=1e-5)


@there
@pytest.mark.parametrize("one, other, least, most", [
    ("blue.s.01", "blue.n.01", .8, 1), ("happy.a.01", "glad.a.01", .4, 1), ("large.a.01", "huge.s.01", .4, 1), ("happy.a.01", "sad.a.01", -1, 0), ("tall.a.01", "short.a.03", -1, 0),
    ("hot.a.01", "cold.a.01", -1, 0), ("quickly.r.01", "slowly.r.01", -1, 0), ("light.a.01", "lamp.n.01", -1, .25)])
def test_pairs(points, one, other, least, most):
    at, U, *_ = points
    assert least <= float(U[at[one]] @ U[at[other]]) <= most


@there
def test_opposites_clash_and_families_hold(points):
    at, U, out, pos, _z = points
    tells = np.isin(pos, ["a", "r"])
    cos = (lambda e: (U[e[:, 0]] * U[e[:, 1]]).sum(1))
    stated = out[(out[:, 2] == 0) & tells[out[:, 0]] & tells[out[:, 1]]]
    assert len(stated) > 1500 and cos(stated).mean() < -.2
    i = np.random.default_rng(0).choice(np.nonzero(tells)[0], (3000, 2))
    assert abs(cos(i).mean()) < .05
    assert set(out[:, 2].tolist()) == set(range(len(HOW))) and (out[:, 0] < out[:, 1]).all()


@there
def test_each_is_nearest_to_itself(points):
    at, _U, _o, pos, z = points
    B = seen(z["place"])
    size = (B ** 2).sum(1)
    i = np.random.default_rng(1).choice(len(B), 300)
    assert (((size - 2 * B[i] @ B.T).argmin(1) == i) | (np.abs(B[(size - 2 * B[i] @ B.T).argmin(1)] - B[i]).max(1) < 1e-3)).all()


def small():
    """Two opposites with a word beside one of them, and a noun of its family"""
    rng = np.random.default_rng(3)
    B = np.concatenate([rng.normal(size=(5, 40)).astype(np.float32) / 6, np.zeros((5, 10), np.float32)], 1)
    L = {"derived": [(0, 3)], "pertains": [], "attribute": [], "similar": [(1, 2)], "also": [], "opposite": [(0, 1)]}
    return B, np.array(["a", "a", "a", "n", "n"]), L


def test_how_it_is_done():
    B, pos, L = small()
    U, V = unit(B), unit(mended(B, pos, L, 40))
    assert V[0] @ V[1] < U[0] @ U[1] - .3 and V[0] @ V[2] < U[0] @ U[2] and V[0] @ V[3] > .6 and V[1] @ V[2] > U[1] @ U[2]
    assert np.allclose(V[3:], U[3:])                                              # nouns stay
    assert rules_out(L, pos).tolist() == [[0, 1, 0], [0, 2, 1]]


def test_none_falls_together_with_another():
    B, pos, _L = small()
    new = B.copy()
    new[1] = new[0] + 1e-3
    got, n = kept(new, np.zeros((5, 40), bool), B, pos != "n")
    assert n and np.linalg.norm(got[0] - got[1]) >= APART * .99
