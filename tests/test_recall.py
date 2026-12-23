"""The premises of the colour-recall study (``gelt/recall.py``, ``scripts/colour_recall*.py``)."""

import os
import sys

import pytest
import torch

from gelt.lattice import SU, build_transport_average, l1_ball_offsets
from gelt.recall import (
    KEY_VECTORS,
    ball_index,
    colour_pairs,
    crosstalk_law,
    dag,
    dress,
    haar,
    lcnn_reach,
    overlap,
    random_keys,
    second_key,
    transported_ball,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import colour_recall as cr  # noqa: E402
import colour_recall_readings as rd  # noqa: E402


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("nc", [2, 3])
def test_haar_is_special_unitary_and_centred(nc):
    U = haar((20000,), nc, _gen(), dtype=torch.complex128)
    assert (U @ dag(U) - torch.eye(nc)).abs().max() < 1e-12
    assert (torch.linalg.det(U) - 1).abs().max() < 1e-12
    # Haar: E[U] = 0 and E|U_ij|² = 1/nc for every entry
    assert U.mean(0).abs().max() < 0.02
    assert (U.abs().pow(2).mean(0) - 1 / nc).abs().max() < 0.01


@pytest.mark.parametrize("nc", [2, 3])
def test_pairs_are_singlets_after_transport(nc):
    L, R = 10, 4
    f = colour_pairs(6, L, 7, 1, R, nc, _gen())
    U, N = dress(f["key"], _gen(1))
    T = build_transport_average(U, R, SU(nc))
    idx = ball_index(L, R)
    c = overlap(N.flatten(1, 2)[:, None], transported_ball(N, T, idx))  # (B, V, L²)
    m = f["occ"].flatten(1) > 0
    assert m.sum(1).tolist() == [14] * 6
    best, k = c.min(1)
    assert (best[m] + 1).abs().max() < 1e-5
    # … and it is the partner: its distance and its tag are the recorded ones
    dist = torch.tensor([sum(map(abs, o)) for o in l1_ball_offsets(2, R)])
    assert (dist[k[m]] == f["dist"].flatten(1)[m]).all()
    tag = f["tag"].flatten(1)[:, idx].gather(1, k[:, None])[:, 0]
    assert (tag[m] == f["target"].flatten(1)[m]).all()


@pytest.mark.parametrize("nc", [2, 3])
def test_no_local_scalar_labels_the_pair(nc):
    """The leak that voided the first flux-decoding pre-flight, closed by design.

    Tr Nᵏ must be one number for all charges, both members included. For SU(3)
    the obvious key 3 zz† − 1 fails exactly this, with Tr N³ of opposite signs.
    """
    f = colour_pairs(8, 10, 7, 1, 3, nc, _gen())
    N = f["key"][f["occ"] > 0]
    P = N
    for _ in range(3):
        tr = P.diagonal(dim1=-2, dim2=-1).sum(-1)
        assert (tr - tr[0]).abs().max() < 1e-5
        P = P @ N


@pytest.mark.parametrize("nc", [2, 3])
def test_overlaps_obey_schur(nc):
    a, b = (random_keys((200000,), nc, _gen(s)) for s in (0, 1))
    assert (overlap(a, a) - 1).abs().max() < 1e-5
    assert abs(overlap(a, b).pow(2).mean().item() * (nc * nc - 1) - 1) < 0.02
    if nc == 3:  # the second vector: same norm, orthogonal, uncorrelated overlaps
        a2, b2 = second_key(a), second_key(b)
        assert (overlap(a2, a2) - 1).abs().max() < 1e-5
        assert overlap(a, a2).abs().max() < 1e-5
        assert abs((overlap(a, b) * overlap(a2, b2)).mean().item()) < 1e-3
        assert torch.allclose(second_key(-a), a2)
    else:
        assert second_key(a) is None


@pytest.mark.parametrize("group,nc", [("SU2", 2), ("SU3", 3)])
def test_linear_readout_follows_the_law(group, nc):
    parts = [cr.crosstalk_sums(d) for d in cr.fixed(640, 16, 6, 18, 1, 3, nc, "cpu", 3)]
    z, y, others = (torch.cat(t) for t in zip(*parts))
    for v in range(1, KEY_VECTORS[nc] + 1):
        x = z[:, :v].sum(1)
        r2 = 1 - ((y - x * (x @ y) / (x @ x)) ** 2).mean().item()
        assert abs(r2 - crosstalk_law(others.mean().item(), nc, v)) < 0.03


def test_the_lcnn_sees_every_site_it_is_asked_about():
    need = set(l1_ball_offsets(2, cr.OPTIONS["R"]))
    assert need <= lcnn_reach(cr.LCNN_K, cr.LCNN_LAYERS)
    assert not need <= lcnn_reach(cr.LCNN_K, cr.LCNN_LAYERS - 1)  # (3,3), (1,5)


def _net(arm, L, R, nc, seed=0):
    torch.manual_seed(seed)
    return cr.awake(cr.build(arm, L, R, nc))


@pytest.mark.parametrize("nc", [2, 3])
@pytest.mark.parametrize("arm", cr.TRAINED)
def test_every_arm_is_gauge_invariant(arm, nc):
    f = colour_pairs(2, 10, 5, 1, 3, nc, _gen())
    net = _net(arm, 10, 4, nc)
    with torch.no_grad():
        a, b = (net(cr.Batch(f, _gen(1), 4, gauge)) for gauge in (False, True))
    assert a.std() > 0
    assert (a - b).abs().max() < 1e-3 * a.std().clamp_min(1e-3)


@pytest.mark.parametrize("arm,blind_to_distance", [("gelt0", True), ("uniform", True),
                                                   ("gelt", False), ("static", False), ("frozen", False)])  # fmt: skip
def test_who_can_tell_distance(arm, blind_to_distance):
    """Move one charge inside the ball of x: the output at x must not change, or must.

    This is what "can transfer to unseen distances" means for one aggregation, so
    GELT is cut to one layer here: with two, the other charges react too.
    """
    L, R, x = 10, 4, (5, 5)
    f = colour_pairs(1, L, 1, 1, 1, 2, _gen(3))
    f = {k: torch.zeros_like(v) for k, v in f.items()}
    keys = random_keys((3,), 2, _gen(4))

    def place(sites):
        g = {k: v.clone() for k, v in f.items()}
        for (i, j), N, s in zip(sites, keys, (1.0, -1.0, 1.0)):
            g["key"][0, i, j], g["tag"][0, i, j], g["occ"][0, i, j] = N, s, 1.0
        return cr.Batch(g, _gen(5), R)

    net = _net(arm, L, R, 2)
    if cr.ARMS[arm]["net"] == "gelt":
        net.net.gemhsa_models = net.net.gemhsa_models[:1]
    with torch.no_grad():
        a, b, alone = (net(place(s))[0, 5, 5] for s in ([x, (5, 6), (4, 4)], [x, (5, 6), (7, 7)], [x, (5, 6)]))
    assert (a - alone).abs() > 1e-3  # the moved charge does matter at x: the test has power
    assert ((a - b).abs() < 1e-3 * (a - alone).abs()) == blind_to_distance


def test_gelt_runs_on_a_larger_ball_with_the_same_parameters():
    net = _net("gelt0", 10, 4, 2)
    big = cr.resized("gelt0", net, 20, 8, 2)
    old = dict(net.named_parameters())
    assert all(torch.equal(p, old[n]) for n, p in big.named_parameters())
    d = cr.Batch(colour_pairs(1, 20, 6, 5, 8, 2, _gen()), _gen(1), 8)
    assert big(d).shape == (1, 20, 20)
    assert cr.resized("static", _net("static", 10, 4, 2), 20, 8, 2) is None


def test_rule_and_blind():
    seen, far = ([4 * 32, 16, 6, 18, lo, hi, 2, "cpu", 1] for lo, hi in ((1, 3), (4, 6)))
    assert cr.evaluate(cr.recall_rule, cr.fixed(*far))["r2"] > 0.999
    blind = [cr.evaluate(lambda d: cr.recall_blind(d, 3), cr.fixed(*a))["r2"] for a in (seen, far)]
    assert blind[0] > 0.1 and blind[1] < -0.1  # the prior pays where it holds and costs where it does not


def test_test_sets_do_not_depend_on_the_arm():
    a, b = (cr.parse([f"--arm={arm}", f"--micro={m}"]) for arm, m in (("gelt0", 8), ("static", 64)))
    assert cr.tests(a) == cr.tests(b)
    x, y = (next(iter(cr.fixed(*cr.tests(o)["seen_n18"], "cpu", 888))) for o in (a, b))
    assert torch.equal(x.N, y.N) and torch.equal(x.y, y.y)


@pytest.mark.parametrize("argv", [["--nope=1"], ["--arm="], ["--arm=resnet"], ["--group=SU4"]])
def test_unknown_options_are_refused(argv):
    with pytest.raises(SystemExit):
        cr.parse(argv)


# ── the readings, on made-up results ──────────────────────────────────────────


def _runs(change=None):
    """A complete table that reads R-COST; ``change`` edits (arm, seed, kind) → (seen, far)."""
    base = dict(gelt0=(0.98, 0.98), gelt=(0.98, 0.7), uniform=(0.3, 0.3), static=(0.93, -0.3),
                frozen=(0.7, -0.2), lcnn_s=(0.6, -0.3), lcnn_l=(0.85, -0.4))  # fmt: skip
    runs = []

    def add(arm, lr, seed, seen, far, **kw):
        opt = dict(cr.OPTIONS, arm=arm, lr=lr, seed=seed, **kw)
        by = {1: seen, 5: far}
        runs.append(dict(opt=opt, dof=1, skipped=0, sec_per_step=0.1, history=[(1, 0.0, seen, far)],
                         test={"seen_n18": dict(r2=seen, by_distance=by), "far_n18": dict(r2=far, by_distance=by)}))  # fmt: skip

    for arm, v in base.items():
        for lr, worse in ((1e-3, 0.1), (3e-3, 0.0), (1e-2, 0.1)):
            for seed in (0, 1, 2) if not worse else (0,):
                s, f = (change or {}).get((arm, seed, ""), v)
                add(arm, lr, seed, s - worse, f)
    add("static", 3e-3, 0, 0.9, *(change or {}).get("near6", (0.9,)), near=6)
    add("frozen", 3e-3, 0, 0.7, (change or {}).get("double", 0.0), steps=2 * rd.STEPS)
    return runs


@pytest.mark.parametrize("change,want", [
    (None, "R-COST"),
    ({("lcnn_l", 2, ""): (0.9, 0.6)}, "R-EFF"),
    ({"double": 0.55}, "R-EFF"),
    ({"double": 0.40}, "BETWEEN"),
    ({("gelt0", 1, ""): (0.9, 0.6)}, "R-0"),
    ({("gelt0", 1, ""): (0.9, 0.85)}, "BETWEEN"),
    ({"near6": (-0.1,)}, "NOT VALID"),
    ({("static", s, ""): (0.35, -0.3) for s in range(3)} | {("lcnn_l", s, ""): (0.3, -0.4) for s in range(3)}
     | {("frozen", s, ""): (0.3, -0.2) for s in range(3)} | {("lcnn_s", s, ""): (0.3, -0.3) for s in range(3)}, "NOT VALID"),
])  # fmt: skip
def test_the_verdict(change, want):
    assert rd.verdict(_runs(change))[0].startswith(want)


def test_the_verdict_needs_the_whole_table():
    runs = _runs()
    assert rd.verdict([r for r in runs if r["opt"]["seed"] < 2])[0] == "NOT READ"
    assert rd.verdict([r for r in runs if r["opt"]["steps"] == rd.STEPS])[0] == "NOT READ"
    assert rd.rates(runs)["gelt0"] == (3e-3, False)
    assert rd.best_static(runs, "seen") == ("static", 3e-3)
    assert rd.best_static(runs, "far") == ("frozen", 3e-3)
