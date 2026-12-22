"""The premises of the corrupted-links study (``gelt/sync.py``, ``scripts/sync_*.py``)."""

import math
import os
import sys

import pytest
import torch

from gelt.flux import matrix_to_quat, quat_to_matrix
from gelt.sync import (
    FrameNet,
    Geometry,
    LinkNet,
    angle,
    angles,
    at_neighbours,
    frame_loss,
    haar_q,
    hypercubic,
    irls,
    leading_frames,
    log_likelihood,
    loop_angles,
    metropolis,
    on_links,
    qdag,
    qmul,
    random_graph,
    sample,
    schedule,
    starts,
    unit,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import sync_common as sc  # noqa: E402
import sync_readings as sr  # noqa: E402


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _geo(kind, B=3, seed=0):
    return random_graph(B, 20, 8, _gen(seed)) if kind == "graph" else hypercubic(4, 3)


GEO = pytest.mark.parametrize("kind", ["graph", "torus"])


def _rotate(U, O, geo):
    return qmul(qmul(O[:, :, None].expand_as(U), U), qdag(at_neighbours(O, geo.nbr))) * geo.mask[..., None]


def test_quaternions_are_the_repo_matrices():
    a, b = haar_q((7,), _gen()).double(), haar_q((7,), _gen(1)).double()
    M = quat_to_matrix(a) @ quat_to_matrix(b)
    assert (matrix_to_quat(M) - qmul(a, b)).abs().max() < 1e-12


@GEO
def test_reverse_slots_and_links(kind):
    geo = _geo(kind)
    U, _, bad = sample(geo, 3, 0.4, 0.1, _gen(2))
    back = on_links(U, geo.rev) * geo.mask[..., None]
    assert (back - qdag(U) * geo.mask[..., None]).abs().max() < 1e-6
    assert ((on_links(bad, geo.rev) & geo.mask) == bad).all()


@GEO
def test_loops_close(kind):
    """On a pure gauge field every tabulated loop is trivial, and the table is not empty."""
    geo = _geo(kind)
    U, _, _ = sample(geo, 3, 0.0, 0.0, _gen(3))
    assert geo.lmask.sum() > 0
    assert loop_angles(U, geo).max() < 5e-3  # arccos near 1, float32
    if kind == "torus":  # and on a random field they are the plaquettes: 2(D−1) per link
        assert geo.loops.shape[2] == 4


def test_noise_law_and_share():
    """The angle distribution Metropolis is told is the one that is sampled."""
    geo = hypercubic(6, 3)
    p, sig = 0.35, 0.15
    U, Om, bad = sample(geo, 40, p, sig, _gen(4))
    assert abs(bad.float().mean().item() - p) < 0.01
    m = qmul(U, at_neighbours(Om, geo.nbr))
    r = angle(m, Om[:, :, None].expand_as(m)).flatten()
    x = torch.linspace(1e-4, 2 * math.pi - 1e-4, 200001)
    dens = torch.exp(log_likelihood(x, p, sig)) * torch.sin(x / 2) ** 2 / math.pi
    dx = x[1] - x[0]
    assert abs((dens * dx).sum().item() - 1) < 1e-3
    for c in (0.1, 0.3, 1.0, 3.0):
        assert abs((dens[x < c] * dx).sum().item() - (r < c).float().mean().item()) < 0.01


@GEO
def test_solvers_recover_clean_frames(kind):
    geo = _geo(kind)
    U, Om, _ = sample(geo, 3, 0.1, 0.02, _gen(5))
    phi = irls(U, leading_frames(U, geo.mask.expand(U.shape[:3]).float(), geo), geo, "welsch", schedule(1.0, 0.2))
    assert angles(phi, Om).max() < 6
    assert angles(metropolis(U, geo, phi, 0.1, 0.02, 40, _gen(6), anneal=False), Om).max() < 6


@GEO
def test_everything_is_equivariant(kind):
    """U → Ω U Ω† : loop angles invariant, IRLS and the three networks covariant."""
    geo = _geo(kind)
    U, _, _ = sample(geo, 3, 0.4, 0.1, _gen(7))
    U = unit(U.double()) * geo.mask[..., None]
    O = unit(haar_q((3, geo.n), _gen(8)).double())
    V = _rotate(U, O, geo)
    a = loop_angles(U, geo)
    assert (a - loop_angles(V, geo)).abs().max() < 1e-6
    phi = starts(U, geo)
    psi = qmul(O[:, :, None].expand_as(phi), phi)
    one = irls(U, phi[:, :, 0], geo, "gm", [1.0, 0.4])
    two = irls(V, psi[:, :, 0], geo, "gm", [1.0, 0.4])
    assert (qmul(O, one) - two).abs().max() < 1e-8
    for arm in FrameNet.ARMS:
        torch.manual_seed(0)
        net = FrameNet(arm, T=3, H=8).double()
        for q in net.e:
            torch.nn.init.normal_(q[-1].weight, std=0.3)
        x, y = net(U, geo, phi, a)[-1], net(V, geo, psi, a)[-1]
        assert (qmul(O[:, :, None].expand_as(x), x) - y).abs().max() < 1e-8, arm


def test_only_attention_reads_the_frames():
    """With the links fixed, other starts change the weights of ``attn`` and of no other arm."""
    geo = hypercubic(4, 3)
    U, _, _ = sample(geo, 1, 0.4, 0.1, _gen(9))
    a = loop_angles(U, geo)
    base = haar_q((1, geo.n, 4), _gen(10))
    # flipping the sign of a start at one site flips the messages it sends and
    # nothing else in an arm that is linear in φ up to normalisation
    for arm in FrameNet.ARMS:
        torch.manual_seed(1)
        net = FrameNet(arm, T=1, H=8)
        with torch.no_grad():
            net.sk.zero_()
            torch.nn.init.normal_(net.e[0][-1].weight, std=0.3)
        out = net(U, geo, base, a)[-1]
        out2 = net(U, geo, -base, a)[-1]
        assert (out + out2).abs().max() < 1e-5  # global sign: every arm is odd
        flip = base.clone()
        flip[:, :, 1:] = haar_q((1, geo.n, 3), _gen(11))
        with torch.no_grad():
            net.mix.copy_(torch.eye(4)[None])
        same = (net(U, geo, base, a)[-1][:, :, 0] - net(U, geo, flip, a)[-1][:, :, 0]).abs().max()
        assert (same > 1e-3) == (arm == "attn"), arm


@pytest.mark.parametrize("arm", ["lcnn", "gelt"])
def test_link_nets_are_invariant_and_read_the_right_link(arm):
    geo = hypercubic(4, 3)
    U, _, _ = sample(geo, 2, 0.3, 0.1, _gen(12))
    torch.manual_seed(0)
    net = LinkNet(arm, 4, 3)
    x = net(*net.inputs(U))
    assert x.shape == (2, geo.n, 3) and torch.isfinite(x).all()
    y = net(*net.inputs(_rotate(U, haar_q((2, geo.n), _gen(13)), geo)))
    assert (x - y).abs().max() < 1e-3 * (1 + x.abs().max())
    w = net.weights(x, geo)  # the same number from both ends of a link
    assert (on_links(w, geo.rev) - w).abs().max() < 1e-6
    assert (w[..., :3] - torch.sigmoid(x)).abs().max() < 1e-6


def test_gradients_reach_every_parameter():
    geo = _geo("graph")
    U, Om, _ = sample(geo, 3, 0.4, 0.1, _gen(14))
    for arm in FrameNet.ARMS:
        torch.manual_seed(0)
        net = FrameNet(arm, T=3, H=8)
        for q in net.e:  # the zero-initialised heads hide what is upstream at step 0
            torch.nn.init.normal_(q[-1].weight, std=0.1)
        frame_loss(net(U, geo, starts(U, geo), loop_angles(U, geo)), Om).backward()
        # the last round's scalars and the unused scales have nothing after them
        dead = [k for k, v in net.named_parameters() if v.grad is None or not v.grad.abs().sum() > 0]
        allowed = {"ls"} if arm != "attn" else set()
        assert all(k in allowed or k.startswith("u.2") for k in dead), (arm, dead)


def test_held_out_sets_are_fixed_and_disjoint():
    a, b = (sc.held_out("torus3", "test", 0.4, 4, "cpu") for _ in range(2))
    assert a[4] == b[4] and (a[1] == b[1]).all()
    assert len({sc.held_out("torus3", w, 0.4, 4, "cpu")[4] for w in sc.SETS}) == 3
    with pytest.raises(SystemExit):
        sc.parse(dict(geom="graph40"), ["--goem=torus3"])


# ── the readings ──────────────────────────────────────────────────────────────
def _fake(shift, seeds=3, rates=(1e-3, 3e-3, 1e-2)):
    """Runs and references with a known mean per arm; noise shared, so paired errors are small."""
    g, runs, refs = _gen(0), {}, {}
    for geom, arms in sr.ARMS.items():
        base = {p: 20 + 5 * torch.randn(400, generator=g) for p in sc.GEOMS[geom]["claim"]}
        refs[geom] = {p: dict(err=dict(starts12=v, mc50_cold=v - 5), ms=dict(starts12=1.0, mc50_cold=2.0), digest="d")
                      for p, v in base.items()}
        for arm in arms:
            for lr in rates:
                for s in range(seeds if lr == 3e-3 else 1):
                    res = {(geom, p): dict(err=dict(net=v + shift.get(arm, 0) + 0.5 * torch.randn(400, generator=g)),
                                           ms=dict(net=1.0), digest="d") for p, v in base.items()}
                    runs.setdefault((geom, arm), {})[lr, s] = dict(val=1.0 if lr == 3e-3 else 2.0, res=res)
    return runs, refs


def test_readings_need_every_comparison():
    runs, refs = _fake(dict(attn=-2, loops=1, lcnn=1))
    assert sr.todo(runs, 3) == []
    assert sr.ahead(runs, refs, "graph40", "attn", "starts12", 3)
    assert sr.ahead(runs, refs, "torus3", "attn", "lcnn", 3)
    runs, refs = _fake(dict(attn=0, loops=1, lcnn=1))
    assert not sr.ahead(runs, refs, "graph40", "attn", "starts12", 3)
    assert sr.ahead(runs, refs, "graph40", "attn", "loops", 3)
    refs["graph40"][0.6]["digest"] = "other"
    with pytest.raises(SystemExit):
        sr.ahead(runs, refs, "graph40", "attn", "starts12", 3)


def test_todo_sweeps_extends_and_replicates():
    assert sr.todo({}, 3, "graph40:attn") == [("graph40", "attn", r, 0) for r in (1e-3, 3e-3, 1e-2)]
    one = {("graph40", "attn"): {(r, 0): dict(val=v) for r, v in ((1e-3, 3.0), (3e-3, 2.0), (1e-2, 1.0))}}
    assert sr.todo(one, 3, "graph40:attn") == [("graph40", "attn", 3e-2, 0)]  # best at the edge
    one["graph40", "attn"][3e-2, 0] = dict(val=5.0)
    assert sr.todo(one, 3, "graph40:attn") == [("graph40", "attn", 1e-2, 1), ("graph40", "attn", 1e-2, 2)]
    assert sr.todo(one, 1, "graph40:attn") == []


def test_geometry_slices_keep_the_sample():
    geo = _geo("graph")
    U, _, _ = sample(geo, 3, 0.4, 0.1, _gen(15))
    whole = starts(U, geo)
    assert isinstance(geo[1:3], Geometry)
    assert (starts(U[1:3], geo[1:3]) - whole[1:3]).abs().max() < 1e-4
