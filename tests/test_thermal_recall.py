"""The premises of phase B's gate (``gelt/thermal_recall.py``, ``scripts/thermal_recall_gate.py``)."""

import math
import os
import sys

import pytest
import torch

from gelt.flux import haar, quat_to_matrix
from gelt.lattice import SU, rectangular_wilson_loop
from gelt.recall import dag
from gelt.thermal_recall import (
    THERMAL_GROUPS,
    ambiguity_ceiling,
    candidates,
    colour_orbit,
    finite_group,
    heatbath_sweep,
    plaquettes,
    qconj,
    qmul,
    read_softmax,
    start,
    thermal_pairs,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import thermal_recall_gate as tg  # noqa: E402


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("name,order,colours", [("2T", 24, 6), ("2I", 120, 30)])
def test_group_and_orbit(name, order, colours):
    G, n = finite_group(name), colour_orbit(name)
    assert len(G) == order and len(n) == colours
    prod = qmul(G[:, None], G[None]).reshape(-1, 4)
    assert (prod @ G.T).amax(1).min() > 1 - 1e-5  # closed
    M = quat_to_matrix(prod.double())
    assert (M - (quat_to_matrix(G.double())[:, None] @ quat_to_matrix(G.double())[None]).reshape(-1, 2, 2)).abs().max() < 1e-6
    # ONE orbit, containing −n: otherwise a local scalar would label the pair
    v = torch.cat([torch.zeros(1), n[0]])
    images = qmul(qmul(G, v.expand(order, 4)), qconj(G))[:, 1:]
    assert ((n @ images.T).amax(1) > 1 - 1e-5).all()
    assert ((n @ n.T).amin(1) < -1 + 1e-5).all()


@pytest.mark.parametrize("name,beta", [("2T", 2.0), ("2I", 3.0)])
def test_heatbath_is_exact_in_two_dimensions(name, beta):
    """In 2D the plaquettes are independent: ⟨Re Tr P/2⟩ is a sum over the group."""
    G, gen = finite_group(name), _gen()
    U, x = start("hot", 32, (8, 8), G, gen), []
    for k in range(60):
        heatbath_sweep(U, G, beta, gen)
        if k >= 20:
            x.append(plaquettes(U).mean((1, 2, 3)))
    x = torch.stack(x).mean(0)
    w = (beta * G[:, 0]).exp()
    exact = (w * G[:, 0]).sum() / w.sum()
    assert abs(x.mean() - exact) < 4 * x.std() / math.sqrt(len(x))
    assert x.std() / math.sqrt(len(x)) < 0.005  # the test has power
    assert (U.reshape(-1, 4) @ G.T).amax(1).min() > 1 - 1e-5  # still group elements


def test_starts():
    G = finite_group("2I")
    dens = {k: (plaquettes(start(k, 2, (8, 6, 6), G, _gen())) < 1 - 1e-3).float() for k in ("cold", "hot", "mixed")}
    assert dens["cold"].max() == 0 and dens["hot"].mean() > 0.95
    spatial = dens["mixed"][:, 2]  # the (1, 2) plaquettes: slice by slice
    assert spatial[:, :4].max() == 0 and spatial[:, 4:].mean() > 0.95
    with pytest.raises(ValueError):
        start("cold", 1, (7, 6, 6), G, _gen())


def _field(beta=3.0, chains=3, L=10):
    G, gen = finite_group("2I"), _gen(7)
    U = start("hot", chains, (8, L, L), G, gen)
    for _ in range(3):
        heatbath_sweep(U, G, beta, gen)
    return U


@pytest.mark.parametrize("tau", [0, 1, 3])
def test_the_hidden_holonomy_is_the_adjoint_wilson_loop(tau):
    """For a partner straight along axis 1, the overlap summed over three orthogonal
    colours is χ_adj of the τ × r loop, taken here from the repo's own routine. Exact,
    site by site: the same seed places the same pairs whatever the colour is."""
    U, r, t = _field(), 2, 5
    cfg = quat_to_matrix(U.double()).to(torch.complex64)
    w = rectangular_wilson_loop(cfg, SU(2), tau, r, 0, 1) if tau else torch.ones(3, 8, 10, 10)
    checked = []
    for seed in range(40):
        fs = [thermal_pairs(U, t, tau, 1, r, r, axis[None], _gen(seed)) for axis in torch.eye(3)]
        for b, i, j in (fs[0]["first"] > 0).nonzero().tolist():
            if fs[0]["disp"][b, i, j].tolist() != [r, 0]:
                continue
            T = cfg[b, 1, t, i, j] @ cfg[b, 1, t, (i + 1) % 10, j]
            total = sum(
                -(f["key"][b, i, j] @ T @ f["key"][b, (i + r) % 10, j] @ dag(T)).diagonal().sum().real.item() / 2
                for f in fs
            )
            loop = w[b, (t - tau) % 8, i, j].item()
            assert total == pytest.approx(4 * loop**2 - 1, abs=1e-5)
            checked.append(loop)
    assert len(checked) > 5
    assert tau == 0 or max(checked) - min(checked) > 0.5  # the loops do fluctuate


def test_the_reader_is_gauge_invariant():
    U, orbit = _field(), colour_orbit("2I")
    f = thermal_pairs(U, 2, 2, 4, 1, 3, orbit, _gen(1))
    g = haar((3, 10, 10), _gen(2)).to(torch.complex64)
    links = torch.stack([g @ f["links"][:, m] @ dag(torch.roll(g, -1, 1 + m)) for m in range(2)], 1)
    a, b = candidates(f, 4), candidates(dict(f, links=links, key=g @ f["key"] @ dag(g)), 4)
    assert a["c"].std() > 0.1
    assert (a["c"] - b["c"]).abs().max() < 1e-5


def test_perfect_transport_reaches_the_ambiguity_ceiling():
    G, orbit = finite_group("2I"), colour_orbit("2I")
    U = start("cold", 64, (8, 16, 16), G, _gen())
    q = candidates(thermal_pairs(U, 0, 2, 18, 4, 6, orbit, _gen(1)), 6)
    assert (q["c0"] - 1).abs().max() < 1e-5
    r2 = 1 - ((read_softmax(q, 200.0) - q["y"]) ** 2).mean().item()
    assert abs(r2 - ambiguity_ceiling((q["occ"].sum(1) - 1).mean().item(), 30)) < 0.03


def test_readers_on_a_known_case():
    """Two chains with opposite errors: the numbers and the jackknife by hand."""
    y = torch.tensor([1.0, -1.0, 1.0, -1.0])
    p = torch.zeros(4, len(tg.SLOPES) + 1)
    p[:, 3] = y  # one slope is perfect
    d = dict(p=p, y=y, c0=torch.tensor([1.0, 1.0, 0.0, 0.0]), dist=torch.tensor([1.0, 1, 2, 2]),
             chain=torch.tensor([0, 0, 1, 1]), others=torch.ones(4))  # fmt: skip
    r = tg.readers(d, d, 2)
    assert r["slope"] == tg.SLOPES[3] and r["gain"] == pytest.approx(1)
    assert r["far"]["attention"][0] == pytest.approx(1) and r["far"]["linear"][0] == pytest.approx(0)
    assert r["far"]["gap"] == pytest.approx((1, 0))
    assert r["far"]["overlap"] == pytest.approx((0.5, 0.5))
    assert r["far"]["by_distance"] == {1: 1.0, 2: 0.0}


# ── the verdict, on made-up results ───────────────────────────────────────────


def _row(beta, kind, flux, gap):
    f = dict(gap=(gap, 0.01))
    return dict(beta=beta, kind=kind, flux=torch.tensor(flux) + 1e-3 * torch.arange(4), read={2: dict(far=f)})


def _rows(low=0.10, high=0.58, hot=0.44, mixed=None):
    rows = [_row(9.0, "cold", [0.44] * 4, low), _row(9.0, "hot", [hot] * 4, low),
            _row(12.0, "cold", [0.004] * 4, high), _row(12.0, "hot", [0.006] * 4, high)]  # fmt: skip
    mixed = mixed or [(9.5, [0.36] * 4, 0.12), (9.6, [0.33] * 4, 0.13), (9.7, [0.3, 0.05, 0.05, 0.3], 0.3),
                      (9.8, [0.05] * 4, 0.42)]  # fmt: skip
    return rows + [_row(b, "mixed", f, g) for b, f, g in mixed]


@pytest.mark.parametrize("kw,want,letter", [
    ({}, "GO", "couplings for the networks: 9, 9.6, 9.8, 12"),
    (dict(low=0.2), "STOP", "S "),
    (dict(high=0.45), "STOP", "S "),
    (dict(hot=0.30), "STOP", "NOT EQUILIBRATED"),
    (dict(mixed=[(9.4, [0.3] * 4, 0.1), (10.0, [0.05] * 4, 0.5)]), "STOP", "not placed"),
    (dict(mixed=[(9.6, [0.3] * 4, 0.3), (9.8, [0.05] * 4, 0.4)]), "STOP", "J "),
    (dict(mixed=[(9.6, [0.3] * 4, 0.3)]), "NOT READ", "mixed"),
])  # fmt: skip
def test_the_verdict(kw, want, letter):
    name, why = tg.verdict(_rows(**kw))
    assert name == want and any(letter in w for w in why), why


def test_the_verdict_needs_the_anchors():
    assert tg.verdict([r for r in _rows() if (r["beta"], r["kind"]) != (12.0, "hot")])[0] == "NOT READ"


@pytest.mark.parametrize("argv", [["--nope=1"], ["--group=Q8"], ["--taus=0,4"], ["--L="]])
def test_unknown_options_are_refused(argv):
    with pytest.raises(SystemExit):
        tg.parse(argv)
