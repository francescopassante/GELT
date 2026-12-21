"""The premises of the flux-decoding study (``gelt/flux.py``)."""

import os
import sys

import pytest
import torch

from gelt.flux import (
    GROUPS,
    adjoint,
    dag,
    flux_mask,
    flux_pairs,
    group_elements,
    haar,
    matrix_to_quat,
    monotone_paths,
    path_transports,
)
from gelt.lattice import SU, l1_ball_offsets, plaquette_tensor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import flux_decoding as fd  # noqa: E402

G = SU(2)


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("name,order", [("Z2", 2), ("Q8", 8), ("2T", 24), ("2I", 120)])
def test_group_closes(name, order):
    """The labels plus the centre are a group of the right order."""
    g = group_elements(name)
    eye = torch.eye(2, dtype=g.dtype)
    centre = torch.stack([eye]) if name == "Z2" else torch.stack([eye, -eye])
    full = torch.cat([g, centre])
    assert len(full) == order
    prod = (full[:, None] @ full[None]).reshape(-1, 1, 2, 2)
    assert (prod - full[None]).abs().amax((-1, -2)).amin(1).max() < 1e-12


def test_adjoint_is_conjugation():
    M, X = haar((7,), _gen()), haar((7,), _gen(1))
    want = matrix_to_quat(M @ X @ dag(M))
    q = matrix_to_quat(X)
    got = torch.einsum("bij,bj->bi", adjoint(M), q[:, 1:])
    assert (got - want[:, 1:]).abs().max() < 1e-12
    assert (q[:, 0] - want[:, 0]).abs().max() < 1e-12


@pytest.mark.parametrize("name", GROUPS)
def test_flux_sits_at_the_endpoints_only(name):
    """The ribbon operators leave nothing behind, also across other fluxes.

    It is what caught the unitarity drift: at 16 pairs × 12 hops the
    un-projected products left spurious flux for SU(2) and none for Q8.
    """
    U, partner, mask = flux_pairs(24, 16, 16, 6, name, _gen(3), n_hops=12)
    assert mask.sum((1, 2)).unique().tolist() == [32]
    assert torch.equal(flux_mask(U, G), mask)
    assert (U @ dag(U) - torch.eye(2)).abs().max() < 1e-12
    # the pairing is an involution on the fluxes
    b, i, j = mask.nonzero(as_tuple=True)
    d = partner[b, i, j]
    r = d.abs().sum(1)
    assert r.min() >= 1 and r.max() <= 6
    assert torch.equal(partner[b, (i + d[:, 0]) % 16, (j + d[:, 1]) % 16], -d)


def _overlaps(U, mask, R=6, n_paths=6):
    sites = mask.nonzero(as_tuple=True)
    T, valid = path_transports(U, R, n_paths, sites)
    W = plaquette_tensor(U, G)[:, 0].to(T.dtype)
    b, i, j = sites
    L = U.shape[2]
    off = torch.tensor(l1_ball_offsets(2, R))
    Wy = W[b[:, None], (i[:, None] + off[:, 0]) % L, (j[:, None] + off[:, 1]) % L]
    M = W[sites][:, None, None] @ T @ Wy[:, :, None] @ dag(T)
    ov = M.diagonal(dim1=-2, dim2=-1).sum(-1).real / 2
    return ov, valid, off


def test_partner_overlap_is_one_for_an_isolated_pair():
    """With one pair on the torus every monotone path is flux-free: score = 1."""
    U, partner, mask = flux_pairs(64, 14, 1, 5, "SU2", _gen(5), n_hops=8)
    ov, valid, off = _overlaps(U, mask, R=5)
    want = partner[mask]
    hit = (off[None] == want[:, None]).all(-1).float().argmax(1)
    at = ov[torch.arange(len(hit)), hit]
    assert (at[valid[hit]] - 1).abs().max() < 1e-4


def test_overlap_is_gauge_invariant():
    U, _, mask = flux_pairs(6, 14, 8, 5, "2I", _gen(6))
    g = haar((6, 14, 14), _gen(7))
    V = torch.stack(
        [
            g @ U[:, 0] @ dag(torch.roll(g, -1, 1)),
            g @ U[:, 1] @ dag(torch.roll(g, -1, 2)),
        ],
        1,
    )
    a, _, _ = _overlaps(U, mask, R=5)
    b, _, _ = _overlaps(V, mask, R=5)
    assert (a - b).abs().max() < 1e-4


def test_z2_score_is_blind_and_su2_is_not():
    """The null control: in Z2 the partner scores exactly like any other flux."""
    gap = {}
    for name in ("Z2", "SU2"):
        U, partner, mask = flux_pairs(32, 16, 16, 6, name, _gen(8))
        ov, valid, off = _overlaps(U, mask)
        best = ov.masked_fill(~valid, -9).amax(-1)
        is_partner = (off[None] == partner[mask][:, None]).all(-1)
        b, i, j = mask.nonzero(as_tuple=True)
        L = 16
        there = mask[b[:, None], (i[:, None] + off[:, 0]) % L, (j[:, None] + off[:, 1]) % L]
        gap[name] = (best[is_partner].mean() - best[there & ~is_partner].mean()).item()
    assert abs(gap["Z2"]) < 1e-5
    assert gap["SU2"] > 0.4


def test_monotone_paths():
    paths, n = monotone_paths((2, -1), 6)
    assert n == 3 and len(paths) == 6 and len(set(paths)) == 3
    for p in paths:
        assert sum(s for mu, s in p if mu == 0) == 2
        assert sum(s for mu, s in p if mu == 1) == -1
    assert monotone_paths((3, 3), 6)[1] == 6


def test_quaternion_product_of_the_axis_layer():
    """The hand-written W = AB in (scalar, vector) form, against the matrices."""
    A, B = haar((9,), _gen(1)), haar((9,), _gen(2))
    a, b, c = matrix_to_quat(A), matrix_to_quat(B), matrix_to_quat(A @ B)
    s = a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(-1)
    v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] - torch.cross(a[:, 1:], b[:, 1:], -1)
    assert (s - c[:, 0]).abs().max() < 1e-12
    assert (v - c[:, 1:]).abs().max() < 1e-12


@pytest.mark.parametrize("arm", [a for a, s in fd.ARMS.items() if a != "static_256"])
def test_every_arm_is_gauge_invariant(arm):
    """No arm may win or lose by breaking the symmetry the task is made of."""
    opt = fd.parse([f"--arm={arm}", "--smoke=1", "--L=10", "--R=4", "--hidden=32"])
    spec = fd.ARMS[arm]
    U, partner, mask = flux_pairs(3, 10, 5, 4, "SU2", _gen(11), n_hops=6)
    g = haar((3, 10, 10), _gen(12))
    V = torch.stack(
        [
            g @ U[:, 0] @ dag(torch.roll(g, -1, 1)),
            g @ U[:, 1] @ dag(torch.roll(g, -1, 2)),
        ],
        1,
    )
    a, b = (fd.Batch(X, partner, mask, opt, spec) for X in (U, V))
    assert torch.equal(a.y, b.y)
    if spec["head"] is None:
        prior = torch.zeros(a.nb.shape[1])
        x, y = (fd.untrained_logits(arm, d, prior) for d in (a, b))
    else:
        torch.manual_seed(0)
        net = fd.Net(opt, spec)
        with torch.no_grad():
            x, y = net(a), net(b)
        assert x.std() > 1e-4  # a constant would pass for the wrong reason
    ok = a.there
    assert (x - y)[ok].abs().max() < 2e-3 * max(1.0, x[ok].abs().max().item())
