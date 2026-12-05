"""Tests for the GELT block, :mod:`gelt.blocks`.

This is the only block variant left. The retired ``blocks_bias`` (the same
block with a learned offset bias on the score instead of RoPE) never produced
a published result and was deleted in the 2026-09-09 cleanup; its four
variant-agnostic cases are ported to the bottom of this file. Two things are
pinned here:

* **gauge equivariance** — ``forward(Ω·W·Ω†, T(Ω·U)) == Ω · forward(W, T(U)) · Ω†``.
* **the optimised attention path against a naive oracle.** The block fuses the
  key/value gather, hoists the Δx = 0 transport slot out of the per-layer
  forward, and folds the RoPE rotation into the query instead of rotating the
  transported keys. All three are algebraic identities, so the oracle written
  out below — two gathers, a concatenation, ``apply_rope`` on K̃, and the plain
  Frobenius score — must agree to machine ε, on the outputs *and* on the
  gradients.
"""

import math

import pytest
import torch

from gelt import (
    SU,
    Z2,
    build_transport_average,
    link_gauge_transformation,
    local_gauge_transformation,
    plaquette_tensor,
    random_links,
)
from gelt.blocks import GELT, GEMHSA, ChannelLift, lattice_extents


def _unitary_omega(L, D, nc, seed):
    """Random unitary Ω of shape (*Λ, nc, nc) in complex128."""
    torch.manual_seed(seed)
    raw = torch.randn(L**D, nc, nc, dtype=torch.float64) + 1j * torch.randn(
        L**D, nc, nc, dtype=torch.float64
    )
    Q, _ = torch.linalg.qr(raw)
    return Q.reshape(*([L] * D), nc, nc)


# ---------------------------------------------------------------------------
# Gauge equivariance of the RoPE variant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", ["relu", "softplus"])
def test_rope_gemhsa_gauge_equivariance_su2(gate):
    torch.manual_seed(7)
    L, D, R, C, H, nc = 4, 2, 2, 3, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), nc, nc, dtype=dtype)
    omega = _unitary_omega(L, D, nc, seed=7)

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=4, gate=gate,
        dtype=dtype,
    ).to(dtype)

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-10), (
        (out_g - expected).abs().max().item()
    )


def test_rope_gemhsa_gauge_equivariance_z2():
    """Z₂ in float64: nc = 1 makes Ω a site-local sign, and the block is real."""
    torch.manual_seed(3)
    L, D, R, C, H = 4, 2, 1, 2, 2
    gg, dtype = Z2(), torch.float64

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), 1, 1, dtype=dtype)
    omega = torch.where(
        torch.rand(*([L] * D), 1, 1) < 0.5,
        torch.tensor(-1.0, dtype=dtype),
        torch.tensor(1.0, dtype=dtype),
    )

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=2, dtype=dtype
    )

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# The optimised attention path vs a naive oracle
# ---------------------------------------------------------------------------


def _oracle_norm(blk, W):
    """The GELT-2 covariant pre-norm written out, independently of
    ``GEMHSA.covariant_norm``: ``Tr W†W`` by einsum, its channel mean, the gain.
    The identity when the block has no ``prenorm``."""
    if not getattr(blk, "prenorm", False):
        return W
    nc = W.shape[-1]
    fro2 = torch.einsum("bc...ij,bc...ij->bc...", W.conj(), W).real
    r = torch.sqrt(fro2.mean(dim=1, keepdim=True) / nc + blk.norm_eps)
    gain = blk.norm_gain.real if blk.norm_gain.is_complex() else blk.norm_gain
    s = gain.view(1, -1, *([1] * (r.dim() - 2))) / r
    return W * s[..., None, None]


def _oracle_weight(blk, alpha):
    """``α`` → the weight the value path applies, ``(B, H, d|1, n_off, *Λ)``:
    ``α`` broadcast over channels, times ``κ[h, c, n]`` when the block has a
    static kernel."""
    w = alpha.unsqueeze(2)
    if getattr(blk, "static_kernel", False):
        kappa = blk.kappa.real if blk.kappa.is_complex() else blk.kappa
        w = w * kappa.view(1, blk.H, blk.d_qkv, blk.n_offsets, *([1] * blk.D))
    return w


def _oracle_forward(blk, W, T):
    """The pre-optimisation pipeline, written out: two gathers + a concat, the
    identity slot prepended inside the block, ``apply_rope`` on the transported
    keys, and the Frobenius score over channels and colour at once."""
    B, nc = W.shape[0], W.shape[-1]
    spatial = T.shape[2:-2]
    ident = (
        torch.eye(nc, dtype=T.dtype)
        .view(1, 1, *([1] * blk.D), nc, nc)
        .expand(B, 1, *spatial, nc, nc)
    )
    T_full = torch.cat([ident, T], dim=1)
    T_dag_full = torch.cat([ident, blk.gaugegroup.dagger(T)], dim=1)

    W_aug = blk.augment(_oracle_norm(blk, W))
    trailing = W_aug.shape[2:]
    QKV = torch.matmul(
        blk.w_QKV.view(4 * blk.H * blk.d_qkv, blk.C_prime),
        W_aug.view(B, blk.C_prime, -1),
    ).view(B, 4, blk.H, blk.d_qkv, *trailing)
    Q, K, V, Q_v = QKV.unbind(dim=1)

    idx = tuple(blk._nbr_idx[k] for k in range(blk.D))
    nb = (slice(None),) * 3 + idx + (slice(None), slice(None))
    KV_tilde = blk.transport(
        torch.cat((K[nb], V[nb]), dim=2), T_full, T_dag_full
    )
    K_tilde, V_tilde = KV_tilde.split(blk.d_qkv, dim=2)
    K_tilde = blk.apply_rope(K_tilde)

    score = (Q.unsqueeze(3).conj() * K_tilde).sum(dim=(2, -2, -1)).real
    score = score / math.sqrt(blk.d_qkv * nc)
    # Written out independently of GEMHSA.offset_weights — an oracle that called
    # the module's own dispatch would not be checking anything.
    if blk.alpha_mode == "softmax":
        alpha = torch.softmax(score, dim=2)
    elif blk.alpha_mode == "signed_bounded":
        alpha = torch.tanh(score) / blk.n_offsets
    elif blk.alpha_mode == "signed_l1":
        alpha = score / score.abs().sum(dim=2, keepdim=True).clamp_min(1e-12)
    else:
        alpha = score / blk.n_offsets
    V_weighted = (
        _oracle_weight(blk, alpha).unsqueeze(-1).unsqueeze(-1) * V_tilde
    ).sum(dim=3)
    out = torch.matmul(blk.gaugegroup.dagger(Q_v), V_weighted)

    HD = blk.H * blk.d_qkv
    W_mix = torch.matmul(blk.w_mix.view(blk.C, HD), out.reshape(B, HD, -1)).view(
        B, blk.C, *trailing
    )
    tr = W_mix.diagonal(dim1=-2, dim2=-1).sum(-1).real / nc
    g = (
        torch.nn.functional.softplus(tr)
        if blk.gate == "softplus"
        else torch.nn.functional.relu(tr)
    )
    return W + g.unsqueeze(-1).unsqueeze(-1) * W_mix, score, alpha


@pytest.mark.parametrize(
    "alpha_mode", ["softmax", "signed", "signed_bounded", "signed_l1"]
)
@pytest.mark.parametrize(
    "group, dtype, D, R, d_qkv",
    [
        (SU(2), torch.complex128, 3, 2, 6),
        (SU(3), torch.complex128, 2, 2, 4),
        (Z2(), torch.float64, 2, 2, 2),
    ],
)
def test_rope_attend_matches_naive_oracle(group, dtype, D, R, d_qkv, alpha_mode):
    torch.manual_seed(0)
    L, B, C, H = 4, 2, 6, 2
    nc = group.nc
    U = torch.stack([random_links(L, D, group, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, group)
    blk = GEMHSA(
        group, L, D, R, d_input=C, nhead=H, d_qkv=d_qkv, dtype=dtype,
        alpha_mode=alpha_mode,
    )
    blk.store_attention = True

    W_fast = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype, requires_grad=True)
    W_ref = W_fast.detach().clone().requires_grad_(True)

    fast = blk(W_fast, T)
    ref, score_ref, alpha_ref = _oracle_forward(blk, W_ref, T)

    assert torch.allclose(fast, ref, atol=1e-12)
    assert torch.allclose(blk._last_score, score_ref, atol=1e-12)
    assert torch.allclose(blk._last_alpha, alpha_ref, atol=1e-12)

    fast.abs().pow(2).sum().backward()
    ref.abs().pow(2).sum().backward()
    assert torch.allclose(W_fast.grad, W_ref.grad, atol=1e-11)


def test_prepending_the_self_offset_is_optional():
    """``GELT.attn`` prepends the Δx = 0 slot once; a layer handed the full table
    must not prepend it again, and both routes must agree exactly."""
    torch.manual_seed(1)
    L, D, R, B, C, H = 4, 3, 1, 2, 4, 2
    gg, dtype = SU(2), torch.complex128
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype)
    W = torch.randn(B, C, *([L] * D), 2, 2, dtype=dtype)

    T_full, T_dag_full = blk.prepend_self_offset(T)
    assert T_full.shape[1] == blk.n_offsets
    assert torch.equal(blk(W, T), blk(W, T_full, T_dag_full))

    with pytest.raises(ValueError, match="identity already prepended"):
        blk(W, T[:, :-1])


def test_introspection_is_off_by_default():
    """The stashes cost a GPU sync and a reduction over the offset-expanded
    tensors, so training must not pay for them unless asked."""
    torch.manual_seed(1)
    L, D, R, B, C = 4, 2, 1, 1, 3
    gg, dtype = SU(2), torch.complex128
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    model = GELT(
        gaugegroup=gg, L=L, D=D, R=R, nhead=2, gemhsa_layers=2, d_qkv=4,
        dtype=dtype, mlp_hidden=4, mlp_out=1, reduction="none",
        mlp_zero_init=False, d_model=C, in_channels=1,
    )
    W = torch.randn(B, 1, *([L] * D), 2, 2, dtype=dtype)

    model(W, T)
    layer = model.gemhsa_models[0]
    assert not hasattr(layer, "_last_alpha")
    assert not hasattr(layer, "_last_W_act_norm")

    model.set_introspection(store_attention=True, diagnostics=True)
    model(W, T)
    for layer in model.gemhsa_models:
        assert layer._last_alpha.shape[:2] == (B, 2)
        assert isinstance(layer._last_W_act_norm, float)


# ---------------------------------------------------------------------------
# The offset gather's hand-written backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [None, 1])
def test_offset_gather_backward_matches_autograd(budget, monkeypatch):
    """``_OffsetGather`` keeps autograd's forward and replaces its backward (an
    atomic scatter-add) with the equivalent gather + reduction. ``budget=1``
    forces one offset per chunk, which must only change the summation order."""
    from gelt.blocks import _OffsetGather
    import gelt.blocks as br

    if budget is not None:
        monkeypatch.setattr(br, "_GRAD_GATHER_BUDGET", budget)

    torch.manual_seed(0)
    L, D, R, B, C, dq, nc = 5, 3, 2, 2, 3, 4, 2
    blk = GEMHSA(SU(nc), L, D, R, d_input=C, nhead=2, d_qkv=dq,
                 dtype=torch.complex128)

    X = torch.randn(B, 2, dq, L, L, L, nc, nc, dtype=torch.complex128)
    Xf = X.clone().requires_grad_(True)
    Xr = X.clone().requires_grad_(True)

    fast = _OffsetGather.apply(Xf, blk._nbr_idx, blk._nbr_idx_inv)
    indexer = (
        (slice(None),) * 3
        + tuple(blk._nbr_idx[k] for k in range(D))
        + (slice(None), slice(None))
    )
    ref = Xr[indexer]
    assert torch.equal(fast, ref)

    weight = torch.randn_like(fast)
    (fast * weight).real.sum().backward()
    (ref * weight).real.sum().backward()
    assert torch.allclose(Xf.grad, Xr.grad, atol=1e-13)


def test_offset_gather_inverse_index_is_the_forward_index_reversed():
    """The gradient index is the forward one with the offsets negated; if the two
    buffers ever disagree the gradient is silently wrong at every mixed-sign
    offset, which no shape check would catch."""
    L, D, R = 6, 3, 2
    blk = GEMHSA(SU(2), L, D, R, d_input=2, nhead=1, d_qkv=2,
                 dtype=torch.complex128)
    coords = torch.meshgrid(*[torch.arange(L) for _ in range(D)], indexing="ij")
    for i, off in enumerate(blk.offsets):
        for d in range(D):
            assert torch.equal(blk._nbr_idx[d, i], (coords[d] + off[d]) % L)
            assert torch.equal(blk._nbr_idx_inv[d, i], (coords[d] - off[d]) % L)


def test_grad_checkpointing_gives_the_same_gradients():
    """``train_glueball.py`` runs with ``GRAD_CHECKPOINT=True``, so the layer
    forward is replayed inside the backward. ``_OffsetGather`` is a custom
    autograd Function and the Δx = 0 prepend now happens outside the checkpointed
    region — both are places where a checkpointed run could diverge from a plain
    one without any error being raised."""
    torch.manual_seed(2)
    L, D, R, B = 4, 3, 1, 2
    gg, dtype = SU(2), torch.complex128
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W = torch.randn(B, 3, *([L] * D), 2, 2, dtype=dtype)

    grads = []
    for ckpt in (False, True):
        torch.manual_seed(5)
        model = GELT(
            gaugegroup=gg, L=L, D=D, R=R, nhead=2, gemhsa_layers=3, d_qkv=4,
            dtype=dtype, mlp_hidden=8, mlp_out=1, reduction="none",
            mlp_zero_init=False, d_model=6, in_channels=3,
            grad_checkpoint=ckpt,
        )
        model.train()  # checkpointing is active only in training mode
        out = model(W, T)
        out.pow(2).sum().backward()
        grads.append([p.grad.clone() for p in model.parameters()])

    for plain, checkpointed in zip(*grads):
        assert torch.allclose(plain, checkpointed, atol=1e-12)


# ---------------------------------------------------------------------------
# Ported from the deleted tests/test_blocks.py (which covered the retired
# ``blocks_bias`` variant): shape/finiteness, the front-end ChannelLift, the
# widened residual stream, and the real-valued Z₂ path. They are variant-
# agnostic — nothing here touches the positional encoding — so the guarantees
# move to the one block that remains.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Shape / finiteness / backward
# ---------------------------------------------------------------------------


def test_gemhsa_shape_preserved_and_backward_finite():
    """Output shape == input shape; forward + backward produce finite tensors."""
    torch.manual_seed(0)
    L, D, R, C, H, nc = 4, 2, 2, 4, 2, 3
    gg = SU(nc)
    B = 2

    U_batch = random_links(L=L, D=D, gaugegroup=gg, N=B)
    # Exercise the batched DP path directly: one pass over the whole (B, D, *Λ, nc, nc).
    T = build_transport_average(U_batch, R=R, gaugegroup=gg)

    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=torch.complex64, requires_grad=True)
    block = GEMHSA(gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H)

    out = block(W, T)
    assert out.shape == W.shape

    out.abs().sum().backward()
    assert torch.isfinite(W.grad).all()
    for name, p in block.named_parameters():
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"


# ---------------------------------------------------------------------------
# Z2 sanity (abelian — the bug would have hidden here)
# ---------------------------------------------------------------------------



def test_channel_lift_identity_extend_init():
    """Identity-extend init: first c_in output channels copy the input verbatim,
    the rest are zero. Makes ``d_model == d_input`` a no-op at init."""
    torch.manual_seed(0)
    c_in, c_out = 3, 8
    lift = ChannelLift(c_in, c_out, dtype=torch.complex64)
    W = torch.randn(2, c_in, 4, 4, 2, 2, dtype=torch.complex64)
    out = lift(W)
    assert out.shape == (2, c_out, 4, 4, 2, 2)
    assert torch.allclose(out[:, :c_in], W)
    assert torch.all(out[:, c_in:] == 0)


def test_gelt_d_model_widened_gauge_equivariant():
    """GELT with d_model > d_input stays gauge-equivariant end-to-end.

    The internal residual stream is wider than the plaquette input; the
    front-end ChannelLift must not break the W → Ω W Ω† transformation.
    """
    torch.manual_seed(13)
    L, D, R, nc = 4, 2, 2, 2
    gg = SU(nc)
    dtype = torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    P = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)

    # Build plaquette input (D(D-1)/2 = 1 channel for D=2). The trace is a
    # gauge invariant, so we test by comparing scalar outputs at sites.
    from gelt.lattice import plaquette_tensor

    X = plaquette_tensor(U.unsqueeze(0), gg)  # (1, n_pairs, *Λ, nc, nc)

    omega = _unitary_omega(L, D, nc, seed=13)
    U_g = link_gauge_transformation(U, omega, gg)
    X_g = plaquette_tensor(U_g.unsqueeze(0), gg)
    P_g = build_transport_average(U_g.unsqueeze(0), R=R, gaugegroup=gg)

    model = GELT(
        gaugegroup=gg,
        L=L,
        D=D,
        R=R,
        nhead=2,
        gemhsa_layers=2,
        d_qkv=4,
        dtype=dtype,
        d_model=8,
        reduction="none",
    )

    y = model(X, P)
    y_g = model(X_g, P_g)
    # GELT readout is gauge invariant: y == y_g.
    assert torch.allclose(
        y, y_g, atol=1e-9
    ), f"max diff = {(y - y_g).abs().max().item():.3e}"


# ── Non-cubic lattices ──────────────────────────────────────────────────────
# The block's two neighbour index maps were the only thing in it that assumed a
# cube; the Z₂ vortex probe feeds a 48 × 24 × 24 lattice whole
# (notes/where_attention_can_win.md §9.5). What is pinned here is that the
# per-axis modulus is right and that the cubic path is untouched.

def test_lattice_extents_accepts_an_int_or_a_sequence():
    assert lattice_extents(8, 3) == (8, 8, 8)
    assert lattice_extents((48, 24, 24), 3) == (48, 24, 24)
    assert lattice_extents([10, 6], 2) == (10, 6)
    with pytest.raises(ValueError, match="sequence of D = 3"):
        lattice_extents((48, 24), 3)
    with pytest.raises(ValueError, match="positive"):
        lattice_extents((48, 0, 24), 3)


def test_neighbour_maps_wrap_each_axis_by_its_own_extent():
    """Against a brute-force construction, on a lattice with three extents."""
    gg, D, R = Z2(), 3, 2
    extents = (7, 4, 5)
    block = GEMHSA(gaugegroup=gg, L=extents, D=D, R=R, d_input=3, nhead=1,
                   d_qkv=6, dtype=torch.float32)
    assert block.extents == extents
    for i, off in enumerate(block.offsets):
        for d in range(D):
            axis = torch.arange(extents[d])
            shape = [1] * D
            shape[d] = extents[d]
            expect = (axis.view(shape) + off[d]) % extents[d]
            expect_inv = (axis.view(shape) - off[d]) % extents[d]
            assert torch.equal(block._nbr_idx[d, i], expect.expand(extents))
            assert torch.equal(block._nbr_idx_inv[d, i], expect_inv.expand(extents))


def test_an_int_and_the_equivalent_tuple_are_bit_identical():
    """The cubic shorthand must not have become a different code path."""
    gg, L, D, R, B = Z2(), 5, 3, 1, 2
    torch.manual_seed(11)
    U = random_links(L=L, D=D, gaugegroup=gg, dtype=torch.float32, N=B)
    T = build_transport_average(U, R=R, gaugegroup=gg)
    W = torch.randn(B, 3, *([L] * D), 1, 1, dtype=torch.float32)
    kw = dict(gaugegroup=gg, D=D, R=R, nhead=1, gemhsa_layers=2, d_qkv=6,
              dtype=torch.float32, reduction="none", in_channels=3, d_model=6,
              mlp_zero_init=False)
    torch.manual_seed(3)
    a = GELT(L=L, **kw)
    torch.manual_seed(3)
    b = GELT(L=(L, L, L), **kw)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a(W, T), b(W, T))


def test_non_cubic_readout_is_gauge_invariant_z2():
    """A 3D box with three different extents, the shape the vortex probe feeds."""
    gg, D, R, B = Z2(), 3, 2, 2
    extents = (10, 6, 4)
    torch.manual_seed(13)
    # Built directly rather than via random_links, which takes one spatial L
    # plus an optional Lt and so cannot make three different extents.
    U = (torch.randint(0, 2, (B, D, *extents, 1, 1)).to(torch.float32) * 2 - 1)
    W = plaquette_tensor(U, gg)
    T = build_transport_average(U, R=R, gaugegroup=gg)
    model = GELT(gaugegroup=gg, L=extents, D=D, R=R, nhead=2, gemhsa_layers=2,
                 d_qkv=6, dtype=torch.float32, reduction="none", in_channels=3,
                 d_model=8, mlp_zero_init=False)
    out = model(W, T)
    assert out.shape == (B, *extents)

    omega = (torch.randint(0, 2, (*extents, 1, 1)).to(torch.float32) * 2 - 1)
    Ug = torch.stack([link_gauge_transformation(U[b], omega, gg) for b in range(B)])
    out_g = model(plaquette_tensor(Ug, gg), build_transport_average(Ug, R=R, gaugegroup=gg))
    assert torch.allclose(out, out_g, atol=1e-6)


def test_gelt_z2_real_forward_backward():
    """Full GELT supports real-valued Z2 models without forcing complex kernels."""
    torch.manual_seed(5)
    L, D, R, B = 4, 2, 1, 2
    gg = Z2()
    dtype = torch.float32

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype, N=B)
    T = build_transport_average(U, R=R, gaugegroup=gg)
    W = torch.randn(B, D * (D - 1) // 2, *([L] * D), 1, 1, dtype=dtype)

    model = GELT(
        gaugegroup=gg,
        L=L,
        D=D,
        R=R,
        nhead=1,
        gemhsa_layers=1,
        d_qkv=2,
        dtype=dtype,
        reduction="none",
    )
    out = model(W, T)
    assert out.shape == (B, L, L)
    assert out.dtype == dtype

    out.square().mean().backward()
    for name, p in model.named_parameters():
        assert (
            p.grad is None or torch.isfinite(p.grad).all()
        ), f"non-finite grad on {name}"


# ---------------------------------------------------------------------------
# The frozen-α ablation (notes/m1_probe.md WP-A)
# ---------------------------------------------------------------------------
#
# ``alpha_mode="frozen"`` replaces the input-dependent softmax over offsets with
# a learned (H, n_offsets) logit table. Everything else — transport, value path,
# channel mix, L-Act, residual — is the same code, so these cases pin exactly
# the two properties the M1 reading rests on: the arm is still *equivariant*,
# and its α is still a convex combination that *does not look at the input*.


def _frozen_oracle_forward(blk, W, T):
    """``attend_frozen`` written out: one gather, one transport, the α-weighted
    sum and ``Q_v†·Ṽ``, with the identity slot prepended by hand. Mirrors
    :func:`_oracle_forward` with steps 3/4 (RoPE score + softmax) deleted."""
    B, nc = W.shape[0], W.shape[-1]
    spatial = T.shape[2:-2]
    ident = (
        torch.eye(nc, dtype=T.dtype)
        .view(1, 1, *([1] * blk.D), nc, nc)
        .expand(B, 1, *spatial, nc, nc)
    )
    T_full = torch.cat([ident, T], dim=1)
    T_dag_full = torch.cat([ident, blk.gaugegroup.dagger(T)], dim=1)

    W_aug = blk.augment(_oracle_norm(blk, W))
    trailing = W_aug.shape[2:]
    QKV = torch.matmul(
        blk.w_QKV.view(2 * blk.H * blk.d_qkv, blk.C_prime),
        W_aug.view(B, blk.C_prime, -1),
    ).view(B, 2, blk.H, blk.d_qkv, *trailing)
    V, Q_v = QKV.unbind(dim=1)

    idx = tuple(blk._nbr_idx[k] for k in range(blk.D))
    nb = (slice(None),) * 3 + idx + (slice(None), slice(None))
    V_tilde = blk.transport(V[nb], T_full, T_dag_full)

    alpha = torch.softmax(blk.alpha_logits, dim=1)  # (H, n_off)
    alpha = alpha.view(1, blk.H, blk.n_offsets, *([1] * blk.D))
    V_weighted = (
        _oracle_weight(blk, alpha).unsqueeze(-1).unsqueeze(-1) * V_tilde
    ).sum(dim=3)
    out = torch.matmul(blk.gaugegroup.dagger(Q_v), V_weighted)

    HD = blk.H * blk.d_qkv
    W_mix = torch.matmul(blk.w_mix.view(blk.C, HD), out.reshape(B, HD, -1)).view(
        B, blk.C, *trailing
    )
    tr = W_mix.diagonal(dim1=-2, dim2=-1).sum(-1).real / nc
    g = (
        torch.nn.functional.softplus(tr)
        if blk.gate == "softplus"
        else torch.nn.functional.relu(tr)
    )
    return W + g.unsqueeze(-1).unsqueeze(-1) * W_mix, alpha


@pytest.mark.parametrize(
    "group, dtype, D, R, d_qkv",
    [
        (SU(2), torch.complex128, 3, 2, 6),
        (SU(3), torch.complex128, 2, 2, 4),
        (Z2(), torch.float64, 2, 2, 2),
    ],
)
def test_frozen_attend_matches_naive_oracle(group, dtype, D, R, d_qkv):
    torch.manual_seed(0)
    L, B, C, H = 4, 2, 6, 2
    nc = group.nc
    U = torch.stack([random_links(L, D, group, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, group)
    blk = GEMHSA(
        group, L, D, R, d_input=C, nhead=H, d_qkv=d_qkv, dtype=dtype,
        alpha_mode="frozen",
    )
    blk.store_attention = True

    W_fast = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype, requires_grad=True)
    W_ref = W_fast.detach().clone().requires_grad_(True)

    fast = blk(W_fast, T)
    ref, alpha_ref = _frozen_oracle_forward(blk, W_ref, T)

    assert torch.allclose(fast, ref, atol=1e-12)
    assert torch.allclose(blk._last_alpha, alpha_ref.expand_as(blk._last_alpha))

    fast.abs().pow(2).sum().backward()
    ref.abs().pow(2).sum().backward()
    assert torch.allclose(W_fast.grad, W_ref.grad, atol=1e-11)


@pytest.mark.parametrize("gate", ["relu", "softplus"])
def test_frozen_gemhsa_gauge_equivariance_su2(gate):
    torch.manual_seed(7)
    L, D, R, C, H, nc = 4, 2, 2, 3, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), nc, nc, dtype=dtype)
    omega = _unitary_omega(L, D, nc, seed=7)

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=4, gate=gate,
        dtype=dtype, alpha_mode="frozen",
    ).to(dtype)

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-10), (
        (out_g - expected).abs().max().item()
    )


def test_frozen_gemhsa_gauge_equivariance_z2():
    """Z₂ in float64: nc = 1 makes Ω a site-local sign, and the block is real."""
    torch.manual_seed(3)
    L, D, R, C, H = 4, 2, 1, 2, 2
    gg, dtype = Z2(), torch.float64

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), 1, 1, dtype=dtype)
    omega = torch.where(
        torch.rand(*([L] * D), 1, 1) < 0.5,
        torch.tensor(-1.0, dtype=dtype),
        torch.tensor(1.0, dtype=dtype),
    )

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=2, dtype=dtype,
        alpha_mode="frozen",
    )

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-12)


def test_frozen_alpha_does_not_depend_on_the_input():
    """The whole point of the arm: α is the same for two different fields on the
    same links, is a probability distribution over the offset axis, and the
    softmax arm — same weights, same data — is *not* input-independent.

    The contrast is the test. Without it, a frozen arm that silently kept a
    data path would still pass "α sums to one".
    """
    torch.manual_seed(21)
    L, D, R, B, C, H, nc = 4, 3, 1, 2, 4, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W1 = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)
    W2 = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    alphas = {}
    for mode in ("frozen", "softmax"):
        blk = GEMHSA(
            gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype, alpha_mode=mode
        )
        blk.store_attention = True
        blk(W1, T)
        a1 = blk._last_alpha.clone()
        blk(W2, T)
        alphas[mode] = (a1, blk._last_alpha.clone())

    a1, a2 = alphas["frozen"]
    assert torch.equal(a1, a2)
    # …and still a convex combination over offsets — the ablation removes M1
    # (input-dependence) without removing M2 (boundedness).
    assert (a1 >= 0).all()
    assert torch.allclose(a1.sum(dim=2), torch.ones_like(a1.sum(dim=2)))

    s1, s2 = alphas["softmax"]
    assert (s1 - s2).abs().max() > 1e-6


def test_frozen_mode_allocates_no_score_path():
    """No Q_s, no K, no RoPE frequency — and nothing left without a gradient.

    A frozen arm that kept the score projections allocated-but-unused would
    report a parameter count it does not use, which is exactly what a
    matched-parameter ablation must not do.
    """
    torch.manual_seed(2)
    L, D, R, B, C, H, nc = 4, 3, 1, 1, 3, 2, 2
    gg, dtype = SU(nc), torch.complex64

    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype,
                 alpha_mode="frozen")
    assert blk.n_proj == 2 and blk.w_QKV.shape[0] == 2
    assert not hasattr(blk, "rope_freq")
    assert blk.alpha_logits.shape == (H, blk.n_offsets)

    blk(W, T).abs().pow(2).sum().backward()
    dead = [n for n, p in blk.named_parameters() if p.grad is None]
    assert dead == [], f"parameters with no gradient: {dead}"

    ref = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype)
    assert ref.n_proj == 4 and hasattr(ref, "rope_freq")


def test_gelt_frozen_alpha_gauge_invariant_readout():
    """The full stack in the ablated mode: the per-site readout is invariant."""
    torch.manual_seed(13)
    L, D, R, nc = 4, 2, 2, 2
    gg, dtype = SU(nc), torch.complex128

    from gelt.lattice import plaquette_tensor

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    X = plaquette_tensor(U.unsqueeze(0), gg)
    P = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)

    omega = _unitary_omega(L, D, nc, seed=13)
    U_g = link_gauge_transformation(U, omega, gg)
    X_g = plaquette_tensor(U_g.unsqueeze(0), gg)
    P_g = build_transport_average(U_g.unsqueeze(0), R=R, gaugegroup=gg)

    model = GELT(
        gaugegroup=gg, L=L, D=D, R=R, nhead=2, gemhsa_layers=2, d_qkv=4,
        dtype=dtype, d_model=8, reduction="none", mlp_zero_init=False,
        alpha_mode="frozen",
    )
    y, y_g = model(X, P), model(X_g, P_g)
    assert torch.allclose(y, y_g, atol=1e-9), (y - y_g).abs().max().item()


# ---------------------------------------------------------------------------
# The signed-α modes (notes/m1_probe.md §8 — decomposing what the softmax does)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha_mode", ["signed", "signed_bounded", "signed_l1"])
@pytest.mark.parametrize("gate", ["relu", "softplus"])
def test_signed_modes_are_gauge_equivariant_su2(alpha_mode, gate):
    """Dropping the softmax changes the weights, not the equivariance argument:
    α is still a real scalar per (head, offset, site) multiplying terms that are
    each equivariant, and any real linear combination of those is too."""
    torch.manual_seed(7)
    L, D, R, C, H, nc = 4, 2, 2, 3, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), nc, nc, dtype=dtype)
    omega = _unitary_omega(L, D, nc, seed=7)

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=4, gate=gate,
        dtype=dtype, alpha_mode=alpha_mode,
    ).to(dtype)

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-10), (
        (out_g - expected).abs().max().item()
    )


@pytest.mark.parametrize("alpha_mode", ["signed", "signed_bounded", "signed_l1"])
def test_signed_modes_are_gauge_equivariant_z2(alpha_mode):
    torch.manual_seed(3)
    L, D, R, C, H = 4, 2, 1, 2, 2
    gg, dtype = Z2(), torch.float64

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), 1, 1, dtype=dtype)
    omega = torch.where(
        torch.rand(*([L] * D), 1, 1) < 0.5,
        torch.tensor(-1.0, dtype=dtype),
        torch.tensor(1.0, dtype=dtype),
    )
    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=2, dtype=dtype,
        alpha_mode=alpha_mode,
    )
    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    assert torch.allclose(
        out_g, local_gauge_transformation(out, omega, gg), atol=1e-12
    )


def test_signed_modes_drop_convexity_but_keep_the_input_and_the_budget():
    """The three properties the decomposition rests on.

    α must actually take both signs (or the mode is a relabelled softmax), it
    must still depend on the input (or it is a relabelled frozen arm), and the
    parameter count must be *identical* to the softmax arm — the whole point is
    that this is one nonlinearity removed, not a different model, so no
    matched-parameter argument is needed for it at all.
    """
    torch.manual_seed(21)
    L, D, R, B, C, H, nc = 4, 3, 1, 2, 4, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W1 = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)
    W2 = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    def dofs(m):
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters())

    ref = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype)
    for mode in ("signed", "signed_bounded", "signed_l1"):
        blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype,
                     alpha_mode=mode)
        blk.store_attention = True
        assert dofs(blk) == dofs(ref), mode

        blk(W1, T)
        a1 = blk._last_alpha.clone()
        blk(W2, T)
        a2 = blk._last_alpha
        assert (a1 < 0).any() and (a1 > 0).any(), f"{mode}: α is single-signed"
        assert (a1 - a2).abs().max() > 1e-9, f"{mode}: α ignores the input"
        # …and it is *not* a convex combination, which is what separates these
        # two modes from both "softmax" and "frozen".
        assert (a1.sum(dim=2) - 1.0).abs().max() > 1e-3, mode

    # "signed_bounded" is bounded by construction, "signed" is not constrained.
    blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype,
                 alpha_mode="signed_bounded")
    blk.store_attention = True
    blk(W1, T)
    assert blk._last_alpha.abs().max() <= 1.0 / blk.n_offsets + 1e-12


def test_signed_l1_keeps_the_softmax_unit_gain():
    """``Σ_n |α_n| = 1`` per site, which is what separates it from the other two
    signed modes: the softmax's gain, with the sign freed. Without it, "signed"
    means "signed *and* unnormalised" and the comparison confounds them."""
    torch.manual_seed(5)
    L, D, R, B, C, H, nc = 4, 3, 1, 2, 4, 2, 2
    gg, dtype = SU(nc), torch.complex128
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=4, dtype=dtype,
                 alpha_mode="signed_l1")
    blk.store_attention = True
    blk(W, T)
    a = blk._last_alpha
    assert torch.allclose(a.abs().sum(dim=2), torch.ones_like(a.sum(dim=2)),
                          atol=1e-10)
    assert (a < 0).any()
    # The softmax arm has Σ α = 1 with α ≥ 0; this one has Σ|α| = 1 and both
    # signs. The two coincide only if no weight is ever negative.
    assert (a.sum(dim=2) - 1.0).abs().max() > 1e-3


# ---------------------------------------------------------------------------
# GELT-2: static kernel × attention, covariant pre-norm (thesis_record §5.7)
# ---------------------------------------------------------------------------
#
# Two options, both off by default. ``static_kernel`` multiplies the head's
# offset weights by a free signed table κ[h, c, n]; ``prenorm`` divides the
# block's input by a gauge-invariant per-site RMS. Pinned here: the optimised
# path against the written-out oracle, equivariance, that κ ≡ 1 *is* the
# published block, that κ reaches a signed difference no convex α can, that the
# normalised sublayer is degree 0 in its input, and that the stack's increments
# stop growing with the field.

GELT2_FLAGS = [(True, False), (False, True), (True, True)]


def _randomise_gelt2(module, seed):
    """Move κ off 1 (signed) and the gains off 1, so a test that passes is not
    passing because the new parameters sit at their identity values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("kappa"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64))
            elif name.endswith("norm_gain"):
                p.copy_(0.5 + torch.rand(p.shape, generator=g, dtype=torch.float64))


def _dofs(m):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters())


@pytest.mark.parametrize("static_kernel, prenorm", GELT2_FLAGS)
@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
@pytest.mark.parametrize(
    "group, dtype, D, R, d_qkv",
    [
        (SU(2), torch.complex128, 3, 2, 6),
        (SU(3), torch.complex128, 2, 2, 4),
        (Z2(), torch.float64, 2, 2, 2),
    ],
)
def test_gelt2_attend_matches_naive_oracle(
    group, dtype, D, R, d_qkv, alpha_mode, static_kernel, prenorm
):
    torch.manual_seed(0)
    L, B, C, H = 4, 2, 6, 2
    nc = group.nc
    U = torch.stack([random_links(L, D, group, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, group)
    blk = GEMHSA(
        group, L, D, R, d_input=C, nhead=H, d_qkv=d_qkv, dtype=dtype,
        alpha_mode=alpha_mode, static_kernel=static_kernel, prenorm=prenorm,
    )
    _randomise_gelt2(blk, seed=1)
    blk.store_attention = True

    W_fast = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype, requires_grad=True)
    W_ref = W_fast.detach().clone().requires_grad_(True)

    fast = blk(W_fast, T)
    if alpha_mode == "frozen":
        ref, alpha_ref = _frozen_oracle_forward(blk, W_ref, T)
        assert torch.allclose(blk._last_alpha, alpha_ref.expand_as(blk._last_alpha))
    else:
        ref, _, alpha_ref = _oracle_forward(blk, W_ref, T)
        assert torch.allclose(blk._last_alpha, alpha_ref, atol=1e-12)
    assert torch.allclose(fast, ref, atol=1e-12), (fast - ref).abs().max().item()

    fast.abs().pow(2).sum().backward()
    ref.abs().pow(2).sum().backward()
    assert torch.allclose(W_fast.grad, W_ref.grad, atol=1e-11)


@pytest.mark.parametrize("static_kernel, prenorm", GELT2_FLAGS)
@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
@pytest.mark.parametrize("gate", ["relu", "softplus"])
def test_gelt2_gemhsa_gauge_equivariance_su2(gate, alpha_mode, static_kernel, prenorm):
    torch.manual_seed(7)
    L, D, R, C, H, nc = 4, 2, 2, 3, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), nc, nc, dtype=dtype)
    omega = _unitary_omega(L, D, nc, seed=7)

    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    # .to(dtype) casts κ and the gains to complex: the .real fallbacks are
    # exercised here as well.
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=4, gate=gate,
        dtype=dtype, alpha_mode=alpha_mode, static_kernel=static_kernel,
        prenorm=prenorm,
    ).to(dtype)
    _randomise_gelt2(block, seed=3)

    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    expected = local_gauge_transformation(out, omega, gg)
    assert torch.allclose(out_g, expected, atol=1e-10), (
        (out_g - expected).abs().max().item()
    )


@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
def test_gelt2_gemhsa_gauge_equivariance_z2(alpha_mode):
    torch.manual_seed(3)
    L, D, R, C, H = 4, 2, 1, 2, 2
    gg, dtype = Z2(), torch.float64

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, C, *([L] * D), 1, 1, dtype=dtype)
    omega = torch.where(
        torch.rand(*([L] * D), 1, 1) < 0.5,
        torch.tensor(-1.0, dtype=dtype),
        torch.tensor(1.0, dtype=dtype),
    )
    T = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    T_g = build_transport_average(
        link_gauge_transformation(U, omega, gg).unsqueeze(0), R=R, gaugegroup=gg
    )
    block = GEMHSA(
        gaugegroup=gg, L=L, D=D, R=R, d_input=C, nhead=H, d_qkv=2, dtype=dtype,
        alpha_mode=alpha_mode, static_kernel=True, prenorm=True,
    )
    _randomise_gelt2(block, seed=4)
    out = block(W, T)
    out_g = block(local_gauge_transformation(W, omega, gg), T_g)
    assert torch.allclose(
        out_g, local_gauge_transformation(out, omega, gg), atol=1e-12
    )


@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
def test_unit_kappa_is_the_published_block(alpha_mode):
    """κ ≡ 1 at initialisation, allocated after every random draw: a
    static-kernel block built from the same seed has the same weights bit for
    bit, and the same output up to the order of the sum over offsets (the
    product materialises a per-channel weight, so the reduction runs over a
    differently laid-out tensor — 1e-16 in complex128, not 0). So a GELT-2 run
    starts where GELT starts, and any difference after training is what κ
    learned."""
    L, D, R, B, C, H, nc = 4, 3, 2, 2, 4, 2, 2
    gg, dtype = SU(nc), torch.complex128
    torch.manual_seed(11)
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    blocks = []
    for sk in (False, True):
        torch.manual_seed(5)
        blocks.append(GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=6,
                             dtype=dtype, alpha_mode=alpha_mode, static_kernel=sk))
    ref, new = blocks
    assert torch.equal(ref.w_QKV, new.w_QKV) and torch.equal(ref.w_mix, new.w_mix)
    assert torch.equal(new.kappa, torch.ones_like(new.kappa))
    assert torch.allclose(ref(W, T), new(W, T), rtol=0, atol=1e-14)


def test_static_kernel_reaches_a_signed_difference():
    """The convexity constraint is gone: with α uniform (frozen, logits 0) one
    aggregation of a static-kernel head is the covariant central difference

        U₁(x) W(x+1̂) U₁†(x) − U₁†(x−1̂) W(x−1̂) U₁(x−1̂),

    built from the links directly, not from ``build_transport_average``. A
    convex α can only average, so no softmax head can produce it in one
    aggregation (that is §5.3's "forbidding signed combinations inside one
    aggregation"); here it is one κ row."""
    torch.manual_seed(17)
    L, D, R, nc = 4, 2, 1, 2
    gg, dtype = SU(nc), torch.complex128
    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    W = torch.randn(1, *([L] * D), nc, nc, dtype=dtype)
    T_full, T_dag_full = None, None

    blk = GEMHSA(gg, L, D, R, d_input=1, nhead=1, d_qkv=2, dtype=dtype,
                 alpha_mode="frozen", static_kernel=True)
    plus, minus = blk.offsets.index((1, 0)), blk.offsets.index((-1, 0))
    with torch.no_grad():
        blk.alpha_logits.zero_()                       # α = 1/n_off everywhere
        blk.kappa.zero_()
        blk.kappa[0, 0, plus] = blk.n_offsets
        blk.kappa[0, 0, minus] = -blk.n_offsets
    T_full, T_dag_full = blk.prepend_self_offset(
        build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    )
    # V carries W in channel 0, Q_v the identity: the bilinear is then 1†·ΣwṼ.
    V = torch.zeros(1, 1, 2, *([L] * D), nc, nc, dtype=dtype)
    V[:, 0, 0] = W
    Q_v = torch.zeros_like(V)
    Q_v[:, 0, 0] = torch.eye(nc, dtype=dtype)
    out = blk.attend_frozen(V, Q_v, T_full, T_dag_full)[0, 0, 0]

    U1 = U[0]
    Wp, Wm, U1m = W[0].roll(-1, dims=0), W[0].roll(1, dims=0), U1.roll(1, dims=0)
    expected = U1 @ Wp @ gg.dagger(U1) - gg.dagger(U1m) @ Wm @ U1m
    assert torch.allclose(out, expected, atol=1e-12), (out - expected).abs().max().item()


@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
@pytest.mark.parametrize("group, dtype", [(SU(2), torch.complex128), (Z2(), torch.float64)])
def test_prenorm_sublayer_is_degree_zero(group, dtype, alpha_mode):
    """With ε = 0 the sublayer reads only the normalised field, so
    ``f(λW) − λW == f(W) − W`` for every λ > 0: what one block adds no longer
    depends on how large the field is. The contrast is the test — without the
    norm the same sublayer grows faster than linearly in λ (the bilinear value
    path and the trace gate)."""
    torch.manual_seed(23)
    L, D, R, B, C, H = 4, 2, 2, 2, 3, 2
    nc = group.nc
    U = torch.stack([random_links(L, D, group, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, group)
    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)
    d_qkv = 4

    def sublayer(blk, x):
        return blk(x, T) - x

    blk = GEMHSA(group, L, D, R, d_input=C, nhead=H, d_qkv=d_qkv, dtype=dtype,
                 alpha_mode=alpha_mode, static_kernel=True, prenorm=True,
                 norm_eps=0.0)
    _randomise_gelt2(blk, seed=6)
    f1 = sublayer(blk, W)
    for lam in (1e-3, 7.0, 1e4):
        # f(λW) − λW subtracts two O(λ) numbers to get an O(1e-4) one: the
        # residual's own rounding, λ·ε·|W|, is the floor, not the sublayer.
        atol = 1e-12 + 1e-14 * lam * W.abs().max().item()
        assert torch.allclose(sublayer(blk, lam * W), f1, rtol=1e-9, atol=atol), lam

    torch.manual_seed(23)
    plain = GEMHSA(group, L, D, R, d_input=C, nhead=H, d_qkv=d_qkv, dtype=dtype,
                   alpha_mode=alpha_mode)
    lam = 1e3
    ratio = sublayer(plain, lam * W).norm() / sublayer(plain, W).norm()
    assert ratio > lam, ratio.item()


@pytest.mark.parametrize("alpha_mode", ["softmax", "frozen"])
def test_gelt2_readout_gauge_invariant(alpha_mode):
    """The full stack with both options: the per-site readout is invariant."""
    torch.manual_seed(13)
    L, D, R, nc = 4, 2, 2, 2
    gg, dtype = SU(nc), torch.complex128

    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    X = plaquette_tensor(U.unsqueeze(0), gg)
    P = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)
    omega = _unitary_omega(L, D, nc, seed=13)
    U_g = link_gauge_transformation(U, omega, gg)
    X_g = plaquette_tensor(U_g.unsqueeze(0), gg)
    P_g = build_transport_average(U_g.unsqueeze(0), R=R, gaugegroup=gg)

    model = GELT(
        gaugegroup=gg, L=L, D=D, R=R, nhead=2, gemhsa_layers=3, d_qkv=4,
        dtype=dtype, d_model=8, reduction="none", mlp_zero_init=False,
        alpha_mode=alpha_mode, static_kernel=True, prenorm=True,
    )
    _randomise_gelt2(model, seed=8)
    y, y_g = model(X, P), model(X_g, P_g)
    assert torch.allclose(y, y_g, atol=1e-9), (y - y_g).abs().max().item()


def test_prenorm_stack_increments_do_not_grow_with_the_field():
    """What 'bounded by construction' means for the stack: each block adds a
    term that does not depend on the field's size, so the total increment
    ``attn(W₀) − W₀`` over four layers moves by O(1) when W₀ grows by 10⁴ —
    the residual carries W₀ itself linearly, the blocks add at most L·bound.
    Without the norm the same increment explodes with the field, which is the
    polynomial-degree growth of the bilinear value path."""
    torch.manual_seed(29)
    L, D, R, nc = 4, 2, 2, 2
    gg, dtype = SU(nc), torch.complex128
    U = random_links(L=L, D=D, gaugegroup=gg, dtype=dtype)
    X = plaquette_tensor(U.unsqueeze(0), gg)
    P = build_transport_average(U.unsqueeze(0), R=R, gaugegroup=gg)

    def increments(prenorm):
        torch.manual_seed(31)
        m = GELT(gaugegroup=gg, L=L, D=D, R=R, nhead=2, gemhsa_layers=4, d_qkv=4,
                 dtype=dtype, d_model=6, reduction="none", prenorm=prenorm)
        T_dag = gg.dagger(P)
        out = []
        for lam in (1.0, 1e4):
            W0 = m.lift(lam * X.to(dtype))
            out.append((m.attn(W0, P, T_dag) - W0).norm().item())
        return out

    small, large = increments(prenorm=True)
    assert large < 10 * small + 1e-9, (small, large)
    small, large = increments(prenorm=False)
    assert large > 1e4 * small, (small, large)


def test_gelt2_parameters_counted_and_all_trained():
    """κ costs H·d_qkv·n_off reals per layer and the gain C; nothing is left
    without a gradient (a parameter that never trains would inflate a
    matched-parameter count)."""
    torch.manual_seed(2)
    L, D, R, B, C, H, nc, d = 4, 3, 2, 1, 4, 2, 2, 6
    gg, dtype = SU(nc), torch.complex64
    U = torch.stack([random_links(L, D, gg, dtype=dtype) for _ in range(B)])
    T = build_transport_average(U, R, gg)
    W = torch.randn(B, C, *([L] * D), nc, nc, dtype=dtype)

    for mode in ("softmax", "frozen"):
        ref = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=d, dtype=dtype,
                     alpha_mode=mode)
        blk = GEMHSA(gg, L, D, R, d_input=C, nhead=H, d_qkv=d, dtype=dtype,
                     alpha_mode=mode, static_kernel=True, prenorm=True)
        assert _dofs(blk) - _dofs(ref) == H * d * blk.n_offsets + C
        assert not blk.kappa.is_complex() and not blk.norm_gain.is_complex()
        blk(W, T).abs().pow(2).sum().backward()
        dead = [n for n, p in blk.named_parameters() if p.grad is None]
        assert dead == [], f"{mode}: parameters with no gradient: {dead}"
        assert blk.kappa.grad.abs().max() > 0 and blk.norm_gain.grad.abs().max() > 0
