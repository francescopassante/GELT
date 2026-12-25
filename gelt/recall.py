"""Colour recall: singlet pairs of adjoint charges on a flat 2D gauge field.

The supervision of ``notes/colour_recall.md``. Some sites carry a charge: a
colour key N(x) (traceless Hermitian, adjoint) and a random tag s(x) = ±1.
Charges come in colour-singlet pairs,

    T(x,y) N(y) T(x,y)†  =  − N(x) ,

and the target at a charged site is the tag of its *partner*. The partner is
found only by comparing colour after parallel transport, among all the charges
in the L1 ball; the tag itself is a gauge-invariant scalar.

Two things are chosen so that nothing else gives the partner away:

* **The key lies on one orbit that contains −N.** For SU(2) every adjoint vector
  does. For SU(3) the projector-type key (3 zz† − 1) does not: Tr N³ would have
  opposite signs on the two members, a local scalar that halves the candidates
  with no transport. The key is therefore of type (1, 0, −1), for which every
  Tr Nᵏ is the same at every charge (a test).
* **Tags are independent of everything**, so predicting 0 gives R² = 0.

What is *not* hidden is the distance: with partners at |d|₁ ≤ ``dmax`` a network
may learn that far charges are irrelevant. ``scripts/colour_recall.py`` measures
what that alone is worth (its ``blind`` arm).

The links are pure gauge (Haar-random Ω at every site), so every path gives the
same transporter: the task isolates the aggregation over candidates from the
quality of the transport.
"""

import itertools
import math

import torch

from gelt.lattice import l1_ball_offsets

# Eigenvalues of the key, normalised to Tr N² = nc so that the overlap
# Re Tr[N N']/nc lies in [−1, 1] and is ±1 on (anti)parallel keys.
_KEY_SPECTRUM = {2: (1.0, -1.0), 3: (math.sqrt(1.5), 0.0, -math.sqrt(1.5))}

# Independent adjoint vectors that can be built from one key: N alone for SU(2)
# (N² ∝ 1); N and the traceless part of N² for a generic SU(3) orbit.
KEY_VECTORS = {2: 1, 3: 2}


def dag(A):
    return A.conj().transpose(-1, -2)


def haar(shape, nc, gen, device="cpu", dtype=torch.complex64):
    """Haar-random SU(2) or SU(3) matrices, built row by row (no ``linalg``)."""
    if nc not in _KEY_SPECTRUM:
        raise ValueError(f"colour recall is written for nc in (2, 3), got {nc}")

    def vec():
        return torch.randn(*shape, nc, generator=gen, device=device, dtype=dtype)

    a = vec()
    a = a / a.norm(dim=-1, keepdim=True)
    if nc == 2:
        b = torch.stack([-a[..., 1].conj(), a[..., 0].conj()], -1)
        return torch.stack([a, b], -2)
    b = vec()
    b = b - (a.conj() * b).sum(-1, keepdim=True) * a
    b = b / b.norm(dim=-1, keepdim=True)
    return torch.stack([a, b, torch.linalg.cross(a, b, dim=-1).conj()], -2)


def random_keys(shape, nc, gen, device="cpu", dtype=torch.complex64):
    V = haar(shape, nc, gen, device, dtype)
    lam = torch.tensor(_KEY_SPECTRUM[nc], device=device, dtype=dtype)
    return (dag(V) * lam) @ V


def second_key(N):
    """The traceless part of N², normalised like N; None for SU(2), where it is 0."""
    nc = N.shape[-1]
    if KEY_VECTORS[nc] == 1:
        return None
    M = N @ N
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / nc
    # (3/2, 0, 3/2) − 1 = (1/2, −1, 1/2), whose square has trace 3/2 = nc/2
    return math.sqrt(2.0) * (M - tr * torch.eye(nc, dtype=N.dtype, device=N.device))


def overlap(A, B):
    """Re Tr[A B]/nc for Hermitian A, B: the invariant product of two keys."""
    return (A * B.conj()).sum((-1, -2)).real / A.shape[-1]


def colour_pairs(B, L, n_pairs, dmin, dmax, nc, gen, device="cpu", max_tries=400):
    """``B`` configurations of ``n_pairs`` singlet pairs, in the gauge U = 1.

    The displacement to the partner is uniform over the offsets with
    ``dmin ≤ |d|₁ ≤ dmax``; draws that land on an occupied site are redrawn.
    Returns a dict of per-site tensors, zero where there is no charge:
    ``key`` (B, L, L, nc, nc), ``tag``, ``target`` (the partner's tag), ``occ``
    and ``dist`` (|d|₁), all (B, L, L); ``disp`` (B, L, L, 2), the displacement to
    the partner; ``first``, 1 on one member of each pair.
    """
    if 2 * dmax + 1 > L:
        raise ValueError(f"partners at distance {dmax} wrap around L = {L}")
    if not 1 <= dmin <= dmax:
        raise ValueError(f"need 1 <= dmin <= dmax, got {dmin}, {dmax}")
    cand = torch.tensor(
        [d for d in l1_ball_offsets(2, dmax) if sum(map(abs, d)) >= dmin], device=device
    )
    b = torch.arange(B, device=device)
    occ = torch.zeros(B, L, L, dtype=torch.bool, device=device)
    key = torch.zeros(B, L, L, nc, nc, dtype=torch.complex64, device=device)
    tag, target, dist, first = (torch.zeros(B, L, L, device=device) for _ in range(4))
    disp = torch.zeros(B, L, L, 2, dtype=torch.long, device=device)

    def randint(n, shape):
        return torch.randint(n, shape, generator=gen, device=device)

    for _ in range(n_pairs):
        x, d = randint(L, (B, 2)), cand[randint(len(cand), (B,))]
        for _ in range(max_tries):
            y = (x + d) % L
            bad = occ[b, x[:, 0], x[:, 1]] | occ[b, y[:, 0], y[:, 1]]
            if not bad.any():
                break
            x = torch.where(bad[:, None], randint(L, (B, 2)), x)
            d = torch.where(bad[:, None], cand[randint(len(cand), (B,))], d)
        else:
            raise RuntimeError("could not place a pair: lower n_pairs or raise L")
        N = random_keys((B,), nc, gen, device)
        s = randint(2, (2, B)).float() * 2 - 1
        for p, sign, own, other in ((x, 1, 0, 1), (y, -1, 1, 0)):
            at = (b, p[:, 0], p[:, 1])
            occ[at], key[at] = True, sign * N
            tag[at], target[at], dist[at] = s[own], s[other], d.abs().sum(1).float()
            disp[at], first[at] = sign * d, float(sign > 0)
    return dict(
        key=key, tag=tag, target=target, occ=occ.float(), dist=dist, disp=disp, first=first
    )


def dress(key, gen):
    """The same fields in a Haar-random gauge: ``(links, key)``.

    U_μ(x) = Ω(x) Ω†(x+μ̂) and N → Ω N Ω†, i.e. what the networks see.
    """
    B, L, nc = key.shape[0], key.shape[1], key.shape[-1]
    g = haar((B, L, L), nc, gen, key.device, key.dtype)
    U = torch.stack([g @ dag(torch.roll(g, -1, 1 + mu)) for mu in range(2)], 1)
    return U, g @ key @ dag(g)


def ball_index(L, R, device="cpu"):
    """Flat index of x + δ for every δ of the ball: ``(n_offsets, L²)``."""
    off = torch.tensor(l1_ball_offsets(2, R), device=device)
    xs = torch.arange(L, device=device)
    X, Y = (t.reshape(1, -1) for t in torch.meshgrid(xs, xs, indexing="ij"))
    return (X + off[:, :1]) % L * L + (Y + off[:, 1:]) % L


def transported_ball(X, T, idx):
    """T_δ(x) X(x+δ) T_δ(x)†, shape ``(B, n_offsets, L², nc, nc)``."""
    B, nc = X.shape[0], X.shape[-1]
    t = T.reshape(B, idx.shape[0], idx.shape[1], nc, nc)
    return t @ X.reshape(B, -1, nc, nc)[:, idx] @ dag(t)


def crosstalk_law(n_others, nc, vectors=1):
    """R² of the best linear read-out of one offset-blind sum over the ball.

    Σ_δ s_δ ⟨N(x), Ñ(δ)⟩ is the partner's tag plus one independent term per other
    charge; by Schur's lemma the overlap of two independently oriented keys has
    variance 1/(nc² − 1). ``vectors`` orthogonal adjoint vectors per key (see
    ``KEY_VECTORS``) multiply the effective dimension. ``n_others`` is the mean
    number of charges in the ball besides the partner.
    """
    return 1.0 / (1.0 + n_others / (vectors * (nc * nc - 1)))


def lcnn_reach(K, layers, D=2):
    """Offsets a stack of axis convolutions with ±1…±K hops can see."""
    hops = [
        tuple(s * k if a == mu else 0 for a in range(D))
        for mu, k, s in itertools.product(range(D), range(1, K + 1), (1, -1))
    ]
    seen = {(0,) * D}
    for _ in range(layers):
        seen |= {tuple(a + b for a, b in zip(x, h)) for x in seen for h in hops}
    return seen
