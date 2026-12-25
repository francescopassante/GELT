"""Colour recall in a thermal gauge field: phase B of ``notes/colour_recall.md``.

A finite subgroup G of SU(2) (2T or 2I) on a 3D Euclidean lattice, time on axis
0. In 3D such a theory has two phases: a confining one, and at large β a frozen,
topologically ordered one in which the holonomies are 1 up to rare fluxes.

A singlet pair is created in the past and read now. Its two members sit at x and
y on the slice t; their colours are related by the transporter along

    (t, x) ↓ τ links to (t−τ, x) → a shortest path to (t−τ, y) ↑ τ links to (t, y).

A network is given the slice t only. The colour it recovers after transporting y
to x within the slice is therefore the original one rotated by the holonomy of a
closed r × τ loop, and the mean overlap is the **adjoint Wilson loop**: how much
colour survives is a property of the phase, not of the reader.

Two leaks are closed by construction:

* the path that relates the two colours is not in the data. Had it been a walk
  inside the slice, a reader could enumerate walks until one matches;
* the colour keys lie on one G-orbit that contains −N, the two-fold axes (6 for
  2T, 30 for 2I). With a continuous key the partner is one of the |G|/2 images of
  −N(x), a coincidence no other charge can produce, whatever the holonomy.

The price of the second is that unrelated charges can carry the same colour, so
the best possible R² is below 1 (``ambiguity_ceiling``).
"""

import math

import torch

from gelt.flux import group_elements, matrix_to_quat, quat_to_matrix
from gelt.lattice import SU, build_transport_average, l1_ball_offsets
from gelt.recall import ball_index, colour_pairs, dag, overlap, transported_ball

THERMAL_GROUPS = ("2T", "2I")


def qmul(a, b):
    """The product of ``quat_to_matrix`` images: (a₀ + i a·σ)(b₀ + i b·σ)."""
    a0, av, b0, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat(
        [
            a0 * b0 - (av * bv).sum(-1, keepdim=True),
            a0 * bv + b0 * av - torch.linalg.cross(av, bv, dim=-1),
        ],
        -1,
    )


def qconj(a):
    return torch.cat([a[..., :1], -a[..., 1:]], -1)


def finite_group(name, device="cpu"):
    """All elements of 2T (24) or 2I (120) as unit quaternions; the identity is first."""
    if name not in THERMAL_GROUPS:
        raise ValueError(f"group in {THERMAL_GROUPS}, got {name!r}")
    q = matrix_to_quat(group_elements(name)).to(torch.float32)
    one = torch.tensor([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]])
    return torch.cat([one, q]).to(device)


def colour_orbit(name, device="cpu"):
    """The keys: the two-fold axes, i.e. the direction of the trace-zero elements."""
    G = finite_group(name, device)
    return G[G[:, 0].abs() < 1e-5, 1:]


def ambiguity_ceiling(n_others, n_keys):
    """R² of the best reader when transport is perfect: E[1/(1+K)], K ~ Poisson.

    K is the number of other charges in the ball that carry the partner's colour.
    """
    lam = n_others / n_keys
    return (1 - math.exp(-lam)) / lam


# ── the sampler ───────────────────────────────────────────────────────────────


def _shift(a, mu, s=1):
    return torch.roll(a, -s, 1 + mu)


def start(kind, chains, extents, G, gen):
    """Links ``(chains, D, *Λ, 4)``: all 1, all random, or half and half in time.

    The mixed start is the cheap way to place a first-order transition: the two
    phases share an interface and the stable one takes over, where a cold and a
    hot start can both sit in a metastable phase for a very long time.
    """
    D = len(extents)
    if any(n % 2 for n in extents):
        raise ValueError(f"the checkerboard needs even extents, got {extents}")
    pick = torch.randint(len(G), (chains, D, *extents), generator=gen, device=G.device)
    if kind == "cold":
        pick = pick * 0
    elif kind == "mixed":
        pick[:, :, : extents[0] // 2] = 0
    elif kind != "hot":
        raise ValueError(f"start in (cold, hot, mixed), got {kind!r}")
    return G[pick]


def heatbath_sweep(U, G, beta, gen):
    """One exact heat-bath sweep of the Wilson action β Σ (1 − Re Tr P/2), in place.

    The group is finite, so the conditional distribution of a link is a table of
    |G| weights exp(β g·A) with A the staple sum (Re Tr[g A†]/2 is the Euclidean
    product of the quaternions); it is sampled by the Gumbel trick.
    """
    D, extents = U.shape[1], U.shape[2:-1]
    grid = torch.meshgrid(*(torch.arange(n, device=U.device) for n in extents), indexing="ij")
    parity = sum(grid) % 2
    for mu in range(D):
        for p in (0, 1):
            A = 0
            for nu in range(D):
                if nu == mu:
                    continue
                Um, Un = U[:, mu], U[:, nu]
                A = A + qmul(qmul(Un, _shift(Um, nu)), qconj(_shift(Un, mu)))
                d = _shift(Un, nu, -1)
                A = A + qmul(qmul(qconj(d), _shift(Um, nu, -1)), _shift(d, mu))
            w = beta * (A @ G.T)
            u = torch.rand(w.shape, generator=gen, device=U.device).clamp(1e-20, 1 - 1e-7)
            new = G[(w - torch.log(-torch.log(u))).argmax(-1)]
            U[:, mu] = torch.where((parity == p)[None, ..., None], new, U[:, mu])
    return U


def plaquettes(U):
    """Re Tr P/2 of every plaquette, ``(chains, D(D−1)/2, *Λ)``."""
    out = []
    for mu in range(U.shape[1]):
        for nu in range(mu + 1, U.shape[1]):
            a = qmul(U[:, mu], _shift(U[:, nu], mu))
            b = qmul(U[:, nu], _shift(U[:, mu], nu))
            out.append((a * b).sum(-1))
    return torch.stack(out, 1)


class Ensemble:
    """Equilibrium configurations of one coupling, stored as group indices.

    ``sample`` runs ``chains`` independent chains and keeps ``configs`` of each,
    ``gap`` sweeps apart: 1 byte per link. The start is an ordered or a random one
    according to the side of the transition ``beta_c`` the coupling is on, so that
    no chain has to cross it.
    """

    def __init__(self, index, name, beta, chains, device="cpu"):
        self.index, self.beta, self.chains = index.to(device), beta, chains
        self.G, self.orbit = finite_group(name, device), colour_orbit(name, device)

    @staticmethod
    def sample(name, beta, beta_c, extents, chains, therm, configs, gap, seed, device="cpu"):
        gen = torch.Generator(device=device).manual_seed(seed)
        G = finite_group(name, device)
        U, kept = start("cold" if beta > beta_c else "hot", chains, extents, G, gen), []
        for _ in range(therm):
            heatbath_sweep(U, G, beta, gen)
        for _ in range(configs):
            for _ in range(gap):
                heatbath_sweep(U, G, beta, gen)
            # chain by chain: the table of |G| overlaps per link is large
            kept.append(torch.stack([(u @ G.T).argmax(-1).to(torch.uint8) for u in U]).cpu())
        return torch.cat(kept)  # config c of chain k is entry c · chains + k

    def pairs(self, n, tau, n_pairs, dmin, dmax, gen, first=None):
        """``n`` slices with fresh charges; ``first`` walks the ensemble in order.

        Returns the dict of ``thermal_pairs`` plus ``chain`` (n,), to know which
        slices are statistically independent.
        """
        N, dev = len(self.index), self.index.device
        if first is None:
            pick = torch.randint(N, (n,), generator=gen, device=dev)
        else:
            pick = torch.arange(first, first + n, device=dev) % N
        t = int(torch.randint(self.index.shape[2], (1,), generator=gen, device=dev))
        f = thermal_pairs(self.G[self.index[pick].long()], t, tau, n_pairs, dmin, dmax, self.orbit, gen)
        return dict(f, chain=pick % self.chains)


# ── the pairs ─────────────────────────────────────────────────────────────────


def slice_links(U, t):
    """The spatial links of slice ``t`` as SU(2) matrices ``(chains, 2, L, L, 2, 2)``."""
    return quat_to_matrix(U[:, 1:, t].double()).to(torch.complex64)


def _temporal_line(U, t, tau):
    """U₀(t−τ) … U₀(t−1): the transporter from (t−τ, x) up to (t, x), all x."""
    Lt = U.shape[2]
    line = torch.zeros_like(U[:, 0, 0])
    line[..., 0] = 1
    for k in range(tau, 0, -1):
        line = qmul(line, U[:, 0, (t - k) % Lt])
    return quat_to_matrix(line.double()).to(torch.complex64)


def thermal_pairs(U, t, tau, n_pairs, dmin, dmax, orbit, gen):
    """Singlet pairs on slice ``t`` that were created ``tau`` slices earlier.

    Same dict as ``colour_pairs`` plus ``links``, the slice's spatial links, i.e.
    everything a network sees. ``colour_pairs`` places the pairs and draws the
    tags; the keys are drawn on ``orbit`` and carried along the hidden path.
    """
    chains, L, dev = U.shape[0], U.shape[3], U.device
    f = colour_pairs(chains, L, n_pairs, dmin, dmax, 2, gen, dev)
    b, i, j = (f["first"] > 0).nonzero(as_tuple=True)
    d = f["disp"][b, i, j]
    y = (i + d[:, 0]) % L, (j + d[:, 1]) % L

    past = slice_links(U, (t - tau) % U.shape[2])
    off = {o: k for k, o in enumerate(l1_ball_offsets(2, dmax))}
    k = torch.tensor([off[tuple(v)] for v in d.tolist()], device=dev)
    # one definite path: the pair moved along it, it did not average over paths
    path = build_transport_average(past, dmax, SU(2), mode="single")[b, k, i, j]
    up = _temporal_line(U, t, tau)
    H = dag(up[b, i, j]) @ path @ up[b, y[0], y[1]]  # (t, x) → (t, y) through the past

    n = orbit[torch.randint(len(orbit), (len(b),), generator=gen, device=dev)]
    # quat_to_matrix(0, n) = i n·σ, and the key is n·σ
    N = -1j * quat_to_matrix(torch.cat([torch.zeros_like(n[:, :1]), n], -1).double()).to(torch.complex64)
    key = torch.zeros_like(f["key"])
    key[b, i, j] = N
    key[b, y[0], y[1]] = -dag(H) @ N @ H
    return dict(f, key=key, links=slice_links(U, t))


# ── readers that are not trained ──────────────────────────────────────────────


def candidates(f, R):
    """What any reader of the slice can compare, one row per charge.

    ``c`` (n, V): −⟨N(x), Ñ(δ)⟩ with GELT's path-averaged transport, 1 for a
    partner whose colour came back intact; ``tag`` and ``occ`` (n, V); ``y``, the
    partner's tag; ``dist``; ``chain``; and ``c0``, the partner's own overlap.
    """
    N, L = f["key"], f["key"].shape[1]
    idx = ball_index(L, R, N.device)
    T = build_transport_average(f["links"], R, SU(2))
    m = f["occ"].flatten(1) > 0
    c = -overlap(N.flatten(1, 2)[:, None], transported_ball(N, T, idx)).transpose(1, 2)[m]
    tag, occ = (f[k].flatten(1)[:, idx].transpose(1, 2)[m] for k in ("tag", "occ"))
    off = torch.tensor(l1_ball_offsets(2, R), device=N.device)
    d = f["disp"].flatten(1, 2)[m]
    partner = (d[:, None] == off[None]).all(-1).float().argmax(1)
    return dict(
        c=c, tag=tag, occ=occ, y=f["target"].flatten(1)[m], dist=f["dist"].flatten(1)[m],
        chain=m.nonzero()[:, 0], c0=c.gather(1, partner[:, None])[:, 0],
    )  # fmt: skip


SLOPES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def read_softmax(q, slope):
    """Σ α s with α = softmax over the charges of slope · c: one attention head."""
    z = (slope * q["c"]).masked_fill(q["occ"] == 0, -torch.inf)
    return (z.softmax(1) * q["tag"]).sum(1)


def read_linear(q):
    """Σ s c: one static aggregation with the same weight at every offset."""
    return (q["c"] * q["tag"]).sum(1)
