"""SU(2) gauge fields with quenched disorder: recover the frames of the sites.

    U_xy = Ω_x E_xy Ω_y†,   E_xy = Haar with probability p, else a rotation of
                                   angle ~ σ around a random axis.

Given the links alone, find Ω up to one global rotation. Outside lattice gauge
theory this is group synchronization / rotation averaging; here it is the test of
where content-dependent weights pay (``notes/attention_edge_search.md`` §5): a
static average mixes good and bad neighbours, a weight that reads the agreement
Re Tr[φ_x† U_xy φ_y] can drop the bad ones, and that number is GELT's score.

One code path serves a random graph and a hypercubic torus. A ``Geometry`` holds
index tables only; every quantity on links has shape ``(B, n, d)``, slot ``a`` of
site ``x`` being the directed link from ``nbr[x, a]`` to ``x``. Group elements are
unit quaternions ``(…, 4)``, q₀ + i q·σ, the convention of ``gelt/flux.py``.

  data         ``random_graph`` / ``hypercubic``, ``sample``, ``angles``
  classical    ``leading_frames`` (static), ``irls``, ``cemp``, ``loop_weights``,
               ``metropolis`` (the only one that is told the noise law)
  networks     ``FrameNet`` (arms ``static``, ``loops``, ``attn``) and ``LinkNet``
               (the repo's own ``LCNN`` / ``GELT`` predicting which links are good)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gelt.blocks import GELT
from gelt.flux import quat_to_matrix
from gelt.lattice import SU, build_transport_average, plaquette_tensor
from gelt.lcnn import LCNN, build_axis_transports


# ── quaternions ───────────────────────────────────────────────────────────────
def qmul(a, b):
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack((
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + b0 * a1 - (a2 * b3 - a3 * b2),
        a0 * b2 + b0 * a2 - (a3 * b1 - a1 * b3),
        a0 * b3 + b0 * a3 - (a1 * b2 - a2 * b1)), -1)


def qdag(a):
    return a * a.new_tensor([1.0, -1.0, -1.0, -1.0])


def unit(a):
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def angle(a, b):
    """Rotation angle of a†b in [0, 2π]. The sign is physical in SU(2)."""
    return 2 * torch.arccos((a * b).sum(-1).clamp(-1, 1))


def haar_q(shape, gen):
    return unit(torch.randn(*shape, 4, generator=gen, device=gen.device))


def rotation(sigma, shape, gen):
    """exp(i v·σ/2) with v ~ N(0, sigma²) per component; ``sigma`` broadcasts."""
    v = torch.randn(*shape, 3, generator=gen, device=gen.device)
    v = v * torch.as_tensor(sigma, device=gen.device, dtype=v.dtype).expand(shape)[..., None]
    t = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat((torch.cos(t / 2), torch.sin(t / 2) * v / t), -1)


# ── geometry ──────────────────────────────────────────────────────────────────
@dataclass
class Geometry:
    """Index tables; the leading batch axis is 1 when every sample shares them.

    ``nbr (B|1, n, d)`` neighbour of each slot, ``mask`` which slots exist,
    ``rev`` flat index y·d + b of the same link seen from the other end, ``loops
    (B|1, n·d, M, ℓ)`` flat indices of the ℓ links of an alternative path closing
    the shortest loops through each link (2 on a graph: triangles; 3 on a torus:
    plaquettes), ``lmask`` which of them exist. ``sweeps``: sets of sites that a
    Metropolis sweep may update together.
    """

    nbr: torch.Tensor
    mask: torch.Tensor
    rev: torch.Tensor
    loops: torch.Tensor
    lmask: torch.Tensor
    sweeps: list
    L: int = 0
    D: int = 0

    @property
    def n(self):
        return self.nbr.shape[1]

    @property
    def d(self):
        return self.nbr.shape[2]

    def __getitem__(self, s):
        """The geometry of a slice of the batch."""
        if self.nbr.shape[0] == 1:
            return self
        return Geometry(self.nbr[s], self.mask[s], self.rev[s], self.loops[s],
                        self.lmask[s], self.sweeps, self.L, self.D)


def random_graph(B, n, degree, gen):
    """B Erdős–Rényi graphs of mean degree ``degree``, a ring added so they connect."""
    dev = gen.device
    up = torch.triu(torch.rand(B, n, n, generator=gen, device=dev) < degree / (n - 1), 1)
    i = torch.arange(n, device=dev)
    j = (i + 1) % n
    up[:, torch.minimum(i, j), torch.maximum(i, j)] = True
    return graph_geometry(up | up.transpose(1, 2))


def graph_geometry(A):
    """Index tables of a batch of symmetric adjacency matrices ``(B, n, n)``."""
    dev, (B, n, _) = A.device, A.shape
    i = torch.arange(n, device=dev)
    d = int(A.sum(-1).max())
    nbr = A.float().sort(dim=-1, descending=True, stable=True).indices[..., :d]
    mask = torch.gather(A, 2, nbr)
    slot = A.long().cumsum(-1) - 1                       # position of k in j's list
    b = torch.arange(B, device=dev)
    rev = nbr * d + slot[b[:, None, None], nbr, i[None, :, None]].clamp_min(0)
    rev = torch.where(mask, rev, i[None, :, None] * d + torch.arange(d, device=dev))
    # triangles x ← j ← k for the link x ← k: links (x, slot of j), (j, slot of k)
    jj, kk = nbr[:, :, None, :], nbr[:, :, :, None]      # (B, n, a: k, b: j)
    bb = b[:, None, None, None]
    ok = A[bb, jj, kk] & mask[:, :, None, :] & mask[:, :, :, None]
    first = (i[None, :, None, None] * d + torch.arange(d, device=dev)).expand(B, n, d, d)
    second = jj * d + slot[bb, jj, kk]
    loops = torch.stack((first, torch.where(ok, second, first)), -1).reshape(B, n * d, d, 2)
    return Geometry(nbr, mask, rev, loops, ok.reshape(B, n * d, d), [i[k:k + 1] for k in range(n)])


def hypercubic(L, D, device="cpu"):
    """The L^D torus. Slots 0..D−1 are +μ, slots D..2D−1 are −μ. L even."""
    if L < 3 or L % 2:
        raise ValueError("L must be even and at least 4: checkerboard sweeps, simple links")
    n, d = L ** D, 2 * D
    idx = torch.arange(n, device=device).reshape((L,) * D)
    step = [torch.roll(idx, -1, m).ravel() for m in range(D)]
    step += [torch.roll(idx, 1, m).ravel() for m in range(D)]
    nbr = torch.stack(step, 1)
    opp = lambda a: (a + D) % d  # noqa: E731
    x = torch.arange(n, device=device)
    rev = torch.stack([nbr[:, a] * d + opp(a) for a in range(d)], 1)
    loops = []
    for a in range(d):
        paths = []
        for b in range(d):
            if b % D == a % D:
                continue
            y = nbr[:, b]
            z = nbr[y, a]
            paths.append(torch.stack((x * d + b, y * d + a, z * d + opp(b)), -1))
        loops.append(torch.stack(paths, 1))
    loops = torch.stack(loops, 1).reshape(n * d, d - 2, 3)
    coords = torch.stack(torch.meshgrid(*[torch.arange(L, device=device)] * D, indexing="ij"))
    par = (coords.sum(0) % 2).ravel()
    return Geometry(nbr[None], torch.ones(1, n, d, dtype=torch.bool, device=device), rev[None],
                    loops[None], torch.ones(1, n * d, d - 2, dtype=torch.bool, device=device),
                    [x[par == 0], x[par == 1]], L, D)


def on_links(q, index):
    """Look up a link field ``(B, n, d, *c)`` at flat link indices ``(B|1, *s)``."""
    B, n, d = q.shape[:3]
    f = q.reshape(B, n * d, *q.shape[3:])
    if index.shape[0] == 1:
        return f[:, index[0]]
    return f[torch.arange(B, device=q.device).reshape(-1, *[1] * (index.ndim - 1)), index]


def at_neighbours(phi, nbr):
    """``(B, n, *c)`` → ``(B, n, d, *c)``."""
    if nbr.shape[0] == 1:
        return phi[:, nbr[0]]
    return phi[torch.arange(len(phi), device=phi.device)[:, None, None], nbr]


# ── data ──────────────────────────────────────────────────────────────────────
def sample(geo, B, p, sigma, gen):
    """Links, true frames and the bad links: ``U (B, n, d, 4), Ω (B, n, 4), bad``."""
    n, d = geo.n, geo.d
    Om = haar_q((B, n), gen)
    shape = (B, n, d)
    bad = torch.rand(shape, generator=gen, device=gen.device) < p
    E = torch.where(bad[..., None], haar_q(shape, gen), rotation(sigma, shape, gen))
    # one draw per undirected link: the slot with the smaller flat index
    own = (torch.arange(n * d, device=gen.device).reshape(1, n, d) <= geo.rev)
    E = torch.where(own[..., None], E, qdag(on_links(E, geo.rev)))
    bad = torch.where(own, bad, on_links(bad, geo.rev)) & geo.mask
    U = qmul(qmul(Om[:, :, None].expand_as(E), E), qdag(at_neighbours(Om, geo.nbr)))
    return U * geo.mask[..., None], Om, bad


def angles(phi, Om, chunk=64):
    """Mean angle, in degrees, between recovered and true relative frames, over all pairs."""
    out = []
    for i in range(0, len(phi), chunk):
        r = qmul(qdag(Om[i:i + chunk]), phi[i:i + chunk])
        c = torch.einsum("bxq,byq->bxy", r, r).clamp(-1, 1)
        a = 2 * torch.arccos(c) * 180 / math.pi
        n = a.shape[1]
        off = ~torch.eye(n, dtype=torch.bool, device=a.device)
        out.append((a * off).sum((1, 2)) / (n * (n - 1)))
    return torch.cat(out)


# ── classical solvers ─────────────────────────────────────────────────────────
def loop_angles(U, geo):
    """Angle between each link and the other way round of its shortest loops, (B, n, d, M)."""
    g = on_links(U, geo.loops)                           # (B, n·d, M, ℓ, 4)
    H = g[..., 0, :]
    for k in range(1, g.shape[-2]):
        H = qmul(H, g[..., k, :])
    B, n, d = U.shape[:3]
    a = angle(H, U.reshape(B, n * d, 1, 4).expand_as(H))
    return (a * geo.lmask).reshape(B, n, d, -1)


def loop_sum(K, r, geo):
    """Σ over the loops of a link of K times the product of the other links' r."""
    g = on_links(r, geo.loops)                           # (B, n·d, M, ℓ, *s)
    f = g.prod(3) if r.ndim > 3 else g.prod(-1)
    B, n, d = r.shape[:3]
    return (K * f.reshape(B, n, d, *f.shape[2:])).sum(3)


def leading_frames(U, w, geo, iters=120):
    """The static solver: leading eigenvector of the weighted connection matrix.

    Shifted power iteration. The eigenvector is one quaternion per site, i.e.
    fourfold degenerate for a real eigensolver, which is why ``eigh`` is not used.
    ``w (B, n, d)`` → ``(B, n, 4)``; C sets of weights ``(B, n, d, C)`` are solved
    together, → ``(B, n, C, 4)``.
    """
    if w.ndim == 3:
        return leading_frames(U, w[..., None], geo, iters)[:, :, 0]
    B, n, _, C = w.shape
    s = w.sum(2).clamp_min(1e-9).rsqrt()
    M = U[:, :, :, None] * (w * s[:, :, None] * at_neighbours(s, geo.nbr))[..., None]
    k = torch.arange(4 * n, device=U.device).reshape(n, 4).float()
    v = unit(1 + 0.3 * torch.sin(k))[None, :, None].expand(B, n, C, 4)
    for _ in range(iters):
        v = qmul(M, at_neighbours(v, geo.nbr)).sum(2) + 0.5 * v
        v = v / v.norm(dim=(1, 3), keepdim=True)
    return unit(v)


def irls(U, phi, geo, kernel, scales, inner=4):
    """Iteratively reweighted least squares with a shrinking scale (radians).

    ``welsch`` w = exp(−r²/2s²) and ``gm`` w = (1 + r²/s²)⁻² are the two standard
    redescending kernels. With r the angle between φ_x and U φ_y this *is* one
    hand-written attention head, iterated.
    """
    for s in scales:
        for _ in range(inner):
            m = qmul(U, at_neighbours(phi, geo.nbr))
            r = angle(m, phi[:, :, None].expand_as(m))
            w = torch.exp(-(r / s) ** 2 / 2) if kernel == "welsch" else (1 + (r / s) ** 2) ** -2
            phi = unit(((w * geo.mask)[..., None] * m).sum(2) + 1e-9 * phi)
    return phi


def schedule(a, b, k=8):
    return [a * (b / a) ** (i / (k - 1)) for i in range(k)]


def cemp(U, geo, betas=(1, 2, 4)):
    """Cycle-edge message passing (Lerman & Shi): a corruption level per link."""
    a = loop_angles(U, geo) / (2 * math.pi)
    B, n, d = U.shape[:3]
    m = geo.lmask.reshape(-1, n, d, geo.lmask.shape[-1])
    s = (a * m).sum(-1) / m.sum(-1).clamp_min(1)
    hit = m.any(-1)
    for b in betas:
        w = m * torch.exp(-b * on_links(s, geo.loops).sum(-1).reshape(B, n, d, -1))
        s = (w * a).sum(-1) / w.sum(-1).clamp_min(1e-12)
    return torch.where(hit, s, s.max()) * geo.mask


def loop_weights(U, geo, scale, iters):
    """Certify a link by the iterated number of shortest loops that agree with it."""
    B, n, d = U.shape[:3]
    K = torch.exp(-(loop_angles(U, geo) / scale) ** 2 / 2) * geo.lmask.reshape(-1, n, d, geo.lmask.shape[-1])
    r = geo.mask.expand(B, n, d).float()
    for _ in range(iters):
        c = loop_sum(K, r, geo)
        r = c / (c + 0.3)
    return (c + 1e-6) * geo.mask


def starts(U, geo):
    """The four classical guesses every network starts from, ``(B, n, 4, 4)``."""
    m = geo.mask.expand(U.shape[:3]).float()
    return leading_frames(U, torch.stack((
        (torch.exp(-8 * cemp(U, geo)) + 1e-6) * m, m,
        loop_weights(U, geo, 0.3, 5), loop_weights(U, geo, 0.45, 1)), -1), geo)


def log_likelihood(r, p, sigma):
    """log density of a link at angle ``r`` from agreement, with respect to Haar."""
    s = r / 2
    g = math.sqrt(2 / math.pi) * 4 * math.pi / sigma ** 3 * torch.exp(-(r ** 2) / (2 * sigma ** 2))
    return torch.log((1 - p) * g * (s / torch.sin(s).clamp_min(1e-4)) ** 2 + p)


def metropolis(U, geo, phi, p, sigma, sweeps, gen, anneal=True):
    """Posterior mean of the frames by Metropolis, told the true noise law (p, σ).

    Annealed from temperature 4 and noise 5σ over the first 60% of the sweeps, the
    last 25% averaged. A move is a small rotation, or a jump next to the frame a
    random neighbour proposes. ``anneal=False`` runs at temperature 1 throughout.
    """
    B, phi, acc, ref = len(U), phi.clone(), 0, phi
    mask = geo.mask.expand(U.shape[:3])
    for t in range(sweeps):
        hot = max(0.0, 1 - t / (0.6 * sweeps)) if anneal else 0.0
        T, s = 1 + 3 * hot, sigma * (1 + 4 * hot)
        for S in geo.sweeps:
            nb = geo.nbr[:, S]
            m = qmul(U[:, S], at_neighbours(phi, nb))
            mk, old = mask[:, S], phi[:, S]
            u = torch.rand(B, len(S), 3, generator=gen, device=U.device)
            pick = (torch.rand(mk.shape, generator=gen, device=U.device) * mk).argmax(-1)
            near = torch.gather(m, 2, pick[..., None, None].expand(-1, -1, 1, 4))[:, :, 0]
            size = torch.where(u[..., 0] < 0.5, sigma / 2, sigma * 2)
            jump = u[..., 1] < 0.25
            step = rotation(torch.where(jump, torch.full_like(size, sigma), size), size.shape, gen)
            new = unit(qmul(step, torch.where(jump[..., None], near, old)))
            f = lambda q: (log_likelihood(angle(m, q[:, :, None].expand_as(m)), p, s) * mk).sum(-1)  # noqa: E731
            ok = torch.log(u[..., 2].clamp_min(1e-12)) < (f(new) - f(old)) / T
            phi[:, S] = torch.where(ok[..., None], new, old)
        if t >= 0.75 * sweeps:
            # successive samples are aligned to one of them: the global rotation is free
            g = unit(qmul(qdag(ref), phi).sum(1)) if torch.is_tensor(acc) else None
            if g is None:
                ref, acc = phi.clone(), phi.clone()
            else:
                acc = acc + qmul(phi, qdag(g)[:, None].expand_as(phi))
    return unit(acc)


# ── networks ──────────────────────────────────────────────────────────────────
class FrameNet(nn.Module):
    """T rounds of φ_x ← Σ_y w_xy U_xy φ_y on C hypotheses for the frames.

    The arms differ only in what the weight w_xy may read:

      static  gauge-invariant scalars of the two sites
      loops   those, and the reliability of the link from its shortest loops,
              recomputed at every round with learned link weights
      attn    those, and the pair scores ⟨φ_x, U_xy φ_y⟩, i.e. the content of the
              two frames after transport, with a softmax over the neighbours

    ``loops`` is content-dependent through local Wilson loops, so it is the strong
    control: what ``attn`` adds to it is the comparison of the frames. Equivariant
    by construction: φ → Ω φ when U → Ω U Ω†.
    """

    ARMS = ("static", "loops", "attn")
    SCALES = (0.2, 0.45)

    def __init__(self, arm, T=8, H=32, C=4):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.arm, self.T, self.C = arm, T, C
        ne = {"static": 0, "loops": 4, "attn": 4 + C * C + C}[arm]
        self.h0 = nn.Linear(1, H)
        self.mix = nn.Parameter(torch.eye(C).repeat(T, 1, 1) + 0.02 * torch.randn(T, C, C))
        self.sk = nn.Parameter(torch.zeros(T, C))
        self.e = nn.ModuleList(nn.Sequential(nn.Linear(ne + 2 * H, H), nn.GELU(), nn.Linear(H, C + 2))
                               for _ in range(T))
        self.u = nn.ModuleList(nn.Sequential(nn.Linear(H + 3 * C, H), nn.GELU(), nn.Linear(H, H))
                               for _ in range(T))
        self.ls = nn.Parameter(torch.linspace(math.log(1.2), math.log(0.35), T))
        for q in self.e:  # the attention arm starts as the Welsch rule, the others as a mean
            nn.init.zeros_(q[-1].weight)
            nn.init.zeros_(q[-1].bias)

    def forward(self, U, geo, phi, a):
        """``phi (B, n, C, 4)`` the starts, ``a`` = ``loop_angles``; the T iterates."""
        B, n, d = U.shape[:3]
        mask = geo.mask.expand(B, n, d)
        mf = mask.to(U.dtype)
        lm = geo.lmask.reshape(-1, n, d, geo.lmask.shape[-1])
        K = torch.stack([torch.exp(-(a / s) ** 2 / 2) * lm for s in self.SCALES], -1)
        h = self.h0(mf.sum(-1, keepdim=True) / 16)
        rel, outs = mf[..., None].expand(-1, -1, -1, 2), []
        for t in range(self.T):
            m = qmul(U[:, :, :, None].expand(-1, -1, -1, self.C, -1), at_neighbours(phi, geo.nbr))
            hy = at_neighbours(h, geo.nbr)
            f = [h[:, :, None] + hy, (h[:, :, None] - hy).abs()]
            if self.arm != "static":
                c = loop_sum(K, rel, geo)
                f += [c, c / (c + 0.3)]
            if self.arm == "attn":
                s = torch.einsum("bxcq,bxakq->bxack", phi, m)
                r = 2 * torch.arccos(s.diagonal(dim1=-2, dim2=-1).clamp(-0.999, 0.999))
                f += [s.flatten(-2) * 2, r]
            o = self.e[t](torch.cat(f, -1))
            lo, q = o[..., :self.C], o[..., self.C:]
            if self.arm != "static":
                q = q + 2 * c / (c + 0.3) - 1
                lo = lo + torch.log(c[..., 1:] / (c[..., 1:] + 0.3) + 0.05)
            if self.arm == "attn":
                lo = lo - (r / self.ls[t].exp()) ** 2 / 2
            rel = torch.sigmoid(q) * mf[..., None]
            rel = 0.5 * (rel + on_links(rel, geo.rev) * mf[..., None])
            w = torch.softmax(lo.masked_fill(~mask[..., None], -1e9), 2)
            v = torch.einsum("ck,bxkq->bxcq", self.mix[t], (w[..., None] * m).sum(2))
            v = v + self.sk[t][:, None] * phi
            size, new = v.norm(dim=-1), unit(v)
            ent = -(w * torch.log(w + 1e-9)).sum(2)
            h = h + self.u[t](torch.cat((h, size, ent, (new * phi).sum(-1)), -1))
            phi = new
            outs.append(phi)
        return outs


def frame_loss(outs, Om):
    """Chordal distance of all relative frames, every round supervised, later ones more."""
    T, C = len(outs), outs[0].shape[2]
    wc = torch.tensor([1.0] + [0.3] * (C - 1), device=Om.device)
    tot = 0
    for t, phi in enumerate(outs):
        r = qmul(qdag(Om)[:, :, None].expand_as(phi), phi)
        c = torch.einsum("bxcq,bycq->bxyc", r, r)
        tot = tot + (torch.sqrt((1 - c).clamp_min(0) + 1e-3).mean((0, 1, 2)) * wc).sum() * (t + 1)
    return tot / (T * (T + 1) / 2)


class LinkNet(nn.Module):
    """The repo's ``LCNN`` or ``GELT``, unchanged, saying which links are good.

    Neither class can output a frame (both act on adjoint fields), so they get the
    plaquettes and their own transports and return one logit per forward link; the
    frames then come from a classical solver fed with those weights. Torus only.
    """

    # Real parameters in D = 3: 75.7k and 77k, against 38–45k of the FrameNet arms,
    # so the adversary is never the smaller network.
    LCNN = dict(K=2, c_hidden=12, n_layers=4, mlp_hidden=32, conv_init_scale=0.5)
    GELT = dict(R=2, nhead=4, gemhsa_layers=4, d_qkv=8, d_model=32, mlp_hidden=32)

    def __init__(self, arm, L, D):
        super().__init__()
        self.arm, self.L, self.D, self.G = arm, L, D, SU(2)
        common = dict(mlp_out=D, reduction="none", in_channels=D * (D - 1) // 2)
        if arm == "lcnn":
            self.net = LCNN(self.G, L, D, **self.LCNN, **common)
        elif arm == "gelt":
            self.net = GELT(self.G, L, D, **self.GELT, mlp_zero_init=False, **common)
        else:
            raise ValueError(arm)

    def inputs(self, U):
        """Quaternion slots → (plaquettes, transports) in the repo's layout."""
        M = quat_to_matrix(U[:, :, :self.D].double(), torch.complex64)
        M = M.permute(0, 2, 1, 3, 4).reshape(len(U), self.D, *(self.L,) * self.D, 2, 2)
        W = plaquette_tensor(M, self.G)
        if self.arm == "lcnn":
            return W, build_axis_transports(M, self.LCNN["K"], self.G)
        return W, build_transport_average(M, self.GELT["R"], self.G)

    def forward(self, W, T):
        return self.net(W, T).reshape(len(W), self.L ** self.D, self.D)

    def weights(self, logits, geo):
        """Per-link probability of being good, on both directions of every link."""
        p = torch.sigmoid(logits)
        full = torch.cat((p, torch.zeros_like(p)), -1)
        back = on_links(full, geo.rev)
        return torch.cat((p, back[..., self.D:]), -1)


def link_loss(logits, bad):
    return F.binary_cross_entropy_with_logits(logits, (~bad[..., :logits.shape[-1]]).float())
