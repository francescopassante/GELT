"""Non-abelian flux pairs on a 2D torus: the supervision of the flux-decoding study.

Physics (``notes/flux_decoding.md``). In a lattice gauge theory with finite
gauge group G (Kitaev's quantum double) an excitation of the magnetic kind is a
plaquette whose holonomy is not the identity. Fluxes are created in pairs and
the two members of a pair annihilate only if their holonomies, *parallel
transported to a common site*, are inverse to each other. With the plaquette
convention of ``gelt.lattice`` that is

    Re Tr[ W(x) · T(x,y) W(y) T(x,y)† ] / nc  =  1,

which is GELT's attention score. In Z₂ every flux is the same element, the score
carries no information, and the study has its null control.

``flux_pairs`` prepares configurations with a known pairing: starting from the
flat connection it applies covariant ribbon operators, one hop at a time, so
that flux sits at the two ends of each ribbon and nowhere else — also when a
ribbon crosses other fluxes, whose holonomy then conjugates the one being moved
(the braiding). A Haar-random gauge transformation is applied last.

Everything is SU(2) or a finite subgroup of it, at complex128: the holonomies
are long products, and a run at machine precision needs the re-unitarisation in
``reunit`` (without it the defect grows geometrically with the number of times a
link is hit; caught by the flux count, which is why the count is a test).
"""

import itertools
import math

import torch

from gelt.lattice import l1_ball_offsets, plaquette_tensor

GROUPS = ("Z2", "Q8", "2T", "2I", "SU2")


def dag(A):
    return A.conj().transpose(-1, -2)


def quat_to_matrix(q, dtype=torch.complex128):
    """Unit quaternion (…, 4) → SU(2) matrix, q₀ + i q·σ."""
    a, b, c, d = q.unbind(-1)
    row0 = torch.stack([torch.complex(a, d), torch.complex(c, b)], -1)
    row1 = torch.stack([torch.complex(-c, b), torch.complex(a, -d)], -1)
    return torch.stack([row0, row1], -2).to(dtype)


def matrix_to_quat(M):
    """The inverse map, also defined on real multiples of SU(2) (path averages)."""
    return torch.stack(
        [M[..., 0, 0].real, M[..., 0, 1].imag, M[..., 0, 1].real, M[..., 0, 0].imag], -1
    )


def reunit(M):
    q = matrix_to_quat(M)
    return quat_to_matrix(q / q.norm(dim=-1, keepdim=True), M.dtype)


def adjoint(M):
    """The 3×3 real matrix of ``v → M (v·σ) M†``; |M|²·R for a non-unitary M."""
    a, b, c, d = matrix_to_quat(M).unbind(-1)
    n = a * a + b * b + c * c + d * d
    u = torch.stack([b, c, d], -1)
    cross = torch.zeros(*u.shape, 3, dtype=u.dtype, device=u.device)
    cross[..., 0, 1], cross[..., 1, 0] = d, -d
    cross[..., 0, 2], cross[..., 2, 0] = -c, c
    cross[..., 1, 2], cross[..., 2, 1] = b, -b
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    return (
        (2 * a * a - n)[..., None, None] * eye
        + 2 * u[..., :, None] * u[..., None, :]
        + 2 * a[..., None, None] * cross
    )


def haar(shape, gen, device="cpu"):
    q = torch.randn(*shape, 4, generator=gen, dtype=torch.float64, device=device)
    return quat_to_matrix(q / q.norm(dim=-1, keepdim=True))


def group_elements(name, device="cpu"):
    """The possible flux labels of a finite subgroup of SU(2): all of it but 1.

    −1 is kept only for Z₂. In the non-abelian groups it is a central flux with
    no orientation, i.e. a Z₂ vortex, and mixing it in would dilute the contrast
    the group ladder is there to measure.
    """
    if name == "Z2":
        q = [(-1.0, 0.0, 0.0, 0.0)]
    elif name in ("Q8", "2T", "2I"):
        q = [
            tuple(s * float(i == j) for j in range(4)) for s in (1, -1) for i in range(4)
        ]
        if name in ("2T", "2I"):
            q += [tuple(0.5 * x for x in s) for s in itertools.product((1, -1), repeat=4)]
        if name == "2I":
            phi = (1 + math.sqrt(5)) / 2
            even = [
                p
                for p in itertools.permutations(range(4))
                if sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0
            ]
            for p in even:
                for s in itertools.product((1, -1), repeat=3):
                    base = (0.0, 0.5 * s[0], s[1] * phi / 2, s[2] / (2 * phi))
                    q.append(tuple(base[p[i]] for i in range(4)))
        q = [x for x in q if abs(abs(x[0]) - 1) > 1e-9]
    else:
        raise ValueError(f"unknown finite group {name!r}, expected one of {GROUPS[:-1]}")
    return quat_to_matrix(torch.tensor(q, dtype=torch.float64, device=device))


def flux_pairs(B, L, n_pairs, R, group, gen, n_hops=12, device="cpu", max_tries=400):
    """``B`` configurations with ``n_pairs`` flux pairs each.

    Each pair is created on neighbouring plaquettes and one member then hops
    ``n_hops`` times at random (a dual random walk); draws whose net displacement
    is zero or leaves the L1 ball of radius ``R``, or whose ends land on an
    occupied plaquette, are rejected and redrawn, so every partner is inside the
    ball every arm looks at.

    Returns ``U`` (B, 2, L, L, 2, 2), ``partner`` (B, L, L, 2) — the displacement
    to the partner, zero where there is no flux — and ``mask`` (B, L, L).
    """
    if 2 * R + 1 > L:
        raise ValueError(f"the ball of radius {R} wraps around L = {L}")
    b = torch.arange(B, device=device)
    U = torch.eye(2, dtype=torch.complex128, device=device).expand(B, 2, L, L, 2, 2).clone()
    labels = None if group == "SU2" else group_elements(group, device)
    unit = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], device=device)
    occupied = torch.zeros(B, L, L, dtype=torch.bool, device=device)
    partner = torch.zeros(B, L, L, 2, dtype=torch.long, device=device)

    def randint(n, shape):
        return torch.randint(n, shape, generator=gen, device=device)

    def plaq(i, j):
        ip, jp = (i + 1) % L, (j + 1) % L
        return U[b, 0, i, j] @ U[b, 1, ip, j] @ dag(U[b, 0, i, jp]) @ dag(U[b, 1, i, j])

    for _ in range(n_pairs):
        x, steps = randint(L, (B, 2)), unit[randint(4, (B, n_hops))]
        for _ in range(max_tries):
            d = steps.sum(1)
            y = (x + d) % L
            r = d.abs().sum(1)
            bad = occupied[b, x[:, 0], x[:, 1]] | occupied[b, y[:, 0], y[:, 1]]
            bad |= (r == 0) | (r > R)
            if not bad.any():
                break
            x = torch.where(bad[:, None], randint(L, (B, 2)), x)
            steps = torch.where(bad[:, None, None], unit[randint(4, (B, n_hops))], steps)
        else:
            raise RuntimeError("could not place a flux pair: lower n_pairs or raise L")
        occupied[b, x[:, 0], x[:, 1]] = True
        occupied[b, y[:, 0], y[:, 1]] = True
        partner[b, x[:, 0], x[:, 1]] = d
        partner[b, y[:, 0], y[:, 1]] = -d

        # `A` multiplies the plaquette at p from the left. Moving to the next
        # plaquette multiplies the crossed link, which moves the flux across it;
        # the holonomy already sitting there conjugates the operator of the next
        # hop, so that it cancels exactly what this one leaves behind.
        A = haar((B,), gen, device) if labels is None else labels[randint(len(labels), (B,))]
        p = x.clone()
        for h in range(n_hops):
            i, j = p[:, 0], p[:, 1]
            ip, jp, im, jm = (i + 1) % L, (j + 1) % L, (i - 1) % L, (j - 1) % L
            P = plaq(i, j)
            Ar = dag(P) @ A @ P  # the same operator acting from the right
            ux, uy = U[b, 0, i, j], U[b, 1, i, j]
            # +x̂ crosses U_y(p+x̂), +ŷ crosses U_x(p+ŷ), −x̂ U_y(p), −ŷ U_x(p).
            t = dag(ux) @ A @ ux
            P2 = plaq(ip, j)
            link_px, next_px = t @ U[b, 1, ip, j], P2 @ t @ dag(P2)
            t = dag(uy) @ Ar @ uy
            link_py, next_py = dag(t) @ U[b, 0, i, jp], t
            E = U[b, 0, im, j]
            link_mx, next_mx = dag(Ar) @ uy, E @ Ar @ dag(E)
            F = U[b, 1, i, jm]
            P2 = plaq(i, jm)
            link_my, next_my = A @ ux, P2 @ (F @ A @ dag(F)) @ dag(P2)

            s = steps[:, h]
            which = torch.where(s[:, 0] != 0, (s[:, 0] < 0).long(), 2 + (s[:, 1] < 0).long())
            new = torch.stack([link_px, link_mx, link_py, link_my])[which, b]
            A = reunit(torch.stack([next_px, next_mx, next_py, next_my])[which, b])
            mu = (which < 2).long()
            li = torch.stack([ip, i, i, i])[which, b]
            lj = torch.stack([j, j, jp, j])[which, b]
            U[b, mu, li, lj] = reunit(new)
            p = (p + s) % L

    g = haar((B, L, L), gen, device)
    U = torch.stack(
        [
            g @ U[:, 0] @ dag(torch.roll(g, -1, 1)),
            g @ U[:, 1] @ dag(torch.roll(g, -1, 2)),
        ],
        1,
    )
    return U, partner, occupied


def flux_mask(U, group, tol=1e-6):
    """Plaquettes with non-trivial holonomy, read back from the links."""
    W = plaquette_tensor(U, group)[:, 0]
    return (W - torch.eye(2, dtype=W.dtype, device=W.device)).abs().amax((-1, -2)) > tol


def monotone_paths(d, n_paths):
    """At most ``n_paths`` shortest paths from 0 to ``d``, evenly spread over all.

    Returns the list padded to ``n_paths`` by repetition, and how many are real.
    """
    a = [(0, 1 if d[0] > 0 else -1)] * abs(d[0])
    c = [(1, 1 if d[1] > 0 else -1)] * abs(d[1])
    n = len(a) + len(c)
    paths = []
    for where in itertools.combinations(range(n), len(a)):
        paths.append(tuple(a[0] if k in where else c[0] for k in range(n)))
    if len(paths) > n_paths:
        if n_paths == 1:
            paths = paths[:1]
        else:
            last = len(paths) - 1
            paths = [paths[round(k * last / (n_paths - 1))] for k in range(n_paths)]
    return [paths[k % len(paths)] for k in range(n_paths)], len(paths)


def path_transports(U, R, n_paths, sites):
    """Transporters from ``x`` to ``x + d`` along each path, at the given sites.

    ``sites`` is the ``(b, i, j)`` index triple of the queries. Returns
    ``T`` (n_sites, n_offsets, n_paths, 2, 2), complex64, and the validity mask
    ``(n_offsets, n_paths)``. Offsets are in ``l1_ball_offsets(2, R)`` order.
    """
    U = U.to(torch.complex64)
    back = [dag(torch.roll(U[:, mu], 1, mu + 1)) for mu in range(2)]
    eye = torch.eye(2, dtype=U.dtype, device=U.device)
    memo = {(): eye.expand(U.shape[0], *U.shape[2:4], 2, 2)}

    def transport(path):
        if path not in memo:
            mu, s = path[0]
            rest = torch.roll(transport(path[1:]), -s, mu + 1)
            memo[path] = (U[:, mu] if s > 0 else back[mu]) @ rest
        return memo[path]

    out, valid = [], []
    for d in l1_ball_offsets(2, R):
        paths, n = monotone_paths(d, n_paths)
        seen = {p: transport(p)[sites] for p in dict.fromkeys(paths)}
        out.append(torch.stack([seen[p] for p in paths], 1))
        valid.append([k < n for k in range(n_paths)])
    return torch.stack(out, 1), torch.tensor(valid, device=U.device)
