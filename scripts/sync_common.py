"""What every script of the corrupted-links study shares (``notes/attention_edge_search.md`` §5, §8).

Geometries, disorder, test/validation/tuning sets, the tuned classical solver.
The held-out sets are always drawn on the CPU from fixed seeds and then moved, so
the references and every network are scored on the *same* configurations whatever
the device; ``digest`` is stored in every dump and the reader refuses a mismatch.
"""

import hashlib
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gelt.sync import (  # noqa: E402
    Geometry,
    angle,
    angles,
    at_neighbours,
    hypercubic,
    irls,
    qmul,
    random_graph,
    sample,
    schedule,
)

SIGMA = 0.1
# train: range of p drawn per minibatch. claim: the couplings the readings use.
GEOMS = {
    "graph40": dict(n=40, degree=16, train=(0.55, 0.72), test=(0.5, 0.6, 0.65, 0.7), claim=(0.6, 0.65), batch=32, n_test=2000),
    "graph100": dict(n=100, degree=16, train=(0.55, 0.72), test=(0.6, 0.65), claim=(0.6, 0.65), batch=8, n_test=1000),
    "torus3": dict(L=6, D=3, train=(0.3, 0.45), test=(0.3, 0.35, 0.4, 0.45), claim=(0.35, 0.4), batch=16, n_test=2000),
    "torus4": dict(L=4, D=4, train=(0.4, 0.6), test=(0.4, 0.45, 0.5, 0.55), claim=(0.45, 0.5), batch=16, n_test=2000),
}
SETS = {"test": 1_000_000, "val": 2_000_000, "tune": 3_000_000}


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse(defaults, argv, prefix="SYNC_"):
    """``--name=value`` or ``SYNC_NAME``; anything unknown is refused, not ignored."""
    opt = dict(defaults)
    given = {k[len(prefix):].lower(): v for k, v in os.environ.items() if k.startswith(prefix)}
    for a in argv:
        name, _, v = a.lstrip("-").partition("=")
        given[name.replace("-", "_")] = v
    if given.get("smoke") == "1":  # defaults only: an option given explicitly still wins
        opt.update({k: v for k, v in dict(steps=20, n_test=8, n_val=8, n_tune=8, sweeps="5,10").items() if k in opt})
    for name, v in given.items():
        if name not in opt or v == "":
            raise SystemExit(f"unknown or valueless option {name!r}; known: {sorted(opt)}")
        opt[name] = type(defaults[name])(v)
    if "geom" in opt and opt["geom"] not in GEOMS:
        raise SystemExit(f"geom in {sorted(GEOMS)}")
    return opt


def make_geometry(name, B, gen):
    g = GEOMS[name]
    if "L" in g:
        return hypercubic(g["L"], g["D"], gen.device)
    return random_graph(B, g["n"], g["degree"], gen)


def to(geo, dev):
    f = lambda t: t.to(dev)  # noqa: E731
    return Geometry(f(geo.nbr), f(geo.mask), f(geo.rev), f(geo.loops), f(geo.lmask),
                    [f(s) for s in geo.sweeps], geo.L, geo.D)


def held_out(name, which, p, N, dev):
    """``(geometry, U, Ω, bad, digest)`` of one held-out set; ``N = 0``: the geometry's test size.

    The draws depend on N, so two dumps are comparable only at the same N (the digest).
    """
    N = N or GEOMS[name]["n_test"]
    gen = torch.Generator().manual_seed(SETS[which] + round(1000 * p))
    geo = make_geometry(name, N, gen)
    U, Om, bad = sample(geo, N, p, SIGMA, gen)
    dig = hashlib.sha1(Om.numpy().tobytes() + bad.numpy().tobytes()).hexdigest()[:12]
    return to(geo, dev), U.to(dev), Om.to(dev), bad.to(dev), dig


def chunks(N, size):
    return [slice(i, min(i + size, N)) for i in range(0, N, size)]


def timed(fn, dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    out = fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return out, time.time() - t


# ── the tuned robust solver ───────────────────────────────────────────────────
GRID = [(k, a, b) for k in ("welsch", "gm") for a in (3.0, 2.0, 1.4) for b in (0.25, 0.35, 0.5)]


def tune_irls(U, geo, Om, guesses, keep=12):
    """Best ``keep`` of (start, kernel, schedule) by mean error on the tuning set."""
    rows = []
    for i in range(guesses.shape[2]):
        for k, a, b in GRID:
            e = angles(irls(U, guesses[:, :, i], geo, k, schedule(a, b)), Om).mean().item()
            rows.append((e, i, k, a, b))
    return [r[1:] for r in sorted(rows)[:keep]]


def run_irls(U, geo, guesses, cfg):
    i, k, a, b = cfg
    return irls(U, guesses[:, :, i], geo, k, schedule(a, b))


def agreement(U, geo, phi, s=0.35):
    """The robust objective, which needs no truth: used to pick among several starts."""
    m = qmul(U, at_neighbours(phi, geo.nbr))
    return (torch.exp(-(angle(m, phi[:, :, None].expand_as(m)) / s) ** 2 / 2) * geo.mask).sum((1, 2))


def multi_start(U, geo, guesses, cfgs):
    runs = torch.stack([run_irls(U, geo, guesses, c) for c in cfgs])
    best = torch.stack([agreement(U, geo, r) for r in runs]).argmax(0)
    return runs[best, torch.arange(len(U), device=U.device)]
