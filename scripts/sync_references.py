"""The classical side of the corrupted-links study, on one geometry.

Every solver is tuned on its own configurations and scored on the test set the
networks are scored on (``scripts/sync_common.py``):

  static       leading eigenvector of the unweighted connection matrix
  irls         tuned robust least squares, best single start of four
  starts12     the twelve best (start, kernel, schedule), picked per configuration
               by the robust objective, which needs no truth
  mcK          annealed Metropolis on the exact posterior from the IRLS solution,
               K sweeps, told p and σ; mcK_cold without annealing (on a torus
               the cold chain is the good one, on a graph the annealed one)
  truth        the same chain started at the truth: the information limit if the
               chain has equilibrated, optimistic if it has not
  oracle       IRLS with the bad links removed by hand

    python scripts/sync_references.py --geom=graph40
    python scripts/sync_references.py --geom=torus4 --smoke=1
"""

import os
import sys

import torch
from sync_common import GEOMS, SIGMA, angles, chunks, device, held_out, multi_start, parse, run_irls, timed, tune_irls

from gelt.sync import irls, leading_frames, metropolis, starts

OPTIONS = dict(geom="graph40", n_test=0, n_tune=256, chunk=500, sweeps="50,200,600", ps="", out="results/sync", smoke=0)


def main():
    opt = parse(OPTIONS, sys.argv[1:])
    dev, name = device(), opt["geom"]
    ps = [float(x) for x in opt["ps"].split(",")] if opt["ps"] else GEOMS[name]["test"]
    sweeps = [int(x) for x in opt["sweeps"].split(",")]
    res = {}
    for p in ps:
        geo, U, Om, _, _ = held_out(name, "tune", p, opt["n_tune"], dev)
        cfgs = tune_irls(U, geo, Om, starts(U, geo))
        geo, U, Om, bad, dig = held_out(name, "test", p, opt["n_test"], dev)
        gen = torch.Generator(dev).manual_seed(11)
        err, sec = {}, {}

        def score(key, fn, base=0.0):
            parts, t = [], 0.0
            for s in chunks(len(U), opt["chunk"]):
                x, dt = timed(lambda s=s: fn(s), dev)
                parts.append(x)
                t += dt
            sol = torch.cat(parts)
            err[key], sec[key] = angles(sol, Om).cpu(), base + 1000 * t / len(U)
            return sol

        score("static", lambda s: leading_frames(U[s], geo[s].mask.expand(U[s].shape[:3]).float(), geo[s]))
        one = score("irls", lambda s: run_irls(U[s], geo[s], starts(U[s], geo[s]), cfgs[0]))
        score("starts12", lambda s: multi_start(U[s], geo[s], starts(U[s], geo[s]), cfgs))
        for k in sweeps:
            score(f"mc{k}", lambda s, k=k: metropolis(U[s], geo[s], one[s], p, SIGMA, k, gen), sec["irls"])
            score(f"mc{k}_cold", lambda s, k=k: metropolis(U[s], geo[s], one[s], p, SIGMA, k, gen, anneal=False), sec["irls"])
        k = sweeps[min(2, len(sweeps) - 1)]
        score("truth", lambda s: metropolis(U[s], geo[s], Om[s], p, SIGMA, k, gen, anneal=False))

        def known(s):
            g, w = geo[s], (geo[s].mask & ~bad[s]).float()
            g = type(g)(g.nbr, g.mask & ~bad[s], g.rev, g.loops, g.lmask, g.sweeps, g.L, g.D)
            return irls(U[s], leading_frames(U[s], w + 1e-6, g), g, "welsch", [0.5])

        score("oracle", known)
        res[p] = dict(err=err, ms=sec, cfg=cfgs[0], digest=dig)
        print(f"{name} p {p} ({len(U)} configurations, {dev}) best {cfgs[0]}\n   " + "  ".join(
            f"{k} {v.mean():.1f}±{v.std() / len(v) ** .5:.1f} [{sec[k]:.1f} ms]" for k, v in err.items()), flush=True)
    os.makedirs(opt["out"], exist_ok=True)
    tag = "_smoke" if opt["smoke"] else ""
    torch.save(dict(options=opt, res=res), os.path.join(opt["out"], f"refs_{name}{tag}.pt"))


if __name__ == "__main__":
    main()
