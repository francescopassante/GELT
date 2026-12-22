"""One network of the corrupted-links study (``notes/attention_edge_search.md`` §5, §8).

Arms
  static, loops, attn   ``gelt.sync.FrameNet``: the same equivariant message
                        passing on frames, the weight reading site scalars / those
                        and local Wilson loops / those and the agreement of the two
                        frames. Both geometries.
  lcnn, gelt            the repo's own classes on plaquettes (``gelt.sync.LinkNet``),
                        saying which links are good; frames = leading eigenvector
                        with those weights. Torus only.

Every arm is scored as it is (``own``) and followed by the tuned robust solver
(``irls``), the better of the two being chosen on the tuning set (``net``). The
second back-end is one hand-written attention head, iterated: without it a static
net would be compared with a handicap (2026-12-22: the ``loops`` net alone is 10–15°
behind ``attn``, followed by IRLS it is ahead of it).

Endless fresh data, the noise level drawn per minibatch; one-cycle-like cosine rate;
the checkpoint with the best validation angle is the one tested. The dump holds the
angle of every test configuration, so every comparison is paired offline.

    python scripts/sync_train.py --geom=graph40 --arm=attn --lr=3e-3 --seed=0
    python scripts/sync_train.py --geom=torus3 --arm=lcnn --smoke=1
"""

import copy
import math
import os
import sys
import time

import torch
from sync_common import (
    GEOMS,
    SIGMA,
    angles,
    chunks,
    device,
    held_out,
    make_geometry,
    parse,
    run_irls,
    timed,
    tune_irls,
)

from gelt.sync import (
    FrameNet,
    LinkNet,
    frame_loss,
    irls,
    leading_frames,
    link_loss,
    loop_angles,
    metropolis,
    sample,
    schedule,
    starts,
)

ARMS = ("static", "loops", "attn", "lcnn", "gelt")
OPTIONS = dict(geom="graph40", arm="attn", seed=0, lr=3e-3, steps=10000, batch=0, n_val=256, n_test=0,
               n_tune=256, chunk=100, evals=20, transfer="", out="results/sync", tag="", smoke=0)  # fmt: skip


def build(arm, geom):
    if arm in FrameNet.ARMS:
        return FrameNet(arm)
    if "L" not in GEOMS[geom]:
        raise SystemExit(f"{arm} needs a torus")
    return LinkNet(arm, GEOMS[geom]["L"], GEOMS[geom]["D"])


def loss_of(net, geo, U, Om, bad):
    if isinstance(net, FrameNet):
        with torch.no_grad():
            phi, a = starts(U, geo), loop_angles(U, geo)
        return frame_loss(net(U, geo, phi, a), Om)
    with torch.no_grad():
        W, T = net.inputs(U)
    return link_loss(net(W, T), bad)


@torch.no_grad()
def solve(net, geo, U, chunk, cfg=None):
    """Frames of every configuration; ``cfg`` = followed by this robust solver."""
    out = []
    for s in chunks(len(U), chunk):
        g, u = geo[s], U[s]
        if isinstance(net, FrameNet):
            phi = net(u, g, starts(u, g), loop_angles(u, g))[-1][:, :, 0]
        else:
            phi = leading_frames(u, net.weights(net(*net.inputs(u)), g) + 1e-6, g)
        out.append(phi if cfg is None else run_irls(u, g, phi[:, :, None], cfg))
    return torch.cat(out)


def main():
    opt = parse(OPTIONS, sys.argv[1:])
    if opt["arm"] not in ARMS:
        raise SystemExit(f"arm in {ARMS}")
    dev, name, spec = device(), opt["geom"], GEOMS[opt["geom"]]
    stem = f"{name}_{opt['arm']}_lr{opt['lr']:g}_s{opt['seed']}{opt['tag']}{'_smoke' if opt['smoke'] else ''}"
    path = os.path.join(opt["out"], stem + ".pt")
    if os.path.exists(path) and not opt["smoke"]:
        print(f"{path} exists, skipped")
        return
    torch.manual_seed(opt["seed"])
    net = build(opt["arm"], name).to(dev)
    par = sum(q.numel() * (2 if q.is_complex() else 1) for q in net.parameters())
    gen = torch.Generator(dev).manual_seed(10_000 + opt["seed"])
    val = {p: held_out(name, "val", p, opt["n_val"], dev)[:3] for p in spec["claim"]}

    def validate():
        net.eval()
        e = []
        for geo, U, Om in val.values():
            phi = solve(net, geo, U, opt["chunk"])
            if isinstance(net, LinkNet):
                phi = irls(U, phi, geo, "welsch", schedule(1.4, 0.35))
            e.append(angles(phi, Om).mean().item())
        net.train()
        return sum(e) / len(e)

    B, steps = opt["batch"] or spec["batch"], opt["steps"]
    adam = torch.optim.Adam(net.parameters(), lr=opt["lr"])
    best, state, curve, skipped, t0 = math.inf, copy.deepcopy(net.state_dict()), [], 0, time.time()
    print(f"{stem}: {par} real parameters, batch {B}, {steps} steps on {dev}; untrained val {validate():.2f}", flush=True)
    for i in range(steps):
        adam.param_groups[0]["lr"] = opt["lr"] * min(1, (i + 1) / 200) * (0.5 * (1 + math.cos(math.pi * i / steps)) + 0.01)
        lo, hi = spec["train"]
        p = lo + (hi - lo) * torch.rand((), generator=gen, device=dev).item()
        geo = make_geometry(name, B, gen)
        U, Om, bad = sample(geo, B, p, SIGMA, gen)
        loss = loss_of(net, geo, U, Om, bad)
        adam.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(norm):
            adam.step()
        else:  # an L-CNN stack can overflow on one minibatch; counted, not hidden
            skipped += 1
        if (i + 1) % max(1, steps // opt["evals"]) == 0 or i + 1 == steps:
            v = validate()
            curve.append((i + 1, loss.item(), v))
            if v < best:
                best, state = v, copy.deepcopy(net.state_dict())
            print(f"  step {i + 1:6d} loss {loss.item():.4f} val {v:.2f} (best {best:.2f}) skipped {skipped} "
                  f"{1000 * (time.time() - t0) / (i + 1):.0f} ms/step", flush=True)
    net.load_state_dict(state)
    net.eval()

    res = {}
    for g_name, ps in [(name, spec["test"])] + [(t, GEOMS[t]["test"]) for t in opt["transfer"].split(",") if t]:
        for p in ps:
            geo, U, Om, _, dig = held_out(g_name, "test", p, opt["n_test"], dev)
            err, ms = {}, {}
            tg, tU, tO, _, _ = held_out(g_name, "tune", p, opt["n_tune"], dev)
            own = solve(net, tg, tU, opt["chunk"])
            cfg = tune_irls(tU, tg, tO, own[:, :, None], keep=1)[0]
            plain = angles(own, tO).mean() < angles(run_irls(tU, tg, own[:, :, None], cfg), tO).mean()
            chosen = "own" if plain else "irls"
            for key, c in (("own", None), ("irls", cfg)):
                phi, t = timed(lambda c=c: solve(net, geo, U, opt["chunk"], c), dev)
                err[key], ms[key] = angles(phi, Om).cpu(), 1000 * t / len(U)
                if key == chosen:
                    err["net"], ms["net"], sol = err[key], ms[key], phi
            # as a start for a short chain that is told the noise law: reported, not read
            g2 = torch.Generator(dev).manual_seed(12)
            mc = torch.cat([metropolis(U[s], geo[s], sol[s], p, SIGMA, 50, g2, anneal=False) for s in chunks(len(U), 250)])
            err["net+mc50_cold"] = angles(mc, Om).cpu()
            res[g_name, p] = dict(err=err, ms=ms, digest=dig, backend=chosen, cfg=cfg)
            print(f"TEST {g_name} p {p}: " + "  ".join(
                f"{k} {v.mean():.2f}±{v.std() / len(v) ** .5:.2f}" for k, v in err.items() if k != "net")
                  + f"  back-end {chosen} [{ms['net']:.2f} ms/conf]", flush=True)
    os.makedirs(opt["out"], exist_ok=True)
    torch.save(dict(options=opt, parameters=par, val=best, curve=curve, skipped=skipped, res=res,
                    ms_step=1000 * (time.time() - t0) / steps, state=state), path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
