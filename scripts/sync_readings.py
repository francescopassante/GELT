"""Readings of the corrupted-links study, fixed before any production run.

Written 2026-12-22 (``notes/attention_edge_search.md`` §8). Everything is offline and
paired configuration by configuration; a dump scored on other configurations than
the references is refused.

*Ahead* means: mean paired difference ≤ −3σ at **both** claim couplings of the
geometry, for **3 of 3** trainings (seed s against seed s). Every network is taken with
its better back-end, chosen on the tuning set. The classical benchmark is
``starts12``: tuned IRLS from the *same four guesses* the networks receive, twelve
runs, picked without the truth.

  S0   scout, stop rule. The attention run chosen by validation among the three
       rates must be ahead of starts12 on graph40 (one training). If not, the study
       is closed: longer training does not lift it over the hand-written head.
  YES  attention ahead of ``loops`` and of starts12 on graph40, and ahead of
       ``lcnn`` and of starts12 on torus3.
  HALF ahead of ``loops`` and of ``lcnn``, not of starts12 on both: an edge over the
       convolution, the learned head being worth the hand-written one.
  NO   not ahead of ``loops`` or not ahead of ``lcnn``: a static net followed by the
       hand-written head does as well.

Monte Carlo is printed beside every verdict and enters none: it is told the noise
law. ``static``, ``gelt`` against ``lcnn`` (the two classes of the thesis on equal
input and output) and the transfer to 100 sites are reported, not read.

    python scripts/sync_readings.py                 # tables and verdict
    python scripts/sync_readings.py --scout=1       # exit code 0 if S0 passes
    python scripts/sync_readings.py --todo=1        # runs still missing, one per line
                                                    # (--only=graph40:attn --seeds=1: the scout's)
"""

import glob
import os
import sys

import torch
from sync_common import GEOMS, parse

OPTIONS = dict(out="results/sync", scout=0, todo=0, seeds=3, only="", smoke=0)
ARMS = {"graph40": ("attn", "loops", "static"), "torus3": ("attn", "lcnn", "loops", "gelt", "static")}
RATES = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]  # swept: the middle three; the outer two if the best sits at the edge


def load(out, smoke):
    end, runs, refs = "_smoke.pt" if smoke else ".pt", {}, {}
    for f in sorted(glob.glob(os.path.join(out, "*.pt"))):
        if f.endswith("_smoke.pt") != bool(smoke):
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        if os.path.basename(f).startswith("refs_"):
            refs[os.path.basename(f)[5:-len(end)]] = d["res"]
        elif not d["options"]["tag"]:
            o = d["options"]
            runs.setdefault((o["geom"], o["arm"]), {})[o["lr"], o["seed"]] = d
    return runs, refs


def best_rate(runs, geom, arm):
    """(rate, missing sweep rates) from the seed-0 validation angles."""
    have = {lr: d["val"] for (lr, s), d in runs.get((geom, arm), {}).items() if s == 0}
    miss = [r for r in RATES[1:4] if r not in have]
    if miss:
        return None, miss
    best = min(have, key=have.get)
    i = RATES.index(best)
    edge = [RATES[j] for j in (i - 1, i + 1) if 0 <= j < len(RATES) and RATES[j] not in have]
    return best, edge


def todo(runs, seeds, only=""):
    """Missing runs in order: the sweeps, their extension, then the other seeds."""
    out = []
    for geom, arms in ARMS.items():
        for arm in arms:
            if only and only != f"{geom}:{arm}":
                continue
            best, miss = best_rate(runs, geom, arm)
            if miss:
                out += [(geom, arm, r, 0) for r in miss]
            else:
                out += [(geom, arm, best, s) for s in range(1, seeds) if (best, s) not in runs[geom, arm]]
    return out


def paired(a, b):
    d = (a - b).double()
    return d.mean().item(), (d.std() / len(d) ** 0.5).item()


def check(d, refs, geom, p):
    if d["res"][geom, p]["digest"] != refs[geom][p]["digest"]:
        raise SystemExit(f"{geom} p {p}: a network and the references were scored on different configurations")
    return d["res"][geom, p]["err"]


def ahead(runs, refs, geom, arm, other, seeds):
    """Paired differences of ``arm`` against a reference or a network, and the verdict."""
    lr = best_rate(runs, geom, arm)[0]
    lo = best_rate(runs, geom, other)[0] if (geom, other) in runs else None
    ok, rows = True, []
    for s in range(seeds):
        for p in GEOMS[geom]["claim"]:
            a = check(runs[geom, arm][lr, s], refs, geom, p)["net"]
            b = check(runs[geom, other][lo, s], refs, geom, p)["net"] if lo else refs[geom][p]["err"][other]
            m, e = paired(a, b)
            ok &= m <= -3 * e
            rows.append(f"p{p:g} s{s} {m:+.2f}±{e:.2f}")
    print(f"  {geom}: {arm} against {other}: {'AHEAD' if ok else 'not ahead'}   " + "  ".join(rows))
    return ok


def tables(runs, refs):
    for geom in refs:
        print(f"\n== {geom}: mean angle in degrees, all test configurations")
        for p, r in refs[geom].items():
            print(f"  p {p:g}  " + "  ".join(f"{k} {v.mean():.1f} [{r['ms'][k]:.1f}ms]" for k, v in r["err"].items()))
        for arm in ARMS.get(geom, ()):
            for (lr, s), d in sorted(runs.get((geom, arm), {}).items()):
                c = [v for _, _, v in d["curve"]]
                late = 100 * (1 - c[-1] / c[max(0, 3 * len(c) // 4 - 1)])
                cells = "  ".join(f"p{p:g} {x['err']['own'].mean():.1f}/{x['err']['irls'].mean():.1f}"
                                  for (g, p), x in d["res"].items() if g == geom)
                print(f"  {arm:6s} lr {lr:g} s{s} par {d['parameters']} val {d['val']:.2f}  own/+irls {cells}"
                      f"  last quarter {late:+.1f}% skipped {d['skipped']} {d['ms_step']:.0f} ms/step")
                far = [f"{g} p{p:g} {x['err']['net'].mean():.1f}" for (g, p), x in d["res"].items() if g != geom]
                if far:
                    print("         transfer: " + "  ".join(far))


def main():
    opt = parse(OPTIONS, sys.argv[1:])
    runs, refs = load(opt["out"], opt["smoke"])
    if opt["todo"]:
        for g, a, lr, s in todo(runs, opt["seeds"], opt["only"]):
            print(f"{g} {a} {lr:g} {s}")
        return 0
    if opt["scout"]:
        if "graph40" not in refs or best_rate(runs, "graph40", "attn")[0] is None:
            print("S0 cannot be read: references or scout runs missing")
            return 2
        ok = ahead(runs, refs, "graph40", "attn", "starts12", 1)
        print("S0 PASSED: the main part may run" if ok else
              "S0 FAILED: attention is not ahead of the tuned classical solver with equal starts. Closed.")
        return 0 if ok else 1
    tables(runs, refs)
    left = todo(runs, opt["seeds"])
    print("\n== readings")
    if left or not set(ARMS) <= set(refs):
        print(f"  not read: {len(left)} runs missing, references for {sorted(refs)}")
        return 2
    n = opt["seeds"]
    g1, g2 = ahead(runs, refs, "graph40", "attn", "loops", n), ahead(runs, refs, "graph40", "attn", "starts12", n)
    t1, t2 = ahead(runs, refs, "torus3", "attn", "lcnn", n), ahead(runs, refs, "torus3", "attn", "starts12", n)
    ahead(runs, refs, "torus3", "attn", "loops", n)
    ahead(runs, refs, "torus3", "gelt", "lcnn", n)
    print("  VERDICT: " + ("YES" if g1 and g2 and t1 and t2 else "HALF" if g1 and t1 else "NO"))
    for geom in ARMS:
        for p in GEOMS[geom]["claim"]:
            r = refs[geom][p]
            a = runs[geom, "attn"][best_rate(runs, geom, "attn")[0], 0]["res"][geom, p]
            mc = {k: v.mean().item() for k, v in r["err"].items() if k.startswith("mc")}
            k = min(mc, key=mc.get)
            fast = [q for q in mc if mc[q] <= a["err"]["net"].mean() and r["ms"][q] <= a["ms"]["net"]]
            print(f"  Monte Carlo, {geom} p{p:g}: best {k} {mc[k]:.1f} against attention {a['err']['net'].mean():.1f}; "
                  f"as good and as fast: {fast or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
