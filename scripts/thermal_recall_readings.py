"""Readings of phase B, offline from ``results/recall/thermal_nets/*.pt``.

The criteria are those of ``notes/colour_recall.md`` §5.5, fixed after the gate and
before any network was trained on a thermal field. Everything is at the distances
never seen in training (4…6), in every one of three seeds unless said otherwise;
Δ = R²(gelt0) − R²(uniform) at the same coupling and seed. ``uniform`` is the
static family that transfers, and it already contains what can be had without
looking at colour (1/N ≈ 0.09).

  OFF     Δ ≤ 0.10 at β = 9 and 9.6, the confining side
  ON      Δ ≥ 0.20 at β = 9.8 and ≥ 0.40 at β = 12, the frozen side
  JUMP    seed mean: at least half of the change from 9 to 12 is between 9.6 and 9.8
  STATIC  no other static arm exceeds ``uniform`` + 0.05, at any coupling

All four → R-PHASE: the lead of attention switches on with the phase in which
colour is coherent. Reported beside it, never part of it: GELT against the
two-number classical reader, paired on the same slices, errors over the
independent chains. A lead there would first call for a stronger classical reader.

    python scripts/thermal_recall_readings.py
    python scripts/thermal_recall_readings.py --scout=1   # exit 1 if GELT did not learn at β = 12
"""

import os
import sys
from statistics import mean, stdev

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colour_recall_readings import load, val_seen  # noqa: E402

BETAS, SEEDS, PAIRS, NEAR, STEPS = (9.0, 9.6, 9.8, 12.0), (0, 1, 2), 18, 3, 8000
STATIC = ("frozen", "lcnn_l", "static")
SHOWN = ("gelt0", "gelt", *STATIC, "uniform", "reader")
FAR, SEEN = f"far_n{PAIRS}", f"seen_n{PAIRS}"


def table(runs):
    """(arm, β) → seed → run, production settings only."""
    out = {}
    for r in runs:
        o = r["opt"]
        # an untrained arm has no steps, so whatever the option said is irrelevant
        if o["group"] == "2I" and (o["pairs"], o["near"]) == (PAIRS, NEAR) and (not r["dof"] or o["steps"] == STEPS):
            if r["test"]:
                out.setdefault((o["arm"], o["beta"]), {})[o["seed"]] = r
    return out


def r2(t, arm, beta, split=FAR):
    return {s: r["test"][split]["r2"] for s, r in t.get((arm, beta), {}).items()}


def paired(a, b, split=FAR):
    """R²(a) − R²(b) on the same slices, with the error over independent chains."""
    x, y = a["test"][split], b["test"][split]
    if not (torch.equal(x["n"], y["n"]) and torch.equal(x["chain"], y["chain"])):
        raise SystemExit("the two runs were not tested on the same slices")
    k = int(x["chain"].max()) + 1
    d, n = (torch.zeros(k, dtype=torch.float64).index_add_(0, x["chain"], v) for v in (y["sse"] - x["sse"], x["n"]))
    one = (d.sum() - d) / (n.sum() - n)
    return (d.sum() / n.sum()).item(), ((k - 1) / k * ((one - one.mean()) ** 2).sum()).sqrt().item()


def verdict(t):
    """(name, lines)."""
    missing = [f"{a} at β = {b:g}" for a in ("gelt0", "uniform", *STATIC) for b in BETAS
               if set(r2(t, a, b)) < set(SEEDS)]  # fmt: skip
    if missing:
        return "NOT READ", [f"three seeds needed of: {', '.join(missing)}"]
    delta = {b: [r2(t, "gelt0", b)[s] - r2(t, "uniform", b)[s] for s in SEEDS] for b in BETAS}
    ok, why = {}, []
    off = max(max(delta[b]) for b in (9.0, 9.6))
    ok["OFF"] = off <= 0.10
    why.append(f"OFF     largest lead on the confining side {off:+.3f} (needs ≤ 0.10)")
    ok["ON"] = min(delta[9.8]) >= 0.20 and min(delta[12.0]) >= 0.40
    why.append(f"ON      smallest lead {min(delta[9.8]):+.3f} at 9.8 (needs ≥ 0.20), "
               f"{min(delta[12.0]):+.3f} at 12 (needs ≥ 0.40)")  # fmt: skip
    m = {b: mean(v) for b, v in delta.items()}
    jump, total = m[9.8] - m[9.6], m[12.0] - m[9.0]
    ok["JUMP"] = total > 0 and jump >= 0.5 * total
    why.append(f"JUMP    {jump:+.3f} between 9.6 and 9.8, of {total:+.3f} in all (needs ≥ half)")
    worst = max((r2(t, a, b)[s] - r2(t, "uniform", b)[s], a, b) for a in STATIC for b in BETAS for s in SEEDS)
    ok["STATIC"] = worst[0] <= 0.05
    why.append(f"STATIC  best static − uniform {worst[0]:+.3f} ({worst[1]} at {worst[2]:g}, needs ≤ 0.05)")
    failed = [k for k, v in ok.items() if not v]
    return ("R-PHASE" if not failed else "NO: " + ", ".join(failed) + " fails"), why


def scout(t):
    g, u = r2(t, "gelt0", 12.0), r2(t, "uniform", 12.0)
    if 0 not in g or 0 not in u:
        return False, "gelt0 or uniform at β = 12, seed 0, is missing or diverged"
    return g[0] - u[0] >= 0.20, f"β = 12, seed 0: gelt0 {g[0]:+.3f}, uniform {u[0]:+.3f} (lead needs ≥ 0.20)"


def show(v):
    x = list(v.values())
    return "–" if not x else f"{mean(x):+.3f}" + (f"±{stdev(x):.3f}" if len(x) > 1 else "")


def main():
    folder, only_scout = "results/recall/thermal_nets", False
    for a in sys.argv[1:]:
        k, _, v = a.lstrip("-").partition("=")
        if k == "dir" and v:
            folder = v
        elif k == "scout" and v == "1":
            only_scout = True
        else:
            raise SystemExit(f"unknown option {a!r}")
    t = table(load(folder))
    if only_scout:
        good, line = scout(t)
        print(f"scout: {'go on' if good else 'STOP, look at the training curves'}\n  {line}")
        raise SystemExit(0 if good else 1)
    if not t:
        raise SystemExit(f"no production dumps in {folder}")
    for split, what in ((FAR, "distances never seen, 4–6"), (SEEN, "trained distances, 1–3")):
        print(f"\nR² at the {what}: mean ± seed sd")
        print("  arm      seeds " + " ".join(f"{f'β = {b:g}':>14s}" for b in BETAS))
        for a in SHOWN:
            if any((a, b) in t for b in BETAS):
                n = max(len(t.get((a, b), {})) for b in BETAS)
                print(f"  {a:8s} {n:5d} " + " ".join(f"{show(r2(t, a, b, split)):>14s}" for b in BETAS))
    print("\nstill learning? validation R² at the trained distances, last-quarter gain (seed 0)")
    for (a, b), runs in sorted(t.items()):
        h = runs[0]["history"] if 0 in runs else []
        if h:
            print(f"  {a:8s} β = {b:<4g} {val_seen(runs[0]):+.3f}  gain {h[-1][2] - h[3 * len(h) // 4][2]:+.4f}  "
                  f"skipped {runs[0]['skipped']}  {1e3 * runs[0]['sec_per_step']:.0f} ms/step")  # fmt: skip
    print("\nGELT − the two-number classical reader, same slices, ± over independent chains (reported)")
    for a in ("gelt0", "gelt"):
        for split, what in ((SEEN, "1–3"), (FAR, "4–6")):
            for b in BETAS:
                ref = t.get(("reader", b), {}).get(0)
                x = [paired(r, ref, split) for _, r in sorted(t.get((a, b), {}).items())] if ref else []
                if x:
                    ahead = len(x) == len(SEEDS) and all(d >= 3 * e for d, e in x)
                    print(f"  {a:5s} {what} β = {b:<4g} " + "  ".join(f"{d:+.3f}±{e:.3f}" for d, e in x)
                          + ("   ahead at 3σ in every seed: strengthen the reader first" if ahead else ""))  # fmt: skip
    name, why = verdict(t)
    print(f"\nREADING B: {name}", *why, sep="\n  ")


if __name__ == "__main__":
    main()
