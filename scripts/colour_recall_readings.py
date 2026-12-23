"""Readings of the colour-recall study, phase A, offline from ``results/recall/*.pt``.

The criteria are those of ``notes/colour_recall.md`` §5, fixed before any
production run; this script only applies them. On SU(2), ≈ 12 candidates, rates
chosen at the *trained* distances:

  valid   (V1) the best static arm at the trained distances is ≥ 0.20 above
          ``uniform`` there: it does have capacity; (V2) trained on 1…6, the same
          arm gains ≥ 0.30 at 4…6: what it lacks is not reach.
  R-COST  gelt0 ≥ 0.90 at the unseen distances in 3 of 3 seeds; every static arm
          ≤ ``uniform`` of the same seed + 0.05 in 3 of 3; and so is the best
          static arm (at the unseen distances) with twice the steps.
  R-EFF   some static arm exceeds 0.50 there: the claim is false.
  R-0     some gelt0 seed is below 0.70 there.
  else    reported, not read.

    python scripts/colour_recall_readings.py             # everything available
    python scripts/colour_recall_readings.py --rates=1   # "arm:rate …" for the batch
    python scripts/colour_recall_readings.py --best=seen|far   # best static "arm:rate"
    python scripts/colour_recall_readings.py --scout=1   # exit 1 if R-EFF already holds
    python scripts/colour_recall_readings.py --gate=1    # exit 1 unless the gate passed
"""

import glob
import math
import os
import sys
from statistics import mean, stdev

import torch

STATIC = ("frozen", "lcnn_s", "lcnn_l", "static")
SHOWN = ("gelt0", "gelt", *STATIC, "uniform", "blind", "rule")
STEPS, NEAR, PAIRS, SEEDS = 20000, 3, 18, (0, 1, 2)


def load(folder):
    runs = []
    for f in sorted(glob.glob(os.path.join(folder, "recall_*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if not d["opt"]["smoke"] and not d["opt"]["tag"]:
            runs.append(d)
    return runs


def pick(runs, **want):
    want = dict(group="SU2", near=NEAR, steps=STEPS, pairs=PAIRS) | want
    return [r for r in runs if all(r["opt"][k] == v for k, v in want.items())]


def val_seen(r):
    return max((h[2] for h in r["history"] if not math.isnan(h[2])), default=-math.inf)


def rates(runs, group="SU2"):
    """arm → (best rate, is it at the edge of those tried), from seed 0 at the trained distances."""
    out = {}
    for arm in SHOWN[:-2]:
        rs = pick(runs, group=group, arm=arm, seed=0)
        if rs:
            lr = max(rs, key=val_seen)["opt"]["lr"]
            tried = sorted(r["opt"]["lr"] for r in rs)
            out[arm] = lr, len(tried) < 3 or lr in (tried[0], tried[-1])
    return out


def cell(runs, arm, lr, split, group="SU2", pairs=PAIRS, **kw):
    """seed → R² of one arm at one rate."""
    key = split if split == "big" else f"{split}_n{pairs}"
    rs = pick(runs, group=group, arm=arm, lr=lr, pairs=pairs, **kw)
    return {r["opt"]["seed"]: r["test"][key]["r2"] for r in rs if key in r["test"]}


def best_static(runs, split):
    lr = rates(runs)
    score = {a: cell(runs, a, lr[a][0], split) for a in STATIC if a in lr}
    score = {a: mean(v.values()) for a, v in score.items() if v}
    return (max(score, key=score.get), lr[max(score, key=score.get)][0]) if score else None


def verdict(runs):
    """(name, list of lines explaining it)."""
    lr, why = rates(runs), []
    missing = [a for a in ("gelt0", "uniform", *STATIC)
               if a not in lr or set(cell(runs, a, lr[a][0], "far")) < set(SEEDS)]  # fmt: skip
    far = {a: cell(runs, a, lr[a][0], "far") for a in lr}
    seen = {a: cell(runs, a, lr[a][0], "seen") for a in lr}
    doubled = {a: cell(runs, a, lr[a][0], "far", steps=2 * STEPS) for a in STATIC if a in lr}

    # falsification needs no complete table: one static run is enough
    over = [(a, s, v) for t in (far, doubled) for a in STATIC for s, v in t.get(a, {}).items() if v > 0.5]
    if over:
        return "R-EFF", [f"{a} seed {s} reaches {v:.3f} > 0.50 at the unseen distances" for a, s, v in over]
    low = [(s, v) for s, v in far.get("gelt0", {}).items() if v < 0.70]
    if low:
        return "R-0", [f"gelt0 seed {s} is at {v:.3f} < 0.70 at the unseen distances" for s, v in low]
    if missing:
        return "NOT READ", [f"three seeds needed of: {', '.join(missing)}"]

    edge = [a for a in lr if lr[a][1]]
    if edge:
        why.append(f"warning: rate not bracketed for {', '.join(edge)} (EXTRA=… in the batch)")
    a, b = best_static(runs, "seen"), best_static(runs, "far")
    v1 = mean(seen[a[0]].values()) - mean(seen["uniform"].values())
    ctl = cell(runs, a[0], a[1], "far", near=6)
    v2 = ctl[0] - far[a[0]][0] if 0 in ctl else None
    why.append(f"V1 {a[0]} − uniform at the trained distances {v1:+.3f} (needs ≥ +0.20)")
    why.append(f"V2 {a[0]} trained on 1…6 gains " + ("? (run the control)" if v2 is None else f"{v2:+.3f}")
               + " at 4…6 (needs ≥ +0.30)")  # fmt: skip
    if v2 is None or not doubled.get(b[0]):
        why.append(f"needed: the control on {a[0]} and {b[0]} at twice the steps (PARTS=control)")
        return "NOT READ", why
    if v1 < 0.20 or v2 < 0.30:
        return "NOT VALID", why
    ok = [min(far["gelt0"].values()) >= 0.90]
    why.append(f"gelt0 worst seed {min(far['gelt0'].values()):.3f} (needs ≥ 0.90)")
    for name, t in [(x, far[x]) for x in STATIC] + [(b[0] + " ×2 steps", doubled[b[0]])]:
        gap = max(v - far["uniform"][s] for s, v in t.items())
        ok.append(gap <= 0.05)
        why.append(f"{name} − uniform, worst seed {gap:+.3f} (needs ≤ +0.05)")
    return ("R-COST" if all(ok) else "BETWEEN: reported, not read"), why


def show(v):
    x = list(v.values())
    return "      –      " if not x else f"{mean(x):+.3f}" + (f"±{stdev(x):.3f}" if len(x) > 1 else "      ")


def table(runs, group, pairs=PAIRS):
    lr = rates(runs)  # the SU(2) rates everywhere: the other cells are not swept
    print(f"\n{group}, trained at {pairs} pairs: R², mean ± seed sd")
    cols = [f"seen_n{pairs}", f"far_n{pairs}", *(f"far_n{p}" for p in (6, 18, 36) if p != pairs), "big"]
    print(f"  {'arm':8s} {'real DOF':>9s} seeds " + " ".join(f"{c:>13s}" for c in cols))
    for arm in SHOWN:
        rs = pick(runs, group=group, arm=arm, pairs=pairs)
        rs = [r for r in rs if arm in SHOWN[-2:] or r["opt"]["lr"] == lr.get(arm, (0,))[0]]
        if rs:
            row = " ".join(f"{show({r['opt']['seed']: r['test'][c]['r2'] for r in rs if c in r['test']}):>13s}" for c in cols)
            print(f"  {arm:8s} {rs[0]['dof']:9d} {len(rs):5d} {row}")


def main():
    folder, flags = "results/recall", {}
    for a in sys.argv[1:]:
        k, _, v = a.lstrip("-").partition("=")
        if k == "dir":
            folder = v
        elif k in ("rates", "best", "scout", "gate") and v:
            flags[k] = v
        else:
            raise SystemExit(f"unknown option {a!r}")
    path = os.path.join(folder, "gate.pt")
    g = torch.load(path, weights_only=False) if os.path.exists(path) else None
    if "gate" in flags:
        good = g is not None and g["passed"] and not g["opt"]["smoke"]
        print("gate passed" if good else "gate missing, failed, or a smoke run")
        raise SystemExit(0 if good else 1)
    runs = load(folder)
    if "rates" in flags:
        print(" ".join(f"{a}:{lr:g}" for a, (lr, _) in rates(runs).items()))
        return
    if "best" in flags:
        b = best_static(runs, flags["best"])
        if b is None:
            raise SystemExit("no static run yet")
        print(f"{b[0]}:{b[1]:g}")
        return
    if not runs:
        raise SystemExit(f"no production dumps in {folder}")
    name, why = verdict(runs)
    if "scout" in flags:
        print(f"scout: {name if name in ('R-EFF', 'R-0') else 'go on'}", *why, sep="\n  ")
        raise SystemExit(1 if name in ("R-EFF", "R-0") else 0)

    if g:
        print("the crosstalk law (gate): group, pairs, key vectors, others in the ball, measured, law")
        for row in g["law"]:
            print("  {} {:2d} {} {:6.2f}  {:.3f}  {:.3f}".format(*row))
    print("\nrates tried (seed 0): validation R² at the trained distances, last-quarter gain, unseen")
    for r in sorted(pick(runs, seed=0), key=lambda r: (r["opt"]["arm"], r["opt"]["lr"])):
        h = r["history"]
        if h:
            gain = h[-1][2] - h[3 * len(h) // 4][2]
            print(f"  {r['opt']['arm']:8s} lr {r['opt']['lr']:.0e}  {val_seen(r):+.3f}  gain {gain:+.4f}  "
                  f"unseen {h[-1][3]:+.3f}  {'' if r['test'] else 'DIVERGED  '}skipped {r['skipped']}  {1e3 * r['sec_per_step']:.0f} ms/step")  # fmt: skip
    for group, pairs in (("SU2", 18), ("SU3", 18), ("SU2", 6), ("SU2", 36)):
        if pick(runs, group=group, pairs=pairs):
            table(runs, group, pairs)
    print("\nR² by distance to the partner (SU2, seed mean)")
    lr = rates(runs)
    for arm in SHOWN:
        rs = [r["test"][f"{k}_n{PAIRS}"]["by_distance"] for k in ("seen", "far") for r in pick(runs, arm=arm)
              if r["test"] and (arm in SHOWN[-2:] or r["opt"]["lr"] == lr[arm][0])]  # fmt: skip
        d = {k: mean(t[k] for t in rs if k in t) for k in sorted({k for t in rs for k in t})}
        if d:
            print(f"  {arm:8s} " + "  ".join(f"{k}: {v:+.3f}" for k, v in d.items()))
    print(f"\nREADING: {name}", *why, sep="\n  ")
    print("  The hand-written rule is the ceiling on this task: nothing here beats a classical method.")


if __name__ == "__main__":
    main()
