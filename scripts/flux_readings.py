"""Readings F0–F4 of the flux-decoding study, offline from ``results/flux/*.pt``.

The criteria are the ones written in ``notes/flux_decoding.md`` §4 before any
production run; this script only applies them. ``--dir=`` reads another folder.
"""

import glob
import os
import sys
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

import torch

ATTN = ("attn", "attn_avg", "attn_dot")
FREE = ("blind", "rule")


def load(folder):
    runs = []
    for f in sorted(glob.glob(os.path.join(folder, "flux_*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        o = d["opt"]
        if o["smoke"]:
            continue
        runs.append(
            dict(
                group=o["group"], arm=o["arm"], seed=o["seed"], lr=o["lr"], tag=o["tag"],
                n=o["pairs"], par=d["n_par"], test=d["test"], hist=d["history"],
            )
        )  # fmt: skip
    return runs


def spread(x):
    return stdev(x) if len(x) > 1 else float("nan")


def main():
    folder = "results/flux"
    for a in sys.argv[1:]:
        if not a.startswith("--dir="):
            raise SystemExit(f"unknown option {a!r}")
        folder = a[6:]
    runs = load(folder)
    if not runs:
        raise SystemExit(f"no production dumps in {folder}")

    sweep = [r for r in runs if "_sweep" in r["tag"]]
    if sweep:
        print("sweep (SU2, one seed): best validation CE, last-quarter drop, test")
        for r in sorted(sweep, key=lambda r: min(h[2] for h in r["hist"])):
            ce = [h[2] for h in r["hist"]]
            drop = ce[3 * len(ce) // 4] - ce[-1]
            t = r["test"][r["n"]]
            print(
                f"  {r['arm']:11s} lr {r['lr']:.0e} par {r['par']:8d}  CE {min(ce):.3f}  "
                f"drop {drop:+.3f}  top1 {t['top1']:.3f}  decoded {t['decoded']:.3f}"
            )

    cell = defaultdict(list)
    for r in runs:
        if not r["tag"]:
            cell[r["group"], r["arm"]].append(r)
    groups = [g for g in ("Z2", "Q8", "2T", "2I", "SU2") if any(k[0] == g for k in cell)]

    def stat(g, a, key):
        return [r["test"][r["n"]][key] for r in cell.get((g, a), [])]

    print("\nmain: mean ± seed sd at the training density")
    for g in groups:
        for (gg, a), rs in cell.items():
            if gg != g:
                continue
            row = "  ".join(
                f"{k} {mean(stat(g, a, k)):.3f}±{spread(stat(g, a, k)):.3f}"
                for k in ("ce", "top1", "decoded")
            )
            print(f"  {g:4s} {a:11s} par {rs[0]['par']:8d} seeds {len(rs)}  {row}")

    print("\nreadings")
    if ("Z2", "attn") in cell and ("Z2", "blind") in cell:
        gap = max(stat("Z2", "attn", "top1")) - stat("Z2", "blind", "top1")[0]
        print(f"  F0 null: Z2 attention − label-blind top-1 = {gap:+.3f} "
              f"→ {'PASS' if abs(gap) < 0.02 else 'FAIL: read nothing below'}")  # fmt: skip
    for g in ("SU2", "2I", "Q8", "Z2"):
        at = stat(g, "attn", "decoded")
        adv = {a for (gg, a) in cell if gg == g and a not in ATTN + FREE}
        if len(at) < 3 or not adv or any(len(cell[g, a]) < 3 for a in adv):
            print(f"  F1 {g}: not read (needs three seeds of attn and of each adversary)")
            continue
        best = max(adv, key=lambda a: mean(stat(g, a, "decoded")))
        st = stat(g, best, "decoded")
        ratio = cell[g, best][0]["par"] / cell[g, "attn"][0]["par"]
        if min(at) >= 0.7 and max(st) <= 0.5 * min(at):
            v = "R-F1: attention wins clearly"
        elif mean(st) >= 0.9 * mean(at):
            v = f"R-F−: the static net gets there with {ratio:.0f}× the parameters"
        else:
            v = "R-F0: attention ahead, short of the criterion"
        print(f"  F1 {g}: attn {min(at):.3f}…{max(at):.3f}, {best} {min(st):.3f}…{max(st):.3f} → {v}")
    for g in ("SU2", "2I"):
        for other, what in (("attn_avg", "path-averaged transport"), ("attn_dot", "dot-product score")):
            x, y = stat(g, "attn", "top1"), stat(g, other, "top1")
            if len(x) > 1 and len(y) > 1:
                err = sqrt(spread(x) ** 2 / len(x) + spread(y) ** 2 / len(y))
                print(f"  F2 {g}: attn − {what}: top-1 {mean(x) - mean(y):+.3f} ± {err:.3f}")
    ladder = [(g, mean(stat(g, "attn", "top1")) - stat(g, "blind", "top1")[0])
              for g in groups if (g, "attn") in cell and (g, "blind") in cell]  # fmt: skip
    print("  F3 gain over the label-blind decoder: " + ", ".join(f"{g} {x:+.3f}" for g, x in ladder))
    for g in ("SU2", "2I"):
        if (g, "rule") in cell and (g, "attn") in cell:
            r, a = stat(g, "rule", "decoded")[0], stat(g, "attn", "decoded")
            print(f"  F4 {g}: attention {mean(a):.3f} against the hand-written rule {r:.3f} (decoded)")


if __name__ == "__main__":
    main()
