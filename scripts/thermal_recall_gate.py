"""Phase B's gate, no networks: does colour survive where, and only where, the phase says?

3D gauge theory with group 2I. Singlet pairs are created τ slices in the past and
read on one slice (``gelt/thermal_recall.py``). Two untrained readers are fitted
with the partner at distance 1…3 and read at 4…6, as the networks will be:

  attention  Σ softmax(slope · c) s, two fitted numbers: what GELT can learn
  linear     Σ s c, one fitted number: one static sum with equal weights, the only
             static family that transfers (phase A). The trained ``uniform`` net
             was 0.09 above it, which is charged to it below wherever it hurts.

``gap`` = R²(attention) − R²(linear) at the unseen distances, τ = 2. The gate, as
fixed in ``notes/colour_recall.md`` §5.3 before any V100 run:

  E  at β = 9 and β = 12 the cold and the hot start agree on the flux density
     (3σ or 0.01): the anchors are equilibrium states
  T  the mixed starts place the transition: from ≤ 10% to ≥ 90% of the chains
     frozen within Δβ ≤ 0.4
  S  gap ≤ 0.15 at β = 9 (both starts), gap − 0.09 ≥ 0.40 at β = 12 (both)
  J  at least half of the change from β = 9 to 12 happens across that interval:
     otherwise it is a smooth loss of noise and not a signal of the phase

GO only if all four hold; anything else stops phase B with nothing trained.

    python scripts/thermal_recall_gate.py                 # V100; resumes
    python scripts/thermal_recall_gate.py --mode=read     # the verdict, offline
    python scripts/thermal_recall_gate.py --smoke=1       # CPU, seconds
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gelt.thermal_recall import (  # noqa: E402
    THERMAL_GROUPS,
    ambiguity_ceiling,
    candidates,
    colour_orbit,
    finite_group,
    heatbath_sweep,
    plaquettes,
    read_linear,
    read_softmax,
    start,
    thermal_pairs,
)

LOW, HIGH, TAU, UNIFORM_EXTRA = 9.0, 12.0, 2, 0.09
SLOPES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
OPTIONS = dict(
    mode="run", group="2I", ends="8,9,10.5,12", mixed="9.3,9.4,9.5,9.6,9.7,9.8,9.9,10.0,10.1",
    L=16, Lt=16, R=6, near=3, pairs=18, chains=32, sweeps=3000, meas=20, gap=50, slices=4,
    taus="0,2,4", seed=0, smoke=0, out="results/recall/thermal",
)  # fmt: skip
SMOKE = dict(
    ends="9,12", mixed="9.6,9.8", L=8, Lt=8, R=3, near=1, pairs=4, chains=4, sweeps=10,
    meas=1, gap=2, slices=2, out="results/recall_smoke/thermal",
)  # fmt: skip


def parse(argv):
    opt = dict(OPTIONS)
    env = {k[8:].lower(): v for k, v in os.environ.items() if k.startswith("THERMAL_")}
    if any(a.lstrip("-") == "smoke=1" for a in argv) or env.get("smoke") == "1":
        opt.update(SMOKE)  # defaults only: an option given explicitly still wins
    given = [(f"THERMAL_{k.upper()}", k, v) for k, v in env.items()]
    for a in argv:
        name, _, v = a.lstrip("-").partition("=")
        given.append((a, name.replace("-", "_").lower(), v))
    for shown, name, v in given:
        key = next((o for o in opt if o.lower() == name), None)
        if key is None or not v:
            raise SystemExit(f"unknown or valueless option {shown!r}; known: {sorted(opt)}")
        opt[key] = type(OPTIONS[key])(v)
    if opt["group"] not in THERMAL_GROUPS or opt["mode"] not in ("run", "read"):
        raise SystemExit(f"group in {THERMAL_GROUPS}, mode run|read")
    if TAU not in map(int, opt["taus"].split(",")):
        raise SystemExit(f"the readings are at tau = {TAU}: keep it in --taus")
    return opt


def plan(opt):
    """(β, start), the two anchors first: they alone can already stop the study."""
    ends = [float(b) for b in opt["ends"].split(",")]
    ends.sort(key=lambda b: (b not in (LOW, HIGH), b))
    return [(b, k) for b in ends for k in ("cold", "hot")] + [
        (float(b), "mixed") for b in opt["mixed"].split(",")
    ]


def path(opt, beta, kind):
    return os.path.join(opt["out"], f"{opt['group']}_b{beta:g}_{kind}_s{opt['seed']}.pt")


# ── measurement ───────────────────────────────────────────────────────────────


def reduce(q):
    """What the fits need of one batch of charges, a dozen numbers per charge."""
    preds = torch.stack([read_softmax(q, k) for k in SLOPES] + [read_linear(q)], 1)
    return dict(p=preds, y=q["y"], c0=q["c0"], dist=q["dist"], chain=q["chain"],
                others=q["occ"].sum(1) - 1)  # fmt: skip


def simulate(beta, kind, opt, dev):
    gen = torch.Generator(device=dev).manual_seed(
        1_000_003 * opt["seed"] + 100 * round(100 * beta) + ("cold", "hot", "mixed").index(kind)
    )
    G, orbit = finite_group(opt["group"], dev), colour_orbit(opt["group"], dev)
    U = start(kind, opt["chains"], (opt["Lt"], opt["L"], opt["L"]), G, gen)
    history, t0 = [], time.time()

    def flux():
        return (plaquettes(U) < 1 - 1e-3).float().mean((1, 2, 3, 4)).cpu()

    for k in range(1, opt["sweeps"] + 1):
        heatbath_sweep(U, G, beta, gen)
        if k % max(opt["sweeps"] // 20, 1) == 0:
            history.append(flux())
    data, density, plaq = {}, [], []
    for _ in range(opt["meas"]):
        for _ in range(opt["gap"]):
            heatbath_sweep(U, G, beta, gen)
        density.append(flux())
        plaq.append(plaquettes(U).mean((1, 2, 3, 4)).cpu())
        for t in range(0, opt["Lt"], max(opt["Lt"] // opt["slices"], 1)):
            for tau in map(int, opt["taus"].split(",")):
                for split, lo, hi in (("near", 1, opt["near"]), ("far", opt["near"] + 1, opt["R"])):
                    f = thermal_pairs(U, t, tau, opt["pairs"], lo, hi, orbit, gen)
                    data.setdefault((tau, split), []).append(reduce(candidates(f, opt["R"])))
    data = {k: {n: torch.cat([q[n] for q in v]).cpu() for n in v[0]} for k, v in data.items()}
    return dict(
        beta=beta, kind=kind, opt=opt, history=torch.stack(history), seconds=time.time() - t0,
        flux=torch.stack(density).mean(0), plaq=torch.stack(plaq).mean(0),
        read={tau: readers(data[tau, "near"], data[tau, "far"], opt["chains"])
              for tau in map(int, opt["taus"].split(","))},
    )  # fmt: skip


def readers(near, far, chains):
    """Fit at the trained distances, read at both; errors by jackknife over chains."""

    def fit(p, y):
        g = (p @ y) / (p @ p).clamp_min(1e-12)
        return g, ((g * p - y) ** 2).mean()

    fits = [fit(near["p"][:, k], near["y"]) for k in range(near["p"].shape[1])]
    best = min(range(len(SLOPES)), key=lambda k: fits[k][1])

    def per_chain(d, x):
        z = torch.zeros(chains, dtype=torch.float64)
        return z.index_add_(0, d["chain"], x.double())

    def jack(sums, n):
        """1 − Σ sums/Σ n and its error, leaving out one chain at a time."""
        one = 1 - (sums.sum() - sums) / (n.sum() - n)
        err = ((chains - 1) / chains * ((one - one.mean()) ** 2).sum()).sqrt()
        return (1 - sums.sum() / n.sum()).item(), err.item()

    out = dict(slope=SLOPES[best], gain=fits[best][0].item())
    for split, d in (("near", near), ("far", far)):
        n = per_chain(d, torch.ones_like(d["y"]))
        sse = {
            name: per_chain(d, (fits[k][0] * d["p"][:, k] - d["y"]) ** 2)
            for name, k in (("attention", best), ("linear", len(SLOPES)))
        }
        out[split] = {name: jack(s, n) for name, s in sse.items()}
        out[split]["gap"] = jack(sse["attention"] - sse["linear"] + n, n)  # 1 − (Δ + n)/n = −Δ/n
        out[split]["overlap"] = jack(per_chain(d, 1 - d["c0"]), n)
        out[split]["others"] = d["others"].mean().item()
        out[split]["by_distance"] = {
            int(r): d["c0"][d["dist"] == r].mean().item() for r in d["dist"].unique()
        }
    return out


# ── the reading ───────────────────────────────────────────────────────────────


def verdict(rows):
    """("GO" | "STOP" | "NOT READ", lines). ``rows`` are the dicts of ``simulate``."""
    at = {(r["beta"], r["kind"]): r for r in rows}
    need = [(b, k) for b in (LOW, HIGH) for k in ("cold", "hot")]
    if any(n not in at for n in need):
        return "NOT READ", [f"missing: {[n for n in need if n not in at]}"]
    ok, why = {}, []

    def mean(r):
        x = r["flux"].double()
        return x.mean().item(), (x.std() / len(x) ** 0.5).item()

    gap = {n: at[n]["read"][TAU]["far"]["gap"][0] for n in need}
    ok["E"] = True
    for b in (LOW, HIGH):
        (a, ea), (c, ec) = mean(at[b, "cold"]), mean(at[b, "hot"])
        good = abs(a - c) <= max(3 * (ea**2 + ec**2) ** 0.5, 0.01)
        ok["E"] &= good
        why.append(f"E  β = {b:g}: flux density cold {a:.4f}, hot {c:.4f} {'ok' if good else 'NOT EQUILIBRATED'}")
    low, high = max(gap[LOW, k] for k in ("cold", "hot")), min(gap[HIGH, k] for k in ("cold", "hot"))
    ok["S"] = low <= 0.15 and high - UNIFORM_EXTRA >= 0.40
    why.append(f"S  gap at β = {LOW:g}: {low:+.3f} (needs ≤ 0.15); at β = {HIGH:g}, less {UNIFORM_EXTRA}: "
               f"{high - UNIFORM_EXTRA:+.3f} (needs ≥ 0.40)")  # fmt: skip

    middle = (mean(at[LOW, "cold"])[0] + mean(at[HIGH, "cold"])[0]) / 2
    mixed = sorted((r for r in rows if r["kind"] == "mixed"), key=lambda r: r["beta"])
    frozen = [(r["beta"], (r["flux"] < middle).float().mean().item()) for r in mixed]
    if not (ok["E"] and ok["S"]):  # nothing the mixed starts could say would change this
        return "STOP", why
    if len(mixed) < 2:
        return "NOT READ", [*why, "missing: the mixed starts"]
    below = [b for k, (b, _) in enumerate(frozen) if all(f <= 0.1 for _, f in frozen[: k + 1])]
    above = [b for k, (b, _) in enumerate(frozen) if all(f >= 0.9 for _, f in frozen[k:])]
    why.append("T  chains frozen: " + "  ".join(f"{b:g}: {f:.0%}" for b, f in frozen))
    ok["T"] = bool(below and above) and above[0] - below[-1] <= 0.4 + 1e-9
    if not ok["T"]:
        return "STOP", [*why, "   the transition is not placed within Δβ ≤ 0.4"]
    lo, hi = below[-1], above[0]
    jump = at[hi, "mixed"]["read"][TAU]["far"]["gap"][0] - at[lo, "mixed"]["read"][TAU]["far"]["gap"][0]
    total = high - low
    ok["J"] = jump >= 0.5 * total
    why.append(f"J  the gap changes by {jump:+.3f} between β = {lo:g} and {hi:g}, of {total:+.3f} in all "
               f"({jump / total:.0%}, needs ≥ 50%)")  # fmt: skip
    if ok["J"]:
        why.append(f"   couplings for the networks: {LOW:g}, {lo:g}, {hi:g}, {HIGH:g}")
    return ("GO" if all(ok.values()) else "STOP"), why


def show(r):
    s = f"  {r['beta']:5.2f} {r['kind']:5s} {r['plaq'].mean():.4f} {r['flux'].mean():.4f}"
    for tau, d in r["read"].items():
        f = d["far"]
        s += (f" | τ={tau} {d['near']['overlap'][0]:.2f} {f['overlap'][0]:.2f}  "
              f"{f['attention'][0]:+.3f} {f['linear'][0]:+.3f} {f['gap'][0]:+.3f}±{f['gap'][1]:.3f}")  # fmt: skip
    return s


def main():
    opt = parse(sys.argv[1:])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if opt["mode"] == "run" and dev == "cpu" and not opt["smoke"]:
        raise SystemExit("production runs need CUDA; use --smoke=1 for the plumbing check")
    os.makedirs(opt["out"], exist_ok=True)
    print("     β  start  plaq   flux   | per τ: overlap near, far;  at the unseen distances: attention, linear, gap")
    rows, same = [], ("group", "L", "Lt", "R", "near", "pairs", "chains", "sweeps", "meas", "gap", "slices", "taus")
    for beta, kind in plan(opt):
        p = path(opt, beta, kind)
        if os.path.exists(p) and not (opt["smoke"] and opt["mode"] == "run"):
            r = torch.load(p, weights_only=False)
            diff = [k for k in same if r["opt"][k] != opt[k]]
            if diff:
                raise SystemExit(f"{p} was made with other settings ({diff}): use another --out")
        elif opt["mode"] == "read":
            continue
        else:
            r = simulate(beta, kind, opt, dev)
            torch.save(r, p)
        rows.append(r)
        print(show(r) + f"  [{r['seconds']:.0f}s]", flush=True)
    if not rows:
        raise SystemExit(f"nothing to read in {opt['out']}")
    others = rows[0]["read"][TAU]["far"]["others"]
    print(f"  best possible R² with perfect transport ({others:.1f} other charges in the ball, "
          f"{len(colour_orbit(opt['group']))} colours): {ambiguity_ceiling(others, len(colour_orbit(opt['group']))):.3f}")  # fmt: skip
    print("overlap of the partner's colour with the original, by distance, τ = 2")
    for r in rows:
        d = r["read"][TAU]
        print(f"  {r['beta']:5.2f} {r['kind']:5s} " + "  ".join(
            f"{k}: {v:+.3f}" for s in ("near", "far") for k, v in d[s]["by_distance"].items()))
    name, why = verdict(rows)
    print(f"\nGATE B: {name}", *why, sep="\n  ")


if __name__ == "__main__":
    main()
