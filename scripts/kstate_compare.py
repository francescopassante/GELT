"""P14 stage 2 readout: K-state bases of different architectures, paired. Offline.

``notes/thesis_record.md`` §11 P14. Inputs are K-state dumps
(``train_glueball.py`` with ``GLUEBALL_N_STATES=K``) of one ensemble, any
architecture, trained runs and their untrained twins (``--random-init=1``,
``_rnd<seed>``), all on the same test configurations (checked). An *arm* is the
architecture plus its GELT-2 options (``gelt``, ``gelt_pn``, ``lcnn``,
``lcnn_ref``, …); a *run* is (arm, init seed).

Per run, on the test split, through ``spectrum_readout``'s estimators (the same
Blocks / Ritz / jackknife code, imported):
  ΣÊ(1)   Σ_{n<K} Ê_n(1), Ê_n(1) = −log λ_n(1), λ_n the Ritz values of the
          run's K-dimensional span. Ritz values are invariants of the span, so
          no rotation is fitted on the test data and ΣÊ(1) needs no
          cross-fitting: it is out of sample like the span itself. The
          objective the Ky Fan loss bounds; lower is better.
  Ê₀(1)   the ground-state member, its GEVP (0, 1) vector cross-fitted
          (even blocks → odd and back), as spectrum_readout's ":cf1".
Failures (fixed 2026-12-06 before any run; P14's "best validation loss within
5% of the twin's" is computed here on the test split, because an untrained
twin has no validation loss — the only change, made before any number):
  (a) any level holds more than SHARE (10%) of its C(0) on one configuration;
  (b) any output beyond ZCUT (10) robust σ on any (configuration, timeslice);
  (c) the run's Ky Fan trace, mean_Δ∈{1,2} Σ_n λ_n(Δ), is within 5% of its
      untrained twin's (n/a without a twin).
Readings (P14, as written there), GELT-2 = ``gelt_pn`` against each L-CNN arm,
paired by init seed on the same configurations — against our L-CNN on
``lcnn_cal`` (A1's settings + per-output C(0) calibration, declared before its
runs because A1's settings cannot start at seeds 1, 2), ``lcnn`` reported:
  R-G1  gelt_pn below the arm on ΣÊ(1) in every paired seed (and at least 3
        seeds), combined ≤ −3σ, and no more failures → "a clear advantage over
        that arm", quoted with the failure counts (one-sided Fisher).
  R-G0  |combined| < 2σ → a tie; the failure counts are the comparison.
  R-G−  the arm ahead at ≥ 3σ.
  Otherwise "between": reported, not read. ``gelt`` against ``gelt_pn`` is
  printed for attribution and read as nothing.

Usage:  python scripts/kstate_compare.py results/glueball/*_k8*_test_obars.pt
Flags:  --k=8 (only dumps with this K), --block=<n> (default: the dumps'),
        --zcut=10, --share=0.10, --out=<stem> (default results/glueball/kstate_compare)
"""

import math
import os
import sys

import torch

_KNOWN = ("--k=", "--block=", "--zcut=", "--share=", "--out=")
_bad = [a for a in sys.argv[1:] if a.startswith("--") and not a.startswith(_KNOWN)]
if _bad:
    raise SystemExit(f"unknown flag(s) {_bad}; known: {list(_KNOWN)}")


def _flag(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")),
                default)


K = int(_flag("k", "8"))
BLOCK = _flag("block", "")
ZCUT = float(_flag("zcut", "10"))
SHARE = float(_flag("share", "0.10"))
OUT = _flag("out", "results/glueball/kstate_compare")
PATHS = [a for a in sys.argv[1:] if not a.startswith("--")]
# `lcnn_cal` is our L-CNN at A1's settings plus the per-output C(0) calibration:
# at A1's settings alone it cannot start at init seeds 1 and 2 (record §11 P14,
# stage 2), so the reading against our L-CNN is made on it; `lcnn` (seed 0
# only) is reported beside it.
GELT2, COMPARATORS, ATTRIBUTION = "gelt_pn", ("lcnn_cal", "lcnn", "lcnn_ref"), "gelt"

# One source for the estimators: spectrum_readout (its argv check must not see ours).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import spectrum_readout as sr  # noqa: E402
from hs_tails_readout import fisher_one_sided, robust_z, top1_share  # noqa: E402
sys.argv = _argv
torch.set_default_dtype(torch.float64)


def arm_of(meta):
    """The arm a dump belongs to. Calibration is part of the authors' arm's
    standard settings, so it marks an arm (``_cal``) only for the others."""
    arch = meta.get("arch") or "gelt"
    return (arch + ("_pn" if meta.get("prenorm") else "") + ("_sk" if meta.get("static_kernel") else "")
            + ("" if meta.get("alpha_mode", "softmax") in ("softmax", None) else f"_{meta['alpha_mode']}")
            + ("_cal" if meta.get("calibrate_c0") and arch != "lcnn_ref" else ""))


def load_runs(paths):
    runs, ref = {}, None
    for p in paths:
        d = sr._load(p)
        m = d["meta"]
        if "gelt_obars" not in d or int(m.get("n_states") or 1) != K:
            continue
        if ref is None:
            ref = (d["Obar_basis"].double(), int(m.get("ensemble_seed") or 0), p)
        elif not sr._same_configs(ref[0], d["Obar_basis"].double()):
            raise SystemExit(f"{p} is not on {ref[2]}'s test configurations")
        # train_glueball stores the K series as (K, configurations, Nt), the
        # layout of Obar_basis (operators, configurations, Nt). Refuse anything
        # else rather than read it transposed.
        o, b = d["gelt_obars"], d["Obar_basis"]
        if o.dim() != 3 or o.shape[0] != K or tuple(o.shape[1:]) != tuple(b.shape[1:]):
            raise SystemExit(f"{p}: gelt_obars has shape {tuple(o.shape)}; expected "
                             f"(K = {K}, {b.shape[1]}, {b.shape[2]}) like its Obar_basis")
        key = ("twin" if m.get("random_init") else "run", arm_of(m), int(m.get("init_seed") or 0))
        if key in runs:
            raise SystemExit(f"two dumps for {key}: {runs[key]['path']} and {p}")
        runs[key] = {"path": p, "obars": d["gelt_obars"].double(), "meta": m}
    if ref is None:
        raise SystemExit(f"no K = {K} dumps among the inputs")
    return runs, ref


def failures(o, twin_trace, trace):
    """(a) top-1 share of any GEVP level, (b) robust z of any output, (c) twin.

    ``o`` is a dump's ``gelt_obars``, ``(K, configurations, Nt)``.
    """
    Ou = o / o.std(dim=(1, 2), keepdim=True)
    C = sr.Blocks(Ou, [0], Ou.shape[1], 1).corr(torch.ones(1, dtype=torch.bool))
    _, V = sr.gevp_vectors(C, t0=0, td=1, eps=1e-10, truncate=True)
    levels = torch.einsum("kn,kbt->nbt", V, Ou)
    share = max(top1_share(lv) for lv in levels)
    zmax = max(float(robust_z(o[k]).max()) for k in range(o.shape[0]))
    tw = (trace <= 1.05 * twin_trace) if twin_trace is not None else None
    return {"share": share, "zmax": zmax, "twin_flat": tw,
            "fail": share > SHARE or zmax > ZCUT or bool(tw)}


def main():
    runs, (basis, ens, _) = load_runs(PATHS or sr.glob.glob("results/glueball/*_k*_test_obars.pt"))
    first = next(iter(runs.values()))["meta"]
    block = int(BLOCK or first.get("jack_block", 10))
    B = basis.shape[1]
    starts = list(range(0, B - B % block, block))
    fams = {f"{kind}:{arm}_s{seed}": r["obars"] for (kind, arm, seed), r in runs.items()}
    unit = {n: O / O.std(dim=(1, 2), keepdim=True) for n, O in fams.items()}
    blocks = {n: sr.Blocks(O, starts, block, sr.DMAX) for n, O in unit.items()}

    def fn(keep, ha, hb):
        out = {}
        for n, bl in blocks.items():
            C = bl.corr(keep)
            lam = sr.ritz(C, torch.eye(C.shape[-1]))
            out.update(sr.observables(lam, K, n))
            out[f"{n}|sumE1"] = sum(out[f"{n}|E1[{i}]"] for i in range(K))
            out[f"{n}|trace"] = float(0.5 * (lam[1].sum() + lam[2].sum()))
            CA, CB = bl.corr(ha), bl.corr(hb)
            lam1 = 0.5 * (sr.ritz(CB, sr.top_subspace(CA, 1)) + sr.ritz(CA, sr.top_subspace(CB, 1)))
            out[f"{n}|E1cf1"] = -math.log(lam1[1, 0]) if lam1[1, 0] > 0 else float("nan")
        return out

    res = sr.Result(fn, len(starts))
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"P14 stage 2 — K = {K}, ensemble {ens}, {B} test configurations, block {block}, "
        f"{len(starts)} blocks")
    say(f"{'run':22s} {'ΣÊ(1)':>18s} {'Ê₀(1) cf':>18s} {'top-1':>7s} {'z_max':>8s} {'twin':>5s}  verdict")
    fail = {}
    for (kind, arm, seed), r in sorted(runs.items()):
        if kind != "run":
            continue
        n = f"run:{arm}_s{seed}"
        tw_key = ("twin", arm, seed)
        tw_trace = res.get(f"twin:{arm}_s{seed}|trace")[0] if tw_key in runs else None
        f = failures(r["obars"], tw_trace, res.get(f"{n}|trace")[0])
        fail[(arm, seed)] = f
        s, se = res.get(f"{n}|sumE1")
        e0, e0e = res.get(f"{n}|E1cf1")
        twin = "n/a" if f["twin_flat"] is None else ("flat" if f["twin_flat"] else "ok")
        say(f"{arm + '_s' + str(seed):22s} {s:9.4f} ± {se:.4f} {e0:9.4f} ± {e0e:.4f} "
            f"{f['share']:7.2%} {f['zmax']:8.3g} {twin:>5s}  {'FAIL' if f['fail'] else 'ok'}")

    def pair(a, b):
        seeds = sorted(s for (arm, s) in fail if arm == a and (b, s) in fail)
        rows = [(s, res.diff(f"run:{a}_s{s}|sumE1", f"run:{b}_s{s}|sumE1"),
                 res.diff(f"run:{a}_s{s}|E1cf1", f"run:{b}_s{s}|E1cf1")) for s in seeds]
        return seeds, rows

    def combine(vals):
        w = [1 / e ** 2 for _, e in vals if e > 0 and math.isfinite(e)]
        if not w:
            return float("nan"), float("nan")
        m = sum(v / e ** 2 for v, e in vals if e > 0 and math.isfinite(e)) / sum(w)
        return m, 1 / math.sqrt(sum(w))

    say("\npaired by init seed, Δ = GELT-2 − arm (negative: GELT-2 lower, better):")
    verdicts = {}
    for b in COMPARATORS + (ATTRIBUTION,):
        seeds, rows = pair(GELT2, b)
        if not seeds:
            say(f"   vs {b:9s}: no paired seeds")
            continue
        for s, (d, e), (d0, e0) in rows:
            say(f"   vs {b:9s} seed {s}: ΔΣÊ(1) {sr._fmt(d, e)}   ΔÊ₀(1) {sr._fmt(d0, e0)}")
        m, me = combine([r[1] for r in rows])
        m0, m0e = combine([r[2] for r in rows])
        below = sum(r[1][0] < 0 for r in rows)
        fa = sum(fail[(GELT2, s)]["fail"] for s in seeds)
        fb = sum(fail[(b, s)]["fail"] for s in seeds)
        say(f"   vs {b:9s} combined: ΔΣÊ(1) {sr._fmt(m, me)}, ΔÊ₀(1) {sr._fmt(m0, m0e)}, "
            f"GELT-2 below in {below} of {len(seeds)}; failures {fa} vs {fb}")
        if b == ATTRIBUTION:
            say("      (attribution: the pre-norm against plain GELT — read as nothing)")
            continue
        p = fisher_one_sided(fa, len(seeds) - fa, fb, len(seeds) - fb)
        if len(seeds) >= 3 and below == len(seeds) and m <= -3 * me and fa <= fb:
            v = "R-G1"
        elif abs(m) < 2 * me:
            v = "R-G0"
        elif m >= 3 * me:
            v = "R-G−"
        else:
            v = "between (reported, not read)"
        verdicts[b] = v
        say(f"      READING vs {b}: {v}   (one-sided Fisher on failures p = {p:.3f})")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    torch.save({"keys": res.keys, "central": res.c, "samples": res.v, "failures": fail,
                "verdicts": verdicts, "runs": {str(k): r["path"] for k, r in runs.items()}},
               OUT + ".pt")
    with open(OUT + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {OUT}.pt, {OUT}.txt")


if __name__ == "__main__":
    main()
