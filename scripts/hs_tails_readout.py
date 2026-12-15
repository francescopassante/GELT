"""P14 route A readout: the tails of every trained operator on one fresh chain. Offline.

Reads ``scripts/hs_tails.py``'s output. Per net (per output, for a K-state net):

  outliers     configurations whose largest robust z over timeslices exceeds
               ZCUT (default 10): z = |Ō − median| / (1.4826·MAD), median and
               MAD over every (configuration, timeslice) of that net — a scale
               the outliers themselves cannot inflate. Count and rate per
               configuration.
  top-1 share  the largest single configuration's share of the connected C(0),
               Σ_t (Ō − ⟨Ō⟩)² — the record's failure criterion (> 10%, §5.2).
  Ê(1)         −log C(1)/C(0), fit-free and unsaturated (§3.8), on every
               configuration and with the outliers removed, delete-block
               jackknife (200 blocks); beside it the classical 4-level basis
               projected at (t0, td) = (0, 1) and cross-fitted
               (variational_headroom.crossfit), paired configuration by
               configuration.
  η(2)         C(2)²/(C(0)C(4)), the fit-free purity (§3.8 (1)), uncut and cut.

Readings, fixed 2026-12-06 before the chain exists (record §11 P14, route A):
  A net FAILS AT PRODUCTION STATISTICS if its top-1 share exceeds 10%, or if
  removing its outliers moves Ê(1) by more than 3σ. A K-state net fails if any
  of its outputs does.
  R-H1  every K = 1 GELT net passes and at least two L-CNN nets (ours and the
        authors' pooled) fail → "GELT's operators are usable at production
        statistics and the L-CNNs' are not without cuts", quoted with the
        counts and the one-sided Fisher p (which at 5 vs 7 nets cannot be small:
        the counts and the size of the failures carry the statement).
  R-H0  otherwise → no tail asymmetry at production statistics; L19′ stands
        unqualified.
  The K = 4 GELT net is reported apart: it is expected to fail (P13), and it is
  why GELT-2 has a pre-norm.

Two further tables, added 2026-12-15 AFTER the first readout had been seen —
reported, not read (record §11 P14, route A result):
  pairs   per ensemble, every K = 1 GELT net against every L-CNN net (ours and
          the authors'): ΔÊ(1) = GELT − L-CNN on the configurations neither
          net flags as an outlier, paired inside every jackknife sample — the
          production-statistics version of L19′'s "same operator" (400
          configurations). The sentence it would support, stated after the
          unpaired central values were seen: GELT ≤ −3σ against our L-CNN in
          every pair on both ensembles → "at production statistics GELT's
          operator is purer than our L-CNN's".
  P7      §11 P7's pre-registered failure criterion (written for the 400-
          configuration test split, with A₀) applied to this chain with Ê(1)
          in its place: a K = 1 net fails if it fails here, or if its cut Ê(1)
          is not below the cross-fitted classical 4-level GEVP's. Counts and
          the one-sided Fisher p, GELT against the L-CNNs pooled.

Flags: --in=<blob> (default results/glueball/hs_tails.pt), --zcut=10,
--share=0.10, --blocks=200, --out=<stem> (default results/glueball/hs_tails_readout).
"""

import math
import os
import sys

import torch

_KNOWN = ("--in=", "--zcut=", "--share=", "--blocks=", "--out=")
_bad = [a for a in sys.argv[1:] if not a.startswith(_KNOWN)]
if _bad:
    raise SystemExit(f"unknown argument(s) {_bad}; known: {list(_KNOWN)}")


def _flag(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")),
                default)


IN = _flag("in", "results/glueball/hs_tails.pt")
ZCUT = float(_flag("zcut", "10"))
SHARE = float(_flag("share", "0.10"))
NBLOCKS = int(_flag("blocks", "200"))
OUT = _flag("out", "results/glueball/hs_tails_readout")

# variational_headroom's estimators, one source; its argv check must not see ours.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import variational_headroom as vh  # noqa: E402
sys.argv = _argv


def robust_z(x):
    """``(n, Nt)`` → per-configuration max over t of |x − median|/(1.4826·MAD)."""
    med = x.median()
    mad = (x - med).abs().median()
    scale = 1.4826 * mad if mad > 0 else x.std()
    return ((x - med).abs() / scale).amax(dim=1)


def top1_share(x):
    d = x - x.mean()
    s = (d * d).sum(dim=1)
    return float(s.max() / s.sum())


def fisher_one_sided(a, b, c, d):
    """P(X ≤ a) for the 2×2 table [[a, b], [c, d]] with fixed margins (row 1 = the
    arm expected to fail less): the one-sided Fisher exact test."""
    r1, c1, n = a + b, a + c, a + b + c + d
    return sum(math.comb(c1, k) * math.comb(n - c1, r1 - k)
               for k in range(0, a + 1)) / math.comb(n, r1)


def poisson_upper95(k):
    """Exact one-sided 95% upper limit on a Poisson mean given k events."""
    lo, hi = float(k), float(k) + 10 + 10 * math.sqrt(k + 1)
    cdf = lambda mu: sum(math.exp(-mu) * mu ** j / math.factorial(j) for j in range(k + 1))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cdf(mid) > 0.05 else (lo, mid)
    return 0.5 * (lo + hi)


def analyse(x, basis, block):
    """One operator series ``(n, Nt)`` against the classical basis on the same chain."""
    n = x.shape[0]
    zc = robust_z(x)
    out_mask = zc > ZCUT
    B = vh.unit(basis)

    def fn(keep):
        cut = keep & ~out_mask
        Cu, Cc = vh.corr1(x[keep], 4), vh.corr1(x[cut], 4)
        Ccl = vh.crossfit(B[:, keep], vh.EPS, kmax=4)
        e = lambda C: -torch.log(C[1] / C[0])
        eta = lambda C: C[2] ** 2 / (C[0] * C[4])
        return torch.stack([e(Cu), e(Cc), e(Cu) - e(Cc), e(Ccl), e(Cu) - e(Ccl),
                            e(Cc) - e(Ccl), eta(Cu), eta(Cc)])

    v, err = vh.jackknife(fn, n, block)
    return {"n": n, "n_out": int(out_mask.sum()), "zmax": float(zc.max()),
            "share": top1_share(x), "v": v, "e": err, "mask": out_mask,
            "worst": [int(i) for i in torch.argsort(zc, descending=True)[:5]]}


def paired(xg, mg, xl, ml, block):
    """ΔÊ(1), Δη(2) = first − second on the configurations neither flags."""
    clean = ~(mg | ml)

    def fn(keep):
        k = keep & clean
        Cg, Cl = vh.corr1(xg[k], 4), vh.corr1(xl[k], 4)
        e = lambda C: -torch.log(C[1] / C[0])
        eta = lambda C: C[2] ** 2 / (C[0] * C[4])
        return torch.stack([e(Cg) - e(Cl), eta(Cg) - eta(Cl)])

    return vh.jackknife(fn, xg.shape[0], block)


def fails(r):
    shift = abs(float(r["v"][2])) > 3 * float(r["e"][2]) if r["e"][2] > 0 else False
    return r["share"] > SHARE or shift


def main():
    blob = torch.load(IN, weights_only=False)
    meta, nets = blob["meta"], blob["nets"]
    basis = blob["Obar_basis"].double()
    N = basis.shape[1]
    block = max(1, N // NBLOCKS)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"P14 route A — {len(nets)} nets on one fresh chain: N = {N}, seed {meta['seed']}, "
        f"n_skip {meta['n_skip']}, block {block}" + ("   ** SMOKE — not a result" if meta.get("smoke") else ""))
    say(f"outlier: max_t robust z > {ZCUT:g};  fail: top-1 share > {SHARE:.0%} or "
        f"|Ê(1) uncut − cut| > 3σ")
    say(f"{'net':24s} {'out':>4s} {'rate':>10s} {'z_max':>9s} {'top-1':>7s}  "
        f"{'Ê(1) uncut':>17s} {'Ê(1) cut':>17s} {'Δ vs classical':>17s} {'η(2) uncut/cut':>15s}  verdict")
    res = {}
    for label, info in nets.items():
        x = blob["obars"][label].double()
        outs = [x] if x.dim() == 2 else [x[..., k] for k in range(x.shape[-1])]
        rs = [analyse(o, basis, block) for o in outs]
        res[label] = {"arch": info["arch"], "n_states": info["n_states"], "outputs": rs,
                      "fails": any(fails(r) for r in rs)}
        for k, r in enumerate(rs):
            v, e = r["v"], r["e"]
            rate = (f"{r['n_out'] / r['n']:.1e}" if r["n_out"]
                    else f"<{poisson_upper95(0) / r['n']:.0e}")
            name = label if len(rs) == 1 else f"{label}[{k}]"
            say(f"{name:24s} {r['n_out']:4d} {rate:>10s} {r['zmax']:9.3g} {r['share']:7.2%}  "
                f"{v[0]:.4f} ± {e[0]:.4f}  {v[1]:.4f} ± {e[1]:.4f}  {v[4]:+.4f} ± {e[4]:.4f}  "
                f"{v[6]:.3f}/{v[7]:.3f}  {'FAIL' if fails(r) else 'ok'}")
            if r["n_out"]:
                say(f"{'':24s} worst configurations (chain index): {r['worst'][:r['n_out']][:5]}")

    groups = {"GELT K=1": [lb for lb, r in res.items() if r["arch"] == "gelt" and r["n_states"] == 1],
              "L-CNN (ours)": [lb for lb, r in res.items() if r["arch"] == "lcnn"],
              "L-CNN (authors')": [lb for lb, r in res.items() if r["arch"] == "lcnn_ref"],
              "GELT K>1": [lb for lb, r in res.items() if r["arch"] == "gelt" and r["n_states"] > 1]}
    say("\nfailures by architecture:")
    for g, lbs in groups.items():
        if lbs:
            say(f"   {g:18s} {sum(res[lb]['fails'] for lb in lbs)} of {len(lbs)}"
                f"   [{', '.join(lb for lb in lbs if res[lb]['fails'])}]")
    g_f = sum(res[lb]["fails"] for lb in groups["GELT K=1"])
    l_lbs = groups["L-CNN (ours)"] + groups["L-CNN (authors')"]
    l_f = sum(res[lb]["fails"] for lb in l_lbs)
    if groups["GELT K=1"] and l_lbs:
        p = fisher_one_sided(g_f, len(groups["GELT K=1"]) - g_f, l_f, len(l_lbs) - l_f)
        say(f"   one-sided Fisher (GELT K=1 fails less than the L-CNNs pooled): p = {p:.3f}")
        verdict = "R-H1" if g_f == 0 and l_f >= 2 else "R-H0"
        say(f"\nREADING: {verdict} — " + (
            "GELT's operators are usable at production statistics and the L-CNNs' are not "
            "without cuts (quote the counts and the failures' size)" if verdict == "R-H1"
            else "no tail asymmetry at production statistics; L19′ stands unqualified"))
    if groups["GELT K>1"]:
        say("   GELT K>1 reported apart (expected to fail, P13): "
            + ", ".join(f"{lb} {'FAIL' if res[lb]['fails'] else 'ok'}" for lb in groups["GELT K>1"]))

    # ── reported, not read (added after the first readout; see the docstring) ──
    ens = {lb: int(nets[lb].get("ensemble_seed") or 0) for lb in res}
    say("\npairs (reported, not read): ΔÊ(1) = GELT − L-CNN on the configurations "
        "neither flags, same chain, paired")
    pair_rows = []
    for g in groups["GELT K=1"]:
        for lb in l_lbs:
            if ens[lb] != ens[g]:
                continue
            xg, xl = blob["obars"][g].double(), blob["obars"][lb].double()
            v, e = paired(xg, res[g]["outputs"][0]["mask"], xl, res[lb]["outputs"][0]["mask"], block)
            pair_rows.append((g, lb, float(v[0]), float(e[0])))
            say(f"   ens{ens[g]}  {g:18s} − {lb:20s}  ΔÊ(1) {v[0]:+.4f} ± {e[0]:.4f} "
                f"({v[0] / e[0]:+.1f}σ)   Δη(2) {v[1]:+.4f} ± {e[1]:.4f}")
    ours = [r for r in pair_rows if res[r[1]]["arch"] == "lcnn"]
    if ours:
        hit = sum(err > 0 and d <= -3 * err for _, _, d, err in ours)
        ens_cov = sorted({ens[r[0]] for r in ours})
        say(f"   GELT ≤ −3σ against our L-CNN in {hit} of {len(ours)} pairs "
            f"(ensembles {ens_cov})")

    say("\nP7's criterion on this chain (reported, not read): fail = fails here, or cut Ê(1) "
        "not below the classical GEVP's")
    p7 = {}
    for lb, r in res.items():
        if r["n_states"] != 1:
            continue
        o = r["outputs"][0]
        behind = not (float(o["v"][5]) < 0)
        p7[lb] = r["fails"] or behind
        say(f"   {lb:22s} cut Ê(1) − classical {float(o['v'][5]):+.4f} ± {float(o['e'][5]):.4f}  "
            f"{'FAIL' if p7[lb] else 'ok'}" + ("  (tails)" if r["fails"] else ""))
    g7 = sum(p7[lb] for lb in groups["GELT K=1"])
    l7 = sum(p7[lb] for lb in l_lbs)
    if groups["GELT K=1"] and l_lbs:
        p = fisher_one_sided(g7, len(groups["GELT K=1"]) - g7, l7, len(l_lbs) - l7)
        ours7 = sum(p7[lb] for lb in groups["L-CNN (ours)"])
        auth = groups["L-CNN (authors')"]
        auth7 = sum(p7[lb] for lb in auth)
        say(f"   GELT K=1 {g7} of {len(groups['GELT K=1'])}, L-CNNs {l7} of {len(l_lbs)} "
            f"(ours {ours7} of {len(groups['L-CNN (ours)'])}, authors' {auth7} of {len(auth)});"
            f"  one-sided Fisher p = {p:.4f}")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    for r in res.values():
        for o in r["outputs"]:
            o.pop("mask", None)
    torch.save({"results": res, "meta": meta, "zcut": ZCUT, "share": SHARE,
                "pairs": pair_rows, "p7": p7}, OUT + ".pt")
    with open(OUT + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {OUT}.pt, {OUT}.txt")


if __name__ == "__main__":
    main()
