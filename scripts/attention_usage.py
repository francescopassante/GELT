"""How the trained 0⁺⁺ nets use their attention. Offline, seconds.

``notes/thesis_record.md`` §5.7. Reads ``dumps/su2_attention_series.pt``
(``su2_attention_dump.py``: per layer and head, the per-site self weight α₀,
range ℓ = Σ_n α_n |Δx_n|₁ and entropy of α, as zero-momentum slice sums and as
site moments Σf, Σf² normalised to per-site means; plus the classical Ō at APE
0, 2, 4, 6 on the same 1600 configurations × 24 timeslices). Per head it prints

  mean and site sd of α₀, ℓ, entropy   sd = √(E f² − (E f)²) over every site:
                                       zero means the head does the same thing
                                       everywhere — a static kernel
  corr(slice α₀, Ō_APE0 / Ō_APE6)      over (configuration, timeslice): what the
                                       head's gating follows

and flags a head *static* when the site sd of its range is below 0.05 (one-hot
on a fixed offset, or uniform). Uniform over the radius-2 ball (25 offsets with
the self slot): α₀ = 0.04, ℓ = 1.68, entropy = ln 25 = 3.22.

Usage: python scripts/attention_usage.py [--in=dumps/su2_attention_series.pt]
"""

import math
import sys

import torch

_bad = [a for a in sys.argv[1:] if not a.startswith("--in=")]
if _bad:
    raise SystemExit(f"unknown argument(s) {_bad}; known: ['--in=']")
IN = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--in=")),
          "dumps/su2_attention_series.pt")
STATIC_SD = 0.05


def main():
    d = torch.load(IN, weights_only=False)
    lab = d["meta"]["attn_labels"]
    C = d["classical"].double()
    z = [(C[i].flatten() - C[i].mean()) / C[i].std() for i in (0, 3)]
    heads = sorted({lb.split(":")[0] for lb in lab}, key=lambda h: (int(h[1]), int(h[3])))
    print(f"{IN}: uniform α₀ 0.040, ℓ 1.680, entropy {math.log(25):.3f}")
    for net, blob in d["nets"].items():
        A, M = blob["attn"].double(), blob["attn_mom"].double()
        print(f"\n{net}")
        print(f"   {'head':6s} {'α₀ mean':>8s} {'sd':>6s} {'ℓ mean':>7s} {'sd':>6s} "
              f"{'H mean':>7s} {'sd':>6s} {'corr APE0':>10s} {'corr APE6':>10s}  kind")
        n_static = 0
        for h in heads:
            row = {}
            for q in ("self", "ell", "ent"):
                i = lab.index(f"{h}:{q}")
                row[q] = (M[i, 0].item(), (M[i, 1] - M[i, 0] ** 2).clamp_min(0).sqrt().item())
            a = A[lab.index(f"{h}:self")].flatten()
            za = (a - a.mean()) / a.std() if a.std() > 1e-12 else None
            corr = [float((za * zc).mean()) if za is not None else float("nan") for zc in z]
            static = row["ell"][1] < STATIC_SD
            n_static += static
            print(f"   {h:6s} {row['self'][0]:8.3f} {row['self'][1]:6.3f} {row['ell'][0]:7.3f} "
                  f"{row['ell'][1]:6.3f} {row['ent'][0]:7.3f} {row['ent'][1]:6.3f} "
                  f"{corr[0]:+10.3f} {corr[1]:+10.3f}  {'static' if static else 'adaptive'}")
        print(f"   static heads: {n_static} of {len(heads)}")


if __name__ == "__main__":
    main()
