> Superseded by the docstring of scripts/global_attention_logdet.py: written before the Polyakov-loop fix
> (the "holonomies" below were transverse link sums), with 79 terms and R2 0.726 instead of 78 terms and 0.722.
> The readings themselves are unchanged, except "every seed" for three seeds instead of "both".

# Global attention on the whole lattice vs convolution vs formula — readings fixed before any training (2026-12-23)

Target: log|det D_W| of 2D U(1) Wilson fermions, L = 12, beta = 2.0, m0 = -0.15 (light), exact. Inputs: plaquette angles
(sin F, cos F per site) and the global invariants (holonomy cos/sin, |Q|, Q^2) for every arm.
Formula = ridge on 79 hand terms (local cosines, all static sin/cos pair terms, holonomies, Q): CV R2 0.726 on 12k configurations.

Arms, ~30-40k parameters, same stem (2 circular 3x3 convs), same head (extensive per-site sum + MLP on pooled features + globals):
  C    static conv: 6 dilated residual blocks (receptive field covers the torus)
  CL   C + attention pooling with unary scores ("select the important sites", scores read one site)
  GA   3 conv blocks + 3 GLOBAL self-attention layers over all 144 sites, content QK + learned relative-position bias
  GF   same as GA with the attention FROZEN: logits = relative-position bias only (static global kernel)
  SEL  3 conv blocks + learned score, top-16 sites as tokens, 3 attention layers among them (content QK + learned
       relative-position bias from the torus displacement)
Training: same data (36k train, 6k val, 6k test, independent seeds), AdamW, cosine schedule over a fixed wall-time budget
(60 s each, laptop CPU, 2 threads), checkpoint = best validation MSE. Two seeds per arm.

Metric: test MSE of standardised log|det|, paired over the same 6000 configurations (sigma from a configuration bootstrap).
Readings:
  R-YES  GA (or SEL) has lower MSE than every static arm (C, CL, GF) at >= 3 sigma in BOTH seeds,
         AND its R2 exceeds the formula's by >= 0.02 on the same test set  -> "an attention field over the whole lattice beats
         convolution and the formula" on this target.
  R-HALF ahead of the static arms but not of the formula, or vice versa: reported as such.
  R-NO   otherwise.
Also reported, not read: any net vs formula; GA - GF (content dependence alone); CL - C (unary selection alone).
Known limits, stated now: 60-second trainings (under-training is possible and favours the cheaper arms); one coupling, one size.
