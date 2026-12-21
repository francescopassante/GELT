# Flux decoding — where attention should beat convolution, and the run that decides it

Written 2026-12-21. Pre-flight done on a laptop (CPU, runs of about a minute);
**no production run exists**. Code: `gelt/flux.py`, `tests/test_flux.py`,
`scripts/flux_decoding.py`, `scripts/flux_batch.sh`, `scripts/flux_readings.py`.
Numbers of the pre-flight, with the ones that went against the idea:
`notes/raw/flux_preflight_2026-12-21.txt`.

## 1. Why the previous attempts tied

A softmax over neighbours does one thing a static kernel cannot do cheaply: pick
a partner by its *content* among many candidates. Three conditions are needed at
once, and no task tried so far had all three:

1. many candidates in the ball (with two or three, a static net copes);
2. keys that identify the partner — a label with many values;
3. a transport that is still coherent at the partner's distance.

The 0⁺⁺ has a linear optimum (no selection). In Z₂ all vortices are the same
element (no key): this accounts for the tie of record §5.1 A4.

## 2. The task

In a lattice gauge theory with a non-abelian group — Kitaev's quantum double
D(G), the setting of topological quantum memories — magnetic excitations are
plaquettes with holonomy ≠ 1. They are created in pairs, they diffuse, and to
correct the memory one must say which flux annihilates with which. Two fluxes
fuse to the vacuum iff

    Re Tr[ W(x) · T(x,y) W(y) T(x,y)† ] / nc = 1 ,

i.e. **the fusion rule is GELT's attention score**. The label is a group element,
the transport is necessary, and the partner is one of the 2R(R+1) sites of the ball.

Configurations: 2D torus, L = 16, flat connection, 16 pairs (12% of plaquettes),
each pair separated by a 12-hop random walk, net displacement within |d|₁ ≤ 6,
then a Haar-random gauge transformation; ≈ 11 candidates per flux. The fluxes sit
at the ribbon ends and nowhere else (a test). Metrics: top-1 on the partner, and
**decoded** — the fraction of configurations whose 32 fluxes are all paired
correctly by maximum-weight matching on the network's probabilities. `decoded`
asks for the original pairing, which is sufficient for the correction and not
necessary, equally for every arm.

**Architecture change.** GELT averages the transport over shortest paths. Here a
flux enclosed between two paths changes the holonomy, and the average blurs the
one coincidence that matters. The path index goes inside the softmax
(*path-resolved attention*): weights over (offset, path), one score per path.

## 3. Pre-flight

| group | attention (≈ 200 par.) | static kernels | label-blind |
|---|---|---|---|
| Z₂ (null) | 1/60 decoded | 0/60 | 0/60 |
| Q₈ (8 elements) | 17/60 | 9/60 | 0/60 |
| 2I (120 elements) | 47/60 | 1/60 | 0/60 |
| SU(2) | 55/60 | 3/60 | 0/60 |

Static: 16 free kernels over the same ball, 134k parameters, one seed. Widening
it to 48 kernels (422k) with 2.25× the data moved SU(2) from 3/60 to 4/60. With
the production script: attention (233 par.) 59/60, `static_64` (749k) 8/60 after
450 steps. Three initialisations of the attention arm agree to 0.1% in top-1,
and keys taken from another configuration give 1% (chance).
At low density (4 candidates) the gap closes, 60/60 against 44/60, as condition 1
says it must.

**What the pre-flight does not show.** No static or deep arm was trained to
convergence; `static_64` was still creeping up. A six-layer convolution was only
run for 144 steps. There is no impossibility theorem: a static net can store the
candidates in enough channels, so the claim is about resources.

## 4. The deciding run, readings fixed now

    PARTS=gate  bash scripts/flux_batch.sh     # read F0, note ms/step
    PARTS=sweep bash scripts/flux_batch.sh     # 7 adversaries × 3 rates, SU(2)
    python scripts/flux_readings.py            # pick the best two (val CE)
    PARTS=main ADV="arm:rate arm:rate" bash scripts/flux_batch.sh
    python scripts/flux_readings.py

20 000 steps per run on endless fresh data, three seeds, 1000 test configurations.
Adversaries: `static_64|256`, `staticp_16`, `body_64`, `deep_32|96`, the repo's
`lcnn`. If a sweep winner is still descending in its last quarter (the reader
prints the drop), the horizon is doubled **for that arm** before `main`.

- **F0 (gate)** Z₂: |top-1(attention) − top-1(label-blind)| < 0.02, else nothing
  is read.
- **F1 (the claim)**, on SU(2) and on 2I separately. **R-F1**: attention decodes
  ≥ 0.70 in every seed and the best adversary's best seed is at most half of
  attention's worst → "attention wins clearly". **R-F−**: the best adversary's
  mean is ≥ 0.9 of attention's → the sentence becomes "same result with N×
  fewer parameters", with N quoted; if N < 10 the idea is dead. **R-F0**
  otherwise.
- **F2** path-resolved − path-averaged, and − plain dot-product score: what the
  two changes to GELT are worth.
- **F3** the gain over the label-blind decoder must grow Z₂ < Q₈ < 2I ≤ SU(2).
  If it does not, the mechanism is not the one of §1 whatever F1 says.
- **F4** attention against the hand-written label-aware rule. Reported: a better
  rule can be written, so exceeding it is not a claim.

## 5. Limits to state with any result

- The links are read in the group basis (a classical readout), with flux errors
  only: no charges, no measurement errors, no fusion during the diffusion.
- Q₈ is the smallest non-abelian case and its gap is modest. D₄, the order
  realised in hardware, is not a subgroup of SU(2) and is not implemented here.
- With independent link noise at low rate partners are adjacent and few: no
  advantage is expected there. The regime is thermal/diffusive.
- The task fits the attention primitive. What keeps it from being circular (the
  fate of target T1) is that the pairing is fixed by the fusion rule and the
  score is a decoding success, neither defined through a softmax.
- It is a new task for the thesis, not a rescue of the 0⁺⁺ comparison.

## 6. Tried and rejected on the same day: the Dirac operator

The first candidate was the Wilson–Dirac preconditioner: low modes depend on the
configuration, and attention with test vectors as keys is Lüscher deflation. The
published static-weight network does not remove critical slowing down
(arXiv:2602.23840). But a *stronger* static competitor closes the gap: in 2D
SU(2) a 16-layer static decoder needs 18 iterations against 49 at equal filter
depth, and in 4D SU(2) (8⁴, rank 640) static pooling on smeared links needs 22
against 28 at two of three couplings, 33 against 31 at the third. Not pursued.
