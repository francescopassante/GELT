# Is there a task where attention beats both the L-CNN and the classical benchmark?

Written 2026-12-22, after flux decoding closed; second round the same day (§5–§7).

**CLOSED 2026-12-23: S0 failed (§8).** Longer training did not open the last door.
Why, and what is left to measure: `attention_edge_principles.md`.

**Result: none found.** The nearest thing is recovering the frames of an SU(2)
gauge field with corrupted links (§5): attention is far ahead of static weights
used alone, but level with or behind the hand-written robust solver once that one
gets the same starting guesses. Longer training is the only door left open there,
and §8 is the one-hour run that closes or opens it. The five equilibrium candidates
of the first round (§1) all failed.

*Corrected the same evening.* An earlier version said "one partial yes: attention
beats IRLS by 28% at 8–12σ". That IRLS had two starting guesses, the networks four.

Laptop probes of about a minute, mostly one seed: enough to drop an idea, not to
quote a number in the thesis. Scripts in `notes/raw/attention_edge_probes/`,
verbatim output in `notes/raw/attention_edge_search_2026-12-22.txt` (§1–§4) and
`…_part2_2026-12-22.txt` (§5–§8). The nets
and the smearing are gauge covariant to float32 (`check.py`).

## 1. What was tried

| candidate | why it could work | what happened |
|---|---|---|
| **A. Attention smearing** (HYP with content-weighted staples, same support) | HYP is the best *static* kernel on its support, so benchmark and convolution coincide | wins on HYP's own criterion, and nothing downstream follows |
| **B. Double-trace operators** for the 0⁺⁺ | the contaminant sits near 2m₀, a two-glueball state no local operator targets | adding Ō² changes the loss by −0.0002 ± 0.0001 (40k configurations), −0.0004 ± 0.0010 on top of `full` |
| **C. 7 levels + K-state training** | two gains never combined | the K = 4 span adds nothing to the 7-level net or to `full` (+0.0009 ± 0.0041) |
| **D. Vacuum of a discrete non-abelian theory** | crosses P12 (nets beat the classical ansatz) with labelled fluxes (attention beats convolution) | no labelled partner at a distance (§2) |
| **E. Light-quark determinant** (2D SU(2), Wilson, exact) | weak benchmark, long range, CASK reports attention ahead of a static covariant net | nets beat the loops; **attention is behind the static kernel** |

**A, in numbers.** Plaquettes below 0 per 8⁴ configuration, HYP / polynomial
gate / attention: 8.5 / 0.75 / 0.38 at β = 2.3; 2.5 / 1.1, 0.5 / 0.9, 0.0 at
β = 2.4 (two seeds); nothing left to gain at 2.5. But the lowest |λ| of H_W does
not follow (Δ log = +0.36 ± 0.37 and −0.58 ± 0.49), training on H_W directly
leaves attention level with the static kernel, and on the mean plaquette the
polynomial gate gets the same 2–3%.

**E, in numbers.** Residual sd of log det after calibration, each arm at its best
of the rates tried, 300 steps:

| | 20 loops | attention | hybrid | static |
|---|---|---|---|---|
| m₀ = −0.1 | 0.721 | 0.602 | 0.536 | 0.488 |
| m₀ = −0.2 (near critical) | 1.735 | 1.583, 1.574 | 1.464 | 1.372, 1.448 |

The arms share everything but the offset weights. Two cautions: at lr 5e-3 the gap
in site R² was 0.37 and at each arm's best rate it is 0.06, so an unswept rate
would have told a different story; and nothing here ran to convergence.

## 2. Why: partner information stops at one lattice spacing

Attention pays when a site must pick a partner, by content, among many. How often
does a flux find its inverse at distance r (parallel transport along a straight
line), against chance:

| | density | r = 1 | r = 2 | r ≥ 3 |
|---|---|---|---|---|
| Q₈, β = 1.85 | 0.028 | 0.69 vs 0.20 | 0.36 vs 0.18 (≈ 20 pairs) | chance, few pairs |
| 2T, β = 3.5 | 0.087 | 0.49 vs 0.14 | 0.14 vs 0.13 | chance |
| Q₈ 1.8, 2T 3.3–3.4, 2I 9 (dense) | 0.19–0.48 | 0.12–0.20 vs 0.07–0.18 | chance | chance |

In equilibrium a pair costs energy to separate, so partners are neighbours. With
a handful of candidates a static net with a low-order gate copes. The other
functionals of this theory are sums of loops with *constant* coefficients (the
hopping expansion log det(1 − κH) = −Σ κⁿ Tr Hⁿ/n is the clean case), which is
what an L-CNN is. This would account for the ties of the record's §5.1; it is an
argument supported by these probes, not a theorem.

Far labelled partners exist out of equilibrium, as in flux decoding, and there
the pairwise score can be written by hand: the rule is one attention head.

**Gate for any future candidate**, before training code: measure the partner
information against r. If it is at chance from r = 2, stop.

## 3. The one double edge left, and the run that decides it

Record L31: on a fresh 20k chain every K = 1 GELT operator was usable and purer
than the 4-level GEVP (0 of 5 fail); 5 of 7 L-CNN operators (ours and the authors') failed, p = 0.027.
It is post hoc, and `shapes_sm` / `full` are still ahead of the 4-level nets.

The question nobody has asked is whether it belongs to *attention*. The failure
is polynomial growth, and a covariant pre-norm on the L-CNN is a trivial fix. So
the control comes first, and no GELT training is needed for it:

- 8 L-CNN and 8 L-CNN + pre-norm trainings (new seeds, 4 levels, ens0, ≈ 32 h),
  then all 16 on one fresh 20k chain, P7's failure criterion.
- **R-N1** the plain arm fails ≥ 4 of 8 and the pre-norm arm ≤ 1 of 8 → the edge
  is the normalisation, not attention: the claim is dropped, P7 is not run.
- **R-N0** both arms fail alike (≥ 4 of 8 each) → normalisation is not the cause.
  P7 on fresh trainings is then worth its ≈ 40 h: 0 of 5 GELT against ≥ 5 of 8
  gives p ≤ 0.044.
- Plain L-CNN failing ≤ 2 of 8 → L31 does not replicate; closed.
- Anything else: reported, no reading.

Expectation: R-N1. The pre-norm option does not exist yet in `gelt/lcnn.py`.

## 4. What the thesis can say

Attention and convolution reach the same accuracy on equilibrium observables
because there is nothing to select; attention wins where partners are far and
labelled (0.09–0.32 more configurations decoded than an unconverged static net,
one seed), and there a hand-written rule does as well. That is a statement
about *when* the mechanism matters, and it is supported in both directions.

## 5. Second round: gauge fields with quenched disorder

What the first round left open: problems where the target is not a sum of loops
with constant coefficients and a site has many candidates. That is inference on a
gauge field with corrupted links, U_ij = Ω_i E_ij Ω_j†, a share p of the E_ij being
Haar random and the rest close to 1. On a graph it is known as group
synchronization or rotation averaging, and it has established classical solvers.
Learned and attention-based ones exist too (Thorpe et al. 2020, arXiv:2010.06773;
NeuRoRA, arXiv:1912.04485), so the idea is not new; on the public benchmark 1DSfM
one published table has IRLS *ahead* of a learned method.

**Set-up.** SU(2), 40 sites, 16 links per site, σ = 0.1. All nets are gauge
equivariant (`sync/check.py`), start from the same four classical guesses and have
the same depth and the same loop kernels; only what the weight may read changes.
Error = mean angle between recovered and true relative frames, in degrees.
Paired on 256 fresh graphs (`sync/paired.py`):

| p | static | gates on loops | IRLS, 2 guesses | 12 starts, 2 guesses | attention (2 trainings) |
|---|---|---|---|---|---|
| 0.60 | ≈ 60 (another test set) | 25.9 | 20.4 | 15.0 | 14.6, 14.4 |
| 0.65 | ≈ 78 (another test set) | 43.4 | 37.4 | 28.6 | 26.7, 26.3 |

**With equal information the lead is gone.** The networks also start from the
loop-certified guesses; giving those to IRLS, tuned, on 256 other graphs
(`sync/hyb.py`):

| p | attention | attention, then IRLS | gates on loops, then IRLS | IRLS | 12 starts |
|---|---|---|---|---|---|
| 0.60 | 13.4 | 13.1 | 12.3 | 13.6 | **11.6** |
| 0.65 | 29.3 | 28.3 | 26.2 | 31.8 | **25.1** |

Attention is behind the twelve starts by 1.8 ± 0.4 and 4.2 ± 0.7, and behind the
net *without* attention followed by IRLS by 1.1 ± 0.4 and 3.0 ± 0.7. The nets had
≈ 1250 steps of batch 8.

**What it does not beat.** Annealed Metropolis on the exact posterior (64 other
graphs): 7.7 at 0.60 and 12.5 at 0.65 with 600 sweeps, essentially the information limit (7.6 and 10.8
from the truth), and ahead of attention at equal CPU time too (50 cold sweeps: 11.2
in 22 ms against 12.5 in 28 ms). It needs the noise law. With a complicated law
(bad sites, uneven noise, p = 0.5) a chain with one tuned law reads 23.3 mean and
10.4 median, attention 25.0, 24.9 and 8.6, 8.7: a draw, all near the limit.

*Reading.* Attention learns by itself roughly what a hand-written robust head does.
It does no global search. The two trainings agree to 0.5°, which looks like a
plateau; whether it is one is what §8 measures.

## 6. A window where the classical methods do fall

Same disorder on a torus, i.e. a gauge code. The topology is what stops Monte Carlo.

- **Z₂, depolarising noise p = 0.12, L = 6.** Logical error: matching (the
  standard) 0.271 ± 0.004; a convolution 0.157 after one minute of training,
  attention 0.225 after one minute and 0.156 after two and a half. Both nearly
  halve the benchmark's error, and they are level.
- **Z₃₁, p = 0.2.** Configurations decoded:

| | L = 8 | L = 12 |
|---|---|---|
| fitted rule, 21 numbers | 0.745 | 0.745 |
| annealed Monte Carlo, 1000 sweeps | 0.77 | 0.34 |
| same, 4000–6000 sweeps | 0.93 | 0.68 |
| path-resolved rule with learned weights | 0.77–0.79 | 0.77 |
| convolution, 300k samples | 0.744 | – |
| attention, 300k samples | 0.711 | – |
| chain from the truth | 0.965 | 1.00 |

  At L = 12 the annealed chain ends with 5.7 bad links more than the truth: the gap
  is algorithmic, and it grows with the volume. At p = 0.25, with the flux product
  built into both nets and equal samples, static 0.458 and attention 0.453.

So here the benchmark falls and the room is real, but the two architectures are
level, or the convolution is ahead.

## 7. Why the two halves do not meet

- Partners **far** (flux decoding, §5): selection is needed and static weights
  collapse. But the evidence is pairwise, so a robust rule or a short Monte Carlo
  uses nearly all of it.
- Evidence **collective** (§6): simple methods fail. But errors sit next to the
  fluxes they make, so a convolution sees what it needs.

A task with both would be the one. This is a pattern over the cases tried, not a
proof, and every number here is a laptop one.

## 8. The run (written 2026-12-22, before any production number)

    PARTS=gate,scout bash scripts/sync_batch.sh     # ≈ 1 h, then read S0
    PARTS=main bash scripts/sync_batch.sh           # refuses to start if S0 failed

Library `gelt/sync.py`, scripts `sync_common|references|train|readings.py`, tests
`tests/test_sync.py`. The library reproduces today's probe to the printed digit with
the same trained weights (14.45° both ways).

- **Geometries.** `graph40` (40 sites, 16 links each) and `torus3` (6³), where the
  repo's own `LCNN` can run. Checked on the laptop: at p = 0.35 and 0.40 on the torus
  one-pass solvers sit at about twice the information limit (35 and 53 against 18
  and 24), so there is room.
- **Arms.** `attn`, `loops`, `static` (the message passing of §5), and on the torus
  `lcnn` and `gelt`, the repo's classes, saying which links are good. **Every arm is
  also followed by tuned IRLS and takes the better of the two**: without that, a
  static net is compared with a handicap.
- **Benchmark.** `starts12`: IRLS from the same four guesses the networks receive,
  tuned on separate configurations, twelve runs picked without the truth. Monte
  Carlo, told the noise law, is printed beside every verdict and enters none.
- **Rates.** Three per arm at the full horizon (10 000 steps), extended if the best
  sits at the edge, chosen on validation; then seeds 1 and 2. 2000 test
  configurations, all differences paired.

*Ahead* = paired difference ≤ −3σ at both couplings, for 3 of 3 trainings.

- **S0, stop rule.** One attention training, best of three rates, ahead of
  `starts12` on `graph40`. If not: closed, and nothing else runs.
- **YES** attention ahead of `loops` and `starts12` on the graph, and of `lcnn` and
  `starts12` on the torus.
- **HALF** ahead of `loops` and `lcnn` but not of `starts12` on both.
- **NO** not ahead of `loops` or not ahead of `lcnn`.

Expectation: S0 fails, about three to one. It is worth the hour because it is the
only place where the answer still depends on training length.

**Result (2026-12-23, V100; verbatim in `notes/raw/sync_s0_readout_2026-12-23.txt`):
S0 FAILED.** By the rule above the study is closed and `main` is not run. The table
says more than the verdict. Attention (best rate 3e-3, followed by IRLS), mean angle on
graph40, and the solvers; the last two rows are a post hoc check on 400 of the 2000 test
graphs, given as the change against `starts12` on those same graphs:

| | p = 0.60 | 0.65 | 0.70 | 100 sites, 0.60 / 0.65 |
|---|---|---|---|---|
| `starts12` | 12.3 | 24.8 | 53.5 | 15.5 / 32.6 |
| attention | 12.0 (−0.3) | 22.6 (−2.2) | 48.1 (−5.4) | 14.4 / 29.2 |
| Monte Carlo, 50 cold sweeps, noise law known | 11.1 | 20.9 | 48.0 | 11.4 / 19.6 |
| information limit (chain from the truth) | 8.0 | 11.4 | 19.4 | 8.2 / 11.3 |
| *all 72 IRLS variants instead of 12* | −1.1 ± 0.2 | −3.1 ± 0.4 | −5.4 ± 0.6 | |
| *… plus 40 perturbed restarts* | −1.8 ± 0.3 | −4.3 ± 0.4 | −10.3 ± 0.8 | |

- **Training length did matter**: at one minute attention was 1.8 and 4.2 behind
  `starts12` (§5), now its means are ahead, more so where the problem is harder. The rule
  fails at p = 0.60, where 0.3 is about 2σ (error scaled from §5; the paired line of
  `--scout=1` was not copied).
- **That lead is a weak benchmark, not an edge.** The tuned twelve leave out variants
  that help. A classical solver that searches more, told neither the truth nor the noise
  law, gains as much as attention with 72 variants and more with restarts. Not paired with
  the network: 400 graphs against 2000. Not tested: cost at equal time (72 variants are
  about six times `starts12`; the network's time is not printed), and restarts added to
  the network's own solution.
- Everything here is far from the information limit except long Monte Carlo. What is missing
  is **global search**, not evidence; attention does not supply it.
- Attention against static weights was not measured at length: `loops` and `lcnn` were not
  run, and the `static` column is the spectral solver, not a network.

**Not proposed.** §6 at L = 12: no net has passed the rule there yet, and nothing
suggests attention over convolution.
