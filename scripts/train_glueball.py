"""GELT as a learned variational 0⁺⁺ glueball operator (deliverable §6.2).

Trains ``GELT(reduction="none")`` on a **multi-Δ Rayleigh loss**
``−mean_Δ C(Δ)/C(0)`` (Δ ∈ ``LOSS_DELTAS``). The per-timeslice transfer matrix
bounds every ratio by e^{−m₀·Δ}, so each converged ratio *is* a
glueball-mass estimate and the trained network *is* the
optimal-overlap interpolating operator (notes/glueball_spectroscopy.md §1). The
result is validated against the classical multi-level GEVP plateau
``m·a_t ≈ 0.33`` measured by ``scripts/measure_glueball.py`` on the same cached
anisotropic ensemble.

This script implements the **audit (2026-07-01)** "Revised §6.2 checklist". The
binding constraint is that GELT must be a **per-timeslice 3D** operator: the
Rayleigh/transfer-matrix argument requires Ō(t) to depend on the fields of
timeslice ``t`` only. So each config's *spatial* links at fixed time are fed as a
``D=3`` configuration (spatial-plaquette input + 3D L1-ball transport), batched
over (config × timeslice). Letting the network see temporal links/plaquettes
would give O(t) a temporal receptive field, void the variational upper bound, and
make the loss gameable toward m → 0 (audit "Critical" item 1). Concretely:

  * ``GELT(D=3, L=12, reduction="none", mlp_zero_init=False)``. ``mlp_zero_init``
    MUST be False: a zero-init readout makes the output identically 0, and since
    C(0), C(1) are both quadratic in the output the Rayleigh gradient at O ≡ 0 is
    *exactly* zero — training never leaves the saddle (audit item 3).
  * Input ``W`` = ``plaquette_tensor`` of the 3D slice (3 spatial planes), and
    transport ``T`` = ``build_transport_average`` of the 3D slice, both computed
    **on the fly per batch** (cheap at 12³ — audit item 4; no precomputed-T
    dataset, and the 4D transport memory wall is sidestepped).

Every reported mass is a **blocked jackknife on held-out configs only** (audit
item 4 / "Moderate"): a network optimizing the *empirical* C(1)/C(0) overfits the
noise, so the variational bound can be spuriously violated on the training
sample; and residual autocorrelation on the anisotropic ensemble is not fully
characterized, so we delete blocks (~10 configs) rather than single configs.

``GLUEBALL_ARCH=lcnn`` swaps the model for a matched-parameter L-CNN (Favoni et
al. 2012.12901) and its axis-aligned transports, leaving the ensemble, the
splits, the input channels, the loss, the checkpoint selection and the jackknife
untouched — the matched shootout of reports/curve §7. Everything downstream is
unchanged: the dump keeps the ``gelt_obar`` key (it is still *one learned
operator* against the classical span) and records ``meta["arch"]``.

``GLUEBALL_N_STATES=K`` (K > 1) turns the single operator into a learned
**K-state variational basis** (notes/learned_spectrum.md): the readout gets K
outputs per site and the Rayleigh quotient is replaced by its K-state
generalisation, the Ky Fan trace Tr[C(0)⁻¹ C(Δ)] = Σ_{n<K} λ_n, whose n-th Ritz
value bounds the n-th level (excited ones included) and which only the span of
the K lightest reachable states maximises. The dump then also carries the K
test-split series (``gelt_obars``) and the validation-fitted GEVP vectors, and
``gelt_obar`` is the subspace's ground-state member — so every single-operator
script reads it unchanged. K = 1 is the Rayleigh loss, bit for bit.
``GLUEBALL_WARM_FROM=<ckpt>`` starts from another run's weights (every tensor
whose shape matches; the head's first rows), tagged ``_warm``.
``GLUEBALL_STATIC_KERNEL=1`` / ``GLUEBALL_PRENORM=1`` (``--static-kernel``,
``--prenorm``) switch on the two GELT-2 options of ``gelt.blocks.GEMHSA`` — a
static signed kernel under the softmax, a covariant pre-norm — tagged ``_sk`` /
``_pn`` in the geometry slot (notes/thesis_record.md §5.7, P14).

Run:
    python scripts/train_glueball.py
    GLUEBALL_ARCH=lcnn python scripts/train_glueball.py
    GLUEBALL_N_STATES=4 python scripts/train_glueball.py
"""

import functools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from gelt.blocks import GELT
from gelt.glueball import (
    ape_smear,
    connected_correlator,
    effective_mass,
    smearing_operator_basis,
    connected_correlator_matrix,
    gevp_eigenvalues,
    gevp_effective_mass,
    gevp_vectors,
    kyfan_trace,
)
from gelt.lattice import SU, build_transport_average, plaquette_tensor
from gelt.lcnn import LCNN, build_axis_transports
from gelt.lcnn_reference import LCNNRef
from gelt.sampler import heatbath_overrelaxation_sweep, mcmc_ensemble

# Output artifacts are grouped by study under results/; create the dirs the
# first time this runs in a fresh clone (they hold generated files only).
for _d in ("results/sampler", "results/glueball", "results/attention",
          "results/wilson_regression", "datasets"):
    os.makedirs(_d, exist_ok=True)



# ── Environment overrides (for unattended batch drivers) ─────────────────────
# The tunables stay plain constants for interactive use; the overnight driver
# (scripts/overnight_replication.sh) must vary a handful of them per phase
# without editing this file, so those few read an optional env var.
def _env_int(name, default):
    flag = f"--{name.lower().replace('glueball_', '').replace('_', '-')}="
    for a in sys.argv[1:]:
        if a.startswith(flag):
            return int(a.split("=", 1)[1])
    return int(os.environ.get(name, default))


def _env_flag(name, default):
    flag = f"--{name.lower().replace('glueball_', '').replace('_', '-')}"
    for a in sys.argv[1:]:
        if a == flag:
            return True
        if a.startswith(flag + "="):
            return a.split("=", 1)[1] not in ("0", "false", "False", "")
    v = os.environ.get(name)
    return default if v is None else v not in ("0", "false", "False", "")


def _env_str(name, default):
    flag = f"--{name.lower().replace('glueball_', '').replace('_', '-')}="
    for a in sys.argv[1:]:
        if a.startswith(flag):
            return a.split("=", 1)[1]
    return os.environ.get(name, default)


def _env_float(name, default):
    flag = f"--{name.lower().replace('glueball_', '').replace('_', '-')}="
    for a in sys.argv[1:]:
        if a.startswith(flag):
            return float(a.split("=", 1)[1])
    return float(os.environ.get(name, default))


def _env_levels(name, default):
    """A comma-separated smearing ladder from env or ``--name=a,b,c`` in argv.

    Both routes, because env vars do not survive every container wrapper. The
    ladder is part of the checkpoint and dump names, so a non-default one cannot
    collide with an existing run.
    """
    flag = f"--{name.lower().replace('glueball_', '').replace('_', '-')}="
    for a in sys.argv[1:]:
        if a.startswith(flag):
            return tuple(int(x) for x in a.split("=", 1)[1].split(","))
    v = os.environ.get(name)
    return default if not v else tuple(int(x) for x in v.split(","))


# ── Tunables ──────────────────────────────────────────────────────────────────
# Ensemble parameters — these MUST match scripts/measure_glueball.py exactly so
# the cache key resolves to the same file and the classical GEVP anchor (measured
# there) applies to this ensemble.
L = 12  # spatial extent (the lattice is LT × L^(D-1))
D = 4  # 3+1 dimensions; time is lattice axis 0
BETA = 2.4  # SU(2) coupling; on the anisotropic lattice β_t = β·ξ, β_s = β/ξ
N_CONFIGS = 2000
N_THERM = 300
N_SKIP = 5
N_OR = 4  # overrelaxation sweeps per heat-bath sweep
XI = 3.0  # bare anisotropy a_s/a_t (>1 ⇒ finer time)
LT = 2 * L  # temporal extent (time = axis 0)
gaugegroup = SU(2)
NC = gaugegroup.nc

# Replication seeds (audit "still open": replication on a fresh ensemble).
# ENSEMBLE_SEED seeds the sampler when the cache is absent; ≠ 0 gets its own
# cache file, so seed 0 still resolves to the original anchored ensemble.
# INIT_SEED seeds the model init and the batch order INDEPENDENTLY of the
# ensemble, so "same ensemble, different init" and "fresh ensemble" are
# separate robustness axes. Both default to the Run-5 values.
ENSEMBLE_SEED = _env_int("GLUEBALL_ENSEMBLE_SEED", 0)
INIT_SEED = _env_int("GLUEBALL_INIT_SEED", 0)
# RANDOM_INIT: the architecture-only baseline. Build the net at INIT_SEED, save
# the untrained weights, and run the eval-only path on them — no training. It is
# the "random" trace of the input↔architecture curve
# (notes/fable5.1_10-09_audit.md WP2).
RANDOM_INIT = _env_flag("GLUEBALL_RANDOM_INIT", False)
# Free-form suffix appended last to every artifact name (e.g. "_p5" for the
# protocol version). Must start with "_" so the tags stay parseable.
USER_TAG = _env_str("GLUEBALL_RUN_TAG", "")
if USER_TAG and not USER_TAG.startswith("_"):
    raise SystemExit(f"GLUEBALL_RUN_TAG must start with '_' (got {USER_TAG!r})")

# Same cache key as measure_glueball.py — resolves to the identical file.
CACHE = (
    f"datasets/glueball_configs_L{L}_Lt{LT}_b{BETA}_xi{XI}_N{N_CONFIGS}"
    + ("" if ENSEMBLE_SEED == 0 else f"_seed{ENSEMBLE_SEED}")
    + ".pt"
)

# ── Architecture: GELT, or the matched-parameter L-CNN baseline ──────────────
# The shootout the thesis names and had never run (reports/curve §"7. The
# matched-parameter L-CNN"). It lives in *this* script rather than a sibling for
# the same reason train_gelt.py and train_cnn.py are one problem: ensemble,
# splits, input channels, loss, checkpoint selection and jackknife must be
# identical by construction, or the comparison silently stops being one. Only
# the model and its transport change.
ARCH = _env_str("GLUEBALL_ARCH", "gelt").lower()
if ARCH not in ("gelt", "lcnn", "lcnn_ref"):
    raise SystemExit(
        f"GLUEBALL_ARCH must be 'gelt', 'lcnn' or 'lcnn_ref' (got {ARCH!r})"
    )
IS_LCNN = ARCH in ("lcnn", "lcnn_ref")
NET = {"gelt": "GELT", "lcnn": "L-CNN", "lcnn_ref": "L-CNN (authors')"}[ARCH]

# GELT / training hyperparameters.
R = 2  # L1-ball radius of the (3D) transport — the "smearing level" budget (§7)
GEMHSA_LAYERS = 4  # the value path is bilinear, so loop degree doubles per
#                    layer: 4 layers reach degree ≤ 16 in the plaquettes. At 3
#                    (≤ 8) the operator demonstrably lost to APE ×6, whose
#                    branched staple content is far deeper within the same
#                    radius-6 support.
NHEAD = 2  # 2 heads: still tiny (~5k params) but feeds head-specialization study
D_QKV = _env_int("GLUEBALL_D_QKV", 6)  # even (RoPE) and ≥ 2·D = 6 so every
#            spatial axis gets a real rotation (caveat 3: pair_axis = p % D
#            leaves axes unrotated when d_qkv < 2D). Overridable only so the
#            frozen-α arm below can be matched in parameters.
# The M1 ablation on the physics task (thesis_record §5.3: M1 had paid on a
# constructed target and had never been tested on the 0⁺⁺). "frozen" replaces
# the input-dependent softmax score by a softmax over a learned (head, offset)
# logit table — same transport, same value path, still convex
# (gelt/blocks.py GEMHSA docstring). It drops Q_s, K and RoPE, so at d_qkv 6 it
# has 9545 real DOFs against 15693; d_qkv 10 gives 14793 (0.94×), the same
# matching rule as the M1 probe's `frozen_matched` (probe_common.ARMS).
ALPHA_MODE = _env_str("GLUEBALL_ALPHA_MODE", "softmax").lower()
if ALPHA_MODE not in ("softmax", "frozen"):
    raise SystemExit(f"GLUEBALL_ALPHA_MODE must be 'softmax' or 'frozen' (got {ALPHA_MODE!r})")
if ALPHA_MODE != "softmax" and ARCH != "gelt":
    raise SystemExit("GLUEBALL_ALPHA_MODE applies to GLUEBALL_ARCH=gelt only")
if D_QKV % 2 or (ALPHA_MODE == "softmax" and D_QKV < 6):
    raise SystemExit(f"d_qkv must be even and ≥ 6 with RoPE (got {D_QKV})")
# GELT-2 (notes/thesis_record.md §5.7, P14; gelt/blocks.py GEMHSA docstring):
# a static signed kernel κ[h, c, offset] under the softmax, and a covariant
# pre-norm on every block's input. Both off by default, so every existing run
# name and checkpoint is unchanged. At the production geometry κ costs 300 reals
# per layer and the gains 16: 15 693 → 16 957 real DOFs with both (the authors'
# L-CNN arm is 17 457).
STATIC_KERNEL = _env_flag("GLUEBALL_STATIC_KERNEL", False)
PRENORM = _env_flag("GLUEBALL_PRENORM", False)
if (STATIC_KERNEL or PRENORM) and ARCH != "gelt":
    raise SystemExit("GLUEBALL_STATIC_KERNEL / GLUEBALL_PRENORM apply to GLUEBALL_ARCH=gelt only")
# Residual-stream width. It must be >= in_channels = 3·len(INPUT_SMEAR_LEVELS),
# so a ladder longer than 5 levels needs it raised (--d-model=24) — which widens
# the net and stops the comparison against Run 5 being matched-parameter. A
# 4-level ladder reaching deeper (0,4,8,16) keeps the architecture identical.
D_MODEL = _env_int("GLUEBALL_D_MODEL", 16)
MLP_HIDDEN = 32
INIT_SCALE = 10.0
QK_INIT_SCALE = 1.0
GATE = "softplus"
MODEL_DTYPE = torch.complex64

# L-CNN geometry (ARCH="lcnn"). Chosen to match GELT on the four axes that make
# the shootout a statement about architecture, not budget — counts are real
# DOFs, since a complex weight is two of them:
#   * parameters:     K=2, c_hidden=5, 4 layers = 14.3k, against GELT's 15.7k at
#                     d_model=16 with 4 smear levels (0.91×) — the net this
#                     batch trains. A 7-level shootout wants c_hidden=6
#                     (26.0k vs 23.7k, 1.10×): the budget is matched to the net
#                     it is compared against, not once and for all.
#   * receptive field: the L-Conv kernel is SYMMETRIC (both orientations, as in
#                     lge-cnn's own LConv/LConvBilin), so K=2 reaches ±2 per
#                     axis per layer and four layers reach Manhattan radius 8 —
#                     the same as R=2 over four GEMHSA layers. What GELT still
#                     has and the L-CNN does not is the *within-layer* off-axis
#                     reach of the L1-ball average; that asymmetry is the
#                     architecture difference under test, not one to correct.
#   * loop degree:    L-CB doubles the maximum loop degree per layer exactly as
#                     the matrix-bilinear value path does: ≤ 16 at 4 layers.
#   * inputs:         in_channels = 3·len(INPUT_SMEAR_LEVELS), the identical
#                     multi-level smeared channels. Handing the L-CNN thin
#                     plaquettes would repeat the `published` straw-man mistake
#                     with the sign flipped.
LCNN_K = _env_int("GLUEBALL_LCNN_K", 2)
LCNN_C_HIDDEN = _env_int("GLUEBALL_LCNN_C_HIDDEN", 5)
LCNN_LAYERS = _env_int("GLUEBALL_LCNN_LAYERS", 4)
LCNN_INIT_SCALE = _env_float("GLUEBALL_LCNN_INIT_SCALE", 1.0)

# ARCH="lcnn_ref" — the authors' own layers (gelt/lcnn_reference.py) rather than
# ours. Their merged bilinear kernel is quadratic in the input width, so the
# matched width is a different number and a *per-layer* list: at 4 smear levels
# (12 input channels) [2,2,2,2] is 17457 real DOFs against GELT's 15693, 1.112×.
# The selection rule, applied to every group in notes/lcnn_reference_switch.md
# §3: among shapes inside the tolerance take the one whose *narrowest* layer is
# widest, ties broken by closeness to 1.0 — [1,4,4,4] is nearer at 1.024 but
# squeezes 12 channels through 1, a bottleneck GELT's ChannelLift does not have,
# and a handicapped baseline is the failure mode this arm exists to remove.
# Recompute with gelt.lcnn_reference.reference_dof_count for other input widths
# (7 levels wants [1,1,1,1], 1.009×).
LCNN_REF_CHANNELS = [
    int(c) for c in _env_str("GLUEBALL_LCNN_REF_CHANNELS", "2,2,2,2").split(",")
]
# Their init-scale knob, the analogue of our conv_init_scale — NOT the same
# number: the two variances are written against different fan-ins. It has to be
# gated at the production geometry before a run (scripts/z2_init_gate.py).
LCNN_REF_INIT_W = _env_float("GLUEBALL_LCNN_REF_INIT_W", 1.0)
# The paper's architecture has **no activation layer**: PRL 128, 032003 Tables
# V-VI are bare L-CB stacks + Trace + one Linear, and L-Act appears in the
# Letter only under "Additional layers", never in a reported model. Default off,
# therefore; on, it is their LActPoly. Measured why it matters:
# notes/lcnn_reference_switch.md §7.
LCNN_REF_ACT = _env_flag("GLUEBALL_LCNN_REF_ACT", False)
# "mlp" is gelt.lcnn.LCNN's head, which the matched widths were chosen against;
# "linear" is the paper's — one Linear per site, no hidden layer, no ReLU.
LCNN_REF_HEAD = _env_str("GLUEBALL_LCNN_REF_HEAD", "mlp")

# Rescale the readout at initialisation so C(0) starts at O(1). Off by default;
# the shootout turns it on for `lcnn_ref`, and notes/lcnn_reference_switch.md §7
# says why it is not a thumb on the scale. The Rayleigh loss is invariant under
# Ō → λŌ — only SCALE_REG's (log C(0))² pin sees λ — so λ is a gauge freedom of
# the objective, and GELT fixes it by hand with INIT_SCALE = 10. What forces an
# *automatic* choice for the authors' L-CNN is measurement: their stack's field
# at four layers goes as init_w^198, so at a fixed init_w three seeds span 471×
# in C(0) (scripts/glueball_init_gate.py, 2026-09-21). No single hand-set
# constant serves three seeds, and a run whose C(0) starts below EPS = 1e-8
# produces nothing at all — every batch is non-finite.
CALIBRATE_C0 = _env_flag("GLUEBALL_CALIBRATE_C0", False)
CALIBRATE_TARGET = _env_float("GLUEBALL_CALIBRATE_TARGET", 1.0)
# The reference init is scale-agnostic (the paper's losses are supervised), and
# the Rayleigh ratios are invariant under Ō → λŌ, so only the (log C(0))² pin
# sees λ — but it sees it loudly: a probe batch starts at C(0) ~ 1e10, i.e. a pin
# term of ~5 against ratio terms bounded by 1, so the first steps are spent
# travelling in λ rather than in shape. This knob moves the start (either way;
# GELT's own INIT_SCALE = 10 exists for the same reason). Sweep it with the LR.

LR = _env_float("GLUEBALL_LR", 3e-3)
WEIGHT_DECAY = 1e-3  # AdamW decoupled decay: the unregularized run's val curve
#                      turned up at ~epoch 10 while train kept falling (overfit
#                      on ~1400 configs) — this is the cheap counter before
#                      sampling a bigger ensemble.
# This loss converges in tens of steps on a ~5k-param model — 60 epochs at
# ~175 steps/epoch (batch 8) is ~10k steps, ample. (The earlier 400/40 was tuned
# for the 160k-step regime the StepLR(150) assumed; both were an order of
# magnitude oversized.) 40 → 60 with AdamW: weight decay shifts the val minimum
# later than the unregularized run's ~epoch-10 turn-up.
EPOCHS = _env_int("GLUEBALL_EPOCHS", 60)
PATIENCE = 10
BATCH_CONFIGS = 6  # configs per minibatch; each expands to BATCH_CONFIGS·LT 3D
#                    slices through the network. This is the memory knob (T and
#                    the per-layer K/V scale with it) AND the VEV-estimate knob
#                    (the batch mean ⟨Ō⟩ in the loss is noisier for small
#                    batches — the §4 ratio-estimator bias). V100 profile at
#                    4 layers WITH grad checkpointing: batch 4 = 17 GiB,
#                    batch 6 ≈ 25 GiB (fits 32 GiB), batch 8 OOMs. Without
#                    checkpointing even batch 4 OOMs (~7.4 GiB acts/config).
#                    Check with profile_glueball_step.py.
#                    The L-CNN arm is far cheaper in memory (2.6 GiB per block
#                    at c_hidden=5, measured on the V100), so for it the
#                    recompute may not be worth its ~one extra forward — A/B it
#                    with --grad-checkpoint=0 before committing to a long run.
GRAD_CHECKPOINT = _env_flag("GLUEBALL_GRAD_CHECKPOINT", True)
#                         recompute each GEMHSA layer in backward (~×layers cut
#                         in stored activations for ~one extra forward) — the
#                         stored K/V neighbourhoods, not the transport build,
#                         are the memory wall (V100 profile: transport 1.9%).
EPS = 1e-8  # floor for the Rayleigh denominator C(0): guards the
#             constant-operator collapse C(0) → 0 (§4 pitfall 3). C(0) is the
#             ONLY denominator — chained ratios C(Δ)/C(Δ−1) put the *signed*
#             batch estimate C(1) downstairs, and on a 6-config batch its noise
#             (~C(0)/√(b·Lt)) crosses zero routinely: the clamped ratio
#             C(2)/EPS ~ ±1e15 stayed finite (so the isfinite guard never
#             fired) and its 1/EPS-scaled gradient — clipped to norm 1 but pure
#             garbage in *direction* — pumped the operator scale to C(0)~5e8
#             (the epoch-14 train=2e14 blowup).
LOSS_DELTAS = (1, 2)  # Rayleigh ratios C(Δ)/C(0) entering the loss. The
#                       per-timeslice operator keeps the transfer matrix
#                       positive, so EVERY ratio is bounded by e^{−m₀·Δ}; the
#                       Δ=2 term makes training select for the reported
#                       m_eff(Δ≥1) plateau instead of only the
#                       most-contaminated Δ=0→1 ratio.
SCALE_REG = 1e-2  # coefficient of the (log C(0))² scale pin. The ratios
#                   C(Δ)/C(0) are invariant under Ō → λŌ, so the loss has a
#                   scale-flat direction and nothing stops the operator scale
#                   from drifting. With thin inputs the drift stayed benign;
#                   the smeared-input channels are smooth and site-coherent,
#                   the attention sums add constructively, and the bilinear
#                   value path squares that gain per layer — the first
#                   [0,2,4,6] run hit C(0) ~ 1e73 (Ō ~ 1e36, float32 edge) by
#                   epoch 2: non-finite grads, val=nan, and since nan never
#                   improves best_val_loss, NO checkpoint was ever saved. The
#                   (log C(0))² term is variationally neutral (ratios
#                   untouched) and restores C(0) → 1.
# The K-state variational basis (notes/learned_spectrum.md). N_STATES = K > 1
# gives the readout K outputs per site and replaces the Rayleigh quotient by its
# K-state generalisation, the Ky Fan trace Tr[C(0)⁻¹ C(Δ)] = Σ_{n<K} λ_n
# (gelt.glueball.kyfan_trace, see kyfan_loss): every Ritz value bounds its own
# level, the sum is maximal only on the span of the K lightest states the
# network can reach, and it depends on the span alone — so the K outputs need
# no orthogonality constraint to become K distinct states. K = 1 takes
# rayleigh_loss's code path, so every existing run is reproduced bit for bit.
N_STATES = _env_int("GLUEBALL_N_STATES", 1)
if N_STATES < 1:
    raise SystemExit(f"GLUEBALL_N_STATES must be ≥ 1 (got {N_STATES})")
DECORR_REG = 1e-2  # K > 1 only: coefficient of mean_{k<l} ρ_kl(0)², the Δ = 0
#                    correlation between outputs. The trace cannot see an
#                    invertible mixing of the K outputs (the same span from a
#                    different last layer), so nothing else stops two outputs
#                    drifting towards collinearity — where C(0)⁻¹ amplifies the
#                    batch noise. Like SCALE_REG it fixes a gauge: the span, and
#                    hence the optimum, is untouched.
KYFAN_RIDGE = 1e-6  # added to the unit-diagonal C(0) before the solve: it only
#                     matters if two outputs become exactly collinear.
# Start from another run's weights: every tensor whose shape matches, plus the
# first rows of a head with a different K (the rest keep their initialisation).
# Typical use: a K-state net whose trunk starts from the trained single-operator
# net of the same ensemble. Tagged `_warm`, so it never collides with a
# from-scratch run; ignored when a checkpoint is resumed or for RANDOM_INIT.
WARM_FROM = _env_str("GLUEBALL_WARM_FROM", "")

# Contiguous three-way split of the *chain-ordered* ensemble (NOT shuffled).
# The ensemble is MCMC-ordered, so neighbouring configs are autocorrelated;
# a random split would (a) leak train↔held correlations and (b) defeat the
# blocked jackknife, which only removes autocorrelation on chain-ordered data.
# Train fits the operator; VAL selects the checkpoint; TEST is untouched until
# the final report — so the reported mass is not biased low by model selection.
TRAIN_FRACTION = 0.7
VAL_FRACTION = 0.1  # (TEST_FRACTION = 1 − TRAIN − VAL = 0.2)
JACK_BLOCK = 10  # blocked-jackknife block size (configs) for reported masses
GEVP_LEVELS = [0, 2, 4, 6]  # classical anchor smearing basis (matches measure_)
GEVP_T0 = 1
SMEAR_ALPHA = 0.5
INPUT_SMEAR_LEVELS = _env_levels("GLUEBALL_INPUT_SMEAR_LEVELS", (0, 2, 4, 6))
#   cumulative APE levels of the plaquette
#   channels fed to GELT; (0,) is the original thin-link input. Stacking several
#   levels on the channel axis (in_channels = 3·n_levels) hands the network the
#   deep branched staple content it cannot rebuild from thin links at depth 4
#   (Run 4 in the notes: loop degree ≤ 16 vs APE×6's ~3⁶ — the overlap gap).
#   Smearing is spatial-only (ape_smear), so the per-timeslice transfer-matrix
#   bound is untouched; GELT becomes a spatially-resolved nonlinear
#   generalization of the GEVP over the same smearing ladder. The transport T
#   is built from the FIRST (least smeared) level.
# Artifact tag: a non-default width, a non-default seed, the random-init
# baseline and GLUEBALL_RUN_TAG each get their own checkpoint / dump / plot
# names, so no run clobbers another's artifacts (default names are unchanged).
# Order: <geometry> _k<K> _ens<k> (_rnd<k> | _init<k>) _warm <user tag>. `_ens<k>`
# must stay in the name — su2_fair_fight.py pairs a dump with its ensemble
# through it. `_k<K>` marks a K-state basis (N_STATES > 1) and `_warm` a
# GLUEBALL_WARM_FROM start; both are absent from every single-operator name.
# The two 7-level nets of 2026-09-08/09 are d_model 24 but predate the _d tag,
# so their names carry no width. The geometry slot is the width for GELT and the
# (K, c_hidden, layers) triple for the L-CNN; the architecture itself is in the
# stem, so a GELT and an L-CNN run can never collide.
ARCH_TAG = (
    ("" if D_MODEL == 16 else f"_d{D_MODEL}")
    + ("" if ALPHA_MODE == "softmax" else f"_{ALPHA_MODE}")
    + ("" if D_QKV == 6 else f"_q{D_QKV}")
    + ("_sk" if STATIC_KERNEL else "")
    + ("_pn" if PRENORM else "")
    if ARCH == "gelt"
    else (
        ""
        if (LCNN_K, LCNN_C_HIDDEN, LCNN_LAYERS) == (2, 5, 4)
        else f"_k{LCNN_K}c{LCNN_C_HIDDEN}l{LCNN_LAYERS}"
    )
    if ARCH == "lcnn"
    else (
        ""
        if LCNN_REF_CHANNELS == [2, 2, 2, 2] and LCNN_K == 2
        else f"_k{LCNN_K}c" + "-".join(str(c) for c in LCNN_REF_CHANNELS)
    )
)
RUN_TAG = (
    ARCH_TAG
    + ("" if N_STATES == 1 else f"_k{N_STATES}")
    + ("" if ENSEMBLE_SEED == 0 else f"_ens{ENSEMBLE_SEED}")
    + (f"_rnd{INIT_SEED}" if RANDOM_INIT else "" if INIT_SEED == 0 else f"_init{INIT_SEED}")
    + ("_warm" if WARM_FROM and not RANDOM_INIT else "")
    + USER_TAG
)
CHECKPOINT = f"results/glueball/best_glueball_{ARCH}" + (
    ""
    if tuple(INPUT_SMEAR_LEVELS) == (0,)
    else "_sm" + "-".join(str(lv) for lv in INPUT_SMEAR_LEVELS)
) + RUN_TAG + ".pth"
# The checkpoint name encodes the input smearing levels: changing them changes
# the ChannelLift shape, so checkpoints at different levels are incompatible
# and must never RESUME into (or overwrite) each other.
RESUME = _env_flag("GLUEBALL_RESUME", True) and not RANDOM_INIT
# RESUME: warm-start from CHECKPOINT if it exists (optimizer state and the
# cosine schedule restart fresh); set False to train from scratch. The
# replication driver forces it off so each phase is an independent training.
EVAL_ONLY = _env_flag("GLUEBALL_EVAL_ONLY", False) or RANDOM_INIT
# EVAL_ONLY: skip training entirely: load CHECKPOINT and run only the
# test-split eval, the Ō-array dump, and the plots — one forward pass over
# val (if RESUME) + test. The cheap way to (re)produce the offline-analysis
# dump consumed by scripts/fit_glueball_overlap.py from an existing run.


# ── Rayleigh loss & per-batch operator ────────────────────────────────────────
def config_inputs(U4_batch, device):
    """Smeared plaquette channels W and transport T for a config minibatch.

    ``U4_batch`` : ``(b, 4, Lt, L, L, L, nc, nc)`` full 4D SU(2) configs (time =
    lattice axis 0, i.e. tensor dim 2). Returns ``(W, T)`` with batch ``b·Lt``.

    The spatial links (directions 1..3) at each fixed time are pulled out and the
    time axis is *folded into the batch*, so the network only ever sees a single
    timeslice's spatial links — a legitimate single-timeslice operator (audit
    item 1). ``W`` (spatial plaquettes) and ``T`` (3D L1-ball transport) are
    built on the fly per batch (audit item 4). ``W`` stacks one 3-channel
    plaquette block per ``INPUT_SMEAR_LEVELS`` entry (in_channels = 3·n_levels);
    ``T`` comes from the first (least smeared) level.

    Split out of :func:`network_obar` so the attention-as-operator analysis
    (``scripts/su2_attention_correlator.py``) pays this — the whole per-config
    cost, and none of it weight-dependent — once and shares it across networks.
    """
    b, _, Lt = U4_batch.shape[0], U4_batch.shape[1], U4_batch.shape[2]
    U = U4_batch.to(device)
    # One plaquette-channel block per cumulative APE level (incremental, as in
    # smearing_operator_basis). ape_smear is spatial-only with time = axis 0, so
    # each timeslice's smeared links depend on that timeslice alone — the
    # single-timeslice operator property survives the smearing.
    Ws, U3_first, done = [], None, 0
    for lvl in sorted(INPUT_SMEAR_LEVELS):
        if lvl > done:
            U = ape_smear(U, gaugegroup, alpha=SMEAR_ALPHA, n_steps=lvl - done)
            done = lvl
        # (b, 3, Lt, L, L, L, nc, nc) → move the lattice time axis in front of the
        # spatial-lattice axes so (config, timeslice) fold contiguously into batch.
        Usp = U[:, 1:].movedim(2, 1).contiguous()  # (b, Lt, 3, L,L,L, nc,nc)
        U3 = Usp.reshape(b * Lt, 3, L, L, L, NC, NC)  # 3D slices, batch=b·Lt
        if U3_first is None:
            U3_first = U3  # least-smeared level — supplies the transport below
        Ws.append(plaquette_tensor(U3, gaugegroup))  # (b·Lt, 3, L,L,L, nc,nc) spatial planes
    W = torch.cat(Ws, dim=1)  # (b·Lt, 3·n_levels, L,L,L, nc,nc)
    if ARCH == "lcnn_ref":
        # Their LConvBilin transports its own field one step at a time inside
        # the layer, so there is nothing to precompute: the slot carries the
        # raw links of the same least-smeared 3D slice the other two arms take
        # their transport from, and the per-timeslice property is unchanged.
        T = U3_first
    elif ARCH == "lcnn":
        # The L-CNN's transport is the axis-aligned link product U^(k)_μ
        # (Favoni Eq. 5), not the L1-ball shortest-path average — that
        # substitution *is* the architecture under test. Built from the same
        # least-smeared 3D slice, so the per-timeslice property is identical
        # and the variational bound holds for both networks alike.
        T = build_axis_transports(U3_first, LCNN_K, gaugegroup)  # (b·Lt, 3, K, L,L,L, nc,nc)
    else:
        T = build_transport_average(U3_first, R, gaugegroup)  # (b·Lt, n_off, L,L,L, nc,nc)
    return W, T


def network_obar(model, U4_batch, device):
    """Zero-momentum operator Ō(t) of a config minibatch via the 3D GELT.

    ``U4_batch`` : ``(b, 4, Lt, L, L, L, nc, nc)`` full 4D SU(2) configs (time =
    lattice axis 0, i.e. tensor dim 2). Returns ``(b, Lt)`` real Ō[config, t],
    or ``(b, Lt, K)`` for a K-output readout (N_STATES = K > 1).
    """
    b, Lt = U4_batch.shape[0], U4_batch.shape[2]
    W, T = config_inputs(U4_batch, device)
    O = model(W, T)  # (b·Lt, L, L, L) per-site invariant scalar; (…, K) if K > 1
    Obar = O.sum(dim=(1, 2, 3))  # zero-momentum projection → (b·Lt,) or (b·Lt, K)
    return Obar.view(b, Lt, *Obar.shape[1:])


def _geometry_label():
    """One-line model geometry for plot titles — whichever architecture ran."""
    if ARCH == "lcnn_ref":
        return f"K={LCNN_K}, channels={LCNN_REF_CHANNELS} (authors')"
    if ARCH == "lcnn":
        return f"K={LCNN_K}, c_hidden={LCNN_C_HIDDEN}, layers={LCNN_LAYERS}"
    return f"R={R}, layers={GEMHSA_LAYERS}"


def _build_model():
    """The per-timeslice 3D operator network selected by ``ARCH``.

    Both branches are ``reduction="none"`` (a per-site gauge-invariant scalar
    field O(x), which ``network_obar`` projects to zero momentum), both eat
    ``in_channels = 3·len(INPUT_SMEAR_LEVELS)`` and both take their transport
    from the same 3D slice — the only difference is the block. Neither may have
    a zero-init readout: C(0) and C(Δ) are both quadratic in the output, so the
    Rayleigh gradient at O ≡ 0 is *exactly* zero and training never starts
    (audit item 3). GELT states that as ``mlp_zero_init=False``; the L-CNN's
    reference head init is already nonzero.
    """
    if ARCH == "lcnn_ref":
        return LCNNRef(
            gaugegroup=gaugegroup,
            L=L,
            D=3,  # per-timeslice 3D operator (audit item 1)
            K=LCNN_K,
            c_hidden=LCNN_REF_CHANNELS,
            n_layers=len(LCNN_REF_CHANNELS),
            dtype=MODEL_DTYPE,
            mlp_hidden=MLP_HIDDEN,
            mlp_out=N_STATES,  # K outputs per site for a K-state basis
            reduction="none",
            in_channels=3 * len(INPUT_SMEAR_LEVELS),
            init_scale=LCNN_INIT_SCALE,
            init_w=LCNN_REF_INIT_W,
            use_act=LCNN_REF_ACT,
            head_hidden=None if LCNN_REF_HEAD == "mlp" else 0,
            grad_checkpoint=GRAD_CHECKPOINT,
        )
    if ARCH == "lcnn":
        return LCNN(
            gaugegroup=gaugegroup,
            L=L,
            D=3,  # per-timeslice 3D operator (audit item 1)
            K=LCNN_K,
            c_hidden=LCNN_C_HIDDEN,
            n_layers=LCNN_LAYERS,
            dtype=MODEL_DTYPE,
            mlp_hidden=MLP_HIDDEN,
            mlp_out=N_STATES,  # K outputs per site for a K-state basis
            reduction="none",
            gate=GATE,
            in_channels=3 * len(INPUT_SMEAR_LEVELS),
            init_scale=LCNN_INIT_SCALE,
            grad_checkpoint=GRAD_CHECKPOINT,
        )
    return GELT(
        gaugegroup=gaugegroup,
        L=L,
        D=3,  # per-timeslice 3D operator (audit item 1)
        R=R,
        nhead=NHEAD,
        gemhsa_layers=GEMHSA_LAYERS,
        d_qkv=D_QKV,
        gate=GATE,
        dtype=MODEL_DTYPE,
        mlp_hidden=MLP_HIDDEN,
        mlp_out=N_STATES,  # K outputs per site for a K-state basis
        reduction="none",
        init_scale=INIT_SCALE,
        qk_init_scale=QK_INIT_SCALE,
        mlp_zero_init=False,
        d_model=D_MODEL,
        alpha_mode=ALPHA_MODE,
        static_kernel=STATIC_KERNEL,
        prenorm=PRENORM,
        grad_checkpoint=GRAD_CHECKPOINT,
        # 3 spatial-plaquette channels per smearing level (see INPUT_SMEAR_LEVELS).
        in_channels=3 * len(INPUT_SMEAR_LEVELS),
    )


def rayleigh_loss(Obar, deltas=LOSS_DELTAS):
    """−mean_Δ C(Δ)/max(C(0), ε) with batch-estimated VEV subtraction and
    t₀-averaging.

    ``Obar`` : ``(b, Lt)``. Returns ``(loss, C0, R)`` with R = C(1)/(C(0)+ε),
    the monitoring ratio (m = −log R at the optimum of the Δ=1 term). Each
    C(Δ) is averaged over every time origin (the ``roll``, periodic in time).
    """
    # float64: at large operator scale (C(0) grew to ~5e8 mid-run) the VEV
    # subtraction and the C(Δ) sums cancel catastrophically in float32; Ō is
    # (b, Lt), so the cast is free and the gradient flows through it.
    Obar = Obar.double()
    mu = Obar.mean()  # ⟨Ō⟩ — 0⁺⁺ has a NONZERO VEV; must subtract
    d = Obar - mu
    # C(Δ) for every separation the ratios touch; roll(0) is C(0), the
    # connected variance.
    need = sorted({0, 1} | set(deltas))
    C = {dt: (d.roll(-dt, dims=1) * d).mean() for dt in need}
    # Every ratio is C(Δ)/C(0): the denominator is a variance (≥ 0, and large
    # whenever the operator is nontrivial), so it cannot cross zero the way
    # the signed C(1) did under the old chained C(Δ)/C(Δ−1) form — whose
    # clamped 1/EPS ratios stayed finite but trained on garbage gradients
    # (see the EPS tunable note). Cauchy–Schwarz gives |C(Δ)| ≤ C(0), so the
    # loss is bounded in [−1, 1] by construction, and the transfer matrix
    # still bounds C(Δ)/C(0) ≤ e^{−m₀·Δ}: the ground-state operator remains
    # the joint optimum, so nothing changes variationally. clamp_min guards
    # only the constant-operator collapse C(0) → 0 (and zeroes the explosive
    # quotient-rule gradient while clamped).
    C0c = C[0].clamp_min(EPS)
    ratios = [C[dt] / C0c for dt in deltas]
    # Scale pin (see SCALE_REG): lifts the Ō → λŌ flat direction toward
    # C(0) = 1 without touching the scale-invariant Rayleigh ratios.
    loss = -sum(ratios) / len(ratios) + SCALE_REG * C0c.log().pow(2)
    Rq = C[1] / (C[0] + EPS)
    return loss, C[0], Rq


def _top_ritz(C0, C1):
    """Largest λ of C1 v = λ C0 v (the ground state's Ritz value); nan if C0 ⋡ 0."""
    Lc, info = torch.linalg.cholesky_ex(C0)
    if int(info) != 0:
        return torch.tensor(float("nan"), dtype=C0.dtype, device=C0.device)
    Li = torch.linalg.solve_triangular(
        Lc, torch.eye(C0.shape[-1], dtype=C0.dtype, device=C0.device), upper=False
    )
    M = Li @ C1 @ Li.T
    return torch.linalg.eigvalsh(0.5 * (M + M.T))[-1]


def kyfan_loss(Obar, deltas=LOSS_DELTAS):
    """The K-state Rayleigh loss (N_STATES = K > 1): −(1/K)·mean_Δ Tr[C(0)⁻¹ C(Δ)].

    ``Obar`` : ``(b, Lt, K)``. C(Δ) is the K×K connected correlator matrix, each
    output's VEV subtracted by its batch mean and every time origin averaged,
    exactly as in :func:`rayleigh_loss`. The trace is the sum of the K Ritz
    values of the transfer matrix in the outputs' span
    (``gelt.glueball.kyfan_trace``): each is bounded by its own level,
    λ_n(Δ) ≤ e^{−E_n Δ}, so the loss is bounded below by
    −(1/K)·mean_Δ Σ_{n<K} e^{−E_n Δ} and reaches it only on the span of the K
    lightest states the network can represent — whatever their J^PC: the net is
    not O_h-invariant by construction, so the levels are labelled afterwards
    (scripts/spectrum_readout.py). At K = 1 the trace is the Rayleigh quotient.

    Two penalties fix the readout's GL(K) freedom, which the trace cannot see,
    and leave the optimal span untouched: the scale pin of rayleigh_loss per
    output, SCALE_REG·mean_k (log C_kk(0))², and DECORR_REG·mean_{k<l} ρ_kl(0)².
    Returns ``(loss, mean_k C_kk(0), λ₀(1))``: −log λ₀(1) is the monitored mass,
    as −log C(1)/C(0) is for K = 1.
    """
    # float64 for the same reason as rayleigh_loss: the VEV subtraction.
    Obar = Obar.double()
    K = Obar.shape[-1]
    d = Obar - Obar.mean(dim=(0, 1))
    n = d.shape[0] * d.shape[1]
    need = sorted({0, 1} | set(deltas))
    C = {}
    for dt in need:
        M = torch.einsum("btk,btl->kl", d.roll(-dt, dims=1), d) / n
        C[dt] = 0.5 * (M + M.T)
    # The EPS floor of rayleigh_loss, on the diagonal only: it guards the
    # constant-output collapse of any one of the K outputs.
    c0 = C[0].diagonal().clamp_min(EPS)
    C0 = C[0] + torch.diag(c0 - C[0].diagonal())
    trace = sum(kyfan_trace(C0, C[dt], ridge=KYFAN_RIDGE) for dt in deltas) / len(deltas)
    rho = C0 / (c0.sqrt()[:, None] * c0.sqrt()[None, :])
    iu = torch.triu_indices(K, K, 1, device=rho.device)
    decorr = rho[iu[0], iu[1]].pow(2).mean() if K > 1 else rho.new_zeros(())
    loss = -trace / K + SCALE_REG * c0.log().pow(2).mean() + DECORR_REG * decorr
    with torch.no_grad():
        Rq = _top_ritz(C0, C[1])
    return loss, c0.mean(), Rq


def per_output_c0(Obar):
    """Connected C(0) of every output of a ``(b, Lt, K)`` series, ``(K,)``.

    The VEV is each output's batch mean and every time origin counts, as in
    :func:`kyfan_loss` — the quantity whose scale :func:`calibrate_head_rows`
    sets.
    """
    o = Obar.double()
    d = o - o.mean(dim=(0, 1))
    return (d * d).mean(dim=(0, 1))


def calibrate_head_rows(head, Obar0, target):
    """Scale each row of the readout so every output's C(0) lands on ``target``.

    The K-output form of ``GLUEBALL_CALIBRATE_C0`` (P14 stage 2 needs it for
    the authors' L-CNN at K = 8, whose stack starts at C(0) ~ 1e10). Ō is linear
    in the head's rows — Ō_k = Σ_sites (w_k·h + b_k) — so multiplying row k and
    bias k by λ_k multiplies Ō_k by λ_k and C_kk(0) by λ_k², and the Ky Fan
    trace is invariant under any such diagonal rescaling (it is a GL(K)
    invariant of the span). Refuses the two degenerate starts the K = 1 path
    refuses, per output. Returns ``(λ, C(0) before)``, both ``(K,)``.
    """
    c0 = per_output_c0(Obar0)
    mean0 = Obar0.double().mean(dim=(0, 1))
    if not torch.isfinite(c0).all() or (c0 <= 0).any():
        raise SystemExit(f"C_kk(0) at initialisation is {c0.tolist()} — not a scale that "
                         f"can be calibrated; run scripts/glueball_init_gate.py.")
    rel0 = torch.where(mean0 != 0, c0 / mean0.pow(2), torch.full_like(c0, float("inf")))
    if (rel0 < 1e-10).any():
        raise SystemExit(f"C_kk(0)/⟨Ō_k⟩² = {rel0.tolist()} at initialisation: an output is "
                         f"constant to round-off, and rescaling it would amplify the "
                         f"round-off (see the K = 1 branch in main).")
    lam = (target / c0).sqrt()
    # Ō comes back on the CPU (held_out_obar); the head lives on the training
    # device — .to(tensor) moves both dtype and device.
    head.weight.mul_(lam.to(head.weight)[:, None])
    head.bias.mul_(lam.to(head.bias))
    return lam, c0


def variational_loss(Obar):
    """:func:`rayleigh_loss` for one output ``(b, Lt)``, :func:`kyfan_loss` for K."""
    return rayleigh_loss(Obar) if Obar.dim() == 2 else kyfan_loss(Obar)


# ── Blocked jackknife on held-out configs ─────────────────────────────────────
def _blocks(B, block_size):
    idx = torch.arange(B)
    return [idx[i : i + block_size] for i in range(0, B, block_size)]


def blocked_jackknife_meff(Obar, block_size):
    """Delete-block jackknife mean/err of m_eff(Δ) for a single operator.

    ``Obar`` : ``(B, Nt)`` (config axis first). Deletes consecutive blocks of
    ``block_size`` configs rather than single configs, because residual
    autocorrelation on the anisotropic ensemble is not fully characterized (audit
    "Moderate"), so leave-one-out would underestimate the error bars.
    """
    B = Obar.shape[0]
    blocks = _blocks(B, block_size)
    samples = []
    for bl in blocks:
        mask = torch.ones(B, dtype=torch.bool)
        mask[bl] = False
        samples.append(effective_mass(connected_correlator(Obar[mask])))
    samples = torch.stack(samples)
    n = len(blocks)
    mean = samples.mean(dim=0)
    err = ((n - 1) / n * ((samples - mean) ** 2).sum(dim=0)).sqrt()
    return mean, err


def blocked_jackknife_gevp_meff(Obar_basis, block_size, t0):
    """Delete-block jackknife of the GEVP ground-state m_eff(Δ).

    ``Obar_basis`` : ``(n_ops, B, Nt)`` (config axis is axis 1). Returns the
    ground-state (column 0) mean/err, mirroring the single-operator version.
    """
    B = Obar_basis.shape[1]
    blocks = _blocks(B, block_size)
    samples = []
    for bl in blocks:
        mask = torch.ones(B, dtype=torch.bool)
        mask[bl] = False
        C = connected_correlator_matrix(Obar_basis[:, mask])
        samples.append(gevp_effective_mass(gevp_eigenvalues(C, t0=t0)))
    samples = torch.stack(samples)  # (n_blocks, Nt-1, n_ops)
    n = len(blocks)
    mean = samples.mean(dim=0)
    err = ((n - 1) / n * ((samples - mean) ** 2).sum(dim=0)).sqrt()
    return mean[:, 0], err[:, 0]  # ground state


def blocked_jackknife_gevp_spectrum(Obar_basis, block_size, t0):
    """Delete-block jackknife of every GEVP level's m_eff(Δ) — the K-state readout.

    :func:`blocked_jackknife_gevp_meff` with all columns kept. ``Obar_basis`` :
    ``(n_ops, B, Nt)``. Returns mean/err ``(Nt − 1, n_ops)``, column n = level n
    (meaningful for Δ ≥ t0, see ``gelt.glueball.gevp_eigenvalues``).
    """
    B = Obar_basis.shape[1]
    blocks = _blocks(B, block_size)
    samples = []
    for bl in blocks:
        mask = torch.ones(B, dtype=torch.bool)
        mask[bl] = False
        C = connected_correlator_matrix(Obar_basis[:, mask])
        samples.append(gevp_effective_mass(gevp_eigenvalues(C, t0=t0)))
    samples = torch.stack(samples)
    n = len(blocks)
    mean = samples.mean(dim=0)
    err = ((n - 1) / n * ((samples - mean) ** 2).sum(dim=0)).sqrt()
    return mean, err


def blocked_jackknife_meff_diff(Obar_single, Obar_basis, block_size, t0):
    """Delete-block jackknife of m_eff(single) − m_eff(GEVP ground state).

    Both operators are measured on the SAME configs, so their separate error
    bars are strongly correlated and comparing them as if independent
    overstates the uncertainty of the difference. Jackknifing the difference
    itself lets the correlated fluctuations cancel — this is the number that
    decides whether "GELT sits below the GEVP" is significant.
    """
    B = Obar_single.shape[0]
    blocks = _blocks(B, block_size)
    samples = []
    for bl in blocks:
        mask = torch.ones(B, dtype=torch.bool)
        mask[bl] = False
        m_single = effective_mass(connected_correlator(Obar_single[mask]))
        C = connected_correlator_matrix(Obar_basis[:, mask])
        m_gevp = gevp_effective_mass(gevp_eigenvalues(C, t0=t0))[:, 0]
        samples.append(m_single - m_gevp)
    samples = torch.stack(samples)
    n = len(blocks)
    mean = samples.mean(dim=0)
    err = ((n - 1) / n * ((samples - mean) ** 2).sum(dim=0)).sqrt()
    return mean, err


# ── Held-out network operator (no grad, minibatched for memory) ───────────────
@torch.no_grad()
def held_out_obar(model, configs, device):
    """Assemble the network's Ō for every held-out config → ``(N_held, Lt)``."""
    model.eval()
    obars = []
    for i in range(0, configs.shape[0], BATCH_CONFIGS):
        batch = configs[i : i + BATCH_CONFIGS]
        obars.append(network_obar(model, batch, device).cpu())
    return torch.cat(obars, dim=0)


def main():
    # Ensemble seed first: it governs the sampling below when the cache is
    # absent (the cache name carries the seed, so mixups are impossible).
    torch.manual_seed(ENSEMBLE_SEED)
    np.random.seed(ENSEMBLE_SEED)
    print(
        f"seeds: ensemble={ENSEMBLE_SEED} init={INIT_SEED}"
        + ("  RANDOM INIT (untrained, eval only)" if RANDOM_INIT else "")
        + (f"  (run tag {RUN_TAG!r})" if RUN_TAG else "")
    )
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"device: {device}")

    # ── Ensemble: load the cached anisotropic ensemble, or regenerate it with
    # exactly measure_glueball.py's sampling parameters (SU(2) heat-bath + OR,
    # ξ=3.0, Lt=24, β=2.4). Sampling is the expensive step — do it once.
    if os.path.exists(CACHE):
        print(f"Loading cached ensemble {CACHE} …")
        configs = torch.load(CACHE)
    else:
        print(
            f"Cache absent — sampling SU(2) ensemble  L={L} Lt={LT} D={D} "
            f"β={BETA} ξ={XI}  N={N_CONFIGS} (this is the expensive step) …"
        )
        sweep = functools.partial(heatbath_overrelaxation_sweep, n_or=N_OR, xi=XI)
        configs, acc = mcmc_ensemble(
            L=L,
            D=D,
            gaugegroup=gaugegroup,
            beta=BETA,
            n_configs=N_CONFIGS,
            n_therm=N_THERM,
            n_skip=N_SKIP,
            sweep_fn=sweep,
            progress=True,
            Lt=LT,
        )
        print(f"     acceptance = {acc:.2f}")
        os.makedirs("datasets", exist_ok=True)
        torch.save(configs, CACHE)
        print(f"     cached ensemble → {CACHE}")

    configs = configs.to(MODEL_DTYPE)  # complex64 links for the complex model
    N = configs.shape[0]
    print(f"ensemble: {tuple(configs.shape)}  {configs.dtype}")

    # ── Hard, CONTIGUOUS three-way split of the chain-ordered ensemble, BEFORE
    # any training. No shuffle: the ensemble is MCMC-ordered, so a contiguous cut
    # keeps train / val / test mutually decorrelated (up to the boundary τ_int)
    # and keeps each slice chain-ordered so the blocked jackknife actually
    # removes autocorrelation. VAL selects the checkpoint; TEST is untouched
    # until the final report, so the reported mass is not biased low by model
    # selection.
    n_train = int(round(TRAIN_FRACTION * N))
    n_val = int(round(VAL_FRACTION * N))
    train_configs = configs[:n_train]
    val_configs = configs[n_train : n_train + n_val]
    test_configs = configs[n_train + n_val :]
    print(
        f"split (contiguous, chain-ordered): {train_configs.shape[0]} train / "
        f"{val_configs.shape[0]} val / {test_configs.shape[0]} test "
        f"(block size {JACK_BLOCK} → "
        f"{-(-test_configs.shape[0] // JACK_BLOCK)} jackknife blocks on test)"
    )

    # ── Model. reduction="none" → per-site invariant scalar field O(x);
    # mlp_zero_init=False is MANDATORY (audit item 3).
    # Re-seed for the model init and the epoch batch orders: decoupled from
    # the ensemble seed so init robustness and ensemble replication vary
    # independently.
    torch.manual_seed(INIT_SEED)
    model = _build_model().to(device)
    # Real degrees of freedom, not numel: a complex weight is two of them, and
    # the GELT↔L-CNN match is quoted in real DOFs (see the LCNN_* block).
    n_params = sum(p.numel() for p in model.parameters())
    n_real = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    if ARCH == "lcnn_ref":
        print(
            f"L-CNN[authors'](D=3, K={LCNN_K}, channels={LCNN_REF_CHANNELS}, "
            f"init_w={LCNN_REF_INIT_W}, act={LCNN_REF_ACT}, "
            f"head={LCNN_REF_HEAD}) | input smear levels "
            f"{list(INPUT_SMEAR_LEVELS)} | params {n_params:,} ({n_real:,} real)"
        )
    elif ARCH == "lcnn":
        print(
            f"L-CNN(D=3, K={LCNN_K}, c_hidden={LCNN_C_HIDDEN}, "
            f"layers={LCNN_LAYERS}) | input smear levels "
            f"{list(INPUT_SMEAR_LEVELS)} | params {n_params:,} ({n_real:,} real)"
        )
    else:
        print(
            f"GELT(D=3, R={R}, layers={GEMHSA_LAYERS}, d_qkv={D_QKV}, d_model={D_MODEL}, "
            f"alpha={ALPHA_MODE}"
            + (", static_kernel" if STATIC_KERNEL else "")
            + (", prenorm" if PRENORM else "")
            + ") | "
            f"input smear levels {list(INPUT_SMEAR_LEVELS)} | params {n_params:,} "
            f"({n_real:,} real)"
        )
    if N_STATES > 1:
        print(f"K-state variational basis: {N_STATES} outputs, Ky Fan loss "
              f"(DECORR_REG={DECORR_REG:g})")

    # ── Optional warm start from another run (GLUEBALL_WARM_FROM). A resumed
    # checkpoint of this run takes precedence, and the untrained baseline must
    # stay untrained.
    if WARM_FROM and not RANDOM_INIT and not (RESUME and os.path.exists(CHECKPOINT)):
        src = torch.load(WARM_FROM, map_location=device, weights_only=True)
        own = model.state_dict()
        took, head_rows = 0, None
        for k, v in src.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k] = v
                took += 1
            elif k.endswith(("fc2.weight", "fc2.bias")) and own[k].shape[1:] == v.shape[1:]:
                rows = min(v.shape[0], own[k].shape[0])
                own[k][:rows] = v[:rows]
                head_rows = rows
        model.load_state_dict(own)
        print(f"warm start from {WARM_FROM}: {took} of {len(own)} tensors copied"
              + ("" if head_rows is None else f", head rows 0..{head_rows - 1}"))

    if CALIBRATE_C0 and not RANDOM_INIT and N_STATES > 1:
        # K-state readout: one factor per output, calibrate_head_rows. The K = 1
        # branch below is unchanged.
        with torch.no_grad():
            probe = train_configs[: min(8, train_configs.shape[0])]
            head = model.head_fc2 if IS_LCNN else model.mlp.fc2
            lam_k, c0_k = calibrate_head_rows(head, held_out_obar(model, probe, device),
                                              CALIBRATE_TARGET)
            c0_after_k = per_output_c0(held_out_obar(model, probe, device))
        print(f"calibrated {N_STATES} readout rows ×[{lam_k.min():.3g}, {lam_k.max():.3g}]: "
              f"C_kk(0) [{c0_k.min():.3e}, {c0_k.max():.3e}] → "
              f"[{c0_after_k.min():.3e}, {c0_after_k.max():.3e}] (target {CALIBRATE_TARGET:g})")
    if CALIBRATE_C0 and not RANDOM_INIT and N_STATES == 1:
        # One forward on a few training configs, then scale the readout so
        # C(0) lands on CALIBRATE_TARGET. C(0) is quadratic in the output, so
        # the factor is a square root. The head is the last linear map in
        # every architecture here, so this changes nothing but λ.
        with torch.no_grad():
            probe = train_configs[: min(8, train_configs.shape[0])]
            obar0 = held_out_obar(model, probe, device)
            _, c0_before, _ = rayleigh_loss(obar0)
            c0_before = c0_before.item()
            mean0 = obar0.double().mean().item()
            rel0 = c0_before / mean0**2 if mean0 != 0 else float("inf")
            if not np.isfinite(c0_before) or c0_before <= 0:
                raise SystemExit(
                    f"C(0) at initialisation is {c0_before} — not a scale that "
                    f"can be calibrated. The operator is degenerate before any "
                    f"training; run scripts/glueball_init_gate.py."
                )
            # A *small* operator is a scale and rescaling fixes it. A *constant*
            # one is not: C(0) is then round-off — float32's relative ε is
            # ~1.2e-7, so C(0)/⟨Ō⟩² bottoms out near 1e-14 — and multiplying the
            # readout would scale the round-off, not the signal, and buy a run
            # that trains on noise for hours. Measured 2026-09-21: the authors'
            # arm at init_w = 1.0 sits at 7e-16 with ⟨Ō⟩ = 404, i.e. constant to
            # machine precision because the head's bias dominates a 5e-6 field.
            if rel0 < 1e-10:
                raise SystemExit(
                    f"C(0)/⟨Ō⟩² = {rel0:.2e} at initialisation: the operator is "
                    f"constant to round-off (C(0) = {c0_before:.3e}, "
                    f"⟨Ō⟩ = {mean0:.3g}), not merely small. Rescaling the "
                    f"readout would amplify the round-off. The stack's own "
                    f"scale has to move — see notes/lcnn_reference_switch.md §7 "
                    f"and scripts/glueball_init_gate.py."
                )
            lam = (CALIBRATE_TARGET / c0_before) ** 0.5
            head = model.head_fc2 if IS_LCNN else model.mlp.fc2
            head.weight.mul_(lam)
            head.bias.mul_(lam)
            _, c0_after, _ = rayleigh_loss(held_out_obar(model, probe, device))
        print(f"calibrated readout ×{lam:.3g}: C(0) {c0_before:.3e} → "
              f"{c0_after.item():.3e} (target {CALIBRATE_TARGET:g})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Cosine anneal over the (now short) run — StepLR(150) never fired at 40
    # epochs. One smooth decay from LR to ~0 across EPOCHS.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Random-init baseline: the untrained weights ARE the checkpoint, so the
    # eval below loads exactly them and the dump pairs with a real file.
    if RANDOM_INIT:
        torch.save(model.state_dict(), CHECKPOINT)
        print(f"RANDOM_INIT: untrained weights (init seed {INIT_SEED}) → {CHECKPOINT}")

    # ── Optional warm start: reload the best checkpoint of a previous run and
    # keep training. best_val_loss is seeded with the checkpoint's own val loss
    # so a worse first epoch cannot overwrite better weights already on disk.
    best_val_loss = float("inf")
    if RESUME and os.path.exists(CHECKPOINT):
        model.load_state_dict(
            torch.load(CHECKPOINT, map_location=device, weights_only=True)
        )
        val0 = held_out_obar(model, val_configs, device)
        best_val_loss = variational_loss(val0)[0].item()
        print(
            f"Resumed weights from {CHECKPOINT} — starting val Rayleigh loss "
            f"{best_val_loss:.4f} (optimizer/schedule start fresh)."
        )

    # ── Training loop. Minibatch over configs; each config's LT timeslices go
    # through the 3D network together so the temporal correlator can be formed.
    # Model selection is on VAL only (never test) so the reported test mass is
    # not biased low by the checkpoint choice.
    train_hist, val_hist = [], []
    epoch_bar = tqdm(range(0 if EVAL_ONLY else EPOCHS))
    epochs_no_improve = 0
    # Ctrl-C breaks cleanly out of training and falls through to the eval + plot
    # below, run on the best checkpoint so far — so an interrupted run still
    # produces the mass numbers and glueball_gelt.png, not just orphaned weights.
    # The best weights are already on disk (checkpointed every improvement), and
    # train_hist / val_hist survive because we break rather than raise.
    try:
        for epoch in epoch_bar:
            model.train()
            order = torch.randperm(train_configs.shape[0])
            run_loss, run_C0, run_R, nb = 0.0, 0.0, 0.0, 0
            # Inner bar over the config minibatches — visible intra-epoch progress
            # (each epoch is ~N_train/BATCH_CONFIGS steps). leave=False so it clears
            # when the epoch finishes and the outer epoch_bar stays put.
            batch_bar = tqdm(
                range(0, train_configs.shape[0], BATCH_CONFIGS),
                desc=f"epoch {epoch + 1}",
                leave=False,
            )
            skipped = 0
            for i in batch_bar:
                batch = train_configs[order[i : i + BATCH_CONFIGS]]
                optimizer.zero_grad()
                Obar = network_obar(model, batch, device)
                loss, C0, Rq = variational_loss(Obar)
                # Non-finite guard: one pathological batch must cost one skipped
                # step, not the run. A NaN/inf anywhere here makes
                # clip_grad_norm_'s total norm NaN, which rescales EVERY grad to
                # NaN and bricks the parameters permanently (the epoch-13 NaNs).
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                if not torch.isfinite(grad_norm):
                    skipped += 1
                    continue
                optimizer.step()
                run_loss += loss.item()
                run_C0 += C0.item()
                run_R += Rq.item()
                nb += 1
                batch_bar.set_postfix(loss=f"{loss.item():.4f}", C0=f"{C0.item():.2e}")
            scheduler.step()
            if skipped:
                epoch_bar.write(
                    f"  ⚠ epoch {epoch + 1}: skipped {skipped} non-finite "
                    f"batch(es) — loss/grad blew up there; investigate if frequent."
                )
            train_loss = run_loss / max(nb, 1)
            train_hist.append(train_loss)
            # Every batch skipped means nb = 0, and the postfix and the collapse
            # warning below both divide by it. Stop with the diagnosis rather
            # than a ZeroDivisionError three lines later: an epoch in which not
            # one batch was finite is not a run that can recover, and the two
            # causes are opposite ends of the same knob (the operator's scale at
            # init — C(0) far above the loss's dynamic range, or, as for the
            # authors' L-CNN at their own init_w, collapsed onto the floor so
            # the Rayleigh ratio divides by zero).
            if nb == 0:
                raise SystemExit(
                    f"epoch {epoch + 1}: every one of {skipped} batches was "
                    f"non-finite, so there is nothing to average. The usual "
                    f"cause is the operator's scale at initialisation — check "
                    f"C(0) with scripts/glueball_init_gate.py, which reports it "
                    f"per architecture, and move --lcnn-ref-init-w (or "
                    f"--init-scale for GELT) before training again."
                )

            # Validation Rayleigh (whole val set at once, minibatched forward) —
            # this is the model-selection signal, kept off the reported test set.
            val = held_out_obar(model, val_configs, device)
            val_loss, val_C0, val_R = variational_loss(val)
            val_loss = val_loss.item()
            val_hist.append(val_loss)
            # m = −log R; guard the log against a spurious R ≥ 1 (variational bound
            # violated on a finite sample) or R ≤ 0.
            val_m = float("nan")
            if 0.0 < val_R.item() < 1.0:
                val_m = -np.log(val_R.item())

            if not np.isfinite(val_loss):
                epoch_bar.write(
                    f"  ⚠ epoch {epoch + 1}: val loss is non-finite — no checkpoint "
                    f"can be saved this epoch; if this persists the run produces "
                    f"nothing (nan never improves best_val_loss)."
                )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), CHECKPOINT)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            epoch_bar.set_postfix(
                train=f"{train_loss:.4f}",
                val=f"{val_loss:.4f}",
                C0=f"{run_C0 / nb:.2e}",
                m=f"{val_m:.3f}",
            )
            if run_C0 / nb < 10 * EPS:
                epoch_bar.write(
                    f"  ⚠ epoch {epoch + 1}: C(0)={run_C0 / nb:.2e} near the floor — "
                    f"constant-operator collapse; check the loss guard."
                )
            if epochs_no_improve >= PATIENCE:
                epoch_bar.write(f"Early stopping after {epoch + 1} epochs.")
                break
    except KeyboardInterrupt:
        epoch_bar.write(
            "\nInterrupted — proceeding to evaluation + plot on the best "
            "checkpoint so far."
        )

    # ── Load best (lowest val loss) checkpoint for evaluation. If the run was
    # killed before a single epoch finished, there is no checkpoint yet.
    if not os.path.exists(CHECKPOINT):
        print(
            f"No checkpoint at {CHECKPOINT} (stopped before the first epoch "
            f"completed) — nothing to evaluate."
        )
        return
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    print(f"best val Rayleigh loss: {best_val_loss:.4f}")

    # ── Test effective-mass curves (blocked jackknife) on the UNTOUCHED test
    # split — the only numbers reported. GELT operator on test configs.
    gelt_obar = held_out_obar(model, test_configs, device).double()
    learned = None
    if N_STATES > 1:
        # The K outputs span a learned subspace; the operator every downstream
        # script compares is its ground-state member. Its vector is the GEVP's
        # at (t0, td) = (0, 1) — the pair the Ky Fan loss optimises — fitted on
        # the VALIDATION split, so on test it is a fixed operator exactly like a
        # K = 1 net's. The K test series and the validation fit go in the dump;
        # scripts/spectrum_readout.py reads the levels above the ground state.
        test_obars = gelt_obar.permute(2, 0, 1).contiguous()  # (K, N_test, Lt)
        val_obars = held_out_obar(model, val_configs, device).double().permute(2, 0, 1)
        lam_val, V_val = gevp_vectors(connected_correlator_matrix(val_obars), t0=0, td=1)
        gelt_obar = torch.einsum("kbt,k->bt", test_obars, V_val[:, 0])
        learned = {"obars": test_obars, "val_obars": val_obars.contiguous(),
                   "V_val": V_val, "lam_val": lam_val}
        print(f"{NET} K = {N_STATES} basis, validation Ritz values at Δ = 1 (t0 = 0): "
              + "  ".join(f"λ{n} = {lam_val[n].item():.4f} (−log {-np.log(lam_val[n].item()):.3f})"
                          if lam_val[n].item() > 0 else f"λ{n} = {lam_val[n].item():.4f}"
                          for n in range(len(lam_val))))
        spec_m, spec_e = blocked_jackknife_gevp_spectrum(test_obars, JACK_BLOCK, 0)
        print(f"{NET} learned spectrum, GEVP t0 = 0 on test (blocked jackknife), m_eff(Δ):")
        for lvl in range(spec_m.shape[1]):
            print(f"     level {lvl}: " + "   ".join(
                f"Δ={dlt}: {spec_m[dlt, lvl].item():.3f} ± {spec_e[dlt, lvl].item():.3f}"
                for dlt in range(1, min(5, spec_m.shape[0]))
                if bool(torch.isfinite(spec_m[dlt, lvl]))))
    _, _, R_final = rayleigh_loss(gelt_obar)
    m_rayleigh = -np.log(R_final.item()) if 0 < R_final.item() < 1 else float("nan")
    print(f"{NET} test Rayleigh mass  m·a_t = −log C(1)/C(0) = {m_rayleigh:.3f}")
    meff_gelt, err_gelt = blocked_jackknife_meff(gelt_obar, JACK_BLOCK)

    # Classical anchors on the SAME test configs: thin, single-smeared, and
    # the multi-level GEVP ground state (float64 for GEVP conditioning).
    print("Building classical smearing basis on test configs …")
    Obar_basis = smearing_operator_basis(
        test_configs, gaugegroup, GEVP_LEVELS, alpha=SMEAR_ALPHA, progress=True
    ).double()
    # Persist the test-split operator time series for offline analysis: the
    # cosh-fit / ground-state-overlap study (scripts/fit_glueball_overlap.py)
    # re-tunes fit windows and figures on these tiny (B, Nt) arrays without
    # another GPU eval pass. Same stem as the checkpoint, so smear-level
    # variants never overwrite each other's dumps.
    obar_dump = CHECKPOINT.replace(".pth", "_test_obars.pt")
    os.makedirs("datasets", exist_ok=True)
    blob = {
        "gelt_obar": gelt_obar,
        "Obar_basis": Obar_basis,
        "meta": {
            "L": L,
            "Lt": LT,
            "beta": BETA,
            "xi": XI,
            "gevp_levels": list(GEVP_LEVELS),
            "gevp_t0": GEVP_T0,
            "jack_block": JACK_BLOCK,
            "input_smear_levels": list(INPUT_SMEAR_LEVELS),
            "checkpoint": CHECKPOINT,
            "best_val_loss": best_val_loss,
            # The whole val curve, not just its minimum. Reading a sweep
            # needs to know whether the horizon was the binding constraint
            # (notes/m1_probe.md §8), and a single best value cannot say —
            # nor can it see a run that learns, blows up and settles back.
            # scripts/glueball_sweep_read.py prefers this over the log.
            "val_hist": list(val_hist),
            "ensemble_seed": ENSEMBLE_SEED,
            "init_seed": INIT_SEED,
            "d_model": D_MODEL,
            "d_qkv": D_QKV,
            "alpha_mode": ALPHA_MODE,
            "static_kernel": STATIC_KERNEL,
            "prenorm": PRENORM,
            "random_init": RANDOM_INIT,
            # The architecture that produced gelt_obar. The key name stays
            # `gelt_obar` whatever ARCH is: every offline consumer
            # (fit_glueball_overlap, su2_fair_fight, operator_decomposition,
            # input_architecture_curve) reads it, and they compare *a single
            # learned operator* against the classical span — which is what
            # an L-CNN dump is too. `arch` is how a reader tells them apart.
            "arch": ARCH,
            "lcnn_geometry": (
                None
                if not IS_LCNN
                else {"K": LCNN_K, "channels": LCNN_REF_CHANNELS,
                      "init_scale": LCNN_INIT_SCALE,
                      "init_w": LCNN_REF_INIT_W,
                      "use_act": LCNN_REF_ACT, "head": LCNN_REF_HEAD}
                if ARCH == "lcnn_ref"
                else {"K": LCNN_K, "c_hidden": LCNN_C_HIDDEN,
                      "n_layers": LCNN_LAYERS, "init_scale": LCNN_INIT_SCALE}
            ),
            "lr": LR,
            # K of the variational basis (1 = the single-operator net) and
            # the run a GLUEBALL_WARM_FROM start took its weights from.
            "n_states": N_STATES,
            "warm_from": WARM_FROM or None,
            # whether the readout was rescaled to C(0) = target at the start
            # (per output for K > 1): it changes the start, never the class
            "calibrate_c0": CALIBRATE_C0,
            "calibrate_target": CALIBRATE_TARGET if CALIBRATE_C0 else None,
        },
    }
    if learned is not None:
        # The K-state basis: its K test series in the Obar_basis layout, the
        # validation series the projection was fitted on, and that fit —
        # gelt_obar above is Σ_k V_val[k, 0]·gelt_obars[k].
        blob["gelt_obars"] = learned["obars"]
        blob["val_obars"] = learned["val_obars"]
        blob["learned_gevp"] = {"t0": 0, "td": 1, "split": "val",
                                "V": learned["V_val"], "lams": learned["lam_val"]}
    torch.save(blob, obar_dump)
    print(f"Saved test Ō arrays → {obar_dump}")

    obar_thin, obar_sm = Obar_basis[0], Obar_basis[-1]
    meff_thin, err_thin = blocked_jackknife_meff(obar_thin, JACK_BLOCK)
    meff_sm, err_sm = blocked_jackknife_meff(obar_sm, JACK_BLOCK)
    meff_gevp, err_gevp = blocked_jackknife_gevp_meff(Obar_basis, JACK_BLOCK, GEVP_T0)

    # Report the anchor at several Δ (audit "Moderate": the Δ=1/Δ=2 plateau is a
    # 2-point descent — confirm with Δ=3–4 points).
    print("Classical GEVP ground state (blocked jackknife, test):")
    for dlt in range(GEVP_T0, min(GEVP_T0 + 4, len(meff_gevp))):
        if bool(torch.isfinite(meff_gevp[dlt])):
            print(
                f"     m_eff(Δ={dlt}):  m·a_t = {meff_gevp[dlt].item():.3f} "
                f"± {err_gevp[dlt].item():.3f}"
            )
    print(f"{NET} learned operator (blocked jackknife, test):")
    for dlt in range(1, min(4, len(meff_gelt))):
        if bool(torch.isfinite(meff_gelt[dlt])):
            print(
                f"     m_eff(Δ={dlt}):  m·a_t = {meff_gelt[dlt].item():.3f} "
                f"± {err_gelt[dlt].item():.3f}"
            )

    # ── GELT ↔ classical-ladder diagnostics (Run 4 next steps) ─────────────────
    # (a) Where does the learned operator sit on the smearing ladder? Pearson
    # correlation of the VEV-subtracted Ō fluctuations on test: tracking APE×k
    # means GELT carries ~k smearing steps' worth of staple content.
    d_g = gelt_obar - gelt_obar.mean()
    print(f"corr({NET}, APE level) of Ō fluctuations on test:")
    for k, lvl in enumerate(GEVP_LEVELS):
        d_c = Obar_basis[k] - Obar_basis[k].mean()
        r = (d_g * d_c).mean() / (d_g.pow(2).mean() * d_c.pow(2).mean()).sqrt()
        print(f"     APE×{lvl}:  r = {r.item():+.3f}")

    # (b) GELT as an extra GEVP operator: the learned operator need not beat the
    # classical basis alone — if it carries overlap the smearing ladder lacks,
    # the enlarged GEVP plateaus lower/earlier than the classical one (the
    # "learned basis" win). Per-operator scale doesn't matter (the GEVP is
    # scale-invariant operator by operator); near-collinearity with a smearing
    # level is handled by the eigenvalue floor in gevp_eigenvalues.
    basis_plus = torch.cat([Obar_basis, gelt_obar.unsqueeze(0)], dim=0)
    meff_gevp_plus, err_gevp_plus = blocked_jackknife_gevp_meff(
        basis_plus, JACK_BLOCK, GEVP_T0
    )
    print(f"GEVP ground state, basis = classical + {NET} (blocked jackknife, test):")
    for dlt in range(GEVP_T0, min(GEVP_T0 + 4, len(meff_gevp_plus))):
        if bool(torch.isfinite(meff_gevp_plus[dlt])):
            print(
                f"     m_eff(Δ={dlt}):  m·a_t = {meff_gevp_plus[dlt].item():.3f} "
                f"± {err_gevp_plus[dlt].item():.3f}"
            )

    # (c) Significance of the GELT-vs-GEVP comparison: jackknife the
    # *difference* on the shared configs (see blocked_jackknife_meff_diff) —
    # negative = GELT below the GEVP (less contamination) at that Δ.
    dmean, derr = blocked_jackknife_meff_diff(
        gelt_obar, Obar_basis, JACK_BLOCK, GEVP_T0
    )
    print(f"m_eff({NET}) − m_eff(GEVP), blocked jackknife of the difference (test):")
    for dlt in range(GEVP_T0, min(GEVP_T0 + 4, len(dmean))):
        if bool(torch.isfinite(dmean[dlt])):
            sig = abs(dmean[dlt].item()) / max(derr[dlt].item(), 1e-12)
            print(
                f"     Δ={dlt}:  {dmean[dlt].item():+.3f} ± {derr[dlt].item():.3f} "
                f"({sig:.1f}σ)"
            )

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # (0) training curves
    loss_lab = "−mean[" + ", ".join(f"C({d})/C(0)" for d in LOSS_DELTAS) + "]"
    if N_STATES > 1:
        loss_lab = "−(1/K)·mean[" + ", ".join(f"Tr C(0)⁻¹C({d})" for d in LOSS_DELTAS) + "]"
    ax[0].plot(train_hist, label=f"train  {loss_lab}")
    ax[0].plot(val_hist, label=f"val  {loss_lab}")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("Rayleigh loss")
    ax[0].set_title(f"Rayleigh training (loss = {loss_lab}; each ratio → e^(−m·Δ))")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    # (1) test m_eff(Δ): GELT vs thin/smeared/GEVP, blocked-jackknife bands.
    def _plot(meff, err, lab, col, fmt):
        m, e = meff.numpy(), err.numpy()
        dd = np.arange(len(m))
        ok = np.isfinite(m) & np.isfinite(e) & (dd >= 1)
        ax[1].errorbar(
            dd[ok], m[ok], yerr=e[ok], fmt=fmt, capsize=3, color=col, label=lab,
            alpha=0.85,
        )

    _plot(meff_thin, err_thin, "thin (classical)", "C0", "o-")
    _plot(meff_sm, err_sm, f"smeared ×{GEVP_LEVELS[-1]} (classical)", "C1", "s-")
    # GEVP ground state — only Δ ≥ t0 (per-Δ eigenvalue ordering valid there).
    mg, eg = meff_gevp.numpy(), err_gevp.numpy()
    dd = np.arange(len(mg))
    ok = np.isfinite(mg) & np.isfinite(eg) & (dd >= GEVP_T0)
    ax[1].errorbar(
        dd[ok], mg[ok], yerr=eg[ok], fmt="D-", capsize=3, color="C3", lw=2,
        label=f"classical GEVP ground (levels {GEVP_LEVELS})",
    )
    _plot(meff_gelt, err_gelt, f"{NET} (learned)", "C2", "^-")
    # The K-state basis's levels above the ground state (GEVP t0 = 0 on test).
    if learned is not None:
        for lvl in range(1, spec_m.shape[1]):
            _plot(spec_m[:, lvl], spec_e[:, lvl], f"{NET} learned level {lvl}",
                  f"C{4 + lvl}", "x--")
    # Enlarged (classical + GELT) GEVP ground state — same Δ ≥ t0 rule.
    mgp, egp = meff_gevp_plus.numpy(), err_gevp_plus.numpy()
    okp = np.isfinite(mgp) & np.isfinite(egp) & (dd >= GEVP_T0)
    ax[1].errorbar(
        dd[okp], mgp[okp], yerr=egp[okp], fmt="v-", capsize=3, color="C4",
        label=f"GEVP + {NET} (enlarged basis)", alpha=0.85,
    )
    ax[1].axhline(0.33, color="k", ls="--", alpha=0.6, label="anchor m·a_t ≈ 0.33")
    ax[1].set_xlabel("Δ (temporal slices)")
    ax[1].set_ylabel("m_eff(Δ) = m·a_t")
    ax[1].set_title(
        "Test m_eff: learned vs hand-built operators\n"
        f"(win = {NET} plateaus ≤ and earlier in Δ than the GEVP)"
    )
    ax[1].set_xlim(0, LT // 2)
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"{NET} variational 0⁺⁺ glueball — SU(2) L={L} Lt={LT} β={BETA} ξ={XI} "
        f"N_test={test_configs.shape[0]}  ({_geometry_label()}, "
        f"in-smear {list(INPUT_SMEAR_LEVELS)})",
        fontsize=13,
    )
    fig.tight_layout()
    out = f"results/glueball/glueball_{ARCH}" + RUN_TAG + ".png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
