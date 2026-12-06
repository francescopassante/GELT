"""Shared spine of the 1+1D Wilson-loop reproduction (PRL 128, 032003, Fig. 3).

Everything that must not drift between the data generator, the trainer and the
figure lives here: the beta ladder, the loop definitions, the architecture table
transcribed from the Supplemental Material, the dataset loader and the two MSE
conventions. The two attention scripts in this repo share one estimator by
import for exactly this reason; the same discipline applies to a comparison
whose headline numbers are four MSEs.

**Scope: the L-CNN half of Fig. 3, plus GELT and CNN arms on the same problem.**
The Letter's panels also
carry a baseline CNN, and this does not reproduce it --- that comparison is not
what the arm in this repo needs to stand on, and their baseline sweep is 2 680
models across 264 architectures and four activation functions. The four
``PAPER_MSE_LCNN`` values are the target; the CNN's are quoted in
``notes/wilson_regression_1p1d.md`` §1 (and ``PAPER_MSE_CNN``) for scale and are
not reproduced here.

``WR_ARCH=gelt`` runs this repo's own architecture on the identical problem ---
same ensemble, same splits, same label, same loss, same optimiser --- at a
matched real-parameter budget. That is not part of the reproduction and is not
compared against the paper's number as a reproduction of it; it is the question
"can the attention block do what the L-CB does here, at the same cost", which
the four closed attempts in ``notes/where_attention_can_win.md`` never asked on
a supervised per-site target of this size. See §10 of the design record.

``WR_ARCH=cnn`` is a non-equivariant baseline on the same problem --- this
repo's ``LatticeCNN``, not the Letter's CNN sweep, fed the raw real and
imaginary components of the links *and* the plaquettes (the information GELT
and the L-CNN get, in a form that is not gauge covariant). It exists for the
GELT-vs-CNN reading on W(2x2), W(3x3), W(4x4), the SU(2) version of main.tex's
validation figure. ``PAPER_MSE_CNN`` is printed next to it for scale only: the
Letter's CNNs end in a global average pool and were trained on the averaged
label, this one is per-site.

**The coupling is a shortcut on this dataset.** The labels span a beta ladder,
so a large part of their variance is the beta dependence of <W>, which any
network that can estimate the local mean plaquette --- a linear function of the
CNN's input channels --- can harvest without ever forming a loop.
``r2_within_beta`` removes it: 1 - MSE / Var(y | beta), which is 0 for the
predictor that knows the coupling and nothing else. It is the reading that says
whether a per-site loop was actually computed.

**The two MSEs.** The Letter's Fig. 3 plots one point per test configuration,
not one per lattice site: their ``LCNN.mse(global_average=True)`` averages the
per-site predictions over the lattice and compares against the lattice-averaged
label, because the baseline CNNs they plot alongside end in a global average
pool and can only produce one number per configuration. So the number to quote
against ``2.2e-11 / 2.1e-9 / 1.1e-8 / 1.4e-7`` is the **lattice-averaged** MSE.
``mse_site`` is reported alongside because it is the loss actually minimised and
because an architecture can be right on average and wrong site by site --- the
averaged MSE alone cannot tell those apart, and on an 8 x 8 lattice it is 64
times more forgiving.

**Architectures.** ``LCNN_ARCHS`` is SM Table V verbatim, in the table's own
``L-CB(k, n_in, n_out)`` notation, not paraphrased into a different
parametrisation, so a reader can check it against the PDF line by line. ``k`` is
*their* kernel-size convention (range ``[0, k-1]`` per axis, positive shifts
only); :class:`gelt.lcnn_reference.LCNNRef` takes ``K = k - 1``.
"""

import os
import sys

import torch

# ── Config plumbing (the probe_common discipline: no silently ignored flag) ──
_QUERIED = set()


def _flag_for(name):
    flag = f"--{name.lower().removeprefix('wr_').replace('_', '-')}="
    _QUERIED.add(flag)
    return flag


def cfg(name, default=None):
    """``--name=value``, else ``$NAME``, else ``default`` (type of ``default``)."""
    flag = _flag_for(name)
    raw = None
    for a in sys.argv[1:]:
        if a.startswith(flag):
            raw = a.split("=", 1)[1]
            break
    if raw is None:
        raw = os.environ.get(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw not in ("0", "false", "False", "")
    return raw


def validate_argv(*also):
    """Refuse an unrecognised ``--name=value``.

    Same reason as ``scripts/probe_common.validate_argv``: a misspelled flag
    that is ignored in silence makes a run report its defaults while its command
    line claims otherwise, and the command line is what ends up in the log.
    """
    known = set(_QUERIED) | {_flag_for(n) for n in also}
    unknown = [a for a in sys.argv[1:]
               if a.startswith("--") and "=" in a
               and not any(a.startswith(k) for k in known)]
    if unknown:
        raise SystemExit("unrecognised option(s): " + ", ".join(unknown)
                         + "\nknown: " + ", ".join(sorted(known)))


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ``WR_DATA_DIR`` exists so a smoke set (a short chain, a couple of couplings)
# can be written somewhere the production set is not, rather than over it.
DATA_DIR = cfg("WR_DATA_DIR", os.path.join(REPO, "datasets", "wilson1p1d"))
DUMP_DIR = cfg("WR_DUMP_DIR", os.path.join(REPO, "dumps"))
RESULT_DIR = os.path.join(REPO, "results", "wilson_regression")

# Eq. (12): W^(m x n)_{x,01}. Keys are the artifact names, values are (m, n).
LOOPS = {"W11": (1, 1), "W12": (1, 2), "W22": (2, 2), "W33": (3, 3),
         "W44": (4, 4)}
# W(3x3) is not in the Letter; it is here for the GELT-vs-CNN scan
# (W22 / W33 / W44). Datasets written before it existed do not store the label,
# and ``load_split`` computes it from the float64 links instead.

# Fig. 3's L-CNN MSEs (lattice-averaged), in the Letter's own printing. These
# are the pre-registered targets of the reproduction, not a fit.
PAPER_MSE_LCNN = {"W11": 2.2e-11, "W12": 2.1e-9, "W22": 1.1e-8, "W44": 1.4e-7}
# Fig. 3's baseline-CNN MSEs, same convention. For scale next to the CNN arm,
# never a target: their CNNs are a 2 680-model sweep with a global average pool.
PAPER_MSE_CNN = {"W11": 1.0e-9, "W12": 2.0e-3, "W22": 4.0e-3, "W44": 4.2e-3}

# ── SM Table V: the L-CNN architectures in 1+1D ──────────────────────────────
# Each entry is the stack of L-CB(k, n_in, n_out) layers; Trace and the single
# per-site Linear(2 * n_out, 1) are implied and are added by the builder.
LCNN_ARCHS = {
    ("W11", "small"):  [(1, 1, 1)],
    ("W12", "small"):  [(2, 1, 2)],
    ("W12", "medium"): [(3, 1, 4)],
    ("W12", "large"):  [(4, 1, 8)],
    ("W22", "small"):  [(2, 1, 2), (2, 2, 2)],
    ("W22", "medium"): [(3, 1, 4), (3, 4, 4)],
    ("W22", "large"):  [(4, 1, 8), (4, 8, 8)],
    ("W44", "small"):  [(2, 1, 2), (2, 2, 2), (3, 2, 2), (3, 2, 2)],
    ("W44", "medium"): [(3, 1, 4), (3, 4, 4), (4, 4, 4), (4, 4, 4)],
    ("W44", "large"):  [(4, 1, 8), (4, 8, 8), (4, 8, 8), (4, 8, 8)],
}
# SM Table V's own N_param column. The builder checks against it, because a
# silently wider network is the one way this reproduction could "succeed"
# without reproducing anything.
LCNN_NPARAM = {
    ("W11", "small"): 12, ("W12", "small"): 35, ("W12", "medium"): 117,
    ("W12", "large"): 329, ("W22", "small"): 125, ("W22", "medium"): 1305,
    ("W22", "large"): 13521, ("W44", "small"): 465, ("W44", "medium"): 4833,
    ("W44", "large"): 39905,
}

# ── The GELT arm ─────────────────────────────────────────────────────────────
# Not from any table: this repo's architecture, sized against Table V's largest
# network for the same loop. Every choice below is recorded in
# ``notes/wilson_regression_1p1d.md`` §10; the load-bearing ones are
#
#   layers = 4   the L-CNN's own depth rule, n = ceil(log2(N^2)) = 4 for a 4x4
#                loop. GELT's value path is matrix-bilinear for exactly this
#                reason, so the loop-doubling count transfers unchanged.
#   R = 3        their L-CB(4, .) reaches 3 hops per axis per layer; GELT's
#                L1-ball of radius 3 is a strict superset of that in the
#                positive quadrant -- it also carries (2,1) and (1,2), which a
#                single-axis chain cannot -- so the reach is matched, not
#                widened, and the difference is the non-axis-aligned content.
#   d_qkv = 8    RoPE assigns pair p to axis p % D, so d_qkv >= 2D = 4 is
#                required in 2D (CLAUDE.md caveat 2); 8 covers both axes twice,
#                at two frequencies.
#
# The width is then whatever lands on Table V's parameter count: 39 569 real
# degrees of freedom against the L-CNN's 39 905, 0.8% apart. A complex
# parameter counts as two reals, the convention ``tests/test_lcnn.py`` already
# uses for the matched-parameter checks.
GELT_ARCHS = {
    ("W44", "matched"): dict(R=3, layers=4, d_model=32, nhead=2, d_qkv=8,
                             mlp_hidden=32),
    # Smaller siblings, for a width scan that does not need a new ensemble.
    ("W44", "small"):   dict(R=3, layers=4, d_model=8, nhead=1, d_qkv=8,
                             mlp_hidden=16),
    ("W22", "matched"): dict(R=3, layers=2, d_model=32, nhead=2, d_qkv=8,
                             mlp_hidden=32),
    # 9 plaquettes need four bilinear doublings, like 16: W(4x4)'s network.
    ("W33", "matched"): dict(R=3, layers=4, d_model=32, nhead=2, d_qkv=8,
                             mlp_hidden=32),
    # GELT-2 (2026-12-05; notes/thesis_record.md §5.7, P14): the matched W(4x4)
    # network with a static signed kernel κ[h, c, offset] under the softmax
    # and/or a covariant pre-norm (gelt/blocks.py, GEMHSA docstring). The width
    # is re-matched to Table V's 39 905, never below the L-CNN by more than the
    # original 0.8%:
    #   v2     both options, d_model 31  -> 40 075 real DOFs (+0.4%)
    #   v2_sk  κ only,       d_model 31  -> 39 951 (+0.1%)
    #   v2_pn  pre-norm only, d_model 32 -> 39 697 (-0.5%)
    # The two singletons attribute whatever v2 does. The figure never picks a
    # v2 size as GELT's "best" unless asked (--size=v2).
    # Run 2026-12-06 (record §11 P14 stage 1): κ widens the gap (+2.07 dex vs
    # +1.21), the norm alone is free (+1.03).
    ("W44", "v2"):      dict(R=3, layers=4, d_model=31, nhead=2, d_qkv=8,
                             mlp_hidden=32, static_kernel=True, prenorm=True),
    ("W44", "v2_sk"):   dict(R=3, layers=4, d_model=31, nhead=2, d_qkv=8,
                             mlp_hidden=32, static_kernel=True),
    ("W44", "v2_pn"):   dict(R=3, layers=4, d_model=32, nhead=2, d_qkv=8,
                             mlp_hidden=32, prenorm=True),
}

# ── The CNN arm ──────────────────────────────────────────────────────────────
# Loop-independent: five 3x3 circular convolutions reach +-5 sites per axis,
# and W(4x4) at x reads links up to 4 sites away, so every loop here is inside
# the receptive field with one layer of slack; the per-site 1x1 head adds none.
#   matched  40 055 parameters, against GELT's 39 569 on W(3x3)/W(4x4) and
#            20 873 on W(2x2) -- the CNN is never the smaller network.
#   large    523 377, the ~500k of main.tex's validation figure.
CNN_ARCHS = {
    "matched": dict(hidden=[30] * 5, kernel=3, fc_hidden=32),
    "large":   dict(hidden=[104] * 6, kernel=3, fc_hidden=128),
}
# INIT_SCALE is the repo's own value (train_glueball.py, train_gelt.py both use
# 10.0 with qk_init_scale 1.0) and is gated at this geometry by
# ``scripts/wilson_regression_init_gate.py`` rather than carried over on trust:
# the field through an attention stack is geometry-dependent and a value
# measured at D = 3, L = 12 is not a measurement at D = 2, L = 8.
GELT_INIT_SCALE = 10.0
GELT_QK_INIT_SCALE = 1.0
# Measured, 2026-09-23 (notes/wilson_regression_1p1d.md SS 10), not carried over.
# GELT's head is zero-initialised, so the gradient reaches the attention only
# once the head has moved, and train_gelt.py's reasoning is that a higher rate
# gets past that stall -- its value is 3e-3. On this task 3e-3 is the value that
# *never* gets past it (flat at var(y) for ten epochs) and 1e-2 diverges, while
# 1e-3 escapes at epoch 6 and falls two orders in four. The mechanism is
# probably Adam rather than the cascade: with fc2 = 0 the upstream gradients are
# ~0, so v ~ 0 and the effective step lr/(sqrt(v)+eps) is enormous.
# Leaving 3e-3 here would hand anyone running this arm a model stuck at the
# constant predictor, so the default is the measured value.
# It is also the Letter's own rate for W(4x4), so both arms run at the same one.
GELT_LR = 1e-3

# ── SM SS VI.A / Table V caption: training hyper-parameters ─────────────────
# "Models for W(1x1) and W(1x2) are trained for a maximum of 20 epochs with a
#  batch size of 50 and early stopping (patience value 5). The learning rate was
#  set to 3e-3. Models for W(2x2) and W(4x4) are trained for a maximum of 100
#  epochs using a batch size of 50, early stopping (patience value 25) and a
#  learning rate of 1e-3."  AdamW, zero weight decay, for all models.
TRAIN_HP = {
    "W11": dict(lr=3e-3, epochs=20, patience=5),
    "W12": dict(lr=3e-3, epochs=20, patience=5),
    "W22": dict(lr=1e-3, epochs=100, patience=25),
    # Not in the Letter: W(3x3) takes the recipe of the two loops around it.
    "W33": dict(lr=1e-3, epochs=100, patience=25),
    "W44": dict(lr=1e-3, epochs=100, patience=25),
}
BATCH_SIZE = 50


def pick_device(requested=None):
    """cuda -> cpu, the repo's order minus MPS.

    MPS is skipped deliberately rather than by omission: the reference layers
    are complex throughout and ``torch.view_as_complex`` / complex ``einsum``
    on Metal are incomplete, so an MPS run fails deep inside vendored code with
    an error that says nothing about why.
    """
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def beta_ladder(b_min=0.1, b_max=6.0, n=11):
    """The coupling grid. See ``wilson_regression_data.py`` on why ``n = 11``."""
    return torch.linspace(float(b_min), float(b_max), int(n), dtype=torch.float64)


# ── Datasets ─────────────────────────────────────────────────────────────────

def load_split(split, L=8, target="W11", dtype=torch.complex64):
    """``(U, W, y, beta, meta)`` for one split, cast to the training dtype.

    Stored in complex128 / float64 (see the generator's docstring on why the
    label precision matters); the network runs in float32, so the cast happens
    here and in one place.
    """
    path = os.path.join(DATA_DIR, f"{split}_L{L}.pt")
    if not os.path.exists(path):
        raise SystemExit(
            f"missing dataset {path}. Generate it first:\n"
            f"    python scripts/wilson_regression_data.py"
        )
    d = torch.load(path, map_location="cpu", weights_only=False)
    if target not in d["labels"] and target in LOOPS:
        # A loop added to LOOPS after the set was written (W33). The links are
        # stored in complex128, so this is the label the generator would have
        # written, to the same precision.
        from gelt.lattice import SU, rectangular_wilson_loop
        m, n = LOOPS[target]
        d["labels"][target] = rectangular_wilson_loop(
            d["U"].to(torch.complex128), SU(2), R=m, T=n, mu=0, nu=1)
    if target not in d["labels"]:
        raise SystemExit(f"{path} has no label {target!r}; has "
                         f"{sorted(d['labels'])}")
    real = torch.float64 if dtype == torch.complex128 else torch.float32
    return (d["U"].to(dtype), d["W"].to(dtype),
            d["labels"][target].to(real), d["beta"].to(real), d["meta"])


def mse_pair(pred, true):
    """``(mse_site, mse_avg)`` for per-site tensors ``(B, *Lam)``.

    ``mse_avg`` is Fig. 3's convention -- both sides averaged over the lattice
    first. See the module docstring.
    """
    site = ((pred - true) ** 2).mean().item()
    dims = tuple(range(1, pred.ndim))
    avg = ((pred.mean(dim=dims) - true.mean(dim=dims)) ** 2).mean().item()
    return site, avg


def r2_pair(pred, true):
    """``(r2_site, r2_avg)``: ``1 - MSE / Var(label)``, in both conventions.

    An MSE alone says nothing about whether a task was solved -- it is in the
    label's units squared, and for these loops those units change by an order of
    magnitude between W(1x1) and W(4x4). R^2 is what the rest of this repo reads
    (the M1 probe, the vortex study) and it is what separates "one arm is 16x
    the other" from "both arms are at 0.99998": the same two numbers say both,
    and only one of them is the thing a reader wants first.
    """
    dims = tuple(range(1, pred.ndim))
    site, avg = mse_pair(pred, true)
    var_site = true.var(unbiased=False).item()
    var_avg = true.mean(dim=dims).var(unbiased=False).item()
    return (1.0 - site / max(var_site, 1e-300),
            1.0 - avg / max(var_avg, 1e-300))


def r2_within_beta(pred, true, beta):
    """Per-site ``1 - MSE / Var(y | beta)``: R^2 with the coupling taken out.

    The denominator is the label's variance around its own per-coupling mean,
    so the predictor that knows beta and nothing else scores 0 and a model that
    computes the loop scores ~1. See the module docstring on why this dataset
    needs it: the plain R^2 credits the beta dependence of <W> to whoever can
    read the mean plaquette.
    """
    resid = torch.zeros_like(true)
    for b in torch.unique(beta):
        sel = beta == b
        resid[sel] = true[sel] - true[sel].mean()
    var_w = (resid ** 2).mean().item()
    site, _ = mse_pair(pred, true)
    return 1.0 - site / max(var_w, 1e-300)


# ── The model ────────────────────────────────────────────────────────────────

def lcnn_dof_count(layers, conv_impl="ref", D=2):
    """Parameter count of a Table V stack, per L-CB parametrisation.

    ``"exact"`` is the table's own number; ``"ref"`` is the vendored class,
    which carries one extra transported slot per layer (see
    :mod:`gelt.lcnn_exact`). Both include the trailing ``Linear(2 n_out, 1)``.
    """
    total = 0
    for k, n_in, n_out in layers:
        shifts = D * (k - 1)                    # positive shifts only
        slots = max(1, shifts) if conv_impl == "exact" else 1 + shifts
        total += n_out * (2 * n_in + 1) * (2 * n_in * slots + 1)
    return total + 2 * layers[-1][2] + 1


def real_dofs(model):
    """Parameter count in real degrees of freedom (a complex weight is two).

    The convention ``tests/test_lcnn.py`` already uses for matched-parameter
    checks, and the only one under which the two arms here are comparable: the
    reference L-CB's weights are real tensors cast to complex at use, GELT's
    are complex.
    """
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


def build_gelt(target, size, L, init_scale=None, qk_init_scale=None,
               mlp_zero_init=True):
    """This repo's architecture on the same problem. See ``GELT_ARCHS``.

    ``mlp_zero_init`` is a knob and not a constant because it is the one choice
    here with a known cost. Zero-initialising the head makes the untrained model
    the constant predictor at the target mean, which is the clean baseline
    ``train_gelt.py`` wants; it also means the gradient reaches the attention
    only once the head has moved (the fc2 -> fc1 -> Q/K/V cascade), and that
    stall is exactly what looks like "GELT cannot do this task" if the epoch
    budget is short. The L-CNN arm it is being compared against has a
    standard-init Linear head and no such stall, so which setting is the fair
    one is a measurement, not a preference -- ``WR_PARTS=gelt-sweep`` makes it.
    """
    from gelt.blocks import GELT
    from gelt.lattice import SU

    key = (target, size)
    if key not in GELT_ARCHS:
        raise SystemExit(f"no GELT architecture for {key}; have "
                         f"{sorted(GELT_ARCHS)}")
    spec = dict(GELT_ARCHS[key])
    model = GELT(
        SU(2), L=L, D=2, R=spec["R"],
        nhead=spec["nhead"], gemhsa_layers=spec["layers"], d_qkv=spec["d_qkv"],
        d_model=spec["d_model"], mlp_hidden=spec["mlp_hidden"], mlp_out=1,
        in_channels=1,                          # 1+1D: one plaquette channel
        reduction="none",                       # per-site output
        gate="softplus",
        dtype=torch.complex64,
        init_scale=GELT_INIT_SCALE if init_scale is None else init_scale,
        qk_init_scale=(GELT_QK_INIT_SCALE if qk_init_scale is None
                       else qk_init_scale),
        mlp_zero_init=mlp_zero_init,
        # The GELT-2 options (gelt/blocks.py GEMHSA docstring); absent from
        # every pre-2026-12-05 entry, so those build exactly as before.
        static_kernel=spec.get("static_kernel", False),
        prenorm=spec.get("prenorm", False),
    )
    return model, real_dofs(model), spec


def build_transport(U, R, chunk=512, device=None, progress=True, mode="average"):
    """``T`` for every configuration, in chunks.

    ``mode`` is :func:`gelt.lattice.build_transport_average`'s: ``"average"`` is
    the architecture (shortest-path-averaged over the L1-ball), ``"single"`` is
    one canonical path. The A/B is the one the three-seed result points at and
    ``gelt/data.py`` anticipated in its own docstring -- "useful for A/B testing
    whether path averaging dilutes a specific-path target like a rectangular
    Wilson loop". A 4x4 Wilson loop *is* a specific path; averaging the
    transport over all shortest paths averages over products that are not the
    one being asked for.

    ``GELT.forward(W, T)`` wants the shortest-path-averaged transport over the
    signed L1-ball, which is a function of the links alone, so it is built once
    per split rather than once per optimiser step. At R = 3 in 2D that is 24
    offsets, i.e. ~0.5 GB in complex64 for the training split -- large enough to
    be worth building in chunks, small enough to keep resident.
    """
    from gelt.lattice import SU, build_transport_average

    outs = []
    for i in range(0, U.shape[0], chunk):
        u = U[i:i + chunk]
        if device is not None:
            u = u.to(device)
        outs.append(build_transport_average(u, R=R, gaugegroup=SU(2),
                                            mode=mode).cpu())
        if progress:
            print(f"    transport {min(i + chunk, U.shape[0])}/{U.shape[0]}",
                  flush=True)
    return torch.cat(outs)


def build_lcnn(target, size, L, conv_impl="ref", init_w=1.0, check_nparam=True):
    """SM Table V's network, built through :class:`gelt.lcnn_reference.LCNNRef`.

    ``conv_impl="ref"`` is the vendored ``LConvBilin`` as published;
    ``"exact"`` is :mod:`gelt.lcnn_exact`, whose parameter count matches the
    table. ``check_nparam`` refuses a build whose count is neither -- which is
    what a wrong ``symmetric``, ``head_hidden`` or ``in_channels`` would
    silently look like.
    """
    from gelt.lattice import SU
    from gelt.lcnn_reference import LCNNRef

    key = (target, size)
    if key not in LCNN_ARCHS:
        raise SystemExit(f"no Table V architecture for {key}; have "
                         f"{sorted(LCNN_ARCHS)}")
    layers = LCNN_ARCHS[key]
    model = LCNNRef(
        SU(2), L=L, D=2,
        K=[k - 1 for k, _, _ in layers],       # their kernel_size is our K + 1
        c_hidden=[n_out for _, _, n_out in layers],
        n_layers=len(layers),
        in_channels=1,                          # 1+1D: one plaquette channel
        reduction="none",                       # per-site output, no lattice avg
        head_hidden=0,                          # their head: one Linear per site
        symmetric=False,                        # SM SS III: positive shifts only
        use_act=False,                          # no L-Act anywhere in the Letter
        init_w=init_w,
        conv_impl=conv_impl,
        dtype=torch.complex64,
    )
    n = sum(p.numel() for p in model.parameters())
    expected = lcnn_dof_count(layers, conv_impl)
    if check_nparam and n != expected:
        raise SystemExit(
            f"{key} built with {n} parameters, expected {expected} for "
            f"conv_impl={conv_impl!r} (Table V: {LCNN_NPARAM[key]})"
        )
    return model, n


class CNNArm(torch.nn.Module):
    """``LatticeCNN`` behind the ``model(W, U)`` signature the other arms share.

    The input is ``flatten_color`` of the links and of the plaquettes, real and
    imaginary parts as separate channels: 2 * (D + 1) * nc^2 = 24 in 1+1D SU(2).
    Both are gauge covariant, not invariant, so the CNN sees the loop's
    ingredients buried under the gauge "noise" main.tex describes.
    """

    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn

    def forward(self, W, U):
        from gelt.data import flatten_color
        return self.cnn(torch.cat([flatten_color(U), flatten_color(W)], dim=1))


def build_cnn(size, L, D=2, nc=2):
    """The non-equivariant arm. See ``CNN_ARCHS``."""
    from gelt.cnn_baseline import LatticeCNN

    if size not in CNN_ARCHS:
        raise SystemExit(f"no CNN architecture {size!r}; have "
                         f"{sorted(CNN_ARCHS)}")
    spec = dict(CNN_ARCHS[size])
    cnn = LatticeCNN(L, D, in_channels=2 * (D + 1) * nc * nc,
                     hidden_channels=spec["hidden"],
                     kernel_size=spec["kernel"], fc_hidden=spec["fc_hidden"],
                     reduction="none")
    model = CNNArm(cnn)
    return model, real_dofs(model), spec
