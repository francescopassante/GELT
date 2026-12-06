"""P14 route A: every trained 0⁺⁺ operator on ONE fresh high-statistics chain. V100.

``notes/thesis_record.md`` §5.7 / §11 P14. On the 400 test configurations GELT
and our L-CNN learn the same operator (L19′); the O_h orbits of S4 then showed
the L-CNN's operator on ens0 returning |Ō| up to 4·10¹⁰ (typical 55) on 3 of
400 equally probable configurations, and no K = 1 GELT net beyond 4 sd in
96 000 evaluations. Whether that tail is a property of the architectures is a
production-statistics question, and this script asks it the only fair way: the
same fresh configurations for every net, nothing trained or selected on them.

``high_stat_eval.py`` does this for one architecture (``HS_ALSO`` takes nets of
the same kind only). Here every net is loaded from its *own copy* of
``train_glueball`` — imported under the net's environment, so its
``_build_model``, ``config_inputs`` and ``CHECKPOINT`` are exactly the ones that
trained it — and nets with the same inputs (architecture, smearing ladder,
transport) share one ``config_inputs`` call per batch: the APE ladder and the
transport are built once per group, not once per net. The chain is the
production one (heat-bath + overrelaxation, the trainer's β, ξ, L, Lt, n_or,
n_therm, n_skip) from a seed no ensemble used. The classical 4-level basis is
stored on the same configurations.

Env (no argv flags):
  HST_N        configurations (default 20000; the S4 rate, ~3·10⁻⁴ per
               configuration, predicts ~5 events for the L-CNN on ens0)
  HST_SEED     chain seed (default 1003; refused if it equals an ensemble seed
               or a high_stat_eval default, 1000 + 0…2)
  HST_NSKIP, HST_CHUNK (60), HST_BATCH (the trainer's), HST_DEVICE
  HST_NETS     comma list of labels from NETS below (default: all)
  HST_OUT      output stem (default results/glueball/hs_tails)
  HST_DRY_RUN  resolve every net and checkpoint, build and load each on the
               CPU (old GELT checkpoints may lack only `_nbr_idx_inv`), exit
  HST_SMOKE    plumbing only: untrained nets, HST_N=2, n_therm 1, n_skip 1, any
               device, output tagged _smoke (never a result)

Resumable: the partial file holds the rows done and the chain state.
Read with ``scripts/hs_tails_readout.py`` (offline).

Run (repo root, venv, one free GPU):
  HST_DRY_RUN=1 python scripts/hs_tails.py
  nohup python -u scripts/hs_tails.py > logs/hs_tails.log 2>&1 &
"""

import functools
import glob
import importlib.util
import os
import sys

import torch
from tqdm import tqdm

from gelt.glueball import smearing_operator_basis
from gelt.lattice import random_links
from gelt.sampler import heatbath_overrelaxation_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if [a for a in sys.argv[1:] if a.startswith("--")]:
    raise SystemExit("hs_tails is configured by env only (see the docstring)")

# label → (the trainer's env, an explicit checkpoint when its name is not the
# one the env would build). Every completed K = 1 training on the 4-level
# production task, of each architecture, plus the K = 4 GELT net.
NETS = {
    # GELT, 4 levels, d_model 16 (L7, L12)
    "gelt_ens0": ({"GLUEBALL_ENSEMBLE_SEED": "0"}, None),
    "gelt_ens0_init1": ({"GLUEBALL_ENSEMBLE_SEED": "0", "GLUEBALL_INIT_SEED": "1"}, None),
    "gelt_ens0_init2": ({"GLUEBALL_ENSEMBLE_SEED": "0", "GLUEBALL_INIT_SEED": "2"}, None),
    "gelt_ens1": ({"GLUEBALL_ENSEMBLE_SEED": "1"}, None),
    "gelt_ens2": ({"GLUEBALL_ENSEMBLE_SEED": "2"}, None),
    # our L-CNN (A1): the 60-epoch ens0 run, its clean 20-epoch rerun (renamed
    # _p2 by hand, so its checkpoint is named explicitly), ens1
    "lcnn_ens0": ({"GLUEBALL_ARCH": "lcnn"}, None),
    "lcnn_ens0_p2": ({"GLUEBALL_ARCH": "lcnn"},
                     "results/glueball/best_glueball_lcnn_sm0-2-4-6_p2.pth"),
    "lcnn_ens1": ({"GLUEBALL_ARCH": "lcnn", "GLUEBALL_ENSEMBLE_SEED": "1"}, None),
    # the authors' L-CNN (A2): three init seeds on ens0, one run on ens1
    "lcnn_ref_ens0": ({"GLUEBALL_ARCH": "lcnn_ref"}, None),
    "lcnn_ref_ens0_init1": ({"GLUEBALL_ARCH": "lcnn_ref", "GLUEBALL_INIT_SEED": "1"}, None),
    "lcnn_ref_ens0_init2": ({"GLUEBALL_ARCH": "lcnn_ref", "GLUEBALL_INIT_SEED": "2"}, None),
    "lcnn_ref_ens1": ({"GLUEBALL_ARCH": "lcnn_ref", "GLUEBALL_ENSEMBLE_SEED": "1"}, None),
    # GELT K = 4 (P13): exploded on ≈ 0.17% of transformed configurations
    "gelt_k4_ens0": ({"GLUEBALL_N_STATES": "4"}, None),
}


def _env_int(name, default):
    return int(os.environ.get(name, default))


SMOKE = os.environ.get("HST_SMOKE", "0") not in ("0", "", "false", "False")
DRY = os.environ.get("HST_DRY_RUN", "0") not in ("0", "", "false", "False")
N = 2 if SMOKE else _env_int("HST_N", 20000)
SEED = _env_int("HST_SEED", 1003)
CHUNK = _env_int("HST_CHUNK", 2 if SMOKE else 60)
OUT = os.environ.get("HST_OUT", "results/glueball/hs_tails") + ("_smoke" if SMOKE else "")
WANT = [s for s in os.environ.get("HST_NETS", "").split(",") if s] or list(NETS)
if SEED in (0, 1, 2, 1000, 1001, 1002):
    raise SystemExit(f"HST_SEED={SEED} is an ensemble or high_stat_eval seed: not fresh")
unknown = [s for s in WANT if s not in NETS]
if unknown:
    raise SystemExit(f"HST_NETS: unknown label(s) {unknown}; known: {list(NETS)}")


def load_trainer(label, env):
    """A private copy of ``train_glueball`` imported under ``env`` alone.

    Every GLUEBALL_* variable of the calling shell is removed for the import, so
    a stray export cannot change what a label means; argv is emptied for the
    same reason (the trainer also reads ``--name=value``).
    """
    saved_env = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("GLUEBALL_")}
    saved_argv = sys.argv
    os.environ.update(env)
    sys.argv = [saved_argv[0]]
    try:
        spec = importlib.util.spec_from_file_location(
            f"train_glueball__{label}", os.path.join(HERE, "train_glueball.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k in env:
            os.environ.pop(k, None)
        os.environ.update(saved_env)
        sys.argv = saved_argv
    return mod


def find_checkpoint(path):
    """``path``, or the same file name anywhere under dumps/ (where the small
    checkpoints that the V100 gets by git pull live, e.g. dumps/p2/)."""
    if os.path.exists(path):
        return path
    hits = glob.glob(os.path.join("dumps", "**", os.path.basename(path)), recursive=True)
    return hits[0] if hits else None


def load_weights(net, path, device):
    """Load a checkpoint strictly, except for the one key old GELT checkpoints lack.

    Checkpoints older than ``_OffsetGather`` carry no ``_nbr_idx_inv``: a
    geometric index buffer (x − Δx mod L) the model builds for itself. That key
    alone may be missing — the rule ``cubic_projection.py`` and
    ``su2_attention_correlator.py`` already apply. Returns a list of problems
    (empty when the load is clean) instead of raising, so every net is checked
    before anything is reported.
    """
    sd = torch.load(path, map_location=device, weights_only=True)
    try:
        missing, unexpected = net.load_state_dict(sd, strict=False)
    except RuntimeError as err:  # shape mismatches raise even when not strict
        return [str(err).splitlines()[0] + " " + " ".join(str(err).split()[-6:])]
    missing = [k for k in missing if not k.endswith("._nbr_idx_inv")]
    return ([f"missing {missing}"] if missing else []) + (
        [f"unexpected {unexpected}"] if unexpected else [])


def input_key(mod):
    """Nets with equal keys see identical (W, T) — one config_inputs call."""
    t = (mod.R,) if mod.ARCH == "gelt" else (mod.LCNN_K,)
    return (mod.ARCH, tuple(mod.INPUT_SMEAR_LEVELS)) + t


def main():
    base = load_trainer("base", {})
    mods, ckpts = {}, {}
    for label in WANT:
        env, explicit = NETS[label]
        mods[label] = load_trainer(label, env)
        ckpts[label] = find_checkpoint(explicit or mods[label].CHECKPOINT)
    print(f"{len(WANT)} nets, chain N={N} seed={SEED} → {OUT}.pt")
    for label in WANT:
        m = mods[label]
        print(f"  {label:22s} {m.ARCH:8s} levels {list(m.INPUT_SMEAR_LEVELS)}  K={m.N_STATES}"
              f"  {ckpts[label] or '** MISSING: ' + (NETS[label][1] or m.CHECKPOINT)}")
    missing = [lb for lb in WANT if ckpts[lb] is None]
    if missing and not SMOKE:
        raise SystemExit(f"missing checkpoints for {missing}: copy them into results/glueball/ "
                         f"or drop the labels with HST_NETS")

    # The dry run builds and loads every net on the CPU (seconds): a checkpoint
    # that does not fit its architecture shows here, all of them at once, not
    # after the first one has cost a launch.
    device = torch.device("cpu") if DRY else torch.device(
        os.environ.get("HST_DEVICE", "")
        or ("cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type != "cuda" and not (SMOKE or DRY):
        raise SystemExit("hs_tails refuses to run without CUDA (hours of forward passes)")

    models, problems = {}, {}
    for label in WANT:
        m = mods[label]
        torch.manual_seed(m.INIT_SEED)
        net = m._build_model().to(device)
        if not SMOKE:
            bad = load_weights(net, ckpts[label], device)
            if bad:
                problems[label] = bad
        models[label] = net.eval()
    for label, bad in problems.items():
        print(f"  ** {label}: {ckpts[label]} does not fit its architecture: {'; '.join(bad)}")
    if problems:
        raise SystemExit(f"{len(problems)} checkpoint(s) do not load; fix or drop them with HST_NETS")
    if DRY:
        print(f"dry run: all {len(WANT)} checkpoints load; nothing evaluated")
        return
    groups = {}
    for label in WANT:
        groups.setdefault(input_key(mods[label]), []).append(label)
    print(f"{len(groups)} input groups: " + "; ".join(
        f"{k[0]} {list(k[1])}: {len(v)}" for k, v in groups.items()))

    batch = _env_int("HST_BATCH", 1 if SMOKE else base.BATCH_CONFIGS)
    nskip = 1 if SMOKE else _env_int("HST_NSKIP", base.N_SKIP)
    ntherm = 1 if SMOKE else base.N_THERM
    sweep = functools.partial(heatbath_overrelaxation_sweep, n_or=base.N_OR, xi=base.XI)
    gg = base.gaugegroup
    partial = OUT + "_partial.pt"

    rows = {label: [] for label in WANT}
    b_rows, done = [], 0
    if os.path.exists(partial):
        st = torch.load(partial)
        if sorted(st["rows"]) != sorted(WANT):
            raise SystemExit(f"{partial} holds nets {sorted(st['rows'])}; resume with the "
                             f"same HST_NETS or delete it")
        rows = {label: [st["rows"][label]] for label in WANT}
        b_rows, done, U = [st["basis"]], st["done"], st["U"].to(device)
        torch.manual_seed(SEED + done)  # a fresh stream; still a valid chain
        print(f"resuming at {done}/{N}")
    else:
        torch.manual_seed(SEED)
        U = random_links(base.L, base.D, gg, dtype=torch.float32, Lt=base.LT).to(device)
        for _ in tqdm(range(ntherm), desc="thermalising", leave=False):
            U, _ = sweep(U, gg, base.BETA)

    bar = tqdm(total=N, initial=done, desc="configs")
    while done < N:
        n = min(CHUNK, N - done)
        chunk = []
        for _ in range(n):
            for _ in range(nskip):
                U, _acc = sweep(U, gg, base.BETA)
            chunk.append(U.clone())
        chunk = torch.stack(chunk).to(base.MODEL_DTYPE)
        out = {label: [] for label in WANT}
        with torch.no_grad():
            for i in range(0, n, batch):
                Ub = chunk[i:i + batch]
                b, Lt = Ub.shape[0], Ub.shape[2]
                for key, labels in groups.items():
                    W, T = mods[labels[0]].config_inputs(Ub, device)
                    for label in labels:
                        O = models[label](W, T).sum(dim=(1, 2, 3))  # zero momentum
                        out[label].append(O.view(b, Lt, *O.shape[1:]).cpu().double())
                        if done == 0 and i == 0:
                            # Anchor, once: the shared inputs must give exactly
                            # what the net's own trainer computes on this batch.
                            ref = mods[label].network_obar(models[label], Ub, device)
                            dev = (out[label][-1] - ref.cpu().double()).abs().max().item()
                            scale = ref.abs().max().item() or 1.0
                            if dev > 1e-5 * scale:
                                raise SystemExit(f"anchor failed for {label}: shared-input Ō "
                                                 f"differs from network_obar by {dev:.3e}")
                            print(f"  anchor {label}: |Δ| = {dev:.1e} (scale {scale:.2e})")
            b_rows.append(smearing_operator_basis(
                chunk, gg, base.GEVP_LEVELS, alpha=base.SMEAR_ALPHA).cpu().double())
        for label in WANT:
            rows[label].append(torch.cat(out[label]))
        done += n
        bar.update(n)
        torch.save({"rows": {lb: torch.cat(r) for lb, r in rows.items()},
                    "basis": torch.cat(b_rows, dim=1), "U": U.cpu(), "done": done}, partial)
    bar.close()

    blob = {
        "obars": {lb: torch.cat(r) for lb, r in rows.items()},
        "Obar_basis": torch.cat(b_rows, dim=1),
        "nets": {lb: {"checkpoint": ckpts[lb], "env": NETS[lb][0], "arch": mods[lb].ARCH,
                      "n_states": mods[lb].N_STATES,
                      "ensemble_seed": mods[lb].ENSEMBLE_SEED, "init_seed": mods[lb].INIT_SEED,
                      "input_smear_levels": list(mods[lb].INPUT_SMEAR_LEVELS)}
                 for lb in WANT},
        "meta": {"L": base.L, "Lt": base.LT, "beta": base.BETA, "xi": base.XI,
                 "n_or": base.N_OR, "n_therm": ntherm, "n_skip": nskip, "seed": SEED, "N": N,
                 "gevp_levels": list(base.GEVP_LEVELS), "smoke": SMOKE},
    }
    torch.save(blob, OUT + ".pt")
    os.remove(partial)
    print(f"saved {N} configurations × {len(WANT)} nets → {OUT}.pt")


if __name__ == "__main__":
    main()
