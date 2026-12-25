"""Colour recall: one (group, arm, seed) of ``notes/colour_recall.md``, phase A or B.

The task (``gelt/recall.py``): every charged site must return the ±1 tag of its
colour-singlet partner, one of ≈ 12 charges in the L1 ball of radius R = 6. In
training the partner is at distance 1…``near`` = 3. The question is what each
network does with a partner at 4…6 — distances whose sites it sees all along,
always occupied by somebody else's partner — and on a larger lattice.

All arms get the same fields, batches, loss (MSE on the charged sites), number
of steps and optimiser. The checkpoint is chosen on the validation loss at the
**trained** distances; the unseen ones are recorded and never selected on.

Arms (``ARMS``)
  gelt0     GELT with the RoPE frequencies frozen at 0: weights read colour only
  gelt      GELT as it is
  frozen    GELT with a learned offset table instead of the score
  lcnn_s    the repo's L-CNN at GELT's parameter count, 4 layers (it reaches
            the whole ball; 3 would miss (3,3) and (1,5))
  lcnn_l    the same at ≈ 33× the parameters
  static    one static aggregation, 128 free kernels over the ball, then an MLP
            on every invariant of the results: the strongest static rival
  uniform   the same with equal weights at every offset — the static family
            that can transfer, hence the ceiling of the readings
  rule      no training: the tag of the most antiparallel transported key
  blind     no training: the mean tag of the charges within ``near``. What the
            distance prior is worth without looking at colour
  linear    no training: the best multiple of Σ_δ s ⟨N, Ñ⟩, against the law

**Phase B** is the same problem on thermal fields: ``--group=2I --beta=9.8``. The
pairs are created ``tau`` slices in the past of a 3D gauge field and read on one
slice (``gelt/thermal_recall.py``); networks, loss, steps and tests are untouched,
except that the networks of the repo also get the slice's plaquette (P − 1). The fields
are sampled once per coupling (``--mode=fields``) and shared by every arm, with
independent chains for training, validation and test. One more untrained arm:

  reader    no training: softmax over slope · overlap times a gain, the two numbers
            fitted at the trained distances. The classical method of phase B

Every option is ``--name=value`` or ``RECALL_NAME``; unknown ones are refused.

    python scripts/colour_recall.py --mode=gate                 # read it first
    python scripts/colour_recall.py --arm=gelt0 --lr=1e-2 --seed=0
    python scripts/colour_recall.py --smoke=1 --arm=static      # CPU, seconds
"""

import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gelt.blocks import GELT  # noqa: E402
from gelt.lattice import (  # noqa: E402
    SU,
    build_transport_average,
    l1_ball_offsets,
    plaquette_tensor,
)
from gelt.lcnn import LCNN, build_axis_transports  # noqa: E402
from gelt.recall import (  # noqa: E402
    KEY_VECTORS,
    ball_index,
    colour_pairs,
    crosstalk_law,
    dress,
    lcnn_reach,
    overlap,
    second_key,
    transported_ball,
)
from gelt.thermal_recall import (  # noqa: E402
    SLOPES,
    THERMAL_GROUPS,
    Ensemble,
    candidates,
    plaquettes,
    read_softmax,
)

LCNN_K, LCNN_LAYERS = 2, 4
ARMS = {
    "gelt0": dict(net="gelt", rope=False),
    "gelt": dict(net="gelt"),
    "frozen": dict(net="gelt", alpha="frozen"),
    "lcnn_s": dict(net="lcnn", c=3),
    "lcnn_l": dict(net="lcnn", c=14),
    "static": dict(net="bank", C=128),
    "uniform": dict(net="bank", C=16, uniform=True),
    "rule": dict(net=None),
    "blind": dict(net=None),
    "linear": dict(net=None),
    "reader": dict(net=None),
}
TRAINED = tuple(a for a, s in ARMS.items() if s["net"])
NC = {"SU2": 2, "SU3": 3, "2T": 2, "2I": 2}
# where the gate's mixed starts put the transition of the 3D theory (2I); a 2T run
# must say where its own is
BETA_C = 9.75
SPLITS = dict(train=0, val=1, test=2)
OPTIONS = dict(
    mode="train", group="SU2", arm="gelt0", seed=0, L=16, R=6, near=3, pairs=18,
    steps=20000, batch=64, micro=0, chunk=1024, lr=0.0, n_val=256, n_test=1000,
    eval_pairs="6,18,36", big=1, n_big=200, tag="", smoke=0, out="results/recall",
    beta=0.0, tau=2, Lt=16, chains=64, therm=3000, configs=40, gap=50, beta_c=BETA_C,
)  # fmt: skip
SMOKE = dict(
    L=10, R=4, near=2, pairs=5, steps=20, batch=4, chunk=16, n_val=8, n_test=16,
    eval_pairs="3,5", n_big=4, out="results/recall_smoke",
    Lt=6, chains=4, therm=10, configs=2, gap=2,
)  # fmt: skip


def parse(argv):
    opt = dict(OPTIONS)
    env = {k[7:].lower(): v for k, v in os.environ.items() if k.startswith("RECALL_")}
    if any(a.lstrip("-") == "smoke=1" for a in argv) or env.get("smoke") == "1":
        opt.update(SMOKE)  # defaults only: an option given explicitly still wins
    given = [(f"RECALL_{k.upper()}", k, v) for k, v in env.items()]
    for a in argv:
        name, _, v = a.lstrip("-").partition("=")
        given.append((a, name.replace("-", "_").lower(), v))
    for shown, name, v in given:
        key = next((o for o in opt if o.lower() == name), None)
        if key is None or not v:
            raise SystemExit(f"unknown or valueless option {shown!r}; known: {sorted(opt)}")
        opt[key] = type(OPTIONS[key])(v)
    if opt["group"] not in NC or opt["arm"] not in ARMS or opt["mode"] not in ("train", "gate", "fields"):
        raise SystemExit(f"group in {sorted(NC)}, arm in {sorted(ARMS)}, mode train|gate|fields")
    if (opt["group"] in THERMAL_GROUPS) != (opt["beta"] > 0):
        raise SystemExit("a finite group needs --beta, and --beta a finite group")
    if opt["beta"]:
        opt["big"] = 0  # the larger lattice would need its own ensemble
    elif opt["mode"] == "fields" or opt["arm"] == "reader":
        raise SystemExit("--mode=fields and --arm=reader belong to the thermal fields: give --beta")
    if not opt["lr"]:
        opt["lr"] = 1e-2 if ARMS[opt["arm"]]["net"] == "gelt" else 3e-3
    if not opt["micro"]:
        # SU(3) matrices are 9/4 as large and GELT holds the whole ball in memory
        opt["micro"] = opt["batch"] if NC[opt["group"]] == 2 else max(opt["batch"] // 2, 1)
    return opt


def stem(opt):
    s = f"recall_{opt['group']}_{opt['arm']}_lr{opt['lr']:g}_s{opt['seed']}_n{opt['pairs']}"
    s += f"_b{opt['beta']:g}" if opt["beta"] else ""
    s += "" if opt["near"] == OPTIONS["near"] else f"_near{opt['near']}"
    s += "" if opt["steps"] == OPTIONS["steps"] else f"_st{opt['steps']}"
    return s + opt["tag"]


# ── data ──────────────────────────────────────────────────────────────────────


class Batch:
    """What one forward pass reads: the fields in a random gauge, and the links."""

    def __init__(self, f, gen, R, gauge=True):
        self.R, self.L, self.nc = R, f["key"].shape[1], f["key"].shape[-1]
        self.tag, self.occ, self.y, self.dist = (f[k] for k in ("tag", "occ", "target", "dist"))
        self.f, self.chain, self.thermal = f, f.get("chain"), "links" in f
        if self.thermal:  # the keys are already in the gauge of the links
            self.U, self.N = f["links"], f["key"]
        elif gauge:
            self.U, self.N = dress(f["key"], gen)
        else:
            eye = torch.eye(self.nc, dtype=f["key"].dtype, device=f["key"].device)
            B, L = f["key"].shape[:2]
            self.U, self.N = eye.expand(B, 2, L, L, self.nc, self.nc).clone(), f["key"]

    def ball(self):
        """The transporters over the ball, through the repo's own DP."""
        return build_transport_average(self.U, self.R, SU(self.nc))

    def field(self):
        """The input channels every network of the repo gets: four, and P − 1 for the
        slice's plaquette when there is a gauge field to see.

        P − 1 and not P: the same information, but 0 where there is no flux, so that
        a field without flux is phase A. P itself is ≈ 1 on every site, and the
        L-CNN's polynomial growth on such a background reached 1e10 within 20 steps.
        """
        one = torch.eye(self.nc, dtype=self.N.dtype, device=self.N.device)
        s, o = self.tag[..., None, None], self.occ[..., None, None]
        W = torch.stack([self.N, s * self.N, s * one, o * one], 1)
        return torch.cat([W, plaquette_tensor(self.U, SU(self.nc)) - one], 1) if self.thermal else W


def ensemble(opt, split, dev):
    """The thermal configurations of one split, sampled on first use; None in phase A."""
    if not opt["beta"]:
        return None
    configs = opt["configs"] if split == "train" else max(opt["configs"] // 4, 1)
    ext = (opt["Lt"], opt["L"], opt["L"])
    what = dict(group=opt["group"], beta=opt["beta"], split=split, extents=ext, chains=opt["chains"],
                therm=opt["therm"], configs=configs, gap=opt["gap"])  # fmt: skip
    path = os.path.join(opt["out"], "fields", f"{opt['group']}_b{opt['beta']:g}_{split}.pt")
    if os.path.exists(path):
        d = torch.load(path, weights_only=False)
        if d["what"] != what:
            raise SystemExit(f"{path} was sampled with {d['what']}, asked for {what}: move it away")
        index = d["index"]
    else:
        t0 = time.time()
        # the seed depends on the coupling and the split only: every arm and every
        # network seed share these configurations
        seed = 7_000_000 + 1000 * round(100 * opt["beta"]) + SPLITS[split]
        index = Ensemble.sample(opt["group"], opt["beta"], opt["beta_c"], ext, opt["chains"],
                                opt["therm"], configs, opt["gap"], seed, dev)  # fmt: skip
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(what=what, index=index), path)
        print(f"sampled {path}: {len(index)} configurations [{time.time() - t0:.0f}s]", flush=True)
    return Ensemble(index, opt["group"], opt["beta"], opt["chains"], dev)


def stream(opt, dev, seed, source=None):
    """Endless fresh minibatches: nothing is reused, except that the charges of
    phase B are put on configurations of a finite ensemble."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    while True:
        if source is None:
            f = colour_pairs(
                opt["chunk"], opt["L"], opt["pairs"], 1, opt["near"], NC[opt["group"]], gen, dev
            )
        else:
            f = source.pairs(opt["chunk"], opt["tau"], opt["pairs"], 1, opt["near"], gen)
        for k in range(0, opt["chunk"] - opt["batch"] + 1, opt["batch"]):
            yield [
                Batch({n: v[i : i + opt["micro"]] for n, v in f.items()}, gen, opt["R"])
                for i in range(k, k + opt["batch"], opt["micro"])
            ]


def fixed(n, L, R, pairs, lo, hi, nc, dev, seed, source=None, tau=0):
    """The same test configurations for every arm, generated batch by batch.

    The batch size is part of what is drawn, so it depends on the lattice only and
    never on an arm's ``micro``: otherwise paired differences would not be paired.
    """
    size = 32 if L <= OPTIONS["L"] else 4
    gen = torch.Generator(device=dev).manual_seed(seed)
    for k in range(0, n, size):
        if source is None:
            f = colour_pairs(min(size, n - k), L, pairs, lo, hi, nc, gen, dev)
        else:
            f = source.pairs(min(size, n - k), tau, pairs, lo, hi, gen, first=k)
        yield Batch(f, gen, R)


# ── the networks ──────────────────────────────────────────────────────────────


class Bank(nn.Module):
    """C static kernels over the ball, then an MLP on all invariants of the sums.

    A_c = Σ_δ ω_c(δ) s Ñ, K_c = Σ_δ ω'_c(δ) Ñ, and the same with the tag and the
    occupation alone. By Schur this is all that one static aggregation of a charge
    can carry: anything covariant built at the source is a multiple of N (and, for
    SU(3), of the traceless N²). ``uniform`` ties the weights over δ.
    """

    def __init__(self, nc, n_off, C, uniform=False, hidden=256):
        super().__init__()
        J, V = KEY_VECTORS[nc], 1 if uniform else n_off
        self.J, self.n_off = J, n_off
        std = 1 / math.sqrt(12)
        self.wm = nn.Parameter(torch.randn(2, C, V, J) * std)
        self.ws = nn.Parameter(torch.randn(2, C, V) * std)
        n = C * (2 * J + 3)
        self.mlp = nn.Sequential(
            nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )  # fmt: skip
        self.skip = nn.Linear(C * J, 1)

    def forward(self, d):
        B, L, nc = d.tag.shape[0], d.L, d.nc
        idx, T = ball_index(L, d.R, d.N.device), d.ball()
        own = [d.N, second_key(d.N)][: self.J]
        X = torch.stack([transported_ball(m, T, idx) for m in own], 1)  # (B, J, V, S, nc, nc)
        s, o = (t.reshape(B, -1)[:, idx] for t in (d.tag, d.occ))  # (B, V, S)
        # Hermitian matrices as real vectors, so every sum below is a real einsum
        X = torch.view_as_real(X).flatten(-3) / math.sqrt(nc)
        q = torch.view_as_real(torch.stack(own, 1)).reshape(B, self.J, L * L, -1) / math.sqrt(nc)
        wm, ws = (w.expand(-1, -1, idx.shape[0], *w.shape[3:]) for w in (self.wm, self.ws))
        A = torch.einsum("bjvxa,bvx,cvj->bcxa", X, s, wm[0])
        K = torch.einsum("bjvxa,cvj->bcxa", X, wm[1])
        qa, qk = (torch.einsum("bcxa,bjxa->bxcj", M, q).flatten(2) for M in (A, K))
        S, O = (torch.einsum("bvx,cv->bxc", t, w) for t, w in ((s, ws[0]), (o, ws[1])))
        feat = torch.cat([qa, qk, S, O, (A * K).sum(-1).transpose(1, 2)], -1)
        return (self.mlp(feat) + self.skip(qa)).reshape(B, L, L)


class Wrapped(nn.Module):
    """GELT or the repo's L-CNN on a ``Batch``."""

    def __init__(self, spec, L, R, nc, channels=4):
        super().__init__()
        self.kind = spec["net"]
        if self.kind == "lcnn":
            self.net = LCNN(
                SU(nc), L, 2, LCNN_K, spec["c"], LCNN_LAYERS, reduction="none", in_channels=channels
            )
            return
        self.net = GELT(
            SU(nc), L, 2, R, nhead=2, gemhsa_layers=2, d_qkv=4, d_model=8, in_channels=channels,
            reduction="none", alpha_mode=spec.get("alpha", "softmax"),
        )  # fmt: skip
        if not spec.get("rope", True):
            for layer in self.net.gemhsa_models:
                layer.rope_freq.data.zero_()
                layer.rope_freq.requires_grad_(False)

    def forward(self, d):
        if self.kind == "lcnn":
            return self.net(d.field(), build_axis_transports(d.U, LCNN_K, SU(d.nc)))
        return self.net(d.field(), d.ball())


def build(arm, L, R, nc, channels=4):
    spec = ARMS[arm]
    if spec["net"] == "bank":
        return Bank(nc, len(l1_ball_offsets(2, R)), spec["C"], spec.get("uniform", False))
    return Wrapped(spec, L, R, nc, channels)


def awake(net):
    """Bring every path of an untrained net to O(1), in place: for checks only.

    GELT starts with a zero head and a value path of relative size 1e-4, so an
    untrained one would pass an invariance check whatever its attention did.
    """
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad and not p.any():
                nn.init.normal_(p, std=0.1)
        for layer in getattr(getattr(net, "net", None), "gemhsa_models", []):
            layer.w_QKV[-2] *= 50  # the value projection, in either order of the slots
            layer.w_mix *= 50
    return net


def resized(arm, net, L, R, nc):
    """The same parameters on another lattice and ball, or None if they depend on it.

    GELT keeps index maps of the lattice as buffers, so only parameters are copied.
    """
    if arm in ("frozen", "static"):  # one weight per offset: nothing to put on the new ones
        return None
    new = build(arm, L, R, nc)
    old = dict(net.named_parameters())
    with torch.no_grad():
        for name, p in new.named_parameters():
            p.copy_(old[name])
    return new


def real_dof(net):
    return sum(
        p.numel() * (2 if p.is_complex() else 1) for p in net.parameters() if p.requires_grad
    )


# ── the untrained arms ────────────────────────────────────────────────────────


def recall_rule(d):
    """The tag of the charge whose transported key is most antiparallel."""
    idx = ball_index(d.L, d.R, d.N.device)
    c = overlap(d.N.flatten(1, 2)[:, None], transported_ball(d.N, d.ball(), idx))
    k = c.argmin(1, keepdim=True)  # empty sites have overlap 0
    return d.tag.flatten(1)[:, idx].gather(1, k)[:, 0].reshape(d.tag.shape)


def recall_blind(d, near):
    keep = torch.tensor(
        [sum(map(abs, o)) <= near for o in l1_ball_offsets(2, d.R)], device=d.tag.device
    )
    idx = ball_index(d.L, d.R, d.tag.device)[keep]
    s, o = (t.flatten(1)[:, idx].sum(1) for t in (d.tag, d.occ))
    return (s / o.clamp_min(1)).reshape(d.tag.shape)


def crosstalk_sums(d):
    """(charged sites, vectors) of Σ_δ s ⟨N_a, Ñ_a⟩ signed so the partner gives +1,
    with the target and the number of other charges in the ball."""
    idx, T, m = ball_index(d.L, d.R, d.N.device), d.ball(), d.occ.flatten(1) > 0
    s, o = d.tag.flatten(1)[:, idx], d.occ.flatten(1)[:, idx]
    z = []
    for sign, k in ((-1, d.N), (1, second_key(d.N))):  # N² is even: the partner has +N₂
        if k is not None:
            z.append(sign * (s * overlap(k.flatten(1, 2)[:, None], transported_ball(k, T, idx))).sum(1)[m])
    return torch.stack(z, 1), d.y.flatten(1)[m], o.sum(1)[m] - 1


def fit_reader(batches):
    """(slope, gain) of the two-number reader, by least squares on the given batches."""
    q = [candidates(d.f, d.R) for d in batches]
    y, best = torch.cat([x["y"] for x in q]), None
    for k in SLOPES:
        p = torch.cat([read_softmax(x, k) for x in q])
        g = ((p @ y) / (p @ p)).item()
        mse = ((g * p - y) ** 2).mean().item()
        if best is None or mse < best[0]:
            best = mse, k, g
    return best[1:]


def recall_reader(d, slope, gain):
    out = torch.zeros_like(d.tag)
    out[d.occ > 0] = gain * read_softmax(candidates(d.f, d.R), slope)
    return out


# ── evaluation ────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(predict, batches):
    """Per-configuration sums (for errors offline) and the breakdown by distance."""
    sse, hit, n, by, chain = [], [], [], {}, []
    for d in batches:
        p, m = predict(d), d.occ > 0
        e, h = (p - d.y) ** 2 * m, (p.sign() == d.y) & m
        sse, hit, n = sse + [e.sum((1, 2))], hit + [h.sum((1, 2))], n + [m.sum((1, 2))]
        chain += [] if d.chain is None else [d.chain.cpu()]
        for k in d.dist[m].unique().int().tolist():
            a = m & (d.dist == k)
            by[k] = [u + v for u, v in zip(by.get(k, [0, 0]), (e[a].sum().item(), a.sum().item()))]
    sse, hit, n = (torch.cat(t).double().cpu() for t in (sse, hit, n))
    return dict(
        r2=1 - (sse.sum() / n.sum()).item(), acc=(hit.sum() / n.sum()).item(),
        chain=torch.cat(chain) if chain else None, sse=sse, n=n, by_distance={k: 1 - a / c for k, (a, c) in sorted(by.items())},
    )  # fmt: skip


def tests(opt):
    """name → arguments of ``fixed``: trained and unseen distances, density, volume."""
    L, R, near, nc = opt["L"], opt["R"], opt["near"], NC[opt["group"]]
    # "seen"/"far" always split at the default `near`, so that the control trained
    # on every distance is read on the same configurations as the others
    cut = (SMOKE if opt["smoke"] else OPTIONS)["near"]
    out = {}
    for p in sorted({opt["pairs"], *map(int, opt["eval_pairs"].split(","))}):
        out[f"seen_n{p}"] = (opt["n_test"], L, R, p, 1, cut, nc)
        out[f"far_n{p}"] = (opt["n_test"], L, R, p, cut + 1, R, nc)
    if opt["big"]:
        out["big"] = (opt["n_big"], 2 * L, 2 * R, 4 * opt["pairs"], R + 1, 2 * R, nc)
    return out


def test_all(opt, predict, dev, big_predict=None):
    res, source = {}, ensemble(opt, "test", dev)
    for name, a in tests(opt).items():
        f = big_predict if name == "big" else predict
        if f is None:
            continue
        res[name] = evaluate(f, fixed(*a, dev, 888, source, opt["tau"]))
        print(f"TEST {stem(opt)} {name:9s} R2 {res[name]['r2']:+.4f}  acc {res[name]['acc']:.4f}", flush=True)
    return res


# ── training ──────────────────────────────────────────────────────────────────


def train(opt, dev):
    arm, nc = opt["arm"], NC[opt["group"]]
    torch.manual_seed(opt["seed"])
    source, val = (ensemble(opt, split, dev) for split in ("train", "val"))
    net = build(arm, opt["L"], opt["R"], nc, 4 if source is None else 5).to(dev)
    par = [p for p in net.parameters() if p.requires_grad]
    adam = torch.optim.Adam(par, lr=opt["lr"])
    every = max(opt["steps"] // 40, 5)
    best, state, history, skipped, t0 = float("inf"), None, [], 0, time.time()
    val_args = [tests(opt)[f"{k}_n{opt['pairs']}"] for k in ("seen", "far")]
    if opt["near"] != (SMOKE if opt["smoke"] else OPTIONS)["near"]:
        # the control trained on every distance selects on what it is trained on
        val_args[0] = (*val_args[0][:4], 1, opt["near"], nc)
    for step, parts in enumerate(stream(opt, dev, 10_000 + opt["seed"], source), 1):
        u = step / opt["steps"]
        for g in adam.param_groups:
            g["lr"] = opt["lr"] * min(1, 20 * u) * 0.5 * (1 + math.cos(math.pi * u))
        adam.zero_grad(set_to_none=True)
        total = 0.0
        for d in parts:  # equal parts with equally many charges: the mean of means is exact
            loss = (((net(d) - d.y) ** 2) * d.occ).sum() / d.occ.sum() / len(parts)
            loss.backward()
            total = total + loss.detach()
        gn = nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            adam.step()
        else:
            skipped += 1
        if step % every == 0 or step == opt["steps"]:
            seen, far = (
                evaluate(net, fixed(opt["n_val"], *a[1:], dev, 777, val, opt["tau"]))["r2"]
                for a in val_args
            )
            history.append((step, total.item(), seen, far))
            if 1 - seen < best:  # False for nan: a diverged step is never selected
                best = 1 - seen
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"{stem(opt)} step {step:6d} train {total.item():.4f} val seen {seen:+.4f} "
                f"far {far:+.4f} [{(time.time() - t0) / step * 1e3:.0f} ms/step, skipped {skipped}]",
                flush=True,
            )
        if step >= opt["steps"]:
            break
    if state is not None:
        net.load_state_dict(state)
    return net, state, history, skipped, (time.time() - t0) / opt["steps"]


# ── the gate ──────────────────────────────────────────────────────────────────


def gate(opt, dev):
    """Everything that must hold before a network is trained, and what a step costs."""
    ok, out = {}, dict(law=[], cost=[])
    L, R, near = opt["L"], opt["R"], opt["near"]
    need, n_law = set(l1_ball_offsets(2, R)), max(opt["n_test"], 600)  # 600: the law to ±0.03
    ok["the L-CNN reaches the whole ball"] = need <= lcnn_reach(LCNN_K, LCNN_LAYERS)
    print("the linear read-out against the crosstalk law, no training")
    for group, nc in (("SU2", 2), ("SU3", 3)):
        for p in map(int, opt["eval_pairs"].split(",")):
            parts = [crosstalk_sums(d) for d in fixed(n_law, L, R, p, 1, near, nc, dev, 999)]
            z, y, others = (torch.cat(t).double() for t in zip(*parts))
            half = len(y) // 2
            for v in range(1, KEY_VECTORS[nc] + 1):
                a = torch.linalg.lstsq(z[:half, :v].cpu(), y[:half, None].cpu()).solution
                r2 = 1 - ((y[half:].cpu() - (z[half:, :v].cpu() @ a)[:, 0]) ** 2).mean().item()
                law = crosstalk_law(others.mean().item(), nc, v)
                good = abs(r2 - law) < 0.03
                ok[f"law {group} n{p} vectors {v}"] = good
                out["law"].append((group, p, v, others.mean().item(), r2, law))
                print(f"  {group} pairs {p:2d} others {others.mean():5.2f} key vectors {v}: "
                      f"measured {r2:.3f} law {law:.3f} {'ok' if good else 'FAIL'}")  # fmt: skip
        o = dict(opt, group=group, big=0, eval_pairs=str(opt["pairs"]))
        for arm, f in (("rule", recall_rule), ("blind", lambda d: recall_blind(d, near))):
            for name, a in tests(o).items():
                e = evaluate(f, fixed(*a, dev, 888))
                out[group, arm, name] = e["r2"]
                print(f"  {group} {arm:5s} {name}: R2 {e['r2']:+.3f} acc {e['acc']:.3f}")
        ok[f"rule {group}"] = out[group, "rule", f"far_n{opt['pairs']}"] > 0.999
    print("gauge invariance of the untrained arms, cost of a step")
    for group, nc in (("SU2", 2), ("SU3", 3)):
        for arm in TRAINED:
            torch.manual_seed(1)
            net = awake(build(arm, L, R, nc).to(dev))
            f = colour_pairs(2, L, opt["pairs"], 1, near, nc, torch.Generator(dev).manual_seed(5), dev)
            with torch.no_grad():
                g = torch.Generator(dev).manual_seed(6)
                a, b = (net(Batch(f, g, R, gauge)) for gauge in (False, True))
            drift = ((a - b).abs().max() / a.std().clamp_min(1e-12)).item()
            ok[f"invariance {group} {arm}"] = drift < 1e-2
            adam = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
            o = dict(opt, group=group, chunk=max(opt["batch"], 1))
            o["micro"] = opt["batch"] if group == "SU2" else max(opt["batch"] // 2, 1)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            it, t0 = stream(o, dev, 1), 0.0
            for k in range(8):
                if k == 3:  # the first steps pay for kernel compilation and caches
                    torch.cuda.synchronize() if dev == "cuda" else None
                    t0 = time.time()
                for d in next(it):
                    (((net(d) - d.y) ** 2) * d.occ).mean().backward()
                adam.step()
                adam.zero_grad(set_to_none=True)
            torch.cuda.synchronize() if dev == "cuda" else None
            ms = (time.time() - t0) / 5 * 1e3
            gb = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
            out["cost"].append((group, arm, real_dof(net), ms, gb))
            print(f"  {group} {arm:8s} real DOF {real_dof(net):7d}  relative drift {drift:.1e}  "
                  f"{ms:6.0f} ms/step  {gb:5.1f} GiB  → {ms * OPTIONS['steps'] / 3.6e6:.2f} h per run",
                  flush=True)  # fmt: skip
    bad = [k for k, v in ok.items() if not v]
    print("GATE PASSED" if not bad else f"GATE FAILED: {bad}")
    out.update(ok=ok, passed=not bad, opt=opt)
    torch.save(out, os.path.join(opt["out"], "gate.pt"))
    return not bad


def main():
    opt = parse(sys.argv[1:])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not opt["smoke"]:
        raise SystemExit("production runs need CUDA; use --smoke=1 for the plumbing check")
    os.makedirs(opt["out"], exist_ok=True)
    if opt["mode"] == "gate":
        raise SystemExit(0 if gate(opt, dev) else 1)
    if opt["mode"] == "fields":
        for split in SPLITS:
            e = ensemble(opt, split, dev)
            U = e.G[e.index[: opt["chains"]].long()]
            density = (plaquettes(U) < 1 - 1e-3).float().mean((1, 2, 3, 4))
            print(f"{opt['group']} beta {opt['beta']:g} {split:5s} flux density of the first configuration of "
                  f"each chain {density.mean():.4f} (chains {density.min():.4f} … {density.max():.4f})")  # fmt: skip
        return
    path = os.path.join(opt["out"], stem(opt) + ".pt")
    if os.path.exists(path) and not opt["smoke"]:
        print(f"{path} exists, nothing to do")
        return
    arm = opt["arm"]
    if ARMS[arm]["net"] is None:
        if arm == "linear":
            raise SystemExit("the linear read-out is measured by --mode=gate")
        rec = dict(dof=0, history=[], skipped=0, sec_per_step=0.0, state=None)
        f = recall_rule if arm == "rule" else lambda d: recall_blind(d, opt["near"])
        if arm == "reader":
            a = (opt["n_test"], opt["L"], opt["R"], opt["pairs"], 1, opt["near"], 2)
            rec["fit"] = fit_reader(fixed(*a, dev, 666, ensemble(opt, "train", dev), opt["tau"]))
            print(f"{stem(opt)} slope {rec['fit'][0]:g} gain {rec['fit'][1]:.3f}")
            f = lambda d: recall_reader(d, *rec["fit"])  # noqa: E731
        rec["test"] = test_all(opt, f, dev, f)
    else:
        net, state, history, skipped, sec = train(opt, dev)
        rec = dict(dof=real_dof(net), history=history, skipped=skipped, sec_per_step=sec, state=state)
        if state is None:  # kept as a result: a batch must not stop on a rate that diverges
            print(f"{stem(opt)} DIVERGED: the validation loss was never finite")
            rec["test"] = {}
        else:
            big = resized(arm, net, 2 * opt["L"], 2 * opt["R"], NC[opt["group"]]) if opt["big"] else None
            rec["test"] = test_all(opt, net, dev, None if big is None else big.to(dev))
    torch.save(dict(opt=opt, **rec), path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
