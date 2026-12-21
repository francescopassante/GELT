"""Flux decoding: one (group, arm, seed) of the study in ``notes/flux_decoding.md``.

The task: given the links of a 2D lattice gauge field with ``pairs`` flux pairs
that have diffused for ``hops`` steps, say for every flux where its partner is —
a choice among the 2R(R+1) sites of the L1 ball — and decode the configuration
by maximum-weight matching on those probabilities. All arms get the same links,
the same batches, the same loss (cross entropy over the ball) and the same
decoder; only the network differs, and the attention arm differs from ``static``
in one thing, how the weights over (offset, path) are produced.

Arms (``ARMS``)
  attn       softmax over (offset, path), MLP on the covariant dot products
  attn_dot   the same with GELT's plain dot-product score
  attn_avg   the same with GELT's path-*averaged* transport (one key per offset)
  static_K   K free signed covariant kernels over the same ball, all pairwise
             invariants of the K results, MLP to the logits — the M1-free arm
  staticp_16 static_16 that also sees the paths separately
  deep_C     six gauge-equivariant axis convolutions of width C + MLP (L-CNN type)
  body_64    two such layers, then static_64
  lcnn       the repo's own L-CNN (``gelt/lcnn.py``), MLP to the logits
  blind      no training: the best decoder that ignores the group label
  rule       no training: the hand-written label-aware decoder

Every option is ``--name=value`` or ``FLUX_NAME``; unknown ones are refused.

    python scripts/flux_decoding.py --group=2I --arm=attn --seed=0
    python scripts/flux_decoding.py --smoke=1 --arm=static_16      # CPU, ~20 s
"""

import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gelt.flux import (  # noqa: E402
    GROUPS,
    adjoint,
    flux_pairs,
    matrix_to_quat,
    path_transports,
)
from gelt.lattice import (  # noqa: E402
    SU,
    build_transport_average,
    l1_ball_offsets,
    plaquette_tensor,
)
from gelt.lcnn import LCNN, build_axis_transports  # noqa: E402

G = SU(2)
ARMS = {
    "attn": dict(head="attn"),
    "attn_dot": dict(head="attn", score="dot"),
    "attn_avg": dict(head="attn", average=True),
    "static_16": dict(head="static", K=16),
    "static_64": dict(head="static", K=64),
    "static_256": dict(head="static", K=256),
    "staticp_16": dict(head="static", K=16, all_paths=True),
    "body_64": dict(head="static", K=64, depth=2, C=16),
    "deep_32": dict(head="deep", depth=6, C=32),
    "deep_96": dict(head="deep", depth=6, C=96),
    "lcnn": dict(head="lcnn"),
    "blind": dict(head=None),
    "rule": dict(head=None),
}
OPTIONS = dict(
    group="SU2", arm="attn", seed=0, L=16, R=6, pairs=16, hops=12, paths=6,
    steps=20000, batch=128, chunk=1024, reuse=2, lr=0.0, hidden=256,
    n_val=256, n_test=1000, eval_pairs="4,8,12,16,20", tag="", smoke=0,
    out="results/flux",
)  # fmt: skip


def parse(argv):
    opt = dict(OPTIONS)
    if any(a.lstrip("-").startswith("smoke=1") for a in argv):
        # defaults only: an option given explicitly still wins
        opt.update(steps=60, batch=16, chunk=64, n_val=32, n_test=20, eval_pairs="8,16")
    for k, v in os.environ.items():
        if k.startswith("FLUX_"):
            name = next((o for o in opt if o.lower() == k[5:].lower()), None)
            if name is None:
                raise SystemExit(f"unknown {k}; known: {sorted(opt)}")
            opt[name] = type(OPTIONS[name])(v)
    for a in argv:
        name, _, v = a.lstrip("-").partition("=")
        name = name.replace("-", "_")
        if name not in opt or not v:
            raise SystemExit(f"unknown or valueless option {a!r}; known: {sorted(opt)}")
        opt[name] = type(OPTIONS[name])(v)
    if opt["group"] not in GROUPS or opt["arm"] not in ARMS:
        raise SystemExit(f"group in {GROUPS}, arm in {sorted(ARMS)}")
    if not opt["lr"]:
        # attention has a few hundred parameters and takes a larger rate; the
        # static arms' rate is swept by flux_batch.sh, this is only the default
        opt["lr"] = 1e-2 if ARMS[opt["arm"]]["head"] == "attn" else 1e-3
    return opt


# ── data ──────────────────────────────────────────────────────────────────────


class Batch:
    """Everything a forward pass reads, for one minibatch of links."""

    def __init__(self, U, partner, mask, opt, spec):
        L, R, dev = opt["L"], opt["R"], U.device
        B = U.shape[0]
        W = plaquette_tensor(U, G)
        q = matrix_to_quat(W[:, 0]).float().reshape(B, L * L, 4)
        self.s, self.v = q[..., 0], q[..., 1:]
        self.flux = mask.reshape(B, L * L).float()
        b, i, j = mask.nonzero(as_tuple=True)
        self.site = (b, i * L + j)
        off = torch.tensor(l1_ball_offsets(2, R), device=dev)
        self.y = (partner[b, i, j][:, None] == off[None]).all(-1).float().argmax(1)
        xs = torch.arange(L, device=dev)
        X, Y = torch.meshgrid(xs, xs, indexing="ij")

        def neighbours(o):
            i_, j_ = X.reshape(-1, 1) + o[:, 0], Y.reshape(-1, 1) + o[:, 1]
            return i_ % L * L + j_ % L

        self.nb = neighbours(off)
        self.there = self.flux[b[:, None], self.nb[self.site[1]]] > 0
        head = spec["head"]
        if head == "lcnn":
            self.W, self.U_axis = W.to(torch.complex64), None
            self.U_axis = build_axis_transports(U.to(torch.complex64), 2, G)
        if spec.get("depth"):
            axis = torch.tensor([o for o in l1_ball_offsets(2, 2) if 0 in o], device=dev)
            T = build_transport_average(U.to(torch.complex64), 2, G)
            keep = [k for k, o in enumerate(l1_ball_offsets(2, 2)) if 0 in o]
            self.nb_axis = neighbours(axis)
            self.R_axis = adjoint(T[:, keep]).reshape(B, len(keep), L * L, 3, 3).transpose(1, 2)
        if head in ("attn", "static", None):
            if spec.get("average"):
                T = build_transport_average(U.to(torch.complex64), R, G)
                T = T.movedim(1, 3)[b, i, j][:, :, None]
                self.valid = torch.ones(len(off), 1, dtype=torch.bool, device=dev)
            else:
                P = 1 if head == "static" and not spec.get("all_paths") else opt["paths"]
                T, self.valid = path_transports(U, R, P, self.site_ij(b, i, j))
            self.R_ball = adjoint(T)
            self.scale = matrix_to_quat(T).pow(2).sum(-1)  # |T|²; 1 on a single path

    @staticmethod
    def site_ij(b, i, j):
        return (b, i, j)


def stream(opt, spec, dev, seed):
    """Endless fresh minibatches: a chunk is generated, used ``reuse`` times, dropped."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    while True:
        U, p, m = flux_pairs(
            opt["chunk"], opt["L"], opt["pairs"], opt["R"], opt["group"], gen, opt["hops"], dev
        )
        for _ in range(opt["reuse"]):
            order = torch.randperm(opt["chunk"], generator=gen, device=dev)
            for idx in order.split(opt["batch"]):
                yield Batch(U[idx], p[idx], m[idx], opt, spec)


def fixed(opt, spec, dev, n, pairs, seed):
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for k in range(0, n, opt["batch"]):
        B = min(opt["batch"], n - k)
        U, p, m = flux_pairs(B, opt["L"], pairs, opt["R"], opt["group"], gen, opt["hops"], dev)
        out.append(Batch(U, p, m, opt, spec))
    return out


# ── the network ───────────────────────────────────────────────────────────────


class Lin(nn.Module):
    """Channel mixing: one matrix for the scalar and the adjoint part."""

    def __init__(self, a, b):
        super().__init__()
        self.w = nn.Linear(a, b, bias=False)

    def forward(self, s, v):
        return self.w(s), self.w(v.transpose(-1, -2)).transpose(-1, -2)


class AxisConv(nn.Module):
    """L-CB in the real representation: W ← W + (A · Σ_n ω_n T B(x+n) T†), gated."""

    def __init__(self, C, n):
        super().__init__()
        self.a, self.b, self.o = Lin(C, C), Lin(C, C), Lin(2 * C, C)
        self.k = nn.Parameter(torch.randn(n + 1, C) / math.sqrt(n + 1))
        self.gate = nn.Sequential(nn.Linear(C, 2 * C), nn.SiLU(), nn.Linear(2 * C, 2 * C))

    def forward(self, s, v, nb, R):
        as_, av = self.a(s, v)
        bs, bv = self.b(s, v)
        hop = torch.einsum("bxnij,bxncj,nc->bxci", R, bv[:, nb], self.k[1:])
        bv = self.k[0][:, None] * bv + hop
        bs = self.k[0] * bs + torch.einsum("bxnc,nc->bxc", bs[:, nb], self.k[1:])
        ps = as_ * bs - (av * bv).sum(-1)
        # (A·σ)(B·σ) with W = s + i v·σ : the cross product enters with a minus
        pv = as_[..., None] * bv + bs[..., None] * av - torch.cross(av, bv, -1)
        ds, dv = self.o(torch.cat([ps, bs], -1), torch.cat([pv, bv], -2))
        s, v = s + ds, v + dv
        shift, g = self.gate(s).chunk(2, -1)
        return s + shift, v * (1 + torch.tanh(g))[..., None]


def gram(v):
    g = v @ v.transpose(-1, -2)
    i = torch.triu_indices(v.shape[-2], v.shape[-2], device=v.device)
    return g[:, i[0], i[1]]


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, b))


class Net(nn.Module):
    def __init__(self, opt, spec):
        super().__init__()
        self.spec, n = spec, len(l1_ball_offsets(2, opt["R"]))
        self.head = spec["head"]
        if self.head == "lcnn":
            self.lcnn = LCNN(
                G, opt["L"], 2, 2, 16, 4, mlp_hidden=opt["hidden"], mlp_out=n,
                reduction="none", in_channels=1,
            )  # fmt: skip
            return
        C = spec.get("C", 4)
        self.ls, self.lv = nn.Linear(3, C), nn.Linear(1, C, bias=False)
        self.body = nn.ModuleList(AxisConv(C, 8) for _ in range(spec.get("depth", 0)))
        if self.head == "attn":
            self.q, self.k = Lin(C, 4), Lin(C, 4)
            self.pos = nn.Parameter(torch.zeros(n))
            if spec.get("score") == "dot":
                self.score = nn.Linear(4, 1)
            else:
                self.score = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        elif self.head == "static":
            m, K = n * (opt["paths"] if spec.get("all_paths") else 1), spec["K"]
            self.wv = nn.Parameter(torch.randn(m, C, K) / math.sqrt(8 * C))
            self.ws = nn.Parameter(torch.randn(m, C, K) / math.sqrt(8 * C))
            self.out = mlp(C + K + (C + K) * (C + K + 1) // 2, opt["hidden"], n)
        else:
            self.out = mlp(C + C * (C + 1) // 2, opt["hidden"], n)

    def forward(self, d):
        if self.head == "lcnn":
            y = self.lcnn(d.W, d.U_axis)
            return y.flatten(1, 2)[d.site]
        s = self.ls(torch.stack([d.s, d.flux, torch.ones_like(d.s)], -1))
        v = self.lv(d.v[..., None]).transpose(-1, -2)
        for block in self.body:
            s, v = block(s, v, d.nb_axis, d.R_axis)
        if self.head == "deep":
            return self.out(torch.cat([s[d.site], gram(v[d.site])], -1))
        b, x = d.site
        nb = d.nb[x]
        if self.head == "attn":
            qs, qv = self.q(s[d.site], v[d.site])
            ks, kv = self.k(s, v)
            ks, kv = ks[b[:, None], nb], kv[b[:, None], nb]
            # Q rotated into the key's frame, so the key needs no path axis
            qr = torch.einsum("nmpij,nhi->nmphj", d.R_ball, qv)
            dot = torch.einsum("nmphj,nmhj->nmph", qr, kv)
            dot = dot + d.scale[..., None] * (qs[:, None] * ks)[:, :, None]
            z = self.score(4 * dot)[..., 0].masked_fill(~d.valid, -1e9)
            return torch.logsumexp(z, -1) - d.valid.sum(-1).float().log() + self.pos
        sn, vn = s[b[:, None], nb], v[b[:, None], nb]
        P = d.R_ball.shape[2]
        ok = d.valid.reshape(-1, 1, 1).float()
        vt = torch.einsum("nmpij,nmcj->nmpci", d.R_ball, vn).flatten(1, 2)
        vk = torch.einsum("nmci,mck->nki", vt, self.wv * ok)
        sk = torch.einsum("nmc,mck->nk", sn.repeat_interleave(P, 1), self.ws * ok)
        v0, s0 = v[d.site], s[d.site]
        return self.out(torch.cat([s0, sk, gram(torch.cat([v0, vk], 1))], -1))


# ── the untrained decoders ────────────────────────────────────────────────────


def displacement_prior(opt, dev):
    n = len(l1_ball_offsets(2, opt["R"]))
    count = torch.ones(n, device=dev)
    for d in fixed(opt, dict(head="lcnn"), dev, 8 * opt["batch"], opt["pairs"], 555):
        count += torch.bincount(d.y, minlength=n)
    return (count / count.sum()).log()


def untrained_logits(arm, d, prior):
    z = prior.expand(len(d.y), -1)
    if arm == "rule":
        b, x = d.site
        ks, kv = d.s[b[:, None], d.nb[x]], d.v[b[:, None], d.nb[x]]
        qr = torch.einsum("nmpij,ni->nmpj", d.R_ball, d.v[d.site])
        # Re Tr[W(x) T W(y) T†]/2 = s s' − v·Rv' ; 1 for the partner on a clean path
        ov = (d.s[d.site][:, None] * ks)[..., None] - (qr * kv[:, :, None]).sum(-1)
        hit = ((ov > 1 - 1e-3) & d.valid).any(-1)
        z = z + torch.where(hit, 0.0, math.log(1e-2))
    return z


# ── evaluation ────────────────────────────────────────────────────────────────


def decode(d, logp, L, R):
    """Fluxes correctly paired and configurations fully decoded, by matching."""
    import networkx as nx

    b, x = (t.tolist() for t in d.site)
    off = l1_ball_offsets(2, R)
    logp, y = logp.clamp_min(-30).tolist(), d.y.tolist()
    by_cfg = {}
    for n, (c, s) in enumerate(zip(b, x)):
        by_cfg.setdefault(c, {})[s] = n
    paired = total = solved = 0
    for pos in by_cfg.values():
        target, w = {}, {}
        for s, n in pos.items():
            for k, (dx, dy) in enumerate(off):
                t = (s // L + dx) % L * L + (s % L + dy) % L
                if t in pos:
                    e = (min(s, t), max(s, t))
                    w[e] = w.get(e, 0.0) + logp[n][k]
                    if k == y[n]:
                        target[s] = t
        g = nx.Graph()
        g.add_nodes_from(pos)
        g.add_edges_from((i, j, dict(weight=200 + z)) for (i, j), z in w.items())
        mate = {}
        for i, j in nx.max_weight_matching(g, maxcardinality=True):
            mate[i], mate[j] = j, i
        good = sum(mate.get(s) == target[s] for s in pos)
        paired, total, solved = paired + good, total + len(pos), solved + (good == len(pos))
    return paired, total, solved, len(by_cfg)


@torch.no_grad()
def evaluate(logits, batches, opt, matching):
    """CE and top-1 over the *occupied* sites of the ball, the same for all arms."""
    ce = hit = n = 0
    dec = [0, 0, 0, 0]
    for d in batches:
        lp = logits(d).masked_fill(~d.there, -1e9).log_softmax(-1)
        ce += F.nll_loss(lp, d.y, reduction="sum").item()
        hit += (lp.argmax(1) == d.y).sum().item()
        n += len(d.y)
        if matching:
            dec = [a + c for a, c in zip(dec, decode(d, lp, opt["L"], opt["R"]))]
    out = dict(ce=ce / n, top1=hit / n)
    if matching:
        out.update(paired=dec[0] / dec[1], decoded=dec[2] / dec[3], n_cfg=dec[3])
    return out


def main():
    opt = parse(sys.argv[1:])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not opt["smoke"]:
        raise SystemExit("production runs need CUDA; use --smoke=1 for the plumbing check")
    arm, spec = opt["arm"], ARMS[opt["arm"]]
    stem = f"flux_{opt['group']}_{arm}_s{opt['seed']}_n{opt['pairs']}{opt['tag']}"
    path = os.path.join(opt["out"], stem + ".pt")
    os.makedirs(opt["out"], exist_ok=True)
    if os.path.exists(path) and not opt["smoke"]:
        print(f"{path} exists, nothing to do")
        return
    history, n_par, t0 = [], 0, time.time()
    if spec["head"] is None:
        prior = displacement_prior(opt, dev)

        def logits(d):
            return untrained_logits(arm, d, prior)
    else:
        torch.manual_seed(opt["seed"])
        net = Net(opt, spec).to(dev)
        n_par = sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters())
        adam = torch.optim.AdamW(net.parameters(), lr=opt["lr"], weight_decay=1e-4)
        val = fixed(opt, spec, dev, opt["n_val"], opt["pairs"], 777)
        best, state = float("inf"), None
        every = max(opt["steps"] // 40, 20)
        for step, d in enumerate(stream(opt, spec, dev, 10_000 + opt["seed"]), 1):
            u = step / opt["steps"]
            for g in adam.param_groups:
                g["lr"] = opt["lr"] * min(1, 20 * u) * 0.5 * (1 + math.cos(math.pi * u))
            # the same restriction to occupied sites as in `evaluate`: "is there a
            # flux" is free information and no arm should spend capacity on it
            z = net(d).masked_fill(~d.there, -1e9)
            loss = F.cross_entropy(z, d.y)
            adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            adam.step()
            if step % every == 0 or step == opt["steps"]:
                e = evaluate(net, val, opt, matching=False)
                history.append((step, loss.item(), e["ce"], e["top1"]))
                if e["ce"] < best:
                    best = e["ce"]
                    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                print(
                    f"{stem} step {step:6d} train {loss.item():.3f} val {e['ce']:.3f} "
                    f"top1 {e['top1']:.3f}  [{(time.time() - t0) / step * 1e3:.0f} ms/step]",
                    flush=True,
                )
            if step >= opt["steps"]:
                break
        if state is None:
            raise SystemExit("validation loss never finite: the run diverged")
        net.load_state_dict(state)
        logits = net
    test = {}
    for pairs in map(int, opt["eval_pairs"].split(",")):
        e = evaluate(logits, fixed(opt, spec, dev, opt["n_test"], pairs, 888), opt, True)
        test[pairs] = e
        print(
            f"TEST {stem} par {n_par} pairs {pairs:2d}: CE {e['ce']:.3f} top1 {e['top1']:.3f} "
            f"paired {e['paired']:.3f} decoded {e['decoded']:.3f}",
            flush=True,
        )
    torch.save(
        dict(opt=opt, spec=spec, n_par=n_par, history=history, test=test,
             state=None if spec["head"] is None else state), path,
    )  # fmt: skip
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
