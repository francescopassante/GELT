"""Does an attention field over the WHOLE lattice beat convolution and a hand formula?

Written 2026-12-23 (notes/attention_edge_principles.md §9), readings fixed before any training.

Target: log|det D_W| of 2D U(1) Wilson fermions on an L x L torus at a light bare mass, exact
(dense slogdet). Quenched configurations are sampled exactly: plaquette angles von Mises with the
global constraint, uniform holonomies. Why this target: it is the one measured case where the
static quadratic functional (all pair terms sin F(x) sin F(x+r), any r) leaves real headroom
(R^2 0.73 at m0 = -0.15 against 0.96 at m0 = 0.05), and pairs at r > 2 carry ~9% of the variance,
so the functional has a genuinely far part. The Polyakov loops explain ~1% of the variance.

Every arm reads the same inputs: sin F, cos F and the Polyakov loops through each site (cos, sin,
both directions), and the global invariants (line means of the Polyakov loops, |Q|, Q^2). Same stem, same head (an extensive per-site sum plus an MLP on pooled
features and the globals):

  C    static convolution: 6 dilated residual blocks, the receptive field covers the torus
  CL   C + attention pooling with unary scores ("select the important sites")
  GA   3 conv blocks + 3 GLOBAL self-attention layers over all L^2 sites: content QK plus a
       learned bias per torus displacement
  GF   GA with the attention frozen: logits = displacement bias only, a static global kernel
  SEL  3 conv blocks + a learned score; the top-K sites become tokens at configuration-dependent
       positions; 3 attention layers among them (content QK + displacement bias)
  formula  ridge on 78 hand terms: local cosines, every static sin/cos pair term, holonomies, Q

The static arms carry more parameters than the attention arms (C 70k, GA 55k at C = 24), so any
attention lead is conservative.

Readings (also applied by --mode=readout; do not edit after the numbers exist):
  R-YES  GA or SEL has a lower test MSE than every static arm (C, CL, GF) by >= 3 sigma (paired over
         the test configurations, bootstrap) in EVERY seed, AND its R^2 exceeds the formula's by
         >= 0.02 -> "an attention field over the whole lattice beats convolution and the formula".
  R-HALF ahead of the static arms only, or of the formula only: reported as such.
  R-NO   otherwise.
  Reported, not read: GA - GF (content dependence alone), CL - C (unary selection alone), the
  trend of GA - C with the training-set size (--ntrain), any net against the formula.
Limits stated in advance: one coupling, one size, exact det is cheap at this size, so this tests the
mechanism, not a useful surrogate.

    python scripts/global_attention_logdet.py --mode=gen --seed=1          # one data file (CPU, ~15 s per 12k)
    python scripts/global_attention_logdet.py --mode=formula
    python scripts/global_attention_logdet.py --mode=train --arm=GA --seed=0 --seconds=600
    python scripts/global_attention_logdet.py --mode=readout
    bash scripts/global_attention_batch.sh                                  # everything, V100
"""

import glob
import math
import os
import sys
import time

import numpy as np

OPTIONS = dict(mode="", arm="GA", seed=0, seconds=600.0, ntrain=0, L=12, beta=2.0, m0=-0.15, n=12000,
               ntest=12000, nval=12000, channels=24, k_sel=16, batch=256, lr=2e-3, out="", smoke=0)
ARMS = ("C", "CL", "GA", "GF", "SEL")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def parse(argv):
    """``--name=value`` or ``GALD_NAME``; anything unknown is refused, not ignored."""
    opt = dict(OPTIONS)
    given = {k[5:].lower(): v for k, v in os.environ.items() if k.startswith("GALD_")}
    for a in argv:
        name, _, v = a.lstrip("-").partition("=")
        given[name.replace("-", "_")] = v
    for name, v in given.items():
        if name not in opt or v == "":
            raise SystemExit(f"unknown or valueless option {name!r}; known: {sorted(opt)}")
        opt[name] = type(OPTIONS[name])(v)
    tag = f"L{opt['L']}_b{opt['beta']:g}_m{opt['m0']:g}" + ("_smoke" if opt["smoke"] else "")
    opt["data"] = os.path.join(ROOT, "datasets", "global_attention", tag)
    opt["out"] = opt["out"] or os.path.join(ROOT, "results", "global_attention", tag)
    return opt


# ── data ─────────────────────────────────────────────────────────────────────
def generate(opt):
    """Exact quenched 2D U(1) configurations and exact log|det D_W| (Wilson, r = 1)."""
    L, beta, m0, N = opt["L"], opt["beta"], opt["m0"], opt["n"]
    V = L * L
    rng = np.random.default_rng(opt["seed"])
    I = np.arange(V).reshape(L, L)
    k = 2 * np.pi * np.fft.fftfreq(L)
    lap = (2 - 2 * np.cos(k))[:, None] + (2 - 2 * np.cos(k))[None, :]
    lap[0, 0] = 1

    def links(phi):  # A with curl A = phi (Coulomb gauge), phi summing to zero
        f = np.fft.fft2(phi)
        f[0, 0] = 0
        psi = np.real(np.fft.ifft2(f / lap))
        A = np.stack([psi - np.roll(psi, 1, 1), -(psi - np.roll(psi, 1, 0))])
        c = A[0] + np.roll(A[1], -1, 0) - np.roll(A[0], -1, 1) - A[1]
        if np.abs(c - phi).max() > 1e-9:
            A = -A
        return A

    def sample():
        while True:  # plaquettes independent up to the global constraint, by rejection
            th = rng.vonmises(0, beta, V)
            s = th[:-1].sum()
            th[-1] = -s
            if rng.random() < np.exp(beta * (np.cos(s) - 1)):
                break
        A = links(rng.permutation(th).reshape(L, L))
        A[0] += rng.uniform(0, 2 * np.pi) / L
        A[1] += rng.uniform(0, 2 * np.pi) / L
        return A

    s1 = np.array([[0, 1], [1, 0]], complex)
    s2 = np.array([[0, -1j], [1j, 0]])
    one = np.eye(2)
    x = I.ravel()
    anti = np.where(np.indices((L, L))[0].ravel() == L - 1, -1, 1)  # antiperiodic in direction 0

    def dirac(A):
        U = np.exp(1j * A)
        M = np.zeros((V, 2, V, 2), complex)
        for a in range(2):
            M[x, a, x, a] += m0 + 2
            y = np.roll(I, -1, a).ravel()
            g = (s1, s2)[a]
            u = U[a].ravel() * (anti if a == 0 else 1)
            for i in range(2):
                for j in range(2):
                    M[x, i, y, j] -= 0.5 * (one - g)[i, j] * u
                    M[y, i, x, j] -= 0.5 * (one + g)[i, j] * u.conj()
        return M.reshape(2 * V, 2 * V)

    F = np.zeros((N, L, L), np.float32)
    P = np.zeros((N, 2, L), np.float32)
    Q = np.zeros(N, np.int8)
    Y = np.zeros(N)
    t0 = time.time()
    for n in range(N):
        A = sample()
        p = A[0] + np.roll(A[1], -1, 0) - np.roll(A[0], -1, 1) - A[1]
        F[n] = (p + np.pi) % (2 * np.pi) - np.pi
        Q[n] = round(float(F[n].sum()) / (2 * np.pi))
        Y[n] = np.linalg.slogdet(dirac(A))[1]
        P[n, 0], P[n, 1] = A[0].sum(0), A[1].sum(1)  # Polyakov loops: P0 per line x1, P1 per line x0
    os.makedirs(opt["data"], exist_ok=True)
    path = os.path.join(opt["data"], f"seed{opt['seed']}.npz")
    np.savez_compressed(path, F=F, P=P, Q=Q, Y=Y)
    print(f"{path}: {N} configurations in {time.time() - t0:.0f} s, sd log|det| {Y.std():.3f}, <Q^2> {np.mean(Q.astype(float) ** 2):.2f}")


def load(opt):
    """Seeds 1 and 2 are the test and validation sets; every other seed is training data."""
    files = sorted(glob.glob(os.path.join(opt["data"], "seed*.npz")), key=lambda f: int(f.split("seed")[-1][:-4]))
    byseed = {int(f.split("seed")[-1][:-4]): np.load(f) for f in files}
    if 1 not in byseed or 2 not in byseed or len(byseed) < 3:
        raise SystemExit(f"need seed1 (test), seed2 (val) and training seeds in {opt['data']}")
    order = [1, 2] + [s for s in sorted(byseed) if s > 2]
    cat = lambda k: np.concatenate([byseed[s][k] for s in order])  # noqa: E731
    F, P, Q, Y = cat("F").astype(np.float32), cat("P").astype(np.float32), cat("Q").astype(np.float32), cat("Y")
    n1, n2 = len(byseed[1]["Y"]), len(byseed[2]["Y"])
    te, va, tr = np.arange(min(n1, opt["ntest"])), n1 + np.arange(min(n2, opt["nval"])), np.arange(n1 + n2, len(Y))
    if opt["ntrain"]:
        tr = tr[: opt["ntrain"]]
    mu, sd = Y[tr].mean(), Y[tr].std()
    y = ((Y - mu) / sd).astype(np.float32)
    c0, c1 = np.cos(P[:, 0]).mean(1), np.cos(P[:, 1]).mean(1)
    g = np.stack([c0, c1, c0 * c1, np.abs(Q) / 2, Q ** 2 / 8], 1).astype(np.float32)
    return F, P, Q, y, g, tr, va, te


# ── the hand formula ─────────────────────────────────────────────────────────
def formula(opt):
    F, P, Q, y, g, tr, va, te = load(opt)
    F, Q = F.astype(float), Q.astype(float)
    n, L, _ = F.shape

    def pairs(G):  # Σ_x G(x) G(x+r), symmetrised over the lattice symmetries, every r
        f = np.fft.fft2(G)
        ac = np.fft.ifft2(abs(f) ** 2).real
        return [ac[:, i, j] + ac[:, j, i] + ac[:, i, -j] + ac[:, j, -i] for i in range(L // 2 + 1) for j in range(i + 1) if (i, j) != (0, 0)]

    loc = [np.cos(k * F).sum((1, 2)) for k in (1, 2, 3)]
    sp, cp = pairs(np.sin(F)), pairs(np.cos(F) - np.cos(F).mean((1, 2), keepdims=True))
    c = [[np.cos(k * P[:, d].astype(float)).mean(1) for k in (1, 2, 3)] for d in (0, 1)]  # line means of the Polyakov loops
    hol = c[0] + c[1] + [c[0][a] * c[1][b] for a in range(3) for b in range(3)]
    cols = loc + sp + cp + [abs(Q), Q ** 2] + hol + [h * abs(Q) for h in hol[:4]]
    X = np.stack(cols, 1)
    m, s = X[tr].mean(0), X[tr].std(0) + 1e-12
    X = np.c_[np.ones(n), (X - m) / s]
    best = None
    for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        R = lam * len(tr) * np.eye(X.shape[1])
        R[0, 0] = 0
        w = np.linalg.solve(X[tr].T @ X[tr] + R, X[tr].T @ y[tr])
        v = ((X[va] @ w - y[va]) ** 2).mean()
        if best is None or v < best[0]:
            best = (v, lam, w)
    e = (X[te] @ best[2] - y[te]) ** 2
    os.makedirs(opt["out"], exist_ok=True)
    np.save(os.path.join(opt["out"], f"err_formula_n{len(tr)}.npy"), e)
    print(f"formula: {X.shape[1] - 1} terms, lambda {best[1]:g}, val {best[0]:.4f}, test MSE {e.mean():.4f}, R2 {1 - e.mean() / y[te].var():.4f}")


# ── the networks ─────────────────────────────────────────────────────────────
def train(opt):
    import torch
    import torch.nn as nn

    if opt["arm"] not in ARMS:
        raise SystemExit(f"arm in {ARMS}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not opt["smoke"]:
        raise SystemExit("no CUDA device: refusing to train on the CPU (use --smoke=1 for a plumbing check)")
    torch.manual_seed(opt["seed"])
    rng = np.random.default_rng(100 + opt["seed"])
    F, P, Q, y, g, tr, va, te = load(opt)
    L = F.shape[-1]
    V = L * L
    P0 = np.broadcast_to(P[:, 0][:, None, :], F.shape)  # the Polyakov loop through each site, both directions
    P1 = np.broadcast_to(P[:, 1][:, :, None], F.shape)
    X = torch.tensor(np.stack([np.sin(F), np.cos(F), np.cos(P0), np.sin(P0), np.cos(P1), np.sin(P1)], 1), device=dev)
    g, y = torch.tensor(g, device=dev), torch.tensor(y, device=dev)
    C, H = opt["channels"], 4
    DK = C // H
    ii = torch.arange(V, device=dev)
    REL = ((ii[:, None] // L - ii[None] // L) % L) * L + (ii[:, None] % L - ii[None] % L) % L  # torus displacement index

    def conv(i, o, d=1):
        return nn.Conv2d(i, o, 3, padding=d, dilation=d, padding_mode="circular")

    class Block(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.c1, s.c2 = conv(C, C, d), conv(C, C, 1)

        def forward(s, x):
            return x + s.c2(nn.functional.gelu(s.c1(nn.functional.gelu(x))))

    class Glob(nn.Module):
        """Self-attention among tokens; logits = learned bias per displacement (+ content QK unless frozen)."""

        def __init__(s, frozen):
            super().__init__()
            s.frozen = frozen
            s.b = nn.Parameter(torch.zeros(H, V))
            s.v, s.o = nn.Linear(C, C), nn.Linear(C, C)
            if not frozen:
                s.qk = nn.Linear(C, 2 * C)
            s.n1, s.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
            s.m = nn.Sequential(nn.Linear(C, 2 * C), nn.GELU(), nn.Linear(2 * C, C))

        def forward(s, t, rel):
            B, N, _ = t.shape
            h = s.n1(t)
            lo = (s.b[:, rel].permute(1, 0, 2, 3) if rel.dim() == 3 else s.b[:, rel][None]).expand(B, H, N, N)
            if not s.frozen:
                q, k = s.qk(h).view(B, N, 2, H, DK).unbind(2)
                lo = lo + torch.einsum("bnhd,bmhd->bhnm", q, k) / math.sqrt(DK)
            a = lo.softmax(-1)
            t = t + s.o(torch.einsum("bhnm,bmhd->bnhd", a, s.v(h).view(B, N, H, DK)).reshape(B, N, C))
            return t + s.m(s.n2(t))

    class Net(nn.Module):
        def __init__(s, arm):
            super().__init__()
            s.arm = arm
            s.stem = nn.Sequential(conv(X.shape[1], C), nn.GELU(), conv(C, C))
            s.blocks = nn.Sequential(*[Block(d) for d in (1, 2, 4, 1, 2, 4)[: 6 if arm in ("C", "CL") else 3]])
            if arm in ("GA", "GF", "SEL"):
                s.att = nn.ModuleList([Glob(arm == "GF") for _ in range(3)])
            if arm == "SEL":
                s.score = nn.Linear(C, 1)
            if arm == "CL":
                s.pw, s.pv = nn.Linear(C, H), nn.Linear(C, C)
            s.site = nn.Linear(C, 1)
            s.head = nn.Sequential(nn.Linear(C * (2 if arm in ("CL", "SEL") else 1) + g.shape[1], 64), nn.GELU(), nn.Linear(64, 1))

        def forward(s, x, gg):
            B = x.shape[0]
            t = s.blocks(s.stem(x)).flatten(2).transpose(1, 2)  # (B, V, C)
            pooled = []
            if s.arm in ("GA", "GF"):
                for a in s.att:
                    t = a(t, REL)
            pooled.append(t.mean(1))
            if s.arm == "CL":
                w = s.pw(t).softmax(1)
                pooled.append(torch.einsum("bvh,bvhd->bhd", w, s.pv(t).view(B, V, H, DK)).reshape(B, C))
            if s.arm == "SEL":
                sc = s.score(t)[..., 0]
                idx = sc.topk(opt["k_sel"], 1).indices
                tok = t.gather(1, idx[..., None].expand(-1, -1, C)) * torch.sigmoid(sc.gather(1, idx))[..., None]
                rel = REL[idx[:, :, None], idx[:, None, :]]
                for a in s.att:
                    tok = a(tok, rel)
                pooled.append(tok.mean(1))
            return s.site(t).mean((1, 2)) + s.head(torch.cat(pooled + [gg], 1))[:, 0]

    net = Net(opt["arm"]).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    opt_ = torch.optim.AdamW(net.parameters(), lr=opt["lr"], weight_decay=1e-4)

    def evaluate(ix):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ix), 1000):
                j = torch.tensor(ix[i:i + 1000], device=dev)
                out.append((net(X[j], g[j]) - y[j]) ** 2)
        net.train()
        return torch.cat(out)

    T, step, best, t0, curve = opt["seconds"], 0, (math.inf, None, 0), time.time(), []
    while time.time() - t0 < T:
        fr = (time.time() - t0) / T
        for p_ in opt_.param_groups:
            p_["lr"] = opt["lr"] * min(1, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * fr)) + 0.02)
        j = torch.tensor(rng.choice(tr, opt["batch"]), device=dev)
        loss = ((net(X[j], g[j]) - y[j]) ** 2).mean()
        opt_.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_.step()
        step += 1
        if step % 250 == 0 or time.time() - t0 >= T:
            v = evaluate(va).mean().item()
            curve.append((step, round(time.time() - t0, 1), v))
            if v < best[0]:
                best = (v, {k: w.clone() for k, w in net.state_dict().items()}, step)
    net.load_state_dict(best[1])
    e = evaluate(te).cpu().numpy()
    os.makedirs(opt["out"], exist_ok=True)
    stem = f"{opt['arm']}_s{opt['seed']}_n{len(tr)}"
    np.save(os.path.join(opt["out"], f"err_{stem}.npy"), e)
    np.save(os.path.join(opt["out"], f"curve_{stem}.npy"), np.array(curve))
    print(f"{stem}: {npar} parameters, {step} steps ({1000 * T / max(step, 1):.0f} ms/step), best at {best[2]}, val {best[0]:.4f}, "
          f"test MSE {e.mean():.4f}, R2 {1 - e.mean() / y[te].var().item():.4f}", flush=True)


# ── the readout ──────────────────────────────────────────────────────────────
def readout(opt):
    files = glob.glob(os.path.join(opt["out"], "err_*.npy"))
    if not files:
        raise SystemExit(f"nothing in {opt['out']}")
    runs = {}
    for f in files:
        b = os.path.basename(f)[4:-4]
        if b.startswith("formula"):
            runs.setdefault(("formula", int(b.split("_n")[1])), {})[0] = np.load(f)
        else:
            arm, s, n = b.split("_")
            runs.setdefault((arm, int(n[1:])), {})[int(s[1:])] = np.load(f)
    rng = np.random.default_rng(0)

    def diff(a, b):  # paired MSE difference and its bootstrap sigma
        d = a - b
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(400)]
        return d.mean(), float(np.std(bs))

    sizes = sorted({n for _, n in runs})
    for n in sizes:
        print(f"\n== training set {n}")
        fe = runs.get(("formula", n), {}).get(0)
        for (arm, nn_), seeds in sorted(runs.items()):
            if nn_ != n:
                continue
            for s, e in sorted(seeds.items()):
                vs = diff(e, fe) if fe is not None and arm != "formula" else None
                print(f"  {arm:8s} s{s}  test MSE {e.mean():.4f}" + (f"   vs formula {vs[0]:+.4f} ± {vs[1]:.4f}" if vs else ""))
        verdict = []
        for cand in ("GA", "SEL"):
            if (cand, n) not in runs:
                continue
            ok_static = True
            for s, e in runs[cand, n].items():
                for other in ("C", "CL", "GF"):
                    if (other, n) not in runs or s not in runs[other, n]:
                        ok_static = False
                        print(f"  {cand} s{s}: {other} s{s} missing, not read")
                        continue
                    m, sg = diff(e, runs[other, n][s])
                    print(f"  {cand} - {other}  s{s}: {m:+.4f} ± {sg:.4f}  ({m / sg:+.1f} sigma)")
                    ok_static &= m <= -3 * sg
            ok_formula = fe is not None and all((fe.mean() - e.mean()) >= 0.02 for e in runs[cand, n].values())
            verdict.append(f"{cand}: " + ("R-YES" if ok_static and ok_formula else "R-HALF (static only)" if ok_static else "R-HALF (formula only)" if ok_formula else "R-NO"))
        print("  VERDICT " + "; ".join(verdict) + "   (formula bar: MSE lower by >= 0.02, i.e. R2 + 0.02 on standardised targets)")


def main():
    opt = parse(sys.argv[1:])
    if opt["smoke"]:
        opt.update(n=min(opt["n"], 400), seconds=min(opt["seconds"], 5.0), batch=min(opt["batch"], 32))
    dict(gen=generate, formula=formula, train=train, readout=readout).get(opt["mode"], lambda o: sys.exit("--mode=gen|formula|train|readout"))(opt)


if __name__ == "__main__":
    main()
