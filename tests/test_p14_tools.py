"""P14's instruments (notes/thesis_record.md §11 P14), before any of them runs.

* ``train_glueball.calibrate_head_rows`` — the K-output C(0) calibration the
  authors' L-CNN needs at K = 8: every output lands on the target, and the Ky
  Fan trace (a GL(K) invariant of the span) does not move.
* ``hs_tails_readout`` — the robust outlier statistic finds injected spikes that
  a std-based z would hide behind, the top-1 share and the exact tests are right,
  and end to end it fails exactly the contaminated operators.
* ``kstate_compare`` — end to end on independent AR(1) modes (an exact
  transfer-matrix spectrum): the purer arm wins R-G1, a spiked run fails, an
  untrained twin is read as one.
"""

import math
import os
import subprocess
import sys

import pytest
import torch

from gelt.glueball import kyfan_trace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _import(name):
    """A script module, imported with an empty argv and without leaking state:
    ``spectrum_readout`` (behind ``kstate_compare``) sets torch's default dtype
    to float64 at import, which would change every test collected after this
    file."""
    argv, dtype = sys.argv, torch.get_default_dtype()
    sys.argv = argv[:1]
    try:
        return __import__(name)
    finally:
        sys.argv = argv
        torch.set_default_dtype(dtype)


def _ar(m, B, Nt, gen):
    rho = math.exp(-m)
    x = torch.zeros(B, Nt, dtype=torch.float64)
    x[:, 0] = torch.randn(B, generator=gen, dtype=torch.float64)
    for t in range(1, Nt):
        x[:, t] = rho * x[:, t - 1] + math.sqrt(1 - rho**2) * torch.randn(
            B, generator=gen, dtype=torch.float64)
    return x


# ── the K-output calibration ──────────────────────────────────────────────────
def test_calibrate_head_rows_sets_every_output_and_keeps_the_trace():
    tg = _import("train_glueball")
    gen = torch.Generator().manual_seed(0)
    b, Lt, sites, hidden, K = 6, 24, 27, 5, 4
    feats = torch.randn(b, Lt, sites, hidden, generator=gen, dtype=torch.float64)
    head = torch.nn.Linear(hidden, K).double()
    with torch.no_grad():
        head.weight.mul_(torch.tensor([1e5, 1e-3, 1.0, 30.0], dtype=torch.float64)[:, None])

    def obar():
        return head(feats).sum(dim=2)  # zero momentum: Ō is linear in the head's rows

    with torch.no_grad():
        before = obar()
        lam, c0 = tg.calibrate_head_rows(head, before, 2.5)
        after = obar()
    assert torch.allclose(tg.per_output_c0(after), torch.full((K,), 2.5, dtype=torch.float64),
                          rtol=1e-10)
    assert torch.allclose(lam, (2.5 / c0).sqrt())

    def trace(o):
        d = o - o.mean(dim=(0, 1))
        C = [torch.einsum("btk,btl->kl", d.roll(-dt, dims=1), d) / (b * Lt) for dt in (0, 1)]
        C = [0.5 * (M + M.T) for M in C]
        return kyfan_trace(C[0], C[1])

    assert torch.allclose(trace(before), trace(after), rtol=1e-8)


@pytest.mark.skipif(not torch.backends.mps.is_available() and not torch.cuda.is_available(),
                    reason="needs a second device")
def test_calibrate_head_rows_works_with_the_head_on_another_device():
    """Ō arrives on the CPU while the head is on the training device — the
    case that failed on the V100 at P14 stage 2 (cuda:0 and cpu)."""
    tg = _import("train_glueball")
    dev = "cuda" if torch.cuda.is_available() else "mps"
    head = torch.nn.Linear(3, 2).to(dev)  # float32: MPS has no float64
    obar = torch.randn(4, 24, 2, dtype=torch.float64) * torch.tensor([10.0, 0.1], dtype=torch.float64)
    w0 = head.weight.detach().cpu().clone()
    with torch.no_grad():  # as in train_glueball.main
        lam, _ = tg.calibrate_head_rows(head, obar, 1.0)
    assert head.weight.device.type == dev
    assert torch.allclose(head.weight.detach().cpu(), w0 * lam.float()[:, None], rtol=1e-6)


def test_calibrate_head_rows_refuses_a_constant_output():
    tg = _import("train_glueball")
    head = torch.nn.Linear(3, 2).double()
    obar = torch.ones(4, 24, 2, dtype=torch.float64) * 404.0
    obar[..., 0] += torch.randn(4, 24, dtype=torch.float64)
    # output 1: ⟨Ō⟩ = 404 with fluctuations at round-off size (the authors' arm
    # at init_w = 1.0, notes/lcnn_reference_switch.md §7) — small is not scale
    obar[..., 1] += 1e-6 * torch.randn(4, 24, dtype=torch.float64)
    with pytest.raises(SystemExit, match="round-off"):
        tg.calibrate_head_rows(head, obar, 1.0)
    # and an exactly constant one is refused before that, as degenerate
    obar[..., 1] = 404.0
    with pytest.raises(SystemExit, match="not a scale"):
        tg.calibrate_head_rows(head, obar, 1.0)


# ── the tails readout ─────────────────────────────────────────────────────────
def test_robust_z_sees_what_a_std_z_hides():
    rd = _import("hs_tails_readout")
    gen = torch.Generator().manual_seed(1)
    x = 55 + torch.randn(2000, 24, generator=gen, dtype=torch.float64)
    x[[27, 157, 349], 5] = torch.tensor([1.6e4, 3e7, 4.2e10], dtype=torch.float64)
    z = rd.robust_z(x)
    assert set(torch.nonzero(z > 10).flatten().tolist()) == {27, 157, 349}
    # the naive z, inflated by the spike it is meant to find, sees one of three
    naive = ((x - x.mean()).abs() / x.std()).amax(dim=1)
    assert int((naive > 10).sum()) < 3
    assert rd.top1_share(x) > 0.99


def test_exact_tests():
    rd = _import("hs_tails_readout")
    # 0 of 5 against 4 of 7 failing: P(X ≤ 0) = C(7,4)/C(12,4) = 35/495
    assert math.isclose(rd.fisher_one_sided(0, 5, 4, 3), 35 / 495, rel_tol=1e-12)
    assert math.isclose(rd.fisher_one_sided(5, 0, 0, 7), 1.0)
    assert abs(rd.poisson_upper95(0) - (-math.log(0.05))) < 1e-6
    assert 6.2 < rd.poisson_upper95(2) < 6.4


def test_tails_readout_end_to_end(tmp_path):
    gen = torch.Generator().manual_seed(2)
    N, Nt = 2000, 24
    clean = 55 + _ar(0.33, N, Nt, gen) + 0.3 * torch.randn(N, Nt, generator=gen, dtype=torch.float64)
    dirty = clean.clone()
    dirty[[27, 157, 349], 5] = torch.tensor([1.6e4, 3e7, 4.2e10], dtype=torch.float64)
    basis = torch.stack([clean + 0.5 * torch.randn(N, Nt, generator=gen, dtype=torch.float64)
                         for _ in range(4)])
    blob = {"obars": {"g": clean, "l": dirty, "r": clean.clone()}, "Obar_basis": basis,
            "nets": {"g": {"arch": "gelt", "n_states": 1, "ensemble_seed": 0},
                     "l": {"arch": "lcnn", "n_states": 1, "ensemble_seed": 0},
                     "r": {"arch": "lcnn_ref", "n_states": 1, "ensemble_seed": 0}},
            "meta": {"seed": 1003, "n_skip": 5, "smoke": True}}
    torch.save(blob, tmp_path / "t.pt")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "hs_tails_readout.py"),
                    f"--in={tmp_path / 't.pt'}", f"--out={tmp_path / 'r'}", "--blocks=50"],
                   check=True, capture_output=True, cwd=ROOT)
    out = torch.load(tmp_path / "r.pt", weights_only=False)
    res = out["results"]
    assert not res["g"]["fails"] and not res["r"]["fails"] and res["l"]["fails"]
    assert res["l"]["outputs"][0]["n_out"] == 3 and res["g"]["outputs"][0]["n_out"] == 0
    # pairs: the spiked net is compared on the configurations neither flags, so
    # against an identical clean series the difference is exactly zero
    pairs = {(g, lb): (d, e) for g, lb, d, e in out["pairs"]}
    assert set(pairs) == {("g", "l"), ("g", "r")}
    assert abs(pairs[("g", "l")][0]) < 1e-12 and abs(pairs[("g", "r")][0]) < 1e-12
    # …and a zero difference with zero error is not counted as "GELT ≤ −3σ"
    txt = (tmp_path / "r.txt").read_text()
    assert "against our L-CNN in 0 of 1 pairs" in txt
    # P7's criterion: the spike fails, the clean nets beat the noisier classical basis
    assert out["p7"] == {"g": False, "l": True, "r": False}


# ── the K-state comparison ────────────────────────────────────────────────────
def test_kstate_compare_end_to_end(tmp_path):
    gen = torch.Generator().manual_seed(3)
    B, Nt, K = 400, 24, 3
    modes = torch.stack([_ar(m, B, Nt, gen) for m in (0.31, 0.62, 0.75)], -1)
    contam = torch.stack([_ar(1.5, B, Nt, gen) for _ in range(K)], -1)
    basis = torch.randn(4, B, Nt, generator=gen, dtype=torch.float64)

    def mix():
        return torch.randn(K, K, generator=gen, dtype=torch.float64)

    def dump(name, obars, arch, seed, rnd=False, prenorm=False):
        # train_glueball's layout: (K, configurations, Nt), like Obar_basis
        obars = obars.permute(2, 0, 1).contiguous()
        torch.save({"gelt_obars": obars, "gelt_obar": obars[0], "Obar_basis": basis,
                    "meta": {"n_states": K, "arch": arch, "init_seed": seed, "ensemble_seed": 0,
                             "random_init": rnd, "prenorm": prenorm, "static_kernel": False,
                             "alpha_mode": "softmax", "jack_block": 10}},
                   tmp_path / f"{name}_test_obars.pt")

    for s in range(3):
        dump(f"pn{s}", modes @ mix() + 0.2 * contam @ mix(), "gelt", s, prenorm=True)
        dump(f"lc{s}", modes @ mix() + 0.8 * contam @ mix(), "lcnn", s)
        dump(f"pnr{s}", contam @ mix() + 0.05 * modes, "gelt", s, rnd=True, prenorm=True)
    spiky = modes @ mix() + 0.2 * contam @ mix()
    spiky[17, 3, 1] = 1e6  # (configuration, t, output): dump() transposes it
    dump("ref0", spiky, "lcnn_ref", 0)
    files = sorted(str(p) for p in tmp_path.glob("*_test_obars.pt"))
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "kstate_compare.py"), *files,
                    "--k=3", f"--out={tmp_path / 'c'}"], check=True, capture_output=True, cwd=ROOT)
    out = torch.load(tmp_path / "c.pt", weights_only=False)
    assert out["verdicts"]["lcnn"] == "R-G1"
    assert out["failures"][("lcnn_ref", 0)]["fail"]
    assert not any(out["failures"][("gelt_pn", s)]["fail"] for s in range(3))
    # the twin criterion is evaluated (and passed) where a twin exists, n/a otherwise
    assert out["failures"][("gelt_pn", 0)]["twin_flat"] is False
    assert out["failures"][("lcnn", 0)]["twin_flat"] is None
    # ΣÊ(1) of a clean span sits near the true Σ m_n = 1.68 and above it (variational)
    keys = out["keys"]
    s = out["central"][keys.index("run:gelt_pn_s0|sumE1")].item()
    assert 1.68 - 0.05 < s < 1.68 + 0.6

    # a dump in the transposed layout is refused, not read
    bad = torch.load(tmp_path / "pn0_test_obars.pt", weights_only=False)
    bad["gelt_obars"] = bad["gelt_obars"].permute(1, 2, 0).contiguous()
    (tmp_path / "bad").mkdir()
    torch.save(bad, tmp_path / "bad" / "pn0_test_obars.pt")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "kstate_compare.py"),
                        str(tmp_path / "bad" / "pn0_test_obars.pt"), "--k=3",
                        f"--out={tmp_path / 'bad' / 'c'}"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "expected (K = 3" in (r.stdout + r.stderr)


def test_arm_labels_separate_the_calibrated_l_cnn():
    kc = _import("kstate_compare")
    assert kc.arm_of({"arch": "lcnn"}) == "lcnn"
    assert kc.arm_of({"arch": "lcnn", "calibrate_c0": True}) == "lcnn_cal"
    # calibration is the authors' arm's standard setting, not a separate arm
    assert kc.arm_of({"arch": "lcnn_ref", "calibrate_c0": True}) == "lcnn_ref"
    assert kc.arm_of({"arch": "gelt", "prenorm": True}) == "gelt_pn"
