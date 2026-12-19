#!/usr/bin/env bash
# P14 stage 2 (notes/thesis_record.md §11 P14): the K-state spectrum, GELT-2
# against both L-CNNs, where trainability is accuracy. V100, unattended.
#
# Arms (all: 4-level inputs 0,2,4,6, ensemble KS_ENS, K = KS_K outputs, Ky Fan
# loss, from scratch, the trainer's own epochs / patience / selection):
#   gelt_pn    GELT with the covariant pre-norm (--prenorm), d_model 16 — GELT-2
#              as stage 1 left it (κ dropped)
#   lcnn       our L-CNN at A1's settings (lr and init_scale read from its K = 1
#              dump's meta; 3e-3 and 1e-4 there). Not in the default list: at
#              init seeds 1 and 2 every C_kk(0) starts at 1e-10–6e-9, below the
#              loss's 1e-8 floor, and the Ky Fan solve is singular (record P14)
#   lcnn_cal   the same plus --calibrate-c0=1 (per-output readout rescaling;
#              the Ky Fan trace is invariant), tagged _cal — the arm the
#              reading against our L-CNN is made on
#   lcnn_ref   the authors' L-CNN at A2's settings (lr and init_w read from its
#              K = 1 dump's meta), --calibrate-c0=1, now defined per output
#   gelt       plain GELT, attribution only (KS_GELT_SEEDS, default seed 0 —
#              the same stem as `KF_K=8 bash scripts/kyfan_batch.sh`, so P13's
#              planned run and this arm are one file)
# Each run's untrained twin (--random-init=1, same init seed) runs first: it
# takes minutes, it is failure criterion (c), and it catches a broken setup
# (a calibration refusal, an OOM) before hours of training.
#
# Env:
#   KS_K=8  KS_ENS=0  KS_ARMS=gelt_pn,lcnn_cal,lcnn_ref,gelt  KS_SEEDS=0,1,2
#   KS_GELT_SEEDS=0   KS_DRY_RUN=1 (list the phases, no GPU)
#   KS_LCNN_LR / KS_LCNN_INIT, KS_REF_LR / KS_REF_INIT_W override what the K = 1
#   dumps' meta says (and are required if those dumps are not on this machine)
#   PY=python
# Order: seed by seed, every arm at seed s before any arm at s + 1, so a batch
# stopped early still holds complete pairs. Each phase is skipped if its dump
# exists. Cost: ~15 h per GELT run, ~2–4 h per L-CNN run (≈ 3 days at defaults).
#
# Run (repo root, venv, one free GPU):
#   KS_DRY_RUN=1 bash scripts/kstate_shootout.sh
#   mkdir -p logs && nohup bash scripts/kstate_shootout.sh > logs/kstate_shootout.log 2>&1 &
# Readout (offline; also runs at the end):
#   python scripts/kstate_compare.py results/glueball/*_k8_*test_obars.pt results/glueball/*_k8_test_obars.pt

set -u
cd "$(dirname "$0")/.."
mkdir -p logs

PY="${PY:-python}"
K="${KS_K:-8}"
ENS="${KS_ENS:-0}"
ARMS="${KS_ARMS:-gelt_pn,lcnn_cal,lcnn_ref,gelt}"
SEEDS="${KS_SEEDS:-0,1,2}"
GELT_SEEDS="${KS_GELT_SEEDS:-0}"
DRY="${KS_DRY_RUN:-0}"
ENS_FLAG="--ensemble-seed=${ENS}"
COMMON="--resume=0 ${ENS_FLAG} --n-states=${K} --input-smear-levels=0,2,4,6"
stamp() { date "+%F %T"; }

# The K = 1 settings of an L-CNN arm, from its production dump's meta.
#   meta_of <dump> <python expression on m>  → the value, or empty
meta_of() {
  [ -e "$1" ] || { echo ""; return; }
  "${PY}" -c "import torch, sys; m = torch.load(sys.argv[1], weights_only=False)['meta']; print($2)" "$1" 2>/dev/null
}
E1=$([ "${ENS}" = 0 ] && echo "" || echo "_ens${ENS}")
LCNN_K1="results/glueball/best_glueball_lcnn_sm0-2-4-6${E1}_test_obars.pt"
[ -e "${LCNN_K1}" ] || LCNN_K1="dumps/lcnn_shootout/best_glueball_lcnn_sm0-2-4-6${E1}_test_obars.pt"
REF_K1="results/glueball/best_glueball_lcnn_ref_sm0-2-4-6${E1}_test_obars.pt"
LCNN_LR="${KS_LCNN_LR:-$(meta_of "${LCNN_K1}" "m['lr']")}"
LCNN_INIT="${KS_LCNN_INIT:-$(meta_of "${LCNN_K1}" "m['lcnn_geometry']['init_scale']")}"
REF_LR="${KS_REF_LR:-$(meta_of "${REF_K1}" "m['lr']")}"
REF_INIT_W="${KS_REF_INIT_W:-$(meta_of "${REF_K1}" "m['lcnn_geometry']['init_w']")}"

arm_flags() {
  case "$1" in
    gelt)     echo "--d-model=16" ;;
    gelt_pn)  echo "--d-model=16 --prenorm" ;;
    lcnn)     echo "--arch=lcnn --grad-checkpoint=0 --lr=${LCNN_LR} --lcnn-init-scale=${LCNN_INIT}" ;;
    lcnn_cal) echo "--arch=lcnn --grad-checkpoint=0 --lr=${LCNN_LR} --lcnn-init-scale=${LCNN_INIT} --calibrate-c0=1 --run-tag=_cal" ;;
    lcnn_ref) echo "--arch=lcnn_ref --grad-checkpoint=0 --lr=${REF_LR} --lcnn-ref-init-w=${REF_INIT_W} --calibrate-c0=1" ;;
    *) echo "UNKNOWN" ;;
  esac
}

# The dump a set of trainer flags writes — asked of the trainer itself, so the
# stem can never drift from train_glueball's naming.
dump_of() {
  "${PY}" - "$@" <<'EOF'
import sys
sys.path.insert(0, "scripts")
import train_glueball as t
print(t.CHECKPOINT.replace(".pth", "_test_obars.pt"))
EOF
}

echo "[$(stamp)] P14 stage 2: K = ${K}, ensemble ${ENS}, arms ${ARMS}, seeds ${SEEDS} (gelt: ${GELT_SEEDS})"
# A K = 1 setting read as nothing (dump not on this machine) or None is refused:
# the arm would otherwise train at a rate nobody chose.
unset_or_none() { [ -z "$1" ] || [ "$1" = "None" ]; }
for a in ${ARMS//,/ }; do
  f=$(arm_flags "$a")
  case "$f" in *UNKNOWN*) echo "unknown arm '$a'"; exit 2 ;; esac
  if { [ "$a" = "lcnn" ] || [ "$a" = "lcnn_cal" ]; } && { unset_or_none "${LCNN_LR}" || unset_or_none "${LCNN_INIT}"; }; then
    echo "** arm lcnn: its K = 1 lr / init_scale are unknown (${LCNN_K1} missing) — set KS_LCNN_LR and KS_LCNN_INIT"; exit 2
  fi
  if [ "$a" = "lcnn_ref" ] && { unset_or_none "${REF_LR}" || unset_or_none "${REF_INIT_W}"; }; then
    echo "** arm lcnn_ref: its K = 1 lr / init_w are unknown (${REF_K1} missing) — set KS_REF_LR and KS_REF_INIT_W"; exit 2
  fi
  echo "   $a: $f"
done

if [ "${DRY}" != "1" ]; then
  if ! "${PY}" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[$(stamp)] ** CUDA is not available — stopping rather than training on the CPU."
    exit 1
  fi
  export TQDM_MININTERVAL=30
fi

# run_phase <name> <dump> <trainer flags…>
run_phase() {
  local name="$1" dump="$2"; shift 2
  if [ -e "${dump}" ]; then
    echo "[$(stamp)] ── ${name}: done already (${dump})"
    return
  fi
  if [ "${DRY}" = "1" ]; then
    echo "[$(stamp)] ── ${name}: WOULD RUN → ${dump}"
    echo "      ${PY} -u scripts/train_glueball.py $*"
    return
  fi
  echo "[$(stamp)] ── ${name} → logs/${name}.log"
  if "${PY}" -u scripts/train_glueball.py "$@" > "logs/${name}.log" 2>&1 && [ -e "${dump}" ]; then
    echo "[$(stamp)]    OK  ${name}"
  else
    echo "[$(stamp)]    FAILED  ${name} (see logs/${name}.log) — continuing"
  fi
}

DUMPS=()
for s in $(printf '%s\n' ${SEEDS//,/ } ${GELT_SEEDS//,/ } | sort -un); do
  for a in ${ARMS//,/ }; do
    if [ "$a" = "gelt" ]; then
      case ",${GELT_SEEDS}," in *",${s},"*) ;; *) continue ;; esac
    else
      case ",${SEEDS}," in *",${s},"*) ;; *) continue ;; esac
    fi
    # shellcheck disable=SC2046
    set -- ${COMMON} $(arm_flags "$a") --init-seed="${s}"
    twin=$(dump_of "$@" --random-init=1)
    run=$(dump_of "$@")
    run_phase "kstate_k${K}_ens${ENS}_${a}_s${s}_rnd" "${twin}" "$@" --random-init=1
    run_phase "kstate_k${K}_ens${ENS}_${a}_s${s}" "${run}" "$@"
    DUMPS+=("${run}" "${twin}")
  done
done

if [ "${DRY}" = "1" ]; then
  echo "[$(stamp)] dry run: readout would be  ${PY} scripts/kstate_compare.py <the dumps above> --k=${K}"
  exit 0
fi
EXISTING=()
for d in "${DUMPS[@]}"; do [ -e "$d" ] && EXISTING+=("$d"); done
echo "[$(stamp)] readout → logs/kstate_compare_k${K}_ens${ENS}.log"
"${PY}" scripts/kstate_compare.py "${EXISTING[@]}" --k="${K}" \
  --out="results/glueball/kstate_compare_k${K}${E1}" 2>&1 | tee "logs/kstate_compare_k${K}_ens${ENS}.log"
echo "[$(stamp)] done."
