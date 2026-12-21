#!/usr/bin/env bash
# The flux-decoding study (notes/flux_decoding.md) on the V100.
#
#   FLUX_DRY_RUN=1 bash scripts/flux_batch.sh          # what would run
#   PARTS=gate  bash scripts/flux_batch.sh             # minutes: read it first
#   PARTS=sweep bash scripts/flux_batch.sh             # the adversaries' rates
#   PARTS=main ADV="deep_96:1e-3 static_256:3e-4" bash scripts/flux_batch.sh
#
# ADV is the pair(s) arm:rate the sweep selected, by validation CE. A run whose
# dump exists is skipped, so an interrupted batch is resumed by repeating it.
set -euo pipefail
cd "$(dirname "$0")/.."
PARTS=${PARTS:-gate}
ADV=${ADV:-}
SEEDS=${SEEDS:-"0 1 2"}
DRY=${FLUX_DRY_RUN:-0}
unset FLUX_DRY_RUN   # flux_decoding.py refuses FLUX_* names it does not know
mkdir -p logs results/flux

run() {
  echo "+ python scripts/flux_decoding.py $*"
  [ "$DRY" = 1 ] || python -u scripts/flux_decoding.py "$@" 2>&1 | tee -a logs/flux.log
}

for part in ${PARTS//,/ }; do
  case $part in
    gate)   # the untrained decoders, and one attention run on the null and on SU(2)
      for g in Z2 Q8 2I SU2; do run --group=$g --arm=blind; run --group=$g --arm=rule; done
      for g in Z2 SU2; do run --group=$g --arm=attn; done ;;
    sweep)  # every static/deep arm gets three rates at the production horizon
      for a in static_64 static_256 staticp_16 body_64 deep_32 deep_96 lcnn; do
        for lr in 3e-4 1e-3 3e-3; do run --group=SU2 --arm=$a --lr=$lr --tag=_sweep_lr$lr; done
      done ;;
    main)
      [ -n "$ADV" ] || { echo "set ADV=\"arm:rate …\" from the sweep"; exit 1; }
      for s in $SEEDS; do for g in SU2 2I Q8 Z2; do
        for a in attn attn_avg attn_dot; do run --group=$g --arm=$a --seed=$s; done
        for av in $ADV; do run --group=$g --arm=${av%%:*} --lr=${av##*:} --seed=$s; done
      done; done ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
