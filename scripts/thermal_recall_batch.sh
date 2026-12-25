#!/usr/bin/env bash
# Colour recall, phase B: phase A's networks on thermal fields (notes/colour_recall.md §5.5), V100.
#
#   RECALL_DRY_RUN=1 PARTS=fields,scout,main bash scripts/thermal_recall_batch.sh   # what would run
#   PARTS=fields,scout bash scripts/thermal_recall_batch.sh   # the ensembles, then 5 short runs
#   PARTS=main         bash scripts/thermal_recall_batch.sh   # everything else, seed by seed
#   python scripts/thermal_recall_readings.py
#
# No sweep: the rates are the ones phase A selected for the same networks on the same
# task. 8000 steps instead of 20000: in phase A GELT had converged by 4000 and the
# two static arms logged in full gained 0.01–0.02 after 8000. A run whose dump exists is skipped, so an
# interrupted batch is resumed by repeating it.
set -euo pipefail
cd "$(dirname "$0")/.."
PARTS=${PARTS:-fields,scout}
SEEDS=${SEEDS:-"0 1 2"}
DRY=${RECALL_DRY_RUN:-0}
unset RECALL_DRY_RUN   # colour_recall.py refuses RECALL_* names it does not know
OUT=results/recall/thermal_nets
RATES="gelt0:1e-2 uniform:1e-2 static:1e-3 lcnn_l:3e-3 frozen:3e-2 gelt:1e-2"
mkdir -p logs $OUT

run() {
  echo "+ python scripts/colour_recall.py $*"
  [ "$DRY" = 1 ] || python -u scripts/colour_recall.py "$@" 2>&1 | tee -a logs/thermal_nets.log
}
net() {  # β arm:rate seed
  run --group=2I --beta="$1" --arm="${2%%:*}" --lr="${2##*:}" --seed="$3" --steps=8000 --eval-pairs=18 --out=$OUT
}

for part in ${PARTS//,/ }; do
  case $part in
    fields)
      if [ "$DRY" != 1 ]; then python scripts/thermal_recall_gate.py --mode=read | grep "GATE B: GO" > /dev/null \
        || { echo "the gate has not said GO on this machine"; exit 1; }; fi
      for b in 9 9.6 9.8 12; do run --group=2I --beta=$b --mode=fields --out=$OUT; done ;;
    scout)
      for b in 12 9.6; do for a in gelt0:1e-2 uniform:1e-2; do net $b $a 0; done; done
      run --group=2I --beta=12 --arm=reader --steps=8000 --eval-pairs=18 --out=$OUT
      if [ "$DRY" != 1 ]; then python scripts/thermal_recall_readings.py --scout=1; fi ;;
    main)
      if [ "$DRY" != 1 ]; then python scripts/thermal_recall_readings.py --scout=1; fi
      for b in 9 9.6 9.8 12; do run --group=2I --beta=$b --arm=reader --steps=8000 --eval-pairs=18 --out=$OUT; done
      for s in $SEEDS; do for b in 12 9.6 9.8 9; do for a in $RATES; do net $b $a $s; done; done; done ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
