#!/usr/bin/env bash
# Colour recall, phase A (notes/colour_recall.md §5) on the V100.
#
#   RECALL_DRY_RUN=1 PARTS=gate,scout,sweep bash scripts/colour_recall_batch.sh   # what would run
#   PARTS=gate    bash scripts/colour_recall_batch.sh   # minutes: law, invariance, hours per run
#   PARTS=scout   bash scripts/colour_recall_batch.sh   # 3 runs; stops the study if a static net transfers
#   PARTS=sweep   bash scripts/colour_recall_batch.sh   # three rates per arm, seed 0
#   PARTS=main    bash scripts/colour_recall_batch.sh   # seeds 1 and 2 at the best rates, then the controls
#   PARTS=su3     bash scripts/colour_recall_batch.sh   # SU(3), reported
#   PARTS=density bash scripts/colour_recall_batch.sh   # trained at 4 and 24 candidates, reported
#   python scripts/colour_recall_readings.py
#
# Rates are read off the sweep at the TRAINED distances, by the readings script. If
# it warns that a rate is not bracketed, EXTRA="arm:rate …" PARTS=sweep adds it.
# A run whose dump exists is skipped, so an interrupted batch is resumed by
# repeating it. Nothing but the gate runs until the gate has passed.
set -euo pipefail
cd "$(dirname "$0")/.."
PARTS=${PARTS:-gate}
EXTRA=${EXTRA:-}
DRY=${RECALL_DRY_RUN:-0}
unset RECALL_DRY_RUN   # colour_recall.py refuses RECALL_* names it does not know
mkdir -p logs results/recall
READ="python scripts/colour_recall_readings.py"

run() {
  echo "+ python scripts/colour_recall.py $*"
  [ "$DRY" = 1 ] || python -u scripts/colour_recall.py "$@" 2>&1 | tee -a logs/recall.log
}
# arm:rate pairs from the sweep, or a placeholder when only listing
rates() { if [ "$DRY" = 1 ]; then echo "gelt0:RATE uniform:RATE static:RATE lcnn_l:RATE frozen:RATE lcnn_s:RATE gelt:RATE"; else $READ --rates=1; fi; }
best() { if [ "$DRY" = 1 ]; then echo "BEST_$1:RATE"; else $READ --best="$1"; fi; }

for part in ${PARTS//,/ }; do
  if [ "$part" != gate ] && [ "$DRY" != 1 ]; then $READ --gate=1; fi
  case $part in
    gate)
      run --mode=gate ;;
    scout)  # runs of the sweep itself (same names, so the sweep skips them)
      run --arm=gelt0 --lr=1e-2
      run --arm=static --lr=3e-3
      run --arm=lcnn_l --lr=3e-3
      if [ "$DRY" != 1 ]; then $READ --scout=1; fi ;;
    sweep)
      for a in gelt0 gelt frozen; do
        for lr in 3e-3 1e-2 3e-2; do run --arm=$a --lr=$lr; done
      done
      for a in uniform static lcnn_s lcnn_l; do
        for lr in 1e-3 3e-3 1e-2; do run --arm=$a --lr=$lr; done
      done
      for av in $EXTRA; do run --arm=${av%%:*} --lr=${av##*:}; done ;;
    main)
      list=$(rates)
      for s in 1 2; do
        for av in $list; do run --arm=${av%%:*} --lr=${av##*:} --seed=$s; done
      done
      for a in rule blind; do run --arm=$a; done
      # controls: the best static arm trained on every distance, and with twice the steps
      av=$(best seen); run --arm=${av%%:*} --lr=${av##*:} --near=6
      av=$(best far);  run --arm=${av%%:*} --lr=${av##*:} --steps=40000 ;;
    su3)
      list=$(rates)
      for s in 0 1 2; do
        for av in $list; do
          case ${av%%:*} in gelt0|uniform|static|lcnn_l)
            run --group=SU3 --arm=${av%%:*} --lr=${av##*:} --seed=$s ;; esac
        done
      done
      for a in rule blind; do run --group=SU3 --arm=$a; done ;;
    density)
      list=$(rates)
      for p in 6 36; do for av in $list; do
        case ${av%%:*} in gelt0|uniform|static)
          run --pairs=$p --eval-pairs=6,18,36 --arm=${av%%:*} --lr=${av##*:} ;; esac
      done; done ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
