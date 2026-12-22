#!/usr/bin/env bash
# The corrupted-links study (notes/attention_edge_search.md §5, §8) on the V100.
#
#   SYNC_DRY_RUN=1 PARTS=gate,scout bash scripts/sync_batch.sh   # what would run
#   PARTS=gate,scout bash scripts/sync_batch.sh                  # ~1 h, then read S0
#   PARTS=main bash scripts/sync_batch.sh                        # only if S0 passed
#   PARTS=smoke bash scripts/sync_batch.sh                       # every script, minutes
#
# `main` asks scripts/sync_readings.py which runs are missing (the sweep of every
# arm, its extension when the best rate sits at the edge, then seeds 1 and 2 at the
# chosen rate) until none is, so an interrupted batch resumes by repeating it. It
# refuses to start if S0 failed; FORCE=1 overrides, and that is a deviation to declare.
set -euo pipefail
cd "$(dirname "$0")/.."
PARTS=${PARTS:-gate,scout}
DRY=${SYNC_DRY_RUN:-0}
FORCE=${FORCE:-0}
unset SYNC_DRY_RUN   # the scripts refuse SYNC_* names they do not know
mkdir -p logs results/sync

if [ "$DRY" != 1 ] && [[ "$PARTS" != smoke ]]; then
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA device: refusing to run on the CPU')"
fi

run() {
  echo "+ python scripts/$*"
  [ "$DRY" = 1 ] || python -u scripts/"$@" 2>&1 | tee -a logs/sync.log
}
train() { # geom arm rate seed
  local extra=()
  [ "$1" = graph40 ] && extra=(--transfer=graph100)
  run sync_train.py --geom="$1" --arm="$2" --lr="$3" --seed="$4" ${extra[@]+"${extra[@]}"}
}

missing() { # run what sync_readings.py says is missing, until nothing is
  local list
  while :; do
    list=$(python scripts/sync_readings.py --todo=1 "$@")
    [ -n "$list" ] || break
    while read -r g a lr s; do train "$g" "$a" "$lr" "$s" </dev/null; done <<< "$list"
    [ "$DRY" = 1 ] && { echo "(then an extension wherever the best rate sits at the edge, and the other seeds)"; break; }
  done
  return 0
}

for part in ${PARTS//,/ }; do
  case $part in
    smoke)
      for g in graph40 torus3; do run sync_references.py --geom=$g --smoke=1; done
      for a in attn loops static; do run sync_train.py --geom=graph40 --arm=$a --smoke=1; done
      for a in attn lcnn gelt; do run sync_train.py --geom=torus3 --arm=$a --smoke=1; done
      [ "$DRY" = 1 ] || python scripts/sync_readings.py --smoke=1 || true ;;
    gate)
      for g in graph40 graph100 torus3; do
        if [ -f results/sync/refs_$g.pt ]; then echo "refs_$g.pt exists, skipped"; continue; fi
        run sync_references.py --geom=$g
      done ;;
    scout)
      missing --only=graph40:attn --seeds=1
      [ "$DRY" = 1 ] || python scripts/sync_readings.py --scout=1 | tee -a logs/sync.log || true ;;
    main)
      if [ "$DRY" != 1 ] && [ "$FORCE" != 1 ]; then
        python scripts/sync_readings.py --scout=1 || { echo "S0 not passed: main refused"; exit 1; }
      fi
      missing
      [ "$DRY" = 1 ] || python scripts/sync_readings.py | tee -a logs/sync.log ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
