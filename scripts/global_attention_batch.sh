#!/usr/bin/env bash
# Global attention over the whole lattice against convolution and a hand formula, on the exact
# light-quark log|det| of 2D U(1) (scripts/global_attention_logdet.py; readings in its docstring).
#
#   GALD_DRY_RUN=1 bash scripts/global_attention_batch.sh   # what would run
#   nohup bash scripts/global_attention_batch.sh > logs/global_attention.log 2>&1 &
#
# Data: seed 1 = test, seed 2 = validation, seeds 3..10 = 96k training configurations (CPU, parallel).
# Main: 5 arms x 3 seeds x SECONDS each on the full training set (~2.5 h at 600 s).
# Scaling, reported only: C and GA at 12k and 36k training configurations, seed 0.
# A run whose output exists is skipped, so an interrupted batch resumes by repeating it.
set -euo pipefail
cd "$(dirname "$0")/.."
DRY=${GALD_DRY_RUN:-0}; SECONDS_PER_RUN=${SECONDS_PER_RUN:-600}
unset GALD_DRY_RUN
mkdir -p logs
run() { echo "+ python scripts/global_attention_logdet.py $*"; [ "$DRY" = 1 ] || python -u scripts/global_attention_logdet.py "$@"; }
OUT=results/global_attention/L12_b2_m-0.15; DATA=datasets/global_attention/L12_b2_m-0.15
if [ "$DRY" != 1 ]; then
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no CUDA device: refusing to run on the CPU')"
fi
for s in 1 2 3 4 5 6 7 8 9 10; do
  [ -f "$DATA/seed$s.npz" ] || { if [ "$DRY" = 1 ]; then echo "+ gen seed $s"; else python scripts/global_attention_logdet.py --mode=gen --seed=$s & fi; }
done
wait
for n in 0 12000 36000; do
  tag=$([ $n = 0 ] && echo 96000 || echo $n)
  [ -f "$OUT/err_formula_n$tag.npy" ] || run --mode=formula --ntrain=$n
done
for arm in C CL GA GF SEL; do for s in 0 1 2; do
  [ -f "$OUT/err_${arm}_s${s}_n96000.npy" ] || run --mode=train --arm=$arm --seed=$s --seconds=$SECONDS_PER_RUN
done; done
for n in 12000 36000; do for arm in C GA; do
  [ -f "$OUT/err_${arm}_s0_n$n.npy" ] || run --mode=train --arm=$arm --seed=0 --ntrain=$n --seconds=$SECONDS_PER_RUN
done; done
run --mode=readout
