#!/bin/sh
# runs 09_strict_cv.py for 4 models x 5 folds, P jobs in parallel (default 5 x 2 threads)
# usage: sh 09_run_strict.sh <python>
cd "$(dirname "$0")"; PY=${1:-python3}; P=${P:-5}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 THREADS=2
i=0
for m in "GP tree" "GP DNA 4-gene" "GP DNA MiFish" "GP taxonomy"; do
  for k in 0 1 2 3 4; do
    "$PY" 09_strict_cv.py "$m" $k &
    i=$((i+1)); [ $((i % P)) -eq 0 ] && wait
  done
done
wait; echo ALLDONE
