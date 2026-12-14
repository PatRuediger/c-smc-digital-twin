#!/bin/sh
# Run-disjoint check: three training seeds per split, train then evaluate.
# Run from the repository root with EXP09_ROOT set and both datasets materialised
# (run_disjoint.py materialize --split run / --split frame).
PY=${PY:-python}
M=methods_comparison.run_disjoint_check.run_disjoint
for s in 0 1 2; do
  for sp in run frame; do
    $PY -m $M train --split $sp --seed $s && $PY -m $M eval --split $sp --seed $s || echo "FAILED $sp $s"
  done
done
echo "chain finished"
