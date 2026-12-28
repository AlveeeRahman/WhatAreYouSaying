#!/bin/sh
# Rebuild every AYL result file in experiments/results/ayl from the scripts, in the order they depend on each other.
# Run from the repository root with the project's Python. The audit steps need the Real-life Trial set unpacked in
# experiments/cache/ayl-trial (never committed). Every script uses fixed seeds.
set -eu
PY=${PY:-python}
$PY experiments/ayl/validate_measures.py dev 12
$PY experiments/ayl/validate_measures.py test 40
$PY experiments/ayl/validate_scoring.py
$PY experiments/ayl/validate_explain.py 10
$PY experiments/ayl/validate_runner.py 15
if [ -d experiments/cache/ayl-trial/Real-life_Deception_Detection_2016 ]; then
  $PY experiments/ayl/audit_trial.py
  $PY experiments/ayl/audit_sensitivity.py
  $PY experiments/ayl/audit_diagnostics.py
fi
