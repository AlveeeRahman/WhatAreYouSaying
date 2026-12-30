#!/bin/sh
# Every GPU step of the AYL model study, in the pre-registered order. Each step waits for the shared GPU lock.
# HEAVY points at a wrapper that takes the lock and caps the job, or is empty to run directly.
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
H=${HEAVY:-}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
FROM=${FROM:-cueeval}
run() { name=$1; shift; [ "$name" = "$FROM" ] && FROM=; [ -n "$FROM" ] && { echo "== skip $name"; return 0; }; echo "== $name $(date)"; if [ -n "$H" ]; then $H "$name" "$@"; else "$@"; fi; }
run cueeval $PY experiments/ayl/eval_cues.py
run lieextract $PY experiments/ayl/lie_study.py extract
run liewords $PY experiments/ayl/lie_study.py words
run lieanalyze $PY experiments/ayl/lie_study.py analyze
run cuelargetiny $PY experiments/ayl/train_cues.py --tiny --steps 40 --bs 12 --eval-every 20 --save-every 20 --backbone openai/whisper-large-v3 --ranges wide --matched --grad-checkpointing --out experiments/results/ayl-cues-large-tiny
run cuelarge $PY experiments/ayl/train_cues.py --steps 100000 --lr 2e-5 --backbone openai/whisper-large-v3 --ranges wide --matched --grad-checkpointing --out experiments/results/ayl-cues-large
run cuelargeeval $PY experiments/ayl/eval_cues.py --ckpt experiments/results/ayl-cues-large/best.pt --name cues_large_test
run finefeatures $PY experiments/ayl/lie_finetune.py features
run finenested $PY experiments/ayl/lie_finetune.py nested
run lieanalyze2 $PY experiments/ayl/lie_study.py analyze
run finefinal $PY experiments/ayl/lie_finetune.py final
echo "== done $(date)"
