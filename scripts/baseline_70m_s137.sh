#!/usr/bin/env bash
set -euo pipefail
echo "[baseline_70m_s137] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-baseline_70m_s137}"
PYTHONPATH=. python3 train.py \
  --opt muon \
  --muon-lr 0.025 \
  --adam-lr 0.008 \
  --wd 0.01 \
  --micro-batch 256 \
  --batch-tokens 262144 \
  --steps 2000 \
  --seed 137 \
  --compile 1 \
  "$@"
