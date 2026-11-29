#!/usr/bin/env bash
set -euo pipefail
echo "[188_jlens_v7_1_w8_backbone_seed137_70m] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v7_1_w8_s137}"
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode hybrid \
  --hybrid-w8-layers "2,5,8,11" --hybrid-w8-kvocab 1536 --hybrid-w8-every 2 --hybrid-w8-weight 0.06 \
  --hybrid-w8-start-frac 0.0 --hybrid-w8-flat-end-frac 0.70 --hybrid-w8-end-frac 0.85 --hybrid-w8-upd-every 25 --hybrid-w8-ema 0.90 \
  --jlens-weight 0.0 \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 2000 --seed 137 --compile 1
