#!/usr/bin/env bash
set -euo pipefail
echo "[167_jlens_v4_4_rand3_11_w2_componly_seed137_70m] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v4_4_rand3_11_w2_s137}"
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode ablation \
  --jlens-weight 1.5 --jlens-start-step 150 --jlens-flat-end-frac 0.70 --jlens-end-frac 0.85 --jlens-every 2 --jlens-upd-every 50 \
  --abl-enable-early 0 --abl-layer-mode random_3_11 --abl-active-frac 0.0045 \
  --abl-pool-size 64 --abl-k 8 --abl-window 2 --abl-select-mode greedy_cos \
  --abl-metric euclidean --abl-j-mode true_jacobian --abl-ema 0.95 --abl-jac-samples 32 --abl-norm-w-dir 1 \
  --abl-coalition-norm 0 --abl-live-readout 1 --abl-reuse-clean-nll 0 --abl-comp-only 1 \
  --abl-pos-mode uniform --abl-loss-kind subspace_ce --abl-detach-rms-scale 1 --abl-exp-beta 4.0 --abl-l1-norm-eps 0.05 --abl-reduction batch_sum \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 2000 --seed 137 --compile 1
