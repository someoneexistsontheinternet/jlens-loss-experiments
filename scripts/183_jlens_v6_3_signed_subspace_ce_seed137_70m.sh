#!/usr/bin/env bash
set -euo pipefail
echo "[183_jlens_v6_3_signed_subspace_ce_seed137_70m] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v6_3_signed_sub_s137}"
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode ablation \
  --jlens-weight 1.5 --jlens-start-step 150 --jlens-flat-end-frac 0.70 --jlens-end-frac 0.85 --jlens-every 3 --jlens-upd-every 50 \
  --abl-enable-early 0 --abl-layer-mode fixed --abl-anchor-layer 9 --abl-active-frac 0.0070 \
  --abl-pool-size 64 --abl-k 8 --abl-window 1 --abl-select-mode greedy_cos \
  --abl-metric euclidean --abl-j-mode true_jacobian --abl-ema 0.92 --abl-jac-samples 8 --abl-norm-w-dir 1 \
  --abl-coalition-norm 0 --abl-live-readout 1 --abl-reuse-clean-nll 0 \
  --abl-pos-mode uniform --abl-loss-kind signed_subspace_ce --abl-detach-rms-scale 1 --abl-exp-beta 4.0 --abl-l1-norm-eps 0.05 --abl-reduction batch_sum \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 2000 --seed 137 --compile 1
