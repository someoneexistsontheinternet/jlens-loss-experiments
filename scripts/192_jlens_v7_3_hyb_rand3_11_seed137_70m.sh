#!/usr/bin/env bash
set -euo pipefail
echo "[192_jlens_v7_3_hyb_rand3_11_anneal85_seed137_70m] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v7_3_r311_anneal85_s137}"
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode hybrid \
  --hybrid-w8-layers "2,5,8,11" --hybrid-w8-kvocab 768 --hybrid-w8-every 1 --hybrid-w8-weight 0.05 \
  --hybrid-w8-start-frac 0.0 --hybrid-w8-flat-end-frac 0.70 --hybrid-w8-end-frac 0.85 --hybrid-w8-upd-every 25 --hybrid-w8-ema 0.90 \
  --jlens-weight 3.07 --jlens-start-step 500 --jlens-flat-end-frac 0.70 --jlens-end-frac 0.85 --jlens-every 1 --jlens-upd-every 10 \
  --abl-enable-early 0 --abl-layer-mode random_3_11 --abl-anchor-layer 9 --abl-max-seqs 64 --abl-active-frac 0.0022 \
  --abl-pool-size 64 --abl-k 8 --abl-window 1 --abl-select-mode greedy_cos \
  --abl-metric euclidean --abl-j-mode true_jacobian --abl-ema 0.35 --abl-jac-samples 12 --abl-norm-w-dir 1 \
  --abl-coalition-norm 0 --abl-live-readout 1 --abl-reuse-clean-nll 0 \
  --abl-pos-mode uniform --abl-loss-kind signed_subspace_ce --abl-detach-rms-scale 1 --abl-exp-beta 4.0 --abl-l1-norm-eps 0.05 --abl-reduction batch_sum \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 2000 --seed 137 --compile 1
