#!/usr/bin/env bash
set -euo pipefail
echo "[186_verify_jlens_v7_gpu] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v7_verify_gpu}"
PYTHONPATH=src python3 tools/verify_jlens_ablation.py
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode hybrid \
  --hybrid-w8-layers "2,5,8,11" --hybrid-w8-kvocab 768 --hybrid-w8-every 1 --hybrid-w8-weight 0.05 \
  --hybrid-w8-start-frac 0.0 --hybrid-w8-flat-end-frac 1.0 --hybrid-w8-end-frac 1.0 --hybrid-w8-upd-every 2 --hybrid-w8-ema 0.90 \
  --jlens-weight 8.44 --jlens-start-step 2 --jlens-flat-end-frac 1.0 --jlens-end-frac 1.0 --jlens-every 1 --jlens-upd-every 2 \
  --abl-enable-early 0 --abl-layer-mode random_3_11 --abl-anchor-layer 9 --abl-max-seqs 48 --abl-active-frac 0.0008 \
  --abl-pool-size 256 --abl-k 16 --abl-window 1 --abl-select-mode kmeans \
  --abl-metric euclidean --abl-j-mode true_jacobian --abl-ema 0.35 --abl-jac-samples 8 --abl-norm-w-dir 1 \
  --abl-coalition-norm 0 --abl-live-readout 1 --abl-reuse-clean-nll 0 \
  --abl-pos-mode uniform --abl-loss-kind signed_subspace_ce --abl-detach-rms-scale 1 --abl-exp-beta 4.0 --abl-l1-norm-eps 0.05 --abl-reduction batch_sum \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 4 --eval-every 4 --log-every 1 --seed 42 --compile 1
