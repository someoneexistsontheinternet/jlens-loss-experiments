#!/usr/bin/env bash
set -euo pipefail
echo "[174_jlens_v5_3_randpair3_11_telescoped_seed137_70m] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-v5_3_randpair_s137}"
PYTHONPATH=src python3 src/train.py \
  --linear-mode bf16 --jlens-mode ablation \
  --jlens-weight 18.6 --jlens-start-step 150 --jlens-flat-end-frac 0.80 --jlens-end-frac 1.0 --jlens-every 4 --jlens-upd-every 50 \
  --abl-enable-early 1 --abl-layer-mode random_pair_3_11 --abl-active-frac 0.0045 \
  --abl-pool-size 64 --abl-k 8 --abl-window 1 --abl-select-mode greedy_cos \
  --abl-metric euclidean --abl-j-mode true_jacobian --abl-ema 0.92 --abl-jac-samples 6 --abl-norm-w-dir 1 \
  --abl-coalition-norm 0 --abl-hop-norm 1 --abl-live-readout 1 --abl-reuse-clean-nll 0 \
  --abl-pos-mode mid_nll --abl-loss-kind signed_raw_clamped --abl-detach-rms-scale 1 --abl-protect-gold 1 --abl-l1-norm-eps 0.002 --abl-reduction batch_sum \
  --opt muon --muon-lr 0.025 --adam-lr 0.008 --wd 0.01 \
  --micro-batch 256 --batch-tokens 262144 --steps 2000 --seed 137 --compile 1
