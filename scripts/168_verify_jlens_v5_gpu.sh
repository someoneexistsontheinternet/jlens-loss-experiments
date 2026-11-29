#!/usr/bin/env bash
set -euo pipefail
echo "[168_verify_jlens_v5_gpu] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-verify_v5}"
PYTHONPATH=src python3 tools/verify_jlens_ablation.py
