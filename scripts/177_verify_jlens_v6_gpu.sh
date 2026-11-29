#!/usr/bin/env bash
set -euo pipefail
echo "[177_verify_jlens_v6_gpu] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-verify_v6}"
PYTHONPATH=src python3 tools/verify_jlens_ablation.py
