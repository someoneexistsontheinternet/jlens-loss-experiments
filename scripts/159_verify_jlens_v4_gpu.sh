#!/usr/bin/env bash
set -euo pipefail
echo "[159_verify_jlens_v4_gpu] Commit: ${GIT_COMMIT_SHA:-local} | Run: ${RUN_ID:-verify_v4}"
PYTHONPATH=src python3 tools/verify_jlens_ablation.py
