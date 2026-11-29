#!/usr/bin/env python3
"""
Commit-pinned Featherless MI325X job submitter.
  1. Verifies zero secrets via tools/secret_scan.py.
  2. Verifies git working tree is clean & pushed to origin/main so exact COMMIT_SHA is reproducible on GitHub.
  3. Submits a 1x MI325X Run Job (`--gpu-type mi325x --gpu-count 1 --volume jlens-data:/data`) with ZERO local env secrets.
  Supports both `.py` entrypoints (e.g. `train.py` or standalone variant `.py` files) and `.sh` scripts.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_URL  = "https://github.com/someoneexistsontheinternet/jlens-loss-experiments.git"
FLS_BIN   = os.environ.get("FEATHERLESS_BIN", str(Path.home() / ".local/bin/featherless-cloud"))


def sh(cmd: list[str], check: bool = True) -> str:
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if check and r.returncode != 0:
        sys.stderr.write(f"[sh error] cmd={' '.join(cmd)}\nstdout: {r.stdout}\nstderr: {r.stderr}\n")
        raise subprocess.CalledProcessError(r.returncode, cmd, output=r.stdout, stderr=r.stderr)
    return r.stdout.strip()


def sanitize_job_name(raw: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:63].strip("-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="Relative path to .py entrypoint or .sh script (e.g. train.py or scripts/baseline_70m_s42.sh)")
    ap.add_argument("--name", default=None, help="Optional Featherless job name")
    ap.add_argument("--volume", default="jlens-data:/data")
    ap.add_argument("--template", default="rocm-pytorch")
    ap.add_argument("--timeout", type=int, default=14400, help="Job timeout seconds (default 4h)")
    ap.add_argument("--wait", action="store_true", help="Stream job attached instead of --detach")
    ap.add_argument("--auto-commit", action="store_true", help="Auto commit & push changes before submitting")
    ap.add_argument("extra_args", nargs=argparse.REMAINDER, help="Optional extra args passed after `--` to target")
    args = ap.parse_args()

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    # 1. Secret scan
    rc = subprocess.call([sys.executable, str(REPO_ROOT / "tools/secret_scan.py")], cwd=REPO_ROOT)
    if rc != 0:
        sys.exit(rc)

    target_rel = str(Path(args.target))
    if not (REPO_ROOT / target_rel).is_file():
        sys.exit(f"Target not found: {target_rel}")

    status_lines = [
        ln for ln in sh(["git", "status", "--porcelain"]).splitlines()
        if ln.strip() and not ln.strip().endswith(("runs/submissions.jsonl", "runs/manifest.jsonl"))
    ]
    status = "\n".join(status_lines)
    if status:
        if args.auto_commit:
            sh(["git", "add", "-A"])
            if subprocess.call([sys.executable, str(REPO_ROOT / "tools/secret_scan.py")], cwd=REPO_ROOT) != 0:
                sys.exit(1)
            sh(["git", "commit", "-m", f"exp: prepare {target_rel}"])
            sh(["git", "push", "origin", "main"])
        else:
            sys.exit(f"Uncommitted changes present! Commit & push first (or pass --auto-commit):\n{status}")
    else:
        sh(["git", "push", "origin", "main"])

    commit_sha = sh(["git", "rev-parse", "HEAD"])
    sha7       = commit_sha[:7]
    stem       = Path(target_rel).stem
    run_id     = sanitize_job_name(args.name or f"{stem}-{sha7}-{int(time.time()) % 100000}")

    extra_quoted = (" " + " ".join(shlex.quote(a) for a in extra)) if extra else ""
    if target_rel.endswith(".py"):
        launch_line = f"PYTHONPATH=. python3 {shlex.quote(target_rel)}{extra_quoted}"
    else:
        launch_line = f"bash {shlex.quote(target_rel)}{extra_quoted}"

    remote_bootstrap = (
        f"set -euo pipefail; "
        f"export RUN_ID={shlex.quote(run_id)} GIT_COMMIT_SHA={shlex.quote(commit_sha)} ATTEMPT_SCRIPT={shlex.quote(target_rel)} DATA_ROOT=/data; "
        f"mkdir -p /data/logs /data/checkpoints /tmp/work; "
        f"cd /tmp/work && rm -rf repo && git clone --quiet {shlex.quote(REPO_URL)} repo && cd repo; "
        f"git checkout --quiet {shlex.quote(commit_sha)}; "
        f"test \"$(git rev-parse HEAD)\" = {shlex.quote(commit_sha)}; "
        f"{launch_line}"
    )

    cmd = [
        FLS_BIN, "exec",
        "--name", run_id,
        "--template", args.template,
        "--gpu-type", "mi325x",
        "--gpu-count", "1",
        "--volume", args.volume,
        "--timeout", str(args.timeout),
        "--non-interactive",
    ]
    if not args.wait:
        cmd.append("--detach")
    cmd.extend(["--", "bash", "-lc", remote_bootstrap])

    print(f"[submit] Launching {run_id} @ commit {commit_sha} -> {launch_line}")
    out = sh(cmd)
    print(f"[submit] Featherless output: {out}")

    runs_dir = REPO_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    launch_rec = {
        "event": "submitted",
        "run_id": run_id,
        "job_output": out.splitlines()[-1] if out else "",
        "commit_sha": commit_sha,
        "script": target_rel,
        "extra_args": extra,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(runs_dir / "submissions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(launch_rec) + "\n")


if __name__ == "__main__":
    main()
