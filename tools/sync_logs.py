#!/usr/bin/env python3
"""
Pulls compressed `/data/logs/*.jsonl.gz` from `vol://jlens-data/logs` into `./logs/`,
rebuilds `runs/manifest.jsonl`, and prints MI325X GPU-hour usage & val_ce summary.
"""
import argparse
import gzip
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR  = REPO_ROOT / "logs"
MANIFEST  = REPO_ROOT / "runs/manifest.jsonl"
FLS_BIN   = os.environ.get("FEATHERLESS_BIN", str(Path.home() / ".local/bin/featherless-cloud"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true", help="Parse existing local logs/ without calling volume sync")
    ap.add_argument("--prefix", default="", help="Optional filename prefix filter when printing table")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_download:
        subprocess.run(
            [FLS_BIN, "volume", "sync", "--mode", "download", "--force", "--mkdirs", "--include", "*.jsonl.gz",
             str(LOGS_DIR), "vol://jlens-data/logs", "--non-interactive"],
            cwd=REPO_ROOT, check=False,
        )

    records = []
    tot_gpu_h = 0.0

    for gz_path in sorted(LOGS_DIR.glob("*.jsonl.gz")):
        meta, summary, last_step = {}, {}, {}
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    tp = obj.get("type")
                    if tp == "meta":
                        meta = obj
                    elif tp == "step":
                        last_step = obj
                    elif tp == "summary":
                        summary = obj
        except Exception as e:
            print(f"[warn] Could not parse {gz_path.name}: {e}")
            continue

        gpu_s = float(summary.get("elapsed_s", last_step.get("elapsed_s", 0.0)))
        gpu_h = gpu_s / 3600.0
        tot_gpu_h += gpu_h

        rec = {
            "log_file": gz_path.name,
            "run_id": meta.get("run_id", gz_path.stem),
            "commit_sha": meta.get("commit_sha", "unknown"),
            "script": meta.get("script") or "train.py",
            "kind": meta.get("kind", summary.get("kind", "train_70m")),
            "seed": meta.get("seed", None),
            "opt": meta.get("opt", ""),
            "lr": meta.get("lr", None),
            "wd": meta.get("wd", None),
            "toks_per_step": meta.get("toks_per_step", None),
            "steps_done": summary.get("steps", last_step.get("step", 0)),
            "val_ce": summary.get("val_ce", last_step.get("val_ce", None)),
            "tok_per_s": summary.get("tok_per_s", last_step.get("tok_per_s", None)),
            "ms_per_step": summary.get("ms_per_step", last_step.get("ms_per_step", None)),
            "mean_ms_per_step": summary.get("mean_ms_per_step", None),
            "elapsed_s": round(gpu_s, 2),
            "gpu_hours": round(gpu_h, 4),
        }
        records.append(rec)

    with open(MANIFEST, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    shown = [r for r in records if not args.prefix or r["log_file"].startswith(args.prefix) or str(r["run_id"]).startswith(args.prefix)]
    print("=" * 118)
    print(f" MI325X RUN SUMMARY | Total synced logs: {len(records)} ({tot_gpu_h:.3f} GPU-h) | Showing: {len(shown)}")
    print("=" * 118)
    print(f"{'Run ID':34s} | {'SHA':7s} | {'Script':24s} | {'Seed':>4s} | {'Steps':>5s} | {'Val CE':>8s} | {'ms/st':>7s} | {'tok/s':>8s} | {'GPU-h':>6s}")
    print("-" * 118)
    for r in shown:
        sd_s = f"{int(r['seed']):4d}" if isinstance(r["seed"], int) else "   -"
        v_s  = f"{r['val_ce']:8.5f}" if isinstance(r["val_ce"], (int, float)) else "       -"
        ms_s = f"{r['ms_per_step']:7.1f}" if isinstance(r["ms_per_step"], (int, float)) else "      -"
        tk_s = f"{r['tok_per_s']/1e3:7.1f}k" if isinstance(r["tok_per_s"], (int, float)) else "       -"
        print(f"{str(r['run_id'])[:34]:34s} | {str(r['commit_sha'])[:7]:7s} | {Path(str(r['script'])).name[:24]:24s} | "
              f"{sd_s} | {int(r['steps_done'] or 0):5d} | {v_s} | {ms_s} | {tk_s} | {r['gpu_hours']:6.3f}")
    print("=" * 118)


if __name__ == "__main__":
    main()
