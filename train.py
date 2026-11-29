#!/usr/bin/env python3
"""Base 71.38M BF16 NanoGPT training entrypoint on FineWeb-10B."""
import argparse
import math
import os
import time
from pathlib import Path
import numpy as np
import torch

from src import (
    CompressedJSONLLogger,
    HybridMuonAdamW,
    NanoGPT70M,
    NanoGPT70MConfig,
    ShardedBatchStream,
    evaluate_val,
    fast_clip_grad_norm_,
    load_fineweb_shard,
    wsd_lr_mult,
)


def parse_base_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DATA_ROOT", "/data") + "/fineweb10B")
    ap.add_argument("--log-dir",  default=os.environ.get("DATA_ROOT", "/data") + "/logs")
    ap.add_argument("--opt", default="muon", choices=["muon", "adamw"])
    ap.add_argument("--muon-lr", type=float, default=0.025)
    ap.add_argument("--adam-lr", type=float, default=0.008)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--micro-batch", type=int, default=256)
    ap.add_argument("--batch-tokens", type=int, default=262144)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce-backend", default="triton", choices=["triton", "eager"])
    ap.add_argument("--ce-chunk-sz", type=int, default=16384)
    ap.add_argument("--fused-block-ops", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_base_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 64

    data_dir = Path(args.data_dir)
    val_arr  = load_fineweb_shard(data_dir / "fineweb_val_000000.bin")
    tr_paths = sorted(data_dir.glob("fineweb_train_*.bin"))
    assert tr_paths, f"No fineweb_train_*.bin found in {data_dir}"
    tr_shards = [load_fineweb_shard(p) for p in tr_paths]

    cfg = NanoGPT70MConfig(
        seq_len=args.seq_len,
        ce_backend=args.ce_backend,
        ce_chunk_sz=args.ce_chunk_sz,
        fused_block_ops=bool(args.fused_block_ops),
    )
    raw_model = NanoGPT70M(cfg).to(device)
    n_tot, n_trunk, flops_tok = raw_model.count_params_and_flops()
    fwd_model = torch.compile(raw_model) if args.compile else raw_model

    grad_accum = max(1, args.batch_tokens // (args.micro_batch * args.seq_len))
    toks_step  = args.micro_batch * args.seq_len * grad_accum
    opt    = HybridMuonAdamW(raw_model, args.opt, args.muon_lr, args.adam_lr, args.wd)
    stream = ShardedBatchStream(tr_shards, args.micro_batch, args.seq_len, seed=args.seed)

    run_id = os.environ.get("RUN_ID", f"base_70m_s{args.seed}")
    sha7   = os.environ.get("GIT_COMMIT_SHA", "local")[:7]
    log_p  = Path(args.log_dir) / f"{run_id}_{sha7}.jsonl.gz"
    logger = CompressedJSONLLogger(log_p, {
        "kind": "train_70m",
        "n_params": n_tot,
        "n_trunk": n_trunk,
        "flops_per_tok": flops_tok,
        "opt": args.opt,
        "lr": args.muon_lr if args.opt == "muon" else args.adam_lr,
        "adam_lr": args.adam_lr,
        "wd": args.wd,
        "toks_per_step": toks_step,
        "steps_target": args.steps,
        "seed": args.seed,
    })

    t_win = time.perf_counter()
    last_s = 0
    steady_ms = []

    for step in range(1, args.steps + 1):
        lr_m = wsd_lr_mult(step, args.steps, args.warmup)
        opt.zero_grad()
        ce_sum = 0.0

        for _ in range(grad_accum):
            xb, yb = stream.next_batch(device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                ce_loss, _ = fwd_model(xb, yb, return_interm=False)
            (ce_loss / grad_accum).backward()
            ce_sum += float(ce_loss.detach().item()) / grad_accum

        gnorm = fast_clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step(lr_m)

        do_eval = (step % args.eval_every == 0) or (step == args.steps)
        do_log  = (step == 1) or (step % args.log_every == 0) or do_eval
        if do_log:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt    = time.perf_counter() - t_win
            ms_st = (dt * 1000.0) / max(1, step - last_s)
            if step > args.warmup:
                steady_ms.append(ms_st)
            tok_s  = toks_step / max(ms_st / 1000.0, 1e-6)
            tflops = (tok_s * flops_tok) / 1e12

            rec = {
                "type": "step", "step": step,
                "ce": round(ce_sum, 4), "gnorm": round(gnorm, 3), "lr_m": round(lr_m, 3),
                "ms_per_step": round(ms_st, 2), "tok_per_s": round(tok_s, 1), "tflops": round(tflops, 1),
            }
            if do_eval:
                v_ce = evaluate_val(raw_model, val_arr, eval_tokens=2_097_152, batch_size=min(64, args.micro_batch), device=device)
                rec["val_ce"] = round(v_ce, 4)
            logger.write(rec)
            v_str = f" | val={rec['val_ce']:.4f}" if "val_ce" in rec else ""
            print(f"[{run_id}] st {step:4d}/{args.steps} | ce={ce_sum:.4f}{v_str} | gn={gnorm:.2f} | {ms_st:.1f}ms/st ({tok_s/1e3:.0f}k tok/s, {tflops:.0f} TF)", flush=True)
            t_win = time.perf_counter()
            last_s = step

    full_val = evaluate_val(raw_model, val_arr, eval_tokens=10_485_760, batch_size=min(64, args.micro_batch), device=device)
    med_ms   = float(np.median(steady_ms)) if steady_ms else ms_st
    mean_ms  = float(np.mean(steady_ms)) if steady_ms else ms_st
    med_toks = toks_step / max(med_ms / 1000.0, 1e-6)
    logger.close({
        "kind": "train_70m",
        "steps": args.steps,
        "val_ce": round(full_val, 5),
        "val_ppl": round(math.exp(min(full_val, 20.0)), 3),
        "ms_per_step": round(med_ms, 2),
        "mean_ms_per_step": round(mean_ms, 2),
        "tok_per_s": round(med_toks, 1),
        "total_tokens": args.steps * toks_step,
    })
    print(f"=== DONE {run_id} | Full 10.5M Val CE = {full_val:.5f} | Mean {mean_ms:.1f} ms/st (Med {med_ms:.1f}) -> {log_p} ===", flush=True)


if __name__ == "__main__":
    main()
