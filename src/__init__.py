"""Base core trainer components: model, kernels, optimizer, data stream, and telemetry."""
from .data import ShardedBatchStream, evaluate_val, load_fineweb_shard
from .kernels import fast_clip_grad_norm_
from .model import NanoGPT70M, NanoGPT70MConfig
from .optim import HybridMuonAdamW, wsd_lr_mult
from .telemetry import CompressedJSONLLogger

__all__ = [
    "CompressedJSONLLogger",
    "HybridMuonAdamW",
    "NanoGPT70M",
    "NanoGPT70MConfig",
    "ShardedBatchStream",
    "evaluate_val",
    "fast_clip_grad_norm_",
    "load_fineweb_shard",
    "wsd_lr_mult",
]
