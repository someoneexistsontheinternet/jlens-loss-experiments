"""FineWeb-10B binary shard loader, deterministic batch stream, and validation evaluator."""
from pathlib import Path
import numpy as np
import torch


def load_fineweb_shard(path: Path) -> np.memmap:
    hdr = np.fromfile(path, dtype=np.int32, count=256)
    assert hdr[0] == 20240520 and hdr[1] == 1, f"Bad shard header in {path}"
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(hdr[2]),))


class ShardedBatchStream:
    def __init__(self, shards: list[np.memmap], B: int, T: int, seed: int = 42):
        self.shards = shards
        self.B, self.T = B, T
        self.span = B * T + 1
        self.rng  = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(shards))
        self.si, self.pos = 0, 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        sh = self.shards[self.order[self.si]]
        if self.pos + self.span > len(sh):
            self.si = (self.si + 1) % len(self.order)
            if self.si == 0:
                self.order = self.rng.permutation(len(self.shards))
            sh = self.shards[self.order[self.si]]
            self.pos = int(self.rng.integers(0, min(4096, max(1, len(sh) - self.span))))
        buf = torch.from_numpy(np.asarray(sh[self.pos : self.pos + self.span], dtype=np.int64)).to(device, non_blocking=True)
        self.pos += self.B * self.T
        return buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)


@torch.no_grad()
def evaluate_val(raw_model: torch.nn.Module, val_arr: np.memmap, eval_tokens: int, batch_size: int, device: torch.device) -> float:
    was_tr = raw_model.training
    raw_model.eval()
    T = raw_model.cfg.seq_len
    n_steps = min(eval_tokens, len(val_arr) - 1) // (batch_size * T)
    losses = []
    for i in range(n_steps):
        s = i * batch_size * T
        buf = torch.from_numpy(np.asarray(val_arr[s : s + batch_size * T + 1], dtype=np.int64)).to(device)
        vx, vy = buf[:-1].view(batch_size, T), buf[1:].view(batch_size, T)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            loss, _ = raw_model(vx, vy)
        losses.append(float(loss.item()))
    if was_tr:
        raw_model.train()
    return float(np.mean(losses))
