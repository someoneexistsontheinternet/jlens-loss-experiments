"""Hybrid Muon + AdamW optimizer and WSD learning-rate schedule."""
import math
import torch
import torch.nn as nn

from .kernels import compiled_newton_schulz_5


@torch.no_grad()
def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    X = X / (X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(torch.bfloat16))
    trans = X.size(-2) > X.size(-1)
    if trans:
        X = X.transpose(-2, -1)
    for _ in range(steps):
        A = torch.matmul(X, X.transpose(-2, -1))
        X = a * X + torch.matmul(b * A + c * torch.matmul(A, A), X)
    if trans:
        X = X.transpose(-2, -1)
    return X * (0.2 * math.sqrt(max(G.size(-2), G.size(-1))))


def wsd_lr_mult(step: int, total_steps: int, warmup: int = 100, stable_frac: float = 0.80) -> float:
    stable_end = int(total_steps * stable_frac)
    if step < warmup:
        return step / max(1, warmup)
    if step <= stable_end:
        return 1.0
    w_cos = 0.5 * (1.0 + math.cos(math.pi * (step - stable_end) / max(1, total_steps - stable_end)))
    return 0.05 + 0.95 * w_cos


class HybridMuonAdamW:
    def __init__(self, model: nn.Module, opt_kind: str = "muon", muon_lr: float = 0.025, adam_lr: float = 0.008, wd: float = 0.01):
        self.opt_kind = opt_kind
        self.base_muon_lr = muon_lr
        self.wd = wd
        self.muon_params = []
        adam_emb, adam_2d, adam_1d = [], [], []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if opt_kind == "muon" and p.ndim >= 2 and "tok_emb" not in name:
                self.muon_params.append(p)
            elif "tok_emb" in name:
                adam_emb.append(p)
            elif p.ndim >= 2:
                adam_2d.append(p)
            else:
                adam_1d.append(p)

        self.muon_bufs = [torch.zeros_like(p, dtype=torch.float32) for p in self.muon_params]
        self.muon_by_shape = {}
        for p, buf in zip(self.muon_params, self.muon_bufs):
            ps, bufs = self.muon_by_shape.setdefault(p.shape, ([], []))
            ps.append(p)
            bufs.append(buf)
        groups = [
            {"params": adam_emb, "lr": adam_lr * 0.8, "base_lr": adam_lr * 0.8, "weight_decay": 0.01},
            {"params": adam_2d,  "lr": adam_lr,       "base_lr": adam_lr,       "weight_decay": wd},
            {"params": adam_1d,  "lr": adam_lr,       "base_lr": adam_lr,       "weight_decay": 0.0},
        ]
        self.adam = torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95), fused=torch.cuda.is_available())

    def zero_grad(self):
        for p in self.muon_params:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr_mult: float):
        for pg in self.adam.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult
        self.adam.step()

        if self.muon_params:
            lr_m = self.base_muon_lr * lr_mult
            ns_fn = compiled_newton_schulz_5 if self.muon_params[0].is_cuda else newton_schulz_5
            for _, (ps, bufs) in self.muon_by_shape.items():
                act = [(p, buf, p.grad.float()) for p, buf in zip(ps, bufs) if p.grad is not None]
                if not act:
                    continue
                p_act = [t[0] for t in act]
                b_act = [t[1] for t in act]
                g_act = [t[2] for t in act]
                torch._foreach_mul_(b_act, 0.95)
                torch._foreach_add_(b_act, g_act)
                nesterov = torch._foreach_add(g_act, b_act, alpha=0.95)
                u_stk = ns_fn(torch.stack(nesterov, dim=0))
                torch._foreach_mul_(p_act, 1.0 - lr_m * self.wd)
                torch._foreach_add_(p_act, [u.to(p_act[0].dtype) for u in u_stk.unbind(0)], alpha=-lr_m)
