"""Core ROCm CDNA3 (gfx942 / MI325X) fused BF16 trunk, Softcap-CE, and Muon kernels."""

from torch import Tensor, nn
import torch.nn.functional as F
import triton
import triton.language as tl

N_CDNA3_PROGS = 608  # 2 CTAs per CU across 304 MI325X CUs


# ==============================================================================
# A1. Fused Register-Resident RMSNorm (Fwd + Persistent Partial-Sum Bwd)
# ==============================================================================

@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr,
    M, D: tl.constexpr, INV_D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xf = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w  = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(xf * xf, axis=0) * INV_D + EPS)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * D + offs, (xf * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_bwd_persistent_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_part_ptr,
    M, N_PROGS: tl.constexpr, D: tl.constexpr, INV_D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(pid, M, N_PROGS):
        xf   = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy   = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xhat = xf * rstd
        dw_acc += dy * xhat
        g = dy * w
        c = tl.sum(g * xhat, axis=0) * INV_D
        dx = rstd * (g - xhat * c)
        tl.store(dx_ptr + row * D + offs, dx.to(tl.bfloat16), mask=mask)

    tl.store(dw_part_ptr + pid * D + offs, dw_acc, mask=mask)


class FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        y_2d = torch.empty((M, D), dtype=torch.bfloat16, device=x.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        block_d = max(64, triton.next_power_of_2(D))
        nw = 4 if block_d >= 512 else 2
        _rmsnorm_fwd_kernel[(M,)](
            x_2d, weight, y_2d, rstd, M, D=D, INV_D=1.0 / float(D), EPS=float(eps), BLOCK_D=block_d, num_warps=nw
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        return y_2d.view(orig_shape).to(x.dtype)

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        M, D = x_2d.shape
        dy_2d = dy.reshape(M, D)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dx_2d = torch.empty((M, D), dtype=torch.bfloat16, device=x_2d.device)
        n_progs = min(M, N_CDNA3_PROGS)
        dw_part = torch.empty((n_progs, D), dtype=torch.float32, device=x_2d.device)
        block_d = max(64, triton.next_power_of_2(D))
        nw = 4 if block_d >= 512 else 2
        _rmsnorm_bwd_persistent_kernel[(n_progs,)](
            dy_2d, x_2d, weight, rstd, dx_2d, dw_part,
            M, N_PROGS=n_progs, D=D, INV_D=1.0 / float(D), BLOCK_D=block_d, num_warps=nw,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx_2d.view(ctx.orig_shape).to(ctx.x_dtype), dw, None


# ==============================================================================
# A2. Fused QK-RMSNorm + RoPE + Layout Transpose: (B, T, 3, H, 64) -> 3 x (B, H, T, 64)
# ==============================================================================

@triton.jit
def _qknorm_rope_bhtd_fwd_kernel(
    qkv_ptr, wq_ptr, wk_ptr, cos_ptr, sin_ptr,
    q_ptr, k_ptr, v_ptr, rstd_q_ptr, rstd_k_ptr,
    T, H: tl.constexpr, DH: tl.constexpr, HALF: tl.constexpr, EPS: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    b = bt // T
    t = bt % T

    offs_h = tl.arange(0, H).to(tl.int64)
    offs_d = tl.arange(0, HALF).to(tl.int64)
    offs_f = tl.arange(0, DH).to(tl.int64)

    # Contiguous input base for token bt: qkv has shape [B, T, 3, H, DH]
    in_base = qkv_ptr + bt * (3 * H * DH)
    q1 = tl.load(in_base + 0 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :]).to(tl.float32)
    q2 = tl.load(in_base + 0 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :]).to(tl.float32)
    k1 = tl.load(in_base + 1 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :]).to(tl.float32)
    k2 = tl.load(in_base + 1 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :]).to(tl.float32)
    v  = tl.load(in_base + 2 * (H * DH) + offs_h[:, None] * DH + offs_f[None, :])

    wq1 = tl.load(wq_ptr + offs_d).to(tl.float32)[None, :]
    wq2 = tl.load(wq_ptr + HALF + offs_d).to(tl.float32)[None, :]
    wk1 = tl.load(wk_ptr + offs_d).to(tl.float32)[None, :]
    wk2 = tl.load(wk_ptr + HALF + offs_d).to(tl.float32)[None, :]

    cos = tl.load(cos_ptr + t * HALF + offs_d).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + t * HALF + offs_d).to(tl.float32)[None, :]

    inv_dh: tl.constexpr = 1.0 / DH
    rq = tl.math.rsqrt((tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * inv_dh + EPS)
    rk = tl.math.rsqrt((tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * inv_dh + EPS)
    tl.store(rstd_q_ptr + bt * H + offs_h, rq)
    tl.store(rstd_k_ptr + bt * H + offs_h, rk)

    qn1 = (q1 * rq[:, None] * wq1).to(tl.bfloat16).to(tl.float32)
    qn2 = (q2 * rq[:, None] * wq2).to(tl.bfloat16).to(tl.float32)
    kn1 = (k1 * rk[:, None] * wk1).to(tl.bfloat16).to(tl.float32)
    kn2 = (k2 * rk[:, None] * wk2).to(tl.bfloat16).to(tl.float32)

    oq1 = (qn1 * cos - qn2 * sin).to(tl.bfloat16)
    oq2 = (qn1 * sin + qn2 * cos).to(tl.bfloat16)
    ok1 = (kn1 * cos - kn2 * sin).to(tl.bfloat16)
    ok2 = (kn1 * sin + kn2 * cos).to(tl.bfloat16)

    # Output layout: contiguous [B, H, T, DH] -> offset = ((b * H + h) * T + t) * DH + d
    out_off_ht = ((b * H + offs_h) * T + t)[:, None] * DH
    tl.store(q_ptr + out_off_ht + offs_d[None, :], oq1)
    tl.store(q_ptr + out_off_ht + HALF + offs_d[None, :], oq2)
    tl.store(k_ptr + out_off_ht + offs_d[None, :], ok1)
    tl.store(k_ptr + out_off_ht + HALF + offs_d[None, :], ok2)
    tl.store(v_ptr + out_off_ht + offs_f[None, :], v)


@triton.jit
def _qknorm_rope_bhtd_bwd_persistent_kernel(
    dq_ptr, dk_ptr, dv_ptr, qkv_ptr, wq_ptr, wk_ptr, cos_ptr, sin_ptr,
    rstd_q_ptr, rstd_k_ptr, dqkv_ptr, dwq_part_ptr, dwk_part_ptr,
    BT, T, N_PROGS: tl.constexpr, H: tl.constexpr, DH: tl.constexpr, HALF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H).to(tl.int64)
    offs_d = tl.arange(0, HALF).to(tl.int64)
    offs_f = tl.arange(0, DH).to(tl.int64)

    wq1 = tl.load(wq_ptr + offs_d).to(tl.float32)[None, :]
    wq2 = tl.load(wq_ptr + HALF + offs_d).to(tl.float32)[None, :]
    wk1 = tl.load(wk_ptr + offs_d).to(tl.float32)[None, :]
    wk2 = tl.load(wk_ptr + HALF + offs_d).to(tl.float32)[None, :]

    dwq1_acc = tl.zeros((HALF,), dtype=tl.float32)
    dwq2_acc = tl.zeros((HALF,), dtype=tl.float32)
    dwk1_acc = tl.zeros((HALF,), dtype=tl.float32)
    dwk2_acc = tl.zeros((HALF,), dtype=tl.float32)
    inv_dh: tl.constexpr = 1.0 / DH

    for bt in range(pid, BT, N_PROGS):
        b = bt // T
        t = bt % T
        ht_off = ((b * H + offs_h) * T + t)[:, None] * DH

        doq1 = tl.load(dq_ptr + ht_off + offs_d[None, :]).to(tl.float32)
        doq2 = tl.load(dq_ptr + ht_off + HALF + offs_d[None, :]).to(tl.float32)
        dok1 = tl.load(dk_ptr + ht_off + offs_d[None, :]).to(tl.float32)
        dok2 = tl.load(dk_ptr + ht_off + HALF + offs_d[None, :]).to(tl.float32)
        dv   = tl.load(dv_ptr + ht_off + offs_f[None, :])

        cos = tl.load(cos_ptr + t * HALF + offs_d).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + t * HALF + offs_d).to(tl.float32)[None, :]

        # Inverse RoPE
        dqn1 = doq1 * cos + doq2 * sin
        dqn2 = -doq1 * sin + doq2 * cos
        dkn1 = dok1 * cos + dok2 * sin
        dkn2 = -dok1 * sin + dok2 * cos

        in_base = qkv_ptr + bt * (3 * H * DH)
        q1 = tl.load(in_base + 0 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :]).to(tl.float32)
        q2 = tl.load(in_base + 0 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :]).to(tl.float32)
        k1 = tl.load(in_base + 1 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :]).to(tl.float32)
        k2 = tl.load(in_base + 1 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :]).to(tl.float32)

        rq = tl.load(rstd_q_ptr + bt * H + offs_h)[:, None]
        rk = tl.load(rstd_k_ptr + bt * H + offs_h)[:, None]

        qh1, qh2 = q1 * rq, q2 * rq
        kh1, kh2 = k1 * rk, k2 * rk

        dwq1_acc += tl.sum(dqn1 * qh1, axis=0)
        dwq2_acc += tl.sum(dqn2 * qh2, axis=0)
        dwk1_acc += tl.sum(dkn1 * kh1, axis=0)
        dwk2_acc += tl.sum(dkn2 * kh2, axis=0)

        gq1, gq2 = dqn1 * wq1, dqn2 * wq2
        cq = (tl.sum(gq1 * qh1, axis=1) + tl.sum(gq2 * qh2, axis=1))[:, None] * inv_dh
        dq1 = (rq * (gq1 - qh1 * cq)).to(tl.bfloat16)
        dq2 = (rq * (gq2 - qh2 * cq)).to(tl.bfloat16)

        gk1, gk2 = dkn1 * wk1, dkn2 * wk2
        ck = (tl.sum(gk1 * kh1, axis=1) + tl.sum(gk2 * kh2, axis=1))[:, None] * inv_dh
        dk1 = (rk * (gk1 - kh1 * ck)).to(tl.bfloat16)
        dk2 = (rk * (gk2 - kh2 * ck)).to(tl.bfloat16)

        out_base = dqkv_ptr + bt * (3 * H * DH)
        tl.store(out_base + 0 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :], dq1)
        tl.store(out_base + 0 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :], dq2)
        tl.store(out_base + 1 * (H * DH) + offs_h[:, None] * DH + offs_d[None, :], dk1)
        tl.store(out_base + 1 * (H * DH) + offs_h[:, None] * DH + HALF + offs_d[None, :], dk2)
        tl.store(out_base + 2 * (H * DH) + offs_h[:, None] * DH + offs_f[None, :], dv)

    tl.store(dwq_part_ptr + pid * DH + offs_d, dwq1_acc)
    tl.store(dwq_part_ptr + pid * DH + HALF + offs_d, dwq2_acc)
    tl.store(dwk_part_ptr + pid * DH + offs_d, dwk1_acc)
    tl.store(dwk_part_ptr + pid * DH + HALF + offs_d, dwk2_acc)


class FusedQKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: Tensor, wq: Tensor, wk: Tensor, cos: Tensor, sin: Tensor, eps: float = 1e-6):
        B, T, _, H, Dh = qkv.shape
        qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
        cos_c = cos.reshape(T, Dh // 2).contiguous()
        sin_c = sin.reshape(T, Dh // 2).contiguous()
        BT = B * T

        q_out = torch.empty((B, H, T, Dh), dtype=torch.bfloat16, device=qkv.device)
        k_out = torch.empty((B, H, T, Dh), dtype=torch.bfloat16, device=qkv.device)
        v_out = torch.empty((B, H, T, Dh), dtype=torch.bfloat16, device=qkv.device)
        rstd_q = torch.empty((BT, H), dtype=torch.float32, device=qkv.device)
        rstd_k = torch.empty((BT, H), dtype=torch.float32, device=qkv.device)

        _qknorm_rope_bhtd_fwd_kernel[(BT,)](
            qkv_c, wq, wk, cos_c, sin_c, q_out, k_out, v_out, rstd_q, rstd_k,
            T, H=H, DH=Dh, HALF=Dh // 2, EPS=float(eps), num_warps=4,
        )
        ctx.save_for_backward(qkv_c, wq, wk, cos_c, sin_c, rstd_q, rstd_k)
        ctx.qkv_dtype = qkv.dtype
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor, dv: Tensor):
        qkv_c, wq, wk, cos_c, sin_c, rstd_q, rstd_k = ctx.saved_tensors
        B, T, _, H, Dh = qkv_c.shape
        BT = B * T
        dq_c = dq if dq.is_contiguous() else dq.contiguous()
        dk_c = dk if dk.is_contiguous() else dk.contiguous()
        dv_c = dv if dv.is_contiguous() else dv.contiguous()

        dqkv = torch.empty_like(qkv_c, dtype=torch.bfloat16)
        n_progs = min(BT, N_CDNA3_PROGS)
        dwq_part = torch.empty((n_progs, Dh), dtype=torch.float32, device=qkv_c.device)
        dwk_part = torch.empty((n_progs, Dh), dtype=torch.float32, device=qkv_c.device)

        _qknorm_rope_bhtd_bwd_persistent_kernel[(n_progs,)](
            dq_c, dk_c, dv_c, qkv_c, wq, wk, cos_c, sin_c, rstd_q, rstd_k,
            dqkv, dwq_part, dwk_part,
            BT, T, N_PROGS=n_progs, H=H, DH=Dh, HALF=Dh // 2, num_warps=4,
        )
        return dqkv.to(ctx.qkv_dtype), dwq_part.sum(dim=0).to(wq.dtype), dwk_part.sum(dim=0).to(wk.dtype), None, None, None


# ==============================================================================
# A3. Fused SwiGLU Chunk (`gu [..., 2*F] -> y [..., F]`, zero split/cat copies)
# ==============================================================================

@triton.jit
def _swiglu_fwd_kernel(gu_ptr, y_ptr, F_DIM: tl.constexpr, BLOCK_F: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    pid_f = tl.program_id(1).to(tl.int64)
    offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs_f < F_DIM
    row_in = gu_ptr + m * (2 * F_DIM)
    g = tl.load(row_in + offs_f, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(row_in + F_DIM + offs_f, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(y_ptr + m * F_DIM + offs_f, (g * sig * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(dy_ptr, gu_ptr, dgu_ptr, F_DIM: tl.constexpr, BLOCK_F: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    pid_f = tl.program_id(1).to(tl.int64)
    offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs_f < F_DIM
    row_in = gu_ptr + m * (2 * F_DIM)
    g  = tl.load(row_in + offs_f, mask=mask, other=0.0).to(tl.float32)
    u  = tl.load(row_in + F_DIM + offs_f, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + m * F_DIM + offs_f, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    du = dy * (g * sig)
    dg = dy * u * sig * (1.0 + g * (1.0 - sig))

    row_out = dgu_ptr + m * (2 * F_DIM)
    tl.store(row_out + offs_f, dg.to(tl.bfloat16), mask=mask)
    tl.store(row_out + F_DIM + offs_f, du.to(tl.bfloat16), mask=mask)


class FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: Tensor) -> Tensor:
        orig_prefix = gu.shape[:-1]
        two_f = gu.shape[-1]
        F_dim = two_f // 2
        gu_2d = gu.reshape(-1, two_f)
        if not gu_2d.is_contiguous():
            gu_2d = gu_2d.contiguous()
        M = gu_2d.shape[0]
        y_2d = torch.empty((M, F_dim), dtype=torch.bfloat16, device=gu.device)
        BF = 256
        _swiglu_fwd_kernel[(M, triton.cdiv(F_dim, BF))](gu_2d, y_2d, F_DIM=F_dim, BLOCK_F=BF, num_warps=4)
        ctx.save_for_backward(gu_2d)
        ctx.orig_prefix = orig_prefix
        ctx.gu_dtype = gu.dtype
        return y_2d.view(*orig_prefix, F_dim).to(gu.dtype)

    @staticmethod
    def backward(ctx, dy: Tensor):
        (gu_2d,) = ctx.saved_tensors
        M, two_f = gu_2d.shape
        F_dim = two_f // 2
        dy_2d = dy.reshape(M, F_dim)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dgu_2d = torch.empty((M, two_f), dtype=torch.bfloat16, device=gu_2d.device)
        BF = 256
        _swiglu_bwd_kernel[(M, triton.cdiv(F_dim, BF))](dy_2d, gu_2d, dgu_2d, F_DIM=F_dim, BLOCK_F=BF, num_warps=4)
        return dgu_2d.view(*ctx.orig_prefix, two_f).to(ctx.gu_dtype)


# ==============================================================================
# A4. Zero-Spill Two-Half BF16-Register Softcap-CE (`num_warps=8` -> 256 VGPRs/thr!)
# ==============================================================================

@triton.jit
def _softcap_ce_2half_reg_kernel(
    logits_ptr, stride_m, targets_ptr, nll_ptr,
    V: tl.constexpr, SOFTCAP: tl.constexpr, INV_SOFTCAP: tl.constexpr,
    INV_M, HALF_V: tl.constexpr,
):
    """
    At `num_warps=8` (512 threads = 2 waves/SIMD on gfx942 -> 256 ArchVGPRs/thread!), holding two `HALF_V=32768`
    BF16 tiles (`r0, r1`) takes ONLY 32 + 32 = 64 VGPRs/thread — ZERO scratch spills and ZERO second HBM/L2 read!
    """
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m
    tgt = tl.load(targets_ptr + row)
    LOG2E: tl.constexpr = 1.4426950408889634

    offs0 = tl.arange(0, HALF_V)
    offs1 = HALF_V + offs0
    mask1 = offs1 < V

    r0_bf = tl.load(row_ptr + offs0)
    r1_bf = tl.load(row_ptr + offs1, mask=mask1, other=-float("inf"))

    # Half 0 LSE
    f0 = r0_bf.to(tl.float32)
    if SOFTCAP > 0.0:
        z0 = tl.minimum(tl.maximum(f0 * INV_SOFTCAP, -20.0), 20.0)
        e0 = tl.math.exp2(2.0 * LOG2E * z0)
        lg0 = SOFTCAP * ((e0 - 1.0) / (e0 + 1.0))
    else:
        lg0 = f0
    m0 = tl.max(lg0, axis=0)
    d0 = tl.sum(tl.math.exp2((lg0 - m0) * LOG2E), axis=0)
    lgt0 = tl.sum(tl.where(offs0 == tgt, lg0, 0.0), axis=0)

    # Half 1 LSE
    f1 = r1_bf.to(tl.float32)
    if SOFTCAP > 0.0:
        z1 = tl.minimum(tl.maximum(f1 * INV_SOFTCAP, -20.0), 20.0)
        e1 = tl.math.exp2(2.0 * LOG2E * z1)
        lg1 = tl.where(mask1, SOFTCAP * ((e1 - 1.0) / (e1 + 1.0)), -float("inf"))
    else:
        lg1 = tl.where(mask1, f1, -float("inf"))
    m1 = tl.max(lg1, axis=0)
    m_all = tl.maximum(m0, m1)
    d_all = d0 * tl.math.exp2((m0 - m_all) * LOG2E) + tl.sum(tl.math.exp2((lg1 - m_all) * LOG2E), axis=0)
    lse   = m_all + tl.math.log(d_all)
    lgt1  = tl.sum(tl.where(offs1 == tgt, lg1, 0.0), axis=0)
    tl.store(nll_ptr + row, lse - (lgt0 + lgt1))

    # Write Half 1 grad immediately while `e1, lg1` are still hot in registers!
    if SOFTCAP > 0.0:
        th1 = (e1 - 1.0) / (e1 + 1.0)
        ds1 = 1.0 - th1 * th1
    else:
        ds1 = 1.0
    p1 = tl.math.exp2((lg1 - lse) * LOG2E)
    g1 = (p1 - tl.where(offs1 == tgt, 1.0, 0.0)) * (ds1 * INV_M)
    tl.store(row_ptr + offs1, g1.to(tl.bfloat16), mask=mask1)

    # Recompute `lg0, ds0` from `r0_bf` already in registers (zero memory load!) and write Half 0 grad:
    f0b = r0_bf.to(tl.float32)
    if SOFTCAP > 0.0:
        z0b = tl.minimum(tl.maximum(f0b * INV_SOFTCAP, -20.0), 20.0)
        e0b = tl.math.exp2(2.0 * LOG2E * z0b)
        th0 = (e0b - 1.0) / (e0b + 1.0)
        lg0b = SOFTCAP * th0
        ds0 = 1.0 - th0 * th0
    else:
        lg0b = f0b
        ds0 = 1.0
    p0 = tl.math.exp2((lg0b - lse) * LOG2E)
    g0 = (p0 - tl.where(offs0 == tgt, 1.0, 0.0)) * (ds0 * INV_M)
    tl.store(row_ptr + offs0, g0.to(tl.bfloat16))


@torch.no_grad()

@triton.jit
def _softcap_target_nll_2half_reg_kernel(
    logits_ptr, stride_m, targets_ptr, nll_ptr,
    V: tl.constexpr, SOFTCAP: tl.constexpr, INV_SOFTCAP: tl.constexpr, HALF_V: tl.constexpr,
):
    """Fused 1-pass `logsumexp(softcap(raw)) - softcap(raw[tgt])` in registers (eliminates gather+tanh+sub kernels)."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m
    tgt = tl.load(targets_ptr + row)
    offs0 = tl.arange(0, HALF_V)
    offs1 = HALF_V + offs0
    mask1 = offs1 < V
    LOG2E: tl.constexpr = 1.4426950408889634

    f0 = tl.load(row_ptr + offs0).to(tl.float32)
    f1 = tl.load(row_ptr + offs1, mask=mask1, other=-float("inf")).to(tl.float32)
    if SOFTCAP > 0.0:
        z0 = tl.minimum(tl.maximum(f0 * INV_SOFTCAP, -20.0), 20.0)
        e0 = tl.math.exp2(2.0 * LOG2E * z0)
        lg0 = SOFTCAP * ((e0 - 1.0) / (e0 + 1.0))
        z1 = tl.minimum(tl.maximum(f1 * INV_SOFTCAP, -20.0), 20.0)
        e1 = tl.math.exp2(2.0 * LOG2E * z1)
        lg1 = tl.where(mask1, SOFTCAP * ((e1 - 1.0) / (e1 + 1.0)), -float("inf"))
    else:
        lg0 = f0
        lg1 = tl.where(mask1, f1, -float("inf"))

    m0 = tl.max(lg0, axis=0)
    d0 = tl.sum(tl.math.exp2((lg0 - m0) * LOG2E), axis=0)
    lgt0 = tl.sum(tl.where(offs0 == tgt, lg0, 0.0), axis=0)

    m1 = tl.max(lg1, axis=0)
    m_all = tl.maximum(m0, m1)
    d_all = d0 * tl.math.exp2((m0 - m_all) * LOG2E) + tl.sum(tl.math.exp2((lg1 - m_all) * LOG2E), axis=0)
    lse   = m_all + tl.math.log(d_all)
    lgt1  = tl.sum(tl.where(offs1 == tgt, lg1, 0.0), axis=0)
    tl.store(nll_ptr + row, lse - (lgt0 + lgt1))


@triton.jit
def _softcap_ce_fwd_bwd_inplace_kernel(
    logits_ptr, stride_m, targets_ptr, nll_ptr,
    V: tl.constexpr, SOFTCAP: tl.constexpr, INV_SOFTCAP: tl.constexpr,
    INV_M, BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_m
    tgt = tl.load(targets_ptr + row)

    m_i = -float("inf")
    d_i = 0.0
    LOG2E: tl.constexpr = 1.4426950408889634

    for start_v in range(0, V, BLOCK_V):
        offs_v = start_v + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        raw = tl.load(row_ptr + offs_v, mask=mask_v, other=-float("inf")).to(tl.float32)
        if SOFTCAP > 0.0:
            z = tl.minimum(tl.maximum(raw * INV_SOFTCAP, -20.0), 20.0)
            e2z = tl.math.exp2(2.0 * LOG2E * z)
            th = (e2z - 1.0) / (e2z + 1.0)
            lg = tl.where(mask_v, SOFTCAP * th, -float("inf"))
        else:
            lg = raw
        blk_max = tl.max(lg, axis=0)
        m_new = tl.maximum(m_i, blk_max)
        d_i = d_i * tl.math.exp2((m_i - m_new) * LOG2E) + tl.sum(tl.math.exp2((lg - m_new) * LOG2E), axis=0)
        m_i = m_new

    lse = m_i + tl.math.log(d_i)
    raw_t = tl.load(row_ptr + tgt).to(tl.float32)
    if SOFTCAP > 0.0:
        zt = tl.minimum(tl.maximum(raw_t * INV_SOFTCAP, -20.0), 20.0)
        e2zt = tl.math.exp2(2.0 * LOG2E * zt)
        lg_t = SOFTCAP * ((e2zt - 1.0) / (e2zt + 1.0))
    else:
        lg_t = raw_t
    tl.store(nll_ptr + row, lse - lg_t)

    for start_v in range(0, V, BLOCK_V):
        offs_v = start_v + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        raw = tl.load(row_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        if SOFTCAP > 0.0:
            z = tl.minimum(tl.maximum(raw * INV_SOFTCAP, -20.0), 20.0)
            e2z = tl.math.exp2(2.0 * LOG2E * z)
            th = (e2z - 1.0) / (e2z + 1.0)
            lg = SOFTCAP * th
            ds = 1.0 - th * th
        else:
            lg = raw
            ds = 1.0
        prob = tl.math.exp2((lg - lse) * LOG2E)
        grad = (prob - tl.where(offs_v == tgt, 1.0, 0.0)) * (ds * INV_M)
        tl.store(row_ptr + offs_v, grad.to(tl.bfloat16), mask=mask_v)


def fast_nograd_softcap_ce(h_2d: Tensor, w_vocab: Tensor, targets_1d: Tensor, softcap: float, chunk_sz: int = 16384):
    M, _ = h_2d.shape
    V = w_vocab.shape[0]
    w_bf = w_vocab if w_vocab.dtype == torch.bfloat16 else w_vocab.to(torch.bfloat16)
    h_bf = h_2d if h_2d.dtype == torch.bfloat16 else h_2d.to(torch.bfloat16)
    inv_sc = (1.0 / softcap) if softcap > 0.0 else 0.0
    nll_out = torch.empty((M,), dtype=torch.float32, device=h_2d.device)
    max_rows = min(M, chunk_sz)
    logits_buf = torch.empty((max_rows, V), dtype=torch.bfloat16, device=h_2d.device)
    for s in range(0, M, chunk_sz):
        e = min(s + chunk_sz, M)
        n_r = e - s
        buf = logits_buf[:n_r]
        torch.matmul(h_bf[s:e], w_bf.t(), out=buf)
        if 32768 < V <= 65536:
            _softcap_target_nll_2half_reg_kernel[(n_r,)](
                buf, buf.stride(0), targets_1d[s:e], nll_out[s:e],
                V=V, SOFTCAP=float(softcap), INV_SOFTCAP=float(inv_sc), HALF_V=32768, num_warps=8,
            )
        else:
            lg = (softcap * torch.tanh(buf.float() * inv_sc)) if softcap > 0.0 else buf.float()
            nll_out[s:e] = torch.logsumexp(lg, dim=-1) - lg.gather(1, targets_1d[s:e].unsqueeze(1)).squeeze(1)
    return nll_out.mean(), nll_out


class FastChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_2d: Tensor, w_vocab: Tensor, targets_1d: Tensor, softcap: float, chunk_sz: int = 4096, use_1pass_reg: bool = True):
        M, D = h_2d.shape
        V = w_vocab.shape[0]
        inv_m = 1.0 / float(M)

        dh = torch.empty((M, D), dtype=torch.bfloat16, device=h_2d.device)
        dw = torch.zeros((V, D), dtype=torch.float32, device=h_2d.device)
        dw_tmp = torch.empty((V, D), dtype=torch.bfloat16, device=h_2d.device)
        nll_out = torch.empty((M,), dtype=torch.float32, device=h_2d.device)

        w_bf = w_vocab if w_vocab.dtype == torch.bfloat16 else w_vocab.to(torch.bfloat16)
        h_bf = h_2d if h_2d.dtype == torch.bfloat16 else h_2d.to(torch.bfloat16)
        inv_sc = (1.0 / softcap) if softcap > 0.0 else 0.0
        max_rows = min(M, chunk_sz)
        logits_buf = torch.empty((max_rows, V), dtype=torch.bfloat16, device=h_2d.device)

        for s in range(0, M, chunk_sz):
            e = min(s + chunk_sz, M)
            n_r = e - s
            hc = h_bf[s:e]
            tc = targets_1d[s:e]
            buf = logits_buf[:n_r]
            torch.matmul(hc, w_bf.t(), out=buf)
            if use_1pass_reg and 32768 < V <= 65536:
                _softcap_ce_2half_reg_kernel[(n_r,)](
                    buf, buf.stride(0), tc, nll_out[s:e],
                    V=V, SOFTCAP=float(softcap), INV_SOFTCAP=float(inv_sc),
                    INV_M=inv_m, HALF_V=32768, num_warps=8,
                )
            else:
                _softcap_ce_fwd_bwd_inplace_kernel[(n_r,)](
                    buf, buf.stride(0), tc, nll_out[s:e],
                    V=V, SOFTCAP=float(softcap), INV_SOFTCAP=float(inv_sc),
                    INV_M=inv_m, BLOCK_V=8192, num_warps=8,
                )
            torch.matmul(buf, w_bf, out=dh[s:e])
            torch.matmul(buf.t(), hc, out=dw_tmp)
            dw.add_(dw_tmp)

        loss_acc = nll_out.mean()
        ctx.h_dtype = h_2d.dtype
        ctx.save_for_backward(dh, dw.to(w_vocab.dtype))
        return loss_acc, nll_out

    @staticmethod
    def backward(ctx, grad_loss, _grad_nll):
        dh, dw = ctx.saved_tensors
        g = grad_loss.to(ctx.h_dtype)
        return dh.to(ctx.h_dtype) * g, dw * grad_loss.to(dw.dtype), None, None, None, None


# ==============================================================================
# A5. Compiled Batched Muon Newton-Schulz-5 + Multi-Tensor `_foreach` Optimizer
# ==============================================================================

def _newton_schulz_5_impl(G: Tensor) -> Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    X = X / (X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(torch.bfloat16))
    trans = X.size(-2) > X.size(-1)
    if trans:
        X = X.transpose(-2, -1)
    for _ in range(5):
        A = torch.matmul(X, X.transpose(-2, -1))
        X = a * X + torch.matmul(b * A + c * torch.matmul(A, A), X)
    if trans:
        X = X.transpose(-2, -1)
    return X * (0.2 * math.sqrt(max(G.size(-2), G.size(-1))))

compiled_newton_schulz_5 = torch.compile(_newton_schulz_5_impl)


@torch.no_grad()
def fast_clip_grad_norm_(parameters, max_norm: float = 1.0) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    by_dt: dict[torch.dtype, list[Tensor]] = {}
    for g in grads:
        by_dt.setdefault(g.dtype, []).append(g)
    all_norms = []
    for g_list in by_dt.values():
        all_norms.extend(n.float() for n in torch._foreach_norm(g_list, 2.0))
    tot_norm = torch.linalg.vector_norm(torch.stack(all_norms), 2.0)
    clip_coef = (max_norm / (tot_norm + 1e-6)).clamp_max(1.0)
    for dt, g_list in by_dt.items():
        torch._foreach_mul_(g_list, clip_coef.to(dt))
    return float(tot_norm.item())


