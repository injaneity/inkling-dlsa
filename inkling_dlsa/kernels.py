"""
Triton kernels and latent sparse routing for `thinkingmachines/Inkling-2-Mini`.

Components:
  - `triton_inkling_local_rel_attn`: exact BF16 Tensor Core local attention (`dist < rel_extent`)
    with relative position bias and query-conditioned attention sinks.
  - `triton_inkling_far_sparse_attn`: `tl.int64`-indexed BF16 Tensor Core far-field block-sparse
    attention (`dist >= rel_extent`, `k_pos < sink_tokens` pinned + top-k dynamic blocks).
  - `merge_local_and_far`: exact FP32 base-2 online-softmax merge.
  - `InklingIndexMap`: per-pass latent router (`W_k`, per-GQA-head `W_q`, `log_tau`, `head_bias`,
    and token salience `w_sal` for 16-token block centroids).
  - `inkling_ssa_forward`: unified prefill and decode forward pass.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


# ---------------------------------------------------------------------------
# Reference exact dense Inkling-2-Mini global attention
# ---------------------------------------------------------------------------

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def inkling_global_dense_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float | None = None,
    q_offset: int = 0,
) -> torch.Tensor:
    b, hq, tq, d = q.shape
    _, hkv, tk, _ = k.shape
    rel_extent = rel_proj.shape[-1]
    if scaling is None:
        scaling = d ** -0.5

    rel_logits = torch.matmul(rel_states.float(), rel_proj.float()).transpose(1, 2)
    k_rep = repeat_kv(k, hq // hkv)
    v_rep = repeat_kv(v, hq // hkv)

    attn_weights = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scaling
    q_pos = torch.arange(q_offset, q_offset + tq, device=q.device)[:, None]
    k_pos = torch.arange(tk, device=q.device)[None, :]
    rel_dist = q_pos - k_pos

    gather_idx = rel_dist.clamp(0, rel_extent - 1).view(1, 1, tq, tk).expand(b, hq, -1, -1)
    pos_bias = rel_logits.gather(-1, gather_idx)
    pos_bias = pos_bias.masked_fill((rel_dist < 0) | (rel_dist >= rel_extent), 0.0)

    causal_mask = torch.where(rel_dist >= 0, 0.0, float("-inf")).to(torch.float32)
    attn_weights = attn_weights + pos_bias + causal_mask.view(1, 1, tq, tk)

    combined = torch.cat([attn_weights, sinks.float()], dim=-1)
    probs = F.softmax(combined, dim=-1)[..., :-1]
    return torch.matmul(probs, v_rep.float()).to(q.dtype)


# ---------------------------------------------------------------------------
# Triton Kernel 1: Exact Local RelBias + Sink (dist < 1024)
# ---------------------------------------------------------------------------

@triton.jit
def _local_rel_sink_attn_v4_kernel(
    Q, K, V, REL_REV, SINKS, OUT, LSE,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_rb, stride_rh, stride_rt, stride_re,
    stride_sb, stride_sh, stride_st,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    Tq, Tk, Q_OFFSET,
    scale_log2,
    log2e,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // (HQ // HKV)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    mask_m = offs_m < Tq
    q_pos = Q_OFFSET + offs_m

    q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    s_ptrs = SINKS + b * stride_sb + hq * stride_sh + offs_m * stride_st
    m_i = tl.load(s_ptrs, mask=mask_m, other=0.0).to(tl.float32) * log2e
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_min = Q_OFFSET + pid_m * BLOCK_M
    q_max = Q_OFFSET + (pid_m + 1) * BLOCK_M - 1
    k_start = tl.maximum(0, q_min - REL_EXTENT + 1)
    k_start = (k_start // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(Tk, q_max + 1)

    r_row_base = REL_REV + b * stride_rb + hq * stride_rh + offs_m[:, None] * stride_rt
    rev_base = (REL_EXTENT - 1) - q_pos[:, None]

    for k_idx in range(k_start, k_end, BLOCK_N):
        offs_n = k_idx.to(tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < Tk

        k_ptrs = K + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
        v_ptrs = V + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale_log2
        rev_dist = rev_base + offs_n[None, :]
        valid = (rev_dist >= 0) & (rev_dist < REL_EXTENT) & mask_m[:, None] & mask_n[None, :]

        bias = tl.load(r_row_base + rev_dist * stride_re, mask=valid, other=0.0).to(tl.float32) * log2e
        logits = tl.where(valid, qk + bias, float("-inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(valid, tl.math.exp2(logits - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / l_i[:, None]
    lse2 = m_i + tl.math.log2(l_i)

    o_ptrs = OUT + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(OUT.dtype.element_ty), mask=mask_m[:, None])
    l_ptrs = LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lt
    tl.store(l_ptrs, lse2, mask=mask_m)


def triton_inkling_local_rel_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float | None = None,
    q_offset: int = 0,
    q_chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, hq, tq, d = q.shape
    _, hkv, tk, _ = k.shape
    rel_extent = rel_proj.shape[-1]
    if scaling is None:
        scaling = d ** -0.5

    sinks_3d = sinks.squeeze(-1)
    rel_proj_rev = rel_proj.flip(-1).to(q.dtype).contiguous()
    rs_bht = rel_states.transpose(1, 2).to(q.dtype).contiguous()

    out = torch.empty((b, hq, tq, d), device=q.device, dtype=q.dtype)
    lse2 = torch.empty((b, hq, tq), device=q.device, dtype=torch.float32)

    for qs in range(0, tq, q_chunk_size):
        qe = min(tq, qs + q_chunk_size)
        cq = qe - qs
        q_sub = q[:, :, qs:qe, :]
        s_sub = sinks_3d[:, :, qs:qe]
        out_sub = out[:, :, qs:qe, :]
        lse_sub = lse2[:, :, qs:qe]

        r_rev = torch.matmul(rs_bht[:, :, qs:qe, :], rel_proj_rev)

        BLOCK_M = 64 if cq >= 64 else (32 if cq >= 32 else 16)
        BLOCK_N = 64
        grid = (triton.cdiv(cq, BLOCK_M), b * hq)

        _local_rel_sink_attn_v4_kernel[grid](
            q_sub, k, v, r_rev, s_sub, out_sub, lse_sub,
            q_sub.stride(0), q_sub.stride(1), q_sub.stride(2), q_sub.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            r_rev.stride(0), r_rev.stride(1), r_rev.stride(2), r_rev.stride(3),
            s_sub.stride(0), s_sub.stride(1), s_sub.stride(2),
            out_sub.stride(0), out_sub.stride(1), out_sub.stride(2), out_sub.stride(3),
            lse_sub.stride(0), lse_sub.stride(1), lse_sub.stride(2),
            cq, tk, q_offset + qs,
            scaling * LOG2E,
            LOG2E,
            HQ=hq, HKV=hkv, REL_EXTENT=rel_extent, HEAD_DIM=d,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=3,
        )

    return out, lse2


# ---------------------------------------------------------------------------
# Triton Kernel 2: Far-Field Block-Sparse GQA (supports kv_block=32 or 64, q_block=1 or >=16)
# ---------------------------------------------------------------------------

@triton.jit
def _far_block_sparse_gqa_v4_kernel(
    Q, K, V,
    ORIG_POS,
    BLOCK_INDICES,
    OUT, LSE,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pb, stride_ph, stride_pt,
    stride_ib, stride_ih, stride_iq, stride_ik,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    Tq, Tk_stored, Q_OFFSET, K_SEL,
    scale_log2,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    HAS_PERM: tl.constexpr,
):
    pid_q = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // (HQ // HKV)

    offs_m = pid_q * Q_BLOCK + tl.arange(0, Q_BLOCK).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    mask_m = offs_m < Tq
    q_pos = Q_OFFSET + offs_m

    q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    m_i = tl.full([Q_BLOCK], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([Q_BLOCK], dtype=tl.float32)
    acc = tl.zeros([Q_BLOCK, HEAD_DIM], dtype=tl.float32)

    idx_base = BLOCK_INDICES + b * stride_ib + hkv * stride_ih + pid_q * stride_iq

    for s in range(0, K_SEL):
        blk_id = tl.load(idx_base + s * stride_ik).to(tl.int64)
        if blk_id >= 0:
            offs_n = blk_id * KV_BLOCK + tl.arange(0, KV_BLOCK).to(tl.int64)
            mask_n = offs_n < Tk_stored

            if HAS_PERM:
                pos_ptrs = ORIG_POS + b * stride_pb + hkv * stride_ph + offs_n * stride_pt
                k_pos = tl.load(pos_ptrs, mask=mask_n, other=2147483647)
                valid = (k_pos[None, :] <= (q_pos[:, None] - REL_EXTENT)) & mask_m[:, None] & mask_n[None, :]
            else:
                valid = (offs_n[None, :] <= (q_pos[:, None] - REL_EXTENT)) & mask_m[:, None] & mask_n[None, :]

            k_ptrs = K + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = V + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * scale_log2
            logits = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            has_old = m_i > float("-inf")
            has_new = m_new > float("-inf")
            alpha = tl.where(has_old & has_new, tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(valid, tl.math.exp2(logits - tl.where(has_new[:, None], m_new[:, None], 0.0)), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    has_any = l_i > 0.0
    out = tl.where(has_any[:, None], acc / tl.where(has_any[:, None], l_i[:, None], 1.0), 0.0)
    lse2 = tl.where(has_any, m_i + tl.math.log2(tl.where(has_any, l_i, 1.0)), float("-inf"))

    o_ptrs = OUT + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(OUT.dtype.element_ty), mask=mask_m[:, None])
    l_ptrs = LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lt
    tl.store(l_ptrs, lse2, mask=mask_m)


@triton.jit
def _far_block_sparse_decode_v4_kernel(
    Q, K, V,
    ORIG_POS,
    BLOCK_INDICES,
    OUT, LSE,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pb, stride_ph, stride_pt,
    stride_ib, stride_ih, stride_iq, stride_ik,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    Tq, Tk_stored, Q_OFFSET, K_SEL,
    scale_log2,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    HAS_PERM: tl.constexpr,
):
    pid_q = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // (HQ // HKV)

    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    q_pos = Q_OFFSET + pid_q

    q_ptrs = Q + b * stride_qb + hq * stride_qh + pid_q * stride_qt + offs_d * stride_qd
    q = tl.load(q_ptrs).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    idx_base = BLOCK_INDICES + b * stride_ib + hkv * stride_ih + pid_q * stride_iq

    for s in range(0, K_SEL):
        blk_id = tl.load(idx_base + s * stride_ik).to(tl.int64)
        if blk_id >= 0:
            offs_n = blk_id * KV_BLOCK + tl.arange(0, KV_BLOCK).to(tl.int64)
            mask_n = offs_n < Tk_stored

            if HAS_PERM:
                pos_ptrs = ORIG_POS + b * stride_pb + hkv * stride_ph + offs_n * stride_pt
                k_pos = tl.load(pos_ptrs, mask=mask_n, other=2147483647)
                valid = (k_pos <= (q_pos - REL_EXTENT)) & mask_n
            else:
                valid = (offs_n <= (q_pos - REL_EXTENT)) & mask_n

            k_ptrs = K + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = V + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1) * scale_log2
            logits = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(logits, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            has_old = m_i > float("-inf")
            has_new = m_new > float("-inf")
            alpha = tl.where(has_old & has_new, tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(valid, tl.math.exp2(logits - tl.where(has_new, m_new, 0.0)), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

    has_any = l_i > 0.0
    out = tl.where(has_any, acc / tl.where(has_any, l_i, 1.0), 0.0)
    lse2 = tl.where(has_any, m_i + tl.math.log2(tl.where(has_any, l_i, 1.0)), float("-inf"))

    o_ptrs = OUT + b * stride_ob + hq * stride_oh + pid_q * stride_ot + offs_d * stride_od
    tl.store(o_ptrs, out.to(OUT.dtype.element_ty))
    l_ptrs = LSE + b * stride_lb + hq * stride_lh + pid_q * stride_lt
    tl.store(l_ptrs, lse2)


def triton_inkling_far_sparse_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    orig_pos: torch.Tensor | None = None,
    rel_extent: int = 1024,
    scaling: float | None = None,
    q_offset: int = 0,
    q_block: int = 16,
    kv_block: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, hq, tq, d = q.shape
    _, hkv, tk_stored, _ = k.shape
    if scaling is None:
        scaling = d ** -0.5

    idx_c = block_indices.to(torch.int32).contiguous()
    k_sel = idx_c.shape[-1]
    out = torch.empty((b, hq, tq, d), device=q.device, dtype=q.dtype)
    lse2 = torch.empty((b, hq, tq), device=q.device, dtype=torch.float32)

    has_perm = orig_pos is not None
    dummy_pos = orig_pos if has_perm else idx_c
    spb, sph, spt = (orig_pos.stride(0), orig_pos.stride(1), orig_pos.stride(2)) if has_perm else (0, 0, 0)

    if q_block == 1:
        grid = (tq, b * hq)
        _far_block_sparse_decode_v4_kernel[grid](
            q, k, v, dummy_pos, idx_c, out, lse2,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            spb, sph, spt,
            idx_c.stride(0), idx_c.stride(1), idx_c.stride(2), idx_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse2.stride(0), lse2.stride(1), lse2.stride(2),
            tq, tk_stored, q_offset, k_sel,
            scaling * LOG2E,
            HQ=hq, HKV=hkv, REL_EXTENT=rel_extent, HEAD_DIM=d,
            KV_BLOCK=kv_block, HAS_PERM=has_perm,
            num_warps=4,
        )
        return out, lse2

    num_warps = 8 if q_block >= 128 else 4
    grid = (triton.cdiv(tq, q_block), b * hq)
    _far_block_sparse_gqa_v4_kernel[grid](
        q, k, v, dummy_pos, idx_c, out, lse2,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        spb, sph, spt,
        idx_c.stride(0), idx_c.stride(1), idx_c.stride(2), idx_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse2.stride(0), lse2.stride(1), lse2.stride(2),
        tq, tk_stored, q_offset, k_sel,
        scaling * LOG2E,
        HQ=hq, HKV=hkv, REL_EXTENT=rel_extent, HEAD_DIM=d,
        Q_BLOCK=q_block, KV_BLOCK=kv_block, HAS_PERM=has_perm,
        num_warps=num_warps, num_stages=3,
    )
    return out, lse2


def merge_local_and_far(
    out_local: torch.Tensor, lse2_local: torch.Tensor,
    out_far: torch.Tensor, lse2_far: torch.Tensor,
) -> torch.Tensor:
    m = torch.maximum(lse2_local, lse2_far)
    w_local = torch.exp2(lse2_local - m)
    w_far = torch.where(torch.isfinite(lse2_far), torch.exp2(lse2_far - m), torch.zeros_like(lse2_far))
    denom = w_local + w_far
    out = (out_local.float() * (w_local / denom).unsqueeze(-1)
           + out_far.float() * (w_far / denom).unsqueeze(-1))
    return out.to(out_local.dtype)


# ---------------------------------------------------------------------------
# Exact LSA Capped Ward Clustering on GPU (faithful to Prefrontal-AI/LSA ward.py)
# ---------------------------------------------------------------------------

def ward_rounds_gpu(
    pool_keys: torch.Tensor,    # [G, P, D_idx] fp32
    pool_sizes: torch.Tensor,   # [G, P] fp32
    bucket_count: int,
    bucket_cap: int,
    max_rounds: int = 128,
    chunk_g: int = 512,
) -> torch.Tensor:
    """
    Batched mutual-cheapest Ward clustering on GPU (exact match to LSA `ward.py`).
    Merges P pools down to `bucket_count` buckets with strict size cap `<= bucket_cap`.
    Returns labels [G, P] int64 in 0..bucket_count-1.
    """
    G, P, D = pool_keys.shape
    device = pool_keys.device
    all_labels = torch.empty((G, P), dtype=torch.int64, device=device)
    diagonal = torch.eye(P, dtype=torch.bool, device=device)
    index_row = torch.arange(P, device=device)

    for gs in range(0, G, chunk_g):
        ge = min(G, gs + chunk_g)
        bg = ge - gs
        key_sums = pool_keys[gs:ge].clone()
        bucket_sizes = pool_sizes[gs:ge].clone()
        alive = torch.ones((bg, P), dtype=torch.bool, device=device)
        parent = index_row.unsqueeze(0).expand(bg, P).clone()
        index = index_row.unsqueeze(0).expand(bg, P)

        for _ in range(max_rounds):
            merges_left = alive.sum(1) - bucket_count
            if not (merges_left > 0).any():
                break
            gram = torch.bmm(key_sums, key_sums.transpose(1, 2))
            squares = gram.diagonal(dim1=1, dim2=2)
            merged_align = (squares[:, :, None] + squares[:, None, :] + 2.0 * gram).clamp_min(0.0).sqrt()
            align = squares.clamp_min(0.0).sqrt()
            costs = align[:, :, None] + align[:, None, :] - merged_align
            allowed = alive[:, :, None] & alive[:, None, :] & ~diagonal
            allowed = allowed & ((bucket_sizes[:, :, None] + bucket_sizes[:, None, :]) <= bucket_cap)
            best_costs, best = costs.masked_fill(~allowed, float("inf")).min(2)
            del gram, merged_align, costs, allowed

            mutual = (best_costs < float("inf")) & (best.gather(1, best) == index) & (index < best)
            rank = best_costs.masked_fill(~mutual, float("inf")).argsort(1).argsort(1)
            mutual = mutual & (rank < merges_left.clamp_min(0)[:, None])
            if not mutual.any():
                break
            b_ids, kept = mutual.nonzero(as_tuple=True)
            absorbed = best[b_ids, kept]
            key_sums[b_ids, kept] += key_sums[b_ids, absorbed]
            bucket_sizes[b_ids, kept] += bucket_sizes[b_ids, absorbed]
            alive[b_ids, absorbed] = False
            parent[b_ids, absorbed] = kept

        for _ in range(math.ceil(math.log2(max(P, 2))) + 1):
            parent = parent.gather(1, parent)
        number = torch.cumsum(alive.long(), 1) - 1
        all_labels[gs:ge] = number.gather(1, parent)

    return all_labels


class InklingGlobalSparseAdapter(torch.nn.Module):
    """
    Lightweight per-pass sparse-recalibration adapter (~141K params/pass = 1.13M params / 2.26 MB bf16 total).
    Compensates for the dropped far-field softmax denominator (via zero-value `delta_sink`) and output drift
    (via rank-16 `o_proj` residual LoRA). Zero-initialized & gated off when no tokens are pruned, so
    short-context behavior (T <= rel_extent + budget) is 100.000% identical to Exact Dense.
    """
    def __init__(self, hidden_size: int = 2304, num_heads: int = 24, head_dim: int = 128, rank: int = 16):
        super().__init__()
        self.delta_sink = torch.nn.Linear(hidden_size, num_heads, bias=True)
        self.o_lora_A = torch.nn.Parameter(torch.randn(num_heads * head_dim, rank) * (1.0 / math.sqrt(num_heads * head_dim)))
        self.o_lora_B = torch.nn.Parameter(torch.zeros(rank, hidden_size))
        torch.nn.init.zeros_(self.delta_sink.weight)
        torch.nn.init.zeros_(self.delta_sink.bias)

    def sink_shift(self, hidden_states: torch.Tensor, gate: float) -> torch.Tensor:
        """Returns [B, Hq, Tq, 1] sink logit shift (bf16/fp32)."""
        if gate <= 0.0:
            return None
        ds = self.delta_sink(hidden_states.to(self.delta_sink.weight.dtype))
        return (ds * gate).transpose(1, 2).unsqueeze(-1).to(hidden_states.dtype)

    def output_delta(self, attn_concat: torch.Tensor, gate: float) -> torch.Tensor:
        """attn_concat: [B, Tq, Hq*D] -> [B, Tq, hidden_size] residual delta."""
        if gate <= 0.0:
            return None
        h = torch.matmul(attn_concat.to(self.o_lora_A.dtype), self.o_lora_A)
        return (torch.matmul(h, self.o_lora_B) * gate).to(attn_concat.dtype)


# ---------------------------------------------------------------------------
# Fast GPU Content-Clustered Causal Buckets (pool_size=4, unit-normalized!)
# ---------------------------------------------------------------------------

def cluster_kv_within_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    page_size: int = 4096,
    kv_block: int = 32,
    pool_size: int = 4,       # LSA-style 4-token micro-pools preserve short phrases!
    n_kmeans_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Groups 4-token micro-pools within each 4K causal page into semantically coherent
    `kv_block`-sized buckets using spherical k-means on unit-normalized keys.
    Keeps 100% coalesced contiguous buckets while preserving exact `orig_pos`.
    """
    b, hkv, tk, d = k.shape
    n_pages = math.ceil(tk / page_size)
    tk_pad = n_pages * page_size
    pad_t = tk_pad - tk
    n_pools = page_size // pool_size        # 1024 pools per 4K page
    n_clusters = page_size // kv_block      # 128 buckets per 4K page

    if pad_t > 0:
        k_pad = torch.cat([k, k[:, :, -1:, :].expand(b, hkv, pad_t, d)], dim=2)
        v_pad = torch.cat([v, torch.zeros((b, hkv, pad_t, d), device=v.device, dtype=v.dtype)], dim=2)
        pos_base = torch.cat([
            torch.arange(tk, device=k.device, dtype=torch.int32),
            torch.full((pad_t,), 2147483647, device=k.device, dtype=torch.int32),
        ])
    else:
        k_pad, v_pad = k, v
        pos_base = torch.arange(tk, device=k.device, dtype=torch.int32)

    P = b * hkv * n_pages
    kp = k_pad.reshape(P, n_pools, pool_size, d)
    vp = v_pad.reshape(P, n_pools, pool_size, d)

    # Unit-normalized 4-token pool vectors (matches LSA `pool_keys`!)
    pool_vec = F.normalize(F.normalize(kp.float(), dim=-1).sum(dim=2), dim=-1).to(k.dtype)  # [P, n_pools, D]

    init_idx = torch.linspace(0, n_pools - 1, n_clusters, device=k.device).long()
    centroids = pool_vec[:, init_idx, :]  # [P, n_clusters, D]

    for it in range(n_kmeans_iters):
        sim = torch.bmm(pool_vec, centroids.transpose(1, 2))  # [P, n_pools, n_clusters]
        assign = sim.argmax(dim=-1)  # [P, n_pools]
        if it < n_kmeans_iters - 1:
            new_c = torch.zeros((P, n_clusters, d), device=k.device, dtype=torch.float32)
            new_c.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, d), pool_vec.float())
            norms = new_c.norm(dim=-1, keepdim=True)
            centroids = torch.where(norms > 1e-6, (new_c / norms.clamp_min(1e-6)).to(k.dtype), centroids)

    # Sort pools by cluster_id -> contiguous semantic buckets!
    pool_order = torch.argsort(assign.to(torch.int32), dim=-1)  # [P, n_pools]
    p_exp = pool_order.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, pool_size, d)

    k_perm = kp.gather(1, p_exp).reshape(b, hkv, tk_pad, d).contiguous()
    v_perm = vp.gather(1, p_exp).reshape(b, hkv, tk_pad, d).contiguous()

    pos_pools = pos_base.view(1, 1, n_pages, n_pools, pool_size).expand(b, hkv, -1, -1, -1).reshape(P, n_pools, pool_size)
    orig_pos = pos_pools.gather(1, pool_order.unsqueeze(-1).expand(-1, -1, pool_size)).reshape(b, hkv, tk_pad).contiguous()
    return k_perm, v_perm, orig_pos


# ---------------------------------------------------------------------------
# Learned Latent Index Map (D-LSA style, ~262K params per logical global pass)
# ---------------------------------------------------------------------------

class InklingIndexMap(torch.nn.Module):
    """
    Lightweight per-pass latent index projection (D-LSA style, ~263K params per logical global pass,
    ~2.1M params / ~4.2 MB bf16 across all 8 logical global passes).

    Key upgrades over naive single-vector projection:
      1. Per-GQA-head query maps W_q: [Hkv=8, G=3, D=128, d_idx=64] so each of the 3 GQA heads
         can independently retrieve its own far-field target without diluting the others.
      2. Calibrated per-GQA-head temperature `log_tau: [8, 3]` + `head_bias: [8, 3]` so sharp
         retrieval heads are never drowned out by broad syntactic heads during max-over-GQA pooling.
      3. Per-KV-head token salience `w_sal: [8, 128]` for softmax salience-weighted block centroids,
         preventing filler tokens inside a 16/32-token block from washing out rare needle/entity keys.
    """
    def __init__(self, hkv: int = 8, gqa_groups: int = 3, head_dim: int = 128, index_dim: int = 64):
        super().__init__()
        self.hkv = hkv
        self.gqa_groups = gqa_groups
        self.head_dim = head_dim
        self.index_dim = index_dim
        self.W_k = torch.nn.Parameter(torch.empty(hkv, head_dim, index_dim))
        self.W_q = torch.nn.Parameter(torch.empty(hkv, gqa_groups, head_dim, index_dim))
        self.w_sal = torch.nn.Parameter(torch.zeros(hkv, head_dim))
        self.log_tau = torch.nn.Parameter(torch.full((hkv, gqa_groups), math.log(0.08)))
        self.head_bias = torch.nn.Parameter(torch.zeros(hkv, gqa_groups))
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for h in range(self.hkv):
                mat = torch.empty(self.head_dim, self.index_dim)
                torch.nn.init.orthogonal_(mat)
                self.W_k[h].copy_(mat)
                for g in range(self.gqa_groups):
                    self.W_q[h, g].copy_(mat)
            self.w_sal.zero_()
            self.log_tau.fill_(math.log(0.08))
            self.head_bias.zero_()

    def init_from_pca(self, k_sample: torch.Tensor):
        """Initialize W_k and each GQA head W_q[h, g] from leading PCA directions of k [N, Hkv, D]."""
        with torch.no_grad():
            for h in range(self.hkv):
                kh = F.normalize(k_sample[:, h, :].float(), dim=-1)
                cov = (kh.t() @ kh) / max(1, kh.shape[0])
                _, eigvecs = torch.linalg.eigh(cov)
                basis = eigvecs[:, -self.index_dim:].flip(-1).contiguous()
                self.W_k[h].copy_(basis.to(self.W_k.dtype))
                for g in range(self.gqa_groups):
                    self.W_q[h, g].copy_(basis.to(self.W_q.dtype))
            self.w_sal.zero_()
            self.log_tau.fill_(math.log(0.08))
            self.head_bias.zero_()

    def project_keys(self, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        k: [B, Hkv, T, D]
        Returns:
          k_idx: [B, Hkv, T, index_dim] unit-normalized (same dtype as k)
          k_sal: [B, Hkv, T]            fp32 token salience logits
        """
        b, hkv, t, d = k.shape
        out = torch.empty((b, hkv, t, self.index_dim), device=k.device, dtype=k.dtype)
        sal = torch.empty((b, hkv, t), device=k.device, dtype=torch.float32)
        wk = self.W_k.to(k.dtype)
        ws = self.w_sal.to(k.dtype)
        for s in range(0, t, 32768):
            e = min(t, s + 32768)
            ks = k[:, :, s:e, :]
            proj = torch.einsum("bhtd,hde->bhte", ks, wk)
            out[:, :, s:e, :] = F.normalize(proj.float(), dim=-1).to(k.dtype)
            sal[:, :, s:e] = torch.einsum("bhtd,hd->bht", ks, ws).float()
        return out, sal

    def project_queries(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        q: [B, Hq, T, D]
        Returns:
          q_scaled:  [B, Hkv, G, T, index_dim] unit-normalized * inv_tau (same dtype as q)
          head_bias: [Hkv, G]                  fp32 per-GQA-head calibration bias
        """
        b, hq, t, d = q.shape
        q_g = q.view(b, self.hkv, self.gqa_groups, t, d)
        out = torch.empty((b, self.hkv, self.gqa_groups, t, self.index_dim), device=q.device, dtype=q.dtype)
        wq = self.W_q.to(q.dtype)
        inv_tau = self.log_tau.float().clamp(math.log(0.01), math.log(0.5)).neg().exp()  # [Hkv, G]
        inv_tau_v = inv_tau.view(1, self.hkv, self.gqa_groups, 1, 1)
        for s in range(0, t, 32768):
            e = min(t, s + 32768)
            proj = torch.einsum("bhgtd,hgde->bhgte", q_g[:, :, :, s:e, :], wq)
            u = F.normalize(proj.float(), dim=-1) * inv_tau_v
            out[:, :, :, s:e, :] = u.to(q.dtype)
        return out, self.head_bias.float()


# ---------------------------------------------------------------------------
# LSA-Grade Hierarchical Index (Unit Centroids + RMS Spread + Semantic Hierarchy)
# ---------------------------------------------------------------------------

@dataclass
class LSAIndex:
    kv_block: int
    n_leaves: int
    leaf_centroids: torch.Tensor   # [B, Hkv, n_leaves, D_idx] bf16 (unit-normalized!)
    leaf_spread: torch.Tensor      # [B, Hkv, n_leaves]        fp32
    leaf_min_pos: torch.Tensor     # [n_leaves]                int64
    coarse_centroids: torch.Tensor | None = None
    coarse_spread: torch.Tensor | None = None
    coarse_children: torch.Tensor | None = None
    k_far: torch.Tensor | None = None
    v_far: torch.Tensor | None = None
    orig_pos: torch.Tensor | None = None
    uses_index_map: bool = False
    avg_bucket_size: int = 16
    n_sink_blocks_fixed: int = 0


def build_lsa_index(
    k: torch.Tensor,            # [B, Hkv, Tk, D] bf16
    v: torch.Tensor | None = None,
    kv_block: int = 16,
    top_max_nodes: int = 16384,
    n_coarse_target: int = 2048,
    cluster_pages: bool = False,
    page_size: int = 4096,
    n_kmeans_iters: int = 3,
    index_map: InklingIndexMap | None = None,
    use_ward: bool = False,
    sink_tokens: int = 128,
    ward_block_size: int = 1024,
    ward_bucket_size: int = 16,
    ward_bucket_cap: int = 32,
    ward_pool_size: int = 4,
) -> LSAIndex:
    b, hkv, tk, d = k.shape
    k_far = v_far = orig_pos = None

    # Project keys into learned 64-dim latent index space + token salience if index_map is provided!
    if index_map is not None:
        k_idx_full, k_sal_full = index_map.project_keys(k)
    else:
        k_idx_full, k_sal_full = k, None
    d_idx = k_idx_full.shape[-1]
    avg_bucket_size = kv_block
    n_sink_blocks_fixed = 0

    if use_ward:
        assert v is not None
        kv_block = ward_bucket_cap
        avg_bucket_size = ward_bucket_size
        n_sink_blocks_fixed = math.ceil(sink_tokens / kv_block) if sink_tokens > 0 else 0
        sink_pad_t = n_sink_blocks_fixed * kv_block
        n_sink_avail = min(tk, sink_pad_t)

        # 1. Dedicated sink buckets [0 .. sink_tokens-1] (never mixed with dynamic keys!)
        k_sink = torch.zeros((b, hkv, sink_pad_t, d), device=k.device, dtype=k.dtype)
        v_sink = torch.zeros((b, hkv, sink_pad_t, d), device=v.device, dtype=v.dtype)
        ki_sink = torch.zeros((b, hkv, sink_pad_t, d_idx), device=k.device, dtype=k.dtype)
        pos_sink = torch.full((b, hkv, sink_pad_t), 2147483647, device=k.device, dtype=torch.int32)
        if n_sink_avail > 0:
            k_sink[:, :, :n_sink_avail, :] = k[:, :, :n_sink_avail, :]
            v_sink[:, :, :n_sink_avail, :] = v[:, :, :n_sink_avail, :]
            ki_sink[:, :, :n_sink_avail, :] = k_idx_full[:, :, :n_sink_avail, :]
            pos_sink[:, :, :n_sink_avail] = torch.arange(n_sink_avail, device=k.device, dtype=torch.int32).view(1, 1, -1)

        # 2. Exact closed 1024-token Ward blocks over k_pos >= sink_pad_t
        # Proof of 100% coverage: sink_pad_t + ((tk - sink_pad_t) // 1024) * 1024 >= tk - 1023 > q_pos - 1024!
        tk_rest = max(0, tk - sink_pad_t)
        n_wblocks = tk_rest // ward_block_size
        b_per_wb = ward_block_size // ward_bucket_size
        n_pools = ward_block_size // ward_pool_size

        if n_wblocks > 0:
            t_end = sink_pad_t + n_wblocks * ward_block_size
            G = b * hkv * n_wblocks
            k_rest = k[:, :, sink_pad_t:t_end, :].reshape(G, ward_block_size, d)
            v_rest = v[:, :, sink_pad_t:t_end, :].reshape(G, ward_block_size, d)
            ki_rest = F.normalize(k_idx_full[:, :, sink_pad_t:t_end, :].reshape(G, ward_block_size, d_idx).float(), dim=-1)

            pools = ki_rest.view(G, n_pools, ward_pool_size, d_idx).sum(dim=2)
            pool_sizes = torch.full((G, n_pools), float(ward_pool_size), device=k.device, dtype=torch.float32)
            pool_labels = ward_rounds_gpu(pools, pool_sizes, b_per_wb, ward_bucket_cap)  # [G, n_pools]
            key_labels = pool_labels.repeat_interleave(ward_pool_size, dim=1)            # [G, ward_block_size]

            # Vectorized GPU slot packing (ZERO loops, ZERO dropped tokens because Ward enforces <= bucket_cap!)
            order = torch.argsort(key_labels.to(torch.int32), dim=-1, stable=True)
            sorted_lbl = key_labels.gather(1, order)
            counts = torch.zeros((G, b_per_wb), device=k.device, dtype=torch.int64)
            counts.scatter_add_(1, key_labels, torch.ones_like(key_labels))
            starts = torch.cumsum(counts, dim=1) - counts
            ranks = torch.arange(ward_block_size, device=k.device).unsqueeze(0).expand(G, -1)
            pos_in_b = ranks - starts.gather(1, sorted_lbl)

            members = torch.full((G, b_per_wb, ward_bucket_cap), -1, device=k.device, dtype=torch.int32)
            g_ids = torch.arange(G, device=k.device).unsqueeze(1).expand(G, ward_block_size)
            members[g_ids, sorted_lbl, pos_in_b] = order.to(torch.int32)

            valid_slot = members >= 0                                        # [G, b_per_wb, cap]
            safe_flat = members.clamp_min(0).long().reshape(G, b_per_wb * ward_bucket_cap)

            k_w = k_rest.gather(1, safe_flat.unsqueeze(-1).expand(-1, -1, d)).reshape(b, hkv, n_wblocks * b_per_wb * ward_bucket_cap, d)
            v_w = v_rest.gather(1, safe_flat.unsqueeze(-1).expand(-1, -1, d)).reshape(b, hkv, n_wblocks * b_per_wb * ward_bucket_cap, d)
            ki_w = ki_rest.gather(1, safe_flat.unsqueeze(-1).expand(-1, -1, d_idx)).reshape(b, hkv, n_wblocks * b_per_wb, ward_bucket_cap, d_idx)

            valid_bh = valid_slot.reshape(b, hkv, n_wblocks * b_per_wb, ward_bucket_cap)
            # Absolute positions for each packed slot (2147483647 for -1 padding -> auto-masked by Triton!)
            wb_starts = (sink_pad_t + torch.arange(n_wblocks, device=k.device, dtype=torch.int32) * ward_block_size)
            wb_starts = wb_starts.view(1, 1, n_wblocks, 1, 1).expand(b, hkv, n_wblocks, b_per_wb, ward_bucket_cap)
            mem_bh = members.reshape(b, hkv, n_wblocks, b_per_wb, ward_bucket_cap)
            pos_w = torch.where(mem_bh >= 0, mem_bh + wb_starts, torch.tensor(2147483647, device=k.device, dtype=torch.int32))
            pos_w = pos_w.reshape(b, hkv, n_wblocks * b_per_wb * ward_bucket_cap)

            # Exact LSA Ward bucket centroids (normalized sum of member unit index keys)
            if k_sal_full is not None:
                sal_rest = k_sal_full[:, :, sink_pad_t:t_end].reshape(G, ward_block_size)
                sal_w = sal_rest.gather(1, safe_flat).reshape(b, hkv, n_wblocks * b_per_wb, ward_bucket_cap)
                sal_w = sal_w.masked_fill(~valid_bh, -1e9)
                alpha_w = F.softmax(sal_w, dim=-1).unsqueeze(-1) * valid_bh.unsqueeze(-1).float()
                c_raw_w = (alpha_w * ki_w).sum(dim=3)
            else:
                denom_w = valid_bh.sum(dim=3, keepdim=True).clamp_min(1).float()
                c_raw_w = (ki_w * valid_bh.unsqueeze(-1).float()).sum(dim=3) / denom_w
            align_w = c_raw_w.norm(dim=-1).clamp_min(1e-6)
            cent_w = (c_raw_w / align_w.unsqueeze(-1)).to(k.dtype)
            sp_w = (1.0 - align_w.clamp_max(1.0).pow(2)).clamp_min(0.0).sqrt()

            # Sink centroids (dummy unit vectors, always pinned by select_far_blocks_lsa)
            ki_s_u = F.normalize(ki_sink.view(b, hkv, n_sink_blocks_fixed, kv_block, d_idx).float(), dim=-1)
            c_raw_s = ki_s_u.mean(dim=3)
            align_s = c_raw_s.norm(dim=-1).clamp_min(1e-6)
            cent_s = (c_raw_s / align_s.unsqueeze(-1)).to(k.dtype)
            sp_s = (1.0 - align_s.clamp_max(1.0).pow(2)).clamp_min(0.0).sqrt()

            k_far = torch.cat([k_sink, k_w], dim=2).contiguous()
            v_far = torch.cat([v_sink, v_w], dim=2).contiguous()
            orig_pos = torch.cat([pos_sink, pos_w], dim=2).contiguous()
            leaf_centroids = torch.cat([cent_s, cent_w], dim=2).contiguous()
            leaf_spread = torch.cat([sp_s, sp_w], dim=2).contiguous()

            s_min_pos = torch.arange(n_sink_blocks_fixed, device=k.device, dtype=torch.int64) * kv_block
            w_min_pos = (sink_pad_t + torch.arange(n_wblocks, device=k.device, dtype=torch.int64) * ward_block_size).repeat_interleave(b_per_wb)
            leaf_min_pos = torch.cat([s_min_pos, w_min_pos], dim=0).contiguous()
            n_leaves = n_sink_blocks_fixed + n_wblocks * b_per_wb
        else:
            k_far = k_sink.contiguous()
            v_far = v_sink.contiguous()
            orig_pos = pos_sink.contiguous()
            ki_s_u = F.normalize(ki_sink.view(b, hkv, n_sink_blocks_fixed, kv_block, d_idx).float(), dim=-1)
            c_raw_s = ki_s_u.mean(dim=3)
            align_s = c_raw_s.norm(dim=-1).clamp_min(1e-6)
            leaf_centroids = (c_raw_s / align_s.unsqueeze(-1)).to(k.dtype).contiguous()
            leaf_spread = (1.0 - align_s.clamp_max(1.0).pow(2)).clamp_min(0.0).sqrt().contiguous()
            leaf_min_pos = torch.arange(n_sink_blocks_fixed, device=k.device, dtype=torch.int64) * kv_block
            n_leaves = n_sink_blocks_fixed
    elif cluster_pages and tk >= page_size:
        assert v is not None
        if index_map is not None:
            n_pages = math.ceil(tk / page_size)
            tk_pad = n_pages * page_size
            pad_t = tk_pad - tk
            pool_size = 4
            n_pools = page_size // pool_size
            n_clusters = page_size // kv_block
            if pad_t > 0:
                ki_pad = torch.cat([k_idx_full, k_idx_full[:, :, -1:, :].expand(b, hkv, pad_t, d_idx)], dim=2)
                ks_pad = torch.cat([k_sal_full, torch.full((b, hkv, pad_t), -1e9, device=k.device, dtype=torch.float32)], dim=2)
                k_pad = torch.cat([k, k[:, :, -1:, :].expand(b, hkv, pad_t, d)], dim=2)
                v_pad = torch.cat([v, torch.zeros((b, hkv, pad_t, d), device=v.device, dtype=v.dtype)], dim=2)
                pos_base = torch.cat([
                    torch.arange(tk, device=k.device, dtype=torch.int32),
                    torch.full((pad_t,), 2147483647, device=k.device, dtype=torch.int32),
                ])
            else:
                ki_pad, ks_pad, k_pad, v_pad = k_idx_full, k_sal_full, k, v
                pos_base = torch.arange(tk, device=k.device, dtype=torch.int32)
            P = b * hkv * n_pages
            kip = ki_pad.reshape(P, n_pools, pool_size, d_idx)
            ksp = ks_pad.reshape(P, n_pools, pool_size)
            pool_alpha = F.softmax(ksp, dim=-1).unsqueeze(-1)
            pool_vec = F.normalize((pool_alpha * kip.float()).sum(dim=2), dim=-1).to(k.dtype)
            init_idx = torch.linspace(0, n_pools - 1, n_clusters, device=k.device).long()
            cents = pool_vec[:, init_idx, :]
            for it in range(n_kmeans_iters):
                assign = torch.bmm(pool_vec, cents.transpose(1, 2)).argmax(dim=-1)
                if it < n_kmeans_iters - 1:
                    nc = torch.zeros((P, n_clusters, d_idx), device=k.device, dtype=torch.float32)
                    nc.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, d_idx), pool_vec.float())
                    nrm = nc.norm(dim=-1, keepdim=True)
                    cents = torch.where(nrm > 1e-6, (nc / nrm.clamp_min(1e-6)).to(k.dtype), cents)
            pool_order = torch.argsort(assign.to(torch.int32), dim=-1)
            k_far = k_pad.reshape(P, n_pools, pool_size, d).gather(1, pool_order.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, pool_size, d)).reshape(b, hkv, tk_pad, d).contiguous()
            v_far = v_pad.reshape(P, n_pools, pool_size, d).gather(1, pool_order.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, pool_size, d)).reshape(b, hkv, tk_pad, d).contiguous()
            k_src = kip.gather(1, pool_order.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, pool_size, d_idx)).reshape(b, hkv, tk_pad, d_idx).contiguous()
            sal_src = ksp.gather(1, pool_order.unsqueeze(-1).expand(-1, -1, pool_size)).reshape(b, hkv, tk_pad).contiguous()
            pos_pools = pos_base.view(1, 1, n_pages, n_pools, pool_size).expand(b, hkv, -1, -1, -1).reshape(P, n_pools, pool_size)
            orig_pos = pos_pools.gather(1, pool_order.unsqueeze(-1).expand(-1, -1, pool_size)).reshape(b, hkv, tk_pad).contiguous()
        else:
            k_far, v_far, orig_pos = cluster_kv_within_pages(
                k, v, page_size=page_size, kv_block=kv_block, pool_size=4, n_kmeans_iters=n_kmeans_iters
            )
            k_src = k_far
            sal_src = None
        n_leaves = k_src.shape[2] // kv_block
        leaf_page = (torch.arange(n_leaves, device=k.device, dtype=torch.int64) * kv_block) // page_size
        leaf_min_pos = leaf_page * page_size
        k_blocks = k_src.view(b, hkv, n_leaves, kv_block, d_idx)
        k_unit = F.normalize(k_blocks.float(), dim=-1)
        if sal_src is not None:
            alpha = F.softmax(sal_src.view(b, hkv, n_leaves, kv_block), dim=-1).unsqueeze(-1)
            c_raw = (alpha * k_unit).sum(dim=3)
        else:
            c_raw = k_unit.mean(dim=3)
        alignment = c_raw.norm(dim=-1).clamp_min(1e-6)
        leaf_centroids = (c_raw / alignment.unsqueeze(-1)).to(k.dtype).contiguous()
        leaf_spread = (1.0 - alignment.clamp_max(1.0).pow(2)).clamp_min(0.0).sqrt().contiguous()
    else:
        n_leaves = math.ceil(tk / kv_block)
        pad_t = n_leaves * kv_block - tk
        k_src = torch.cat([k_idx_full, k_idx_full[:, :, -1:, :].expand(b, hkv, pad_t, d_idx)], dim=2) if pad_t > 0 else k_idx_full
        if k_sal_full is not None:
            sal_src = torch.cat([k_sal_full, torch.full((b, hkv, pad_t), -1e9, device=k.device, dtype=torch.float32)], dim=2) if pad_t > 0 else k_sal_full
        else:
            sal_src = None
        leaf_min_pos = torch.arange(n_leaves, device=k.device, dtype=torch.int64) * kv_block
        k_blocks = k_src.view(b, hkv, n_leaves, kv_block, d_idx)
        k_unit = F.normalize(k_blocks.float(), dim=-1)
        if sal_src is not None:
            alpha = F.softmax(sal_src.view(b, hkv, n_leaves, kv_block), dim=-1).unsqueeze(-1)
            c_raw = (alpha * k_unit).sum(dim=3)
        else:
            c_raw = k_unit.mean(dim=3)
        alignment = c_raw.norm(dim=-1).clamp_min(1e-6)
        leaf_centroids = (c_raw / alignment.unsqueeze(-1)).to(k.dtype).contiguous()
        leaf_spread = (1.0 - alignment.clamp_max(1.0).pow(2)).clamp_min(0.0).sqrt().contiguous()

    coarse_centroids = coarse_spread = coarse_children = None

    if n_leaves > top_max_nodes:
        n_coarse = min(n_coarse_target, max(128, n_leaves // 8))
        BH = b * hkv
        lc = leaf_centroids.reshape(BH, n_leaves, d_idx)
        init_idx = torch.linspace(0, n_leaves - 1, n_coarse, device=k.device).long()
        cc = lc[:, init_idx, :]

        for it in range(3):
            sim = torch.bmm(lc, cc.transpose(1, 2))
            assign = sim.argmax(dim=-1)
            if it < 2:
                new_c = torch.zeros((BH, n_coarse, d_idx), device=k.device, dtype=torch.float32)
                new_c.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, d_idx), lc.float())
                norms = new_c.norm(dim=-1, keepdim=True)
                cc = torch.where(norms > 1e-6, (new_c / norms.clamp_min(1e-6)).to(k.dtype), cc)

        max_c = min(96, max(32, (n_leaves // n_coarse) * 4))
        order = torch.argsort(assign.to(torch.int32), dim=-1)
        sorted_c = assign.gather(1, order)

        counts = torch.zeros((BH, n_coarse), device=k.device, dtype=torch.int64)
        counts.scatter_add_(1, assign, torch.ones_like(assign, dtype=torch.int64))
        starts = torch.cumsum(counts, dim=1) - counts
        ranks = torch.arange(n_leaves, device=k.device).unsqueeze(0).expand(BH, -1)
        pos_in_c = ranks - starts.gather(1, sorted_c)
        keep = pos_in_c < max_c

        children = torch.full((BH, n_coarse, max_c), -1, device=k.device, dtype=torch.int32)
        bh_idx = torch.arange(BH, device=k.device).unsqueeze(1).expand(BH, n_leaves)[keep]
        c_idx = sorted_c[keep]
        p_idx = pos_in_c[keep]
        children[bh_idx, c_idx, p_idx] = order[keep].to(torch.int32)

        c_align = (lc.float() * cc.float().gather(1, assign.unsqueeze(-1).expand(-1, -1, d_idx))).sum(dim=-1)
        c_align_sum = torch.zeros((BH, n_coarse), device=k.device, dtype=torch.float32)
        c_align_sum.scatter_add_(1, assign, c_align)
        c_mean_align = (c_align_sum / counts.clamp_min(1).float()).clamp(0.0, 1.0)
        c_sp = (1.0 - c_mean_align.pow(2)).clamp_min(0.0).sqrt()

        coarse_centroids = cc.reshape(b, hkv, n_coarse, d_idx).contiguous()
        coarse_spread = c_sp.reshape(b, hkv, n_coarse).contiguous()
        coarse_children = children.reshape(b, hkv, n_coarse, max_c).contiguous()

    return LSAIndex(
        kv_block=kv_block,
        n_leaves=n_leaves,
        leaf_centroids=leaf_centroids,
        leaf_spread=leaf_spread,
        leaf_min_pos=leaf_min_pos,
        coarse_centroids=coarse_centroids,
        coarse_spread=coarse_spread,
        coarse_children=coarse_children,
        k_far=k_far,
        v_far=v_far,
        orig_pos=orig_pos,
        uses_index_map=(index_map is not None),
        avg_bucket_size=avg_bucket_size,
        n_sink_blocks_fixed=n_sink_blocks_fixed,
    )


def select_far_blocks_lsa(
    q: torch.Tensor,          # [B, Hq, Tq, D] bf16
    index: LSAIndex,
    budget_tokens: int = 4096,
    sink_tokens: int = 128,
    beam_width: int = 64,
    rel_extent: int = 1024,
    q_offset: int = 0,
    q_block: int = 16,
    spread_z: float = 0.0,
    q_chunk_size: int = 512,
    index_map: InklingIndexMap | None = None,
    pool_q_block: bool = False,
) -> torch.Tensor:
    b, hq, tq, d = q.shape
    hkv = index.leaf_centroids.shape[1]
    groups = hq // hkv
    d_idx = index.leaf_centroids.shape[-1]
    n_qblocks = math.ceil(tq / q_block)
    n_sink_blocks = (
        min(index.n_sink_blocks_fixed, index.n_leaves)
        if index.n_sink_blocks_fixed > 0
        else min(math.ceil(sink_tokens / index.kv_block), index.n_leaves)
    )
    if budget_tokens >= 1_000_000:
        k_sel = index.n_leaves
    else:
        k_dyn_req = max(1, math.ceil(max(0, budget_tokens - sink_tokens) / max(1, index.avg_bucket_size)))
        k_sel = max(1, min(n_sink_blocks + k_dyn_req, index.n_leaves))

    qb_max_qpos = q_offset + torch.minimum(
        (torch.arange(n_qblocks, device=q.device) + 1) * q_block - 1,
        torch.tensor(tq - 1, device=q.device),
    )
    qb_max_far_kpos = (qb_max_qpos - rel_extent).contiguous()

    if k_sel >= index.n_leaves:
        all_ids = torch.arange(index.n_leaves, device=q.device, dtype=torch.int32)
        valid = index.leaf_min_pos[None, :] <= qb_max_far_kpos[:, None]
        out = torch.where(valid, all_ids[None, :], torch.tensor(-1, device=q.device, dtype=torch.int32))
        return out.view(1, 1, n_qblocks, index.n_leaves).expand(b, hkv, -1, -1).contiguous()

    pad_q = n_qblocks * q_block - tq
    use_q_pool = pool_q_block and (q_block > 1)
    tok_idx = torch.arange(n_qblocks * q_block, device=q.device).view(n_qblocks, q_block)
    q_mask_2d = (tok_idx < tq)  # [n_qblocks, q_block]

    if index_map is not None:
        # Per-GQA-head projected & inv_tau-scaled queries + calibrated head_bias!
        q_idx, head_bias = index_map.project_queries(q)  # [B, Hkv, G, Tq, d_idx], [Hkv, G]
        if pad_q > 0:
            q_idx = torch.cat([q_idx, torch.zeros((b, hkv, groups, pad_q, d_idx), device=q.device, dtype=q.dtype)], dim=3)
        if use_q_pool:
            # Pool each q_block per GQA head -> 3 vectors/q_block instead of 3*q_block (32x faster routing!)
            q_blk = q_idx.view(b, hkv, groups, n_qblocks, q_block, d_idx)
            denom = q_mask_2d.sum(dim=1).clamp_min(1).view(1, 1, 1, n_qblocks, 1).to(q_blk.dtype)
            q_u = (q_blk.sum(dim=4) / denom).permute(0, 1, 3, 2, 4).contiguous()  # [B, Hkv, n_qblocks, G, d_idx]
            hb_vec = head_bias.view(1, hkv, 1, groups, 1)
            n_q_reps = groups
            tok_valid = torch.ones((n_qblocks, groups), device=q.device, dtype=torch.bool)
        else:
            q_u = q_idx.view(b, hkv, groups, n_qblocks, q_block, d_idx).permute(0, 1, 3, 2, 4, 5).reshape(
                b, hkv, n_qblocks, groups * q_block, d_idx
            )
            hb_vec = head_bias.view(1, hkv, 1, groups, 1, 1).expand(1, hkv, 1, groups, q_block, 1).reshape(
                1, hkv, 1, groups * q_block, 1
            )
            n_q_reps = groups * q_block
            tok_valid = q_mask_2d.unsqueeze(1).expand(-1, groups, -1).reshape(n_qblocks, groups * q_block)
    else:
        q_unit = F.normalize(q.float(), dim=-1).to(q.dtype)
        if pad_q > 0:
            q_unit = torch.cat([q_unit, torch.zeros((b, hq, pad_q, d), device=q.device, dtype=q.dtype)], dim=2)
        if use_q_pool:
            q_blk = q_unit.view(b, hkv, groups, n_qblocks, q_block, d)
            q_u = F.normalize(q_blk.float().sum(dim=4), dim=-1).to(q.dtype).permute(0, 1, 3, 2, 4).contiguous()
            n_q_reps = groups
            tok_valid = torch.ones((n_qblocks, groups), device=q.device, dtype=torch.bool)
        else:
            q_u = q_unit.view(b, hkv, groups, n_qblocks, q_block, d).permute(0, 1, 3, 2, 4, 5).reshape(
                b, hkv, n_qblocks, groups * q_block, d
            )
            n_q_reps = groups * q_block
            tok_valid = q_mask_2d.unsqueeze(1).expand(-1, groups, -1).reshape(n_qblocks, groups * q_block)
        hb_vec = None

    result = torch.full((b, hkv, n_qblocks, k_sel), -1, device=q.device, dtype=torch.int32)
    k_dyn = max(1, k_sel - n_sink_blocks)
    sink_ids = torch.arange(n_sink_blocks, device=q.device, dtype=torch.int32)

    qb_step = max(1, q_chunk_size // max(1, n_q_reps))

    for qs in range(0, n_qblocks, qb_step):
        qe = min(n_qblocks, qs + qb_step)
        cq = qe - qs
        q_sub = q_u[:, :, qs:qe, :, :].reshape(b, hkv, cq * n_q_reps, d_idx)
        tv_sub = tok_valid[qs:qe].view(1, 1, cq, n_q_reps, 1)
        max_kp = qb_max_far_kpos[qs:qe]

        if index.coarse_centroids is None:
            raw_s = torch.matmul(q_sub, index.leaf_centroids.transpose(-2, -1)).float()
            raw_s = raw_s.view(b, hkv, cq, n_q_reps, index.n_leaves)
            if hb_vec is not None:
                raw_s = raw_s + hb_vec
            if spread_z != 0.0:
                raw_s = raw_s + spread_z * index.leaf_spread.view(b, hkv, 1, 1, index.n_leaves)
            raw_s = raw_s.masked_fill(~tv_sub, float("-inf"))
            scores = raw_s.amax(dim=3)

            valid_leaf = index.leaf_min_pos[None, :] <= max_kp[:, None]
            if n_sink_blocks > 0:
                valid_leaf = valid_leaf.clone()
                valid_leaf[:, :n_sink_blocks] = False
            scores.masked_fill_(~valid_leaf.view(1, 1, cq, -1), float("-inf"))

            kk = min(k_dyn, index.n_leaves)
            vals, idx = torch.topk(scores, k=kk, dim=-1)
            dyn_idx = torch.where(torch.isfinite(vals), idx.to(torch.int32), torch.tensor(-1, device=q.device, dtype=torch.int32))
        else:
            n_coarse = index.coarse_centroids.shape[2]
            c_raw = torch.matmul(q_sub, index.coarse_centroids.transpose(-2, -1)).float()
            c_raw = c_raw.view(b, hkv, cq, n_q_reps, n_coarse)
            if hb_vec is not None:
                c_raw = c_raw + hb_vec
            if spread_z != 0.0:
                c_raw = c_raw + spread_z * index.coarse_spread.view(b, hkv, 1, 1, n_coarse)
            c_raw = c_raw.masked_fill(~tv_sub, float("-inf"))
            c_scores = c_raw.amax(dim=3)

            bw = min(beam_width, n_coarse)
            _, top_c = torch.topk(c_scores, k=bw, dim=-1)

            max_c = index.coarse_children.shape[-1]
            flat_tc = top_c.reshape(b, hkv, cq * bw)
            cand = index.coarse_children.gather(2, flat_tc.unsqueeze(-1).expand(-1, -1, -1, max_c))
            cand = cand.view(b, hkv, cq, bw * max_c)

            C = cand.shape[-1]
            cand_valid = cand >= 0
            cand_safe = cand.clamp_min(0).long()
            cand_pos = index.leaf_min_pos[cand_safe]
            cand_valid = cand_valid & (cand_pos <= max_kp.view(1, 1, cq, 1))
            if n_sink_blocks > 0:
                cand_valid = cand_valid & (cand_safe >= n_sink_blocks)

            flat_cand = cand_safe.reshape(b, hkv, cq * C)
            lc_g = index.leaf_centroids.gather(2, flat_cand.unsqueeze(-1).expand(-1, -1, -1, d_idx)).view(b, hkv, cq, C, d_idx)
            q_mat = q_u[:, :, qs:qe, :, :]
            l_scores = torch.matmul(q_mat, lc_g.transpose(-2, -1)).float()
            if hb_vec is not None:
                l_scores = l_scores + hb_vec
            l_scores = l_scores.masked_fill(~tv_sub, float("-inf"))
            scores = l_scores.amax(dim=3)
            if spread_z != 0.0:
                sp_g = index.leaf_spread.gather(2, flat_cand).view(b, hkv, cq, C)
                scores = scores + spread_z * sp_g
            scores.masked_fill_(~cand_valid, float("-inf"))

            kk = min(k_dyn, C)
            vals, sel_pos = torch.topk(scores, k=kk, dim=-1)
            chosen = cand.gather(-1, sel_pos)
            dyn_idx = torch.where(torch.isfinite(vals), chosen, torch.tensor(-1, device=q.device, dtype=torch.int32))

        if n_sink_blocks > 0:
            sink_valid = index.leaf_min_pos[:n_sink_blocks][None, :] <= max_kp[:, None]
            s_blk = torch.where(sink_valid, sink_ids[None, :], torch.tensor(-1, device=q.device, dtype=torch.int32))
            result[:, :, qs:qe, :n_sink_blocks] = s_blk.view(1, 1, cq, n_sink_blocks).expand(b, hkv, -1, -1)
            result[:, :, qs:qe, n_sink_blocks:n_sink_blocks + dyn_idx.shape[-1]] = dyn_idx
        else:
            result[:, :, qs:qe, :dyn_idx.shape[-1]] = dyn_idx

    return result


# ---------------------------------------------------------------------------
# Unified InklingSSA v4/v5 Entry Point (supports optional distilled InklingIndexMap)
# ---------------------------------------------------------------------------

def inkling_ssa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    *,
    budget_tokens: int = 4096,
    sink_tokens: int = 128,
    beam_width: int = 256,
    kv_block: int = 16,
    q_block: int = 16,
    top_max_nodes: int = 16384,
    cluster_pages: bool = False,
    page_size: int = 4096,
    n_kmeans_iters: int = 3,
    use_ward: bool = False,
    ward_block_size: int = 1024,
    ward_bucket_size: int = 16,
    ward_bucket_cap: int = 32,
    spread_z: float = 0.0,
    scaling: float | None = None,
    q_offset: int = 0,
    index: LSAIndex | None = None,
    index_map: InklingIndexMap | None = None,
    pool_q_block: bool = False,
    return_timings: bool = False,
):
    rel_extent = rel_proj.shape[-1]
    if scaling is None:
        scaling = q.shape[-1] ** -0.5

    timings = {}
    if return_timings:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

    out_local, lse2_local = triton_inkling_local_rel_attn(
        q, k, v, rel_states, rel_proj, sinks, scaling=scaling, q_offset=q_offset
    )

    if return_timings:
        torch.cuda.synchronize()
        timings["local_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()

    if q_offset + q.shape[2] <= rel_extent:
        if index is None:
            index = build_lsa_index(
                k, v, kv_block=kv_block, top_max_nodes=top_max_nodes,
                cluster_pages=cluster_pages, page_size=page_size, n_kmeans_iters=n_kmeans_iters,
                index_map=index_map, use_ward=use_ward, sink_tokens=sink_tokens,
                ward_block_size=ward_block_size, ward_bucket_size=ward_bucket_size,
                ward_bucket_cap=ward_bucket_cap,
            )
        return (out_local, index, timings) if return_timings else (out_local, index)

    if index is None:
        index = build_lsa_index(
            k, v, kv_block=kv_block, top_max_nodes=top_max_nodes,
            cluster_pages=cluster_pages, page_size=page_size, n_kmeans_iters=n_kmeans_iters,
            index_map=index_map, use_ward=use_ward, sink_tokens=sink_tokens,
            ward_block_size=ward_block_size, ward_bucket_size=ward_bucket_size,
            ward_bucket_cap=ward_bucket_cap,
        )

    if return_timings:
        torch.cuda.synchronize()
        timings["tree_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()

    block_indices = select_far_blocks_lsa(
        q, index,
        budget_tokens=budget_tokens,
        sink_tokens=sink_tokens,
        beam_width=beam_width,
        rel_extent=rel_extent,
        q_offset=q_offset,
        q_block=q_block,
        spread_z=spread_z,
        index_map=index_map,
        pool_q_block=pool_q_block,
    )

    if return_timings:
        torch.cuda.synchronize()
        timings["route_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()

    k_use = index.k_far if index.k_far is not None else k
    v_use = index.v_far if index.v_far is not None else v
    out_far, lse2_far = triton_inkling_far_sparse_attn(
        q, k_use, v_use, block_indices,
        orig_pos=index.orig_pos,
        rel_extent=rel_extent,
        scaling=scaling,
        q_offset=q_offset,
        q_block=q_block,
        kv_block=index.kv_block,
    )
    out = merge_local_and_far(out_local, lse2_local, out_far, lse2_far)

    if return_timings:
        torch.cuda.synchronize()
        timings["far_ms"] = (time.perf_counter() - t0) * 1000
        return out, index, timings

    return out, index
