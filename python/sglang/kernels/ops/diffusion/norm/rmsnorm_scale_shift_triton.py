# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm + adaLN scale/shift with per-token modulation (Triton).

Computes, for each token row,

    y = rmsnorm(x) * (1 + scale) + shift

where ``x`` is ``[B, S, D]`` (bf16/fp16/fp32), the RMSNorm weight is ``[D]``, and
the per-token ``scale``/``shift`` are ``[B, S, D]`` views (cast to fp32 in
kernel). ``scale``/``shift`` are typically non-contiguous ``chunk`` views of the
``[B, S, 6D]`` modulation tensor, so the kernel takes their row stride and reads
them strided instead of materializing contiguous copies. The whole chain runs in
one kernel in fp32 with a single rounding to the output dtype, replacing the
eager LingBot chain ``(norm(x) * (1 + scale) + shift).to(dtype)``.

Unlike the bit-exact ``rmsnorm_scale_shift_bitexact`` (ERNIE), this kernel does
*not* reproduce PyTorch's parallel variance reduction order bit-for-bit, so it
is intended for the request-gated (``quality="lossless"``/``"high"``) fusion
path, matching the existing quality-gated LingBot RMSNorm fusion.

``rmsnorm_indexed_scale_shift`` is the same chain for MiniMax-H3, whose
``scale``/``shift`` rows come from small ``[M, D]`` AdaLN tables picked per
token by an index.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.arch import current_arch
from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _rmsnorm_scale_shift_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    mod_row_stride,
    SEQ,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_SEQ: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    seq_blk_id = tl.program_id(0)
    seq_id = seq_blk_id * BLOCK_SIZE_SEQ

    seq_offset = seq_id + tl.arange(0, BLOCK_SIZE_SEQ)[:, None]
    s_mask = seq_offset < SEQ
    d_offset = tl.arange(0, BLOCK_SIZE_DIM)[None, :]
    d_mask = d_offset < DIM
    mask = s_mask & d_mask

    xy_ptr = seq_offset * DIM + d_offset
    mod_ptr = seq_offset * mod_row_stride + d_offset

    x = tl.load(x_ptr + xy_ptr, mask=mask, other=0.0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / DIM
    rstd = tl.math.rsqrt(mean_square + EPS)
    w = tl.load(w_ptr + d_offset, mask=d_mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)

    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + xy_ptr, y, mask=mask)


@register_custom_op(op_name="rmsnorm_scale_shift_per_token_cuda", out_shape="x")
def _rmsnorm_scale_shift_per_token_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    shape = x.shape
    out = torch.empty_like(x)
    x2 = x.reshape(-1, shape[-1])
    out2 = out.reshape(-1, shape[-1])
    scale2 = scale.reshape(-1, shape[-1])
    shift2 = shift.reshape(-1, shape[-1])
    S, D = x2.shape

    # scale/shift share the row stride of their parent modulation tensor
    # (contiguous rows, possibly strided across the 6*D row).
    assert scale2.stride(0) == shift2.stride(0)
    mod_row_stride = scale2.stride(0)

    block_size_seq = min(16, triton.next_power_of_2(max(1, S // 512)))
    grid = (triton.cdiv(S, block_size_seq),)
    with torch.get_device_module().device(x.device):
        _rmsnorm_scale_shift_kernel[grid](
            out2,
            x2,
            weight,
            scale2,
            shift2,
            mod_row_stride,
            S,
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            BLOCK_SIZE_SEQ=block_size_seq,
        )
    return out


def can_use_rmsnorm_scale_shift_per_token(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.dim() == 3
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.is_cuda
        and weight.dim() == 1
        and weight.numel() == x.shape[-1]
        and scale.shape == x.shape
        and shift.shape == x.shape
        and scale.dtype == shift.dtype
        and scale.dtype in (torch.float16, torch.bfloat16, torch.float32)
        # rows must be contiguous (stride(1) == 1); row stride may differ
        # (non-contiguous chunk views of the [B, S, 6D] modulation tensor).
        and scale.stride(0) == shift.stride(0)
        and scale.stride(2) == 1
        and shift.stride(2) == 1
        and x.numel() > 0
    )


def rmsnorm_scale_shift_per_token(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``rmsnorm(x) * (1 + scale) + shift`` with per-token scale/shift."""
    return _rmsnorm_scale_shift_per_token_cuda(x, weight, scale, shift, eps)


@triton.jit
def _rmsnorm_indexed_scale_shift_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    mod_ptr = tl.load(idx_ptr + row * idx_stride) * mod_row_stride + cols

    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + row * DIM + cols, y, mask=mask)


@register_custom_op(op_name="rmsnorm_indexed_scale_shift_cuda", out_shape="x")
def _rmsnorm_indexed_scale_shift_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    S, D = x.shape
    # one row per program: packing more rows spills the fp32 row tiles
    # (16 rows of 5376 ran 24x slower on H200)
    with torch.get_device_module().device(x.device):
        _rmsnorm_indexed_scale_shift_kernel[(S,)](
            out,
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return out


@triton.jit
def _indexed_gate_rmsnorm_scale_shift_kernel(
    y_ptr,
    x_ptr,
    other_ptr,
    gate_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    gate_row_stride,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    index = tl.load(idx_ptr + row * idx_stride)

    # _indexed_gate_bf16_kernel's residual, stored in place at its rounding
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * gate_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    other = tl.load(other_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    x = (x + round_bf16_to_fp32(gate * other)).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * DIM + cols, x, mask=mask)

    # then _rmsnorm_indexed_scale_shift_kernel on the stored row
    x = x.to(tl.float32)
    mod_ptr = index * mod_row_stride + cols
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + row * DIM + cols, y, mask=mask)


@register_custom_op(
    op_name="indexed_gate_rmsnorm_scale_shift_cuda",
    mutates_args=["x"],
    out_shape="x",
)
def _indexed_gate_rmsnorm_scale_shift_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    S, D = x.shape
    with torch.get_device_module().device(x.device):
        _indexed_gate_rmsnorm_scale_shift_kernel[(S,)](
            out,
            x,
            other,
            gate,
            weight,
            scale,
            shift,
            indices,
            gate.stride(0),
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return out


def can_use_indexed_gate_rmsnorm_scale_shift(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        x.dtype == other.dtype == gate.dtype == torch.bfloat16
        and other.shape == x.shape
        and other.is_contiguous()
        and gate.dim() == 2
        and gate.shape[1] == x.shape[1]
        and gate.stride(1) == 1
        and can_use_rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices)
    )


def indexed_gate_rmsnorm_scale_shift_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``indexed_gate_bf16_(x, gate, other, indices)`` then
    ``rmsnorm_indexed_scale_shift`` of the updated ``x``, in one pass with the
    same roundings; ``x`` is updated in place and the normed rows returned."""
    return _indexed_gate_rmsnorm_scale_shift_cuda(
        x, gate, other, weight, shift, scale, indices, eps
    )


def can_use_rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.numel() > 0
        and weight.is_cuda
        and weight.dim() == 1
        and weight.numel() == x.shape[1]
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[1] == x.shape[1]
        and shift.stride(0) == scale.stride(0)
        and shift.stride(1) == scale.stride(1) == 1
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and not indices.dtype.is_floating_point
    )


def rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``rmsnorm(x) * (1 + scale[indices]) + shift[indices]`` over [T, D]
    rows, in fp32 with one rounding: the AdaLN modulation tables are indexed
    per row instead of materialized per token."""
    return _rmsnorm_indexed_scale_shift_cuda(x, weight, shift, scale, indices, eps)


@triton.jit
def _rmsnorm_indexed_scale_shift_fp8_kernel(
    q_ptr,
    s_ptr,
    y_bf16_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    KEEP_BF16: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    mod_ptr = tl.load(idx_ptr + row * idx_stride) * mod_row_stride + cols

    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    if KEEP_BF16:
        tl.store(y_bf16_ptr + row * DIM + cols, y, mask=mask)

    y_masked = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y_masked), axis=0)
    q_scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
    inv_scale = 1.0 / q_scale
    y_q = tl.minimum(tl.maximum(y_masked * inv_scale, -448.0), 448.0).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_ptr + row * DIM + cols, y_q, mask=mask)
    tl.store(s_ptr + row, q_scale)


@register_custom_op(
    op_name="rmsnorm_indexed_scale_shift_fp8_cuda",
    mutates_args=["out_q", "out_s"],
)
def _rmsnorm_indexed_scale_shift_fp8_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> None:
    S, D = x.shape
    with torch.get_device_module().device(x.device):
        _rmsnorm_indexed_scale_shift_fp8_kernel[(S,)](
            out_q,
            out_s,
            x,  # unused when KEEP_BF16=False; keeps pointer dtype valid
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            KEEP_BF16=False,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )


@register_custom_op(
    op_name="rmsnorm_indexed_scale_shift_fp8_with_bf16_cuda",
    mutates_args=["out_q", "out_s", "out_bf16"],
)
def _rmsnorm_indexed_scale_shift_fp8_with_bf16_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    out_bf16: torch.Tensor,
) -> None:
    S, D = x.shape
    with torch.get_device_module().device(x.device):
        _rmsnorm_indexed_scale_shift_fp8_kernel[(S,)](
            out_q,
            out_s,
            out_bf16,
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            KEEP_BF16=True,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )


@triton.jit
def _indexed_gate_rmsnorm_scale_shift_fp8_kernel(
    q_ptr,
    s_ptr,
    x_ptr,
    other_ptr,
    gate_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    gate_row_stride,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    index = tl.load(idx_ptr + row * idx_stride)

    # _indexed_gate_bf16_kernel's residual, stored in place at its rounding
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * gate_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    other = tl.load(other_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    x = (x + round_bf16_to_fp32(gate * other)).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * DIM + cols, x, mask=mask)

    # RMSNorm + indexed AdaLN + dynamic per-token FP8 quantization in one pass
    x = x.to(tl.float32)
    mod_ptr = index * mod_row_stride + cols
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift

    y_masked = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y_masked), axis=0)
    q_scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
    inv_scale = 1.0 / q_scale
    y_q = tl.minimum(tl.maximum(y_masked * inv_scale, -448.0), 448.0).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_ptr + row * DIM + cols, y_q, mask=mask)
    tl.store(s_ptr + row, q_scale)


@register_custom_op(
    op_name="indexed_gate_rmsnorm_scale_shift_fp8_cuda",
    mutates_args=["x", "out_q", "out_s"],
)
def _indexed_gate_rmsnorm_scale_shift_fp8_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> None:
    S, D = x.shape
    with torch.get_device_module().device(x.device):
        _indexed_gate_rmsnorm_scale_shift_fp8_kernel[(S,)](
            out_q,
            out_s,
            x,
            other,
            gate,
            weight,
            scale,
            shift,
            indices,
            gate.stride(0),
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )


def can_use_rmsnorm_indexed_scale_shift_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        torch.version.hip is None
        and can_use_rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices)
        and x.shape[1] % 16 == 0
        and current_arch().is_sm_at_least(8, 9)
    )


def rmsnorm_indexed_scale_shift_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    *,
    keep_bf16: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Fused ``rmsnorm(x) * (1 + scale[indices]) + shift[indices]`` with dynamic
    per-token FP8 E4M3 quantization.

    Returns ``(y_bf16 | None, out_q, out_s)`` where ``out_q`` is ``[T, D]``
    ``float8_e4m3fn`` and ``out_s`` is ``[T, 1]`` ``float32`` per-row scale.
    """
    S, D = x.shape
    out_q = torch.empty((S, D), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty((S, 1), dtype=torch.float32, device=x.device)
    if keep_bf16:
        out_bf16 = torch.empty_like(x)
        _rmsnorm_indexed_scale_shift_fp8_with_bf16_cuda(
            x, weight, shift, scale, indices, eps, out_q, out_s, out_bf16
        )
        return out_bf16, out_q, out_s
    _rmsnorm_indexed_scale_shift_fp8_cuda(
        x, weight, shift, scale, indices, eps, out_q, out_s
    )
    return None, out_q, out_s


def can_use_indexed_gate_rmsnorm_scale_shift_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        torch.version.hip is None
        and can_use_indexed_gate_rmsnorm_scale_shift(
            x, gate, other, weight, shift, scale, indices
        )
        and x.shape[1] % 16 == 0
        and current_arch().is_sm_at_least(8, 9)
    )


def indexed_gate_rmsnorm_scale_shift_fp8_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place ``indexed_gate_bf16_(x, gate, other, indices)`` followed by
    fused RMSNorm + indexed AdaLN + per-token FP8 E4M3 quantization in one pass.

    Mutates ``x`` in place and returns ``(out_q, out_s)``.
    """
    S, D = x.shape
    out_q = torch.empty((S, D), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty((S, 1), dtype=torch.float32, device=x.device)
    _indexed_gate_rmsnorm_scale_shift_fp8_cuda(
        x, gate, other, weight, shift, scale, indices, eps, out_q, out_s
    )
    return out_q, out_s


__all__ = [
    "can_use_indexed_gate_rmsnorm_scale_shift",
    "can_use_indexed_gate_rmsnorm_scale_shift_fp8",
    "can_use_rmsnorm_indexed_scale_shift",
    "can_use_rmsnorm_indexed_scale_shift_fp8",
    "indexed_gate_rmsnorm_scale_shift_",
    "indexed_gate_rmsnorm_scale_shift_fp8_",
    "can_use_rmsnorm_scale_shift_per_token",
    "rmsnorm_indexed_scale_shift",
    "rmsnorm_indexed_scale_shift_fp8",
    "rmsnorm_scale_shift_per_token",
]
