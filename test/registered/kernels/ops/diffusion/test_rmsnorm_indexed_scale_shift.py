"""MiniMax-H3's fused RMSNorm + indexed AdaLN (quality lossless/high) against the
same math in fp32 with one rounding, and against the reference rounding chain."""

import sys

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    can_use_indexed_gate_rmsnorm_scale_shift,
    can_use_indexed_gate_rmsnorm_scale_shift_fp8,
    can_use_rmsnorm_indexed_scale_shift,
    can_use_rmsnorm_indexed_scale_shift_fp8,
    indexed_gate_bf16_,
    indexed_gate_rmsnorm_scale_shift_,
    indexed_gate_rmsnorm_scale_shift_fp8_,
    indexed_scale_shift_bf16_,
    rmsnorm_indexed_scale_shift,
    rmsnorm_indexed_scale_shift_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

EPS = 1e-5


def _inputs(rows: int, hidden: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (2 * torch.randn(rows, hidden, device="cuda", generator=g)).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    # H3's shift/scale are chunks of one [M, 6 * hidden] AdaLN output
    adaln = (0.1 * torch.randn(3, 6 * hidden, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    shift, scale = adaln[:, :hidden], adaln[:, hidden : 2 * hidden]
    indices = torch.randint(0, 3, (rows,), device="cuda", generator=g)
    return x, weight, shift, scale, indices


@pytest.mark.parametrize("hidden", [1024, 5376])
@pytest.mark.parametrize("rows", [1, 37, 1025])
def test_matches_fp32_single_rounding(rows: int, hidden: int) -> None:
    x, weight, shift, scale, indices = _inputs(rows, hidden, rows + hidden)
    assert can_use_rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices)
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    ref = normed * (1 + scale[indices].float()) + shift[indices].float()
    got = rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices, EPS)
    # only the reduction order differs: at most one bf16 rounding step apart
    torch.testing.assert_close(got.float(), ref, rtol=2**-7, atol=2**-7)


def test_stays_within_rounding_of_the_reference_chain() -> None:
    x, weight, shift, scale, indices = _inputs(1025, 5376, 7)
    norm = nn.RMSNorm(5376, eps=EPS, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(weight)
    chain = indexed_scale_shift_bf16_(norm(x), shift, scale, indices)
    got = rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices, EPS)
    torch.testing.assert_close(got.float(), chain.float(), rtol=2**-6, atol=2**-6)


@pytest.mark.parametrize("hidden", [1024, 5376])
@pytest.mark.parametrize("rows", [1, 37, 8256])
def test_gated_norm_matches_gate_then_norm_bitwise(rows: int, hidden: int) -> None:
    """The one-pass gated residual + norm writes the same residual and normed
    rows as indexed_gate_bf16_ followed by rmsnorm_indexed_scale_shift."""
    x, weight, shift, scale, indices = _inputs(rows, hidden, rows * hidden)
    g = torch.Generator(device="cuda").manual_seed(rows)
    other = (4 * torch.randn(rows, hidden, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    gate = (torch.randn(3, 6 * hidden, device="cuda", generator=g)).to(torch.bfloat16)[
        :, 2 * hidden : 3 * hidden
    ]
    assert can_use_indexed_gate_rmsnorm_scale_shift(
        x, gate, other, weight, shift, scale, indices
    )
    x_ref = indexed_gate_bf16_(x.clone(), gate, other, indices)
    ref = rmsnorm_indexed_scale_shift(x_ref, weight, shift, scale, indices, EPS)
    got = indexed_gate_rmsnorm_scale_shift_(
        x, gate, other, weight, shift, scale, indices, EPS
    )
    assert torch.equal(x, x_ref) and torch.equal(got, ref)


def _has_sm89_cuda() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (8, 9)
    )


def _ref_per_token_fp8(y_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = y_fp32.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / 448.0)).clamp(min=1.0e-12)
    q = (y_fp32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


@pytest.mark.skipif(not _has_sm89_cuda(), reason="FP8 e4m3fn kernel requires SM89+ CUDA")
@pytest.mark.parametrize("hidden", [1024, 5376])
@pytest.mark.parametrize("rows", [1, 37, 518])
@pytest.mark.parametrize("keep_bf16", [False, True])
def test_fp8_matches_fp32_reference(rows: int, hidden: int, keep_bf16: bool) -> None:
    x, weight, shift, scale, indices = _inputs(rows, hidden, rows + hidden + int(keep_bf16))
    # Ensure all-zero row produces finite output without NaN/Inf.
    if rows > 1:
        x[0].zero_()
        shift[indices[0]].zero_()
    assert can_use_rmsnorm_indexed_scale_shift_fp8(x, weight, shift, scale, indices)

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    ref_y = normed * (1 + scale[indices].float()) + shift[indices].float()
    ref_q, ref_s = _ref_per_token_fp8(ref_y)

    got_bf16, got_q, got_s = rmsnorm_indexed_scale_shift_fp8(
        x, weight, shift, scale, indices, EPS, keep_bf16=keep_bf16
    )
    assert got_q.shape == (rows, hidden) and got_q.dtype == torch.float8_e4m3fn
    assert got_s.shape == (rows, 1) and got_s.dtype == torch.float32
    assert got_q.is_contiguous() and got_s.is_contiguous()
    assert torch.isfinite(got_q.float()).all() and torch.isfinite(got_s).all()

    torch.testing.assert_close(got_s, ref_s, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        got_q.float() * got_s, ref_q.float() * ref_s, rtol=1e-1, atol=2e-2
    )
    if keep_bf16:
        assert got_bf16 is not None and got_bf16.dtype == x.dtype
        ref_bf16 = rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices, EPS)
        # Different Triton kernel layouts can change the fp32 reduction order by
        # 1 ULP, flipping boundary values by at most one bf16 rounding step.
        torch.testing.assert_close(
            got_bf16.float(), ref_bf16.float(), rtol=2**-7, atol=2**-7
        )
    else:
        assert got_bf16 is None


@pytest.mark.skipif(not _has_sm89_cuda(), reason="FP8 e4m3fn kernel requires SM89+ CUDA")
@pytest.mark.parametrize("hidden", [1024, 5376])
@pytest.mark.parametrize("rows", [1, 37, 518])
def test_gated_norm_fp8_matches_gate_then_norm_fp8_bitwise(
    rows: int, hidden: int
) -> None:
    x, weight, shift, scale, indices = _inputs(rows, hidden, rows * hidden)
    g = torch.Generator(device="cuda").manual_seed(rows)
    other = (4 * torch.randn(rows, hidden, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    gate = (torch.randn(3, 6 * hidden, device="cuda", generator=g)).to(torch.bfloat16)[
        :, 2 * hidden : 3 * hidden
    ]
    assert can_use_indexed_gate_rmsnorm_scale_shift_fp8(
        x, gate, other, weight, shift, scale, indices
    )
    x_ref = indexed_gate_bf16_(x.clone(), gate, other, indices)
    _, ref_q, ref_s = rmsnorm_indexed_scale_shift_fp8(
        x_ref, weight, shift, scale, indices, EPS, keep_bf16=False
    )
    got_q, got_s = indexed_gate_rmsnorm_scale_shift_fp8_(
        x, gate, other, weight, shift, scale, indices, EPS
    )
    assert torch.equal(x, x_ref)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_s, ref_s)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
