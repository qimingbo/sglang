from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache_once
def _jit_usp_relayout_module(dtype: torch.dtype) -> Module:
    if dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(f"Unsupported usp_merge_heads dtype: {dtype}")
    args = make_cpp_args(dtype)
    return load_jit(
        "diffusion_usp_relayout",
        *args,
        cuda_files=["diffusion/usp_relayout.cuh"],
        cuda_wrappers=[
            (
                "usp_merge_heads",
                f"usp_relayout::UspMergeHeadsKernel<{args}>::run",
            ),
            (
                "usp_merge_heads_fp8",
                f"usp_relayout::UspMergeHeadsFP8Kernel<{args}>::run",
            ),
        ],
    )


def _fake_merge_heads(x: torch.Tensor) -> torch.Tensor:
    world, seq, batch, h_local, head_dim = x.shape
    return x.new_empty((batch, seq, world, h_local, head_dim))


@register_custom_op(
    op_name="diffusion_usp_merge_heads",
    mutates_args=[],
    fake_impl=_fake_merge_heads,
)
def _usp_merge_heads_cuda(x: torch.Tensor) -> torch.Tensor:
    world, seq, batch, h_local, head_dim = x.shape
    out = x.new_empty((batch, seq, world, h_local, head_dim))
    module = _jit_usp_relayout_module(x.dtype)
    module.usp_merge_heads(out, x)
    return out


def can_use_usp_merge_heads(x: torch.Tensor) -> bool:
    return (
        torch.version.hip is None
        and x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and x.numel() > 0
        and x.is_contiguous()
    )


def usp_merge_heads(x: torch.Tensor) -> torch.Tensor:
    """Merge Ulysses output heads with an exact eager fallback.

    The backend selection lives here so callers only express the layout
    transformation. Unsupported devices, layouts, and compiled regions retain
    the original PyTorch operation.
    """
    if not torch.compiler.is_compiling() and can_use_usp_merge_heads(x):
        return _usp_merge_heads_cuda(x)
    return x.permute(2, 1, 0, 3, 4).contiguous()


@register_custom_op(
    op_name="diffusion_usp_merge_heads_fp8",
    mutates_args=["out_q", "out_s"],
)
def _usp_merge_heads_fp8_cuda(
    x: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> None:
    module = _jit_usp_relayout_module(x.dtype)
    module.usp_merge_heads_fp8(out_q, out_s, x)


def can_use_usp_merge_heads_fp8(x: torch.Tensor) -> bool:
    """Whether ``x`` can run the fused CUDA Ulysses head-merge + per-token FP8 kernel."""
    if not can_use_usp_merge_heads(x) or x.ndim != 5:
        return False
    world, _seq, _batch, h_local, head_dim = x.shape
    return (
        (world * h_local * head_dim) % 16 == 0
        and current_arch().is_sm_at_least(8, 9)
    )


def usp_merge_heads_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge Ulysses output heads ``[W, S, B, H, D] -> [B, S, W, H, D]`` and
    quantize each ``(b, s)`` token row to dynamic per-token FP8 E4M3.

    Returns ``(out_q, out_s)`` where ``out_q`` has shape ``(B, S, W, H, D)``
    with dtype ``float8_e4m3fn`` and ``out_s`` has shape ``(B, S, 1)`` with
    dtype ``float32``.
    """
    world, seq, batch, h_local, head_dim = x.shape
    out_q = torch.empty(
        (batch, seq, world, h_local, head_dim),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    out_s = torch.empty((batch, seq, 1), dtype=torch.float32, device=x.device)
    _usp_merge_heads_fp8_cuda(x, out_q, out_s)
    return out_q, out_s
