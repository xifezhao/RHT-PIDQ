"""Symmetric mid-rise quantizer, Hoeffding dynamic range scaling, and fast clamping.

Implements Section III-A/B and Section IV-D quantization equations with strict
unbiasedness under Schuchman's condition:
    z_bar_i = clip(floor((z_i + d_i) / Delta_x), -2^{b-1}, 2^{b-1} - 1)
    z_hat_i = Delta_x * (z_bar_i + 0.5) - d_i
"""

from __future__ import annotations

import math

import torch


def compute_hoeffding_params(
    x: torch.Tensor,
    bit_bits: int,
    delta_hoeff: float = 0.01,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Hoeffding envelope M_x, step size Delta_x, and vector L2 norm.

    Args:
        x: Input tensor of shape (..., d).
        bit_bits: Quantization wordlength b_bits >= 2.
        delta_hoeff: Per-operand non-clipping failure probability budget (default 0.01).
        eps: Numerical floor to prevent division by zero on all-zero vectors.

    Returns:
        Tuple (norm_x, m_x, delta_x), each of shape (..., 1).
    """
    if bit_bits < 2:
        raise ValueError(f"bit_bits must be >= 2, got {bit_bits}.")
    d = x.shape[-1]
    lambda_hoeff = math.log(2.0 * d / delta_hoeff)
    norm_x = torch.linalg.vector_norm(x.to(torch.float32), ord=2, dim=-1, keepdim=True)
    m_x = norm_x * math.sqrt(2.0 * lambda_hoeff / d)
    levels_span = float((1 << bit_bits) - 1)
    delta_x = (2.0 * m_x / levels_span).clamp_min(eps)
    return norm_x.to(x.dtype), m_x.to(x.dtype), delta_x.to(x.dtype)


def compute_max_abs_step(
    x: torch.Tensor,
    bit_bits: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute per-vector max-abs uniform step size Delta = 2 * max(|x|) / (2^b - 1)."""
    max_abs = x.abs().amax(dim=-1, keepdim=True)
    levels_span = float((1 << bit_bits) - 1)
    return (2.0 * max_abs / levels_span).clamp_min(eps)


def mid_rise_quantize(
    w: torch.Tensor,
    delta: torch.Tensor,
    bit_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric mid-rise quantization with 2-bit saturation clamping telemetry."""
    q_min = -(1 << (bit_bits - 1))
    q_max = (1 << (bit_bits - 1)) - 1
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    scaled = w.to(work_dtype) / delta.to(work_dtype)
    raw_idx = torch.floor(scaled).to(torch.int32)
    overflow_mask = (raw_idx < q_min) | (raw_idx > q_max)
    clamped = raw_idx.clamp(q_min, q_max)
    return clamped, overflow_mask


def mid_rise_dequantize(
    z_bar: torch.Tensor,
    delta: torch.Tensor,
    dither: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reconstruct mid-rise quantized coordinates with optional subtractive de-dithering."""
    target_dtype = dtype if dtype is not None else delta.dtype
    work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
    out = delta.to(work_dtype) * (z_bar.to(work_dtype) + 0.5)
    if dither is not None:
        out = out - dither.to(work_dtype)
    return out.to(target_dtype)
