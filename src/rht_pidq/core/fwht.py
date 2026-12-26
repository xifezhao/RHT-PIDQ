"""Fast Walsh-Hadamard Transform (FWHT) and Randomized Hadamard Transforms (RHT).

Implements both GPU-vectorized orthonormal FWHT and the Section IV-B folded
fixed-point Butterfly Processing Element (BPE) with alternating unscaled
addition (odd stages) and convergent Round-to-Nearest-Even (RNE) right-shift
(even stages).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def pad_to_pow2(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Zero-pad the last dimension of x to the next power of two."""
    orig_d = x.shape[-1]
    target_d = next_power_of_two(orig_d)
    if target_d == orig_d:
        return x, orig_d
    return F.pad(x, (0, target_d - orig_d), mode="constant", value=0.0), orig_d


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal Walsh-Hadamard transform along the last dimension.

    Args:
        x: Input tensor of shape (..., d) where d is a power of two.

    Returns:
        Transformed tensor y = H_tilde_d @ x with ||y||_2 == ||x||_2.
    """
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-two last dimension, got {d}.")
    if d == 1:
        return x.clone()

    orig_shape = x.shape
    h = x.reshape(-1, d)
    n_stages = d.bit_length() - 1
    for stage in range(n_stages):
        step = 1 << stage
        h = h.view(-1, d // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
    h = h.reshape(orig_shape)
    return h * (1.0 / math.sqrt(d))


def _rne_shift_right_one(val: torch.Tensor) -> torch.Tensor:
    """Convergent Round-to-Nearest-Even (RNE) division by 2 on int64 tensors.

    Implements hardware convergent rounding:
    - If LSB == 0: exact arithmetic right shift (val >> 1).
    - If LSB == 1: round to nearest even integer.
    """
    q = val >> 1  # floor(val / 2)
    rem = val & 1
    # If rem == 1, tie between q and q+1; choose whichever is even:
    # q is odd iff (q & 1) == 1 -> add 1 to make it even.
    return q + (rem & (q & 1))


def fwht_folded_fixed_point(
    x: torch.Tensor,
    frac_bits: int = 12,
    return_float: bool = True,
) -> torch.Tensor:
    """Bit-accurate simulation of the Section IV-B folded fixed-point FWHT datapath.

    Uses alternating scaling across the log2(d) stages:
    - Odd stages (1, 3, ...): unscaled butterfly add/sub.
    - Even stages (2, 4, ...): butterfly add/sub followed by RNE right-shift (>> 1).
    If log2(d) is odd, an output scaling by 1/sqrt(2) preserves orthonormality.

    Args:
        x: Input tensor (..., d) with power-of-two d.
        frac_bits: Number of fractional bits in Q-format fixed-point representation.
        return_float: If True, convert back to float64/float32; otherwise return int64.

    Returns:
        Fixed-point FWHT output tensor.
    """
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"Folded FWHT requires power-of-two last dimension, got {d}.")
    orig_shape = x.shape
    scale = float(1 << frac_bits)
    h = torch.round(x.to(torch.float64) * scale).to(torch.int64).reshape(-1, d)

    n_stages = d.bit_length() - 1
    for stage_idx in range(n_stages):
        step = 1 << stage_idx
        h = h.view(-1, d // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        s_add = a + b
        s_sub = a - b
        # 1-indexed stage number = stage_idx + 1
        if (stage_idx + 1) % 2 == 0:
            s_add = _rne_shift_right_one(s_add)
            s_sub = _rne_shift_right_one(s_sub)
        h = torch.stack((s_add, s_sub), dim=2).reshape(-1, d)

    h = h.reshape(orig_shape)
    if not return_float:
        return h
    out = h.to(torch.float64) / scale
    if n_stages % 2 == 1:
        out = out * (1.0 / math.sqrt(2.0))
    return out.to(x.dtype)


def sample_rademacher(
    d: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a Rademacher sign vector xi in {-1, +1}^d."""
    bits = torch.randint(0, 2, (d,), device=device, generator=generator, dtype=torch.int8)
    return (bits.to(dtype) * 2.0) - 1.0


def rht_single_stage(
    x: torch.Tensor,
    signs: torch.Tensor,
    fixed_point: bool = False,
    frac_bits: int = 12,
) -> torch.Tensor:
    """Compute single-stage randomized Hadamard transform R_1 x = H_tilde_d diag(signs) x."""
    signed = x * signs.to(device=x.device, dtype=x.dtype)
    if fixed_point:
        return fwht_folded_fixed_point(signed, frac_bits=frac_bits, return_float=True)
    return fwht(signed)


def rht_single_stage_inverse(
    z: torch.Tensor,
    signs: torch.Tensor,
) -> torch.Tensor:
    """Compute inverse single-stage RHT: R_1^T z = diag(signs) H_tilde_d z."""
    return fwht(z) * signs.to(device=z.device, dtype=z.dtype)


def rht_two_stage(
    x: torch.Tensor,
    signs1: torch.Tensor,
    signs2: torch.Tensor,
) -> torch.Tensor:
    """Compute two-stage cascaded RHT (DRIVE-2): R_2 x = H_tilde_d Xi_2 H_tilde_d Xi_1 x."""
    stage1 = rht_single_stage(x, signs1, fixed_point=False)
    return rht_single_stage(stage1, signs2, fixed_point=False)


def rht_two_stage_inverse(
    z: torch.Tensor,
    signs1: torch.Tensor,
    signs2: torch.Tensor,
) -> torch.Tensor:
    """Compute inverse two-stage cascaded RHT: R_2^T z = Xi_1 H_tilde_d Xi_2 H_tilde_d z."""
    u = rht_single_stage_inverse(z, signs2)
    return rht_single_stage_inverse(u, signs1)
