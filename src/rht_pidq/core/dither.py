"""Pairwise-independent O(1)-state modular dither generator over F_{2^31 - 1}
and multi-lane 32-bit Galois LFSR baseline (Full-PRNG).

Implements Section IV-C Equations (eq:hash_eval)-(eq:hardware_dither_def)
including exact End-Around Carry (EAC) Mersenne modulo reduction.
"""

from __future__ import annotations

import numpy as np
import torch

MERSENNE_31: int = (1 << 31) - 1  # p = 2^31 - 1 = 2147483647
HALF_M31: int = (1 << 30) - 1     # (p - 1) / 2 = 2^30 - 1


def mersenne_eac_mod(a: torch.Tensor) -> torch.Tensor:
    """Exact hardware End-Around Carry (EAC) modulo reduction mod (2^31 - 1).

    Matches Section IV-C Pipeline Stages 2-3:
        A = A_H * 2^31 + A_L
        K = (A_L + A_H + C_out) mod 2^31
        if K == 2^31 - 1: K = 0  (canonical zero-detection NOR gate)

    Args:
        a: Non-negative int64 tensor of unreduced values (e.g. s_a * i + s_b < 2^62).

    Returns:
        int64 tensor of canonical residues in [0, 2^31 - 2].
    """
    a_l = a & MERSENNE_31
    a_h = a >> 31
    s = a_l + a_h
    # Second fold handles carry-out C_out (and any extra high bits if a >= 2^43)
    k = (s & MERSENNE_31) + (s >> 31)
    k = (k & MERSENNE_31) + (k >> 31)
    return torch.where(k == MERSENNE_31, torch.zeros_like(k), k)


def sample_m31_seeds(
    batch_shape: tuple[int, ...] = (),
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample uniform pairwise-independent seed tuples (s_a, s_b) in F_{2^31 - 1}^2."""
    s_a = torch.randint(
        0, MERSENNE_31, batch_shape, dtype=torch.int64, device=device, generator=generator
    )
    s_b = torch.randint(
        0, MERSENNE_31, batch_shape, dtype=torch.int64, device=device, generator=generator
    )
    return s_a, s_b


def generate_pairwise_dither_m31(
    d: int,
    delta: torch.Tensor | float,
    s_a: torch.Tensor,
    s_b: torch.Tensor,
    hardware_trunc: bool = True,
    w_dith: int = 31,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate pairwise-independent dither vector in [-Delta/2, Delta/2]^d over F_{M31}.

    Args:
        d: Vector dimension (number of lanes).
        delta: Quantization step size Delta_x, scalar or broadcastable to (*batch, 1).
        s_a: Seed multiplier tensor of shape (*batch,) in [0, p-1].
        s_b: Seed offset tensor of shape (*batch,) in [0, p-1].
        hardware_trunc: If True, use division-free Stage-4 shift scaling
            Delta * floor(J_i * 2^{-31})_{W_dith}; if False, use exact Delta * J_i / p.
        w_dith: Fractional bit precision W_dith for hardware truncation (default 31).
        dtype: Output floating-point dtype.

    Returns:
        Dither tensor of shape (*batch, d).
    """
    device = s_a.device
    idx = torch.arange(d, dtype=torch.int64, device=device)
    # Broadcast: (*batch, 1) * (d,) + (*batch, 1) -> (*batch, d)
    a = s_a.unsqueeze(-1) * idx + s_b.unsqueeze(-1)
    k = mersenne_eac_mod(a)
    # Center around zero: J_i = K_i - (2^30 - 1) in [-(2^30-1), 2^30-1]
    j = k - HALF_M31

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    if hardware_trunc:
        if w_dith >= 31:
            u = j.to(work_dtype) * (2.0**-31)
        else:
            shift = 31 - w_dith
            j_trunc = j >> shift
            u = j_trunc.to(work_dtype) * (2.0**-w_dith)
    else:
        u = j.to(work_dtype) / float(MERSENNE_31)

    if isinstance(delta, torch.Tensor):
        d_out = u * delta.to(work_dtype)
    else:
        d_out = u * float(delta)
    return d_out.to(dtype)


def generate_galois_lfsr_dither(
    shape: tuple[int, ...],
    delta: torch.Tensor | float,
    seed: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Baseline 2 (Full-PRNG): Per-lane 32-bit Galois LFSR uniform dither in [-Delta/2, Delta/2].

    Uses maximal-length 32-bit Galois LFSR polynomial x^32 + x^22 + x^2 + x + 1
    (feedback mask 0x80200003) executed natively on CPU/GPU via int64 bitwise ops.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    # Independent 32-bit non-zero initial states per lane in [1, 2^32 - 1]
    state = torch.randint(1, (1 << 32) - 1, shape, dtype=torch.int64, device=device, generator=gen)
    mask = 0x80200003
    for _ in range(8):
        lsb = state & 1
        state = (state >> 1) ^ (lsb * mask)

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    u = (state.to(work_dtype) / float((1 << 32) - 1)) - 0.5
    if isinstance(delta, torch.Tensor):
        out = u * delta.to(device=device, dtype=work_dtype)
    else:
        out = u * float(delta)
    return out.to(dtype)
