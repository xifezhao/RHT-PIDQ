"""Unified quantization interfaces for all paper baselines and RHT-PIDQ.

Supported schemes:
- 'fp16': Unquantized reference.
- 'det_int': Baseline 1 (Deterministic round-to-nearest uniform mid-rise, unrotated).
- 'full_prng': Baseline 2 (Per-lane 32-bit Galois LFSR subtractive dithering, unrotated).
- 'drive2': Baseline 3 (Two-stage cascaded RHT + deterministic uniform quantization).
- 'rht_det': Ablation (Single-stage RHT + deterministic uniform quantization, no dither).
- 'rht_pidq': Proposed (Single-stage RHT + F_{2^31-1} pairwise-independent dithering).
"""

from __future__ import annotations

from typing import Callable

import torch

from rht_pidq.core.dither import (
    generate_galois_lfsr_dither,
    generate_pairwise_dither_m31,
    sample_m31_seeds,
)
from rht_pidq.core.fwht import (
    pad_to_pow2,
    rht_single_stage,
    rht_two_stage,
    sample_rademacher,
)
from rht_pidq.core.quantizer import (
    compute_hoeffding_params,
    compute_max_abs_step,
    mid_rise_dequantize,
    mid_rise_quantize,
)

FaultHook = Callable[[torch.Tensor, int], torch.Tensor]


def _apply_fault(z_bar: torch.Tensor, bit_bits: int, fault_hook: FaultHook | None) -> torch.Tensor:
    if fault_hook is None:
        return z_bar
    return fault_hook(z_bar, bit_bits)


def _det_round_quantize(
    x: torch.Tensor,
    delta: torch.Tensor,
    bit_bits: int,
    fault_hook: FaultHook | None = None,
) -> torch.Tensor:
    """Standard symmetric round-to-nearest (mid-tread) deterministic quantization."""
    q_min = -(1 << (bit_bits - 1))
    q_max = (1 << (bit_bits - 1)) - 1
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    q_int = torch.round(x.to(work_dtype) / delta.to(work_dtype)).clamp(q_min, q_max).to(torch.int32)
    q_int = _apply_fault(q_int, bit_bits, fault_hook)
    return (q_int.to(work_dtype) * delta.to(work_dtype)).to(x.dtype)


def quantize_vector(
    x: torch.Tensor,
    scheme: str,
    bit_bits: int,
    delta_hoeff: float = 0.01,
    signs1: torch.Tensor | None = None,
    signs2: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    lfsr_seed: int = 1,
    hardware_trunc: bool = True,
    fault_hook: FaultHook | None = None,
) -> torch.Tensor:
    """Quantize and dequantize tensor x (..., d) in the compute domain of `scheme`.

    For orthogonal-rotation schemes ('drive2', 'rht_pidq'), returns the rotated-domain
    dequantized tensor z_hat so inner products <z_hat_a, z_hat_b> == <x_hat_a, x_hat_b>
    without needing an inverse transform.
    """
    if scheme == "fp16":
        return x

    if scheme == "det_int":
        delta = compute_max_abs_step(x, bit_bits)
        return _det_round_quantize(x, delta, bit_bits, fault_hook=fault_hook)

    if scheme == "full_prng":
        # Unrotated operands with per-lane 32-bit Galois LFSR subtractive dithering
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = compute_max_abs_step(x, bit_bits)
        dither = generate_galois_lfsr_dither(
            shape=tuple(x.shape),
            delta=delta,
            seed=lfsr_seed,
            device=x.device,
            dtype=work_dtype,
        )
        z_bar, _ = mid_rise_quantize(x.to(work_dtype) + dither, delta, bit_bits)
        z_bar = _apply_fault(z_bar, bit_bits, fault_hook)
        return mid_rise_dequantize(z_bar, delta, dither=dither, dtype=x.dtype)

    if scheme == "drive2":
        x_pad, _ = pad_to_pow2(x)
        d = x_pad.shape[-1]
        if signs1 is None:
            signs1 = sample_rademacher(d, device=x.device, dtype=x.dtype, generator=generator)
        if signs2 is None:
            signs2 = sample_rademacher(d, device=x.device, dtype=x.dtype, generator=generator)
        z = rht_two_stage(x_pad, signs1, signs2)
        _, _, delta = compute_hoeffding_params(x_pad, bit_bits, delta_hoeff)
        return _det_round_quantize(z, delta, bit_bits, fault_hook=fault_hook)

    if scheme == "rht_det":
        x_pad, _ = pad_to_pow2(x)
        d = x_pad.shape[-1]
        if signs1 is None:
            signs1 = sample_rademacher(d, device=x.device, dtype=x.dtype, generator=generator)
        z = rht_single_stage(x_pad, signs1, fixed_point=False)
        _, _, delta = compute_hoeffding_params(x_pad, bit_bits, delta_hoeff)
        return _det_round_quantize(z, delta, bit_bits, fault_hook=fault_hook)

    if scheme == "rht_pidq":
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_pad, _ = pad_to_pow2(x)
        d = x_pad.shape[-1]
        if signs1 is None:
            signs1 = sample_rademacher(d, device=x.device, dtype=x.dtype, generator=generator)
        z = rht_single_stage(x_pad, signs1, fixed_point=False)
        _, _, delta = compute_hoeffding_params(x_pad, bit_bits, delta_hoeff)
        s_a, s_b = sample_m31_seeds(x_pad.shape[:-1], device=x.device, generator=generator)
        dither = generate_pairwise_dither_m31(
            d=d,
            delta=delta,
            s_a=s_a,
            s_b=s_b,
            hardware_trunc=hardware_trunc,
            w_dith=31,
            dtype=work_dtype,
        )
        z_bar, _ = mid_rise_quantize(z.to(work_dtype) + dither, delta, bit_bits)
        z_bar = _apply_fault(z_bar, bit_bits, fault_hook)
        return mid_rise_dequantize(z_bar, delta, dither=dither, dtype=x.dtype)

    raise ValueError(f"Unknown quantization scheme: {scheme!r}")


def quantize_matrix_product(
    a: torch.Tensor,
    b: torch.Tensor,
    scheme: str,
    bit_bits: int,
    delta_hoeff: float = 0.01,
    generator: torch.Generator | None = None,
    lfsr_seed_base: int = 1,
    hardware_trunc: bool = True,
    fault_hook: FaultHook | None = None,
    block_size: int | None = 1024,
) -> torch.Tensor:
    """Compute approximate A @ B^T under the specified quantization scheme.

    When `block_size` is set (default 1024, matching the physical hardware encoder
    reduction block dimension d=1024 in Section IV/VI) and K > block_size, the
    inner dimension K is partitioned into hardware blocks of size `block_size`
    (with the last block padded to the next power of two), avoiding giant
    zero-padding on non-power-of-two projection layers (e.g. K=11008).
    """
    if scheme == "fp16":
        return torch.matmul(a, b.T)

    k_dim = a.shape[-1]
    if block_size is not None and k_dim > block_size:
        acc: torch.Tensor | None = None
        for blk_idx, start in enumerate(range(0, k_dim, block_size)):
            end = min(start + block_size, k_dim)
            partial = quantize_matrix_product(
                a=a[..., start:end],
                b=b[:, start:end],
                scheme=scheme,
                bit_bits=bit_bits,
                delta_hoeff=delta_hoeff,
                generator=generator,
                lfsr_seed_base=lfsr_seed_base + blk_idx * 7919,
                hardware_trunc=hardware_trunc,
                fault_hook=fault_hook,
                block_size=None,
            )
            acc = partial if acc is None else (acc + partial)
        assert acc is not None
        return acc

    if scheme in ("drive2", "rht_det", "rht_pidq"):
        a_pad, _ = pad_to_pow2(a)
        b_pad, _ = pad_to_pow2(b)
        d = a_pad.shape[-1]
        signs1 = sample_rademacher(d, device=a.device, dtype=a.dtype, generator=generator)
        signs2 = (
            sample_rademacher(d, device=a.device, dtype=a.dtype, generator=generator)
            if scheme == "drive2"
            else None
        )
        qa = quantize_vector(
            a_pad,
            scheme=scheme,
            bit_bits=bit_bits,
            delta_hoeff=delta_hoeff,
            signs1=signs1,
            signs2=signs2,
            generator=generator,
            hardware_trunc=hardware_trunc,
            fault_hook=fault_hook,
        )
        qb = quantize_vector(
            b_pad,
            scheme=scheme,
            bit_bits=bit_bits,
            delta_hoeff=delta_hoeff,
            signs1=signs1,
            signs2=signs2,
            generator=generator,
            hardware_trunc=hardware_trunc,
            fault_hook=fault_hook,
        )
        return torch.matmul(qa.to(torch.float32), qb.to(torch.float32).T).to(a.dtype)

    qa = quantize_vector(
        a,
        scheme=scheme,
        bit_bits=bit_bits,
        delta_hoeff=delta_hoeff,
        generator=generator,
        lfsr_seed=lfsr_seed_base,
        fault_hook=fault_hook,
    )
    qb = quantize_vector(
        b,
        scheme=scheme,
        bit_bits=bit_bits,
        delta_hoeff=delta_hoeff,
        generator=generator,
        lfsr_seed=lfsr_seed_base + 100003,
        fault_hook=fault_hook,
    )
    return torch.matmul(qa.to(torch.float32), qb.to(torch.float32).T).to(a.dtype)
