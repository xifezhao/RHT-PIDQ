"""End-to-end RHT-PIDQ quantization and bilinear de-dithering inner-product engine.

Implements:
- Theorem 1 closed-form analytical inner-product variance.
- Single-stage RHT + F_{2^31-1} pairwise-independent dithering + mid-rise quantization.
- Exact peripheral post-GEMM bilinear subtractive de-dithering (Eq. eq:bilinear_expansion)
  operating directly on integer systolic products S_int without inverse FWHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from rht_pidq.core.dither import generate_pairwise_dither_m31, sample_m31_seeds
from rht_pidq.core.fwht import rht_single_stage, rht_single_stage_inverse, sample_rademacher
from rht_pidq.core.quantizer import compute_hoeffding_params, mid_rise_dequantize, mid_rise_quantize


def theorem1_analytical_variance(
    d: int,
    bit_bits: int,
    delta_hoeff: float = 0.01,
) -> float:
    """Evaluate Theorem 1 exact normalized inner-product variance Var(<x_hat, y_hat>)/(||x||^2 ||y||^2)."""
    lam = math.log(2.0 * d / delta_hoeff)
    denom = float((1 << bit_bits) - 1) ** 2
    first_order = (4.0 * lam) / (3.0 * d * denom)
    correction = 1.0 + lam / (3.0 * denom)
    return first_order * correction


@dataclass
class EncodedTensor:
    """Hardware-encoded representation of a rotated, dithered, quantized tensor block."""

    z_bar: torch.Tensor       # int32 integer codes in [-2^{b-1}, 2^{b-1}-1]
    delta: torch.Tensor       # (..., 1) step size Delta
    dither: torch.Tensor      # (..., d) dither values (generated from O(1) seeds)
    s_a: torch.Tensor         # (...,) 31-bit seed a
    s_b: torch.Tensor         # (...,) 31-bit seed b
    overflow_mask: torch.Tensor  # bool saturation flags


class RHTPIDQEngine:
    """Hardware-accurate RHT-PIDQ encoder and bilinear de-dithering GEMM engine."""

    def __init__(
        self,
        bit_bits: int = 4,
        delta_hoeff: float = 0.01,
        hardware_trunc: bool = True,
        w_dith: int = 31,
        fixed_point_fwht: bool = False,
        fwht_frac_bits: int = 12,
    ) -> None:
        self.bit_bits = bit_bits
        self.delta_hoeff = delta_hoeff
        self.hardware_trunc = hardware_trunc
        self.w_dith = w_dith
        self.fixed_point_fwht = fixed_point_fwht
        self.fwht_frac_bits = fwht_frac_bits

    def encode(
        self,
        x: torch.Tensor,
        signs: torch.Tensor,
        generator: torch.Generator | None = None,
        shared_tile_seed: bool = False,
    ) -> EncodedTensor:
        """Encode tensor x (..., d) into compact integer codes + O(1) seed metadata."""
        d = x.shape[-1]
        batch_shape = x.shape[:-1]
        _, _, delta = compute_hoeffding_params(x, self.bit_bits, self.delta_hoeff)

        z = rht_single_stage(
            x, signs, fixed_point=self.fixed_point_fwht, frac_bits=self.fwht_frac_bits
        )

        seed_shape = () if shared_tile_seed else batch_shape
        s_a, s_b = sample_m31_seeds(seed_shape, device=x.device, generator=generator)
        if shared_tile_seed and len(batch_shape) > 0:
            s_a = s_a.expand(batch_shape)
            s_b = s_b.expand(batch_shape)

        dither = generate_pairwise_dither_m31(
            d=d,
            delta=delta,
            s_a=s_a,
            s_b=s_b,
            hardware_trunc=self.hardware_trunc,
            w_dith=self.w_dith,
            dtype=torch.float64,
        )
        z_bar, ovf = mid_rise_quantize(z.to(torch.float64) + dither, delta, self.bit_bits)
        return EncodedTensor(
            z_bar=z_bar,
            delta=delta,
            dither=dither,
            s_a=s_a,
            s_b=s_b,
            overflow_mask=ovf,
        )

    def decode_rotated(self, enc: EncodedTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct de-dithered coordinates in the rotated Hadamard domain."""
        return mid_rise_dequantize(enc.z_bar, enc.delta, enc.dither, dtype=dtype)

    def reconstruct(
        self,
        enc: EncodedTensor,
        signs: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Reconstruct vector in the original coordinate domain via R_1^T z_hat."""
        z_hat = self.decode_rotated(enc, dtype=dtype)
        return rht_single_stage_inverse(z_hat, signs)

    def bilinear_inner_product(
        self,
        enc_x: EncodedTensor,
        enc_y: EncodedTensor,
    ) -> torch.Tensor:
        """Compute exact post-GEMM bilinear subtractive de-dithered inner product (Eq. eq:bilinear_expansion).

        Evaluates <x_hat, y_hat> directly from integer codes z_bar_x, z_bar_y without
        inverse Hadamard transforms:
            S_int = sum z_bar_x * z_bar_y
            S_lin = sum (z_bar_x + z_bar_y)
            C_xy  = sum d_x * z_bar_y
            C_yx  = sum d_y * z_bar_x
            C_dd  = sum d_x * d_y
            <x_hat, y_hat> = dx*dy*(S_int + S_lin/2 + d/4) - dy*C_xy - dx*C_yx
                             - (dy/2)*sum(d_x) - (dx/2)*sum(d_y) + C_dd
        """
        d = enc_x.z_bar.shape[-1]
        zx = enc_x.z_bar.to(torch.float64)
        zy = enc_y.z_bar.to(torch.float64)
        dx = enc_x.delta.squeeze(-1).to(torch.float64)
        dy = enc_y.delta.squeeze(-1).to(torch.float64)
        d_x = enc_x.dither.to(torch.float64)
        d_y = enc_y.dither.to(torch.float64)

        s_int = (zx * zy).sum(dim=-1)
        s_lin = (zx + zy).sum(dim=-1)
        c_xy = (d_x * zy).sum(dim=-1)
        c_yx = (d_y * zx).sum(dim=-1)
        sum_dx = d_x.sum(dim=-1)
        sum_dy = d_y.sum(dim=-1)
        c_dd = (d_x * d_y).sum(dim=-1)

        return (
            dx * dy * (s_int + 0.5 * s_lin + 0.25 * d)
            - dy * c_xy
            - dx * c_yx
            - 0.5 * dy * sum_dx
            - 0.5 * dx * sum_dy
            + c_dd
        )

    def matmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        generator: torch.Generator | None = None,
        use_bilinear: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute approximate matrix product A @ B^T where A is (M, d) and B is (N, d).

        Args:
            a: Activation matrix (M, d), power-of-two d.
            b: Weight matrix (N, d), power-of-two d.
            generator: Optional PyTorch PRNG generator.
            use_bilinear: If True, execute integer systolic matmul + peripheral de-dithering.

        Returns:
            Tuple (C_hat of shape (M, N), telemetry dict with overflow rates).
        """
        d = a.shape[-1]
        signs = sample_rademacher(d, device=a.device, dtype=a.dtype, generator=generator)
        enc_a = self.encode(a, signs, generator=generator)
        enc_b = self.encode(b, signs, generator=generator)

        if use_bilinear:
            za = enc_a.z_bar.to(torch.float32)  # (M, d)
            zb = enc_b.z_bar.to(torch.float32)  # (N, d)
            da = enc_a.delta.to(torch.float32)  # (M, 1)
            db = enc_b.delta.to(torch.float32).T  # (1, N)
            dith_a = enc_a.dither.to(torch.float32)  # (M, d)
            dith_b = enc_b.dither.to(torch.float32)  # (N, d)

            s_int = za @ zb.T
            sum_za = za.sum(dim=-1, keepdim=True)       # (M, 1)
            sum_zb = zb.sum(dim=-1, keepdim=True).T     # (1, N)
            c_ab = dith_a @ zb.T                        # (M, N)
            c_ba = za @ dith_b.T                        # (M, N)
            sum_da = dith_a.sum(dim=-1, keepdim=True)   # (M, 1)
            sum_db = dith_b.sum(dim=-1, keepdim=True).T # (1, N)
            c_dd = dith_a @ dith_b.T                    # (M, N)

            c_hat = (
                (da * db) * (s_int + 0.5 * (sum_za + sum_zb) + 0.25 * d)
                - db * c_ab
                - da * c_ba
                - 0.5 * db * sum_da
                - 0.5 * da * sum_db
                + c_dd
            ).to(a.dtype)
        else:
            za_hat = self.decode_rotated(enc_a, dtype=a.dtype)
            zb_hat = self.decode_rotated(enc_b, dtype=b.dtype)
            c_hat = za_hat @ zb_hat.T

        telemetry = {
            "overflow_rate_a": float(enc_a.overflow_mask.float().mean().item()),
            "overflow_rate_b": float(enc_b.overflow_mask.float().mean().item()),
        }
        return c_hat, telemetry
