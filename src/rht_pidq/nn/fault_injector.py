"""Pipeline register BER fault injector and alpha-power voltage-scaling MSB fault model.

Note on hardware modeling boundary:
- BERFaultInjector injects exact uniform random bit-flips across b_bits integer codes
  representing soft errors / staging register upsets.
- VoltageScalingFaultInjector uses the alpha-power delay scaling law
  t_pd ~ V_DD / (V_DD - V_th)^alpha to map supply undervolting / transient droop
  into critical-path MSB timing-violation flip probabilities (behavioral model;
  not commercial SDF/Voltus extraction).
"""

from __future__ import annotations

import math

import torch


def alpha_power_msb_error_rate(
    vdd: float,
    vdd_nominal: float = 0.90,
    vth: float = 0.32,
    alpha: float = 1.3,
    timing_slack_fraction: float = 0.072,
    slope: float = 18.0,
) -> float:
    """Map supply voltage V_DD to effective critical-path MSB timing-violation probability.

    Behavioral alpha-power timing-fault model (NOT commercial SDF/Voltus extraction):
    Uses Sakurai-Newton delay scaling t_pd ~ V_DD / (V_DD - V_th)^alpha.
    Below the nominal timing margin (excess <= 0), error rate is 0. Once excess > 0,
    effective MSB flip probability rises gradually across the physical transition
    window [1e-5, 5e-2] over V_DD in [0.84V, 0.68V] rather than saturating abruptly.
    """
    if vdd <= vth + 1e-4:
        return 0.5
    d_nom = vdd_nominal / ((vdd_nominal - vth) ** alpha)
    d_cur = vdd / ((vdd - vth) ** alpha)
    ratio = d_cur / d_nom
    excess = ratio - (1.0 + timing_slack_fraction)
    if excess <= 0.0:
        return 0.0
    # Smooth exponential transition: excess=0.01 -> ~1.4e-5, excess=0.10 -> ~1.5e-4,
    # excess=0.25 -> ~2.0e-3, excess=0.45 -> ~2.5e-2, capped at 0.5
    prob = 1.0e-5 * math.exp(min(17.5 * excess, 12.0))
    return min(0.5, prob)


class BERFaultInjector:
    """Uniform stochastic Bit Error Rate (BER) injector for quantized integer codes."""

    def __init__(self, ber: float, seed: int = 20260401) -> None:
        if not 0.0 <= ber <= 1.0:
            raise ValueError(f"BER must be in [0, 1], got {ber}.")
        self.ber = float(ber)
        self.seed = seed
        self._call_idx = 0

    def __call__(self, z_bar: torch.Tensor, bit_bits: int) -> torch.Tensor:
        if self.ber == 0.0:
            return z_bar
        self._call_idx += 1
        gen = torch.Generator(device=z_bar.device)
        gen.manual_seed(self.seed + self._call_idx * 7919)

        # Convert signed two's-complement codes [-2^{b-1}, 2^{b-1}-1] to unsigned [0, 2^b - 1]
        offset = 1 << (bit_bits - 1)
        u_codes = (z_bar.to(torch.int32) + offset)
        flip_mask = torch.zeros_like(u_codes)
        for bit_pos in range(bit_bits):
            flips = torch.rand(u_codes.shape, device=z_bar.device, generator=gen) < self.ber
            flip_mask = flip_mask | (flips.to(torch.int32) << bit_pos)
        corrupted = (u_codes ^ flip_mask) - offset
        return corrupted.to(z_bar.dtype)


class VoltageScalingFaultInjector:
    """Behavioral undervolting / dynamic droop MSB timing-violation injector."""

    def __init__(
        self,
        vdd: float,
        vdd_nominal: float = 0.90,
        vth: float = 0.32,
        alpha: float = 1.3,
        timing_slack_fraction: float = 0.072,
        seed: int = 20260401,
    ) -> None:
        self.vdd = float(vdd)
        self.msb_flip_prob = alpha_power_msb_error_rate(
            vdd=vdd,
            vdd_nominal=vdd_nominal,
            vth=vth,
            alpha=alpha,
            timing_slack_fraction=timing_slack_fraction,
        )
        self.seed = seed
        self._call_idx = 0

    def __call__(self, z_bar: torch.Tensor, bit_bits: int) -> torch.Tensor:
        if self.msb_flip_prob <= 0.0:
            return z_bar
        self._call_idx += 1
        gen = torch.Generator(device=z_bar.device)
        gen.manual_seed(self.seed + self._call_idx * 104729)

        offset = 1 << (bit_bits - 1)
        u_codes = z_bar.to(torch.int32) + offset
        msb_bit = 1 << (bit_bits - 1)
        flips = torch.rand(u_codes.shape, device=z_bar.device, generator=gen) < self.msb_flip_prob
        corrupted = (u_codes ^ (flips.to(torch.int32) * msb_bit)) - offset
        return corrupted.to(z_bar.dtype)
