"""Unit tests for QuantizedLinear patching and BER / voltage-scaling fault injectors."""

from __future__ import annotations

import torch
import torch.nn as nn

from rht_pidq.nn.fault_injector import (
    BERFaultInjector,
    VoltageScalingFaultInjector,
    alpha_power_msb_error_rate,
)
from rht_pidq.nn.linear_wrapper import QuantizedLinear, patch_model_linear_layers


def test_patch_model_linear_layers_and_forward() -> None:
    model = nn.Sequential(
        nn.Linear(64, 48),
        nn.ReLU(),
        nn.Linear(48, 32),
    )
    n_rep = patch_model_linear_layers(model, scheme="rht_pidq", bit_bits=4, skip_names=())
    assert n_rep == 2
    assert isinstance(model[0], QuantizedLinear)
    x = torch.randn(4, 64)
    y = model(x)
    assert y.shape == (4, 32)
    assert torch.isfinite(y).all()


def test_ber_fault_injector_zero_and_nonzero() -> None:
    z = torch.randint(-8, 8, (1000,), dtype=torch.int32)
    inj0 = BERFaultInjector(ber=0.0)
    assert torch.equal(inj0(z, 4), z)

    inj_hi = BERFaultInjector(ber=0.1, seed=42)
    corrupted = inj_hi(z, 4)
    assert corrupted.min().item() >= -8
    assert corrupted.max().item() <= 7
    assert not torch.equal(corrupted, z)


def test_voltage_scaling_monotonic_msb_error_rate() -> None:
    p_nom = alpha_power_msb_error_rate(0.90)
    p_mid = alpha_power_msb_error_rate(0.76)
    p_low = alpha_power_msb_error_rate(0.68)
    assert p_nom == 0.0
    assert p_low > p_mid >= p_nom

    z = torch.randint(-8, 8, (500,), dtype=torch.int32)
    inj = VoltageScalingFaultInjector(vdd=0.68, seed=7)
    out = inj(z, 4)
    assert out.shape == z.shape
    assert not torch.equal(out, z)
