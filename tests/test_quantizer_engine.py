"""Unit tests for symmetric mid-rise quantization, unbiasedness, diagonal covariance,
and exact equivalence of peripheral bilinear subtractive de-dithering."""

from __future__ import annotations

import numpy as np
import torch

from rht_pidq.core.dither import generate_pairwise_dither_m31, sample_m31_seeds
from rht_pidq.core.engine import RHTPIDQEngine
from rht_pidq.core.fwht import sample_rademacher
from rht_pidq.core.quantizer import compute_hoeffding_params, mid_rise_dequantize, mid_rise_quantize


def test_mid_rise_unbiasedness_and_diagonal_covariance() -> None:
    d = 32
    b = 4
    n_trials = 25000
    # Fixed deterministic rotated vector well inside non-clipping envelope
    z = torch.linspace(-0.8, 0.8, d, dtype=torch.float64).unsqueeze(0).expand(n_trials, d)
    delta = torch.full((n_trials, 1), 0.2, dtype=torch.float64)
    s_a, s_b = sample_m31_seeds((n_trials,))
    dith = generate_pairwise_dither_m31(d, delta, s_a, s_b, hardware_trunc=True, dtype=torch.float64)

    z_bar, ovf = mid_rise_quantize(z + dith, delta, bit_bits=b)
    assert not ovf.any()
    z_hat = mid_rise_dequantize(z_bar, delta, dither=dith, dtype=torch.float64)
    eps = (z_hat - z).numpy()

    # Lemma 1: E[eps_i] = 0, E[eps_i^2] = Delta^2 / 12
    assert np.abs(eps.mean(axis=0)).max() < 0.004
    expected_var = (0.2**2) / 12.0
    assert np.abs(eps.var(axis=0, ddof=1) - expected_var).max() / expected_var < 0.05

    # Lemma 2: Off-diagonal covariance = 0
    cov = np.cov(eps, rowvar=False)
    off_diag = cov - np.diag(np.diag(cov))
    assert np.abs(off_diag).max() / expected_var < 0.04


def test_bilinear_dedithering_bit_exact_equivalence() -> None:
    d = 128
    b = 4
    eng = RHTPIDQEngine(bit_bits=b, delta_hoeff=0.01, hardware_trunc=True)
    x = torch.randn(16, d, dtype=torch.float64)
    y = torch.randn(16, d, dtype=torch.float64)
    signs = sample_rademacher(d, dtype=torch.float64)

    enc_x = eng.encode(x, signs)
    enc_y = eng.encode(y, signs)
    ip_bilinear = eng.bilinear_inner_product(enc_x, enc_y)

    zx_hat = eng.decode_rotated(enc_x, dtype=torch.float64)
    zy_hat = eng.decode_rotated(enc_y, dtype=torch.float64)
    ip_direct = (zx_hat * zy_hat).sum(dim=-1)

    assert torch.allclose(ip_bilinear, ip_direct, atol=1e-11)


def test_engine_matmul_bilinear_matches_direct() -> None:
    eng = RHTPIDQEngine(bit_bits=4, delta_hoeff=0.01, hardware_trunc=True)
    a = torch.randn(12, 64, dtype=torch.float32)
    b = torch.randn(10, 64, dtype=torch.float32)

    g1 = torch.Generator().manual_seed(1234)
    c_bi, _ = eng.matmul(a, b, generator=g1, use_bilinear=True)
    g2 = torch.Generator().manual_seed(1234)
    c_dir, _ = eng.matmul(a, b, generator=g2, use_bilinear=False)

    assert torch.allclose(c_bi, c_dir, atol=1e-4)
