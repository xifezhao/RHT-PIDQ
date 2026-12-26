"""Unit tests for Mersenne prime p=2^31-1 EAC modulo reduction, pairwise independence,
Theorem 3 hardware truncation error bound, and Galois LFSR baseline."""

from __future__ import annotations

import math

import numpy as np
import torch

from rht_pidq.core.dither import (
    MERSENNE_31,
    generate_galois_lfsr_dither,
    generate_pairwise_dither_m31,
    mersenne_eac_mod,
    sample_m31_seeds,
)


def test_mersenne_eac_mod_bit_exact() -> None:
    # Include edge cases: 0, p-1, p, 2*p, s_a * i + s_b up to 4096 * p
    edge = torch.tensor(
        [0, 1, MERSENNE_31 - 1, MERSENNE_31, MERSENNE_31 + 1, 2 * MERSENNE_31, 4096 * MERSENNE_31 + 12345],
        dtype=torch.int64,
    )
    rand_vals = torch.randint(0, 4096 * MERSENNE_31, (10000,), dtype=torch.int64)
    vals = torch.cat([edge, rand_vals])
    eac = mersenne_eac_mod(vals)
    exact = vals % MERSENNE_31
    assert torch.equal(eac, exact)
    assert int(eac.min().item()) >= 0
    assert int(eac.max().item()) <= MERSENNE_31 - 1


def test_theorem3_hardware_truncation_bound() -> None:
    d = 512
    n = 2048
    delta = torch.full((n, 1), 0.37, dtype=torch.float64)
    s_a, s_b = sample_m31_seeds((n,))

    d_ideal = generate_pairwise_dither_m31(d, delta, s_a, s_b, hardware_trunc=False, dtype=torch.float64)
    for w_dith in (16, 24, 31):
        d_hw = generate_pairwise_dither_m31(
            d, delta, s_a, s_b, hardware_trunc=True, w_dith=w_dith, dtype=torch.float64
        )
        max_rel_err = ((d_ideal - d_hw).abs() / delta).max().item()
        bound = (1.0 / MERSENNE_31) + (2.0 ** (-w_dith))
        assert max_rel_err <= bound + 1e-15


def test_pairwise_independence_and_uniform_moments() -> None:
    d = 64
    n_samples = 20000
    delta = 1.0
    s_a, s_b = sample_m31_seeds((n_samples,))
    dith = generate_pairwise_dither_m31(d, delta, s_a, s_b, hardware_trunc=True, dtype=torch.float64)
    d_np = dith.numpy()

    # Zero mean & variance Delta^2 / 12
    mean_abs = np.abs(d_np.mean(axis=0)).max()
    var_err = np.abs(d_np.var(axis=0, ddof=1) - (1.0 / 12.0)).max()
    assert mean_abs < 0.01
    assert var_err < 0.005

    # Pairwise uncorrelatedness across distinct lanes (i != j)
    corr = np.corrcoef(d_np, rowvar=False)
    np.fill_diagonal(corr, 0.0)
    assert np.abs(corr).max() < 0.035


def test_galois_lfsr_dither_range_and_moments() -> None:
    dith = generate_galois_lfsr_dither((4096, 32), delta=2.0, seed=42, dtype=torch.float64)
    assert dith.min().item() >= -1.0 - 1e-12
    assert dith.max().item() <= 1.0 + 1e-12
    assert abs(dith.mean().item()) < 0.02
    assert abs(dith.var().item() - (4.0 / 12.0)) < 0.02
