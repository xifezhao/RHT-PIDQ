"""Unit tests for FWHT, single-stage RHT, two-stage RHT, and folded fixed-point BPE."""

from __future__ import annotations

import pytest
import torch

from rht_pidq.core.fwht import (
    fwht,
    fwht_folded_fixed_point,
    pad_to_pow2,
    rht_single_stage,
    rht_single_stage_inverse,
    rht_two_stage,
    rht_two_stage_inverse,
    sample_rademacher,
)


@pytest.mark.parametrize("d", [16, 64, 256])
def test_fwht_orthonormality_and_involution(d: int) -> None:
    eye = torch.eye(d, dtype=torch.float64)
    h = fwht(eye)
    gram = h.T @ h
    assert torch.allclose(gram, eye, atol=1e-12)
    # Symmetric involution: H_tilde @ H_tilde = I
    assert torch.allclose(fwht(h), eye, atol=1e-12)


@pytest.mark.parametrize("d", [32, 128])
def test_single_and_two_stage_rht_norm_and_inverse(d: int) -> None:
    x = torch.randn(16, d, dtype=torch.float64)
    y = torch.randn(16, d, dtype=torch.float64)
    s1 = sample_rademacher(d, dtype=torch.float64)
    s2 = sample_rademacher(d, dtype=torch.float64)

    z1_x = rht_single_stage(x, s1)
    z1_y = rht_single_stage(y, s1)
    # Orthogonal invariance of inner product & L2 norm
    assert torch.allclose((z1_x * z1_y).sum(-1), (x * y).sum(-1), atol=1e-10)
    assert torch.allclose(rht_single_stage_inverse(z1_x, s1), x, atol=1e-10)

    z2_x = rht_two_stage(x, s1, s2)
    assert torch.allclose(rht_two_stage_inverse(z2_x, s1, s2), x, atol=1e-10)


@pytest.mark.parametrize("d", [64, 128, 256])
def test_folded_fixed_point_fwht_accuracy(d: int) -> None:
    x = torch.randn(8, d, dtype=torch.float64)
    ref = fwht(x)
    fp = fwht_folded_fixed_point(x, frac_bits=12, return_float=True)
    # Alternating RNE rounding error is bounded by a few LSBs (2^-12 ~ 2.4e-4)
    max_err = (fp - ref).abs().max().item()
    assert max_err < 5e-3


def test_pad_to_pow2() -> None:
    x = torch.randn(4, 768)
    padded, orig_d = pad_to_pow2(x)
    assert orig_d == 768
    assert padded.shape == (4, 1024)
    assert torch.all(padded[:, 768:] == 0)
