"""Unit test verifying empirical Monte Carlo convergence to Theorem 1 closed-form variance."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rht_pidq.core.dither import generate_pairwise_dither_m31, sample_m31_seeds
from rht_pidq.core.engine import theorem1_analytical_variance
from rht_pidq.core.fwht import fwht
from rht_pidq.core.quantizer import compute_hoeffding_params


@pytest.mark.parametrize("d,b", [(64, 4), (128, 3)])
def test_theorem1_closed_form_convergence(d: int, b: int) -> None:
    delta_hoeff = 0.01
    n_trials = 16000
    rng = np.random.default_rng(777)
    x = torch.from_numpy(rng.standard_normal(d))
    y = torch.from_numpy(rng.standard_normal(d))
    x[0] = 15.0  # outlier channel

    true_ip = float(torch.dot(x, y).item())
    norm_prod_sq = float((torch.dot(x, x) * torch.dot(y, y)).item())
    _, m_x, delta_x = compute_hoeffding_params(x, b, delta_hoeff)
    _, m_y, delta_y = compute_hoeffding_params(y, b, delta_hoeff)

    gen = torch.Generator().manual_seed(999)
    bits = torch.randint(0, 2, (n_trials, d), generator=gen, dtype=torch.int8)
    signs = bits.to(torch.float64) * 2.0 - 1.0
    zx = fwht(x.unsqueeze(0) * signs)
    zy = fwht(y.unsqueeze(0) * signs)
    nc = (zx.abs().amax(dim=-1) <= m_x.item()) & (zy.abs().amax(dim=-1) <= m_y.item())

    sa_x, sb_x = sample_m31_seeds((n_trials,), generator=gen)
    sa_y, sb_y = sample_m31_seeds((n_trials,), generator=gen)
    dx_v = generate_pairwise_dither_m31(d, delta_x.item(), sa_x, sb_x, hardware_trunc=True, dtype=torch.float64)
    dy_v = generate_pairwise_dither_m31(d, delta_y.item(), sa_y, sb_y, hardware_trunc=True, dtype=torch.float64)

    q_min, q_max = -(1 << (b - 1)), (1 << (b - 1)) - 1
    zbx = torch.floor((zx + dx_v) / delta_x.item()).clamp(q_min, q_max)
    zby = torch.floor((zy + dy_v) / delta_y.item()).clamp(q_min, q_max)
    ip_hat = ((delta_x.item() * (zbx + 0.5) - dx_v) * (delta_y.item() * (zby + 0.5) - dy_v)).sum(dim=-1)

    errs = (ip_hat[nc] - true_ip).numpy()
    emp_var = float(np.var(errs, ddof=1) / norm_prod_sq)
    analytic = theorem1_analytical_variance(d, b, delta_hoeff)
    rel_err = abs(emp_var - analytic) / analytic
    assert rel_err < 0.04, f"d={d}, b={b}: emp={emp_var:.4e}, analytic={analytic:.4e}, rel={rel_err:.3f}"
