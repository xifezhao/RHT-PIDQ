"""Shared pytest fixtures for RHT-PIDQ unit and smoke tests."""

from __future__ import annotations

import pytest
import torch

from rht_pidq.utils.reproducibility import set_global_seed


@pytest.fixture(autouse=True)
def _fixed_seed() -> None:
    set_global_seed(20260401)


@pytest.fixture
def cpu_device() -> torch.device:
    return torch.device("cpu")
