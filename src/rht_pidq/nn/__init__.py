"""PyTorch neural network quantization wrappers and fault-injection hooks."""

from rht_pidq.nn.fault_injector import (
    BERFaultInjector,
    VoltageScalingFaultInjector,
    alpha_power_msb_error_rate,
)
from rht_pidq.nn.linear_wrapper import QuantizedLinear, patch_model_linear_layers

__all__ = [
    "BERFaultInjector",
    "QuantizedLinear",
    "VoltageScalingFaultInjector",
    "alpha_power_msb_error_rate",
    "patch_model_linear_layers",
]
