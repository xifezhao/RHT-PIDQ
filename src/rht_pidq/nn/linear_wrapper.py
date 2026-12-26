"""Drop-in PyTorch nn.Linear replacement for hardware-emulated quantized inference.

Supports symmetric WxAx quantization across all paper schemes:
'fp16', 'det_int', 'full_prng', 'drive2', 'rht_pidq', with optional fault injection.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from rht_pidq.core.baselines import quantize_matrix_product

FaultHook = Callable[[torch.Tensor, int], torch.Tensor]


class QuantizedLinear(nn.Module):
    """Wraps an nn.Linear layer to execute approximate quantized GEMM."""

    def __init__(
        self,
        linear: nn.Linear,
        scheme: str,
        bit_bits: int,
        delta_hoeff: float = 0.01,
        seed: int = 20260401,
        hardware_trunc: bool = True,
        fault_hook: FaultHook | None = None,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.scheme = scheme
        self.bit_bits = bit_bits
        self.delta_hoeff = delta_hoeff
        self.seed = seed
        self.hardware_trunc = hardware_trunc
        self.fault_hook = fault_hook
        self._step = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "fp16":
            return nn.functional.linear(x, self.weight, self.bias)

        self._step += 1
        gen = torch.Generator(device=x.device)
        gen.manual_seed((self.seed + self._step * 65537) & 0x7FFFFFFF)

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        out = quantize_matrix_product(
            a=x_2d,
            b=self.weight,
            scheme=self.scheme,
            bit_bits=self.bit_bits,
            delta_hoeff=self.delta_hoeff,
            generator=gen,
            lfsr_seed_base=(self.seed + self._step * 131) & 0x7FFFFFFF,
            hardware_trunc=self.hardware_trunc,
            fault_hook=self.fault_hook,
        )
        out = out.reshape(*orig_shape, self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out


class QuantizedConv2d(nn.Module):
    """Wraps nn.Conv2d via exact im2col (F.unfold) + quantized systolic GEMM."""

    def __init__(
        self,
        conv: nn.Conv2d,
        scheme: str,
        bit_bits: int,
        delta_hoeff: float = 0.01,
        seed: int = 20260401,
        hardware_trunc: bool = True,
        fault_hook: FaultHook | None = None,
    ) -> None:
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.scheme = scheme
        self.bit_bits = bit_bits
        self.delta_hoeff = delta_hoeff
        self.seed = seed
        self.hardware_trunc = hardware_trunc
        self.fault_hook = fault_hook
        self._step = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "fp16" or self.groups != 1:
            return nn.functional.conv2d(
                x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
            )
        self._step += 1
        gen = torch.Generator(device=x.device)
        gen.manual_seed((self.seed + self._step * 65537) & 0x7FFFFFFF)

        bsz, _, h_in, w_in = x.shape
        c_out, c_in, kh, kw = self.weight.shape
        h_out = (h_in + 2 * self.padding[0] - self.dilation[0] * (kh - 1) - 1) // self.stride[0] + 1
        w_out = (w_in + 2 * self.padding[1] - self.dilation[1] * (kw - 1) - 1) // self.stride[1] + 1

        # im2col -> (B * H_out * W_out, C_in * kH * kW)
        cols = nn.functional.unfold(
            x, kernel_size=(kh, kw), dilation=self.dilation, padding=self.padding, stride=self.stride
        )
        a_2d = cols.transpose(1, 2).reshape(-1, c_in * kh * kw)
        b_2d = self.weight.reshape(c_out, c_in * kh * kw)

        out_2d = quantize_matrix_product(
            a=a_2d,
            b=b_2d,
            scheme=self.scheme,
            bit_bits=self.bit_bits,
            delta_hoeff=self.delta_hoeff,
            generator=gen,
            lfsr_seed_base=(self.seed + self._step * 131) & 0x7FFFFFFF,
            hardware_trunc=self.hardware_trunc,
            fault_hook=self.fault_hook,
        )
        out = out_2d.reshape(bsz, h_out * w_out, c_out).transpose(1, 2).reshape(bsz, c_out, h_out, w_out)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        return out


@torch.no_grad()
def _fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold a BatchNorm2d layer into its preceding Conv2d layer exactly."""
    w = conv.weight.detach().to(torch.float64)
    b = (
        conv.bias.detach().to(torch.float64)
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float64, device=w.device)
    )
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)
    scale = gamma / torch.sqrt(var + bn.eps)

    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    fused.weight.copy_((w * scale.view(-1, 1, 1, 1)).to(conv.weight.dtype))
    fused.bias.copy_(((b - mean) * scale + beta).to(conv.weight.dtype))
    return fused


@torch.no_grad()
def fold_batchnorm_2d(model: nn.Module) -> int:
    """Fold all standard Conv2d + BatchNorm2d pairs in-place (ResNet / timm compatible)."""
    fused_count = 0

    def _recurse(mod: nn.Module) -> None:
        nonlocal fused_count
        # 1. Sequential pairs (e.g. downsample = Sequential(Conv2d, BatchNorm2d))
        if isinstance(mod, nn.Sequential):
            children = list(mod.named_children())
            for i in range(len(children) - 1):
                n1, c1 = children[i]
                n2, c2 = children[i + 1]
                if isinstance(c1, nn.Conv2d) and isinstance(c2, nn.BatchNorm2d):
                    setattr(mod, n1, _fuse_conv_bn_pair(c1, c2))
                    setattr(mod, n2, nn.Identity())
                    fused_count += 1
        # 2. Named ResNet pairs (conv1/bn1, conv2/bn2, conv3/bn3)
        for idx in ("1", "2", "3"):
            cname, bname = f"conv{idx}", f"bn{idx}"
            if hasattr(mod, cname) and hasattr(mod, bname):
                c = getattr(mod, cname)
                b = getattr(mod, bname)
                if isinstance(c, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    setattr(mod, cname, _fuse_conv_bn_pair(c, b))
                    setattr(mod, bname, nn.Identity())
                    fused_count += 1
        for child in mod.children():
            _recurse(child)

    _recurse(model)
    return fused_count


def patch_model_linear_layers(
    model: nn.Module,
    scheme: str,
    bit_bits: int,
    delta_hoeff: float = 0.01,
    seed: int = 20260401,
    hardware_trunc: bool = True,
    fault_hook: FaultHook | None = None,
    skip_names: tuple[str, ...] = ("lm_head", "head", "fc"),
    patch_conv2d: bool = False,
    fold_bn: bool = True,
    skip_first_conv: bool = True,
) -> int:
    """Recursively replace nn.Linear (and optionally nn.Conv2d) modules with quantized wrappers."""
    if scheme == "fp16":
        return 0

    if patch_conv2d and fold_bn:
        fold_batchnorm_2d(model)

    replaced = 0
    layer_idx = 0

    def _recurse(module: nn.Module, prefix: str = "") -> None:
        nonlocal replaced, layer_idx
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if name in skip_names:
                    continue
                layer_idx += 1
                setattr(
                    module,
                    name,
                    QuantizedLinear(
                        linear=child,
                        scheme=scheme,
                        bit_bits=bit_bits,
                        delta_hoeff=delta_hoeff,
                        seed=seed + layer_idx * 997,
                        hardware_trunc=hardware_trunc,
                        fault_hook=fault_hook,
                    ),
                )
                replaced += 1
            elif patch_conv2d and isinstance(child, nn.Conv2d) and child.groups == 1:
                # Skip only the top-level RGB stem conv1 (3->64), NOT bottleneck layer*.conv1!
                if skip_first_conv and full_name == "conv1":
                    continue
                if name in skip_names:
                    continue
                layer_idx += 1
                setattr(
                    module,
                    name,
                    QuantizedConv2d(
                        conv=child,
                        scheme=scheme,
                        bit_bits=bit_bits,
                        delta_hoeff=delta_hoeff,
                        seed=seed + layer_idx * 997,
                        hardware_trunc=hardware_trunc,
                        fault_hook=fault_hook,
                    ),
                )
                replaced += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    return replaced
