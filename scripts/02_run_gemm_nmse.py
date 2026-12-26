#!/usr/bin/env python3
"""02: Accelerator-Level 1024x1024 GEMM NMSE Benchmark (Table III NMSE Column).

Evaluates Normalized Mean Squared Error (NMSE) of Y = W @ X^T across
b_bits in {4, 3, 2} and all 4 quantization architectures (Det-INT, Full-PRNG,
DRIVE-2, RHT-PIDQ) over multiple random seeds with mean, std, and 95% CI.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rht_pidq.core.baselines import quantize_matrix_product
from rht_pidq.utils.checkpoint import CheckpointManager
from rht_pidq.utils.io_schema import load_yaml, save_csv, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed


def _generate_outlier_gemm_pair(
    m_rows: int,
    n_cols: int,
    d: int,
    act_cfg: dict[str, Any],
    w_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    a = torch.randn(m_rows, d, device=device, dtype=torch.float32, generator=gen) * float(act_cfg["base_std"])
    # Inject systematic channel outliers (mimicking Transformer activation spikes)
    n_outlier_ch = max(1, int(round(d * float(act_cfg["outlier_fraction"]))))
    outlier_idx = torch.randperm(d, device=device, generator=gen)[:n_outlier_ch]
    a[:, outlier_idx] *= float(act_cfg["outlier_scale"])

    b = torch.randn(n_cols, d, device=device, dtype=torch.float32, generator=gen) * float(w_cfg["std"])
    return a, b


def main() -> None:
    parser = argparse.ArgumentParser(description="RHT-PIDQ 1024x1024 GEMM NMSE Benchmark")
    parser.add_argument("--config", type=str, default="configs/gemm_nmse.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device()
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/gemm"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        cfg["seeds"] = [20260401, 20260402]
        cfg["dimension"] = 128
        cfg["m_rows"] = 64
        cfg["n_cols"] = 64
        cfg["bit_widths"] = [4, 2]

    seeds = [int(s) for s in cfg["seeds"]]
    d = int(cfg["dimension"])
    m_rows = int(cfg["m_rows"])
    n_cols = int(cfg["n_cols"])
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))

    ckpt = CheckpointManager(out_dir / "gemm_nmse_ckpt.json")
    t0 = time.time()
    summary_rows = []

    for b in cfg["bit_widths"]:
        for scheme in cfg["schemes"]:
            key = f"b{b}_{scheme}"
            if ckpt.has(key):
                rec = ckpt.get(key)
            else:
                nmse_vals = []
                for s in seeds:
                    set_global_seed(s)
                    a, w = _generate_outlier_gemm_pair(
                        m_rows, n_cols, d, cfg["activation_profile"], cfg["weight_profile"], s, device
                    )
                    y_ref = torch.matmul(a.to(torch.float64), w.to(torch.float64).T)
                    ref_energy = float((y_ref**2).sum().item())

                    gen = torch.Generator(device=device)
                    gen.manual_seed(s + int(b) * 1009)
                    y_hat = quantize_matrix_product(
                        a=a,
                        b=w,
                        scheme=scheme,
                        bit_bits=int(b),
                        delta_hoeff=delta_hoeff,
                        generator=gen,
                        lfsr_seed_base=s + int(b) * 37,
                        hardware_trunc=True,
                    ).to(torch.float64)
                    err_energy = float(((y_ref - y_hat) ** 2).sum().item())
                    nmse_vals.append(err_energy / ref_energy)

                arr = np.array(nmse_vals, dtype=np.float64)
                mean_v = float(arr.mean())
                std_v = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                ci95 = 1.96 * std_v / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
                rec = {
                    "bit_bits": int(b),
                    "scheme": scheme,
                    "nmse_mean": mean_v,
                    "nmse_std": std_v,
                    "nmse_ci95": ci95,
                    "per_seed": nmse_vals,
                }
                ckpt.set(key, rec)

            summary_rows.append(rec)
            print(
                f"[GEMM d={d}] b={b}, scheme={scheme:10s}: "
                f"NMSE = {rec['nmse_mean']:.4e} +/- {rec['nmse_std']:.2e}"
            )

    save_json(
        {
            "metadata": collect_environment_metadata(seeds),
            "dimension": d,
            "m_rows": m_rows,
            "n_cols": n_cols,
            "elapsed_sec": round(time.time() - t0, 2),
            "results": summary_rows,
        },
        out_dir / f"gemm_nmse_d{d}.json",
    )
    flat_csv = [
        {k: v for k, v in r.items() if k != "per_seed"} for r in summary_rows
    ]
    save_csv(flat_csv, out_dir / f"gemm_nmse_d{d}.csv")


if __name__ == "__main__":
    main()
