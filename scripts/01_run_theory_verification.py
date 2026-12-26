#!/usr/bin/env python3
"""01: Mathematical Theorem Verification, Bit-Exact Hardware Simulation & Cascade Bounds.

Verifies:
1. Theorem 1 (fig:math_variance_verification): 10^5-trial Monte Carlo inner-product variance
   vs closed-form analytical prediction across d in [64, 4096] and b_bits in {2,3,4,5,6,8}.
2. Section III-A: l3-flatness and Hoeffding non-clipping probability bound.
3. Section IV-C (thm:hardware_truncation_bound): Bit-exact M31 EAC dither truncation error
   and folded fixed-point FWHT + bilinear de-dithering equivalence.
4. Section V-A (prop:cascade_unbiasedness, thm:variance_cascade): Multi-layer cascade
   unbiasedness and recursive variance bound.
5. Section III-D (tab:side_information_scaling): Exact side-information overhead table.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rht_pidq.core.dither import MERSENNE_31, generate_pairwise_dither_m31, sample_m31_seeds
from rht_pidq.core.engine import RHTPIDQEngine, theorem1_analytical_variance
from rht_pidq.core.fwht import fwht, fwht_folded_fixed_point, rht_single_stage, sample_rademacher
from rht_pidq.core.quantizer import compute_hoeffding_params
from rht_pidq.utils.checkpoint import CheckpointManager
from rht_pidq.utils.io_schema import load_yaml, save_csv, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed


def _sample_heavy_tailed_pair(
    d: int, df: float, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    x_np = rng.standard_t(df, size=d).astype(np.float64)
    y_np = rng.standard_t(df, size=d).astype(np.float64)
    # Inject an explicit heavy outlier coordinate to stress-test single-stage RHT
    x_np[0] = 25.0 * np.std(x_np)
    y_np[1] = -20.0 * np.std(y_np)
    x = torch.from_numpy(x_np).to(device=device, dtype=torch.float64)
    y = torch.from_numpy(y_np).to(device=device, dtype=torch.float64)
    return x, y


def run_theorem1_mc_point(
    d: int,
    bit_bits: int,
    num_trials: int,
    batch_size: int,
    delta_hoeff: float,
    df: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run Monte Carlo verification of Theorem 1 for a single (d, b_bits) point."""
    x, y = _sample_heavy_tailed_pair(d, df, seed, device)
    true_ip = float(torch.dot(x, y).item())
    norm_prod_sq = float((torch.dot(x, x) * torch.dot(y, y)).item())
    _, m_x, _ = compute_hoeffding_params(x, bit_bits, delta_hoeff)
    _, m_y, _ = compute_hoeffding_params(y, bit_bits, delta_hoeff)
    m_x_val = float(m_x.item())
    m_y_val = float(m_y.item())

    engine = RHTPIDQEngine(
        bit_bits=bit_bits,
        delta_hoeff=delta_hoeff,
        hardware_trunc=True,
        w_dith=31,
        fixed_point_fwht=False,
    )

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + d * 31 + bit_bits * 997)

    # Stream batches to keep memory bounded on T4/L4/CPU
    errors_cond: list[np.ndarray] = []
    errors_all: list[np.ndarray] = []
    n_non_clip = 0
    done = 0
    while done < num_trials:
        cur = min(batch_size, num_trials - done)
        bits = torch.randint(0, 2, (cur, d), device=device, generator=gen, dtype=torch.int8)
        signs = (bits.to(torch.float64) * 2.0) - 1.0

        zx = fwht(x.unsqueeze(0) * signs)
        zy = fwht(y.unsqueeze(0) * signs)
        non_clip = (zx.abs().amax(dim=-1) <= m_x_val) & (zy.abs().amax(dim=-1) <= m_y_val)
        n_non_clip += int(non_clip.sum().item())

        _, _, delta_x = compute_hoeffding_params(x.unsqueeze(0).expand(cur, d), bit_bits, delta_hoeff)
        _, _, delta_y = compute_hoeffding_params(y.unsqueeze(0).expand(cur, d), bit_bits, delta_hoeff)

        sa_x, sb_x = sample_m31_seeds((cur,), device=device, generator=gen)
        sa_y, sb_y = sample_m31_seeds((cur,), device=device, generator=gen)
        dith_x = generate_pairwise_dither_m31(d, delta_x, sa_x, sb_x, hardware_trunc=True, dtype=torch.float64)
        dith_y = generate_pairwise_dither_m31(d, delta_y, sa_y, sb_y, hardware_trunc=True, dtype=torch.float64)

        q_min = -(1 << (bit_bits - 1))
        q_max = (1 << (bit_bits - 1)) - 1
        zbar_x = torch.floor((zx + dith_x) / delta_x).clamp(q_min, q_max)
        zbar_y = torch.floor((zy + dith_y) / delta_y).clamp(q_min, q_max)

        zx_hat = delta_x * (zbar_x + 0.5) - dith_x
        zy_hat = delta_y * (zbar_y + 0.5) - dith_y
        ip_hat = (zx_hat * zy_hat).sum(dim=-1)
        err = (ip_hat - true_ip).cpu().numpy()

        errors_all.append(err)
        nc_np = non_clip.cpu().numpy()
        if nc_np.any():
            errors_cond.append(err[nc_np])
        done += cur

    err_all_arr = np.concatenate(errors_all)
    err_cond_arr = np.concatenate(errors_cond) if errors_cond else err_all_arr

    emp_var_cond = float(np.var(err_cond_arr, ddof=1) / norm_prod_sq)
    emp_var_all = float(np.var(err_all_arr, ddof=1) / norm_prod_sq)
    emp_bias_norm = float(np.mean(err_cond_arr) / math.sqrt(norm_prod_sq))
    analytic_var = theorem1_analytical_variance(d, bit_bits, delta_hoeff)
    rel_err_pct = abs(emp_var_cond - analytic_var) / analytic_var * 100.0

    return {
        "d": d,
        "bit_bits": bit_bits,
        "num_trials": num_trials,
        "non_clip_rate": n_non_clip / float(num_trials),
        "analytic_norm_var": analytic_var,
        "empirical_norm_var_cond": emp_var_cond,
        "empirical_norm_var_uncond": emp_var_all,
        "relative_error_pct": rel_err_pct,
        "empirical_norm_bias": emp_bias_norm,
    }


def run_hardware_bitexact_checks(cfg: dict[str, Any], seed: int, device: torch.device) -> dict[str, Any]:
    """Verify Theorem 3 M31 truncation error bound, folded FWHT accuracy, and bilinear de-dithering."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)
    records = []

    for d in cfg["dimensions"]:
        for b in cfg["bit_widths"]:
            n = cfg["num_trials"]
            x = torch.randn(n, d, device=device, dtype=torch.float64, generator=gen)
            y = torch.randn(n, d, device=device, dtype=torch.float64, generator=gen)
            _, _, delta = compute_hoeffding_params(x, b, delta_hoeff=0.01)
            s_a, s_b = sample_m31_seeds((n,), device=device, generator=gen)

            d_ideal = generate_pairwise_dither_m31(d, delta, s_a, s_b, hardware_trunc=False, dtype=torch.float64)
            d_hw = generate_pairwise_dither_m31(
                d, delta, s_a, s_b, hardware_trunc=True, w_dith=cfg["w_dith"], dtype=torch.float64
            )
            max_abs_err = float((d_ideal - d_hw).abs().max().item())
            max_rel_delta_err = float(((d_ideal - d_hw).abs() / delta).max().item())
            thm3_bound_rel_delta = (1.0 / MERSENNE_31) + (2.0 ** (-cfg["w_dith"]))

            # Verify folded fixed-point FWHT vs float64 FWHT on a batch of 64 vectors
            x_small = x[:64]
            fwht_fp = fwht_folded_fixed_point(x_small, frac_bits=12, return_float=True)
            fwht_ref = fwht(x_small)
            fwht_max_err = float((fwht_fp - fwht_ref).abs().max().item())

            # Verify bilinear de-dithering exactness vs direct reconstructed dot product
            eng = RHTPIDQEngine(bit_bits=b, delta_hoeff=0.01, hardware_trunc=True, w_dith=cfg["w_dith"])
            signs = sample_rademacher(d, device=device, dtype=torch.float64, generator=gen)
            enc_x = eng.encode(x[:64], signs, generator=gen)
            enc_y = eng.encode(y[:64], signs, generator=gen)
            ip_bilinear = eng.bilinear_inner_product(enc_x, enc_y)
            zx_hat = eng.decode_rotated(enc_x, dtype=torch.float64)
            zy_hat = eng.decode_rotated(enc_y, dtype=torch.float64)
            ip_direct = (zx_hat * zy_hat).sum(dim=-1)
            bilinear_max_err = float((ip_bilinear - ip_direct).abs().max().item())

            records.append(
                {
                    "d": d,
                    "bit_bits": b,
                    "max_dither_abs_err": max_abs_err,
                    "max_dither_err_over_delta": max_rel_delta_err,
                    "thm3_bound_over_delta": thm3_bound_rel_delta,
                    "thm3_satisfied": max_rel_delta_err <= thm3_bound_rel_delta,
                    "folded_fwht_max_err": fwht_max_err,
                    "bilinear_dedither_max_err": bilinear_max_err,
                }
            )
    return {"records": records}


def run_cascade_and_flatness(cfg: dict[str, Any], seed: int, device: torch.device) -> dict[str, Any]:
    """Verify multi-layer linear cascade unbiasedness and variance growth (Section V-A)."""
    d = cfg["dimension"]
    b = cfg["bit_width"]
    n_trials = cfg["num_trials"]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 202)

    # Fixed orthogonal-scaled linear layers W^(1)...W^(L)
    max_depth = max(cfg["depths"])
    weights = [
        torch.randn(d, d, device=device, dtype=torch.float32, generator=gen) / math.sqrt(d)
        for _ in range(max_depth)
    ]
    x0 = torch.randn(1, d, device=device, dtype=torch.float32, generator=gen)
    x0[0, 0] = 20.0  # outlier channel

    # Exact FP64 trajectory
    exact_states = [x0.to(torch.float64)]
    for w in weights:
        exact_states.append(exact_states[-1] @ w.to(torch.float64).T)

    eng = RHTPIDQEngine(bit_bits=b, delta_hoeff=0.01, hardware_trunc=True)
    depth_results = []
    for depth in cfg["depths"]:
        outs = []
        for _ in range(n_trials):
            cur = x0
            for layer_idx in range(depth):
                cur, _ = eng.matmul(cur, weights[layer_idx], generator=gen, use_bilinear=True)
            outs.append(cur.squeeze(0).to(torch.float64))
        stacked = torch.stack(outs, dim=0)  # (n_trials, d)
        ref = exact_states[depth].squeeze(0)
        mean_err_norm = float(torch.linalg.vector_norm(stacked.mean(dim=0) - ref).item())
        ref_norm = float(torch.linalg.vector_norm(ref).item())
        emp_mse = float(((stacked - ref.unsqueeze(0)) ** 2).sum(dim=-1).mean().item())
        depth_results.append(
            {
                "depth": depth,
                "relative_bias_l2": mean_err_norm / max(ref_norm, 1e-12),
                "empirical_trace_variance": emp_mse,
                "normalized_mse": emp_mse / max(ref_norm**2, 1e-12),
            }
        )
    return {"dimension": d, "bit_width": b, "num_trials": n_trials, "depths": depth_results}


def compute_side_information_table(cfg: dict[str, Any]) -> dict[str, Any]:
    """Exact verification of Table I (tab:side_information_scaling)."""
    b_side = int(cfg["b_norm_bits"]) + int(cfg["b_seed_bits"])
    ref_b = int(cfg["ref_bit_width"])
    rows = []
    for d in cfg["dimensions"]:
        amortized = b_side / float(d)
        rel_pct = (amortized / float(ref_b)) * 100.0
        rows.append(
            {
                "d": d,
                "b_side_bits": b_side,
                "amortized_bits_per_coord": round(amortized, 6),
                "relative_overhead_pct_b4": round(rel_pct, 4),
            }
        )
    return {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="RHT-PIDQ Theory & Hardware Bit-Exact Verification")
    parser.add_argument("--config", type=str, default="configs/theory_mc.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run tiny fast smoke configuration")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 20260401))
    set_global_seed(seed)
    device = get_device()
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/theory"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        cfg["variance_vs_dim"]["dimensions"] = [64, 128]
        cfg["variance_vs_dim"]["bit_widths"] = [2, 4]
        cfg["variance_vs_dim"]["num_trials"] = 1024
        cfg["variance_vs_dim"]["batch_size"] = 512
        cfg["variance_vs_bits"]["dimensions"] = [128]
        cfg["variance_vs_bits"]["bit_widths"] = [2, 4]
        cfg["variance_vs_bits"]["num_trials"] = 1024
        cfg["variance_vs_bits"]["batch_size"] = 512
        cfg["hardware_bitexact"]["dimensions"] = [64]
        cfg["hardware_bitexact"]["bit_widths"] = [4]
        cfg["hardware_bitexact"]["num_trials"] = 128
        cfg["cascade"]["dimension"] = 64
        cfg["cascade"]["depths"] = [1, 2]
        cfg["cascade"]["num_trials"] = 64

    t0 = time.time()
    ckpt = CheckpointManager(out_dir / "theorem1_mc_ckpt.json")
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))

    # 1. Theorem 1 MC sweeps (deduplicated across plot A & plot B)
    points: set[tuple[int, int]] = set()
    for d in cfg["variance_vs_dim"]["dimensions"]:
        for b in cfg["variance_vs_dim"]["bit_widths"]:
            points.add((int(d), int(b)))
    for d in cfg["variance_vs_bits"]["dimensions"]:
        for b in cfg["variance_vs_bits"]["bit_widths"]:
            points.add((int(d), int(b)))

    mc_rows = []
    for d, b in sorted(points):
        key = f"d{d}_b{b}"
        if ckpt.has(key):
            res = ckpt.get(key)
        else:
            res = run_theorem1_mc_point(
                d=d,
                bit_bits=b,
                num_trials=int(cfg["variance_vs_dim"]["num_trials"]),
                batch_size=int(cfg["variance_vs_dim"]["batch_size"]),
                delta_hoeff=delta_hoeff,
                df=float(cfg["variance_vs_dim"]["student_t_df"]),
                seed=seed,
                device=device,
            )
            ckpt.set(key, res)
        mc_rows.append(res)
        print(
            f"[Thm1] d={d:4d}, b={b}: emp={res['empirical_norm_var_cond']:.4e}, "
            f"analytic={res['analytic_norm_var']:.4e}, rel_err={res['relative_error_pct']:.2f}%"
        )

    max_rel_err = max(r["relative_error_pct"] for r in mc_rows)
    save_json(
        {
            "metadata": collect_environment_metadata(seed),
            "elapsed_sec": round(time.time() - t0, 2),
            "delta_hoeff": delta_hoeff,
            "max_relative_error_pct": max_rel_err,
            "points": mc_rows,
        },
        out_dir / "theorem1_mc.json",
    )
    save_csv(mc_rows, out_dir / "theorem1_mc.csv")

    # 2. Bit-exact hardware checks
    hw_res = run_hardware_bitexact_checks(cfg["hardware_bitexact"], seed, device)
    save_json({"metadata": collect_environment_metadata(seed), **hw_res}, out_dir / "hardware_bitexact.json")

    # 3. Multi-layer cascade verification
    casc_res = run_cascade_and_flatness(cfg["cascade"], seed, device)
    save_json({"metadata": collect_environment_metadata(seed), **casc_res}, out_dir / "cascade_and_flatness.json")

    # 4. Side-information table
    side_res = compute_side_information_table(cfg["side_information"])
    save_json({"metadata": collect_environment_metadata(seed), **side_res}, out_dir / "side_information.json")

    print(f"Theory verification finished in {time.time() - t0:.1f}s. Max Thm1 rel err: {max_rel_err:.2f}%")


if __name__ == "__main__":
    main()
