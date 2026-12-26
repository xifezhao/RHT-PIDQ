#!/usr/bin/env python3
"""06: Open-Source Yosys RTL Synthesis Runner, Submodule Breakdown & Functional Verification."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from rht_pidq.utils.io_schema import save_csv, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata

GATE_EQUIV_WEIGHTS: dict[str, float] = {
    "$_NOT_": 0.5,
    "$_NAND_": 1.0,
    "$_NOR_": 1.0,
    "$_AND_": 1.5,
    "$_OR_": 1.5,
    "$_XOR_": 2.5,
    "$_XNOR_": 2.5,
    "$_MUX_": 2.5,
    "$_DFF_P_": 5.0,
    "$_DFF_PN0_": 5.5,
    "$_DFF_PN1_": 5.5,
    "$_SDFF_PP0_": 5.5,
    "$_SDFF_PP1_": 5.5,
}


def parse_yosys_stat(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    design = data.get("design", {})
    cells = design.get("num_cells_by_type", {})
    total_ge = 0.0
    total_ffs = 0
    for ctype, count in cells.items():
        w = GATE_EQUIV_WEIGHTS.get(ctype, 1.5)
        total_ge += w * count
        if "DFF" in ctype:
            total_ffs += count
    return {
        "num_cells": int(design.get("num_cells", 0)),
        "num_wires": int(design.get("num_wires", 0)),
        "flip_flops": int(total_ffs),
        "nand2_equiv_gates": round(total_ge, 1),
        "kge": round(total_ge / 1000.0, 3),
        "cells_by_type": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-source Yosys RTL synthesis for RHT-PIDQ")
    parser.add_argument("--lanes", type=int, default=64)
    parser.add_argument("--bit-width", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="results/rtl")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_dir = Path(__file__).resolve().parent.parent / "src" / "rht_pidq" / "rtl"
    rtl_script = rtl_dir / "run_yosys_synth.sh"

    # 1. Optional bit-exact RTL simulation via iverilog if installed
    sim_passed: bool | None = None
    sim_output = ""
    try:
        vvp_bin = out_dir / "tb_rtl_verify.vvp"
        subprocess.run(
            ["iverilog", "-g2012", "-o", str(vvp_bin), str(rtl_dir / "rht_pidq_encoder.sv"), str(rtl_dir / "tb_rtl_verify.sv")],
            check=True,
            capture_output=True,
            text=True,
        )
        res = subprocess.run(["vvp", str(vvp_bin)], check=True, capture_output=True, text=True)
        sim_output = res.stdout.strip()
        sim_passed = "RTL_VERIFY_PASS" in sim_output
        print(f"[iverilog] {sim_output}")
    except FileNotFoundError:
        sim_output = "iverilog not installed"

    # 2. Yosys synthesis for all 4 encoders + submodules
    subprocess.run(
        ["bash", str(rtl_script), str(out_dir), str(args.lanes), str(args.bit_width)],
        check=True,
    )

    modules = [
        ("det_int", "baseline_det_int"),
        ("full_prng", "baseline_full_prng"),
        ("drive2", "baseline_drive2"),
        ("rht_pidq", "rht_pidq_encoder"),
    ]
    rows = []
    for scheme, mod in modules:
        stat_file = out_dir / f"{mod}_L{args.lanes}_B{args.bit_width}.json"
        parsed = parse_yosys_stat(stat_file)
        rows.append(
            {
                "scheme": scheme,
                "module": mod,
                "lanes": args.lanes,
                "bit_width": args.bit_width,
                "flip_flops": parsed["flip_flops"],
                "num_cells": parsed["num_cells"],
                "nand2_equiv_gates": parsed["nand2_equiv_gates"],
                "kge": parsed["kge"],
                "source_json": str(stat_file),
            }
        )
        print(
            f"[Yosys] {scheme:10s} (L={args.lanes}, b={args.bit_width}): "
            f"{parsed['kge']:7.3f} kGE | {parsed['flip_flops']:5d} FFs"
        )

    submodules = {}
    for key, fname in [("bpe_folded_unit", "submod_bpe_unit.json"), ("m31_eac_dither_lane", "submod_m31_dither_lane.json")]:
        sf = out_dir / fname
        if sf.exists():
            submodules[key] = parse_yosys_stat(sf)
            print(f"[Yosys Submod] {key:20s}: {submodules[key]['kge']:.3f} kGE | {submodules[key]['flip_flops']} FFs")

    save_json(
        {
            "metadata": collect_environment_metadata(),
            "tool": "yosys-open-source-generic-cmos",
            "lanes": args.lanes,
            "bit_width": args.bit_width,
            "rtl_simulation_passed": sim_passed,
            "rtl_simulation_output": sim_output,
            "results": rows,
            "submodules": submodules,
        },
        out_dir / "yosys_synth_summary.json",
    )
    save_csv(rows, out_dir / "yosys_synth_summary.csv")


if __name__ == "__main__":
    main()
