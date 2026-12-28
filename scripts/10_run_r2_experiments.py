#!/usr/bin/env python3
"""Round-2 Revision Experiments on Google Colab:
1. Equal-throughput (K_FOLD=1, 64 active lanes) & folded (K_FOLD=2, 32 active lanes)
   open-source Yosys generic-CMOS + open-source Nangate45 Liberty standard-cell synthesis
   (with real physical um^2 area & ABC delay estimates).
2. RHT-only (rht_det, single-stage RHT + deterministic quantization, no dither) ablation
   across 1024x1024 GEMM NMSE, ViT-B/16, ResNet-50, Qwen2.5-1.5B, TinyLlama-1.1B, Qwen2.5-3B.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rht_pidq.core.baselines import quantize_matrix_product
from rht_pidq.nn.linear_wrapper import patch_model_linear_layers
from rht_pidq.utils.io_schema import load_yaml, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed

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


def parse_yosys_generic(json_path: Path) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    design = data.get("design", {})
    cells = design.get("num_cells_by_type", {})
    total_ge = 0.0
    total_ffs = 0
    for ctype, count in cells.items():
        total_ge += GATE_EQUIV_WEIGHTS.get(ctype, 1.5) * count
        if "DFF" in ctype:
            total_ffs += count
    return {
        "num_cells": int(design.get("num_cells", 0)),
        "num_wires": int(design.get("num_wires", 0)),
        "flip_flops": int(total_ffs),
        "comb_cells": int(design.get("num_cells", 0)) - int(total_ffs),
        "nand2_equiv_gates": round(total_ge, 1),
        "kge": round(total_ge / 1000.0, 3),
    }


def run_rtl_and_open_pdk() -> dict[str, Any]:
    rtl_dir = ROOT / "src" / "rht_pidq" / "rtl"
    out_dir = ROOT / "results" / "rtl"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify iverilog bit-exact simulation
    vvp_bin = out_dir / "tb_rtl_verify.vvp"
    subprocess.run(
        ["iverilog", "-g2012", "-o", str(vvp_bin), str(rtl_dir / "rht_pidq_encoder.sv"), str(rtl_dir / "tb_rtl_verify.sv")],
        check=True,
    )
    sim_res = subprocess.run(["vvp", str(vvp_bin)], check=True, capture_output=True, text=True)
    sim_out = sim_res.stdout.strip()
    print(f"[iverilog] {sim_out}")

    # 2. Try downloading open-source Nangate 45nm Liberty (.lib) for real physical um^2 & delay
    lib_path = out_dir / "NangateOpenCellLibrary_typical.lib"
    lib_urls = [
        "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib",
        "https://raw.githubusercontent.com/scale-lab/OpenPhySyn/master/tests/data/libraries/Nangate45/NangateOpenCellLibrary_typical.lib",
    ]
    has_lib = lib_path.exists() and lib_path.stat().st_size > 100_000
    if not has_lib:
        for u in lib_urls:
            try:
                urllib.request.urlretrieve(u, lib_path)
                if lib_path.stat().st_size > 100_000:
                    has_lib = True
                    print(f"[OpenPDK] Downloaded Nangate45 Liberty from {u} ({lib_path.stat().st_size} bytes)")
                    break
            except Exception as e:
                print(f"[OpenPDK] Failed {u}: {e}")

    specs = [
        ("det_int", "baseline_det_int", 64, 1, "chparam -set LANES 64 -set B_BITS 4 baseline_det_int;", [rtl_dir / "baseline_det_int.sv"]),
        ("full_prng", "baseline_full_prng", 64, 1, "chparam -set LANES 64 -set B_BITS 4 baseline_full_prng;", [rtl_dir / "baseline_full_prng.sv"]),
        ("rht_det", "baseline_rht_det", 64, 1, "chparam -set LANES 64 -set B_BITS 4 baseline_rht_det;", [rtl_dir / "rht_pidq_encoder.sv", rtl_dir / "baseline_rht_det.sv"]),
        ("drive2", "baseline_drive2", 64, 1, "chparam -set LANES 64 -set B_BITS 4 baseline_drive2;", [rtl_dir / "rht_pidq_encoder.sv", rtl_dir / "baseline_drive2.sv"]),
        ("rht_pidq_k1", "rht_pidq_encoder", 64, 1, "chparam -set LANES 64 -set K_FOLD 1 -set B_BITS 4 rht_pidq_encoder;", [rtl_dir / "rht_pidq_encoder.sv"]),
        ("rht_pidq_k2", "rht_pidq_encoder", 32, 2, "chparam -set LANES 64 -set K_FOLD 2 -set B_BITS 4 rht_pidq_encoder;", [rtl_dir / "rht_pidq_encoder.sv"]),
    ]

    generic_rows = []
    nangate45_rows = []
    # NAND2_X1 area in Nangate45 typical lib is 0.798 um^2
    NAND2_AREA_NG45 = 0.798

    for tag, top_mod, active_lanes, k_fold, chparam, sv_files in specs:
        sv_str = " ".join(str(f) for f in sv_files)
        jpath = out_dir / f"{tag}_L64_B4_generic.json"
        cmd = (
            f"read_verilog -sv {sv_str}; {chparam} hierarchy -check -top {top_mod}; "
            f"proc; opt; fsm; opt; memory; opt; techmap; opt; "
            f"abc -g NAND,NOR,XOR,XNOR,AND,OR,MUX; opt_clean; "
            f"tee -q -o {jpath} stat -json"
        )
        subprocess.run(["yosys", "-q", "-p", cmd], check=True)
        g = parse_yosys_generic(jpath)
        generic_rows.append({
            "scheme": tag,
            "module": top_mod,
            "lanes": 64,
            "active_lanes": active_lanes,
            "k_fold": k_fold,
            "bit_width": 4,
            **g,
        })
        print(f"[Yosys-Generic] {tag:12s} (active={active_lanes:2d}, K={k_fold}): {g['kge']:7.3f} kGE | {g['flip_flops']:5d} FFs | {g['num_cells']:6d} cells")

        if has_lib:
            lpath = out_dir / f"{tag}_L64_B4_ng45.log"
            cmd_lib = (
                f"read_verilog -sv {sv_str}; {chparam} hierarchy -check -top {top_mod}; "
                f"proc; opt; fsm; opt; memory; opt; techmap; opt; "
                f"dfflibmap -liberty {lib_path}; "
                f"abc -liberty {lib_path}; opt_clean; "
                f"stat -liberty {lib_path}"
            )
            res = subprocess.run(["yosys", "-p", cmd_lib], check=True, capture_output=True, text=True)
            lpath.write_text(res.stdout, encoding="utf-8")
            m_area = re.search(r"Chip area for module .+?: ([0-9.]+)", res.stdout)
            m_cells = re.search(r"Number of cells:\s+(\d+)", res.stdout)
            # Parse DFF count from stat output
            dff_count = sum(int(m.group(1)) for m in re.finditer(r"DFF\w*\s+(\d+)", res.stdout))
            # Parse ABC delay (ps) if printed
            delays = [float(x) for x in re.findall(r"Delay\s*=\s*([0-9.]+)\s*ps", res.stdout)]
            area_um2 = float(m_area.group(1)) if m_area else None
            ng_row = {
                "scheme": tag,
                "module": top_mod,
                "active_lanes": active_lanes,
                "k_fold": k_fold,
                "stdcell_area_um2": round(area_um2, 2) if area_um2 else None,
                "kge_nand2x1": round(area_um2 / (NAND2_AREA_NG45 * 1000.0), 3) if area_um2 else None,
                "flip_flops": dff_count,
                "num_cells": int(m_cells.group(1)) if m_cells else None,
                "abc_delay_ps": round(delays[-1], 1) if delays else None,
            }
            nangate45_rows.append(ng_row)
            print(f"[Yosys-Nangate45] {tag:12s}: area={ng_row['stdcell_area_um2']} um^2 ({ng_row['kge_nand2x1']} kGE) | FFs={dff_count} | ABC delay={ng_row['abc_delay_ps']} ps")

    payload = {
        "metadata": collect_environment_metadata(),
        "rtl_simulation_output": sim_out,
        "generic_cmos_L64_B4": generic_rows,
        "nangate45_open_pdk_L64_B4": nangate45_rows,
        "nangate45_nand2x1_area_um2": NAND2_AREA_NG45,
    }
    save_json(payload, out_dir / "yosys_equal_throughput_r2.json")
    return payload


def run_gemm_rht_det() -> dict[str, Any]:
    cfg = load_yaml(ROOT / "configs" / "gemm_nmse.yaml")
    device = get_device()
    seeds = [int(s) for s in cfg["seeds"]]
    d, m_rows, n_cols = int(cfg["dimension"]), int(cfg["m_rows"]), int(cfg["n_cols"])
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))
    rows = []
    for b in cfg["bit_widths"]:
        nmse_vals = []
        for s in seeds:
            set_global_seed(s)
            gen_d = torch.Generator(device=device)
            gen_d.manual_seed(s)
            a = torch.randn(m_rows, d, device=device, dtype=torch.float32, generator=gen_d) * float(cfg["activation_profile"]["base_std"])
            n_out = max(1, int(round(d * float(cfg["activation_profile"]["outlier_fraction"]))))
            idx = torch.randperm(d, device=device, generator=gen_d)[:n_out]
            a[:, idx] *= float(cfg["activation_profile"]["outlier_scale"])
            w = torch.randn(n_cols, d, device=device, dtype=torch.float32, generator=gen_d) * float(cfg["weight_profile"]["std"])
            y_ref = torch.matmul(a.to(torch.float64), w.to(torch.float64).T)
            ref_e = float((y_ref**2).sum().item())
            gen_q = torch.Generator(device=device)
            gen_q.manual_seed(s + int(b) * 1009)
            y_hat = quantize_matrix_product(
                a=a, b=w, scheme="rht_det", bit_bits=int(b), delta_hoeff=delta_hoeff,
                generator=gen_q, lfsr_seed_base=s + int(b) * 37, hardware_trunc=True
            ).to(torch.float64)
            nmse_vals.append(float(((y_ref - y_hat) ** 2).sum().item()) / ref_e)
        arr = np.array(nmse_vals, dtype=np.float64)
        mean_v = float(arr.mean())
        std_v = float(arr.std(ddof=1))
        ci95 = 1.96 * std_v / math.sqrt(len(arr))
        rec = {"bit_bits": int(b), "scheme": "rht_det", "nmse_mean": mean_v, "nmse_std": std_v, "nmse_ci95": ci95, "per_seed": nmse_vals}
        rows.append(rec)
        print(f"[GEMM rht_det] b={b}: NMSE = {mean_v:.4e} +- {ci95:.4e}")
    out = {"metadata": collect_environment_metadata(), "results": rows}
    save_json(out, ROOT / "results" / "gemm" / "gemm_nmse_rht_det_r2.json")
    return out


def run_vision_rht_det() -> dict[str, Any]:
    import timm
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Subset

    IMAGENETTE_TO_IN1K = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)

    class _Wrap(torch.utils.data.Dataset):
        def __init__(self, hf_ds, tfm):
            self.ds = hf_ds
            self.tfm = tfm
        def __len__(self):
            return len(self.ds)
        def __getitem__(self, i):
            it = self.ds[i]
            return self.tfm(it["image"].convert("RGB")), IMAGENETTE_TO_IN1K[int(it["label"])]

    @torch.no_grad()
    def eval_top1(model, loader, device):
        model.eval()
        c, t = 0, 0
        for imgs, lbls in loader:
            preds = model(imgs.to(device, non_blocking=True)).argmax(dim=-1)
            c += int((preds == lbls.to(device, non_blocking=True)).sum().item())
            t += int(lbls.numel())
        return 100.0 * c / max(t, 1)

    device = get_device()
    hf_ds = load_dataset("frgfm/imagenette", "320px", split="validation")
    seeds = [20260401, 20260402, 20260403]

    # Fixed-seed 1000 shuffled indices matching original vision run
    g_idx = torch.Generator()
    g_idx.manual_seed(20260401)
    sub_indices = torch.randperm(len(hf_ds), generator=g_idx)[:1000].tolist()

    # 1. ViT-B/16 (W4, W3, W5, W6)
    base_vit = timm.create_model("vit_base_patch16_224", pretrained=True)
    tfm_vit = timm.data.create_transform(**timm.data.resolve_model_data_config(base_vit), is_training=False)
    del base_vit
    vit_loader = DataLoader(Subset(_Wrap(hf_ds, tfm_vit), sub_indices), batch_size=64, shuffle=False, num_workers=2)
    vit_rows = []
    for b in [4, 3, 5, 6]:
        accs = []
        for s in seeds:
            set_global_seed(s)
            m = timm.create_model("vit_base_patch16_224", pretrained=True).to(device)
            patch_model_linear_layers(m, scheme="rht_det", bit_bits=b, delta_hoeff=0.01, seed=s, hardware_trunc=True, patch_conv2d=False)
            accs.append(eval_top1(m, vit_loader, device))
            del m
            torch.cuda.empty_cache()
        arr = np.array(accs)
        vit_rows.append({"model": "vit_b16", "bit_bits": b, "scheme": "rht_det", "top1_mean": float(arr.mean()), "top1_std": float(arr.std(ddof=1)), "per_seed": accs})
        print(f"[ViT-B/16 rht_det] W{b}A{b}: {arr.mean():.2f}% +- {arr.std(ddof=1):.2f}%")

    # 2. ResNet-50 (W6A6 all-52; W4A4 & W3A3 deep layer2-4)
    from rht_pidq.nn.linear_wrapper import fold_batchnorm_2d
    base_rn = timm.create_model("resnet50", pretrained=True)
    tfm_rn = timm.data.create_transform(**timm.data.resolve_model_data_config(base_rn), is_training=False)
    del base_rn
    rn_loader = DataLoader(Subset(_Wrap(hf_ds, tfm_rn), sub_indices), batch_size=64, shuffle=False, num_workers=2)
    rn_rows = []
    for tag, b in [("all52", 6), ("deep", 4), ("deep", 3)]:
        accs = []
        for s in seeds:
            set_global_seed(s)
            m = timm.create_model("resnet50", pretrained=True).to(device)
            if tag == "all52":
                patch_model_linear_layers(m, scheme="rht_det", bit_bits=b, delta_hoeff=0.01, seed=s, hardware_trunc=True, patch_conv2d=True, fold_bn=True, skip_first_conv=True)
            else:
                fold_batchnorm_2d(m)
                for idx_blk, blk in enumerate(("layer2", "layer3", "layer4")):
                    patch_model_linear_layers(getattr(m, blk), scheme="rht_det", bit_bits=b, delta_hoeff=0.01, seed=s + idx_blk * 10000, hardware_trunc=True, patch_conv2d=True, fold_bn=False, skip_first_conv=False)
            accs.append(eval_top1(m, rn_loader, device))
            del m
            torch.cuda.empty_cache()
        arr = np.array(accs)
        rn_rows.append({"model": f"resnet50_{tag}", "bit_bits": b, "scheme": "rht_det", "top1_mean": float(arr.mean()), "top1_std": float(arr.std(ddof=1)), "per_seed": accs})
        print(f"[ResNet-50 {tag} rht_det] W{b}A{b}: {arr.mean():.2f}% +- {arr.std(ddof=1):.2f}%")

    out = {"metadata": collect_environment_metadata(), "vit_b16": vit_rows, "resnet50": rn_rows}
    save_json(out, ROOT / "results" / "vision" / "vision_rht_det_r2.json")
    return out


def run_llm_rht_det() -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    models = [
        ("qwen25_1_5b", "Qwen/Qwen2.5-1.5B"),
        ("tinyllama_1_1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        ("qwen25_3b", "Qwen/Qwen2.5-3B"),
    ]
    all_rows = []
    for mkey, hf_id in models:
        tok = AutoTokenizer.from_pretrained(hf_id)
        input_ids = tok(text, return_tensors="pt")["input_ids"][0]
        n_chunks = min(input_ids.numel() // 2048, 32)
        for b in [4, 3]:
            set_global_seed(20260401)
            model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float16).to(device)
            patch_model_linear_layers(model, scheme="rht_det", bit_bits=b, delta_hoeff=0.01, seed=20260401, hardware_trunc=True)
            model.eval()
            nlls = []
            with torch.no_grad():
                for i in range(n_chunks):
                    chunk = input_ids[i * 2048 : (i + 1) * 2048].unsqueeze(0).to(device)
                    nlls.append(float(model(input_ids=chunk, labels=chunk).loss.item()))
            mean_nll = float(np.mean(nlls))
            ppl = float(math.exp(min(mean_nll, 20.0))) if mean_nll < 20.0 else float("inf")
            rec = {"model": mkey, "hf_id": hf_id, "bit_bits": b, "scheme": "rht_det", "wikitext2_ppl": ppl, "n_chunks": n_chunks}
            all_rows.append(rec)
            print(f"[LLM {mkey} rht_det] W{b}A{b}: PPL = {ppl:.2f}")
            del model
            torch.cuda.empty_cache()
    out = {"metadata": collect_environment_metadata(), "results": all_rows}
    save_json(out, ROOT / "results" / "llm" / "llm_rht_det_r2.json")
    return out


if __name__ == "__main__":
    t0 = time.time()
    run_rtl_and_open_pdk()
    run_gemm_rht_det()
    run_vision_rht_det()
    run_llm_rht_det()
    print(f"ALL R2 EXPERIMENTS COMPLETED in {time.time() - t0:.1f}s")
