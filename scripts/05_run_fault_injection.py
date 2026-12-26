#!/usr/bin/env python3
"""05: Fault-Injection & Behavioral Voltage-Scaling Resilience (Fig. 10 & Table V).

Evaluates:
1. Stochastic pipeline register BER sweep (10^-6 to 10^-2) on LLaMA-3-8B WikiText-2 PPL.
2. Alpha-power law behavioral supply-voltage scaling & 15% transient droop MSB fault
   injection on ViT-B/16 ImageNet-1K Top-1 accuracy.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rht_pidq.nn.fault_injector import (
    BERFaultInjector,
    VoltageScalingFaultInjector,
    alpha_power_msb_error_rate,
)
from rht_pidq.nn.linear_wrapper import patch_model_linear_layers
from rht_pidq.utils.checkpoint import CheckpointManager
from rht_pidq.utils.io_schema import load_yaml, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed


def run_ber_sweep(cfg: dict[str, Any], out_dir: Path, device: torch.device, max_chunks: int | None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    bcfg = cfg["ber_sweep"]
    seeds = [int(s) for s in cfg["seeds"]]
    b = int(cfg["bit_width"])
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))
    ctx_len = int(bcfg.get("context_length", 2048))
    hf_id = bcfg.get("llm_hf_id") or bcfg["llama3_hf_id"]
    token = os.environ.get("HF_TOKEN")

    ckpt = CheckpointManager(out_dir / "ber_sweep_ckpt.json")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, token=token)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    input_ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt")["input_ids"][0]
    n_chunks = input_ids.numel() // ctx_len
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)

    @torch.no_grad()
    def _eval_ppl(model: torch.nn.Module) -> float:
        model.eval()
        nlls = []
        for i in range(n_chunks):
            chunk = input_ids[i * ctx_len : (i + 1) * ctx_len].unsqueeze(0).to(device)
            nlls.append(float(model(input_ids=chunk, labels=chunk).loss.item()))
        m = float(np.mean(nlls))
        return float(math.exp(min(m, 20.0))) if m < 20.0 else float("inf")

    rows = []
    for scheme in cfg["schemes"]:
        for ber in bcfg["rates"]:
            key = f"{scheme}_ber{ber:.1e}"
            if ckpt.has(key):
                rec = ckpt.get(key)
            else:
                ppls = []
                for s in seeds:
                    set_global_seed(s)
                    model = AutoModelForCausalLM.from_pretrained(
                        hf_id, torch_dtype=torch.float16, device_map="auto", token=token
                    )
                    inj = BERFaultInjector(ber=float(ber), seed=s)
                    patch_model_linear_layers(
                        model,
                        scheme=scheme,
                        bit_bits=b,
                        delta_hoeff=delta_hoeff,
                        seed=s,
                        hardware_trunc=True,
                        fault_hook=inj,
                    )
                    ppls.append(_eval_ppl(model))
                    del model
                    torch.cuda.empty_cache()
                finite = [p for p in ppls if math.isfinite(p)]
                rec = {
                    "scheme": scheme,
                    "ber": float(ber),
                    "ppl_mean": float(np.mean(finite)) if finite else float("inf"),
                    "ppl_std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
                    "per_seed": ppls,
                }
                ckpt.set(key, rec)
            rows.append(rec)
            print(f"[BER] {scheme:10s} BER={ber:.1e} -> PPL={rec['ppl_mean']:.2f}")

    save_json(
        {
            "metadata": collect_environment_metadata(seeds),
            "bit_width": b,
            "hf_id": hf_id,
            "results": rows,
        },
        out_dir / "ber_sweep.json",
    )


def run_voltage_behavioral_sweep(
    cfg: dict[str, Any], out_dir: Path, device: torch.device, data_dir: str | None, max_samples: int | None
) -> None:
    import timm
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    vcfg = cfg["voltage_scaling_behavioral"]
    seeds = [int(s) for s in cfg["seeds"]]
    b = int(cfg["bit_width"])
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))
    timm_name = vcfg["vit_timm_name"]

    base_model = timm.create_model(timm_name, pretrained=True)
    data_cfg = timm.data.resolve_model_data_config(base_model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    del base_model

    IMAGENETTE_TO_IN1K = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
    local_dir = data_dir or os.environ.get("IMAGENET_VAL_DIR")
    if local_dir and Path(local_dir).exists():
        ds: Any = ImageFolder(local_dir, transform=transform)
    else:
        from datasets import load_dataset

        hf_ds_name = vcfg.get("hf_dataset", "frgfm/imagenette")
        hf_ds_cfg = vcfg.get("hf_config", "320px")
        is_nette = "imagenette" in hf_ds_name
        hf_ds = load_dataset(
            hf_ds_name,
            hf_ds_cfg if is_nette else None,
            split="validation",
            token=os.environ.get("HF_TOKEN"),
        )

        class _HFWrap(torch.utils.data.Dataset):
            def __len__(self) -> int:
                return len(hf_ds)

            def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
                it = hf_ds[idx]
                lbl = IMAGENETTE_TO_IN1K[int(it["label"])] if is_nette else int(it["label"])
                return transform(it["image"].convert("RGB")), lbl

        ds = _HFWrap()

    cap = max_samples or vcfg.get("max_vision_samples")
    if cap is not None and cap < len(ds):
        # Fixed-seed deterministic shuffled subset (eliminates class-sorted subset bias!)
        rng = np.random.default_rng(20260401)
        indices = rng.permutation(len(ds))[: int(cap)].tolist()
        ds = torch.utils.data.Subset(ds, indices)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())

    @torch.no_grad()
    def _eval_top1(model: torch.nn.Module) -> float:
        model.eval()
        corr, tot = 0, 0
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            logits = model(imgs)
            corr += int((logits.argmax(dim=-1) == lbls).sum().item())
            tot += int(lbls.numel())
        return (corr / max(tot, 1)) * 100.0

    ckpt = CheckpointManager(out_dir / "voltage_behavioral_ckpt.json")
    rows = []
    for scheme in cfg["schemes"]:
        for vdd in vcfg["vdd_sweep"]:
            key = f"{scheme}_v{vdd:.3f}"
            if ckpt.has(key):
                rec = ckpt.get(key)
            else:
                accs = []
                for s in seeds:
                    set_global_seed(s)
                    model = timm.create_model(timm_name, pretrained=True).to(device)
                    inj = VoltageScalingFaultInjector(
                        vdd=float(vdd),
                        vdd_nominal=float(vcfg["vdd_nominal"]),
                        vth=float(vcfg["vth"]),
                        alpha=float(vcfg["alpha"]),
                        seed=s,
                    )
                    patch_model_linear_layers(
                        model,
                        scheme=scheme,
                        bit_bits=b,
                        delta_hoeff=delta_hoeff,
                        seed=s,
                        hardware_trunc=True,
                        fault_hook=inj,
                    )
                    accs.append(_eval_top1(model))
                    del model
                    torch.cuda.empty_cache()
                arr = np.array(accs, dtype=np.float64)
                rec = {
                    "scheme": scheme,
                    "vdd": float(vdd),
                    "msb_flip_prob": alpha_power_msb_error_rate(
                        float(vdd), float(vcfg["vdd_nominal"]), float(vcfg["vth"]), float(vcfg["alpha"])
                    ),
                    "top1_mean": float(arr.mean()),
                    "top1_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "per_seed": accs,
                }
                ckpt.set(key, rec)
            rows.append(rec)
            print(f"[VDD-Behavioral] {scheme:10s} Vdd={vdd:.2f}V -> Top-1={rec['top1_mean']:.2f}%")

    save_json(
        {
            "metadata": collect_environment_metadata(seeds),
            "model_note": "Alpha-power behavioral MSB timing-fault model (non-SDF).",
            "bit_width": b,
            "vdd_nominal": vcfg["vdd_nominal"],
            "results": rows,
        },
        out_dir / "voltage_droop_behavioral.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RHT-PIDQ Fault Injection & Voltage Resilience")
    parser.add_argument("--config", type=str, default="configs/fault_injection.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--only", choices=["all", "ber", "voltage"], default="all")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device()
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/faults"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.only in ("all", "ber"):
        run_ber_sweep(cfg, out_dir, device, args.max_chunks)
    if args.only in ("all", "voltage"):
        run_voltage_behavioral_sweep(cfg, out_dir, device, args.data_dir, args.max_samples)

    print(f"Fault injection suite completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
