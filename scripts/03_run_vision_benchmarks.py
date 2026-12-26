#!/usr/bin/env python3
"""03: Vision Architecture Benchmarks (ViT-B/16 & ResNet-50 on ImageNet-1K).

Supports:
- Local ImageFolder directory (via --data-dir or IMAGENET_VAL_DIR env var)
- Hugging Face datasets ILSVRC/imagenet-1k (requires HF_TOKEN with access)
- Atomic checkpointing per (model, bit_bits, scheme, seed)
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from rht_pidq.nn.linear_wrapper import patch_model_linear_layers
from rht_pidq.utils.checkpoint import CheckpointManager
from rht_pidq.utils.io_schema import load_yaml, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed


IMAGENETTE_TO_IN1K: tuple[int, ...] = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)


class HFImageNetWrapper(Dataset):
    """Wraps a HuggingFace ImageNet/Imagenette split with timm transforms."""

    def __init__(self, hf_ds: Any, transform: Any, remap_imagenette: bool = False) -> None:
        self.ds = hf_ds
        self.transform = transform
        self.remap_imagenette = remap_imagenette

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        item = self.ds[idx]
        img = item["image"].convert("RGB")
        lbl = int(item["label"])
        if self.remap_imagenette:
            lbl = IMAGENETTE_TO_IN1K[lbl]
        return self.transform(img), lbl


def _build_imagenet_loader(
    transform: Any,
    cfg: dict[str, Any],
    data_dir: str | None,
) -> DataLoader:
    from torchvision.datasets import ImageFolder

    ds_cfg = cfg["dataset"]
    local_dir = data_dir or os.environ.get("IMAGENET_VAL_DIR")
    max_samples = ds_cfg.get("max_samples")

    if local_dir and Path(local_dir).exists():
        ds: Dataset = ImageFolder(local_dir, transform=transform)
    elif ds_cfg.get("source") == "imagenette":
        from datasets import load_dataset

        hf_ds = load_dataset(
            ds_cfg["hf_name"],
            ds_cfg.get("hf_config", "320px"),
            split=ds_cfg.get("split", "validation"),
        )
        ds = HFImageNetWrapper(hf_ds, transform, remap_imagenette=True)
    elif ds_cfg.get("source") in ("auto", "huggingface"):
        from datasets import load_dataset

        token = os.environ.get("HF_TOKEN")
        hf_ds = load_dataset(
            ds_cfg["hf_name"],
            split=ds_cfg.get("split", "validation"),
            token=token,
        )
        ds = HFImageNetWrapper(hf_ds, transform, remap_imagenette=False)
    else:
        raise RuntimeError(
            "ImageNet-1K validation set not found. Set IMAGENET_VAL_DIR or pass --data-dir, "
            "or set HF_TOKEN with access to ILSVRC/imagenet-1k."
        )

    if max_samples is not None and max_samples < len(ds):
        # Fixed-seed deterministic shuffled subset (avoids class-sorted bias in HF Imagenette!)
        rng = np.random.default_rng(20260401)
        indices = rng.permutation(len(ds))[: int(max_samples)].tolist()
        ds = torch.utils.data.Subset(ds, indices)

    return DataLoader(
        ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate_top1(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
    return (correct / max(total, 1)) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="RHT-PIDQ Vision Benchmarks (ViT-B/16 & ResNet-50)")
    parser.add_argument("--config", type=str, default="configs/vision_eval.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None, help="Run only one model key (vit_b16 | resnet50)")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    import timm

    cfg = load_yaml(args.config)
    if args.max_samples is not None:
        cfg["dataset"]["max_samples"] = args.max_samples

    device = get_device()
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/vision"))
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg["seeds"]]
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))

    model_keys = [args.model] if args.model else list(cfg["models"].keys())
    for mkey in model_keys:
        mcfg = cfg["models"][mkey]
        timm_name = mcfg["timm_name"]
        ckpt = CheckpointManager(out_dir / f"{mkey}_ckpt.json")
        t0 = time.time()

        base_model = timm.create_model(timm_name, pretrained=True)
        data_cfg = timm.data.resolve_model_data_config(base_model)
        transform = timm.data.create_transform(**data_cfg, is_training=False)
        del base_model

        loader = _build_imagenet_loader(transform, cfg, args.data_dir)
        results: list[dict[str, Any]] = []

        # 1. FP16 Reference
        if "fp16" in mcfg["schemes"]:
            key = "fp16"
            if ckpt.has(key):
                rec = ckpt.get(key)
            else:
                set_global_seed(seeds[0])
                model = timm.create_model(timm_name, pretrained=True).to(device)
                acc = evaluate_top1(model, loader, device)
                rec = {"scheme": "fp16", "bit_bits": 16, "top1_mean": acc, "top1_std": 0.0, "top1_ci95": 0.0}
                ckpt.set(key, rec)
                del model
                torch.cuda.empty_cache()
            results.append(rec)
            print(f"[{mkey}] FP16 Top-1 = {rec['top1_mean']:.2f}%")

        # 2. Quantized schemes across bit_widths
        for b in mcfg["bit_widths"]:
            for scheme in mcfg["schemes"]:
                if scheme == "fp16":
                    continue
                key = f"b{b}_{scheme}"
                if ckpt.has(key):
                    rec = ckpt.get(key)
                else:
                    run_seeds = [seeds[0]] if scheme == "det_int" else seeds
                    accs = []
                    for s in run_seeds:
                        set_global_seed(s)
                        model = timm.create_model(timm_name, pretrained=True).to(device)
                        patch_model_linear_layers(
                            model,
                            scheme=scheme,
                            bit_bits=int(b),
                            delta_hoeff=delta_hoeff,
                            seed=s,
                            hardware_trunc=True,
                            patch_conv2d=(mkey == "resnet50"),
                        )
                        acc = evaluate_top1(model, loader, device)
                        accs.append(acc)
                        del model
                        torch.cuda.empty_cache()
                    arr = np.array(accs, dtype=np.float64)
                    mean_v = float(arr.mean())
                    std_v = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                    ci95 = 1.96 * std_v / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
                    rec = {
                        "scheme": scheme,
                        "bit_bits": int(b),
                        "top1_mean": mean_v,
                        "top1_std": std_v,
                        "top1_ci95": ci95,
                        "per_seed": accs,
                    }
                    ckpt.set(key, rec)
                results.append(rec)
                print(
                    f"[{mkey}] W{b}A{b} {scheme:10s}: Top-1 = {rec['top1_mean']:.2f}% "
                    f"+/- {rec['top1_std']:.2f}%"
                )

        save_json(
            {
                "metadata": collect_environment_metadata(seeds),
                "model_key": mkey,
                "timm_name": timm_name,
                "num_samples": len(loader.dataset),
                "elapsed_sec": round(time.time() - t0, 2),
                "results": results,
            },
            out_dir / f"{mkey}_imagenet.json",
        )


if __name__ == "__main__":
    main()
