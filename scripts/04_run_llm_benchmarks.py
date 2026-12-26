#!/usr/bin/env python3
"""04: LLM End-to-End Benchmarks (LLaMA-3-8B & Mistral-7B).

Evaluates:
- WikiText-2 test perplexity at context length 2048 (LLaMA-3-8B & Mistral-7B)
- MMLU (5-shot) & GSM8K (8-shot) via lm-evaluation-harness (LLaMA-3-8B)
Across FP16, Det-INT, Full-PRNG, DRIVE-2, and RHT-PIDQ under W4A4 and W3A3.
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
from tqdm import tqdm

from rht_pidq.nn.linear_wrapper import patch_model_linear_layers
from rht_pidq.utils.checkpoint import CheckpointManager
from rht_pidq.utils.io_schema import load_yaml, save_json
from rht_pidq.utils.reproducibility import collect_environment_metadata, get_device, set_global_seed


@torch.no_grad()
def evaluate_wikitext2_ppl(
    model: torch.nn.Module,
    tokenizer: Any,
    context_length: int,
    device: torch.device,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_chunks: int | None = None,
) -> float:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(ds["text"])
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"][0]

    n_chunks = input_ids.numel() // context_length
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)

    model.eval()
    nlls: list[float] = []
    for i in tqdm(range(n_chunks), leave=False):
        chunk = input_ids[i * context_length : (i + 1) * context_length].unsqueeze(0).to(device)
        outputs = model(input_ids=chunk, labels=chunk)
        nlls.append(float(outputs.loss.item()))
    mean_nll = float(np.mean(nlls))
    return float(math.exp(min(mean_nll, 20.0))) if mean_nll < 20.0 else float("inf")


def evaluate_lm_harness(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[str],
    num_fewshot: int,
    batch_size: str | int = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    out = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        log_samples=False,
    )
    return out["results"]


def main() -> None:
    parser = argparse.ArgumentParser(description="RHT-PIDQ LLM Benchmarks (LLaMA-3-8B & Mistral-7B)")
    parser.add_argument("--config", type=str, default="configs/llm_eval.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None, help="Run only one model key (llama3_8b | mistral_7b)")
    parser.add_argument("--skip-harness", action="store_true", help="Run WikiText-2 PPL only")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--harness-limit", type=int, default=None)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_yaml(args.config)
    device = get_device()
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/llm"))
    out_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    seeds = [int(s) for s in cfg["seeds"]]
    delta_hoeff = float(cfg.get("delta_hoeff", 0.01))
    ctx_len = int(cfg.get("context_length", 2048))
    dtype = torch.float16 if cfg.get("dtype", "float16") == "float16" else torch.bfloat16

    model_keys = [args.model] if args.model else list(cfg["models"].keys())
    for mkey in model_keys:
        mcfg = cfg["models"][mkey]
        hf_id = mcfg["hf_id"]
        ckpt = CheckpointManager(out_dir / f"{mkey}_ckpt.json")
        t0 = time.time()

        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=token)
        ppl_results: list[dict[str, Any]] = []
        harness_results: list[dict[str, Any]] = []

        combos: list[tuple[str, int]] = []
        if "fp16" in mcfg["schemes"]:
            combos.append(("fp16", 16))
        for b in mcfg["bit_widths"]:
            for s in mcfg["schemes"]:
                if s != "fp16":
                    combos.append((s, int(b)))

        for scheme, b in combos:
            key = f"b{b}_{scheme}"
            if ckpt.has(key):
                rec = ckpt.get(key)
            else:
                run_seeds = [seeds[0]] if scheme in ("fp16", "det_int") else seeds
                ppls = []
                mmlu_score: dict[str, Any] | None = None
                gsm8k_score: dict[str, Any] | None = None

                for idx, s in enumerate(run_seeds):
                    set_global_seed(s)
                    model = AutoModelForCausalLM.from_pretrained(
                        hf_id, torch_dtype=dtype, device_map="auto", token=token
                    )
                    if scheme != "fp16":
                        patch_model_linear_layers(
                            model,
                            scheme=scheme,
                            bit_bits=b,
                            delta_hoeff=delta_hoeff,
                            seed=s,
                            hardware_trunc=True,
                        )
                    if mcfg.get("run_wikitext2", True):
                        ppl = evaluate_wikitext2_ppl(
                            model,
                            tokenizer,
                            ctx_len,
                            device,
                            dataset_name=cfg["wikitext_dataset"],
                            dataset_config=cfg["wikitext_config"],
                            split=cfg["wikitext_split"],
                            max_chunks=args.max_chunks,
                        )
                        ppls.append(ppl)

                    # Run MMLU/GSM8K on the first seed to keep Colab A100 wall time tractable
                    if idx == 0 and not args.skip_harness:
                        if mcfg.get("run_mmlu", False):
                            mmlu_score = evaluate_lm_harness(
                                model,
                                tokenizer,
                                tasks=["mmlu"],
                                num_fewshot=int(mcfg.get("mmlu_num_fewshot", 5)),
                                batch_size=mcfg.get("eval_batch_size", "auto"),
                                limit=args.harness_limit,
                            )
                        if mcfg.get("run_gsm8k", False):
                            gsm8k_score = evaluate_lm_harness(
                                model,
                                tokenizer,
                                tasks=["gsm8k"],
                                num_fewshot=int(mcfg.get("gsm8k_num_fewshot", 8)),
                                batch_size=mcfg.get("eval_batch_size", "auto"),
                                limit=args.harness_limit,
                            )

                    del model
                    torch.cuda.empty_cache()

                finite_ppls = [p for p in ppls if math.isfinite(p)]
                ppl_mean = float(np.mean(finite_ppls)) if finite_ppls else float("inf")
                ppl_std = float(np.std(finite_ppls, ddof=1)) if len(finite_ppls) > 1 else 0.0
                rec = {
                    "scheme": scheme,
                    "bit_bits": b,
                    "wikitext2_ppl_mean": ppl_mean,
                    "wikitext2_ppl_std": ppl_std,
                    "per_seed_ppl": ppls,
                    "mmlu": mmlu_score,
                    "gsm8k": gsm8k_score,
                }
                ckpt.set(key, rec)

            ppl_results.append(rec)
            if rec.get("mmlu") is not None or rec.get("gsm8k") is not None:
                harness_results.append(rec)
            print(f"[{mkey}] W{b}A{b} {scheme:10s}: WikiText-2 PPL = {rec['wikitext2_ppl_mean']:.2f}")

        save_json(
            {
                "metadata": collect_environment_metadata(seeds),
                "model_key": mkey,
                "hf_id": hf_id,
                "context_length": ctx_len,
                "elapsed_sec": round(time.time() - t0, 2),
                "results": ppl_results,
            },
            out_dir / f"{mkey}_wikitext2.json",
        )
        if harness_results:
            save_json(
                {
                    "metadata": collect_environment_metadata(seeds),
                    "model_key": mkey,
                    "hf_id": hf_id,
                    "results": harness_results,
                },
                out_dir / f"{mkey}_mmlu_gsm8k.json",
            )


if __name__ == "__main__":
    main()
