# RHT-PIDQ: Hardware-Efficient Pairwise-Independent Dithered Hadamard Quantization

Open-source reproducible experiment suite, bit-exact SystemVerilog RTL (Yosys-synthesizable), YAML configurations, and verified benchmark results for:

> **RHT-PIDQ: Hardware-Efficient Pairwise-Independent Dithered Hadamard Quantization for Approximate Computing With Certified Reliability Guarantees**  
> Xiaofei Zhao (Member, IEEE) and Hua Wang  
> Target Venue: *IEEE Transactions on Circuits and Systems I: Regular Papers (TCAS-I)*

## Project Structure

```text
.
├── configs/                 # YAML experiment & Colab job configurations
├── results/                 # Archived raw JSON/CSV results and logs
│   ├── faults/              # BER sweep & calibrated alpha-power voltage scaling
│   ├── gemm/                # 5-seed heavy-tailed GEMM NMSE (d=1024, b=2,3,4)
│   ├── llm/                 # Qwen2.5-1.5B, TinyLlama-1.1B, Qwen2.5-3B WikiText-2
│   ├── logs/                # Remote Google Colab execution logs
│   ├── rtl/                 # Open-source Yosys generic-CMOS synthesis summaries
│   ├── theory/              # Theorem 1/2 Monte Carlo, bit-exact & side-info data
│   └── vision/              # ViT-B/16 & BN-folded ResNet-50 (3-seed Top-1)
├── scripts/                 # Reproducible experiment & analysis runners (01–09)
├── src/rht_pidq/
│   ├── core/                # Folded FWHT, M31 EAC dither, quantizer, baselines
│   ├── nn/                  # PyTorch Linear/Conv2d wrappers & fault injectors
│   ├── rtl/                 # Synthesizable SystemVerilog RTL + iverilog TB + Yosys
│   └── utils/               # Reproducibility, checkpointing, I/O schemas
├── tests/                   # pytest unit & mathematical invariant tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests -v
```

## Key Experiment Scripts

| Script | Purpose | Outputs |
|---|---|---|
| `scripts/01_run_theory_verification.py` | Theorem 1/2 MC variance ($10^5$ trials), $\ell_3$-flatness, $\mathbb{F}_{2^{31}-1}$ bit-exactness, side-information | `results/theory/*.json`, `*.csv` |
| `scripts/02_run_gemm_nmse.py` | $1024\times 1024$ heavy-tailed GEMM NMSE across `Det-INT`, `Full-PRNG`, `DRIVE-2`, `RHT-PIDQ` ($b\in\{2,3,4\}$) | `results/gemm/gemm_nmse_d1024.json` |
| `scripts/03_run_vision_benchmarks.py` | ViT-B/16 & BN-folded ResNet-50 evaluation (1,000 shuffled Imagenette mapped to ImageNet-1K, 3 seeds) | `results/vision/*.json` |
| `scripts/04_run_llm_benchmarks.py` | Qwen2.5-1.5B, TinyLlama-1.1B, and Qwen2.5-3B WikiText-2 PPL (context 2048) | `results/llm/*.json` |
| `scripts/05_run_fault_injection.py` | Pipeline register BER sweep & calibrated alpha-power voltage-scaling behavioral MSB fault injection | `results/faults/*.json` |
| `scripts/06_run_rtl_synthesis.py` | Open-source Yosys RTL synthesis & `iverilog` bit-exact verification (`L=64, B=4`) | `results/rtl/yosys_synth_summary.json` |
| `scripts/07_backfill_paper.py` | Assertion-guarded backfill of verified JSON metrics into `rht_pidq_manuscript.tex` | Updates manuscript `.tex` |
| `scripts/08_generate_audit_report.py` | Generates old-vs-new-vs-source-file audit report | `results/audit_report.md` |
| `scripts/09_fetch_verified_bib.py` | Verifies bibliography metadata via CrossRef / arXiv APIs | `results/references_audit.json` |

## Key Verified Results

- **Theorem 1/2 Verification**: Max relative variance error `< 0.8%` across $10^5$ Monte Carlo trials ($d \in [128, 4096], b \in \{2,3,4\}$).
- **Open-Source Yosys RTL Synthesis** ($L=64, b=4$, verified bit-exact via `iverilog`): `52.97 kGE / 734 FFs` — **68.1%** fewer flip-flops than `Full-PRNG` (`2,304 FFs`), **83.1%** fewer flip-flops and **16.9%** fewer gates than `DRIVE-2` (`4,352 FFs / 63.74 kGE`).
- **Heavy-Tailed GEMM NMSE** ($d=1024$, 5 seeds): `21.3x`–`34.5x` lower NMSE than `Det-INT` across $b \in \{4,3,2\}$.
- **Vision (1,000 shuffled Imagenette images mapped to ImageNet-1K, 3 seeds)**: ViT-B/16 W4A4 `87.37%` (vs. `88.60%` FP16, `72.40%` Det-INT4); BN-folded ResNet-50 W6A6 (all 52 conv layers) `78.37%`, W4A4 (`layer2`–`layer4`) `58.43%`.
- **LLM (WikiText-2 PPL, context 2048)**: Qwen2.5-1.5B W4A4 `18.50` (vs. `17,480.91` Det-INT4); TinyLlama-1.1B W4A4 `76.40` (vs. `81.47` DRIVE-2, `9,348.17` Full-PRNG).
- **Fault Tolerance (W4A4)**: Behavioral alpha-power undervolting on ViT-B/16 retains `87.2%` at `0.72 V` and `56.0%` at `0.68 V` (vs. `0.2%` Det-INT4); Qwen2.5-1.5B PPL remains `18.26` at $\mathrm{BER} = 10^{-4}$.

## Commercial PDK Boundary Notice

No proprietary foundry PDK (TSMC 28-nm / 7-nm) or commercial EDA tools (Synopsys/Cadence) are included or simulated. Open-source SystemVerilog RTL and Yosys generic-CMOS synthesis scripts are provided in `src/rht_pidq/rtl/` for independent, reproducible hardware verification.
