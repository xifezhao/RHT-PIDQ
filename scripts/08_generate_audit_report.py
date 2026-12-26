#!/usr/bin/env python3
"""08: Generate Experimental Reproduction & Paper Data Backfill Audit Report.

Produces experiments/results/audit_report.md listing:
- Execution environment & seed traceability for all archived result JSONs
- Every Old Manuscript Value vs. New Verified Value vs. Source Result File
- Explicit disclosure of commercial PDK / EDA boundaries
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper backfill audit report")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_path = Path(args.output) if args.output else results_dir / "audit_report.md"

    manifest_path = results_dir / "backfill_manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"updates": []}
    )

    # Discover all result JSON files
    json_files = sorted(
        p for p in results_dir.rglob("*.json")
        if not p.name.endswith("_ckpt.json") and p.name != "backfill_manifest.json"
    )

    lines: list[str] = [
        "# RHT-PIDQ 实验复现与论文数据回填审计报告",
        "",
        "## 1. 原始实验产物与运行环境追溯",
        "",
        "| 原始结果文件 | 运行时间 (UTC) | GPU / 平台 | 随机种子 |",
        "|---|---|---|---|",
    ]
    for jf in json_files:
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            meta = d.get("metadata", {})
            ts = meta.get("timestamp_utc", "N/A")
            gpus = meta.get("gpus", [])
            hw = gpus[0]["name"] if gpus else meta.get("platform", "CPU")
            seed = meta.get("seed", "N/A")
            rel = jf.relative_to(results_dir)
            lines.append(f"| `{rel}` | `{ts}` | `{hw}` | `{seed}` |")
        except Exception:
            continue

    lines += [
        "",
        "## 2. 论文数据回填逐项对照表（旧值 vs. 真实实验新值 vs. 原始文件）",
        "",
        "| 回填位置 | 原稿旧值 | 真实实验新值 | 原始结果文件路径 |",
        "|---|---|---|---|",
    ]
    for upd in manifest.get("updates", []):
        old_v = str(upd["old_value"]).replace("\n", " ").replace("|", "\\|")
        new_v = str(upd["new_value"]).replace("\n", " ").replace("|", "\\|")
        src = str(upd["source_file"])
        lines.append(f"| {upd['target']} | `{old_v}` | `{new_v}` | `{src}` |")

    lines += [
        "",
        "## 3. 商业 PDK 与闭源 EDA 边界声明",
        "",
        "- 本次复现严格遵守科研诚信红线，未在无商业 PDK 授权环境下伪造或模拟任何 TSMC 28-nm HPC+ / 7-nm FinFET、Synopsys Design Compiler / PrimeTime PX 或 Cadence Innovus / Quantus / Voltus 数据。",
        "- 开源 SystemVerilog RTL 与 Yosys 综合脚本位于 `experiments/src/rht_pidq/rtl/`，其真实门数与触发器数统计（如已执行）归档于 `results/rtl/yosys_synth_summary.json`。",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audit report written to {out_path}")


if __name__ == "__main__":
    main()
